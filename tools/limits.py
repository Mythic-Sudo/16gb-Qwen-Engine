#!/usr/bin/env python3
"""Compute decode/prefill limits for the engine from a GGUF dump and hardware measurements.

Usage:
  python3 tools/limits.py [--dump dump.json] [--hw results_dir] [--quant AS_IS|IQ4_XS|IQ3_XXS]
                          [--budget-gb 10] [--ctx 15000] [--kv-bits 8] [--json out.json] [--md]

--dump   JSON from tools/gguf_dump.py --json. Without it an ASSUMED architecture is used
         (Qwen3.5-35B-A3B-like; every number derived from it is labeled as an assumption).
--hw     directory holding metalbench.json / ssdbench.json / cpubw.json from run_round1.sh.
         Without it ASSUMED M6 numbers are used.
--quant  AS_IS uses the bytes in the dump. IQ4_XS / IQ3_XXS re-price the weights to that recipe
         (experts at the target type; other matrices at max(current, target) bits; LM head Q6_K),
         which is how an IQ4_XS build is estimated before such a file has been dumped.
All outputs are estimates of upper bounds, not measurements.
"""
import json, math, os, sys

BPW = {"F32": 32, "F16": 16, "BF16": 16, "Q4_0": 4.5, "Q4_1": 5, "Q5_0": 5.5, "Q5_1": 6, "Q8_0": 8.5,
       "Q2_K": 2.625, "Q3_K": 3.4375, "Q4_K": 4.5, "Q5_K": 5.5, "Q6_K": 6.5625, "IQ2_XXS": 2.0625,
       "IQ2_XS": 2.3125, "IQ2_S": 2.5625, "IQ3_XXS": 3.0625, "IQ3_S": 3.4375, "IQ4_NL": 4.5, "IQ4_XS": 4.25,
       "IQ1_S": 1.5625, "IQ1_M": 1.75}

ASSUMED_ARCH = {  # labeled assumption: Qwen3.5-35B-A3B-like layout
    "n_layer": 40, "n_embd": 2048, "n_expert": 256, "n_expert_used": 8, "expert_ff": 512, "shared_ff": 512,
    "n_vocab": 248320, "full_attn_every": 4, "n_head": 16, "n_head_kv": 2, "head_dim": 256,
    "lin_k_heads": 16, "lin_v_heads": 32, "lin_head_dim": 128, "tied": False,
    "file_types": {"experts": "IQ3_XXS", "dense": "IQ4_XS", "head": "Q6_K", "embd": "Q4_K"},
}
ASSUMED_HW = {"gpu_read_GBps": 150.0, "cpu_read_GBps": 110.0, "ssd_rand_1M_GBps": 3.0, "ssd_seq_GBps": 3.5,
              "dispatch_gpu_us": 2.0, "event_pingpong_us": 30.0, "working_set_GB": 11.0, "memsize_GB": 16.0,
              "matrix_TFLOPS": 8.0}


def assumed_params(a):
    """Parameter counts by class from the assumed architecture."""
    E, F, L = a["n_embd"], a["expert_ff"], a["n_layer"]
    n_full = L // a["full_attn_every"]
    n_lin = L - n_full
    full_attn = E * (a["n_head"] * a["head_dim"] * 2 + 2 * a["n_head_kv"] * a["head_dim"]) + a["n_head"] * a["head_dim"] * E
    kd, vd = a["lin_k_heads"] * a["lin_head_dim"], a["lin_v_heads"] * a["lin_head_dim"]
    lin_attn = E * (2 * kd + vd) + E * vd + E * 2 * a["lin_v_heads"] + vd * E
    per_layer_dense = E * a["n_expert"] + 3 * E * a["shared_ff"]
    dense = n_full * full_attn + n_lin * lin_attn + L * per_layer_dense
    expert_one = 3 * E * F
    return {"experts": expert_one * a["n_expert"] * L, "expert_one": expert_one, "dense": dense,
            "head": a["n_vocab"] * E, "embd": a["n_vocab"] * E, "n_full": n_full, "n_lin": n_lin}


def from_dump(d):
    kv = d["kv"]
    arch = kv.get("general.architecture", "")
    g = lambda k, default=None: kv.get(f"{arch}.{k}", default)
    n_expert = g("expert_count", 0)
    n_layer = g("block_count", 0)
    cls = {"experts": 0, "dense": 0, "head": 0, "embd": 0}
    params = dict(cls)
    expert_one_bytes = 0
    full_layers = set()
    for t in d["tensors"]:
        n = 1
        for x in t["ne"]:
            n *= x
        name = t["name"]
        if len(t["ne"]) == 3 and n_expert and t["ne"][2] == n_expert:
            c = "experts"
            expert_one_bytes += t["bytes"] / n_expert
        elif name.startswith("output.weight"):
            c = "head"
        elif name.startswith("token_embd"):
            c = "embd"
        else:
            c = "dense"
        if ".attn_k.weight" in name:
            full_layers.add(name.split(".")[1])
        cls[c] += t["bytes"]
        params[c] += n
    if not cls["head"]:  # tied embeddings: the head is token_embd, read in full every token
        cls["head"], params["head"] = cls["embd"], params["embd"]
    hkv = g("attention.head_count_kv", 0)
    if isinstance(hkv, list):
        hkv = max(hkv)
    return {"arch": arch, "bytes": cls, "params": params, "n_expert": n_expert, "n_layer": n_layer,
            "n_expert_used": g("expert_used_count", 8), "n_embd": g("embedding_length", 0),
            "expert_one_bytes": expert_one_bytes, "n_full": len(full_layers),
            "n_head_kv": hkv, "key_length": g("attention.key_length", 128), "value_length": g("attention.value_length", 128)}


def reprice(bytes_, params, quant):
    if quant == "AS_IS":
        return dict(bytes_)
    t = BPW[quant]
    out = {}
    for c in bytes_:
        cur = 8 * bytes_[c] / max(params[c], 1)
        if c == "experts":
            bpw = t
        elif c == "head":
            bpw = BPW["Q6_K"]
        elif c == "embd":
            bpw = max(cur, BPW["Q4_K"]) if cur < 16 else cur
        else:
            bpw = max(cur, t) if cur < 16 else cur
        out[c] = params[c] * bpw / 8
    return out


def load_hw(d):
    hw = dict(ASSUMED_HW)
    src = {k: "assumed" for k in hw}
    if not d:
        return hw, src
    try:
        m = json.load(open(os.path.join(d, "metalbench.json")))
        peaks = [m.get(k, -1) for k in ("mma_f16_TFLOPS", "mma_f32_TFLOPS", "fma_TFLOPS")]
        if max(peaks) > 0:
            hw["matrix_TFLOPS"], src["matrix_TFLOPS"] = max(peaks), "measured"
        for k in ("gpu_read_GBps", "dispatch_gpu_us", "event_pingpong_us"):
            if k in m:
                hw[k], src[k] = float(m[k]), "measured"
        if "recommendedMaxWorkingSetSize" in m:
            hw["working_set_GB"], src["working_set_GB"] = m["recommendedMaxWorkingSetSize"] / 1e9, "measured"
        if "memsize" in m:
            hw["memsize_GB"], src["memsize_GB"] = m["memsize"] / 1e9, "measured"
    except (OSError, ValueError):
        pass
    try:
        s = json.load(open(os.path.join(d, "ssdbench.json")))
        rand = [r for r in s.get("runs", []) if r.get("name") == "rand_nocache" and r.get("size") in (1 << 20, 1048576)]
        seq = [r for r in s.get("runs", []) if r.get("name") == "seq_nocache"]
        if rand:
            hw["ssd_rand_1M_GBps"], src["ssd_rand_1M_GBps"] = max(r["GBps"] for r in rand), "measured"
        if seq:
            hw["ssd_seq_GBps"], src["ssd_seq_GBps"] = max(r["GBps"] for r in seq), "measured"
    except (OSError, ValueError):
        pass
    try:
        c = json.load(open(os.path.join(d, "cpubw.json")))
        hw["cpu_read_GBps"], src["cpu_read_GBps"] = max(r["GBps"] for r in c["read"]), "measured"
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return hw, src


def main():
    a = sys.argv
    arg = lambda f, dflt: a[a.index(f) + 1] if f in a else dflt
    quant = arg("--quant", "AS_IS").upper()
    budget = float(arg("--budget-gb", "10")) * 1e9
    ctx = int(arg("--ctx", "15000"))
    kv_bits = int(arg("--kv-bits", "8"))
    hw, hw_src = load_hw(arg("--hw", None))
    notes = []
    if "--dump" in a:
        info = from_dump(json.load(open(arg("--dump", ""))))
        arch_src = "from GGUF dump"
        params, bytes_ = info["params"], info["bytes"]
        n_layer, n_exp, k_used = info["n_layer"], info["n_expert"], info["n_expert_used"]
        expert_one_bytes_asis = info["expert_one_bytes"]
        expert_one_params = params["experts"] / max(n_exp * n_layer, 1)
        n_full = info["n_full"]
        kv_per_tok = n_full * info["n_head_kv"] * (info["key_length"] + info["value_length"]) * kv_bits / 8
        n_embd = info["n_embd"]
    else:
        A = ASSUMED_ARCH
        arch_src = "ASSUMED (no dump yet): Qwen3.5-35B-A3B-like layout"
        p = assumed_params(A)
        params = {k: p[k] for k in ("experts", "dense", "head", "embd")}
        ft = A["file_types"]
        bytes_ = {k: params[k] * BPW[ft[k]] / 8 for k in params}
        n_layer, n_exp, k_used = A["n_layer"], A["n_expert"], A["n_expert_used"]
        expert_one_params = p["expert_one"]
        expert_one_bytes_asis = expert_one_params * BPW[ft["experts"]] / 8
        n_full = p["n_full"]
        kv_per_tok = n_full * A["n_head_kv"] * 2 * A["head_dim"] * kv_bits / 8
        n_embd = A["n_embd"]
        notes.append("Architecture numbers are assumptions until the GGUF dump arrives.")
    b = reprice(bytes_, params, quant)
    expert_one = expert_one_bytes_asis if quant == "AS_IS" else expert_one_params * BPW[quant] / 8
    # recurrent state of linear-attention layers (assumed 32 heads x 128 x 128 f32 per layer)
    n_lin = n_layer - n_full
    lin_state = n_lin * 32 * 128 * 128 * 4
    kv_cache = kv_per_tok * 65536
    workspace = 0.6e9
    resident = b["dense"] + b["head"] + kv_cache + lin_state + workspace
    expert_cache = max(budget - resident, 0)
    total_experts = b["experts"]
    cache_frac = min(expert_cache / total_experts, 1.0) if total_experts else 1.0
    page_cache = max(hw["memsize_GB"] * 1e9 - budget - 3.0e9, 0)  # OS + apps ~3 GB (assumption)
    act_experts = expert_one * k_used * n_layer
    per_tok_resident = b["dense"] + b["head"] + kv_per_tok * ctx + lin_state
    gpu_eff = hw["gpu_read_GBps"] * 1e9 * 0.85
    t_gpu = (per_tok_resident + act_experts) / gpu_eff
    dispatch = n_layer * 12 * hw["dispatch_gpu_us"] * 1e-6
    rows = []
    for hit in (0.6, 0.7, 0.8, 0.9, 0.95, 1.0):
        miss_bytes = act_experts * (1 - hit)
        t_ssd = miss_bytes / (hw["ssd_rand_1M_GBps"] * 1e9)
        t = max(t_gpu + dispatch, t_ssd + 0.15 * (t_gpu + dispatch))  # ssd overlapped with compute except ~15%
        rows.append({"hit_rate": hit, "miss_MB_per_tok": miss_bytes / 1e6, "ssd_ms": t_ssd * 1e3,
                     "decode_tps_bound": 1 / t, "ssd_GBps_needed_for_30tps": miss_bytes * 30 / 1e9})
    prefill_stream = total_experts / (hw["ssd_seq_GBps"] * 1e9)
    # prefill compute: 2 FLOP per active weight (no LM head except the last token) + causal attention
    active_params = params["dense"] + expert_one_params * k_used * n_layer
    attn_flops = 2 * 2 * 4096 * ctx * ctx / 2 * n_full  # assumes q heads x head dim = 4096
    prefill_flops = 2 * active_params * ctx + attn_flops
    eff = 0.5  # share of peak reached by dequantize + matrix kernels (assumption)
    prefill_s = max(prefill_flops / (hw["matrix_TFLOPS"] * 1e12 * eff), prefill_stream)
    res = {
        "quant": quant, "arch_source": arch_src, "hw_source": hw_src, "hw": hw,
        "bytes_GB": {k: v / 1e9 for k, v in b.items()},
        "file_GB_est": sum(b.values()) / 1e9,
        "expert_one_layer_MB": expert_one / 1e6,
        "active_expert_MB_per_token": act_experts / 1e6,
        "resident_MB_per_token": per_tok_resident / 1e6,
        "kv_cache_64k_GB": kv_cache / 1e9, "lin_state_MB": lin_state / 1e6,
        "budget_GB": budget / 1e9, "resident_GB": resident / 1e9,
        "expert_cache_GB": expert_cache / 1e9, "expert_cache_fraction": cache_frac,
        "os_page_cache_extra_GB": page_cache / 1e9,
        "gpu_ms_per_token_all_hits": (t_gpu + dispatch) * 1e3,
        "decode_tps_ceiling_all_resident": 1 / (t_gpu + dispatch),
        "decode_by_hit_rate": rows,
        "prefill_layer_major_expert_stream_s": prefill_stream,
        "prefill_TFLOP": prefill_flops / 1e12, "prefill_s_est": prefill_s, "prefill_tps_est": ctx / prefill_s,
        "notes": notes + ["Decode needs ~1 hit rate row: measured hit rate replaces the table in round 2.",
                          "Lossless speculative decoding (n-gram table / prompt lookup) can add tokens per weight pass; not counted here."],
    }
    if "--json" in a:
        json.dump(res, open(arg("--json", ""), "w"), indent=1)
    if "--md" in a:
        print(f"### {quant} ({arch_src})\n")
        print(f"- File size estimate: {res['file_GB_est']:.1f} GB (experts {res['bytes_GB']['experts']:.1f}, dense {res['bytes_GB']['dense']:.2f}, LM head {res['bytes_GB']['head']:.2f})")
        print(f"- One expert in one layer (gate+up+down): {res['expert_one_layer_MB']:.2f} MB; active experts per token: {res['active_expert_MB_per_token']:.0f} MB")
        print(f"- Read every token besides experts (dense, head, KV at {ctx} ctx, recurrent state): {res['resident_MB_per_token']:.0f} MB")
        print(f"- Under a {budget/1e9:.0f} GB budget: resident {res['resident_GB']:.2f} GB, expert cache {res['expert_cache_GB']:.2f} GB = {100*cache_frac:.0f}% of experts; OS page cache may hold ~{res['os_page_cache_extra_GB']:.1f} GB more")
        print(f"- GPU time per token with every expert hit: {res['gpu_ms_per_token_all_hits']:.1f} ms, ceiling {res['decode_tps_ceiling_all_resident']:.0f} t/s")
        print(f"- Cold prefill must stream all experts once: {prefill_stream:.1f} s at {hw['ssd_seq_GBps']:.1f} GB/s sequential")
        print(f"- Cold prefill of {ctx} tokens: {prefill_flops/1e12:.0f} TFLOP; at half of {hw['matrix_TFLOPS']:.1f} TFLOPS peak about {prefill_s:.0f} s, {ctx/prefill_s:.0f} t/s\n")
        print("| expert hit rate | SSD MB/token | SSD ms | decode bound t/s | SSD GB/s needed for 30 t/s |")
        print("|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['hit_rate']:.2f} | {r['miss_MB_per_tok']:.0f} | {r['ssd_ms']:.1f} | {r['decode_tps_bound']:.1f} | {r['ssd_GBps_needed_for_30tps']:.2f} |")
        print()
    else:
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
