#!/usr/bin/env python3
"""Replay a real routing trace through the expert-cache simulator with the Mac's own numbers.

Usage: python3 tools/round1b_sim.py --dump dump.json --run run_trace.json --trace trace.txt
                                    [--ssd ssdbench.json] [--sim build/cache_sim] [--json out.json]

Inputs, all measured on the Mac: the model's tensor sizes (dump.json from tools/gguf_dump.py),
the routing trace and next-layer prediction recall (`qe run --trace --json`), and the SSD curve
(ssdbench.json from round 1). For each quant (the model's own, plus IQ3_XXS and IQ4_XS sized
from the same tensor shapes) it fits the expert cache under a 10 GB peak RSS target and prints
simulated decode speed. Results are SIMULATED (they model the SSD and compute time, they do not
run the GPU).
"""
import json, os, re, subprocess, sys

BPW = {"IQ3_XXS": 3.0625, "IQ4_XS": 4.25}


def arg(a, f, d=None):
    return a[a.index(f) + 1] if f in a else d


def main():
    a = sys.argv[1:]
    dump = json.load(open(arg(a, "--dump")))
    run = json.load(open(arg(a, "--run")))
    trace, sim = arg(a, "--trace"), arg(a, "--sim", "build/cache_sim")
    exp_bytes, exp_elems, res_bytes, n_exp_tensors = 0, 0, 0, 0
    for t in dump["tensors"]:
        n = 1
        for d in t["ne"]:
            n *= d
        if re.search(r"_exps(\.|$)", t["name"]):
            exp_bytes += t["bytes"]; exp_elems += n; n_exp_tensors += 1
        else:
            res_bytes += t["bytes"]
    L, E, K = run["moe_layers"], run["n_expert"], run["topk"]
    own_mb = exp_bytes / (L * E) / 1e6
    # 15k context KV (8-bit + scales) for the full-attention layers, estimate from the dump's metadata
    kv = dump["kv"]
    arch = kv.get("general.architecture", "")
    nl = int(kv.get(arch + ".block_count", 40))
    interval = int(kv.get(arch + ".full_attention_interval", 4) or 4)
    nkv = kv.get(arch + ".attention.head_count_kv", 2)
    nkv = max(nkv) if isinstance(nkv, list) else int(nkv)
    hd = int(kv.get(arch + ".attention.key_length", 256))
    kv_gb = (nl // interval) * 15000 * nkv * hd * 2 * 1.02 / 1e9
    overhead_gb = 0.6  # activations, delta-net state, Metal and process overhead (estimate)
    ssd_gbps, lat_us = 3.0, 80.0
    sp = arg(a, "--ssd")
    if sp and os.path.exists(sp):
        runs = json.load(open(sp))["runs"]
        big = [r for r in runs if r["name"] == "rand_nocache" and r["size"] == (1 << 20)]
        if big:
            ssd_gbps = max(r["GBps"] for r in big)
        q1 = [r for r in runs if r["name"] == "rand_nocache" and r["size"] == (64 << 10) and r["qd"] == 1]
        if q1 and q1[0]["iops"] > 0:
            lat_us = 1e6 / q1[0]["iops"]
    rec = run.get("pred_recall_k", 0.0)
    print("model: %d MoE layers x %d experts, top-%d; own expert size %.2f MB; resident %.2f GB; KV@15k %.2f GB"
          % (L, E, K, own_mb, res_bytes / 1e9, kv_gb))
    print("SSD: %.2f GB/s at 1 MiB random reads, %.0f us latency; next-layer prediction recall %.3f (top-%d), %.3f (top-%d)"
          % (ssd_gbps, lat_us, rec, K, run.get("pred_recall_k4", 0), K + 4))
    out = {"simulated": True, "ssd_gbps": ssd_gbps, "lat_us": lat_us, "recall": rec, "rows": []}
    quants = [("own", own_mb)] + [(q, exp_elems * BPW[q] / 8 / (L * E) / 1e6) for q in BPW]
    for name, mb in quants:
        res_gb = res_bytes / 1e9  # resident (non-expert) tensors stay in the model's own quant
        for target in (9.0, 9.5, 10.0):
            budget = target - res_gb - kv_gb - overhead_gb
            if budget < 1:
                continue
            for pf in (0, 1):
                cmd = [sim, "--trace", trace, "--layers", str(L), "--experts", str(E), "--topk", str(K),
                       "--expert-mb", "%.4f" % mb, "--budget-gb", "%.3f" % budget, "--ssd-gbps", "%.3f" % ssd_gbps,
                       "--lat-us", "%.1f" % lat_us, "--parts", "1", "--json"]
                cmd += ["--acc", "%.3f" % max(rec, 0.01), "--pf-max-queue", "2"] if pf else ["--no-prefetch"]
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode:
                    print("cache_sim failed:", r.stderr.strip()); continue
                row = json.loads(r.stdout.strip().splitlines()[-1])
                row.update({"quant": name, "rss_target_gb": target, "cache_gb": round(budget, 2)})
                out["rows"].append(row)
                print("%-8s %4.1f MB/expert  RSS %.1f GB -> cache %.2f GB  prefetch %d: %6.2f t/s (simulated), hit %5.1f%%, %6.1f MB/token from SSD"
                      % (name, mb, target, budget, pf, row["tps"], 100 * row["hit"], row["mb_per_tok"]))
    if arg(a, "--json"):
        json.dump(out, open(arg(a, "--json"), "w"), indent=1)


if __name__ == "__main__":
    main()
