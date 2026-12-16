#!/usr/bin/env python3
"""CPU forward-pass test on a toy qwen-next-like model.

Builds a tiny GGUF (delta-net layers + one gated full-attention layer, MoE with a gated shared
expert, zero-centered norms, partial NeoX RoPE, quantized experts), runs `qe run`, and compares
every step's logits against an independent numpy implementation of the same math (written here
from the equations, not from the engine source). Also checks prefix reuse: follow-up prompts in
the same process must give the same logits as a fresh numpy run.

Needs numpy and the `gguf` python package (test-only dequant oracle for Q8_0). Skips otherwise."""
import os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gguf_writer import write_gguf  # noqa: E402

QE = os.environ.get("QE", os.path.join(HERE, "..", "build", "qe"))
# same engine with the device forward pass running kernels.metal on CPU threads
QE_SHIM = os.environ.get("QE_SHIM", os.path.join(HERE, "..", "build", "qe-shim"))
ARCH = "qwen4exp"

# toy sizes
D, NL, V = 64, 4, 260
NH, NKV, HD, RD = 4, 2, 16, 8
NK, DK, NV, DV, KC = 2, 16, 4, 16, 4
E, TOPK, FF, SFF = 8, 2, 32, 32
EPS, BASE = 1e-6, 10000.0
FULL = {3}
# "real" variant (the qwen4exp layout seen in the real GGUF): gated residual streams, n-gram memory
HN, HR = 4, 32                     # streams, low rank (multiple of 32: the device GEMV path)
PN, PH, PD = 3, 2, 32              # n-gram orders 2..PN, heads per order, row dim
PVOC = [31, 37, 41, 43]            # per-head table sizes (primes)
POFF = [0, 31, 68, 109]
PMULT = [23703573157769, 20109073645365, 8052911324071]
PPAD = 257
PLE_LAYERS = [1]


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def build(np, quants, rng, variant):
    """Returns (kv, tensors, weights) where weights holds the f32 values the reference uses."""
    W, T = {}, []

    def add(name, arr, ty="f32"):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        ne = list(reversed(arr.shape))
        if ty == "q8":
            q = quants.quantize(arr, quants.GGMLQuantizationType.Q8_0)
            W[name] = quants.dequantize(q, quants.GGMLQuantizationType.Q8_0).reshape(arr.shape).astype(np.float32)
            T.append((name, ne, 8, q.tobytes()))
        elif ty == "f16":
            h = arr.astype(np.float16)
            W[name] = h.astype(np.float32)
            T.append((name, ne, 1, h.tobytes()))
        else:
            W[name] = arr
            T.append((name, ne, 0, arr.tobytes()))

    r = lambda *s, sc=0.3: rng.standard_normal(s).astype(np.float32) * sc
    real = variant == "real"
    add("token_embd.weight", r(V, D, sc=1.0), "q8")
    if real:
        add("output_hc_norm.weight", r(HN * D, sc=0.1))
        add("output_hc_down.weight", r(HR, HN * D, sc=0.2))
        add("output_hc_up.weight", r(HN * D, HR, sc=0.5), "f16")
        add("per_layer_token_embd.weight", r(sum(PVOC), PD, sc=1.0), "q8")
    else:
        add("output_norm.weight", r(D, sc=0.1))
    add("output.weight", r(V, D, sc=0.2), "f16")
    conv_dim = 2 * NK * DK + NV * DV
    for il in range(NL + (1 if real else 0)):
        p = "blk.%d." % il
        full = il in FULL or il == NL
        if il == NL:  # MTP block (an attention layer plus nextn.*): not used by the main stack
            add(p + "nextn.eh_proj.weight", r(D, 2 * D, sc=0.2))
            add(p + "nextn.enorm.weight", r(D, sc=0.1))
            add(p + "nextn.hnorm.weight", r(HN * D, sc=0.1))
            add(p + "nextn.hc_head_norm.weight", r(HN * D, sc=0.1))
            add(p + "nextn.hc_head_down.weight", r(HR, HN * D, sc=0.2))
            add(p + "nextn.hc_head_up.weight", r(HN * D, HR, sc=0.5), "f16")
        if real:
            for sub in ("attn", "ffn"):
                add(p + "hc_%s_norm.weight" % sub, r(HN * D, sc=0.1))
                add(p + "hc_%s_down_inject.weight" % sub, r(HR + HN, HN * D, sc=0.2), "q8")
                add(p + "hc_%s_up.weight" % sub, r(HN * D, HR, sc=0.5), os.environ.get("QE_TOY_HC_UP", "f16"))  # q8: as the real model
            if il in PLE_LAYERS:
                add(p + "ple_key.weight", r(HN * D, len(PVOC) * PD, sc=0.2))
                add(p + "ple_value.weight", r(D, len(PVOC) * PD, sc=0.2))
                add(p + "ple_conv1d.weight", r(HN * D, 4, sc=0.5), "f16")
                add(p + "ple_norm_query.weight", r(HN * D, sc=0.1))
                add(p + "ple_norm_key.weight", r(HN * D, sc=0.1))
                add(p + "ple_norm_conv.weight", r(HN * D, sc=0.1))
            if full:
                add(p + "indexer.q_proj.weight", r(2 * 8, D, sc=0.2))
                add(p + "indexer.k_proj.weight", r(8, D, sc=0.2))
                add(p + "indexer.q_norm.weight", r(8, sc=0.1))
                add(p + "indexer.k_norm.weight", r(8, sc=0.1))
        else:
            add(p + "attn_norm.weight", r(D, sc=0.1))
            add(p + "post_attention_norm.weight", r(D, sc=0.1))
        if full:
            add(p + "attn_q.weight", r(2 * NH * HD, D, sc=0.2))
            add(p + "attn_k.weight", r(NKV * HD, D, sc=0.2))
            add(p + "attn_v.weight", r(NKV * HD, D, sc=0.2))
            add(p + "attn_output.weight", r(D, NH * HD, sc=0.2), "f16")
            add(p + "attn_q_norm.weight", r(HD, sc=0.1))
            add(p + "attn_k_norm.weight", r(HD, sc=0.1))
        else:
            if variant == "qkvz":
                ratio = NV // NK
                add(p + "ssm_in.weight", r(NK * (2 * DK + 2 * ratio * DV), D, sc=0.2))
            elif real:
                add(p + "attn_qkv_gate.weight", r(conv_dim + NV * DV, D, sc=0.2))
            else:
                add(p + "attn_qkv.weight", r(conv_dim, D, sc=0.2))
                add(p + "attn_gate.weight", r(NV * DV, D, sc=0.2))
            add(p + ("ssm_beta_alpha.weight" if real else "ssm_ba.weight"), r(2 * NV, D, sc=0.3))
            add(p + "ssm_conv1d.weight", r(conv_dim, KC, sc=0.5))
            add(p + "ssm_dt.bias", r(NV, sc=0.5))
            add(p + "ssm_a", -np.exp(r(NV, sc=0.5)))
            add(p + "ssm_norm.weight", 1.0 + r(DV, sc=0.1))
            add(p + "ssm_out.weight", r(D, NV * DV, sc=0.2))
        add(p + "ffn_gate_inp.weight", r(E, D, sc=0.5))
        add(p + "ffn_gate_exps.weight", r(E, FF, D, sc=0.2), "q8")
        add(p + "ffn_up_exps.weight", r(E, FF, D, sc=0.2), "q8")
        add(p + "ffn_down_exps.weight", r(E, D, FF, sc=0.2), "q8")
        add(p + "ffn_gate_shexp.weight", r(SFF, D, sc=0.2))
        add(p + "ffn_up_shexp.weight", r(SFF, D, sc=0.2))
        add(p + "ffn_down_shexp.weight", r(D, SFF, sc=0.2))
        add(p + "ffn_gate_inp_shexp.weight", r(D, sc=0.3))
    b2u = bytes_to_unicode()
    tokens = [b2u[b] for b in range(256)] + ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>"]
    types = [1] * 256 + [3] * 4
    a = ARCH
    kv = {"general.architecture": a, a + ".block_count": NL, a + ".embedding_length": D,
          a + ".attention.head_count": NH, a + ".attention.head_count_kv": NKV,
          a + ".attention.key_length": HD, a + ".attention.value_length": HD,
          a + ".attention.layer_norm_rms_epsilon": EPS, a + ".rope.freq_base": BASE, a + ".rope.dimension_count": RD,
          a + ".expert_count": E, a + ".expert_used_count": TOPK, a + ".expert_feed_forward_length": FF,
          a + ".expert_shared_feed_forward_length": SFF, a + ".ssm.conv_kernel": KC, a + ".ssm.state_size": DK,
          a + ".ssm.group_count": NK, a + ".ssm.time_step_rank": NV, a + ".ssm.inner_size": NV * DV,
          a + ".full_attention_interval": 4, a + ".context_length": 4096,
          "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2", "tokenizer.ggml.tokens": tokens,
          "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": [],
          "tokenizer.ggml.eos_token_id": 258}
    if real:
        kv.update({a + ".block_count": NL + 1, a + ".nextn_predict_layers": 1, a + ".hyper_connection.count": HN,
                   a + ".hyper_connection.low_rank": HR, a + ".attention.indexer.head_count": 2,
                   a + ".attention.indexer.key_length": 8, a + ".attention.indexer.top_k": 64,
                   a + ".attention.compress_ratios": [4 if i in FULL else 0 for i in range(NL + 1)],
                   a + ".ple.layers": PLE_LAYERS, a + ".ple.ngram_size": PN, a + ".ple.heads_per_ngram": PH,
                   a + ".ple.conv_kernel": 4, a + ".ple.eos_token_id": PPAD, a + ".embedding_length_per_layer_input": PD,
                   a + ".ple.layer_multipliers": PMULT, a + ".ple.head_offsets": POFF, a + ".ple.head_vocab_sizes": PVOC})
    return kv, T, W


class Ref:
    """Independent numpy forward, one token at a time (float64 for a tight reference)."""

    def __init__(self, np, W, variant, kv_q8):
        self.np, self.W, self.variant, self.kv_q8 = np, {k: v.astype(np.float64) for k, v in W.items()}, variant, kv_q8
        self.reset()

    def reset(self):
        np = self.np
        self.hist, self.egc = [], {}
        conv_dim = 2 * NK * DK + NV * DV
        self.conv = {il: np.zeros((KC - 1, conv_dim)) for il in range(NL) if il not in FULL}
        self.S = {il: np.zeros((NV, DK, DV)) for il in range(NL) if il not in FULL}
        self.K = {il: [] for il in FULL}
        self.Vc = {il: [] for il in FULL}

    def rms(self, x, w, plus_one=True):
        np = self.np
        y = x / np.sqrt(np.mean(x * x) + EPS)
        return y if w is None else y * (w + (1.0 if plus_one else 0.0))

    def q8(self, x):
        np = self.np
        s = np.abs(x).max() / 127.0
        return x if s == 0 else np.rint(x / s) * s

    def attn(self, il, a, pos):
        np, W, p = self.np, self.W, "blk.%d." % il
        qf = W[p + "attn_q.weight"] @ a
        qg = qf.reshape(NH, 2, HD)
        q, gate = qg[:, 0, :].copy(), qg[:, 1, :].reshape(-1)
        k = (W[p + "attn_k.weight"] @ a).reshape(NKV, HD)
        v = (W[p + "attn_v.weight"] @ a).reshape(NKV, HD)
        q = np.stack([self.rms(h, W[p + "attn_q_norm.weight"]) for h in q])
        k = np.stack([self.rms(h, W[p + "attn_k_norm.weight"]) for h in k])

        def rope(x):  # default rope_style neox: rotate halves (i, i + RD/2) of the first RD dims
            x = x.copy()
            half = RD // 2
            i = np.arange(half)
            th = pos * BASE ** (-2.0 * i / RD)
            c, s = np.cos(th), np.sin(th)
            x0, x1 = x[..., 0:half].copy(), x[..., half:RD].copy()
            x[..., 0:half] = x0 * c - x1 * s
            x[..., half:RD] = x0 * s + x1 * c
            return x
        q, k = rope(q), rope(k)
        if self.kv_q8:
            k = np.stack([self.q8(h) for h in k]); v = np.stack([self.q8(h) for h in v])
        self.K[il].append(k); self.Vc[il].append(v)
        Ks, Vs = np.stack(self.K[il]), np.stack(self.Vc[il])  # T x nkv x hd
        o = np.zeros((NH, HD))
        for h in range(NH):
            kh = h // (NH // NKV)
            sc = Ks[:, kh, :] @ q[h] / np.sqrt(HD)
            pr = np.exp(sc - sc.max()); pr /= pr.sum()
            o[h] = pr @ Vs[:, kh, :]
        o = o.reshape(-1) / (1 + np.exp(-gate))
        return W[p + "attn_output.weight"] @ o

    def delta(self, il, a):
        np, W, p = self.np, self.W, "blk.%d." % il
        ratio = NV // NK
        if self.variant == "qkvz":
            t = (W[p + "ssm_in.weight"] @ a).reshape(NK, 2 * DK + 2 * ratio * DV)
            q0, k0 = t[:, :DK].reshape(-1), t[:, DK:2 * DK].reshape(-1)
            v0, z = t[:, 2 * DK:2 * DK + ratio * DV].reshape(-1), t[:, 2 * DK + ratio * DV:].reshape(-1)
            x = np.concatenate([q0, k0, v0])
        elif self.variant == "real":
            t = W[p + "attn_qkv_gate.weight"] @ a
            conv_dim = 2 * NK * DK + NV * DV
            x, z = t[:conv_dim], t[conv_dim:]
        else:
            x = W[p + "attn_qkv.weight"] @ a
            z = W[p + "attn_gate.weight"] @ a
        ba = W[p + ("ssm_beta_alpha.weight" if self.variant == "real" else "ssm_ba.weight")] @ a
        b, al = ba[:NV], ba[NV:]
        cw = W[p + "ssm_conv1d.weight"]  # conv_dim x KC
        hist = np.vstack([self.conv[il], x[None, :]])  # KC x conv_dim, oldest first
        y = (cw * hist.T).sum(axis=1)
        y = y / (1 + np.exp(-y))
        self.conv[il] = hist[1:]
        q = y[:NK * DK].reshape(NK, DK); k = y[NK * DK:2 * NK * DK].reshape(NK, DK); v = y[2 * NK * DK:].reshape(NV, DV)
        q = q / np.sqrt((q * q).sum(1, keepdims=True) + 1e-6) / np.sqrt(DK)
        k = k / np.sqrt((k * k).sum(1, keepdims=True) + 1e-6)
        A, dt = W[p + "ssm_a"], W[p + "ssm_dt.bias"]
        o = np.zeros((NV, DV))
        for h in range(NV):
            kh = h % NK  # default vhead_map tile
            g = A[h] * np.log1p(np.exp(al[h] + dt[h]))  # default ssm_a a: stored A used as is
            beta = 1 / (1 + np.exp(-b[h]))
            S = self.S[il][h] * np.exp(g)
            delta = beta * (v[h] - S.T @ k[kh])
            S = S + np.outer(k[kh], delta)
            self.S[il][h] = S
            o[h] = S.T @ q[kh]
        zz = z.reshape(NV, DV)
        # every toy says arch qwen4exp, whose delta-net output gate is sigmoid(z) (Qwen3-Next uses silu(z))
        gate = lambda t: 1 / (1 + np.exp(-t))
        o = np.stack([self.rms(o[h], W[p + "ssm_norm.weight"], plus_one=False) * gate(zz[h]) for h in range(NV)])
        return W[p + "ssm_out.weight"] @ o.reshape(-1)

    def ffn(self, il, x):
        np, W, p = self.np, self.W, "blk.%d." % il
        silu = lambda t: t / (1 + np.exp(-t))
        r = W[p + "ffn_gate_inp.weight"] @ x
        pr = np.exp(r - r.max()); pr /= pr.sum()
        idx = sorted(range(E), key=lambda e: (-pr[e], e))[:TOPK]
        ws = sum(pr[e] for e in idx)
        out = np.zeros(D)
        for e in idx:
            h = silu(W[p + "ffn_gate_exps.weight"][e] @ x) * (W[p + "ffn_up_exps.weight"][e] @ x)
            out += pr[e] / ws * (W[p + "ffn_down_exps.weight"][e] @ h)
        h = silu(W[p + "ffn_gate_shexp.weight"] @ x) * (W[p + "ffn_up_shexp.weight"] @ x)
        g = 1 / (1 + np.exp(-(W[p + "ffn_gate_inp_shexp.weight"] @ x)))
        return out + g * (W[p + "ffn_down_shexp.weight"] @ h)

    # gated residual read: per-stream norm (zero-centred gain), gates from down -> silu -> up -> sigmoid
    def gr_read(self, H, pre):
        np, W = self.np, self.W
        w = W[pre + "_norm.weight"].reshape(HN, D)
        xn = np.stack([H[i] / np.sqrt(np.mean(H[i] * H[i]) + EPS) * (1.0 + w[i]) for i in range(HN)])
        u = xn.reshape(-1) / HN
        dn = W[pre + "_down_inject.weight"] if pre + "_down_inject.weight" in W else W[pre + "_down.weight"]
        t = dn @ u
        rr = t[:HR]
        g = W[pre + "_up.weight"] @ (rr / (1 + np.exp(-rr)))
        g = (1 / (1 + np.exp(-g))).reshape(HN, D)
        x = (g * xn).sum(0) / HN
        s = 2 / (1 + np.exp(-t[HR:HR + HN])) if len(t) > HR else None
        return x, s

    def engram(self, il, H, pos):
        np, W, p = self.np, self.W, "blk.%d." % il
        def tok(q):  # shift back from pos; history restarts after the eos (= pad) id
            for r in range(pos - 1, q - 1, -1):
                if r < 0:
                    return PPAD
                if self.hist[r] == PPAD:
                    return PPAD
            return self.hist[q]
        seg0 = 0
        for r in range(pos, max(0, pos - 3 * EDIL), -1):
            if self.hist[r - 1] == PPAD:
                seg0 = r
                break
        e = []
        for o in range(2, PN + 1):
            mix = 0
            for j in range(o):
                prod = tok(pos - j) * PMULT[j]
                mix = prod if j == 0 else mix ^ prod
            for h in range(PH):
                hh = (o - 2) * PH + h
                e.append(W["per_layer_token_embd.weight"][POFF[hh] + mix % PVOC[hh]])
        e = np.concatenate(e)
        k = (W[p + "ple_key.weight"] @ e).reshape(HN, D)
        v = W[p + "ple_value.weight"] @ e
        rn = lambda x, w: x / np.sqrt(np.mean(x * x) + EPS) * (1.0 + w)
        wq, wk, wc = (W[p + n].reshape(HN, D) for n in ("ple_norm_query.weight", "ple_norm_key.weight", "ple_norm_conv.weight"))
        cw = W[p + "ple_conv1d.weight"].reshape(HN, D, 4)
        for m in range(HN):
            sc = (rn(H[m], wq[m]) @ rn(k[m], wk[m])) / np.sqrt(D)
            sc = np.sign(sc) * np.sqrt(abs(sc))  # signed square root
            al = 1 / (1 + np.exp(-sc))
            u = al * v
            self.egc[(pos, m)] = rn(u, wc[m])
            y = np.zeros(D)
            for j in range(4):
                q = pos - (3 - j) * EDIL
                if q >= seg0:
                    y += cw[m, :, j] * self.egc[(q, m)]
            H[m] = H[m] + y / (1 + np.exp(-y)) + u

    def step_real(self, tok, pos):
        np, W = self.np, self.W
        self.hist.append(tok)
        assert len(self.hist) == pos + 1
        x = W["token_embd.weight"][tok].copy()
        H = [x.copy() for _ in range(HN)]
        for il in range(NL):
            p = "blk.%d." % il
            if il in PLE_LAYERS:  # default eg_where before: the n-gram memory comes before the layer
                self.engram(il, H, pos)
            a, s = self.gr_read(H, p + "hc_attn")
            out = self.attn(il, a, pos) if il in FULL else self.delta(il, a)
            H = [H[i] + s[i] * out for i in range(HN)]
            b, s = self.gr_read(H, p + "hc_ffn")
            out = self.ffn(il, b)
            H = [H[i] + s[i] * out for i in range(HN)]
        xo, _ = self.gr_read(H, "output_hc")
        return W["output.weight"] @ xo

    def step(self, tok, pos):
        np, W = self.np, self.W
        if self.variant == "real":
            return self.step_real(tok, pos)
        x = W["token_embd.weight"][tok].copy()
        for il in range(NL):
            p = "blk.%d." % il
            a = self.rms(x, W[p + "attn_norm.weight"])
            x = x + (self.attn(il, a, pos) if il in FULL else self.delta(il, a))
            b = self.rms(x, W[p + "post_attention_norm.weight"])
            x = x + self.ffn(il, b)
        return W["output.weight"] @ self.rms(x, W["output_norm.weight"])

    def run(self, toks):
        self.reset()
        return [self.step(t, i) for i, t in enumerate(toks)]


EDIL = 1  # default eg_dilation 1 (round 8 measured best)


def main():
    try:
        import numpy as np
        from gguf import quants
    except ImportError:
        print("test_cpu_model: SKIP (numpy and the gguf python package are needed)")
        return 0
    fails = 0
    tmp = tempfile.mkdtemp()
    variants = os.environ.get("QE_TOY_VARIANTS", "flat,qkvz,real").split(",")
    for variant in variants:
        rng = np.random.default_rng({"flat": 11, "qkvz": 12}.get(variant, 13))
        kv, T, W = build(np, quants, rng, variant)
        path = os.path.join(tmp, "toy_%s.gguf" % variant)
        write_gguf(path, kv, T)
        # the same model as three GGUF split files (tensors spread over the shards)
        nsp = 3
        split_paths = [os.path.join(tmp, "toy_%s-%05d-of-%05d.gguf" % (variant, i + 1, nsp)) for i in range(nsp)]
        for i in range(nsp):
            part = T[i::nsp]
            skv = dict(kv) if i == 0 else {}
            skv["split.no"] = i
            skv["split.count"] = nsp
            skv["split.tensors.count"] = len(T)
            write_gguf(split_paths[i], skv, part)
        prompt = [int(t) for t in rng.integers(0, 256, 23)]
        if variant == "real":
            prompt[14] = PPAD  # an eos inside the prompt: the n-gram history and conv restart after it
        n = 12
        for kv_q8, extra, split in ((False, [], False), (True, [], False), (True, ["--expert-cache-gb", "0.0001"], False),
                                    (True, ["--expert-cache-gb", "0.0001", "--no-prefetch"], False),
                                    (True, ["--expert-cache-gb", "0.0001", "--io-piece-kb", "1", "--io-threads", "3"], False),
                                    (True, ["--expert-cache-gb", "0.0001", "--io-piece-kb", "0", "--io-threads", "1"], True),
                                    (True, ["--expert-cache-gb", "0.0001"], True),
                                    (True, ["--gpu-shim"], False),
                                    (True, ["--gpu-shim", "--expert-cache-gb", "0.0001"], True),
                                    (True, ["--gpu-shim", "--expert-cache-gb", "0.0001", "--no-overlap-io"], False),
                                    (True, ["--gpu-shim", "--expert-cache-gb", "0.0001", "--io-piece-kb", "1"], False),
                                    (True, ["--gpu-shim", "--prefill-chunk", "0"], False),
                                    (True, ["--gpu-shim", "--prefill-chunk", "5"], False),
                                    (True, ["--gpu-shim", "--prefill-chunk", "5", "--expert-cache-gb", "0.0001"], False),
                                    (True, ["--gpu-shim", "--prefill-chunk", "5", "--attn-chunk", "8", "--flash-chunk", "4"], False),
                                    (True, ["--gpu-shim", "--prefill-chunk", "5", "--no-flash-attn", "--mma-attn", "0"], False),
                                    (True, ["--gpu-shim", "--prefill-chunk", "5", "--mma-attn", "0", "--no-dn-reg", "--tile-shape", "0"], False),
                                    (True, ["--gpu-shim", "--tile-shape", "1"], False),
                                    (True, ["--gpu-shim", "--prefill-chunk", "5", "--super-chunk", "10"], False),
                                    (True, ["--gpu-shim", "--prefill-chunk", "5", "--super-chunk", "15", "--expert-cache-gb", "0.0001"], False),
                                    (True, ["--gpu-shim", "--prefill-chunk", "5", "--super-chunk", "0"], False),
                                    (True, ["--gpu-shim", "--prefill-chunk", "5", "--super-chunk", "15", "--moe-span", "10"], False),
                                    (True, ["--gpu-shim", "--prefill-chunk", "5", "--super-chunk", "10", "--moe-span", "0"], False),
                                    (True, ["--gpu-shim", "--event-moe"], False),
                                    (True, ["--gpu-shim", "--event-moe", "--expert-cache-gb", "0.0001"], False),
                                    (True, ["--gpu-shim", "--event-moe", "--expert-cache-gb", "0.0001", "--no-overlap-io"], False),
                                    (True, ["--gpu-shim", "--pipe-moe", "1"], False),
                                    (True, ["--gpu-shim", "--pipe-moe", "2", "--expert-cache-gb", "0.0001"], False),
                                    (True, ["--gpu-shim", "--pipe-moe", "1", "--expert-cache-gb", "0.0001", "--concurrent"], False),
                                    (True, ["--gpu-shim", "--prompt-stream", "1", "--tail-warm", "4", "--expert-cache-gb", "0.0001"], False),
                                    (True, ["--gpu-shim", "--prefill-chunk", "5", "--mma-attn", "4", "--flash-chunk", "4"], False),
                                    (True, ["--gpu"], False),
                                    (True, ["--gpu", "--prefill-chunk", "5", "--expert-cache-gb", "0.0001"], False),
                                    (True, ["--gpu", "--expert-cache-gb", "0.0001"], True)):
            if os.environ.get("QE_CFG_FILTER") and os.environ["QE_CFG_FILTER"] not in " ".join(extra):
                continue
            if "--gpu-shim" in extra and not os.path.exists(QE_SHIM):
                print("test_cpu_model: gpu-shim configurations SKIP (no build/qe-shim)"); continue
            if "--gpu" in extra and sys.platform != "darwin":
                continue  # Metal only on the Mac
            lp = os.path.join(tmp, "logits.f32")
            # follow-ups: (a) continue past the generation, (b) diverge right after the prompt,
            # (c) diverge inside the prompt (no checkpoint fits: full recompute)
            cmd = [QE_SHIM if "--gpu-shim" in extra else QE, "run", split_paths[0] if split else path, "--ids", ",".join(map(str, prompt)), "-n", str(n), "--threads", "3", "--logits", lp]
            if not kv_q8:
                cmd.append("--f32-kv")
            cmd += extra + os.environ.get("QE_RUN_ARGS", "").split()
            r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
            if r.returncode != 0 and "--gpu" in extra and "no device" in r.stderr:
                print("test_cpu_model: metal configuration SKIP (%s)" % r.stderr.strip().splitlines()[-1]); continue
            if r.returncode != 0:
                print("qe run failed:\n", r.stderr[-3000:]); return 1
            out1 = [int(t) for t in r.stdout.splitlines()[0].strip("[]").split(",")]
            f1 = prompt + out1 + [5, 6, 7]
            f2 = prompt + [9, 9, 9]
            f3 = prompt[:10] + [1, 2, 3, 4]
            cmd2 = cmd + ["--ids2", ";".join(",".join(map(str, f)) for f in (f1, f2, f3))]
            r = subprocess.run(cmd2, capture_output=True, text=True, errors="replace")
            if r.returncode != 0:
                print("qe run (follow-ups) failed:\n", r.stderr[-3000:]); return 1
            lines = r.stdout.splitlines()
            outs = [[int(t) for t in ln.strip("[]").split(",")] for ln in lines]
            got = np.fromfile(lp, dtype=np.float32).reshape(-1, V)
            reused = [int(ln.split("reused ")[1]) for ln in r.stderr.splitlines() if ln.startswith("follow-up prompt")]
            ref = Ref(np, W, variant, kv_q8)
            gi = 0
            worst = 0.0
            argmax_bad = 0
            for prm, o in zip([prompt, f1, f2, f3], outs):
                seq = prm + o[:-1]
                lg = ref.run(seq)[len(prm) - 1:]
                for j, want in enumerate(lg):
                    g = got[gi]; gi += 1
                    err = np.abs(g - want).max() / (np.abs(want).max() + 1e-9)
                    worst = max(worst, err)
                    if int(np.argmax(want)) != o[j] and (np.sort(want)[-1] - np.sort(want)[-2]) > 1e-3 * abs(want).max():
                        argmax_bad += 1
            tol = 2e-3 if kv_q8 else 2e-4
            ok = worst < tol and argmax_bad == 0 and gi == len(got)
            want_reuse = [len(prompt) + len(out1) - 1, len(prompt) - 1, 0]
            ok_reuse = reused == want_reuse
            print("test_cpu_model: %-5s kv=%s %-24s logits rel err %.2e (tol %.0e), greedy mismatches %d, reused %s (want %s) %s"
                  % (variant, "q8 " if kv_q8 else "f32", ("gpu-shim " if "--gpu-shim" in extra else "metal " if "--gpu" in extra else "") + " ".join([x for x in extra if x not in ("--gpu-shim", "--gpu")][::-1][-2:][::-1]) + (" no-prefetch" if "--no-prefetch" in extra else "") + (" 3 split files" if split else ""), worst, tol, argmax_bad, reused, want_reuse,
                     "OK" if ok and ok_reuse else "FAIL"))
            fails += not (ok and ok_reuse)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
