#!/usr/bin/env python3
"""Device path vs CPU engine on a toy model with hyper-connections and per-layer embeddings.

The forms of both are assumptions shared by the two paths (see cpu_model.cpp), so this test
compares build/qe-shim --gpu-shim against build/qe (CPU) rather than against numpy: it checks
that the device path wires the host-side glue in the same order as the CPU path."""
import os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_cpu_model as tc  # noqa: E402
from gguf_writer import write_gguf  # noqa: E402

QE = os.path.join(HERE, "..", "build", "qe")
QE_SHIM = os.path.join(HERE, "..", "build", "qe-shim")
PD, NHC = 8, 2


def main():
    try:
        import numpy as np
        from gguf import quants
    except ImportError:
        print("test_gpu_glue: SKIP (numpy and the gguf python package are needed)")
        return 0
    if not os.path.exists(QE_SHIM):
        print("test_gpu_glue: SKIP (no build/qe-shim)")
        return 0
    fails = 0
    tmp = tempfile.mkdtemp()
    for hc, ple in ((True, False), (False, True), (True, True)):
        rng = np.random.default_rng(31 + 2 * hc + ple)
        kv, T, _ = tc.build(np, quants, rng, "flat")
        a = tc.ARCH
        r = lambda *s, sc=0.3: rng.standard_normal(s).astype(np.float32) * sc
        add = lambda name, arr: T.append((name, list(reversed(arr.shape)), 0, np.ascontiguousarray(arr, np.float32).tobytes()))
        if hc:
            kv[a + ".hyper_connection.expansion"] = NHC
            for il in range(tc.NL):
                for pre in ("hc_attn", "hc_ffn"):
                    st = r(NHC + 1, NHC + 1, sc=0.3) + np.eye(NHC + 1, dtype=np.float32)
                    add("blk.%d.%s.static" % (il, pre), st)
                    add("blk.%d.%s.dynamic" % (il, pre), r(NHC + 2, tc.D, sc=0.2))
                    add("blk.%d.%s.scale" % (il, pre), r(2, sc=0.2))
                    add("blk.%d.%s.norm" % (il, pre), 1.0 + r(tc.D, sc=0.1))
        if ple:
            kv[a + ".embedding_length_per_layer_input"] = PD
            add("per_layer_token_embd.weight", r(tc.V, tc.NL * PD, sc=0.5))
            add("per_layer_model_proj.weight", r(tc.NL * PD, tc.D, sc=0.2))
            add("per_layer_proj_norm.weight", r(PD, sc=0.1))
            for il in range(tc.NL):
                add("blk.%d.inp_gate.weight" % il, r(PD, tc.D, sc=0.2))
                add("blk.%d.proj.weight" % il, r(tc.D, PD, sc=0.2))
                add("blk.%d.post_norm.weight" % il, r(tc.D, sc=0.1))
        path = os.path.join(tmp, "toy_glue.gguf")
        write_gguf(path, kv, T)
        prompt = ",".join(str(int(t)) for t in rng.integers(0, 256, 17))
        outs, logits = [], []
        # round 58: also the prompt tail in one pass (--ids2 resumes from its kept checkpoint)
        devs = [(QE_SHIM, ["--gpu-shim"]), (QE_SHIM, ["--gpu-shim", "--tail-merge", "512"])] + \
               ([(QE, ["--gpu"])] if sys.platform == "darwin" else [])
        for exe, extra in [(QE, [])] + devs:
            lp = os.path.join(tmp, "l.f32")
            cmd = [exe, "run", path, "--ids", prompt, "-n", "8", "--threads", "2", "--logits", lp, "--ids2", prompt + ",5,6,7"] + extra
            res = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
            if res.returncode != 0 and "--gpu" in extra and "no device" in res.stderr:
                print("test_gpu_glue: metal SKIP (no Metal device)"); continue
            if res.returncode != 0:
                print("test_gpu_glue: run failed (%s):\n" % " ".join(extra), res.stderr[-2000:]); return 1
            outs.append((extra, res.stdout.split()))
            logits.append(np.fromfile(lp, dtype=np.float32))
        for i in range(1, len(outs)):
            err = np.abs(logits[0] - logits[i]).max() / (np.abs(logits[0]).max() + 1e-9) if logits[0].size == logits[i].size else 1.0
            same = outs[0][1] == outs[i][1]
            ok = same and err < 2e-3
            print("test_gpu_glue: hc=%s ple=%s %s vs CPU logits rel err %.2e, greedy ids %s %s"
                  % (hc, ple, ("metal" if "--gpu" in outs[i][0] else "shim") + (" one-pass tail" if "--tail-merge" in outs[i][0] else ""), err, "same" if same else "DIFFER", "OK" if ok else "FAIL"))
            fails += not ok
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
