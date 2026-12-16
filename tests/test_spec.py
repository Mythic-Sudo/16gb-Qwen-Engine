#!/usr/bin/env python3
"""Speculative decoding (prompt lookup, --spec K) must not change greedy output.

Runs the same toy model with --spec 0 and --spec K on the CPU engine, the device path through the
CPU-thread shim (also with a 1-slot expert cache) and Metal on the Mac, and checks:
  - the generated ids are identical,
  - with drafts from an "oracle" (the plain output with every 7th token changed, --draft-oracle),
    drafts are accepted and rejected at every position of a verify pass and ids still match,
  - prompt lookup proposes drafts on a repetitive prompt (ids identical, acceptance not required:
    a random toy model rarely repeats itself),
  - a follow-up prompt that continues the generation reuses at least the prefix it reuses without
    drafts (a verify pass can leave a later checkpoint) and gives the same ids."""
import os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_cpu_model as tc  # noqa: E402
from gguf_writer import write_gguf  # noqa: E402

QE = os.path.join(HERE, "..", "build", "qe")
QE_SHIM = os.path.join(HERE, "..", "build", "qe-shim")


def run(exe, path, prompt, n, extra, ids2=None):
    cmd = [exe, "run", path, "--ids", ",".join(map(str, prompt)), "-n", str(n), "--threads", "3"] + extra
    if ids2 is not None:
        cmd += ["--ids2", ",".join(map(str, ids2))]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    return r


def main():
    try:
        import numpy as np
        from gguf import quants
    except ImportError:
        print("test_spec: SKIP (numpy and the gguf python package are needed)")
        return 0
    fails = 0
    tmp = tempfile.mkdtemp()
    variants = os.environ.get("QE_SPEC_VARIANTS", "flat,qkvz,real").split(",")
    for variant in variants:
        rng = np.random.default_rng({"flat": 77, "qkvz": 78}.get(variant, 79))
        kv, T, _ = tc.build(np, quants, rng, variant)
        path = os.path.join(tmp, "toy_spec_%s.gguf" % variant)
        write_gguf(path, kv, T)
        base = [int(t) for t in rng.integers(0, 256, 9)]
        prompt = base + [int(t) for t in rng.integers(0, 256, 4)] + base + base[:3]
        n = 40
        configs = [("cpu", QE, [])]
        if os.path.exists(QE_SHIM):
            configs += [("shim", QE_SHIM, ["--gpu-shim"]), ("shim 1-slot cache", QE_SHIM, ["--gpu-shim", "--expert-cache-gb", "0.0001"]),
                        ("shim token-by-token", QE_SHIM, ["--gpu-shim", "--prefill-chunk", "0"]),
                        ("shim one-pass tail", QE_SHIM, ["--gpu-shim", "--tail-merge", "512"])]
        if sys.platform == "darwin":
            configs += [("metal", QE, ["--gpu"])]
        only = os.environ.get("QE_SPEC_ONLY")  # run only the configs whose name contains this
        for name, exe, extra in configs:
            if only and only not in name: continue
            r0 = run(exe, path, prompt, n, extra + ["--spec", "0"])
            if r0.returncode != 0 and "no device" in r0.stderr:
                print("test_spec: %s SKIP (no device)" % name); continue
            if r0.returncode != 0:
                print("test_spec: %s run failed:\n%s" % (name, r0.stderr[-1500:])); fails += 1; continue
            out0 = [int(x) for x in r0.stdout.split()[0].strip("[]").split(",") if x]
            follow = prompt + out0 + [5, 6, 7]
            seq = prompt + out0
            oracle = [t if (i % 7 != 3 or i < len(prompt)) else (t + 1) % 256 for i, t in enumerate(seq)]
            r0b = run(exe, path, prompt, n, extra + ["--spec", "0"], follow)
            r1 = run(exe, path, prompt, n, extra + ["--spec", "4", "--draft-oracle", ",".join(map(str, oracle))], follow)
            r2 = run(exe, path, prompt, n, extra + ["--spec", "4"], follow)
            if r1.returncode != 0 or r0b.returncode != 0:
                print("test_spec: %s run failed:\n%s" % (name, (r1.stderr + r0b.stderr)[-1500:])); fails += 1; continue
            out1 = [int(x) for x in r1.stdout.split()[0].strip("[]").split(",") if x]
            m = re.search(r"speculative: (\d+) verify passes, (\d+) of (\d+) drafts accepted, (\d+) re-runs", r1.stderr)
            passes, acc, dr, rr = (int(g) for g in m.groups()) if m else (0, 0, 0, 0)
            reuse = lambda e: [int(ln.split("reused ")[1].split(")")[0]) for ln in e.splitlines() if ln.startswith("follow-up prompt")]
            same_follow = r0b.stdout.split()[1:] == r1.stdout.split()[1:]
            out2 = [int(x) for x in r2.stdout.split()[0].strip("[]").split(",") if x] if r2.returncode == 0 else None
            m2 = re.search(r"(\d+) of (\d+) drafts accepted", r2.stderr)
            lookup = "prompt lookup %s drafts, ids %s" % (m2.group(2) if m2 else "0", "same" if out2 == out0 else "DIFFER")
            ok = out0 == out1 and out2 == out0 and acc > 0 and acc < dr and (rr > 0 or name != "cpu") and all(b >= a for a, b in zip(reuse(r0b.stderr), reuse(r1.stderr))) and len(reuse(r1.stderr)) == len(reuse(r0b.stderr)) and same_follow
            print("test_spec: %-5s %-20s oracle drafts: ids %s, %d passes, %d of %d accepted, %d re-runs, follow-up reuse %s vs %s, "
                  "follow-up ids %s; %s %s" % (variant, name, "same" if out0 == out1 else "DIFFER", passes, acc, dr, rr, reuse(r1.stderr),
                                              reuse(r0b.stderr), "same" if same_follow else "DIFFER", lookup, "OK" if ok else "FAIL"))
            fails += not ok
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
