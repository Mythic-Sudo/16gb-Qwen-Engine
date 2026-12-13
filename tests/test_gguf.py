#!/usr/bin/env python3
"""Parser cross-check: synthetic MoE-shaped GGUF -> qe (C++) and gguf_dump.py (Python) must agree,
and qe must find the routed experts. Synthetic tensor names are test fixtures only."""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from gguf_writer import write_gguf  # noqa: E402
import gguf_dump  # noqa: E402

QE = os.path.join(ROOT, "build", "qe")


def main():
    import random
    rnd = random.Random(3)
    n_exp, n_embd, n_ff = 8, 256, 64
    kv = {"general.architecture": "toy", "toy.block_count": 2, "toy.expert_count": n_exp,
          "toy.expert_used_count": 2, "toy.embedding_length": n_embd,
          "tokenizer.ggml.tokens": [f"t{i}" for i in range(100)], "toy.some_floats": [0.5, 1.5]}
    tensors = []

    def rb(n):
        return bytes(rnd.getrandbits(8) for _ in range(n))
    tensors.append(("token_embd.weight", [n_embd, 100], 8, rb(n_embd // 32 * 34 * 100)))
    for l in range(2):
        tensors.append((f"blk.{l}.norm.weight", [n_embd], 0, rb(n_embd * 4)))
        tensors.append((f"blk.{l}.exps_a.weight", [n_embd, n_ff, n_exp], 18, rb(n_embd // 256 * 98 * n_ff * n_exp)))
        tensors.append((f"blk.{l}.exps_b.weight", [n_ff * 4, n_embd, n_exp], 12, rb(1 * 144 * n_embd * n_exp)))
    tensors.append(("output.weight", [n_embd, 100], 14, rb(210 * 100)))
    fails = 0
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "toy.gguf")
        write_gguf(p, kv, tensors, alignment=64)
        _, kvp, tp, data_off = gguf_dump.read_header(p)
        out = subprocess.run([QE, "tensors", p], capture_output=True, text=True, check=True).stdout
        rows = [line.split("\t") for line in out.splitlines() if not line.startswith("#")]
        if len(rows) != len(tp):
            print("FAIL tensor count"); fails += 1
        for r, t in zip(rows, tp):
            if r[0] != t["name"] or r[1] != t["type"] or int(r[3]) != t["file_offset"] or int(r[4]) != t["bytes"]:
                print("FAIL mismatch", r, t); fails += 1
        info = subprocess.run([QE, "info", p], capture_output=True, text=True, check=True).stdout
        need = ["experts 8 (top-2)", "in 2 MoE layers", "toy.some_floats = [2 x 6]: 0.5, 1.5"]
        for n in need:
            if n not in info:
                print("FAIL info missing:", n); fails += 1
        exp_slice = (98 * n_ff) + (144 * n_embd)
        if f"active expert bytes per token" not in info:
            fails += 1
        plan = subprocess.run([QE, "plan", p, "--budget-gb", "1"], capture_output=True, text=True, check=True).stdout
        if "left for expert cache" not in plan:
            print("FAIL plan"); fails += 1
        bench = subprocess.run([QE, "expert-bench", p, "--tokens", "3", "--threads", "1,2"], capture_output=True, text=True)
        if bench.returncode != 0 or "sweep" not in bench.stdout:
            print("FAIL expert-bench", bench.stdout, bench.stderr); fails += 1
        _ = exp_slice
    print("test_gguf: ok" if not fails else f"test_gguf: {fails} FAILURES")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
