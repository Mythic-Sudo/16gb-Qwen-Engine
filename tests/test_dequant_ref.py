#!/usr/bin/env python3
"""Cross-check qe's CPU dequantization against an independent implementation (the `gguf` Python
package, used here only as a black-box test oracle; nothing from it goes into the engine).

Random block bytes are valid input for every format, so random blocks exercise every bit path.
Usage: python3 tests/test_dequant_ref.py [path/to/qe]
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_writer import QSIZES, write_gguf  # noqa: E402

try:
    import gguf
    from gguf import quants
except ImportError:
    print("SKIP: `pip install gguf numpy` to run this oracle test")
    sys.exit(0)

QE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "build", "qe")

NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K",
         12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
         20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16"}

# byte offsets of fp16 scale fields per block, overwritten with sane values (random bits can be inf/nan)
HALF_FIELDS = {2: [0], 3: [0, 2], 6: [0], 7: [0, 2], 8: [0], 10: [80, 82], 11: [108], 12: [0, 2], 13: [0, 2],
               14: [208], 16: [0], 17: [0], 18: [0], 19: [0], 20: [0], 21: [0], 22: [0], 23: [0]}


def make_blocks(ty, nblocks, rng):
    be, bb = QSIZES[ty]
    if ty == 0:
        return rng.standard_normal(nblocks).astype(np.float32).tobytes()
    if ty == 1:
        return rng.standard_normal(nblocks).astype(np.float16).tobytes()
    if ty == 30:
        f = rng.standard_normal(nblocks).astype(np.float32)
        return (f.view(np.uint32) >> 16).astype(np.uint16).tobytes()
    raw = bytearray(rng.integers(0, 256, nblocks * bb, dtype=np.uint8).tobytes())
    for b in range(nblocks):
        for off in HALF_FIELDS.get(ty, []):
            h = np.float16(rng.uniform(0.001, 0.05) * (1 if rng.random() < 0.8 else -1)).tobytes()
            raw[b * bb + off: b * bb + off + 2] = h
        if ty == 29:  # IQ1_M: block scale is spread over top nibbles of the 4 scale words; keep it finite
            h = int(np.float16(rng.uniform(0.001, 0.05)).view(np.uint16))
            base = b * bb + 48
            for i in range(4):
                w = int.from_bytes(raw[base + 2 * i: base + 2 * i + 2], "little") & 0x0FFF
                w |= ((h >> (4 * i)) & 0xF) << 12
                raw[base + 2 * i: base + 2 * i + 2] = w.to_bytes(2, "little")
    return bytes(raw)


def main():
    rng = np.random.default_rng(7)
    types = [t for t in NAMES]
    tensors = []
    ncols = 512
    nrows = 6
    for ty in types:
        be, bb = QSIZES[ty]
        nb = ncols // be * nrows
        tensors.append((f"t.{NAMES[ty]}", [ncols, nrows], ty, make_blocks(ty, nb, rng)))
    fails = 0
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "q.gguf")
        write_gguf(path, {"general.architecture": "test"}, tensors)
        for name, ne, ty, data in tensors:
            out = subprocess.run([QE, "dequant", path, name, "0", str(nrows)], capture_output=True)
            if out.returncode != 0:
                print(f"FAIL {NAMES[ty]}: qe exited {out.returncode}: {out.stderr.decode()[:200]}")
                fails += 1
                continue
            mine = np.frombuffer(out.stdout, dtype=np.float32).reshape(nrows, ncols)
            qt = gguf.GGMLQuantizationType(ty)
            raw = np.frombuffer(data, dtype=np.uint8).reshape(nrows, -1)
            try:
                ref = quants.dequantize(raw, qt).reshape(nrows, ncols).astype(np.float32)
            except NotImplementedError:
                print(f"skip {NAMES[ty]}: oracle has no dequantizer")
                continue
            err = np.max(np.abs(mine - ref) / (np.abs(ref) + 1e-6))
            ok = np.allclose(mine, ref, rtol=1e-5, atol=1e-7)
            print(f"{'ok  ' if ok else 'FAIL'} {NAMES[ty]:8s} max rel err {err:.2e}")
            fails += 0 if ok else 1
    print("ALL OK" if fails == 0 else f"{fails} FAILURES")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
