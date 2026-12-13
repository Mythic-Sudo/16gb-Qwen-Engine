#!/usr/bin/env python3
"""Dump a GGUF header: all metadata and every tensor (name, type, shape, offset, bytes).
Pure Python, no dependencies. Original code, written from the GGUF spec.

Usage: python3 tools/gguf_dump.py model.gguf [--json out.json] [--full-arrays]
Prints a readable report on stdout. With --json also writes a machine-readable dump
(token/merge arrays are summarised unless --full-arrays).
"""
import json
import os
import re
import struct
import sys

TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
         7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84),
         11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
         15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
         19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
         23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8),
         28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54),
         35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17)}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class R:
    def __init__(self, f):
        self.f = f

    def take(self, fmt):
        n = struct.calcsize(fmt)
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError
        return struct.unpack(fmt, b)[0]

    def s(self):
        n = self.take("<Q")
        return self.f.read(n).decode("utf-8", errors="replace")

    def val(self, t):
        if t == 8:
            return self.s()
        if t == 9:
            et = self.take("<I")
            n = self.take("<Q")
            return [self.val(et) for _ in range(n)]
        return self.take(SCALAR[t])


def read_header(path):
    with open(path, "rb") as f:
        r = R(f)
        if f.read(4) != b"GGUF":
            raise SystemExit("not a GGUF file")
        ver = r.take("<I")
        nt = r.take("<Q")
        nkv = r.take("<Q")
        kv = {}
        for _ in range(nkv):
            k = r.s()
            kv[k] = r.val(r.take("<I"))
        tensors = []
        for _ in range(nt):
            name = r.s()
            nd = r.take("<I")
            ne = [r.take("<Q") for _ in range(nd)]
            ty = r.take("<I")
            off = r.take("<Q")
            tensors.append({"name": name, "ne": ne, "type_id": ty, "offset": off})
        align = kv.get("general.alignment", 32)
        data_off = (f.tell() + align - 1) // align * align
    for t in tensors:
        name, be, bb = TYPES.get(t["type_id"], ("UNKNOWN", 1, 0))
        n = 1
        for d in t["ne"]:
            n *= d
        t["type"] = name
        t["bytes"] = n // be * bb
        t["file_offset"] = data_off + t["offset"]
    return ver, kv, tensors, data_off


def read_all(path):
    """Read a model, following GGUF split files (-00001-of-0000N.gguf) when split.count > 1."""
    ver, kv, tensors, data_off = read_header(path)
    n = int(kv.get("split.count", 1) or 1)
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
    if n > 1 and m:
        base = os.path.getsize(path)
        for t in tensors:
            t["shard"] = 0
        for i in range(1, n):
            sp = path[:m.start(1)] + "%05d" % (i + 1) + path[m.end(1):]
            _, _, more, _ = read_header(sp)
            for t in more:
                t["shard"] = i
                t["file_offset"] += base
            tensors += more
            base += os.path.getsize(sp)
    return ver, kv, tensors, data_off


def family(name):
    return re.sub(r"^blk\.\d+\.", "blk.*.", name)


def human(b):
    for u in ["B", "KiB", "MiB", "GiB"]:
        if b < 1024:
            return f"{b:.2f} {u}"
        b /= 1024
    return f"{b:.2f} TiB"


def show(v, full):
    if isinstance(v, list):
        if len(v) > 64 and not full:
            return f"[array of {len(v)}] first: {v[:8]!r}"
        return repr(v)
    if isinstance(v, str) and len(v) > 300 and not full:
        return repr(v[:300]) + f"... ({len(v)} chars)"
    return repr(v)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    path = sys.argv[1]
    full = "--full-arrays" in sys.argv
    ver, kv, tensors, data_off = read_all(path)
    print(f"# {path}\n# GGUF v{ver}, {len(kv)} keys, {len(tensors)} tensors, data at {data_off}\n")
    print("## metadata")
    for k, v in kv.items():
        # chat template always printed in full: the server needs it
        print(f"{k} = {show(v, full or k == 'tokenizer.chat_template')}")
    print("\n## tensor families")
    fams = {}
    for t in tensors:
        f = fams.setdefault(family(t["name"]), {"n": 0, "bytes": 0, "types": set(), "shapes": set()})
        f["n"] += 1
        f["bytes"] += t["bytes"]
        f["types"].add(t["type"])
        f["shapes"].add(tuple(t["ne"]))
    for k in sorted(fams):
        f = fams[k]
        shapes = " ".join(str(list(s)) for s in sorted(f["shapes"])[:3])
        print(f"{k:48s} n={f['n']:<3d} {'|'.join(sorted(f['types'])):20s} {human(f['bytes']):>12s} {shapes}")
    print("\n## tensors")
    for t in tensors:
        print(f"{t['name']}\t{t['type']}\t{t['ne']}\t{t['file_offset']}\t{t['bytes']}")
    print("\n## bytes by type")
    by = {}
    for t in tensors:
        by[t["type"]] = by.get(t["type"], 0) + t["bytes"]
    for k in sorted(by, key=lambda x: -by[x]):
        print(f"{k:10s} {human(by[k])}")
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]
        kv_out = {}
        for k, v in kv.items():
            if isinstance(v, list) and len(v) > 64 and not full:
                kv_out[k] = {"_array_len": len(v), "_first": v[:16], "_last": v[-16:]}
            else:
                kv_out[k] = v
        with open(out, "w") as f:
            json.dump({"version": ver, "data_offset": data_off, "kv": kv_out, "tensors": tensors}, f, indent=1)


if __name__ == "__main__":
    main()
