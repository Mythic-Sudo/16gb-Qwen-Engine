"""Minimal GGUF v3 writer for building synthetic test files. Original code (written from the spec)."""
import struct

# ggml type id -> (block elements, block bytes)
QSIZES = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
    10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
    16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
    22: (256, 82), 23: (256, 136), 29: (256, 56), 30: (1, 2),
}


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _val(v):
    if isinstance(v, bool):
        return struct.pack("<I", 7) + struct.pack("<B", int(v))
    if isinstance(v, int):
        return struct.pack("<I", 4) + struct.pack("<I", v) if 0 <= v < 2**32 else struct.pack("<I", 11) + struct.pack("<q", v)
    if isinstance(v, float):
        return struct.pack("<I", 6) + struct.pack("<f", v)
    if isinstance(v, str):
        return struct.pack("<I", 8) + _s(v)
    if isinstance(v, list):
        if all(isinstance(e, str) for e in v):
            return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(_s(e) for e in v)
        if all(isinstance(e, float) for e in v):
            return struct.pack("<IIQ", 9, 6, len(v)) + b"".join(struct.pack("<f", e) for e in v)
        if all(-2**31 <= e < 2**31 for e in v):
            return struct.pack("<IIQ", 9, 5, len(v)) + b"".join(struct.pack("<i", e) for e in v)
        return struct.pack("<IIQ", 9, 11, len(v)) + b"".join(struct.pack("<q", e) for e in v)
    raise TypeError(type(v))


def write_gguf(path, kv, tensors, alignment=32):
    """kv: dict; tensors: list of (name, ne list (innermost first), ggml type, raw bytes)."""
    out = bytearray(b"GGUF") + struct.pack("<IQQ", 3, len(tensors), len(kv) + 1)
    out += _s("general.alignment") + _val(alignment)
    for k, v in kv.items():
        out += _s(k) + _val(v)
    off = 0
    offsets = []
    for name, ne, ty, data in tensors:
        be, bb = QSIZES[ty]
        n = 1
        for d in ne:
            n *= d
        assert ne[0] % be == 0 and len(data) == n // be * bb, name
        offsets.append(off)
        out += _s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", d) for d in ne)
        out += struct.pack("<IQ", ty, off)
        off += (len(data) + alignment - 1) // alignment * alignment
    pad = (-len(out)) % alignment
    out += b"\0" * pad
    for (name, ne, ty, data), o in zip(tensors, offsets):
        out += data + b"\0" * ((-len(data)) % alignment)
    with open(path, "wb") as f:
        f.write(out)
