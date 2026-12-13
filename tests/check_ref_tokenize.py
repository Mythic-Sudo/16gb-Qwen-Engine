#!/usr/bin/env python3
"""Compare `qe tokenize` on the real model with reference ids from tests/make_reference.py.
Usage: python3 tests/check_ref_tokenize.py model.gguf [tests/ref/tokenize.json]"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
QE = os.environ.get("QE", os.path.join(HERE, "..", "build", "qe"))


def main():
    model = sys.argv[1]
    ref = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "ref", "tokenize.json")
    if not os.path.exists(ref):
        print("check_ref_tokenize: SKIP (no", ref, ")"); return 0
    bad = 0
    cases = json.load(open(ref))
    for c in cases:
        r = subprocess.run([QE, "tokenize", model, "-"], input=c["text"].encode(), capture_output=True)
        got = json.loads(r.stdout) if r.returncode == 0 else None
        if got != c["ids"]:
            bad += 1
            print("MISMATCH", repr(c["text"][:80]), "\n  ref", c["ids"][:40], "\n  got", (got or [])[:40])
    print(f"check_ref_tokenize: {len(cases) - bad}/{len(cases)} identical to the reference server")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
