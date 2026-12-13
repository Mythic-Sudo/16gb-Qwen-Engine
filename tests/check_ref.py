#!/usr/bin/env python3
"""Greedy token-id check of this engine against reference files from tests/make_reference.py.

Usage: python3 tests/check_ref.py --model M.gguf --ref DIR [--qe build/qe] [--max-len 300] [--n 32]
                                  [--json out.json] [-- extra qe run args]

For every len_<N>.json in DIR with N <= --max-len (and chat_multiturn.json), runs
`qe run <model> --ids <prompt> -n <n>` and compares the generated ids with the reference ids.
Prints the first mismatching position per case. Exit code 0 only when every case matches.
"""
import json, os, subprocess, sys, time


def main():
    a = sys.argv[1:]
    extra = []
    if "--" in a:
        extra = a[a.index("--") + 1:]
        a = a[:a.index("--")]
    arg = lambda f, d: a[a.index(f) + 1] if f in a else d
    model, ref = arg("--model", None), arg("--ref", None)
    if not model or not ref:
        raise SystemExit(__doc__)
    qe = arg("--qe", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "qe"))
    max_len, n = int(arg("--max-len", "300")), int(arg("--n", "32"))
    cases = []
    for fn in sorted(os.listdir(ref)):
        if fn.startswith("len_") and fn.endswith(".json") and int(fn[4:-5]) <= max_len:
            cases.append(fn)
    if os.path.exists(os.path.join(ref, "chat_multiturn.json")):
        cases.append("chat_multiturn.json")
    cases.sort(key=lambda f: int(f[4:-5]) if f.startswith("len_") else 10**9)
    results, bad = [], 0
    for fn in cases:
        d = json.load(open(os.path.join(ref, fn)))
        want = d["gen_ids"][:n]
        cmd = [qe, "run", model, "--ids", ",".join(map(str, d["prompt_ids"])), "-n", str(len(want))] + extra
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        dt = time.time() - t0
        if r.returncode != 0:
            print("FAIL %-22s qe run exit %d: %s" % (fn, r.returncode, r.stderr.strip().splitlines()[-1:] or ""))
            results.append({"case": fn, "error": r.stderr[-2000:]})
            bad += 1
            continue
        got = [int(x) for x in r.stdout.splitlines()[0].strip("[]").split(",") if x]
        first = next((i for i in range(min(len(got), len(want))) if got[i] != want[i]), None)
        if first is None and len(got) < len(want):
            first = len(got)
        ok = first is None
        bad += not ok
        print("%s %-22s prompt %5d tokens, %d/%d generated ids match%s  (%.0f s)" % (
            "ok  " if ok else "FAIL", fn, len(d["prompt_ids"]), len(want) if ok else first, len(want),
            "" if ok else ", first difference at %d: got %d want %d" % (first, got[first] if first < len(got) else -1, want[first]), dt))
        results.append({"case": fn, "prompt_len": len(d["prompt_ids"]), "match": ok, "first_mismatch": first,
                        "got": got, "want": want, "seconds": round(dt, 1)})
    print("check_ref: %s (%d cases)" % ("all match" if not bad and cases else "%d differ" % bad if cases else "no cases", len(cases)))
    out = arg("--json", None)
    if out:
        json.dump({"cases": results, "mismatching": bad}, open(out, "w"), indent=1)
    return 0 if cases and not bad else 1


if __name__ == "__main__":
    sys.exit(main())
