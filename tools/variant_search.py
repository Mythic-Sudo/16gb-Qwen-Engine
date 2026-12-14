#!/usr/bin/env python3
"""Pick the reading of the open architecture details that fits the real weights best.

Some details of this model are not in any public description (see LIMITS.md: how the gated
residual splits its projections, the n-gram hash, and so on). Each one is a tensor-map option.
This tool runs `qe ppl` (teacher-forced perplexity on plain English text) for each option value
and keeps a value only when it lowers the mean negative log-likelihood. The correct reading
gives a low perplexity; a wrong one gives near-random predictions, so the gap is large.

Usage: python3 tools/variant_search.py MODEL.gguf --out DIR [--qe build/qe] [-n 160]
                                       [--timeout 900] [--passes 2] [-- extra qe flags]

Writes DIR/variant_search.json (every run) and DIR/best.map (a tensor map file for --map).
Original code.
"""
import json, os, subprocess, sys, time

TEXT = (
    "The river runs past the old mill and under a stone bridge before it reaches the town. "
    "Every morning the baker opens the shop at six, and by seven there is a short line of people "
    "waiting for bread. Children walk to school along the river path, and in the afternoon they "
    "come back the same way, stopping to throw small stones into the water. In the summer the town "
    "holds a market on the main square. Farmers bring vegetables, cheese and honey, and a man from "
    "the next village sells wooden toys that he makes himself. When it rains, the market moves under "
    "the long roof of the town hall. Most people in the town have lived there all their lives, but "
    "every year a few new families arrive, usually because they want a quieter place to raise their "
    "children. The school has grown from two classes to five, and the town council is now talking "
    "about building a new library next to the park."
)

# option, alternatives to the default (the default is whatever tensor_map.def says)
OPTIONS = [
    ("hc_split", ["write_first"]),
    ("hc_norm_plus_one", ["yes", "no"]),
    ("hc_init", ["first"]),
    ("norm_plus_one", ["yes", "no"]),
    ("q_gate", ["per_head", "split", "no"]),
    ("eg_where", ["after"]),
    ("eg_hash", ["xor_old_first", "add_cur_first"]),
    ("eg_pad", ["skip"]),
    ("eg_dilation", ["1"]),
    ("ple_mode", ["off"]),
    ("qkv_layout", ["grouped"]),
    ("ba_layout", ["grouped"]),
    ("vhead_map", ["tile"]),
    ("rope_style", ["adjacent"]),
    ("ssm_a", ["a", "a_log"]),
    ("router", ["softmax", "sigmoid_norm"]),
]


def main():
    a = sys.argv[1:]
    extra = []
    if "--" in a:
        extra = a[a.index("--") + 1:]
        a = a[:a.index("--")]
    if not a or a[0].startswith("-"):
        raise SystemExit(__doc__)
    model = a[0]
    arg = lambda f, d: a[a.index(f) + 1] if f in a else d
    out = arg("--out", "variant_search")
    qe = arg("--qe", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "qe"))
    n, timeout, passes = arg("-n", "160"), int(arg("--timeout", "900")), int(arg("--passes", "2"))
    os.makedirs(out, exist_ok=True)
    text_path = os.path.join(out, "ppl_text.txt")
    open(text_path, "w").write(TEXT)
    runs = []

    def score(opts):
        mp = os.path.join(out, "try.map")
        open(mp, "w").write("".join("opt %s %s\n" % kv for kv in sorted(opts.items())))
        cmd = [qe, "ppl", model, "--file", text_path, "-n", n, "--map", mp] + extra
        t0 = time.time()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            rec = {"opts": dict(opts), "error": "timeout after %d s" % timeout}
            runs.append(rec)
            print("  %-60s timeout" % fmt(opts), flush=True)
            return None
        rec = {"opts": dict(opts), "seconds": round(time.time() - t0, 1)}
        line = next((l for l in r.stdout.splitlines() if l.startswith("{")), None)
        if r.returncode != 0 or not line:
            rec["error"] = (r.stderr.strip().splitlines() or ["exit %d" % r.returncode])[-1]
            runs.append(rec)
            print("  %-60s error: %s" % (fmt(opts), rec["error"]), flush=True)
            return None
        rec.update(json.loads(line))
        runs.append(rec)
        print("  %-60s nll %.4f  ppl %10.2f  top1 %.3f  (%.0f s)" % (fmt(opts), rec["mean_nll"], rec["ppl"], rec["top1"],
                                                                   rec["seconds"]), flush=True)
        json.dump({"model": model, "runs": runs}, open(os.path.join(out, "variant_search.json"), "w"), indent=1)
        return rec["mean_nll"]

    best = {}
    print("variant search: defaults first", flush=True)
    best_nll = score(best)
    if best_nll is None:
        print("variant search: the default reading does not run; trying each option anyway", flush=True)
        best_nll = float("inf")
    for p in range(passes):
        changed = False
        print("variant search: pass %d" % (p + 1), flush=True)
        for name, alts in OPTIONS:
            for v in alts:
                if best.get(name) == v:
                    continue
                trial = dict(best)
                trial[name] = v
                s = score(trial)
                if s is not None and s < best_nll - 0.01:
                    best, best_nll, changed = trial, s, True
                    print("  kept %s=%s" % (name, v), flush=True)
        if not changed:
            break
    open(os.path.join(out, "best.map"), "w").write(
        "# picked by tools/variant_search.py (mean nll %.4f)\n" % best_nll + "".join("opt %s %s\n" % kv for kv in sorted(best.items())))
    json.dump({"model": model, "runs": runs, "best": best, "best_mean_nll": best_nll},
              open(os.path.join(out, "variant_search.json"), "w"), indent=1)
    print("variant search: best %s, mean nll %.4f (ppl %.2f)" % (fmt(best) or "defaults", best_nll,
          2.718281828 ** min(best_nll, 50)), flush=True)
    return 0


def fmt(opts):
    return " ".join("%s=%s" % kv for kv in sorted(opts.items())) or "(defaults)"


if __name__ == "__main__":
    sys.exit(main())
