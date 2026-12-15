#!/usr/bin/env python3
"""Pick the reading of the open architecture details that fits the real weights best.

Some details of this model are not in any public description (see LIMITS.md: how the gated
residual splits its projections, the n-gram hash, and so on). Each one is a tensor-map option.
This tool runs `qe ppl` (teacher-forced perplexity on plain English text) for each option value
and keeps a value only when it lowers the mean negative log-likelihood. The correct reading
gives a low perplexity; a wrong one gives near-random predictions, so the gap is large.

The search goes by depth: it first runs only the first K layers (`debug_layers K`, CPU engine)
and fits the options that matter there, then deepens. A wrong detail in layer 0 would otherwise
hide every right choice made further up. At the end it records the perplexity profile by depth
and an ablation table (each kind of sublayer left out) for the best reading.

Usage: python3 tools/variant_search.py MODEL.gguf --out DIR [--qe build/qe] [-n 64]
                                       [--depths 0,1,2,4,8,16,all] [--timeout 900] [--passes 1]
                                       [--min-gain 0.01] [--text FILE] [--profile 32,36,all]
                                       [--drop-n 128 [--layers 40]]
                                       [-- extra qe flags]

--min-gain: keep a value only when it lowers the mean NLL by more than this (round 8 uses 0.05
at full depth, because flips at shallow depths in round 7 were noise near random).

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

# option, alternatives to the default (the default is whatever tensor_map.def says).
# Round 10: the defaults are round 9's best reading (nll 1.357); settled options are left out, the doubtful
# ones are tried again on a longer text, and new delta-net and output-mixer variants are added.
OPTIONS = [
    ("vhead_map", ["interleave"]),
    ("rope_style", ["adjacent"]),
    ("ssm_a", ["a_log"]),
    ("eg_where", ["after"]),
    ("eg_dilation", ["ngram"]),
    ("router", ["sigmoid_norm", "softmax"]),
    ("dn_beta", ["2sigmoid"]),
    ("dn_qscale", ["off"]),
    ("dn_l2", ["off"]),
    ("out_reduce", ["sum"]),
    ("gr_reduce", ["sum"]),
    ("hc_down_div", ["1"]),
    ("q_gate", ["split"]),
    ("ba_layout", ["grouped"]),
    ("eg_hash", ["xor_old_first", "add_cur_first"]),
    ("eg_pad", ["skip"]),
    ("eg_gate", ["sigmoid"]),
    ("eg_eos", ["off"]),
    ("hc_init", ["first"]),
    ("dn_gate", ["silu"]),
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
    n, timeout, passes = arg("-n", "64"), int(arg("--timeout", "900")), int(arg("--passes", "1"))
    min_gain = float(arg("--min-gain", "0.01"))
    depths = [None if x == "all" else int(x) for x in arg("--depths", "0,1,2,4,8,16,all").split(",")]
    prof_depths = [None if x == "all" else int(x) for x in arg("--profile", "0,1,2,3,4,6,8,12,16,24,32,all").split(",") if x]
    drop_n = arg("--drop-n", "")  # tokens for the per-layer drop scan ("" = no scan)
    os.makedirs(out, exist_ok=True)
    text_path = os.path.join(out, "ppl_text.txt")
    src_text = arg("--text", "")
    open(text_path, "w").write(open(src_text).read() if src_text else TEXT)
    runs = []

    def score(opts, depth=None, skip=None, tag="", ntok=None, drop=None):
        mp = os.path.join(out, "try.map")
        full = dict(opts)
        if depth is not None:
            full["debug_layers"] = str(depth)
        if skip:
            full["debug_skip"] = skip
        if drop is not None:
            full["debug_drop"] = str(drop)
        open(mp, "w").write("".join("opt %s %s\n" % kv for kv in sorted(full.items())))
        opts = full
        cmd = [qe, "ppl", model, "--file", text_path, "-n", ntok or n, "--map", mp] + extra
        t0 = time.time()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            rec = {"opts": dict(opts), "error": "timeout after %d s" % timeout}
            runs.append(rec)
            print("  %-60s timeout" % fmt(opts), flush=True)
            return None
        rec = {"opts": dict(opts), "seconds": round(time.time() - t0, 1), "tag": tag}
        line = next((l for l in r.stdout.splitlines() if l.startswith("{")), None)
        if r.returncode != 0 or not line:
            rec["error"] = (r.stderr.strip().splitlines() or ["exit %d" % r.returncode])[-1]
            runs.append(rec)
            print("  %-60s error: %s" % (fmt(opts), rec["error"]), flush=True)
            return None
        rec.update(json.loads(line))
        runs.append(rec)
        print("  %-60s nll %.4f  ppl %10.2f  top1 %.3f  best logit scale %s  (%.0f s)" % (
            fmt(opts), rec["mean_nll"], rec["ppl"], rec["top1"], rec.get("best_logit_scale", "-"), rec["seconds"]), flush=True)
        json.dump({"model": model, "runs": runs}, open(os.path.join(out, "variant_search.json"), "w"), indent=1)
        return rec["mean_nll"]

    best = {}
    best_nll = float("inf")
    for depth in depths:
        dname = "all layers" if depth is None else "first %d layers" % depth
        print("variant search: %s, current best first" % dname, flush=True)
        cur = score(best, depth, tag="depth")
        cur = float("inf") if cur is None else cur
        for p in range(passes):
            changed = False
            for name, alts in OPTIONS:
                for v in alts:
                    if best.get(name) == v:
                        continue
                    trial = dict(best)
                    trial[name] = v
                    s_ = score(trial, depth, tag="search")
                    if s_ is not None and s_ < cur - min_gain:
                        best, cur, changed = trial, s_, True
                        print("  kept %s=%s (%s)" % (name, v, dname), flush=True)
            if not changed:
                break
        best_nll = cur
    print("variant search: profile by depth and ablations with the best reading", flush=True)
    profile = {}
    for depth in prof_depths:
        profile["all" if depth is None else str(depth)] = score(best, depth, tag="profile")
    ablation = {}
    for sk in ("attn", "delta", "ffn", "engram"):
        ablation[sk] = score(best, None, sk, tag="ablation")
    drops = {}
    if drop_n:
        # each layer left out alone: a layer whose removal lowers the error is computed wrongly
        print("variant search: each layer left out alone (%s tokens)" % drop_n, flush=True)
        base = score(best, None, tag="drop_base", ntok=drop_n)
        drops["none"] = base
        for il in range(int(arg("--layers", "40"))):
            drops[str(il)] = score(best, None, tag="drop", ntok=drop_n, drop=il)
        bad = [k for k, v in drops.items() if k != "none" and v is not None and base is not None and v < base - 0.02]
        print("layers whose removal lowers the error: %s" % (", ".join(bad) or "none"), flush=True)
    open(os.path.join(out, "best.map"), "w").write(
        "# picked by tools/variant_search.py (mean nll %.4f)\n" % best_nll + "".join("opt %s %s\n" % kv for kv in sorted(best.items())))
    json.dump({"model": model, "runs": runs, "best": best, "best_mean_nll": best_nll, "profile": profile, "ablation": ablation, "drops": drops},
              open(os.path.join(out, "variant_search.json"), "w"), indent=1)
    print("profile (mean nll by layers run): " + ", ".join("%s: %s" % (k, "-" if v is None else "%.3f" % v) for k, v in profile.items()))
    print("ablation (mean nll with that sublayer kind left out): " + ", ".join("%s: %s" % (k, "-" if v is None else "%.3f" % v) for k, v in ablation.items()))
    if drops:
        print("layer dropped (mean nll): " + ", ".join("%s: %s" % (k, "-" if v is None else "%.3f" % v) for k, v in drops.items()))
    print("variant search: best %s, mean nll %.4f (ppl %.2f)" % (fmt(best) or "defaults", best_nll,
          2.718281828 ** min(best_nll, 50)), flush=True)
    return 0


def fmt(opts):
    return " ".join("%s=%s" % kv for kv in sorted(opts.items())) or "(defaults)"


if __name__ == "__main__":
    sys.exit(main())
