#!/usr/bin/env python3
"""Benchmark any OpenAI-compatible chat server the same way (this engine, MoEShift, llama-server),
from the client side, with wall-clock timing of the SSE stream.

Usage: python3 tools/bench_client.py --url http://127.0.0.1:8095 [--model mac-mini-local]
         [--prompt-tokens 15000] [--gen 256] [--pid PID] [--json out.json] [--runs 2]

Phases:
  cold : a ~N-token prompt with a never-seen prefix. TTFT gives cold prefill t/s.
  warm : the same long prefix plus a short new user turn (prefix/KV reuse). TTFT is warm TTFT.
  decode: tokens/s between the first and last content token of the warm run.
Peak RSS of --pid is sampled every 50 ms (ps). Prompt token counts come from the server's usage
field when it reports one, else from a 4-chars-per-token estimate (marked).
"""
import json, random, subprocess, sys, threading, time, urllib.request

WORDS = ("cache expert layer token prefill decode kernel metal buffer stream attention router memory disk "
         "bandwidth latency schedule batch vector matrix quant scale block page fault thread queue").split()


def long_text(seed, approx_tokens):
    r = random.Random(seed)
    words = [r.choice(WORDS) for _ in range(int(approx_tokens * 0.75))]
    lines = [" ".join(words[i:i + 14]) + "." for i in range(0, len(words), 14)]
    return "\n".join(lines)


class RSS(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.peak, self.stop = pid, 0, False

    def run(self):
        while not self.stop:
            try:
                kb = int(subprocess.run(["ps", "-o", "rss=", "-p", str(self.pid)], capture_output=True, text=True).stdout.strip() or 0)
                self.peak = max(self.peak, kb * 1024)
            except ValueError:
                pass
            time.sleep(0.05)


def chat(url, model, messages, max_tokens):
    body = {"model": model, "messages": messages, "stream": True, "max_tokens": max_tokens, "temperature": 0,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    first = last = None
    n_chunks = 0
    usage = {}
    text = ""
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    now = time.time()
                    first = first or now
                    last = now
                    n_chunks += 1
                    text += piece
    t_end = time.time()
    return {"ttft_s": (first or t_end) - t0, "total_s": t_end - t0, "chunks": n_chunks,
            "gen_window_s": (last - first) if first and last else 0.0, "usage": usage, "text_head": text[:120]}


def main():
    a = sys.argv
    arg = lambda f, d: a[a.index(f) + 1] if f in a else d
    url = arg("--url", "http://127.0.0.1:8095").rstrip("/")
    model = arg("--model", "mac-mini-local")
    n_prompt = int(arg("--prompt-tokens", "15000"))
    n_gen = int(arg("--gen", "256"))
    runs = int(arg("--runs", "2"))
    pid = arg("--pid", None)
    mon = None
    if pid:
        mon = RSS(int(pid)); mon.start()
    res = {"url": url, "prompt_tokens_target": n_prompt, "gen": n_gen, "runs": []}
    for run in range(runs):
        seed = int(time.time() * 1000) % 100000 + run
        prefix = [{"role": "system", "content": "You are a helpful assistant. Run %d." % seed},
                  {"role": "user", "content": long_text(seed, n_prompt) + "\n\nSummarize the text above in one line."}]
        cold = chat(url, model, prefix, 16)
        warm_msgs = prefix + [{"role": "assistant", "content": cold["text_head"] or "ok"},
                              {"role": "user", "content": "Now write a long story about a cache that learns. Keep going."}]
        warm = chat(url, model, warm_msgs, n_gen)
        pt = cold["usage"].get("prompt_tokens")
        est = pt is None
        pt = pt or n_prompt
        ct = warm["usage"].get("completion_tokens") or warm["chunks"]
        r = {"cold_ttft_s": cold["ttft_s"], "cold_prompt_tokens": pt, "prompt_tokens_estimated": est,
             "cold_prefill_tps": pt / cold["ttft_s"] if cold["ttft_s"] > 0 else 0,
             "warm_ttft_s": warm["ttft_s"], "warm_cached_tokens": (warm["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"),
             "decode_tokens": ct, "decode_tps": (ct - 1) / warm["gen_window_s"] if warm["gen_window_s"] > 0 and ct > 1 else 0,
             "warm_text_head": warm["text_head"]}
        res["runs"].append(r)
        print(f"run {run}: cold prefill {r['cold_prefill_tps']:.0f} t/s ({pt} tok{' est' if est else ''}, TTFT {r['cold_ttft_s']:.2f} s), "
              f"warm TTFT {r['warm_ttft_s']:.2f} s, decode {r['decode_tps']:.2f} t/s over {ct} tokens", flush=True)
    if mon:
        mon.stop = True; time.sleep(0.1)
        res["peak_rss_GB"] = mon.peak / 1e9
        print(f"peak RSS {res['peak_rss_GB']:.2f} GB")
    best = max(res["runs"], key=lambda r: r["decode_tps"])
    res["summary"] = {k: best[k] for k in ("cold_prefill_tps", "warm_ttft_s", "decode_tps")}
    if "--json" in a:
        json.dump(res, open(arg("--json", ""), "w"), indent=1)


if __name__ == "__main__":
    main()
