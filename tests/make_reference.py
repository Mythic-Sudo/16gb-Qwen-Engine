#!/usr/bin/env python3
"""Collect reference token ids from a running llama.cpp-compatible server (llama.cpp's
llama-server or MoEShift), used as a black box. Nothing from that server's code is used; this
script only sends HTTP requests to it.

Usage: python3 tests/make_reference.py --url http://127.0.0.1:8080 [--out tests/ref] [--n-predict 64]
                                       [--lengths 1,2,7,33,257,3073,15000]

For each prompt length it writes <out>/len_<N>.json with the prompt token ids and the greedy
continuation ids, plus tokenizer cases (tokenize.json) and a multi-turn chat case. The engine's
correctness test compares against these files token by token.
"""
import json, os, random, sys, urllib.request

WORDS = ("the model reads every expert from disk when the cache misses and the scheduler decides "
         "which layer to prefetch next while the GPU runs attention over sixty four thousand tokens "
         "def load(path): return open(path).read() for i in range(10): x += i * 3.5 print(x) "
         "привіт світ 你好 世界 naïve café 42 3.14159 2026-12-13 {\"key\": [1, 2, 3]} <tag> && || "
         ).split(" ")


def text_block(seed, nwords):
    r = random.Random(seed)
    out, line = [], []
    for _ in range(nwords):
        line.append(r.choice(WORDS))
        if r.random() < 0.08:
            out.append(" ".join(line)); line = []
    out.append(" ".join(line))
    return "\n".join(out)


def post(url, path, body, timeout=3600):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def tokenize(url, text):
    return post(url, "/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]


def greedy(url, ids, n):
    body = {"prompt": ids, "n_predict": n, "temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0,
            "repeat_penalty": 1.0, "cache_prompt": False, "seed": 0, "return_tokens": True, "samplers": ["top_k"]}
    r = post(url, "/completion", body)
    toks = r.get("tokens")
    if toks is None:
        raise SystemExit("server did not return token ids; it needs /completion with return_tokens support")
    return toks, r.get("content", "")


def main():
    a = sys.argv
    arg = lambda f, d: a[a.index(f) + 1] if f in a else d
    url = arg("--url", os.environ.get("REF_URL", "http://127.0.0.1:8080")).rstrip("/")
    out = arg("--out", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref"))
    n_pred = int(arg("--n-predict", "64"))
    lengths = [int(x) for x in arg("--lengths", "1,2,7,33,257,3073,15000").split(",")]
    os.makedirs(out, exist_ok=True)
    meta = {"url": url}
    try:
        with urllib.request.urlopen(url + "/props", timeout=10) as r:
            meta["props"] = json.loads(r.read())
    except Exception as e:  # noqa: BLE001
        meta["props_error"] = str(e)
    json.dump(meta, open(os.path.join(out, "server.json"), "w"), indent=1)

    cases = ["", " ", "hello world", "Hello  World  \n\n", "I'm here; they'll go.", "x=1;y=22;\n\tif(x){}",
             "привіт, світе!", "你好，世界。", "naïve café é", "emoji \U0001F600 \U0001F680",
             "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", "1234567890 3.14159",
             text_block(1, 400)]
    json.dump([{"text": c, "ids": tokenize(url, c)} for c in cases], open(os.path.join(out, "tokenize.json"), "w"),
              indent=1, ensure_ascii=False)
    print("tokenize cases:", len(cases))

    base = tokenize(url, "<|im_start|>user\n" + text_block(7, 16000))
    for n in lengths:
        if n > len(base):
            print("skip", n, "(source text too short)"); continue
        ids = base[:n]
        gen, txt = greedy(url, ids, n_pred)
        json.dump({"prompt_ids": ids, "gen_ids": gen, "gen_text": txt, "n_predict": n_pred},
                  open(os.path.join(out, f"len_{n}.json"), "w"))
        print(f"len {n}: {len(gen)} tokens: {txt[:60]!r}")

    chat = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nWrite a Python function that adds two numbers.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\ndef add(a, b):\n    return a + b<|im_end|>\n"
            "<|im_start|>user\nNow explain it in one sentence.<|im_end|>\n<|im_start|>assistant\n")
    ids = tokenize(url, chat)
    gen, txt = greedy(url, ids, 128)
    json.dump({"prompt_text": chat, "prompt_ids": ids, "gen_ids": gen, "gen_text": txt, "n_predict": 128},
              open(os.path.join(out, "chat_multiturn.json"), "w"), ensure_ascii=False)
    print("multi-turn:", txt[:80].replace("\n", " "))


if __name__ == "__main__":
    main()
