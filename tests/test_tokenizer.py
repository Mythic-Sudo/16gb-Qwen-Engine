#!/usr/bin/env python3
"""Tokenizer test: train a small byte-level BPE with the HuggingFace `tokenizers` library
(test-only oracle, never linked into the engine), using the Qwen2-style split pattern, write it
into a GGUF, and require `qe tokenize` to produce identical ids on a varied set of strings.
Skips (exit 0 with a message) when `tokenizers` is not installed."""
import json, os, random, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gguf_writer import write_gguf  # noqa: E402

QE = os.environ.get("QE", os.path.join(HERE, "..", "build", "qe"))
PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|"
       r"\s*[\r\n]+|\s+(?!\S)|\s+")
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>"]


def corpus(rng):
    words = ("the quick brown fox jumps over lazy dog we're they'll I'm don't it's HELLO World "
             "привіт світ дякую добре 你好 世界 模型 推理 café naïve résumé Ελληνικά "
             "def main(): return x+1 for i in range(10): print(i) {\"a\": [1,2,3]} "
             "12345 3.14159 0x1F 2026-12-13 $100 ok!! ??? ... --- === <<>> #include "
             "é ä ñ \U0001F600 \U0001F680 tab\there new\nline cr\r\nlf").split(" ")
    out = []
    for _ in range(4000):
        n = rng.randint(1, 12)
        s = " ".join(rng.choice(words) for _ in range(n))
        if rng.random() < 0.2: s += rng.choice(["\n", "\n\n", "  ", "\t", " \n ", "\r\n"])
        out.append(s)
    return out


def cases(rng):
    base = [
        "", " ", "  ", "   x", "\n", "\n\n\n", " \n", "\n ", "a\n\n b", "hello world", "Hello  World  ",
        "I'm here, you're there, he'll go; they've done it. It's DON'T", "'s 're 'VE",
        "x=1;y=22;z=333;\n\tif(x){return 4444;}", "1234567890", "３４５ ٣٤٥ ⅫⅩ",
        "привіт, світе!  Як справи?\n", "你好，世界。模型推理很快。", "naïve café é̂ ä",
        "emoji \U0001F600\U0001F600 rocket\U0001F680!", "tab\tsep\tvalues\t\t", "trailing spaces   ",
        " nbsp　ideo ls", "mixed\r\n\r\nlines\r", "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
        "<think>\nreasoning\n</think>\n\nanswer", "a<|endoftext|>b", "<|im_start|><|im_start|>", "<|im_", "<tool_call>{}</tool_call>",
        "\xff", "\U0010FFFF", "̀start with mark", "$$$ ### @@@ !!!\n\n", "...\n", " ...", "a.b.c", "foo--bar__baz",
    ]
    pool = "abcXYZ019 \n\t\r'.,!?-_(){}[]<>/\\\"привіт你好éä́ \U0001F600"
    for _ in range(400):
        base.append("".join(rng.choice(pool) for _ in range(rng.randint(1, 40))))
    return base


def main():
    try:
        from tokenizers import Tokenizer, Regex, models, pre_tokenizers, decoders, trainers
    except ImportError:
        print("test_tokenizer: SKIP (python package 'tokenizers' not installed)")
        return 0
    rng = random.Random(7)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PAT), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=1500, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                             special_tokens=SPECIALS, show_progress=False)
    tok.train_from_iterator(corpus(rng), tr)
    j = json.loads(tok.to_str())
    vocab = j["model"]["vocab"]
    merges = [m if isinstance(m, str) else " ".join(m) for m in j["model"]["merges"]]
    n = max(vocab.values()) + 1
    for at in j["added_tokens"]:
        n = max(n, at["id"] + 1)
    tokens = ["[UNUSED%d]" % i for i in range(n)]
    types = [1] * n
    for t, i in vocab.items():
        tokens[i] = t
    for at in j["added_tokens"]:
        tokens[at["id"]] = at["content"]
        types[at["id"]] = 3
    eos = tokens.index("<|im_end|>")
    kv = {"general.architecture": "toytok", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2",
          "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": merges,
          "tokenizer.ggml.eos_token_id": eos}
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "tok.gguf")
    write_gguf(path, kv, [])
    bad = 0
    tests = cases(rng)
    for s in tests:
        want = tok.encode(s).ids
        r = subprocess.run([QE, "tokenize", path, "-"], input=s.encode("utf-8", "surrogatepass"),
                           capture_output=True)
        if r.returncode != 0:
            print("qe tokenize failed:", r.stderr.decode()[:500]); return 1
        got = json.loads(r.stdout)
        if got != want:
            bad += 1
            if bad <= 8:
                print("MISMATCH", repr(s)); print("  want", want); print("  got ", got)
                p = subprocess.run([QE, "tokenize", path, "-", "--pieces"], input=s.encode(), capture_output=True)
                print("  pieces", p.stdout.decode(errors="replace")[:300])
                print("  hf pre", [x[0] for x in tok.pre_tokenizer.pre_tokenize_str(s)][:40])
        dec = subprocess.run([QE, "detokenize", path] + [str(i) for i in got], capture_output=True).stdout
        if dec != s.encode("utf-8") and bad <= 8:
            bad += 1
            print("ROUNDTRIP", repr(s), dec)
    print("test_tokenizer: %d/%d strings identical to the reference BPE" % (len(tests) - bad, len(tests)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
