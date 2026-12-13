# USAGE

## Build and test

    make            # builds everything; on macOS also the Metal tools
    make check      # unit tests: quant formats, Metal decode logic, GGUF parser, tokenizer, server

Needs Xcode command line tools and Python 3. No other dependencies. The tokenizer test skips
itself unless the Python `tokenizers` package is installed (`make check PYTHON=/path/to/python`).

## Round 1 run (one command)

    ./run_round1.sh /path/to/Qwen4-35B-A3B-...-00001-of-00002.gguf [/path/to/iq4_xs.gguf]

Builds, tests, dumps every model given, measures the Mac and packs
`results/round1_<host>_<time>.tar.gz`. Takes about 15 minutes per model (`QUICK=1` for shorter
disk tests). Close other heavy apps first; the SSD and memory numbers are sensitive to them.

Optional: start your reference server (MoEShift or llama-server) with the same model and add
`REF_URL=http://127.0.0.1:<port>` (and `REF_PID=<its pid>` for its peak RSS). The run then
also collects reference token ids and benchmarks that server with the same client.

## Tools

    build/qe info <model.gguf> [--all-kv]       metadata, tensor families, expert layout
    build/qe tensors <model.gguf>               every tensor (TSV)
    build/qe plan <model.gguf> [--budget-gb 10] memory split estimate
    build/qe check-tensors <model.gguf>         dequantize sample rows of every tensor
    build/qe tokenize <model.gguf> [-|text]     token ids (JSON); --pieces shows pre-tokens
    build/qe detokenize <model.gguf> ids...     bytes of tokens
    build/qe expert-bench <model.gguf> [--cache] random expert reads from SSD
    build/qe-gpu test [model.gguf]              Metal kernels: correctness and GB/s per format
    build/metalbench, build/ssdbench <file>, build/cpubw    hardware probes (--json out)
    python3 tools/gguf_dump.py <model.gguf> [--json out]    header dump, no dependencies
    python3 tools/limits.py [--dump d.json] [--hw dir] [--quant IQ4_XS] --md   limits

## Server

    build/qe-server -m <model.gguf> [--port 8095] [--host 127.0.0.1] [--model-name mac-mini-local]
    build/qe-server --stub [--port 8095]     protocol-only backend for client testing

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE or not).
Request fields: `messages`, `stream`, `max_tokens` / `max_completion_tokens`, `temperature`,
`top_p`, `top_k`, `seed`, `stop`, `tools` (rendered into the prompt; tool calls come back as text),
`thinking_budget_tokens` (top level, in `chat_template_kwargs`, or `thinking.budget_tokens`),
`chat_template_kwargs.enable_thinking`. Reasoning streams as `reasoning_content`. The last chunk
carries `usage` (with `prompt_tokens_details.cached_tokens`) and `timings`.

Round 1 ships the server with the stub backend only; `-m` without `--stub` says the model
backend arrives in a later round.

## Benchmark

    QE_MODEL=/path/model.gguf ./bench.sh               start this engine's server and bench it
    URL=http://127.0.0.1:8080 PID=<pid> ./bench.sh     bench any running OpenAI-compatible server

Writes `results/bench_<time>.json`: cold prefill t/s for a ~15k prompt, warm TTFT with the same
prefix, decode t/s, and peak RSS when a PID is given.
