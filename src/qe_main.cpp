// qe: command-line front end for inspection, tests and I/O benchmarks. Original code.
#include <sys/resource.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif
#include "gguf.h"
#include "io_pool.h"
#include "model_info.h"
#include "quant.h"
#include "tokenizer.h"
#include "cpu_model.h"
#include "gpu_model.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <iterator>
#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <set>
#include <vector>
#include <chrono>
#include <thread>

using namespace qe;

static void usage() {
    std::fprintf(stderr,
        "usage: qe <command> [args]\n"
        "  info <model.gguf> [--all-kv]        metadata, tensor families, expert layout\n"
        "  prefix-test <model.gguf> [--gpu|--gpu-shim] [--tokens 3000]  SSD prefix store gives bit-identical logits\n"
        "  tensors <model.gguf>                every tensor: name type shape offset bytes\n"
        "  plan <model.gguf> [--budget-gb 10] [--ctx 65536] [--kv-bits 8]\n"
        "                                      memory budget split (estimates from header)\n"
        "  dequant <model.gguf> <tensor> [row] [nrows]   f32 rows to stdout (binary)\n"
        "  check-tensors <model.gguf>          dequantize sample rows of every tensor, report NaN/Inf\n"
        "  expert-bench <model.gguf> [--tokens 48] [--threads 1,4,8,16,32] [--cache] [--json f] [--misses 2,3] [--piece-kb 0,128,256] [--no-sweep]\n"
        "                                      random top-k expert reads, + full expert sweep\n"
        "  tokenize <model.gguf> [-|text] [--no-special] [--pieces]\n"
        "                                      token ids as a JSON array (text from stdin with -)\n"
        "  detokenize <model.gguf> id id ...   raw bytes of the tokens to stdout\n"
        "  arch <model.gguf> [--map file]      resolved layer description and unmapped tensors\n"
        "  ppl <model.gguf> [-p text | --file f | --ids ..] [-n 128] [--prefix P] [--top-out f] [run flags]   teacher-forced perplexity\n"
        "  mtp-test <model.gguf> [-p text | --file f] [-n 96] [--variant name] [run flags]   MTP draft agreement per variant\n"
        "  run <model.gguf> [-p text | --ids 1,2,3 | --ids-file f] [-n 32] [--threads N] [--f32-kv] [--map file]\n"
        "      [--allow-unmapped] [--expert-cache-gb G|auto] [--mem-budget-gb 10] [--no-prefetch] [--prefetch-k 4] [--prefetch-queue 2] [--no-page-cache] [--io-threads 8] [--io-piece-kb 512] [--no-prefill-demote] [--tail-warm 32|0|-1] [--tail-tokens 4096] [--tail-min 2048] [--idle-advise-mb 0] [--prompt-stream 0|1] [--json out.json] [--trace routing.txt]\n"
        "      [--logits out.f32] [--ids2 '1,2;3,4']   (follow-up prompts in the same process: prefix reuse)\n"
        "      [--follow-new N[,M..]] [--follow-pause S]  (agent turns: prompt + reply + N new tokens each, prints time to first token)\n"
        "      [--gpu | --gpu-shim] [--attn-chunk 64] [--gemv-sg 4] [--no-fast-iq4xs] [--prefill-chunk 1024] [--no-seq-kernels] [--no-tile-gemm] [--no-tensor-gemm] [--tensor-gemm-min 32] [--no-tensor-attn] [--attn-tgs 256] [--host-gr] [--commit-every 48] [--no-fast-q6k] [--no-fast-q8] [--no-fuse-gr] [--event-moe] [--pipe-moe 0|1|2] [--tensor-gemm2 0|N] [--eg-parallel 1|0] [--eg-readers 32|0] [--attm 0..4] [--sync-mode 2|1|0] [--release-ws] [--prefetch2 N] [--prefetch-p 0.05] [--cache-classes 3|1] [--force-file ids.txt] [--qsa 0|1] [--qsa-var 0..31] [--qsa-topk N] [--super-chunk 8192] [--moe-span 4096] [--no-mma-decode] [--dec-splits 256|0] [--dec-kernel 1..13] [--no-few-gemm] [--concurrent] [--no-wide-norm] [--gemv1-rows 4096] [--no-flash-attn] [--flash-chunk 2048] [--mma-attn 8|4|0] [--no-dn-reg] [--tile-shape 1|2|0] [--no-overlap-io] [--profile-kernels] [--profile-prefill] [--spec 0] [--spec-keep 1|0]   (device forward pass)\n"
        "      [--live FILE] [--live-title T]   (append each generated token's text to FILE as it is made)\n"
        "      [--fake-past N]   (device only: start at depth N with random KV, to time decode at long context)\n"
        "                                      CPU reference: greedy generation, prints token ids\n");
}

static std::string arg_after(int argc, char** argv, const char* flag, const char* def) {
    for (int i = 0; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], flag) == 0) return argv[i + 1];
    return def;
}
static bool has_flag(int argc, char** argv, const char* flag) {
    for (int i = 0; i < argc; ++i)
        if (std::strcmp(argv[i], flag) == 0) return true;
    return false;
}

static bool open_model(const char* path, GGUFFile& f, ModelLayout& m) {
    std::string err;
    if (!f.open(path, &err)) { std::fprintf(stderr, "qe: %s\n", err.c_str()); return false; }
    if (!m.analyze(f, &err)) { std::fprintf(stderr, "qe: %s\n", err.c_str()); return false; }
    return true;
}

static std::string shape_str(const GTensor& t) {
    std::string s = "[";
    for (uint32_t d = 0; d < t.n_dims; ++d) s += (d ? ", " : "") + std::to_string(t.ne[d]);
    return s + "]";
}

static int cmd_info(int argc, char** argv) {
    GGUFFile f;
    ModelLayout m;
    if (!open_model(argv[2], f, m)) return 1;
    bool all = has_flag(argc, argv, "--all-kv");
    std::printf("file: %s\nsize: %s  gguf v%u  tensors %zu  kv %zu  alignment %llu  data_offset %llu\n",
                f.path.c_str(), human_bytes((double)f.file_size).c_str(), f.version, f.tensors.size(),
                f.kv.size(), (unsigned long long)f.alignment, (unsigned long long)f.data_offset);
    std::printf("\n== metadata ==\n");
    for (auto& kv : f.kv) {
        bool big = kv.second.type == GVType::ARRAY && kv.second.arr_n > 64;
        if (big && !all) {
            std::printf("%s = [array of %llu]\n", kv.first.c_str(), (unsigned long long)kv.second.arr_n);
            continue;
        }
        std::printf("%s = %s\n", kv.first.c_str(), kv.second.to_display(all ? 1u << 30 : 64).c_str());
    }
    // tensor families
    struct Fam { int count = 0; uint64_t bytes = 0; std::set<std::string> types, shapes; };
    std::map<std::string, Fam> fams;
    std::map<uint32_t, uint64_t> by_type;
    for (auto& t : f.tensors) {
        Fam& fa = fams[family_of(t.name)];
        fa.count++;
        fa.bytes += t.nbytes;
        fa.types.insert(qname(t.type));
        fa.shapes.insert(shape_str(t));
        by_type[t.type] += t.nbytes;
    }
    std::printf("\n== tensor families (layer number -> *) ==\n");
    for (auto& kv : fams) {
        std::string ty, sh;
        for (auto& x : kv.second.types) ty += (ty.empty() ? "" : "|") + x;
        int k = 0;
        for (auto& x : kv.second.shapes) { if (k++ < 3) sh += (sh.empty() ? "" : " ") + x; }
        if (kv.second.shapes.size() > 3) sh += " ...";
        std::printf("%-44s n=%-3d %-22s %-12s %s\n", kv.first.c_str(), kv.second.count, ty.c_str(),
                    human_bytes((double)kv.second.bytes).c_str(), sh.c_str());
    }
    std::printf("\n== bytes by type ==\n");
    for (auto& kv : by_type)
        std::printf("%-10s %s  (%.4f bpw)\n", qname(kv.first), human_bytes((double)kv.second).c_str(), qbpw(kv.first));
    std::printf("\n== layout ==\narch %s  layers %lld  experts %lld (top-%lld)  n_embd %lld  vocab %lld  ctx_train %lld\n",
                m.arch.c_str(), (long long)m.n_layer, (long long)m.n_expert, (long long)m.n_expert_used,
                (long long)m.n_embd, (long long)m.n_vocab, (long long)m.n_ctx_train);
    std::printf("routed-expert bytes  %s in %zu MoE layers\n", human_bytes((double)m.expert_total).c_str(), m.moe.size());
    std::printf("resident bytes       %s (of which lookup tables %s)\n", human_bytes((double)m.resident_total).c_str(),
                human_bytes((double)m.token_embd_bytes).c_str());
    if (!m.moe.empty()) {
        uint64_t mn = UINT64_MAX, mx = 0;
        for (auto& l : m.moe) { mn = std::min(mn, l.expert_bytes()); mx = std::max(mx, l.expert_bytes()); }
        std::printf("one expert (all its tensors in one layer): %s .. %s\n", human_bytes((double)mn).c_str(),
                    human_bytes((double)mx).c_str());
        std::printf("active expert bytes per token (top-k x layers): %s\n",
                    human_bytes((double)m.active_expert_bytes_per_token()).c_str());
        std::printf("resident bytes streamed per token (excl. lookup tables): %s\n",
                    human_bytes((double)m.resident_streamed_per_token()).c_str());
        auto& l0 = m.moe.front();
        std::printf("expert tensors in layer %d:\n", l0.layer);
        for (auto& e : l0.tensors)
            std::printf("  %-36s %-8s %s slice %s\n", e.t->name.c_str(), qname(e.t->type), shape_str(*e.t).c_str(),
                        human_bytes((double)e.slice_bytes).c_str());
    }
    return 0;
}

static int cmd_tensors(int, char** argv) {
    GGUFFile f;
    ModelLayout m;
    if (!open_model(argv[2], f, m)) return 1;
    std::printf("# name\ttype\tshape\tfile_offset\tbytes\n");
    for (auto& t : f.tensors)
        std::printf("%s\t%s\t%s\t%llu\t%llu\n", t.name.c_str(), qname(t.type), shape_str(t).c_str(),
                    (unsigned long long)t.file_offset, (unsigned long long)t.nbytes);
    return 0;
}

// KV cache and recurrent-state sizes are read from metadata when the keys exist. Keys not found
// are reported, never guessed.
static int cmd_plan(int argc, char** argv) {
    GGUFFile f;
    ModelLayout m;
    if (!open_model(argv[2], f, m)) return 1;
    double budget = std::atof(arg_after(argc, argv, "--budget-gb", "10").c_str()) * 1e9;
    int64_t ctx = std::atoll(arg_after(argc, argv, "--ctx", "65536").c_str());
    int kv_bits = std::atoi(arg_after(argc, argv, "--kv-bits", "8").c_str());
    int64_t n_head_kv = f.arch_int("attention.head_count_kv", 0);
    int64_t key_len = f.arch_int("attention.key_length", 0);
    int64_t val_len = f.arch_int("attention.value_length", key_len);
    // full-attention layers: layers that own a K projection tensor
    int n_full = 0;
    for (auto& t : f.tensors)
        if (family_of(t.name) == "blk.*.attn_k.weight") n_full++;
    double kv_bytes = (double)n_full * ctx * n_head_kv * (key_len + val_len) * kv_bits / 8.0;
    // recurrent state: report ssm.* metadata verbatim; size computed only from known keys
    std::printf("full-attention layers (blk.*.attn_k.weight present): %d\n", n_full);
    std::printf("head_count_kv %lld key_length %lld value_length %lld\n", (long long)n_head_kv, (long long)key_len, (long long)val_len);
    std::printf("ssm/linear-attention metadata:\n");
    for (auto& kv : f.kv)
        if (kv.first.find(".ssm.") != std::string::npos || kv.first.find("linear") != std::string::npos)
            std::printf("  %s = %s\n", kv.first.c_str(), kv.second.to_display().c_str());
    double resident = (double)m.resident_total;
    double workspace = 0.35e9;  // activations, scratch, staging buffers (estimate)
    double rest = budget - resident - kv_bytes - workspace;
    std::printf("\nbudget                %8.2f GB\n", budget / 1e9);
    std::printf("resident weights      %8.2f GB\n", resident / 1e9);
    std::printf("KV cache %lldk @%d-bit  %8.2f GB\n", (long long)(ctx / 1024), kv_bits, kv_bytes / 1e9);
    std::printf("workspace (estimate)  %8.2f GB\n", workspace / 1e9);
    std::printf("left for expert cache %8.2f GB", rest / 1e9);
    if (!m.moe.empty() && m.expert_total) {
        double frac = rest / (double)m.expert_total;
        std::printf("  = %.1f%% of all experts (%.0f expert-slots of avg %s)\n", 100 * frac,
                    rest / ((double)m.expert_total / ((double)m.moe.size() * m.n_expert)),
                    human_bytes((double)m.expert_total / ((double)m.moe.size() * m.n_expert)).c_str());
    } else {
        std::printf("\n");
    }
    return 0;
}

static int cmd_dequant(int argc, char** argv) {
    if (argc < 4) { usage(); return 1; }
    GGUFFile f;
    std::string err;
    if (!f.open(argv[2], &err)) { std::fprintf(stderr, "qe: %s\n", err.c_str()); return 1; }
    const GTensor* t = f.tensor(argv[3]);
    if (!t) { std::fprintf(stderr, "qe: no tensor %s\n", argv[3]); return 1; }
    int64_t row = argc > 4 ? std::atoll(argv[4]) : 0;
    int64_t nrows = argc > 5 ? std::atoll(argv[5]) : 1;
    if (row < 0 || row + nrows > t->nrows()) { std::fprintf(stderr, "qe: row range out of bounds\n"); return 1; }
    uint64_t rb = qrow_bytes(t->type, t->ne[0]);
    const uint8_t* base = f.tensor_data(*t);
    std::vector<float> out((size_t)t->ne[0]);
    for (int64_t r = row; r < row + nrows; ++r) {
        dequant_row(t->type, base + rb * (uint64_t)r, out.data(), t->ne[0]);
        std::fwrite(out.data(), 4, out.size(), stdout);
    }
    return 0;
}

static int cmd_check_tensors(int, char** argv) {
    GGUFFile f;
    ModelLayout m;
    if (!open_model(argv[2], f, m)) return 1;
    int bad = 0, unsupported = 0;
    std::vector<float> buf;
    for (auto& t : f.tensors) {
        if (!qtraits(t.type).dequant) {
            std::printf("UNSUPPORTED %-44s %s\n", t.name.c_str(), qname(t.type));
            unsupported++;
            continue;
        }
        uint64_t rb = qrow_bytes(t.type, t.ne[0]);
        const uint8_t* base = f.tensor_data(t);
        int64_t nr = t.nrows();
        int64_t picks[5] = {0, nr / 4, nr / 2, (3 * nr) / 4, nr - 1};
        buf.resize((size_t)t.ne[0]);
        long nan = 0;
        double amax = 0, asum = 0;
        long cnt = 0;
        for (int64_t r : picks) {
            dequant_row(t.type, base + rb * (uint64_t)r, buf.data(), t.ne[0]);
            for (float v : buf) {
                if (!std::isfinite(v)) { nan++; continue; }
                amax = std::max(amax, (double)std::fabs(v));
                asum += std::fabs(v);
                cnt++;
            }
        }
        bool flag = nan > 0 || amax > 1e4;
        if (flag) bad++;
        std::printf("%s %-44s %-8s mean|w| %.5f max|w| %.4f nonfinite %ld\n", flag ? "BAD " : "ok  ", t.name.c_str(),
                    qname(t.type), cnt ? asum / cnt : 0.0, amax, nan);
    }
    std::printf("\nsummary: %zu tensors, %d suspicious, %d unsupported types\n", f.tensors.size(), bad, unsupported);
    return (bad || unsupported) ? 2 : 0;
}

static std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        v.push_back(std::atoi(s.substr(i, j - i).c_str()));
        i = j + 1;
    }
    return v;
}

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    size_t k = (size_t)std::min<double>(v.size() - 1, p * (v.size() - 1) + 0.5);
    return v[k];
}

// Reads exactly what a decode step reads on a full cache miss: for every MoE layer, top-k random
// distinct experts, every expert tensor slice of each. Then a sweep of all expert bytes in large
// reads (what a layer-major prefill must stream once).
static int cmd_expert_bench(int argc, char** argv) {
    GGUFFile f;
    ModelLayout m;
    if (!open_model(argv[2], f, m)) return 1;
    if (m.moe.empty()) { std::fprintf(stderr, "qe: no routed experts found\n"); return 1; }
    int tokens = std::atoi(arg_after(argc, argv, "--tokens", "48").c_str());
    std::vector<int> thr = parse_list(arg_after(argc, argv, "--threads", "1,4,8,16,32"));
    bool cached = has_flag(argc, argv, "--cache");
    // round 25: experts missed per layer (decode misses 2 or 3 of 8, not all) and read piece sizes
    std::vector<int> miss_list = parse_list(arg_after(argc, argv, "--misses", ""));
    std::vector<int> piece_list = parse_list(arg_after(argc, argv, "--piece-kb", "0"));
    std::string json_path = arg_after(argc, argv, "--json", "");
    int k = (int)std::max<int64_t>(1, m.n_expert_used);
    uint64_t max_exp = 0;
    for (auto& l : m.moe) max_exp = std::max(max_exp, l.expert_bytes());
    // destination buffers: one layer's worth of top-k experts, page aligned
    size_t per_layer = (size_t)align_up(max_exp * (uint64_t)k + 65536 * k * 4, 16384);
    void* dst = nullptr;
    QE_CHECK(posix_memalign(&dst, 16384, per_layer) == 0, "alloc");
    std::memset(dst, 0, per_layer);
    std::mt19937_64 rng(1234);
    std::string js = "{\"expert_bytes_per_token_miss\": " + std::to_string(m.active_expert_bytes_per_token()) +
                     ", \"moe_layers\": " + std::to_string(m.moe.size()) + ", \"top_k\": " + std::to_string(k) +
                     ", \"nocache\": " + (cached ? "false" : "true") + ", \"random\": [";
    std::printf("expert-bench: %zu MoE layers, top-%d, %s per token on full miss, %s\n", m.moe.size(), k,
                human_bytes((double)m.active_expert_bytes_per_token()).c_str(), cached ? "page cache ON" : "F_NOCACHE");
    bool first = true;
    for (int nt : thr) {
        IOPool pool(f.shard_paths(), nt, !cached);
        std::vector<double> layer_ms;
        uint64_t bytes = 0;
        double t0 = now_sec();
        for (int tok = 0; tok < tokens; ++tok) {
            for (auto& l : m.moe) {
                std::set<int> chosen;
                while ((int)chosen.size() < k) chosen.insert((int)(rng() % (uint64_t)m.n_expert));
                std::vector<ReadReq> reqs;
                uint8_t* p = (uint8_t*)dst;
                for (int e : chosen)
                    for (auto& et : l.tensors) {
                        reqs.push_back({et.t->file_offset + et.slice_bytes * (uint64_t)e, et.slice_bytes, p});
                        p += align_up(et.slice_bytes, 16384);
                    }
                double a = now_sec();
                bytes += pool.read_all(reqs);
                layer_ms.push_back((now_sec() - a) * 1e3);
            }
        }
        double dt = now_sec() - t0;
        double gbs = bytes / dt / 1e9;
        double tok_ms = dt * 1e3 / tokens;
        std::printf("  threads %2d: %.2f GB/s  %.1f ms/token (all miss)  layer p50 %.2f ms  p99 %.2f ms\n", nt, gbs,
                    tok_ms, pct(layer_ms, 0.5), pct(layer_ms, 0.99));
        char b[256];
        std::snprintf(b, sizeof b, "%s{\"threads\": %d, \"GBps\": %.4f, \"ms_per_token_all_miss\": %.3f, \"layer_p50_ms\": %.4f, \"layer_p99_ms\": %.4f}",
                      first ? "" : ", ", nt, gbs, tok_ms, pct(layer_ms, 0.5), pct(layer_ms, 0.99));
        js += b;
        first = false;
    }
    js += "]";
    // round 25: a decode-like load: only `misses` experts per layer, each slice split into pieces
    if (!miss_list.empty()) {
        js += ", \"miss_sweep\": [";
        bool f2 = true;
        for (int nt : thr)
            for (int mi : miss_list)
                for (int pk : piece_list) {
                    IOPool pool(f.shard_paths(), nt, !cached);
                    std::vector<double> lms;
                    uint64_t bytes = 0;
                    const uint64_t piece = pk > 0 ? (uint64_t)pk << 10 : 0;
                    double t0 = now_sec();
                    for (int tok = 0; tok < std::max(4, tokens / 4); ++tok)
                        for (auto& l : m.moe) {
                            std::set<int> chosen;
                            while ((int)chosen.size() < std::min(mi, k)) chosen.insert((int)(rng() % (uint64_t)m.n_expert));
                            std::vector<ReadReq> reqs;
                            uint8_t* p = (uint8_t*)dst;
                            for (int e : chosen)
                                for (auto& et : l.tensors) {
                                    const uint64_t off = et.t->file_offset + et.slice_bytes * (uint64_t)e;
                                    const uint64_t step = piece > 0 ? piece : et.slice_bytes;
                                    for (uint64_t o = 0; o < et.slice_bytes; o += step)
                                        reqs.push_back({off + o, std::min(step, et.slice_bytes - o), p + o});
                                    p += align_up(et.slice_bytes, 16384);
                                }
                            double a = now_sec();
                            bytes += pool.read_all(reqs);
                            lms.push_back((now_sec() - a) * 1e3);
                        }
                    double dt = now_sec() - t0, mean = 0;
                    for (double x : lms) mean += x;
                    mean /= std::max<size_t>(1, lms.size());
                    std::printf("  misses %d per layer, %s, threads %2d: layer mean %.3f ms, p50 %.3f, p99 %.3f; %.2f GB/s\n", mi,
                                pk > 0 ? (std::to_string(pk) + " KB pieces").c_str() : "whole slices", nt, mean, pct(lms, 0.5), pct(lms, 0.99),
                                bytes / dt / 1e9);
                    char b[256];
                    std::snprintf(b, sizeof b, "%s{\"threads\": %d, \"misses\": %d, \"piece_kb\": %d, \"layer_mean_ms\": %.4f, \"layer_p50_ms\": %.4f, \"GBps\": %.4f}",
                                  f2 ? "" : ", ", nt, mi, pk, mean, pct(lms, 0.5), bytes / dt / 1e9);
                    js += b;
                    f2 = false;
                }
        js += "]";
    }
    // full sweep with large reads, max thread count
    if (!has_flag(argc, argv, "--no-sweep")) {
        int nt = *std::max_element(thr.begin(), thr.end());
        IOPool pool(f.shard_paths(), nt, !cached);
        const uint64_t chunk = 8ull << 20;
        void* big = nullptr;
        QE_CHECK(posix_memalign(&big, 16384, (size_t)(chunk * nt)) == 0, "alloc");
        uint64_t bytes = 0;
        double t0 = now_sec();
        std::vector<ReadReq> reqs;
        auto flush = [&]() { bytes += pool.read_all(reqs); reqs.clear(); };
        for (auto& l : m.moe)
            for (auto& et : l.tensors)
                for (uint64_t o = 0; o < et.t->nbytes; o += chunk) {
                    uint64_t n = std::min(chunk, et.t->nbytes - o);
                    reqs.push_back({et.t->file_offset + o, n, (uint8_t*)big + chunk * reqs.size()});
                    if ((int)reqs.size() == nt) flush();
                }
        flush();
        double dt = now_sec() - t0;
        std::printf("  sweep of all expert bytes (%s, 8 MiB reads, %d threads): %.2f GB/s, %.2f s\n",
                    human_bytes((double)bytes).c_str(), nt, bytes / dt / 1e9, dt);
        char b[256];
        std::snprintf(b, sizeof b, ", \"sweep\": {\"threads\": %d, \"bytes\": %llu, \"GBps\": %.4f, \"seconds\": %.3f}", nt,
                      (unsigned long long)bytes, bytes / dt / 1e9, dt);
        js += b;
        std::free(big);
    }
    js += "}";
    std::free(dst);
    if (!json_path.empty()) {
        FILE* jf = std::fopen(json_path.c_str(), "w");
        if (jf) { std::fputs(js.c_str(), jf); std::fputs("\n", jf); std::fclose(jf); }
    }
    return 0;
}

static int cmd_tokenize(int argc, char** argv) {
    GGUFFile f;
    std::string err;
    if (!f.open(argv[2], &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    Tokenizer tk;
    if (!tk.load(f, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    bool special = true, pieces = false;
    std::string text;
    bool have = false;
    for (int i = 3; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--no-special")) special = false;
        else if (!std::strcmp(argv[i], "--pieces")) pieces = true;
        else if (!std::strcmp(argv[i], "-")) { text.assign(std::istreambuf_iterator<char>(std::cin), {}); have = true; }
        else { text = argv[i]; have = true; }
    }
    if (!have) text.assign(std::istreambuf_iterator<char>(std::cin), {});
    if (pieces) {
        for (auto& p : tk.pretokenize(text)) std::printf("[%s]\n", p.c_str());
        return 0;
    }
    auto ids = tk.encode(text, special);
    std::printf("[");
    for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
    std::printf("]\n");
    return 0;
}

static int cmd_detokenize(int argc, char** argv) {
    GGUFFile f;
    std::string err;
    if (!f.open(argv[2], &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    Tokenizer tk;
    if (!tk.load(f, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::vector<int32_t> ids;
    for (int i = 3; i < argc; ++i) ids.push_back(std::atoi(argv[i]));
    std::string s = tk.decode(ids);
    std::fwrite(s.data(), 1, s.size(), stdout);
    return 0;
}

static int cmd_arch(int argc, char** argv) {
    GGUFFile f;
    std::string err;
    if (!f.open(argv[2], &err)) { std::fprintf(stderr, "qe: %s\n", err.c_str()); return 1; }
    TensorMap m;
    if (!load_tensor_map(arg_after(argc, argv, "--map", ""), &m, &err)) { std::fprintf(stderr, "qe: %s\n", err.c_str()); return 1; }
    ArchConfig a;
    if (!a.load(f, m, &err)) { std::fprintf(stderr, "qe: %s\n", err.c_str()); return 1; }
    std::printf("%s", a.summary().c_str());
    return a.unmapped.empty() ? 0 : 2;
}

// Model construction shared by `run` and `ppl` (same flags).
static bool load_cli_model(int argc, char** argv, std::unique_ptr<Device>& dev, std::unique_ptr<CpuModel>& model,
                           CpuOptions* out_opts, bool allow_spec) {
    CpuOptions o;
    o.threads = std::atoi(arg_after(argc, argv, "--threads", "0").c_str());
    o.kv_q8 = !has_flag(argc, argv, "--f32-kv");
    o.map_path = arg_after(argc, argv, "--map", "");
    o.allow_unmapped = has_flag(argc, argv, "--allow-unmapped");
    {   // --expert-cache-gb G | auto (default: auto on the device path, mmap on the CPU reference)
        const bool dev_path = has_flag(argc, argv, "--gpu") || has_flag(argc, argv, "--gpu-shim");
        const std::string ec = arg_after(argc, argv, "--expert-cache-gb", dev_path ? "auto" : "0");
        o.expert_cache_gb = ec == "auto" ? -1.0 : std::atof(ec.c_str());
        o.mem_budget_gb = std::atof(arg_after(argc, argv, "--mem-budget-gb", "10").c_str());
    }
    o.prefetch = !has_flag(argc, argv, "--no-prefetch");
    o.page_cache = !has_flag(argc, argv, "--no-page-cache");
    o.io_threads = std::atoi(arg_after(argc, argv, "--io-threads", "8").c_str());
    o.io_piece_kb = std::atoi(arg_after(argc, argv, "--io-piece-kb", "512").c_str());
    o.prefetch_k = std::atoi(arg_after(argc, argv, "--prefetch-k", "4").c_str());
    o.prefetch2 = std::atoi(arg_after(argc, argv, "--prefetch2", "0").c_str());
    o.prefetch_p = (float)std::atof(arg_after(argc, argv, "--prefetch-p", "0").c_str());
    o.spec_keep = std::atoi(arg_after(argc, argv, "--spec-keep", "1").c_str());
    o.cache_classes = std::atoi(arg_after(argc, argv, "--cache-classes", "3").c_str());
    o.prefetch_queue = std::atoi(arg_after(argc, argv, "--prefetch-queue", "2").c_str());
    o.prefill_demote = !has_flag(argc, argv, "--no-prefill-demote");
    o.tail_warm = std::atoi(arg_after(argc, argv, "--tail-warm", "32").c_str());
    o.tail_min = std::atoi(arg_after(argc, argv, "--tail-min", "2048").c_str());
    o.idle_advise_mb = std::atoi(arg_after(argc, argv, "--idle-advise-mb", "0").c_str());
    o.tail_tokens = std::atoi(arg_after(argc, argv, "--tail-tokens", "4096").c_str());
    o.prompt_stream = std::atoi(arg_after(argc, argv, "--prompt-stream", "1").c_str());
    o.n_ctx = std::atoi(arg_after(argc, argv, "--ctx", "65536").c_str());
    // round 40: the model's sparse attention picker (--qsa 1), its reading variants and kept tokens
    o.qsa = std::atoi(arg_after(argc, argv, "--qsa", "0").c_str());
    o.qsa_var = std::atoi(arg_after(argc, argv, "--qsa-var", "0").c_str());
    o.qsa_topk = std::atoi(arg_after(argc, argv, "--qsa-topk", "0").c_str());
    // --spec K: prompt-lookup drafts verified in one pass (greedy output unchanged); off with --logits,
    // which needs the logits of every step
    o.spec_k = !allow_spec ? 0 : arg_after(argc, argv, "--logits", "").empty() ? std::atoi(arg_after(argc, argv, "--spec", "0").c_str()) : 0;
    std::string err;
    // --gpu: Metal; --gpu-shim: the same kernels on CPU threads (tests; build/qe-shim only)
    const bool use_gpu = has_flag(argc, argv, "--gpu"), use_shim = has_flag(argc, argv, "--gpu-shim");
    if (use_gpu || use_shim) {
        dev.reset(use_shim ? make_shim_device() : make_metal_device(&err));
        if (!dev) { std::fprintf(stderr, "qe: no device (%s)\n", use_shim ? "this binary has no shim device; use build/qe-shim" : err.c_str()); return false; }
        GpuOptions go;
        go.attn_chunk = std::atoi(arg_after(argc, argv, "--attn-chunk", "64").c_str());
        go.fast_iq4xs = !has_flag(argc, argv, "--no-fast-iq4xs");
        go.gemv_sg = std::atoi(arg_after(argc, argv, "--gemv-sg", use_shim ? "1" : "4").c_str());
        go.prefill_chunk = std::atoi(arg_after(argc, argv, "--prefill-chunk", "1024").c_str());
        go.seq_kernels = !has_flag(argc, argv, "--no-seq-kernels");
        go.dev_gr = !has_flag(argc, argv, "--host-gr");
        dev->commit_every = std::atoi(arg_after(argc, argv, "--commit-every", "48").c_str());
        dev->concurrent = has_flag(argc, argv, "--concurrent");
        go.fast_q6k = !has_flag(argc, argv, "--no-fast-q6k");
        go.overlap_io = !has_flag(argc, argv, "--no-overlap-io");
        go.prefill_ahead = std::atoi(arg_after(argc, argv, "--prefill-ahead", "1").c_str());
        go.prefill_guess = std::atoi(arg_after(argc, argv, "--prefill-guess", "1").c_str());
        go.prefill_spin = std::atoi(arg_after(argc, argv, "--prefill-spin", "512").c_str());
        go.tail_merge = std::atoi(arg_after(argc, argv, "--tail-merge", "512").c_str());
        go.prefill_overlap = std::atoi(arg_after(argc, argv, "--prefill-overlap", "1").c_str());
        go.gr_upmix = std::atoi(arg_after(argc, argv, "--gr-upmix", "0").c_str());
        go.pair_gemv = std::atoi(arg_after(argc, argv, "--pair-gemv", "0").c_str());
        go.dn_fuse = std::atoi(arg_after(argc, argv, "--dn-fuse", "0").c_str());
        go.prefill_bridge = std::atoi(arg_after(argc, argv, "--prefill-bridge", "0").c_str());
        go.gemv1_rows = std::atoi(arg_after(argc, argv, "--gemv1-rows", "4096").c_str());
        go.flash_attn = !has_flag(argc, argv, "--no-flash-attn");
        go.flash_chunk = std::atoi(arg_after(argc, argv, "--flash-chunk", "2048").c_str());
        go.fuse_gr = !has_flag(argc, argv, "--no-fuse-gr");
        if (has_flag(argc, argv, "--event-moe")) go.event_moe = true;
        go.pipe_moe = std::atoi(arg_after(argc, argv, "--pipe-moe", "0").c_str());
        go.tensor_gemm2 = std::atoi(arg_after(argc, argv, "--tensor-gemm2", "0").c_str());
        go.eg_parallel = std::atoi(arg_after(argc, argv, "--eg-parallel", "1").c_str());
        go.eg_readers = std::atoi(arg_after(argc, argv, "--eg-readers", "32").c_str());
        go.attm = std::atoi(arg_after(argc, argv, "--attm", "0").c_str());
        go.sync_mode = std::atoi(arg_after(argc, argv, "--sync-mode", "2").c_str());
        go.release_ws = has_flag(argc, argv, "--release-ws");
        go.super_chunk = std::atoi(arg_after(argc, argv, "--super-chunk", "8192").c_str());
        go.mma_decode = !has_flag(argc, argv, "--no-mma-decode");
        go.dec_splits = std::atoi(arg_after(argc, argv, "--dec-splits", "256").c_str());
        go.dec_kernel = std::atoi(arg_after(argc, argv, "--dec-kernel", "11").c_str());
        go.few_gemm = !has_flag(argc, argv, "--no-few-gemm");
        go.wide_norm = !has_flag(argc, argv, "--no-wide-norm");
        go.moe_span = std::atoi(arg_after(argc, argv, "--moe-span", "4096").c_str());
        go.fast_q8 = !has_flag(argc, argv, "--no-fast-q8");
        go.gemv1_split = has_flag(argc, argv, "--gemv1-split");
        go.router_bf16 = !has_flag(argc, argv, "--no-router-bf16");
        go.tile_shape = std::atoi(arg_after(argc, argv, "--tile-shape", "0").c_str());
        go.dn_reg = !has_flag(argc, argv, "--no-dn-reg");
        go.mma_attn = std::atoi(arg_after(argc, argv, "--mma-attn", "8").c_str());
        go.tile_gemm = !has_flag(argc, argv, "--no-tile-gemm");
        go.tensor_gemm = !has_flag(argc, argv, "--no-tensor-gemm");
        go.tensor_gemm_min = std::atoi(arg_after(argc, argv, "--tensor-gemm-min", "32").c_str());
        go.tensor_attn = !has_flag(argc, argv, "--no-tensor-attn");
        go.attn_tgs = std::atoi(arg_after(argc, argv, "--attn-tgs", "256").c_str());
        auto* g = new GpuModel();
        model.reset(g);
        if (!g->load_gpu(argv[2], o, go, dev.get(), &err)) { std::fprintf(stderr, "qe: %s\n", err.c_str()); return false; }
    } else {
        model.reset(new CpuModel());
        if (!model->load(argv[2], o, &err)) { std::fprintf(stderr, "qe: %s\n", err.c_str()); return false; }
    }
    *out_opts = o;
    return true;
}

static int cmd_run(int argc, char** argv) {
    CpuOptions o;
    std::unique_ptr<Device> dev;
    std::unique_ptr<CpuModel> model;
    if (!load_cli_model(argc, argv, dev, model, &o, true)) return 1;
    const bool use_gpu = has_flag(argc, argv, "--gpu"), use_shim = has_flag(argc, argv, "--gpu-shim");
    CpuModel& M = *model;
    std::vector<int32_t> ids;
    std::string idstr = arg_after(argc, argv, "--ids", "");
    {   // --ids-file F: prompt token ids from a file (any separators, for prompts too long for argv)
        const std::string idf = arg_after(argc, argv, "--ids-file", "");
        if (idstr.empty() && !idf.empty()) {
            FILE* f = std::fopen(idf.c_str(), "rb");
            if (!f) { std::fprintf(stderr, "qe: cannot read %s\n", idf.c_str()); return 1; }
            std::string num;
            for (int ch; (ch = std::fgetc(f)) != EOF;) {
                if (ch >= '0' && ch <= '9') { num += (char)ch; continue; }
                if (!num.empty()) { idstr += idstr.empty() ? num : "," + num; num.clear(); }
            }
            if (!num.empty()) idstr += idstr.empty() ? num : "," + num;
            std::fclose(f);
        }
    }
    if (!idstr.empty()) {
        for (size_t p = 0; p < idstr.size();) {
            size_t q = idstr.find(',', p);
            if (q == std::string::npos) q = idstr.size();
            ids.push_back(std::atoi(idstr.substr(p, q - p).c_str()));
            p = q + 1;
        }
    } else {
        ids = M.tokenize(arg_after(argc, argv, "-p", "Hello"));
    }
    const int n = std::atoi(arg_after(argc, argv, "-n", "32").c_str());
    // --force-file F (round 43): decode feeds these tokens in order instead of its own choice
    // (teacher forcing), so decode speed is timed on real text; out still records the greedy choice
    std::vector<int32_t> forced;
    {
        const std::string ff = arg_after(argc, argv, "--force-file", "");
        if (!ff.empty()) {
            FILE* f = std::fopen(ff.c_str(), "r");
            if (!f) { std::fprintf(stderr, "qe: cannot open %s\n", ff.c_str()); return 1; }
            long v;
            while (std::fscanf(f, " %ld ,", &v) == 1) forced.push_back((int32_t)v);
            std::fclose(f);
        }
    }
    // --fake-past N: start as if N tokens were already in context (random KV), to time decode at depth
    const int fake = std::atoi(arg_after(argc, argv, "--fake-past", "0").c_str());
    if (fake > 0) {
        const int32_t ft = ids.empty() ? 0 : ids[0];
        if (!M.fake_past(fake, ft)) { std::fprintf(stderr, "qe: --fake-past needs --gpu and N below --ctx\n"); return 1; }
        ids.insert(ids.begin(), (size_t)fake, ft);
    }
    M.trace_routing = has_flag(argc, argv, "--trace");
    M.trace_prompt = has_flag(argc, argv, "--trace-prompt");  // round 46: --trace alone records decode tokens only
    {   // --draft-oracle ids: drafts come from this list by position (tests of the verify logic)
        const std::string dor = arg_after(argc, argv, "--draft-oracle", "");
        for (size_t p = 0; p < dor.size();) {
            size_t q = dor.find(',', p);
            if (q == std::string::npos) q = dor.size();
            M.draft_oracle.push_back(std::atoi(dor.substr(p, q - p).c_str()));
            p = q + 1;
        }
        // round 45: --draft-oracle-file F holds the ids from the first prompt token on (prompt then
        // the greedy reply); a fake past is put in front so positions line up. --oracle-acc A keeps
        // about A of the drafts right (the rest are changed by one id), to time a draft source of
        // that quality
        const std::string dof = arg_after(argc, argv, "--draft-oracle-file", "");
        if (!dof.empty()) {
            FILE* f = std::fopen(dof.c_str(), "r");
            if (!f) { std::fprintf(stderr, "qe: cannot open %s\n", dof.c_str()); return 1; }
            M.draft_oracle.assign((size_t)std::max(0, fake), fake > 0 ? ids[0] : 0);
            long v;
            while (std::fscanf(f, " %ld ,", &v) == 1) M.draft_oracle.push_back((int32_t)v);
            std::fclose(f);
            const double acc = std::atof(arg_after(argc, argv, "--oracle-acc", "1").c_str());
            const int nv = M.arch().n_vocab;
            for (size_t j = (size_t)std::max(0, fake); j < M.draft_oracle.size(); ++j) {
                const uint64_t h = (uint64_t)j * 0x9E3779B97F4A7C15ull;
                if ((double)((h >> 40) % 10000) / 10000.0 >= acc) M.draft_oracle[j] = (M.draft_oracle[j] + 1) % std::max(1, nv);
            }
        }
    }
    std::string lp = arg_after(argc, argv, "--logits", "");
    FILE* lf = lp.empty() ? nullptr : std::fopen(lp.c_str(), "wb");
    // --live FILE: append each generated token's text as soon as it exists (watch with tail -f)
    const std::string livep = arg_after(argc, argv, "--live", "");
    FILE* live = livep.empty() ? nullptr : std::fopen(livep.c_str(), "ab");
    if (live) {
        const std::string hdr = arg_after(argc, argv, "--live-title", "");
        std::fprintf(live, "\n===== %s =====\n", hdr.empty() ? "generation" : hdr.c_str());
        std::fflush(live);
    }
    auto parse_ids = [](const std::string& s) {
        std::vector<int32_t> v;
        for (size_t p = 0; p < s.size();) {
            size_t q = s.find(',', p);
            if (q == std::string::npos) q = s.size();
            v.push_back(std::atoi(s.substr(p, q - p).c_str()));
            p = q + 1;
        }
        return v;
    };
    // one generation: prefill (reusing whatever prefix the state already holds), then greedy decode
    // where decode time goes (device runs only): GPU execution, host blocked on the device, host
    // blocked on expert reads, and the rest (host work between device steps)
    Device* D = dev.get();
    GpuModel* G = (use_gpu || use_shim) ? (GpuModel*)&M : nullptr;
    const bool prof_k = has_flag(argc, argv, "--profile-kernels");
    const bool prof_p = has_flag(argc, argv, "--profile-prefill");
    struct Tm { double gpu = 0, wait = 0, io = 0, gap = 0; uint64_t syncs = 0, launches = 0, bufs = 0; } tm_dec, tm_pre;
    std::map<std::string, std::pair<double, uint64_t>> prefill_kernels;
    auto tm_now = [&]() {
        Tm t;
        if (D) { t.gpu = D->gpu_s; t.wait = D->wait_s; t.launches = D->launches_total; t.gap = D->gap_s; t.bufs = D->bufs_done; }
        if (G) { t.io = G->io_s; t.syncs = G->syncs; }
        return t;
    };
    std::vector<float> gaps;
    double ngram_pre = 0;
    // round 41: memory-pressure counters of the whole machine (pages swapped out, compressed and
    // decompressed), to tell slow expert reads from the OS paging during decode
    struct Vm { uint64_t swapouts = 0, compressions = 0, decompressions = 0, pageouts = 0; };
    auto vm_now = []() {
        Vm v;
#ifdef __APPLE__
        vm_statistics64_data_t s;
        mach_msg_type_number_t c = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&s, &c) == KERN_SUCCESS) {
            v.swapouts = s.swapouts; v.compressions = s.compressions; v.decompressions = s.decompressions; v.pageouts = s.pageouts;
        }
#endif
        return v;
    };
    Vm vm_pre, vm_dec;
    std::string win_json;  // decode in windows of 32 tokens: ms, device busy, expert reads, misses per token
    auto generate = [&](const std::vector<int32_t>& prompt, std::vector<int32_t>& out, PrefillStats& ps, double& tp, double& td) {
        if (D && prof_p) { D->per_kernel = true; D->kernel_s.clear(); }
        const Tm p0 = tm_now();
        double t0 = now_sec();
        const double eg0 = M.ngram_s();
        const Vm v0 = vm_now();
        ps = M.prefill(prompt);
        double t1 = now_sec();
        const Vm v1 = vm_now();
        vm_pre = Vm{v1.swapouts - v0.swapouts, v1.compressions - v0.compressions, v1.decompressions - v0.decompressions, v1.pageouts - v0.pageouts};
        ngram_pre = M.ngram_s() - eg0;
        const Tm p1 = tm_now();
        tm_pre.gpu = p1.gpu - p0.gpu; tm_pre.wait = p1.wait - p0.wait; tm_pre.io = p1.io - p0.io;
        tm_pre.syncs = p1.syncs - p0.syncs; tm_pre.launches = p1.launches - p0.launches; tm_pre.gap = p1.gap - p0.gap; tm_pre.bufs = p1.bufs - p0.bufs;
        if (D && prof_p) { prefill_kernels = D->kernel_s; D->per_kernel = false; }
        if (D && prof_k) { D->per_kernel = true; D->kernel_s.clear(); }
        const Tm a = tm_now();
        SampleParams sp;
        out.clear();
        gaps.clear();
        win_json.clear();
        Tm wa = a;
        double wt = now_sec();
        uint64_t wmiss = M.stats.expert_misses, wpf = M.cache_prefetch_hits();
        int wn = 0;
        for (int i = 0; i < n; ++i) {
            if (lf) std::fwrite(M.logits().data(), 4, M.logits().size(), lf);
            {   // top-1 minus top-2 logit: a small gap is a near-tie that rounding can flip
                const std::vector<float>& lg = M.logits();
                float a = -INFINITY, b = -INFINITY;
                for (float x : lg) { if (x > a) { b = a; a = x; } else if (x > b) b = x; }
                gaps.push_back(a - b);
            }
            int32_t t = M.sample(sp);
            out.push_back(t);
            if (live) {
                const std::string piece = M.tokenizer().decode(std::vector<int32_t>{t});
                std::fwrite(piece.data(), 1, piece.size(), live);
                std::fflush(live);
            }
            if (forced.empty() && M.is_eog(t)) break;
            // tokens still to be fed after this one; round 46: forced text may take drafts too (a draft
            // stays only if the forced token equals it, so the state always follows the forced text)
            M.spec_room = n - i - 2;
            if (i + 1 < n) {
                M.feed(forced.empty() ? t : forced[(size_t)i % forced.size()]);
                if (D && ++wn == 32) {
                    const Tm wb = tm_now();
                    const double tn = now_sec();
                    char b[192];
                    std::snprintf(b, sizeof b, "%s[%.2f,%.2f,%.2f,%.2f,%.2f]", win_json.empty() ? "" : ",", (tn - wt) * 1e3 / wn,
                                  (wb.gpu - wa.gpu) * 1e3 / wn, (wb.io - wa.io) * 1e3 / wn, double(M.stats.expert_misses - wmiss) / wn,
                                  double(M.cache_prefetch_hits() - wpf) / wn);
                    win_json += b;
                    wa = wb; wt = tn; wmiss = M.stats.expert_misses; wpf = M.cache_prefetch_hits(); wn = 0;
                }
            }
        }
        const Vm v2 = vm_now();
        vm_dec = Vm{v2.swapouts - v1.swapouts, v2.compressions - v1.compressions, v2.decompressions - v1.decompressions, v2.pageouts - v1.pageouts};
        tp = t1 - t0;
        td = now_sec() - t1;
        if (D) D->per_kernel = false;
        const Tm b = tm_now();
        tm_dec.gpu = b.gpu - a.gpu; tm_dec.wait = b.wait - a.wait; tm_dec.io = b.io - a.io;
        tm_dec.syncs = b.syncs - a.syncs; tm_dec.launches = b.launches - a.launches; tm_dec.gap = b.gap - a.gap; tm_dec.bufs = b.bufs - a.bufs;
    };
    std::vector<int32_t> out;
    PrefillStats ps;
    double tpf = 0, tdc = 0;
    generate(ids, out, ps, tpf, tdc);
    const std::vector<float> gaps_first = gaps;
    const std::string win_first = win_json;
    const Vm vmd_first = vm_dec;
    std::printf("[");
    for (size_t i = 0; i < out.size(); ++i) std::printf("%s%d", i ? "," : "", out[i]);
    std::printf("]\n");
    std::string text;
    for (int32_t t : out) text += M.token_text(t);
    std::fprintf(stderr, "text: %s\n", text.c_str());
    const double pf = (ps.prompt_tokens - ps.reused_tokens) / std::max(1e-9, tpf), dc = (out.size() > 1 ? (out.size() - 1) / std::max(1e-9, tdc) : 0);
    std::fprintf(stderr, "prefill %d tok (reused %d) in %.2fs (%.1f t/s), decode %zu tok (%.2f t/s), expert hits %llu misses %llu\n",
                 ps.prompt_tokens - ps.reused_tokens, ps.reused_tokens, tpf, pf, out.size(), dc, (unsigned long long)M.stats.expert_hits,
                 (unsigned long long)M.stats.expert_misses);
    auto print_prefill = [&](const PrefillStats& ps, double tpf) {
    if (D && ps.prompt_tokens - ps.reused_tokens > 0) {
        const double np = ps.prompt_tokens - ps.reused_tokens;
        std::fprintf(stderr,
                     "prefill time: %.2f s = blocked on device %.2f (device busy %.2f) + blocked on expert reads %.2f + other host work %.2f; "
                     "%.1f launches and %.2f syncs per prompt token; n-gram rows %.2f s of the host work%s\n",
                     tpf, tm_pre.wait, tm_pre.gpu, tm_pre.io, tpf - tm_pre.wait - tm_pre.io, tm_pre.launches / np, tm_pre.syncs / np, ngram_pre,
                     prof_p ? " (profile mode: one command buffer per kernel)" : "");
        std::fprintf(stderr, "prefill device start-up gaps: %.3f s over %llu command buffers (%.3f ms each)\n", tm_pre.gap,
                     (unsigned long long)tm_pre.bufs, tm_pre.bufs ? tm_pre.gap * 1e3 / (double)tm_pre.bufs : 0.0);
        if (prof_p && !prefill_kernels.empty()) {
            std::vector<std::pair<double, std::string>> ks;
            double tot = 0;
            for (auto& kv : prefill_kernels) { ks.push_back({kv.second.first, kv.first}); tot += kv.second.first; }
            std::sort(ks.rbegin(), ks.rend());
            std::fprintf(stderr, "device time by kernel during prefill (ms per 1000 prompt tokens, share, launches):\n");
            for (auto& k : ks)
                std::fprintf(stderr, "  %-28s %9.2f  %5.1f%%  %8llu\n", k.second.c_str(), k.first * 1e6 / np, 100 * k.first / std::max(1e-12, tot),
                             (unsigned long long)prefill_kernels[k.second].second);
            std::fprintf(stderr, "  %-28s %9.2f\n", "total", tot * 1e6 / np);
        }
    }
    };
    print_prefill(ps, tpf);
    const double ntok = std::max<double>(1, (double)out.size() - 1);
    double dms_tok = 0, gms_tok = 0, wms_tok = 0, ioms_tok = 0, hms_tok = 0, launch_tok = 0, sync_tok = 0;
    if (D && out.size() > 1) {
        dms_tok = tdc * 1e3 / ntok;
        gms_tok = tm_dec.gpu * 1e3 / ntok;
        wms_tok = tm_dec.wait * 1e3 / ntok;
        ioms_tok = tm_dec.io * 1e3 / ntok;
        hms_tok = dms_tok - wms_tok - ioms_tok;
        launch_tok = tm_dec.launches / ntok;
        sync_tok = tm_dec.syncs / ntok;
        std::fprintf(stderr,
                     "decode time per token: %.2f ms = blocked on device %.2f (device busy %.2f, so %.2f is round-trip gaps) + "
                     "blocked on expert reads %.2f + other host work %.2f; %.1f kernel launches, %.1f syncs per token%s\n",
                     dms_tok, wms_tok, gms_tok, wms_tok - gms_tok, ioms_tok, hms_tok, launch_tok, sync_tok,
                     prof_k ? " (profile mode: one command buffer per kernel, so the totals are slower than normal)" : "");
        std::fprintf(stderr, "decode device start-up gaps: %.2f ms per token over %.1f command buffers per token\n", tm_dec.gap * 1e3 / ntok,
                     (double)tm_dec.bufs / ntok);
        std::fprintf(stderr, "decode windows of 32 tokens [ms, device busy ms, expert read ms, misses per token, guessed reads used per token]: [%s]\n", win_json.c_str());
        std::fprintf(stderr, "machine paging: prompt swapouts %llu, compressions %llu, decompressions %llu, pageouts %llu; "
                     "decode swapouts %llu, compressions %llu, decompressions %llu, pageouts %llu\n",
                     (unsigned long long)vm_pre.swapouts, (unsigned long long)vm_pre.compressions, (unsigned long long)vm_pre.decompressions,
                     (unsigned long long)vm_pre.pageouts, (unsigned long long)vm_dec.swapouts, (unsigned long long)vm_dec.compressions,
                     (unsigned long long)vm_dec.decompressions, (unsigned long long)vm_dec.pageouts);
        {   // round 55: would a slot miss now come from memory (the OS file cache) or from the SSD?
            uint64_t miss = 0, cached = 0;
            M.file_cache_report(&miss, &cached);
            if (miss) std::fprintf(stderr, "after decode: experts not in a slot %.0f MB, of which the OS file cache holds %.0f MB (%.0f%%)\n",
                                   miss / 1048576.0, cached / 1048576.0, 100.0 * cached / miss);
        }
        if (prof_k && !D->kernel_s.empty()) {
            std::vector<std::pair<double, std::string>> ks;
            double tot = 0;
            for (auto& kv : D->kernel_s) { ks.push_back({kv.second.first, kv.first}); tot += kv.second.first; }
            std::sort(ks.rbegin(), ks.rend());
            std::fprintf(stderr, "device time by kernel during decode (ms per token, share, launches per token):\n");
            for (auto& k : ks)
                std::fprintf(stderr, "  %-28s %8.3f  %5.1f%%  %7.1f\n", k.second.c_str(), k.first * 1e3 / ntok, 100 * k.first / std::max(1e-12, tot),
                             D->kernel_s[k.second].second / ntok);
            std::fprintf(stderr, "  %-28s %8.3f\n", "total", tot * 1e3 / ntok);
        }
    }
    if (M.stats.spec_passes)
        std::fprintf(stderr, "speculative: %llu verify passes, %llu of %llu drafts accepted, %llu re-runs, %llu kept-state rewinds\n",
                     (unsigned long long)M.stats.spec_passes, (unsigned long long)M.stats.spec_accepted,
                     (unsigned long long)M.stats.spec_drafted, (unsigned long long)M.stats.spec_reruns, (unsigned long long)M.stats.spec_kept);
    const double rec_k = M.stats.pred_total ? (double)M.stats.pred_hit_k / M.stats.pred_total : 0;
    const double rec_k4 = M.stats.pred_total ? (double)M.stats.pred_hit_k12 / M.stats.pred_total : 0;
    const double rec2 = M.stats.pred2_total ? (double)M.stats.pred2_hit_k / M.stats.pred2_total : 0;
    if (M.stats.pred_total)
        std::fprintf(stderr, "next-layer expert prediction recall: %.3f with top-k guesses, %.3f with top-(k+4); two layers ahead %.3f; "
                             "guessed reads issued %llu, used %llu, skipped as unsure %llu\n", rec_k, rec_k4, rec2,
                     (unsigned long long)M.cache_prefetches(), (unsigned long long)M.cache_prefetch_hits(),
                     (unsigned long long)M.stats.guess_skipped);
    // optional follow-up prompts in the same process, to exercise prefix reuse (--ids2 a,b,c[;d,e,f])
    std::string ids2 = arg_after(argc, argv, "--ids2", "");
    for (size_t p = 0; !ids2.empty() && p < ids2.size();) {
        size_t q = ids2.find(';', p);
        if (q == std::string::npos) q = ids2.size();
        std::vector<int32_t> pr = parse_ids(ids2.substr(p, q - p)), o2;
        PrefillStats ps2;
        double a = 0, b = 0;
        generate(pr, o2, ps2, a, b);
        std::printf("[");
        for (size_t i = 0; i < o2.size(); ++i) std::printf("%s%d", i ? "," : "", o2[i]);
        std::printf("]\n");
        std::fprintf(stderr, "follow-up prompt %d tokens, reused %d\n", ps2.prompt_tokens, ps2.reused_tokens);
        p = q + 1;
    }
    // --follow-new N: an agent's next turn. The follow-up prompt is this prompt, the reply, then N
    // new tokens (taken from the start of the prompt); only the new part should need prefill.
    // A list (--follow-new 300,2000) runs one turn after another, each on top of the last.
    double f_ttft = 0, f_tps = 0;
    int f_reused = 0, f_run = 0;
    std::string f_json;
    if (fake == 0) {
        std::vector<int32_t> fp = ids, last_out = out;
        size_t src = 0;
        const double fpause = std::atof(arg_after(argc, argv, "--follow-pause", "0").c_str());
        for (int nn : parse_ids(arg_after(argc, argv, "--follow-new", ""))) {
            if (nn <= 0) continue;
            std::vector<int32_t> o2;
            fp.insert(fp.end(), last_out.begin(), last_out.end());
            for (int i = 0; i < nn; ++i) fp.push_back(ids[src++ % ids.size()]);
            if ((int)fp.size() + n > o.n_ctx) { std::fprintf(stderr, "follow-up turn: %zu tokens would pass the context, stopped\n", fp.size()); break; }
            PrefillStats ps2;
            double a = 0, b = 0;
            // round 55: --follow-pause S: the gap before the turn (a tool runs); the engine may use it
            if (fpause > 0) {
                M.idle_begin();
                std::this_thread::sleep_for(std::chrono::milliseconds((int)(fpause * 1000)));
                M.idle_end();
            }
            const double io0 = G ? G->io_s : 0.0;
            generate(fp, o2, ps2, a, b);
            const double f_io = G ? G->io_s - io0 : 0.0;  // waiting on expert reads, prompt and decode
            std::printf("[");
            for (size_t i = 0; i < o2.size(); ++i) std::printf("%s%d", i ? "," : "", o2[i]);
            std::printf("]\n");
            f_ttft = a; f_reused = ps2.reused_tokens; f_run = ps2.prompt_tokens - ps2.reused_tokens;
            f_tps = o2.size() > 1 ? (o2.size() - 1) / std::max(1e-9, b) : 0;
            std::fprintf(stderr, "follow-up turn: prompt %d tok, reused %d, ran %d, time to first token %.3fs, decode %.2f t/s\n",
                         ps2.prompt_tokens, f_reused, f_run, f_ttft, f_tps);
            print_prefill(ps2, a);
            char b2[200];
            std::snprintf(b2, sizeof b2, "%s{\"new\":%d,\"prompt\":%d,\"reused\":%d,\"ran\":%d,\"ttft_s\":%.4f,\"decode_tps\":%.3f,\"io_s\":%.3f}",
                          f_json.empty() ? "" : ",", nn, ps2.prompt_tokens, f_reused, f_run, f_ttft, f_tps, f_io);
            f_json += b2;
            last_out = o2;
        }
    }
    if (lf) std::fclose(lf);
    std::string jp = arg_after(argc, argv, "--json", "");
    if (!jp.empty()) {
        FILE* jf = std::fopen(jp.c_str(), "w");
        if (jf) {
            std::fprintf(jf, "{\"prompt\":[");
            for (size_t i = fake; i < ids.size(); ++i) std::fprintf(jf, "%s%d", i > (size_t)fake ? "," : "", ids[i]);
            std::fprintf(jf, "],\"output\":[");
            for (size_t i = 0; i < out.size(); ++i) std::fprintf(jf, "%s%d", i ? "," : "", out[i]);
            std::fprintf(jf, "],\"gaps\":[");
            for (size_t i = 0; i < gaps_first.size(); ++i) std::fprintf(jf, "%s%.4f", i ? "," : "", gaps_first[i]);
            int moe_layers = 0;
            for (auto& L : M.arch().layers) moe_layers += L.moe();
            struct rusage ru;
            getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
            const double rss_gb = ru.ru_maxrss / 1e9;  // bytes on macOS
#else
            const double rss_gb = ru.ru_maxrss * 1024.0 / 1e9;  // KiB on Linux
#endif
            std::fprintf(jf, "],\"prefill_tps\":%.3f,\"decode_tps\":%.3f,\"pred_recall_k\":%.4f,\"pred_recall_k4\":%.4f,"
                             "\"moe_layers\":%d,\"n_expert\":%d,\"topk\":%d,\"peak_rss_gb\":%.3f,\"backend\":\"%s\",\"syncs_per_token\":%.2f,"
                             "\"fake_past\":%d,\"prefill_tokens_run\":%d,\"prefill_seconds\":%.4f,\"decode_seconds\":%.4f,"
                             "\"spec_k\":%d,\"spec_passes\":%llu,\"spec_drafted\":%llu,\"spec_accepted\":%llu,\"spec_reruns\":%llu,\"spec_kept\":%llu,"
                             "\"decode_ms_per_token\":%.3f,\"device_wait_ms_per_token\":%.3f,\"device_busy_ms_per_token\":%.3f,"
                             "\"expert_io_ms_per_token\":%.3f,\"host_ms_per_token\":%.3f,\"launches_per_token\":%.1f,\"decode_syncs_per_token\":%.2f,"
                             "\"follow_ttft_s\":%.4f,\"follow_reused\":%d,\"follow_ran\":%d,\"follow_decode_tps\":%.3f,\"follow\":[%s],\"windows\":[%s],\"decode_swapouts\":%llu,\"decode_decompressions\":%llu,\"pred2_recall\":%.4f,\"guess_reads\":%llu,\"guess_used\":%llu,\"guess_skipped\":%llu}\n",
                         pf, dc, rec_k, rec_k4, moe_layers, M.arch().n_expert, M.arch().n_expert_used, rss_gb, M.name().c_str(),
                         use_gpu || use_shim ? (double)((GpuModel&)M).syncs / std::max<uint64_t>(1, M.stats.tokens) : 0.0,
                         fake, ps.prompt_tokens - ps.reused_tokens, tpf, tdc, o.spec_k, (unsigned long long)M.stats.spec_passes,
                         (unsigned long long)M.stats.spec_drafted, (unsigned long long)M.stats.spec_accepted,
                         (unsigned long long)M.stats.spec_reruns, (unsigned long long)M.stats.spec_kept, dms_tok, wms_tok, gms_tok, ioms_tok, hms_tok, launch_tok, sync_tok,
                         f_ttft, f_reused, f_run, f_tps, f_json.c_str(), win_first.c_str(), (unsigned long long)vmd_first.swapouts,
                         (unsigned long long)vmd_first.decompressions, rec2, (unsigned long long)M.cache_prefetches(),
                         (unsigned long long)M.cache_prefetch_hits(), (unsigned long long)M.stats.guess_skipped);
            std::fclose(jf);
        }
    }
    std::string tp = arg_after(argc, argv, "--trace", "");
    if (!tp.empty()) {
        FILE* tf = std::fopen(tp.c_str(), "w");
        if (tf) {
            for (auto& r : M.routing_trace) {
                for (size_t i = 0; i < r.size(); ++i) std::fprintf(tf, "%s%d", i ? " " : "", r[i]);
                std::fprintf(tf, "\n");
            }
            std::fclose(tf);
        }
    }
    return 0;
}

// ppl: teacher-forced negative log-likelihood of a text (or ids) under the model, token by token.
// Used to tell the variants of the open architecture details apart without a reference engine:
// the right reading of the weights gives low perplexity on plain English, wrong ones give noise.
static int cmd_ppl(int argc, char** argv) {
    CpuOptions o;
    std::unique_ptr<Device> dev;
    std::unique_ptr<CpuModel> model;
    if (!load_cli_model(argc, argv, dev, model, &o, false)) return 1;
    CpuModel& M = *model;
    std::vector<int32_t> ids;
    const std::string idstr = arg_after(argc, argv, "--ids", ""), file = arg_after(argc, argv, "--file", "");
    if (!idstr.empty()) {
        for (size_t p = 0; p < idstr.size();) {
            size_t q = idstr.find(',', p);
            if (q == std::string::npos) q = idstr.size();
            ids.push_back(std::atoi(idstr.substr(p, q - p).c_str()));
            p = q + 1;
        }
    } else {
        std::string text = arg_after(argc, argv, "-p", "");
        if (!file.empty()) {
            std::ifstream f(file);
            text.assign(std::istreambuf_iterator<char>(f), {});
        }
        ids = M.tokenize(text);
    }
    const int n = std::min<int>((int)ids.size(), std::atoi(arg_after(argc, argv, "-n", "128").c_str()));
    if (n < 2) { std::fprintf(stderr, "qe ppl: need at least 2 tokens\n"); return 1; }
    // --chunk C: score like a chunked perplexity tool (fresh state per chunk of C tokens, only the
    // second half of each chunk counted), so the number compares with a reference engine's.
    const int chunk = std::atoi(arg_after(argc, argv, "--chunk", "0").c_str());
    const std::string nll_out = arg_after(argc, argv, "--nll-out", "");
    // logits scaled by s before the softmax: if a scale other than 1 fits much better, something
    // near the output multiplies the hidden state by a wrong constant (diagnostic only)
    static const double scales[] = {0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0};
    const int NS = (int)(sizeof scales / sizeof scales[0]);
    std::vector<double> snll(NS, 0.0);
    std::vector<double> per;   // per scored token
    std::vector<int> perpos;   // its position in the sequence (or chunk)
    // --top-out f: per scored token "position target argmax top1-top2 nll", to compare two runs
    // (a kernel change flips a greedy choice only where the two best logits nearly tie)
    const std::string top_out = arg_after(argc, argv, "--top-out", "");
    struct Top { int pos, target, am; float gap; };
    std::vector<Top> tops;
    // --prefix P: the first P tokens run as one prompt (prompt kernels), the rest token by token
    // (decode kernels), and only the rest is scored: decode attention checked at depth P
    const int prefix = std::atoi(arg_after(argc, argv, "--prefix", "0").c_str());
    const double t0 = now_sec();
    int top1 = 0;
    auto score = [&](const std::vector<float>& lg, int target, int pos) {
        float mx = -INFINITY;
        int am = 0;
        for (size_t v = 0; v < lg.size(); ++v)
            if (lg[v] > mx) { mx = lg[v]; am = (int)v; }
        for (int si = 0; si < NS; ++si) {
            const double sc = scales[si];
            double se = 0;
            for (float x : lg) se += std::exp(sc * ((double)x - mx));
            const double l = std::log(se) + sc * ((double)mx - lg[target]);
            snll[si] += std::isfinite(l) ? l : 50.0;
            if (sc == 1.0) { per.push_back(std::isfinite(l) ? l : 50.0); perpos.push_back(pos); }
        }
        top1 += am == target;
        if (!top_out.empty()) {
            float b2 = -INFINITY;
            for (size_t v = 0; v < lg.size(); ++v) if ((int)v != am && lg[v] > b2) b2 = lg[v];
            tops.push_back({pos, target, am, mx - b2});
        }
    };
    if (chunk >= 4) {
        for (int c0 = 0; c0 + chunk <= n; c0 += chunk) {
            M.prefill({ids[c0]});  // a new first token: prefill starts from a fresh state
            for (int j = 1; j < chunk; ++j) {
                if (j > chunk / 2) score(M.logits(), ids[c0 + j], j - 1);
                if (j + 1 < chunk) M.feed(ids[c0 + j]);
            }
        }
        if (per.empty()) { std::fprintf(stderr, "qe ppl: --chunk %d needs at least %d tokens\n", chunk, chunk); return 1; }
    } else if (prefix >= 1) {
        if (prefix + 1 >= n) { std::fprintf(stderr, "qe ppl: --prefix %d needs more than %d tokens (have %d)\n", prefix, prefix + 1, n); return 1; }
        const double tp0 = now_sec();
        M.prefill(std::vector<int32_t>(ids.begin(), ids.begin() + prefix));
        std::fprintf(stderr, "ppl: prefix of %d tokens in %.2fs\n", prefix, now_sec() - tp0);
        for (int i = prefix; i < n; ++i) {
            score(M.logits(), ids[i], i - 1);
            if (i + 1 < n) M.feed(ids[i]);
        }
    } else {
        M.prefill({ids[0]});
        for (int i = 1; i < n; ++i) {
            score(M.logits(), ids[i], i - 1);
            if (i + 1 < n) M.feed(ids[i]);
        }
    }
    const int cnt = (int)per.size();
    const double mean = snll[3] / cnt;
    int best = 3;
    for (int si = 0; si < NS; ++si) if (snll[si] < snll[best]) best = si;
    // mean NLL by position bucket: a curve that rises with position points at state or rope errors
    static const int edges[] = {0, 16, 32, 64, 128, 256, 512, 1 << 30};
    std::string buckets;
    for (int e = 0; e + 1 < (int)(sizeof edges / sizeof edges[0]); ++e) {
        double sum = 0;
        int k = 0;
        for (int i = 0; i < cnt; ++i) if (perpos[i] >= edges[e] && perpos[i] < edges[e + 1]) { sum += per[i]; ++k; }
        if (!k) continue;
        char b[96];
        std::snprintf(b, sizeof b, "%s\"%d-%d\":%.4f", buckets.empty() ? "" : ",", edges[e], std::min(edges[e + 1], n) - 1, sum / k);
        buckets += b;
    }
    if (!top_out.empty()) {
        if (FILE* f = std::fopen(top_out.c_str(), "w")) {
            for (size_t i = 0; i < tops.size(); ++i)
                std::fprintf(f, "%d %d %d %.4f %.5f\n", tops[i].pos, tops[i].target, tops[i].am, tops[i].gap, per[i]);
            std::fclose(f);
        }
    }
    if (!nll_out.empty()) {
        if (FILE* f = std::fopen(nll_out.c_str(), "w")) {
            for (int i = 0; i < cnt; ++i) std::fprintf(f, "%d %.5f\n", perpos[i], per[i]);
            std::fclose(f);
        }
    }
    std::printf("{\"tokens\":%d,\"scored\":%d,\"mean_nll\":%.5f,\"ppl\":%.4f,\"top1\":%.4f,\"best_logit_scale\":%.2f,"
                "\"nll_at_best_scale\":%.5f,\"by_position\":{%s},\"chunk\":%d,\"prefix\":%d,\"seconds\":%.2f}\n",
                n, cnt, mean, std::exp(std::min(mean, 50.0)), (double)top1 / cnt, scales[best], snll[best] / cnt,
                buckets.c_str(), chunk, prefix, now_sec() - t0);
    return 0;
}

// MTP draft check: run the text token by token; after each position p, every MTP variant drafts the
// token after text[p+1] from the streams of p. A variant's agreement with the model's own next
// greedy choice is the acceptance rate it would give in speculative decoding.
static int cmd_mtp_test(int argc, char** argv) {
    CpuOptions o;
    std::unique_ptr<Device> dev;
    std::unique_ptr<CpuModel> model;
    if (!load_cli_model(argc, argv, dev, model, &o, false)) return 1;
    CpuModel& M = *model;
    M.keep_streams = true;
    if (!M.mtp_ok()) { std::printf("{\"mtp\":\"no MTP block with nextn tensors and gated residual streams\"}\n"); return 1; }
    std::string text = arg_after(argc, argv, "-p", "");
    const std::string file = arg_after(argc, argv, "--file", "");
    if (!file.empty()) { std::ifstream f(file); text.assign(std::istreambuf_iterator<char>(f), {}); }
    std::vector<int32_t> ids = M.tokenize(text);
    const int n = std::min<int>((int)ids.size(), std::atoi(arg_after(argc, argv, "-n", "96").c_str()));
    if (n < 4) { std::fprintf(stderr, "qe mtp-test: need at least 4 tokens\n"); return 1; }
    std::vector<CpuModel::MtpVariant> vs = CpuModel::mtp_variants();
    const std::string only = arg_after(argc, argv, "--variant", "");
    std::vector<int> agree(vs.size(), 0), text_hit(vs.size(), 0);
    // vocabulary cuts: the draft's choice among the first N token ids only (a smaller draft head;
    // low ids are early merges, so roughly the frequent tokens). Scored against the model's choice.
    std::vector<int> cuts;
    {
        std::stringstream ss(arg_after(argc, argv, "--vocab-cuts", "16384,32768,65536"));
        std::string t;
        while (std::getline(ss, t, ',')) if (std::atoi(t.c_str()) > 0) cuts.push_back(std::atoi(t.c_str()));
    }
    std::vector<std::vector<int32_t>> cut_draft(vs.size() * cuts.size(), std::vector<int32_t>((size_t)n, -1));
    std::vector<std::vector<int32_t>> drafts(vs.size(), std::vector<int32_t>((size_t)n, -1));
    std::vector<int32_t> am((size_t)n, -1);  // model's greedy choice after position p
    const double t0 = now_sec();
    M.prefill({ids[0]});
    for (int p = 0; p + 1 < n; ++p) {
        const std::vector<float>& lg = M.logits();
        am[(size_t)p] = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
        for (size_t v = 0; v < vs.size(); ++v) {
            if (!only.empty() && CpuModel::mtp_name(vs[v]) != only) continue;
            drafts[v][(size_t)p] = M.mtp_draft(vs[v], (int)v, ids[(size_t)p + 1], p, p);
            for (size_t ci = 0; ci < cuts.size(); ++ci) {
                const size_t N = std::min(M.mtp_logits.size(), (size_t)cuts[ci]);
                cut_draft[v * cuts.size() + ci][(size_t)p] =
                    (int32_t)(std::max_element(M.mtp_logits.begin(), M.mtp_logits.begin() + (long)N) - M.mtp_logits.begin());
            }
        }
        if (p + 2 < n) M.feed(ids[(size_t)p + 1]);
    }
    int best = -1;
    std::string rows;
    const int scored = n - 2;  // draft at p predicts position p+2: compare with am[p+1]
    for (size_t v = 0; v < vs.size(); ++v) {
        if (drafts[v][0] < 0) continue;
        for (int p = 0; p < scored; ++p) {
            agree[v] += drafts[v][(size_t)p] == am[(size_t)p + 1];
            text_hit[v] += drafts[v][(size_t)p] == ids[(size_t)p + 2];
        }
        if (best < 0 || agree[v] > agree[(size_t)best]) best = (int)v;
        std::string cs;
        for (size_t ci = 0; ci < cuts.size(); ++ci) {
            int a = 0, inm = 0;
            for (int p = 0; p < scored; ++p) {
                a += cut_draft[v * cuts.size() + ci][(size_t)p] == am[(size_t)p + 1];
                inm += am[(size_t)p + 1] < cuts[ci];
            }
            char cb[96];
            std::snprintf(cb, sizeof cb, "%s{\"n\":%d,\"agree\":%.4f,\"model_in_cut\":%.4f}", cs.empty() ? "" : ",", cuts[ci],
                          (double)a / scored, (double)inm / scored);
            cs += cb;
        }
        char b[200];
        std::snprintf(b, sizeof b, "%s{\"variant\":\"%s\",\"agree\":%.4f,\"text_top1\":%.4f,\"cuts\":[", rows.empty() ? "" : ",",
                      CpuModel::mtp_name(vs[v]).c_str(), (double)agree[v] / scored, (double)text_hit[v] / scored);
        rows += b;
        rows += cs + "]}";
        std::fprintf(stderr, "mtp %-28s agrees with the model %5.1f%%, with the text %5.1f%%\n", CpuModel::mtp_name(vs[v]).c_str(),
                     100.0 * agree[v] / scored, 100.0 * text_hit[v] / scored);
    }
    int model_hit = 0;
    for (int p = 0; p < scored; ++p) model_hit += am[(size_t)p + 1] == ids[(size_t)p + 2];
    std::printf("{\"tokens\":%d,\"scored\":%d,\"model_text_top1\":%.4f,\"best\":\"%s\",\"best_agree\":%.4f,\"variants\":[%s],\"seconds\":%.1f}\n",
                n, scored, (double)model_hit / scored, best >= 0 ? CpuModel::mtp_name(vs[(size_t)best]).c_str() : "",
                best >= 0 ? (double)agree[(size_t)best] / scored : 0.0, rows.c_str(), now_sec() - t0);
    return 0;
}

// round 52: prefixes saved on the SSD give back the exact state. Prompt A (messages of random text),
// then prompt B that leaves A after its first message (A's last checkpoint goes to the store), then A
// again (restored from the store): A's last logits must be bit-identical both times. Then a new store
// instance over the same folder (a restart) serves A again.
static int cmd_prefix_test(int argc, char** argv) {
    std::unique_ptr<Device> dev;
    std::unique_ptr<CpuModel> model;
    CpuOptions o;
    const std::string dir = arg_after(argc, argv, "--prefix-dir", "/tmp/qe-prefix-test");
    if (!load_cli_model(argc, argv, dev, model, &o, false)) return 1;
    const int n = std::atoi(arg_after(argc, argv, "--tokens", "3000").c_str());
    const int msg = std::atoi(arg_after(argc, argv, "--msg", "600").c_str());
    std::vector<int32_t> ims = model->tokenize("<|im_start|>");
    if (ims.size() != 1) { std::fprintf(stderr, "prefix-test: model has no <|im_start|> token\n"); return 1; }
    std::string words;
    {   // ordinary text, so the tokenizer gives ordinary ids
        const char* w[] = {"the", "engine", "reads", "experts", "from", "disk", "while", "attention", "keeps", "eight", "bit",
                           "keys", "agent", "calls", "tools", "and", "waits", "for", "results", "in", "a", "loop", "of", "turns"};
        std::mt19937 r(5);
        for (int i = 0; i < n * 2; ++i) { words += w[r() % 24]; words += i % 13 == 12 ? ".\n" : " "; }
    }
    std::vector<int32_t> body = model->tokenize_plain(words);
    auto make = [&](int first_len, int seed) {
        std::vector<int32_t> t;
        size_t at = (size_t)seed * 97 % 500;
        while ((int)t.size() < n) {
            t.push_back(ims[0]);
            const int len = t.size() == 1 ? first_len : msg;
            for (int i = 0; i < len && (int)t.size() < n; ++i) t.push_back(body[(at++) % body.size()]);
        }
        return t;
    };
    std::vector<int32_t> A = make(1200, 1), B = A;
    B.resize(1205);  // leaves A right after its first message
    B.push_back(ims[0]);
    for (int i = 0; i < 300; ++i) B.push_back(body[(size_t)(i * 7) % body.size()]);
    // a fresh store folder
    std::string cmd = "rm -rf '" + dir + "'";
    if (std::system(cmd.c_str()) != 0) {}
    auto reopen = [&]() {
        CpuOptions oo = o;
        oo.prefix_dir = dir;
        oo.prefix_gb = 2;
        oo.prefix_min = std::atoi(arg_after(argc, argv, "--prefix-min", "512").c_str());
        oo.prefix_gap = std::atoi(arg_after(argc, argv, "--prefix-gap", "1024").c_str());
        return oo;
    };
    model->set_prefix_options(reopen());
    auto run = [&](const std::vector<int32_t>& t, const char* what) {
        PrefillStats ps = model->prefill(t);
        std::fprintf(stderr, "prefix-test %-10s prompt %d reused %d (%s) %.2fs, store read %.1f MB in %.3fs, wrote %d (%.1f MB, %.3fs)\n", what,
                     ps.prompt_tokens, ps.reused_tokens, ps.source.c_str(), ps.seconds, ps.disk_read / 1e6, ps.restore_s, ps.saves,
                     ps.disk_written / 1e6, ps.save_s);
        return std::make_pair(ps, model->logits());
    };
    auto a1 = run(A, "A");
    auto b1 = run(B, "B");
    auto a2 = run(A, "A again");
    // a restart: a new store instance over the same folder; the live state is cleared by prompt B
    // first (it diverges after A's first message), then A must come from the store
    model->set_prefix_options(reopen());
    auto b2 = run(B, "B again");
    auto a3 = run(A, "A, restart");
    const bool same2 = a1.second == a2.second, same3 = a1.second == a3.second, sameb = b1.second == b2.second;
    const bool disk2 = a2.first.source == "disk", disk3 = a3.first.source == "disk";
    auto maxdiff = [](const std::vector<float>& x, const std::vector<float>& y) {
        double m = x.size() == y.size() ? 0.0 : 1e30;
        for (size_t i = 0; i < x.size() && i < y.size(); ++i) m = std::max(m, (double)std::fabs(x[i] - y[i]));
        return m;
    };
    auto amax = [](const std::vector<float>& x) { return (int)(std::max_element(x.begin(), x.end()) - x.begin()); };
    std::printf("{\"max_abs_diff_again\":%g,\"max_abs_diff_restart\":%g,\"same_top_token\":%s,", maxdiff(a1.second, a2.second),
                maxdiff(a1.second, a3.second), amax(a1.second) == amax(a2.second) && amax(a1.second) == amax(a3.second) ? "true" : "false");
    std::printf("\"a_again_bitwise\":%s,\"a_again_from\":\"%s\",\"a_again_reused\":%d,\"a_restart_bitwise\":%s,\"a_restart_from\":\"%s\","
                "\"b_again_bitwise\":%s,\"tokens\":%d,\"ok\":%s}\n",
                same2 ? "true" : "false", a2.first.source.c_str(), a2.first.reused_tokens, same3 ? "true" : "false",
                a3.first.source.c_str(), sameb ? "true" : "false", (int)A.size(),
                same2 && same3 && sameb && disk2 && disk3 ? "true" : "false");
    return same2 && same3 && sameb && disk2 && disk3 ? 0 : 2;
}

int main(int argc, char** argv) {
    if (argc < 3) { usage(); return 1; }
    thread_qos_level() = std::atoi(arg_after(argc, argv, "--qos", "0").c_str());
    apply_thread_qos();
    std::string c = argv[1];
    if (c == "info") return cmd_info(argc, argv);
    if (c == "tensors") return cmd_tensors(argc, argv);
    if (c == "plan") return cmd_plan(argc, argv);
    if (c == "dequant") return cmd_dequant(argc, argv);
    if (c == "check-tensors") return cmd_check_tensors(argc, argv);
    if (c == "expert-bench") return cmd_expert_bench(argc, argv);
    if (c == "tokenize") return cmd_tokenize(argc, argv);
    if (c == "detokenize") return cmd_detokenize(argc, argv);
    if (c == "arch") return cmd_arch(argc, argv);
    if (c == "run") return cmd_run(argc, argv);
    if (c == "ppl") return cmd_ppl(argc, argv);
    if (c == "mtp-test") return cmd_mtp_test(argc, argv);
    if (c == "prefix-test") return cmd_prefix_test(argc, argv);
    usage();
    return 1;
}
