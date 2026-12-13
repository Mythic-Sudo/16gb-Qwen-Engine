// Original code.
#include "tokenizer.h"
#include <algorithm>
#include <climits>

namespace qe {

#include "unicode_tables.inc"

template <size_t N>
static bool in_ranges(const uint32_t (&r)[N][2], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < r[mid][0]) hi = mid;
        else if (cp > r[mid][1]) lo = mid + 1;
        else return true;
    }
    return false;
}
static bool is_L(uint32_t c) { return c < 0x80 ? ((c | 0x20) >= 'a' && (c | 0x20) <= 'z') : in_ranges(QE_UNI_LETTER, c); }
static bool is_M(uint32_t c) { return c >= 0x300 && in_ranges(QE_UNI_MARK, c); }
static bool is_N(uint32_t c) { return c < 0x80 ? (c >= '0' && c <= '9') : in_ranges(QE_UNI_NUMBER, c); }
// Unicode White_Space property
static bool is_S(uint32_t c) {
    return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

static void put_utf8(std::string& o, uint32_t cp) {
    if (cp < 0x80) o += (char)cp;
    else if (cp < 0x800) { o += (char)(0xC0 | (cp >> 6)); o += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { o += (char)(0xE0 | (cp >> 12)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F)); }
    else { o += (char)(0xF0 | (cp >> 18)); o += (char)(0x80 | ((cp >> 12) & 0x3F)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F)); }
}

// decode UTF-8 into code points with byte offsets; invalid bytes become U+FFFD of length 1
static void decode_utf8(const std::string& s, std::vector<uint32_t>* cps, std::vector<size_t>* offs) {
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i];
        uint32_t cp = 0xFFFD;
        size_t n = 1;
        if (c < 0x80) cp = c;
        else if ((c >> 5) == 6 && i + 1 < s.size() && ((unsigned char)s[i + 1] & 0xC0) == 0x80) { cp = ((c & 0x1Fu) << 6) | (s[i + 1] & 0x3F); n = 2; }
        else if ((c >> 4) == 14 && i + 2 < s.size() && ((unsigned char)s[i + 1] & 0xC0) == 0x80 && ((unsigned char)s[i + 2] & 0xC0) == 0x80) {
            cp = ((c & 0x0Fu) << 12) | ((s[i + 1] & 0x3Fu) << 6) | (s[i + 2] & 0x3F); n = 3; }
        else if ((c >> 3) == 30 && i + 3 < s.size() && ((unsigned char)s[i + 1] & 0xC0) == 0x80 && ((unsigned char)s[i + 2] & 0xC0) == 0x80 &&
                 ((unsigned char)s[i + 3] & 0xC0) == 0x80) {
            cp = ((c & 0x07u) << 18) | ((s[i + 1] & 0x3Fu) << 12) | ((s[i + 2] & 0x3Fu) << 6) | (s[i + 3] & 0x3F); n = 4; }
        cps->push_back(cp);
        offs->push_back(i);
        i += n;
    }
    offs->push_back(s.size());
}

bool Tokenizer::load(const GGUFFile& f, std::string* err) {
    const GValue* model = f.get("tokenizer.ggml.model");
    const GValue* toks = f.get("tokenizer.ggml.tokens");
    const GValue* merges = f.get("tokenizer.ggml.merges");
    if (!model || !toks || !merges) { *err = "GGUF has no BPE tokenizer metadata"; return false; }
    if (model->s != "gpt2") { *err = "unsupported tokenizer model '" + model->s + "' (byte-level BPE 'gpt2' expected)"; return false; }
    if (const GValue* p = f.get("tokenizer.ggml.pre")) pre_type = p->s;
    // Pre-tokenizer variants: letters may absorb combining marks in newer Qwen tokenizers.
    // ASSUMPTION until checked against the reference tokenizer on the real model: any pre type
    // other than "qwen2" whose name starts with "qwen3" joins marks with letters.
    marks_join_letters_ = pre_type.rfind("qwen3", 0) == 0;
    tokens_ = toks->arr_str;
    types_.assign(tokens_.size(), 1);
    if (const GValue* tt = f.get("tokenizer.ggml.token_type"))
        for (uint64_t i = 0; i < tt->arr_n && i < types_.size(); ++i) types_[i] = (int32_t)tt->arr_i(i);
    for (size_t i = 0; i < tokens_.size(); ++i) id_of_.emplace(tokens_[i], (int32_t)i);
    for (size_t r = 0; r < merges->arr_str.size(); ++r) {
        const std::string& m = merges->arr_str[r];
        size_t sp = m.find(' ', 1);
        if (sp == std::string::npos) continue;
        std::string a = m.substr(0, sp), b = m.substr(sp + 1);
        auto ia = id_of_.find(a), ib = id_of_.find(b), iab = id_of_.find(a + b);
        if (ia == id_of_.end() || ib == id_of_.end() || iab == id_of_.end()) continue;
        uint64_t key = ((uint64_t)(uint32_t)ia->second << 32) | (uint32_t)ib->second;
        merges_.emplace(key, std::make_pair((int32_t)r, iab->second));
    }
    // GPT-2 byte <-> printable symbol mapping
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        uint32_t cp = keep ? (uint32_t)b : (uint32_t)(256 + extra++);
        put_utf8(byte_sym_[b], cp);
        sym_byte_[cp] = (uint8_t)b;
    }
    for (size_t i = 0; i < tokens_.size(); ++i)
        if (types_[i] == 3 || types_[i] == 4) specials_.emplace_back(tokens_[i], (int32_t)i);
    std::sort(specials_.begin(), specials_.end(),
              [](const std::pair<std::string, int32_t>& x, const std::pair<std::string, int32_t>& y) { return x.first.size() > y.first.size(); });
    bos = (int32_t)f.get_int("tokenizer.ggml.bos_token_id", -1);
    eos = (int32_t)f.get_int("tokenizer.ggml.eos_token_id", -1);
    auto add_eog = [&](int32_t id) { if (id >= 0 && std::find(eog.begin(), eog.end(), id) == eog.end()) eog.push_back(id); };
    add_eog(eos);
    add_eog((int32_t)f.get_int("tokenizer.ggml.eot_token_id", -1));
    add_eog((int32_t)f.get_int("tokenizer.ggml.eom_token_id", -1));
    for (const char* t : {"<|im_end|>", "<|endoftext|>", "<|eot_id|>"}) add_eog(find(t));
    return true;
}

int32_t Tokenizer::find(const std::string& t) const {
    auto it = id_of_.find(t);
    return it == id_of_.end() ? -1 : it->second;
}
bool Tokenizer::is_eog(int32_t id) const { return std::find(eog.begin(), eog.end(), id) != eog.end(); }

// Pre-tokenizer, equivalent to the pattern
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// (with \p{L} widened to [\p{L}\p{M}] when marks_join_letters_), implemented as a scanner.
std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
    std::vector<uint32_t> cp;
    std::vector<size_t> off;
    decode_utf8(text, &cp, &off);
    const size_t n = cp.size();
    auto L = [&](size_t i) { return i < n && (is_L(cp[i]) || (marks_join_letters_ && is_M(cp[i]))); };
    auto N = [&](size_t i) { return i < n && is_N(cp[i]); };
    auto S = [&](size_t i) { return i < n && is_S(cp[i]); };
    auto NL = [&](size_t i) { return i < n && (cp[i] == '\r' || cp[i] == '\n'); };
    auto lower = [&](size_t i) { return i < n && cp[i] < 128 ? (uint32_t)(cp[i] | 0x20) : (i < n ? cp[i] : 0u); };
    std::vector<std::string> out;
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        // 1. contractions
        if (cp[i] == '\'' && i + 1 < n) {
            uint32_t a = lower(i + 1), b = lower(i + 2);
            if (i + 2 < n && ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l'))) j = i + 3;
            else if (a == 's' || a == 't' || a == 'm' || a == 'd') j = i + 2;
        }
        // 2. optional non-letter/number/newline prefix + letters
        if (j == i) {
            size_t k = i;
            if (!L(k) && !N(k) && !NL(k) && L(k + 1)) ++k;
            if (L(k)) { while (L(k)) ++k; j = k; }
        }
        // 3. one number
        if (j == i && N(i)) j = i + 1;
        // 4. optional space + punctuation run + trailing newlines
        if (j == i) {
            size_t k = i;
            if (cp[k] == ' ') ++k;
            size_t s = k;
            while (k < n && !S(k) && !L(k) && !N(k)) ++k;
            if (k > s) { while (NL(k)) ++k; j = k; }
        }
        // 5-7. whitespace
        if (j == i && S(i)) {
            size_t e = i;
            while (S(e)) ++e;
            size_t last_nl = SIZE_MAX;
            for (size_t k = i; k < e; ++k) if (NL(k)) last_nl = k;
            if (last_nl != SIZE_MAX) j = last_nl + 1;                 // \s*[\r\n]+
            else if (e == n || e - i == 1) j = e;                     // \s+(?!\S) at end, or \s+
            else j = e - 1;                                           // \s+(?!\S): leave one for the next piece
        }
        if (j == i) j = i + 1;  // unreachable for well-formed input; guarantees progress
        out.push_back(text.substr(off[i], off[j] - off[i]));
        i = j;
    }
    return out;
}

void Tokenizer::bpe(const std::string& piece, std::vector<int32_t>* out) const {
    auto hit = cache_.find(piece);
    if (hit != cache_.end()) { out->insert(out->end(), hit->second.begin(), hit->second.end()); return; }
    std::vector<int32_t> sym;
    std::string mapped;
    for (unsigned char c : piece) mapped += byte_sym_[c];
    auto whole = id_of_.find(mapped);
    if (whole != id_of_.end() && merges_.size()) {
        sym.push_back(whole->second);
    } else {
        for (unsigned char c : piece) {
            auto it = id_of_.find(byte_sym_[c]);
            sym.push_back(it == id_of_.end() ? -1 : it->second);
        }
        for (;;) {
            int32_t best_rank = INT32_MAX, best_id = -1;
            size_t best_pos = 0;
            for (size_t k = 0; k + 1 < sym.size(); ++k) {
                if (sym[k] < 0 || sym[k + 1] < 0) continue;
                auto it = merges_.find(((uint64_t)(uint32_t)sym[k] << 32) | (uint32_t)sym[k + 1]);
                if (it != merges_.end() && it->second.first < best_rank) {
                    best_rank = it->second.first; best_id = it->second.second; best_pos = k;
                }
            }
            if (best_id < 0) break;
            sym[best_pos] = best_id;
            sym.erase(sym.begin() + (long)best_pos + 1);
        }
    }
    if (cache_.size() > 200000) cache_.clear();
    cache_[piece] = sym;
    out->insert(out->end(), sym.begin(), sym.end());
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> out;
    size_t i = 0, seg = 0;
    auto flush = [&](size_t end) {
        if (end > seg)
            for (auto& p : pretokenize(text.substr(seg, end - seg))) bpe(p, &out);
    };
    if (parse_special && !specials_.empty()) {
        while (i < text.size()) {
            bool matched = false;
            if (text[i] == '<' || (unsigned char)text[i] >= 0x80 || text[i] == '[') {
                for (auto& sp : specials_) {
                    if (text.compare(i, sp.first.size(), sp.first) == 0) {
                        flush(i);
                        out.push_back(sp.second);
                        i += sp.first.size();
                        seg = i;
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) ++i;
        }
    }
    flush(text.size());
    return out;
}

std::string Tokenizer::token_bytes(int32_t id) const {
    if (id < 0 || (size_t)id >= tokens_.size()) return "";
    const std::string& t = tokens_[(size_t)id];
    if (types_[(size_t)id] == 3 || types_[(size_t)id] == 4) return t;
    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    decode_utf8(t, &cps, &offs);
    std::string r;
    for (uint32_t c : cps) {
        auto it = sym_byte_.find(c);
        if (it != sym_byte_.end()) r += (char)it->second;
        else put_utf8(r, c);
    }
    return r;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string r;
    for (auto id : ids) r += token_bytes(id);
    return r;
}

bool Tokenizer::is_special(int32_t id) const {
    for (auto& sp : specials_) if (sp.second == id) return true;
    return false;
}

}  // namespace qe
