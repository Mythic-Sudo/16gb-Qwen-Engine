// Original code.
#include "json.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace qe {

const JValue* JValue::get(const std::string& k) const {
    if (kind != OBJ) return nullptr;
    for (auto& kv : o) if (kv.first == k) return &kv.second;
    return nullptr;
}
JValue& JValue::set(const std::string& k, JValue v) {
    kind = OBJ;
    for (auto& kv : o) if (kv.first == k) { kv.second = std::move(v); return kv.second; }
    o.emplace_back(k, std::move(v));
    return o.back().second;
}
std::string JValue::get_str(const std::string& k, const std::string& def) const {
    const JValue* v = get(k);
    return v && v->kind == STR ? v->s : def;
}
double JValue::get_num(const std::string& k, double def) const {
    const JValue* v = get(k);
    return v && v->kind == NUM ? v->n : def;
}
bool JValue::get_bool(const std::string& k, bool def) const {
    const JValue* v = get(k);
    return v && v->kind == BOOL ? v->b : def;
}

std::string json_escape(const std::string& s) {
    std::string r;
    r.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
            case '"': r += "\\\""; break;
            case '\\': r += "\\\\"; break;
            case '\n': r += "\\n"; break;
            case '\r': r += "\\r"; break;
            case '\t': r += "\\t"; break;
            case '\b': r += "\\b"; break;
            case '\f': r += "\\f"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); r += b; }
                else r += (char)c;
        }
    }
    return r;
}

std::string JValue::dump() const {
    switch (kind) {
        case NUL: return "null";
        case BOOL: return b ? "true" : "false";
        case NUM: {
            if (std::isfinite(n) && n == std::floor(n) && std::fabs(n) < 1e15) {
                char buf[32]; std::snprintf(buf, sizeof buf, "%lld", (long long)n); return buf;
            }
            char buf[40]; std::snprintf(buf, sizeof buf, "%.17g", std::isfinite(n) ? n : 0.0); return buf;
        }
        case STR: return "\"" + json_escape(s) + "\"";
        case ARR: {
            std::string r = "[";
            for (size_t i = 0; i < a.size(); ++i) { if (i) r += ","; r += a[i].dump(); }
            return r + "]";
        }
        case OBJ: {
            std::string r = "{";
            for (size_t i = 0; i < o.size(); ++i) {
                if (i) r += ",";
                r += "\"" + json_escape(o[i].first) + "\":" + o[i].second.dump();
            }
            return r + "}";
        }
    }
    return "null";
}

namespace {
struct P {
    const std::string& t;
    size_t i = 0;
    std::string err;
    int depth = 0;
    void ws() { while (i < t.size() && (t[i] == ' ' || t[i] == '\n' || t[i] == '\r' || t[i] == '\t')) ++i; }
    bool fail(const char* m) { if (err.empty()) err = std::string(m) + " at offset " + std::to_string(i); return false; }
    static void utf8(std::string& o, uint32_t cp) {
        if (cp < 0x80) o += (char)cp;
        else if (cp < 0x800) { o += (char)(0xC0 | (cp >> 6)); o += (char)(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { o += (char)(0xE0 | (cp >> 12)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F)); }
        else { o += (char)(0xF0 | (cp >> 18)); o += (char)(0x80 | ((cp >> 12) & 0x3F)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F)); }
    }
    bool hex4(uint32_t* v) {
        if (i + 4 > t.size()) return fail("bad \\u escape");
        *v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = t[i++];
            *v <<= 4;
            if (c >= '0' && c <= '9') *v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') *v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') *v |= (uint32_t)(c - 'A' + 10);
            else return fail("bad hex digit");
        }
        return true;
    }
    bool str(std::string* out) {
        ++i;  // opening quote
        while (i < t.size()) {
            char c = t[i++];
            if (c == '"') return true;
            if (c != '\\') { *out += c; continue; }
            if (i >= t.size()) break;
            char e = t[i++];
            switch (e) {
                case '"': *out += '"'; break;
                case '\\': *out += '\\'; break;
                case '/': *out += '/'; break;
                case 'b': *out += '\b'; break;
                case 'f': *out += '\f'; break;
                case 'n': *out += '\n'; break;
                case 'r': *out += '\r'; break;
                case 't': *out += '\t'; break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!hex4(&cp)) return false;
                    if (cp >= 0xD800 && cp < 0xDC00 && i + 1 < t.size() && t[i] == '\\' && t[i + 1] == 'u') {
                        i += 2;
                        uint32_t lo = 0;
                        if (!hex4(&lo)) return false;
                        if (lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else { utf8(*out, 0xFFFD); cp = lo; }
                    } else if (cp >= 0xD800 && cp < 0xE000) {
                        cp = 0xFFFD;
                    }
                    utf8(*out, cp);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool val(JValue* v) {
        if (++depth > 256) return fail("nesting too deep");
        ws();
        if (i >= t.size()) return fail("unexpected end");
        char c = t[i];
        bool ok = true;
        if (c == '{') {
            v->kind = JValue::OBJ;
            ++i; ws();
            if (i < t.size() && t[i] == '}') { ++i; }
            else for (;;) {
                ws();
                if (i >= t.size() || t[i] != '"') { ok = fail("expected key"); break; }
                std::string k;
                if (!str(&k)) { ok = false; break; }
                ws();
                if (i >= t.size() || t[i] != ':') { ok = fail("expected ':'"); break; }
                ++i;
                JValue child;
                if (!val(&child)) { ok = false; break; }
                v->o.emplace_back(std::move(k), std::move(child));
                ws();
                if (i < t.size() && t[i] == ',') { ++i; continue; }
                if (i < t.size() && t[i] == '}') { ++i; break; }
                ok = fail("expected ',' or '}'");
                break;
            }
        } else if (c == '[') {
            v->kind = JValue::ARR;
            ++i; ws();
            if (i < t.size() && t[i] == ']') { ++i; }
            else for (;;) {
                JValue child;
                if (!val(&child)) { ok = false; break; }
                v->a.push_back(std::move(child));
                ws();
                if (i < t.size() && t[i] == ',') { ++i; continue; }
                if (i < t.size() && t[i] == ']') { ++i; break; }
                ok = fail("expected ',' or ']'");
                break;
            }
        } else if (c == '"') {
            v->kind = JValue::STR;
            ok = str(&v->s);
        } else if (t.compare(i, 4, "true") == 0) { v->kind = JValue::BOOL; v->b = true; i += 4; }
        else if (t.compare(i, 5, "false") == 0) { v->kind = JValue::BOOL; v->b = false; i += 5; }
        else if (t.compare(i, 4, "null") == 0) { v->kind = JValue::NUL; i += 4; }
        else if (c == '-' || (c >= '0' && c <= '9')) {
            const char* s = t.c_str() + i;
            char* end = nullptr;
            v->kind = JValue::NUM;
            v->n = std::strtod(s, &end);
            if (end == s) ok = fail("bad number");
            i += (size_t)(end - s);
        } else {
            ok = fail("unexpected character");
        }
        --depth;
        return ok;
    }
};
}  // namespace

bool json_parse(const std::string& text, JValue* out, std::string* err) {
    P p{text, 0, std::string(), 0};
    *out = JValue();
    bool ok = p.val(out);
    if (ok) { p.ws(); if (p.i != text.size()) ok = p.fail("trailing data"); }
    if (!ok && err) *err = p.err;
    return ok;
}

}  // namespace qe
