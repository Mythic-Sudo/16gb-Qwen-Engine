// Minimal JSON value, parser and writer. Original code.
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace qe {

struct JValue {
    enum Kind { NUL, BOOL, NUM, STR, ARR, OBJ } kind = NUL;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<JValue> a;
    std::vector<std::pair<std::string, JValue>> o;  // insertion order kept

    static JValue str(const std::string& v) { JValue j; j.kind = STR; j.s = v; return j; }
    static JValue num(double v) { JValue j; j.kind = NUM; j.n = v; return j; }
    static JValue boolean(bool v) { JValue j; j.kind = BOOL; j.b = v; return j; }
    static JValue arr() { JValue j; j.kind = ARR; return j; }
    static JValue obj() { JValue j; j.kind = OBJ; return j; }

    const JValue* get(const std::string& k) const;
    JValue& set(const std::string& k, JValue v);
    void push(JValue v) { a.push_back(std::move(v)); }
    std::string get_str(const std::string& k, const std::string& def = "") const;
    double get_num(const std::string& k, double def) const;
    bool get_bool(const std::string& k, bool def) const;
    std::string dump() const;
};

bool json_parse(const std::string& text, JValue* out, std::string* err);
std::string json_escape(const std::string& s);

}  // namespace qe
