// GGUF reader written from the format specification. Original code.
#include "gguf.h"
#include "quant.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <sstream>

namespace qe {

std::string human_bytes(double b) {
    const char* u[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    int i = 0;
    while (b >= 1024.0 && i < 4) { b /= 1024.0; ++i; }
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.2f %s", b, u[i]);
    return buf;
}

static size_t vtype_size(GVType t) {
    switch (t) {
        case GVType::U8: case GVType::I8: case GVType::BOOL: return 1;
        case GVType::U16: case GVType::I16: return 2;
        case GVType::U32: case GVType::I32: case GVType::F32: return 4;
        case GVType::U64: case GVType::I64: case GVType::F64: return 8;
        default: return 0;
    }
}

// Buffered sequential reader over a file descriptor (header only; tensor data is mapped).
struct Reader {
    int fd;
    uint64_t pos = 0;
    std::vector<uint8_t> buf;
    uint64_t buf_start = 0;
    bool err = false;
    explicit Reader(int f) : fd(f) {}
    bool fill(uint64_t need) {
        if (pos >= buf_start && pos + need <= buf_start + buf.size()) return true;
        size_t chunk = (size_t)std::max<uint64_t>(need, 1 << 20);
        buf.resize(chunk);
        ssize_t r = pread(fd, buf.data(), chunk, (off_t)pos);
        if (r < 0) { err = true; return false; }
        buf.resize((size_t)r);
        buf_start = pos;
        if ((uint64_t)r < need) { err = true; return false; }
        return true;
    }
    bool read(void* dst, uint64_t n) {
        if (!fill(n)) return false;
        std::memcpy(dst, buf.data() + (pos - buf_start), (size_t)n);
        pos += n;
        return true;
    }
    template <class T> T get() { T v{}; read(&v, sizeof v); return v; }
    std::string str() {
        uint64_t n = get<uint64_t>();
        if (err || n > (1ull << 31)) { err = true; return {}; }
        std::string s((size_t)n, '\0');
        if (n) read(&s[0], n);
        return s;
    }
};

static bool read_value(Reader& r, GVType t, GValue& v) {
    v.type = t;
    switch (t) {
        case GVType::U8: v.u = r.get<uint8_t>(); v.i = (int64_t)v.u; break;
        case GVType::I8: v.i = r.get<int8_t>(); break;
        case GVType::U16: v.u = r.get<uint16_t>(); v.i = (int64_t)v.u; break;
        case GVType::I16: v.i = r.get<int16_t>(); break;
        case GVType::U32: v.u = r.get<uint32_t>(); v.i = (int64_t)v.u; break;
        case GVType::I32: v.i = r.get<int32_t>(); break;
        case GVType::U64: v.u = r.get<uint64_t>(); v.i = (int64_t)v.u; break;
        case GVType::I64: v.i = r.get<int64_t>(); break;
        case GVType::F32: v.f = r.get<float>(); break;
        case GVType::F64: v.f = r.get<double>(); break;
        case GVType::BOOL: v.b = r.get<uint8_t>() != 0; v.i = v.b; break;
        case GVType::STRING: v.s = r.str(); break;
        case GVType::ARRAY: {
            v.arr_type = (GVType)r.get<uint32_t>();
            v.arr_n = r.get<uint64_t>();
            if (r.err) return false;
            if (v.arr_type == GVType::STRING) {
                v.arr_str.reserve((size_t)v.arr_n);
                for (uint64_t k = 0; k < v.arr_n && !r.err; ++k) v.arr_str.push_back(r.str());
            } else {
                size_t es = vtype_size(v.arr_type);
                if (es == 0) return false;  // nested arrays are not used by GGUF writers
                v.arr_raw.resize((size_t)(v.arr_n * es));
                if (v.arr_n) r.read(v.arr_raw.data(), v.arr_raw.size());
            }
            break;
        }
        default: return false;
    }
    return !r.err;
}

int64_t GValue::as_int() const {
    if (type == GVType::F32 || type == GVType::F64) return (int64_t)f;
    return i;
}
double GValue::as_float() const {
    if (type == GVType::F32 || type == GVType::F64) return f;
    return (double)i;
}
double GValue::arr_f(uint64_t k) const {
    const uint8_t* p = arr_raw.data() + k * vtype_size(arr_type);
    switch (arr_type) {
        case GVType::F32: { float x; std::memcpy(&x, p, 4); return x; }
        case GVType::F64: { double x; std::memcpy(&x, p, 8); return x; }
        default: return (double)arr_i(k);
    }
}
int64_t GValue::arr_i(uint64_t k) const {
    const uint8_t* p = arr_raw.data() + k * vtype_size(arr_type);
    switch (arr_type) {
        case GVType::U8: return *p;
        case GVType::I8: return (int8_t)*p;
        case GVType::BOOL: return *p != 0;
        case GVType::U16: { uint16_t x; std::memcpy(&x, p, 2); return x; }
        case GVType::I16: { int16_t x; std::memcpy(&x, p, 2); return x; }
        case GVType::U32: { uint32_t x; std::memcpy(&x, p, 4); return x; }
        case GVType::I32: { int32_t x; std::memcpy(&x, p, 4); return x; }
        case GVType::U64: { uint64_t x; std::memcpy(&x, p, 8); return (int64_t)x; }
        case GVType::I64: { int64_t x; std::memcpy(&x, p, 8); return x; }
        case GVType::F32: { float x; std::memcpy(&x, p, 4); return (int64_t)x; }
        case GVType::F64: { double x; std::memcpy(&x, p, 8); return (int64_t)x; }
        default: return 0;
    }
}

std::string GValue::to_display(size_t max_items) const {
    std::ostringstream o;
    switch (type) {
        case GVType::STRING: {
            std::string t = s.size() > 200 ? s.substr(0, 200) + "...(" + std::to_string(s.size()) + " chars)" : s;
            o << '"' << t << '"';
            break;
        }
        case GVType::F32: case GVType::F64: o << f; break;
        case GVType::BOOL: o << (b ? "true" : "false"); break;
        case GVType::ARRAY: {
            o << "[" << arr_n << " x ";
            if (arr_type == GVType::STRING) {
                o << "str]: ";
                for (uint64_t k = 0; k < arr_n && k < max_items; ++k) o << (k ? ", " : "") << '"' << arr_str[k] << '"';
            } else {
                o << (int)arr_type << "]: ";
                for (uint64_t k = 0; k < arr_n && k < max_items; ++k) {
                    if (k) o << ", ";
                    if (arr_type == GVType::F32 || arr_type == GVType::F64) o << arr_f(k); else o << arr_i(k);
                }
            }
            if (arr_n > max_items) o << ", ...";
            break;
        }
        default: o << i; break;
    }
    return o.str();
}

bool GGUFFile::open(const std::string& p, std::string* err) {
    path = p;
    fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) { *err = "cannot open " + p; return false; }
    struct stat st;
    fstat(fd, &st);
    file_size = (uint64_t)st.st_size;
    Reader r(fd);
    uint32_t magic = r.get<uint32_t>();
    if (magic != 0x46554747u) { *err = "not a GGUF file (bad magic)"; return false; }
    version = r.get<uint32_t>();
    if (version < 2 || version > 3) { *err = "unsupported GGUF version " + std::to_string(version); return false; }
    uint64_t n_tensors = r.get<uint64_t>();
    uint64_t n_kv = r.get<uint64_t>();
    if (r.err || n_tensors > 10000000 || n_kv > 10000000) { *err = "corrupt header counts"; return false; }
    for (uint64_t k = 0; k < n_kv; ++k) {
        std::string key = r.str();
        GVType t = (GVType)r.get<uint32_t>();
        GValue v;
        if (!read_value(r, t, v)) { *err = "bad metadata value for key " + key; return false; }
        kv_index[key] = kv.size();
        kv.emplace_back(key, std::move(v));
    }
    if (const GValue* a = get("general.alignment")) alignment = (uint64_t)a->as_int();
    if (alignment == 0 || (alignment & (alignment - 1))) { *err = "bad alignment"; return false; }
    tensors.resize((size_t)n_tensors);
    for (uint64_t k = 0; k < n_tensors; ++k) {
        GTensor& t = tensors[(size_t)k];
        t.name = r.str();
        t.n_dims = r.get<uint32_t>();
        if (t.n_dims > 4) { *err = "tensor with >4 dims: " + t.name; return false; }
        for (uint32_t d = 0; d < t.n_dims; ++d) t.ne[d] = (int64_t)r.get<uint64_t>();
        t.type = r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        if (r.err) { *err = "truncated tensor table"; return false; }
        const QTraits& q = qtraits(t.type);
        if (q.block == 0) { *err = "unknown tensor type " + std::to_string(t.type) + " for " + t.name; return false; }
        if (t.ne[0] % q.block) { *err = "row not multiple of block: " + t.name; return false; }
        t.nbytes = qrow_bytes(t.type, t.ne[0]) * (uint64_t)t.nrows();
        tensor_index[t.name] = (size_t)k;
    }
    data_offset = align_up(r.pos, alignment);
    for (GTensor& t : tensors) {
        t.file_offset = data_offset + t.offset;
        if (t.file_offset + t.nbytes > file_size) { *err = "tensor extends past EOF: " + t.name; return false; }
    }
    return true;
}

GGUFFile::~GGUFFile() {
    if (mapped_) munmap(mapped_, (size_t)file_size);
    if (fd >= 0) ::close(fd);
}

const GValue* GGUFFile::get(const std::string& key) const {
    auto it = kv_index.find(key);
    return it == kv_index.end() ? nullptr : &kv[it->second].second;
}
const GTensor* GGUFFile::tensor(const std::string& name) const {
    auto it = tensor_index.find(name);
    return it == tensor_index.end() ? nullptr : &tensors[it->second];
}
std::string GGUFFile::arch() const {
    const GValue* v = get("general.architecture");
    return v ? v->s : std::string();
}
int64_t GGUFFile::get_int(const std::string& key, int64_t def) const {
    const GValue* v = get(key);
    if (!v) return def;
    if (v->type == GVType::ARRAY) return v->arr_n ? v->arr_i(0) : def;
    return v->as_int();
}
int64_t GGUFFile::arch_int(const std::string& suffix, int64_t def) const {
    return get_int(arch() + "." + suffix, def);
}

const uint8_t* GGUFFile::map() {
    if (!mapped_) {
        void* p = mmap(nullptr, (size_t)file_size, PROT_READ, MAP_SHARED, fd, 0);
        QE_CHECK(p != MAP_FAILED, "mmap failed for %s", path.c_str());
        mapped_ = p;
    }
    return (const uint8_t*)mapped_;
}
const uint8_t* GGUFFile::tensor_data(const GTensor& t) { return map() + t.file_offset; }

}  // namespace qe
