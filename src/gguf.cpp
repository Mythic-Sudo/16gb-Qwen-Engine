// GGUF reader written from the format specification. Original code.
#include "gguf.h"
#include "quant.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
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

// "name-00001-of-00003.gguf" -> the path of shard i (0-based); empty if the name has no such suffix
static std::string split_path(const std::string& p, int i, int n) {
    size_t at = p.rfind("-of-");
    if (at == std::string::npos || at < 6 || p[at - 6] != '-') return {};
    char num[16], cnt[16];
    std::snprintf(num, sizeof num, "%05d", i + 1);
    std::snprintf(cnt, sizeof cnt, "%05d", n);
    if (p.compare(at + 4, 5, cnt) != 0) return {};
    std::string q = p;
    q.replace(at - 5, 5, num);
    return q;
}

bool GGUFFile::open(const std::string& p, std::string* err) {
    path = p;
    shards.assign(1, Shard{});
    shards[0].path = p;
    if (!parse(0, err)) return false;
    fd = shards[0].fd;
    const int64_t n_split = get_int("split.count", 1);
    if (n_split > 1) {
        if (get_int("split.no", 0) != 0) { *err = "open the first split file (-00001-of-...), not " + p; return false; }
        for (int i = 1; i < n_split; ++i) {
            std::string sp = split_path(p, i, (int)n_split);
            if (sp.empty()) { *err = "split model but the file name has no -00001-of-NNNNN suffix: " + p; return false; }
            shards.push_back(Shard{});
            shards.back().path = sp;
            shards.back().base = file_size;
            if (!parse((size_t)i, err)) return false;
        }
    }
    return true;
}

bool GGUFFile::parse(size_t si, std::string* err) {
    Shard& sh = shards[si];
    sh.fd = ::open(sh.path.c_str(), O_RDONLY);
    if (sh.fd < 0) { *err = "cannot open " + sh.path; return false; }
    struct stat st;
    fstat(sh.fd, &st);
    sh.size = (uint64_t)st.st_size;
    Reader r(sh.fd);
    uint32_t magic = r.get<uint32_t>();
    if (magic != 0x46554747u) { *err = "not a GGUF file (bad magic): " + sh.path; return false; }
    uint32_t ver = r.get<uint32_t>();
    if (ver < 2 || ver > 3) { *err = "unsupported GGUF version " + std::to_string(ver); return false; }
    if (si == 0) version = ver;
    uint64_t n_tensors = r.get<uint64_t>();
    uint64_t n_kv = r.get<uint64_t>();
    if (r.err || n_tensors > 10000000 || n_kv > 10000000) { *err = "corrupt header counts"; return false; }
    uint64_t align = alignment;
    for (uint64_t k = 0; k < n_kv; ++k) {
        std::string key = r.str();
        GVType t = (GVType)r.get<uint32_t>();
        GValue v;
        if (!read_value(r, t, v)) { *err = "bad metadata value for key " + key; return false; }
        if (key == "general.alignment") align = (uint64_t)v.as_int();
        if (si == 0) {
            kv_index[key] = kv.size();
            kv.emplace_back(key, std::move(v));
        }
    }
    if (si == 0) alignment = align;
    if (align == 0 || (align & (align - 1))) { *err = "bad alignment"; return false; }
    const size_t first = tensors.size();
    tensors.resize(first + (size_t)n_tensors);
    for (uint64_t k = 0; k < n_tensors; ++k) {
        GTensor& t = tensors[first + (size_t)k];
        t.name = r.str();
        t.n_dims = r.get<uint32_t>();
        if (t.n_dims > 4) { *err = "tensor with >4 dims: " + t.name; return false; }
        for (uint32_t d = 0; d < t.n_dims; ++d) t.ne[d] = (int64_t)r.get<uint64_t>();
        t.type = r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        t.shard = (uint32_t)si;
        if (r.err) { *err = "truncated tensor table"; return false; }
        const QTraits& q = qtraits(t.type);
        if (q.block == 0) { *err = "unknown tensor type " + std::to_string(t.type) + " for " + t.name; return false; }
        if (t.ne[0] % q.block) { *err = "row not multiple of block: " + t.name; return false; }
        t.nbytes = qrow_bytes(t.type, t.ne[0]) * (uint64_t)t.nrows();
        if (tensor_index.count(t.name)) { *err = "duplicate tensor " + t.name; return false; }
        tensor_index[t.name] = first + (size_t)k;
    }
    const uint64_t doff = align_up(r.pos, align);
    if (si == 0) data_offset = doff;
    for (size_t k = first; k < tensors.size(); ++k) {
        GTensor& t = tensors[k];
        if (doff + t.offset + t.nbytes > sh.size) { *err = "tensor extends past end of file: " + t.name; return false; }
        t.file_offset = sh.base + doff + t.offset;
    }
    file_size = sh.base + sh.size;
    return true;
}

std::vector<std::string> GGUFFile::shard_paths() const {
    std::vector<std::string> v;
    for (auto& s : shards) v.push_back(s.path);
    return v;
}

GGUFFile::~GGUFFile() {
    for (auto& sh : shards) {
        if (sh.mapped) munmap(sh.mapped, (size_t)sh.size);
        if (sh.fd >= 0) ::close(sh.fd);
    }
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

const uint8_t* GGUFFile::map_shard(size_t i) {
    Shard& sh = shards[i];
    if (!sh.mapped) {
        void* p = mmap(nullptr, (size_t)sh.size, PROT_READ, MAP_SHARED, sh.fd, 0);
        QE_CHECK(p != MAP_FAILED, "mmap failed for %s", sh.path.c_str());
        sh.mapped = p;
    }
    return (const uint8_t*)sh.mapped;
}
bool GGUFFile::read_at(const GTensor& t, uint64_t off, void* dst, size_t n) const {
    const Shard& sh = shards[t.shard];
    uint64_t pos = t.file_offset - sh.base + off;
    uint8_t* p = (uint8_t*)dst;
    while (n > 0) {
        ssize_t r = ::pread(sh.fd, p, n, (off_t)pos);
        if (r <= 0) return false;
        p += r; pos += (uint64_t)r; n -= (size_t)r;
    }
    return true;
}

const uint8_t* GGUFFile::tensor_data(const GTensor& t) {
    return map_shard(t.shard) + (t.file_offset - shards[t.shard].base);
}

}  // namespace qe
