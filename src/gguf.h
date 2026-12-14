// GGUF container reader. Implemented from the GGUF file-format specification. Original code.
#pragma once
#include "common.h"
#include <map>
#include <string>
#include <vector>

namespace qe {

enum class GVType : uint32_t {
    U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6, BOOL = 7,
    STRING = 8, ARRAY = 9, U64 = 10, I64 = 11, F64 = 12,
};

struct GValue {
    GVType type = GVType::U8;
    GVType arr_type = GVType::U8;  // element type when type == ARRAY
    // Scalars are widened; arrays of numbers are kept as raw bytes, arrays of strings expanded.
    int64_t i = 0;
    uint64_t u = 0;
    double f = 0;
    bool b = false;
    std::string s;
    uint64_t arr_n = 0;
    std::vector<uint8_t> arr_raw;         // numeric arrays, element bytes back to back
    std::vector<std::string> arr_str;     // string arrays

    int64_t as_int() const;
    double as_float() const;
    std::string to_display(size_t max_items = 16) const;
    // numeric array element as double / int
    double arr_f(uint64_t k) const;
    int64_t arr_i(uint64_t k) const;
};

struct GTensor {
    std::string name;
    uint32_t n_dims = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    uint32_t type = 0;        // ggml type id
    uint64_t offset = 0;      // relative to data section start
    uint64_t file_offset = 0; // absolute, in the offset space of all shards back to back
    uint32_t shard = 0;       // which split file holds it
    uint64_t nbytes = 0;
    int64_t nelements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
    int64_t nrows() const { return ne[1] * ne[2] * ne[3]; }
};

class GGUFFile {
public:
    bool open(const std::string& path, std::string* err);
    ~GGUFFile();

    std::string path;
    uint32_t version = 0;
    uint64_t alignment = 32;
    uint64_t data_offset = 0;
    uint64_t file_size = 0;
    std::vector<std::pair<std::string, GValue>> kv;  // file order
    std::map<std::string, size_t> kv_index;
    std::vector<GTensor> tensors;
    std::map<std::string, size_t> tensor_index;

    const GValue* get(const std::string& key) const;
    const GTensor* tensor(const std::string& name) const;
    std::string arch() const;
    int64_t get_int(const std::string& key, int64_t def) const;
    // key with "<arch>." prefix
    int64_t arch_int(const std::string& suffix, int64_t def) const;

    // whole-file read-only mapping (lazy; pages fault in on touch)
    const uint8_t* tensor_data(const GTensor& t);
    // copy n bytes at byte offset off inside tensor t with pread (no mapping: keeps sparse lookups
    // in huge tables out of the resident set)
    bool read_at(const GTensor& t, uint64_t off, void* dst, size_t n) const;
    int fd = -1;  // first shard

    // GGUF split files ("-00001-of-00003.gguf"): every shard is opened and its tensors added.
    // file_size and file_offset count all shards back to back, so one offset names any byte.
    struct Shard { std::string path; int fd = -1; uint64_t size = 0, base = 0; void* mapped = nullptr; };
    std::vector<Shard> shards;
    std::vector<std::string> shard_paths() const;

private:
    bool parse(size_t shard, std::string* err);
    const uint8_t* map_shard(size_t i);
};

}  // namespace qe
