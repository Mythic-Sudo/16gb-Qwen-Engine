// Byte-level BPE tokenizer driven entirely by the GGUF tokenizer metadata. Original code,
// written from the byte-level BPE algorithm description and the pre-tokenizer pattern spec.
#pragma once
#include "gguf.h"
#include <string>
#include <unordered_map>
#include <vector>

namespace qe {

class Tokenizer {
public:
    bool load(const GGUFFile& f, std::string* err);
    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    std::string token_bytes(int32_t id) const;  // raw UTF-8 bytes of one token
    std::string decode(const std::vector<int32_t>& ids) const;
    bool is_eog(int32_t id) const;
    bool is_special(int32_t id) const;  // one of the special tokens parsed from text (<|im_start|> and the like)
    int32_t find(const std::string& token_text) const;  // -1 if absent
    size_t vocab_size() const { return tokens_.size(); }
    std::string pre_type;  // tokenizer.ggml.pre
    int32_t bos = -1, eos = -1;
    std::vector<int32_t> eog;

    // exposed for tests
    std::vector<std::string> pretokenize(const std::string& text) const;

private:
    void bpe(const std::string& piece, std::vector<int32_t>* out) const;
    std::vector<std::string> tokens_;
    std::vector<int32_t> types_;
    std::unordered_map<std::string, int32_t> id_of_;
    std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> merges_;  // (a,b) -> (rank, merged id)
    std::vector<std::pair<std::string, int32_t>> specials_;            // longest first
    std::string byte_sym_[256];                                        // byte -> UTF-8 of mapped symbol
    std::unordered_map<uint32_t, uint8_t> sym_byte_;                   // mapped code point -> byte
    bool marks_join_letters_ = false;
    mutable std::unordered_map<std::string, std::vector<int32_t>> cache_;
};

}  // namespace qe
