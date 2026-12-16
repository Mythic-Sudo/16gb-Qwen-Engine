// Interface between the HTTP server and the inference engine. Original code.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace qe {

struct SampleParams {
    float temperature = 0.0f;  // 0 = greedy (exact argmax)
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 0;
};

struct PrefillStats {
    int prompt_tokens = 0;
    int reused_tokens = 0;    // served from the prefix/KV cache
    double seconds = 0;
};

class Backend {
public:
    virtual ~Backend() = default;
    virtual std::string name() const = 0;
    virtual int context_size() const = 0;
    virtual std::vector<int32_t> tokenize(const std::string& text) = 0;  // special tokens parsed
    // message data: control tokens are not parsed (a message cannot become <|im_end|>)
    virtual std::vector<int32_t> tokenize_plain(const std::string& text) { return tokenize(text); }
    virtual std::string token_text(int32_t tok) = 0;                     // UTF-8 bytes (may be partial)
    virtual bool is_eog(int32_t tok) = 0;                                // end of generation
    // Make the engine state equal to `tokens` (reusing the longest cached prefix) and compute
    // the logits for the last position.
    virtual PrefillStats prefill(const std::vector<int32_t>& tokens) = 0;
    virtual int32_t sample(const SampleParams& p) = 0;  // from current logits
    virtual void feed(int32_t tok) = 0;                 // append one token, compute next logits
    // how many more tokens the caller will feed after the next one (lets an engine that decodes
    // ahead stop where the caller's output stops); optional
    virtual void set_feed_room(int) {}
};

}  // namespace qe
