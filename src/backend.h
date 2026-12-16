// Interface between the HTTP server and the inference engine. Original code.
#pragma once
#include <cstdint>
#include <functional>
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
    // round 52: where the reused prefix came from ("none", "live", "memory" checkpoint, "disk" store),
    // seconds spent restoring it and saving prefixes to the store, and whether the caller's abort
    // check stopped the prompt early (the tokens done so far stay reusable)
    std::string source = "none";
    int disk_tokens = 0;
    double restore_s = 0, save_s = 0;
    uint64_t disk_read = 0, disk_written = 0;
    int saves = 0;
    bool aborted = false;
    bool merged_tail = false;  // round 58: the prompt ran as one pass, last token included (tail_merge)
    // round 53: expert reads during this prompt (loads started, bytes, host time blocked waiting)
    uint64_t expert_loads = 0, expert_bytes = 0;
    double io_wait_s = 0;
    // round 55: where a prompt's time goes (seconds): device busy, host blocked on the device, restoring
    // and taking in-memory checkpoints, the batched part and the last token
    double dev_busy_s = 0, dev_wait_s = 0, snap_s = 0, batch_s = 0, last_s = 0;
    // round 57: device start-up gaps (see Device::gap_s), command buffers and host syncs in this prompt
    double dev_gap_s = 0;
    uint64_t dev_bufs = 0, dev_syncs = 0;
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
    // checked between prompt pieces; returning true stops the prompt early (prefill then returns
    // with aborted set and no logits)
    virtual void set_abort(std::function<bool()>) {}
    // round 53: a control token (<|im_start|>, </think>, <tool_call> and the like)
    virtual bool is_control(int32_t) { return false; }
    // round 53: keep the state at the current end as a reuse point (a recurrent model cannot step
    // back, so the next prompt that departs from this reply inside it resumes from the last such point)
    virtual void checkpoint() {}
    // round 55: the server is idle between requests (idle_begin) / a request starts (idle_end).
    // An engine may use the gap for work that costs the next request nothing
    virtual void idle_begin() {}
    virtual void idle_end() {}
};

}  // namespace qe
