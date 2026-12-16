// A small compute-device interface so one forward-pass implementation can drive Metal on the Mac
// and, for tests on any machine, the same kernel source run on CPU threads (tests/msl_shim).
// Buffers are always CPU-visible (Apple unified memory). Original code.
#pragma once
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace qe {

struct DBuf {
    void* host = nullptr;  // CPU address of the contents
    size_t bytes = 0;
    void* native = nullptr;  // id<MTLBuffer> on Metal (retained by the device)
    uint64_t base = 0;       // a view: host already points `base` bytes into the native buffer
    template <class T> T* as() const { return (T*)host; }
};

// a view of bytes [off, off + n) of a buffer, usable wherever the buffer is
inline DBuf view_of(const DBuf& p, uint64_t off, size_t n) {
    DBuf v = p;
    v.host = (char*)p.host + off;
    v.bytes = n;
    v.base = p.base + off;
    return v;
}

struct KArg {
    const DBuf* buf = nullptr;  // buffer argument (nullptr: inline bytes)
    uint64_t off = 0;
    std::vector<uint8_t> bytes;
};

struct Launch {
    std::string fn;  // kernel function name
    std::vector<KArg> args;  // in [[buffer(i)]] order
    uint32_t grid[3] = {1, 1, 1};
    uint32_t tg[3] = {32, 1, 1};
    bool by_threads = false;  // grid counts threads (dispatchThreads) instead of threadgroups
    uint32_t tg_mem = 0;      // bytes of [[threadgroup(0)]] memory
};

class Device {
public:
    virtual ~Device() = default;
    virtual std::string name() const = 0;
    virtual DBuf alloc(size_t bytes) = 0;                   // zero-filled
    virtual DBuf wrap(const void* p, size_t bytes) = 0;     // no-copy view of page-aligned host memory
    virtual void launch(const Launch& l) = 0;               // queued in order
    virtual void flush() = 0;                               // run everything queued, wait
    virtual void commit() {}                                // hand queued work to the device without waiting
    virtual void wait_sent() {}                             // wait for the work handed over by commit(); queued launches stay queued
    virtual void mark() {}                                  // spin_wait: wait_sent() returns once the device passes this point
    // round 37 decode sync: signal_mark() queues a point the host can wait for; spin_until(v) hands the
    // queued work over and spins until the device passes point v (work queued after v may still run).
    // Defaults: no marks, wait for everything.
    virtual uint64_t signal_mark() { return 0; }
    virtual void spin_until(uint64_t v) { (void)v; flush(); }
    // round 58: as flush(), but the device then waits at an event inside the synced buffer until the
    // host hands over more work (or waits), so it never runs out of queued work while the host thinks
    virtual void flush_bridge() { flush(); }
    // events: the device can stop at a point in the queue until the host lets it go on, so one step
    // can be handed over before the host knows everything it needs (values only ever grow)
    virtual bool has_events() const { return false; }
    virtual void gpu_signal(uint64_t v) { (void)v; }  // queued: the device reports reaching here as v
    virtual void gpu_wait(uint64_t v) { (void)v; }    // queued: the device waits here until the host signals v
    virtual void host_wait(uint64_t v) { (void)v; }   // host: hand queued work over, wait for the device's v
    virtual void host_signal(uint64_t v) { (void)v; } // host: let the device past its waits up to v
    // round 41: scratch whose contents need not survive: release = the OS may take its pages back
    // (contents become undefined); release false = about to be used again
    virtual void scratch_pages(const DBuf& b, bool release) { (void)b; (void)release; }
    virtual bool has_kernel(const std::string& k) const = 0;
    // most threads one threadgroup of this kernel can have (Metal lowers it for register-heavy kernels)
    virtual uint32_t max_threads(const std::string& k) const { (void)k; return 1024; }
    // timing, filled by flush(): GPU execution time of the command buffers and host time spent
    // blocked waiting for them (Metal; the shim leaves both at 0)
    double gpu_s = 0, wait_s = 0;
    // round 57: device idle time the host did not cause: for each command buffer, the time from when
    // it was handed over (or the previous one ended, if later) to when the GPU started it; and the
    // number of buffers. A large gap_s per buffer means start-up latency, not work, holds the GPU.
    double gap_s = 0;
    uint64_t bufs_done = 0;
    uint64_t launches_total = 0;
    // profile mode: every launch runs in its own command buffer and its GPU time is added to
    // kernel_s[fn] = {seconds, count}. Slows the run down; only for finding the expensive kernels.
    bool per_kernel = false;
    // hand the GPU the queued work every N launches without waiting (0: only at flush), so the GPU
    // runs while the host still encodes the rest of the step
    int commit_every = 0;
    // concurrent: one concurrent compute encoder with a buffer barrier before every launch, except a
    // launch made right after overlap_next was set: it is independent of every launch since the last
    // barrier (reads none of their outputs, writes nothing they touch), so the GPU may run them together.
    // launch() clears overlap_next. Devices without concurrency ignore both.
    bool concurrent = false;
    bool overlap_next = false;
    // pipelined decode: while hold is set, launches stay with the host until commit() or flush() (no
    // commit_every hand-over), so the host may still write data they read when they run
    bool hold = false;
    // commit() ends the handed-over work with a device event and wait_sent() spins on it (lower
    // latency than a completion wait); Metal only
    bool spin_wait = false;
    // flush() spins on a device event instead of a completion wait (round 37, decode only)
    bool spin_flush = false;
    std::map<std::string, std::pair<double, uint64_t>> kernel_s;
};

// helpers to build argument lists
inline KArg B(const DBuf& b, uint64_t off = 0) { KArg a; a.buf = &b; a.off = off; return a; }
template <class T> inline KArg V(const T& v) {
    KArg a;
    a.bytes.resize(sizeof(T));
    std::memcpy(a.bytes.data(), &v, sizeof(T));
    return a;
}

Device* make_metal_device(std::string* err);  // nullptr where Metal is unavailable
Device* make_shim_device();                     // tests only (CPU threads, slow)

}  // namespace qe
