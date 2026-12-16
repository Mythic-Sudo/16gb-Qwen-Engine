// Device on Metal: launches go into one compute encoder of one command buffer until flush().
// Buffers use shared storage (CPU and GPU see the same memory). Large allocations come from
// anonymous mmap wrapped without a copy, so pages are committed only when first written (lazy
// KV growth). Original code.
#include "device.h"
#include "metal_ctx.h"
#include "common.h"
#include <sys/mman.h>
#include <mach/mach_time.h>
#include <algorithm>
#include <unistd.h>
#include <vector>

// round 57: host time in seconds on the clock of MTLCommandBuffer.GPUStartTime (mach absolute time,
// as CACurrentMediaTime uses)
static double host_media_time() {
    static mach_timebase_info_data_t tb = [] { mach_timebase_info_data_t t; mach_timebase_info(&t); return t; }();
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
}

namespace qe {
namespace {

class MetalDevice : public Device {
public:
    bool init(std::string* err) {
        if (!m_.init(err)) return false;
        page_ = (size_t)getpagesize();
        ev_ = [m_.dev newSharedEvent];
        ev2_ = [m_.dev newSharedEvent];
        ev3_ = [m_.dev newSharedEvent];
        return true;
    }
    ~MetalDevice() override {
        flush();
        held_.clear();
        for (auto& r : maps_) munmap(r.first, r.second);
    }
    std::string name() const override { return std::string("metal ") + m_.dev.name.UTF8String; }

    DBuf alloc(size_t bytes) override {
        DBuf b;
        b.bytes = bytes;
        if (bytes >= (1u << 20)) {
            const size_t len = (bytes + page_ - 1) / page_ * page_;
            void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            QE_CHECK(p != MAP_FAILED, "mmap %zu bytes failed", len);
            maps_.push_back({p, len});
            return wrap(p, len);
        }
        id<MTLBuffer> mb = m_.buffer(bytes);
        QE_CHECK(mb != nil, "Metal buffer of %zu bytes failed", bytes);
        held_.push_back(mb);
        b.host = mb.contents;
        b.native = (__bridge void*)mb;
        return b;
    }

    DBuf wrap(const void* p, size_t bytes) override {
        DBuf b;
        const size_t len = (bytes + page_ - 1) / page_ * page_;
        QE_CHECK(((uintptr_t)p % page_) == 0, "wrap needs page-aligned memory");
        id<MTLBuffer> mb = [m_.dev newBufferWithBytesNoCopy:(void*)p length:len options:MTLResourceStorageModeShared deallocator:nil];
        QE_CHECK(mb != nil, "Metal could not wrap %.2f GB (max buffer %.2f GB)", len / 1e9, m_.dev.maxBufferLength / 1e9);
        held_.push_back(mb);
        b.host = (void*)p;
        b.bytes = bytes;
        b.native = (__bridge void*)mb;
        return b;
    }

    void scratch_pages(const DBuf& b, bool release) override {
        if (!b.host || b.bytes < (1u << 20) || ((uintptr_t)b.host % page_) != 0) return;
        const size_t len = (b.bytes + page_ - 1) / page_ * page_;
        madvise(b.host, len, release ? MADV_FREE_REUSABLE : MADV_FREE_REUSE);
    }

    bool has_kernel(const std::string& k) const override { return const_cast<MetalCtx&>(m_).pipe(k) != nil; }

    uint32_t max_threads(const std::string& k) const override {
        id<MTLComputePipelineState> p = const_cast<MetalCtx&>(m_).pipe(k);
        return p != nil ? (uint32_t)p.maxTotalThreadsPerThreadgroup : 0;
    }

    void launch(const Launch& l) override {
        id<MTLComputePipelineState> p = m_.pipe(l.fn);
        QE_CHECK(p != nil, "no Metal kernel %s", l.fn.c_str());
        const bool ov = overlap_next;
        overlap_next = false;
        open_encoder();
        if (enc_conc_ && enc_n_ > 0 && !ov) [enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
        ++enc_n_;
        [enc_ setComputePipelineState:p];
        for (size_t i = 0; i < l.args.size(); ++i) {
            const KArg& a = l.args[i];
            if (a.buf) [enc_ setBuffer:(__bridge id<MTLBuffer>)a.buf->native offset:a.buf->base + a.off atIndex:i];
            else [enc_ setBytes:a.bytes.data() length:a.bytes.size() atIndex:i];
        }
        if (l.tg_mem) [enc_ setThreadgroupMemoryLength:(l.tg_mem + 15) / 16 * 16 atIndex:0];
        MTLSize grid = MTLSizeMake(l.grid[0], l.grid[1], l.grid[2]);
        MTLSize tg = MTLSizeMake(l.tg[0], l.tg[1], l.tg[2]);
        if (l.by_threads) [enc_ dispatchThreads:grid threadsPerThreadgroup:tg];
        else [enc_ dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        ++queued_;
        ++launches_total;
        if (!per_kernel && !hold && commit_every > 0 && queued_ >= commit_every) {
            // command buffers of one queue run in order, and buffers are hazard-tracked, so a
            // later buffer sees this one's writes
            @autoreleasepool {
                [enc_ endEncoding];
                [cb_ commit];
                sent_.push_back(cb_); sent_t_.push_back(host_media_time());
                open_gate();
            }
            cb_ = nil;
            enc_ = nil;
            queued_ = 0;
        }
        if (per_kernel) {
            const double g0 = gpu_s;
            flush();
            auto& e = kernel_s[l.fn];
            e.first += gpu_s - g0;
            e.second += 1;
        }
    }

    // events: signal and wait sit between compute encoders of a command buffer; the host spins on
    // the event's value (lower latency than a completion wait) and sets it to release the GPU
    bool has_events() const override { return ev_ != nil && !per_kernel; }
    void gpu_signal(uint64_t v) override {
        open_cb();
        end_encoder();
        [cb_ encodeSignalEvent:ev_ value:v];
    }
    void gpu_wait(uint64_t v) override {
        open_cb();
        end_encoder();
        [cb_ encodeWaitForEvent:ev_ value:v];
    }
    void host_signal(uint64_t v) override { ev_.signaledValue = v; }
    void host_wait(uint64_t v) override {
        commit();
        open_gate();
        const double t0 = now_sec();
        uint64_t spins = 0;
        while (ev_.signaledValue < v) {
            if ((++spins & 1023) == 0) {
                for (id<MTLCommandBuffer> b : sent_)
                    if (b.status == MTLCommandBufferStatusError)
                        QE_CHECK(false, "Metal command buffer failed: %s", b.error.localizedDescription.UTF8String);
                QE_CHECK(now_sec() - t0 < 60.0, "GPU did not reach event %llu in 60 s", (unsigned long long)v);
            }
        }
        wait_s += now_sec() - t0;
    }

    void commit() override {
        if (!cb_ || per_kernel) return;
        @autoreleasepool {
            end_encoder();
            if (spin_wait && !marked_) [cb_ encodeSignalEvent:ev2_ value:++sv_];
            sent_v_ = sv_;
            marked_ = false;
            [cb_ commit];
            sent_.push_back(cb_); sent_t_.push_back(host_media_time());
            open_gate();
        }
        cb_ = nil;
        enc_ = nil;
        queued_ = 0;
    }

    void flush_bridge() override {
        if (per_kernel || ev2_ == nil || ev3_ == nil || spin_wait || !cb_) { flush(); return; }
        @autoreleasepool {
            end_encoder();
            const uint64_t done = ++sv_;
            [cb_ encodeSignalEvent:ev2_ value:done];
            const uint64_t g = gate_ + 1;
            [cb_ encodeWaitForEvent:ev3_ value:g];
            marked_ = false;
            [cb_ commit];
            sent_.push_back(cb_); sent_t_.push_back(host_media_time());
            cb_ = nil;
            enc_ = nil;
            queued_ = 0;
            open_gate();  // the previous bridge sits before this buffer
            gate_ = g;
            gate_open_ = false;
            spin_to(done);
            harvest();
        }
    }

    // spin_wait: signal here, so the host may go on while the rest of this buffer runs
    void mark() override {
        if (!spin_wait || per_kernel) return;
        open_cb();
        end_encoder();
        [cb_ encodeSignalEvent:ev2_ value:++sv_];
        marked_ = true;
    }

    uint64_t signal_mark() override {
        if (per_kernel || ev2_ == nil) return 0;
        open_cb();
        end_encoder();
        [cb_ encodeSignalEvent:ev2_ value:++sv_];
        return sv_;
    }
    void spin_until(uint64_t v) override {
        if (per_kernel || ev2_ == nil || v == 0) { flush(); return; }
        commit();
        open_gate();
        spin_to(v);
        harvest();
    }
    // GPU time of the handed-over buffers that have completed; the others stay for later
    void harvest() {
        @autoreleasepool {
            std::vector<id<MTLCommandBuffer>> keep;
            std::vector<double> keep_t;
            for (size_t i = 0; i < sent_.size(); ++i) {
                id<MTLCommandBuffer> b = sent_[i];
                const double tc = i < sent_t_.size() ? sent_t_[i] : 0;
                const MTLCommandBufferStatus st = b.status;
                if (st == MTLCommandBufferStatusError)
                    QE_CHECK(false, "Metal command buffer failed: %s", b.error.localizedDescription.UTF8String);
                if (st == MTLCommandBufferStatusCompleted) account(b, tc);
                else { keep.push_back(b); keep_t.push_back(tc); }
            }
            sent_.swap(keep);
            sent_t_.swap(keep_t);
        }
    }

    // wait for the committed buffers only; with spin_wait the host spins on the event the last commit
    // signals and leaves the buffers' timing to flush()
    void wait_sent() override {
        if (sent_.empty() || per_kernel) return;
        open_gate();
        const double t0 = now_sec();
        if (spin_wait && sent_v_ > 0) {
            uint64_t spins = 0;
            while (ev2_.signaledValue < sent_v_) {
                if ((++spins & 1023) == 0) {
                    for (id<MTLCommandBuffer> b : sent_)
                        if (b.status == MTLCommandBufferStatusError)
                            QE_CHECK(false, "Metal command buffer failed: %s", b.error.localizedDescription.UTF8String);
                    QE_CHECK(now_sec() - t0 < 60.0, "GPU did not finish handed-over work in 60 s");
                }
            }
            wait_s += now_sec() - t0;
            return;
        }
        @autoreleasepool {
            for (id<MTLCommandBuffer> b : sent_) [b waitUntilCompleted];
            wait_s += now_sec() - t0;
            for (size_t i = 0; i < sent_.size(); ++i) {
                id<MTLCommandBuffer> b = sent_[i];
                if (b.status == MTLCommandBufferStatusError)
                    QE_CHECK(false, "Metal command buffer failed: %s", b.error.localizedDescription.UTF8String);
                account(b, i < sent_t_.size() ? sent_t_[i] : 0);
            }
            sent_.clear();
            sent_t_.clear();
        }
    }

    void flush() override {
        if (!cb_ && sent_.empty()) return;
        if (!cb_) open_gate();
        if (spin_flush && !per_kernel && ev2_ != nil && !spin_wait) {
            // round 37: an end-of-work event and a spin instead of waitUntilCompleted (wake-up latency)
            if (cb_) {
                const uint64_t v = signal_mark();
                spin_until(v);
                return;
            }
            // nothing queued: wait for what is still running
        }
        @autoreleasepool {
            const double t0 = now_sec();
            if (cb_) {
                end_encoder();
                marked_ = false;
                [cb_ commit];
                sent_.push_back(cb_); sent_t_.push_back(host_media_time());
            }
            open_gate();
            for (id<MTLCommandBuffer> b : sent_) [b waitUntilCompleted];
            wait_s += now_sec() - t0;
            for (size_t i = 0; i < sent_.size(); ++i) {
                id<MTLCommandBuffer> b = sent_[i];
                if (b.status == MTLCommandBufferStatusError)
                    QE_CHECK(false, "Metal command buffer failed: %s", b.error.localizedDescription.UTF8String);
                account(b, i < sent_t_.size() ? sent_t_[i] : 0);
            }
            sent_.clear();
            sent_t_.clear();
        }
        cb_ = nil;
        enc_ = nil;
        queued_ = 0;
    }

private:
    void open_cb() {
        if (!cb_) @autoreleasepool { cb_ = [m_.queue commandBufferWithUnretainedReferences]; }
    }
    void open_encoder() {
        open_cb();
        if (!enc_) @autoreleasepool {
            enc_conc_ = concurrent && !per_kernel;
            enc_ = [cb_ computeCommandEncoderWithDispatchType:enc_conc_ ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
            enc_n_ = 0;
        }
    }
    void end_encoder() {
        if (enc_) [enc_ endEncoding];
        enc_ = nil;
    }
    MetalCtx m_;
    id<MTLSharedEvent> ev_ = nil;
    id<MTLSharedEvent> ev2_ = nil;  // pipelined decode: end of handed-over work (spin_wait)
    id<MTLSharedEvent> ev3_ = nil;  // round 58 bridge: the device waits on it after a synced buffer
    uint64_t gate_ = 0;             // last bridge value encoded
    bool gate_open_ = true;         // the device has been let past gate_
    // let the device past the last bridge: called after every hand-over and before every wait
    void open_gate() {
        if (!gate_open_) { ev3_.signaledValue = gate_; gate_open_ = true; }
    }
    void spin_to(uint64_t v) {
        const double t0 = now_sec();
        uint64_t spins = 0;
        while (ev2_.signaledValue < v) {
            if ((++spins & 1023) == 0) {
                for (id<MTLCommandBuffer> b : sent_)
                    if (b.status == MTLCommandBufferStatusError)
                        QE_CHECK(false, "Metal command buffer failed: %s", b.error.localizedDescription.UTF8String);
                QE_CHECK(now_sec() - t0 < 60.0, "GPU did not reach mark %llu in 60 s", (unsigned long long)v);
            }
        }
        wait_s += now_sec() - t0;
    }
    uint64_t sv_ = 0, sent_v_ = 0;  // last value encoded; value the last handed-over buffer reaches
    bool marked_ = false;            // the open buffer has a mark (commit adds no end signal)
    size_t page_ = 16384;
    std::vector<id<MTLBuffer>> held_;
    std::vector<std::pair<void*, size_t>> maps_;
    id<MTLCommandBuffer> cb_ = nil;
    id<MTLComputeCommandEncoder> enc_ = nil;
    bool enc_conc_ = false;  // enc_ is a concurrent encoder
    int enc_n_ = 0;          // launches in enc_
    std::vector<id<MTLCommandBuffer>> sent_;  // committed early, not yet waited for
    std::vector<double> sent_t_;              // round 57: host time each was handed over (CACurrentMediaTime)
    double last_end_ = 0;                     // GPU end time of the last buffer accounted
    // round 57: GPU time, and the idle time before the GPU started the buffer (see Device::gap_s)
    void account(id<MTLCommandBuffer> b, double t_commit) {
        const double g = b.GPUEndTime - b.GPUStartTime;
        if (g > 0) gpu_s += g;
        if (t_commit > 0 && b.GPUStartTime > 0) {
            const double ready = std::max(t_commit, last_end_);
            if (b.GPUStartTime > ready) gap_s += b.GPUStartTime - ready;
        }
        if (b.GPUEndTime > last_end_) last_end_ = b.GPUEndTime;
        ++bufs_done;
    }
    int queued_ = 0;
};

}  // namespace

Device* make_metal_device(std::string* err) {
    @autoreleasepool {
        auto* d = new MetalDevice();
        if (!d->init(err)) { delete d; return nullptr; }
        return d;
    }
}

}  // namespace qe
