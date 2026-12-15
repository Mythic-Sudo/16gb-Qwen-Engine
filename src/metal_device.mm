// Device on Metal: launches go into one compute encoder of one command buffer until flush().
// Buffers use shared storage (CPU and GPU see the same memory). Large allocations come from
// anonymous mmap wrapped without a copy, so pages are committed only when first written (lazy
// KV growth). Original code.
#include "device.h"
#include "metal_ctx.h"
#include "common.h"
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace qe {
namespace {

class MetalDevice : public Device {
public:
    bool init(std::string* err) {
        if (!m_.init(err)) return false;
        page_ = (size_t)getpagesize();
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

    bool has_kernel(const std::string& k) const override { return const_cast<MetalCtx&>(m_).pipe(k) != nil; }

    uint32_t max_threads(const std::string& k) const override {
        id<MTLComputePipelineState> p = const_cast<MetalCtx&>(m_).pipe(k);
        return p != nil ? (uint32_t)p.maxTotalThreadsPerThreadgroup : 0;
    }

    void launch(const Launch& l) override {
        id<MTLComputePipelineState> p = m_.pipe(l.fn);
        QE_CHECK(p != nil, "no Metal kernel %s", l.fn.c_str());
        if (!cb_) {
            @autoreleasepool {
                cb_ = [m_.queue commandBufferWithUnretainedReferences];
                enc_ = [cb_ computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            }
        }
        [enc_ setComputePipelineState:p];
        for (size_t i = 0; i < l.args.size(); ++i) {
            const KArg& a = l.args[i];
            if (a.buf) [enc_ setBuffer:(__bridge id<MTLBuffer>)a.buf->native offset:a.off atIndex:i];
            else [enc_ setBytes:a.bytes.data() length:a.bytes.size() atIndex:i];
        }
        if (l.tg_mem) [enc_ setThreadgroupMemoryLength:(l.tg_mem + 15) / 16 * 16 atIndex:0];
        MTLSize grid = MTLSizeMake(l.grid[0], l.grid[1], l.grid[2]);
        MTLSize tg = MTLSizeMake(l.tg[0], l.tg[1], l.tg[2]);
        if (l.by_threads) [enc_ dispatchThreads:grid threadsPerThreadgroup:tg];
        else [enc_ dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        ++queued_;
        ++launches_total;
        if (!per_kernel && commit_every > 0 && queued_ >= commit_every) {
            // command buffers of one queue run in order, and buffers are hazard-tracked, so a
            // later buffer sees this one's writes
            @autoreleasepool {
                [enc_ endEncoding];
                [cb_ commit];
                sent_.push_back(cb_);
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

    void commit() override {
        if (!cb_ || per_kernel) return;
        @autoreleasepool {
            [enc_ endEncoding];
            [cb_ commit];
            sent_.push_back(cb_);
        }
        cb_ = nil;
        enc_ = nil;
        queued_ = 0;
    }

    void flush() override {
        if (!cb_ && sent_.empty()) return;
        @autoreleasepool {
            const double t0 = now_sec();
            if (cb_) {
                [enc_ endEncoding];
                [cb_ commit];
                sent_.push_back(cb_);
            }
            for (id<MTLCommandBuffer> b : sent_) [b waitUntilCompleted];
            wait_s += now_sec() - t0;
            for (id<MTLCommandBuffer> b : sent_) {
                if (b.status == MTLCommandBufferStatusError)
                    QE_CHECK(false, "Metal command buffer failed: %s", b.error.localizedDescription.UTF8String);
                const double g = b.GPUEndTime - b.GPUStartTime;
                if (g > 0) gpu_s += g;
            }
            sent_.clear();
        }
        cb_ = nil;
        enc_ = nil;
        queued_ = 0;
    }

private:
    MetalCtx m_;
    size_t page_ = 16384;
    std::vector<id<MTLBuffer>> held_;
    std::vector<std::pair<void*, size_t>> maps_;
    id<MTLCommandBuffer> cb_ = nil;
    id<MTLComputeCommandEncoder> enc_ = nil;
    std::vector<id<MTLCommandBuffer>> sent_;  // committed early, not yet waited for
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
