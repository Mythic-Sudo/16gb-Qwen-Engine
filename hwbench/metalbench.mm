// Metal device facts and the GPU-side costs that decide the engine design:
// working-set limit, GPU memory bandwidth, command-buffer round trip, per-dispatch cost, and
// CPU<->GPU signalling latency inside one command buffer (MTLSharedEvent). Original code.
// Usage: metalbench [--json out.json]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <sys/sysctl.h>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <string>
#include <vector>
#include <chrono>

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static long long sysctl_ll(const char* name) {
    long long v = 0;
    size_t len = sizeof v;
    if (sysctlbyname(name, &v, &len, nullptr, 0) != 0) return -1;
    if (len == 4) { int x; memcpy(&x, &v, 4); return x; }
    return v;
}
static std::string sysctl_str(const char* name) {
    char buf[256] = {0};
    size_t len = sizeof buf;
    if (sysctlbyname(name, buf, &len, nullptr, 0) != 0) return "";
    return buf;
}
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

// Compute peaks for the prefill estimate, compiled separately so a compile problem here cannot
// take the bandwidth probes down with it.
static const char* PEAK_SRC = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void fma_peak(device float* o [[buffer(0)]], constant uint& iters [[buffer(1)]],
                     uint id [[thread_position_in_grid]]) {
    float4 a0 = float4(float(id) * 1e-7f), a1 = a0 + 1e-3f, a2 = a0 + 2e-3f, a3 = a0 + 3e-3f;
    const float4 b = float4(0.999f), c = float4(1e-4f);
    for (uint i = 0; i < iters; ++i) {
        a0 = fma(a0, b, c); a1 = fma(a1, b, c); a2 = fma(a2, b, c); a3 = fma(a3, b, c);
        a0 = fma(a0, b, c); a1 = fma(a1, b, c); a2 = fma(a2, b, c); a3 = fma(a3, b, c);
    }
    o[id] = dot(a0 + a1 + a2 + a3, float4(1.0f));
}
template <typename T>
kernel void mma_peak(device T* o [[buffer(0)]], constant uint& iters [[buffer(1)]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]],
                     uint sgs [[simdgroups_per_threadgroup]]) {
    simdgroup_matrix<T, 8, 8> a = simdgroup_matrix<T, 8, 8>(T(0.5));
    simdgroup_matrix<T, 8, 8> b = simdgroup_matrix<T, 8, 8>(T(0.25));
    simdgroup_matrix<T, 8, 8> c0 = simdgroup_matrix<T, 8, 8>(T(0)), c1 = c0, c2 = c0, c3 = c0;
    for (uint i = 0; i < iters; ++i) {
        simdgroup_multiply_accumulate(c0, a, b, c0);
        simdgroup_multiply_accumulate(c1, a, b, c1);
        simdgroup_multiply_accumulate(c2, a, b, c2);
        simdgroup_multiply_accumulate(c3, a, b, c3);
    }
    simdgroup_matrix<T, 8, 8> r;
    simdgroup_multiply_accumulate(r, c0, c1, c2);
    simdgroup_multiply_accumulate(r, r, c3, c0);
    simdgroup_store(r, o + ulong(tg * sgs + sg) * 64, 8);
}
template [[host_name("mma_peak_f16")]] kernel void mma_peak<half>(device half*, constant uint&, uint, uint, uint);
template [[host_name("mma_peak_f32")]] kernel void mma_peak<float>(device float*, constant uint&, uint, uint, uint);
)MSL";

static const char* KSRC = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void bw_read(device const float4* src [[buffer(0)]], device float* out [[buffer(1)]],
                    constant uint& n4 [[buffer(2)]], uint gid [[thread_position_in_grid]],
                    uint gsz [[threads_per_grid]]) {
    float4 acc = 0;
    for (uint i = gid; i < n4; i += gsz) acc += src[i];
    if (acc.x == 123456.0f) out[gid & 1023] = acc.y + acc.z + acc.w;
}
kernel void bw_copy(device const float4* src [[buffer(0)]], device float4* dst [[buffer(1)]],
                    constant uint& n4 [[buffer(2)]], uint gid [[thread_position_in_grid]],
                    uint gsz [[threads_per_grid]]) {
    for (uint i = gid; i < n4; i += gsz) dst[i] = src[i];
}
kernel void tiny(device uint* x [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid == 0) x[0] += 1;
}
)MSL";

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string json;
        for (int i = 1; i + 1 < argc; ++i) if (!strcmp(argv[i], "--json")) json = argv[i + 1];
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no Metal device\n"); return 1; }
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:KSRC] options:nil error:&err];
        if (!lib) { fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> p_read = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bw_read"] error:&err];
        id<MTLComputePipelineState> p_copy = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bw_copy"] error:&err];
        id<MTLComputePipelineState> p_tiny = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tiny"] error:&err];
        id<MTLCommandQueue> q = [dev newCommandQueue];

        long long memsize = sysctl_ll("hw.memsize");
        printf("device                 %s\n", dev.name.UTF8String);
        printf("cpu                    %s  P-cores %lld  E-cores %lld\n", sysctl_str("machdep.cpu.brand_string").c_str(),
               sysctl_ll("hw.perflevel0.physicalcpu"), sysctl_ll("hw.perflevel1.physicalcpu"));
        printf("hw.memsize             %.2f GB\n", memsize / 1e9);
        printf("iogpu.wired_limit_mb   %lld (0 = default)\n", sysctl_ll("iogpu.wired_limit_mb"));
        printf("recommendedMaxWorkingSetSize %.2f GB\n", dev.recommendedMaxWorkingSetSize / 1e9);
        printf("maxBufferLength        %.2f GB\n", dev.maxBufferLength / 1e9);
        printf("hasUnifiedMemory       %d\n", (int)dev.hasUnifiedMemory);
        printf("maxThreadgroupMemory   %lu B\n", (unsigned long)dev.maxThreadgroupMemoryLength);
        printf("threadExecutionWidth   %lu  maxThreadsPerTG %lu\n", (unsigned long)p_read.threadExecutionWidth,
               (unsigned long)p_read.maxTotalThreadsPerThreadgroup);
        printf("family Apple9 %d Apple10 %d\n", (int)[dev supportsFamily:MTLGPUFamilyApple9],
               (int)[dev supportsFamily:(MTLGPUFamily)1010]);

        // --- bandwidth
        const size_t bytes = 1ull << 30;
        id<MTLBuffer> a = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> o = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        memset(a.contents, 1, bytes);
        memset(b.contents, 0, bytes);
        uint32_t n4 = (uint32_t)(bytes / 16);
        auto gpu_time = [&](id<MTLComputePipelineState> ps, id<MTLBuffer> x, id<MTLBuffer> y, NSUInteger threads) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:ps];
            [e setBuffer:x offset:0 atIndex:0];
            [e setBuffer:y offset:0 atIndex:1];
            [e setBytes:&n4 length:4 atIndex:2];
            [e dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return cb.GPUEndTime - cb.GPUStartTime;
        };
        double best_read = 0, best_copy = 0;
        NSUInteger best_threads = 0;
        for (NSUInteger threads : {16384ul, 65536ul, 262144ul, 1048576ul}) {
            for (int rep = 0; rep < 5; ++rep) {
                double t = gpu_time(p_read, a, o, threads);
                double gbs = bytes / t / 1e9;
                if (gbs > best_read) { best_read = gbs; best_threads = threads; }
                t = gpu_time(p_copy, a, b, threads);
                best_copy = std::max(best_copy, 2.0 * bytes / t / 1e9);
            }
        }
        printf("GPU read bandwidth     %.1f GB/s (best of grids, %lu threads)\n", best_read, (unsigned long)best_threads);
        printf("GPU copy bandwidth     %.1f GB/s (read+write traffic)\n", best_copy);

        // --- empty command buffer round trip (commit -> completed, CPU wall clock)
        std::vector<double> rt;
        for (int i = 0; i < 300; ++i) {
            double t0 = now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_tiny];
            [e setBuffer:o offset:0 atIndex:0];
            [e dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            rt.push_back((now() - t0) * 1e6);
        }
        double cb_rt = median(rt);
        printf("cmdbuf round trip      %.1f us median (1 tiny dispatch, commit+wait)\n", cb_rt);

        // --- per-dispatch cost: many tiny dispatches in one encoder
        const int ND = 2000;
        double enc_us = 0, gpu_us_per = 0;
        {
            std::vector<double> e_t, g_t;
            for (int rep = 0; rep < 5; ++rep) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                double t0 = now();
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:p_tiny];
                [e setBuffer:o offset:0 atIndex:0];
                for (int i = 0; i < ND; ++i)
                    [e dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e endEncoding];
                e_t.push_back((now() - t0) * 1e6 / ND);
                [cb commit];
                [cb waitUntilCompleted];
                g_t.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / ND);
            }
            enc_us = median(e_t);
            gpu_us_per = median(g_t);
        }
        printf("per dispatch           CPU encode %.2f us, GPU %.2f us (serial dependent tiny kernels)\n", enc_us, gpu_us_per);

        // --- shared-event ping-pong inside one live command buffer: CPU signals, GPU runs, GPU signals
        double ev_us = 0;
        {
            id<MTLSharedEvent> ev = [dev newSharedEvent];
            const int N = 200;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            for (int i = 0; i < N; ++i) {
                [cb encodeWaitForEvent:ev value:(uint64_t)(2 * i + 1)];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:p_tiny];
                [e setBuffer:o offset:0 atIndex:0];
                [e dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e endEncoding];
                [cb encodeSignalEvent:ev value:(uint64_t)(2 * i + 2)];
            }
            [cb commit];
            std::vector<double> lat;
            for (int i = 0; i < N; ++i) {
                double t0 = now();
                ev.signaledValue = (uint64_t)(2 * i + 1);
                while (ev.signaledValue < (uint64_t)(2 * i + 2)) { }
                lat.push_back((now() - t0) * 1e6);
            }
            [cb waitUntilCompleted];
            ev_us = median(lat);
        }
        printf("shared-event ping-pong %.1f us median (CPU signal -> GPU kernel -> CPU sees GPU signal)\n", ev_us);

        // --- compute peaks (for the prefill estimate)
        double fma_tflops = -1, mma16_tflops = -1, mma32_tflops = -1;
        {
            NSError* perr = nil;
            id<MTLLibrary> plib = [dev newLibraryWithSource:[NSString stringWithUTF8String:PEAK_SRC] options:nil error:&perr];
            if (!plib) {
                printf("compute peak kernels did not compile: %s\n", perr ? perr.localizedDescription.UTF8String : "?");
            } else {
                auto timed = [&](const char* name, uint32_t iters, NSUInteger groups, NSUInteger tpg, size_t out_bytes) -> double {
                    id<MTLFunction> fn = [plib newFunctionWithName:[NSString stringWithUTF8String:name]];
                    if (!fn) return -1;
                    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&perr];
                    if (!ps) return -1;
                    id<MTLBuffer> ob = [dev newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
                    double best = 1e30;
                    for (int rep = 0; rep < 4; ++rep) {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        [e setComputePipelineState:ps];
                        [e setBuffer:ob offset:0 atIndex:0];
                        [e setBytes:&iters length:4 atIndex:1];
                        [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                        [e endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
                        best = std::min(best, cb.GPUEndTime - cb.GPUStartTime);
                    }
                    return best;
                };
                const NSUInteger G = 1024, T = 256;
                double t = timed("fma_peak", 4096, G, T, G * T * 4);
                if (t > 0) fma_tflops = (double)G * T * 4096 * 8 * 4 * 2 / t / 1e12;
                t = timed("mma_peak_f16", 2048, G, T, G * (T / 32) * 64 * 2);
                if (t > 0) mma16_tflops = (double)G * (T / 32) * 2048 * 4 * 1024 / t / 1e12;
                t = timed("mma_peak_f32", 2048, G, T, G * (T / 32) * 64 * 4);
                if (t > 0) mma32_tflops = (double)G * (T / 32) * 2048 * 4 * 1024 / t / 1e12;
                printf("compute peaks          fp32 FMA %.2f TFLOPS, simdgroup matrix f16 %.2f, f32 %.2f TFLOPS\n",
                       fma_tflops, mma16_tflops, mma32_tflops);
            }
        }

        if (!json.empty()) {
            FILE* f = fopen(json.c_str(), "w");
            if (f) {
                fprintf(f,
                        "{\"device\": \"%s\", \"memsize\": %lld, \"wired_limit_mb\": %lld, \"recommendedMaxWorkingSetSize\": %llu, "
                        "\"maxBufferLength\": %llu, \"gpu_read_GBps\": %.3f, \"gpu_copy_GBps\": %.3f, \"cmdbuf_roundtrip_us\": %.3f, "
                        "\"dispatch_encode_us\": %.4f, \"dispatch_gpu_us\": %.4f, \"event_pingpong_us\": %.3f, "
                        "\"pcores\": %lld, \"ecores\": %lld, \"fma_TFLOPS\": %.3f, \"mma_f16_TFLOPS\": %.3f, \"mma_f32_TFLOPS\": %.3f}\n",
                        dev.name.UTF8String, memsize, sysctl_ll("iogpu.wired_limit_mb"),
                        (unsigned long long)dev.recommendedMaxWorkingSetSize, (unsigned long long)dev.maxBufferLength,
                        best_read, best_copy, cb_rt, enc_us, gpu_us_per, ev_us, sysctl_ll("hw.perflevel0.physicalcpu"),
                        sysctl_ll("hw.perflevel1.physicalcpu"), fma_tflops, mma16_tflops, mma32_tflops);
                fclose(f);
            }
        }
    }
    return 0;
}
