// Metal context: device, queue, runtime-compiled library, pipeline cache. Original code.
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <map>
#include <string>

namespace qe {

struct MetalCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    // optional second library: kernels.metal plus kernels_mpp.metal (Metal 4 tensor operations),
    // compiled on the first request for a "gemmm_" kernel; nil (and opt_err set) if it fails
    id<MTLLibrary> lib_opt = nil;
    bool opt_tried = false;
    std::string opt_err;
    // round 31: the 64 x 128 tensor-op tile ("gemmm2_"), its own library from the same source
    id<MTLLibrary> lib_opt2 = nil;
    bool opt2_tried = false;
    std::string opt2_err;
    bool load_optional2();
    bool load_optional();
    // optional third library: kernels.metal plus kernels_mpp_attn.metal (prompt attention on tensor
    // operations), compiled on the first request for an "attm_" kernel, apart from the GEMM library so
    // a failure in one leaves the other
    id<MTLLibrary> lib_att = nil;
    bool att_tried = false;
    std::string att_err;
    bool load_att();
    // round 35: "attm2_" kernels, the same source compiled again with QE_ATTM2 defined
    id<MTLLibrary> lib_att2 = nil;
    bool att2_tried = false;
    std::string att2_err;
    bool load_att2();
    // round 39: "attm3_" kernels (query rows read from device memory, 128 dims per K/V load), QE_ATTM3
    id<MTLLibrary> lib_att3 = nil;
    bool att3_tried = false;
    std::string att3_err;
    bool load_att3();
    // optional decode attention libraries: kernels.metal plus kernels_mpp_dec.metal, one per "attd"
    // kernel (each compiled with its own QE_ATTD_VARIANT), so a variant that fails leaves the rest
    std::map<std::string, id<MTLLibrary>> lib_dec;
    std::string dec_err;
    id<MTLLibrary> load_dec(const std::string& name);

    bool init(std::string* err);
    id<MTLComputePipelineState> pipe(const std::string& name);  // nil if missing
    id<MTLBuffer> buffer(size_t bytes);                          // shared storage
};

// kernel name for a GGUF tensor type, e.g. "gemv_iq3_xxs"; empty if unsupported
std::string gemv_kernel_name(uint32_t type);

}  // namespace qe
