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

    bool init(std::string* err);
    id<MTLComputePipelineState> pipe(const std::string& name);  // nil if missing
    id<MTLBuffer> buffer(size_t bytes);                          // shared storage
};

// kernel name for a GGUF tensor type, e.g. "gemv_iq3_xxs"; empty if unsupported
std::string gemv_kernel_name(uint32_t type);

}  // namespace qe
