// Original code.
#include "metal_ctx.h"
#include "quant.h"
#include "metal_kernels.inc"
#include <cctype>
#include <cstdio>
#include <cstdlib>

namespace qe {

bool MetalCtx::init(std::string* err) {
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) { *err = "no Metal device"; return false; }
    queue = [dev newCommandQueue];
    std::string src;
    for (const char* part : QE_METAL_SRC_PARTS) src += part;
    NSError* e = nil;
    lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:nil error:&e];
    if (!lib) {
        *err = std::string("Metal compile failed: ") + (e ? e.localizedDescription.UTF8String : "?");
        return false;
    }
    if (e && getenv("QE_METAL_WARNINGS")) std::fprintf(stderr, "metal: compiler messages: %s\n", e.localizedDescription.UTF8String);
    return true;
}

id<MTLComputePipelineState> MetalCtx::pipe(const std::string& name) {
    auto it = pipes.find(name);
    if (it != pipes.end()) return it->second;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!fn) {
        std::fprintf(stderr, "metal: kernel %s not found in the library\n", name.c_str());
        return nil;
    }
    NSError* e = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!p)
        std::fprintf(stderr, "metal: pipeline %s failed: %s\n", name.c_str(),
                     e ? [[e localizedDescription] UTF8String] : "(no error text)");
    pipes[name] = p;
    return p;
}

id<MTLBuffer> MetalCtx::buffer(size_t bytes) {
    return [dev newBufferWithLength:(bytes ? bytes : 16) options:MTLResourceStorageModeShared];
}

std::string gemv_kernel_name(uint32_t type) {
    const char* n = qname(type);
    if (!n || !qtraits(type).dequant) return "";
    std::string s = "gemv_";
    for (const char* p = n; *p; ++p) s += (char)std::tolower((unsigned char)*p);
    return s;
}

}  // namespace qe
