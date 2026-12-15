// Original code.
#include "metal_ctx.h"
#include "quant.h"
#include "metal_kernels.inc"
#include <cctype>
#include <chrono>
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

bool MetalCtx::load_optional() {
    if (opt_tried) return lib_opt != nil;
    opt_tried = true;
    if (getenv("QE_NO_TENSOR_OPS")) { opt_err = "turned off by QE_NO_TENSOR_OPS"; return false; }
    auto t0 = std::chrono::steady_clock::now();
    std::string src;
    for (const char* part : QE_METAL_SRC_PARTS) src += part;
    src += "\n";
    for (const char* part : QE_METAL_MPP_SRC_PARTS) src += part;
    MTLCompileOptions* o = [MTLCompileOptions new];
    @try {
        o.languageVersion = (MTLLanguageVersion)((4u << 16) | 0u);  // Metal 4.0: tensor operations
    } @catch (NSException* ex) {
        opt_err = "this OS has no Metal 4 shading language";
        std::fprintf(stderr, "metal: optional tensor-op kernels unavailable: %s\n", opt_err.c_str());
        return false;
    }
    NSError* e = nil;
    lib_opt = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:o error:&e];
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!lib_opt) {
        opt_err = e ? e.localizedDescription.UTF8String : "unknown compile error";
        std::string shown = opt_err.size() > 1500 ? opt_err.substr(0, 1500) + " ..." : opt_err;
        for (char& c : shown) if (c == '\n') c = ' ';
        std::fprintf(stderr, "metal: optional tensor-op kernels unavailable: %s\n", shown.c_str());
        return false;
    }
    std::fprintf(stderr, "metal: optional tensor-op kernels compiled (%.1f s)\n", sec);
    return true;
}

id<MTLComputePipelineState> MetalCtx::pipe(const std::string& name) {
    auto it = pipes.find(name);
    if (it != pipes.end()) return it->second;
    const bool opt = name.compare(0, 6, "gemmm_") == 0;
    if (opt && !load_optional()) { pipes[name] = nil; return nil; }
    id<MTLFunction> fn = [(opt ? lib_opt : lib) newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!fn) {
        std::fprintf(stderr, "metal: kernel %s not found in the library\n", name.c_str());
        pipes[name] = nil;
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
