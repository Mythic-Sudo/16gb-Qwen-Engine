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

// Compiles kernels.metal plus one extra source as Metal 4.0. Returns nil (and sets *why) on failure.
static id<MTLLibrary> compile_metal4(id<MTLDevice> dev, const char* const* extra, size_t nextra, const char* what,
                                     std::string* why, const std::string& prefix = "") {
    auto t0 = std::chrono::steady_clock::now();
    std::string src = prefix;
    for (const char* part : QE_METAL_SRC_PARTS) src += part;
    src += "\n";
    for (size_t i = 0; i < nextra; ++i) src += extra[i];
    MTLCompileOptions* o = [MTLCompileOptions new];
    @try {
        o.languageVersion = (MTLLanguageVersion)((4u << 16) | 0u);  // Metal 4.0: tensor operations
    } @catch (NSException* ex) {
        *why = "this OS has no Metal 4 shading language";
        std::fprintf(stderr, "metal: optional %s unavailable: %s\n", what, why->c_str());
        return nil;
    }
    NSError* e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:o error:&e];
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!lib) {
        *why = e ? e.localizedDescription.UTF8String : "unknown compile error";
        std::string shown = why->size() > 1500 ? why->substr(0, 1500) + " ..." : *why;
        for (char& c : shown) if (c == '\n') c = ' ';
        std::fprintf(stderr, "metal: optional %s unavailable: %s\n", what, shown.c_str());
        return nil;
    }
    std::fprintf(stderr, "metal: optional %s compiled (%.1f s)\n", what, sec);
    return lib;
}

bool MetalCtx::load_optional() {
    if (opt_tried) return lib_opt != nil;
    opt_tried = true;
    if (getenv("QE_NO_TENSOR_OPS")) { opt_err = "turned off by QE_NO_TENSOR_OPS"; return false; }
    lib_opt = compile_metal4(dev, QE_METAL_MPP_SRC_PARTS, sizeof(QE_METAL_MPP_SRC_PARTS) / sizeof(QE_METAL_MPP_SRC_PARTS[0]),
                             "tensor-op kernels", &opt_err);
    return lib_opt != nil;
}

bool MetalCtx::load_optional2() {
    if (opt2_tried) return lib_opt2 != nil;
    opt2_tried = true;
    if (getenv("QE_NO_TENSOR_OPS")) { opt2_err = "turned off by QE_NO_TENSOR_OPS"; return false; }
    lib_opt2 = compile_metal4(dev, QE_METAL_MPP_SRC_PARTS, sizeof(QE_METAL_MPP_SRC_PARTS) / sizeof(QE_METAL_MPP_SRC_PARTS[0]),
                              "tensor-op kernels (64 x 128 tiles)", &opt2_err, "#define QE_MPP2\n");
    return lib_opt2 != nil;
}

bool MetalCtx::load_att() {
    if (att_tried) return lib_att != nil;
    att_tried = true;
    if (getenv("QE_NO_TENSOR_OPS")) { att_err = "turned off by QE_NO_TENSOR_OPS"; return false; }
    lib_att = compile_metal4(dev, QE_METAL_ATT_SRC_PARTS, sizeof(QE_METAL_ATT_SRC_PARTS) / sizeof(QE_METAL_ATT_SRC_PARTS[0]),
                             "tensor-op attention kernels", &att_err);
    return lib_att != nil;
}

bool MetalCtx::load_att3() {
    if (att3_tried) return lib_att3 != nil;
    att3_tried = true;
    if (getenv("QE_NO_TENSOR_OPS")) { att3_err = "turned off by QE_NO_TENSOR_OPS"; return false; }
    lib_att3 = compile_metal4(dev, QE_METAL_ATT_SRC_PARTS, sizeof(QE_METAL_ATT_SRC_PARTS) / sizeof(QE_METAL_ATT_SRC_PARTS[0]),
                              "tensor-op attention kernels (query rows from device memory)", &att3_err, "#define QE_ATTM3\n");
    return lib_att3 != nil;
}

bool MetalCtx::load_att2() {
    if (att2_tried) return lib_att2 != nil;
    att2_tried = true;
    if (getenv("QE_NO_TENSOR_OPS")) { att2_err = "turned off by QE_NO_TENSOR_OPS"; return false; }
    lib_att2 = compile_metal4(dev, QE_METAL_ATT_SRC_PARTS, sizeof(QE_METAL_ATT_SRC_PARTS) / sizeof(QE_METAL_ATT_SRC_PARTS[0]),
                              "tensor-op attention kernels (64 keys per step)", &att2_err, "#define QE_ATTM2\n");
    return lib_att2 != nil;
}

id<MTLLibrary> MetalCtx::load_dec(const std::string& name) {
    auto it = lib_dec.find(name);
    if (it != lib_dec.end()) return it->second;
    int v = name == "attd16_256" ? 1 : name == "attd8_256" ? 2 : name == "attd16s8_256" ? 3 : name == "attd16s8p_256" ? 4 : name == "attd16p_256" ? 5 : 0;
    id<MTLLibrary> l = nil;
    if (getenv("QE_NO_TENSOR_OPS")) dec_err = "turned off by QE_NO_TENSOR_OPS";
    else if (v == 0) dec_err = "unknown decode attention kernel " + name;
    else l = compile_metal4(dev, QE_METAL_DEC_SRC_PARTS, sizeof(QE_METAL_DEC_SRC_PARTS) / sizeof(QE_METAL_DEC_SRC_PARTS[0]),
                            ("tensor-op decode attention " + name).c_str(), &dec_err, "#define QE_ATTD_VARIANT " + std::to_string(v) + "\n");
    lib_dec[name] = l;
    return l;
}

id<MTLComputePipelineState> MetalCtx::pipe(const std::string& name) {
    auto it = pipes.find(name);
    if (it != pipes.end()) return it->second;
    const bool opt = name.compare(0, 6, "gemmm_") == 0, att = name.compare(0, 5, "attm_") == 0, dec = name.compare(0, 4, "attd") == 0;
    const bool opt2 = name.compare(0, 7, "gemmm2_") == 0, att2 = name.compare(0, 6, "attm2_") == 0, att3 = name.compare(0, 6, "attm3_") == 0;
    id<MTLLibrary> ldec = dec ? load_dec(name) : nil;
    if ((opt && !load_optional()) || (opt2 && !load_optional2()) || (att && !load_att()) || (att2 && !load_att2()) || (att3 && !load_att3()) || (dec && ldec == nil)) { pipes[name] = nil; return nil; }
    id<MTLFunction> fn = [(opt ? lib_opt : opt2 ? lib_opt2 : att ? lib_att : att2 ? lib_att2 : att3 ? lib_att3 : dec ? ldec : lib) newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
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
