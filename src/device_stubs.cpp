// Weak fallbacks for the device factories: a binary that does not link the Metal or the shim
// device gets nullptr. Original code.
#include "device.h"

namespace qe {
__attribute__((weak)) Device* make_metal_device(std::string* err) {
    if (err) *err = "this build has no Metal device";
    return nullptr;
}
__attribute__((weak)) Device* make_shim_device() { return nullptr; }
}  // namespace qe
