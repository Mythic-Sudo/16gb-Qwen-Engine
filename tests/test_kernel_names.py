#!/usr/bin/env python3
"""Every kernel name the host code asks for exists in src/kernels.metal and in the embedded
copy that the Metal build compiles (build/metal_kernels.inc). Round 6 shipped a stale embedded
copy and the Mac reported "no kernel router_topk"; this test catches that class of bug. Original code."""
import os, re, subprocess, sys

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
src = open(os.path.join(root, "src", "kernels.metal")).read()
have = set(re.findall(r"kernel\s+void\s+(\w+)", src))
# template instances are named by host_name("...") or by a quoted name passed to an instancing macro
have |= set(re.findall(r'"([a-z][a-z0-9_]*)"\)', src))
for extra in ("kernels_mpp.metal", "kernels_mpp_attn.metal", "kernels_mpp_dec.metal"):  # optional libraries (tensor operations)
    t = open(os.path.join(root, "src", extra)).read()
    have |= set(re.findall(r"kernel\s+void\s+(\w+)", t)) | set(re.findall(r'"([a-z][a-z0-9_]*)"\)', t))
want = set()
for f in ("gpu_model.cpp", "gpu_test.mm", "metal_device.mm"):
    p = os.path.join(root, "src", f)
    if not os.path.exists(p):
        continue
    t = open(p).read()
    for n in re.findall(r'\bfn = "([a-z0-9_]+)"', t) + re.findall(r'run_k\(m, "([a-z0-9_]+)"', t):
        if not n.endswith("_"):  # prefixes completed at run time (gemm_<format>)
            want.add(n)
missing = sorted(want - have)
# embed into a scratch file: build/metal_kernels.inc also holds the optional libraries' sources
emb = subprocess.run([sys.executable, os.path.join(root, "tools", "embed.py"), os.path.join(root, "src", "kernels.metal"), "QE_METAL_SRC"],
                     stdout=subprocess.PIPE, check=True).stdout.decode()
# names cut by a chunk boundary still compile (the chunks are joined); check on the joined text
joined = "".join(re.findall(r'R"QEMSL\((.*?)\)QEMSL"', emb, re.S))
emb_have = set(re.findall(r"kernel\s+void\s+(\w+)", joined))
stale = sorted(set(re.findall(r"kernel\s+void\s+(\w+)", src)) - emb_have)
for n in missing:
    print("FAIL host asks for kernel %s, which kernels.metal does not define" % n)
for n in stale:
    print("FAIL embedded Metal source lacks kernel %s" % n)
for name in ("src/metal_kernels.inc", "src/tensor_map_def.inc"):
    if os.path.exists(os.path.join(root, name)):
        print("FAIL %s exists; generated files belong in build/ only" % name)
        missing.append(name)
print("test_kernel_names: %s (%d kernels asked for, %d defined)" % ("ok" if not missing and not stale else "FAIL", len(want), len(have)))
sys.exit(1 if missing or stale else 0)
