#!/bin/bash
# Linux-only: syntax/type check of kernels.metal as C++ via tests/msl_shim (MSL semantics erased).
cd "$(dirname "$0")/.."; mkdir -p build
python3 - <<'PY'
import re
s=open('src/kernels.metal').read()
t=open('src/iq_tables.inc').read().replace("static const uint64_t","constant ulong").replace("static const uint32_t","constant uint")
s=s.replace("#pragma QE_TABLES",t)
s=re.sub(r'template \[\[host_name\(([^)]*)\)\]\] kernel', 'template', s)
s=s.replace('[[threadgroup(0)]]','')
open('build/qe_msl_shim.cpp','w').write(s)
PY
clang++ -fsyntax-only -std=c++17 -Wall -Wno-unknown-attributes -Wno-unused-function -Itests/msl_shim -x c++ build/qe_msl_shim.cpp
