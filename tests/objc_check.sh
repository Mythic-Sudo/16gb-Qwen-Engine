#!/bin/bash
# Linux-only syntax check of Objective-C++ sources against stub Metal/Foundation headers.
cd "$(dirname "$0")/.."
rc=0
for f in "$@"; do
  clang++ -fsyntax-only -x objective-c++ -std=c++17 -fobjc-arc -fblocks -fobjc-runtime=gnustep-2.0 \
    -Itests/objc_stub -Isrc -Ibuild -Wno-objc-root-class "$f" || rc=1
done
exit $rc
