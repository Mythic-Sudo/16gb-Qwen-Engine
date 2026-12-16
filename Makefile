# qe build. macOS: full build incl. Metal tools. Linux: portable parts only (compile checks/tests).
UNAME := $(shell uname -s)
ifeq ($(origin CXX),default)
CXX = clang++
endif
PYTHON ?= python3
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter -g
ifeq ($(UNAME),Darwin)
  CXXFLAGS += -mcpu=native
  OBJCXXFLAGS = $(CXXFLAGS) -fobjc-arc
  FRAMEWORKS = -framework Metal -framework Foundation
else
  CXXFLAGS += -march=native
endif
LDFLAGS += -lpthread

CORE = src/prefix_store.cpp src/gguf.cpp src/quant.cpp src/model_info.cpp src/io_pool.cpp src/tokenizer.cpp src/arch.cpp src/expert_cache.cpp src/cpu_model.cpp \
       src/gpu_model.cpp src/device_stubs.cpp
CORE_OBJ = $(CORE:src/%.cpp=build/%.o)
SERVER_SRC = src/json.cpp src/http.cpp src/chat.cpp
SERVER_OBJ = $(SERVER_SRC:src/%.cpp=build/%.o)

PORTABLE = build/qe build/qe-server build/ssdbench build/cpubw build/test_quant build/test_toolstream build/qe-shim
MAC_ONLY = build/metalbench build/qe-gpu

ifeq ($(UNAME),Darwin)
all: $(PORTABLE) $(MAC_ONLY)
else
all: $(PORTABLE)
endif

build:
	mkdir -p build

build/%.o: src/%.cpp src/*.h | build
	$(CXX) $(CXXFLAGS) -Ibuild -c $< -o $@

ifeq ($(UNAME),Darwin)
DEVICE_OBJ = build/metal_device.o build/metal_ctx.o
DEVICE_LIBS = $(FRAMEWORKS)
build/metal_device.o: src/metal_device.mm src/metal_ctx.h src/device.h | build
	$(CXX) $(OBJCXXFLAGS) -Isrc -c $< -o $@
build/metal_ctx.o: src/metal_ctx.mm src/metal_ctx.h build/metal_kernels.inc | build
	$(CXX) $(OBJCXXFLAGS) -Isrc -Ibuild -c $< -o $@
else
DEVICE_OBJ =
DEVICE_LIBS =
endif

build/qe: build/qe_main.o $(CORE_OBJ) $(DEVICE_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS) $(DEVICE_LIBS)

# kernels.metal compiled as C++ and run on CPU threads: the device forward pass testable anywhere
build/shim_device.o: tests/shim_device.cpp src/kernels.metal src/iq_tables.inc src/device.h tests/msl_shim/metal_stdlib tests/msl_check.sh | build
	bash tests/msl_check.sh
	clang++ -O2 -std=c++17 -Wno-unknown-attributes -Itests/msl_shim -Isrc -Ibuild -c tests/shim_device.cpp -o $@

build/qe-shim: build/qe_main.o $(CORE_OBJ) build/shim_device.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

build/qe-server: build/server_main.o $(SERVER_OBJ) $(CORE_OBJ) $(DEVICE_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS) $(DEVICE_LIBS)

# round 55: the server on the CPU-thread shim device (Linux tests of the device path behind the server)
build/qe-server-shim: build/server_main.o $(SERVER_OBJ) $(CORE_OBJ) build/shim_device.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

build/test_quant: tests/test_quant.cpp $(CORE_OBJ)
	$(CXX) $(CXXFLAGS) -Isrc $^ -o $@ $(LDFLAGS)

build/test_toolstream: tests/test_toolstream.cpp build/chat.o build/json.o | build
	$(CXX) $(CXXFLAGS) -Isrc $^ -o $@ $(LDFLAGS)

build/ssdbench: hwbench/ssdbench.cpp src/io_pool.cpp src/common.h | build
	$(CXX) $(CXXFLAGS) -Isrc hwbench/ssdbench.cpp src/io_pool.cpp -o $@ $(LDFLAGS)

build/cpubw: hwbench/cpubw.cpp | build
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

build/metalbench: hwbench/metalbench.mm | build
	$(CXX) $(OBJCXXFLAGS) $< -o $@ $(FRAMEWORKS)

build/qe-gpu: src/gpu_test.mm src/metal_ctx.mm build/metal_kernels.inc src/*.h $(CORE_OBJ) | build
	$(CXX) $(OBJCXXFLAGS) -Isrc -Ibuild src/gpu_test.mm src/metal_ctx.mm $(CORE_OBJ) -o $@ $(FRAMEWORKS) $(LDFLAGS)

# Generated sources live in build/ only and are never shipped: a tarball gives every file the
# same time stamp, so a shipped copy would look up to date and hide newer kernels (round 6 bug).
build/tensor_map_def.inc: src/tensor_map.def | build
	python3 -c "import sys;d=open('src/tensor_map.def').read();sys.stdout.write('static const char* QE_TENSOR_MAP_DEF = R\"QEMAP('+d+')QEMAP\";\n')" > $@

build/arch.o: build/tensor_map_def.inc

# Metal shader source is embedded as a string and compiled at runtime (no Metal toolchain needed)
build/metal_kernels.inc: src/kernels.metal src/kernels_mpp.metal src/kernels_mpp_attn.metal src/kernels_mpp_dec.metal src/iq_tables.inc tools/embed.py | build
	python3 tools/embed.py src/kernels.metal QE_METAL_SRC > $@
	python3 tools/embed.py src/kernels_mpp.metal QE_METAL_MPP_SRC >> $@
	python3 tools/embed.py src/kernels_mpp_attn.metal QE_METAL_ATT_SRC >> $@
	python3 tools/embed.py src/kernels_mpp_dec.metal QE_METAL_DEC_SRC >> $@

build/test_msl_logic: tests/test_msl_logic.cpp src/kernels.metal src/iq_tables.inc tests/msl_check.sh $(CORE_OBJ) | build
	bash tests/msl_check.sh
	clang++ -O1 -std=c++17 -Wno-unknown-attributes -Itests/msl_shim -Isrc -Ibuild tests/test_msl_logic.cpp $(CORE_OBJ) -o $@

build/test_msl_exec: tests/test_msl_exec.cpp src/kernels.metal src/iq_tables.inc tests/msl_check.sh tests/msl_shim/metal_stdlib | build
	bash tests/msl_check.sh
	clang++ -O1 -std=c++17 -Wno-unknown-attributes -Itests/msl_shim -Isrc -Ibuild tests/test_msl_exec.cpp -o $@ -lpthread

check: all build/test_msl_logic build/test_msl_exec
	$(PYTHON) tests/test_kernel_names.py
	./build/test_quant
	./build/test_toolstream
	./build/test_msl_logic
	./build/test_msl_exec
	$(PYTHON) tests/test_gguf.py
	$(PYTHON) tests/test_tokenizer.py
	$(PYTHON) tests/test_cpu_model.py
	$(PYTHON) tests/test_gpu_glue.py
	$(PYTHON) tests/test_spec.py
	bash tests/test_server.sh

clean:
	rm -rf build

.PHONY: all check clean

build/cache_sim: tools/cache_sim.cpp src/expert_cache.cpp src/expert_cache.h src/io_pool.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc tools/cache_sim.cpp src/expert_cache.cpp src/io_pool.cpp -o $@ $(LDFLAGS)

build/chat_render: tests/chat_render.cpp src/chat.cpp src/json.cpp src/chat.h src/json.h | build
	$(CXX) $(CXXFLAGS) -Isrc tests/chat_render.cpp src/chat.cpp src/json.cpp -o $@
