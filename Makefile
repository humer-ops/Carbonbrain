CXX  ?= g++
NVCC ?= /usr/local/cuda-13.2/bin/nvcc
ifeq ($(wildcard $(NVCC)),)
NVCC := nvcc
endif
ARCH ?= sm_120a
NVFLAGS := -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -Wall,-Wextra,-O3,-pthread

all: build/carbon_hex_v9_gtp build/carbon_hex_v8_gtp build/carbon_hex_v6_gtp build/carbon_hex_v5_gtp build/carbon_hex_peel_audit

build/carbon_hex_v9_gtp: src/carbon_hex_v9_gtp.cu src/chex8_kernels.cuh src/chex7_kernels.cuh src/chex6_kernels.cuh src/chex4_kernels.cuh src/carbon_hex_solver.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_hex_v9_gtp.cu -o $@

build/carbon_hex_v8_gtp: src/carbon_hex_v8_gtp.cu src/chex8_kernels.cuh src/chex7_kernels.cuh src/chex6_kernels.cuh src/chex4_kernels.cuh src/carbon_hex_solver.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_hex_v8_gtp.cu -o $@

build/carbon_hex_v6_gtp: src/carbon_hex_v6_gtp.cu src/chex6_kernels.cuh src/chex5_wmma_infer.cuh src/chex4_kernels.cuh src/carbon_hex_solver.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_hex_v6_gtp.cu -o $@

build/carbon_hex_v5_gtp: src/carbon_hex_v5_gtp.cu src/chex5_wmma_infer.cuh src/chex4_kernels.cuh src/carbon_hex_solver.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_hex_v5_gtp.cu -o $@

build/carbon_hex_peel_audit: src/carbon_hex_peel_audit.cpp
	@mkdir -p build
	$(CXX) -O3 -std=c++17 -Wall -Wextra src/carbon_hex_peel_audit.cpp -o $@

clean:
	rm -rf build
