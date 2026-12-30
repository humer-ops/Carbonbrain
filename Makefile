NVCC ?= nvcc
ARCH ?= compute_89
NVFLAGS := -O3 -std=c++17 -arch=$(ARCH) -code=$(ARCH) -Xcompiler -Wall,-Wextra,-O3

all: build/carbon_hex_v6_gtp build/carbon_hex_v5_gtp

build/carbon_hex_v6_gtp: src/carbon_hex_v6_gtp.cu src/chex6_kernels.cuh src/chex5_wmma_infer.cuh src/chex4_kernels.cuh src/carbon_hex_solver.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_hex_v6_gtp.cu -o $@

build/carbon_hex_v5_gtp: src/carbon_hex_v5_gtp.cu src/chex5_wmma_infer.cuh src/chex4_kernels.cuh src/carbon_hex_solver.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_hex_v5_gtp.cu -o $@

clean:
	rm -rf build
