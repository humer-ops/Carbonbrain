NVCC ?= /usr/local/cuda-13.2/bin/nvcc
ifeq ($(wildcard $(NVCC)),)
NVCC := nvcc
endif
ARCH ?= sm_120a
NVFLAGS := -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -Wall,-Wextra,-O3

all: build/carbon_solver_cuda

build/carbon_solver_cuda: src/carbon_solver_cuda.cu src/carbon_solver_kernels.cuh src/carbon_solver_stages.h src/carbon_solver_types.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_solver_cuda.cu -o $@

bench: build/carbon_solver_cuda
	./build/carbon_solver_cuda --bench

clean:
	rm -rf build
