NVCC ?= /usr/local/cuda-13.2/bin/nvcc
ifeq ($(wildcard $(NVCC)),)
NVCC := nvcc
endif
ARCH ?= sm_120a
NVFLAGS := -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -Wall,-Wextra,-O3

all: build/carbon_umbra_cuda build/carbon_umbra_v2_cuda

build/carbon_umbra_cuda: src/carbon_umbra_cuda.cu src/carbon_umbra_kernels.cuh src/carbon_umbra_rules.h src/carbon_umbra_solver.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_umbra_cuda.cu -o $@

build/carbon_umbra_v2_cuda: src/carbon_umbra_v2_cuda.cu src/carbon_umbra_kernels.cuh src/carbon_umbra_rules.h src/carbon_umbra_solver.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_umbra_v2_cuda.cu -o $@

clean:
	rm -rf build
