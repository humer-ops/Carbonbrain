CXX  ?= g++
NVCC ?= /usr/local/cuda-13.2/bin/nvcc
ifeq ($(wildcard $(NVCC)),)
NVCC := nvcc
endif
ARCH ?= sm_120a
NVFLAGS := -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -Wall,-Wextra,-O3

all: build/carbon_v6_cuda build/carbon_v5_cuda build/carbon_lang_cuda build/carbon_sleep_daemon build/carbon_open_harvester build/carbon_v3_cuda build/carbon_v3

build/carbon_v6_cuda: src/carbon_v6_cuda.cu src/carbon_v6_kernels.cuh src/carbon_v5_kernels.cuh src/carbon_lang_kernels.cuh
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_v6_cuda.cu -o $@

build/carbon_v5_cuda: src/carbon_v5_cuda.cu src/carbon_v5_kernels.cuh src/carbon_lang_kernels.cuh
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_v5_cuda.cu -o $@

build/carbon_lang_cuda: src/carbon_lang_cuda.cu src/carbon_lang_kernels.cuh
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_lang_cuda.cu -o $@

build/carbon_sleep_daemon: src/carbon_sleep_daemon.cpp
	@mkdir -p build
	$(CXX) -O3 -std=c++17 -Wall -Wextra src/carbon_sleep_daemon.cpp -o $@

build/carbon_open_harvester: src/carbon_open_harvester.cpp
	@mkdir -p build
	$(CXX) -O3 -std=c++17 -Wall -Wextra src/carbon_open_harvester.cpp -o $@

build/carbon_v3_cuda: src/carbon_v3_cuda.cu
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_v3_cuda.cu -o $@

build/carbon_v3: src/carbon_v3_baremetal.cpp
	@mkdir -p build
	$(CXX) -O3 -std=c++20 -march=native -pthread src/carbon_v3_baremetal.cpp -o $@

clean:
	rm -rf build
