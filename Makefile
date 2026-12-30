CXX  ?= g++
NVCC ?= nvcc
ARCH ?= compute_89
NVFLAGS := -O3 -std=c++17 -arch=$(ARCH) -code=$(ARCH) -Xcompiler -Wall,-Wextra,-O3

all: build/carbon_lang_cuda build/carbon_sleep_daemon build/carbon_v3_cuda build/carbon_v3

build/carbon_lang_cuda: src/carbon_lang_cuda.cu src/carbon_lang_kernels.cuh
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_lang_cuda.cu -o $@

build/carbon_sleep_daemon: src/carbon_sleep_daemon.cpp
	@mkdir -p build
	$(CXX) -O3 -std=c++17 -Wall -Wextra src/carbon_sleep_daemon.cpp -o $@

build/carbon_v3_cuda: src/carbon_v3_cuda.cu
	@mkdir -p build
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -code=$(ARCH) src/carbon_v3_cuda.cu -o $@

build/carbon_v3: src/carbon_v3_baremetal.cpp
	@mkdir -p build
	$(CXX) -O3 -std=c++20 -march=native -pthread src/carbon_v3_baremetal.cpp -o $@

clean:
	rm -rf build
