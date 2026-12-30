NVCC ?= nvcc
ARCH ?= compute_89
NVFLAGS := -O3 -std=c++17 -arch=$(ARCH) -code=$(ARCH) -Xcompiler -Wall,-Wextra,-O3

all: build/qwen4_wy_transplant

build/qwen4_wy_transplant: src/qwen4_wy_transplant.cu
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/qwen4_wy_transplant.cu -o $@

clean:
	rm -rf build
