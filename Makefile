CXX  ?= g++
NVCC ?= /usr/local/cuda-13.2/bin/nvcc
ifeq ($(wildcard $(NVCC)),)
NVCC := nvcc
endif
ARCH ?= sm_120a
NVFLAGS := -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -Wall,-Wextra,-O3

CB6_DEPS := src/carbon_v6_cuda.cu src/carbon_v6_kernels.cuh src/carbon_v5_kernels.cuh src/carbon_lang_kernels.cuh \
            src/carbon_flat_multipole_kv.cuh src/carbon_barzakh_svd.h src/carbon_faraid_sparsemax.cuh \
            src/carbon_epistemic_firewall.h src/carbon_socratic_cartridge.h

all: build/carbon_v6_loop_cuda build/carbon_v6_chiral_cuda build/carbon_v6_50m_chiral_cuda build/carbon_v6_cuda build/carbon_v6_50m_cuda build/carbon_v5_cuda build/carbon_lang_cuda build/carbon_sleep_daemon build/carbon_open_harvester build/carbon_teacher_distill build/carbon_v3_cuda build/carbon_v3

build/carbon_v6_loop_cuda: $(CB6_DEPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) -DCB6_LOOP -DCB6_CHIRAL_GQA src/carbon_v6_cuda.cu -o $@

build/carbon_v6_chiral_cuda: $(CB6_DEPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) -DCB6_CHIRAL_GQA src/carbon_v6_cuda.cu -o $@

build/carbon_v6_50m_chiral_cuda: $(CB6_DEPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) -DCB6_50M -DCB6_CHIRAL_GQA src/carbon_v6_cuda.cu -o $@

build/carbon_v6_cuda: $(CB6_DEPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_v6_cuda.cu -o $@

build/carbon_v6_50m_cuda: $(CB6_DEPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) -DCB6_50M src/carbon_v6_cuda.cu -o $@

build/carbon_v5_cuda: src/carbon_v5_cuda.cu src/carbon_v5_kernels.cuh src/carbon_lang_kernels.cuh
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_v5_cuda.cu -o $@

build/carbon_lang_cuda: src/carbon_lang_cuda.cu src/carbon_lang_kernels.cuh
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_lang_cuda.cu -o $@

build/carbon_sleep_daemon: src/carbon_sleep_daemon.cpp
	@mkdir -p build
	$(CXX) -O3 -std=c++17 -Wall -Wextra src/carbon_sleep_daemon.cpp -o $@

build/carbon_open_harvester: src/carbon_open_harvester.cpp src/carbon_epistemic_firewall.h
	@mkdir -p build
	$(CXX) -O3 -std=c++17 -Wall -Wextra src/carbon_open_harvester.cpp -o $@

build/carbon_teacher_distill: src/carbon_teacher_distill.cpp
	@mkdir -p build
	$(CXX) -O3 -std=c++17 -Wall -Wextra src/carbon_teacher_distill.cpp -o $@

build/carbon_v3_cuda: src/carbon_v3_cuda.cu
	@mkdir -p build
	$(NVCC) $(NVFLAGS) src/carbon_v3_cuda.cu -o $@

build/carbon_v3: src/carbon_v3_baremetal.cpp
	@mkdir -p build
	$(CXX) -O3 -std=c++20 -march=native -pthread src/carbon_v3_baremetal.cpp -o $@

clean:
	rm -rf build
