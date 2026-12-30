# CarbonBrain — 100% Pure C++17 / CUDA Continual Language Model (`language-model` branch)

**0% Python | 0% PyTorch | 0% cuBLAS | 0% External Tokenizer | Immutable SHA-256 Snapshots & Instant Rollback**

## Architecture: Fixed Core Trunk + Grow-On-Demand Modular Skill Chips (`CB4L`)
- **`src/carbon_lang_cuda.cu` + `src/carbon_lang_kernels.cuh`:** `12.1M` Core Trunk (`23.11 MB` FP16) + growable `+0.94 MB` Modular Skill Chips, in-register Causal Householder-WY, WMMA Tensor-Core trainer (`54k–57k tok/s`), `Barzakh` nullspace sleep, `Faraid` chip routing, O(1)-VRAM bare-metal chat (`~560 B/s`).
- **`src/carbon_sleep_daemon.cpp`:** Standalone 24/7 snapshot continual-learning daemon with Anti-Poison Text Sieve, automatic quarantine, immutable versioned snapshots (`snapshots/gen_0000.cb4`, `gen_0001.cb4`, ...), `SHA-256` audit ledger, and one-command verified rollback (`--rollback <gen>`).
- **`src/carbon_v3_cuda.cu` & `src/carbon_v3_baremetal.cpp`:** Standalone Q8_0 GPU (`__dp4a`) & single-core CPU (AVX-VNNI) `.carbon` inference engines.

## Quick Start
```bash
make
./build/carbon_lang_cuda --grad-check
./build/carbon_sleep_daemon --init weights/carbon_v4_lang_modular.cb4 --anchor core_english.txt --vault ./cb4_vault
# Drop new books/articles into ./cb4_vault/inbox/ and run:
./build/carbon_sleep_daemon --run-once --vault ./cb4_vault --bin ./build/carbon_lang_cuda --spawn-chip
./build/carbon_sleep_daemon --status --vault ./cb4_vault
./build/carbon_sleep_daemon --rollback 0 --vault ./cb4_vault
```

- **License:** `MITNC-1.0` — see [LICENSE](LICENSE).
