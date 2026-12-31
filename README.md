# CarbonBrain — Language Model Branch (`100% Pure C++17 / CUDA 13.2`)

**0% Python · 0% PyTorch · 0% cuBLAS · 0% External Tokenizer (Native Byte-Level)**

Licensed under **MIT + NO CLAUDE (`MITNC-1.0`)** — see [LICENSE](LICENSE).

---

## Engines Included

| Engine | Params | Architecture Highlights | Verified RTX 5050 (`sm_120a`) Results |
| :--- | :---: | :--- | :--- |
| **`CarbonBrain v6-QSpin` (`CB6Q`)** (`src/carbon_v6_cuda.cu`) | **`14.52M`** (`27.69 MiB` FP16 / `13.85 MiB` INT8) | Stride-4 UV Byte Front-End + **6 Quantum Spinor-WY layers** (16 complex Larmor phase precession planes/head + unitary Householder-WY + Gilbert damping, $O(1)$ VRAM) + **2 Hybrid `Loxo-Rel` + `Faraid` Spinor Attention layers** + **Pure-CUDA WMMA Tensor-Core `Muon / MP-2S` Polar Optimizer** + **Pure-C++ `Taqti'`/`Tarajim` Book-Vault + `Hifz` Grounding Verifier + `MukhtalifGate` Honest Abstention** | **`126/126` exact gradient pass** · `5.72e-06` CUDA-Graph parity · **`25,205 B/s` INT8 / `23,976 B/s` FP16** CellGraph (`7,890 B/s` FullChat) · **`95k–117k B/s`** WMMA Muon training (`-0.1835` BPC vs AdamW on unseen STEM Wikipedia; `1.1429` BPC STEM/Quantum Instruct) |
| **`CarbonBrain v5-Lang` (`CB5L`)** (`src/carbon_v5_cuda.cu`) | **`12.18M`** (`23.22 MiB` FP16 / `11.61 MiB` INT8) | Stride-4 UV Byte Front-End + 8-Layer $O(1)$ Householder-WY + Causal 6-Pair Intra-Patch UV Scribe + Single-Submission CUDA Graph + Growable Skill Chips | **`45/45` exact gradient pass** · **`28,541 B/s` FP16 / `28,256 B/s` INT8** CellGraph (`7,816 B/s` FullChat) · **`1K → 32K` (`32×` OOD)** monotonic extrapolation (`1.2705 BPC`, constant $O(1)$ VRAM) |
| **`CarbonBrain v4-Lang` (`CB4L`)** (`src/carbon_lang_cuda.cu`) | **`12.1M`** + `+0.94 MB` Chips | Stride-1 Byte Householder-WY + `1024×` Loss-Scaled WMMA Tensor Cores + `Barzakh` Nullspace Sleep + Modular Growable Skill Chips (`0.00%` forgetting) | **`36/36` exact gradient pass** · `1.0975` Val BPC English Core + zero-forgetting Maths/Computing/Physics Skill Chips |
| **24/7 Snapshot Sleep Daemon** (`src/carbon_sleep_daemon.cpp`) | Native C++17 | Autonomous inbox watcher, immutable generation snapshots, SHA-256 ledger, 3-layer anti-corruption promotion gate & instant rollback | Zero core-regression promotions verified end-to-end (`gen_0000 → gen_0006`, `0.0000` anchor forgetting) |
| **Legal Open-Knowledge Harvester** (`src/carbon_open_harvester.cpp`) | Native C++17 | Pulls strictly public-domain & open-access corpora (Project Gutenberg classics, arXiv `quant-ph`/`math-ph`/`cs.LG`, Wikipedia CC-BY-SA, PubMed OA) with provenance headers straight into `<vault>/books/` & `<vault>/inbox/` | `4.0 MB` verified open physics/quantum/math library harvested cleanly (`0%` Python) |

---

## Quick Start (Zero Python!)

```bash
# Build all C++ / CUDA binaries (set ARCH=sm_89 for Ada or ARCH=sm_120a for Blackwell)
make

# 1. Exact gradient, streaming parity & Muon/MP-2S audit
./build/carbon_v6_cuda --grad-check

# 2. Live Blackwell L2-resident decode speed benchmark (FP32 / FP16 / INT8)
./build/carbon_v6_cuda --bench-decode

# 3. Chat with pre-trained Quantum Mechanics + Classical Physics + STEM CB6Q + Book-Vault + MukhtalifGate
./build/carbon_v6_cuda --weights weights/cb6_qspin_core.cb6 --vault books --chat --fp16
# (Type /vault inside chat anytime to toggle Book-Vault ON/OFF and test raw 14.5M weights!)

# 4. Train from scratch with Pure-CUDA Tensor-Core Muon/MP-2S
./build/carbon_v6_cuda --opt muon --train your_corpus.txt --steps 1500 --batch 24 --patches 256 --out my_model.cb6

# 5. Harvest legal public-domain & open-access books/papers into your vault
./build/carbon_open_harvester --vault ./carbon_vault --gutenberg-limit 8
```
