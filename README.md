# CarbonBrain — Language Model Branch (`100% Pure C++17 / CUDA 13.2`)

**0% Python · 0% PyTorch · 0% cuBLAS · 0% External Tokenizer (Native Byte-Level)**

Licensed under **MIT + NO CLAUDE (`MITNC-1.0`)** — see [LICENSE](LICENSE).

---

## Engines & Verified Primitives Included

| Component | Size / Scope | Architecture Highlights | Verified RTX 5050 (`sm_120a`) Results |
| :--- | :---: | :--- | :--- |
| **`CarbonBrain v6-QSpin` (`CB6Q` & `CB6Q-50M`)** (`src/carbon_v6_cuda.cu`) | **`14.52M`** (`27.7 MiB` FP16) & **`48.34M`** (`-DCB6_50M`, `92.2 MiB` FP16 / `46.2 MiB` INT8) | Stride-4 UV Byte Front-End + Quantum Spinor-WY layers (16 Larmor planes/head + Householder-WY + Gilbert damping, $O(1)$ VRAM) + Hybrid `Loxo-Rel` Attention + Tensor-Core `Muon/MP-2S` + `4,761`-card `Taqti'`/`Tarajim` `BookVault` + `Hifz` Grounding + native `--sleep` | `CB6Q-15M`: **`25,205 B/s` INT8** (`126/126` grad pass) · `CB6Q-50M`: **`8,943 B/s` INT8 / `6,965 B/s` FP16** CellGraph (`val_bpc=1.1181`, CUDA-Graph parity `9.95e-06`) |
| **`FlatMultipoleKVCache` CUDA** (`src/carbon_flat_multipole_kv.cuh`) | Spherical Barnes-Hut KV | Farthest-point spherical clustering + exact Jensen lower bound + directional covariance L1 certificate ($\le 0.10$) | **`93.2%–89.9%` unread KV** (`4K→32K`), `MaxRelL2 ≤ 1.10%`, **`2.31× → 7.45×` GPU speedup** at `32K` |
| **True Post-Optimizer Residual-SVD `Barzakh`** (`src/carbon_barzakh_svd.h`) | GPU Nullspace Projection | Extracts per-layer anchor activation covariance SVD ($U_l$, $\tau=0.97$, cap $\le 85\%$) and projects **post-optimizer delta** $\Delta W - \rho(\Delta W U)U^\top$ | **`3.36e-07` span leakage** · Live unseen-book Sleep A/B: **`d_new = -0.3550`** (vs `-0.3296` scalar) with `d_anc = -0.0272` (`0` forgetting!) |
| **`FaraidRouter` Crystallized `Sparsemax`** (`src/carbon_faraid_sparsemax.cuh`) | Exact Simplex Projection | Unit-sphere cosine logits + learnable $\beta$ + exact $O(N\log\epsilon^{-1})$ simplex projection + Softmax$\to$Sparsemax curriculum | At `32×` OOD (`N=1024`): **`0.00%` noise leak** vs `35.72%` Softmax (`1.64×` lower MSE) |
| **Layer-2 Bukhari Epistemic Firewall** (`src/carbon_epistemic_firewall.h`) | Pure C++17 | `IsnadFlow` vertex-disjoint min-cost flow + `Jarh wa Ta'dil`/`Shadhdh` Byzantine filter + `MukhtalifGate` 4-stage abstention + 5-gram echo dedup | `IsnadFlow` anti-20×-clone (`0.39` echo vs `0.97` indep) · `JarhTadil` liar `'Adalah=0.01` · `MukhtalifGate` `0.99/0.92` |
| **24/7 Snapshot Sleep Daemon (`--cb6` & `CB4L`)** (`src/carbon_sleep_daemon.cpp`) | Native C++17 | Autonomous inbox watcher, immutable generation snapshots, SHA-256 ledger, 3-layer promotion firewall & rollback | Verified on both `CB4L` (`gen_0000→0006`) and `CB6Q-50M` (`gen_0000→0001`, `d_new=-0.2702`, `d_anc=-0.1635`) |
| **Legal Open-Knowledge Harvester + Teacher Distiller** (`src/carbon_open_harvester.cpp`, `src/carbon_teacher_distill.cpp`) | Native C++17 | Public-domain Gutenberg + arXiv + Wikipedia CC-BY-SA + PubMed OA guarded by Epistemic Firewall, plus local Q&A distiller with `Hifz` grounding | `4.4 MB` clean open STEM library + verified Epistemic Firewall (`3/3 PASS`) |
| **`CB5L` / `CB4L` / `CB3` Legacy Engines** | `12.1M–12.2M` | Stride-4/Stride-1 Householder-WY + bare-metal AVX2/CUDA engines | `CB5L`: `28,541 B/s`, `1K→32K` monotonic (`1.2705 BPC`) |

---

## Quick Start (Zero Python!)

```bash
# Build all C++17 / CUDA binaries (set ARCH=sm_89 for Ada or ARCH=sm_120a for Blackwell)
make

# 1. Verify all 4 upgraded GPU/C++ primitives (FlatMultipoleKV, Faraid Sparsemax, Barzakh SVD, Epistemic Firewall)
./build/carbon_v6_cuda --bench-primitives
./build/carbon_open_harvester --verify-epistemic

# 2. Live Blackwell L2-resident decode speed benchmark & chat
./build/carbon_v6_cuda --weights weights/cb6_qspin_core.cb6 --bench-decode
./build/carbon_v6_cuda --weights weights/cb6_qspin_core.cb6 --vault books --chat --fp16

# 3. Continual sleep consolidation with True Post-Optimizer Residual-SVD Barzakh
./build/carbon_v6_cuda --weights weights/cb6_qspin_core.cb6 --sleep new_book.txt --anchor books/01_maths_foundations.txt --barzakh-svd --steps 80 --out updated.cb6

# 4. Harvest legal open-access knowledge with live Epistemic Firewall
./build/carbon_open_harvester --vault ./carbon_vault --gutenberg-limit 8
```
