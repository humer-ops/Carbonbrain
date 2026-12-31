# CarbonBrain

**100% Pure C++17 / CUDA 13.2 Geometric & Quantum-Spinor AI — 0% Python | 0% PyTorch | 0% cuBLAS**

Licensed under **MIT + NO CLAUDE (`MITNC-1.0`)** — see [LICENSE](LICENSE).

---

## Repository Branches (Cleanly Separated — 0% Python Repo-Wide!)

| Branch | Stack | Highlights |
| :--- | :---: | :--- |
| **`language-model`** | **100% C++ / CUDA** | **`CarbonBrain v6-QSpin` (`14.52M` FP16/INT8)** — Quantum Complex-Phase Larmor Precession + Householder-WY + Hybrid `Loxo-Rel`/`Faraid` Spinor Attention + Pure-CUDA WMMA Tensor-Core **`Muon / MP-2S`** Polar Optimizer (`25,205 B/s` INT8 / `23,976 B/s` FP16 CellGraph on RTX 5050, `126/126` gradient pass) + Pure-C++ `Taqti'`/`Tarajim` Book-Vault + `Hifz` Grounding Verifier + `MukhtalifGate` Honest Abstention · **`v5-Lang` (`12.18M`, `28,541 B/s` FP16, `32K` OOD $O(1)$ VRAM)** · **`v4-Lang`** Growable Skill Chips + 24/7 Snapshot Continual Sleep Daemon |
| **`hex-engine`** | **100% C++ / CUDA** | **`CarbonHex` V6 (`123.94 KiB` NF4)** — Native Blackwell `sm_120a` Direct Implicit-GEMM WMMA Tensor Cores, CUDA-Graph Async MCTS (`7,177+ NPS`), ODE midpoint damping, Bit128 H-Search + Neural-Guided `df-pn`, `wd=0` surgical NF4 RL (`12/32` Fair-50 `~3,078 Elo` vs 3,167 Elo `#1` HexODE S7) |
| **`qwen-transplant`** | **100% C++ / CUDA** | Zero-copy `mmap` Surgical Householder-WY Transplant directly onto `34.07 GiB` `Qwen4-35B-A3B` GGUF (`Q4_K`/`Q6_K`), replacing quadratic Full-Attention with $O(1)$ in-register WY (**`51.16x` faster at 8K ctx**, **`4,096x` smaller KV cache at 1M ctx**) |

```bash
git checkout language-model   # 100% C++/CUDA v6-QSpin, v5-Lang, v4-Lang & Snapshot Daemon
git checkout hex-engine       # 100% C++/CUDA <=124 KiB CarbonHex Engine
git checkout qwen-transplant  # 100% C++/CUDA Zero-Copy mmap Qwen4-35B Surgical WY Transplant
```
