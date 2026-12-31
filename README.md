# CarbonBrain

**100% Pure C++17 / CUDA 13.2 Geometric & Quantum-Spinor AI — 0% Python | 0% PyTorch | 0% cuBLAS**

Licensed under **MIT + NO CLAUDE (`MITNC-1.0`)** — see [LICENSE](LICENSE).

---

## Repository Branches (Cleanly Separated — 0% Python Repo-Wide!)

| Branch | Stack | Highlights |
| :--- | :---: | :--- |
| **`language-model`** | **100% C++ / CUDA** | **`CarbonBrain v6-QSpin` (`14.52M` FP16/INT8)** — Quantum Complex-Phase Larmor Precession + Householder-WY + Hybrid `Loxo-Rel`/`Faraid` Spinor Attention + Pure-CUDA WMMA Tensor-Core **`Muon / MP-2S`** Polar Optimizer (`25,205 B/s` INT8 / `23,976 B/s` FP16 CellGraph on RTX 5050, `126/126` gradient pass) + Pure-C++ `Taqti'`/`Tarajim` Book-Vault + `Hifz` Grounding Verifier + `MukhtalifGate` Honest Abstention · **`v5-Lang` (`12.18M`, `28,541 B/s` FP16, `32K` OOD $O(1)$ VRAM)** · **`v4-Lang`** Growable Skill Chips + 24/7 Snapshot Continual Sleep Daemon + **Pure-C++17 Legal Open-Knowledge Harvester** (Project Gutenberg, arXiv, Wikipedia OA) |
| **`hex-engine`** | **100% C++ / CUDA** | **`CarbonHex V8-RL1` (`122.27 KiB` NF4)** — Zero-Byte GPU Kirchhoff 2-Bridge Electrical Circuit Solver + Exact $\mathbb{Z}_2$ ($C_2$) Even/Odd Parity Width `128` + 19 Sequential Nonlinear Layers (`5`-step PDE/WY + `3` Untied Cross-Channel 7-Tap $C_2$ Blocks + `Faraid-Yukawa` Attention) + Moonlight $\mu P$ `Muon-NS5` + Zero-Livelock Transposition-DAG CUDA-Graph MCTS (`6,442` evals/s) + Solver v3 (`64` templates + Hayward + async `df-pn`). **Beats FULL `#1` HexODE S7 (`124.40 KiB`, `3,167 Elo` CPU 1T) `38–26` (`59.38%`, `+65.9 Elo`) over 64 Fair-50 games (`200 ms/mv`, `0` verifier errors; `58–38 = 60.42%` over 96 combined `V8` Fair-50 games) and beats S7 on `w3b_val` (`81.88%` vs `79.30%` VS)!** |
| **`umbra-engine`** | **100% C++ / CUDA** | **`CarbonUmbra V1` (`72.02 KiB` NF4, `131,078` params)** — `11x11` Blocked 8-Queens + Umbra bitboard engine (`121/121` rules verified, `57/57` CUDA `--grad-check` PASS) + **4x Zero-FFN 1878 `CliffordNet` Geometric Product Blocks** (Differential `3x3` context + Sparse-Rolling Dot & Wedge + Gated Geometric Residual) + **1x Global 4-Head `Faraid` L2-Cosine Self-Attention** + Exact $D_4$ Symmetry + FPU PUCT MCTS + Champion-Gated GPU Self-Play RL (**`51–9 = 85.0%` (`+301 Elo`)** vs. 1-Ply Mobility Heuristic and **`37–23 = 61.7%` (`+83 Elo`)** vs. Heuristic-MCTS64 on live `72.02 KiB` NF4 weights!) |
| **`qwen-transplant`** | **100% C++ / CUDA** | Zero-copy `mmap` Surgical Householder-WY Transplant directly onto `34.07 GiB` `Qwen4-35B-A3B` GGUF (`Q4_K`/`Q6_K`), replacing quadratic Full-Attention with $O(1)$ in-register WY (**`51.16x` faster at 8K ctx**, **`4,096x` smaller KV cache at 1M ctx**) |

```bash
git checkout language-model   # 100% C++/CUDA v6-QSpin, v5-Lang, v4-Lang, Sleep Daemon & Open Harvester
git checkout hex-engine       # 100% C++/CUDA <=124 KiB CarbonHex Engine
git checkout umbra-engine     # 100% C++/CUDA 72 KiB NF4 CarbonUmbra 11x11 Engine
git checkout qwen-transplant  # 100% C++/CUDA Zero-Copy mmap Qwen4-35B Surgical WY Transplant
```
