# CarbonBrain

**100% Pure C++17 / CUDA Geometric State-Space AI — 0% Python | 0% PyTorch | 0% cuBLAS**

Licensed under **MIT + NO CLAUDE (`MITNC-1.0`)** — see [LICENSE](LICENSE).

---

## Repository Branches (Cleanly Separated — 0% Python Repo-Wide!)

| Branch | Stack | Highlights |
| :--- | :---: | :--- |
| **`language-model`** | **100% C++ / CUDA** | `CarbonBrain v4-Lang` (`12.1M` Core + Growable `+0.94 MB` Modular Skill Chips, `57k tok/s` pure-CUDA WMMA training, `Barzakh` nullspace sleep, `Faraid` chip router, **Snapshot Continual Sleep Daemon with SHA-256 instant rollback**) + `v3` AVX-VNNI / `__dp4a` engines |
| **`hex-engine`** | **100% C++ / CUDA** | `CarbonHex` V5-RL2 (`111.14 KiB`) & V6-RL3 (`123.94 KiB` NF4): `12/32` Fair-50 (`~3,078 Elo`) vs `#1` 3,167 Elo HexODE S7, Direct Implicit-GEMM WMMA Tensor Cores, Bit128 H-Search + neural-guided `df-pn` |
| **`qwen-transplant`** | **100% C++ / CUDA** | Zero-copy `mmap` Surgical Householder-WY Transplant directly onto `34.07 GiB` `Qwen4-35B-A3B` GGUF (`Q4_K`/`Q6_K`), replacing quadratic Full-Attention with `O(1)` in-register WY (**`51.16x` faster at 8K ctx**, **`4,096x` smaller KV cache at 1M ctx**) |

```bash
git checkout language-model   # 100% C++/CUDA Modular Continual Language Model + Snapshot Daemon
git checkout hex-engine       # 100% C++/CUDA <=124 KiB Hex Engine
git checkout qwen-transplant  # 100% C++/CUDA Zero-Copy mmap Qwen4-35B Surgical WY Transplant
```
