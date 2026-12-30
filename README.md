# CarbonBrain

**100% Pure C++17 / CUDA Geometric State-Space AI — Zero PyTorch, Zero cuBLAS, Zero External Tokenizers**

Licensed under **MIT + NO CLAUDE (`MITNC-1.0`)** — see [LICENSE](LICENSE).

---

## Repository Branches (Cleanly Separated)

| Branch | Stack | What's Inside |
| :--- | :---: | :--- |
| **`language-model`** | **100% C++ / CUDA (`0%` Python)** | **`CarbonBrain v4-Lang` (`12.1M` Core + Grow-On-Demand `0.94 MB` Modular Skill Chips)**: in-register Causal Householder-WY, WMMA Tensor-Core trainer (`54k+ tok/s`), `Barzakh` nullspace sleep, `Faraid` chip router, Promotion Gate, O(1)-VRAM bare-metal chat + `v3` AVX-VNNI / `__dp4a` engines |
| **`hex-engine`** | **100% C++ / CUDA (`0%` Python)** | **`CarbonHex` V5-RL2 (`111.14 KiB`) & V6-RL3 (`123.94 KiB` NF4)**: `12/32` Fair-50 (`~3,078 Elo`) vs `#1` 3,167 Elo HexODE S7, Direct Implicit-GEMM WMMA Tensor Cores, Bit128 H-Search + neural-guided `df-pn` |
| **`qwen-transplant`** | Triton / GGUF | Surgical Householder-WY layer transplant harness for open-weight GGUF LLMs |

```bash
git checkout language-model   # 100% C++/CUDA Modular Continual Language Model
git checkout hex-engine       # 100% C++/CUDA <=124 KiB Hex Engine
git checkout qwen-transplant  # Surgical WY Open-LLM Transplant
```
