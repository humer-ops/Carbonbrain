# CarbonBrain

**Geometric State-Space AI — Pure C++17 / CUDA, Zero-PyTorch Bare-Metal Engines & Surgical Weight Transplants**

Licensed under **MIT + NO CLAUDE (`MITNC-1.0`)** — see [LICENSE](LICENSE).

---

## Repository Branches (Cleanly Separated)

Each track lives on its own self-contained branch so code, weights, and benchmarks never mix:

| Branch | Purpose | Highlights |
| :--- | :--- | :--- |
| **`language-model`** | General-Purpose `CarbonBrain` v3/v4 Core | O(3)/Möbius + Householder-WY language/ever-learning engine, `carbon_v3.cpp` / `carbon_v3_cuda.cu`, Barzakh continual learning, RSI loop, Othello/Chess arena, `.carbon` weights |
| **`hex-engine`** | `CarbonHex` V5 / V6-RL3 (100% Pure C++/CUDA) | **0% Python / 0% PyTorch / 0% cuBLAS**; `123.94 KiB` NF4 V6-RL3 (`12/32` Fair-50 vs 3,167 Elo HexODE S7, `+760` Elo over MoHex 2.0); `111.14 KiB` V5-RL2 (`11/16` vs HexODE S8); Direct Implicit-GEMM WMMA Tensor Cores + Bit128 H-Search/`df-pn` |
| **`qwen-transplant`** | Surgical Householder-WY LLM Transplants | Direct GGUF engine + Triton kernels for transplanting CarbonBrain Householder-WY geometric layers onto open-weight LLMs (Qwen3-8B POC + Qwen4-35B-A3B workspace) |

### Quick Checkout
```bash
# General-purpose language & continual-learning core
git checkout language-model

# Standalone 0%-Python bare-metal CUDA Hex engine (<= 124 KiB NF4)
git checkout hex-engine

# Surgical Householder-WY open-LLM layer transplant
git checkout qwen-transplant
```
