# CarbonHex — Pure C++17 / CUDA Hex 11x11 Engine (`hex-engine` branch)

**0% Python | 0% PyTorch | 0% cuBLAS | `122.27 KiB` QLoRA NF4**

Standalone pure-CUDA trainer, exact $C_2$ symmetry + central-difference gradient verifier (`244/244 PASS`), parallel GPU MCTS self-play RL loop, Solver v3 (64 proven edge templates + Hayward inferior-cell pruning + async background `df-pn`), and GTP v2 engine.

## CarbonHex V8 Architecture (`122.27 KiB` NF4 g=32, `210,051` params)
- **Zero-Byte GPU Kirchhoff 2-Bridge Electrical Circuit Solver:** 40 synchronous Jacobi iterations in GPU SRAM compute exact $C_2$-parity parallel-path voltages ($U_{\text{my}}, U_{\text{opp}}$), throat centrality ($1 - U^2$), Rayleigh–Tellegen bottleneck current sensitivity ($I / G$), and global log-conductance ratios ($\log(G_{\text{my}} / G_{\text{opp}})$) across any board size (`11x11` & `9x9`).
- **Exact $\mathbb{Z}_2$ ($C_2$ 180°) Even/Odd Parity Width `D = 128` (`64E + 64O`):** `max_p_err = 9.16e-6` across `11x11` & `9x9`, 100% WMMA Tensor Core aligned.
- **19 Sequential Nonlinear Layers:**
  - **Stage 0 (`K = 5` Connectivity PDE):** 19-tap Hex+2-Bridge+Ring-2 $C_2$ Depthwise + Pointwise + 3-Axis Bidirectional Householder-WY Sweep -> Coupled Parity SwiGLU-64.
  - **Stage 1 (`3` Untied Tactical Blocks):** True Cross-Channel 7-Tap $C_2$ Bottleneck (`64 -> 32 -> 7-tap(224) -> Parity-SiLU -> 32 -> 64`) + 13-Tap 2-Bridge Skip + 4-Head `Faraid-Yukawa` Global Attention (Block 1) -> Coupled Parity SwiGLU-64.
- **Pure-CUDA Moonlight $\mu P$ `Muon-NS5` + `AdamW` Hybrid Optimizer** (`0.30 * sqrt(R / C)` spectral scaling + final 3-epoch NF4 QAT).
- **Zero-Livelock Exact Transposition DAG Async GPU MCTS** (`6,442` unique evals/s on RTX 5050 Laptop GPU) + **Solver v3** (64 edge templates + Hayward 42.2% pruning + async `df-pn`).

## Build & Verify
```bash
make
./build/carbon_hex_v8_gtp --grad-check
./build/carbon_hex_v8_gtp --weights weights/carbon_hex_v8_rl1_122kb.chex8 --bench 6 --ms 200 --mcts-batch 16
```

## Verified Results (0 Verifier Errors, 0% Eval Leakage)

### Untouched Neural Benchmarks
| Model | Packed Size | `v5_val` T1 / T3 / VS / MAE | `w3b_val` (Opening/Mid) T1 / VS | `hex9_val` (`9x9` Zero-Shot) T1 / VS |
| :--- | :---: | :---: | :---: | :---: |
| `V5-RL2` | `111.14 KiB` | `64.99% / 88.90% / 91.04% / 0.329` | `51.80% / 72.65%` | `52.10% / 76.17%` |
| `V6-RL3` | `123.94 KiB` | `65.31% / 89.26% / 91.84% / 0.308` | `52.75% / 75.45%` | `52.45% / 75.67%` |
| **`V8-Base`** | **`122.27 KiB`** | `67.64% / 91.24% / 93.94% / 0.319` | **`55.67% / 81.88%`** | `55.62% / 81.17%` |
| **`V8-RL1`** | **`122.27 KiB`** | **`67.74% / 91.16% / 93.88% / 0.311`** | `55.42% / 81.80%` | **`55.73% / 80.28%`** |
| *Ref: `#1` HexODE S7* | *`124.40 KiB`* | *`72.20% / — / 97.10% / 0.286`* | *`55.50% / 79.30%`* | — |

### Live Verified Championship Gauntlet (`V8` `122.27 KiB` CUDA vs FULL `#1` HexODE S7 `124.40 KiB`)
Every completed game independently verified `PASS` (`0` illegal moves, `0` adjudication errors):

| Match | Games | CarbonHex Score | Black / White | $\Delta$Elo | Avg ms/mv (A / B) | Verifier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fair-50 Main Event (`200 ms`, `V8-RL1` vs S7 CPU 1T)** | **64** | **38 – 26 (`59.38%`)** *(first 32: `22–10 = 68.8%`; first 50: `33–17 = 66.0%`)* | **20/32 · 18/32** | **`+65.9`** | `144.4 / 130.0` | **PASS** |
| **Fair-50 Base (`200 ms`, `V8-Base` vs S7 CPU 1T)** | **32** | **20 – 12 (`62.50%`)** | **9/16 · 11/16** | **`+88.7`** | `142.7 / 130.6` | **PASS** |
| **Unseen Out-of-Book (`200 ms`, `V8-RL1` vs S7 CPU 1T)** | 16 | 8 – 8 (`50.00%`) | 3/8 · 5/8 | `0.0` | `153.9 / 135.1` | **PASS** |
| Bonus 4-Thread (`200 ms`, `V8-RL1` vs S7 CPU 4T) | 16 | 5 – 11 (`31.25%`) | 3/8 · 2/8 | `-137.0` | `151.7 / 126.6` | **PASS** |
| Equal-Sims Audit (`160` vs `160` sims, `V8-RL1` vs S7) | 16 | 2 – 14 (`12.50%`) | 1/8 · 1/8 | `-338.0` | `22.6 / 109.7` | **PASS** |

- Combined Fair-50 `200 ms/mv` record vs FULL `#1` HexODE S7 CPU 1T (`V8-Base` + `V8-RL1`): **`58 – 38` (`60.42%` over 96 games, 95% Wilson CI `[50.4%, 69.6%]`)**.
- **License:** `MITNC-1.0` — see [LICENSE](LICENSE).
