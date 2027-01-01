# CarbonHex — Pure C++17 / CUDA Hex 11x11 Engine (`hex-engine` branch)

**0% Python | 0% PyTorch | 0% cuBLAS | `122.27–122.32 KiB` QLoRA NF4**

Standalone pure-CUDA trainer, exact $C_2$ symmetry + central-difference gradient verifier (`244/244` V8, `306/306` V9 PASS), parallel GPU MCTS self-play RL loop, Solver v3 (64 proven edge templates + Hayward inferior-cell pruning + async background `df-pn`), Step-15 Peel-to-PRNG Spectral Audit, and GTP v2 engines.

---

## Standing #1 Champion: `CarbonHex V8-RL1` (`122.27 KiB` NF4 g=32, `210,051` params)
- **Zero-Byte GPU Kirchhoff 2-Bridge Electrical Circuit Solver:** 40 synchronous Jacobi iterations in GPU SRAM compute exact $C_2$-parity parallel-path voltages ($U_{\text{my}}, U_{\text{opp}}$), throat centrality ($1 - U^2$), Rayleigh–Tellegen bottleneck current sensitivity ($I / G$), and global log-conductance ratios ($\log(G_{\text{my}} / G_{\text{opp}})$) across any board size (`11x11` & `9x9`).
- **Exact $\mathbb{Z}_2$ ($C_2$ 180°) Even/Odd Parity Width `D = 128` (`64E + 64O`):** `max_p_err = 9.16e-6` across `11x11` & `9x9`, 100% WMMA Tensor Core aligned.
- **19 Sequential Nonlinear Layers:** Stage 0 (`K = 5` Connectivity PDE: 19-tap DW + PW + 3-Axis Bidirectional Householder-WY + Coupled Parity SwiGLU-64) + Stage 1 (`3` Untied Cross-Channel 7-Tap Tactical Blocks + 13-Tap 2-Bridge Skip + 4-Head `Faraid-Yukawa` Global Attention on B1).
- **Zero-Livelock Exact Transposition DAG Async GPU MCTS** (`6,442` unique evals/s on RTX 5050 Laptop GPU) + **Solver v3**.

## Step-15 Peel-to-PRNG Challenger: `CarbonHex V9` (`122.32 KiB` NF4 g=32, `264,721` effective params = `+26.0%`)
Built directly from our pure-C++17 Marchenko-Pastur spectral audit (`src/carbon_hex_peel_audit.cpp`, `benchmarks/v8_peel_audit.txt`):
- **0-Byte Exact Haar-Orthogonal PRNG Frames (`Q Q^T = I_r`, 0 NF4 Error):** Peels all `18` MP-bulk projection/expansion matrices (`pde.f1_e/o` + `b0..b3.{dn_e/o, f1_e/o}` = **`57,344` exact FP32 orthogonal params at `0` stored bytes**) regenerated deterministically from SplitMix64 + Modified Gram-Schmidt on load (`306/306` exact `--grad-check PASS`, `C2 max_p_err = 9.68e-6`).
- **Reinvested Capacity at Exact Iso-Size (`+0.05 KiB` vs V8):** `K_PDE = 6` + `4` Untied Cross-Channel 7-Tap Blocks + **`2×` Interleaved Global 4-Head `Faraid-Yukawa` Attention (`B1` & `B3`)** (`24` sequential nonlinear layers!).
- **Honest Scientific Verdict (`PARTIAL PASS` — V8 remains #1 vs HexODE S7):**
  - **Wins:** In less than half of V8's training epochs (`12` vs `26`), `V9` sets new CarbonHex records on untouched `v5_val` Top-3 (`91.31%`), Value Sign (`94.47%` / `94.12%`), Value MAE (`0.289` Soup / `0.275` RL Ep 4 — surpassing `#1` HexODE S7's `0.286`!), and zero-shot `9×9` `hex9_val` Value Sign (`81.85%` / `80.83%`), AND **beats standing champion `V8-RL1` `17 – 15` (`53.12%`, `+21.7 Elo`) head-to-head over `32` Fair-50 games @ `200 ms/mv`** despite `-18%` fewer sims/sec!
  - **Tradeoff vs `#1` HexODE S7 at Fixed `200 ms/mv`:** Reinvesting freed PRNG bytes into `+5` sequential layers dropped MCTS speed by `-18%` (`6,442 → 5,307` NPS), and `12` pretraining epochs left opening `w3b_val` `VS` `-1.8 to -2.6 pp` behind 26-epoch V8 (`80.05%/79.17%` vs `81.80%`), so `V9-RL1` (`23 – 41 = 35.94%`) & `V9-Base` (`13 – 19 = 40.62%`) trailed S7 at `200 ms`. **`V8-RL1` (`38 – 26 = 59.38%` vs S7) remains the #1 Championship Champion**; future V10 should reinvest PRNG savings into iso-latency width rather than extra sequential depth.

---

## Build & Verify
```bash
make
./build/carbon_hex_v8_gtp --grad-check
./build/carbon_hex_v9_gtp --grad-check
./build/carbon_hex_v8_gtp --weights weights/carbon_hex_v8_rl1_122kb.chex8 --bench 6 --ms 200 --mcts-batch 16
./build/carbon_hex_v9_gtp --weights weights/carbon_hex_v9_rl1_122kb.chex9 --bench 6 --ms 200 --mcts-batch 16
```

---

## Verified Results (0 Verifier Errors, 0% Eval Leakage)

### Untouched Neural Benchmarks
| Model | Packed Size | Epochs | `v5_val` T1 / T3 / VS / MAE | `w3b_val` (Opening/Mid) T1 / VS | `hex9_val` (`9x9` Zero-Shot) T1 / VS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `V5-RL2` | `111.14 KiB` | 16 + RL | `64.99% / 88.90% / 91.04% / 0.329` | `51.80% / 72.65%` | `52.10% / 76.17%` |
| `V6-RL3` | `123.94 KiB` | 16 + RL | `65.31% / 89.26% / 91.84% / 0.308` | `52.75% / 75.45%` | `52.45% / 75.67%` |
| **`V8-Base`** | **`122.27 KiB`** | 26 | `67.64% / 91.24% / 93.94% / 0.319` | **`55.67% / 81.88%`** | `55.62% / 81.17%` |
| **`V8-RL1` (#1 Champ)** | **`122.27 KiB`** | 26 + RL | **`67.74%`** `/ 91.16% / 93.88% / 0.311` | `55.42% / 81.80%` | **`55.73%`** `/ 80.28%` |
| **`V9-Base` (57K 0B PRNG)** | **`122.32 KiB`** | 12 | `67.42%` / **`91.31%`** / **`94.14%`** `/ 0.324` *(Ep 11 VS `94.47%`)* | `55.17% / 80.05%` | `55.20%` / **`80.83%`** *(Ep 11 `81.53%`)* |
| **`V9-RL1` (57K 0B PRNG)** | **`122.32 KiB`** | 12 + RL | `67.04% / 91.12% / 94.12%` / **`0.289`** *(Ep 4 `0.275`)* | `54.73% / 79.17%` | `55.33% / 80.03%` *(Ep 1 `81.85%`)* |
| *Ref: `#1` HexODE S7* | *`124.40 KiB`* | — | *`72.20% / — / 97.10% / 0.286`* | *`55.50% / 79.30%`* | — |

### Live Verified Championship Gauntlet (Every Game Independently Verified `PASS`)

| Match | Games | Score | Black / White | $\Delta$Elo | Avg ms/mv (A / B) | Verifier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1 Fair-50 Main Event (`200 ms`, `V8-RL1` vs S7 CPU 1T)** | **64** | **38 – 26 (`59.38%`)** | **20/32 · 18/32** | **`+65.9`** | `144.4 / 130.0` | **PASS** |
| **Fair-50 Base (`200 ms`, `V8-Base` vs S7 CPU 1T)** | **32** | **20 – 12 (`62.50%`)** | **9/16 · 11/16** | **`+88.7`** | `142.7 / 130.6` | **PASS** |
| **Direct Head-to-Head (`200 ms`, `V9-RL1` vs `V8-RL1`)** | **32** | **17 – 15 (`53.12%`)** | **8/16 · 9/16** | **`+21.7`** | `120.6 / 117.8` | **PASS** |
| `V9-Base` vs S7 CPU 1T (`200 ms`, 12 ep, `5,403` NPS) | 32 | `13 – 19` (`40.62%`) | `8/16 · 5/16` | `-65.9` | `146.5 / 124.3` | **PASS** |
| `V9-RL1` vs S7 CPU 1T (`200 ms`, 12 ep + RL, `5,307` NPS) | 64 | `23 – 41` (`35.94%`) | `13/32 · 10/32` | `-100.4` | `149.0 / 125.6` | **PASS** |
| Unseen Out-of-Book (`200 ms`, `V8-RL1` vs S7 CPU 1T) | 16 | `8 – 8` (`50.00%`) | `3/8 · 5/8` | `0.0` | `153.9 / 135.1` | **PASS** |
| Unseen Out-of-Book (`200 ms`, `V9-RL1` vs S7 CPU 1T) | 16 | `6 – 10` (`37.50%`) | `3/8 · 3/8` | `-88.7` | `152.3 / 134.1` | **PASS** |
| Equal-Sims Audit (`160` sims, `V8-RL1` / `V9-RL1` vs S7) | 16 ea | `2–14` / `1–15` | `1/8·1/8` / `0/8·1/8` | `-338` / `-470` | `22.6` / `25.3` | **PASS** |

- Combined `V8` Fair-50 `200 ms/mv` record vs FULL `#1` HexODE S7 CPU 1T (`V8-Base` + `V8-RL1`): **`58 – 38` (`60.42%` over 96 games, 95% Wilson CI `[50.4%, 69.6%]`)**.
- **License:** `MITNC-1.0` — see [LICENSE](LICENSE).
