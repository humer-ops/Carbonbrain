# CarbonUmbra V1 & V2 — Pure C++17 / CUDA 13.2 11×11 Umbra Engine (`72–77 KiB` NF4)

**100% Original · 0% Python · 0% PyTorch · 0% cuBLAS · Step-15 Peel-to-PRNG Architecture + Exact Endgame Solver**

Licensed under **MIT + NO CLAUDE (`MITNC-1.0`)** — see [LICENSE](LICENSE).

---

## Architectures & Verified Breakthroughs

### 1. `CarbonUmbra V2` (`src/carbon_umbra_v2_cuda.cu`, **`72.83 KiB`** `g=64` & **`76.78 KiB`** `g=32` Span-Aware NF4+FP16)
Built directly from our **Step 15 Live Causal `Peel-to-PRNG` Discovery** on V1:
- **0-Byte Peeled Clifford Gates:** Peels all **10 Clifford gate matrices** (`C0..C4.gh_w` & `C0..C4.gg_w` = **`40,960` params**) to a deterministic SplitMix64 Box-Muller Gaussian PRNG (frozen, regenerated on load) while keeping `gh_b` and `ggr_gam` learnable (`63/63` exact `--grad-check PASS`).
- **Reinvested Core Capacity at Iso-Size:** Reinvests the freed `18 KiB` into **5× Zero-FFN 1878 CliffordNet Geometric Blocks (`C0..C4`) + 2× Interleaved Global 4-Head `Faraid` L2-Cosine Self-Attention Blocks (`A0` after `C1`, `A1` after `C4`)** — **`173,322` effective parameters (`+32.2%` over V1)** packed in just `132,362` stored parameters!
- **Span-Aware NF4 + Exact FP16 1D Packing (`UM2S`):** Stores all 2D weight matrices (`>= 256` elems) in per-span aligned NF4 (`g=32` or `g=64`, FP16 scales) and keeps all sensitive 1D vectors (`A0/A1.beta`, RMSNorm scales, `dw_lam`, `ggr_gam`, biases) in **exact FP16**. Eliminates flat-block NF4 degradation cleanly (**`+15.0 pp` jump** head-to-head vs V1: `28–32 → 37–23` Pure Neural!).

### 2. `CarbonUmbra V1` (`src/carbon_umbra_cuda.cu`, **`72.02 KiB`** NF4)
- **Neural Backbone (`src/carbon_umbra_kernels.cuh`, `131,078` params):** 4× CliffordNet + 1× Global 4-Head `Faraid` Self-Attention (`57/57` `--grad-check PASS`, `max_rel = 0.00678`).
- **Step 15 Live Causal `Peel-to-PRNG` Spectral Audit (`--peel-audit`):** Discovered **`8/17` Clifford gate matrices (`18.00 KiB` NF4 = `25%` of weights)** pass live causal PRNG replacement (`dKL = 0.0007..0.0044`, `dVal_MSE = 0.0002..0.0026`), motivating V2.

### 3. Shared Bitboard Rules & Exact Endgame Solver (`src/carbon_umbra_rules.h`, `src/carbon_umbra_solver.h`)
- **128-Bit Bitboard Rules Engine:** `11×11` Blocked 8-Queens + Umbra ray-shadow engine (**`121/121` exact match**, `0` self-attacks, full $D_4$ 8-fold symmetry).
- **Even-Board 180° Mirror Theorem:** Verified **`200/200` (`100%`)** exact Player-2 win across `4×4, 6×6, 8×8, 10×10`; exact minimax solved `3×3` (`49` nodes) and `4×4` (`434` nodes).
- **11×11 Exact Endgame Alpha-Beta + Zobrist TT Solver:** Proves forced winning lines automatically when union legal moves `<= 16` (**`0` extra weight bytes**).

---

## Verified Live Championship Results (60 Paired Games per Matchup, 50/50 White & Black)

### CarbonUmbra V2 (Span-Aware NF4+FP16) vs V1 (`72.02 KiB`) & Baselines (`720` Total Games)

| Model Variant | Footprint | vs `1-Ply Mobility Heur` | vs `Heur-MCTS64` | vs `V1 (72.0 KiB)` [Pure Neural, 64 sims] | vs `V1 (72.0 KiB)` [Both + Solver, 64 sims] | 240-Game Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V2 Span-NF4 (g=32 + FP16 1D)`** (`carbon_umbra_v2_77kb.ubn2`) | **`76.78 KiB`** | **`53 – 7` (`88.3%`, `+351 Elo`)** | `35 – 25` (`58.3%`) | **`37 – 23` (`61.7%`, `+83 Elo`)** | **`32 – 28` (`53.3%`, `+23 Elo`)** | **`157 – 83` (`65.4%`)** |
| **`V2 Span-NF4 (g=64 + FP16 1D)`** (`carbon_umbra_v2_73kb.ubn2`) | **`72.83 KiB`** | **`53 – 7` (`88.3%`, `+351 Elo`)** | **`42 – 18` (`70.0%`, `+147 Elo`)** | **`34 – 26` (`56.7%`, `+47 Elo`)** | `29 – 31` (`48.3%`) | **`158 – 82` (`65.8%`)** |
| `V2 FP32 Reference` (Gen-2 Champion) | `517.0 KiB` | `49 – 11` (`81.7%`) | `40 – 20` (`66.7%`) | `30 – 30` (`50.0%`) | `32 – 28` (`53.3%`) | `151 – 89` (`62.9%`) |
| **Combined V2 Aggregate (`720` games)** | — | **`155 – 25` (`86.1%`)** | **`117 – 63` (`65.0%`)** | **`101 – 79` (`56.1%`, `+43 Elo`)** | **`93 – 87` (`51.7%`, `+12 Elo`)** | **`466 – 254` (`64.7%`)** |
| *Legacy Naive Flat-64 NF4 (before Span-Aware fix)* | *`72.75 KiB`* | *`53 – 7` (`88.3%`)* | *`32 – 28` (`53.3%`)* | *`28 – 32` (`46.7%`)* | *`28 – 32` (`46.7%`)* | *`141 – 99` (`58.8%`)* |

### CarbonUmbra V1 (`72.02 KiB` NF4) Baseline Championship (60 Paired Games Each)

| Matchup | Result | Win Rate | Notes |
| :--- | :---: | :---: | :--- |
| `Base V1 (96 sims, no solver)` vs `Heur-MCTS64` | `37 – 23` | `61.7%` (`+83 Elo`) | Baseline NF4 weights |
| **`V1 + Exact Endgame Solver (96 sims)` vs `Heur-MCTS64`** | **`44 – 16`** | **`73.3%` (`+175 Elo`)** | `+11.6 pp` jump (`165` forced wins proven) |
| **`V1 + Exact Endgame Solver (96 sims)` vs `1-Ply Mobility Heur`** | **`49 – 11`** | **`81.7%` (`+260 Elo`)** | `174` forced wins proven |

---

## Quick Start (Zero Python!)
```bash
make ARCH=sm_120a

# Verify rules, solver, and exact V2 gradients (63/63 PASS)
./build/carbon_umbra_cuda --verify-rules --verify-solver
./build/carbon_umbra_v2_cuda --grad-check

# Run head-to-head V2 (76.78 KiB or 72.83 KiB) vs V1 (72.02 KiB) Championship
./build/carbon_umbra_v2_cuda --load weights/carbon_umbra_v2_77kb.ubn2 --v1 weights/carbon_umbra_v1_72kb.ubn4 --eval-vs-v1
./build/carbon_umbra_v2_cuda --load weights/carbon_umbra_v2_73kb.ubn2 --v1 weights/carbon_umbra_v1_72kb.ubn4 --eval-vs-v1

# Run Step-15 Peel-to-PRNG causal audit on V1 or interactive play
./build/carbon_umbra_cuda --load weights/carbon_umbra_v1_72kb.ubn4 --peel-audit
./build/carbon_umbra_cuda --load weights/carbon_umbra_v1_72kb.ubn4 --play --sims 96
```
