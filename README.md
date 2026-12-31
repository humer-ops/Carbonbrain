# CarbonUmbra V1 — Pure C++17 / CUDA 13.2 11×11 Umbra Engine (`72.02 KiB` NF4)

**100% Original · 0% Python · 0% PyTorch · 0% cuBLAS · Exact Endgame Solver + Peel-to-PRNG Audit**

Licensed under **MIT + NO CLAUDE (`MITNC-1.0`)** — see [LICENSE](LICENSE).

---

## Architecture & Verified Breakthroughs
- **Rules Engine (`src/carbon_umbra_rules.h`):** 128-bit bitboard `11×11` Blocked 8-Queens + Umbra ray-shadow engine (**`121/121` exact match**, `0` self-attacks, full $D_4$ 8-fold symmetry, configurable `LAST_MOVE` / `MOST_STONES` / `CENTER_OR_LAST`).
- **Neural Backbone (`src/carbon_umbra_kernels.cuh`, `131,078` params = `72.02 KiB` NF4):** 4× Zero-FFN **1878 CliffordNet** blocks (Dot + Wedge geometric product + differential context) + 1× Global 4-Head **`Faraid` L2-Cosine Self-Attention** (`57/57` `--grad-check PASS`, `max_rel = 0.00678`).
- **Exact Symmetry & Endgame Solver (`src/carbon_umbra_solver.h`):**
  - **Even-Board 180° Mirror Theorem:** Verified **`200/200` (`100%`, `0` illegal replies)** exact Player-2 win across `4×4, 6×6, 8×8, 10×10`; exact minimax solved `3×3` (`49` nodes) and `4×4` (`434` nodes).
  - **11×11 Exact Endgame Alpha-Beta + Zobrist TT Solver:** Proves forced winning lines automatically in late middlegame/endgame (`<= 16` union legal squares), boosting live NF4 match strength by **`+11.6 pp` (`+92 Elo`)** against Heuristic-MCTS64 with **0 extra model bytes**!
- **Step 15 Live Causal `Peel-to-PRNG` Spectral Audit (`--peel-audit`):** Discovered **`8/17` Clifford gate matrices (`C0..C3.ghw`, `C0..C3.ggw` = `18.00 KiB` NF4 = `25%` of total weights!)** pass live causal PRNG replacement (`dKL = 0.0007..0.0044`, `dVal_MSE = 0.0002..0.0026`), while `stem.w`, `C*.geow`, `A.qkvw`, `A.ow`, `P.w1`, `V.w1` carry the core game physics!

## Verified Live NF4 (`72.02 KiB`) Championship Results (60 Paired Games Each, 50/50 White & Black)

| Matchup | Result | Win Rate | Notes |
| :--- | :---: | :---: | :--- |
| `Base V1 (96 sims, no solver)` vs `Heur-MCTS64` | `37 – 23` | `61.7%` (`+83 Elo`) | Baseline NF4 weights |
| **`V1 + Exact Endgame Solver (96 sims)` vs `Heur-MCTS64`** | **`44 – 16`** | **`73.3%` (`+175 Elo`)** | **`+11.6 pp` jump (`165` forced wins proven!)** |
| **`V1 + Exact Endgame Solver (96 sims)` vs `1-Ply Mobility Heur`** | **`49 – 11`** | **`81.7%` (`+260 Elo`)** | `174` forced wins proven |
| `V1 + Exact Endgame Solver (96 sims)` vs `Base V1 (96)` | `31 – 29` | `51.7%` | `129` forced wins proven |

## Quick Start (Zero Python!)
```bash
make ARCH=sm_120a
./build/carbon_umbra_cuda --verify-rules --verify-solver
./build/carbon_umbra_cuda --load weights/carbon_umbra_v1_72kb.ubn4 --peel-audit
./build/carbon_umbra_cuda --load weights/carbon_umbra_v1_72kb.ubn4 --eval-solver --sims 96
./build/carbon_umbra_cuda --load weights/carbon_umbra_v1_72kb.ubn4 --play --sims 96
```
