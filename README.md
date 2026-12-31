# CarbonUmbra V1 — Pure C++17 / CUDA 13.2 `11x11` Umbra Engine (`72.02 KiB` NF4)

**100% Pure C++17 / CUDA · 0% Python · 0% PyTorch · 0% cuBLAS · 72.02 KiB NF4 Weights**

Licensed under **MIT + NO CLAUDE (`MITNC-1.0`)** — see [LICENSE](LICENSE).

---

## Game Rules (`11x11` Blocked 8-Queens + Umbra)
- **Board:** `11x11` (`A1..K11`, center marker at `F6`).
- **Queen-Ray Visibility & Umbra Blocking:** Every stone casts 8-directional chess-queen rays stopped by any intervening stone (friendly or enemy), casting a shadow (**Umbra**) behind the blocker.
- **Placement Legality:** Place one stone of your color on any empty square **not seen by your own queens**.
  - **Bright legal (`+`):** Not seen by self, seen by enemy (exclusive to you; cuts an enemy ray and casts an Umbra).
  - **Dark legal (`.`):** Not seen by self and not seen by enemy (shared dark square).
- **Configurable Win Mode (`--win-mode`):** `last` (default normal-play blocking: no legal moves loses), `stones` (pass when stuck, most stones wins), or `center` (occupying `F6` or opponent stuck wins).
- **Rules Verification (`--verify-rules`):** Built-in `121/121` square verification confirms `0` same-color attacks, `24` bright legal moves, and exact `2` dark legal moves (`I6`, `F9`).

---

## Architecture (`131,078` Params · `73,747` Bytes = `72.02 KiB` NF4)
- **10 Spatial Planes (`10 x 121`):** My stones, enemy stones, my legal, bright legal, dark legal, enemy legal, my rays, enemy rays, last move, radial center field.
- **3x3 Spatial Stem (`10 -> 64`) + SiLU.**
- **4x Zero-FFN CliffordNet Geometric Blocks (`D = 64`, `MLP Ratio = 0.0`):**
  - Differential 3x3 depthwise context: $\mathcal{C} = \operatorname{DWConv}_{3\times 3}(H) - \lambda \odot H$.
  - 1878 Sparse-Rolling Clifford Geometric Product ($s \in \{1, 2\}$): symmetric dot $\operatorname{SiLU}(H_c \mathcal{C}_{c+s})$ + antisymmetric wedge $H_c \mathcal{C}_{c+s} - \mathcal{C}_c H_{c+s}$.
  - Gated Geometric Residual (`GGR`): $x + \gamma \odot (\operatorname{SiLU}(h) + \sigma(g) \odot \text{geo})$.
- **1x Global 4-Head `Faraid` L2-Cosine Self-Attention (`121 x 121`):** Instant board-wide queen-ray communication across opposite corners (`A1 <-> K11`).
- **Dual Heads + Exact $D_4$ Symmetry + FPU PUCT MCTS + Champion Rollback Gate.**

---

## Verified RTX 5050 (`sm_120a`) Benchmarks

| Check / Stage | Result |
| :--- | :--- |
| **`--verify-rules`** | **`121 / 121` EXACT PASS** (`0` self-attacks, `24` bright + `2` dark `I6`/`F9`) |
| **`--grad-check`** | **`57 / 57` parameter spans PASS** (analytic vs. central finite-difference CUDA audit) |
| **Gen 0 (Untrained)** vs. 1-Ply Mobility Heuristic | `2 – 22` (`8.3%`) |
| **Gen 1 → Gen 6 Champion-Gated GPU Self-Play RL** | `65.0% → 82.5%` vs. Heuristic · `60.0% → 75.0%` vs. Heuristic-MCTS64 |
| **Final `72.02 KiB` NF4 Verification (60g, 96 sims) vs. 1-Ply Mobility Heuristic** | **`51 – 9` (`85.0%`, `+301 Elo`)** |
| **Final `72.02 KiB` NF4 Verification (60g, 96 sims) vs. Heuristic-MCTS (`64` sims)** | **`37 – 23` (`61.7%`, `+83 Elo`)** |

---

## Quick Start (Zero Python!)

```bash
# Compile pure C++17 / CUDA binary (set ARCH=sm_89 for Ada or ARCH=sm_120a for Blackwell)
make

# 1. Verify 121/121 rules & 57/57 CUDA analytic gradients
./build/carbon_umbra_cuda --load weights/carbon_umbra_v1_72kb.ubn4 --verify-rules --grad-check

# 2. Play interactively against the 72.02 KiB NF4 Champion
./build/carbon_umbra_cuda --load weights/carbon_umbra_v1_72kb.ubn4 --play --sims 96

# 3. Continue GPU Self-Play RL (with automatic Champion Rollback Gate & NF4 export)
./build/carbon_umbra_cuda --load weights/carbon_umbra_v1_72kb.ubn4 --resume --selfplay-rl \
    --gens 3 --games 100 --sims 96 --steps 180 --out weights/my_gen.ubm1 --out-nf4 weights/my_gen.ubn4
```
