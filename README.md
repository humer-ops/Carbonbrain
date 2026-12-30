# CarbonHex — Pure C++17 / CUDA Hex 11x11 Engine (`hex-engine` branch)

**0% Python | 0% PyTorch | 0% cuBLAS | <= 124 KiB QLoRA NF4**

Standalone pure-CUDA trainer, exact central-difference gradient verifier (`42/42 PASS`), parallel GPU self-play RL loop, Bit128 H-Search / neural-guided `df-pn` solver, and GTP v2 engine.

## Build & Verify
```bash
make
./build/carbon_hex_v6_gtp --grad-check
./build/carbon_hex_v6_gtp --weights weights/carbon_hex_v6_rl3_124kb.chex6 --bench 8 --ms 200 --mcts-batch 24 --dyncpuct
```

## Verified Results (0 Verifier Errors, 0% Eval Leakage)
| Model | Packed Size | `v5_val` T1 / VS / MAE | `w3b_val` OOD VS | `hex9_val` 9x9 VS | Live Verified Highlights (`200 ms/mv`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `V5-RL2` | `111.14 KiB` | `64.99% / 91.04% / 0.329` | `72.65%` | `76.17%` | **11/16 (68.8%)** vs Full HexODE S8; **9/16 (56.3%)** vs HexODE S7 MCTS; **11/32** Fair-50 vs Full HexODE S7 |
| **`V6-RL3`** | **`123.94 KiB`** | **`65.31% / 91.84% / 0.308`** | **`75.45%`** | `75.67%` | **12/32 (37.5%, ~3,078 Elo)** Fair-50 vs Full HexODE S7 (led 9/16 through Pair 8); **12/16 (+191 Elo)** vs V5-RL2 equal-sims |

- **License:** `MITNC-1.0` — see [LICENSE](LICENSE).
