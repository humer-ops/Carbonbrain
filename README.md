# CarbonBrain

**100% Pure C++17 / CUDA 13.2 Geometric, Quantum-Spinor & Symbolic AI — 0% Python | 0% PyTorch | 0% cuBLAS**

Licensed under **MIT + NO CLAUDE (`MITNC-1.0`)** — see [LICENSE](LICENSE).

---

## Repository Branches (Cleanly Separated — 0% Python Repo-Wide!)

| Branch | Stack | Highlights |
| :--- | :---: | :--- |
| **`language-model`** | **100% C++ / CUDA** | **`CarbonBrain v6-QSpin` (`CB6Q` `14.52M` & `CB6Q-50M` `48.34M`)** — Quantum Larmor Precession + Householder-WY + Hybrid `Loxo-Rel` Spinor Attention (`8192`-patch = **`32 KB`** live context) + Pure-CUDA WMMA `Muon/MP-2S` (`25,205 B/s` INT8 `15M`; `8,943 B/s` INT8 `50M`) + **Live CUDA-Graph `32K` `FlatMultipoleKVCache`** (**`CB6Q-15M`: `12.60×` speedup `900 → 11,349 B/s`, `95.99%` unread KV**; **`CB6Q-50M`: `5.56×` speedup `668 → 3,711 B/s`, `95.83%` unread KV**; both `0.0000` logit diff & `256/256` exact Top-1!) + **True Post-Optimizer Residual-SVD `Barzakh` Nullspace Sleep** (`3.36e-07` span leakage, beats scalar on live unseen-book sleep `d_new=-0.3550` / `0` anchor forgetting) + **`FaraidRouter` Crystallized `Sparsemax`** (`0.00%` vs `35.72%` OOD noise leak at `N=1024`) + **Layer-2 Bukhari Epistemic Firewall** + `4,761`-card `BookVault` + 24/7 `--cb6` Snapshot Sleep Daemon + Legal Open-Knowledge Harvester & Teacher Distiller |
| **`solver-engine`** | **100% C++ / CUDA** | **`CarbonSolver CUDA`** — 6-Stage 100%-Sound Symbolic, Algebraic & Spinor SAT/UNSAT Engine (`24/24` SAT soundness, `0` false UNSAT): `Stage 0` $O(n+m)$ Kosaraju `2-SAT` (`0.68 ms` @ `n=1000`), `Stage 1` `Faraid 'Awl` (`PHP(20)` in `0.48 ms`), `Stage 1b` multi-word `GF(2)` XOR Gauss (`Scrambled Tseitin V=128` in `0.12 ms`), `Stage 2` Blind `Medina` Clan Decomposition (`0.94 ms`), `Stage 3` **64-Walker RTX 5050 GPU Evolved Spinor ODE** (`100%` solve @ `N=200` in **`0.18 ms`**), `Stage 4` **Sharing-Aware Proof-DAG ER Router** (`PHP(7)` `896×` faster / `×0.086` lits; `Rand(80)` exact `×1.000`) + **Evolved UNSAT CDCL** (`2-hop` + Cavity BP + 1878 Clifford Wedge + March Lookahead: **`2.19×–3.31×` shorter proofs** on Family R `n=65..145`) |
| **`hex-engine`** | **100% C++ / CUDA** | **`CarbonHex V8-RL1` (`122.27 KiB` NF4)** — Zero-Byte GPU Kirchhoff 2-Bridge Circuit Solver + Exact $C_2$ Even/Odd Parity Width `128` + 19 Nonlinear Layers + `Muon-NS5` + Transposition-DAG CUDA-Graph MCTS + Solver v3. **Beats FULL `#1` HexODE S7 (`124.40 KiB`, `3,167 Elo`) `38–26` (`59.38%`, `+65.9 Elo`) over 64 Fair-50 games (`58–38 = 60.42%` over 96 combined)**. Includes pure-C++17 **Step 15 Marchenko-Pastur & SVD Peel-to-PRNG Audit** (`carbon_hex_peel_audit`, identifying `24.75 KiB` of MP-bulk candidates inside the `124 KiB` cap) |
| **`umbra-engine`** | **100% C++ / CUDA** | **`CarbonUmbra V2` (`72.83 KiB` `g=64` & `76.78 KiB` `g=32` Span-Aware NF4+FP16, `173,322` effective params `+32.2%`) & `V1` (`72.02 KiB` NF4)** — `11×11` Blocked 8-Queens + Umbra (`121/121` exact rules) + **Step 15 `Peel-to-PRNG` 0-Byte Clifford Gates** (`10` gate matrices = `40,960` params peeled to SplitMix64 Gaussian PRNG, reinvesting `18 KiB` into `5×` 1878 CliffordNet + `2×` Interleaved Global `Faraid` Attention, `63/63` `--grad-check`) + **Span-Aware NF4+FP16** (**`+15.0 pp`** vs flat NF4) + **Step 14 Exact Endgame Alpha-Beta/TT Solver** (`200/200` mirror theorem). **Live V2 (`76.78 KiB`) beats V1 (`72.02 KiB`) `37–23` (`61.7%`, `+83 Elo`) Pure Neural & `32–28` (`53.3%`) Both+Solver, and crushes 1-Ply Heuristic `53–7` (`88.3%`, `+351 Elo`)**; iso-size V2 (`72.83 KiB`) scores **`53–7` (`88.3%`)** vs Heur, **`42–18` (`70.0%`)** vs Heur-MCTS64, and **`34–26` (`56.7%`)** Pure Neural vs V1 (`101–79 = 56.1%` Pure Neural across `180` paired games!) |
| **`qwen-transplant`** | **100% C++ / CUDA** | Zero-copy `mmap` Surgical Householder-WY Transplant directly onto `34.07 GiB` `Qwen4-35B-A3B` GGUF (`Q4_K`/`Q6_K`), replacing quadratic Full-Attention with $O(1)$ in-register WY (**`51.16×` faster at 8K ctx**, **`4,096×` smaller KV cache at 1M ctx**) |

```bash
git checkout language-model   # 100% C++/CUDA CB6Q / CB6Q-50M + Live 32K FlatMultipoleKV + Barzakh SVD + Epistemic Firewall
git checkout solver-engine    # 100% C++/CUDA 6-Stage CarbonSolver + 64-Walker GPU Spinor ODE + Sharing-Aware ER
git checkout hex-engine       # 100% C++/CUDA <=124 KiB CarbonHex V8 Champion + Step 15 Peel-to-PRNG Audit
git checkout umbra-engine     # 100% C++/CUDA CarbonUmbra V2 (PRNG-peeled 5C+2A, 72.8/76.8 KiB) & V1 + Exact Solver
git checkout qwen-transplant  # 100% C++/CUDA Zero-Copy mmap Qwen4-35B Surgical WY Transplant
```
