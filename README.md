# CarbonBrain — Language Model Branch (`100% Pure C++17 / CUDA 13.2`)

**0% Python · 0% PyTorch · 0% cuBLAS · 0% External Tokenizer (Native Byte-Level)**

Licensed under **MIT + NO CLAUDE (`MITNC-1.0`)** — see [LICENSE](LICENSE).

---

## Engines & Verified Primitives Included

| Component | Size / Scope | Architecture Highlights | Verified RTX 5050 (`sm_120a`) Results |
| :--- | :---: | :--- | :--- |
| **`CB6Q-Loop` Flagship (Huginn Fixed-Point Looped Spinor Core)** (`src/carbon_v6_cuda.cu`, `-DCB6_LOOP -DCB6_CHIRAL_GQA`, `weights/cb6q_loop_core.cb6`) | **`14.22M`** (`27.13 MiB` FP16 / `13.56 MiB` INT8 — **`0` extra MiB!**) | Untied Prelude (`L0, L1`) + **Weight-Tied Floquet Spinor Core (`L2..L5`)** cycled `R` times (`R=1..8` $\to$ **`8L..36L` effective depth**) with learnable **Zeeman Anchor** $x^{(r+1)}=\alpha_c x^{(0)}+(1-\alpha_c)\mathcal{F}(x^{(r)})$ (`α=0.4013`), exact 2:1 Chiral-Pair GQA, detached pre-loops $r_{\text{pre}}\sim U\{0..3\}$ + bounded BPTT ($r_{\text{bptt}}=2$), and `--spinor-v2` (Moonlight-Muon `c_rms=0.45`, WSD `1-sqrt`, Soft-Stiefel $W_Q$, $W_2$ floor, Haar corridors) | **`128/128` FP32 adjoints PASS** · Head-to-head `1,600`-step Quantum STEM (`26.2 MB`): beats parameter-matched non-looped `CB6Q-Chiral` on **ID Val (`2.2156` vs `2.2233`, `-0.0077 bpc`)**, **32K OOD (`2.2608` vs `2.2696`, `-0.0088 bpc`)**, and **INT8 (`2.2157` vs `2.2270`, `-0.0113 bpc`)** · Full-curriculum `cb6q_loop_core.cb6` (`63.9 MB` STEM+English+Chat): **Quantum STEM `2.1301 BPC` @ `R=3 (16L)`** (`-0.0825 bpc` free test-time depth gain from `R=1→3`), **Banach contraction `1.3420 → 0.0032` at `R=8 (36L)`**, **32K OOD `2.1820`**, **INT8 `2.1042 (+0.0002)`**, `0/8192` dead `W_2` · **`12,320 B/s` INT8 CellGraph** (`6,203 B/s` FullChat, `1.72e-5` FP16 parity) |
| **`CB6Q-Chiral` & `CB6Q-50M-Chiral`** (`-DCB6_CHIRAL_GQA`, `-DCB6_50M -DCB6_CHIRAL_GQA`) | **`14.22M`** & **`47.29M`** | Exact 2:1 Chiral-Pair GQA (`2×` smaller KV & Multipole cache) + `--spinor-v2` Moonlight-Muon + WSD `1-sqrt` + Soft-Stiefel $W_Q$ + `W_2` floor + optional `--spinor-mp2s` two-sided Kronecker MP-2S | `CB6Q-Chiral` `1,600`-step STEM: `2.2233` Val BPC, `2.2696` 32K OOD, `0/8192` dead `W_2`, FP16 `0.0000` drift |
| **`CarbonBrain v6-QSpin` (`CB6Q` & `CB6Q-50M`)** (`src/carbon_v6_cuda.cu`, `weights/cb6_qspin_core.cb6`) | **`14.52M`** (`27.7 MiB` FP16) & **`48.34M`** (`-DCB6_50M`, `92.2 MiB` FP16 / `46.1 MiB` INT8) | Stride-4 UV Byte Front-End + Quantum Spinor-WY layers (16 Larmor planes/head + Householder-WY + Gilbert damping, $O(1)$ VRAM) + Hybrid `Loxo-Rel` Attention (`32,768`-patch = **`128 KB`** live context with `--multipole-kv` **ON by default**, `--exact-kv` opt-out) + `BookVault` + `Hifz` Grounding + native `--sleep` | `CB6Q-15M`: **`25,205 B/s` INT8** (`126/126` grad pass) · **`12.60×` live 32K speedup** (`900 → 11,349 B/s`, `95.99%` unread KV) · `CB6Q-50M`: **`8,943 B/s` INT8** (`val_bpc=1.1181`) · **`11.23×` live 128K speedup** (`173 → 1,947 B/s`, `98.95%` unread KV, `dMax=0.0003`, `256/256` Top-1 match) |
| **Hot-Swappable Binary Socratic Cartridge (`.cbcart`)** (`src/carbon_socratic_cartridge.h`) | Pure C++17 (`0 B` core bloat) | Binary domain knowledge cartridges (`--build-cartridge`, `--cartridge`, `/swap`, `/teach`) + 4-stage `MukhtalifGate` conflict resolution (`Jam'`, `Naskh`, `Tarjih`, `Tawaqquf`) | `4/4` `MukhtalifGate` PASS · `262,144`-entry int8 signature scan (`199,999` needle exact match) |
| **Live Streaming `128K` `FlatMultipoleKVCache`** (`src/carbon_v6_kernels.cuh`, `src/carbon_flat_multipole_kv.cuh`) | Online 64-Patch Multipole KV (Default ON, `--bench-128k`) | Zero-sync CUDA-Graph online 64-patch block sealing (`512` blocks = `128 KB`) + exact `128`-patch local window + Two-Tier Gilbert-Damped Certificate | **`CB6Q-50M` @ 128K (Einstein *Relativity*):** `173 → 1,947 B/s` (**`11.23×`**, `98.95%` unread KV, `dBPC = -0.00000`, `256/256` Top-1) |
| **True Post-Optimizer Residual-SVD `Barzakh`** (`src/carbon_barzakh_svd.h`) | GPU Nullspace Projection | Extracts per-layer anchor activation covariance SVD ($U_l$, $\tau=0.97$, cap $\le 85\%$) and projects **post-optimizer delta** $\Delta W - \rho(\Delta W U)U^\top$ | **`3.36e-07` span leakage** · Live `CB6Q-50M` multi-book Sleep (`gen_0001→0002`, `28` `512×512` bases): **`d_new = -0.1038`**, **`d_anc = -0.1106` (`0` forgetting!)** |
| **`FaraidRouter` Crystallized `Sparsemax` & Layer-2 Bukhari Epistemic Firewall** (`src/carbon_faraid_sparsemax.cuh`, `src/carbon_epistemic_firewall.h`) | Exact Simplex + Pure C++17 | Unit-sphere cosine logits + exact simplex projection + `IsnadFlow` vertex-disjoint min-cost flow + `Jarh wa Ta'dil` Byzantine filter + `MukhtalifGate` | `32×` OOD (`N=1024`): **`0.00%` noise leak** vs `35.72%` Softmax · Epistemic Firewall `3/3 PASS` |
| **24/7 Snapshot Sleep Daemon + Open Harvester + Teacher Distiller** (`src/carbon_sleep_daemon.cpp`, `src/carbon_open_harvester.cpp`, `src/carbon_teacher_distill.cpp`) | Native C++17 | Autonomous inbox watcher, immutable generation snapshots, SHA-256 ledger, 3-layer promotion firewall & rollback + public-domain Gutenberg/arXiv/Wikipedia OA harvester | Verified on `CB4L` (`gen_0000→0006`) and `CB6Q-50M` (`gen_0000→0001`, `d_new=-0.2702`, `d_anc=-0.1635`) |
| **`CB5L` / `CB4L` / `CB3` Legacy Engines** | `12.1M–12.2M` | Stride-4/Stride-1 Householder-WY + bare-metal AVX2/CUDA engines | `CB5L`: `28,541 B/s`, `1K→32K` monotonic (`1.2705 BPC`) |

---

## Quick Start (Zero Python!)

```bash
# Build all 12 pure C++17 / CUDA binaries (set ARCH=sm_89 for Ada or ARCH=sm_120a for Blackwell)
make

# 1. Verify CB6Q-Loop (Huginn Fixed-Point Looped Spinor Core): 128/128 adjoints, decode speed & R=1..8 depth sweep
./build/carbon_v6_loop_cuda --grad-check
./build/carbon_v6_loop_cuda --weights weights/cb6q_loop_core.cb6 --bench-decode
./build/carbon_v6_loop_cuda --weights weights/cb6q_loop_core.cb6 --eval-loop-sweep books/04_quantum_mechanics.txt --batch 1 --patches 256

# 2. Live Blackwell L2-resident CB6Q-Loop Chat (Book-Vault + MukhtalifGate Abstention ON)
./build/carbon_v6_loop_cuda --weights weights/cb6q_loop_core.cb6 --vault books --chat --fp16
# Tune test-time thinking depth dynamically (R=1 -> 8L, R=3 -> 16L default, R=8 -> 36L):
./build/carbon_v6_loop_cuda --weights weights/cb6q_loop_core.cb6 --vault books --loop-eval 4 --fp16 --reply "What is quantum superposition?"

# 3. Build & hot-swap a zero-bloat binary Socratic Cartridge (.cbcart)
./build/carbon_v6_loop_cuda --build-cartridge books --cart-out /tmp/stem.cbcart --bench-cartridge

# 4. Verify all 4 upgraded GPU/C++ primitives & 128K FlatMultipoleKV
./build/carbon_v6_cuda --bench-primitives
./build/carbon_open_harvester --verify-epistemic
./build/carbon_v6_cuda --weights weights/cb6_qspin_core.cb6 --bench-128k books/01_maths_foundations.txt --int8 --multipole-tol 0.08

# 5. Continual sleep consolidation with True Post-Optimizer Residual-SVD Barzakh
./build/carbon_v6_loop_cuda --weights weights/cb6q_loop_core.cb6 --sleep new_book.txt --anchor books/01_maths_foundations.txt --barzakh-svd --steps 80 --out updated.cb6
```
