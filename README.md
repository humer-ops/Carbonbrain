# CarbonBrain x Qwen4-35B-A3B — Pure C++17 / CUDA Surgical WY Transplant (`qwen-transplant` branch)

**0% Python | 0% PyTorch | 0% cuBLAS | Zero-Copy Read-Only `mmap` on 34.07 GiB GGUF!**

Directly memory-maps `Qwen4-35B-A3B` (`qwen4exp`: 30 DeltaNet layers + 11 quadratic Full-Attention layers, 256-expert MoE) read-only from disk, decodes `Q4_K`/`Q6_K`/`F32`/`BF16` natively in pure C++, and surgically replaces quadratic Full-Attention layers (`blk.3`, `blk.15`, `blk.27`, ...) with CarbonBrain's **100% In-Register Multi-SM `O(1)` Matrix-State Householder-WY Recurrence** — without modifying a single byte of the GGUF file.

## Measured RTX 5050 Laptop GPU Benchmarks (`benchmarks/qwen4_35b_transplant_results.json`)
| Context Length (`T`) | Original Qwen4 Full-Attn `O(T^2)` | CarbonBrain `O(1)` In-Register WY | Speedup |
| :---: | :---: | :---: | :---: |
| `256` | `1.95 ms` | **`1.24 ms`** | **`1.58x`** |
| `2,048` | `134.44 ms` | **`10.03 ms`** | **`13.40x`** |
| `8,192` | `2,154.42 ms` | **`42.11 ms`** | **`51.16x`** |
| **`1,048,576` (KV RAM / layer)** | `1,024.0 MB` | **`0.25 MB`** | **`4,096x` smaller!** |

- **Zero-Shot Weight-Surgery Fidelity** (only 4 WY scalars tuned, `0` edits to Qwen4's `W_q/W_k/W_v/W_o`!): `blk.3` **`0.7980` Val Cos**, `blk.15` **`0.6927` Val Cos**, `blk.27` **`0.4999` Val Cos**.

## Build & Run
```bash
make
./build/qwen4_wy_transplant /path/to/Qwen4-35B-A3B-abliterated.Q4_K_M.gguf
```

- **License:** `MITNC-1.0` — see [LICENSE](LICENSE).
