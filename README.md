# CarbonBrain — 100% Pure C++17 / CUDA Continual Language Model (`language-model` branch)

**0% Python | 0% PyTorch | 0% cuBLAS | 0% External Tokenizer (Byte-Level) | O(1) Inference VRAM**

## Architecture: Fixed Fast Core Trunk + Grow-On-Demand Modular Skill Chips (`CB4L`)
- **Fixed Core Trunk (`12.1M` params, `23.11 MB` FP16):** Byte embeddings (`256`), Causal Conv4, 8× **In-Register Warp-Reduced Causal Householder-WY Geometric State-Space** + **WMMA Tensor-Core SwiGLU FFN** (`54,000+ tok/s` pure-CUDA training on RTX 5050).
- **Growable Modular Skill Chips (`+0.94 MB` FP16 each):** When a domain saturates, freeze the active chip permanently (**`0.0000` forgetting**) and append a fresh Skill Chip (`--spawn-chip`).
- **`Faraid` Hybrid Cosine Router:** Automatically routes each prompt to the best matching Skill Chip — keeping live inference speed **100% constant (`~560 bytes/sec`)** whether you have 1 chip or 100 chips.
- **`Barzakh` Nullspace Lock + Automatic Promotion Gate (`--sleep`):** Protects core directions during offline continual sleep and automatically rejects any candidate that degrades core fluency.

## Build & Run
```bash
make
./build/carbon_lang_cuda --grad-check
./build/carbon_lang_cuda --train books.txt --out weights/core.cb4 --steps 1000
./build/carbon_lang_cuda --weights weights/core.cb4 --spawn-chip physics --sleep physics.txt --anchor books.txt --out weights/modular.cb4
./build/carbon_lang_cuda --weights weights/carbon_v4_lang_modular.cb4 --chat
```

- **License:** `MITNC-1.0` — see [LICENSE](LICENSE).
