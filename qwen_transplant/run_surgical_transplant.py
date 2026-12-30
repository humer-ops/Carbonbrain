r"""
POC: Surgical O(1) Householder-WY Layer Transplant on Qwen3-8B (Layer 18 of 36)
STRICTLY ISOLATED: Zero edits to CarbonBrain! Saves all artifacts strictly on D:\ai_models\qwen_transplant_poc\!

Pipeline:
  Phase 1: Capture exact (X_norm_18, Y_attn_18) hidden-state I/O from frozen Qwen3-8B (Layers 0..18)
           across diverse English prose, dialogue, Python code, and reasoning prompts -> D:\
  Phase 2: Warm-start SurgicalWYAttention directly from Qwen3-8B Layer 18's Q/K/V/O/QK-Norm weights,
           then train ONLY Layer 18 (35 other layers 100% frozen!) on RTX 5050.
  Phase 3: Full 36-layer Before-vs-After Audit (Held-Out Layer 18 Cosine/R^2, Full 36-Layer Perplexity,
           KL Divergence, Top-1 Agreement, Live Side-by-Side Generation, & KV-Cache Savings!).
  Phase 4: Save portable safetensors transplant + config + full JSON report on D:\ai_models\qwen_transplant_poc\!
"""

import os
import sys
import json
import math
import time
import random
import gc
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from qwen_transplant.qwen_gguf_engine import Qwen3SurgicalRunner, rms_norm
from qwen_transplant.surgical_wy_layer import SurgicalWYAttention

OUT_DIR = "/mnt/d/ai_models/qwen_transplant_poc"
BOOKS_PATH = "/mnt/d/ai_models/carbonbrain_v2/data/stage1_english_train.txt"
CHAT_PATH = "/mnt/d/ai_models/carbonbrain_v2/data/chat_v21_train.txt"
TARGET_LAYER = 18


CODE_AND_REASONING_SNIPPETS = [
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n# Compute the 10th Fibonacci number\nprint(fibonacci(10))  # 55\n",
    "class LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.data = {}\n    def get(self, key: int) -> int:\n        if key not in self.data: return -1\n        val = self.data.pop(key)\n        self.data[key] = val\n        return val\n",
    "Question: Explain why caching key-value matrices in Transformers grows linearly with context length.\nAnswer: In standard self-attention, every new token compares its query against all previous keys and values, requiring O(T) memory per layer.\n",
    "Question: If a train travels at 80 km/h for 2.5 hours, how far does it travel?\nAnswer: Distance equals speed times time: 80 * 2.5 = 200 kilometers.\n",
    "import numpy as np\ndef cosine_similarity(a, b):\n    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))\n",
    "SELECT department, COUNT(*) AS headcount, AVG(salary) AS avg_pay FROM employees WHERE active = 1 GROUP BY department ORDER BY avg_pay DESC;\n",
    "The laws of thermodynamics govern energy conservation and entropy. The first law states energy cannot be created or destroyed; the second states entropy in an isolated system never decreases.\n",
    "In computer architecture, SRAM on the chip is orders of magnitude faster than external DRAM, which is why fusing operations in registers eliminates memory-bandwidth bottlenecks.\n",
]


def build_diverse_token_sequences(tok, n_seqs: int = 160, seq_len: int = 256, seed: int = 42) -> torch.Tensor:
    """Builds 160 diverse 256-token chunks (40,960 tokens) from clean local English books, dialogues, and code/Q&A."""
    rng = random.Random(seed)
    chunks: list[list[int]] = []

    def harvest_file(path: str, target_n: int):
        if not os.path.exists(path):
            return
        fsize = os.path.getsize(path)
        with open(path, "rb") as f:
            tries = 0
            while len(chunks) < target_n and tries < target_n * 4:
                tries += 1
                off = rng.randint(0, max(0, fsize - 4096))
                f.seek(off)
                raw = f.read(3072).decode("utf-8", errors="ignore").replace("\x04", "\n")
                # Start on a clean newline boundary
                nl = raw.find("\n")
                if nl != -1 and nl < 200:
                    raw = raw[nl + 1:]
                ids = tok.encode(raw).ids
                if len(ids) >= seq_len:
                    chunks.append(ids[:seq_len])

    harvest_file(BOOKS_PATH, n_seqs // 2)
    harvest_file(CHAT_PATH, int(n_seqs * 0.85))

    # Fill remainder with rich multi-snippet code + technical Q&A blocks
    while len(chunks) < n_seqs:
        rng.shuffle(CODE_AND_REASONING_SNIPPETS)
        joined = "\n\n".join(CODE_AND_REASONING_SNIPPETS)
        ids = tok.encode(joined).ids
        if len(ids) >= seq_len:
            st = rng.randint(0, len(ids) - seq_len)
            chunks.append(ids[st : st + seq_len])
        else:
            chunks.append((ids * ((seq_len // len(ids)) + 1))[:seq_len])

    rng.shuffle(chunks)
    return torch.tensor(chunks[:n_seqs], dtype=torch.long)


def verify_wy_cached_parity():
    """Quick 1-second unit test ensuring SurgicalWYAttention parallel training == O(1) cached inference!"""
    torch.manual_seed(7)
    mod = SurgicalWYAttention(d_model=256, n_heads=8, n_kv=2, d_head=32, chunk_size=16).cuda().eval()
    x = torch.randn(2, 40, 256, device="cuda")
    with torch.no_grad():
        y_par = mod(x)
        st = {}
        y_pre = mod.step_cached(x[:, :28, :], st, 18)
        y_steps = [mod.step_cached(x[:, t:t+1, :], st, 18) for t in range(28, 40)]
        y_seq = torch.cat([y_pre] + y_steps, dim=1)
    diff = (y_par - y_seq).abs().max().item()
    assert diff < 1e-4, f"WY chunked vs O(1) cached mismatch: {diff}"
    print(f"[PARITY CHECK] SurgicalWYAttention parallel vs O(1) cached max diff = {diff:.2e} (EXACT!)")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)

    verify_wy_cached_parity()

    print("\n" + "=" * 86)
    print(f"POC: SURGICAL O(1) HOUSEHOLDER-WY LAYER TRANSPLANT ON QWEN3-8B (Layer {TARGET_LAYER} of 36)")
    print(f"Strict Isolation: 0 files modified in CarbonBrain | Output -> {OUT_DIR}")
    print("=" * 86)

    # ---- PHASE 1: Capture Exact Layer 18 Hidden-State I/O from Frozen Qwen3-8B ----
    io_cache = os.path.join(OUT_DIR, f"layer{TARGET_LAYER}_io.pt")
    runner = Qwen3SurgicalRunner(gpu_cache_layers=False)  # lean streaming (<1.5 GB VRAM) during capture!
    token_seqs = build_diverse_token_sequences(runner.tok, n_seqs=160, seq_len=256, seed=42)
    n_train, n_val = 128, 32

    if os.path.exists(io_cache):
        print(f"\n[Phase 1] Loading cached Layer {TARGET_LAYER} I/O from {io_cache}...")
        blob = torch.load(io_cache, map_location="cpu", weights_only=False)
        X_all, Y_all, token_seqs = blob["X"], blob["Y"], blob["tokens"]
    else:
        print(f"\n[Phase 1] Streaming {len(token_seqs)} x 256 = {token_seqs.numel():,} real tokens through frozen Qwen3-8B Layers 0..{TARGET_LAYER}...")
        t0 = time.perf_counter()
        # Keep Layers 0..18 compressed on GPU (~2.3 GB VRAM) for blazing-fast capture!
        for L in range(TARGET_LAYER + 1):
            for suffix in ("attn_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "attn_output",
                           "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"):
                name = f"blk.{L}.{suffix}.weight"
                dims, tt, _, _ = runner.gguf.tensors[name]
                runner._raw_gpu_cache[name] = (runner.gguf.raw_bytes_u8(name).to(runner.device), tuple(reversed(dims)), tt)

        X_list, Y_list = [], []
        bs = 4
        with torch.no_grad():
            cos, sin = runner.rope_cos_sin(token_seqs.shape[1], offset=0)
            for s0 in range(0, len(token_seqs), bs):
                xb = token_seqs[s0 : s0 + bs].to(runner.device)
                h = runner.embed(xb)
                for L in range(TARGET_LAYER):
                    h = runner.run_layer(L, h, cos, sin, use_transplants=False)
                an = runner._get_w(f"blk.{TARGET_LAYER}.attn_norm.weight")
                h_n = rms_norm(h, an, runner.eps)
                y_attn = runner.run_attention_block(TARGET_LAYER, h_n, cos, sin)
                X_list.append(h_n.cpu())
                Y_list.append(y_attn.cpu())
                if (s0 // bs + 1) % 10 == 0 or s0 + bs >= len(token_seqs):
                    print(f"    Captured {min(s0 + bs, len(token_seqs)):3d}/{len(token_seqs)} sequences ({time.perf_counter()-t0:.1f}s)")
                    sys.stdout.flush()

        X_all = torch.cat(X_list, dim=0)  # [160, 256, 4096] bf16
        Y_all = torch.cat(Y_list, dim=0)  # [160, 256, 4096] bf16
        torch.save({"X": X_all, "Y": Y_all, "tokens": token_seqs}, io_cache)
        print(f"    Saved Layer {TARGET_LAYER} activations to {io_cache} ({os.path.getsize(io_cache)/1e6:.1f} MB on D:)")
        runner._raw_gpu_cache.clear()
        torch.cuda.empty_cache()

    X_tr, Y_tr = X_all[:n_train], Y_all[:n_train]
    X_va, Y_va = X_all[n_train:], Y_all[n_train:]

    # ---- PHASE 2: Warm-Start SurgicalWYAttention from Qwen3-8B Layer 18 & Train ONLY Layer 18 ----
    print(f"\n[Phase 2] Warm-starting Surgical O(1) Householder-WY Layer from Qwen3-8B Layer {TARGET_LAYER} weights...")
    wy_mod = SurgicalWYAttention(
        d_model=runner.d_model, n_heads=runner.n_heads, n_kv=runner.n_kv, d_head=runner.d_head, chunk_size=32, eps=runner.eps
    ).to(runner.device)
    wy_mod.warm_start_from_qwen(runner, TARGET_LAYER)
    n_params = sum(p.numel() for p in wy_mod.parameters())
    print(f"    SurgicalWYAttention params : {n_params/1e6:.2f}M | Fixed O(1) State = {wy_mod.state_bytes()/1024:.1f} KB (ZERO growing KV cache!)")

    @torch.no_grad()
    def eval_layer18(mod):
        mod.eval()
        mse_sum, var_sum, cos_sum, cnt = 0.0, 0.0, 0.0, 0
        for s0 in range(0, len(X_va), 4):
            xb = X_va[s0:s0+4].to(runner.device)
            yb = Y_va[s0:s0+4].to(runner.device).float()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = mod(xb).float()
            mse_sum += (pred - yb).pow(2).sum().item()
            var_sum += yb.pow(2).sum().item()
            cos_sum += F.cosine_similarity(pred, yb, dim=-1).sum().item()
            cnt += pred.shape[0] * pred.shape[1]
        r2 = 1.0 - (mse_sum / (var_sum + 1e-12))
        cos_m = cos_sum / max(1, cnt)
        rel_l2 = math.sqrt(mse_sum / (var_sum + 1e-12))
        return cos_m, r2, rel_l2

    cos0, r20, rl20 = eval_layer18(wy_mod)
    print(f"    Pre-Training Warm-Start Held-Out : Cosine={cos0:.4f} | R^2={r20:.4f} | Rel-L2={rl20:.4f}")

    # Train ONLY SurgicalWYAttention (35 other Qwen3-8B layers completely untouched!)
    steps = 800
    bs_tr = 4
    opt = torch.optim.AdamW(wy_mod.parameters(), lr=6e-4, weight_decay=1e-2, fused=True)
    warmup = 40
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup)))
    )
    rng_tr = random.Random(42)
    t_tr = time.perf_counter()
    for st in range(1, steps + 1):
        wy_mod.train()
        idxs = [rng_tr.randrange(0, n_train) for _ in range(bs_tr)]
        xb = X_tr[idxs].to(runner.device)
        yb = Y_tr[idxs].to(runner.device).float()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = wy_mod(xb).float()
            mse_loss = F.mse_loss(pred, yb)
            cos_loss = (1.0 - F.cosine_similarity(pred, yb, dim=-1)).mean()
            loss = mse_loss + 0.25 * cos_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wy_mod.parameters(), 1.0)
        opt.step()
        sched.step()
        if st % 200 == 0 or st == steps:
            cos_v, r2_v, rl2_v = eval_layer18(wy_mod)
            print(f"    [Step {st:3d}/{steps}] Train Loss={loss.item():.5f} | Val Cosine={cos_v:.4f} | Val R^2={r2_v:.4f} | Rel-L2={rl2_v:.4f} ({time.perf_counter()-t_tr:.1f}s)")
            sys.stdout.flush()

    train_sec = time.perf_counter() - t_tr
    cos_f, r2_f, rl2_f = eval_layer18(wy_mod)
    wy_mod.eval()

    # Save weights immediately on D:\ (bf16 safetensors!)
    save_st_path = os.path.join(OUT_DIR, f"qwen3_8b_wy_layer{TARGET_LAYER}_transplant.safetensors")
    sd_bf16 = {k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous() for k, v in wy_mod.state_dict().items()}
    save_file(sd_bf16, save_st_path)
    cfg_path = os.path.join(OUT_DIR, "transplant_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump({
            "base_model": "Qwen3-8B (local Ollama GGUF Q4_K_M)",
            "base_blob": runner.gguf.path,
            "transplanted_layer": TARGET_LAYER,
            "architecture": "SurgicalWYAttention (O(1) Householder-WY Glial, 8 KV slates x 128x128 + 32 GQA queries + 4-tap conv)",
            "d_model": runner.d_model, "n_heads": runner.n_heads, "n_kv": runner.n_kv, "d_head": runner.d_head,
            "state_bytes_fixed": wy_mod.state_bytes(),
            "safetensors_file": save_st_path,
        }, f, indent=2)
    print(f"\n[SAVED] Transplanted Layer {TARGET_LAYER} -> {save_st_path} ({os.path.getsize(save_st_path)/1e6:.2f} MB on D:)")

    # Free training tensors & optimizer before full 36-layer GPU-cached verification!
    del X_all, Y_all, X_tr, Y_tr, X_va, Y_va, opt, sched
    torch.cuda.empty_cache()
    gc.collect()

    # ---- PHASE 3: Strict Full 36-Layer Before-vs-After Audit (Original vs Transplanted!) ----
    print("\n" + "=" * 86)
    print("PHASE 3: FULL 36-LAYER BEFORE-vs-AFTER SURGICAL AUDIT ON UNSEEN HELD-OUT DATA!")
    print("=" * 86)
    del runner
    torch.cuda.empty_cache()
    gc.collect()

    # Reload with ALL 36 compressed layers cached in RTX 5050 VRAM (~4.49 GB, zero WDDM spill!)
    wy_mod = wy_mod.to(dtype=torch.bfloat16, device="cuda").eval()
    eval_runner = Qwen3SurgicalRunner(gpu_cache_layers=True)
    eval_runner.transplants[TARGET_LAYER] = wy_mod
    print(f"  Loaded full 36L audit runner | VRAM = {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # 3A. Full 36-Layer Unseen Perplexity, KL Divergence, and Top-1 Next-Token Agreement (4 unseen seqs = 1,020 tokens!)
    val_toks = token_seqs[n_train : n_train + 4].to(eval_runner.device)
    nll_orig, nll_trans, kl_sum, top1_agree, total_toks = 0.0, 0.0, 0.0, 0, 0
    with torch.no_grad():
        for i in range(len(val_toks)):
            xb = val_toks[i : i + 1]
            # Compute hidden states through Layers 0..35, then score logits in lean 64-token slices (zero VRAM spike!)
            h_o = eval_runner.embed(xb)
            h_t = h_o.clone()
            cos_e, sin_e = eval_runner.rope_cos_sin(xb.shape[1], offset=0)
            for L in range(eval_runner.n_layers):
                h_o = eval_runner.run_layer(L, h_o, cos_e, sin_e, use_transplants=False)
                h_t = eval_runner.run_layer(L, h_t, cos_e, sin_e, use_transplants=True)
            for t0_s in range(0, xb.shape[1] - 1, 64):
                t1_s = min(xb.shape[1] - 1, t0_s + 64)
                lo_s = eval_runner.lm_head_last(h_o[:, t0_s:t1_s, :]).reshape(-1, 151936)
                lt_s = eval_runner.lm_head_last(h_t[:, t0_s:t1_s, :]).reshape(-1, 151936)
                tgt = xb[:, t0_s + 1 : t1_s + 1].reshape(-1)
                nll_orig += F.cross_entropy(lo_s, tgt, reduction="sum").item()
                nll_trans += F.cross_entropy(lt_s, tgt, reduction="sum").item()
                log_p_orig = F.log_softmax(lo_s, dim=-1)
                log_p_tr = F.log_softmax(lt_s, dim=-1)
                kl_sum += (log_p_orig.exp() * (log_p_orig - log_p_tr)).sum().item()
                top1_agree += (lo_s.argmax(dim=-1) == lt_s.argmax(dim=-1)).sum().item()
                total_toks += tgt.numel()
                del lo_s, lt_s, log_p_orig, log_p_tr
            print(f"    Audited held-out seq {i+1}/{len(val_toks)} ({total_toks} tokens | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB)", flush=True)
            del h_o, h_t
            torch.cuda.empty_cache()

    ppl_orig = math.exp(nll_orig / total_toks)
    ppl_trans = math.exp(nll_trans / total_toks)
    kl_mean = kl_sum / total_toks
    top1_pct = 100.0 * top1_agree / total_toks
    print(f"  Unseen Held-Out ({total_toks:,} tokens across ALL 36 layers):")
    print(f"    Original Qwen3-8B Perplexity     : {ppl_orig:.4f}")
    print(f"    Transplanted Qwen3-8B+WY Perp    : {ppl_trans:.4f}  (Delta = {ppl_trans - ppl_orig:+.4f})")
    print(f"    KL Divergence (Orig || Trans)    : {kl_mean:.5f} nats")
    print(f"    Top-1 Next-Token Exact Agreement : {top1_pct:.2f}%")

    # 3B. Live Side-by-Side Generation Audit (4 Real Prompts!)
    prompts = [
        "What is the capital of Japan? Answer in one short sentence.",
        "Write a Python one-liner to reverse a list named nums.",
        "If a car drives 60 km per hour for 3 hours, how many km does it travel?",
        "In one sentence, why is on-chip SRAM faster than main RAM?",
    ]
    samples = []
    print("\n  Live Side-by-Side Generation (Original Qwen3-8B vs Transplanted Qwen3-8B + WY-L18):", flush=True)
    for p in prompts:
        out_o, dt_o = eval_runner.generate(p, max_new_tokens=24, use_transplants=False)
        out_t, dt_t = eval_runner.generate(p, max_new_tokens=24, use_transplants=True)
        print(f"\n  Q: {p}", flush=True)
        print(f"    Original     ({dt_o:.1f}s): {out_o.strip()!r}", flush=True)
        print(f"    Transplanted ({dt_t:.1f}s): {out_t.strip()!r}", flush=True)
        samples.append({"prompt": p, "original": out_o.strip(), "transplanted": out_t.strip()})

    # Memory Comparison at 40K max context!
    orig_kv_40k_mb = (40960 * 2 * eval_runner.n_kv * eval_runner.d_head * 2) / (1024 * 1024)
    wy_state_kb = wy_mod.state_bytes() / 1024.0
    print("\n" + "=" * 86)
    print(f"LAYER {TARGET_LAYER} MEMORY AUDIT @ 40,960 Context:")
    print(f"  Original Qwen3-8B Layer {TARGET_LAYER} KV Cache : {orig_kv_40k_mb:.2f} MB (grows O(T) forever!)")
    print(f"  Transplanted O(1) WY Layer {TARGET_LAYER} State : {wy_state_kb:.1f} KB (FIXED O(1) FOREVER -> {orig_kv_40k_mb*1024/wy_state_kb:.0f}x smaller!)")
    print("=" * 86)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_model": "Qwen3-8B (local Ollama Q4_K_M GGUF)",
        "transplanted_layer": TARGET_LAYER,
        "train_tokens": int(n_train * 256),
        "val_tokens": int(n_val * 256),
        "train_steps": steps,
        "train_sec": round(train_sec, 1),
        "layer18_pre_train": {"cosine": round(cos0, 4), "r2": round(r20, 4), "rel_l2": round(rl20, 4)},
        "layer18_post_train": {"cosine": round(cos_f, 4), "r2": round(r2_f, 4), "rel_l2": round(rl2_f, 4)},
        "full_36layer_eval": {
            "eval_tokens": total_toks,
            "orig_perplexity": round(ppl_orig, 4),
            "transplanted_perplexity": round(ppl_trans, 4),
            "perplexity_delta": round(ppl_trans - ppl_orig, 4),
            "kl_divergence_nats": round(kl_mean, 5),
            "top1_agreement_pct": round(top1_pct, 2),
        },
        "memory_layer18_at_40k": {
            "orig_kv_mb": round(orig_kv_40k_mb, 2),
            "transplanted_wy_kb": round(wy_state_kb, 1),
            "reduction_factor": round(orig_kv_40k_mb * 1024.0 / wy_state_kb, 1),
        },
        "saved_safetensors": save_st_path,
        "saved_size_mb": round(os.path.getsize(save_st_path) / 1e6, 2),
        "live_samples": samples,
    }
    rep_path = os.path.join(OUT_DIR, "transplant_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[DONE] Saved complete audit report -> {rep_path}")


if __name__ == "__main__":
    main()
