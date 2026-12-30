r"""
Stage 1 Acid Test: 6-Layer Cascaded Error-Healing Surgical Transplant on Qwen3-8B!
Transplants 6 middle layers (Layers 12, 14, 16, 18, 20, 22) sequentially into O(1) Householder-WY,
leaving Layers 13, 15, 17, 19, 21 (+ all early/late layers) untouched — testing whether multi-layer
cascaded error-healing prevents drift before scaling up to 28/36 layers or bigger models!

STRICTLY ISOLATED:
  - 0 files modified in CarbonBrain (`carbon_product/` or `cirno_verification_lab/`)
  - Existing 1-layer POC at D:\ai_models\qwen_transplant_poc\qwen3_8b_wy_layer18_transplant.safetensors untouched!
  - All 6-layer outputs saved strictly under D:\ai_models\qwen_transplant_poc\cascade_6L\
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
from safetensors.torch import save_file, load_file

from qwen_transplant.qwen_gguf_engine import Qwen3SurgicalRunner, rms_norm
from qwen_transplant.surgical_wy_layer import SurgicalWYAttention
from qwen_transplant.run_surgical_transplant import build_diverse_token_sequences

BASE_DIR = "/mnt/d/ai_models/qwen_transplant_poc"
CASCADE_DIR = os.path.join(BASE_DIR, "cascade_6L")
TARGET_LAYERS = [12, 14, 16, 18, 20, 22]


def train_single_cascaded_layer(
    runner: Qwen3SurgicalRunner,
    layer_idx: int,
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_va: torch.Tensor,
    Y_va: torch.Tensor,
    steps: int = 600,
    bs: int = 4,
    lr: float = 6e-4,
) -> tuple[SurgicalWYAttention, dict]:
    dev = runner.device
    wy = SurgicalWYAttention(
        d_model=runner.d_model, n_heads=runner.n_heads, n_kv=runner.n_kv, d_head=runner.d_head, chunk_size=32, eps=runner.eps
    ).to(dev)
    wy.warm_start_from_qwen(runner, layer_idx)

    @torch.no_grad()
    def eval_layer():
        wy.eval()
        mse_s, var_s, cos_s, cnt = 0.0, 0.0, 0.0, 0
        for s0 in range(0, len(X_va), 4):
            xb = X_va[s0:s0+4].to(dev)
            yb = Y_va[s0:s0+4].to(dev).float()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p = wy(xb).float()
            mse_s += (p - yb).pow(2).sum().item()
            var_s += yb.pow(2).sum().item()
            cos_s += F.cosine_similarity(p, yb, dim=-1).sum().item()
            cnt += p.shape[0] * p.shape[1]
        return cos_s / max(1, cnt), 1.0 - mse_s / (var_s + 1e-12), math.sqrt(mse_s / (var_s + 1e-12))

    cos0, r20, rl20 = eval_layer()
    opt = torch.optim.AdamW(wy.parameters(), lr=lr, weight_decay=1e-2, fused=True)
    warmup = 35
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup)))
    )
    rng = random.Random(1000 + layer_idx * 31)
    t0 = time.perf_counter()
    n_tr = len(X_tr)

    for st in range(1, steps + 1):
        wy.train()
        idxs = [rng.randrange(0, n_tr) for _ in range(bs)]
        xb = X_tr[idxs].to(dev)
        yb = Y_tr[idxs].to(dev).float()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = wy(xb).float()
            loss = F.mse_loss(pred, yb) + 0.25 * (1.0 - F.cosine_similarity(pred, yb, dim=-1)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wy.parameters(), 1.0)
        opt.step()
        sched.step()

    tr_sec = time.perf_counter() - t0
    cos_f, r2_f, rl2_f = eval_layer()
    wy.eval()

    st_path = os.path.join(CASCADE_DIR, f"qwen3_8b_wy_layer{layer_idx}.safetensors")
    sd_bf16 = {k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous() for k, v in wy.state_dict().items()}
    save_file(sd_bf16, st_path)
    del opt, sched
    torch.cuda.empty_cache()

    stats = {
        "layer": layer_idx,
        "pre_cos": round(cos0, 4),
        "post_cos": round(cos_f, 4),
        "post_r2": round(r2_f, 4),
        "post_rel_l2": round(rl2_f, 4),
        "train_sec": round(tr_sec, 1),
        "safetensors": st_path,
    }
    return wy, stats


def main():
    os.makedirs(CASCADE_DIR, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)

    print("=" * 88)
    print(f"STAGE 1 ACID TEST: 6-LAYER CASCADED ERROR-HEALING TRANSPLANT ON QWEN3-8B")
    print(f"Target Layers: {TARGET_LAYERS} (6/36 replaced with O(1) Householder-WY)")
    print(f"Strict Isolation: 0 edits to CarbonBrain | Output -> {CASCADE_DIR}")
    print("=" * 88, flush=True)

    runner = Qwen3SurgicalRunner(gpu_cache_layers=False)
    n_seqs, seq_len = 160, 256
    n_tr, n_va = 128, 32

    # Reuse exact same 160 diverse token sequences (seed=42) for apples-to-apples comparison!
    io18 = os.path.join(BASE_DIR, "layer18_io.pt")
    if os.path.exists(io18):
        token_seqs = torch.load(io18, map_location="cpu", weights_only=False)["tokens"]
    else:
        token_seqs = build_diverse_token_sequences(runner.tok, n_seqs=n_seqs, seq_len=seq_len, seed=42)

    dev = runner.device
    cos_rope, sin_rope = runner.rope_cos_sin(seq_len, offset=0)

    # ---- STEP 1: Stream frozen Layers 0..11 ONCE to obtain exact entry activations H_12 ----
    print(f"\n[Step 1] Streaming {n_seqs} x {seq_len} = {n_seqs*seq_len:,} real tokens through frozen Layers 0..11...", flush=True)
    t0 = time.perf_counter()
    # Keep Layers 0..11 compressed in GPU VRAM (~1.5 GB) just for this pass, then free!
    for L in range(TARGET_LAYERS[0]):
        for sfx in ("attn_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "attn_output",
                    "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"):
            nm = f"blk.{L}.{sfx}.weight"
            dims, tt, _, _ = runner.gguf.tensors[nm]
            runner._raw_gpu_cache[nm] = (runner.gguf.raw_bytes_u8(nm).to(dev), tuple(reversed(dims)), tt)

    H_list = []
    with torch.no_grad():
        for s0 in range(0, n_seqs, 4):
            xb = token_seqs[s0:s0+4].to(dev)
            h = runner.embed(xb)
            for L in range(TARGET_LAYERS[0]):
                h = runner.run_layer(L, h, cos_rope, sin_rope, use_transplants=False)
            H_list.append(h.cpu())
    H_orig = torch.cat(H_list, dim=0)  # [160, 256, 4096] bf16 (~335 MB in RAM)
    H_casc = H_orig.clone()            # Cascaded stream that flows through transplanted layers!
    del H_list
    runner._raw_gpu_cache.clear()
    torch.cuda.empty_cache()
    print(f"    Reached Layer {TARGET_LAYERS[0]} entry state in {time.perf_counter()-t0:.1f}s!", flush=True)

    # ---- STEP 2: Walk Layers 12..22 Sequentially with Cascaded Residual Error-Healing! ----
    print(f"\n[Step 2] Cascaded Sequential Surgery across Layers {TARGET_LAYERS[0]}..{TARGET_LAYERS[-1]}...", flush=True)
    layer_stats = []
    t_surg = time.perf_counter()

    for L in range(TARGET_LAYERS[0], TARGET_LAYERS[-1] + 1):
        # Load only THIS single layer's compressed weights onto GPU (~125 MB!)
        for sfx in ("attn_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "attn_output",
                    "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"):
            nm = f"blk.{L}.{sfx}.weight"
            dims, tt, _, _ = runner.gguf.tensors[nm]
            runner._raw_gpu_cache[nm] = (runner.gguf.raw_bytes_u8(nm).to(dev), tuple(reversed(dims)), tt)

        if L in TARGET_LAYERS:
            # 2a. Compute exact original post-attention state H_orig_post AND cascaded norm input X_casc!
            X_casc_list, Y_heal_list, H_orig_next_list = [], [], []
            an = runner._get_w(f"blk.{L}.attn_norm.weight")
            fn = runner._get_w(f"blk.{L}.ffn_norm.weight")
            with torch.no_grad():
                for s0 in range(0, n_seqs, 4):
                    ho = H_orig[s0:s0+4].to(dev)
                    hc = H_casc[s0:s0+4].to(dev)
                    ho_attn = ho + runner.run_attention_block(L, rms_norm(ho, an, runner.eps), cos_rope, sin_rope)
                    xc_norm = rms_norm(hc, an, runner.eps)
                    # ERROR-HEALING TARGET: snaps H_casc right back onto Qwen3-8B's exact trajectory ho_attn!
                    y_heal = (ho_attn - hc)
                    X_casc_list.append(xc_norm.cpu())
                    Y_heal_list.append(y_heal.cpu())
                    # Advance exact original stream through FFN_L
                    ho_out = ho_attn + runner.run_ffn_block(L, rms_norm(ho_attn, fn, runner.eps))
                    H_orig_next_list.append(ho_out.cpu())

            X_all = torch.cat(X_casc_list, dim=0)
            Y_all = torch.cat(Y_heal_list, dim=0)
            H_orig = torch.cat(H_orig_next_list, dim=0)
            del X_casc_list, Y_heal_list, H_orig_next_list

            # 2b. Train Surgical O(1) WY Layer L on error-healing target!
            wy_L, st_L = train_single_cascaded_layer(
                runner, L, X_all[:n_tr], Y_all[:n_tr], X_all[n_tr:], Y_all[n_tr:], steps=600, bs=4, lr=6e-4
            )

            # 2c. Advance CASCADED stream H_casc using the newly trained O(1) WY Layer L + frozen FFN_L!
            wy_L = wy_L.to(dtype=torch.bfloat16, device=dev).eval()
            H_casc_next_list = []
            drift_cos_sum, drift_cnt = 0.0, 0
            with torch.no_grad():
                for s0 in range(0, n_seqs, 4):
                    hc = H_casc[s0:s0+4].to(dev)
                    xc_n = X_all[s0:s0+4].to(dev)
                    hc_attn = hc + wy_L(xc_n)
                    hc_out = hc_attn + runner.run_ffn_block(L, rms_norm(hc_attn, fn, runner.eps))
                    H_casc_next_list.append(hc_out.cpu())
                    if s0 >= n_tr:
                        ho_ref = H_orig[s0:s0+4].to(dev)
                        drift_cos_sum += F.cosine_similarity(hc_out.float(), ho_ref.float(), dim=-1).sum().item()
                        drift_cnt += hc_out.shape[0] * hc_out.shape[1]
            H_casc = torch.cat(H_casc_next_list, dim=0)
            st_L["stream_cos_after_layer"] = round(drift_cos_sum / max(1, drift_cnt), 5)
            layer_stats.append(st_L)
            print(f"    [TRANSPLANTED L{L:2d}] Val Cos={st_L['post_cos']:.4f} | R^2={st_L['post_r2']:.4f} | Full-Stream Cos vs Orig={st_L['stream_cos_after_layer']:.5f} ({st_L['train_sec']:.1f}s)", flush=True)
            del wy_L, X_all, Y_all, H_casc_next_list
        else:
            # Untouched interleaved global attention layer (e.g., L=13, 15, 17, 19, 21) -> advance BOTH streams cleanly!
            H_orig_next, H_casc_next = [], []
            with torch.no_grad():
                for s0 in range(0, n_seqs, 4):
                    ho = H_orig[s0:s0+4].to(dev)
                    hc = H_casc[s0:s0+4].to(dev)
                    H_orig_next.append(runner.run_layer(L, ho, cos_rope, sin_rope, use_transplants=False).cpu())
                    H_casc_next.append(runner.run_layer(L, hc, cos_rope, sin_rope, use_transplants=False).cpu())
            H_orig = torch.cat(H_orig_next, dim=0)
            H_casc = torch.cat(H_casc_next, dim=0)
            del H_orig_next, H_casc_next
            print(f"    [KEPT ANCHOR  L{L:2d}] Passed both streams through untouched Global Attention anchor", flush=True)

        runner._raw_gpu_cache.clear()
        torch.cuda.empty_cache()

    total_surg_sec = time.perf_counter() - t_surg
    print(f"\n  Finished all 6 cascaded surgical transplants in {total_surg_sec:.1f}s!", flush=True)
    del H_orig, H_casc, runner
    torch.cuda.empty_cache()
    gc.collect()

    # ---- STEP 3: Strict Full 36-Layer Audit: 0L (Original) vs 3L (12,14,16) vs 6L (12..22)! ----
    print("\n" + "=" * 88)
    print("STEP 3: FULL 36-LAYER SCALING AUDIT (0L Original vs 3L Hybrid vs 6L Hybrid!)")
    print("=" * 88, flush=True)

    eval_runner = Qwen3SurgicalRunner(gpu_cache_layers=True)
    all_wy = {}
    for L in TARGET_LAYERS:
        m_wy = SurgicalWYAttention(
            d_model=eval_runner.d_model, n_heads=eval_runner.n_heads, n_kv=eval_runner.n_kv, d_head=eval_runner.d_head
        ).to(device=dev, dtype=torch.bfloat16).eval()
        m_wy.load_state_dict(load_file(os.path.join(CASCADE_DIR, f"qwen3_8b_wy_layer{L}.safetensors"), device="cuda"))
        all_wy[L] = m_wy
    print(f"  Loaded 36L Qwen3-8B + all 6 transplanted O(1) WY layers | VRAM = {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    val_toks = token_seqs[n_tr : n_tr + 4].to(dev)

    def audit_config(active_layers: list[int], label: str):
        eval_runner.transplants = {L: all_wy[L] for L in active_layers}
        nll_o, nll_t, kl_s, top1_s, tot = 0.0, 0.0, 0.0, 0, 0
        with torch.no_grad():
            for i in range(len(val_toks)):
                xb = val_toks[i : i + 1]
                h_o = eval_runner.embed(xb)
                h_t = h_o.clone()
                cos_e, sin_e = eval_runner.rope_cos_sin(xb.shape[1], offset=0)
                for L in range(eval_runner.n_layers):
                    h_o = eval_runner.run_layer(L, h_o, cos_e, sin_e, use_transplants=False)
                    h_t = eval_runner.run_layer(L, h_t, cos_e, sin_e, use_transplants=True)
                for t0_s in range(0, xb.shape[1] - 1, 64):
                    t1_s = min(xb.shape[1] - 1, t0_s + 64)
                    lo = eval_runner.lm_head_last(h_o[:, t0_s:t1_s, :]).reshape(-1, 151936)
                    lt = eval_runner.lm_head_last(h_t[:, t0_s:t1_s, :]).reshape(-1, 151936)
                    tgt = xb[:, t0_s + 1 : t1_s + 1].reshape(-1)
                    nll_o += F.cross_entropy(lo, tgt, reduction="sum").item()
                    nll_t += F.cross_entropy(lt, tgt, reduction="sum").item()
                    lpo = F.log_softmax(lo, dim=-1)
                    lpt = F.log_softmax(lt, dim=-1)
                    kl_s += (lpo.exp() * (lpo - lpt)).sum().item()
                    top1_s += (lo.argmax(dim=-1) == lt.argmax(dim=-1)).sum().item()
                    tot += tgt.numel()
                    del lo, lt, lpo, lpt
                del h_o, h_t
                torch.cuda.empty_cache()
        po = math.exp(nll_o / tot)
        pt = math.exp(nll_t / tot)
        kl = kl_s / tot
        t1 = 100.0 * top1_s / tot
        print(f"  {label:<28} | Perp={pt:7.4f} (Delta={pt-po:+.4f}) | KL={kl:.5f} | Top-1={t1:5.2f}%", flush=True)
        return {"layers": active_layers, "orig_perp": round(po, 4), "trans_perp": round(pt, 4), "delta_perp": round(pt - po, 4), "kl_nats": round(kl, 5), "top1_pct": round(t1, 2)}

    res_3L = audit_config(TARGET_LAYERS[:3], "3-Layer Hybrid (L12,14,16)")
    res_6L = audit_config(TARGET_LAYERS,     "6-Layer Hybrid (L12..L22)")

    # ---- STEP 4: Live Side-by-Side Generation (Original vs 6-Layer Transplanted Qwen3-8B!) ----
    eval_runner.transplants = all_wy
    prompts = [
        "What is the capital of Japan? Answer in one short sentence.",
        "Write a Python one-liner to reverse a list named nums.",
        "If a car drives 60 km per hour for 3 hours, how many km does it travel?",
        "In one sentence, why is on-chip SRAM faster than main RAM?",
    ]
    samples = []
    print("\n  Live Side-by-Side Generation (Original Qwen3-8B vs 6-Layer O(1) WY Transplanted Qwen3-8B):", flush=True)
    for p in prompts:
        out_o, dt_o = eval_runner.generate(p, max_new_tokens=24, use_transplants=False)
        out_t, dt_t = eval_runner.generate(p, max_new_tokens=24, use_transplants=True)
        print(f"\n  Q: {p}", flush=True)
        print(f"    Original (36 Attn, {dt_o:.1f}s)   : {out_o.strip()!r}", flush=True)
        print(f"    6L Hybrid (30+6 WY, {dt_t:.1f}s): {out_t.strip()!r}", flush=True)
        samples.append({"prompt": p, "original": out_o.strip(), "hybrid_6L": out_t.strip()})

    # Memory savings summary
    orig_6L_kv_mb = 6 * (40960 * 2 * eval_runner.n_kv * eval_runner.d_head * 2) / (1024 * 1024)
    wy_6L_mb = 6 * all_wy[TARGET_LAYERS[0]].state_bytes() / (1024 * 1024)
    print("\n" + "=" * 88)
    print(f"6-LAYER MEMORY AUDIT @ 40,960 Context (Layers {TARGET_LAYERS}):")
    print(f"  Original 6-Layer KV Cache  : {orig_6L_kv_mb:.2f} MB (grows O(T) forever)")
    print(f"  Transplanted 6-Layer WY    : {wy_6L_mb:.2f} MB (FIXED O(1) -> {orig_6L_kv_mb/wy_6L_mb:.0f}x smaller on those 6 layers!)")
    print(f"  Projected 28/36 Hybrid Cut : 77.8% of total Qwen3-8B KV cache eliminated!")
    print("=" * 88, flush=True)

    cfg_out = {
        "base_model": "Qwen3-8B (local Ollama GGUF Q4_K_M)",
        "base_blob": eval_runner.gguf.path,
        "transplanted_layers": TARGET_LAYERS,
        "d_model": eval_runner.d_model, "n_heads": eval_runner.n_heads, "n_kv": eval_runner.n_kv, "d_head": eval_runner.d_head,
        "layer_stats": layer_stats,
        "audit_3L": res_3L,
        "audit_6L": res_6L,
        "total_surgery_sec": round(total_surg_sec, 1),
        "live_samples": samples,
    }
    rep_path = os.path.join(CASCADE_DIR, "cascade_6L_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(cfg_out, f, indent=2)
    print(f"[DONE] Saved 6-layer cascaded surgical checkpoints & report -> {rep_path}")


if __name__ == "__main__":
    main()
