r"""
Interactive Chat CLI for Your Saved Surgically Transplanted Qwen3-8B + O(1) WY Layer 18!
Loads your local Qwen3-8B GGUF + D:\ai_models\qwen_transplant_poc\qwen3_8b_wy_layer18_transplant.safetensors
completely independently of CarbonBrain!

Usage:
  python3 qwen_transplant/chat_transplanted_qwen.py
"""

import os
import sys
import json
import argparse
import torch
from safetensors.torch import load_file

from qwen_transplant.qwen_gguf_engine import Qwen3SurgicalRunner
from qwen_transplant.surgical_wy_layer import SurgicalWYAttention

OUT_DIR = "/mnt/d/ai_models/qwen_transplant_poc"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cascade6", action="store_true", help="Load the 6-layer cascaded O(1) WY hybrid (L12,14,16,18,20,22)")
    ap.add_argument("--max-tokens", type=int, default=512, help="Max tokens per reply (default 512 so replies never cut off!)")
    args = ap.parse_args()

    if args.cascade6:
        cfg_path = os.path.join(OUT_DIR, "cascade_6L", "cascade_6L_report.json")
        if not os.path.exists(cfg_path):
            print(f"6-layer cascade not found at {cfg_path}. Run run_cascade_6L_test.py first.")
            return
        cfg = json.load(open(cfg_path, "r", encoding="utf-8"))
        layers = cfg["transplanted_layers"]
        tag = f"6L-WY({layers[0]}..{layers[-1]})"
    else:
        cfg_path = os.path.join(OUT_DIR, "transplant_config.json")
        if not os.path.exists(cfg_path):
            print(f"Transplant not found at {cfg_path}. Run run_surgical_transplant.py first.")
            return
        cfg = json.load(open(cfg_path, "r", encoding="utf-8"))
        layers = [cfg["transplanted_layer"]]
        tag = f"WY-L{layers[0]}"

    print("=" * 78)
    print(f"Loading Qwen3-8B + Saved O(1) Householder-WY Transplant ({tag})...")
    print("=" * 78)
    runner = Qwen3SurgicalRunner(blob_path=cfg["base_blob"], gpu_cache_layers=True)
    for L in layers:
        wy = SurgicalWYAttention(
            d_model=cfg["d_model"], n_heads=cfg["n_heads"], n_kv=cfg["n_kv"], d_head=cfg["d_head"]
        ).to(device=runner.device, dtype=torch.bfloat16).eval()
        st_file = (
            os.path.join(OUT_DIR, "cascade_6L", f"qwen3_8b_wy_layer{L}.safetensors")
            if args.cascade6 else cfg["safetensors_file"]
        )
        wy.load_state_dict(load_file(st_file, device="cuda"))
        runner.transplants[L] = wy

    tot_kb = sum(m.state_bytes() for m in runner.transplants.values()) / 1024.0
    runner.enable_fast_compute(max_ctx=2048, quantize_wy_q8=True, capture_modes=(True, False))
    print(f"Ready! {len(layers)} layer(s) {layers} run O(1) Householder-WY ({tot_kb:.1f} KB total fixed state) | 36L CUDA Graph + Q8_0 WY ON!")
    print("Multi-turn memory ON | Max reply: %d tokens | Commands: /reset  /compare <prompt>  /quit\n" % args.max_tokens)

    session: dict = {}
    while True:
        try:
            q = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q == "/quit":
            break
        if q == "/reset":
            session.clear()
            print("[Conversation memory cleared]\n")
            continue
        if q.startswith("/compare "):
            p = q[9:].strip()
            print("Original Qwen3-8B > ", end="", flush=True)
            a0, t0 = runner.generate(p, max_new_tokens=args.max_tokens, use_transplants=False, stream=True)
            print(f"  [{t0:.2f}s]")
            print(f"Transplanted {tag} > ", end="", flush=True)
            a1, t1 = runner.generate(p, max_new_tokens=args.max_tokens, use_transplants=True, stream=True)
            print(f"  [{t1:.2f}s]\n")
        else:
            print(f"Qwen3-8B+{tag} > ", end="", flush=True)
            ans, dt, ntok = runner.chat_turn(q, session, max_new_tokens=args.max_tokens, use_transplants=True, stream=True)
            print(f"  [{ntok} tok | {dt:.2f}s | {ntok/max(dt,1e-6):.1f} tok/s | ctx={session['pos']} tok]\n")


if __name__ == "__main__":
    main()
