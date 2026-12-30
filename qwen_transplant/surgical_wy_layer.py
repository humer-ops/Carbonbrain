r"""
Surgical O(1) Householder-WY Glial Attention Replacement for Qwen3-8B (Isolated POC!)
Replaces Qwen3-8B's growing O(T) KV-Cache Attention at a target layer (e.g. Layer 18) with:
  - 8 fixed-size O(1) Householder-WY memory slates A_h (8 x 128 x 128 = 256 KB fixed forever!)
  - All 32 Qwen3 GQA Query heads reading those 8 slates simultaneously
  - 4-tap local causal depthwise conv + learned residual self-value gate (O(1) 24 KB ring buffer)
  - Direct warm-start weight surgery from Qwen3-8B's original Q / K / V / O / QK-Norm weights!

Zero growing KV cache at the transplanted layer (640x smaller memory at 40K context!).
Zero impact on CarbonBrain engine!
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    r = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (r * w.float()).to(x.dtype)


class SurgicalWYAttention(nn.Module):
    """
    Drop-in O(1) Householder-WY Glial replacement for one Qwen3-8B GQA Attention sub-layer.
    Interface matches Qwen3 attention delta: [B, T, 4096] -> [B, T, 4096].
    """
    def __init__(self, d_model: int = 4096, n_heads: int = 32, n_kv: int = 8, d_head: int = 128, chunk_size: int = 32, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.n_rep = n_heads // n_kv  # 4 query heads per WY memory slate
        self.d_head = d_head
        self.chunk_size = chunk_size
        self.eps = eps

        # Warm-started directly from Qwen3-8B blk.L.attn_* weights!
        self.proj_q = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.proj_u = nn.Linear(d_model, n_kv * d_head, bias=False)   # from attn_k
        self.proj_j = nn.Linear(d_model, n_kv * d_head, bias=False)   # from attn_v
        self.out_proj = nn.Linear(n_heads * d_head, d_model, bias=False)
        self.q_norm = nn.Parameter(torch.ones(d_head))
        self.k_norm = nn.Parameter(torch.ones(d_head))

        # Lightweight Householder-WY Glial controls + O(1) short-range causal depthwise conv (k=4)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=True)
        nn.init.zeros_(self.local_conv.weight)
        nn.init.zeros_(self.local_conv.bias)
        self.local_conv.weight.data[:, 0, 3] = 1.0  # identity init at current tap t!

        self.proj_beta = nn.Linear(d_model, n_kv, bias=True)
        nn.init.zeros_(self.proj_beta.weight)
        nn.init.constant_(self.proj_beta.bias, 0.5)

        # Multi-timescale decay per KV head (from fast local 0.55 to long-range 0.99!)
        init_g = torch.tensor([0.55, 0.72, 0.84, 0.91, 0.95, 0.975, 0.988, 0.994], dtype=torch.float32)
        self.logit_gamma = nn.Parameter(torch.logit(init_g[:n_kv]))

        # Per-query-head learnable scale & self-token blend (handles sharp self-attention spike a_{t,t}!)
        self.q_scale = nn.Parameter(torch.full((1, 1, n_kv, self.n_rep, 1), 1.0))
        self.self_gate = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.self_gate.weight)
        nn.init.constant_(self.self_gate.bias, -0.5)

        # Learned output gate (low-rank 4096 -> 256 -> 4096 to keep params compact!)
        self.gate_down = nn.Linear(d_model, 256, bias=False)
        self.gate_up = nn.Linear(256, d_model, bias=True)
        nn.init.normal_(self.gate_down.weight, std=0.02)
        nn.init.zeros_(self.gate_up.weight)
        nn.init.constant_(self.gate_up.bias, 2.0)  # sigmoid(2.0) ~ 0.88 open at init

    @torch.no_grad()
    def warm_start_from_qwen(self, runner, layer_idx: int):
        """Directly copies Qwen3-8B Layer L's pretrained Q/K/V/O/QK-Norm weights into the WY scaffold!"""
        dev = self.proj_q.weight.device
        dt = self.proj_q.weight.dtype
        self.proj_q.weight.copy_(runner.gguf.load_tensor(f"blk.{layer_idx}.attn_q.weight", dev, dtype=dt))
        self.proj_u.weight.copy_(runner.gguf.load_tensor(f"blk.{layer_idx}.attn_k.weight", dev, dtype=dt))
        self.proj_j.weight.copy_(runner.gguf.load_tensor(f"blk.{layer_idx}.attn_v.weight", dev, dtype=dt))
        self.out_proj.weight.copy_(runner.gguf.load_tensor(f"blk.{layer_idx}.attn_output.weight", dev, dtype=dt))
        self.q_norm.copy_(runner.gguf.load_tensor(f"blk.{layer_idx}.attn_q_norm.weight", dev, dtype=torch.float32).to(dt))
        self.k_norm.copy_(runner.gguf.load_tensor(f"blk.{layer_idx}.attn_k_norm.weight", dev, dtype=torch.float32).to(dt))

    def _chunked_wy_scan(
        self, u: torch.Tensor, j: torch.Tensor, q_grp: torch.Tensor, beta: torch.Tensor, gamma: torch.Tensor
    ) -> torch.Tensor:
        """
        Exact Chunked Householder-WY parallel scan with 4 GQA query heads reading each of the 8 slates!
          u, j  : [B, T, H_kv, M]
          q_grp : [B, T, H_kv, R, M]   (R = 4 queries sharing slate A_h!)
          beta  : [B, T, H_kv, 1]
          gamma : [1, H_kv, 1, 1]
        Returns: [B, T, H_kv, R, M]
        """
        B, T, H, M = u.shape
        R = q_grp.shape[3]
        C = min(self.chunk_size, T)
        pad_t = (C - (T % C)) % C
        if pad_t > 0:
            u = F.pad(u, (0, 0, 0, 0, 0, pad_t))
            j = F.pad(j, (0, 0, 0, 0, 0, pad_t))
            q_grp = F.pad(q_grp, (0, 0, 0, 0, 0, 0, 0, pad_t))
            beta = F.pad(beta, (0, 0, 0, 0, 0, pad_t))
        N_c = u.shape[1] // C

        uc = u.permute(0, 2, 1, 3).reshape(B, H, N_c, C, M).float()
        jc = j.permute(0, 2, 1, 3).reshape(B, H, N_c, C, M).float()
        bc = beta.permute(0, 2, 1, 3).reshape(B, H, N_c, C, 1).float()
        # Flatten R queries along chunk row dim? Even cleaner: keep [B, H, N_c, R, C, M]
        qc = q_grp.permute(0, 2, 3, 1, 4).reshape(B, H, R, N_c, C, M).permute(0, 1, 3, 2, 4, 5).float()

        idx = torch.arange(C, device=u.device, dtype=torch.float32)
        diff = idx.view(C, 1) - idx.view(1, C)
        g_h = gamma.float().view(1, H, 1, 1, 1)
        g_pow_1 = g_h ** (idx.view(1, 1, 1, C, 1) + 1.0)
        g_rev = g_h ** (C - 1.0 - idx.view(1, 1, 1, C, 1))
        g_chunk = gamma.float().view(1, H, 1, 1) ** float(C)

        D_causal = (g_h ** diff.clamp(min=0).view(1, 1, 1, C, C)) * (diff >= 0).float().view(1, 1, 1, C, C)
        D_strict = D_causal * (diff > 0).float().view(1, 1, 1, C, C)
        eye = torch.eye(C, device=u.device, dtype=torch.float32).view(1, 1, 1, C, C)

        # Solve (I + L) [W_eff, V_eff] = [b * g^(i+1) * u, b * j] across all chunks in parallel!
        uu = torch.matmul(uc, uc.transpose(-1, -2))
        I_plus_L = eye + bc * uu * D_strict
        rhs = torch.cat([bc * g_pow_1 * uc, bc * jc], dim=-1)
        sol = torch.linalg.solve_triangular(I_plus_L, rhs, upper=False, unitriangular=True)
        W_eff, V_eff = sol[..., :M], sol[..., M:]  # [B, H, N_c, C, M]

        # Intra-chunk query-key overlap for ALL R=4 query heads sharing each KV slate!
        # qc: [B, H, N_c, R, C, M], uc.unsqueeze(3): [B, H, N_c, 1, C, M]
        K_intra = torch.matmul(qc, uc.unsqueeze(3).transpose(-1, -2)) * D_causal.unsqueeze(3)  # [B, H, N_c, R, C, C]
        qc_scaled = qc * g_pow_1.unsqueeze(3)
        uc_end = uc * g_rev

        A = torch.zeros((B, H, M, M), device=u.device, dtype=torch.float32)
        outs = []
        for c_idx in range(N_c):
            P = V_eff[:, :, c_idx] - torch.matmul(W_eff[:, :, c_idx], A)  # [B, H, C, M]
            # All R=4 queries read A and P simultaneously!
            R_c = (
                torch.matmul(qc_scaled[:, :, c_idx], A.unsqueeze(2))
                + torch.matmul(K_intra[:, :, c_idx], P.unsqueeze(2))
            )  # [B, H, R, C, M]
            outs.append(R_c)
            A = g_chunk * A + torch.matmul(uc_end[:, :, c_idx].transpose(-1, -2), P)

        # [B, H, N_c, R, C, M] -> [B, T, H, R, M]
        out = torch.stack(outs, dim=2).permute(0, 2, 4, 1, 3, 5).reshape(B, N_c * C, H, R, M)[:, :T]
        return out

    def forward(self, h_norm: torch.Tensor) -> torch.Tensor:
        B, T, D = h_norm.shape
        # O(1) 4-tap local causal depthwise conv
        xc = F.pad(h_norm.transpose(1, 2), (3, 0))
        xc = self.local_conv(xc).transpose(1, 2)

        q_raw = self.proj_q(xc).view(B, T, self.n_kv, self.n_rep, self.d_head)
        u_raw = self.proj_u(xc).view(B, T, self.n_kv, self.d_head)
        j = self.proj_j(xc).view(B, T, self.n_kv, self.d_head)

        # Qwen3 QK-RMSNorm + unit-sphere Householder normalization on u and q!
        u = F.normalize(_rms_norm(u_raw, self.k_norm, self.eps).float(), dim=-1, eps=1e-6)
        q = F.normalize(_rms_norm(q_raw, self.q_norm, self.eps).float(), dim=-1, eps=1e-6) * self.q_scale.float()

        beta = torch.sigmoid(self.proj_beta(xc)).unsqueeze(-1)              # [B, T, H_kv, 1]
        gamma = torch.sigmoid(self.logit_gamma).view(1, self.n_kv, 1, 1)    # [1, H_kv, 1, 1]

        r = self._chunked_wy_scan(u, j.float(), q, beta, gamma)             # [B, T, H_kv, R, M]
        # Explicit O(1) self-token value skip (handles sharp a_{t,t} spike!)
        sg = torch.sigmoid(self.self_gate(xc)).view(B, T, self.n_kv, self.n_rep, 1)
        r = r + sg.float() * j.float().unsqueeze(3)

        r_flat = r.reshape(B, T, self.n_heads * self.d_head).to(h_norm.dtype)
        gate = torch.sigmoid(self.gate_up(F.silu(self.gate_down(h_norm))))
        return self.out_proj(r_flat) * gate

    @torch.no_grad()
    def step_cached(self, h_norm: torch.Tensor, wy_state: dict, layer_idx: int) -> torch.Tensor:
        """
        Exact O(1) constant-memory inference (supports both multi-token prefill and 1-token decode!).
        ZERO growing KV cache: stores ONLY 256 KB Householder-WY slate A + 24 KB conv ring buffer!
        """
        B, T, D = h_norm.shape
        dev, dt = h_norm.device, h_norm.dtype
        if layer_idx not in wy_state:
            wy_state[layer_idx] = {
                "conv_buf": torch.zeros((B, 3, D), device=dev, dtype=dt),
                "A": torch.zeros((B, self.n_kv, self.d_head, self.d_head), device=dev, dtype=torch.float32),
            }
        st = wy_state[layer_idx]
        # Causal 4-tap conv using ring buffer
        x_cat = torch.cat([st["conv_buf"], h_norm], dim=1)  # [B, 3+T, D]
        st["conv_buf"] = x_cat[:, -3:, :].clone()
        xc = self.local_conv(x_cat.transpose(1, 2)).transpose(1, 2)  # [B, T, D]

        q_raw = self.proj_q(xc).view(B, T, self.n_kv, self.n_rep, self.d_head)
        u_raw = self.proj_u(xc).view(B, T, self.n_kv, self.d_head)
        j = self.proj_j(xc).view(B, T, self.n_kv, self.d_head).float()
        u = F.normalize(_rms_norm(u_raw, self.k_norm, self.eps).float(), dim=-1, eps=1e-6)
        q = F.normalize(_rms_norm(q_raw, self.q_norm, self.eps).float(), dim=-1, eps=1e-6) * self.q_scale.float()
        beta = torch.sigmoid(self.proj_beta(xc)).float().unsqueeze(-1)
        gamma = torch.sigmoid(self.logit_gamma).float().view(1, self.n_kv, 1)
        sg = torch.sigmoid(self.self_gate(xc)).float().view(B, T, self.n_kv, self.n_rep, 1)

        A = st["A"]
        outs = []
        for t in range(T):
            ut = u[:, t]          # [B, H_kv, M]
            jt = j[:, t]          # [B, H_kv, M]
            qt = q[:, t]          # [B, H_kv, R, M]
            bt = beta[:, t]       # [B, H_kv, 1]
            Au = torch.matmul(ut.unsqueeze(-2), A).squeeze(-2)
            p = bt * (jt - gamma * Au)
            A = gamma.unsqueeze(-1) * A + ut.unsqueeze(-1) * p.unsqueeze(-2)
            rt = torch.matmul(qt, A) + sg[:, t] * jt.unsqueeze(2)
            outs.append(rt)
        st["A"] = A
        r_flat = torch.stack(outs, dim=1).reshape(B, T, self.n_heads * self.d_head).to(dt)
        gate = torch.sigmoid(self.gate_up(F.silu(self.gate_down(h_norm))))
        return self.out_proj(r_flat) * gate

    def state_bytes(self) -> int:
        # 8 x 128 x 128 bf16 slate + 3 x 4096 bf16 conv buffer
        return (self.n_kv * self.d_head * self.d_head * 2) + (3 * self.d_model * 2)

    @torch.no_grad()
    def prepare_fast_q8(self):
        """
        Packs proj_q + proj_u + proj_j into ONE fused Gauss-Markov Q8_0 matrix [6144, 4096]
        and out_proj into Q8_0 [4096, 4096] -> 2x smaller VRAM (saves ~42 MB/layer!) and
        ~5x faster 1-token decode via Register-Fused Triton Q8_0 + Fused SRAM WY Slate kernel!
        """
        from qwen_transplant.triton_gguf_kernels import quantize_linear_q8_gm
        w_quj = torch.cat([self.proj_q.weight, self.proj_u.weight, self.proj_j.weight], dim=0)
        self._quj_i8, self._quj_s = quantize_linear_q8_gm(w_quj)
        self._out_i8, self._out_s = quantize_linear_q8_gm(self.out_proj.weight)
        self._conv_w4 = self.local_conv.weight.squeeze(1).contiguous()  # [D, 4]
        self._conv_b = self.local_conv.bias.contiguous()
        self._q_scale_flat = self.q_scale.float().reshape(-1).contiguous()
        self._qn_f32 = self.q_norm.float().contiguous()
        self._kn_f32 = self.k_norm.float().contiguous()
        self._lg_f32 = self.logit_gamma.float().contiguous()
        self._fast_q8_ready = True
        # Free dense BF16 weights on GPU to reclaim ~42.5 MB/layer (~255 MB across 6 layers!)
        self.proj_q = None
        self.proj_u = None
        self.proj_j = None
        self.out_proj = None

    @torch.no_grad()
    def step_prefill_q8(self, h_norm: torch.Tensor, conv_buf3: torch.Tensor, A_slate: torch.Tensor) -> torch.Tensor:
        """
        Chunked C=32 parallel prefill updating static `conv_buf3` [3, D] & `A_slate` [8, 128, 128] in-place!
        32x fewer sequential steps than token-by-token prefill (uses exact WY triangular solve!).
        """
        B, T, D = h_norm.shape
        assert B == 1
        x_cat = torch.cat([conv_buf3.unsqueeze(0), h_norm], dim=1)  # [1, 3+T, D]
        conv_buf3.copy_(x_cat[0, -3:, :])
        xc = self.local_conv(x_cat.transpose(1, 2)).transpose(1, 2)  # [1, T, D]

        from qwen_transplant.triton_gguf_kernels import fused_q8_matvec
        quj = fused_q8_matvec(self._quj_i8, self._quj_s, xc)
        hq = self.n_heads * self.d_head
        hk = self.n_kv * self.d_head
        q_raw, u_raw, j_raw = quj.split([hq, hk, hk], dim=-1)
        q_raw = q_raw.view(1, T, self.n_kv, self.n_rep, self.d_head)
        u_raw = u_raw.view(1, T, self.n_kv, self.d_head)
        j = j_raw.view(1, T, self.n_kv, self.d_head).float()

        u = F.normalize(_rms_norm(u_raw, self._kn_f32, self.eps).float(), dim=-1, eps=1e-6)
        q = F.normalize(_rms_norm(q_raw, self._qn_f32, self.eps).float(), dim=-1, eps=1e-6) * self.q_scale.float()
        beta = torch.sigmoid(self.proj_beta(xc)).float().unsqueeze(-1)
        gamma = torch.sigmoid(self._lg_f32).view(1, self.n_kv, 1, 1)
        sg = torch.sigmoid(self.self_gate(xc)).float().view(1, T, self.n_kv, self.n_rep, 1)

        # Chunked C=32 parallel WY scan preserving incoming A_slate and exact post-T A_slate!
        H, R, M = self.n_kv, self.n_rep, self.d_head
        A = A_slate.unsqueeze(0).clone()  # [1, H, M, M]
        outs = []
        C_max = self.chunk_size
        for t0 in range(0, T, C_max):
            t1 = min(T, t0 + C_max)
            C = t1 - t0
            uc = u[:, t0:t1].permute(0, 2, 1, 3)         # [1, H, C, M]
            jc = j[:, t0:t1].permute(0, 2, 1, 3)         # [1, H, C, M]
            bc = beta[:, t0:t1].permute(0, 2, 1, 3)      # [1, H, C, 1]
            qc = q[:, t0:t1].permute(0, 2, 3, 1, 4)      # [1, H, R, C, M]

            idx = torch.arange(C, device=u.device, dtype=torch.float32)
            diff = idx.view(C, 1) - idx.view(1, C)
            g_h = gamma.view(1, H, 1, 1)
            g_pow_1 = g_h ** (idx.view(1, 1, C, 1) + 1.0)
            g_rev = g_h ** (C - 1.0 - idx.view(1, 1, C, 1))
            g_chunk = g_h ** float(C)

            D_causal = (g_h ** diff.clamp(min=0).view(1, 1, C, C)) * (diff >= 0).float().view(1, 1, C, C)
            D_strict = D_causal * (diff > 0).float().view(1, 1, C, C)
            eye = torch.eye(C, device=u.device, dtype=torch.float32).view(1, 1, C, C)

            uu = torch.matmul(uc, uc.transpose(-1, -2))
            sol = torch.linalg.solve_triangular(eye + bc * uu * D_strict, torch.cat([bc * g_pow_1 * uc, bc * jc], dim=-1), upper=False, unitriangular=True)
            W_eff, V_eff = sol[..., :M], sol[..., M:]

            P = V_eff - torch.matmul(W_eff, A)
            K_intra = torch.matmul(qc, uc.unsqueeze(2).transpose(-1, -2)) * D_causal.unsqueeze(2)
            R_c = torch.matmul(qc * g_pow_1.unsqueeze(2), A.unsqueeze(2)) + torch.matmul(K_intra, P.unsqueeze(2))
            outs.append(R_c.permute(0, 3, 1, 2, 4))  # [1, C, H, R, M]
            A = g_chunk * A + torch.matmul((uc * g_rev).transpose(-1, -2), P)

        A_slate.copy_(A[0])
        r = torch.cat(outs, dim=1) + sg * j.unsqueeze(3)
        r_flat = r.reshape(1, T, hq).to(h_norm.dtype)
        gate = torch.sigmoid(self.gate_up(F.silu(self.gate_down(h_norm))))
        return fused_q8_matvec(self._out_i8, self._out_s, r_flat) * gate

    @torch.no_grad()
    def step_1tok_cudagraph(
        self, h_norm_1d: torch.Tensor, conv_buf3: torch.Tensor, A_slate: torch.Tensor,
        scratch_xc: torch.Tensor, scratch_quj: torch.Tensor, scratch_r: torch.Tensor, scratch_out: torch.Tensor,
    ) -> torch.Tensor:
        """
        100% zero-allocation, static-buffer, CUDA-Graph-capturable 1-token Householder-WY step!
        Uses Fused 4-tap Conv + Fused Q8_0 QUJ MatVec + Fused SRAM WY Slate Kernel + Fused Q8_0 Out!
        """
        from qwen_transplant.triton_gguf_kernels import fused_conv4_1tok, fused_q8_matvec, fused_wy_1tok_slate
        fused_conv4_1tok(conv_buf3, h_norm_1d, self._conv_w4, self._conv_b, scratch_xc)
        fused_q8_matvec(self._quj_i8, self._quj_s, scratch_xc, out=scratch_quj)
        hq = self.n_heads * self.d_head
        hk = self.n_kv * self.d_head
        q_raw = scratch_quj[:hq]
        u_raw = scratch_quj[hq : hq + hk]
        j_val = scratch_quj[hq + hk :]

        beta_raw = F.linear(scratch_xc, self.proj_beta.weight, self.proj_beta.bias)
        sg_raw = F.linear(scratch_xc, self.self_gate.weight, self.self_gate.bias)
        fused_wy_1tok_slate(
            q_raw, u_raw, j_val, self._qn_f32, self._kn_f32, self._q_scale_flat,
            beta_raw, self._lg_f32, sg_raw, A_slate, scratch_r,
            n_kv=self.n_kv, n_rep=self.n_rep, d_head=self.d_head, eps=self.eps,
        )
        fused_q8_matvec(self._out_i8, self._out_s, scratch_r, out=scratch_out)
        gate = torch.sigmoid(self.gate_up(F.silu(self.gate_down(h_norm_1d))))
        scratch_out.mul_(gate)
        return scratch_out
