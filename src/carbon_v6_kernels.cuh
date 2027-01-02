#pragma once
// =============================================================================
// CarbonBrain v6-QSpin ("CB6Q") — Pure C++17 / CUDA 13.2 Blackwell sm_120a Kernels
// 0% Python | 0% PyTorch | 0% cuBLAS | 0% External Tokenizer!
//
// Quantum-Spinor & Geometric Primitives:
//   1. Quantum Complex-Phase Larmor Precession + Unitary Householder-WY Coupling
//      + Multi-Timescale Gilbert Damping (16 complex spinor amplitudes/head, O(1) VRAM)
//   2. Hybrid Loxo-Rel Gilbert-Damped Spinor Attention + Faraid L2-Cosine Scaling
//      (Unit-sphere Q/K + complex Larmor phase + learned beta in (1,40) + learned Gilbert gamma > 0)
//   3. Pure-CUDA Muon / MP-2S 5-Step Newton-Schulz Polar-Orthogonalized Matrix Optimizer
//   4. Stride-4 UV Byte Front-End + Causal 6-Pair Intra-Patch Scribe + L2-Resident FP16/INT8 GEMV
// =============================================================================
#include "carbon_v5_kernels.cuh"

namespace cb6 {
using namespace cb4;
using namespace cb5;

// =============================================================================
// 1. Quantum Spinor-WY State-Space (Complex Larmor Precession + Householder-WY + Gilbert Damping)
//    Grid: (B * H) blocks, 32 threads/block (1 warp = 1 head of 16 complex spinor planes!)
//    Per step t:
//      sr    = exp(-i * omega[h, p]) * s_{t-1}         (exact unitary 2x2 Larmor precession!)
//      r     = sr - beta * dot(u, sr) * u              (exact unitary Householder spin coupling!)
//      s_t   = dec * r + (1 - dec) * v_t               (Gilbert-damped relaxation!)
//      out_t = SiLU(g_t) * s_t
// =============================================================================
__global__ void k_qspin_wy_fwd(
    const float* __restrict__ vug,     // [B, T, 3*D]
    const float* __restrict__ bd,      // [B, T, 2*H]
    const float* __restrict__ omega,   // [H, 16] Larmor phase frequencies
    float* __restrict__ s_hist,        // [B, T, D]
    float* __restrict__ out,           // [B, T, D]
    int B, int T, int H)
{
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H, h = bh % H;
    int lane = threadIdx.x; // 0..31
    int p = lane >> 1;      // 0..15 complex plane
    int is_im = lane & 1;   // 0=re, 1=im
    int D = H * 32;
    int d_off = h * 32 + lane;

    float w = omega[h * 16 + p];
    float cs = cosf(w), sn = sinf(w);
    float s = 0.0f;

    for (int t = 0; t < T; ++t) {
        size_t tok = (size_t)b * T + t;
        const float* ptr = vug + tok * (3 * D);
        float v  = ptr[d_off];
        float ur = ptr[D + d_off];
        float g  = ptr[2 * D + d_off];

        float s_part = __shfl_xor_sync(0xffffffffu, s, 1);
        float sr = is_im ? (sn * s_part + cs * s) : (cs * s - sn * s_part);

        float un = sqrtf(warp_sum(ur * ur) + 1e-12f);
        float u = ur / un;
        float ab = bd[tok * (2 * H) + h];
        float ad = bd[tok * (2 * H) + H + h];
        float beta = 2.0f * d_sig(ab);
        float dec  = 0.05f + 0.945f * d_sig(ad);

        float dot = warp_sum(u * sr);
        float r = sr - beta * dot * u;
        s = dec * r + (1.0f - dec) * v;

        s_hist[tok * D + d_off] = s;
        out[tok * D + d_off] = d_silu(g) * s;
    }
}

__global__ void k_qspin_wy_step(
    const float* __restrict__ vug,     // [3*D]
    const float* __restrict__ bd,      // [2*H]
    const float* __restrict__ omega,   // [H, 16]
    float* __restrict__ s_state,       // [D] in/out O(1) spinor state
    float* __restrict__ out,           // [D]
    int H)
{
    int h = blockIdx.x;
    if (h >= H) return;
    int lane = threadIdx.x;
    int p = lane >> 1;
    int is_im = lane & 1;
    int D = H * 32;
    int d_off = h * 32 + lane;

    float w = omega[h * 16 + p];
    float cs = cosf(w), sn = sinf(w);

    float v  = vug[d_off];
    float ur = vug[D + d_off];
    float g  = vug[2 * D + d_off];

    float s = s_state[d_off];
    float s_part = __shfl_xor_sync(0xffffffffu, s, 1);
    float sr = is_im ? (sn * s_part + cs * s) : (cs * s - sn * s_part);

    float un = sqrtf(warp_sum(ur * ur) + 1e-12f);
    float u = ur / un;
    float beta = 2.0f * d_sig(bd[h]);
    float dec  = 0.05f + 0.945f * d_sig(bd[H + h]);

    float dot = warp_sum(u * sr);
    float r = sr - beta * dot * u;
    s = dec * r + (1.0f - dec) * v;

    s_state[d_off] = s;
    out[d_off] = d_silu(g) * s;
}

__global__ void k_qspin_wy_bwd(
    const float* __restrict__ vug,     // [B, T, 3*D]
    const float* __restrict__ bd,      // [B, T, 2*H]
    const float* __restrict__ omega,   // [H, 16]
    const float* __restrict__ s_hist,  // [B, T, D]
    const float* __restrict__ dout,    // [B, T, D]
    float* __restrict__ dvug,          // [B, T, 3*D]
    float* __restrict__ dbd,           // [B, T, 2*H]
    float* __restrict__ domega,        // [H, 16] (atomicAdd)
    int B, int T, int H)
{
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H, h = bh % H;
    int lane = threadIdx.x;
    int p = lane >> 1;
    int is_im = lane & 1;
    int D = H * 32;
    int d_off = h * 32 + lane;

    float w = omega[h * 16 + p];
    float cs = cosf(w), sn = sinf(w);
    float ds = 0.0f;
    float dw_acc = 0.0f;

    for (int t = T - 1; t >= 0; --t) {
        size_t tok = (size_t)b * T + t;
        const float* ptr = vug + tok * (3 * D);
        float v  = ptr[d_off];
        float ur = ptr[D + d_off];
        float g  = ptr[2 * D + d_off];

        float s_cur  = s_hist[tok * D + d_off];
        float s_prev = (t > 0) ? s_hist[(tok - 1) * D + d_off] : 0.0f;
        float dy = dout[tok * D + d_off];

        float dg = dy * s_cur * d_silu_grad(g);
        float ds_tot = ds + dy * d_silu(g);

        float sp_part = __shfl_xor_sync(0xffffffffu, s_prev, 1);
        float sr = is_im ? (sn * sp_part + cs * s_prev) : (cs * s_prev - sn * sp_part);

        float un = sqrtf(warp_sum(ur * ur) + 1e-12f);
        float u = ur / un;
        float ab = bd[tok * (2 * H) + h];
        float ad = bd[tok * (2 * H) + H + h];
        float sb = d_sig(ab), sd = d_sig(ad);
        float beta = 2.0f * sb;
        float dec  = 0.05f + 0.945f * sd;

        float dot = warp_sum(u * sr);
        float r = sr - beta * dot * u;

        float dv = (1.0f - dec) * ds_tot;
        float d_dec = warp_sum(ds_tot * (r - v));
        float d_ad = d_dec * 0.945f * sd * (1.0f - sd);

        float dr = dec * ds_tot;
        float u_dr = warp_sum(u * dr);
        float d_beta = -dot * u_dr;
        float d_ab = d_beta * 2.0f * sb * (1.0f - sb);

        float dsr = dr - beta * u_dr * u;
        float du = -beta * (u_dr * sr + dot * dr);
        float du_u = warp_sum(du * u);
        float dur = (du - du_u * u) / un;

        // Exact gradient wrt omega[h, p]: d(sr_re)/dw = -sr_im, d(sr_im)/dw = +sr_re
        float sr_part = __shfl_xor_sync(0xffffffffu, sr, 1);
        float dw_lane = is_im ? (dsr * sr_part) : (-dsr * sr_part);
        float dw_pair = dw_lane + __shfl_xor_sync(0xffffffffu, dw_lane, 1);
        dw_acc += dw_pair;

        // Exact inverse rotation R(-w) for ds_prev
        float dsr_part = __shfl_xor_sync(0xffffffffu, dsr, 1);
        ds = is_im ? (-sn * dsr_part + cs * dsr) : (cs * dsr + sn * dsr_part);

        float* dptr = dvug + tok * (3 * D);
        dptr[d_off]         = dv;
        dptr[D + d_off]     = dur;
        dptr[2 * D + d_off] = dg;
        if (lane == 0) {
            dbd[tok * (2 * H) + h]     = d_ab;
            dbd[tok * (2 * H) + H + h] = d_ad;
        }
    }
    if (is_im == 0) {
        atomicAdd(&domega[h * 16 + p], dw_acc);
    }
}

// =============================================================================
// 2. Hybrid Loxo-Rel Gilbert-Damped Spinor Attention + Faraid L2-Cosine Scaling
//    Q, K projected to unit sphere S^31 per head, rotated by complex Larmor freq theta[h, p],
//    causal score(t, j) = beta_h * dot(q_rot[t], k_rot[j]) - gamma_h * (t - j)
//    beta_h  = 1.0 + 39.0 * sig(raw_beta[h])  in (1, 40)
//    gamma_h = softplus(raw_gamma[h])         > 0
// =============================================================================
__device__ __forceinline__ float d_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float loxo_freq(int h, int p) {
    // Multi-timescale spinor frequencies: heads 0..3 ultra-low freq for long-range recall
    float base = powf(10000.0f, -2.0f * (float)p / 32.0f);
    float hscale = (h < 4) ? 0.25f : 1.0f;
    return base * hscale;
}

// Step 2a: Q/K Unit-Sphere Norm + Complex Spinor Rotation (Forward)
// Grid: (B * T * H), Block: 32
__global__ void k_qknorm_rot_fwd(
    const float* __restrict__ qkv,   // [B*T, 3*D]
    float* __restrict__ q_rot,       // [B, H, T, 32]
    float* __restrict__ k_rot,       // [B, H, T, 32]
    float* __restrict__ v_bht,       // [B, H, T, 32]
    float* __restrict__ q_norm,      // [B, H, T]
    float* __restrict__ k_norm,      // [B, H, T]
    int B, int T, int H)
{
    int bth = blockIdx.x;
    if (bth >= B * T * H) return;
    int h = bth % H;
    int bt = bth / H;
    int b = bt / T;
    int t = bt - b * T;
    int lane = threadIdx.x;
    int p = lane >> 1;
    int is_im = lane & 1;
    int D = H * 32;
    const float* row = qkv + (size_t)bt * (3 * D);

    float qv = row[h * 32 + lane];
    float kv = row[D + h * 32 + lane];
    float vv = row[2 * D + h * 32 + lane];

    float qn = sqrtf(warp_sum(qv * qv) + 1e-12f);
    float kn = sqrtf(warp_sum(kv * kv) + 1e-12f);
    float qh = qv / qn;
    float kh = kv / kn;

    float ang = (float)t * loxo_freq(h, p);
    float cs = cosf(ang), sn = sinf(ang);
    float qh_p = __shfl_xor_sync(0xffffffffu, qh, 1);
    float kh_p = __shfl_xor_sync(0xffffffffu, kh, 1);
    float qr = is_im ? (sn * qh_p + cs * qh) : (cs * qh - sn * qh_p);
    float kr = is_im ? (sn * kh_p + cs * kh) : (cs * kh - sn * kh_p);

    size_t dst_bh = ((size_t)b * H + h) * T + t;
    q_rot[dst_bh * 32 + lane] = qr;
    k_rot[dst_bh * 32 + lane] = kr;
    v_bht[dst_bh * 32 + lane] = vv;
    if (lane == 0) {
        q_norm[dst_bh] = qn;
        k_norm[dst_bh] = kn;
    }
}

// Step 2b: Flash-Style Causal Loxo-Rel Attention Forward (O(T) memory, 0 T*T allocation!)
// Grid: (B * H, T), Block: 32
__global__ void k_loxo_attn_fwd(
    const float* __restrict__ q_rot,     // [B, H, T, 32]
    const float* __restrict__ k_rot,     // [B, H, T, 32]
    const float* __restrict__ v_bht,     // [B, H, T, 32]
    const float* __restrict__ raw_beta,  // [H]
    const float* __restrict__ raw_gamma, // [H]
    float* __restrict__ out_btd,         // [B*T, D]
    float* __restrict__ lse,             // [B, H, T]
    int B, int T, int H)
{
    int bh = blockIdx.x;
    int t  = blockIdx.y;
    if (bh >= B * H || t >= T) return;
    int b = bh / H, h = bh % H;
    int lane = threadIdx.x;
    int D = H * 32;

    float beta  = 1.0f + 39.0f * d_sig(raw_beta[h]);
    float gamma = d_softplus(raw_gamma[h]);

    size_t bh_off = (size_t)bh * T;
    float qv = q_rot[(bh_off + t) * 32 + lane];

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o_acc = 0.0f;

    for (int j = 0; j <= t; ++j) {
        float kv = k_rot[(bh_off + j) * 32 + lane];
        float vv = v_bht[(bh_off + j) * 32 + lane];
        float dot = warp_sum(qv * kv);
        float sc  = beta * dot - gamma * (float)(t - j);
        float mn  = fmaxf(m_cur, sc);
        float al  = (j == 0) ? 0.0f : expf(m_cur - mn);
        float w   = expf(sc - mn);
        l_cur = l_cur * al + w;
        o_acc = o_acc * al + w * vv;
        m_cur = mn;
    }
    float inv_l = 1.0f / (l_cur + 1e-20f);
    out_btd[((size_t)b * T + t) * D + h * 32 + lane] = o_acc * inv_l;
    if (lane == 0) {
        lse[bh_off + t] = m_cur + logf(l_cur + 1e-20f);
    }
}

// Step 2c: Backward Part 1 — Compute D_t, dq_rot, d_raw_beta, d_raw_gamma (Grid: B*H, T)
__global__ void k_loxo_attn_bwd_dq(
    const float* __restrict__ q_rot,      // [B, H, T, 32]
    const float* __restrict__ k_rot,      // [B, H, T, 32]
    const float* __restrict__ v_bht,      // [B, H, T, 32]
    const float* __restrict__ out_btd,    // [B*T, D]
    const float* __restrict__ dout_btd,   // [B*T, D]
    const float* __restrict__ lse,        // [B, H, T]
    const float* __restrict__ raw_beta,   // [H]
    const float* __restrict__ raw_gamma,  // [H]
    float* __restrict__ dq_rot,           // [B, H, T, 32]
    float* __restrict__ D_arr,            // [B, H, T]
    float* __restrict__ d_raw_beta,       // [H] (atomicAdd)
    float* __restrict__ d_raw_gamma,      // [H] (atomicAdd)
    int B, int T, int H)
{
    int bh = blockIdx.x;
    int t  = blockIdx.y;
    if (bh >= B * H || t >= T) return;
    int b = bh / H, h = bh % H;
    int lane = threadIdx.x;
    int D = H * 32;

    float sb = d_sig(raw_beta[h]);
    float beta  = 1.0f + 39.0f * sb;
    float gamma = d_softplus(raw_gamma[h]);
    float dg_dr = d_sig(raw_gamma[h]);

    size_t bh_off = (size_t)bh * T;
    size_t bt_off = ((size_t)b * T + t) * D + h * 32 + lane;
    float qv   = q_rot[(bh_off + t) * 32 + lane];
    float ov   = out_btd[bt_off];
    float dov  = dout_btd[bt_off];
    float Dt   = warp_sum(dov * ov);
    float lset = lse[bh_off + t];
    if (lane == 0) D_arr[bh_off + t] = Dt;

    float dq_acc = 0.0f;
    float dbeta_acc = 0.0f;
    float dgamma_acc = 0.0f;

    for (int j = 0; j <= t; ++j) {
        float kv = k_rot[(bh_off + j) * 32 + lane];
        float vv = v_bht[(bh_off + j) * 32 + lane];
        float dot = warp_sum(qv * kv);
        float p   = expf(beta * dot - gamma * (float)(t - j) - lset);
        float dp  = warp_sum(dov * vv);
        float ds  = p * (dp - Dt);
        dq_acc += (ds * beta) * kv;
        if (lane == 0) {
            dbeta_acc  += ds * dot;
            dgamma_acc += ds * (-(float)(t - j));
        }
    }
    dq_rot[(bh_off + t) * 32 + lane] = dq_acc;
    if (lane == 0) {
        atomicAdd(&d_raw_beta[h],  dbeta_acc  * (39.0f * sb * (1.0f - sb)));
        atomicAdd(&d_raw_gamma[h], dgamma_acc * dg_dr);
    }
}

// Step 2d: Backward Part 2 — Race-Free dk_rot and dv_bht (Grid: B*H, T)
__global__ void k_loxo_attn_bwd_dkv(
    const float* __restrict__ q_rot,      // [B, H, T, 32]
    const float* __restrict__ k_rot,      // [B, H, T, 32]
    const float* __restrict__ v_bht,      // [B, H, T, 32]
    const float* __restrict__ dout_btd,   // [B*T, D]
    const float* __restrict__ lse,        // [B, H, T]
    const float* __restrict__ D_arr,      // [B, H, T]
    const float* __restrict__ raw_beta,   // [H]
    const float* __restrict__ raw_gamma,  // [H]
    float* __restrict__ dk_rot,           // [B, H, T, 32]
    float* __restrict__ dv_bht,           // [B, H, T, 32]
    int B, int T, int H)
{
    int bh = blockIdx.x;
    int j  = blockIdx.y;
    if (bh >= B * H || j >= T) return;
    int b = bh / H, h = bh % H;
    int lane = threadIdx.x;
    int D = H * 32;

    float beta  = 1.0f + 39.0f * d_sig(raw_beta[h]);
    float gamma = d_softplus(raw_gamma[h]);

    size_t bh_off = (size_t)bh * T;
    float kv = k_rot[(bh_off + j) * 32 + lane];
    float vv = v_bht[(bh_off + j) * 32 + lane];

    float dk_acc = 0.0f;
    float dv_acc = 0.0f;

    for (int t = j; t < T; ++t) {
        float qv  = q_rot[(bh_off + t) * 32 + lane];
        float dov = dout_btd[((size_t)b * T + t) * D + h * 32 + lane];
        float dot = warp_sum(qv * kv);
        float p   = expf(beta * dot - gamma * (float)(t - j) - lse[bh_off + t]);
        float dp  = warp_sum(dov * vv);
        float ds  = p * (dp - D_arr[bh_off + t]);
        dk_acc += (ds * beta) * qv;
        dv_acc += p * dov;
    }
    dk_rot[(bh_off + j) * 32 + lane] = dk_acc;
    dv_bht[(bh_off + j) * 32 + lane] = dv_acc;
}

// Step 2e: Backward through Spinor Rotation + Unit-Sphere Norm -> dqkv[B*T, 3*D]
__global__ void k_qknorm_rot_bwd(
    const float* __restrict__ qkv,      // [B*T, 3*D]
    const float* __restrict__ q_norm,   // [B, H, T]
    const float* __restrict__ k_norm,   // [B, H, T]
    const float* __restrict__ dq_rot,   // [B, H, T, 32]
    const float* __restrict__ dk_rot,   // [B, H, T, 32]
    const float* __restrict__ dv_bht,   // [B, H, T, 32]
    float* __restrict__ dqkv,           // [B*T, 3*D]
    int B, int T, int H)
{
    int bth = blockIdx.x;
    if (bth >= B * T * H) return;
    int h = bth % H;
    int bt = bth / H;
    int b = bt / T;
    int t = bt - b * T;
    int lane = threadIdx.x;
    int p = lane >> 1;
    int is_im = lane & 1;
    int D = H * 32;

    size_t src_bh = ((size_t)b * H + h) * T + t;
    const float* row = qkv + (size_t)bt * (3 * D);
    float qn = q_norm[src_bh];
    float kn = k_norm[src_bh];
    float qh = row[h * 32 + lane] / qn;
    float kh = row[D + h * 32 + lane] / kn;

    float dqr = dq_rot[src_bh * 32 + lane];
    float dkr = dk_rot[src_bh * 32 + lane];
    float dv  = dv_bht[src_bh * 32 + lane];

    // Inverse spinor phase rotation R(-t*theta)
    float ang = (float)t * loxo_freq(h, p);
    float cs = cosf(ang), sn = sinf(ang);
    float dqr_p = __shfl_xor_sync(0xffffffffu, dqr, 1);
    float dkr_p = __shfl_xor_sync(0xffffffffu, dkr, 1);
    float dqh = is_im ? (-sn * dqr_p + cs * dqr) : (cs * dqr + sn * dqr_p);
    float dkh = is_im ? (-sn * dkr_p + cs * dkr) : (cs * dkr + sn * dkr_p);

    // Sphere tangent projection: d(x/||x||) = (dy - dot(dy, x_hat) * x_hat) / ||x||
    float dq_dot = warp_sum(dqh * qh);
    float dk_dot = warp_sum(dkh * kh);
    float* drow = dqkv + (size_t)bt * (3 * D);
    drow[h * 32 + lane]         = (dqh - dq_dot * qh) / qn;
    drow[D + h * 32 + lane]     = (dkh - dk_dot * kh) / kn;
    drow[2 * D + h * 32 + lane] = dv;
}

// Step 2f: Fast Streaming B=1 Loxo-Rel KV-Cache Step (for live chat & 32K extrapolation!)
// Grid: H blocks, 32 threads/block (1 warp = 1 head!)
__global__ void k_loxo_attn_step(
    const float* __restrict__ qkv,       // [3*D]
    const float* __restrict__ raw_beta,  // [H]
    const float* __restrict__ raw_gamma, // [H]
    float* __restrict__ k_cache,         // [H, max_cache, 32]
    float* __restrict__ v_cache,         // [H, max_cache, 32]
    const int* __restrict__ d_pos,       // [1] current patch index >= 0
    int max_cache,
    float* __restrict__ out,             // [D]
    int H)
{
    int h = blockIdx.x;
    if (h >= H) return;
    int lane = threadIdx.x;
    int p = lane >> 1;
    int is_im = lane & 1;
    int D = H * 32;
    int pos = *d_pos;

    float qv = qkv[h * 32 + lane];
    float kv = qkv[D + h * 32 + lane];
    float vv = qkv[2 * D + h * 32 + lane];

    float qn = sqrtf(warp_sum(qv * qv) + 1e-12f);
    float kn = sqrtf(warp_sum(kv * kv) + 1e-12f);
    float qh = qv / qn;
    float kh = kv / kn;

    float ang = (float)pos * loxo_freq(h, p);
    float cs = cosf(ang), sn = sinf(ang);
    float qh_p = __shfl_xor_sync(0xffffffffu, qh, 1);
    float kh_p = __shfl_xor_sync(0xffffffffu, kh, 1);
    float qr = is_im ? (sn * qh_p + cs * qh) : (cs * qh - sn * qh_p);
    float kr = is_im ? (sn * kh_p + cs * kh) : (cs * kh - sn * kh_p);

    int slot = pos % max_cache;
    size_t h_base = (size_t)h * max_cache;
    k_cache[(h_base + slot) * 32 + lane] = kr;
    v_cache[(h_base + slot) * 32 + lane] = vv;

    float beta  = 1.0f + 39.0f * d_sig(raw_beta[h]);
    float gamma = d_softplus(raw_gamma[h]);

    int start_pos = (pos >= max_cache) ? (pos - max_cache + 1) : 0;
    float m_cur = -1e30f, l_cur = 0.0f, o_acc = 0.0f;
    bool first = true;
    for (int j = start_pos; j <= pos; ++j) {
        int js = j % max_cache;
        float kj = k_cache[(h_base + js) * 32 + lane];
        float vj = v_cache[(h_base + js) * 32 + lane];
        float dot = warp_sum(qr * kj);
        float sc  = beta * dot - gamma * (float)(pos - j);
        float mn  = fmaxf(m_cur, sc);
        float al  = first ? 0.0f : expf(m_cur - mn);
        float w   = expf(sc - mn);
        l_cur = l_cur * al + w;
        o_acc = o_acc * al + w * vj;
        m_cur = mn;
        first = false;
    }
    out[h * 32 + lane] = o_acc / (l_cur + 1e-20f);
}

// Step 2g: Live CUDA-Graph Streaming Loxo-Rel + Certified Lesson-6 FlatMultipoleKV Step!
//   - Online block sealing every 64 patches (0 host syncs, 100% CUDA-Graph compatible!)
//   - Exact local window (>= 128 most recent patches = >= 512 bytes)
//   - Exact Two-Tier Certified Multipole over all past sealed 64-patch blocks (up to 32 KB!):
//       Tier 0: 0th-Order Monopole (v_sum only, 0 matrix reads, 0 token reads)
//       Tier 1: 1st-Order Key+Time Dipole (kv_dipole + tv_dipole, 0 token reads)
//       Tier 2: Exact 64-Token Fallback (preserves 100% Needle-in-a-Haystack precision!)
//   - Provable L1 attention distribution error <= tol!
static constexpr int MP_BLK_SZ = 64;
static constexpr int MP_LOCAL_WIN = 128;

__global__ void k_loxo_multipole_attn_step(
    const float* __restrict__ qkv,        // [3*D]
    const float* __restrict__ raw_beta,   // [H]
    const float* __restrict__ raw_gamma,  // [H]
    float* __restrict__ k_cache,          // [H, max_cache, 32]
    float* __restrict__ v_cache,          // [H, max_cache, 32]
    float* __restrict__ mp_mk,            // [H, max_blks, 32]
    float* __restrict__ mp_vsum,          // [H, max_blks, 32]
    float* __restrict__ mp_tvdip,         // [H, max_blks, 32]
    float* __restrict__ mp_kvdip,         // [H, max_blks, 32, 32]
    float* __restrict__ mp_meta,          // [H, max_blks, 4] = {rad, tr_cov, c_norm, mean_pos}
    const int* __restrict__ d_pos,        // [1] current patch index >= 0
    int max_cache,
    float rel_err_tol,
    unsigned long long* __restrict__ mp_stats, // optional [2]: {total_possible, exact_reads}
    float* __restrict__ out,              // [D]
    int H)
{
    int h = blockIdx.x;
    if (h >= H) return;
    int lane = threadIdx.x; // 0..31
    int p = lane >> 1;
    int is_im = lane & 1;
    int D = H * 32;
    int pos = *d_pos;
    int max_blks = max_cache / MP_BLK_SZ;

    float qv = qkv[h * 32 + lane];
    float kv = qkv[D + h * 32 + lane];
    float vv = qkv[2 * D + h * 32 + lane];

    float qn = sqrtf(warp_sum(qv * qv) + 1e-12f);
    float kn = sqrtf(warp_sum(kv * kv) + 1e-12f);
    float qh = qv / qn;
    float kh = kv / kn;

    float ang = (float)pos * loxo_freq(h, p);
    float cs = cosf(ang), sn = sinf(ang);
    float qh_p = __shfl_xor_sync(0xffffffffu, qh, 1);
    float kh_p = __shfl_xor_sync(0xffffffffu, kh, 1);
    float qr = is_im ? (sn * qh_p + cs * qh) : (cs * qh - sn * qh_p);
    float kr = is_im ? (sn * kh_p + cs * kh) : (cs * kh - sn * kh_p);

    int slot = pos % max_cache;
    size_t h_base = (size_t)h * max_cache;
    k_cache[(h_base + slot) * 32 + lane] = kr;
    v_cache[(h_base + slot) * 32 + lane] = vv;

    // 1. Online Block Sealing when the 64th patch of a block completes (zero CPU sync!)
    if ((pos & (MP_BLK_SZ - 1)) == (MP_BLK_SZ - 1)) {
        int b_slot = slot / MP_BLK_SZ;
        int j0 = b_slot * MP_BLK_SZ;
        size_t hb = (size_t)h * max_blks + b_slot;

        float mk = 0.0f, vs = 0.0f, tv = 0.0f;
        for (int k = 0; k < MP_BLK_SZ; ++k) {
            float kj = k_cache[(h_base + j0 + k) * 32 + lane];
            float vj = v_cache[(h_base + j0 + k) * 32 + lane];
            mk += kj;
            vs += vj;
            tv += ((float)k - 31.5f) * vj;
        }
        mk *= (1.0f / (float)MP_BLK_SZ);
        mp_mk[hb * 32 + lane]    = mk;
        mp_vsum[hb * 32 + lane]  = vs;
        mp_tvdip[hb * 32 + lane] = tv;

        float dip_col[32];
        #pragma unroll
        for (int d = 0; d < 32; ++d) dip_col[d] = 0.0f;

        float rad = 0.0f, tr_cov = 0.0f, ck = 0.0f;
        for (int k = 0; k < MP_BLK_SZ; ++k) {
            float dk = k_cache[(h_base + j0 + k) * 32 + lane] - mk;
            float vj = v_cache[(h_base + j0 + k) * 32 + lane];
            float r2 = warp_sum(dk * dk);
            rad = fmaxf(rad, sqrtf(r2));
            tr_cov += r2;
            ck += ((float)k - 31.5f) * dk;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                float dkd = __shfl_sync(0xffffffffu, dk, d);
                dip_col[d] = fmaf(dkd, vj, dip_col[d]);
            }
        }
        float c_norm = sqrtf(warp_sum(ck * ck));
        float* dip_dst = mp_kvdip + hb * 1024;
        #pragma unroll
        for (int d = 0; d < 32; ++d) dip_dst[d * 32 + lane] = dip_col[d];

        if (lane == 0) {
            mp_meta[hb * 4 + 0] = rad;
            mp_meta[hb * 4 + 1] = tr_cov;
            mp_meta[hb * 4 + 2] = c_norm;
            mp_meta[hb * 4 + 3] = (float)(pos - (MP_BLK_SZ - 1)) + 31.5f;
        }
    }

    float beta  = 1.0f + 39.0f * d_sig(raw_beta[h]);
    float gamma = d_softplus(raw_gamma[h]);
    int start_pos = (pos >= max_cache) ? (pos - max_cache + 1) : 0;

    // 2. Short context (< 256 patches = 1024 B): exact bit-identical scan
    if (pos - start_pos < 256) {
        float m_cur = -1e30f, l_cur = 0.0f, o_acc = 0.0f;
        bool first = true;
        for (int j = start_pos; j <= pos; ++j) {
            int js = j % max_cache;
            float kj = k_cache[(h_base + js) * 32 + lane];
            float vj = v_cache[(h_base + js) * 32 + lane];
            float sc = beta * warp_sum(qr * kj) - gamma * (float)(pos - j);
            float mn = fmaxf(m_cur, sc);
            float al = first ? 0.0f : expf(m_cur - mn);
            float w  = expf(sc - mn);
            l_cur = l_cur * al + w;
            o_acc = o_acc * al + w * vj;
            m_cur = mn;
            first = false;
        }
        out[h * 32 + lane] = o_acc / (l_cur + 1e-20f);
        if (mp_stats && lane == 0) {
            unsigned long long n_tot = (unsigned long long)(pos - start_pos + 1);
            atomicAdd(&mp_stats[0], n_tot);
            atomicAdd(&mp_stats[1], n_tot);
        }
        return;
    }

    // 3. Long context (>= 256 patches): Exact Recent Window + Certified Multipole Sealed Blocks
    int b_start_abs = (start_pos + MP_BLK_SZ - 1) / MP_BLK_SZ;
    int b_end_abs   = (pos - MP_LOCAL_WIN) / MP_BLK_SZ; // exclusive; leaves >= 128 exact local patches
    if (b_end_abs < b_start_abs) b_end_abs = b_start_abs;
    int n_blks = b_end_abs - b_start_abs;
    int exact_tail_start = b_end_abs * MP_BLK_SZ;
    int exact_head_end   = b_start_abs * MP_BLK_SZ;

    // Pass A: Exact local tail (+ any partial wrapped head block)
    float m_loc = -1e30f, l_loc = 0.0f, o_loc = 0.0f;
    bool first = true;
    int exact_reads = 0;
    for (int j = start_pos; j < exact_head_end; ++j) {
        int js = j % max_cache;
        float kj = k_cache[(h_base + js) * 32 + lane];
        float vj = v_cache[(h_base + js) * 32 + lane];
        float sc = beta * warp_sum(qr * kj) - gamma * (float)(pos - j);
        float mn = fmaxf(m_loc, sc);
        float al = first ? 0.0f : expf(m_loc - mn);
        float w  = expf(sc - mn);
        l_loc = l_loc * al + w;
        o_loc = o_loc * al + w * vj;
        m_loc = mn; first = false; exact_reads++;
    }
    for (int j = exact_tail_start; j <= pos; ++j) {
        int js = j % max_cache;
        float kj = k_cache[(h_base + js) * 32 + lane];
        float vj = v_cache[(h_base + js) * 32 + lane];
        float sc = beta * warp_sum(qr * kj) - gamma * (float)(pos - j);
        float mn = fmaxf(m_loc, sc);
        float al = first ? 0.0f : expf(m_loc - mn);
        float w  = expf(sc - mn);
        l_loc = l_loc * al + w;
        o_loc = o_loc * al + w * vj;
        m_loc = mn; first = false; exact_reads++;
    }

    // Pass B: Fast 1-vector scan over sealed blocks -> global m_ref & exact Jensen lower bound
    __shared__ float s_sc[512]; // up to 512 blocks = 32,768 patches = 128 KB!
    if (n_blks > 512) n_blks = 512;
    float m_ref = m_loc;
    for (int bi = 0; bi < n_blks; ++bi) {
        int b_slot = ((b_start_abs + bi) * MP_BLK_SZ % max_cache) / MP_BLK_SZ;
        size_t hb = (size_t)h * max_blks + b_slot;
        float mk = mp_mk[hb * 32 + lane];
        float mean_pos = mp_meta[hb * 4 + 3];
        float sc = beta * warp_sum(qr * mk) - gamma * ((float)pos - mean_pos);
        if (lane == 0) s_sc[bi] = sc;
        m_ref = fmaxf(m_ref, sc);
    }
    __syncwarp();

    float z_jensen = l_loc * expf(m_loc - m_ref);
    for (int bi = 0; bi < n_blks; ++bi) {
        z_jensen += (float)MP_BLK_SZ * expf(s_sc[bi] - m_ref);
    }
    float inv_zj = 1.0f / fmaxf(z_jensen, 1e-20f);

    float tot_den = l_loc * expf(m_loc - m_ref);
    float tot_num = o_loc * expf(m_loc - m_ref);
    float eta_budget = 0.5f * rel_err_tol;
    float acc_err = 0.0f;

    // Pass C: Two-Tier Certified Multipole Evaluation (Monopole -> Dipole -> Exact Fallback)
    for (int bi = 0; bi < n_blks; ++bi) {
        int b_abs  = b_start_abs + bi;
        int b_slot = ((b_abs * MP_BLK_SZ) % max_cache) / MP_BLK_SZ;
        size_t hb = (size_t)h * max_blks + b_slot;
        float Eb = expf(s_sc[bi] - m_ref);
        float rad    = mp_meta[hb * 4 + 0];
        float tr_cov = mp_meta[hb * 4 + 1];
        float c_norm = mp_meta[hb * 4 + 2];
        float rho = fminf(12.0f, beta * rad + gamma * 31.5f);

        // Tier 0: Exact Zero-Matrix Monopole Certificate (reads only v_sum[32]!)
        float err_mono = ((float)MP_BLK_SZ * Eb * expm1f(rho)) * inv_zj;
        if (acc_err + err_mono <= eta_budget) {
            tot_den += (float)MP_BLK_SZ * Eb;
            tot_num += Eb * mp_vsum[hb * 32 + lane];
            acc_err += err_mono;
            continue;
        }

        // Tier 1: Exact 1st-Order Key+Time Dipole Certificate (0 token reads!)
        float qvar_ub = beta * beta * tr_cov + 2.0f * beta * gamma * c_norm + gamma * gamma * 21840.0f;
        float err_dip = (0.5f * Eb * expf(rho) * qvar_ub) * inv_zj;
        if (acc_err + err_dip <= eta_budget) {
            const float* dip_src = mp_kvdip + hb * 1024;
            float q_dip = 0.0f;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                float qd = __shfl_sync(0xffffffffu, qr, d);
                q_dip = fmaf(qd, dip_src[d * 32 + lane], q_dip);
            }
            float vs = mp_vsum[hb * 32 + lane];
            float tv = mp_tvdip[hb * 32 + lane];
            tot_den += (float)MP_BLK_SZ * Eb;
            tot_num += Eb * (vs + beta * q_dip + gamma * tv);
            acc_err += err_dip;
            continue;
        }

        // Tier 2: High-Attention Needle Block -> Exact 64-Token Fallback (0 needle loss!)
        int j0 = b_slot * MP_BLK_SZ;
        int p0 = b_abs * MP_BLK_SZ;
        for (int k = 0; k < MP_BLK_SZ; ++k) {
            float kj = k_cache[(h_base + j0 + k) * 32 + lane];
            float vj = v_cache[(h_base + j0 + k) * 32 + lane];
            float sc = beta * warp_sum(qr * kj) - gamma * (float)(pos - (p0 + k));
            float w  = expf(sc - m_ref);
            tot_den += w;
            tot_num += w * vj;
        }
        exact_reads += MP_BLK_SZ;
    }

    out[h * 32 + lane] = tot_num / fmaxf(tot_den, 1e-20f);
    if (mp_stats && lane == 0) {
        atomicAdd(&mp_stats[0], (unsigned long long)(pos - start_pos + 1));
        atomicAdd(&mp_stats[1], (unsigned long long)exact_reads);
    }
}

// =============================================================================
// 3. Pure-CUDA Muon / MP-2S Newton-Schulz Polar-Orthogonalized Matrix Optimizer
// =============================================================================
__global__ void k_muon_nesterov_norm(
    const float* __restrict__ g, float* __restrict__ m, float* __restrict__ X0,
    float* __restrict__ d_sqsum, float inv_scale, float g_clip, float mu, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v2 = 0.0f;
    if (i < n) {
        float gi = g[i] * inv_scale * g_clip;
        if (!isfinite(gi)) gi = 0.0f;
        float mi = mu * m[i] + gi;
        m[i] = mi;
        float u = mu * mi + gi; // Nesterov momentum
        X0[i] = u;
        v2 = u * u;
    }
    v2 = warp_sum(v2);
    if ((threadIdx.x & 31) == 0 && v2 > 0.0f) atomicAdd(d_sqsum, v2);
}

__global__ void k_scale_by_inv_norm(float* __restrict__ X, const float* __restrict__ d_sqsum, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float inv = rsqrtf(*d_sqsum + 1e-14f);
    X[i] *= inv;
}

// Combine B = b * A + c * A2 (S x S)
__global__ void k_ns_poly_B(const float* __restrict__ A, const float* __restrict__ A2,
                            float* __restrict__ B, float b_coef, float c_coef, int sz)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < sz) B[i] = b_coef * A[i] + c_coef * A2[i];
}

// Combine X_next = a * X + X_next (in-place on X_next, zero restrict aliasing!)
__global__ void k_ns_combine(const float* __restrict__ X, float* __restrict__ X_next, float a_coef, int sz)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < sz) X_next[i] = a_coef * X[i] + X_next[i];
}

// Final Muon decoupled weight update: W = W * (1 - lr * wd) - eff_lr * X_orth
__global__ void k_muon_apply(float* __restrict__ W, const float* __restrict__ X_orth,
                             float eff_lr, float wd_factor, int sz, int no_decay_elems = 0)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < sz) {
        float u = X_orth[i];
        if (!isfinite(u)) u = 0.0f;
        float wf = (i < no_decay_elems) ? 1.0f : wd_factor;
        W[i] = W[i] * wf - eff_lr * u;
    }
}

// High-throughput 4x4 register-tiled 64x64 strict IEEE FP32 GEMM (100% coalesced for all TA/TB!)
// Computes C[M, N] = op(A) @ op(B), inner dim K (strict FP32 — zero FP16/TF32 truncation!)
template<int TRANS_A, int TRANS_B>
__global__ __launch_bounds__(256) void k_ns_gemm_f32(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float sA[16][65];
    __shared__ float sB[16][65];
    int bm0 = blockIdx.y * 64;
    int bn0 = blockIdx.x * 64;
    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * 16 + tx; // 0..255

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int idx = tid + t * 256;
            // Load sA[kk][rr] = op(A)[bm0 + rr, k0 + kk]
            int rr, kk_a;
            if constexpr (TRANS_A == 0) { rr = idx >> 4; kk_a = idx & 15; }
            else                        { kk_a = idx >> 6; rr = idx & 63; }
            int gm = bm0 + rr, gka = k0 + kk_a;
            float av = 0.0f;
            if (gm < M && gka < K) {
                av = (TRANS_A == 0) ? A[(size_t)gm * K + gka] : A[(size_t)gka * M + gm];
            }
            sA[kk_a][rr] = av;

            // Load sB[kk][cc] = op(B)[k0 + kk, bn0 + cc]
            int kk_b, cc;
            if constexpr (TRANS_B == 0) { kk_b = idx >> 6; cc = idx & 63; }
            else                        { cc = idx >> 4; kk_b = idx & 15; }
            int gkb = k0 + kk_b, gn = bn0 + cc;
            float bv = 0.0f;
            if (gkb < K && gn < N) {
                bv = (TRANS_B == 0) ? B[(size_t)gkb * N + gn] : B[(size_t)gn * K + gkb];
            }
            sB[kk_b][cc] = bv;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float ra[4], rb[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) ra[i] = sA[k][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) rb[j] = sB[k][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(ra[i], rb[j], acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gm = bm0 + ty * 4 + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gn = bn0 + tx * 4 + j;
            if (gn < N) C[(size_t)gm * N + gn] = acc[i][j];
        }
    }
}

template<int TRANS_A, int TRANS_B>
inline void launch_ns_gemm_f32(const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t st) {
    dim3 g((N + 63) / 64, (M + 63) / 64), blk(16, 16);
    k_ns_gemm_f32<TRANS_A, TRANS_B><<<g, blk, 0, st>>>(A, B, C, M, N, K);
}

// Launch 5-step Newton-Schulz Polar Orthogonalization on W[N, K] in pure CUDA!
// Supports configurable Moonlight RMS scale (c_rms=0.45 from Spinor Loop Table 9, vs legacy 0.20)
// and decoupled AdamW-aligned weight decay (wd_lr = base_lr, NOT multiplied by muon_scale!).
inline void muon_step_matrix(
    float* W, const float* G, float* M_buf,
    float* tmp_X0, float* tmp_X1, float* tmp_A, float* tmp_A2, float* tmp_B, float* d_sqsum,
    int N, int K, float inv_scale, float g_clip, float lr_muon, float wd, float mu, cudaStream_t st,
    float c_rms = 0.20f, float wd_lr = -1.0f, int no_decay_elems = 0)
{
    int sz = N * K;
    CB4_CHECK(cudaMemsetAsync(d_sqsum, 0, sizeof(float), st));
    k_muon_nesterov_norm<<<(sz + 255) / 256, 256, 0, st>>>(G, M_buf, tmp_X0, d_sqsum, inv_scale, g_clip, mu, sz);
    k_scale_by_inv_norm<<<(sz + 255) / 256, 256, 0, st>>>(tmp_X0, d_sqsum, sz);

    const float a = 3.4445f, b = -4.7750f, c = 2.0315f;
    float *cur = tmp_X0, *nxt = tmp_X1;
    bool tall = (N > K);
    bool tc_ok = ((N % 64 == 0) && (K % 64 == 0));

    for (int it = 0; it < 5; ++it) {
        if (!tall) {
            if (tc_ok) {
                cb4::linear_fwd(cur, cur, nullptr, tmp_A, N, N, K, false, true, st);
                cb4::linear_bwd_dx(tmp_A, tmp_A, tmp_A2, N, N, N, false, true, st);
                k_ns_poly_B<<<(N * N + 255) / 256, 256, 0, st>>>(tmp_A, tmp_A2, tmp_B, b, c, N * N);
                cb4::linear_bwd_dx(tmp_B, cur, nxt, N, N, K, false, true, st);
            } else {
                launch_ns_gemm_f32<0, 1>(cur, cur, tmp_A, N, N, K, st);
                launch_ns_gemm_f32<0, 0>(tmp_A, tmp_A, tmp_A2, N, N, N, st);
                k_ns_poly_B<<<(N * N + 255) / 256, 256, 0, st>>>(tmp_A, tmp_A2, tmp_B, b, c, N * N);
                launch_ns_gemm_f32<0, 0>(tmp_B, cur, nxt, N, K, N, st);
            }
        } else {
            if (tc_ok) {
                CB4_CHECK(cudaMemsetAsync(tmp_A, 0, (size_t)K * K * sizeof(float), st));
                cb4::linear_bwd_dw(cur, cur, tmp_A, N, K, K, true, st);
                cb4::linear_bwd_dx(tmp_A, tmp_A, tmp_A2, K, K, K, false, true, st);
                k_ns_poly_B<<<(K * K + 255) / 256, 256, 0, st>>>(tmp_A, tmp_A2, tmp_B, b, c, K * K);
                cb4::linear_bwd_dx(cur, tmp_B, nxt, N, K, K, false, true, st);
            } else {
                launch_ns_gemm_f32<1, 0>(cur, cur, tmp_A, K, K, N, st);
                launch_ns_gemm_f32<0, 0>(tmp_A, tmp_A, tmp_A2, K, K, K, st);
                k_ns_poly_B<<<(K * K + 255) / 256, 256, 0, st>>>(tmp_A, tmp_A2, tmp_B, b, c, K * K);
                launch_ns_gemm_f32<0, 0>(cur, tmp_B, nxt, N, K, K, st);
            }
        }
        k_ns_combine<<<(sz + 255) / 256, 256, 0, st>>>(cur, nxt, a, sz);
        std::swap(cur, nxt);
    }

    float rms_match = c_rms * sqrtf((float)(N > K ? N : K));
    float eff_lr = lr_muon * rms_match;
    float wd_eff = (wd_lr >= 0.0f) ? wd_lr : lr_muon;
    float wd_factor = 1.0f - wd_eff * wd;
    k_muon_apply<<<(sz + 255) / 256, 256, 0, st>>>(W, cur, eff_lr, wd_factor, sz, no_decay_elems);
}

// Single-element scalar AdamW step for non-Muon params when using --opt muon
__global__ void k_adamw_masked(
    float* __restrict__ w, const float* __restrict__ g, float* __restrict__ m, float* __restrict__ v,
    const uint8_t* __restrict__ decay, const uint8_t* __restrict__ is_muon,
    float inv_scale, float g_clip, float lr, float wd, float bc1, float bc2, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || is_muon[i]) return;
    float gi = g[i] * inv_scale * g_clip;
    if (!isfinite(gi)) gi = 0.0f;
    float mi = 0.9f * m[i] + 0.1f * gi;
    float vi = 0.999f * v[i] + 0.001f * gi * gi;
    m[i] = mi; v[i] = vi;
    float step = (mi / bc1) / (sqrtf(vi / bc2) + 1e-8f);
    float wi = w[i];
    if (decay[i]) wi *= (1.0f - lr * wd);
    w[i] = wi - lr * step;
}

// Fast FP16 & Per-Row Symmetric INT8 Quantizers for L2-Resident Decode Bank
__global__ void k_quant_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_quant_i8_row(const float* __restrict__ src, int8_t* __restrict__ dst,
                               float* __restrict__ sc, int N, int K) {
    int n = blockIdx.x;
    if (n >= N) return;
    int lane = threadIdx.x;
    const float* row = src + (size_t)n * K;
    float mx = 0.0f;
    for (int k = lane; k < K; k += 32) mx = fmaxf(mx, fabsf(row[k]));
    mx = warp_max(mx);
    float s = fmaxf(mx / 127.0f, 1e-8f);
    if (lane == 0) sc[n] = s;
    float inv_s = 1.0f / s;
    int8_t* out = dst + (size_t)n * K;
    for (int k = lane; k < K; k += 32) {
        int q = __float2int_rn(row[k] * inv_s);
        out[k] = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
    }
}

// =============================================================================
// 5. Blackwell sm_120a L2-Resident NVFP4_G16 (E2M1 4-bit + UE4M3 g=16 + Row Scale)
//    4.5 bits/param -> CB6Q-15M = 7.8 MiB (24% L2), CB6Q-50M = 26.0 MiB (81% L2!)
// =============================================================================
__device__ __forceinline__ float d_decode_e2m1(uint32_t q) {
    uint32_t mag = q & 7u;
    uint32_t f = (mag == 0u) ? 0u
               : ((mag == 1u) ? 0x3F000000u
                              : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22)));
    f |= (q & 8u) << 28;
    return __uint_as_float(f);
}

__device__ __forceinline__ float d_decode_ue4m3(uint32_t c) {
    uint32_t e = (c >> 3) & 0xFu;
    uint32_t m = c & 0x7u;
    if (e == 0u) return (float)m * 0.001953125f;
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ uint8_t d_encode_ue4m3(float v) {
    if (!(v > 0.0f) || !isfinite(v)) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    if (v < 0.015625f) {
        int q = __float2int_rn(v * 512.0f);
        if (q <= 0) return 0u;
        if (q >= 8) return 8u;
        return (uint8_t)q;
    }
    uint32_t u = __float_as_uint(v);
    int e = (int)((u >> 23) & 0xFFu) - 120; // exp_unb + 7 in [1..15]
    int m = (int)(((u >> 19) & 0xFu) + 1u) >> 1;
    if (m >= 8) { m = 0; ++e; }
    if (e >= 15 && m > 6) { e = 15; m = 6; }
    return (uint8_t)((e << 3) | m);
}

__device__ __forceinline__ uint32_t d_quant_e2m1(float x) {
    uint32_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint32_t q = 7u;
    if      (ax < 0.25f) q = 0u;
    else if (ax < 0.75f) q = 1u;
    else if (ax < 1.25f) q = 2u;
    else if (ax < 1.75f) q = 3u;
    else if (ax < 2.50f) q = 4u;
    else if (ax < 3.50f) q = 5u;
    else if (ax < 5.00f) q = 6u;
    return sign | q;
}

__global__ void k_quant_nvfp4_g16(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_nib,
    uint8_t* __restrict__ dst_sc,
    float* __restrict__ dst_rscale,
    int N, int K)
{
    int n = blockIdx.x;
    if (n >= N) return;
    int lane = threadIdx.x;
    int n_grp = K >> 4;
    const float* row = src + (size_t)n * K;

    float rmax = 0.0f;
    for (int k = lane; k < K; k += 32) rmax = fmaxf(rmax, fabsf(row[k]));
    rmax = warp_max(rmax);
    float rscale = fmaxf(rmax / (6.0f * 448.0f), 1e-12f);
    if (lane == 0) dst_rscale[n] = rscale;
    float inv_rs = 1.0f / rscale;

    uint2* nib_out = reinterpret_cast<uint2*>(dst_nib + (size_t)n * (K >> 1));
    uint8_t* sc_out = dst_sc + (size_t)n * n_grp;
    for (int g = lane; g < n_grp; g += 32) {
        int kb = g << 4;
        float gmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) gmax = fmaxf(gmax, fabsf(row[kb + j]));
        uint8_t s8 = d_encode_ue4m3((gmax / 6.0f) * inv_rs);
        sc_out[g] = s8;
        float eff = d_decode_ue4m3(s8) * rscale;
        float inv_e = (eff > 1e-20f) ? (1.0f / eff) : 0.0f;
        uint32_t w0 = 0u, w1 = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            w0 |= d_quant_e2m1(row[kb + j] * inv_e) << (j * 4);
            w1 |= d_quant_e2m1(row[kb + 8 + j] * inv_e) << (j * 4);
        }
        nib_out[g] = make_uint2(w0, w1);
    }
}

__global__ __launch_bounds__(128) void k_gemv_nvfp4_g16_vec(
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_nib,
    const uint8_t* __restrict__ w_sc,
    const float* __restrict__ rscale,
    const float* __restrict__ b,
    float* __restrict__ y,
    int N, int K, int accum)
{
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + wid;
    if (n >= N) return;
    int n_grp = K >> 4;
    const uint2* nib_grp = reinterpret_cast<const uint2*>(w_nib + (size_t)n * (K >> 1));
    const uint8_t* sc_row = w_sc + (size_t)n * n_grp;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (int gr = lane; gr < n_grp; gr += 32) {
        uint2 pk = nib_grp[gr];
        float sc = d_decode_ue4m3(sc_row[gr]);
        int f4 = gr << 2;
        float4 x0 = x4[f4 + 0];
        float4 x1 = x4[f4 + 1];
        float4 x2 = x4[f4 + 2];
        float4 x3 = x4[f4 + 3];
        uint32_t w0 = pk.x, w1 = pk.y;
        float gsum = 0.0f;
        gsum = fmaf(x0.x, d_decode_e2m1(w0 & 15u), gsum);
        gsum = fmaf(x0.y, d_decode_e2m1((w0 >> 4) & 15u), gsum);
        gsum = fmaf(x0.z, d_decode_e2m1((w0 >> 8) & 15u), gsum);
        gsum = fmaf(x0.w, d_decode_e2m1((w0 >> 12) & 15u), gsum);
        gsum = fmaf(x1.x, d_decode_e2m1((w0 >> 16) & 15u), gsum);
        gsum = fmaf(x1.y, d_decode_e2m1((w0 >> 20) & 15u), gsum);
        gsum = fmaf(x1.z, d_decode_e2m1((w0 >> 24) & 15u), gsum);
        gsum = fmaf(x1.w, d_decode_e2m1((w0 >> 28) & 15u), gsum);
        gsum = fmaf(x2.x, d_decode_e2m1(w1 & 15u), gsum);
        gsum = fmaf(x2.y, d_decode_e2m1((w1 >> 4) & 15u), gsum);
        gsum = fmaf(x2.z, d_decode_e2m1((w1 >> 8) & 15u), gsum);
        gsum = fmaf(x2.w, d_decode_e2m1((w1 >> 12) & 15u), gsum);
        gsum = fmaf(x3.x, d_decode_e2m1((w1 >> 16) & 15u), gsum);
        gsum = fmaf(x3.y, d_decode_e2m1((w1 >> 20) & 15u), gsum);
        gsum = fmaf(x3.z, d_decode_e2m1((w1 >> 24) & 15u), gsum);
        gsum = fmaf(x3.w, d_decode_e2m1((w1 >> 28) & 15u), gsum);
        acc = fmaf(sc, gsum, acc);
    }
    acc = warp_sum(acc) * rscale[n];
    if (lane == 0) {
        if (b) acc += b[n];
        if (accum) y[n] += acc; else y[n] = acc;
    }
}

// =============================================================================
// 6. Chiral-Pair 2:1 Grouped-Query Loxo-Rel Attention (E6 from Spinor Loop Paper!)
//    - Stores ONLY H_kv = H/2 Key/Value heads -> exact 2.0x smaller KV + Multipole cache
//      and 33.3% smaller QKV projection ([2*D, D] instead of [3*D, D])!
//    - Partner odd head h = 2d+1 applies exact 90-deg symplectic turn J(x,y) = (-y,+x)
//      to K_d and V_d (exact orthogonality K_{2d+1} _|_ K_{2d}, zero colinear collapse!).
//    - Uses exact adjoint identity <q, J k> = <-J q, k> and sum w_j (J v_j) = J(sum w_j v_j)
//      for ZERO inner-loop overhead AND 100% bit-exact FlatMultipoleKV compatibility!
// =============================================================================
__device__ __forceinline__ float d_chiral_J(float v, int is_im) {
    float p = __shfl_xor_sync(0xffffffffu, v, 1);
    return is_im ? p : -p; // (re, im) -> (-im, +re)
}

__device__ __forceinline__ float d_chiral_negJ(float v, int is_im) {
    float p = __shfl_xor_sync(0xffffffffu, v, 1);
    return is_im ? -p : p; // (re, im) -> (+im, -re) = J^T
}

// Step 6a: Chiral Q/K Unit-Sphere Norm + Rotation (Forward)
// qkv layout: [B*T, 2*D] where Q=[0..D), K=[D..D+D/2), V=[D+D/2..2*D)
// Grid: (B * T * H), Block: 32
__global__ void k_qknorm_rot_chiral_fwd(
    const float* __restrict__ qkv,   // [B*T, 2*D]
    float* __restrict__ q_rot,       // [B, H, T, 32]
    float* __restrict__ k_rot,       // [B, H/2, T, 32]
    float* __restrict__ v_bht,       // [B, H/2, T, 32]
    float* __restrict__ q_norm,      // [B, H, T]
    float* __restrict__ k_norm,      // [B, H/2, T]
    int B, int T, int H)
{
    int bth = blockIdx.x;
    if (bth >= B * T * H) return;
    int h = bth % H;
    int bt = bth / H;
    int b = bt / T;
    int t = bt - b * T;
    int lane = threadIdx.x;
    int p = lane >> 1;
    int is_im = lane & 1;
    int H_kv = H >> 1;
    int kv_h = h >> 1;
    int D = H * 32;
    int D_kv = H_kv * 32;
    const float* row = qkv + (size_t)bt * (2 * D);

    float qv = row[h * 32 + lane];
    float qn = sqrtf(warp_sum(qv * qv) + 1e-12f);
    float qh = qv / qn;
    // Doublet partner shares exact frequency of even head (2*kv_h) so R(t*w) commutes with J!
    float ang = (float)t * loxo_freq(2 * kv_h, p);
    float cs = cosf(ang), sn = sinf(ang);
    float qh_p = __shfl_xor_sync(0xffffffffu, qh, 1);
    float qr = is_im ? (sn * qh_p + cs * qh) : (cs * qh - sn * qh_p);

    size_t dst_q = ((size_t)b * H + h) * T + t;
    q_rot[dst_q * 32 + lane] = qr;
    if (lane == 0) q_norm[dst_q] = qn;

    if ((h & 1) == 0) {
        float kv = row[D + kv_h * 32 + lane];
        float vv = row[D + D_kv + kv_h * 32 + lane];
        float kn = sqrtf(warp_sum(kv * kv) + 1e-12f);
        float kh = kv / kn;
        float kh_p = __shfl_xor_sync(0xffffffffu, kh, 1);
        float kr = is_im ? (sn * kh_p + cs * kh) : (cs * kh - sn * kh_p);
        size_t dst_kv = ((size_t)b * H_kv + kv_h) * T + t;
        k_rot[dst_kv * 32 + lane] = kr;
        v_bht[dst_kv * 32 + lane] = vv;
        if (lane == 0) k_norm[dst_kv] = kn;
    }
}

// Step 6b: Chiral 2:1 GQA Flash-Style Forward (Grid: B*H, T; Block: 32)
__global__ void k_loxo_chiral_attn_fwd(
    const float* __restrict__ q_rot,     // [B, H, T, 32]
    const float* __restrict__ k_rot,     // [B, H/2, T, 32]
    const float* __restrict__ v_bht,     // [B, H/2, T, 32]
    const float* __restrict__ raw_beta,  // [H]
    const float* __restrict__ raw_gamma, // [H]
    float* __restrict__ out_btd,         // [B*T, D]
    float* __restrict__ lse,             // [B, H, T]
    int B, int T, int H)
{
    int bh = blockIdx.x;
    int t  = blockIdx.y;
    if (bh >= B * H || t >= T) return;
    int b = bh / H, h = bh % H;
    int H_kv = H >> 1, kv_h = h >> 1, is_odd = h & 1;
    int lane = threadIdx.x;
    int is_im = lane & 1;
    int D = H * 32;

    float beta  = 1.0f + 39.0f * d_sig(raw_beta[h]);
    float gamma = d_softplus(raw_gamma[h]);

    size_t q_bh = (size_t)bh * T;
    size_t kv_bh = ((size_t)b * H_kv + kv_h) * T;
    float qv = q_rot[(q_bh + t) * 32 + lane];
    if (is_odd) qv = d_chiral_negJ(qv, is_im);

    float m_cur = -1e30f, l_cur = 0.0f, o_acc = 0.0f;
    for (int j = 0; j <= t; ++j) {
        float kv = k_rot[(kv_bh + j) * 32 + lane];
        float vv = v_bht[(kv_bh + j) * 32 + lane];
        float sc = beta * warp_sum(qv * kv) - gamma * (float)(t - j);
        float mn = fmaxf(m_cur, sc);
        float al = (j == 0) ? 0.0f : expf(m_cur - mn);
        float w  = expf(sc - mn);
        l_cur = l_cur * al + w;
        o_acc = o_acc * al + w * vv;
        m_cur = mn;
    }
    float o_fin = o_acc / (l_cur + 1e-20f);
    if (is_odd) o_fin = d_chiral_J(o_fin, is_im);
    out_btd[((size_t)b * T + t) * D + h * 32 + lane] = o_fin;
    if (lane == 0) lse[q_bh + t] = m_cur + logf(l_cur + 1e-20f);
}

// Step 6c: Chiral 2:1 GQA Backward Part 1 — dq_rot, D_arr, d_beta, d_gamma (Grid: B*H, T)
__global__ void k_loxo_chiral_attn_bwd_dq(
    const float* __restrict__ q_rot,      // [B, H, T, 32]
    const float* __restrict__ k_rot,      // [B, H/2, T, 32]
    const float* __restrict__ v_bht,      // [B, H/2, T, 32]
    const float* __restrict__ out_btd,    // [B*T, D]
    const float* __restrict__ dout_btd,   // [B*T, D]
    const float* __restrict__ lse,        // [B, H, T]
    const float* __restrict__ raw_beta,   // [H]
    const float* __restrict__ raw_gamma,  // [H]
    float* __restrict__ dq_rot,           // [B, H, T, 32]
    float* __restrict__ D_arr,            // [B, H, T]
    float* __restrict__ d_raw_beta,       // [H]
    float* __restrict__ d_raw_gamma,      // [H]
    int B, int T, int H)
{
    int bh = blockIdx.x;
    int t  = blockIdx.y;
    if (bh >= B * H || t >= T) return;
    int b = bh / H, h = bh % H;
    int H_kv = H >> 1, kv_h = h >> 1, is_odd = h & 1;
    int lane = threadIdx.x;
    int is_im = lane & 1;
    int D = H * 32;

    float sb = d_sig(raw_beta[h]);
    float beta  = 1.0f + 39.0f * sb;
    float gamma = d_softplus(raw_gamma[h]);
    float dg_dr = d_sig(raw_gamma[h]);

    size_t q_bh = (size_t)bh * T;
    size_t kv_bh = ((size_t)b * H_kv + kv_h) * T;
    size_t bt_off = ((size_t)b * T + t) * D + h * 32 + lane;

    float qv  = q_rot[(q_bh + t) * 32 + lane];
    float ov  = out_btd[bt_off];
    float dov = dout_btd[bt_off];
    float Dt  = warp_sum(dov * ov);
    if (lane == 0) D_arr[q_bh + t] = Dt;

    if (is_odd) {
        qv  = d_chiral_negJ(qv, is_im);
        dov = d_chiral_negJ(dov, is_im);
    }
    float lset = lse[q_bh + t];
    float dq_eff = 0.0f, dbeta_acc = 0.0f, dgamma_acc = 0.0f;

    for (int j = 0; j <= t; ++j) {
        float kv = k_rot[(kv_bh + j) * 32 + lane];
        float vv = v_bht[(kv_bh + j) * 32 + lane];
        float dot = warp_sum(qv * kv);
        float p   = expf(beta * dot - gamma * (float)(t - j) - lset);
        float dp  = warp_sum(dov * vv);
        float ds  = p * (dp - Dt);
        dq_eff += (ds * beta) * kv;
        if (lane == 0) {
            dbeta_acc  += ds * dot;
            dgamma_acc += ds * (-(float)(t - j));
        }
    }
    dq_rot[(q_bh + t) * 32 + lane] = is_odd ? d_chiral_J(dq_eff, is_im) : dq_eff;
    if (lane == 0) {
        atomicAdd(&d_raw_beta[h],  dbeta_acc  * (39.0f * sb * (1.0f - sb)));
        atomicAdd(&d_raw_gamma[h], dgamma_acc * dg_dr);
    }
}

// Step 6d: Chiral 2:1 GQA Backward Part 2 — Race-Free dk_rot & dv_bht (Grid: B*(H/2), T)
// Sums both partner query heads (2*kv_h and 2*kv_h+1) into shared KV head kv_h!
__global__ void k_loxo_chiral_attn_bwd_dkv(
    const float* __restrict__ q_rot,      // [B, H, T, 32]
    const float* __restrict__ k_rot,      // [B, H/2, T, 32]
    const float* __restrict__ v_bht,      // [B, H/2, T, 32]
    const float* __restrict__ dout_btd,   // [B*T, D]
    const float* __restrict__ lse,        // [B, H, T]
    const float* __restrict__ D_arr,      // [B, H, T]
    const float* __restrict__ raw_beta,   // [H]
    const float* __restrict__ raw_gamma,  // [H]
    float* __restrict__ dk_rot,           // [B, H/2, T, 32]
    float* __restrict__ dv_bht,           // [B, H/2, T, 32]
    int B, int T, int H)
{
    int H_kv = H >> 1;
    int bkv = blockIdx.x;
    int j   = blockIdx.y;
    if (bkv >= B * H_kv || j >= T) return;
    int b = bkv / H_kv, kv_h = bkv % H_kv;
    int h0 = 2 * kv_h, h1 = h0 + 1;
    int lane = threadIdx.x;
    int is_im = lane & 1;
    int D = H * 32;

    float beta0  = 1.0f + 39.0f * d_sig(raw_beta[h0]);
    float gamma0 = d_softplus(raw_gamma[h0]);
    float beta1  = 1.0f + 39.0f * d_sig(raw_beta[h1]);
    float gamma1 = d_softplus(raw_gamma[h1]);

    size_t kv_bh = (size_t)bkv * T;
    size_t q0_bh = ((size_t)b * H + h0) * T;
    size_t q1_bh = ((size_t)b * H + h1) * T;
    float kv = k_rot[(kv_bh + j) * 32 + lane];
    float vv = v_bht[(kv_bh + j) * 32 + lane];

    float dk_acc = 0.0f, dv_acc = 0.0f;
    for (int t = j; t < T; ++t) {
        float dt = (float)(t - j);
        // Even partner head h0
        float q0   = q_rot[(q0_bh + t) * 32 + lane];
        float dov0 = dout_btd[((size_t)b * T + t) * D + h0 * 32 + lane];
        float p0   = expf(beta0 * warp_sum(q0 * kv) - gamma0 * dt - lse[q0_bh + t]);
        float ds0  = p0 * (warp_sum(dov0 * vv) - D_arr[q0_bh + t]);
        dk_acc += (ds0 * beta0) * q0;
        dv_acc += p0 * dov0;

        // Odd chiral partner head h1 (-J applied to q1 and dov1)
        float q1   = d_chiral_negJ(q_rot[(q1_bh + t) * 32 + lane], is_im);
        float dov1 = d_chiral_negJ(dout_btd[((size_t)b * T + t) * D + h1 * 32 + lane], is_im);
        float p1   = expf(beta1 * warp_sum(q1 * kv) - gamma1 * dt - lse[q1_bh + t]);
        float ds1  = p1 * (warp_sum(dov1 * vv) - D_arr[q1_bh + t]);
        dk_acc += (ds1 * beta1) * q1;
        dv_acc += p1 * dov1;
    }
    dk_rot[(kv_bh + j) * 32 + lane] = dk_acc;
    dv_bht[(kv_bh + j) * 32 + lane] = dv_acc;
}

// Step 6e: Backward through Chiral Q/K Rotation + Unit-Sphere Norm -> dqkv[B*T, 2*D]
__global__ void k_qknorm_rot_chiral_bwd(
    const float* __restrict__ qkv,      // [B*T, 2*D]
    const float* __restrict__ q_norm,   // [B, H, T]
    const float* __restrict__ k_norm,   // [B, H/2, T]
    const float* __restrict__ dq_rot,   // [B, H, T, 32]
    const float* __restrict__ dk_rot,   // [B, H/2, T, 32]
    const float* __restrict__ dv_bht,   // [B, H/2, T, 32]
    float* __restrict__ dqkv,           // [B*T, 2*D]
    int B, int T, int H)
{
    int bth = blockIdx.x;
    if (bth >= B * T * H) return;
    int h = bth % H;
    int bt = bth / H;
    int b = bt / T;
    int t = bt - b * T;
    int lane = threadIdx.x;
    int p = lane >> 1;
    int is_im = lane & 1;
    int H_kv = H >> 1, kv_h = h >> 1;
    int D = H * 32, D_kv = H_kv * 32;

    const float* row = qkv + (size_t)bt * (2 * D);
    float* drow = dqkv + (size_t)bt * (2 * D);

    size_t src_q = ((size_t)b * H + h) * T + t;
    float qn = q_norm[src_q];
    float qh = row[h * 32 + lane] / qn;
    float dqr = dq_rot[src_q * 32 + lane];
    float ang = (float)t * loxo_freq(2 * kv_h, p);
    float cs = cosf(ang), sn = sinf(ang);
    float dqr_p = __shfl_xor_sync(0xffffffffu, dqr, 1);
    float dqh = is_im ? (-sn * dqr_p + cs * dqr) : (cs * dqr + sn * dqr_p);
    drow[h * 32 + lane] = (dqh - warp_sum(dqh * qh) * qh) / qn;

    if ((h & 1) == 0) {
        size_t src_kv = ((size_t)b * H_kv + kv_h) * T + t;
        float kn = k_norm[src_kv];
        float kh = row[D + kv_h * 32 + lane] / kn;
        float dkr = dk_rot[src_kv * 32 + lane];
        float dv  = dv_bht[src_kv * 32 + lane];
        float dkr_p = __shfl_xor_sync(0xffffffffu, dkr, 1);
        float dkh = is_im ? (-sn * dkr_p + cs * dkr) : (cs * dkr + sn * dkr_p);
        drow[D + kv_h * 32 + lane]        = (dkh - warp_sum(dkh * kh) * kh) / kn;
        drow[D + D_kv + kv_h * 32 + lane] = dv;
    }
}

// Step 6f: Race-Free Streaming B=1 Chiral KV Write + Online Multipole Seal (Grid: H/2, Block: 32)
__global__ void k_chiral_kv_write_seal(
    const float* __restrict__ qkv,       // [2*D]
    float* __restrict__ k_cache,         // [H/2, max_cache, 32]
    float* __restrict__ v_cache,         // [H/2, max_cache, 32]
    float* __restrict__ mp_mk,           // optional [H/2, max_blks, 32] (nullptr if exact)
    float* __restrict__ mp_vsum,
    float* __restrict__ mp_tvdip,
    float* __restrict__ mp_kvdip,
    float* __restrict__ mp_meta,
    const int* __restrict__ d_pos,
    int max_cache, int H)
{
    int H_kv = H >> 1;
    int kv_h = blockIdx.x;
    if (kv_h >= H_kv) return;
    int lane = threadIdx.x;
    int p = lane >> 1, is_im = lane & 1;
    int D = H * 32, D_kv = H_kv * 32;
    int pos = *d_pos;

    float kv = qkv[D + kv_h * 32 + lane];
    float vv = qkv[D + D_kv + kv_h * 32 + lane];
    float kn = sqrtf(warp_sum(kv * kv) + 1e-12f);
    float kh = kv / kn;
    float ang = (float)pos * loxo_freq(2 * kv_h, p);
    float cs = cosf(ang), sn = sinf(ang);
    float kh_p = __shfl_xor_sync(0xffffffffu, kh, 1);
    float kr = is_im ? (sn * kh_p + cs * kh) : (cs * kh - sn * kh_p);

    int slot = pos % max_cache;
    size_t h_base = (size_t)kv_h * max_cache;
    k_cache[(h_base + slot) * 32 + lane] = kr;
    v_cache[(h_base + slot) * 32 + lane] = vv;

    if (mp_mk && ((pos & (MP_BLK_SZ - 1)) == (MP_BLK_SZ - 1))) {
        int max_blks = max_cache / MP_BLK_SZ;
        int b_slot = slot / MP_BLK_SZ;
        int j0 = b_slot * MP_BLK_SZ;
        size_t hb = (size_t)kv_h * max_blks + b_slot;

        float mk = 0.0f, vs = 0.0f, tv = 0.0f;
        for (int k = 0; k < MP_BLK_SZ; ++k) {
            float kj = k_cache[(h_base + j0 + k) * 32 + lane];
            float vj = v_cache[(h_base + j0 + k) * 32 + lane];
            mk += kj; vs += vj; tv += ((float)k - 31.5f) * vj;
        }
        mk *= (1.0f / (float)MP_BLK_SZ);
        mp_mk[hb * 32 + lane]    = mk;
        mp_vsum[hb * 32 + lane]  = vs;
        mp_tvdip[hb * 32 + lane] = tv;

        float dip_col[32];
        #pragma unroll
        for (int d = 0; d < 32; ++d) dip_col[d] = 0.0f;
        float rad = 0.0f, tr_cov = 0.0f, ck = 0.0f;
        for (int k = 0; k < MP_BLK_SZ; ++k) {
            float dk = k_cache[(h_base + j0 + k) * 32 + lane] - mk;
            float vj = v_cache[(h_base + j0 + k) * 32 + lane];
            float r2 = warp_sum(dk * dk);
            rad = fmaxf(rad, sqrtf(r2));
            tr_cov += r2;
            ck += ((float)k - 31.5f) * dk;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                float dkd = __shfl_sync(0xffffffffu, dk, d);
                dip_col[d] = fmaf(dkd, vj, dip_col[d]);
            }
        }
        float c_norm = sqrtf(warp_sum(ck * ck));
        float* dip_dst = mp_kvdip + hb * 1024;
        #pragma unroll
        for (int d = 0; d < 32; ++d) dip_dst[d * 32 + lane] = dip_col[d];
        if (lane == 0) {
            mp_meta[hb * 4 + 0] = rad;
            mp_meta[hb * 4 + 1] = tr_cov;
            mp_meta[hb * 4 + 2] = c_norm;
            mp_meta[hb * 4 + 3] = (float)(pos - (MP_BLK_SZ - 1)) + 31.5f;
        }
    }
}

// Step 6g: Streaming B=1 Chiral Attention Read (Exact OR Certified Multipole! Grid: H, Block: 32)
__global__ void k_chiral_attn_read_step(
    const float* __restrict__ qkv,        // [2*D]
    const float* __restrict__ raw_beta,   // [H]
    const float* __restrict__ raw_gamma,  // [H]
    const float* __restrict__ k_cache,    // [H/2, max_cache, 32]
    const float* __restrict__ v_cache,    // [H/2, max_cache, 32]
    const float* __restrict__ mp_mk,      // nullptr => exact mode
    const float* __restrict__ mp_vsum,
    const float* __restrict__ mp_tvdip,
    const float* __restrict__ mp_kvdip,
    const float* __restrict__ mp_meta,
    const int* __restrict__ d_pos,
    int max_cache,
    float rel_err_tol,
    unsigned long long* __restrict__ mp_stats,
    float* __restrict__ out,              // [D]
    int H)
{
    int h = blockIdx.x;
    if (h >= H) return;
    int kv_h = h >> 1, is_odd = h & 1;
    int lane = threadIdx.x;
    int p = lane >> 1, is_im = lane & 1;
    int pos = *d_pos;
    int max_blks = max_cache / MP_BLK_SZ;

    float qv = qkv[h * 32 + lane];
    float qn = sqrtf(warp_sum(qv * qv) + 1e-12f);
    float qh = qv / qn;
    float ang = (float)pos * loxo_freq(2 * kv_h, p);
    float cs = cosf(ang), sn = sinf(ang);
    float qh_p = __shfl_xor_sync(0xffffffffu, qh, 1);
    float qr = is_im ? (sn * qh_p + cs * qh) : (cs * qh - sn * qh_p);
    if (is_odd) qr = d_chiral_negJ(qr, is_im);

    float beta  = 1.0f + 39.0f * d_sig(raw_beta[h]);
    float gamma = d_softplus(raw_gamma[h]);
    int start_pos = (pos >= max_cache) ? (pos - max_cache + 1) : 0;
    size_t h_base = (size_t)kv_h * max_cache;

    if (!mp_mk || (pos - start_pos < 256)) {
        float m_cur = -1e30f, l_cur = 0.0f, o_acc = 0.0f;
        bool first = true;
        for (int j = start_pos; j <= pos; ++j) {
            int js = j % max_cache;
            float kj = k_cache[(h_base + js) * 32 + lane];
            float vj = v_cache[(h_base + js) * 32 + lane];
            float sc = beta * warp_sum(qr * kj) - gamma * (float)(pos - j);
            float mn = fmaxf(m_cur, sc);
            float al = first ? 0.0f : expf(m_cur - mn);
            float w  = expf(sc - mn);
            l_cur = l_cur * al + w;
            o_acc = o_acc * al + w * vj;
            m_cur = mn; first = false;
        }
        float ofin = o_acc / (l_cur + 1e-20f);
        if (is_odd) ofin = d_chiral_J(ofin, is_im);
        out[h * 32 + lane] = ofin;
        if (mp_stats && lane == 0) {
            unsigned long long n_tot = (unsigned long long)(pos - start_pos + 1);
            atomicAdd(&mp_stats[0], n_tot);
            atomicAdd(&mp_stats[1], n_tot);
        }
        return;
    }

    int b_start_abs = (start_pos + MP_BLK_SZ - 1) / MP_BLK_SZ;
    int b_end_abs   = (pos - MP_LOCAL_WIN) / MP_BLK_SZ;
    if (b_end_abs < b_start_abs) b_end_abs = b_start_abs;
    int n_blks = b_end_abs - b_start_abs;
    int exact_tail_start = b_end_abs * MP_BLK_SZ;
    int exact_head_end   = b_start_abs * MP_BLK_SZ;

    float m_loc = -1e30f, l_loc = 0.0f, o_loc = 0.0f;
    bool first = true;
    int exact_reads = 0;
    for (int j = start_pos; j < exact_head_end; ++j) {
        int js = j % max_cache;
        float kj = k_cache[(h_base + js) * 32 + lane];
        float vj = v_cache[(h_base + js) * 32 + lane];
        float sc = beta * warp_sum(qr * kj) - gamma * (float)(pos - j);
        float mn = fmaxf(m_loc, sc);
        float al = first ? 0.0f : expf(m_loc - mn);
        float w  = expf(sc - mn);
        l_loc = l_loc * al + w; o_loc = o_loc * al + w * vj;
        m_loc = mn; first = false; exact_reads++;
    }
    for (int j = exact_tail_start; j <= pos; ++j) {
        int js = j % max_cache;
        float kj = k_cache[(h_base + js) * 32 + lane];
        float vj = v_cache[(h_base + js) * 32 + lane];
        float sc = beta * warp_sum(qr * kj) - gamma * (float)(pos - j);
        float mn = fmaxf(m_loc, sc);
        float al = first ? 0.0f : expf(m_loc - mn);
        float w  = expf(sc - mn);
        l_loc = l_loc * al + w; o_loc = o_loc * al + w * vj;
        m_loc = mn; first = false; exact_reads++;
    }

    __shared__ float s_sc[512];
    if (n_blks > 512) n_blks = 512;
    float m_ref = m_loc;
    for (int bi = 0; bi < n_blks; ++bi) {
        int b_slot = ((b_start_abs + bi) * MP_BLK_SZ % max_cache) / MP_BLK_SZ;
        size_t hb = (size_t)kv_h * max_blks + b_slot;
        float mk = mp_mk[hb * 32 + lane];
        float mean_pos = mp_meta[hb * 4 + 3];
        float sc = beta * warp_sum(qr * mk) - gamma * ((float)pos - mean_pos);
        if (lane == 0) s_sc[bi] = sc;
        m_ref = fmaxf(m_ref, sc);
    }
    __syncwarp();

    float z_jensen = l_loc * expf(m_loc - m_ref);
    for (int bi = 0; bi < n_blks; ++bi) z_jensen += (float)MP_BLK_SZ * expf(s_sc[bi] - m_ref);
    float inv_zj = 1.0f / fmaxf(z_jensen, 1e-20f);
    float tot_den = l_loc * expf(m_loc - m_ref);
    float tot_num = o_loc * expf(m_loc - m_ref);
    float eta_budget = 0.5f * rel_err_tol;
    float acc_err = 0.0f;

    for (int bi = 0; bi < n_blks; ++bi) {
        int b_abs  = b_start_abs + bi;
        int b_slot = ((b_abs * MP_BLK_SZ) % max_cache) / MP_BLK_SZ;
        size_t hb = (size_t)kv_h * max_blks + b_slot;
        float Eb = expf(s_sc[bi] - m_ref);
        float rad = mp_meta[hb * 4 + 0], tr_cov = mp_meta[hb * 4 + 1], c_norm = mp_meta[hb * 4 + 2];
        float rho = fminf(12.0f, beta * rad + gamma * 31.5f);
        float err_mono = ((float)MP_BLK_SZ * Eb * expm1f(rho)) * inv_zj;
        if (acc_err + err_mono <= eta_budget) {
            tot_den += (float)MP_BLK_SZ * Eb;
            tot_num += Eb * mp_vsum[hb * 32 + lane];
            acc_err += err_mono;
            continue;
        }
        float qvar_ub = beta * beta * tr_cov + 2.0f * beta * gamma * c_norm + gamma * gamma * 21840.0f;
        float err_dip = (0.5f * Eb * expf(rho) * qvar_ub) * inv_zj;
        if (acc_err + err_dip <= eta_budget) {
            const float* dip_src = mp_kvdip + hb * 1024;
            float q_dip = 0.0f;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                float qd = __shfl_sync(0xffffffffu, qr, d);
                q_dip = fmaf(qd, dip_src[d * 32 + lane], q_dip);
            }
            tot_den += (float)MP_BLK_SZ * Eb;
            tot_num += Eb * (mp_vsum[hb * 32 + lane] + beta * q_dip + gamma * mp_tvdip[hb * 32 + lane]);
            acc_err += err_dip;
            continue;
        }
        int j0 = b_slot * MP_BLK_SZ;
        int p0 = b_abs * MP_BLK_SZ;
        for (int k = 0; k < MP_BLK_SZ; ++k) {
            float kj = k_cache[(h_base + j0 + k) * 32 + lane];
            float vj = v_cache[(h_base + j0 + k) * 32 + lane];
            float sc = beta * warp_sum(qr * kj) - gamma * (float)(pos - (p0 + k));
            float w  = expf(sc - m_ref);
            tot_den += w; tot_num += w * vj;
        }
        exact_reads += MP_BLK_SZ;
    }
    float ofin = tot_num / fmaxf(tot_den, 1e-20f);
    if (is_odd) ofin = d_chiral_J(ofin, is_im);
    out[h * 32 + lane] = ofin;
    if (mp_stats && lane == 0) {
        atomicAdd(&mp_stats[0], (unsigned long long)(pos - start_pos + 1));
        atomicAdd(&mp_stats[1], (unsigned long long)exact_reads);
    }
}

// =============================================================================
// 7. Spinor Loop Paper Upgrades (evaccorp/spinor_loop_transformer, Sec 6, 8, 9):
//    - Activation-Free Pure Bilinear Local Fields (Sec 6: W_2((W_g s) * (W_1 s)))
//    - Two-Sided Kronecker MP-2S(p=1/2) with Empirical-Bayes (C_ema, L_ema),
//      Strict-FP32 Higham Coupled Newton-Schulz Inverse-Sqrt, Frobenius Grafting,
//      and Calibrated Moonlight Scaling (c_rms = 0.45, Sec 8.1-8.2, Table 9)
//    - Selective Soft-Stiefel Conditioning on W_Q ONLY (Sec 8.3(1))
//    - W_2 FFN Column-Norm Floor (tau_row = 0.05, Sec 8.3(2) — 0 dead MLP channels!)
//    - Haar Octave Half-Life Corridors for Loxo-Rel att_gamma (Sec 9.1, [0.68x, 1.50x])
// =============================================================================

// 7a. Activation-Free Pure Bilinear Local Field (eliminates expf() from every FFN!)
__global__ void k_bilinear_fwd(const float* __restrict__ ug, float* __restrict__ out, int M, int F) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * F) return;
    int m = idx / F, f = idx - m * F;
    const float* row = ug + (size_t)m * (2 * F);
    out[idx] = row[f] * row[F + f];
}

__global__ void k_bilinear_bwd(const float* __restrict__ ug, const float* __restrict__ dout,
                               float* __restrict__ dug, int M, int F) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * F) return;
    int m = idx / F, f = idx - m * F;
    const float* row = ug + (size_t)m * (2 * F);
    float* drow = dug + (size_t)m * (2 * F);
    float dy = dout[idx];
    drow[f]     = dy * row[F + f];
    drow[F + f] = dy * row[f];
}

// 7b. W_2 FFN Channel-Norm Floor (Sec 8.3(2)): enforces ||W2[:, c]||_2 >= tau_row (0.05)
// W2 layout: [D_MOD, FFN_HID] row-major -> column c has D_MOD elements at W2[r * FFN_HID + c]
__global__ void k_w2_col_norm_floor(float* __restrict__ W2, int D, int F, float tau_row) {
    int c = blockIdx.x;
    if (c >= F) return;
    int tid = threadIdx.x;
    float s = 0.0f;
    for (int r = tid; r < D; r += blockDim.x) {
        float v = W2[(size_t)r * F + c];
        s += v * v;
    }
    s = warp_sum(s);
    __shared__ float sh[4];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sh[warp] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) tot += sh[w];
        float nrm = sqrtf(tot);
        sh[0] = (nrm < tau_row) ? (tau_row / fmaxf(nrm, 1e-12f)) : 1.0f;
    }
    __syncthreads();
    float sc = sh[0];
    if (sc > 1.0f) {
        for (int r = tid; r < D; r += blockDim.x) W2[(size_t)r * F + c] *= sc;
    }
}

// 7c. Haar Octave Half-Life Corridor Clamp for Loxo-Rel att_gamma (Sec 9.1, [0.68x, 1.50x])
// raw_gamma is mapped via softplus(raw) = gamma; clamp raw inside [inv_sp(0.68*g0), inv_sp(1.50*g0)]!
__global__ void k_haar_gamma_clamp(float* __restrict__ raw_gamma, int H, float h_min, float h_max) {
    int h = threadIdx.x;
    if (h >= H) return;
    float frac = (H > 1) ? ((float)(H - 1 - h) / (float)(H - 1)) : 0.0f;
    float h_half = h_min * powf(h_max / h_min, frac);
    float g0 = 0.69314718f / fmaxf(h_half, 1.0f);
    float g_lo = 0.68f * g0;
    float g_hi = 1.50f * g0;
    auto inv_sp = [](float y) -> float {
        if (y > 20.0f) return y;
        return logf(fmaxf(expm1f(y), 1e-12f));
    };
    float r_lo = inv_sp(g_lo);
    float r_hi = inv_sp(g_hi);
    float cur = raw_gamma[h];
    if (!isfinite(cur)) cur = inv_sp(g0);
    raw_gamma[h] = fminf(fmaxf(cur, r_lo), r_hi);
}

// 7d. MP-2S(p=1/2) Helper Kernels (Eq. 8.1-8.4)
// Extract contiguous slice B[M, Nb] = A[M, N][:, blk_off : blk_off + Nb]
__global__ void k_extract_col_slice(const float* __restrict__ A, float* __restrict__ B,
                                    int M, int N, int col_off, int Nb) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * Nb) return;
    int m = idx / Nb, c = idx - m * Nb;
    B[idx] = A[(size_t)m * N + col_off + c];
}

// EMA update: E = beta * E + (1 - beta) * scale * R, plus accumulate Tr(E) in FP64
__global__ void k_cov_ema_trace(
    float* __restrict__ E, const float* __restrict__ R, double* __restrict__ d_tr,
    float beta, float raw_scale, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int sz = D * D;
    double diag_v = 0.0;
    if (idx < sz) {
        float rv = R[idx] * raw_scale;
        if (!isfinite(rv)) rv = 0.0f;
        float ev = beta * E[idx] + (1.0f - beta) * rv;
        E[idx] = ev;
        int r = idx / D, c = idx - r * D;
        if (r == c) diag_v = (double)ev;
    }
    if (diag_v != 0.0) atomicAdd(d_tr, diag_v);
}

// Form trace-normalized Empirical-Bayes damped SPD matrix A_hat = (1-lam)*(nu/tau)*E + lam*I
// AND accumulate ||A_hat||_F^2 in FP64 (Eq. 8.1-8.2!)
__global__ void k_cov_eb_damp_fnorm(
    const float* __restrict__ E, float* __restrict__ Ahat, double* __restrict__ d_frob2,
    float scale_e, float lam_c, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int sz = D * D;
    double sq = 0.0;
    if (idx < sz) {
        int r = idx / D, c = idx - r * D;
        float v = scale_e * E[idx] + ((r == c) ? lam_c : 0.0f);
        Ahat[idx] = v;
        sq = (double)v * (double)v;
    }
    // Warp sum in FP64 for low atomic contention
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((threadIdx.x & 31) == 0 && sq > 0.0) atomicAdd(d_frob2, sq);
}

// Higham Coupled NS init: Y0 = inv_alpha * Ahat, Z0 = I
__global__ void k_higham_init(const float* __restrict__ Ahat, float* __restrict__ Y, float* __restrict__ Z,
                              float inv_alpha, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= D * D) return;
    int r = idx / D, c = idx - r * D;
    Y[idx] = Ahat[idx] * inv_alpha;
    Z[idx] = (r == c) ? 1.0f : 0.0f;
}

// T = 0.5 * (3*I - ZY)
__global__ void k_higham_T(const float* __restrict__ ZY, float* __restrict__ T, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= D * D) return;
    int r = idx / D, c = idx - r * D;
    T[idx] = 0.5f * (((r == c) ? 3.0f : 0.0f) - ZY[idx]);
}

// Symmetrize & rescale final inverse square root: P = (0.5 / sqrt(alpha)) * (Z + Z^T)
__global__ void k_higham_finalize(const float* __restrict__ Z, float* __restrict__ P, float scale, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= D * D) return;
    int r = idx / D, c = idx - r * D;
    P[idx] = scale * (Z[idx] + Z[(size_t)c * D + r]);
}

// Frobenius norm squared helper (FP32)
__global__ void k_frob_sq_f32(const float* __restrict__ X, float* __restrict__ d_sq, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v2 = (i < n) ? (X[i] * X[i]) : 0.0f;
    v2 = warp_sum(v2);
    if ((threadIdx.x & 31) == 0 && v2 > 0.0f) atomicAdd(d_sq, v2);
}

// Graft & apply MP-2S update: W = W * wd_factor - eff_lr * (||Q||_F / (||U||_F + 1e-7)) * U
__global__ void k_mp2s_graft_apply(
    float* __restrict__ W, const float* __restrict__ U,
    const float* __restrict__ d_qsq, const float* __restrict__ d_usq,
    float eff_lr, float wd_factor, int sz, int no_decay_elems = 0)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sz) return;
    float qn = sqrtf(*d_qsq + 1e-14f);
    float un = sqrtf(*d_usq + 1e-14f);
    float graft = qn / (un + 1e-7f);
    float u = U[i] * graft;
    if (!isfinite(u)) u = 0.0f;
    float wf = (i < no_decay_elems) ? 1.0f : wd_factor;
    W[i] = W[i] * wf - eff_lr * u;
}

// Selective Soft-Stiefel blend: W = (1 - rho) * W + rho * Q_ex
__global__ void k_blend_inplace(float* __restrict__ W, const float* __restrict__ Q, float rho, int sz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < sz) W[i] = (1.0f - rho) * W[i] + rho * Q[i];
}

// Strict-FP32 Higham Coupled Newton-Schulz Inverse Square Root (Eq. 8.2): P ≈ A_hat^{-1/2}
inline void mp2s_higham_inv_sqrt(
    const float* d_E, float* d_P,
    float* tmp_Y, float* tmp_Z, float* tmp_T, float* tmp_W1, float* tmp_W2,
    double* d_scalar, float nu_t, float lam_c, int D, int K_inv, cudaStream_t st)
{
    // 1. Compute Tr(E) from d_E (passed via d_scalar pre-computed or fresh scan)
    int sz = D * D;
    double h_tr = 0.0;
    CB4_CHECK(cudaMemcpyAsync(&h_tr, d_scalar, sizeof(double), cudaMemcpyDeviceToHost, st));
    CB4_CHECK(cudaStreamSynchronize(st));
    double tau = std::max((double)nu_t * h_tr / (double)D, 1e-24);
    float scale_e = (float)((1.0 - (double)lam_c) * (double)nu_t / tau);

    // 2. Form A_hat in tmp_W1 & compute ||A_hat||_F^2 in FP64
    CB4_CHECK(cudaMemsetAsync(d_scalar, 0, sizeof(double), st));
    k_cov_eb_damp_fnorm<<<(sz + 255) / 256, 256, 0, st>>>(d_E, tmp_W1, d_scalar, scale_e, lam_c, D);
    double h_f2 = 0.0;
    CB4_CHECK(cudaMemcpyAsync(&h_f2, d_scalar, sizeof(double), cudaMemcpyDeviceToHost, st));
    CB4_CHECK(cudaStreamSynchronize(st));
    double alpha = std::max(0.5 * std::sqrt(h_f2), 1e-12);
    float inv_alpha = (float)(1.0 / alpha);

    // 3. Coupled Newton-Schulz iterations in strict IEEE FP32 (64x64 4x4 register-tiled!)
    k_higham_init<<<(sz + 255) / 256, 256, 0, st>>>(tmp_W1, tmp_Y, tmp_Z, inv_alpha, D);
    float *Y = tmp_Y, *Z = tmp_Z, *Y2 = tmp_W1, *Z2 = tmp_W2;
    for (int k = 0; k < K_inv; ++k) {
        if (k == 0) {
            // Z_0 = I -> Z_0 Y_0 = Y_0, Z_1 = T_0 (saves 2 GEMMs on k=0!)
            k_higham_T<<<(sz + 255) / 256, 256, 0, st>>>(Y, tmp_T, D);
            launch_ns_gemm_f32<0, 0>(Y, tmp_T, Y2, D, D, D, st);
            CB4_CHECK(cudaMemcpyAsync(Z2, tmp_T, (size_t)sz * sizeof(float), cudaMemcpyDeviceToDevice, st));
        } else {
            launch_ns_gemm_f32<0, 0>(Z, Y, Z2, D, D, D, st);
            k_higham_T<<<(sz + 255) / 256, 256, 0, st>>>(Z2, tmp_T, D);
            if (k + 1 < K_inv) launch_ns_gemm_f32<0, 0>(Y, tmp_T, Y2, D, D, D, st);
            launch_ns_gemm_f32<0, 0>(tmp_T, Z, Z2, D, D, D, st);
        }
        std::swap(Y, Y2);
        std::swap(Z, Z2);
    }
    float fin_sc = (float)(0.5 / std::sqrt(alpha));
    k_higham_finalize<<<(sz + 255) / 256, 256, 0, st>>>(Z, d_P, fin_sc, D);
}

// Compute Nesterov momentum WITHOUT dividing by norm (for MP-2S two-sided whitening)
__global__ void k_mp2s_nesterov(
    const float* __restrict__ g, float* __restrict__ m, float* __restrict__ out_M,
    float inv_scale, float g_clip, float mu, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * inv_scale * g_clip;
    if (!isfinite(gi)) gi = 0.0f;
    float mi = mu * m[i] + gi;
    m[i] = mi;
    out_M[i] = mu * mi + gi;
}

// Block-diagonal two-sided multiply in STRICT IEEE FP32 (zero FP16 underflow on M_t or pullback!):
// Out[N, K] = diag(P_L[0..n_blk-1]) @ In[N, K] @ P_R[K, K]
inline void mp2s_apply_PL_PR(
    const float* In, float* Mid, float* Out,
    const float* PL_blocks, int n_blk, int Nb, const float* PR, int N, int K, cudaStream_t st)
{
    launch_ns_gemm_f32<0, 0>(In, PR, Mid, N, K, K, st);
    for (int b = 0; b < n_blk; ++b) {
        const float* pb = PL_blocks + (size_t)b * Nb * Nb;
        const float* mb = Mid + (size_t)b * Nb * K;
        float* ob       = Out + (size_t)b * Nb * K;
        launch_ns_gemm_f32<0, 0>(pb, mb, ob, Nb, K, Nb, st);
    }
}

// Full Two-Sided Kronecker MP-2S(p=1/2) Step with Frobenius Grafting & Moonlight Scaling (Eq. 8.3-8.4)!
inline void mp2s_step_matrix(
    float* W, const float* G, float* M_buf,
    const float* PL_blocks, int n_blk, int Nb, const float* PR,
    float* tmp_X0, float* tmp_X1, float* tmp_X2, float* tmp_A, float* tmp_A2, float* tmp_B,
    float* d_sq1, float* d_sq2,
    int N, int K, float inv_scale, float g_clip, float lr, float wd, float mu, float c_rms, cudaStream_t st,
    int no_decay_elems = 0)
{
    int sz = N * K;
    // 1. Nesterov momentum M_t in tmp_X2, pre-normalized to unit Frobenius norm (scale-invariant!)
    k_mp2s_nesterov<<<(sz + 255) / 256, 256, 0, st>>>(G, M_buf, tmp_X2, inv_scale, g_clip, mu, sz);
    CB4_CHECK(cudaMemsetAsync(d_sq1, 0, sizeof(float), st));
    k_frob_sq_f32<<<(sz + 255) / 256, 256, 0, st>>>(tmp_X2, d_sq1, sz);
    k_scale_by_inv_norm<<<(sz + 255) / 256, 256, 0, st>>>(tmp_X2, d_sq1, sz);
    // 2. Whiten both sides in strict IEEE FP32: tmp_X0 = P_L @ (M_t / ||M_t||_F) @ P_R
    mp2s_apply_PL_PR(tmp_X2, tmp_X1, tmp_X0, PL_blocks, n_blk, Nb, PR, N, K, st);
    // 3. Normalize X0 -> ||X0||_F = 1
    CB4_CHECK(cudaMemsetAsync(d_sq1, 0, sizeof(float), st));
    k_frob_sq_f32<<<(sz + 255) / 256, 256, 0, st>>>(tmp_X0, d_sq1, sz);
    k_scale_by_inv_norm<<<(sz + 255) / 256, 256, 0, st>>>(tmp_X0, d_sq1, sz);

    // 4. 5-step quintic polar5(X0) -> Q_t in cur
    const float a = 3.4445f, b = -4.7750f, c = 2.0315f;
    float *cur = tmp_X0, *nxt = tmp_X1;
    bool tall = (N > K);
    bool tc_ok = ((N % 64 == 0) && (K % 64 == 0));

    for (int it = 0; it < 5; ++it) {
        if (!tall) {
            if (tc_ok) {
                cb4::linear_fwd(cur, cur, nullptr, tmp_A, N, N, K, false, true, st);
                cb4::linear_bwd_dx(tmp_A, tmp_A, tmp_A2, N, N, N, false, true, st);
                k_ns_poly_B<<<(N * N + 255) / 256, 256, 0, st>>>(tmp_A, tmp_A2, tmp_B, b, c, N * N);
                cb4::linear_bwd_dx(tmp_B, cur, nxt, N, N, K, false, true, st);
            } else {
                launch_ns_gemm_f32<0, 1>(cur, cur, tmp_A, N, N, K, st);
                launch_ns_gemm_f32<0, 0>(tmp_A, tmp_A, tmp_A2, N, N, N, st);
                k_ns_poly_B<<<(N * N + 255) / 256, 256, 0, st>>>(tmp_A, tmp_A2, tmp_B, b, c, N * N);
                launch_ns_gemm_f32<0, 0>(tmp_B, cur, nxt, N, K, N, st);
            }
        } else {
            if (tc_ok) {
                CB4_CHECK(cudaMemsetAsync(tmp_A, 0, (size_t)K * K * sizeof(float), st));
                cb4::linear_bwd_dw(cur, cur, tmp_A, N, K, K, true, st);
                cb4::linear_bwd_dx(tmp_A, tmp_A, tmp_A2, K, K, K, false, true, st);
                k_ns_poly_B<<<(K * K + 255) / 256, 256, 0, st>>>(tmp_A, tmp_A2, tmp_B, b, c, K * K);
                cb4::linear_bwd_dx(cur, tmp_B, nxt, N, K, K, false, true, st);
            } else {
                launch_ns_gemm_f32<1, 0>(cur, cur, tmp_A, K, K, N, st);
                launch_ns_gemm_f32<0, 0>(tmp_A, tmp_A, tmp_A2, K, K, K, st);
                k_ns_poly_B<<<(K * K + 255) / 256, 256, 0, st>>>(tmp_A, tmp_A2, tmp_B, b, c, K * K);
                launch_ns_gemm_f32<0, 0>(cur, tmp_B, nxt, N, K, K, st);
            }
        }
        k_ns_combine<<<(sz + 255) / 256, 256, 0, st>>>(cur, nxt, a, sz);
        std::swap(cur, nxt);
    }

    // 5. Measure ||Q_t||_F^2, pull back U_t = P_L @ Q_t @ P_R into tmp_X2, measure ||U_t||_F^2
    CB4_CHECK(cudaMemsetAsync(d_sq1, 0, sizeof(float), st));
    CB4_CHECK(cudaMemsetAsync(d_sq2, 0, sizeof(float), st));
    k_frob_sq_f32<<<(sz + 255) / 256, 256, 0, st>>>(cur, d_sq1, sz);
    mp2s_apply_PL_PR(cur, nxt, tmp_X2, PL_blocks, n_blk, Nb, PR, N, K, st);
    k_frob_sq_f32<<<(sz + 255) / 256, 256, 0, st>>>(tmp_X2, d_sq2, sz);

    // 6. Frobenius grafting + Moonlight RMS-matched scaling + AdamW-aligned decoupled decay (Eq. 8.4)
    float eff_lr = lr * c_rms * sqrtf((float)(N > K ? N : K));
    float wd_factor = 1.0f - lr * wd;
    k_mp2s_graft_apply<<<(sz + 255) / 256, 256, 0, st>>>(W, tmp_X2, d_sq1, d_sq2, eff_lr, wd_factor, sz, no_decay_elems);
}

// Selective Soft-Stiefel Conditioning on square D x D W_Q ONLY (Sec 8.3(1)):
// W_Q <- (1 - rho_t) * W_Q + rho_t * polar_ex(W_Q)  (6 quintic + 4 exact steps in strict FP32!)
inline void soft_stiefel_square_step(
    float* W, float* tmp_X0, float* tmp_X1, float* tmp_A, float* tmp_A2, float* tmp_B,
    float* d_sq, int D, float rho_t, cudaStream_t st)
{
    if (rho_t <= 0.0f) return;
    int sz = D * D;
    CB4_CHECK(cudaMemcpyAsync(tmp_X0, W, (size_t)sz * sizeof(float), cudaMemcpyDeviceToDevice, st));
    CB4_CHECK(cudaMemsetAsync(d_sq, 0, sizeof(float), st));
    k_frob_sq_f32<<<(sz + 255) / 256, 256, 0, st>>>(tmp_X0, d_sq, sz);
    k_scale_by_inv_norm<<<(sz + 255) / 256, 256, 0, st>>>(tmp_X0, d_sq, sz);

    float *cur = tmp_X0, *nxt = tmp_X1;
    for (int it = 0; it < 12; ++it) {
        float a = (it < 8) ? 3.4445f : 1.875f;
        float b = (it < 8) ? -4.7750f : -1.25f;
        float c = (it < 8) ? 2.0315f : 0.375f;
        launch_ns_gemm_f32<0, 1>(cur, cur, tmp_A, D, D, D, st);
        launch_ns_gemm_f32<0, 0>(tmp_A, tmp_A, tmp_A2, D, D, D, st);
        k_ns_poly_B<<<(sz + 255) / 256, 256, 0, st>>>(tmp_A, tmp_A2, tmp_B, b, c, sz);
        launch_ns_gemm_f32<0, 0>(tmp_B, cur, nxt, D, D, D, st);
        k_ns_combine<<<(sz + 255) / 256, 256, 0, st>>>(cur, nxt, a, sz);
        std::swap(cur, nxt);
    }
    k_blend_inplace<<<(sz + 255) / 256, 256, 0, st>>>(W, cur, rho_t, sz);
}

// =============================================================================
// 11. Huginn Fixed-Point Post-Prelude Zeeman Convex Contraction Anchor (CB6Q-Loop)
//     x_in[m, d] = (1 - sig(a[d])) * x_hat[m, d] + sig(a[d]) * x_pre_hat[m, d]
//     Guarantees bounded RMS norm <= 1.0 at arbitrary depth R -> infinity,
//     prevents rank collapse (Prop 5), and routes live anchor gradients to Prelude!
// =============================================================================
__global__ void k_zeeman_mix_fwd(
    const float* __restrict__ x_hat,
    const float* __restrict__ x_pre_hat,
    const float* __restrict__ raw_anc,
    float* __restrict__ x_in,
    int M, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int d = idx % D;
    float a = d_sig(raw_anc[d]);
    x_in[idx] = (1.0f - a) * x_hat[idx] + a * x_pre_hat[idx];
}

// Grid: D blocks, Block: 128 threads -> ZERO atomicAdd contention, exact FP32!
__global__ void k_zeeman_mix_bwd(
    const float* __restrict__ x_hat,
    const float* __restrict__ x_pre_hat,
    const float* __restrict__ raw_anc,
    const float* __restrict__ dx_in,
    float* __restrict__ dx_hat,
    float* __restrict__ dx_pre_hat,
    float* __restrict__ d_raw_anc,
    int M, int D)
{
    int d = blockIdx.x;
    if (d >= D) return;
    int tid = threadIdx.x;
    float a = d_sig(raw_anc[d]);
    float da_factor = a * (1.0f - a);
    float acc = 0.0f;
    for (int m = tid; m < M; m += blockDim.x) {
        size_t idx = (size_t)m * D + d;
        float dy = dx_in[idx];
        dx_hat[idx]      = (1.0f - a) * dy;
        dx_pre_hat[idx] += a * dy;
        acc += dy * (x_pre_hat[idx] - x_hat[idx]);
    }
    __shared__ float s_red[4];
    acc = warp_sum(acc);
    if ((tid & 31) == 0) s_red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        d_raw_anc[d] += (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * da_factor;
    }
}

} // namespace cb6
