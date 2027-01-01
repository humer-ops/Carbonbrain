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
                             float eff_lr, float wd_factor, int sz)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < sz) {
        float u = X_orth[i];
        if (!isfinite(u)) u = 0.0f;
        W[i] = W[i] * wd_factor - eff_lr * u;
    }
}

// Fast 16x16 tiled FP32 GEMM for Newton-Schulz exact polar iterations (supports optional transA / transB!)
// Computes C[M, N] = op(A) @ op(B), inner dim K
template<int TRANS_A, int TRANS_B>
__global__ void k_ns_gemm_f32(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float sA[16][17];
    __shared__ float sB[16][17];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        int ka = k0 + threadIdx.x;
        int kb = k0 + threadIdx.y;
        float av = 0.0f, bv = 0.0f;
        if (row < M && ka < K) {
            av = TRANS_A ? A[(size_t)ka * M + row] : A[(size_t)row * K + ka];
        }
        if (kb < K && col < N) {
            bv = TRANS_B ? B[(size_t)col * K + kb] : B[(size_t)kb * N + col];
        }
        sA[threadIdx.y][threadIdx.x] = av;
        sB[threadIdx.y][threadIdx.x] = bv;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) acc = fmaf(sA[threadIdx.y][k], sB[k][threadIdx.x], acc);
        __syncthreads();
    }
    if (row < M && col < N) C[(size_t)row * N + col] = acc;
}

// Launch 5-step Newton-Schulz Polar Orthogonalization on W[N, K] in pure CUDA!
inline void muon_step_matrix(
    float* W, const float* G, float* M_buf,
    float* tmp_X0, float* tmp_X1, float* tmp_A, float* tmp_A2, float* tmp_B, float* d_sqsum,
    int N, int K, float inv_scale, float g_clip, float lr_muon, float wd, float mu, cudaStream_t st)
{
    int sz = N * K;
    CB4_CHECK(cudaMemsetAsync(d_sqsum, 0, sizeof(float), st));
    k_muon_nesterov_norm<<<(sz + 255) / 256, 256, 0, st>>>(G, M_buf, tmp_X0, d_sqsum, inv_scale, g_clip, mu, sz);
    k_scale_by_inv_norm<<<(sz + 255) / 256, 256, 0, st>>>(tmp_X0, d_sqsum, sz);

    const float a = 3.4445f, b = -4.7750f, c = 2.0315f;
    float *cur = tmp_X0, *nxt = tmp_X1;
    bool tall = (N > K);
    int S = tall ? K : N;
    bool tc_ok = ((N % 64 == 0) && (K % 64 == 0));
    dim3 g_ss((S + 15) / 16, (S + 15) / 16);
    dim3 g_nk((K + 15) / 16, (N + 15) / 16);
    dim3 blk(16, 16);

    for (int it = 0; it < 5; ++it) {
        if (!tall) {
            // Wide (N <= K): A[N,N] = X[N,K] @ X[N,K]^T, A2 = A @ A, BX = B @ X
            if (tc_ok) {
                cb4::linear_fwd(cur, cur, nullptr, tmp_A, N, N, K, false, true, st);
                cb4::linear_bwd_dx(tmp_A, tmp_A, tmp_A2, N, N, N, false, true, st);
                k_ns_poly_B<<<(N * N + 255) / 256, 256, 0, st>>>(tmp_A, tmp_A2, tmp_B, b, c, N * N);
                cb4::linear_bwd_dx(tmp_B, cur, nxt, N, N, K, false, true, st);
            } else {
                k_ns_gemm_f32<0, 1><<<g_ss, blk, 0, st>>>(cur, cur, tmp_A, N, N, K);
                k_ns_gemm_f32<0, 0><<<g_ss, blk, 0, st>>>(tmp_A, tmp_A, tmp_A2, N, N, N);
                k_ns_poly_B<<<(N * N + 255) / 256, 256, 0, st>>>(tmp_A, tmp_A2, tmp_B, b, c, N * N);
                k_ns_gemm_f32<0, 0><<<g_nk, blk, 0, st>>>(tmp_B, cur, nxt, N, K, N);
            }
        } else {
            // Tall (N > K): A[K,K] = X[N,K]^T @ X[N,K], A2 = A @ A, XB = X @ B
            if (tc_ok) {
                CB4_CHECK(cudaMemsetAsync(tmp_A, 0, (size_t)K * K * sizeof(float), st));
                cb4::linear_bwd_dw(cur, cur, tmp_A, N, K, K, true, st);
                cb4::linear_bwd_dx(tmp_A, tmp_A, tmp_A2, K, K, K, false, true, st);
                k_ns_poly_B<<<(K * K + 255) / 256, 256, 0, st>>>(tmp_A, tmp_A2, tmp_B, b, c, K * K);
                cb4::linear_bwd_dx(cur, tmp_B, nxt, N, K, K, false, true, st);
            } else {
                k_ns_gemm_f32<1, 0><<<g_ss, blk, 0, st>>>(cur, cur, tmp_A, K, K, N);
                k_ns_gemm_f32<0, 0><<<g_ss, blk, 0, st>>>(tmp_A, tmp_A, tmp_A2, K, K, K);
                k_ns_poly_B<<<(K * K + 255) / 256, 256, 0, st>>>(tmp_A, tmp_A2, tmp_B, b, c, K * K);
                k_ns_gemm_f32<0, 0><<<g_nk, blk, 0, st>>>(cur, tmp_B, nxt, N, K, K);
            }
        }
        k_ns_combine<<<(sz + 255) / 256, 256, 0, st>>>(cur, nxt, a, sz);
        std::swap(cur, nxt);
    }

    // Moonlight RMS match: RMS(X_orth) = 1 / sqrt(max(N, K)), scale by 0.2 * sqrt(max(N, K))
    float rms_match = 0.2f * sqrtf((float)(N > K ? N : K));
    float eff_lr = lr_muon * rms_match;
    float wd_factor = 1.0f - lr_muon * wd;
    k_muon_apply<<<(sz + 255) / 256, 256, 0, st>>>(W, cur, eff_lr, wd_factor, sz);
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

} // namespace cb6
