#pragma once
// =============================================================================
// CarbonBrain v5-Lang ("CB5L") — Pure C++17 / CUDA 13.2 Blackwell sm_120a Kernels
// 0% Python | 0% PyTorch | 0% cuBLAS | 0% External Tokenizer!
//
// Upgrades over CB4L:
//   - Stride-4 UV Byte Front-End (E_in + Causal Conv4 + Pack4 -> 4x Context & 4x Speed!)
//   - Causal 6-Pair Intra-Patch UV Scribe + SiLU (exact zero-leakage byte decoding!)
//   - L2-Resident Vectorized FP16 (uint4/float4) & Per-Row INT8 (uint2/float4) GEMV
//   - CUDA-Graph Capturable Single-Patch Decode Step (O(1) VRAM at 1M+ bytes!)
//   - Preserves 1024x Loss-Scaled WMMA Tensor Core Training, Householder-WY,
//     Barzakh Nullspace Sleep & Growable Skill Chips!
// =============================================================================
#include "carbon_lang_kernels.cuh"

namespace cb5 {
using namespace cb4;

// =============================================================================
// 1. Stride-4 UV Byte Front-End (Forward & Exact Adjoint Backward)
//    tok[B, T] (T = 4*M) -> E_in[256, Db] -> Causal Conv4(cw[4,Db], cb[Db]) -> packed[B*M, 4*Db]
// =============================================================================
__global__ void k_uv_encode_fwd(
    const uint8_t* __restrict__ tok,     // [B * T]
    const float* __restrict__ E_in,      // [256, Db]
    const float* __restrict__ cw,        // [4, Db]
    const float* __restrict__ cb,        // [Db]
    float* __restrict__ packed_out,      // [B * M, 4 * Db] (same contiguous layout as [B * T, Db]!)
    int B, int T, int Db)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * Db;
    if (idx >= total) return;
    int d  = idx % Db;
    int bt = idx / Db;
    int b  = bt / T;
    int t  = bt - b * T;
    const uint8_t* tb = tok + (size_t)b * T;
    float acc = cb[d];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (t >= k) {
            acc = fmaf(cw[(size_t)k * Db + d], E_in[(size_t)tb[t - k] * Db + d], acc);
        }
    }
    packed_out[idx] = acc;
}

__global__ void k_uv_encode_bwd(
    const uint8_t* __restrict__ tok,     // [B * T]
    const float* __restrict__ E_in,      // [256, Db]
    const float* __restrict__ cw,        // [4, Db]
    const float* __restrict__ d_packed,  // [B * T, Db]
    float* __restrict__ dE_in,           // [256, Db] (atomicAdd)
    float* __restrict__ dcw,             // [4, Db]   (atomicAdd)
    float* __restrict__ dcb,             // [Db]      (atomicAdd)
    int B, int T, int Db)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * Db;
    if (idx >= total) return;
    int d  = idx % Db;
    int bt = idx / Db;
    int b  = bt / T;
    int t  = bt - b * T;
    const uint8_t* tb = tok + (size_t)b * T;
    float dy = d_packed[idx];
    atomicAdd(&dcb[d], dy);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (t >= k) {
            uint8_t tk = tb[t - k];
            float ev = E_in[(size_t)tk * Db + d];
            atomicAdd(&dcw[(size_t)k * Db + d], dy * ev);
            atomicAdd(&dE_in[(size_t)tk * Db + d], dy * cw[(size_t)k * Db + d]);
        }
    }
}

// Single-Cell Decode Encoder: hist[7] = [t-3, t-2, t-1, t0, t1, t2, t3], valid_prev in [0..3]
__global__ void k_uv_encode_cell_b1(
    const uint8_t* __restrict__ hist7,   // [7]
    const int* __restrict__ d_valid_prev,// [1] (0..3)
    const float* __restrict__ E_in,      // [256, Db]
    const float* __restrict__ cw,        // [4, Db]
    const float* __restrict__ cb,        // [Db]
    float* __restrict__ packed_out,      // [4 * Db]
    int Db)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= Db) return;
    int vp = *d_valid_prev;
    float bc = cb[d];
    float w0 = cw[0 * Db + d], w1 = cw[1 * Db + d], w2 = cw[2 * Db + d], w3 = cw[3 * Db + d];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int pos = 3 + s;
        int avail = vp + s;
        float acc = bc;
        acc = fmaf(w0, E_in[(size_t)hist7[pos] * Db + d], acc);
        if (avail >= 1) acc = fmaf(w1, E_in[(size_t)hist7[pos - 1] * Db + d], acc);
        if (avail >= 2) acc = fmaf(w2, E_in[(size_t)hist7[pos - 2] * Db + d], acc);
        if (avail >= 3) acc = fmaf(w3, E_in[(size_t)hist7[pos - 3] * Db + d], acc);
        packed_out[s * Db + d] = acc;
    }
}

// =============================================================================
// 2. Patch Right-Shift with Learned BOS State (Forward & Exact Backward)
// =============================================================================
__global__ void k_shift_bos_fwd(
    const float* __restrict__ z_top,     // [B, M, D]
    const float* __restrict__ s_bos,     // [D]
    float* __restrict__ s_prev,          // [B, M, D]
    int B, int M, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * M * D;
    if (idx >= total) return;
    int d  = idx % D;
    int bm = idx / D;
    int m  = bm % M;
    int b  = bm / M;
    s_prev[idx] = (m == 0) ? s_bos[d] : z_top[((size_t)b * M + (m - 1)) * D + d];
}

__global__ void k_shift_bos_bwd(
    const float* __restrict__ ds_prev,   // [B, M, D]
    float* __restrict__ dz_top,          // [B, M, D]
    float* __restrict__ ds_bos,          // [D] (atomicAdd)
    int B, int M, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * M * D;
    if (idx >= total) return;
    int d  = idx % D;
    int bm = idx / D;
    int m  = bm % M;
    int b  = bm / M;
    float g = ds_prev[idx];
    if (m == 0) atomicAdd(&ds_bos[d], g);
    else        dz_top[((size_t)b * M + (m - 1)) * D + d] = g;
    if (m == M - 1) dz_top[idx] = 0.0f; // last patch output has no future patch target
}

// =============================================================================
// 3. Causal 6-Pair Intra-Patch UV Scribe + SiLU (Forward & Exact Adjoint Bwd!)
//    base_slot[BM, 4, Db] + W_intra[6, Db, Db] @ E_in[tok] -> pre[BM, 4, Db] -> act = SiLU(pre)
//    Db == 64 -> fits cleanly in 1 block (64 threads) per patch!
// =============================================================================
template <int DB>
__global__ void k_uv_scribe_fwd(
    const float* __restrict__ base_slot, // [BM, 4, DB]
    const uint8_t* __restrict__ tok,     // [BM, 4]
    const float* __restrict__ E_in,      // [256, DB]
    const float* __restrict__ W_intra,   // [6, DB, DB] (row-major [o, i])
    float* __restrict__ pre_out,         // [BM, 4, DB]
    float* __restrict__ act_out,         // [BM, 4, DB]
    int BM)
{
    int bm = blockIdx.x;
    if (bm >= BM) return;
    int o = threadIdx.x; // 0..DB-1
    __shared__ float e0[DB], e1[DB], e2[DB];
    const uint8_t* tb = tok + (size_t)bm * 4;
    e0[o] = E_in[(size_t)tb[0] * DB + o];
    e1[o] = E_in[(size_t)tb[1] * DB + o];
    e2[o] = E_in[(size_t)tb[2] * DB + o];
    __syncthreads();

    const size_t ms = (size_t)DB * DB;
    const float* W0 = W_intra + 0 * ms + (size_t)o * DB;
    const float* W1 = W_intra + 1 * ms + (size_t)o * DB;
    const float* W2 = W_intra + 2 * ms + (size_t)o * DB;
    const float* W3 = W_intra + 3 * ms + (size_t)o * DB;
    const float* W4 = W_intra + 4 * ms + (size_t)o * DB;
    const float* W5 = W_intra + 5 * ms + (size_t)o * DB;

    const size_t co = (size_t)bm * 4 * DB;
    float p0 = base_slot[co + 0 * DB + o];
    float p1 = base_slot[co + 1 * DB + o];
    float p2 = base_slot[co + 2 * DB + o];
    float p3 = base_slot[co + 3 * DB + o];

    #pragma unroll 4
    for (int i = 0; i < DB; ++i) {
        float v0 = e0[i], v1 = e1[i], v2 = e2[i];
        p1 = fmaf(W0[i], v0, p1);
        p2 = fmaf(W1[i], v0, p2);
        p2 = fmaf(W2[i], v1, p2);
        p3 = fmaf(W3[i], v0, p3);
        p3 = fmaf(W4[i], v1, p3);
        p3 = fmaf(W5[i], v2, p3);
    }

    pre_out[co + 0 * DB + o] = p0; act_out[co + 0 * DB + o] = d_silu(p0);
    pre_out[co + 1 * DB + o] = p1; act_out[co + 1 * DB + o] = d_silu(p1);
    pre_out[co + 2 * DB + o] = p2; act_out[co + 2 * DB + o] = d_silu(p2);
    pre_out[co + 3 * DB + o] = p3; act_out[co + 3 * DB + o] = d_silu(p3);
}

template <int DB>
__global__ void k_uv_scribe_bwd_dp(
    const float* __restrict__ pre_in,    // [BM, 4, DB]
    const float* __restrict__ d_act,     // [BM, 4, DB]
    const uint8_t* __restrict__ tok,     // [BM, 4]
    const float* __restrict__ E_in,      // [256, DB]
    const float* __restrict__ W_intra,   // [6, DB, DB]
    float* __restrict__ d_base,          // [BM, 4, DB]
    float* __restrict__ dE_in,           // [256, DB] (atomicAdd)
    float* __restrict__ dW_intra,        // [6, DB, DB] (atomicAdd)
    int BM)
{
    int bm = blockIdx.x;
    if (bm >= BM) return;
    int tid = threadIdx.x; // 0..DB-1
    __shared__ float dp1[DB], dp2[DB], dp3[DB], e0[DB], e1[DB], e2[DB];
    const size_t co = (size_t)bm * 4 * DB;
    const uint8_t* tb = tok + (size_t)bm * 4;

    float g0 = d_act[co + 0 * DB + tid] * d_silu_grad(pre_in[co + 0 * DB + tid]);
    float g1 = d_act[co + 1 * DB + tid] * d_silu_grad(pre_in[co + 1 * DB + tid]);
    float g2 = d_act[co + 2 * DB + tid] * d_silu_grad(pre_in[co + 2 * DB + tid]);
    float g3 = d_act[co + 3 * DB + tid] * d_silu_grad(pre_in[co + 3 * DB + tid]);

    d_base[co + 0 * DB + tid] = g0;
    d_base[co + 1 * DB + tid] = g1;
    d_base[co + 2 * DB + tid] = g2;
    d_base[co + 3 * DB + tid] = g3;

    dp1[tid] = g1; dp2[tid] = g2; dp3[tid] = g3;
    e0[tid] = E_in[(size_t)tb[0] * DB + tid];
    e1[tid] = E_in[(size_t)tb[1] * DB + tid];
    e2[tid] = E_in[(size_t)tb[2] * DB + tid];
    __syncthreads();

    // Thread tid handles column i = tid for dE_in AND row o = tid for dW_intra!
    const size_t ms = (size_t)DB * DB;
    float de0 = 0.0f, de1 = 0.0f, de2 = 0.0f;
    for (int o = 0; o < DB; ++o) {
        size_t idx_oi = (size_t)o * DB + tid;
        float r1 = dp1[o], r2 = dp2[o], r3 = dp3[o];
        de0 = fmaf(W_intra[0 * ms + idx_oi], r1, de0);
        de0 = fmaf(W_intra[1 * ms + idx_oi], r2, de0);
        de1 = fmaf(W_intra[2 * ms + idx_oi], r2, de1);
        de0 = fmaf(W_intra[3 * ms + idx_oi], r3, de0);
        de1 = fmaf(W_intra[4 * ms + idx_oi], r3, de1);
        de2 = fmaf(W_intra[5 * ms + idx_oi], r3, de2);
    }
    atomicAdd(&dE_in[(size_t)tb[0] * DB + tid], de0);
    atomicAdd(&dE_in[(size_t)tb[1] * DB + tid], de1);
    atomicAdd(&dE_in[(size_t)tb[2] * DB + tid], de2);

    // Accumulate dW_intra[0..5, o=tid, i=0..DB-1]
    if (dW_intra) {
        float r1 = g1, r2 = g2, r3 = g3;
        for (int i = 0; i < DB; ++i) {
            size_t idx_oi = (size_t)tid * DB + i;
            float v0 = e0[i], v1 = e1[i], v2 = e2[i];
            atomicAdd(&dW_intra[0 * ms + idx_oi], r1 * v0);
            atomicAdd(&dW_intra[1 * ms + idx_oi], r2 * v0);
            atomicAdd(&dW_intra[2 * ms + idx_oi], r2 * v1);
            atomicAdd(&dW_intra[3 * ms + idx_oi], r3 * v0);
            atomicAdd(&dW_intra[4 * ms + idx_oi], r3 * v1);
            atomicAdd(&dW_intra[5 * ms + idx_oi], r3 * v2);
        }
    }
}

// Single-Slot B=1 Decode Scribe (runs in ~2 us per byte!)
template <int DB>
__global__ void k_uv_scribe_slot_b1(
    const float* __restrict__ base_slot, // [4, DB]
    const uint8_t* __restrict__ cell4,   // [4]
    const float* __restrict__ E_in,      // [256, DB]
    const float* __restrict__ W_intra,   // [6, DB, DB]
    float* __restrict__ act_out,         // [DB]
    int slot)
{
    int o = threadIdx.x;
    if (o >= DB) return;
    __shared__ float e0[DB], e1[DB], e2[DB];
    if (slot >= 1) e0[o] = E_in[(size_t)cell4[0] * DB + o];
    if (slot >= 2) e1[o] = E_in[(size_t)cell4[1] * DB + o];
    if (slot >= 3) e2[o] = E_in[(size_t)cell4[2] * DB + o];
    __syncthreads();

    const size_t ms = (size_t)DB * DB;
    float p = base_slot[slot * DB + o];
    if (slot == 1) {
        const float* W0 = W_intra + 0 * ms + (size_t)o * DB;
        for (int i = 0; i < DB; ++i) p = fmaf(W0[i], e0[i], p);
    } else if (slot == 2) {
        const float* W1 = W_intra + 1 * ms + (size_t)o * DB;
        const float* W2 = W_intra + 2 * ms + (size_t)o * DB;
        for (int i = 0; i < DB; ++i) { p = fmaf(W1[i], e0[i], p); p = fmaf(W2[i], e1[i], p); }
    } else if (slot == 3) {
        const float* W3 = W_intra + 3 * ms + (size_t)o * DB;
        const float* W4 = W_intra + 4 * ms + (size_t)o * DB;
        const float* W5 = W_intra + 5 * ms + (size_t)o * DB;
        for (int i = 0; i < DB; ++i) { p = fmaf(W3[i], e0[i], p); p = fmaf(W4[i], e1[i], p); p = fmaf(W5[i], e2[i], p); }
    }
    act_out[o] = d_silu(p);
}

// =============================================================================
// 4. L2-Resident Vectorized B=1 GEMV Kernels (FP16 half2 & Per-Row INT8 uint2!)
//    K is a multiple of 8 (all matrices in CB5L have K in {64, 256, 384, 768}!).
//    1 warp per output row, 4 warps (128 threads) per block -> 0 B register spill!
// =============================================================================
__global__ __launch_bounds__(128) void k_gemv_fp16_vec(
    const float* __restrict__ x,
    const __half* __restrict__ W,
    const float* __restrict__ b,
    float* __restrict__ y,
    int N, int K, int accum)
{
    int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (n >= N) return;
    int k8 = K >> 3;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint4*  w8 = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    float s = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        float4 xa = x4[2 * i];
        float4 xb = x4[2 * i + 1];
        uint4  pk = w8[i];
        float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
        float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
        float2 h2 = __half22float2(*reinterpret_cast<const __half2*>(&pk.z));
        float2 h3 = __half22float2(*reinterpret_cast<const __half2*>(&pk.w));
        s = fmaf(xa.x, h0.x, s); s = fmaf(xa.y, h0.y, s);
        s = fmaf(xa.z, h1.x, s); s = fmaf(xa.w, h1.y, s);
        s = fmaf(xb.x, h2.x, s); s = fmaf(xb.y, h2.y, s);
        s = fmaf(xb.z, h3.x, s); s = fmaf(xb.w, h3.y, s);
    }
    s = warp_sum(s);
    if (lane == 0) {
        float v = s + (b ? b[n] : 0.0f);
        if (accum) y[n] += v;
        else       y[n]  = v;
    }
}

__global__ __launch_bounds__(128) void k_gemv_i8_vec(
    const float* __restrict__ x,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ W_sc,
    const float* __restrict__ b,
    float* __restrict__ y,
    int N, int K, int accum)
{
    int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (n >= N) return;
    int k8 = K >> 3;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint2*  w8 = reinterpret_cast<const uint2*>(W_i8 + (size_t)n * K);
    float s = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        float4 xa = x4[2 * i];
        float4 xb = x4[2 * i + 1];
        uint2  pk = w8[i];
        int32_t a = static_cast<int32_t>(pk.x);
        int32_t c = static_cast<int32_t>(pk.y);
        s = fmaf(xa.x, (float)static_cast<int8_t>(a & 0xFF), s);
        s = fmaf(xa.y, (float)static_cast<int8_t>((a >> 8) & 0xFF), s);
        s = fmaf(xa.z, (float)static_cast<int8_t>((a >> 16) & 0xFF), s);
        s = fmaf(xa.w, (float)static_cast<int8_t>((a >> 24) & 0xFF), s);
        s = fmaf(xb.x, (float)static_cast<int8_t>(c & 0xFF), s);
        s = fmaf(xb.y, (float)static_cast<int8_t>((c >> 8) & 0xFF), s);
        s = fmaf(xb.z, (float)static_cast<int8_t>((c >> 16) & 0xFF), s);
        s = fmaf(xb.w, (float)static_cast<int8_t>((c >> 24) & 0xFF), s);
    }
    s = warp_sum(s) * W_sc[n];
    if (lane == 0) {
        float v = s + (b ? b[n] : 0.0f);
        if (accum) y[n] += v;
        else       y[n]  = v;
    }
}

// Single-step Conv4 + SiLU rolling update (used inside CUDA Graph!)
__global__ void k_conv4_step_b1(
    const float* __restrict__ h1,      // [D]
    const float* __restrict__ cw,      // [4, D]
    const float* __restrict__ cb,      // [D]
    float* __restrict__ ring3,         // [3, D] (updated in-place!)
    float* __restrict__ out,           // [D]
    int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float r0 = ring3[0 * D + d], r1 = ring3[1 * D + d], r2 = ring3[2 * D + d];
    float x0 = h1[d];
    float pre = cb[d] + cw[0 * D + d] * x0 + cw[1 * D + d] * r0 + cw[2 * D + d] * r1 + cw[3 * D + d] * r2;
    ring3[2 * D + d] = r1;
    ring3[1 * D + d] = r0;
    ring3[0 * D + d] = x0;
    out[d] = d_silu(pre);
}

// Advance rolling 7-byte UV history & valid_prev counter on GPU (inside CUDA Graph!)
__global__ void k_uv_commit_hist_b1(uint8_t* hist7, int* d_valid_prev) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        hist7[0] = hist7[4];
        hist7[1] = hist7[5];
        hist7[2] = hist7[6];
        *d_valid_prev = 3;
    }
}

} // namespace cb5
