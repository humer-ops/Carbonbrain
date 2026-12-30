#pragma once
// =============================================================================
// CarbonHex V6 — 6-Way Policy + Learned-Attention Value Pool Kernels &
// Pure-CUDA FP16-Input/FP32-Accum WMMA Tensor-Core Training GEMM Kernels
// 0% Python | 0% PyTorch | 0% cuBLAS!
// =============================================================================
#include "chex4_kernels.cuh"
#include <mma.h>

namespace chex6 {
using namespace nvcuda;

// =============================================================================
// 1. 100% Coalesced Mixed-Precision WMMA Training GEMMs (FP16 inputs, FP32 accum)
//    Used for all 64-aligned layers (conv 64x832/448, ffn1 256x64, ffn2 64x128) -> ~4x faster training!
// =============================================================================

// Y[M, N] (+)= X[M, K] @ W[N, K]^T + bias[N]   (requires N % 64 == 0, K % 32 == 0)
template<int ACCUM>
__global__ void k_wmma_linear_fwd(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int M, int N, int K)
{
    constexpr int BM = 64, BN = 64, BK = 32;
    __shared__ half sA[BM][BK + 8];
    __shared__ half sBT[BN][BK + 8]; // sBT[n][k] = W[bn0+n, k0+k] (stride-1 coalesced -> col_major B!)
    __shared__ float sC[BM][BN + 4];

    int bm0 = blockIdx.y * BM, bn0 = blockIdx.x * BN, tid = threadIdx.x;
    int wid = tid >> 5;
    int wy = (wid >> 1) * 32, wx = (wid & 1) * 32;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::fill_fragment(c_frag[i][j], 0.0f);

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 5, c = idx & 31; // r in 0..63, c in 0..31 (stride-1!)
            int gm = bm0 + r;
            sA[r][c]  = (gm < M) ? __float2half(X[(size_t)gm * K + k0 + c]) : __float2half(0.0f);
            sBT[r][c] = __float2half(W[(size_t)(bn0 + r) * K + k0 + c]);
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a_frag[i], &sA[wy + i * 16][kk], BK + 8);
            #pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b_frag[j], &sBT[wx + j * 16][kk], BK + 8);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(&sC[wy + i * 16][wx + j * 16], c_frag[i][j], BN + 4, wmma::mem_row_major);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int idx = tid + i * 128;
        int cr = idx >> 6, cc = idx & 63;
        int gm = bm0 + cr, gn = bn0 + cc;
        if (gm < M) {
            float v = sC[cr][cc] + (bias ? bias[gn] : 0.0f);
            if constexpr (ACCUM) Y[(size_t)gm * N + gn] += v;
            else                 Y[(size_t)gm * N + gn]  = v;
        }
    }
}

// dX[M, K] (+)= dY[M, N] @ W[N, K]   (requires N % 32 == 0, K % 64 == 0)
template<int ACCUM>
__global__ void k_wmma_bwd_dx(
    const float* __restrict__ dY,
    const float* __restrict__ W,
    float* __restrict__ dX,
    int M, int N, int K)
{
    constexpr int BM = 64, BK = 64, BN = 32;
    __shared__ half sA[BM][BN + 8];
    __shared__ half sB[BN][BK + 8];
    __shared__ float sC[BM][BK + 4];

    int bm0 = blockIdx.y * BM, bk0 = blockIdx.x * BK, tid = threadIdx.x;
    int wid = tid >> 5;
    int wy = (wid >> 1) * 32, wx = (wid & 1) * 32;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::fill_fragment(c_frag[i][j], 0.0f);

    for (int n0 = 0; n0 < N; n0 += BN) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int idx = tid + i * 128;
            int ar = idx >> 5, ac = idx & 31;
            int gm = bm0 + ar;
            sA[ar][ac] = (gm < M) ? __float2half(dY[(size_t)gm * N + n0 + ac]) : __float2half(0.0f);

            int br = idx >> 6, bc = idx & 63;
            sB[br][bc] = __float2half(W[(size_t)(n0 + br) * K + bk0 + bc]);
        }
        __syncthreads();
        #pragma unroll
        for (int nn = 0; nn < BN; nn += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a_frag[i], &sA[wy + i * 16][nn], BN + 8);
            #pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b_frag[j], &sB[nn][wx + j * 16], BK + 8);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(&sC[wy + i * 16][wx + j * 16], c_frag[i][j], BK + 4, wmma::mem_row_major);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int idx = tid + i * 128;
        int cr = idx >> 6, cc = idx & 63;
        int gm = bm0 + cr, gk = bk0 + cc;
        if (gm < M) {
            if constexpr (ACCUM) dX[(size_t)gm * K + gk] += sC[cr][cc];
            else                 dX[(size_t)gm * K + gk]  = sC[cr][cc];
        }
    }
}

// dW[N, K] += dY[M, N]^T @ X[M, K]   (requires N % 64 == 0, K % 64 == 0; split-M across blockIdx.z!)
__global__ void k_wmma_bwd_dw(
    const float* __restrict__ dY,
    const float* __restrict__ X,
    float* __restrict__ dW,
    int M, int N, int K, int split_m)
{
    constexpr int BN = 64, BK = 64, BM = 32;
    __shared__ half sAT[BM][BN + 8]; // sAT[m][n] = dY[m0+m, bn0+n] -> col_major A[64, 32]!
    __shared__ half sB[BM][BK + 8];  // sB[m][k]  = X[m0+m, bk0+k]   -> row_major B[32, 64]!
    __shared__ float sC[BN][BK + 4];

    int bn0 = blockIdx.y * BN, bk0 = blockIdx.x * BK, bz = blockIdx.z, tid = threadIdx.x;
    int chunk = ((M + split_m - 1) / split_m + BM - 1) / BM * BM;
    int m_start = bz * chunk;
    int m_end = min(M, m_start + chunk);
    if (m_start >= m_end) return;

    int wid = tid >> 5;
    int wy = (wid >> 1) * 32, wx = (wid & 1) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::fill_fragment(c_frag[i][j], 0.0f);

    for (int m0 = m_start; m0 < m_end; m0 += BM) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 6, c = idx & 63; // r in 0..31 (m), c in 0..63 (n or k)
            int gm = m0 + r;
            if (gm < m_end) {
                sAT[r][c] = __float2half(dY[(size_t)gm * N + bn0 + c]);
                sB[r][c]  = __float2half(X[(size_t)gm * K + bk0 + c]);
            } else {
                sAT[r][c] = __float2half(0.0f);
                sB[r][c]  = __float2half(0.0f);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int mm = 0; mm < BM; mm += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> a_frag[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a_frag[i], &sAT[mm][wy + i * 16], BN + 8);
            #pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b_frag[j], &sB[mm][wx + j * 16], BK + 8);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(&sC[wy + i * 16][wx + j * 16], c_frag[i][j], BK + 4, wmma::mem_row_major);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int idx = tid + i * 128;
        int cr = idx >> 6, cc = idx & 63;
        atomicAdd(&dW[(size_t)(bn0 + cr) * K + (bk0 + cc)], sC[cr][cc]);
    }
}

inline void gpu_linear_fwd_tc(const float* X, const float* W, const float* bias, float* Y,
                              int M, int N, int K, bool accum, bool use_tc, cudaStream_t st = 0) {
    if (use_tc && (N % 64 == 0) && (K % 32 == 0) && M >= 64) {
        dim3 grd(N / 64, (M + 63) / 64);
        if (accum) k_wmma_linear_fwd<1><<<grd, 128, 0, st>>>(X, W, bias, Y, M, N, K);
        else       k_wmma_linear_fwd<0><<<grd, 128, 0, st>>>(X, W, bias, Y, M, N, K);
        return;
    }
    if (accum) gpu_linear_fwd_accum(X, W, bias, Y, M, N, K, st);
    else       gpu_linear_fwd(X, W, bias, Y, M, N, K, st);
}

inline void gpu_linear_bwd_dx_tc(const float* dY, const float* W, float* dX,
                                 int M, int N, int K, bool accum, bool use_tc, cudaStream_t st = 0) {
    if (use_tc && (N % 32 == 0) && (K % 64 == 0) && M >= 64) {
        dim3 grd(K / 64, (M + 63) / 64);
        if (accum) k_wmma_bwd_dx<1><<<grd, 128, 0, st>>>(dY, W, dX, M, N, K);
        else       k_wmma_bwd_dx<0><<<grd, 128, 0, st>>>(dY, W, dX, M, N, K);
        return;
    }
    gpu_linear_bwd_dx(dY, W, dX, M, N, K, accum, st);
}

inline void gpu_linear_bwd_dw_tc(const float* dY, const float* X, float* dW,
                                 int M, int N, int K, bool use_tc, cudaStream_t st = 0) {
    if (use_tc && (N % 64 == 0) && (K % 64 == 0) && M >= 64) {
        int split_m = (M >= 4096) ? 16 : 4;
        dim3 grd(K / 64, N / 64, split_m);
        k_wmma_bwd_dw<<<grd, 128, 0, st>>>(dY, X, dW, M, N, K, split_m);
        return;
    }
    gpu_linear_bwd_dw(dY, X, dW, M, N, K, st);
}

// =============================================================================
// 2. Softmax-All Kernel for Learned Spatial Value Attention Map (1 block/board)
// =============================================================================
__global__ void k_softmax_all_fwd(
    const float* __restrict__ logits, // [B, N]
    float* __restrict__ probs_out,    // [B, N]
    int B, int N)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    __shared__ float sl[MAX_N], sp[MAX_N], sred[4], smax, sinv;

    float v = (tid < N) ? logits[b * N + tid] : -1e9f;
    if (tid < N) sl[tid] = v;
    float lm = warp_max(v);
    if ((tid & 31) == 0) sred[tid >> 5] = lm;
    __syncthreads();
    if (tid == 0) smax = fmaxf(fmaxf(sred[0], sred[1]), fmaxf(sred[2], sred[3]));
    __syncthreads();

    float e = (tid < N) ? expf(sl[tid] - smax) : 0.0f;
    if (tid < N) sp[tid] = e;
    float ls = warp_sum(e);
    if ((tid & 31) == 0) sred[tid >> 5] = ls;
    __syncthreads();
    if (tid == 0) sinv = 1.0f / fmaxf(sred[0] + sred[1] + sred[2] + sred[3], 1e-12f);
    __syncthreads();

    if (tid < N) probs_out[b * N + tid] = sp[tid] * sinv;
}

// =============================================================================
// 3. 6-Way Policy + Learned-Attention Value Pool:
//    [mean_my, mean_opp, mean_empty, max_all, pol_att_pool, val_att_pool] -> [B, 6*D]
// =============================================================================
__global__ void k_val_pool_6way_fwd(
    const float* __restrict__ z,        // [B, N, D]
    const uint8_t* __restrict__ ct,     // [B, N]
    const float* __restrict__ p_pol,    // [B, N] masked legal policy probs
    const float* __restrict__ p_val,    // [B, N] learned spatial value-attention probs
    float* __restrict__ pool_out,       // [B, 6*D]
    uint8_t* __restrict__ max_idx_out,  // [B, D]
    int B, int N, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    int b = idx / D, d = idx % D;
    const float* zb = z + (size_t)b * N * D + d;
    const uint8_t* ctb = ct + (size_t)b * N;
    const float* pp = p_pol + (size_t)b * N;
    const float* pv = p_val + (size_t)b * N;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, mx = -1e30f;
    float s_pol = 0.0f, s_val = 0.0f;
    int c0 = 0, c1 = 0, c2 = 0, mi = 0;
    for (int i = 0; i < N; ++i) {
        float v = zb[i * D];
        uint8_t t = ctb[i];
        if (t == 0) { s0 += v; c0++; }
        else if (t == 1) { s1 += v; c1++; }
        else { s2 += v; c2++; }
        if (v > mx) { mx = v; mi = i; }
        s_pol += pp[i] * v;
        s_val += pv[i] * v;
    }
    float* po = pool_out + (size_t)b * (6 * D);
    po[0 * D + d] = (c0 > 0) ? (s0 / (float)c0) : 0.0f;
    po[1 * D + d] = (c1 > 0) ? (s1 / (float)c1) : 0.0f;
    po[2 * D + d] = (c2 > 0) ? (s2 / (float)c2) : 0.0f;
    po[3 * D + d] = mx;
    po[4 * D + d] = s_pol;
    po[5 * D + d] = s_val;
    if (max_idx_out) max_idx_out[idx] = (uint8_t)mi;
}

// Accumulates exact gradient into dz [B, N, D]
__global__ void k_val_pool_6way_bwd_dz(
    const float* __restrict__ dpool,    // [B, 6*D]
    const uint8_t* __restrict__ ct,     // [B, N]
    const float* __restrict__ p_pol,    // [B, N]
    const float* __restrict__ p_val,    // [B, N]
    const uint8_t* __restrict__ max_idx,// [B, D]
    float* __restrict__ dz,             // [B, N, D] (accumulates!)
    int B, int N, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N * D) return;
    int d = idx % D;
    int rem = idx / D;
    int sq = rem % N;
    int b = rem / N;
    const uint8_t* ctb = ct + (size_t)b * N;
    uint8_t t = ctb[sq];
    int cnt = 0;
    for (int i = 0; i < N; ++i) if (ctb[i] == t) cnt++;
    const float* dp = dpool + (size_t)b * (6 * D);
    float g = (cnt > 0) ? (dp[(int)t * D + d] / (float)cnt) : 0.0f;
    if (sq == (int)max_idx[b * D + d]) g += dp[3 * D + d];
    g += p_pol[b * N + sq] * dp[4 * D + d];
    g += p_val[b * N + sq] * dp[5 * D + d];
    dz[idx] += g;
}

// Exact Softmax-Attention Backward for BOTH pol_att (accum into d_pol_logits) & val_att (write d_vatt_logits)!
// 1 block per board, 128 threads (>= MAX_N = 121)
__global__ void k_val_pool_6way_bwd_att(
    const float* __restrict__ z,            // [B, N, D]
    const float* __restrict__ dpool,        // [B, 6*D]
    const float* __restrict__ p_pol,        // [B, N]
    const float* __restrict__ p_val,        // [B, N]
    float* __restrict__ d_pol_logits,       // [B, N] (accumulates!)
    float* __restrict__ d_vatt_logits,      // [B, N] (writes!)
    int B, int N, int D)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    __shared__ float sred_p[4], sred_v[4], dot_p, dot_v;

    float gp = 0.0f, gv = 0.0f;
    float pp = 0.0f, pv = 0.0f;
    if (tid < N) {
        const float* zs = z + ((size_t)b * N + tid) * D;
        const float* dp = dpool + (size_t)b * (6 * D);
        pp = p_pol[b * N + tid];
        pv = p_val[b * N + tid];
        for (int d = 0; d < D; ++d) {
            float zd = zs[d];
            gp += dp[4 * D + d] * zd;
            gv += dp[5 * D + d] * zd;
        }
    }
    float lp = warp_sum(pp * gp);
    float lv = warp_sum(pv * gv);
    if ((tid & 31) == 0) { sred_p[tid >> 5] = lp; sred_v[tid >> 5] = lv; }
    __syncthreads();
    if (tid == 0) {
        dot_p = sred_p[0] + sred_p[1] + sred_p[2] + sred_p[3];
        dot_v = sred_v[0] + sred_v[1] + sred_v[2] + sred_v[3];
    }
    __syncthreads();
    if (tid < N) {
        d_pol_logits[b * N + tid] += pp * (gp - dot_p);
        d_vatt_logits[b * N + tid] = pv * (gv - dot_v);
    }
}

} // namespace chex6
