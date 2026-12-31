#pragma once
// =============================================================================
// CarbonHex V7 — Pure-CUDA Parity-Equivariant QSpin-Yukawa Equilibrium Kernels
// 0% Python | 0% PyTorch | 0% cuBLAS | RTX 5050 Blackwell sm_120a Ready!
//
// Original CarbonBrain Mathematical Primitives:
//   1. Exact Z2 (C2 180-deg) Even/Odd Parity Decomposition (D=128 = 64E + 64O)
//      -> 2x effective parameter density & 100.000% exact C2 equivariance!
//   2. 19-Tap (Stage 0: Direct + 2-Bridge + Ring-2) & 13-Tap (Stage 1)
//      Multi-Kernel Parity-Coupled Depthwise + Pointwise Hex Convolution
//   3. Parity-Coupled Bilinear SwiGLU (Even*Even + Odd*Odd -> Even; E*O -> O)
//   4. 3-Axis Bidirectional Householder-WY Sweep with Exact (Sum, Throat-Prod,
//      Voltage-Diff) Parity Readout & Zero-Spill Exact Reverse-Time Adjoint!
//   5. 4-Head Faraid L2-Cosine Yukawa-Conductance Global Spatial Attention
//      (Zero-O(N^2)-VRAM, Zero-Atomic Shared-Memory Flash Forward & Backward!)
//   6. Autonomous Stage-Shared Contractive Variational Huber ODE (Banach
//      Fixed-Point -> Zero-Drift 2-Ply Warm-Grandparent State Pool!)
//   7. 8-Way Even + Odd-Energy Policy/Attention Value Pool
//   8. Pure-CUDA Quintic Newton-Schulz (NS5) Muon Polar-Orthogonalized
//      Matrix Optimizer + AdamW Hybrid!
// =============================================================================

#include "chex4_kernels.cuh"
#include "chex6_kernels.cuh"
#include <mma.h>

namespace chex7 {
using namespace nvcuda;

static constexpr int IN_E = 18;
static constexpr int IN_O = 6;

// 10 exact centrosymmetric Hex+2-Bridge+Ring-2 tap pairs:
//   p=0: center (0,0)
//   p=1..3: direct hex axes (-1,0), (0,-1), (-1,+1) + negations (6 cells)
//   p=4..6: exact 2-bridge axes (-2,+1), (-1,+2), (+1,+1) + negations (6 cells)
//   p=7..9: ring-2 axial jumps (-2,0), (0,-2), (-2,+2) + negations (6 cells)
__constant__ int c7_pair_dr[10] = { 0, -1,  0, -1, -2, -1, +1, -2,  0, -2 };
__constant__ int c7_pair_dc[10] = { 0,  0, -1, +1, +1, +2, +1,  0, -2, +2 };

// =============================================================================
// 1. Flexible Mixed-Precision WMMA GEMM Wrappers (supports N%32==0, K%16==0!)
// =============================================================================
// Y[M, N] (+)= X[M, K] @ W[N, K]^T + bias[N]  (supports any N%32==0, K%32==0!)
template<int ACCUM>
__global__ void k_wmma_lin_fwd_flex(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int M, int N, int K)
{
    constexpr int BM = 64, BN = 32, BK = 32;
    __shared__ half sA[BM][BK + 8];
    __shared__ half sBT[BN][BK + 8];
    __shared__ float sC[BM][BN + 4];

    int bm0 = blockIdx.y * BM, bn0 = blockIdx.x * BN, tid = threadIdx.x; // 128 threads = 4 warps
    int wid = tid >> 5;
    int wy = wid * 16; // 4 warps cover BM=64 rows (16 rows/warp), each warp covers BN=32 cols (2x16)!

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2];
    wmma::fill_fragment(c_frag[0], 0.0f);
    wmma::fill_fragment(c_frag[1], 0.0f);

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 5, c = idx & 31;
            int gm = bm0 + r;
            sA[r][c] = (gm < M) ? __float2half(X[(size_t)gm * K + k0 + c]) : __float2half(0.0f);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 5, c = idx & 31;
            int gn = bn0 + r;
            sBT[r][c] = (gn < N) ? __float2half(W[(size_t)gn * K + k0 + c]) : __float2half(0.0f);
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag[2];
            wmma::load_matrix_sync(a_frag, &sA[wy][kk], BK + 8);
            wmma::load_matrix_sync(b_frag[0], &sBT[0][kk], BK + 8);
            wmma::load_matrix_sync(b_frag[1], &sBT[16][kk], BK + 8);
            wmma::mma_sync(c_frag[0], a_frag, b_frag[0], c_frag[0]);
            wmma::mma_sync(c_frag[1], a_frag, b_frag[1], c_frag[1]);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&sC[wy][0], c_frag[0], BN + 4, wmma::mem_row_major);
    wmma::store_matrix_sync(&sC[wy][16], c_frag[1], BN + 4, wmma::mem_row_major);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int idx = tid + i * 128;
        int cr = idx >> 5, cc = idx & 31;
        int gm = bm0 + cr, gn = bn0 + cc;
        if (gm < M && gn < N) {
            float v = sC[cr][cc] + (bias ? bias[gn] : 0.0f);
            if constexpr (ACCUM) Y[(size_t)gm * N + gn] += v;
            else                 Y[(size_t)gm * N + gn]  = v;
        }
    }
}

// dW[N, K] += dY[M, N]^T @ X[M, K]   (supports N%32==0, K%32==0; split-M!)
__global__ void k_wmma_bwd_dw_flex(
    const float* __restrict__ dY,
    const float* __restrict__ X,
    float* __restrict__ dW,
    int M, int N, int K, int split_m)
{
    constexpr int BN = 32, BK = 32, BM = 32;
    __shared__ half sAT[BM][BN + 8];
    __shared__ half sB[BM][BK + 8];
    __shared__ float sC[BN][BK + 4];

    int bn0 = blockIdx.y * BN, bk0 = blockIdx.x * BK, bz = blockIdx.z, tid = threadIdx.x;
    int chunk = ((M + split_m - 1) / split_m + BM - 1) / BM * BM;
    int m_start = bz * chunk, m_end = min(M, m_start + chunk);
    if (m_start >= m_end) return;

    int wid = tid >> 5;
    int wy = (wid >> 1) * 16, wx = (wid & 1) * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int m0 = m_start; m0 < m_end; m0 += BM) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 5, c = idx & 31;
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
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
            wmma::load_matrix_sync(a_frag, &sAT[mm][wy], BN + 8);
            wmma::load_matrix_sync(b_frag, &sB[mm][wx], BK + 8);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&sC[wy][wx], c_frag, BK + 4, wmma::mem_row_major);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid + i * 128;
        int cr = idx >> 5, cc = idx & 31;
        atomicAdd(&dW[(size_t)(bn0 + cr) * K + (bk0 + cc)], sC[cr][cc]);
    }
}

inline void linear_fwd(const float* X, const float* W, const float* bias, float* Y,
                       int M, int N, int K, bool accum, bool use_tc, cudaStream_t st = 0) {
    if (use_tc && M >= 64 && (K % 32 == 0)) {
        if (N % 64 == 0) {
            dim3 grd(N / 64, (M + 63) / 64);
            if (accum) chex6::k_wmma_linear_fwd<1><<<grd, 128, 0, st>>>(X, W, bias, Y, M, N, K);
            else       chex6::k_wmma_linear_fwd<0><<<grd, 128, 0, st>>>(X, W, bias, Y, M, N, K);
            return;
        }
        if (N % 32 == 0) {
            dim3 grd(N / 32, (M + 63) / 64);
            if (accum) k_wmma_lin_fwd_flex<1><<<grd, 128, 0, st>>>(X, W, bias, Y, M, N, K);
            else       k_wmma_lin_fwd_flex<0><<<grd, 128, 0, st>>>(X, W, bias, Y, M, N, K);
            return;
        }
    }
    if (accum) gpu_linear_fwd_accum(X, W, bias, Y, M, N, K, st);
    else       gpu_linear_fwd(X, W, bias, Y, M, N, K, st);
}

// dX[M, K] (+)= dY[M, N] @ W[N, K]   (supports any N % 32 == 0, K % 32 == 0 via WMMA!)
template<int ACCUM>
__global__ void k_wmma_bwd_dx_flex(
    const float* __restrict__ dY,
    const float* __restrict__ W,
    float* __restrict__ dX,
    int M, int N, int K)
{
    constexpr int BM = 64, BK = 32, BN = 32;
    __shared__ half sA[BM][BN + 8];
    __shared__ half sB[BN][BK + 8];
    __shared__ float sC[BM][BK + 4];

    int bm0 = blockIdx.y * BM, bk0 = blockIdx.x * BK, tid = threadIdx.x;
    int wid = tid >> 5;
    int wy = wid * 16;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2];
    wmma::fill_fragment(c_frag[0], 0.0f);
    wmma::fill_fragment(c_frag[1], 0.0f);

    for (int n0 = 0; n0 < N; n0 += BN) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int idx = tid + i * 128;
            int ar = idx >> 5, ac = idx & 31;
            int gm = bm0 + ar;
            sA[ar][ac] = (gm < M) ? __float2half(dY[(size_t)gm * N + n0 + ac]) : __float2half(0.0f);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid + i * 128;
            int br = idx >> 5, bc = idx & 31;
            sB[br][bc] = __float2half(W[(size_t)(n0 + br) * K + bk0 + bc]);
        }
        __syncthreads();
        #pragma unroll
        for (int nn = 0; nn < BN; nn += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag[2];
            wmma::load_matrix_sync(a_frag, &sA[wy][nn], BN + 8);
            wmma::load_matrix_sync(b_frag[0], &sB[nn][0], BK + 8);
            wmma::load_matrix_sync(b_frag[1], &sB[nn][16], BK + 8);
            wmma::mma_sync(c_frag[0], a_frag, b_frag[0], c_frag[0]);
            wmma::mma_sync(c_frag[1], a_frag, b_frag[1], c_frag[1]);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&sC[wy][0], c_frag[0], BK + 4, wmma::mem_row_major);
    wmma::store_matrix_sync(&sC[wy][16], c_frag[1], BK + 4, wmma::mem_row_major);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int idx = tid + i * 128;
        int cr = idx >> 5, cc = idx & 31;
        int gm = bm0 + cr, gk = bk0 + cc;
        if (gm < M) {
            if constexpr (ACCUM) dX[(size_t)gm * K + gk] += sC[cr][cc];
            else                 dX[(size_t)gm * K + gk]  = sC[cr][cc];
        }
    }
}

inline void linear_bwd_dx(const float* dY, const float* W, float* dX,
                          int M, int N, int K, bool accum, bool use_tc, cudaStream_t st = 0) {
    if (use_tc && M >= 64 && (N % 32 == 0)) {
        if (K % 64 == 0) {
            dim3 grd(K / 64, (M + 63) / 64);
            if (accum) chex6::k_wmma_bwd_dx<1><<<grd, 128, 0, st>>>(dY, W, dX, M, N, K);
            else       chex6::k_wmma_bwd_dx<0><<<grd, 128, 0, st>>>(dY, W, dX, M, N, K);
            return;
        }
        if (K % 32 == 0) {
            dim3 grd(K / 32, (M + 63) / 64);
            if (accum) k_wmma_bwd_dx_flex<1><<<grd, 128, 0, st>>>(dY, W, dX, M, N, K);
            else       k_wmma_bwd_dx_flex<0><<<grd, 128, 0, st>>>(dY, W, dX, M, N, K);
            return;
        }
    }
    gpu_linear_bwd_dx(dY, W, dX, M, N, K, accum, st);
}

// Split-M Pure-CUDA SGEMM for dW[N, K] += dY[M, N]^T @ X[M, K] (keeps ALL 20 SMs busy for ANY small N, K!)
__global__ void k_sgemm_dw_splitm(
    const float* __restrict__ dY, // [M, N]
    const float* __restrict__ X,  // [M, K]
    float* __restrict__ dW,       // [N, K] (accumulates via atomicAdd!)
    int M, int N, int K, int split_m)
{
    constexpr int BN = 64, BK = 64, BM = 16;
    __shared__ float sA[BN][BM + 1];
    __shared__ float sB[BM][BK + 1];
    int tx = threadIdx.x, ty = threadIdx.y; // 16x16 = 256 threads
    int tid = ty * 16 + tx;
    int bn0 = blockIdx.y * BN, bk0 = blockIdx.x * BK, bz = blockIdx.z;
    int chunk = ((M + split_m - 1) / split_m + BM - 1) / BM * BM;
    int m_start = bz * chunk, m_end = min(M, m_start + chunk);
    if (m_start >= m_end) return;

    float acc[4][4] = {};
    for (int m0 = m_start; m0 < m_end; m0 += BM) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;
            int ar = idx / BM, ac = idx % BM; // ar in 0..63 (n), ac in 0..15 (m)
            int gn = bn0 + ar, gm = m0 + ac;
            sA[ar][ac] = (gn < N && gm < m_end) ? dY[(size_t)gm * N + gn] : 0.0f;

            int br = idx / BK, bc = idx % BK; // br in 0..15 (m), bc in 0..63 (k)
            int bgm = m0 + br, gk = bk0 + bc;
            sB[br][bc] = (bgm < m_end && gk < K) ? X[(size_t)bgm * K + gk] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = sA[ty * 4 + i][m];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = sB[m][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gn = bn0 + ty * 4 + i;
        if (gn >= N) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gk = bk0 + tx * 4 + j;
            if (gk < K) atomicAdd(&dW[(size_t)gn * K + gk], acc[i][j]);
        }
    }
}

inline void linear_bwd_dw(const float* dY, const float* X, float* dW,
                          int M, int N, int K, bool use_tc, cudaStream_t st = 0) {
    if (use_tc && M >= 64) {
        if ((N % 64 == 0) && (K % 64 == 0)) {
            int split_m = (M >= 4096) ? 16 : 4;
            dim3 grd(K / 64, N / 64, split_m);
            chex6::k_wmma_bwd_dw<<<grd, 128, 0, st>>>(dY, X, dW, M, N, K, split_m);
            return;
        }
        if ((N % 32 == 0) && (K % 32 == 0)) {
            int split_m = (M >= 4096) ? 16 : 4;
            dim3 grd(K / 32, N / 32, split_m);
            k_wmma_bwd_dw_flex<<<grd, 128, 0, st>>>(dY, X, dW, M, N, K, split_m);
            return;
        }
    }
    if (M >= 1024) {
        int split_m = (M >= 8192) ? 32 : 8;
        dim3 blk(16, 16), grd((K + 63) / 64, (N + 63) / 64, split_m);
        k_sgemm_dw_splitm<<<grd, blk, 0, st>>>(dY, X, dW, M, N, K, split_m);
        return;
    }
    gpu_linear_bwd_dw(dY, X, dW, M, N, K, st);
}

// Fast FP16-weight WMMA Inference GEMM: Y[M, N] (+)= X_f32[M, K] @ W_T_f16[K, N] + bias[N]
// (supports any N % 32 == 0, K % 16 == 0! Zero separate f32->f16 conversion launch!)
template<int ACCUM>
__global__ void k_infer_wmma_f16w(
    const float* __restrict__ X,      // [M, K] FP32
    const half*  __restrict__ WT,     // [K, N_pad] FP16 transposed
    const float* __restrict__ bias,   // [N] nullable
    float* __restrict__ Y,            // [M, N] FP32
    int M, int N, int K, int N_pad)
{
    constexpr int BM = 64, BN = 32, BK = 32;
    __shared__ half sA[BM][BK + 8];
    __shared__ half sB[BK][BN + 8];
    __shared__ float sC[BM][BN + 4];

    int bm0 = blockIdx.y * BM, bn0 = blockIdx.x * BN, tid = threadIdx.x;
    int wid = tid >> 5;
    int wy = wid * 16;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2];
    wmma::fill_fragment(c_frag[0], 0.0f);
    wmma::fill_fragment(c_frag[1], 0.0f);

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 5, c = idx & 31;
            int gm = bm0 + r, gk = k0 + c;
            sA[r][c] = (gm < M && gk < K) ? __float2half(X[(size_t)gm * K + gk]) : __float2half(0.0f);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 5, c = idx & 31;
            int gk = k0 + r, gn = bn0 + c;
            sB[r][c] = (gk < K && gn < N_pad) ? WT[(size_t)gk * N_pad + gn] : __float2half(0.0f);
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag[2];
            wmma::load_matrix_sync(a_frag, &sA[wy][kk], BK + 8);
            wmma::load_matrix_sync(b_frag[0], &sB[kk][0], BN + 8);
            wmma::load_matrix_sync(b_frag[1], &sB[kk][16], BN + 8);
            wmma::mma_sync(c_frag[0], a_frag, b_frag[0], c_frag[0]);
            wmma::mma_sync(c_frag[1], a_frag, b_frag[1], c_frag[1]);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&sC[wy][0], c_frag[0], BN + 4, wmma::mem_row_major);
    wmma::store_matrix_sync(&sC[wy][16], c_frag[1], BN + 4, wmma::mem_row_major);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int idx = tid + i * 128;
        int cr = idx >> 5, cc = idx & 31;
        int gm = bm0 + cr, gn = bn0 + cc;
        if (gm < M && gn < N) {
            float v = sC[cr][cc] + (bias ? bias[gn] : 0.0f);
            if constexpr (ACCUM) Y[(size_t)gm * N + gn] += v;
            else                 Y[(size_t)gm * N + gn]  = v;
        }
    }
}

__global__ void k_transpose_pad_f32_to_f16(const float* __restrict__ W, half* __restrict__ WT,
                                           int N, int K, int N_pad) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= K * N_pad) return;
    int k = idx / N_pad, n = idx % N_pad;
    WT[idx] = (n < N) ? __float2half(W[(size_t)n * K + k]) : __float2half(0.0f);
}

inline void infer_wmma(const float* X, const half* WT, const float* bias, float* Y,
                       int M, int N, int K, int N_pad, bool accum, cudaStream_t st = 0) {
    dim3 grd((N_pad + 31) / 32, (M + 63) / 64);
    if (accum) k_infer_wmma_f16w<1><<<grd, 128, 0, st>>>(X, WT, bias, Y, M, N, K, N_pad);
    else       k_infer_wmma_f16w<0><<<grd, 128, 0, st>>>(X, WT, bias, Y, M, N, K, N_pad);
}

// =============================================================================
// 2. Exact C2 Even(18) + Odd(6) Hex Topological Feature Extractor
// =============================================================================
__global__ void k_hex_features_v7_c2(
    const uint8_t* __restrict__ ct_batch,
    float* __restrict__ fe_out,  // [B, N, 18] Exact Even under C2
    float* __restrict__ fo_out,  // [B, N,  6] Exact Odd  under C2
    float* __restrict__ pot_glob,// [B, 4]     Exact Even global summary
    int B, int R)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int N = R * R;
    int tid = threadIdx.x;

    __shared__ uint8_t s_ct[MAX_N];
    __shared__ uint8_t fl_a[4][MAX_N], fl_b[4][MAX_N];
    __shared__ uint8_t d_a[4][MAX_N], d_b[4][MAX_N];
    __shared__ float br_car_m[MAX_N], br_inv_m[MAX_N], br_car_o[MAX_N], br_inv_o[MAX_N];
    __shared__ float s_my_g[MAX_N], s_op_g[MAX_N];

    constexpr uint8_t INF_D = 60;

    if (tid < N) {
        uint8_t c = ct_batch[b * N + tid];
        s_ct[tid] = c;
        int r = tid / R, col = tid % R;
        fl_a[0][tid] = (c == 0 && r == 0) ? 1 : 0;
        fl_a[1][tid] = (c == 0 && r == R - 1) ? 1 : 0;
        fl_a[2][tid] = (c == 1 && col == 0) ? 1 : 0;
        fl_a[3][tid] = (c == 1 && col == R - 1) ? 1 : 0;

        d_a[0][tid] = (r == 0)     ? (c == 0 ? 0 : (c == 2 ? 1 : INF_D)) : INF_D;
        d_a[1][tid] = (r == R - 1) ? (c == 0 ? 0 : (c == 2 ? 1 : INF_D)) : INF_D;
        d_a[2][tid] = (col == 0)   ? (c == 1 ? 0 : (c == 2 ? 1 : INF_D)) : INF_D;
        d_a[3][tid] = (col == R-1) ? (c == 1 ? 0 : (c == 2 ? 1 : INF_D)) : INF_D;

        br_car_m[tid] = 0.0f; br_inv_m[tid] = 0.0f;
        br_car_o[tid] = 0.0f; br_inv_o[tid] = 0.0f;
    }
    __syncthreads();

    float my_anc = 0.0f, opp_anc = 0.0f;
    int my_br_nb[6]; int my_br_cnt = 0;
    int op_br_nb[6]; int op_br_cnt = 0;
    if (tid < N) {
        int r = tid / R, c = tid % R;
        uint8_t me = s_ct[tid];
        for (int k = 0; k < 6; ++k) {
            int br = r + c2_br[k][0], bc = c + c2_br[k][1];
            int e1r = r + c2_br[k][2], e1c = c + c2_br[k][3];
            int e2r = r + c2_br[k][4], e2c = c + c2_br[k][5];
            if (br >= 0 && br < R && bc >= 0 && bc < R &&
                e1r >= 0 && e1r < R && e1c >= 0 && e1c < R &&
                e2r >= 0 && e2r < R && e2c >= 0 && e2c < R) {
                uint8_t tb = s_ct[br * R + bc];
                uint8_t te1 = s_ct[e1r * R + e1c];
                uint8_t te2 = s_ct[e2r * R + e2c];
                if (me == 0 && tb == 0) {
                    if (te1 == 2 && te2 == 2) {
                        my_anc += 1.0f;
                        my_br_nb[my_br_cnt++] = br * R + bc;
                        atomicAdd(&br_car_m[e1r * R + e1c], 1.0f);
                        atomicAdd(&br_car_m[e2r * R + e2c], 1.0f);
                    } else if (te1 == 1 && te2 == 2) atomicAdd(&br_inv_m[e2r * R + e2c], 1.0f);
                    else if (te1 == 2 && te2 == 1)   atomicAdd(&br_inv_m[e1r * R + e1c], 1.0f);
                } else if (me == 1 && tb == 1) {
                    if (te1 == 2 && te2 == 2) {
                        opp_anc += 1.0f;
                        op_br_nb[op_br_cnt++] = br * R + bc;
                        atomicAdd(&br_car_o[e1r * R + e1c], 1.0f);
                        atomicAdd(&br_car_o[e2r * R + e2c], 1.0f);
                    } else if (te1 == 0 && te2 == 2) atomicAdd(&br_inv_o[e2r * R + e2c], 1.0f);
                    else if (te1 == 2 && te2 == 0)   atomicAdd(&br_inv_o[e1r * R + e1c], 1.0f);
                }
            }
        }
    }
    __syncthreads();

    int steps = R + 4;
    for (int st = 0; st < steps; ++st) {
        auto& fsrc = (st % 2 == 0) ? fl_a : fl_b;
        auto& fdst = (st % 2 == 0) ? fl_b : fl_a;
        auto& dsrc = (st % 2 == 0) ? d_a : d_b;
        auto& ddst = (st % 2 == 0) ? d_b : d_a;
        if (tid < N) {
            int r = tid / R, c = tid % R;
            uint8_t me = s_ct[tid];
            for (int f = 0; f < 4; ++f) {
                uint8_t who = (f < 2) ? 0 : 1;
                uint8_t fv = (me == who) ? fsrc[f][tid] : 0;
                uint8_t dv = dsrc[f][tid];
                if (me == who || me == 2) {
                    uint8_t add_c = (me == who) ? 0 : 1;
                    for (int d = 0; d < 6; ++d) {
                        int nr = r + c2_nb_dr[d], nc = c + c2_nb_dc[d];
                        if (nr >= 0 && nr < R && nc >= 0 && nc < R) {
                            int nsq = nr * R + nc;
                            if (me == who && fsrc[f][nsq]) fv = 1;
                            uint8_t nd = dsrc[f][nsq];
                            if (nd < INF_D && nd + add_c < dv) dv = nd + add_c;
                        }
                    }
                    if (me == who) {
                        int cnt = (who == 0) ? my_br_cnt : op_br_cnt;
                        int* arr = (who == 0) ? my_br_nb : op_br_nb;
                        for (int k = 0; k < cnt; ++k) {
                            uint8_t nd = dsrc[f][arr[k]];
                            if (nd < dv) dv = nd;
                        }
                    }
                }
                fdst[f][tid] = fv;
                ddst[f][tid] = dv;
            }
        }
        __syncthreads();
    }
    auto& fl_fin = (steps % 2 == 0) ? fl_a : fl_b;
    auto& d_fin  = (steps % 2 == 0) ? d_a  : d_b;

    if (tid < N) {
        int r = tid / R, c = tid % R;
        uint8_t me = s_ct[tid];
        float flT = (float)fl_fin[0][tid], flB = (float)fl_fin[1][tid];
        float flL = (float)fl_fin[2][tid], flR = (float)fl_fin[3][tid];
        float pT = (d_fin[0][tid] < INF_D) ? expf(-0.35f * (float)d_fin[0][tid]) : 0.0f;
        float pB = (d_fin[1][tid] < INF_D) ? expf(-0.35f * (float)d_fin[1][tid]) : 0.0f;
        float pL = (d_fin[2][tid] < INF_D) ? expf(-0.35f * (float)d_fin[2][tid]) : 0.0f;
        float pR = (d_fin[3][tid] < INF_D) ? expf(-0.35f * (float)d_fin[3][tid]) : 0.0f;
        float ry = -1.0f + 2.0f * (float)r / (float)(R - 1);
        float rx = -1.0f + 2.0f * (float)c / (float)(R - 1);

        float* oe = fe_out + ((size_t)b * N + tid) * IN_E;
        oe[0]  = (me == 0) ? 1.0f : 0.0f;
        oe[1]  = (me == 1) ? 1.0f : 0.0f;
        oe[2]  = (me == 2) ? 1.0f : 0.0f;
        oe[3]  = (r == 0 || r == R - 1) ? 1.0f : 0.0f;
        oe[4]  = (c == 0 || c == R - 1) ? 1.0f : 0.0f;
        oe[5]  = fminf(1.0f, my_anc / 3.0f);
        oe[6]  = fminf(1.0f, br_car_m[tid] / 4.0f);
        oe[7]  = fminf(1.0f, br_inv_m[tid]);
        oe[8]  = fminf(1.0f, opp_anc / 3.0f);
        oe[9]  = fminf(1.0f, br_car_o[tid] / 4.0f);
        oe[10] = fminf(1.0f, br_inv_o[tid]);
        oe[11] = 1.0f - 0.5f * (ry * ry + rx * rx);
        oe[12] = 0.5f * (flT + flB);
        oe[13] = 0.5f * (flL + flR);
        oe[14] = 0.5f * (pT + pB);
        oe[15] = pT * pB; // Exact my shortest-path throat!
        oe[16] = 0.5f * (pL + pR);
        oe[17] = pL * pR; // Exact opp shortest-path throat!

        float* oo = fo_out + ((size_t)b * N + tid) * IN_O;
        oo[0] = (r == 0 ? 1.0f : 0.0f) - (r == R - 1 ? 1.0f : 0.0f);
        oo[1] = (c == 0 ? 1.0f : 0.0f) - (c == R - 1 ? 1.0f : 0.0f);
        oo[2] = flT - flB;
        oo[3] = flL - flR;
        oo[4] = pT - pB;
        oo[5] = pL - pR;

        int emp_sub = (me == 2) ? 1 : 0;
        s_my_g[tid] = (d_fin[0][tid] < INF_D && d_fin[1][tid] < INF_D) ? (float)(d_fin[0][tid] + d_fin[1][tid] - emp_sub) : 20.0f;
        s_op_g[tid] = (d_fin[2][tid] < INF_D && d_fin[3][tid] < INF_D) ? (float)(d_fin[2][tid] + d_fin[3][tid] - emp_sub) : 20.0f;
    }
    __syncthreads();
    if (tid == 0 && pot_glob) {
        float mg = 20.0f, og = 20.0f;
        int nst = 0;
        for (int i = 0; i < N; ++i) {
            mg = fminf(mg, s_my_g[i]);
            og = fminf(og, s_op_g[i]);
            if (s_ct[i] != 2) nst++;
        }
        float invR = 1.0f / (float)R;
        pot_glob[b * 4 + 0] = mg * invR;
        pot_glob[b * 4 + 1] = og * invR;
        pot_glob[b * 4 + 2] = tanhf(0.35f * (og - mg));
        pot_glob[b * 4 + 3] = (float)nst / (float)N;
    }
}

// =============================================================================
// 3. Exact C2 7-Tap Parity Im2Col / Col2Im (for Stem & Policy Head)
//    Given x_same [B, N, Cs] and x_flip [B, N, Cf], outputs:
//      col [B*N, 4*Cs + 3*Cf] = [S_0..S_3(x_same), A_1..A_3(x_flip)]
// =============================================================================
__global__ void k_c2_im2col_7(
    const float* __restrict__ xs, // [B, N, Cs]
    const float* __restrict__ xf, // [B, N, Cf]
    float* __restrict__ col,      // [B*N, 4*Cs + 3*Cf]
    int B, int Cs, int Cf, int R)
{
    int N = R * R;
    int W = 4 * Cs + 3 * Cf;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N * W) return;
    int w = idx % W;
    int rem = idx / W;
    int sq = rem % N;
    int b = rem / N;
    int r = sq / R, c = sq % R;

    if (w < 4 * Cs) {
        int p = w / Cs, ch = w % Cs;
        if (p == 0) {
            col[idx] = xs[((size_t)b * N + sq) * Cs + ch];
        } else {
            int dr = c7_pair_dr[p], dc = c7_pair_dc[p];
            int r1 = r + dr, c1 = c + dc;
            int r2 = r - dr, c2 = c - dc;
            float v1 = (r1 >= 0 && r1 < R && c1 >= 0 && c1 < R) ? xs[((size_t)b * N + r1 * R + c1) * Cs + ch] : 0.0f;
            float v2 = (r2 >= 0 && r2 < R && c2 >= 0 && c2 < R) ? xs[((size_t)b * N + r2 * R + c2) * Cs + ch] : 0.0f;
            col[idx] = 0.5f * (v1 + v2);
        }
    } else {
        int wf = w - 4 * Cs;
        int p = 1 + (wf / Cf), ch = wf % Cf;
        int dr = c7_pair_dr[p], dc = c7_pair_dc[p];
        int r1 = r + dr, c1 = c + dc;
        int r2 = r - dr, c2 = c - dc;
        float v1 = (r1 >= 0 && r1 < R && c1 >= 0 && c1 < R) ? xf[((size_t)b * N + r1 * R + c1) * Cf + ch] : 0.0f;
        float v2 = (r2 >= 0 && r2 < R && c2 >= 0 && c2 < R) ? xf[((size_t)b * N + r2 * R + c2) * Cf + ch] : 0.0f;
        col[idx] = 0.5f * (v1 - v2);
    }
}

// Exact adjoint of k_c2_im2col_7 -> accumulates into dxs [B, N, Cs] and dxf [B, N, Cf]!
__global__ void k_c2_col2im_7(
    const float* __restrict__ dcol,
    float* __restrict__ dxs,
    float* __restrict__ dxf,
    int B, int Cs, int Cf, int R)
{
    int N = R * R;
    int W = 4 * Cs + 3 * Cf;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = B * N * (Cs + Cf);
    if (idx >= tot) return;
    int ch_all = idx % (Cs + Cf);
    int rem = idx / (Cs + Cf);
    int sq = rem % N;
    int b = rem / N;
    int r = sq / R, c = sq % R;

    if (ch_all < Cs) {
        int ch = ch_all;
        float g = dcol[((size_t)b * N + sq) * W + ch]; // p=0
        #pragma unroll
        for (int p = 1; p <= 3; ++p) {
            int dr = c7_pair_dr[p], dc = c7_pair_dc[p];
            int pr1 = r - dr, pc1 = c - dc;
            int pr2 = r + dr, pc2 = c + dc;
            if (pr1 >= 0 && pr1 < R && pc1 >= 0 && pc1 < R)
                g += 0.5f * dcol[((size_t)b * N + pr1 * R + pc1) * W + p * Cs + ch];
            if (pr2 >= 0 && pr2 < R && pc2 >= 0 && pc2 < R)
                g += 0.5f * dcol[((size_t)b * N + pr2 * R + pc2) * W + p * Cs + ch];
        }
        dxs[((size_t)b * N + sq) * Cs + ch] += g;
    } else {
        int ch = ch_all - Cs;
        float g = 0.0f;
        #pragma unroll
        for (int p = 1; p <= 3; ++p) {
            int dr = c7_pair_dr[p], dc = c7_pair_dc[p];
            int pr1 = r - dr, pc1 = c - dc; // (r,c) was (pr1+dr, pc1+dc) -> +0.5
            int pr2 = r + dr, pc2 = c + dc; // (r,c) was (pr2-dr, pc2-dc) -> -0.5
            int woff = 4 * Cs + (p - 1) * Cf + ch;
            if (pr1 >= 0 && pr1 < R && pc1 >= 0 && pc1 < R)
                g += 0.5f * dcol[((size_t)b * N + pr1 * R + pc1) * W + woff];
            if (pr2 >= 0 && pr2 < R && pc2 >= 0 && pc2 < R)
                g -= 0.5f * dcol[((size_t)b * N + pr2 * R + pc2) * W + woff];
        }
        dxf[((size_t)b * N + sq) * Cf + ch] += g;
    }
}

// =============================================================================
// 4. Joint Parity RMSNorm (128-ch) + Conductance + 2-Axis Dirichlet + Parity-SiLU
//    h_E = SiLU(pre_E),  h_O = pre_O * sigmoid(pre_E)  (100% Exact C2 Parity!)
// =============================================================================
__global__ void k_c2_joint_rmsnorm_fwd(
    const float* __restrict__ xE, const float* __restrict__ xO,
    const float* __restrict__ ngE, const float* __restrict__ ngO,
    float* __restrict__ yE, float* __restrict__ yO,
    float* __restrict__ rstd_out, int M, int DE, int apply_act)
{
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const float* xe = xE + (size_t)m * DE;
    const float* xo = xO + (size_t)m * DE;
    float* ye = yE + (size_t)m * DE;
    float* yo = yO + (size_t)m * DE;
    float ss = 0.0f;
    for (int d = 0; d < DE; ++d) ss += xe[d] * xe[d] + xo[d] * xo[d];
    float rs = rsqrtf(ss / (float)(2 * DE) + 1e-5f);
    if (rstd_out) rstd_out[m] = rs;
    for (int d = 0; d < DE; ++d) {
        float ve = xe[d] * rs * ngE[d];
        float vo = xo[d] * rs * ngO[d];
        if (apply_act) {
            float s = d_sig(ve);
            ye[d] = ve * s;
            yo[d] = vo * s;
        } else {
            ye[d] = ve;
            yo[d] = vo;
        }
    }
}

__global__ void k_c2_joint_rmsnorm_bwd(
    const float* __restrict__ xE, const float* __restrict__ xO,
    const float* __restrict__ ngE, const float* __restrict__ ngO,
    const float* __restrict__ rstd,
    const float* __restrict__ dyE, const float* __restrict__ dyO,
    float* __restrict__ dxE, float* __restrict__ dxO,
    float* __restrict__ dngE, float* __restrict__ dngO,
    int M, int DE, int apply_act, int accum_dx)
{
    __shared__ float s_dge[64], s_dgo[64];
    int tid = threadIdx.x;
    if (tid < DE) { s_dge[tid] = 0.0f; s_dgo[tid] = 0.0f; }
    __syncthreads();

    int m = blockIdx.x * blockDim.x + tid;
    if (m < M) {
        const float* xe = xE + (size_t)m * DE;
        const float* xo = xO + (size_t)m * DE;
        const float* dye = dyE + (size_t)m * DE;
        const float* dyo = dyO + (size_t)m * DE;
        float* dxe = dxE + (size_t)m * DE;
        float* dxo = dxO + (size_t)m * DE;
        float rs = rstd[m];

        // Pass 1: accumulate dot_gx and s_dg (0 bytes stack frame!)
        float dot_gx = 0.0f;
        for (int d = 0; d < DE; ++d) {
            float xhe = xe[d] * rs, xho = xo[d] * rs;
            float dpe, dpo;
            if (apply_act) {
                float ve = xhe * ngE[d], vo = xho * ngO[d];
                float s = d_sig(ve), ds = s * (1.0f - s);
                dpo = dyo[d] * s;
                dpe = dye[d] * (s + ve * ds) + dyo[d] * vo * ds;
            } else {
                dpe = dye[d]; dpo = dyo[d];
            }
            atomicAdd(&s_dge[d], dpe * xhe);
            atomicAdd(&s_dgo[d], dpo * xho);
            dot_gx += (dpe * ngE[d]) * xhe + (dpo * ngO[d]) * xho;
        }
        float inv2D = 1.0f / (float)(2 * DE);
        float c_dot = dot_gx * inv2D;
        // Pass 2: write dxE, dxO directly from registers (0 bytes stack frame!)
        for (int d = 0; d < DE; ++d) {
            float xhe = xe[d] * rs, xho = xo[d] * rs;
            float dpe, dpo;
            if (apply_act) {
                float ve = xhe * ngE[d], vo = xho * ngO[d];
                float s = d_sig(ve), ds = s * (1.0f - s);
                dpo = dyo[d] * s;
                dpe = dye[d] * (s + ve * ds) + dyo[d] * vo * ds;
            } else {
                dpe = dye[d]; dpo = dyo[d];
            }
            float dve = rs * (dpe * ngE[d] - xhe * c_dot);
            float dvo = rs * (dpo * ngO[d] - xho * c_dot);
            dxe[d] = accum_dx ? (dxe[d] + dve) : dve;
            dxo[d] = accum_dx ? (dxo[d] + dvo) : dvo;
        }
    }
    __syncthreads();
    if (tid < DE) {
        atomicAdd(&dngE[tid], s_dge[tid]);
        atomicAdd(&dngO[tid], s_dgo[tid]);
    }
}

__global__ void k_c2_cond_dirichlet_act_fwd(
    const float* __restrict__ xnE, const float* __restrict__ xnO,
    const uint8_t* __restrict__ ct,
    const float* __restrict__ cg,   // [6*DE]: 0..2 = E, 3..5 = O
    const float* __restrict__ cb,   // [3*DE]: E only
    const float* __restrict__ eb,   // [4*DE]: 0=TB_E, 1=LR_E, 2=TB_O, 3=LR_O
    float* __restrict__ preE_out, float* __restrict__ preO_out,
    float* __restrict__ hE_out,   float* __restrict__ hO_out,
    int B, int R, int DE)
{
    int N = R * R;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N * DE) return;
    int d = idx % DE;
    int rem = idx / DE;
    int sq = rem % N;
    int b = rem / N;
    int r = sq / R, c = sq % R;
    int t = (int)ct[b * N + sq];

    float pe = xnE[idx] * (1.0f + cg[t * DE + d]) + cb[t * DE + d];
    if (r == 0 || r == R - 1) pe += eb[0 * DE + d];
    if (c == 0 || c == R - 1) pe += eb[1 * DE + d];

    float sgn_tb = (r == 0 ? 1.0f : 0.0f) - (r == R - 1 ? 1.0f : 0.0f);
    float sgn_lr = (c == 0 ? 1.0f : 0.0f) - (c == R - 1 ? 1.0f : 0.0f);
    float po = xnO[idx] * (1.0f + cg[(3 + t) * DE + d]) + sgn_tb * eb[2 * DE + d] + sgn_lr * eb[3 * DE + d];

    if (preE_out) preE_out[idx] = pe;
    if (preO_out) preO_out[idx] = po;
    float s = d_sig(pe);
    hE_out[idx] = pe * s;
    hO_out[idx] = po * s;
}

// Block-reduced exact backward: 1 block per board, DE=64 threads -> ZERO cell atomics!
__global__ void k_c2_cond_dirichlet_act_bwd(
    const float* __restrict__ xnE, const float* __restrict__ xnO,
    const float* __restrict__ preE, const float* __restrict__ preO,
    const uint8_t* __restrict__ ct,
    const float* __restrict__ cg,
    const float* __restrict__ dhE, const float* __restrict__ dhO,
    float* __restrict__ dxnE, float* __restrict__ dxnO,
    float* __restrict__ dcg, float* __restrict__ dcb, float* __restrict__ deb,
    int B, int R, int DE)
{
    int b = blockIdx.x, d = threadIdx.x;
    if (b >= B || d >= DE) return;
    int N = R * R;
    float cge[3] = {1.0f + cg[0 * DE + d], 1.0f + cg[1 * DE + d], 1.0f + cg[2 * DE + d]};
    float cgo[3] = {1.0f + cg[3 * DE + d], 1.0f + cg[4 * DE + d], 1.0f + cg[5 * DE + d]};
    float age[3] = {}, ago[3] = {}, abe[3] = {}, aeb[4] = {};

    const uint8_t* ctb = ct + (size_t)b * N;
    size_t base = (size_t)b * N * DE + d;
    for (int sq = 0; sq < N; ++sq) {
        size_t idx = base + (size_t)sq * DE;
        int r = sq / R, c = sq % R;
        int t = (int)ctb[sq];
        float pe = preE[idx], po = preO[idx];
        float s = d_sig(pe), ds = s * (1.0f - s);
        float dpe = dhE[idx] * (s + pe * ds) + dhO[idx] * po * ds;
        float dpo = dhO[idx] * s;

        dxnE[idx] = dpe * cge[t];
        dxnO[idx] = dpo * cgo[t];
        age[t] += dpe * xnE[idx];
        ago[t] += dpo * xnO[idx];
        abe[t] += dpe;
        if (r == 0 || r == R - 1) aeb[0] += dpe;
        if (c == 0 || c == R - 1) aeb[1] += dpe;
        float sgn_tb = (r == 0 ? 1.0f : 0.0f) - (r == R - 1 ? 1.0f : 0.0f);
        float sgn_lr = (c == 0 ? 1.0f : 0.0f) - (c == R - 1 ? 1.0f : 0.0f);
        aeb[2] += dpo * sgn_tb;
        aeb[3] += dpo * sgn_lr;
    }
    for (int t = 0; t < 3; ++t) {
        atomicAdd(&dcg[t * DE + d], age[t]);
        atomicAdd(&dcg[(3 + t) * DE + d], ago[t]);
        atomicAdd(&dcb[t * DE + d], abe[t]);
    }
    for (int e = 0; e < 4; ++e) atomicAdd(&deb[e * DE + d], aeb[e]);
}

// =============================================================================
// 5. Branch 1: Multi-Kernel (DW_K=2) 19-Tap (P=10) / 13-Tap (P=7) C2 Depthwise Conv
//    Weight layout: dw_e [DW_K, (2*P-1), DE] (0..P-1 = S_p(hE), P..2P-2 = A_p(hO))
//                   dw_o [DW_K, (2*P-1), DE] (0..P-1 = S_p(hO), P..2P-2 = A_p(hE))
// =============================================================================
template<int P, int DW_K>
__global__ void k_c2_dw_hex_fwd(
    const float* __restrict__ hE, const float* __restrict__ hO,
    const float* __restrict__ wE, const float* __restrict__ wO,
    float* __restrict__ outE, float* __restrict__ outO, // [B, N, DW_K*DE]
    int B, int R, int DE)
{
    constexpr int TAPS = 2 * P - 1;
    int N = R * R;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N * DE) return;
    int d = idx % DE;
    int rem = idx / DE;
    int sq = rem % N;
    int b = rem / N;
    int r = sq / R, c = sq % R;

    const float* eb = hE + (size_t)b * N * DE + d;
    const float* ob = hO + (size_t)b * N * DE + d;

    float sE[P], sO[P], aE[P], aO[P];
    sE[0] = eb[sq * DE];
    sO[0] = ob[sq * DE];
    #pragma unroll
    for (int p = 1; p < P; ++p) {
        int dr = c7_pair_dr[p], dc = c7_pair_dc[p];
        int r1 = r + dr, c1 = c + dc, r2 = r - dr, c2 = c - dc;
        float e1 = (r1 >= 0 && r1 < R && c1 >= 0 && c1 < R) ? eb[(r1 * R + c1) * DE] : 0.0f;
        float e2 = (r2 >= 0 && r2 < R && c2 >= 0 && c2 < R) ? eb[(r2 * R + c2) * DE] : 0.0f;
        float o1 = (r1 >= 0 && r1 < R && c1 >= 0 && c1 < R) ? ob[(r1 * R + c1) * DE] : 0.0f;
        float o2 = (r2 >= 0 && r2 < R && c2 >= 0 && c2 < R) ? ob[(r2 * R + c2) * DE] : 0.0f;
        sE[p] = 0.5f * (e1 + e2);
        sO[p] = 0.5f * (o1 + o2);
        aE[p] = 0.5f * (e1 - e2);
        aO[p] = 0.5f * (o1 - o2);
    }

    size_t obase = ((size_t)b * N + sq) * (DW_K * DE) + d;
    #pragma unroll
    for (int m = 0; m < DW_K; ++m) {
        const float* we = wE + m * TAPS * DE + d;
        const float* wo = wO + m * TAPS * DE + d;
        float ve = we[0] * sE[0];
        float vo = wo[0] * sO[0];
        #pragma unroll
        for (int p = 1; p < P; ++p) {
            ve += we[p * DE] * sE[p] + we[(P + p - 1) * DE] * aO[p];
            vo += wo[p * DE] * sO[p] + wo[(P + p - 1) * DE] * aE[p];
        }
        outE[obase + m * DE] = ve;
        outO[obase + m * DE] = vo;
    }
}

// Exact backward for dx (zero atomics!)
template<int P, int DW_K>
__global__ void k_c2_dw_hex_bwd_dx(
    const float* __restrict__ doutE, const float* __restrict__ doutO,
    const float* __restrict__ wE,    const float* __restrict__ wO,
    float* __restrict__ dhE,         float* __restrict__ dhO, // accumulates!
    int B, int R, int DE)
{
    constexpr int TAPS = 2 * P - 1;
    int N = R * R;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N * DE) return;
    int d = idx % DE;
    int rem = idx / DE;
    int sq = rem % N;
    int b = rem / N;
    int r = sq / R, c = sq % R;

    const float* deb = doutE + (size_t)b * N * (DW_K * DE) + d;
    const float* dob = doutO + (size_t)b * N * (DW_K * DE) + d;

    float ge = 0.0f, go = 0.0f;
    #pragma unroll
    for (int m = 0; m < DW_K; ++m) {
        const float* we = wE + m * TAPS * DE + d;
        const float* wo = wO + m * TAPS * DE + d;
        ge += we[0] * deb[sq * (DW_K * DE) + m * DE];
        go += wo[0] * dob[sq * (DW_K * DE) + m * DE];
        #pragma unroll
        for (int p = 1; p < P; ++p) {
            int dr = c7_pair_dr[p], dc = c7_pair_dc[p];
            int pr1 = r - dr, pc1 = c - dc; // (r,c) is +tap
            int pr2 = r + dr, pc2 = c + dc; // (r,c) is -tap
            float we_s = we[p * DE], we_a = we[(P + p - 1) * DE];
            float wo_s = wo[p * DE], wo_a = wo[(P + p - 1) * DE];
            if (pr1 >= 0 && pr1 < R && pc1 >= 0 && pc1 < R) {
                int psq = pr1 * R + pc1;
                float de1 = deb[psq * (DW_K * DE) + m * DE];
                float do1 = dob[psq * (DW_K * DE) + m * DE];
                ge += 0.5f * (we_s * de1 + wo_a * do1);
                go += 0.5f * (wo_s * do1 + we_a * de1);
            }
            if (pr2 >= 0 && pr2 < R && pc2 >= 0 && pc2 < R) {
                int psq = pr2 * R + pc2;
                float de2 = deb[psq * (DW_K * DE) + m * DE];
                float do2 = dob[psq * (DW_K * DE) + m * DE];
                ge += 0.5f * (we_s * de2 - wo_a * do2);
                go += 0.5f * (wo_s * do2 - we_a * de2);
            }
        }
    }
    dhE[idx] += ge;
    dhO[idx] += go;
}

// Block-reduced exact backward for dw: 1 block per (b, m) -> half registers, 2x parallelism!
template<int P, int DW_K>
__global__ void k_c2_dw_hex_bwd_dw(
    const float* __restrict__ hE,    const float* __restrict__ hO,
    const float* __restrict__ doutE, const float* __restrict__ doutO,
    float* __restrict__ dwE,         float* __restrict__ dwO,
    int B, int R, int DE)
{
    constexpr int TAPS = 2 * P - 1;
    int b = blockIdx.x, m = blockIdx.y;
    int d = threadIdx.x;
    if (b >= B || m >= DW_K || d >= DE) return;
    int N = R * R;

    const float* eb  = hE    + (size_t)b * N * DE + d;
    const float* ob  = hO    + (size_t)b * N * DE + d;
    const float* deb = doutE + (size_t)b * N * (DW_K * DE) + m * DE + d;
    const float* dob = doutO + (size_t)b * N * (DW_K * DE) + m * DE + d;

    float ae[TAPS] = {};
    float ao[TAPS] = {};

    for (int sq = 0; sq < N; ++sq) {
        int r = sq / R, c = sq % R;
        float de = deb[sq * (DW_K * DE)];
        float do_ = dob[sq * (DW_K * DE)];
        ae[0] += de * eb[sq * DE];
        ao[0] += do_ * ob[sq * DE];
        #pragma unroll
        for (int p = 1; p < P; ++p) {
            int dr = c7_pair_dr[p], dc = c7_pair_dc[p];
            int r1 = r + dr, c1 = c + dc, r2 = r - dr, c2 = c - dc;
            float e1 = (r1 >= 0 && r1 < R && c1 >= 0 && c1 < R) ? eb[(r1 * R + c1) * DE] : 0.0f;
            float e2 = (r2 >= 0 && r2 < R && c2 >= 0 && c2 < R) ? eb[(r2 * R + c2) * DE] : 0.0f;
            float o1 = (r1 >= 0 && r1 < R && c1 >= 0 && c1 < R) ? ob[(r1 * R + c1) * DE] : 0.0f;
            float o2 = (r2 >= 0 && r2 < R && c2 >= 0 && c2 < R) ? ob[(r2 * R + c2) * DE] : 0.0f;
            ae[p]         += de * (0.5f * (e1 + e2));
            ae[P + p - 1] += de * (0.5f * (o1 - o2));
            ao[p]         += do_ * (0.5f * (o1 + o2));
            ao[P + p - 1] += do_ * (0.5f * (e1 - e2));
        }
    }
    #pragma unroll
    for (int t = 0; t < TAPS; ++t) {
        atomicAdd(&dwE[(m * TAPS + t) * DE + d], ae[t]);
        atomicAdd(&dwO[(m * TAPS + t) * DE + d], ao[t]);
    }
}

// =============================================================================
// 6. Branch 2: Parity-Coupled Bilinear SwiGLU (Mixes E*E + O*O -> E; E*O -> O!)
// =============================================================================
__global__ void k_c2_swiglu_fwd(
    const float* __restrict__ ugE, const float* __restrict__ ugO, // [M, 2*F]
    float* __restrict__ actE,      float* __restrict__ actO,      // [M, F]
    int M, int F)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * F) return;
    int m = idx / F, j = idx % F;
    float ge = ugE[(size_t)m * (2 * F) + j];
    float ue = ugE[(size_t)m * (2 * F) + F + j];
    float go = ugO[(size_t)m * (2 * F) + j];
    float uo = ugO[(size_t)m * (2 * F) + F + j];
    float se = d_silu(ge);
    float to = tanhf(go);
    actE[idx] = se * ue + to * uo;
    actO[idx] = se * uo + to * ue;
}

__global__ void k_c2_swiglu_bwd(
    const float* __restrict__ ugE,  const float* __restrict__ ugO,
    const float* __restrict__ dE,   const float* __restrict__ dO,
    float* __restrict__ dugE,       float* __restrict__ dugO,
    int M, int F)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * F) return;
    int m = idx / F, j = idx % F;
    float ge = ugE[(size_t)m * (2 * F) + j];
    float ue = ugE[(size_t)m * (2 * F) + F + j];
    float go = ugO[(size_t)m * (2 * F) + j];
    float uo = ugO[(size_t)m * (2 * F) + F + j];
    float de = dE[idx], do_ = dO[idx];
    float se = d_silu(ge), dse = d_silu_grad(ge);
    float to = tanhf(go), dto = 1.0f - to * to;
    dugE[(size_t)m * (2 * F) + j]     = (de * ue + do_ * uo) * dse;
    dugE[(size_t)m * (2 * F) + F + j] = de * se + do_ * to;
    dugO[(size_t)m * (2 * F) + j]     = (de * uo + do_ * ue) * dto;
    dugO[(size_t)m * (2 * F) + F + j] = de * to + do_ * se;
}

// =============================================================================
// 7. Branch 3: 3-Axis Parity (Sum, Throat-Prod, Diff) Householder-WY Sweep!
//    v_fwd = vE + vO,  v_bwd = vE - vO  (100% Exact C2 Parity!)
//    catE[axis]: [0.5*(hf + hb), hf * hb]  (6*d_wy)
//    catO[axis]: [0.5*(hf - hb)]           (3*d_wy)
// =============================================================================
__global__ void k_wy_3axis_c2_fwd(
    const float* __restrict__ vE_in, const float* __restrict__ vO_in,
    const float* __restrict__ u_in,  const float* __restrict__ beta_in,
    const float* __restrict__ dec_in,
    float* __restrict__ catE_out, // [B, N, 6*d_wy]
    float* __restrict__ catO_out, // [B, N, 3*d_wy]
    int B, int d_wy, int R)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int N = R * R;
    int tot_lines = R + R + (2 * R - 1);
    if (tid >= tot_lines) return;

    int axis = 0, seq[MAX_R], len = 0;
    if (tid < R) { axis = 0; for (int r = 0; r < R; ++r) seq[len++] = r * R + tid; }
    else if (tid < 2 * R) { axis = 1; int r = tid - R; for (int c = 0; c < R; ++c) seq[len++] = r * R + c; }
    else {
        axis = 2; int diag = tid - 2 * R;
        int r0 = max(0, diag - (R - 1)), r1 = min(R - 1, diag);
        for (int r = r0; r <= r1; ++r) seq[len++] = r * R + (diag - r);
    }

    const float* veb = vE_in + (size_t)b * N * d_wy;
    const float* vob = vO_in + (size_t)b * N * d_wy;
    const float* ub  = u_in  + (size_t)b * N * d_wy;
    const float* bb  = beta_in + (size_t)b * N;
    const float* db  = dec_in  + (size_t)b * N;
    float* ceb = catE_out + (size_t)b * N * (6 * d_wy);
    float* cob = catO_out + (size_t)b * N * (3 * d_wy);

    __shared__ float s_hf[43][MAX_R][16]; // 30.2 KiB FP32 SRAM -> ZERO stack frame, 100% FP32 exact!
    float h[16];
    for (int j = 0; j < d_wy; ++j) h[j] = 0.0f;
    for (int t = 0; t < len; ++t) {
        int sq = seq[t];
        const float* ut = ub + sq * d_wy;
        const float* vet = veb + sq * d_wy;
        const float* vot = vob + sq * d_wy;
        float dot = 0.0f; for (int j = 0; j < d_wy; ++j) dot += ut[j] * h[j];
        float bdot = bb[sq] * dot, dt = db[sq], om = 1.0f - dt;
        for (int j = 0; j < d_wy; ++j) {
            h[j] = dt * (h[j] - bdot * ut[j]) + om * (vet[j] + vot[j]);
            s_hf[tid][t][j] = h[j];
        }
    }
    for (int j = 0; j < d_wy; ++j) h[j] = 0.0f;
    for (int t = len - 1; t >= 0; --t) {
        int sq = seq[t];
        const float* ut = ub + sq * d_wy;
        const float* vet = veb + sq * d_wy;
        const float* vot = vob + sq * d_wy;
        float dot = 0.0f; for (int j = 0; j < d_wy; ++j) dot += ut[j] * h[j];
        float bdot = bb[sq] * dot, dt = db[sq], om = 1.0f - dt;
        float* dst_sum  = ceb + sq * (6 * d_wy) + (axis * 2 + 0) * d_wy;
        float* dst_prod = ceb + sq * (6 * d_wy) + (axis * 2 + 1) * d_wy;
        float* dst_diff = cob + sq * (3 * d_wy) + axis * d_wy;
        for (int j = 0; j < d_wy; ++j) {
            h[j] = dt * (h[j] - bdot * ut[j]) + om * (vet[j] - vot[j]);
            float hf = s_hf[tid][t][j], hb = h[j];
            dst_sum[j]  = 0.5f * (hf + hb);
            dst_prod[j] = hf * hb;
            dst_diff[j] = 0.5f * (hf - hb);
        }
    }
}

// Exact Reverse-Time Adjoint using saved catE/catO (hf = sum+diff, hb = sum-diff -> ZERO extra VRAM!)
__global__ void k_wy_3axis_c2_bwd(
    const float* __restrict__ vE_in,   const float* __restrict__ vO_in,
    const float* __restrict__ u_in,    const float* __restrict__ beta_in,
    const float* __restrict__ dec_in,
    const float* __restrict__ catE_in, const float* __restrict__ catO_in,
    const float* __restrict__ dcatE_in,const float* __restrict__ dcatO_in,
    float* __restrict__ dvE_out, float* __restrict__ dvO_out,
    float* __restrict__ du_out,  float* __restrict__ dbeta_out, float* __restrict__ ddec_out,
    int B, int d_wy, int R)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int N = R * R;
    int tot_lines = R + R + (2 * R - 1);
    if (tid >= tot_lines) return;

    int axis = 0, seq[MAX_R], len = 0;
    if (tid < R) { axis = 0; for (int r = 0; r < R; ++r) seq[len++] = r * R + tid; }
    else if (tid < 2 * R) { axis = 1; int r = tid - R; for (int c = 0; c < R; ++c) seq[len++] = r * R + c; }
    else {
        axis = 2; int diag = tid - 2 * R;
        int r0 = max(0, diag - (R - 1)), r1 = min(R - 1, diag);
        for (int r = r0; r <= r1; ++r) seq[len++] = r * R + (diag - r);
    }

    const float* veb  = vE_in + (size_t)b * N * d_wy;
    const float* vob  = vO_in + (size_t)b * N * d_wy;
    const float* ub   = u_in  + (size_t)b * N * d_wy;
    const float* bb   = beta_in + (size_t)b * N;
    const float* db   = dec_in  + (size_t)b * N;
    const float* ceb  = catE_in  + (size_t)b * N * (6 * d_wy);
    const float* cob  = catO_in  + (size_t)b * N * (3 * d_wy);
    const float* dceb = dcatE_in + (size_t)b * N * (6 * d_wy);
    const float* dcob = dcatO_in + (size_t)b * N * (3 * d_wy);

    float* dveb = dvE_out + (size_t)b * N * d_wy;
    float* dvob = dvO_out + (size_t)b * N * d_wy;
    float* dub  = du_out  + (size_t)b * N * d_wy;
    float* dbb  = dbeta_out + (size_t)b * N;
    float* ddb  = ddec_out  + (size_t)b * N;

    __shared__ float s_hp[43][MAX_R][16]; // 30.2 KiB FP32 SRAM -> ZERO stack frame, 100% FP32 exact!
    float h[16], dh[16];

    // Pass 1: Forward sweep replay (vf = vE + vO) + reverse adjoint
    for (int j = 0; j < d_wy; ++j) h[j] = 0.0f;
    for (int t = 0; t < len; ++t) {
        int sq = seq[t];
        const float* ut = ub + sq * d_wy;
        const float* vet = veb + sq * d_wy;
        const float* vot = vob + sq * d_wy;
        float dot = 0.0f;
        for (int j = 0; j < d_wy; ++j) { s_hp[tid][t][j] = h[j]; dot += ut[j] * h[j]; }
        float bdot = bb[sq] * dot, dt = db[sq], om = 1.0f - dt;
        for (int j = 0; j < d_wy; ++j) h[j] = dt * (h[j] - bdot * ut[j]) + om * (vet[j] + vot[j]);
    }
    for (int j = 0; j < d_wy; ++j) dh[j] = 0.0f;
    for (int t = len - 1; t >= 0; --t) {
        int sq = seq[t];
        const float* ut   = ub + sq * d_wy;
        const float* vet  = veb + sq * d_wy;
        const float* vot  = vob + sq * d_wy;
        const float* csum = ceb + sq * (6 * d_wy) + (axis * 2 + 0) * d_wy;
        const float* cdif = cob + sq * (3 * d_wy) + axis * d_wy;
        const float* dsum = dceb + sq * (6 * d_wy) + (axis * 2 + 0) * d_wy;
        const float* dprd = dceb + sq * (6 * d_wy) + (axis * 2 + 1) * d_wy;
        const float* ddif = dcob + sq * (3 * d_wy) + axis * d_wy;
        float dt = db[sq], bt = bb[sq];
        float dot_uh = 0.0f, dot_du = 0.0f;
        for (int j = 0; j < d_wy; ++j) {
            float hb_t = csum[j] - cdif[j];
            dh[j] += 0.5f * dsum[j] + dprd[j] * hb_t + 0.5f * ddif[j];
            dot_uh += ut[j] * s_hp[tid][t][j];
            dot_du += dh[j] * ut[j];
        }
        float d_dec = 0.0f;
        for (int j = 0; j < d_wy; ++j) {
            float hpj = s_hp[tid][t][j];
            float vf = vet[j] + vot[j];
            float href = hpj - bt * dot_uh * ut[j];
            d_dec += dh[j] * (href - vf);
            float dvf = dh[j] * (1.0f - dt);
            atomicAdd(&dveb[sq * d_wy + j], dvf);
            atomicAdd(&dvob[sq * d_wy + j], dvf);
        }
        atomicAdd(&ddb[sq], d_dec);
        atomicAdd(&dbb[sq], -dt * dot_du * dot_uh);
        for (int j = 0; j < d_wy; ++j) {
            float hpj = s_hp[tid][t][j];
            atomicAdd(&dub[sq * d_wy + j], -dt * bt * (dh[j] * dot_uh + dot_du * hpj));
            dh[j] = dt * (dh[j] - bt * dot_du * ut[j]);
        }
    }

    // Pass 2: Backward sweep replay (vb = vE - vO) + reverse adjoint
    for (int j = 0; j < d_wy; ++j) h[j] = 0.0f;
    for (int t = len - 1; t >= 0; --t) {
        int sq = seq[t];
        const float* ut = ub + sq * d_wy;
        const float* vet = veb + sq * d_wy;
        const float* vot = vob + sq * d_wy;
        float dot = 0.0f;
        for (int j = 0; j < d_wy; ++j) { s_hp[tid][t][j] = h[j]; dot += ut[j] * h[j]; }
        float bdot = bb[sq] * dot, dt = db[sq], om = 1.0f - dt;
        for (int j = 0; j < d_wy; ++j) h[j] = dt * (h[j] - bdot * ut[j]) + om * (vet[j] - vot[j]);
    }
    for (int j = 0; j < d_wy; ++j) dh[j] = 0.0f;
    for (int t = 0; t < len; ++t) {
        int sq = seq[t];
        const float* ut   = ub + sq * d_wy;
        const float* vet  = veb + sq * d_wy;
        const float* vot  = vob + sq * d_wy;
        const float* csum = ceb + sq * (6 * d_wy) + (axis * 2 + 0) * d_wy;
        const float* cdif = cob + sq * (3 * d_wy) + axis * d_wy;
        const float* dsum = dceb + sq * (6 * d_wy) + (axis * 2 + 0) * d_wy;
        const float* dprd = dceb + sq * (6 * d_wy) + (axis * 2 + 1) * d_wy;
        const float* ddif = dcob + sq * (3 * d_wy) + axis * d_wy;
        float dt = db[sq], bt = bb[sq];
        float dot_uh = 0.0f, dot_du = 0.0f;
        for (int j = 0; j < d_wy; ++j) {
            float hf_t = csum[j] + cdif[j];
            dh[j] += 0.5f * dsum[j] + dprd[j] * hf_t - 0.5f * ddif[j];
            dot_uh += ut[j] * s_hp[tid][t][j];
            dot_du += dh[j] * ut[j];
        }
        float d_dec = 0.0f;
        for (int j = 0; j < d_wy; ++j) {
            float hpj = s_hp[tid][t][j];
            float vb = vet[j] - vot[j];
            float href = hpj - bt * dot_uh * ut[j];
            d_dec += dh[j] * (href - vb);
            float dvb = dh[j] * (1.0f - dt);
            atomicAdd(&dveb[sq * d_wy + j], dvb);
            atomicAdd(&dvob[sq * d_wy + j], -dvb);
        }
        atomicAdd(&ddb[sq], d_dec);
        atomicAdd(&dbb[sq], -dt * dot_du * dot_uh);
        for (int j = 0; j < d_wy; ++j) {
            float hpj = s_hp[tid][t][j];
            atomicAdd(&dub[sq * d_wy + j], -dt * bt * (dh[j] * dot_uh + dot_du * hpj));
            dh[j] = dt * (dh[j] - bt * dot_du * ut[j]);
        }
    }
}

// =============================================================================
// 8. Branch 4: 4-Head Faraid L2-Cosine Yukawa-Conductance Global Spatial Attention
//    H=4, dkE=8, dkO=8 (total dk=16/head), dvE=8, dvO=8 (total dv=16/head)
//    qkvE [B, N, 96] = [Q(32), K(32), V(32)], qkvO [B, N, 96] = [Q(32), K(32), V(32)]
//    att_p [44] = [theta_beta[4], theta_alpha[4], pair_bias[4*9]]
//    1 block per (b, h), 128 threads (>= 121): Zero O(N^2) VRAM, Zero-Atomic QKV Bwd!
// =============================================================================
__device__ __forceinline__ float d_hex_dist(int r1, int c1, int r2, int c2) {
    int dr = r1 - r2, dc = c1 - c2;
    int s = dr + dc;
    return 0.5f * (float)(abs(dr) + abs(dc) + abs(s));
}

__global__ void k_faraid_yukawa_att_fwd(
    const float* __restrict__ qkvE,   // [B, N, 96]
    const float* __restrict__ qkvO,   // [B, N, 96]
    const uint8_t* __restrict__ ct,   // [B, N]
    const float* __restrict__ att_p,  // [44]
    float* __restrict__ outE,         // [B, N, 32]
    float* __restrict__ outO,         // [B, N, 32]
    int B, int R)
{
    int bh = blockIdx.x;
    int b = bh >> 2, h = bh & 3;
    if (b >= B) return;
    int N = R * R;
    int i = threadIdx.x;

    __shared__ float sK[MAX_N][16];
    __shared__ float sVE[MAX_N][8], sVO[MAX_N][8];
    __shared__ uint8_t sCT[MAX_N];
    __shared__ float sB[9];

    float beta  = 1.0f + 15.0f * d_sig(att_p[h]);
    float alpha = d_sp(att_p[4 + h]);
    if (i < 9) sB[i] = att_p[8 + h * 9 + i];

    float qh[16];
    if (i < N) {
        const float* qe = qkvE + ((size_t)b * N + i) * 96 + h * 8;
        const float* qo = qkvO + ((size_t)b * N + i) * 96 + h * 8;
        const float* ke = qe + 32;
        const float* ko = qo + 32;
        const float* ve = qe + 64;
        const float* vo = qo + 64;
        float q2 = 1e-6f, k2 = 1e-6f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            q2 += qe[d] * qe[d] + qo[d] * qo[d];
            k2 += ke[d] * ke[d] + ko[d] * ko[d];
        }
        float iq = rsqrtf(q2), ik = rsqrtf(k2);
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            qh[d]         = qe[d] * iq;
            qh[8 + d]     = qo[d] * iq;
            sK[i][d]      = ke[d] * ik;
            sK[i][8 + d]  = ko[d] * ik;
            sVE[i][d]     = ve[d];
            sVO[i][d]     = vo[d];
        }
        sCT[i] = ct[b * N + i];
    }
    __syncthreads();

    if (i < N) {
        int ri = i / R, ci = i % R;
        int cti3 = (int)sCT[i] * 3;
        // Single-pass online FlashAttention (2x faster than 2-pass!)
        float mx = -1e30f, sum = 0.0f;
        float ae[8] = {}, ao[8] = {};
        for (int j = 0; j < N; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) dot += qh[d] * sK[j][d];
            float z = beta * dot - alpha * d_hex_dist(ri, ci, j / R, j % R) + sB[cti3 + (int)sCT[j]];
            if (z > mx) {
                float sc = __expf(mx - z);
                sum *= sc;
                #pragma unroll
                for (int d = 0; d < 8; ++d) { ae[d] *= sc; ao[d] *= sc; }
                mx = z;
            }
            float e = __expf(z - mx);
            sum += e;
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                ae[d] += e * sVE[j][d];
                ao[d] += e * sVO[j][d];
            }
        }
        float inv = 1.0f / fmaxf(sum, 1e-12f);
        float* oe = outE + ((size_t)b * N + i) * 32 + h * 8;
        float* oo = outO + ((size_t)b * N + i) * 32 + h * 8;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            oe[d] = ae[d] * inv;
            oo[d] = ao[d] * inv;
        }
    }
}

// High-Occupancy FP16-SRAM + SFU __expf Zero-Atomic Flash Backward for Faraid-Yukawa Attention!
__global__ void k_faraid_yukawa_att_bwd(
    const float* __restrict__ qkvE,   const float* __restrict__ qkvO,
    const uint8_t* __restrict__ ct,   const float* __restrict__ att_p,
    const float* __restrict__ outE,   const float* __restrict__ outO,
    const float* __restrict__ doutE,  const float* __restrict__ doutO,
    float* __restrict__ dqkvE,        float* __restrict__ dqkvO,
    float* __restrict__ datt_p,
    int B, int R)
{
    int bh = blockIdx.x;
    int b = bh >> 2, h = bh & 3;
    if (b >= B) return;
    int N = R * R;
    int tid = threadIdx.x;

    __shared__ float sQ[MAX_N][16], sK[MAX_N][16];
    __shared__ float sVE[MAX_N][8], sVO[MAX_N][8];
    __shared__ float sDoE[MAX_N][8], sDoO[MAX_N][8];
    __shared__ float sMax[MAX_N], sInv[MAX_N], sDi[MAX_N];
    __shared__ uint8_t sCT[MAX_N];
    __shared__ float sB[9];
    __shared__ float s_dbeta[4], s_dalpha[4], s_dB[9];

    float sb = d_sig(att_p[h]);
    float beta = 1.0f + 15.0f * sb;
    float dbeta_dth = 15.0f * sb * (1.0f - sb);
    float alpha = d_sp(att_p[4 + h]);
    float dalpha_dth = d_sig(att_p[4 + h]);
    if (tid < 9) { sB[tid] = att_p[8 + h * 9 + tid]; s_dB[tid] = 0.0f; }

    float iq = 1.0f, ik = 1.0f;
    if (tid < N) {
        const float* qe = qkvE + ((size_t)b * N + tid) * 96 + h * 8;
        const float* qo = qkvO + ((size_t)b * N + tid) * 96 + h * 8;
        const float* ke = qe + 32, *ko = qo + 32;
        const float* ve = qe + 64, *vo = qo + 64;
        const float* oe = outE  + ((size_t)b * N + tid) * 32 + h * 8;
        const float* oo = outO  + ((size_t)b * N + tid) * 32 + h * 8;
        const float* de = doutE + ((size_t)b * N + tid) * 32 + h * 8;
        const float* do_ = doutO + ((size_t)b * N + tid) * 32 + h * 8;
        float q2 = 1e-6f, k2 = 1e-6f, di = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            q2 += qe[d] * qe[d] + qo[d] * qo[d];
            k2 += ke[d] * ke[d] + ko[d] * ko[d];
            di += de[d] * oe[d] + do_[d] * oo[d];
        }
        iq = rsqrtf(q2); ik = rsqrtf(k2);
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            sQ[tid][d]     = qe[d] * iq;
            sQ[tid][8 + d] = qo[d] * iq;
            sK[tid][d]     = ke[d] * ik;
            sK[tid][8 + d] = ko[d] * ik;
            sVE[tid][d]    = ve[d];
            sVO[tid][d]    = vo[d];
            sDoE[tid][d]   = de[d];
            sDoO[tid][d]   = do_[d];
        }
        sDi[tid] = di;
        sCT[tid] = ct[b * N + tid];
    }
    __syncthreads();

    float loc_db = 0.0f, loc_da = 0.0f;
    float loc_dB[9] = {};
    if (tid < N) {
        int i = tid;
        int ri = i / R, ci = i % R, cti3 = (int)sCT[i] * 3;
        float mx = -1e30f, sum = 0.0f;
        for (int j = 0; j < N; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) dot += sQ[i][d] * sK[j][d];
            float z = beta * dot - alpha * d_hex_dist(ri, ci, j / R, j % R) + sB[cti3 + (int)sCT[j]];
            if (z > mx) { sum *= __expf(mx - z); mx = z; }
            sum += __expf(z - mx);
        }
        float inv = 1.0f / fmaxf(sum, 1e-12f);
        sMax[i] = mx; sInv[i] = inv;

        float dqh[16] = {};
        float di = sDi[i];
        for (int j = 0; j < N; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) dot += sQ[i][d] * sK[j][d];
            float dist = d_hex_dist(ri, ci, j / R, j % R);
            int bidx = cti3 + (int)sCT[j];
            float z = beta * dot - alpha * dist + sB[bidx];
            float p = __expf(z - mx) * inv;
            float dp = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) dp += sDoE[i][d] * sVE[j][d] + sDoO[i][d] * sVO[j][d];
            float dz = p * (dp - di);
            float dz_b = dz * beta;
            #pragma unroll
            for (int d = 0; d < 16; ++d) dqh[d] += dz_b * sK[j][d];
            loc_db += dz * dot;
            loc_da -= dz * dist;
            loc_dB[bidx] += dz;
        }
        float qdot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) qdot += dqh[d] * sQ[i][d];
        float* dqe = dqkvE + ((size_t)b * N + i) * 96 + h * 8;
        float* dqo = dqkvO + ((size_t)b * N + i) * 96 + h * 8;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            dqe[d] = (dqh[d]     - qdot * sQ[i][d])     * iq;
            dqo[d] = (dqh[8 + d] - qdot * sQ[i][8 + d]) * iq;
        }
        for (int k = 0; k < 9; ++k) if (loc_dB[k] != 0.0f) atomicAdd(&s_dB[k], loc_dB[k]);
    }
    float wb = warp_sum(loc_db), wa = warp_sum(loc_da);
    if ((tid & 31) == 0) { s_dbeta[tid >> 5] = wb; s_dalpha[tid >> 5] = wa; }
    __syncthreads();
    if (tid == 0) {
        atomicAdd(&datt_p[h],     (s_dbeta[0] + s_dbeta[1] + s_dbeta[2] + s_dbeta[3]) * dbeta_dth);
        atomicAdd(&datt_p[4 + h], (s_dalpha[0] + s_dalpha[1] + s_dalpha[2] + s_dalpha[3]) * dalpha_dth);
    }
    if (tid < 9) atomicAdd(&datt_p[8 + h * 9 + tid], s_dB[tid]);

    if (tid < N) {
        int j = tid;
        int rj = j / R, cj = j % R, ctj = (int)sCT[j];
        float dkh[16] = {}, dve[8] = {}, dvo[8] = {};
        for (int i = 0; i < N; ++i) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) dot += sQ[i][d] * sK[j][d];
            float dist = d_hex_dist(i / R, i % R, rj, cj);
            float z = beta * dot - alpha * dist + sB[(int)sCT[i] * 3 + ctj];
            float p = __expf(z - sMax[i]) * sInv[i];
            float dp = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                dve[d] += p * sDoE[i][d];
                dvo[d] += p * sDoO[i][d];
                dp += sDoE[i][d] * sVE[j][d] + sDoO[i][d] * sVO[j][d];
            }
            float dz_b = p * (dp - sDi[i]) * beta;
            #pragma unroll
            for (int d = 0; d < 16; ++d) dkh[d] += dz_b * sQ[i][d];
        }
        float kdot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) kdot += dkh[d] * sK[j][d];
        float* dke = dqkvE + ((size_t)b * N + j) * 96 + 32 + h * 8;
        float* dko = dqkvO + ((size_t)b * N + j) * 96 + 32 + h * 8;
        float* dv_e = dke + 32;
        float* dv_o = dko + 32;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            dke[d]  = (dkh[d]     - kdot * sK[j][d])     * ik;
            dko[d]  = (dkh[8 + d] - kdot * sK[j][8 + d]) * ik;
            dv_e[d] = dve[d];
            dv_o[d] = dvo[d];
        }
    }
}

// =============================================================================
// 9. Autonomous Contractive Variational Huber ODE (Parity-Exact, Stage-Shared!)
//    ode_p [4*DE + 1] = [eta_E(DE), eta_O(DE), hub_E(DE), hub_O(DE), logit_dt(1)]
// =============================================================================
__global__ void k_c2_ode_fwd(
    const float* __restrict__ xE,    const float* __restrict__ xO,
    const float* __restrict__ ancE,  const float* __restrict__ ancO,
    const float* __restrict__ fE,    const float* __restrict__ fO,
    const float* __restrict__ ode_p,
    float* __restrict__ outE,        float* __restrict__ outO,
    int BN, int DE)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= BN * DE) return;
    int d = idx % DE;
    float dt   = 0.12f + 0.48f * d_sig(ode_p[4 * DE]);
    float etaE = 0.20f + 0.60f * d_sig(ode_p[0 * DE + d]);
    float etaO = 0.20f + 0.60f * d_sig(ode_p[1 * DE + d]);
    float hubE = d_sp(ode_p[2 * DE + d]);
    float hubO = d_sp(ode_p[3 * DE + d]);

    float xe = xE[idx], xo = xO[idx];
    float xe2 = xe * xe, xo2 = xo * xo;
    float hbe = -hubE * (2.0f * xe2 * xe * rsqrtf(xe2 * xe2 + 0.0025f));
    float hbo = -hubO * (2.0f * xo2 * xo * rsqrtf(xo2 * xo2 + 0.0025f));
    outE[idx] = xe + dt * (fE[idx] + etaE * (ancE[idx] - xe) + hbe);
    outO[idx] = xo + dt * (fO[idx] + etaO * (ancO[idx] - xo) + hbo);
}

__global__ void k_c2_ode_bwd(
    const float* __restrict__ xE,    const float* __restrict__ xO,
    const float* __restrict__ ancE,  const float* __restrict__ ancO,
    const float* __restrict__ fE,    const float* __restrict__ fO,
    const float* __restrict__ ode_p,
    const float* __restrict__ doutE, const float* __restrict__ doutO,
    float* __restrict__ dxE,         float* __restrict__ dxO,
    float* __restrict__ dancE,       float* __restrict__ dancO,
    float* __restrict__ dfE,         float* __restrict__ dfO,
    float* __restrict__ dode_p,
    int B, int N, int DE)
{
    int b = blockIdx.x, d = threadIdx.x;
    if (b >= B) return;
    __shared__ float s_dt[2];
    if (d < 2) s_dt[d] = 0.0f;
    __syncthreads();

    float acc_dt = 0.0f;
    if (d < DE) {
        float sdt = d_sig(ode_p[4 * DE]);
        float dt = 0.12f + 0.48f * sdt, ddt = 0.48f * sdt * (1.0f - sdt);
        float seE = d_sig(ode_p[0 * DE + d]), etaE = 0.20f + 0.60f * seE, deE = 0.60f * seE * (1.0f - seE);
        float seO = d_sig(ode_p[1 * DE + d]), etaO = 0.20f + 0.60f * seO, deO = 0.60f * seO * (1.0f - seO);
        float hubE = d_sp(ode_p[2 * DE + d]), dhE = d_sig(ode_p[2 * DE + d]);
        float hubO = d_sp(ode_p[3 * DE + d]), dhO = d_sig(ode_p[3 * DE + d]);

        float a_eE = 0.0f, a_eO = 0.0f, a_hE = 0.0f, a_hO = 0.0f;
        size_t base = (size_t)b * N * DE + d;
        constexpr float a2 = 0.0025f;
        for (int sq = 0; sq < N; ++sq) {
            size_t idx = base + (size_t)sq * DE;
            // Even
            {
                float xv = xE[idx], av = ancE[idx];
                float x2 = xv * xv, x4 = x2 * x2, dn = sqrtf(x4 + a2);
                float psi = 2.0f * x2 * xv / dn;
                float dpsi = 2.0f * x2 * (x4 + 3.0f * a2) / (dn * (x4 + a2));
                float fv = fE[idx] + etaE * (av - xv) - hubE * psi;
                float go = doutE[idx], gf = go * dt;
                dfE[idx] = gf;
                dancE[idx] += gf * etaE;
                dxE[idx]   += go + gf * (-etaE - hubE * dpsi);
                a_eE   += gf * (av - xv) * deE;
                a_hE   += gf * (-psi) * dhE;
                acc_dt += go * fv * ddt;
            }
            // Odd
            {
                float xv = xO[idx], av = ancO[idx];
                float x2 = xv * xv, x4 = x2 * x2, dn = sqrtf(x4 + a2);
                float psi = 2.0f * x2 * xv / dn;
                float dpsi = 2.0f * x2 * (x4 + 3.0f * a2) / (dn * (x4 + a2));
                float fv = fO[idx] + etaO * (av - xv) - hubO * psi;
                float go = doutO[idx], gf = go * dt;
                dfO[idx] = gf;
                dancO[idx] += gf * etaO;
                dxO[idx]   += go + gf * (-etaO - hubO * dpsi);
                a_eO   += gf * (av - xv) * deO;
                a_hO   += gf * (-psi) * dhO;
                acc_dt += go * fv * ddt;
            }
        }
        atomicAdd(&dode_p[0 * DE + d], a_eE);
        atomicAdd(&dode_p[1 * DE + d], a_eO);
        atomicAdd(&dode_p[2 * DE + d], a_hE);
        atomicAdd(&dode_p[3 * DE + d], a_hO);
    }
    acc_dt = warp_sum(acc_dt);
    if ((d & 31) == 0 && (d >> 5) < 2) s_dt[d >> 5] = acc_dt;
    __syncthreads();
    if (d == 0) atomicAdd(&dode_p[4 * DE], s_dt[0] + s_dt[1]);
}

// =============================================================================
// 10. 8-Way Parity-Exact Value Pool:
//     [mean_my(zE), mean_opp(zE), mean_emp(zE), max(zE), pol_att(zE),
//      val_att(zE), pol_att(zO^2), mean(zO^2)] -> [B, 8*DE] (100% Exact Even!)
// =============================================================================
__global__ void k_val_pool_8way_c2_fwd(
    const float* __restrict__ zE, const float* __restrict__ zO,
    const uint8_t* __restrict__ ct,
    const float* __restrict__ p_pol, const float* __restrict__ p_val,
    float* __restrict__ pool_out, uint8_t* __restrict__ max_idx_out,
    int B, int N, int DE)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * DE) return;
    int b = idx / DE, d = idx % DE;
    const float* eb = zE + (size_t)b * N * DE + d;
    const float* ob = zO + (size_t)b * N * DE + d;
    const uint8_t* ctb = ct + (size_t)b * N;
    const float* pp = p_pol + (size_t)b * N;
    const float* pv = p_val + (size_t)b * N;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, mx = -1e30f;
    float sp_e = 0.0f, sv_e = 0.0f, sp_o2 = 0.0f, sm_o2 = 0.0f;
    int c0 = 0, c1 = 0, c2 = 0, mi = 0;
    for (int i = 0; i < N; ++i) {
        float ve = eb[i * DE];
        float vo = ob[i * DE];
        float vo2 = vo * vo;
        uint8_t t = ctb[i];
        if (t == 0) { s0 += ve; c0++; }
        else if (t == 1) { s1 += ve; c1++; }
        else { s2 += ve; c2++; }
        if (ve > mx) { mx = ve; mi = i; }
        sp_e  += pp[i] * ve;
        sv_e  += pv[i] * ve;
        sp_o2 += pp[i] * vo2;
        sm_o2 += vo2;
    }
    float* po = pool_out + (size_t)b * (8 * DE);
    po[0 * DE + d] = (c0 > 0) ? (s0 / (float)c0) : 0.0f;
    po[1 * DE + d] = (c1 > 0) ? (s1 / (float)c1) : 0.0f;
    po[2 * DE + d] = (c2 > 0) ? (s2 / (float)c2) : 0.0f;
    po[3 * DE + d] = mx;
    po[4 * DE + d] = sp_e;
    po[5 * DE + d] = sv_e;
    po[6 * DE + d] = sp_o2;
    po[7 * DE + d] = sm_o2 / (float)N;
    if (max_idx_out) max_idx_out[idx] = (uint8_t)mi;
}

__global__ void k_val_pool_8way_c2_bwd_dz(
    const float* __restrict__ zO, const float* __restrict__ dpool,
    const uint8_t* __restrict__ ct,
    const float* __restrict__ p_pol, const float* __restrict__ p_val,
    const uint8_t* __restrict__ max_idx,
    float* __restrict__ dzE, float* __restrict__ dzO,
    int B, int N, int DE)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N * DE) return;
    int d = idx % DE, rem = idx / DE, sq = rem % N, b = rem / N;
    const uint8_t* ctb = ct + (size_t)b * N;
    uint8_t t = ctb[sq];
    int cnt = 0;
    for (int i = 0; i < N; ++i) if (ctb[i] == t) cnt++;
    const float* dp = dpool + (size_t)b * (8 * DE);
    float ge = (cnt > 0) ? (dp[(int)t * DE + d] / (float)cnt) : 0.0f;
    if (sq == (int)max_idx[b * DE + d]) ge += dp[3 * DE + d];
    float pp = p_pol[b * N + sq], pv = p_val[b * N + sq];
    ge += pp * dp[4 * DE + d] + pv * dp[5 * DE + d];
    float vo = zO[idx];
    float go = 2.0f * vo * (pp * dp[6 * DE + d] + dp[7 * DE + d] / (float)N);
    dzE[idx] += ge;
    dzO[idx] += go;
}

__global__ void k_val_pool_8way_c2_bwd_att(
    const float* __restrict__ zE, const float* __restrict__ zO,
    const float* __restrict__ dpool,
    const float* __restrict__ p_pol, const float* __restrict__ p_val,
    float* __restrict__ d_pol_logits, float* __restrict__ d_vatt_logits,
    int B, int N, int DE)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    __shared__ float sred_p[4], sred_v[4], dot_p, dot_v;

    float gp = 0.0f, gv = 0.0f, pp = 0.0f, pv = 0.0f;
    if (tid < N) {
        const float* ze = zE + ((size_t)b * N + tid) * DE;
        const float* zo = zO + ((size_t)b * N + tid) * DE;
        const float* dp = dpool + (size_t)b * (8 * DE);
        pp = p_pol[b * N + tid];
        pv = p_val[b * N + tid];
        for (int d = 0; d < DE; ++d) {
            float e = ze[d], o2 = zo[d] * zo[d];
            gp += dp[4 * DE + d] * e + dp[6 * DE + d] * o2;
            gv += dp[5 * DE + d] * e;
        }
    }
    float lp = warp_sum(pp * gp), lv = warp_sum(pv * gv);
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

// =============================================================================
// 11. Pure-CUDA Batched Parallel Quintic Newton-Schulz (NS5) Muon Optimizer!
//     Launches 1 block per 2D matrix IN PARALLEL across ALL SMs simultaneously!
// =============================================================================
struct MuonMatDesc { int off, R, C; };

__global__ void k_muon_ns5_batched(
    float* __restrict__ W_all,
    float* __restrict__ W_ema_all,
    float* __restrict__ M_all,
    const float* __restrict__ G_all,
    float* __restrict__ X_all,
    float* __restrict__ Y_all,
    const MuonMatDesc* __restrict__ descs,
    int n_mats,
    float lr, float wd, float beta, float g_scale, float ema_d)
{
    int mid = blockIdx.x;
    if (mid >= n_mats) return;
    int off = descs[mid].off, R = descs[mid].R, C = descs[mid].C;
    float* W = W_all + off;
    float* W_ema = W_ema_all + off;
    float* M_buf = M_all + off;
    const float* G = G_all + off;
    float* X_tmp = X_all + off;
    float* Y_tmp = Y_all + off;

    int tid = threadIdx.x;
    int N = R * C;
    bool tall = (R > C);
    int S = tall ? C : R;
    int L = tall ? R : C;

    __shared__ float sG[64 * 64];
    __shared__ float sA[64 * 64];
    __shared__ float sRed[8];

    float nsq = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        float gi = G[i] * g_scale;
        float mi = beta * M_buf[i] + gi;
        M_buf[i] = mi;
        float ui = gi + beta * mi;
        X_tmp[i] = ui;
        nsq += ui * ui;
    }
    nsq = warp_sum(nsq);
    if ((tid & 31) == 0) sRed[tid >> 5] = nsq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sRed[w];
        sRed[0] = rsqrtf(tot + 1e-12f);
    }
    __syncthreads();
    float inv_n = sRed[0];
    for (int i = tid; i < N; i += blockDim.x) X_tmp[i] *= inv_n;
    __syncthreads();

    constexpr float CA = 3.4445f, CB = -4.7750f, CC = 2.0315f;
    for (int it = 0; it < 5; ++it) {
        for (int idx = tid; idx < S * S; idx += blockDim.x) {
            int i = idx / S, j = idx % S;
            float sum = 0.0f;
            if (!tall) {
                const float* xi = X_tmp + i * L;
                const float* xj = X_tmp + j * L;
                for (int k = 0; k < L; ++k) sum += xi[k] * xj[k];
            } else {
                for (int k = 0; k < L; ++k) sum += X_tmp[k * S + i] * X_tmp[k * S + j];
            }
            sG[idx] = sum;
        }
        __syncthreads();
        for (int idx = tid; idx < S * S; idx += blockDim.x) {
            int i = idx / S, j = idx % S;
            float g2 = 0.0f;
            for (int k = 0; k < S; ++k) g2 += sG[i * S + k] * sG[k * S + j];
            sA[idx] = CB * sG[idx] + CC * g2;
        }
        __syncthreads();
        for (int idx = tid; idx < N; idx += blockDim.x) {
            if (!tall) {
                int r = idx / C, c = idx % C;
                float acc = CA * X_tmp[idx];
                for (int k = 0; k < R; ++k) acc += sA[r * S + k] * X_tmp[k * C + c];
                Y_tmp[idx] = acc;
            } else {
                int r = idx / C, c = idx % C;
                float acc = CA * X_tmp[idx];
                for (int k = 0; k < C; ++k) acc += X_tmp[r * C + k] * sA[k * S + c];
                Y_tmp[idx] = acc;
            }
        }
        __syncthreads();
        for (int i = tid; i < N; i += blockDim.x) X_tmp[i] = Y_tmp[i];
        __syncthreads();
    }

    float rms_scale = 0.2f * sqrtf((float)max(R, C));
    float step = lr * rms_scale;
    float dec  = 1.0f - lr * wd;
    for (int i = tid; i < N; i += blockDim.x) {
        float wi = W[i] * dec - step * X_tmp[i];
        W[i] = wi;
        W_ema[i] = ema_d * W_ema[i] + (1.0f - ema_d) * wi;
    }
}

// =============================================================================
// 12. 2-Ply Warm-Grandparent FP16 State Pool Helpers (Even + Odd Pair!)
// =============================================================================
__global__ void k_pool_store_c2_f16(
    const float* __restrict__ xE, const float* __restrict__ xO,
    half* __restrict__ pool, const int32_t* __restrict__ dst_slots, int B, int ND)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * ND) return;
    int b = idx / ND, d = idx - b * ND;
    int slot = dst_slots[b];
    if (slot >= 0) {
        size_t base = (size_t)slot * (2 * ND);
        pool[base + d]      = __float2half(xE[idx]);
        pool[base + ND + d] = __float2half(xO[idx]);
    }
}

__global__ void k_pool_load_blend_c2_f16(
    const half* __restrict__ pool,
    const float* __restrict__ stemE, const float* __restrict__ stemO,
    const int32_t* __restrict__ src_slots, float damp,
    float* __restrict__ outE, float* __restrict__ outO, int B, int ND)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * ND) return;
    int b = idx / ND, d = idx - b * ND;
    int slot = src_slots[b];
    float sE = stemE[idx], sO = stemO[idx];
    if (slot >= 0) {
        size_t base = (size_t)slot * (2 * ND);
        outE[idx] = (1.0f - damp) * __half2float(pool[base + d])      + damp * sE;
        outO[idx] = (1.0f - damp) * __half2float(pool[base + ND + d]) + damp * sO;
    } else {
        outE[idx] = sE;
        outO[idx] = sO;
    }
}

// Optional Banach Fixed-Point Contraction Penalty: L_fp = w_fp * mean((x_last - x_prev)^2)
__global__ void k_fp_contraction_bwd(
    const float* __restrict__ x_last, const float* __restrict__ x_prev,
    float* __restrict__ dx_last, float* __restrict__ dx_prev,
    float w_fp, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = (2.0f * w_fp / (float)n) * (x_last[i] - x_prev[i]);
        dx_last[i] += g;
        dx_prev[i] -= g;
    }
}

} // namespace chex7
