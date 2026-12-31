#pragma once
// =============================================================================
// CarbonBrain v4-Lang ("CB4L") — 100% Pure C++17 / CUDA Language Kernels
// 0% Python | 0% PyTorch | 0% cuBLAS | 0% External Tokenizer (Byte-Level!)
//
// Kernels:
//   - Mixed-Precision WMMA FP16->FP32-Accum Training GEMMs (64x64 aligned) + FP32 Exact Ref
//   - Byte Embeddings (256 -> D) + Causal Depthwise Conv (k=4)
//   - 100% In-Register Warp-Reduced Causal Householder-WY Geometric State-Space (Fwd & Exact Adjoint Bwd!)
//   - RMSNorm, SwiGLU, Cross-Entropy Loss (256 bytes), Residual Add
//   - Modular Growable Skill-Chip Low-Rank Adapters + Faraid Cosine Routing
//   - Barzakh Post-Optimizer Nullspace Delta Projection + NaN-Guarded AdamW
// =============================================================================
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CB4_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

namespace cb4 {
using namespace nvcuda;

__device__ __forceinline__ float d_sig(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_silu(float x) { return x * d_sig(x); }
__device__ __forceinline__ float d_silu_grad(float x) {
    float s = d_sig(x);
    return s * (1.0f + x * (1.0f - s));
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// =============================================================================
// 1. Exact FP32 Reference GEMMs (for non-64 shapes, small B=1 inference & --grad-check)
// =============================================================================
__global__ void k_fp32_linear_fwd(
    const float* __restrict__ X, const float* __restrict__ W, const float* __restrict__ b,
    float* __restrict__ Y, int M, int N, int K, int accum)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    int m = idx / N, n = idx % N;
    const float* xm = X + (size_t)m * K;
    const float* wn = W + (size_t)n * K;
    float s = b ? b[n] : 0.0f;
    for (int k = 0; k < K; ++k) s += xm[k] * wn[k];
    if (accum) Y[idx] += s;
    else       Y[idx]  = s;
}

__global__ void k_fp32_bwd_dx(
    const float* __restrict__ dY, const float* __restrict__ W, float* __restrict__ dX,
    int M, int N, int K, int accum)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * K) return;
    int m = idx / K, k = idx % K;
    const float* dym = dY + (size_t)m * N;
    float s = 0.0f;
    for (int n = 0; n < N; ++n) s += dym[n] * W[(size_t)n * K + k];
    if (accum) dX[idx] += s;
    else       dX[idx]  = s;
}

__global__ void k_fp32_bwd_dw(
    const float* __restrict__ dY, const float* __restrict__ X, float* __restrict__ dW,
    int M, int N, int K)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * K) return;
    int n = idx / K, k = idx % K;
    float s = 0.0f;
    for (int m = 0; m < M; ++m) s += dY[(size_t)m * N + n] * X[(size_t)m * K + k];
    dW[idx] += s;
}

// Fast 1-warp-per-output-row GEMV for B=1 autoregressive chat generation!
__global__ void k_gemv_f32(
    const float* __restrict__ x, const float* __restrict__ W, const float* __restrict__ b,
    float* __restrict__ y, int N, int K, int accum)
{
    int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (n >= N) return;
    const float* wn = W + (size_t)n * K;
    float s = 0.0f;
    for (int k = lane; k < K; k += 32) s += x[k] * wn[k];
    s = warp_sum(s);
    if (lane == 0) {
        float v = s + (b ? b[n] : 0.0f);
        if (accum) y[n] += v;
        else       y[n]  = v;
    }
}

__global__ void k_bias_grad(const float* __restrict__ dY, float* __restrict__ db, int M, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float s = 0.0f;
    for (int m = 0; m < M; ++m) s += dY[(size_t)m * N + n];
    db[n] += s;
}

// =============================================================================
// 2. Coalesced Mixed-Precision WMMA Tensor-Core GEMMs (FP16 inputs, FP32 accum)
// =============================================================================
template<int ACCUM>
__global__ void k_wmma_linear_fwd(
    const float* __restrict__ X, const float* __restrict__ W, const float* __restrict__ bias,
    float* __restrict__ Y, int M, int N, int K)
{
    constexpr int BM = 64, BN = 64, BK = 32;
    __shared__ half sA[BM][BK + 8];
    __shared__ half sBT[BN][BK + 8];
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
            int r = idx >> 5, c = idx & 31;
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

template<int ACCUM>
__global__ void k_wmma_bwd_dx(
    const float* __restrict__ dY, const float* __restrict__ W, float* __restrict__ dX,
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

__global__ void k_wmma_bwd_dw(
    const float* __restrict__ dY, const float* __restrict__ X, float* __restrict__ dW,
    int M, int N, int K, int split_m)
{
    constexpr int BN = 64, BK = 64, BM = 32;
    __shared__ half sAT[BM][BN + 8];
    __shared__ half sB[BM][BK + 8];
    __shared__ float sC[BN][BK + 4];

    int bn0 = blockIdx.y * BN, bk0 = blockIdx.x * BK, bz = blockIdx.z, tid = threadIdx.x;
    int chunk = ((M + split_m - 1) / split_m + BM - 1) / BM * BM;
    int m_start = bz * chunk, m_end = min(M, m_start + chunk);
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
            int r = idx >> 6, c = idx & 63;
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

inline void linear_fwd(const float* X, const float* W, const float* b, float* Y,
                       int M, int N, int K, bool accum, bool use_tc, cudaStream_t st = 0) {
    if (M == 1) {
        k_gemv_f32<<<(N + 3) / 4, 128, 0, st>>>(X, W, b, Y, N, K, accum ? 1 : 0);
        return;
    }
    if (use_tc && (N % 64 == 0) && (K % 32 == 0) && M >= 32) {
        dim3 grd(N / 64, (M + 63) / 64);
        if (accum) k_wmma_linear_fwd<1><<<grd, 128, 0, st>>>(X, W, b, Y, M, N, K);
        else       k_wmma_linear_fwd<0><<<grd, 128, 0, st>>>(X, W, b, Y, M, N, K);
        return;
    }
    k_fp32_linear_fwd<<<((size_t)M * N + 255) / 256, 256, 0, st>>>(X, W, b, Y, M, N, K, accum ? 1 : 0);
}

inline void linear_bwd_dx(const float* dY, const float* W, float* dX,
                          int M, int N, int K, bool accum, bool use_tc, cudaStream_t st = 0) {
    if (use_tc && (N % 32 == 0) && (K % 64 == 0) && M >= 32) {
        dim3 grd(K / 64, (M + 63) / 64);
        if (accum) k_wmma_bwd_dx<1><<<grd, 128, 0, st>>>(dY, W, dX, M, N, K);
        else       k_wmma_bwd_dx<0><<<grd, 128, 0, st>>>(dY, W, dX, M, N, K);
        return;
    }
    k_fp32_bwd_dx<<<((size_t)M * K + 255) / 256, 256, 0, st>>>(dY, W, dX, M, N, K, accum ? 1 : 0);
}

inline void linear_bwd_dw(const float* dY, const float* X, float* dW,
                          int M, int N, int K, bool use_tc, cudaStream_t st = 0) {
    if (use_tc && (N % 64 == 0) && (K % 64 == 0) && M >= 32) {
        int split_m = (M >= 2048) ? 8 : 2;
        dim3 grd(K / 64, N / 64, split_m);
        k_wmma_bwd_dw<<<grd, 128, 0, st>>>(dY, X, dW, M, N, K, split_m);
        return;
    }
    k_fp32_bwd_dw<<<((size_t)N * K + 255) / 256, 256, 0, st>>>(dY, X, dW, M, N, K);
}

// =============================================================================
// 3. Byte Embeddings, RMSNorm, SwiGLU, Causal Conv4 (Forward & Exact Backward)
// =============================================================================
__global__ void k_emb_fwd(const uint8_t* __restrict__ tok, const float* __restrict__ E,
                          float* __restrict__ out, int M, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D, d = idx % D;
    out[idx] = E[(size_t)tok[m] * D + d];
}

__global__ void k_emb_bwd(const uint8_t* __restrict__ tok, const float* __restrict__ dout,
                          float* __restrict__ dE, int M, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D, d = idx % D;
    atomicAdd(&dE[(size_t)tok[m] * D + d], dout[idx]);
}

__global__ void k_rmsnorm_fwd(const float* __restrict__ x, const float* __restrict__ g,
                              float* __restrict__ y, float* __restrict__ rstd, int M, int D) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    __shared__ float s_red[4], s_rs;
    const float* xm = x + (size_t)m * D;
    float* ym = y + (size_t)m * D;
    float ss = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) { float v = xm[d]; ss += v * v; }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_rs = rsqrtf(tot / (float)D + 1e-5f);
        if (rstd) rstd[m] = s_rs;
    }
    __syncthreads();
    float rs = s_rs;
    for (int d = tid; d < D; d += blockDim.x) ym[d] = xm[d] * rs * g[d];
}

__global__ void k_rmsnorm_bwd(const float* __restrict__ x, const float* __restrict__ g,
                              const float* __restrict__ rstd, const float* __restrict__ dy,
                              float* __restrict__ dx, float* __restrict__ dg,
                              int M, int D, int accum_dx) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    __shared__ float s_red[4], s_dot;
    const float* xm = x + (size_t)m * D;
    const float* dym = dy + (size_t)m * D;
    float* dxm = dx + (size_t)m * D;
    float rs = rstd[m];
    float dot = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) dot += dym[d] * g[d] * xm[d];
    dot = warp_sum(dot);
    if ((tid & 31) == 0) s_red[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) s_dot = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (rs * rs / (float)D);
    __syncthreads();
    float c = s_dot;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = xm[d];
        float gv = dym[d];
        atomicAdd(&dg[d], gv * v * rs);
        float dxi = rs * (gv * g[d] - v * c);
        if (accum_dx) dxm[d] += dxi;
        else          dxm[d]  = dxi;
    }
}

__global__ void k_swiglu_fwd(const float* __restrict__ ug, float* __restrict__ out, int M, int F) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * F) return;
    int m = idx / F, j = idx % F;
    float g = ug[(size_t)m * (2 * F) + j];
    float u = ug[(size_t)m * (2 * F) + F + j];
    out[idx] = d_silu(g) * u;
}

__global__ void k_swiglu_bwd(const float* __restrict__ ug, const float* __restrict__ dout,
                             float* __restrict__ dug, int M, int F) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * F) return;
    int m = idx / F, j = idx % F;
    float g = ug[(size_t)m * (2 * F) + j];
    float u = ug[(size_t)m * (2 * F) + F + j];
    float dy = dout[idx];
    dug[(size_t)m * (2 * F) + j]     = dy * u * d_silu_grad(g);
    dug[(size_t)m * (2 * F) + F + j] = dy * d_silu(g);
}

// Causal Depthwise Conv (k = 4) + SiLU: y[b, t, d] = SiLU(b[d] + sum_{j=0..3} w[j, d] * x[b, t-j, d])
__global__ void k_causal_conv4_fwd(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ pre, float* __restrict__ y, int B, int T, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * D) return;
    int d = idx % D;
    int rem = idx / D;
    int t = rem % T;
    int bb = rem / T;
    float s = b[d];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int tp = t - j;
        if (tp >= 0) s += w[j * D + d] * x[((size_t)bb * T + tp) * D + d];
    }
    pre[idx] = s;
    y[idx] = d_silu(s);
}

__global__ void k_causal_conv4_bwd(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ pre,
    const float* __restrict__ dy, float* __restrict__ dx, float* __restrict__ dw, float* __restrict__ db,
    int B, int T, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * D) return;
    int d = idx % D;
    int rem = idx / D;
    int t = rem % T;
    int bb = rem / T;
    float dp = dy[idx] * d_silu_grad(pre[idx]);
    atomicAdd(&db[d], dp);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int tp = t - j;
        if (tp >= 0) {
            atomicAdd(&dw[j * D + d], dp * x[((size_t)bb * T + tp) * D + d]);
        }
    }
    // dx[b, t, d] = sum_{j=0..3, t+j < T} w[j, d] * dp[b, t+j, d]
    float g = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int tn = t + j;
        if (tn < T) {
            size_t nid = ((size_t)bb * T + tn) * D + d;
            g += w[j * D + d] * dy[nid] * d_silu_grad(pre[nid]);
        }
    }
    dx[idx] = g;
}

// =============================================================================
// 4. 100% IN-REGISTER WARP-REDUCED CAUSAL HOUSEHOLDER-WY STATE-SPACE (FWD & EXACT ADJOINT BWD!)
//    Grid: (B * H) blocks, 32 threads/block (1 warp = 1 head of dim 32!)
//    State recurrence per step t = 0..T-1:
//      u = normalize(u_raw), beta = 2*sig(ab), dec = 0.05 + 0.94*sig(ad)
//      s_t = dec * (s_{t-1} - beta * dot(u, s_{t-1}) * u) + (1 - dec) * v_t
//      out_t = SiLU(g_t) * s_t
// =============================================================================
__global__ void k_causal_wy_fwd(
    const float* __restrict__ vug,   // [B, T, 3*D]  (slices: v[0..D), u[D..2D), g[2D..3D))
    const float* __restrict__ bd,    // [B, T, 2*H]  (slices: ab[0..H), ad[H..2H))
    float* __restrict__ s_hist,      // [B, T, D]    (saved state s_t for exact adjoint backward!)
    float* __restrict__ out,         // [B, T, D]    (gated output SiLU(g_t) * s_t)
    int B, int T, int H)
{
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H, h = bh % H;
    int lane = threadIdx.x; // 0..31 = channel inside head!
    int D = H * 32;
    int d_off = h * 32 + lane;

    float s = 0.0f;
    for (int t = 0; t < T; ++t) {
        size_t tok = (size_t)b * T + t;
        const float* p = vug + tok * (3 * D);
        float v = p[d_off];
        float ur = p[D + d_off];
        float g = p[2 * D + d_off];

        float un = sqrtf(warp_sum(ur * ur) + 1e-12f);
        float u = ur / un;
        float ab = bd[tok * (2 * H) + h];
        float ad = bd[tok * (2 * H) + H + h];
        float beta = 2.0f * d_sig(ab);
        float dec  = 0.05f + 0.94f * d_sig(ad);

        float dot = warp_sum(u * s);
        s = dec * (s - beta * dot * u) + (1.0f - dec) * v;
        s_hist[tok * D + d_off] = s;
        out[tok * D + d_off] = d_silu(g) * s;
    }
}

// Single-step O(1) inference kernel for B=1 bare-metal chat (updates live state `s_state` in place!)
__global__ void k_causal_wy_step(
    const float* __restrict__ vug,   // [3*D]
    const float* __restrict__ bd,    // [2*H]
    float* __restrict__ s_state,     // [D] (in/out O(1) state!)
    float* __restrict__ out,         // [D]
    int H)
{
    int h = blockIdx.x;
    if (h >= H) return;
    int lane = threadIdx.x;
    int D = H * 32;
    int d_off = h * 32 + lane;

    float v = vug[d_off];
    float ur = vug[D + d_off];
    float g = vug[2 * D + d_off];
    float un = sqrtf(warp_sum(ur * ur) + 1e-12f);
    float u = ur / un;
    float beta = 2.0f * d_sig(bd[h]);
    float dec  = 0.05f + 0.94f * d_sig(bd[H + h]);

    float s = s_state[d_off];
    float dot = warp_sum(u * s);
    s = dec * (s - beta * dot * u) + (1.0f - dec) * v;
    s_state[d_off] = s;
    out[d_off] = d_silu(g) * s;
}

__global__ void k_causal_wy_bwd(
    const float* __restrict__ vug,    // [B, T, 3*D]
    const float* __restrict__ bd,     // [B, T, 2*H]
    const float* __restrict__ s_hist, // [B, T, D]
    const float* __restrict__ dout,   // [B, T, D]
    float* __restrict__ dvug,         // [B, T, 3*D]
    float* __restrict__ dbd,          // [B, T, 2*H]
    int B, int T, int H)
{
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H, h = bh % H;
    int lane = threadIdx.x;
    int D = H * 32;
    int d_off = h * 32 + lane;

    float ds = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
        size_t tok = (size_t)b * T + t;
        const float* p = vug + tok * (3 * D);
        float* dp = dvug + tok * (3 * D);

        float v  = p[d_off];
        float ur = p[D + d_off];
        float g  = p[2 * D + d_off];
        float s_cur  = s_hist[tok * D + d_off];
        float s_prev = (t > 0) ? s_hist[(tok - 1) * D + d_off] : 0.0f;
        float dy = dout[tok * D + d_off];

        // Gate backward: out = SiLU(g) * s_cur
        dp[2 * D + d_off] = dy * s_cur * d_silu_grad(g);
        ds += dy * d_silu(g);

        float un = sqrtf(warp_sum(ur * ur) + 1e-12f);
        float u = ur / un;
        float ab = bd[tok * (2 * H) + h];
        float ad = bd[tok * (2 * H) + H + h];
        float sb = d_sig(ab), sd = d_sig(ad);
        float beta = 2.0f * sb;
        float dec  = 0.05f + 0.94f * sd;

        float dot_us = warp_sum(u * s_prev);
        float dot_du = warp_sum(ds * u);
        float href = s_prev - beta * dot_us * u;

        // Gradients w.r.t. v, dec, beta
        dp[d_off] = ds * (1.0f - dec);
        float d_dec  = warp_sum(ds * (href - v));
        float d_beta = -dec * dot_du * dot_us;
        if (lane == 0) {
            dbd[tok * (2 * H) + h]     = d_beta * 2.0f * sb * (1.0f - sb);
            dbd[tok * (2 * H) + H + h] = d_dec  * 0.94f * sd * (1.0f - sd);
        }

        // Gradient w.r.t. unit u -> unnormalized ur
        float du = -dec * beta * (ds * dot_us + dot_du * s_prev);
        float dot_du_u = warp_sum(du * u);
        dp[D + d_off] = (du - dot_du_u * u) / un;

        // Propagate adjoint ds to t-1: ds_prev = dec * (ds - beta * dot(ds, u) * u)
        ds = dec * (ds - beta * dot_du * u);
    }
}

// =============================================================================
// 5. Cross-Entropy Loss (256-Byte Vocab), Residual Add, Barzakh Projection & AdamW
// =============================================================================
__global__ void k_ce_loss_bwd(
    const float* __restrict__ logits, // [M, 256]
    const uint8_t* __restrict__ tgt,  // [M]
    float* __restrict__ dlogits,      // [M, 256]
    float* __restrict__ loss_sum,     // [1]
    int M, float inv_M, float grad_scale = -1.0f)
{
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 256 threads = 1 thread per byte value 0..255!
    __shared__ float sred[8], smax, sinv;

    float v = logits[(size_t)m * 256 + tid];
    float wm = warp_max(v);
    if ((tid & 31) == 0) sred[tid >> 5] = wm;
    __syncthreads();
    if (tid == 0) {
        float mx = sred[0];
        for (int i = 1; i < 8; ++i) mx = fmaxf(mx, sred[i]);
        smax = mx;
    }
    __syncthreads();

    float e = expf(v - smax);
    float ws = warp_sum(e);
    if ((tid & 31) == 0) sred[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float su = 0.0f;
        for (int i = 0; i < 8; ++i) su += sred[i];
        sinv = 1.0f / fmaxf(su, 1e-12f);
    }
    __syncthreads();

    float p = e * sinv;
    int y = (int)tgt[m];
    float gs = (grad_scale > 0.0f) ? grad_scale : inv_M;
    if (dlogits) dlogits[(size_t)m * 256 + tid] = (p - ((tid == y) ? 1.0f : 0.0f)) * gs;
    if (loss_sum && tid == y) atomicAdd(loss_sum, -logf(fmaxf(p, 1e-12f)) * inv_M);
}

__global__ void k_add_vec(float* __restrict__ dst, const float* __restrict__ a, const float* __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = a[i] + b[i];
}
__global__ void k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// Barzakh Nullspace Post-Optimizer Delta Projection:
// Given W_old [N, K], W_new [N, K], and orthonormal basis U [K, R_basis] (stored row-major [R_basis, K]):
//   dw = W_new - W_old;  W_new = W_old + dw - strength * (dw @ U^T) @ U
// Protects crystallized core knowledge directions during continual --sleep updates!
__global__ void k_barzakh_project_delta(
    const float* __restrict__ W_old, float* __restrict__ W_new,
    const float* __restrict__ U_rows, // [R_basis, K] orthonormal rows
    int N, int K, int R_basis, float strength)
{
    int n = blockIdx.x;
    if (n >= N) return;
    int tid = threadIdx.x;
    extern __shared__ float s_buf[]; // [K] holds dw[n, :]
    float* dw = s_buf;
    const float* wo = W_old + (size_t)n * K;
    float* wn = W_new + (size_t)n * K;

    for (int k = tid; k < K; k += blockDim.x) dw[k] = wn[k] - wo[k];
    __syncthreads();

    __shared__ float sred[4], sdot;
    for (int r = 0; r < R_basis; ++r) {
        const float* ur = U_rows + (size_t)r * K;
        float dot = 0.0f;
        for (int k = tid; k < K; k += blockDim.x) dot += dw[k] * ur[k];
        dot = warp_sum(dot);
        if ((tid & 31) == 0) sred[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0) sdot = (sred[0] + sred[1] + sred[2] + sred[3]) * strength;
        __syncthreads();
        float sc = sdot;
        for (int k = tid; k < K; k += blockDim.x) dw[k] -= sc * ur[k];
        __syncthreads();
    }
    for (int k = tid; k < K; k += blockDim.x) wn[k] = wo[k] + dw[k];
}

__global__ void k_grad_norm_sq(const float* __restrict__ g, float* __restrict__ out_sq, int n) {
    __shared__ float s[8];
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float v = g[i]; acc += v * v;
    }
    acc = warp_sum(acc);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) atomicAdd(out_sq, v);
    }
}

__global__ void k_adamw_step(
    float* __restrict__ w, float* __restrict__ m, float* __restrict__ v,
    const float* __restrict__ g, const uint8_t* __restrict__ decay,
    float lr, float wd, float b1, float b2, float bc1, float bc2, float g_scale, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * g_scale;
    float mi = b1 * m[i] + (1.0f - b1) * gi;
    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi; v[i] = vi;
    float wi = w[i];
    if (decay[i]) wi *= (1.0f - lr * wd);
    wi -= lr * (mi / bc1) / (sqrtf(vi / bc2) + 1e-8f);
    w[i] = wi;
}

} // namespace cb4
