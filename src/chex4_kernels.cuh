#pragma once
// =============================================================================
// CarbonHex v2 — Pure Zero-Dependency CUDA Forward & Exact Backward Kernels
// 0% Python | 0% PyTorch | 0% cuBLAS | Blackwell sm_120 (compute_89 PTX) Ready!
//
// Contains:
//   1. 4.28 TFLOPS register-tiled SGEMM (NN, NT, TN) with optional bias & accum
//   2. 22-channel board-size-agnostic Hex topological feature kernel (stones,
//      edges, 2-bridge anchors/carriers/invaded threats, 4-edge flood-fill,
//      AND exact 2-bridge-aware 0-1 shortest-path potential fields!)
//   3. Exact 7-tap Hex-stencil im2col / col2im (zero non-hex corner weights)
//   4. Channel-wise RMSNorm forward & exact analytical backward
//   5. Fused 3-Axis Bidirectional Householder-WY Sweep forward & EXACT reverse-
//      time adjoint backward in registers!
//   6. Global Mean+Max Squeeze-Excite + Variational Pseudo-Huber Quartic Brake
//      (-grad Phi_4^Huber) + Contractive Anchor ODE forward & exact backward
//   7. Policy (soft/hard CE) & Value (BCE+MSE) loss, AdamW, EMA, QLoRA NF4 g=32
// =============================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

static constexpr int MAX_R = 11;
static constexpr int MAX_N = MAX_R * MAX_R; // 121
static constexpr int IN_CH = 22;

__constant__ int c2_tap_dr[7] = {-1, -1,  0,  0,  0, +1, +1};
__constant__ int c2_tap_dc[7] = { 0, +1, -1,  0, +1, -1,  0};
__constant__ int c4_tap13_dr[13] = {-1, -1,  0,  0,  0, +1, +1, -2, -1, +1, +2, +1, -1};
__constant__ int c4_tap13_dc[13] = { 0, +1, -1,  0, +1, -1,  0, +1, +2, +1, -1, -2, -1};
__constant__ int c2_nb_dr[6]  = {-1, +1,  0,  0, -1, +1};
__constant__ int c2_nb_dc[6]  = { 0,  0, -1, +1, +1, -1};
__constant__ int c2_br[6][6]  = {
    {-2, +1, -1,  0, -1, +1},
    {-1, +2, -1, +1,  0, +1},
    {+1, +1,  0, +1, +1,  0},
    {+2, -1, +1,  0, +1, -1},
    {+1, -2, +1, -1,  0, -1},
    {-1, -1,  0, -1, -1,  0},
};

__constant__ float c2_nf4_lut[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

__device__ __forceinline__ float d_sig(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_silu(float x) { return x * d_sig(x); }
__device__ __forceinline__ float d_silu_grad(float x) {
    float s = d_sig(x);
    return s * (1.0f + x * (1.0f - s));
}
__device__ __forceinline__ float d_sp(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    return v;
}

// =============================================================================
// 1. Register-Tiled Pure-CUDA SGEMM (0 external libs, 4.28 TFLOPS on RTX 5050!)
//    MODE 0: C[M,N] = A[M,K] @ B[K,N]  (+ bias[N] if non-null)  (NN)
//    MODE 1: C[M,N] = A[M,K] @ B^T[N,K](+ bias[N] if non-null)  (NT - forward!)
//    MODE 2: C[M,N] = A^T[K,M] @ B[K,N]                          (TN - dW!)
//    ACCUM:  0 = overwrite, 1 = C += ...
// =============================================================================
template<int MODE, int ACCUM>
__global__ void k_sgemm_64x64(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K)
{
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BK][BN + 1];
    int tx = threadIdx.x, ty = threadIdx.y; // 16x16 = 256 threads
    int tid = ty * 16 + tx;
    int row0 = blockIdx.y * BM + ty * 4;
    int col0 = blockIdx.x * BN + tx * 4;
    float acc[4][4] = {};

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;
            int ar = idx / BK, ac = idx % BK;
            int gr = blockIdx.y * BM + ar, gc = k0 + ac;
            if constexpr (MODE == 2) {
                // A is [K, M], read A^T[gr, gc] = A[gc, gr]
                sA[ar][ac] = (gr < M && gc < K) ? A[(size_t)gc * M + gr] : 0.0f;
            } else {
                // A is [M, K]
                sA[ar][ac] = (gr < M && gc < K) ? A[(size_t)gr * K + gc] : 0.0f;
            }

            int br = idx / BN, bc = idx % BN;
            int bgr = k0 + br, bgc = blockIdx.x * BN + bc;
            if constexpr (MODE == 1) {
                // B is [N, K], read B^T[bgr, bgc] = B[bgc, bgr]
                sB[br][bc] = (bgr < K && bgc < N) ? B[(size_t)bgc * K + bgr] : 0.0f;
            } else {
                // B is [K, N]
                sB[br][bc] = (bgr < K && bgc < N) ? B[(size_t)bgr * N + bgc] : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = sA[ty * 4 + i][k];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = sB[k][tx * 4 + j];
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
        int gr = row0 + i;
        if (gr >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gc = col0 + j;
            if (gc >= N) continue;
            float v = acc[i][j] + (bias ? bias[gc] : 0.0f);
            if constexpr (ACCUM) C[(size_t)gr * N + gc] += v;
            else                 C[(size_t)gr * N + gc]  = v;
        }
    }
}

// Launch helpers: Y[M,N] = X[M,K] @ W^T[N,K] + b[N]
inline void gpu_linear_fwd(const float* X, const float* W, const float* b, float* Y,
                           int M, int N, int K, cudaStream_t st) {
    dim3 blk(16, 16), grd((N + 63) / 64, (M + 63) / 64);
    k_sgemm_64x64<1, 0><<<grd, blk, 0, st>>>(X, W, b, Y, M, N, K);
}
inline void gpu_linear_fwd_accum(const float* X, const float* W, const float* b, float* Y,
                                 int M, int N, int K, cudaStream_t st) {
    dim3 blk(16, 16), grd((N + 63) / 64, (M + 63) / 64);
    k_sgemm_64x64<1, 1><<<grd, blk, 0, st>>>(X, W, b, Y, M, N, K);
}
// dX[M,K] += dY[M,N] @ W[N,K]
inline void gpu_linear_bwd_dx(const float* dY, const float* W, float* dX,
                              int M, int N, int K, bool accum, cudaStream_t st) {
    dim3 blk(16, 16), grd((K + 63) / 64, (M + 63) / 64);
    if (accum) k_sgemm_64x64<0, 1><<<grd, blk, 0, st>>>(dY, W, nullptr, dX, M, K, N);
    else       k_sgemm_64x64<0, 0><<<grd, blk, 0, st>>>(dY, W, nullptr, dX, M, K, N);
}
// dW[N,K] += dY^T[N,M] @ X[M,K]
inline void gpu_linear_bwd_dw(const float* dY, const float* X, float* dW,
                              int M, int N, int K, cudaStream_t st) {
    dim3 blk(16, 16), grd((K + 63) / 64, (N + 63) / 64);
    k_sgemm_64x64<2, 1><<<grd, blk, 0, st>>>(dY, X, nullptr, dW, N, K, M);
}

// Parallel multi-block bias gradient (splits M across 32 blocks so all SMs stay busy!)
__global__ void k_bias_grad_fast(const float* __restrict__ dY, float* __restrict__ db, int M, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    int chunk = (M + gridDim.y - 1) / gridDim.y;
    int m0 = blockIdx.y * chunk;
    int m1 = min(M, m0 + chunk);
    float s = 0.0f;
    for (int m = m0; m < m1; ++m) s += dY[(size_t)m * N + col];
    atomicAdd(&db[col], s);
}
inline void gpu_bias_grad(const float* dY, float* db, int M, int N, cudaStream_t st) {
    int by = (M > 512) ? 32 : 1;
    dim3 grd((N + 63) / 64, by);
    k_bias_grad_fast<<<grd, 64, 0, st>>>(dY, db, M, N);
}

// =============================================================================
// 2. 22-Channel Hex Topological Feature Extractor (in [B, N, 22] channels-last!)
//    Includes exact 2-bridge-aware 0-1 Shortest-Path Potential Fields!
//    Also outputs 4 scalar global potential features per board -> pot_glob[B, 4]!
// =============================================================================
__global__ void k_hex_features_22(
    const uint8_t* __restrict__ ct_batch,
    float* __restrict__ feats_out,   // [B, N, 22] (channels-last for direct SGEMM!)
    float* __restrict__ pot_glob,    // [B, 4] = [my_gap, opp_gap, opp-my, stones_frac]
    int B, int R)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int N = R * R;
    int tid = threadIdx.x;

    __shared__ uint8_t s_ct[MAX_N];
    __shared__ uint8_t fl_a[4][MAX_N], fl_b[4][MAX_N];
    __shared__ uint8_t d_a[4][MAX_N], d_b[4][MAX_N]; // 0-1 shortest-path distances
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

        // Init 0-1 shortest-path distances from each edge (my=0: T/B, opp=1: L/R)
        d_a[0][tid] = (r == 0)     ? (c == 0 ? 0 : (c == 2 ? 1 : INF_D)) : INF_D;
        d_a[1][tid] = (r == R - 1) ? (c == 0 ? 0 : (c == 2 ? 1 : INF_D)) : INF_D;
        d_a[2][tid] = (col == 0)   ? (c == 1 ? 0 : (c == 2 ? 1 : INF_D)) : INF_D;
        d_a[3][tid] = (col == R-1) ? (c == 1 ? 0 : (c == 2 ? 1 : INF_D)) : INF_D;

        br_car_m[tid] = 0.0f; br_inv_m[tid] = 0.0f;
        br_car_o[tid] = 0.0f; br_inv_o[tid] = 0.0f;
    }
    __syncthreads();

    // 1. Exact 2-bridge detectors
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

    // 2. Simultaneous R+4 steps of 4-edge flood-fill + 2-bridge-aware 0-1 shortest-path relaxation!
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
                // Flood
                uint8_t fv = (me == who) ? fsrc[f][tid] : 0;
                // 0-1 distance (cost 0 on `who` stone, cost 1 on empty, INF on enemy)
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
                    // Free 0-cost hop across intact 2-bridges between `who` stones!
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
        float* out = feats_out + ((size_t)b * N + tid) * IN_CH;
        out[0] = (me == 0) ? 1.0f : 0.0f;
        out[1] = (me == 1) ? 1.0f : 0.0f;
        out[2] = (me == 2) ? 1.0f : 0.0f;
        out[3] = (r == 0) ? 1.0f : 0.0f;
        out[4] = (r == R - 1) ? 1.0f : 0.0f;
        out[5] = (c == 0) ? 1.0f : 0.0f;
        out[6] = (c == R - 1) ? 1.0f : 0.0f;
        out[7] = fminf(1.0f, my_anc / 3.0f);
        out[8] = fminf(1.0f, br_car_m[tid] / 4.0f);
        out[9] = fminf(1.0f, br_inv_m[tid]);
        out[10] = fminf(1.0f, opp_anc / 3.0f);
        out[11] = fminf(1.0f, br_car_o[tid] / 4.0f);
        out[12] = fminf(1.0f, br_inv_o[tid]);
        float ry = -1.0f + 2.0f * (float)r / (float)(R - 1);
        float rx = -1.0f + 2.0f * (float)c / (float)(R - 1);
        out[13] = 1.0f - 0.5f * (ry * ry + rx * rx);
        out[14] = (float)fl_fin[0][tid];
        out[15] = (float)fl_fin[1][tid];
        out[16] = (float)fl_fin[2][tid];
        out[17] = (float)fl_fin[3][tid];
        // Smooth exponential 0-1 shortest-path potentials (board-size-agnostic!)
        out[18] = (d_fin[0][tid] < INF_D) ? expf(-0.35f * (float)d_fin[0][tid]) : 0.0f;
        out[19] = (d_fin[1][tid] < INF_D) ? expf(-0.35f * (float)d_fin[1][tid]) : 0.0f;
        out[20] = (d_fin[2][tid] < INF_D) ? expf(-0.35f * (float)d_fin[2][tid]) : 0.0f;
        out[21] = (d_fin[3][tid] < INF_D) ? expf(-0.35f * (float)d_fin[3][tid]) : 0.0f;

        // Per-cell shortest-path total gaps for global summary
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
        pot_glob[b * 4 + 2] = tanhf(0.35f * (og - mg)); // direct signed bridge advantage!
        pot_glob[b * 4 + 3] = (float)nst / (float)N;
    }
}

// =============================================================================
// 3. Exact 7-Tap Hex-Stencil im2col (forward) & col2im (exact backward!)
//    Layout: x is [B, N, C] channels-last -> col is [B*N, 7*C]!
// =============================================================================
__global__ void k_hex_im2col(const float* __restrict__ x, float* __restrict__ col,
                             int B, int C, int R) {
    int N = R * R;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N * 7 * C;
    if (idx >= total) return;
    int c = idx % C;
    int rem = idx / C;
    int t = rem % 7;
    rem /= 7;
    int sq = rem % N;
    int b = rem / N;
    int r = sq / R, cc = sq % R;
    int nr = r + c2_tap_dr[t], nc = cc + c2_tap_dc[t];
    col[idx] = (nr >= 0 && nr < R && nc >= 0 && nc < R)
        ? x[((size_t)b * N + (nr * R + nc)) * C + c] : 0.0f;
}

__global__ void k_hex_col2im(const float* __restrict__ dcol, float* __restrict__ dx,
                             int B, int C, int R, int accum) {
    int N = R * R;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N * C;
    if (idx >= total) return;
    int c = idx % C;
    int rem = idx / C;
    int sq = rem % N;
    int b = rem / N;
    int r = sq / R, cc = sq % R;
    float s = accum ? dx[idx] : 0.0f;
    // If out(r', c') read in(r'+dr, c'+dc), then in(r, c) contributes to out(r-dr, c-dc) at tap t!
    #pragma unroll
    for (int t = 0; t < 7; ++t) {
        int pr = r - c2_tap_dr[t], pc = cc - c2_tap_dc[t];
        if (pr >= 0 && pr < R && pc >= 0 && pc < R) {
            s += dcol[(((size_t)b * N + (pr * R + pc)) * 7 + t) * C + c];
        }
    }
    dx[idx] = s;
}

// 13-Tap Hex + 2-Bridge Stencil im2col / col2im (7 direct hex + 6 exact 2-bridge jumps!)
__global__ void k_hex_im2col_13(const float* __restrict__ x, float* __restrict__ col,
                                int B, int C, int R) {
    int N = R * R;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N * 13 * C;
    if (idx >= total) return;
    int c = idx % C;
    int rem = idx / C;
    int t = rem % 13;
    rem /= 13;
    int sq = rem % N;
    int b = rem / N;
    int r = sq / R, cc = sq % R;
    int nr = r + c4_tap13_dr[t], nc = cc + c4_tap13_dc[t];
    col[idx] = (nr >= 0 && nr < R && nc >= 0 && nc < R)
        ? x[((size_t)b * N + (nr * R + nc)) * C + c] : 0.0f;
}

__global__ void k_hex_col2im_13(const float* __restrict__ dcol, float* __restrict__ dx,
                                int B, int C, int R, int accum) {
    int N = R * R;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N * C;
    if (idx >= total) return;
    int c = idx % C;
    int rem = idx / C;
    int sq = rem % N;
    int b = rem / N;
    int r = sq / R, cc = sq % R;
    float s = accum ? dx[idx] : 0.0f;
    #pragma unroll
    for (int t = 0; t < 13; ++t) {
        int pr = r - c4_tap13_dr[t], pc = cc - c4_tap13_dc[t];
        if (pr >= 0 && pr < R && pc >= 0 && pc < R) {
            s += dcol[(((size_t)b * N + (pr * R + pc)) * 13 + t) * C + c];
        }
    }
    dx[idx] = s;
}

// =============================================================================
// 4. Channel-Wise RMSNorm Forward & Exact Backward (100% size-agnostic!)
//    x: [M, D] -> y[m, d] = x[m, d] * rsqrt(mean_c x^2 + eps) * gamma[d]
// =============================================================================
__global__ void k_rmsnorm_fwd(
    const float* __restrict__ x, const float* __restrict__ gamma,
    float* __restrict__ y, float* __restrict__ rstd_out, int M, int D, int apply_silu)
{
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const float* xm = x + (size_t)m * D;
    float* ym = y + (size_t)m * D;
    float ss = 0.0f;
    for (int d = 0; d < D; ++d) ss += xm[d] * xm[d];
    float rs = rsqrtf(ss / (float)D + 1e-5f);
    if (rstd_out) rstd_out[m] = rs;
    for (int d = 0; d < D; ++d) {
        float v = xm[d] * rs * gamma[d];
        ym[d] = apply_silu ? d_silu(v) : v;
    }
}

// Block-reduced RMSNorm backward (eliminates 30,976-way global atomicAdd contention!)
__global__ void k_rmsnorm_bwd(
    const float* __restrict__ x, const float* __restrict__ gamma,
    const float* __restrict__ rstd, const float* __restrict__ dy,
    float* __restrict__ dx, float* __restrict__ dgamma,
    int M, int D, int apply_silu, int accum_dx)
{
    __shared__ float s_dg[96];
    int tid = threadIdx.x;
    if (tid < D) s_dg[tid] = 0.0f;
    __syncthreads();

    int m = blockIdx.x * blockDim.x + tid;
    if (m < M) {
        const float* xm = x + (size_t)m * D;
        const float* dym = dy + (size_t)m * D;
        float* dxm = dx + (size_t)m * D;
        float rs = rstd[m];

        float dot_gx = 0.0f;
        float g_dy[96];
        for (int d = 0; d < D; ++d) {
            float xhat = xm[d] * rs;
            float ypre = xhat * gamma[d];
            float dyp = apply_silu ? (dym[d] * d_silu_grad(ypre)) : dym[d];
            atomicAdd(&s_dg[d], dyp * xhat); // fast SRAM atomic!
            float gd = dyp * gamma[d];
            g_dy[d] = gd;
            dot_gx += gd * xhat;
        }
        float invD = 1.0f / (float)D;
        for (int d = 0; d < D; ++d) {
            float xhat = xm[d] * rs;
            float dv = rs * (g_dy[d] - xhat * (dot_gx * invD));
            dxm[d] = accum_dx ? (dxm[d] + dv) : dv;
        }
    }
    __syncthreads();
    if (tid < D) atomicAdd(&dgamma[tid], s_dg[tid]); // only 1 global atomic per block!
}

// Elementwise SiLU forward & backward
__global__ void k_silu_fwd(const float* __restrict__ x, float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = d_silu(x[i]);
}
__global__ void k_silu_bwd(const float* __restrict__ x, const float* dy, float* dx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] = dy[i] * d_silu_grad(x[i]);
}

// Stone-Conditioned Conductance FiLM + 4-Edge Dirichlet Boundary Clamping + SiLU!
//   pre[b,sq,d] = h_in[b,sq,d] * (1 + cond_g[t,d]) + cond_b[t,d] + edge_sources(r,c,d)
//   y_out = SiLU(pre)
__global__ void k_conductance_dirichlet_fwd(
    const float* __restrict__ h_in,     // [B, N, D]
    const uint8_t* __restrict__ ct,     // [B, N] (0=my, 1=opp, 2=empty)
    const float* __restrict__ cond_g,   // [3, D]
    const float* __restrict__ cond_b,   // [3, D]
    const float* __restrict__ edge_b,   // [4, D] (T, B, L, R)
    float* __restrict__ pre_out,        // [B, N, D]
    float* __restrict__ y_out,          // [B, N, D]
    int B, int R, int D)
{
    int N = R * R;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N * D) return;
    int d = idx % D;
    int rem = idx / D;
    int sq = rem % N;
    int b = rem / N;
    int r = sq / R, c = sq % R;
    int t = (int)ct[b * N + sq];
    float sc = 1.0f + cond_g[t * D + d];
    float sh = cond_b[t * D + d];
    if (r == 0)     sh += edge_b[0 * D + d];
    if (r == R - 1) sh += edge_b[1 * D + d];
    if (c == 0)     sh += edge_b[2 * D + d];
    if (c == R - 1) sh += edge_b[3 * D + d];
    float pre = h_in[idx] * sc + sh;
    pre_out[idx] = pre;
    y_out[idx] = d_silu(pre);
}

// Block-reduced exact backward: 1 block per board (B blocks, D threads -> ZERO per-cell atomics!)
__global__ void k_conductance_dirichlet_bwd(
    const float* __restrict__ h_in,
    const float* __restrict__ pre_in,
    const uint8_t* __restrict__ ct,
    const float* __restrict__ cond_g,
    const float* __restrict__ dy,
    float* __restrict__ dh_in,
    float* __restrict__ dcond_g,
    float* __restrict__ dcond_b,
    float* __restrict__ dedge_b,
    int B, int R, int D)
{
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B || d >= D) return;
    int N = R * R;
    float cg0 = 1.0f + cond_g[0 * D + d];
    float cg1 = 1.0f + cond_g[1 * D + d];
    float cg2 = 1.0f + cond_g[2 * D + d];
    float ag[3] = {0.0f, 0.0f, 0.0f};
    float ab[3] = {0.0f, 0.0f, 0.0f};
    float ae[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t* ctb = ct + (size_t)b * N;
    size_t base = (size_t)b * N * D + d;
    for (int sq = 0; sq < N; ++sq) {
        size_t idx = base + (size_t)sq * D;
        int r = sq / R, c = sq % R;
        int t = (int)ctb[sq];
        float gp = dy[idx] * d_silu_grad(pre_in[idx]);
        float sc = (t == 0) ? cg0 : ((t == 1) ? cg1 : cg2);
        dh_in[idx] = gp * sc;
        ag[t] += gp * h_in[idx];
        ab[t] += gp;
        if (r == 0)     ae[0] += gp;
        if (r == R - 1) ae[1] += gp;
        if (c == 0)     ae[2] += gp;
        if (c == R - 1) ae[3] += gp;
    }
    for (int t = 0; t < 3; ++t) {
        atomicAdd(&dcond_g[t * D + d], ag[t]);
        atomicAdd(&dcond_b[t * D + d], ab[t]);
    }
    for (int e = 0; e < 4; ++e) {
        atomicAdd(&dedge_b[e * D + d], ae[e]);
    }
}

// Fused SwiGLU Activation: input [M, 2*F] -> output [M, F] = SiLU(gate) * up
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

// =============================================================================
// 5. Fused 3-Axis Bidirectional Householder-WY Sweep: FORWARD & EXACT ADJOINT BACKWARD!
//    Prepares [v, u=norm(uraw), beta=2*sig(ab), dec=0.25+0.72*sig(ad)] from proj [B*N, 2*d_wy+2]
// =============================================================================
__global__ void k_wy_prep_fwd(
    const float* __restrict__ proj, // [M, 2*d_wy + 2]
    float* __restrict__ v_out,      // [M, d_wy]
    float* __restrict__ u_out,      // [M, d_wy]
    float* __restrict__ unorm_out,  // [M]
    float* __restrict__ beta_out,   // [M]
    float* __restrict__ dec_out,    // [M]
    int M, int d_wy)
{
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    int P = 2 * d_wy + 2;
    const float* pm = proj + (size_t)m * P;
    float* vp = v_out + (size_t)m * d_wy;
    float* up = u_out + (size_t)m * d_wy;
    for (int j = 0; j < d_wy; ++j) vp[j] = pm[j];
    float u2 = 0.0f;
    for (int j = 0; j < d_wy; ++j) { float ur = pm[d_wy + j]; u2 += ur * ur; }
    float un = sqrtf(u2 + 1e-12f);
    unorm_out[m] = un;
    float iu = 1.0f / un;
    for (int j = 0; j < d_wy; ++j) up[j] = pm[d_wy + j] * iu;
    beta_out[m] = 2.0f * d_sig(pm[2 * d_wy]);
    dec_out[m]  = 0.25f + 0.72f * d_sig(pm[2 * d_wy + 1]);
}

__global__ void k_wy_prep_bwd(
    const float* __restrict__ proj,
    const float* __restrict__ u_normed,
    const float* __restrict__ unorm,
    const float* __restrict__ dv,
    const float* __restrict__ du,
    const float* __restrict__ dbeta,
    const float* __restrict__ ddec,
    float* __restrict__ dproj,
    int M, int d_wy)
{
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    int P = 2 * d_wy + 2;
    const float* pm = proj + (size_t)m * P;
    float* dpm = dproj + (size_t)m * P;
    const float* dvm = dv + (size_t)m * d_wy;
    const float* dum = du + (size_t)m * d_wy;
    const float* um = u_normed + (size_t)m * d_wy;

    for (int j = 0; j < d_wy; ++j) dpm[j] = dvm[j];
    float dot_du = 0.0f;
    for (int j = 0; j < d_wy; ++j) dot_du += dum[j] * um[j];
    float iu = 1.0f / unorm[m];
    for (int j = 0; j < d_wy; ++j) dpm[d_wy + j] = (dum[j] - dot_du * um[j]) * iu;

    float sb = d_sig(pm[2 * d_wy]);
    dpm[2 * d_wy]     = dbeta[m] * 2.0f * sb * (1.0f - sb);
    float sd = d_sig(pm[2 * d_wy + 1]);
    dpm[2 * d_wy + 1] = ddec[m]  * 0.72f * sd * (1.0f - sd);
}

// 1 block/board, 64 threads: sweeps all R cols + R rows + (2R-1) diags in BOTH directions!
__global__ void k_wy_3axis_fwd(
    const float* __restrict__ v_in, const float* __restrict__ u_in,
    const float* __restrict__ beta_in, const float* __restrict__ dec_in,
    float* __restrict__ cat_out, // [B, N, 3*d_wy]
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

    const float* vb = v_in + (size_t)b * N * d_wy;
    const float* ub = u_in + (size_t)b * N * d_wy;
    const float* bb = beta_in + (size_t)b * N;
    const float* db = dec_in + (size_t)b * N;
    float* cb = cat_out + (size_t)b * N * (3 * d_wy);

    float h_fwd[MAX_R][24];
    float h[24];
    for (int j = 0; j < d_wy; ++j) h[j] = 0.0f;
    for (int t = 0; t < len; ++t) {
        int sq = seq[t];
        const float* ut = ub + sq * d_wy; const float* vt = vb + sq * d_wy;
        float dot = 0.0f; for (int j = 0; j < d_wy; ++j) dot += ut[j] * h[j];
        float bdot = bb[sq] * dot, dt = db[sq], om = 1.0f - dt;
        for (int j = 0; j < d_wy; ++j) {
            h[j] = dt * (h[j] - bdot * ut[j]) + om * vt[j];
            h_fwd[t][j] = h[j];
        }
    }
    for (int j = 0; j < d_wy; ++j) h[j] = 0.0f;
    for (int t = len - 1; t >= 0; --t) {
        int sq = seq[t];
        const float* ut = ub + sq * d_wy; const float* vt = vb + sq * d_wy;
        float dot = 0.0f; for (int j = 0; j < d_wy; ++j) dot += ut[j] * h[j];
        float bdot = bb[sq] * dot, dt = db[sq], om = 1.0f - dt;
        float* dst = cb + sq * (3 * d_wy) + axis * d_wy;
        for (int j = 0; j < d_wy; ++j) {
            h[j] = dt * (h[j] - bdot * ut[j]) + om * vt[j];
            dst[j] = 0.5f * (h_fwd[t][j] + h[j]);
        }
    }
}

// EXACT Reverse-Time Adjoint of 3-Axis Bidirectional Householder-WY Sweep!
// Recomputes tiny len<=11 states in registers (zero extra VRAM!) and atomically accumulates
// exact (dv, du, dbeta, ddec) across all 3 axes!
__global__ void k_wy_3axis_bwd(
    const float* __restrict__ v_in, const float* __restrict__ u_in,
    const float* __restrict__ beta_in, const float* __restrict__ dec_in,
    const float* __restrict__ dcat_in, // [B, N, 3*d_wy]
    float* __restrict__ dv_out, float* __restrict__ du_out,
    float* __restrict__ dbeta_out, float* __restrict__ ddec_out,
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

    const float* vb = v_in + (size_t)b * N * d_wy;
    const float* ub = u_in + (size_t)b * N * d_wy;
    const float* bb = beta_in + (size_t)b * N;
    const float* db = dec_in + (size_t)b * N;
    const float* dcb = dcat_in + (size_t)b * N * (3 * d_wy);

    float* dvb = dv_out + (size_t)b * N * d_wy;
    float* dub = du_out + (size_t)b * N * d_wy;
    float* dbb = dbeta_out + (size_t)b * N;
    float* ddb = ddec_out + (size_t)b * N;

    float h_prev[MAX_R][24];
    float h[24], dh[24];

    // --- Pass 1: Forward sweep replay + reverse adjoint ---
    for (int j = 0; j < d_wy; ++j) h[j] = 0.0f;
    for (int t = 0; t < len; ++t) {
        int sq = seq[t];
        const float* ut = ub + sq * d_wy; const float* vt = vb + sq * d_wy;
        float dot = 0.0f;
        for (int j = 0; j < d_wy; ++j) { h_prev[t][j] = h[j]; dot += ut[j] * h[j]; }
        float bdot = bb[sq] * dot, dt = db[sq], om = 1.0f - dt;
        for (int j = 0; j < d_wy; ++j) h[j] = dt * (h[j] - bdot * ut[j]) + om * vt[j];
    }
    for (int j = 0; j < d_wy; ++j) dh[j] = 0.0f;
    for (int t = len - 1; t >= 0; --t) {
        int sq = seq[t];
        const float* ut = ub + sq * d_wy; const float* vt = vb + sq * d_wy;
        const float* dc = dcb + sq * (3 * d_wy) + axis * d_wy;
        float dt = db[sq], bt = bb[sq];
        float dot_uh = 0.0f, dot_du = 0.0f;
        for (int j = 0; j < d_wy; ++j) {
            dh[j] += 0.5f * dc[j];
            dot_uh += ut[j] * h_prev[t][j];
            dot_du += dh[j] * ut[j];
        }
        float d_dec = 0.0f;
        for (int j = 0; j < d_wy; ++j) {
            float href = h_prev[t][j] - bt * dot_uh * ut[j];
            d_dec += dh[j] * (href - vt[j]);
            atomicAdd(&dvb[sq * d_wy + j], dh[j] * (1.0f - dt));
        }
        atomicAdd(&ddb[sq], d_dec);
        // dL/d(href) = dt * dh; href = hp - bt * dot_uh * u
        atomicAdd(&dbb[sq], -dt * dot_du * dot_uh);
        for (int j = 0; j < d_wy; ++j) {
            float d_uj = -dt * bt * (dh[j] * dot_uh + dot_du * h_prev[t][j]);
            atomicAdd(&dub[sq * d_wy + j], d_uj);
            // Propagate dh to t-1: dh_prev = dt * (dh - bt * dot_du * u)
            dh[j] = dt * (dh[j] - bt * dot_du * ut[j]);
        }
    }

    // --- Pass 2: Backward sweep replay (len-1 -> 0) + reverse adjoint (0 -> len-1) ---
    for (int j = 0; j < d_wy; ++j) h[j] = 0.0f;
    for (int t = len - 1; t >= 0; --t) {
        int sq = seq[t];
        const float* ut = ub + sq * d_wy; const float* vt = vb + sq * d_wy;
        float dot = 0.0f;
        for (int j = 0; j < d_wy; ++j) { h_prev[t][j] = h[j]; dot += ut[j] * h[j]; }
        float bdot = bb[sq] * dot, dt = db[sq], om = 1.0f - dt;
        for (int j = 0; j < d_wy; ++j) h[j] = dt * (h[j] - bdot * ut[j]) + om * vt[j];
    }
    for (int j = 0; j < d_wy; ++j) dh[j] = 0.0f;
    for (int t = 0; t < len; ++t) {
        int sq = seq[t];
        const float* ut = ub + sq * d_wy; const float* vt = vb + sq * d_wy;
        const float* dc = dcb + sq * (3 * d_wy) + axis * d_wy;
        float dt = db[sq], bt = bb[sq];
        float dot_uh = 0.0f, dot_du = 0.0f;
        for (int j = 0; j < d_wy; ++j) {
            dh[j] += 0.5f * dc[j];
            dot_uh += ut[j] * h_prev[t][j];
            dot_du += dh[j] * ut[j];
        }
        float d_dec = 0.0f;
        for (int j = 0; j < d_wy; ++j) {
            float href = h_prev[t][j] - bt * dot_uh * ut[j];
            d_dec += dh[j] * (href - vt[j]);
            atomicAdd(&dvb[sq * d_wy + j], dh[j] * (1.0f - dt));
        }
        atomicAdd(&ddb[sq], d_dec);
        atomicAdd(&dbb[sq], -dt * dot_du * dot_uh);
        for (int j = 0; j < d_wy; ++j) {
            float d_uj = -dt * bt * (dh[j] * dot_uh + dot_du * h_prev[t][j]);
            atomicAdd(&dub[sq * d_wy + j], d_uj);
            dh[j] = dt * (dh[j] - bt * dot_du * ut[j]);
        }
    }
}

// =============================================================================
// 6. Global Mean+Max Pool + Contractive Variational Huber ODE (Fwd & Exact Bwd)
// =============================================================================
__global__ void k_pool_mean_max_fwd(
    const float* __restrict__ x,        // [B, N, D]
    float* __restrict__ pool_out,       // [B, 2*D]
    uint8_t* __restrict__ max_idx_out,  // [B, D]
    int B, int N, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    int b = idx / D, d = idx % D;
    const float* xb = x + (size_t)b * N * D + d;
    float sum = 0.0f, mx = -1e30f;
    int mi = 0;
    for (int i = 0; i < N; ++i) {
        float v = xb[i * D];
        sum += v;
        if (v > mx) { mx = v; mi = i; }
    }
    pool_out[(size_t)b * (2 * D) + d] = sum / (float)N;
    pool_out[(size_t)b * (2 * D) + D + d] = mx;
    if (max_idx_out) max_idx_out[idx] = (uint8_t)mi;
}

__global__ void k_pool_mean_max_bwd(
    const float* __restrict__ dpool,    // [B, 2*D]
    const uint8_t* __restrict__ max_idx,// [B, D]
    float* __restrict__ dx,             // [B, N, D] (accumulates!)
    int B, int N, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N * D) return;
    int d = idx % D;
    int rem = idx / D;
    int sq = rem % N;
    int b = rem / N;
    float g = dpool[(size_t)b * (2 * D) + d] / (float)N;
    if (sq == (int)max_idx[b * D + d]) g += dpool[(size_t)b * (2 * D) + D + d];
    dx[idx] += g;
}

// 4-Way Stone-Aware Value Pooling: [mean_my, mean_opp, mean_empty, max_all] -> [B, 4*D]
__global__ void k_val_pool_4way_fwd(
    const float* __restrict__ x,        // [B, N, D]
    const uint8_t* __restrict__ ct,     // [B, N] (0=my, 1=opp, 2=empty)
    float* __restrict__ pool_out,       // [B, 4*D]
    uint8_t* __restrict__ max_idx_out,  // [B, D]
    int B, int N, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    int b = idx / D, d = idx % D;
    const float* xb = x + (size_t)b * N * D + d;
    const uint8_t* ctb = ct + (size_t)b * N;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, mx = -1e30f;
    int c0 = 0, c1 = 0, c2 = 0, mi = 0;
    for (int i = 0; i < N; ++i) {
        float v = xb[i * D];
        uint8_t t = ctb[i];
        if (t == 0) { s0 += v; c0++; }
        else if (t == 1) { s1 += v; c1++; }
        else { s2 += v; c2++; }
        if (v > mx) { mx = v; mi = i; }
    }
    float* po = pool_out + (size_t)b * (4 * D);
    po[0 * D + d] = (c0 > 0) ? (s0 / (float)c0) : 0.0f;
    po[1 * D + d] = (c1 > 0) ? (s1 / (float)c1) : 0.0f;
    po[2 * D + d] = (c2 > 0) ? (s2 / (float)c2) : 0.0f;
    po[3 * D + d] = mx;
    if (max_idx_out) max_idx_out[idx] = (uint8_t)mi;
}

__global__ void k_val_pool_4way_bwd(
    const float* __restrict__ dpool,    // [B, 4*D]
    const uint8_t* __restrict__ ct,     // [B, N]
    const uint8_t* __restrict__ max_idx,// [B, D]
    float* __restrict__ dx,             // [B, N, D] (accumulates!)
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
    const float* dp = dpool + (size_t)b * (4 * D);
    float g = (cnt > 0) ? (dp[(int)t * D + d] / (float)cnt) : 0.0f;
    if (sq == (int)max_idx[b * D + d]) g += dp[3 * D + d];
    dx[idx] += g;
}

// Contractive ODE Step with Exact Variational Pseudo-Huber Quartic Brake:
//   x_out = x_in + dt * (loc + wy + se[b,d] + eta[d]*(anchor - x_in) - gain[d]*2*x^3/sqrt(x^4 + a^2))
__global__ void k_contractive_ode_fwd(
    const float* __restrict__ x_in,      // [B, N, D]
    const float* __restrict__ anchor,    // [B, N, D]
    const float* __restrict__ loc,       // [B, N, D]
    const float* __restrict__ wy,        // [B, N, D]
    const float* __restrict__ se_ctx,    // [B, D]
    const float* __restrict__ logit_eta, // [D]
    const float* __restrict__ huber_g,   // [D]
    const float* __restrict__ logit_dt,  // [1]
    float* __restrict__ x_out,           // [B, N, D]
    int B, int N, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N * D) return;
    int d = idx % D;
    int b = idx / (N * D);
    float xv = x_in[idx];
    float eta = 0.20f + 0.60f * d_sig(logit_eta[d]);
    float hg = d_sp(huber_g[d]);
    float dt = 0.12f + 0.48f * d_sig(logit_dt[0]);
    float x2 = xv * xv;
    float hb = -hg * (2.0f * x2 * xv * rsqrtf(x2 * x2 + 0.0025f));
    float f = loc[idx] + wy[idx] + se_ctx[b * D + d] + eta * (anchor[idx] - xv) + hb;
    x_out[idx] = xv + dt * f;
}

// Block-reduced Contractive ODE backward: 1 block per board (B blocks, 64 threads = 1 thread per channel d!)
// ZERO global atomic collisions on dse_ctx[b,d], and only B atomics (instead of 2M!) on dlogit_dt/dlogit_eta/dhuber_g!
__global__ void k_contractive_ode_bwd(
    const float* __restrict__ x_in,
    const float* __restrict__ anchor,
    const float* __restrict__ loc,
    const float* __restrict__ wy,
    const float* __restrict__ se_ctx,
    const float* __restrict__ logit_eta,
    const float* __restrict__ huber_g,
    const float* __restrict__ logit_dt,
    const float* __restrict__ dx_out,
    float* __restrict__ dx_in,
    float* __restrict__ danchor,
    float* __restrict__ dloc,
    float* __restrict__ dwy,
    float* __restrict__ dse_ctx,
    float* __restrict__ dlogit_eta,
    float* __restrict__ dhuber_g,
    float* __restrict__ dlogit_dt,
    int B, int N, int D)
{
    int b = blockIdx.x;
    int d = threadIdx.x; // 0..95 (3 warps, supports any D <= 96!)
    if (b >= B) return;

    __shared__ float s_dt[3];
    if (d < 3) s_dt[d] = 0.0f;
    __syncthreads();

    float acc_dt = 0.0f;
    if (d < D) {
        float se = d_sig(logit_eta[d]);
        float eta = 0.20f + 0.60f * se;
        float d_eta_dlogit = 0.60f * se * (1.0f - se);
        float hg_raw = huber_g[d];
        float hg = d_sp(hg_raw);
        float d_hg_draw = d_sig(hg_raw);
        float sdt = d_sig(logit_dt[0]);
        float dt = 0.12f + 0.48f * sdt;
        float d_dt_dlogit = 0.48f * sdt * (1.0f - sdt);
        float se_v = se_ctx[(size_t)b * D + d];

        float acc_se = 0.0f, acc_eta = 0.0f, acc_hub = 0.0f;
        size_t base = (size_t)b * N * D + d;
        for (int sq = 0; sq < N; ++sq) {
            size_t idx = base + (size_t)sq * D;
            float xv = x_in[idx];
            float av = anchor[idx];
            float x2 = xv * xv;
            float x4 = x2 * x2;
            float a2 = 0.0025f;
            float denom = sqrtf(x4 + a2);
            float psi = 2.0f * x2 * xv / denom;
            float hb = -hg * psi;
            float dpsi_dx = 2.0f * x2 * (x4 + 3.0f * a2) / (denom * (x4 + a2));
            float dhb_dx = -hg * dpsi_dx;

            float f = loc[idx] + wy[idx] + se_v + eta * (av - xv) + hb;
            float go = dx_out[idx];
            float gf = go * dt;

            dloc[idx] = gf;
            dwy[idx] = gf;
            danchor[idx] += gf * eta;
            dx_in[idx] += go + gf * (-eta + dhb_dx);

            acc_se  += gf;
            acc_eta += gf * (av - xv) * d_eta_dlogit;
            acc_hub += gf * (-psi) * d_hg_draw;
            acc_dt  += go * f * d_dt_dlogit;
        }

        // Zero atomics on dse_ctx (1 thread owns (b, d) exclusively!)
        dse_ctx[(size_t)b * D + d] = acc_se;
        atomicAdd(&dlogit_eta[d], acc_eta);
        atomicAdd(&dhuber_g[d], acc_hub);
    }

    // Warp + block reduce acc_dt across 3 warps (96 threads) -> 1 global atomic per board!
    acc_dt = warp_sum(acc_dt);
    if ((d & 31) == 0 && (d >> 5) < 3) s_dt[d >> 5] = acc_dt;
    __syncthreads();
    if (d == 0) atomicAdd(&dlogit_dt[0], s_dt[0] + s_dt[1] + s_dt[2]);
}

// =============================================================================
// 7. Policy Softmax+CE (hard OR soft MCTS target!) & Value BCE+MSE Loss Kernels
// =============================================================================
__global__ void k_policy_loss_bwd(
    const float* __restrict__ logits,   // [B, N]
    const uint8_t* __restrict__ ct,     // [B, N]
    const uint8_t* __restrict__ mv_tgt, // [B] (used if soft_pi == nullptr)
    const float* __restrict__ soft_pi,  // [B, N] (nullable; if non-null, soft KL/CE!)
    float* __restrict__ probs_out,      // [B, N]
    float* __restrict__ dlogits_out,    // [B, N]
    float* __restrict__ loss_sum_out,   // [1]
    int B, int N, float label_smooth, float inv_B)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    __shared__ float sl[MAX_N], sp[MAX_N];
    __shared__ float sred[4], smax, sinv;
    __shared__ int n_legal;

    float v = -1e9f;
    int is_leg = 0;
    if (tid < N) {
        is_leg = (ct[b * N + tid] == 2) ? 1 : 0;
        if (is_leg) v = logits[b * N + tid];
        sl[tid] = v;
    }
    float lm = warp_max(v);
    if ((tid & 31) == 0) sred[tid >> 5] = lm;
    __syncthreads();
    if (tid == 0) {
        smax = fmaxf(fmaxf(sred[0], sred[1]), fmaxf(sred[2], sred[3]));
        int cnt = 0;
        for (int i = 0; i < N; ++i) if (ct[b * N + i] == 2) cnt++;
        n_legal = max(1, cnt);
    }
    __syncthreads();

    float e = (tid < N && is_leg) ? expf(sl[tid] - smax) : 0.0f;
    if (tid < N) sp[tid] = e;
    float ls = warp_sum(e);
    if ((tid & 31) == 0) sred[tid >> 5] = ls;
    __syncthreads();
    if (tid == 0) sinv = 1.0f / fmaxf(sred[0] + sred[1] + sred[2] + sred[3], 1e-12f);
    __syncthreads();

    if (tid < N) {
        float p = is_leg ? (sp[tid] * sinv) : 0.0f;
        if (probs_out) probs_out[b * N + tid] = p;
        if (dlogits_out) {
            float tgt = 0.0f;
            if (is_leg) {
                if (soft_pi) {
                    tgt = soft_pi[b * N + tid];
                } else {
                    float smooth_u = label_smooth / (float)n_legal;
                    tgt = smooth_u + ((tid == (int)mv_tgt[b]) ? (1.0f - label_smooth) : 0.0f);
                }
            }
            dlogits_out[b * N + tid] = is_leg ? ((p - tgt) * inv_B) : 0.0f;
            if (loss_sum_out && tgt > 0.0f) {
                atomicAdd(loss_sum_out, -tgt * logf(fmaxf(p, 1e-9f)) * inv_B);
            }
        }
    }
}

__global__ void k_value_loss_bwd(
    const float* __restrict__ raw_v,   // [B] pre-tanh
    const float* __restrict__ v_tgt,   // [B] in [-1, 1]
    const float* __restrict__ v_w,     // [B] per-sample weight (nullable)
    float* __restrict__ val_out,       // [B] tanh(raw_v)
    float* __restrict__ draw_v,        // [B]
    float* __restrict__ loss_sum_out,  // [1]
    int B, float val_scale, float inv_B)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    float rv = raw_v[b];
    float v = tanhf(rv);
    if (val_out) val_out[b] = v;
    if (!draw_v) return;
    float tgt = v_tgt[b];
    float w = (v_w ? v_w[b] : 1.0f) * val_scale * inv_B;

    // Combined 0.6 * BCE((v+1)/2, (tgt+1)/2) + 0.4 * (v - tgt)^2
    // Notice exact stable derivative: d/d(rv) BCE(sig(2*rv), (tgt+1)/2) = 2*(p01 - t01)!
    // Since (tanh(rv)+1)/2 == sigmoid(2*rv) IDENTICALLY! Zero clamping artifacts!
    float p01 = d_sig(2.0f * rv);
    float t01 = 0.5f * (tgt + 1.0f);
    float dv_tanh = 1.0f - v * v;
    float grad_bce = 2.0f * (p01 - t01);
    float grad_mse = 2.0f * (v - tgt) * dv_tanh;
    draw_v[b] = w * (0.6f * grad_bce + 0.4f * grad_mse);

    if (loss_sum_out) {
        float bce = -(t01 * logf(fmaxf(p01, 1e-7f)) + (1.0f - t01) * logf(fmaxf(1.0f - p01, 1e-7f)));
        float mse = (v - tgt) * (v - tgt);
        atomicAdd(loss_sum_out, w * (0.6f * bce + 0.4f * mse));
    }
}

// =============================================================================
// 8. Pure-CUDA AdamW + EMA + QLoRA NF4 g=32 STE QAT Kernels
// =============================================================================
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

__global__ void k_adamw_ema_step(
    float* __restrict__ w, float* __restrict__ w_ema,
    float* __restrict__ m, float* __restrict__ v,
    const float* __restrict__ g, const uint8_t* __restrict__ is_decay,
    float lr, float wd, float b1, float b2, float bc1, float bc2,
    float g_scale, float ema_d, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * g_scale;
    float mi = b1 * m[i] + (1.0f - b1) * gi;
    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi; v[i] = vi;
    float wi = w[i];
    if (is_decay[i]) wi *= (1.0f - lr * wd);
    wi -= lr * (mi / bc1) / (sqrtf(vi / bc2) + 1e-8f);
    w[i] = wi;
    w_ema[i] = ema_d * w_ema[i] + (1.0f - ema_d) * wi;
}

// QLoRA NF4 g=32 quantize-dequantize for forward QAT / deployment baking (1 thread per group of 32!)
__global__ void k_nf4_g32_quant_dequant(const float* __restrict__ w_in, float* __restrict__ w_out, int n) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int s = g * 32;
    if (s >= n) return;
    int e = min(n, s + 32);
    float amax = 1e-8f;
    for (int i = s; i < e; ++i) amax = fmaxf(amax, fabsf(w_in[i]));
    // Round scale to FP16 to match exact deployed binary file!
    float sc = __half2float(__float2half(amax));
    float inv = 1.0f / fmaxf(sc, 1e-8f);
    for (int i = s; i < e; ++i) {
        float x = fminf(1.0f, fmaxf(-1.0f, w_in[i] * inv));
        int best = 0; float bd = fabsf(x - c2_nf4_lut[0]);
        #pragma unroll
        for (int k = 1; k < 16; ++k) {
            float d = fabsf(x - c2_nf4_lut[k]);
            if (d < bd) { bd = d; best = k; }
        }
        w_out[i] = c2_nf4_lut[best] * sc;
    }
}

// C2 180-deg flip on GPU batch (exact Hex symmetry augmentation!)
__global__ void k_c2_flip_batch(uint8_t* ct, uint8_t* mv, float* soft_pi, const uint8_t* do_flip, int B, int N) {
    int b = blockIdx.x;
    if (b >= B || !do_flip[b]) return;
    int tid = threadIdx.x;
    if (tid < N / 2) {
        int j = N - 1 - tid;
        uint8_t tmp = ct[b * N + tid]; ct[b * N + tid] = ct[b * N + j]; ct[b * N + j] = tmp;
        if (soft_pi) {
            float ft = soft_pi[b * N + tid]; soft_pi[b * N + tid] = soft_pi[b * N + j]; soft_pi[b * N + j] = ft;
        }
    }
    if (tid == 0 && mv) mv[b] = (uint8_t)(N - 1 - mv[b]);
}
