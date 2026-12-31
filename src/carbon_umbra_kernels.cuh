#pragma once
// =============================================================================
// CarbonUmbra — Pure C++17 / CUDA 13.2 Blackwell sm_120a Geometric Kernels
// 0% Python | 0% PyTorch | 0% cuBLAS!
//
// Core Architecture (~115 KiB NF4 / ~210K params on 11x11 Isotropic Board):
//   - Stem: 3x3 Spatial Conv (10 -> 64) + SiLU
//   - 4x Zero-FFN CliffordNet Geometric Blocks (arXiv:2601.06793 on 11x11!):
//       1. RMSNorm(H)
//       2. Differential Local Spatial Context: C = DWConv3x3(H) - lam * H
//       3. Sparse-Rolling 1878 Clifford Geometric Product (shifts s = 1, 2):
//            Dot^(s)_c   = SiLU(H_c * C_{(c+s)%D})
//            Wedge^(s)_c = H_c * C_{(c+s)%D} - C_c * H_{(c+s)%D}
//       4. Linear projection [4*D -> D] + Gated Geometric Residual (GGR)
//   - 1x Global 4-Head Faraid L2-Cosine Self-Attention Block (121x121 instant
//       board-wide queen-ray broadcast — bypasses Lieb-Robinson locality!)
//   - Policy Head (64 -> 1 per cell = 121 logits) + Value Head (mean+max pool -> tanh)
// =============================================================================
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define UM_CHECK(call) do {                                                     \
    cudaError_t err__ = (call);                                                 \
    if (err__ != cudaSuccess) {                                                 \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n",                          \
                     __FILE__, __LINE__, cudaGetErrorString(err__));            \
        std::exit(1);                                                           \
    }                                                                           \
} while (0)

namespace umk {

static constexpr int BOARD_N = 11;
static constexpr int K_CELLS   = 121;
static constexpr int D       = 64;
static constexpr int HEADS   = 4;
static constexpr int HD      = D / HEADS; // 16

__device__ __forceinline__ float d_sig(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float d_silu(float x) {
    return x * d_sig(x);
}
__device__ __forceinline__ float d_silu_grad(float x) {
    float s = d_sig(x);
    return s * (1.0f + x * (1.0f - s));
}

// -----------------------------------------------------------------------------
// 1. Clean Tiled FP32 GEMM: C[M, N] = A[M, K] @ W[N, K]^T + bias[N]
//    plus exact backward dA[M, K] = dC[M, N] @ W[N, K]
//    and dW[N, K] += dC[M, N]^T @ A[M, K], db[N] += sum_m dC[m, n]
// -----------------------------------------------------------------------------
__global__ void k_linear_fwd(
    const float* __restrict__ A, const float* __restrict__ W, const float* __restrict__ b,
    float* __restrict__ C, int M, int N, int K)
{
    __shared__ float sA[16][17];
    __shared__ float sW[16][17];
    int m = blockIdx.y * 16 + threadIdx.y;
    int n = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        int ka = k0 + threadIdx.x;
        int kw = k0 + threadIdx.y;
        sA[threadIdx.y][threadIdx.x] = (m < M && ka < K) ? A[(size_t)m * K + ka] : 0.0f;
        sW[threadIdx.y][threadIdx.x] = (n < N && kw < K) ? W[(size_t)n * K + kw] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) acc = fmaf(sA[threadIdx.y][k], sW[k][threadIdx.x], acc);
        __syncthreads();
    }
    if (m < M && n < N) C[(size_t)m * N + n] = acc + (b ? b[n] : 0.0f);
}

__global__ void k_linear_bwd_da(
    const float* __restrict__ dC, const float* __restrict__ W,
    float* __restrict__ dA, int M, int N, int K, bool accum)
{
    __shared__ float sC[16][17];
    __shared__ float sW[16][17];
    int m = blockIdx.y * 16 + threadIdx.y;
    int k = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    for (int n0 = 0; n0 < N; n0 += 16) {
        int nc = n0 + threadIdx.x;
        int nw = n0 + threadIdx.y;
        sC[threadIdx.y][threadIdx.x] = (m < M && nc < N) ? dC[(size_t)m * N + nc] : 0.0f;
        sW[threadIdx.y][threadIdx.x] = (nw < N && k < K) ? W[(size_t)nw * K + k] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc = fmaf(sC[threadIdx.y][i], sW[i][threadIdx.x], acc);
        __syncthreads();
    }
    if (m < M && k < K) {
        if (accum) dA[(size_t)m * K + k] += acc;
        else       dA[(size_t)m * K + k]  = acc;
    }
}

__global__ void k_linear_bwd_dw(
    const float* __restrict__ dC, const float* __restrict__ A,
    float* __restrict__ dW, float* __restrict__ db, int M, int N, int K)
{
    __shared__ float sC[16][17];
    __shared__ float sA[16][17];
    int n = blockIdx.y * 16 + threadIdx.y;
    int k = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    for (int m0 = 0; m0 < M; m0 += 16) {
        int mc = m0 + threadIdx.x;
        int ma = m0 + threadIdx.y;
        sC[threadIdx.y][threadIdx.x] = (mc < M && n < N) ? dC[(size_t)mc * N + n] : 0.0f;
        sA[threadIdx.y][threadIdx.x] = (ma < M && k < K) ? A[(size_t)ma * K + k] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc = fmaf(sC[threadIdx.y][i], sA[i][threadIdx.x], acc);
        __syncthreads();
    }
    if (n < N && k < K) dW[(size_t)n * K + k] += acc;
    if (db && k == 0 && n < N) {
        float bacc = 0.0f;
        for (int m = 0; m < M; ++m) bacc += dC[(size_t)m * N + n];
        db[n] += bacc;
    }
}

inline void linear_fwd(const float* A, const float* W, const float* b, float* C, int M, int N, int K, cudaStream_t st) {
    dim3 gr((N + 15) / 16, (M + 15) / 16), bl(16, 16);
    k_linear_fwd<<<gr, bl, 0, st>>>(A, W, b, C, M, N, K);
}
inline void linear_bwd(const float* dC, const float* A, const float* W,
                       float* dA, float* dW, float* db, int M, int N, int K, bool acc_da, cudaStream_t st) {
    if (dA) {
        dim3 gr((K + 15) / 16, (M + 15) / 16), bl(16, 16);
        k_linear_bwd_da<<<gr, bl, 0, st>>>(dC, W, dA, M, N, K, acc_da);
    }
    if (dW) {
        dim3 gr((K + 15) / 16, (N + 15) / 16), bl(16, 16);
        k_linear_bwd_dw<<<gr, bl, 0, st>>>(dC, A, dW, db, M, N, K);
    }
}

// -----------------------------------------------------------------------------
// 2. 3x3 Spatial Stem Conv (Cin=10 -> Cout=D=64) on [B, 121, Cin] -> [B, 121, D]
// -----------------------------------------------------------------------------
__global__ void k_stem3x3_fwd(
    const float* __restrict__ in,  // [B, 10, 121]
    const float* __restrict__ w,   // [D, 10, 9]
    const float* __restrict__ b,   // [D]
    float* __restrict__ pre,       // [B, 121, D]
    float* __restrict__ out,       // [B, 121, D]
    int B, int Cin)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * K_CELLS * D;
    if (idx >= total) return;
    int c = idx % D;
    int bc = idx / D;
    int sq = bc % K_CELLS;
    int batch = bc / K_CELLS;
    int y = sq / BOARD_N, x = sq % BOARD_N;

    float acc = b[c];
    const float* wc = w + c * Cin * 9;
    const float* ib = in + (size_t)batch * Cin * K_CELLS;
    for (int ci = 0; ci < Cin; ++ci) {
        const float* plane = ib + ci * K_CELLS;
        const float* wci = wc + ci * 9;
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = y + dy;
            if (ny < 0 || ny >= BOARD_N) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = x + dx;
                if (nx < 0 || nx >= BOARD_N) continue;
                acc = fmaf(plane[ny * BOARD_N + nx], wci[(dy + 1) * 3 + (dx + 1)], acc);
            }
        }
    }
    pre[idx] = acc;
    out[idx] = d_silu(acc);
}

__global__ void k_stem3x3_bwd(
    const float* __restrict__ in,   // [B, 10, 121]
    const float* __restrict__ pre,  // [B, 121, D]
    const float* __restrict__ dout, // [B, 121, D]
    float* __restrict__ dw,         // [D, 10, 9] (atomicAdd)
    float* __restrict__ db,         // [D] (atomicAdd)
    int B, int Cin)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * K_CELLS * D;
    if (idx >= total) return;
    int c = idx % D;
    int bc = idx / D;
    int sq = bc % K_CELLS;
    int batch = bc / K_CELLS;
    int y = sq / BOARD_N, x = sq % BOARD_N;

    float dpre = dout[idx] * d_silu_grad(pre[idx]);
    atomicAdd(&db[c], dpre);
    float* dwc = dw + c * Cin * 9;
    const float* ib = in + (size_t)batch * Cin * K_CELLS;
    for (int ci = 0; ci < Cin; ++ci) {
        const float* plane = ib + ci * K_CELLS;
        float* dwci = dwc + ci * 9;
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = y + dy;
            if (ny < 0 || ny >= BOARD_N) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = x + dx;
                if (nx < 0 || nx >= BOARD_N) continue;
                float iv = plane[ny * BOARD_N + nx];
                if (iv != 0.0f) atomicAdd(&dwci[(dy + 1) * 3 + (dx + 1)], dpre * iv);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. RMSNorm over D=64 (1 block of 64 threads per spatial cell [B*121])
// -----------------------------------------------------------------------------
__global__ void k_rmsnorm_fwd(
    const float* __restrict__ x, const float* __restrict__ g,
    float* __restrict__ y, float* __restrict__ rstd, int M)
{
    int m = blockIdx.x;
    if (m >= M) return;
    int c = threadIdx.x; // 0..63
    __shared__ float sm[64];
    float xv = x[(size_t)m * D + c];
    sm[c] = xv * xv;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (c < s) sm[c] += sm[c + s];
        __syncthreads();
    }
    float rs = rsqrtf(sm[0] / (float)D + 1e-6f);
    if (c == 0) rstd[m] = rs;
    y[(size_t)m * D + c] = xv * rs * g[c];
}

__global__ void k_rmsnorm_bwd(
    const float* __restrict__ x, const float* __restrict__ g,
    const float* __restrict__ rstd, const float* __restrict__ dy,
    float* __restrict__ dx, float* __restrict__ dg, int M, bool acc_dx)
{
    int m = blockIdx.x;
    if (m >= M) return;
    int c = threadIdx.x;
    __shared__ float sm[64];
    float xv = x[(size_t)m * D + c];
    float dyv = dy[(size_t)m * D + c];
    float rs = rstd[m];
    float gv = g[c];
    float dxh = dyv * gv;
    sm[c] = dxh * xv;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (c < s) sm[c] += sm[c + s];
        __syncthreads();
    }
    float dot = sm[0];
    float dxv = rs * dxh - (rs * rs * rs / (float)D) * dot * xv;
    if (acc_dx) dx[(size_t)m * D + c] += dxv;
    else        dx[(size_t)m * D + c]  = dxv;
    atomicAdd(&dg[c], dyv * xv * rs);
}

// -----------------------------------------------------------------------------
// 4. Depthwise 3x3 Differential Spatial Context:
//      C[b, sq, c] = DWConv3x3(H)[b, sq, c] - lam[c] * H[b, sq, c]
// -----------------------------------------------------------------------------
__global__ void k_dwdiff3x3_fwd(
    const float* __restrict__ H,   // [B, 121, D]
    const float* __restrict__ w,   // [D, 9]
    const float* __restrict__ b,   // [D]
    const float* __restrict__ lam, // [D]
    float* __restrict__ C,         // [B, 121, D]
    int B)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * K_CELLS * D;
    if (idx >= total) return;
    int c = idx % D;
    int bc = idx / D;
    int sq = bc % K_CELLS;
    int batch = bc / K_CELLS;
    int y = sq / BOARD_N, x = sq % BOARD_N;

    const float* wc = w + c * 9;
    const float* Hb = H + (size_t)batch * K_CELLS * D;
    float acc = b[c];
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = y + dy;
        if (ny < 0 || ny >= BOARD_N) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = x + dx;
            if (nx < 0 || nx >= BOARD_N) continue;
            acc = fmaf(Hb[(ny * BOARD_N + nx) * D + c], wc[(dy + 1) * 3 + (dx + 1)], acc);
        }
    }
    C[idx] = acc - lam[c] * H[idx];
}

__global__ void k_dwdiff3x3_bwd(
    const float* __restrict__ H,    // [B, 121, D]
    const float* __restrict__ w,    // [D, 9]
    const float* __restrict__ lam,  // [D]
    const float* __restrict__ dC,   // [B, 121, D]
    float* __restrict__ dH,         // [B, 121, D] (accumulates!)
    float* __restrict__ dw,         // [D, 9] (atomicAdd)
    float* __restrict__ db,         // [D] (atomicAdd)
    float* __restrict__ dlam,       // [D] (atomicAdd)
    int B)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * K_CELLS * D;
    if (idx >= total) return;
    int c = idx % D;
    int bc = idx / D;
    int sq = bc % K_CELLS;
    int batch = bc / K_CELLS;
    int y = sq / BOARD_N, x = sq % BOARD_N;

    const float* wc = w + c * 9;
    const float* dCb = dC + (size_t)batch * K_CELLS * D;
    const float* Hb  = H  + (size_t)batch * K_CELLS * D;

    float dcv = dC[idx];
    atomicAdd(&db[c], dcv);
    atomicAdd(&dlam[c], -dcv * H[idx]);

    // Gradient wrt dw[c, k]
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = y + dy;
        if (ny < 0 || ny >= BOARD_N) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = x + dx;
            if (nx < 0 || nx >= BOARD_N) continue;
            atomicAdd(&dw[c * 9 + (dy + 1) * 3 + (dx + 1)], dcv * Hb[(ny * BOARD_N + nx) * D + c]);
        }
    }

    // Gather gradient wrt dH[batch, sq, c] from all 3x3 outputs that read (x,y)
    float dh_acc = -lam[c] * dcv;
    for (int dy = -1; dy <= 1; ++dy) {
        int oy = y - dy; // output cell oy = y - dy reads oy + dy = y
        if (oy < 0 || oy >= BOARD_N) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            int ox = x - dx;
            if (ox < 0 || ox >= BOARD_N) continue;
            dh_acc = fmaf(dCb[(oy * BOARD_N + ox) * D + c], wc[(dy + 1) * 3 + (dx + 1)], dh_acc);
        }
    }
    dH[idx] += dh_acc;
}

// -----------------------------------------------------------------------------
// 5. 1878 Sparse-Rolling Clifford Geometric Product (shifts s = 1, 2):
//    Input: H[M, D], C[M, D] -> Out: F[M, 4*D]
//      F[m, 0*D + c] = SiLU(H_c * C_{(c+1)%D})                (Dot shift 1)
//      F[m, 1*D + c] = H_c * C_{(c+1)%D} - C_c * H_{(c+1)%D}  (Wedge shift 1)
//      F[m, 2*D + c] = SiLU(H_c * C_{(c+2)%D})                (Dot shift 2)
//      F[m, 3*D + c] = H_c * C_{(c+2)%D} - C_c * H_{(c+2)%D}  (Wedge shift 2)
// -----------------------------------------------------------------------------
__global__ void k_clifford_roll_fwd(
    const float* __restrict__ H, const float* __restrict__ C,
    float* __restrict__ F, int M)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int c = idx % D;
    const float* hm = H + (size_t)m * D;
    const float* cm = C + (size_t)m * D;
    float* fm = F + (size_t)m * (4 * D);

    float h0 = hm[c], c0 = cm[c];
    int c1 = (c + 1) & (D - 1);
    int c2 = (c + 2) & (D - 1);
    float h1 = hm[c1], cr1 = cm[c1];
    float h2 = hm[c2], cr2 = cm[c2];

    float p1 = h0 * cr1;
    float p2 = h0 * cr2;
    fm[0 * D + c] = d_silu(p1);
    fm[1 * D + c] = p1 - c0 * h1;
    fm[2 * D + c] = d_silu(p2);
    fm[3 * D + c] = p2 - c0 * h2;
}

__global__ void k_clifford_roll_bwd(
    const float* __restrict__ H, const float* __restrict__ C,
    const float* __restrict__ dF, float* __restrict__ dH, float* __restrict__ dC, int M)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int c = idx % D;
    const float* hm = H + (size_t)m * D;
    const float* cm = C + (size_t)m * D;
    const float* dfm = dF + (size_t)m * (4 * D);

    int cp1 = (c + 1) & (D - 1), cm1 = (c + D - 1) & (D - 1);
    int cp2 = (c + 2) & (D - 1), cm2 = (c + D - 2) & (D - 1);

    float h0 = hm[c], c0 = cm[c];

    // Direct terms at index c (using c+1 and c+2)
    float dp1 = dfm[0 * D + c] * d_silu_grad(h0 * cm[cp1]) + dfm[1 * D + c];
    float dp2 = dfm[2 * D + c] * d_silu_grad(h0 * cm[cp2]) + dfm[3 * D + c];

    // Incoming terms from index c-1 (where c = (c-1)+1) and c-2 (where c = (c-2)+2)
    float dp1_prev = dfm[0 * D + cm1] * d_silu_grad(hm[cm1] * c0) + dfm[1 * D + cm1];
    float dp2_prev = dfm[2 * D + cm2] * d_silu_grad(hm[cm2] * c0) + dfm[3 * D + cm2];

    float dh = dp1 * cm[cp1] + dp2 * cm[cp2]
             - dfm[1 * D + cm1] * cm[cm1] - dfm[3 * D + cm2] * cm[cm2];
    float dc = dp1_prev * hm[cm1] + dp2_prev * hm[cm2]
             - dfm[1 * D + c] * hm[cp1] - dfm[3 * D + c] * hm[cp2];

    dH[idx] = dh;
    dC[idx] = dc;
}

// -----------------------------------------------------------------------------
// 6. Gated Geometric Residual (GGR):
//    out = x + gamma * (SiLU(h) + sigmoid(g) * geo)
// -----------------------------------------------------------------------------
__global__ void k_ggr_fwd(
    const float* __restrict__ x, const float* __restrict__ h,
    const float* __restrict__ geo, const float* __restrict__ g,
    const float* __restrict__ gamma, float* __restrict__ out, int M)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int c = idx % D;
    float sg = d_sig(g[idx]);
    out[idx] = x[idx] + gamma[c] * (d_silu(h[idx]) + sg * geo[idx]);
}

__global__ void k_ggr_bwd(
    const float* __restrict__ h, const float* __restrict__ geo,
    const float* __restrict__ g, const float* __restrict__ gamma,
    const float* __restrict__ dout,
    float* __restrict__ dx, float* __restrict__ dh,
    float* __restrict__ dgeo, float* __restrict__ dg,
    float* __restrict__ dgamma, int M)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int c = idx % D;
    float dy = dout[idx];
    float hv = h[idx], geov = geo[idx], gv = g[idx], gam = gamma[c];
    float sg = d_sig(gv);
    float inner = d_silu(hv) + sg * geov;

    dx[idx] = dy;
    atomicAdd(&dgamma[c], dy * inner);
    float d_in = dy * gam;
    dh[idx]  += d_in * d_silu_grad(hv);
    dgeo[idx] = d_in * sg;
    dg[idx]   = d_in * geov * sg * (1.0f - sg);
}

// -----------------------------------------------------------------------------
// 7. Global 4-Head Faraid L2-Cosine Self-Attention (121 x 121 full board!)
//    1 block per (b, h, i) with 16 threads (1 thread per head dim HD=16)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float warp16_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__global__ void k_global_qknorm_fwd(
    const float* __restrict__ qkv, float* __restrict__ qh, float* __restrict__ kh,
    float* __restrict__ vh, float* __restrict__ qn, float* __restrict__ kn, int B)
{
    // Grid: B * K_CELLS * HEADS, Block: 16
    int id = blockIdx.x;
    int total = B * K_CELLS * HEADS;
    if (id >= total) return;
    int h = id % HEADS;
    int bs = id / HEADS;
    int sq = bs % K_CELLS;
    int b = bs / K_CELLS;
    int d = threadIdx.x; // 0..15

    const float* row = qkv + (size_t)bs * (3 * D);
    float qv = row[h * HD + d];
    float kv = row[D + h * HD + d];
    float vv = row[2 * D + h * HD + d];

    float qnorm = sqrtf(warp16_sum(qv * qv) + 1e-12f);
    float knorm = sqrtf(warp16_sum(kv * kv) + 1e-12f);
    size_t dst = ((size_t)b * HEADS + h) * K_CELLS + sq;
    qh[dst * HD + d] = qv / qnorm;
    kh[dst * HD + d] = kv / knorm;
    vh[dst * HD + d] = vv;
    if (d == 0) {
        qn[dst] = qnorm;
        kn[dst] = knorm;
    }
}

__global__ void k_global_attn_fwd(
    const float* __restrict__ qh, const float* __restrict__ kh, const float* __restrict__ vh,
    const float* __restrict__ raw_beta, float* __restrict__ out, float* __restrict__ lse, int B)
{
    // Grid: (B * HEADS, K_CELLS), Block: 16
    int bh = blockIdx.x, i = blockIdx.y;
    if (bh >= B * HEADS || i >= K_CELLS) return;
    int b = bh / HEADS, h = bh % HEADS;
    int d = threadIdx.x;
    float beta = 1.0f + 23.0f * d_sig(raw_beta[h]);
    size_t base = (size_t)bh * K_CELLS;
    float qv = qh[(base + i) * HD + d];

    float m_cur = -1e30f, l_cur = 0.0f, o_acc = 0.0f;
    for (int j = 0; j < K_CELLS; ++j) {
        float kv = kh[(base + j) * HD + d];
        float vv = vh[(base + j) * HD + d];
        float sc = beta * warp16_sum(qv * kv);
        float mn = fmaxf(m_cur, sc);
        float al = (j == 0) ? 0.0f : expf(m_cur - mn);
        float w  = expf(sc - mn);
        l_cur = l_cur * al + w;
        o_acc = o_acc * al + w * vv;
        m_cur = mn;
    }
    out[((size_t)b * K_CELLS + i) * D + h * HD + d] = o_acc / (l_cur + 1e-20f);
    if (d == 0) lse[base + i] = m_cur + logf(l_cur + 1e-20f);
}

__global__ void k_global_attn_bwd_dq(
    const float* __restrict__ qh, const float* __restrict__ kh, const float* __restrict__ vh,
    const float* __restrict__ out, const float* __restrict__ dout, const float* __restrict__ lse,
    const float* __restrict__ raw_beta,
    float* __restrict__ dqh, float* __restrict__ Darr, float* __restrict__ d_raw_beta, int B)
{
    int bh = blockIdx.x, i = blockIdx.y;
    if (bh >= B * HEADS || i >= K_CELLS) return;
    int b = bh / HEADS, h = bh % HEADS;
    int d = threadIdx.x;
    float sb = d_sig(raw_beta[h]);
    float beta = 1.0f + 23.0f * sb;
    size_t base = (size_t)bh * K_CELLS;
    size_t ooff = ((size_t)b * K_CELLS + i) * D + h * HD + d;

    float qv = qh[(base + i) * HD + d];
    float dov = dout[ooff];
    float Di = warp16_sum(dov * out[ooff]);
    float lsei = lse[base + i];
    if (d == 0) Darr[base + i] = Di;

    float dq_acc = 0.0f, db_acc = 0.0f;
    for (int j = 0; j < K_CELLS; ++j) {
        float kv = kh[(base + j) * HD + d];
        float vv = vh[(base + j) * HD + d];
        float dot = warp16_sum(qv * kv);
        float p = expf(beta * dot - lsei);
        float dp = warp16_sum(dov * vv);
        float ds = p * (dp - Di);
        dq_acc += (ds * beta) * kv;
        if (d == 0) db_acc += ds * dot;
    }
    dqh[(base + i) * HD + d] = dq_acc;
    if (d == 0) atomicAdd(&d_raw_beta[h], db_acc * 23.0f * sb * (1.0f - sb));
}

__global__ void k_global_attn_bwd_dkv(
    const float* __restrict__ qh, const float* __restrict__ kh, const float* __restrict__ vh,
    const float* __restrict__ dout, const float* __restrict__ lse, const float* __restrict__ Darr,
    const float* __restrict__ raw_beta, float* __restrict__ dkh, float* __restrict__ dvh, int B)
{
    int bh = blockIdx.x, j = blockIdx.y;
    if (bh >= B * HEADS || j >= K_CELLS) return;
    int b = bh / HEADS, h = bh % HEADS;
    int d = threadIdx.x;
    float beta = 1.0f + 23.0f * d_sig(raw_beta[h]);
    size_t base = (size_t)bh * K_CELLS;
    float kv = kh[(base + j) * HD + d];
    float vv = vh[(base + j) * HD + d];

    float dk_acc = 0.0f, dv_acc = 0.0f;
    for (int i = 0; i < K_CELLS; ++i) {
        float qv = qh[(base + i) * HD + d];
        float dov = dout[((size_t)b * K_CELLS + i) * D + h * HD + d];
        float dot = warp16_sum(qv * kv);
        float p = expf(beta * dot - lse[base + i]);
        float dp = warp16_sum(dov * vv);
        float ds = p * (dp - Darr[base + i]);
        dk_acc += (ds * beta) * qv;
        dv_acc += p * dov;
    }
    dkh[(base + j) * HD + d] = dk_acc;
    dvh[(base + j) * HD + d] = dv_acc;
}

__global__ void k_global_qknorm_bwd(
    const float* __restrict__ qh, const float* __restrict__ kh,
    const float* __restrict__ qn, const float* __restrict__ kn,
    const float* __restrict__ dqh, const float* __restrict__ dkh, const float* __restrict__ dvh,
    float* __restrict__ dqkv, int B)
{
    int id = blockIdx.x;
    if (id >= B * K_CELLS * HEADS) return;
    int h = id % HEADS;
    int bs = id / HEADS;
    int sq = bs % K_CELLS;
    int b = bs / K_CELLS;
    int d = threadIdx.x;
    size_t src = ((size_t)b * HEADS + h) * K_CELLS + sq;

    float qv = qh[src * HD + d], kv = kh[src * HD + d];
    float dqv = dqh[src * HD + d], dkv = dkh[src * HD + d];
    float qdot = warp16_sum(dqv * qv);
    float kdot = warp16_sum(dkv * kv);
    float* row = dqkv + (size_t)bs * (3 * D);
    row[h * HD + d]         = (dqv - qdot * qv) / qn[src];
    row[D + h * HD + d]     = (dkv - kdot * kv) / kn[src];
    row[2 * D + h * HD + d] = dvh[src * HD + d];
}

// -----------------------------------------------------------------------------
// 8. Residual Add, SiLU, Value Pool (Mean over 121 cells), Policy/Value Loss, AdamW
// -----------------------------------------------------------------------------
__global__ void k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_silu_fwd(const float* __restrict__ x, float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = d_silu(x[i]);
}

__global__ void k_silu_bwd(const float* __restrict__ x, const float* __restrict__ dy, float* __restrict__ dx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] = dy[i] * d_silu_grad(x[i]);
}

__global__ void k_pool_mean_fwd(const float* __restrict__ x, float* __restrict__ out, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    int b = idx / D, c = idx % D;
    const float* xb = x + (size_t)b * K_CELLS * D;
    float s = 0.0f;
    for (int sq = 0; sq < K_CELLS; ++sq) s += xb[sq * D + c];
    out[idx] = s / (float)K_CELLS;
}

__global__ void k_pool_mean_bwd(const float* __restrict__ dout, float* __restrict__ dx, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * K_CELLS * D) return;
    int c = idx % D;
    int b = (idx / D) / K_CELLS;
    dx[idx] += dout[(size_t)b * D + c] / (float)K_CELLS;
}

// Masked Policy CE + Value MSE Loss (exact gradients wrt logits[B, 121] and v_raw[B])
__global__ void k_pv_loss_bwd(
    const float* __restrict__ logits,  // [B, 121]
    const float* __restrict__ v_raw,   // [B]
    const float* __restrict__ pi_tgt,  // [B, 121]
    const float* __restrict__ mask,    // [B, 121] (1=legal, 0=illegal)
    const float* __restrict__ z_tgt,   // [B] in [-1, 1]
    float* __restrict__ dlogits,       // [B, 121]
    float* __restrict__ dv_raw,        // [B]
    float* __restrict__ loss_out,      // [2]: [0]=pol_ce, [1]=val_mse
    int B, float val_w)
{
    int b = blockIdx.x;
    if (b >= B) return;
    if (threadIdx.x != 0) return;

    const float* lg = logits + b * K_CELLS;
    const float* pt = pi_tgt + b * K_CELLS;
    const float* mk = mask   + b * K_CELLS;
    float* dlg = dlogits + b * K_CELLS;

    float mx = -1e30f;
    for (int i = 0; i < K_CELLS; ++i) if (mk[i] > 0.5f) mx = fmaxf(mx, lg[i]);
    float sum_e = 0.0f;
    for (int i = 0; i < K_CELLS; ++i) if (mk[i] > 0.5f) sum_e += expf(lg[i] - mx);
    float inv_s = 1.0f / (sum_e + 1e-20f);

    float pol_loss = 0.0f;
    float inv_B = 1.0f / (float)B;
    for (int i = 0; i < K_CELLS; ++i) {
        if (mk[i] > 0.5f) {
            float p = expf(lg[i] - mx) * inv_s;
            if (pt[i] > 0.0f) pol_loss -= pt[i] * logf(p + 1e-12f);
            dlg[i] = (p - pt[i]) * inv_B;
        } else {
            dlg[i] = 0.0f;
        }
    }
    float v = tanhf(v_raw[b]);
    float diff = v - z_tgt[b];
    float v_loss = diff * diff;
    dv_raw[b] = (2.0f * val_w * diff * (1.0f - v * v)) * inv_B;

    atomicAdd(&loss_out[0], pol_loss * inv_B);
    atomicAdd(&loss_out[1], v_loss * inv_B);
}

__global__ void k_adamw(
    float* __restrict__ w, const float* __restrict__ g,
    float* __restrict__ m, float* __restrict__ v,
    const uint8_t* __restrict__ decay,
    float lr, float wd, float bc1, float bc2, float gscale, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * gscale;
    if (!isfinite(gi)) gi = 0.0f;
    float mi = 0.9f * m[i] + 0.1f * gi;
    float vi = 0.999f * v[i] + 0.001f * gi * gi;
    m[i] = mi; v[i] = vi;
    float step = (mi / bc1) / (sqrtf(vi / bc2) + 1e-8f);
    float wi = w[i];
    if (decay[i]) wi *= (1.0f - lr * wd);
    w[i] = wi - lr * step;
}

__global__ void k_gnorm_sq(const float* __restrict__ g, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (i < n && isfinite(g[i])) ? g[i] * g[i] : 0.0f;
    for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
    if ((threadIdx.x & 31) == 0 && v > 0.0f) atomicAdd(out, v);
}

} // namespace umk
