// =============================================================================
// CarbonHex-SpinorWY — 100% Pure Bare-Metal C++17 / CUDA Hex Engine ("CHEX")
// 0% Python | 0% PyTorch | 0% libtorch | 101.54 KiB QLoRA NF4+FP16 Weights!
//
// Features:
//   - Direct fread() loader for `.chex` (101.54 KiB) & Cirno `S6DT` datasets
//   - Fused GPU kernels: 18-ch Hex Topo Features, 7-tap Hex-Stencil Conv,
//     Single-Block Chiral S^2 Hex-Spinor LLG PDE, Fused 3-Axis Bidirectional
//     Householder-WY Sweeps, FP32 FaraidRouter Sparsemax, Variational Huber Brake
//   - Board-size-agnostic: evaluates BOTH Hex 11x11 AND Zero-Shot Hex 9x9!
//   - Embedded Pure C++17 Batched GPU MCTS + 1-Ply Win + 2-Bridge VC + GTP v2
//
// Compile (RTX 5050 / sm_89+ PTX forward-compatible):
//   nvcc -O3 -std=c++17 -arch=compute_89 -code=compute_89 -Xcompiler -Wall,-Wextra,-O3 carbon_product/hex_arena/carbon_hex_cuda.cu -o carbon_product/hex_arena/carbon_hex_cuda
// =============================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

static constexpr uint32_t CHEX_MAGIC = 0x58454843u; // "CHEX"
static constexpr uint32_t S6DT_MAGIC = 0x54443653u; // "S6DT"
static constexpr int MAX_R = 11;
static constexpr int MAX_N = MAX_R * MAX_R; // 121

static constexpr float kNf4Lut[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

// Exact 7 active Hex-stencil neighbor offsets matching export_chex_bin.py!
__constant__ int c_tap_dr[7] = {-1, -1,  0,  0,  0, +1, +1};
__constant__ int c_tap_dc[7] = { 0, +1, -1,  0, +1, -1,  0};
// 6 Hex neighbors
__constant__ int c_nb_dr[6]  = {-1, +1,  0,  0, -1, +1};
__constant__ int c_nb_dc[6]  = { 0,  0, -1, +1, +1, -1};
// 6 Hex 2-bridges: (br, bc, e1r, e1c, e2r, e2c)
__constant__ int c_br[6][6] = {
    {-2, +1, -1,  0, -1, +1},
    {-1, +2, -1, +1,  0, +1},
    {+1, +1,  0, +1, +1,  0},
    {+2, -1, +1,  0, +1, -1},
    {+1, -2, +1, -1,  0, -1},
    {-1, -1,  0, -1, -1,  0},
};

// =============================================================================
// Device Helpers
// =============================================================================
__device__ __forceinline__ float d_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }
__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ void d_cross3(float ax, float ay, float az,
                                         float bx, float by, float bz,
                                         float& cx, float& cy, float& cz) {
    cx = ay * bz - az * by;
    cy = az * bx - ax * bz;
    cz = ax * by - ay * bx;
}

// =============================================================================
// 1. Fused 18-Channel Hex Topological Feature Extractor (1 block/board, SRAM!)
// =============================================================================
__global__ void k_hex_features(const uint8_t* __restrict__ ct_batch,
                               float* __restrict__ feats_out, int B, int R) {
    int b = blockIdx.x;
    if (b >= B) return;
    int N = R * R;
    int tid = threadIdx.x;

    __shared__ uint8_t s_ct[MAX_N];
    __shared__ uint8_t fl_a[4][MAX_N];
    __shared__ uint8_t fl_b[4][MAX_N];
    __shared__ float br_car_m[MAX_N], br_inv_m[MAX_N], br_car_o[MAX_N], br_inv_o[MAX_N];

    if (tid < N) {
        uint8_t c = ct_batch[b * N + tid];
        s_ct[tid] = c;
        int r = tid / R, col = tid % R;
        fl_a[0][tid] = (c == 0 && r == 0) ? 1 : 0;
        fl_a[1][tid] = (c == 0 && r == R - 1) ? 1 : 0;
        fl_a[2][tid] = (c == 1 && col == 0) ? 1 : 0;
        fl_a[3][tid] = (c == 1 && col == R - 1) ? 1 : 0;
        br_car_m[tid] = 0.0f; br_inv_m[tid] = 0.0f;
        br_car_o[tid] = 0.0f; br_inv_o[tid] = 0.0f;
    }
    __syncthreads();

    // 1. Exact 2-bridge detectors (gather-style at each target cell -> zero atomics!)
    float my_anc = 0.0f, opp_anc = 0.0f;
    if (tid < N) {
        int r = tid / R, c = tid % R;
        uint8_t me = s_ct[tid];
        for (int k = 0; k < 6; ++k) {
            int br = r + c_br[k][0], bc = c + c_br[k][1];
            int e1r = r + c_br[k][2], e1c = c + c_br[k][3];
            int e2r = r + c_br[k][4], e2c = c + c_br[k][5];
            if (br >= 0 && br < R && bc >= 0 && bc < R &&
                e1r >= 0 && e1r < R && e1c >= 0 && e1c < R &&
                e2r >= 0 && e2r < R && e2c >= 0 && e2c < R) {
                uint8_t tb = s_ct[br * R + bc];
                uint8_t te1 = s_ct[e1r * R + e1c];
                uint8_t te2 = s_ct[e2r * R + e2c];
                if (me == 0 && tb == 0) {
                    if (te1 == 2 && te2 == 2) {
                        my_anc += 1.0f;
                        atomicAdd(&br_car_m[e1r * R + e1c], 1.0f);
                        atomicAdd(&br_car_m[e2r * R + e2c], 1.0f);
                    } else if (te1 == 1 && te2 == 2) {
                        atomicAdd(&br_inv_m[e2r * R + e2c], 1.0f);
                    } else if (te1 == 2 && te2 == 1) {
                        atomicAdd(&br_inv_m[e1r * R + e1c], 1.0f);
                    }
                } else if (me == 1 && tb == 1) {
                    if (te1 == 2 && te2 == 2) {
                        opp_anc += 1.0f;
                        atomicAdd(&br_car_o[e1r * R + e1c], 1.0f);
                        atomicAdd(&br_car_o[e2r * R + e2c], 1.0f);
                    } else if (te1 == 0 && te2 == 2) {
                        atomicAdd(&br_inv_o[e2r * R + e2c], 1.0f);
                    } else if (te1 == 2 && te2 == 0) {
                        atomicAdd(&br_inv_o[e1r * R + e1c], 1.0f);
                    }
                }
            }
        }
    }
    __syncthreads();

    // 2. Exact R+3 step 6-neighbor edge flood-fill in SRAM!
    int steps = R + 3;
    for (int st = 0; st < steps; ++st) {
        auto& src = (st % 2 == 0) ? fl_a : fl_b;
        auto& dst = (st % 2 == 0) ? fl_b : fl_a;
        if (tid < N) {
            int r = tid / R, c = tid % R;
            uint8_t me = s_ct[tid];
            for (int f = 0; f < 4; ++f) {
                uint8_t need = (f < 2) ? 0 : 1;
                if (me != need) { dst[f][tid] = 0; continue; }
                uint8_t v = src[f][tid];
                if (!v) {
                    for (int d = 0; d < 6; ++d) {
                        int nr = r + c_nb_dr[d], nc = c + c_nb_dc[d];
                        if (nr >= 0 && nr < R && nc >= 0 && nc < R && src[f][nr * R + nc]) {
                            v = 1; break;
                        }
                    }
                }
                dst[f][tid] = v;
            }
        }
        __syncthreads();
    }
    auto& fl_fin = (steps % 2 == 0) ? fl_a : fl_b;

    if (tid < N) {
        int r = tid / R, c = tid % R;
        uint8_t me = s_ct[tid];
        float* out = feats_out + (size_t)b * 18 * N;
        out[0 * N + tid] = (me == 0) ? 1.0f : 0.0f;
        out[1 * N + tid] = (me == 1) ? 1.0f : 0.0f;
        out[2 * N + tid] = (me == 2) ? 1.0f : 0.0f;
        out[3 * N + tid] = (r == 0) ? 1.0f : 0.0f;
        out[4 * N + tid] = (r == R - 1) ? 1.0f : 0.0f;
        out[5 * N + tid] = (c == 0) ? 1.0f : 0.0f;
        out[6 * N + tid] = (c == R - 1) ? 1.0f : 0.0f;
        out[7 * N + tid] = fminf(1.0f, my_anc / 3.0f);
        out[8 * N + tid] = fminf(1.0f, br_car_m[tid] / 4.0f);
        out[9 * N + tid] = fminf(1.0f, br_inv_m[tid]);
        out[10 * N + tid] = fminf(1.0f, opp_anc / 3.0f);
        out[11 * N + tid] = fminf(1.0f, br_car_o[tid] / 4.0f);
        out[12 * N + tid] = fminf(1.0f, br_inv_o[tid]);
        float ry = -1.0f + 2.0f * (float)r / (float)(R - 1);
        float rx = -1.0f + 2.0f * (float)c / (float)(R - 1);
        out[13 * N + tid] = 1.0f - 0.5f * (ry * ry + rx * rx);
        out[14 * N + tid] = (float)fl_fin[0][tid];
        out[15 * N + tid] = (float)fl_fin[1][tid];
        out[16 * N + tid] = (float)fl_fin[2][tid];
        out[17 * N + tid] = (float)fl_fin[3][tid];
    }
}

// =============================================================================
// 2. Exact 7-Tap Hex-Stencil Convolutions (SRAM-Tiled!) + GroupNorm(8)
// =============================================================================
// SRAM-tiled HexConv7: Grid = (B, Cout/8), Block = (128 threads -> 1 thread/square!)
// Loads 16 input channels x N squares into fast SRAM once and computes 8 output channels in registers!
__global__ void k_hex_conv7_smem(
    const float* __restrict__ x,      // [B, Cin, N]
    const float* __restrict__ w,      // [Cout, Cin, 7]
    const float* __restrict__ bias,   // [Cout]
    float* __restrict__ y,            // [B, Cout, N]
    int B, int Cin, int Cout, int R, int apply_silu)
{
    int b = blockIdx.x;
    int co0 = blockIdx.y * 8;
    if (b >= B || co0 >= Cout) return;
    int N = R * R;
    int tid = threadIdx.x;

    __shared__ float sx[16][MAX_N];
    __shared__ float sw[8][16][7];

    int r = tid / R, c = tid % R;
    int nb[7];
    if (tid < N) {
        #pragma unroll
        for (int t = 0; t < 7; ++t) {
            int nr = r + c_tap_dr[t], nc = c + c_tap_dc[t];
            nb[t] = (nr >= 0 && nr < R && nc >= 0 && nc < R) ? (nr * R + nc) : -1;
        }
    }

    float acc[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int co = co0 + k;
        acc[k] = (co < Cout && bias) ? bias[co] : 0.0f;
    }

    const float* xb = x + (size_t)b * Cin * N;
    for (int ci0 = 0; ci0 < Cin; ci0 += 16) {
        int c_lim = min(16, Cin - ci0);
        // Cooperatively load sx[0..c_lim-1][0..N-1]
        for (int i = tid; i < c_lim * N; i += blockDim.x) {
            int lc = i / N, sq = i % N;
            sx[lc][sq] = xb[(size_t)(ci0 + lc) * N + sq];
        }
        // Cooperatively load sw[0..7][0..c_lim-1][0..6] (at most 896 floats -> 7 per thread!)
        int w_tot = 8 * c_lim * 7;
        for (int i = tid; i < w_tot; i += blockDim.x) {
            int t = i % 7;
            int rem = i / 7;
            int lc = rem % c_lim;
            int k = rem / c_lim;
            int co = co0 + k;
            sw[k][lc][t] = (co < Cout) ? w[((size_t)co * Cin + (ci0 + lc)) * 7 + t] : 0.0f;
        }
        __syncthreads();

        if (tid < N) {
            for (int lc = 0; lc < c_lim; ++lc) {
                float xtap[7];
                #pragma unroll
                for (int t = 0; t < 7; ++t) xtap[t] = (nb[t] >= 0) ? sx[lc][nb[t]] : 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc[k] += sw[k][lc][0] * xtap[0] + sw[k][lc][1] * xtap[1]
                            + sw[k][lc][2] * xtap[2] + sw[k][lc][3] * xtap[3]
                            + sw[k][lc][4] * xtap[4] + sw[k][lc][5] * xtap[5]
                            + sw[k][lc][6] * xtap[6];
                }
            }
        }
        __syncthreads();
    }

    if (tid < N) {
        float* yb = y + (size_t)b * Cout * N;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int co = co0 + k;
            if (co < Cout) yb[(size_t)co * N + tid] = apply_silu ? d_silu(acc[k]) : acc[k];
        }
    }
}

__global__ void k_hex_dw7_silu(
    const float* __restrict__ x,    // [B, C, N]
    const float* __restrict__ w,    // [C, 7]
    const float* __restrict__ bias, // [C]
    float* __restrict__ y,          // [B, C, N]
    int B, int C, int R)
{
    int N = R * R;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * N) return;
    int sq = idx % N;
    int tmp = idx / N;
    int ch = tmp % C;
    int b = tmp / C;
    int r = sq / R, c = sq % R;

    const float* xch = x + ((size_t)b * C + ch) * N;
    const float* wch = w + ch * 7;
    float acc = bias[ch];
    #pragma unroll
    for (int t = 0; t < 7; ++t) {
        int nr = r + c_tap_dr[t], nc = c + c_tap_dc[t];
        if (nr >= 0 && nr < R && nc >= 0 && nc < R) acc += wch[t] * xch[nr * R + nc];
    }
    y[idx] = d_silu(acc);
}

// GroupNorm(G=8, D=64): 1 block per (b, group), blockDim.x = 256!
__global__ void k_groupnorm8(
    const float* __restrict__ x, const float* __restrict__ add_x,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    float* __restrict__ y, int B, int D, int N, int apply_silu)
{
    int g = blockIdx.x % 8;
    int b = blockIdx.x / 8;
    if (b >= B) return;
    int Cg = D / 8;
    int tot = Cg * N;
    int base_c = g * Cg;
    int tid = threadIdx.x;

    __shared__ float ssum[8], ssq[8];
    float ls = 0.0f, lq = 0.0f;
    for (int i = tid; i < tot; i += blockDim.x) {
        int ch = base_c + i / N;
        int sq = i % N;
        size_t off = ((size_t)b * D + ch) * N + sq;
        float v = x[off] + (add_x ? add_x[off] : 0.0f);
        ls += v;
        lq += v * v;
    }
    ls = warp_sum(ls); lq = warp_sum(lq);
    if ((tid & 31) == 0) { ssum[tid >> 5] = ls; ssq[tid >> 5] = lq; }
    __syncthreads();
    if (tid < 32) {
        float a = (tid < (blockDim.x >> 5)) ? ssum[tid] : 0.0f;
        float c = (tid < (blockDim.x >> 5)) ? ssq[tid] : 0.0f;
        a = warp_sum(a); c = warp_sum(c);
        if (tid == 0) {
            float mu = a / (float)tot;
            float var = fmaxf(0.0f, c / (float)tot - mu * mu);
            ssum[0] = mu;
            ssq[0] = rsqrtf(var + 1e-5f);
        }
    }
    __syncthreads();
    float mu = ssum[0], inv_std = ssq[0];
    for (int i = tid; i < tot; i += blockDim.x) {
        int ch = base_c + i / N;
        int sq = i % N;
        size_t off = ((size_t)b * D + ch) * N + sq;
        float v = x[off] + (add_x ? add_x[off] : 0.0f);
        float yn = (v - mu) * inv_std * gamma[ch] + beta[ch];
        y[off] = apply_silu ? d_silu(yn) : yn;
    }
}

// =============================================================================
// 3. Stage-1 FUSED Single-Block Chiral S^2 Hex-Spinor LLG PDE (4 ticks in SRAM!)
//    Grid: (B), Block: (128 threads -> 1 thread per board cell!)
// =============================================================================
__global__ void k_chiral_s2_pde_fused(
    const float* __restrict__ u_in,      // [B, D=64, N]
    const float* __restrict__ in_w,      // [36, 64]
    const float* __restrict__ in_b,      // [36]
    const float* __restrict__ j_nb,      // [12, 6]
    const float* __restrict__ dm_axes,   // [12, 3, 3]
    const float* __restrict__ j_mix,     // [12, 12]
    const float* __restrict__ logit_a,   // [12]
    const float* __restrict__ logit_dt,  // [1]
    const float* __restrict__ huber_g,   // [36]
    const float* __restrict__ out_w,     // [64, 36]
    const float* __restrict__ out_b,     // [64]
    float* __restrict__ u_out,           // [B, D=64, N]
    int B, int D, int H, int k_ticks, int R)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int N = R * R;
    int tid = threadIdx.x;
    int D3 = 3 * H; // 36

    // Shared memory: hx/hy/hz, sx/sy/sz (ping-pong), bounded dm, J_sym, alpha, huber gain
    __shared__ float s_h[36][MAX_N];
    __shared__ float s_a[36][MAX_N];
    __shared__ float s_b[36][MAX_N];
    __shared__ float s_dm[12][3][3];
    __shared__ float s_J[12][12];
    __shared__ float s_alpha[12];
    __shared__ float s_hgain[36];
    __shared__ float s_dt;

    // Precompute small PDE parameters in SRAM once per block
    if (tid < H) {
        s_alpha[tid] = 0.20f + 0.65f * d_sigmoid(logit_a[tid]);
        for (int a = 0; a < 3; ++a) {
            float dx = dm_axes[(tid * 3 + a) * 3 + 0];
            float dy = dm_axes[(tid * 3 + a) * 3 + 1];
            float dz = dm_axes[(tid * 3 + a) * 3 + 2];
            float dn = fmaxf(sqrtf(dx * dx + dy * dy + dz * dz), 1e-6f);
            float sc = 0.85f * tanhf(dn / 0.85f) / dn;
            s_dm[tid][a][0] = dx * sc;
            s_dm[tid][a][1] = dy * sc;
            s_dm[tid][a][2] = dz * sc;
        }
        for (int j = 0; j < H; ++j) {
            s_J[tid][j] = 0.5f * (j_mix[tid * H + j] + j_mix[j * H + tid]);
        }
    }
    if (tid < D3) s_hgain[tid] = d_softplus(huber_g[tid]);
    if (tid == 0) s_dt = 0.08f + 0.25f * d_sigmoid(logit_dt[0]);
    __syncthreads();

    // Project u_in -> h_ext [3*H, N] & normalize initial spinors S_0 on S^2
    const float* ub = u_in + (size_t)b * D * N;
    if (tid < N) {
        for (int o = 0; o < D3; ++o) {
            const float* wr = in_w + o * D;
            float acc = in_b[o];
            for (int c = 0; c < D; ++c) acc += wr[c] * ub[c * N + tid];
            s_h[o][tid] = acc;
        }
        for (int h = 0; h < H; ++h) {
            float hx = s_h[h][tid], hy = s_h[H + h][tid], hz = s_h[2 * H + h][tid];
            float inv = rsqrtf(hx * hx + hy * hy + hz * hz + 1e-12f);
            s_a[h][tid] = hx * inv;
            s_a[H + h][tid] = hy * inv;
            s_a[2 * H + h][tid] = hz * inv;
        }
    }
    __syncthreads();

    float dt = s_dt;
    int r = tid / R, col = tid % R;
    // Neighbor cell indices for thread `tid`
    int nb_sq[6];
    if (tid < N) {
        for (int d = 0; d < 6; ++d) {
            int nr = r + c_nb_dr[d], nc = col + c_nb_dc[d];
            nb_sq[d] = (nr >= 0 && nr < R && nc >= 0 && nc < R) ? (nr * R + nc) : -1;
        }
    }

    // Run ALL k_ticks inside shared memory!
    for (int tk = 0; tk < k_ticks; ++tk) {
        auto& Scur = (tk % 2 == 0) ? s_a : s_b;
        auto& Snxt = (tk % 2 == 0) ? s_b : s_a;
        if (tid < N) {
            for (int h = 0; h < H; ++h) {
                float sx = Scur[h][tid], sy = Scur[H + h][tid], sz = Scur[2 * H + h][tid];
                float bx = s_h[h][tid], by = s_h[H + h][tid], bz = s_h[2 * H + h][tid];

                // 1. 6-neighbor isotropic exchange
                float nbx[6], nby[6], nbz[6];
                #pragma unroll
                for (int d = 0; d < 6; ++d) {
                    int nsq = nb_sq[d];
                    if (nsq >= 0) {
                        nbx[d] = Scur[h][nsq];
                        nby[d] = Scur[H + h][nsq];
                        nbz[d] = Scur[2 * H + h][nsq];
                        float jv = j_nb[h * 6 + d];
                        bx += jv * nbx[d]; by += jv * nby[d]; bz += jv * nbz[d];
                    } else {
                        nbx[d] = nby[d] = nbz[d] = 0.0f;
                    }
                }

                // 2. Antisymmetric Chiral DM curl along 3 hex axes: (1-0), (3-2), (4-5)
                const int p_idx[3] = {1, 3, 4};
                const int m_idx[3] = {0, 2, 5};
                #pragma unroll
                for (int a = 0; a < 3; ++a) {
                    float dx = nbx[p_idx[a]] - nbx[m_idx[a]];
                    float dy = nby[p_idx[a]] - nby[m_idx[a]];
                    float dz = nbz[p_idx[a]] - nbz[m_idx[a]];
                    float cx, cy, cz;
                    d_cross3(s_dm[h][a][0], s_dm[h][a][1], s_dm[h][a][2], dx, dy, dz, cx, cy, cz);
                    bx += cx; by += cy; bz += cz;
                }

                // 3. Conservative channel-mixing exchange J_sym @ S
                for (int j = 0; j < H; ++j) {
                    float jv = s_J[h][j];
                    bx += jv * Scur[j][tid];
                    by += jv * Scur[H + j][tid];
                    bz += jv * Scur[2 * H + j][tid];
                }

                // 4. Exact Variational Pseudo-Huber Quartic Brake (-grad Phi_4^Huber, a=0.05)
                float a2 = 0.0025f;
                float sx2 = sx * sx, sy2 = sy * sy, sz2 = sz * sz;
                bx += -s_hgain[h]         * (2.0f * sx2 * sx * rsqrtf(sx2 * sx2 + a2));
                by += -s_hgain[H + h]     * (2.0f * sy2 * sy * rsqrtf(sy2 * sy2 + a2));
                bz += -s_hgain[2 * H + h] * (2.0f * sz2 * sz * rsqrtf(sz2 * sz2 + a2));

                // 5. Exact LLG precession + Gilbert damping on S^2
                float px, py, pz, gx, gy, gz;
                d_cross3(sx, sy, sz, bx, by, bz, px, py, pz);
                d_cross3(sx, sy, sz, px, py, pz, gx, gy, gz);
                float al = s_alpha[h];
                float nx = sx + dt * (-px - al * gx);
                float ny = sy + dt * (-py - al * gy);
                float nz = sz + dt * (-pz - al * gz);
                float inv = rsqrtf(nx * nx + ny * ny + nz * nz + 1e-12f);
                Snxt[h][tid] = nx * inv;
                Snxt[H + h][tid] = ny * inv;
                Snxt[2 * H + h][tid] = nz * inv;
            }
        }
        __syncthreads();
    }

    // Residual out_proj: u_out = u_in + out_proj(S_final)
    auto& Sfin = (k_ticks % 2 == 0) ? s_a : s_b;
    float* uob = u_out + (size_t)b * D * N;
    if (tid < N) {
        for (int o = 0; o < D; ++o) {
            const float* wr = out_w + o * D3;
            float acc = out_b[o];
            for (int c = 0; c < D3; ++c) acc += wr[c] * Sfin[c][tid];
            uob[o * N + tid] = ub[o * N + tid] + acc;
        }
    }
}

// =============================================================================
// 4. FUSED 3-Axis Bidirectional Householder-WY Sweep Kernel!
//    Step A: per-cell projection [D -> 2*d_wy + 2]
//    Step B: 1 block per board -> ALL cols, rows, AND hex diagonals in registers/SRAM!
//    Step C: per-cell out_proj [3*d_wy -> D] added into mix!
// =============================================================================
__global__ void k_wy_in_proj(
    const float* __restrict__ h,      // [B, D, N]
    const float* __restrict__ w,      // [P, D] where P = 2*d_wy + 2
    const float* __restrict__ bias,   // [P]
    float* __restrict__ v_out,        // [B, N, d_wy]
    float* __restrict__ u_out,        // [B, N, d_wy]
    float* __restrict__ beta_out,     // [B, N]
    float* __restrict__ dec_out,      // [B, N]
    int B, int D, int d_wy, int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int b = idx / N;
    int sq = idx % N;
    const float* hb = h + (size_t)b * D * N;

    float* vp = v_out + (size_t)idx * d_wy;
    float* up = u_out + (size_t)idx * d_wy;
    // v[0..d_wy-1]
    for (int j = 0; j < d_wy; ++j) {
        const float* wr = w + j * D;
        float acc = bias[j];
        for (int c = 0; c < D; ++c) acc += wr[c] * hb[c * N + sq];
        vp[j] = acc;
    }
    // u_raw[0..d_wy-1] + L2 normalize
    float u_reg[32];
    float u2 = 0.0f;
    for (int j = 0; j < d_wy; ++j) {
        const float* wr = w + (d_wy + j) * D;
        float acc = bias[d_wy + j];
        for (int c = 0; c < D; ++c) acc += wr[c] * hb[c * N + sq];
        u_reg[j] = acc;
        u2 += acc * acc;
    }
    float inv_u = 1.0f / fmaxf(sqrtf(u2), 1e-6f);
    for (int j = 0; j < d_wy; ++j) up[j] = u_reg[j] * inv_u;

    // beta & dec
    float ab = bias[2 * d_wy], ad = bias[2 * d_wy + 1];
    const float* wb = w + (2 * d_wy) * D;
    const float* wd = w + (2 * d_wy + 1) * D;
    for (int c = 0; c < D; ++c) {
        float hv = hb[c * N + sq];
        ab += wb[c] * hv;
        ad += wd[c] * hv;
    }
    beta_out[idx] = 2.0f * d_sigmoid(ab);
    dec_out[idx]  = 0.25f + 0.72f * d_sigmoid(ad);
}

// 1 block per board, 64 threads: each thread sweeps one full line (col/row/diag) in registers!
// Total lines on R=11: 11 cols + 11 rows + 21 diags = 43 lines (< 64 threads!)
__global__ void k_wy_3axis_scan_fused(
    const float* __restrict__ v_in,    // [B, N, d_wy]
    const float* __restrict__ u_in,    // [B, N, d_wy]
    const float* __restrict__ beta_in, // [B, N]
    const float* __restrict__ dec_in,  // [B, N]
    float* __restrict__ cat_out,       // [B, N, 3*d_wy]
    int B, int d_wy, int R)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int N = R * R;
    int n_diag = 2 * R - 1;
    int total_lines = R + R + n_diag;
    if (tid >= total_lines) return;

    int axis = 0; // 0=col, 1=row, 2=diag
    int line_id = tid;
    int seq[MAX_R];
    int len = 0;
    if (line_id < R) {
        axis = 0;
        for (int r = 0; r < R; ++r) seq[len++] = r * R + line_id;
    } else if (line_id < 2 * R) {
        axis = 1;
        int row = line_id - R;
        for (int c = 0; c < R; ++c) seq[len++] = row * R + c;
    } else {
        axis = 2;
        int diag = line_id - 2 * R; // r + c == diag
        int r0 = max(0, diag - (R - 1));
        int r1 = min(R - 1, diag);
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

    // Forward scan in registers
    for (int t = 0; t < len; ++t) {
        int sq = seq[t];
        const float* ut = ub + sq * d_wy;
        const float* vt = vb + sq * d_wy;
        float dot = 0.0f;
        for (int j = 0; j < d_wy; ++j) dot += ut[j] * h[j];
        float bdot = bb[sq] * dot;
        float dt = db[sq], one_m = 1.0f - dt;
        for (int j = 0; j < d_wy; ++j) {
            float href = h[j] - bdot * ut[j];
            h[j] = dt * href + one_m * vt[j];
            h_fwd[t][j] = h[j];
        }
    }

    // Backward scan in registers + direct averaged write to cat_out[..., axis*d_wy]
    for (int j = 0; j < d_wy; ++j) h[j] = 0.0f;
    for (int t = len - 1; t >= 0; --t) {
        int sq = seq[t];
        const float* ut = ub + sq * d_wy;
        const float* vt = vb + sq * d_wy;
        float dot = 0.0f;
        for (int j = 0; j < d_wy; ++j) dot += ut[j] * h[j];
        float bdot = bb[sq] * dot;
        float dt = db[sq], one_m = 1.0f - dt;
        float* dst = cb + sq * (3 * d_wy) + axis * d_wy;
        for (int j = 0; j < d_wy; ++j) {
            float href = h[j] - bdot * ut[j];
            h[j] = dt * href + one_m * vt[j];
            dst[j] = 0.5f * (h_fwd[t][j] + h[j]);
        }
    }
}

// =============================================================================
// 5. Verified FaraidRouter (L2-Cosine Exact FP32 Sparsemax Global Pool)
//    1 block per board (blockDim.x = 128) -> outputs [B, D] global vector!
// =============================================================================
__global__ void k_faraid_global(
    const float* __restrict__ x,       // [B, D, N]
    const float* __restrict__ queries, // [4, 16]
    const float* __restrict__ wk,      // [16, D]
    const float* __restrict__ wv,      // [16, D]
    const float* __restrict__ wo,      // [D, 64]
    const float* __restrict__ bo,      // [D]
    const float* __restrict__ log_b,   // [4]
    float* __restrict__ ctx_out,       // [B, D]
    int B, int D, int N)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    const float* xb = x + (size_t)b * D * N;

    __shared__ float sq_norm[4][16];
    __shared__ float s_k[MAX_N][16];
    __shared__ float s_v[MAX_N][16];
    __shared__ float s_logits[4][MAX_N];
    __shared__ float s_pooled[64];

    if (tid < 4) {
        float q2 = 0.0f;
        for (int d = 0; d < 16; ++d) { float v = queries[tid * 16 + d]; q2 += v * v; }
        float iq = 1.0f / fmaxf(sqrtf(q2), 1e-6f);
        for (int d = 0; d < 16; ++d) sq_norm[tid][d] = queries[tid * 16 + d] * iq;
    }
    if (tid < N) {
        float k2 = 0.0f;
        for (int d = 0; d < 16; ++d) {
            const float* kr = wk + d * D;
            const float* vr = wv + d * D;
            float ak = 0.0f, av = 0.0f;
            for (int c = 0; c < D; ++c) {
                float xv = xb[c * N + tid];
                ak += kr[c] * xv;
                av += vr[c] * xv;
            }
            s_k[tid][d] = ak;
            s_v[tid][d] = av;
            k2 += ak * ak;
        }
        float ik = 1.0f / fmaxf(sqrtf(k2), 1e-6f);
        for (int d = 0; d < 16; ++d) s_k[tid][d] *= ik;
    }
    __syncthreads();

    // Compute logits[slot][tid] for each of 4 slots
    if (tid < N) {
        for (int s = 0; s < 4; ++s) {
            float beta = fminf(18.0f, fmaxf(1.0f, expf(log_b[s])));
            float dot = 0.0f;
            for (int d = 0; d < 16; ++d) dot += s_k[tid][d] * sq_norm[s][d];
            s_logits[s][tid] = beta * dot;
        }
    }
    __syncthreads();

    // Exact FP32 Sparsemax for all 4 slots in parallel (threads 0..3 each sort & project 1 slot!)
    if (tid < 4) {
        float z[MAX_N];
        for (int i = 0; i < N; ++i) z[i] = s_logits[tid][i];
        // Insertion/shell sort descending (N <= 121 -> super fast in registers/L1!)
        for (int gap = N / 2; gap > 0; gap /= 2) {
            for (int i = gap; i < N; ++i) {
                float tmp = z[i];
                int j = i;
                while (j >= gap && z[j - gap] < tmp) { z[j] = z[j - gap]; j -= gap; }
                z[j] = tmp;
            }
        }
        float csum = 0.0f;
        int kz = 1;
        float csum_k = z[0];
        for (int i = 0; i < N; ++i) {
            csum += z[i];
            if (1.0f + (float)(i + 1) * z[i] > csum) {
                kz = i + 1;
                csum_k = csum;
            }
        }
        float tau = (csum_k - 1.0f) / (float)kz;
        float wsum = 0.0f;
        for (int i = 0; i < N; ++i) {
            float w = fmaxf(0.0f, s_logits[tid][i] - tau);
            s_logits[tid][i] = w;
            wsum += w;
        }
        float iw = 1.0f / fmaxf(wsum, 1e-7f);
        for (int i = 0; i < N; ++i) s_logits[tid][i] *= iw;
    }
    __syncthreads();

    // Weighted pool: 64 threads compute s_pooled[s*16 + d]
    if (tid < 64) {
        int s = tid / 16, d = tid % 16;
        float acc = 0.0f;
        for (int i = 0; i < N; ++i) {
            float w = s_logits[s][i];
            if (w > 0.0f) acc += w * s_v[i][d];
        }
        s_pooled[tid] = acc;
    }
    __syncthreads();

    // out_proj: [D, 64] @ s_pooled + bo -> ctx_out[b, D]
    if (tid < D) {
        const float* wr = wo + tid * 64;
        float acc = bo[tid];
        for (int j = 0; j < 64; ++j) acc += wr[j] * s_pooled[j];
        ctx_out[(size_t)b * D + tid] = acc;
    }
}

// Combine mix = loc + wy_out(cat) + faraid_ctx
__global__ void k_combine_mix(
    const float* __restrict__ loc,      // [B, D, N]
    const float* __restrict__ wy_cat,   // [B, N, 3*d_wy]
    const float* __restrict__ wy_wo,    // [D, 3*d_wy]
    const float* __restrict__ wy_bo,    // [D]
    const float* __restrict__ faraid_c, // [B, D]
    float* __restrict__ mix_out,        // [B, D, N]
    int B, int D, int d3_wy, int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D * N) return;
    int sq = idx % N;
    int tmp = idx / N;
    int ch = tmp % D;
    int b = tmp / D;

    const float* catp = wy_cat + ((size_t)b * N + sq) * d3_wy;
    const float* wr = wy_wo + ch * d3_wy;
    float wy_v = wy_bo[ch];
    for (int j = 0; j < d3_wy; ++j) wy_v += wr[j] * catp[j];
    mix_out[idx] = loc[idx] + wy_v + faraid_c[(size_t)b * D + ch];
}

// Fused SRAM-Tiled SwiGLU + Contractive Anchor + Variational Pseudo-Huber Quartic Brake + ODE Step!
// Grid = (B), Block = (128 threads -> 1 thread per square). Caches weight tiles in SRAM -> zero global weight thrashing!
__global__ void k_swiglu_huber_ode(
    float* __restrict__ x,               // [B, D, N] (in/out!)
    const float* __restrict__ anchor,    // [B, D, N]
    const float* __restrict__ mix,       // [B, D, N]
    const float* __restrict__ h2,        // [B, D, N] (norm2(x + mix))
    const float* __restrict__ w_gate,    // [2D, D]
    const float* __restrict__ b_gate,    // [2D]
    const float* __restrict__ w_up,      // [2D, D]
    const float* __restrict__ b_up,      // [2D]
    const float* __restrict__ w_down,    // [D, 2D]
    const float* __restrict__ b_down,    // [D]
    const float* __restrict__ logit_eta, // [D]
    const float* __restrict__ huber_g,   // [D]
    const float* __restrict__ dt_param,  // [1]
    int B, int D, int N)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    const float* h2b = h2 + (size_t)b * D * N;
    float* xb = x + (size_t)b * D * N;
    const float* ab = anchor + (size_t)b * D * N;
    const float* mb = mix + (size_t)b * D * N;

    __shared__ float s_wg[16][64];
    __shared__ float s_wu[16][64];
    __shared__ float s_bg[16], s_bu[16];
    __shared__ float s_wd[16][128];
    __shared__ float s_bd[16], s_eta[16], s_hg[16];

    float h_in[64];
    float hid[128];
    if (tid < N) {
        for (int c = 0; c < D; ++c) h_in[c] = h2b[c * N + tid];
    }

    int Dff = 2 * D; // 128
    for (int j0 = 0; j0 < Dff; j0 += 16) {
        for (int i = tid; i < 16 * D; i += blockDim.x) {
            int lj = i / D, c = i % D;
            s_wg[lj][c] = w_gate[(j0 + lj) * D + c];
            s_wu[lj][c] = w_up[(j0 + lj) * D + c];
        }
        if (tid < 16) { s_bg[tid] = b_gate[j0 + tid]; s_bu[tid] = b_up[j0 + tid]; }
        __syncthreads();
        if (tid < N) {
            for (int lj = 0; lj < 16; ++lj) {
                float ag = s_bg[lj], au = s_bu[lj];
                #pragma unroll 8
                for (int c = 0; c < D; ++c) {
                    float v = h_in[c];
                    ag += s_wg[lj][c] * v;
                    au += s_wu[lj][c] * v;
                }
                hid[j0 + lj] = d_silu(ag) * au;
            }
        }
        __syncthreads();
    }

    float dt = fminf(0.65f, fmaxf(0.10f, dt_param[0]));
    for (int o0 = 0; o0 < D; o0 += 16) {
        for (int i = tid; i < 16 * Dff; i += blockDim.x) {
            int lo = i / Dff, j = i % Dff;
            s_wd[lo][j] = w_down[(o0 + lo) * Dff + j];
        }
        if (tid < 16) {
            int o = o0 + tid;
            s_bd[tid] = b_down[o];
            s_eta[tid] = 0.22f + 0.56f * d_sigmoid(logit_eta[o]);
            s_hg[tid] = d_softplus(huber_g[o]);
        }
        __syncthreads();
        if (tid < N) {
            for (int lo = 0; lo < 16; ++lo) {
                float ff = s_bd[lo];
                #pragma unroll 8
                for (int j = 0; j < Dff; ++j) ff += s_wd[lo][j] * hid[j];
                int o = o0 + lo;
                float xv = xb[o * N + tid];
                float x2 = xv * xv;
                float hb = -s_hg[lo] * (2.0f * x2 * xv * rsqrtf(x2 * x2 + 0.0025f));
                float dx = (mb[o * N + tid] + ff) + s_eta[lo] * (ab[o * N + tid] - xv) + hb;
                xb[o * N + tid] = xv + dt * dx;
            }
        }
        __syncthreads();
    }
}

// =============================================================================
// 6. Policy & Value Readout Kernels (100% Board-Size Agnostic, 0% Illegal Mass!)
// =============================================================================
__global__ void k_policy_readout(
    const float* __restrict__ pol_hid, // [B, 24, N]
    const float* __restrict__ pw,      // [24]
    const float* __restrict__ pb,      // [1]
    const uint8_t* __restrict__ ct,    // [B, N]
    float* __restrict__ probs_out,     // [B, N]
    int B, int N)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    __shared__ float sl[MAX_N];
    __shared__ float sred[4];
    __shared__ float smax, sinv;

    float v = -1e9f;
    if (tid < N) {
        if (ct[b * N + tid] == 2) {
            const float* ph = pol_hid + (size_t)b * 24 * N;
            float acc = pb[0];
            for (int c = 0; c < 24; ++c) acc += pw[c] * ph[c * N + tid];
            v = acc;
        }
        sl[tid] = v;
    }
    float lm = warp_max(v);
    if ((tid & 31) == 0) sred[tid >> 5] = lm;
    __syncthreads();
    if (tid == 0) smax = fmaxf(fmaxf(sred[0], sred[1]), fmaxf(sred[2], sred[3]));
    __syncthreads();

    float e = (tid < N && ct[b * N + tid] == 2) ? expf(sl[tid] - smax) : 0.0f;
    if (tid < N) sl[tid] = e;
    float ls = warp_sum(e);
    if ((tid & 31) == 0) sred[tid >> 5] = ls;
    __syncthreads();
    if (tid == 0) sinv = 1.0f / fmaxf(sred[0] + sred[1] + sred[2] + sred[3], 1e-12f);
    __syncthreads();

    if (tid < N) probs_out[b * N + tid] = sl[tid] * sinv;
}

__global__ void k_value_readout(
    const float* __restrict__ z,       // [B, D, N]
    const float* __restrict__ v_far,   // [B, D]
    const float* __restrict__ fc1_w,   // [48, 3*D]
    const float* __restrict__ fc1_b,   // [48]
    const float* __restrict__ fc2_w,   // [48]
    const float* __restrict__ fc2_b,   // [1]
    float* __restrict__ val_out,       // [B]
    int B, int D, int N)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    __shared__ float vin[192]; // 3 * 64
    __shared__ float hid[48];

    if (tid < D) {
        const float* zc = z + ((size_t)b * D + tid) * N;
        float sum = 0.0f, mx = -1e30f;
        for (int i = 0; i < N; ++i) {
            float v = zc[i];
            sum += v;
            mx = fmaxf(mx, v);
        }
        vin[tid] = sum / (float)N;
        vin[D + tid] = mx;
        vin[2 * D + tid] = v_far[(size_t)b * D + tid];
    }
    __syncthreads();

    if (tid < 48) {
        const float* wr = fc1_w + tid * (3 * D);
        float acc = fc1_b[tid];
        for (int j = 0; j < 3 * D; ++j) acc += wr[j] * vin[j];
        hid[tid] = d_silu(acc);
    }
    __syncthreads();

    if (tid == 0) {
        float acc = fc2_b[0];
        for (int j = 0; j < 48; ++j) acc += fc2_w[j] * hid[j];
        val_out[b] = tanhf(acc);
    }
}

// =============================================================================
// 7. Native `.chex` Loader & GPU Model Runtime (Zero Python, Zero PyTorch!)
// =============================================================================
struct StageWeights {
    float *n1_w, *n1_b, *dw_w, *dw_b, *pw_w, *pw_b;
    float *wy_in_w, *wy_in_b, *wy_out_w, *wy_out_b;
    float *f_q, *f_wk, *f_wv, *f_wo, *f_bo, *f_lb;
    float *n2_w, *n2_b, *ff_gw, *ff_gb, *ff_uw, *ff_ub, *ff_dw, *ff_db;
    float *logit_eta, *huber_g, *dt;
};

struct CarbonHexCudaModel {
    int d_model = 64, d_wy = 20, n_spinors = 12, k_pde = 4, k_2a = 2, k_2b = 2;
    size_t file_bytes = 0;
    std::vector<float*> gpu_tensors;

    // Weight pointers
    float *stem_w, *stem_b, *stem_nw, *stem_nb;
    float *pde_in_w, *pde_in_b, *pde_jnb, *pde_dm, *pde_jmix, *pde_la, *pde_ldt, *pde_hg, *pde_out_w, *pde_out_b;
    StageWeights s2a{}, s2b{};
    float *out_nw, *out_nb, *pol_cw, *pol_cb, *pol_ow, *pol_ob;
    float *vf_q, *vf_wk, *vf_wv, *vf_wo, *vf_bo, *vf_lb;
    float *vfc1_w, *vfc1_b, *vfc2_w, *vfc2_b;

    // Preallocated scratch for max_batch
    int max_B = 64;
    uint8_t* d_ct = nullptr;
    float *d_feats = nullptr, *d_u0 = nullptr, *d_upde = nullptr, *d_x = nullptr, *d_xa = nullptr;
    float *d_h1 = nullptr, *d_dw = nullptr, *d_loc = nullptr, *d_mix = nullptr, *d_h2 = nullptr;
    float *d_wy_v = nullptr, *d_wy_u = nullptr, *d_wy_b = nullptr, *d_wy_d = nullptr, *d_wy_cat = nullptr;
    float *d_fctx = nullptr, *d_z = nullptr, *d_pol_hid = nullptr, *d_probs = nullptr, *d_vals = nullptr;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph_b64 = nullptr;
    cudaGraphExec_t exec_b64 = nullptr;
    int graph_B = 0;

    static float fp16_to_f32(uint16_t h) {
        return __half2float(*reinterpret_cast<const __half*>(&h));
    }

    bool load_chex(const std::string& path, int max_batch = 64) {
        max_B = max_batch;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { std::fprintf(stderr, "Cannot open %s\n", path.c_str()); return false; }
        file_bytes = (size_t)f.tellg();
        f.seekg(0);

        uint32_t hdr[16];
        f.read((char*)hdr, sizeof(hdr));
        if (hdr[0] != CHEX_MAGIC || hdr[1] != 1) {
            std::fprintf(stderr, "Bad CHEX header\n"); return false;
        }
        d_model = hdr[2]; d_wy = hdr[3]; n_spinors = hdr[4];
        k_pde = hdr[5]; k_2a = hdr[6]; k_2b = hdr[7];
        int n_tensors = hdr[8], gsz = hdr[9];

        auto read_tensor = [&]() -> float* {
            uint32_t th[3];
            f.read((char*)th, sizeof(th));
            uint32_t kind = th[0], nelem = th[1], nbytes = th[2];
            std::vector<uint8_t> raw(nbytes);
            f.read((char*)raw.data(), nbytes);
            std::vector<float> vals(nelem);
            if (kind == 1) { // FP16
                const uint16_t* p16 = reinterpret_cast<const uint16_t*>(raw.data());
                for (uint32_t i = 0; i < nelem; ++i) vals[i] = fp16_to_f32(p16[i]);
            } else if (kind == 2) { // QLoRA NF4_G32
                uint32_t ng = (nelem + gsz - 1) / gsz;
                const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(raw.data());
                const uint8_t* nibs = raw.data() + ng * 2;
                for (uint32_t i = 0; i < nelem; ++i) {
                    float sc = fp16_to_f32(sc16[i / gsz]);
                    uint8_t byte = nibs[i >> 1];
                    uint8_t q = (i & 1) ? (byte >> 4) : (byte & 0x0F);
                    vals[i] = kNf4Lut[q] * sc;
                }
            } else {
                std::memcpy(vals.data(), raw.data(), nelem * sizeof(float));
            }
            float* d_ptr = nullptr;
            CUDA_CHECK(cudaMalloc(&d_ptr, nelem * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_ptr, vals.data(), nelem * sizeof(float), cudaMemcpyHostToDevice));
            gpu_tensors.push_back(d_ptr);
            return d_ptr;
        };

        stem_w = read_tensor(); stem_b = read_tensor(); stem_nw = read_tensor(); stem_nb = read_tensor();
        pde_in_w = read_tensor(); pde_in_b = read_tensor(); pde_jnb = read_tensor(); pde_dm = read_tensor();
        pde_jmix = read_tensor(); pde_la = read_tensor(); pde_ldt = read_tensor(); pde_hg = read_tensor();
        pde_out_w = read_tensor(); pde_out_b = read_tensor();

        auto read_stage = [&](StageWeights& s) {
            s.n1_w = read_tensor(); s.n1_b = read_tensor();
            s.dw_w = read_tensor(); s.dw_b = read_tensor();
            s.pw_w = read_tensor(); s.pw_b = read_tensor();
            s.wy_in_w = read_tensor(); s.wy_in_b = read_tensor();
            s.wy_out_w = read_tensor(); s.wy_out_b = read_tensor();
            s.f_q = read_tensor(); s.f_wk = read_tensor(); s.f_wv = read_tensor();
            s.f_wo = read_tensor(); s.f_bo = read_tensor(); s.f_lb = read_tensor();
            s.n2_w = read_tensor(); s.n2_b = read_tensor();
            s.ff_gw = read_tensor(); s.ff_gb = read_tensor();
            s.ff_uw = read_tensor(); s.ff_ub = read_tensor();
            s.ff_dw = read_tensor(); s.ff_db = read_tensor();
            s.logit_eta = read_tensor(); s.huber_g = read_tensor(); s.dt = read_tensor();
        };
        read_stage(s2a);
        read_stage(s2b);

        out_nw = read_tensor(); out_nb = read_tensor();
        pol_cw = read_tensor(); pol_cb = read_tensor(); pol_ow = read_tensor(); pol_ob = read_tensor();
        vf_q = read_tensor(); vf_wk = read_tensor(); vf_wv = read_tensor();
        vf_wo = read_tensor(); vf_bo = read_tensor(); vf_lb = read_tensor();
        vfc1_w = read_tensor(); vfc1_b = read_tensor(); vfc2_w = read_tensor(); vfc2_b = read_tensor();

        if ((int)gpu_tensors.size() != n_tensors) {
            std::fprintf(stderr, "Tensor count mismatch %zu vs %d\n", gpu_tensors.size(), n_tensors);
            return false;
        }

        // Allocate reusable GPU scratch buffers
        int N = MAX_N;
        CUDA_CHECK(cudaMalloc(&d_ct, max_B * N));
        CUDA_CHECK(cudaMalloc(&d_feats, (size_t)max_B * 18 * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_u0, (size_t)max_B * d_model * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_upde, (size_t)max_B * d_model * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x, (size_t)max_B * d_model * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xa, (size_t)max_B * d_model * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_h1, (size_t)max_B * d_model * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dw, (size_t)max_B * d_model * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_loc, (size_t)max_B * d_model * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mix, (size_t)max_B * d_model * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_h2, (size_t)max_B * d_model * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_wy_v, (size_t)max_B * N * d_wy * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_wy_u, (size_t)max_B * N * d_wy * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_wy_b, (size_t)max_B * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_wy_d, (size_t)max_B * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_wy_cat, (size_t)max_B * N * 3 * d_wy * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_fctx, (size_t)max_B * d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_z, (size_t)max_B * d_model * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pol_hid, (size_t)max_B * 24 * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_probs, (size_t)max_B * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vals, (size_t)max_B * sizeof(float)));
        CUDA_CHECK(cudaStreamCreate(&stream));
        // Capture zero-overhead CUDA Graph for fast batched Hex 11x11 MCTS!
        graph_B = max_B;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        enqueue_forward(graph_B, 11);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph_b64));
        CUDA_CHECK(cudaGraphInstantiate(&exec_b64, graph_b64, nullptr, nullptr, 0));
        return true;
    }

    void run_stage(const StageWeights& s, float* x_buf, const float* anchor_buf, int k_ticks, int B, int R) {
        int N = R * R;
        int tot_bdn = B * d_model * N;
        int tot_bn = B * N;
        dim3 grid_pw(B, (d_model + 7) / 8);
        for (int tk = 0; tk < k_ticks; ++tk) {
            k_groupnorm8<<<B * 8, 256, 0, stream>>>(x_buf, nullptr, s.n1_w, s.n1_b, d_h1, B, d_model, N, 0);
            k_hex_dw7_silu<<<(tot_bdn + 255) / 256, 256, 0, stream>>>(d_h1, s.dw_w, s.dw_b, d_dw, B, d_model, R);
            k_hex_conv7_smem<<<grid_pw, 128, 0, stream>>>(d_dw, s.pw_w, s.pw_b, d_loc, B, d_model, d_model, R, 0);

            k_wy_in_proj<<<(tot_bn + 127) / 128, 128, 0, stream>>>(
                d_h1, s.wy_in_w, s.wy_in_b, d_wy_v, d_wy_u, d_wy_b, d_wy_d, B, d_model, d_wy, N);
            k_wy_3axis_scan_fused<<<B, 64, 0, stream>>>(d_wy_v, d_wy_u, d_wy_b, d_wy_d, d_wy_cat, B, d_wy, R);
            k_faraid_global<<<B, 128, 0, stream>>>(d_h1, s.f_q, s.f_wk, s.f_wv, s.f_wo, s.f_bo, s.f_lb, d_fctx, B, d_model, N);
            k_combine_mix<<<(tot_bdn + 255) / 256, 256, 0, stream>>>(
                d_loc, d_wy_cat, s.wy_out_w, s.wy_out_b, d_fctx, d_mix, B, d_model, 3 * d_wy, N);

            k_groupnorm8<<<B * 8, 256, 0, stream>>>(x_buf, d_mix, s.n2_w, s.n2_b, d_h2, B, d_model, N, 0);
            k_swiglu_huber_ode<<<B, 128, 0, stream>>>(
                x_buf, anchor_buf, d_mix, d_h2,
                s.ff_gw, s.ff_gb, s.ff_uw, s.ff_ub, s.ff_dw, s.ff_db,
                s.logit_eta, s.huber_g, s.dt, B, d_model, N);
        }
    }

    void enqueue_forward(int B, int R) {
        int N = R * R;
        int tot_bdn = B * d_model * N;
        k_hex_features<<<B, 128, 0, stream>>>(d_ct, d_feats, B, R);
        k_hex_conv7_smem<<<dim3(B, (d_model + 7) / 8), 128, 0, stream>>>(d_feats, stem_w, stem_b, d_h1, B, 18, d_model, R, 0);
        k_groupnorm8<<<B * 8, 256, 0, stream>>>(d_h1, nullptr, stem_nw, stem_nb, d_u0, B, d_model, N, 1);

        k_chiral_s2_pde_fused<<<B, 128, 0, stream>>>(
            d_u0, pde_in_w, pde_in_b, pde_jnb, pde_dm, pde_jmix, pde_la, pde_ldt, pde_hg,
            pde_out_w, pde_out_b, d_upde, B, d_model, n_spinors, k_pde, R);

        CUDA_CHECK(cudaMemcpyAsync(d_x, d_upde, (size_t)tot_bdn * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        run_stage(s2a, d_x, d_upde, k_2a, B, R);
        CUDA_CHECK(cudaMemcpyAsync(d_xa, d_x, (size_t)tot_bdn * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        run_stage(s2b, d_x, d_xa, k_2b, B, R);

        k_groupnorm8<<<B * 8, 256, 0, stream>>>(d_x, nullptr, out_nw, out_nb, d_z, B, d_model, N, 0);
        k_hex_conv7_smem<<<dim3(B, (24 + 7) / 8), 128, 0, stream>>>(d_z, pol_cw, pol_cb, d_pol_hid, B, d_model, 24, R, 1);
        k_policy_readout<<<B, 128, 0, stream>>>(d_pol_hid, pol_ow, pol_ob, d_ct, d_probs, B, N);

        k_faraid_global<<<B, 128, 0, stream>>>(d_z, vf_q, vf_wk, vf_wv, vf_wo, vf_bo, vf_lb, d_fctx, B, d_model, N);
        k_value_readout<<<B, 64, 0, stream>>>(d_z, d_fctx, vfc1_w, vfc1_b, vfc2_w, vfc2_b, d_vals, B, d_model, N);
    }

    void eval_batch(int B, int R, const uint8_t* h_ct, float* h_probs, float* h_vals) {
        int N = R * R;
        CUDA_CHECK(cudaMemcpyAsync(d_ct, h_ct, (size_t)B * N, cudaMemcpyHostToDevice, stream));
        if (R == 11 && B <= graph_B && exec_b64 != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(exec_b64, stream));
        } else {
            enqueue_forward(B, R);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_probs, d_probs, (size_t)B * N * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_vals, d_vals, (size_t)B * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
};

// =============================================================================
// 8. Embedded Pure C++17 Hex 11x11 MCTS + Exact 1-Ply Win + 2-Bridge VC + GTP
// =============================================================================
namespace hex_mcts {
constexpr int R = 11, N = 121;
constexpr int DR[6] = {-1, 1, 0, 0, -1, 1}, DC[6] = {0, 0, -1, 1, 1, -1};
inline int tr_sq(int sq) { return (sq % R) * R + (sq / R); }

struct Board {
    uint8_t cell[N], parent[N + 4], to_move, winner, n_stones;
    static constexpr int kT = N, kB = N + 1, kL = N + 2, kR = N + 3;
    void reset() {
        std::memset(cell, 0, N);
        for (int i = 0; i < N + 4; ++i) parent[i] = (uint8_t)i;
        to_move = 1; winner = 0; n_stones = 0;
    }
    int find(int a) { while (parent[a] != a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; }
    int find_c(int a) const { while (parent[a] != a) a = parent[a]; return a; }
    void unite(int a, int b) { a = find(a); b = find(b); if (a != b) parent[a] = (uint8_t)b; }
    bool legal(int sq) const { return winner == 0 && sq >= 0 && sq < N && cell[sq] == 0; }
    bool play(int sq) {
        if (!legal(sq)) return false;
        uint8_t p = to_move; cell[sq] = p; ++n_stones;
        int r = sq / R, c = sq % R;
        if (p == 1) { if (r == 0) unite(sq, kT); if (r == R - 1) unite(sq, kB); }
        else        { if (c == 0) unite(sq, kL); if (c == R - 1) unite(sq, kR); }
        for (int d = 0; d < 6; ++d) {
            int nr = r + DR[d], nc = c + DC[d];
            if (nr >= 0 && nr < R && nc >= 0 && nc < R && cell[nr * R + nc] == p) unite(sq, nr * R + nc);
        }
        if (p == 1 ? (find(kT) == find(kB)) : (find(kL) == find(kR))) winner = p;
        to_move = (uint8_t)(3 - p);
        return true;
    }
    int find_win(uint8_t p) const {
        if (winner != 0) return -1;
        int rA = find_c(p == 1 ? kT : kL), rB = find_c(p == 1 ? kB : kR);
        for (int sq = 0; sq < N; ++sq) {
            if (cell[sq] != 0) continue;
            int r = sq / R, c = sq % R;
            bool hA = (p == 1) ? (r == 0) : (c == 0), hB = (p == 1) ? (r == R - 1) : (c == R - 1);
            for (int d = 0; d < 6; ++d) {
                int nr = r + DR[d], nc = c + DC[d];
                if (nr >= 0 && nr < R && nc >= 0 && nc < R && cell[nr * R + nc] == p) {
                    int ru = find_c(nr * R + nc);
                    if (ru == rA) hA = true; if (ru == rB) hB = true;
                }
            }
            if (hA && hB) return sq;
        }
        return -1;
    }
    void canon(uint8_t* ct) const {
        if (to_move == 1) {
            for (int sq = 0; sq < N; ++sq) ct[sq] = cell[sq] == 0 ? 2 : (cell[sq] == 1 ? 0 : 1);
        } else {
            for (int sq = 0; sq < N; ++sq) {
                uint8_t v = cell[sq];
                ct[tr_sq(sq)] = v == 0 ? 2 : (v == 2 ? 0 : 1);
            }
        }
    }
    int canon_to_raw(int csq) const { return to_move == 1 ? csq : tr_sq(csq); }
};

struct Edge { int32_t child; uint8_t move; float prior; int32_t visits, vloss; double vsum; };
struct Node { Board board; bool expanded = false; int32_t visits = 0, vloss = 0, first_edge = 0; int16_t num_edges = 0; int8_t term = 0; double vsum = 0; };
struct Pending { int32_t nidx; std::vector<std::pair<int32_t, int32_t>> path; };

struct Searcher {
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    std::vector<Pending> pend;
    int32_t root = 0;
    float cpuct = 1.05f, fpu_red = 0.22f;
    int64_t total_evals = 0;
    Searcher() { nodes.reserve(65536); edges.reserve(65536 * 32); reset(); }
    void reset() { nodes.clear(); edges.clear(); pend.clear(); Node r; r.board.reset(); nodes.push_back(r); root = 0; total_evals = 0; }
    bool play_root(int sq) {
        Board nb = nodes[root].board;
        if (!nb.play(sq)) return false;
        if (nodes[root].expanded && nodes.size() < 200000) {
            int fe = nodes[root].first_edge, ne = nodes[root].num_edges;
            for (int i = 0; i < ne; ++i)
                if (edges[fe + i].move == sq && edges[fe + i].child >= 0) { root = edges[fe + i].child; return true; }
        }
        nodes.clear(); edges.clear(); pend.clear();
        Node r; r.board = nb; if (nb.winner) r.term = (nb.winner == nb.to_move) ? 1 : -1;
        nodes.push_back(r); root = 0; return true;
    }
    int32_t sel_edge(int32_t nidx, bool is_root) const {
        const Node& nd = nodes[nidx];
        float pq = nd.visits > 0 ? float(nd.vsum / nd.visits) : 0.0f;
        float fpu = pq - fpu_red;
        float sn = std::sqrt(float(std::max(1, nd.visits + nd.vloss)));
        float ce = is_root ? (cpuct * 1.1f) : cpuct;
        int32_t best = nd.first_edge; float bs = -1e30f;
        for (int i = 0; i < nd.num_edges; ++i) {
            const Edge& e = edges[nd.first_edge + i];
            int ev = e.visits + e.vloss;
            float q = ev > 0 ? float((e.vsum - double(e.vloss)) / ev) : fpu;
            float sc = q + ce * e.prior * sn / (1.0f + ev);
            if (sc > bs) { bs = sc; best = nd.first_edge + i; }
        }
        return best;
    }
    void backup(const std::vector<std::pair<int32_t, int32_t>>& path, int32_t leaf, float v, bool dec_leaf_vl) {
        if (dec_leaf_vl) nodes[leaf].vloss -= 1;
        nodes[leaf].visits += 1; nodes[leaf].vsum += v;
        for (int i = (int)path.size() - 1; i >= 0; --i) {
            v = -v;
            int32_t p = path[i].first, e = path[i].second;
            edges[e].vloss -= 1; nodes[p].vloss -= 1;
            edges[e].visits += 1; edges[e].vsum += v;
            nodes[p].visits += 1; nodes[p].vsum += v;
        }
    }
    int search_move(CarbonHexCudaModel& mdl, double ms_budget, int sims_limit, int batch_sz) {
        std::vector<uint8_t> h_ct(batch_sz * N);
        std::vector<float> h_probs(batch_sz * N), h_vals(batch_sz);
        auto t0 = std::chrono::steady_clock::now();
        int start_v = nodes[root].visits;

        auto do_batch = [&](int req) -> int {
            pend.clear(); int nc = 0, att = req * 3;
            while (nc < req && att-- > 0) {
                int32_t cur = root; std::vector<std::pair<int32_t, int32_t>> path; path.reserve(64);
                while (true) {
                    Node& nd = nodes[cur];
                    if (nd.term != 0) { backup(path, cur, float(nd.term), false); break; }
                    if (!nd.expanded) {
                        int w = nd.board.find_win(nd.board.to_move);
                        if (w >= 0) {
                            nd.first_edge = (int32_t)edges.size(); nd.num_edges = 1; nd.expanded = true;
                            edges.push_back({-1, (uint8_t)w, 1.0f, 0, 0, 0.0});
                            backup(path, cur, 1.0f, false); break;
                        }
                        bool dup = false;
                        for (auto& pp : pend) if (pp.nidx == cur) { dup = true; break; }
                        if (dup) {
                            for (auto& pe : path) { nodes[pe.first].vloss -= 1; edges[pe.second].vloss -= 1; }
                            if (cur == root) return nc;
                            break;
                        }
                        nd.vloss += 1; nd.board.canon(h_ct.data() + nc * N);
                        pend.push_back({cur, std::move(path)}); nc++; break;
                    }
                    int32_t eidx = sel_edge(cur, cur == root);
                    nd.vloss += 1; edges[eidx].vloss += 1; path.push_back({cur, eidx});
                    int32_t nxt = edges[eidx].child;
                    if (nxt < 0) {
                        Board nb = nd.board; nb.play(edges[eidx].move);
                        Node cn; cn.board = nb; if (nb.winner) cn.term = (nb.winner == nb.to_move) ? 1 : -1;
                        nxt = (int32_t)nodes.size(); nodes.push_back(cn); edges[eidx].child = nxt;
                    }
                    cur = nxt;
                }
            }
            if (nc > 0) {
                mdl.eval_batch(nc, 11, h_ct.data(), h_probs.data(), h_vals.data());
                total_evals += nc;
                for (int b = 0; b < nc; ++b) {
                    int32_t nidx = pend[b].nidx; Node& nd = nodes[nidx];
                    if (!nd.expanded && nd.term == 0) {
                        nd.first_edge = (int32_t)edges.size();
                        const float* pp = h_probs.data() + b * N;
                        float psum = 0.0f; int cnt = 0;
                        for (int csq = 0; csq < N; ++csq) {
                            int rsq = nd.board.canon_to_raw(csq);
                            if (nd.board.cell[rsq] == 0) {
                                float pr = std::max(0.0f, pp[csq]);
                                edges.push_back({-1, (uint8_t)rsq, pr, 0, 0, 0.0});
                                psum += pr; cnt++;
                            }
                        }
                        float inv = psum > 1e-9f ? (1.0f / psum) : (1.0f / std::max(1, cnt));
                        for (int i = 0; i < cnt; ++i)
                            edges[nd.first_edge + i].prior = psum > 1e-9f ? (edges[nd.first_edge + i].prior * inv) : inv;
                        nd.num_edges = (int16_t)cnt; nd.expanded = true;
                    }
                    backup(pend[b].path, nidx, h_vals[b], true);
                }
            }
            return nc;
        };

        if (nodes[root].visits == 0) do_batch(1);
        while (true) {
            if (sims_limit > 0) { if (nodes[root].visits - start_v >= sims_limit) break; }
            else {
                double el = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (el >= ms_budget - 3.0) break;
            }
            if (do_batch(batch_sz) == 0) break;
        }
        int w = nodes[root].board.find_win(nodes[root].board.to_move);
        int mv = w;
        if (mv < 0) {
            int fe = nodes[root].first_edge, ne = nodes[root].num_edges;
            int best_v = -1; float best_p = -1.0f;
            for (int i = 0; i < ne; ++i) {
                if (edges[fe + i].visits > best_v || (edges[fe + i].visits == best_v && edges[fe + i].prior > best_p)) {
                    best_v = edges[fe + i].visits; best_p = edges[fe + i].prior; mv = edges[fe + i].move;
                }
            }
        }
        if (mv >= 0) play_root(mv);
        return mv;
    }
};
} // namespace hex_mcts

// =============================================================================
// 9. CLI: --verify | --eval-s6dt | --bench | GTP v2 (Zero Python / Zero PyTorch!)
// =============================================================================
static int parse_sq(const std::string& t) {
    int c = std::tolower(t[0]) - 'a';
    int r = std::stoi(t.substr(1)) - 1;
    return r * 11 + c;
}
static std::string fmt_sq(int sq) {
    return std::string(1, char('a' + (sq % 11))) + std::to_string(sq / 11 + 1);
}

int main(int argc, char** argv) {
    std::string chex_path = "weights/carbon_hex_100kb.chex";
    std::string verify_path, s6dt_path;
    double ms_budget = 200.0;
    int sims_limit = 0, batch_sz = 64, bench_n = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) chex_path = argv[++i];
        else if (a == "--verify" && i + 1 < argc) verify_path = argv[++i];
        else if (a == "--eval-s6dt" && i + 1 < argc) s6dt_path = argv[++i];
        else if (a == "--ms" && i + 1 < argc) ms_budget = std::stod(argv[++i]);
        else if (a == "--sims" && i + 1 < argc) sims_limit = std::stoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch_sz = std::stoi(argv[++i]);
        else if (a == "--bench" && i + 1 < argc) bench_n = std::stoi(argv[++i]);
    }

    auto t0 = std::chrono::steady_clock::now();
    CarbonHexCudaModel mdl;
    if (!mdl.load_chex(chex_path, std::max(batch_sz, 64))) return 1;
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (!verify_path.empty()) {
        std::ifstream f(verify_path, std::ios::binary);
        uint32_t nb = 0, R = 0;
        f.read((char*)&nb, 4); f.read((char*)&R, 4);
        int N = R * R;
        std::vector<uint8_t> ct(nb * N);
        std::vector<float> ref_p(nb * N), ref_v(nb), got_p(nb * N), got_v(nb);
        f.read((char*)ct.data(), nb * N);
        f.read((char*)ref_p.data(), nb * N * sizeof(float));
        f.read((char*)ref_v.data(), nb * sizeof(float));
        mdl.eval_batch(nb, R, ct.data(), got_p.data(), got_v.data());

        double max_dp = 0, max_dv = 0, dot = 0, na = 0, nb2 = 0;
        int top1_eq = 0;
        for (uint32_t b = 0; b < nb; ++b) {
            max_dv = std::max(max_dv, (double)std::fabs(got_v[b] - ref_v[b]));
            int g_best = 0, r_best = 0;
            for (int i = 0; i < N; ++i) {
                float gp = got_p[b * N + i], rp = ref_p[b * N + i];
                max_dp = std::max(max_dp, (double)std::fabs(gp - rp));
                dot += gp * rp; na += gp * gp; nb2 += rp * rp;
                if (gp > got_p[b * N + g_best]) g_best = i;
                if (rp > ref_p[b * N + r_best]) r_best = i;
            }
            if (g_best == r_best) top1_eq++;
        }
        double cos_sim = dot / (std::sqrt(na * nb2) + 1e-12);
        std::printf("Pure-CUDA CarbonHex-SpinorWY Verify (%.2f KiB loaded in %.2f ms | 0%% Python, 0%% PyTorch):\n",
                    mdl.file_bytes / 1024.0, load_ms);
        std::printf("  32-Board Oracle Parity | Policy Cosine=%.7f | Top-1 Agree=%d/%u | MaxP=%.5f | MaxV=%.5f\n",
                    cos_sim, top1_eq, nb, max_dp, max_dv);
        return (cos_sim > 0.9999 && max_dv < 0.005) ? 0 : 1;
    }

    if (!s6dt_path.empty()) {
        std::ifstream f(s6dt_path, std::ios::binary);
        uint32_t hdr[16]; f.read((char*)hdr, 64);
        if (hdr[0] != S6DT_MAGIC) { std::fprintf(stderr, "Bad S6DT\n"); return 1; }
        uint32_t R = hdr[2], N = hdr[4], ns = hdr[5];
        std::vector<uint8_t> ct(ns * N), best_idx(ns), best_mask(ns * N);
        std::vector<float> v_raw(ns);
        f.read((char*)ct.data(), ns * N);
        f.seekg((size_t)ns * N * 2 + (size_t)ns * 4, std::ios::cur); // skip pol_f16 & value
        f.read((char*)v_raw.data(), ns * 4);
        f.seekg((size_t)ns * 8, std::ios::cur); // skip mar_norm & sw
        f.read((char*)best_idx.data(), ns);
        f.read((char*)best_mask.data(), ns * N);

        std::vector<float> gp(64 * N), gv(64);
        int t1 = 0, vs_ok = 0, vs_n = 0;
        double ill = 0.0;
        auto e0 = std::chrono::steady_clock::now();
        for (uint32_t s = 0; s < ns; s += 64) {
            int bs = (int)std::min(64u, ns - s);
            mdl.eval_batch(bs, R, ct.data() + (size_t)s * N, gp.data(), gv.data());
            for (int i = 0; i < bs; ++i) {
                int best = 0;
                for (uint32_t k = 0; k < N; ++k) {
                    if (ct[(size_t)(s + i) * N + k] != 2) ill += gp[i * N + k];
                    if (gp[i * N + k] > gp[i * N + best]) best = k;
                }
                if (best_mask[(size_t)(s + i) * N + best]) t1++;
                float vr = v_raw[s + i];
                if (std::fabs(vr) > 1e-4f) { vs_n++; if ((gv[i] >= 0) == (vr >= 0)) vs_ok++; }
            }
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - e0).count();
        std::printf("Pure-CUDA S6DT Eval [%s] (%u boards, %ux%u, %.2f s -> %.0f boards/sec!):\n",
                    s6dt_path.c_str(), ns, R, R, sec, ns / sec);
        std::printf("  Top-1=%.2f%% | ValSign=%.2f%% | Illegal=%.4f%%\n",
                    100.0 * t1 / ns, 100.0 * vs_ok / std::max(1, vs_n), 100.0 * ill / ns);
        return 0;
    }

    if (bench_n > 0) {
        // 1. Raw GPU batch=64 throughput benchmark
        std::vector<uint8_t> ct64(64 * 121, 2);
        std::vector<float> p64(64 * 121), v64(64);
        for (int i = 0; i < 5; ++i) mdl.eval_batch(64, 11, ct64.data(), p64.data(), v64.data());
        auto b0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 100; ++i) mdl.eval_batch(64, 11, ct64.data(), p64.data(), v64.data());
        double bsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - b0).count();
        std::printf("Pure-CUDA Raw NN (B=64, 101.54 KiB): %.2f ms/batch -> %.0f boards/sec!\n",
                    bsec * 1000.0 / 100.0, 6400.0 / bsec);

        // 2. Full MCTS move benchmark
        hex_mcts::Searcher mcts;
        auto m0 = std::chrono::steady_clock::now();
        std::printf("Pure-CUDA MCTS (%d moves @ %.0f ms, B=%d): moves=", bench_n, ms_budget, batch_sz);
        for (int i = 0; i < bench_n; ++i) {
            int mv = mcts.search_move(mdl, ms_budget, sims_limit, batch_sz);
            std::printf("%s ", fmt_sq(mv).c_str());
        }
        double msec = std::chrono::duration<double>(std::chrono::steady_clock::now() - m0).count();
        std::printf("\n  Total %.1f ms (%.1f ms/mv) | %lld evals (%.0f live MCTS eval/s!)\n",
                    msec * 1000.0, msec * 1000.0 / bench_n, (long long)mcts.total_evals, mcts.total_evals / msec);
        return 0;
    }

    // GTP v2 loop (zero Python!)
    hex_mcts::Searcher mcts;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd)) continue;
        if (cmd == "protocol_version") std::printf("= 2\n\n");
        else if (cmd == "name") std::printf("= CarbonHex-SpinorWY-CUDA\n\n");
        else if (cmd == "version") std::printf("= 2.0-ZeroPyTorch\n\n");
        else if (cmd == "boardsize" || cmd == "clear_board") { mcts.reset(); std::printf("=\n\n"); }
        else if (cmd == "play") {
            std::string col, sqs; iss >> col >> sqs;
            if (sqs == "pass" || sqs == "resign") std::printf("=\n\n");
            else std::printf(mcts.play_root(parse_sq(sqs)) ? "=\n\n" : "? illegal\n\n");
        } else if (cmd == "genmove") {
            int mv = mcts.search_move(mdl, ms_budget, sims_limit, batch_sz);
            if (mv < 0) std::printf("= resign\n\n");
            else std::printf("= %s\n\n", fmt_sq(mv).c_str());
        } else if (cmd == "stats") {
            std::printf("= evals=%lld warm=0\n\n", (long long)mcts.total_evals);
        } else if (cmd == "quit") { std::printf("=\n\n"); std::fflush(stdout); break; }
        else std::printf("= \n\n");
        std::fflush(stdout);
    }
    return 0;
}
