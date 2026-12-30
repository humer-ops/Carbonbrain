// =============================================================================
// CarbonBrain v3 — Pure Bare-Metal C++17 / CUDA GPU Engine ("CBV3")
// 0% Python | 0% PyTorch | 0% libtorch | Native __dp4a INT8 + CUDA Graph!
//
// Loads the exact same 13.20 MB `.carbon` / `.bin` CBV3 file as CPU `carbon_v3`
// directly into RTX 5050 VRAM and runs:
//   - 6 x O(1) Householder-WY Glial blocks (fixed SRAM/VRAM state)
//   - 2 x Haar-Calibrated Passive e-Loxo-Rel Lookup layers (tiny 2L rolling KV)
//   - Open-Top Zero-sqrt Conformal Spin*(D,1) Mobius Spinor Loop
//   - Native __dp4a Q8_0 matvec kernels + exact parity with CPU carbon_v3!
//
// Compile (RTX 5050 / sm_89+ PTX forward-compatible):
//   nvcc -O3 -std=c++17 -arch=compute_89 -code=compute_89 src/carbon_v3_cuda.cu -o src/carbon_v3_cuda
// =============================================================================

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
#include <random>
#include <string>
#include <vector>

static constexpr uint32_t MAGIC_V3_Q8GM = 0x43425633u; // "CBV3"
static constexpr int MAX_LOXO_CTX = 2048;

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

struct FileHeaderV3 {
    uint32_t magic;
    uint32_t version;
    uint32_t vocab;
    uint32_t c_spin;
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t d_mem;
    uint32_t loxo_mask;
    float gamma_val;
    float alpha_val;
};

struct DevMat {
    int rows = 0, cols = 0;
    const int8_t* q8 = nullptr;
    const float* scale = nullptr;
    const int32_t* sum_q = nullptr;
};

struct DevLayer {
    bool is_loxo = false;
    int wy_idx = -1;
    int loxo_idx = -1;
    // WY
    DevMat w_conv, w_u, w_j, w_q, w_out, w_gate;
    const float* b_conv = nullptr;
    const float* w_b = nullptr;
    const float* b_b = nullptr;
    const float* g_h = nullptr;
    // Loxo-Rel
    DevMat l_wq, l_wk, l_wv, l_wout, l_wgate;
    const float* l_wdec = nullptr;
    const float* l_bdec = nullptr;
    const float* l_eps = nullptr;
    const float* l_beta = nullptr;
    const float* l_freqs = nullptr;
};

// =============================================================================
// Device Helpers & Pure CUDA Kernels (Zero PyTorch!)
// =============================================================================
__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ int warp_sum_i(int v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ float d_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

// Copy embedding row for byte_in into h[0..d_model-1]
__global__ void k_embed_byte(const float* __restrict__ emb, float* __restrict__ h,
                             const int* __restrict__ d_byte_in, int d_model) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < d_model) {
        int b = *d_byte_in;
        h[i] = emb[(size_t)b * d_model + i];
    }
}

// Quantize float x[0..n-1] -> uint8 u8[0..n-1] + scalar *s_x (1 block, 256 threads)
__global__ void k_quant_u8(const float* __restrict__ x, uint8_t* __restrict__ u8,
                           float* __restrict__ s_x_out, int n) {
    __shared__ float smax[8];
    float lm = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) lm = fmaxf(lm, fabsf(x[i]));
    lm = warp_max(lm);
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = lm;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? smax[threadIdx.x] : 0.0f;
        v = warp_max(v);
        if (threadIdx.x == 0) {
            float amax = fmaxf(v, 1e-8f);
            smax[0] = amax;
            *s_x_out = amax * (1.0f / 127.0f);
        }
    }
    __syncthreads();
    float inv = 127.0f / smax[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float q = rintf(x[i] * inv) + 128.0f;
        q = fminf(255.0f, fmaxf(1.0f, q));
        u8[i] = (uint8_t)q;
    }
}

// Native __dp4a Q8_0 MatVec: 1 warp (32 threads) per output row, 4 warps/block!
// cols must be multiple of 4 (true for all CBV3 matrices: 576, 384, 256!).
__global__ void k_matvec_q8_dp4a(
    float* __restrict__ out,
    const int8_t* __restrict__ q8,
    const float* __restrict__ w_scale,
    const int32_t* __restrict__ sum_q,
    const uint8_t* __restrict__ x_u8,
    const float* __restrict__ s_x_ptr,
    int row_start, int row_count, int cols,
    const float* __restrict__ bias)
{
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (r >= row_count) return;
    int gr = row_start + r;
    const int* w4 = reinterpret_cast<const int*>(q8 + (size_t)gr * cols);
    const int* x4 = reinterpret_cast<const int*>(x_u8);
    int n4 = cols >> 2;
    int acc = 0;
    for (int k = lane; k < n4; k += 32) {
        // __dp4a(a_signed, b_unsigned)? Careful: __dp4a(int, int, int) treats BOTH as signed int8!
        // Use exact unsigned*signed identity: x_u8 = (x_u8 - 128) + 128 -> x_s8 = x_u8 ^ 0x80808080!
        // Since x_s8 = x_u8 - 128 exactly in two's complement, sum(w * x_s8) = sum(w * x_u8) - 128*sum_q!
        // That directly cancels -128*sum_q with ZERO overflow AND exact bit parity!!
        int xs = (int)((unsigned int)x4[k] ^ 0x80808080u);
        acc = __dp4a(w4[k], xs, acc);
    }
    acc = warp_sum_i(acc);
    if (lane == 0) {
        float val = (float)acc * ((*s_x_ptr) * w_scale[gr]);
        if (bias) val += bias[gr];
        out[r] = val;
    }
}

// Fused 4-output Q8_0 MatVec (for u, j, q, gate OR q, k, v, gate in ONE launch!)
// Grid covers total_rows = r0 + r1 + r2 + r3.
__global__ void k_matvec4_q8_dp4a(
    float* __restrict__ o0, const int8_t* __restrict__ q0, const float* __restrict__ sc0, int r0,
    float* __restrict__ o1, const int8_t* __restrict__ q1, const float* __restrict__ sc1, int r1,
    float* __restrict__ o2, const int8_t* __restrict__ q2, const float* __restrict__ sc2, int r2,
    float* __restrict__ o3, const int8_t* __restrict__ q3, const float* __restrict__ sc3, int r3,
    const uint8_t* __restrict__ x_u8, const float* __restrict__ s_x_ptr, int cols)
{
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * (blockDim.x >> 5) + warp_id;

    float* out = nullptr;
    const int8_t* q8 = nullptr;
    const float* sc = nullptr;
    int r = idx;
    if (r < r0) { out = o0; q8 = q0; sc = sc0; }
    else if ((r -= r0) < r1) { out = o1; q8 = q1; sc = sc1; }
    else if ((r -= r1) < r2) { out = o2; q8 = q2; sc = sc2; }
    else if ((r -= r2) < r3) { out = o3; q8 = q3; sc = sc3; }
    else return;

    const int* w4 = reinterpret_cast<const int*>(q8 + (size_t)r * cols);
    const int* x4 = reinterpret_cast<const int*>(x_u8);
    int n4 = cols >> 2;
    int acc = 0;
    for (int k = lane; k < n4; k += 32) {
        int xs = (int)((unsigned int)x4[k] ^ 0x80808080u);
        acc = __dp4a(w4[k], xs, acc);
    }
    acc = warp_sum_i(acc);
    if (lane == 0) out[r] = (float)acc * ((*s_x_ptr) * sc[r]);
}

// WY Conv tap write + 4-group quantized conv + residual + smooth_unit_ball!
// Step A: write h into ring buffer and assemble 4 tap vectors [4 * d_model]
__global__ void k_wy_conv_prep(
    const float* __restrict__ h,
    float* __restrict__ conv_hist_b,
    int* __restrict__ conv_pos_b,
    float* __restrict__ tap4, // [4 * d_model]
    int d_model)
{
    int cur = *conv_pos_b;
    int t0 = (cur + 1) & 3, t1 = (cur + 2) & 3, t2 = (cur + 3) & 3, t3 = cur;
    int grp_ch = d_model >> 2;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        conv_hist_b[(size_t)cur * d_model + i] = h[i];
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < 4 * d_model; idx += blockDim.x) {
        int g = idx / d_model;
        int off = idx - g * d_model;
        int slot_k = off / grp_ch; // 0..3
        int ch = off - slot_k * grp_ch;
        int t = (slot_k == 0) ? t0 : ((slot_k == 1) ? t1 : ((slot_k == 2) ? t2 : t3));
        tap4[idx] = conv_hist_b[(size_t)t * d_model + g * grp_ch + ch];
    }
    __syncthreads();
    if (threadIdx.x == 0) *conv_pos_b = (cur + 1) & 3;
}

// Quantize 4 tap vectors simultaneously (4 blocks, 1 block per group g=0..3)
__global__ void k_quant_u8_batched4(const float* __restrict__ tap4, uint8_t* __restrict__ u8_4,
                                    float* __restrict__ sx_4, int d_model) {
    int g = blockIdx.x;
    const float* x = tap4 + (size_t)g * d_model;
    uint8_t* u8 = u8_4 + (size_t)g * d_model;
    __shared__ float smax[8];
    float lm = 0.0f;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) lm = fmaxf(lm, fabsf(x[i]));
    lm = warp_max(lm);
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = lm;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? smax[threadIdx.x] : 0.0f;
        v = warp_max(v);
        if (threadIdx.x == 0) { smax[0] = fmaxf(v, 1e-8f); sx_4[g] = smax[0] * (1.0f / 127.0f); }
    }
    __syncthreads();
    float inv = 127.0f / smax[0];
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        float q = rintf(x[i] * inv) + 128.0f;
        u8[i] = (uint8_t)fminf(255.0f, fmaxf(1.0f, q));
    }
}

// Grouped 4-tap conv matvec in ONE launch (grid covers all d_model rows!)
__global__ void k_wy_conv_matvec(
    float* __restrict__ conv_out,
    const int8_t* __restrict__ w_q8,
    const float* __restrict__ w_sc,
    const float* __restrict__ b_conv,
    const uint8_t* __restrict__ u8_4,
    const float* __restrict__ sx_4,
    int d_model)
{
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (r >= d_model) return;
    int grp_ch = d_model >> 2;
    int g = r / grp_ch;
    const int* w4 = reinterpret_cast<const int*>(w_q8 + (size_t)r * d_model);
    const int* x4 = reinterpret_cast<const int*>(u8_4 + (size_t)g * d_model);
    int n4 = d_model >> 2;
    int acc = 0;
    for (int k = lane; k < n4; k += 32) {
        acc = __dp4a(w4[k], (int)((unsigned int)x4[k] ^ 0x80808080u), acc);
    }
    acc = warp_sum_i(acc);
    if (lane == 0) conv_out[r] = (float)acc * (sx_4[g] * w_sc[r]) + b_conv[r];
}

// xc = smooth_unit_ball(h + conv_out) AND quantize xc -> u8 in ONE fused block!
__global__ void k_add_ball_quant(
    const float* __restrict__ h, const float* __restrict__ conv_out,
    float* __restrict__ xc, uint8_t* __restrict__ u8, float* __restrict__ sx_out, int n)
{
    __shared__ float ssum[8];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = h[i] + conv_out[i];
        xc[i] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) ssum[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? ssum[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) ssum[0] = rsqrtf(v + 1.0f);
    }
    __syncthreads();
    float inv_ball = ssum[0];
    float lm = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xc[i] * inv_ball;
        xc[i] = v;
        lm = fmaxf(lm, fabsf(v));
    }
    lm = warp_max(lm);
    if ((threadIdx.x & 31) == 0) ssum[threadIdx.x >> 5] = lm;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? ssum[threadIdx.x] : 0.0f;
        v = warp_max(v);
        if (threadIdx.x == 0) { ssum[0] = fmaxf(v, 1e-8f); *sx_out = ssum[0] * (1.0f / 127.0f); }
    }
    __syncthreads();
    float inv_q = 127.0f / ssum[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        u8[i] = (uint8_t)fminf(255.0f, fmaxf(1.0f, rintf(xc[i] * inv_q) + 128.0f));
    }
}

// Fused Householder-WY Glial state update! 1 block per head (blockDim.x = d_mem = 64!)
__global__ void k_wy_glial_heads(
    const float* __restrict__ xc,
    const float* __restrict__ w_b, const float* __restrict__ b_b, const float* __restrict__ g_h,
    float* __restrict__ u_all, float* __restrict__ j_all, float* __restrict__ q_all,
    float* __restrict__ A_layer, // [n_heads, d_mem, d_mem]
    float* __restrict__ r_all,
    int d_model, int d_mem)
{
    int hd = blockIdx.x;
    int tid = threadIdx.x; // 0..d_mem-1 (64 threads = 2 warps!)
    __shared__ float su[64], sj[64], sq[64], sbeta;
    __shared__ float tmp[4];

    // 1. Compute beta = sigmoid(dot(w_b[hd], xc) + b_b[hd])
    const float* wb_h = w_b + (size_t)hd * d_model;
    float bdot = 0.0f;
    for (int i = tid; i < d_model; i += blockDim.x) bdot += wb_h[i] * xc[i];
    bdot = warp_sum(bdot);
    if ((tid & 31) == 0) tmp[tid >> 5] = bdot;
    __syncthreads();
    if (tid == 0) sbeta = d_sigmoid(tmp[0] + tmp[1] + b_b[hd]);

    // 2. Load & normalize u, j (ball), q
    float u = u_all[hd * d_mem + tid];
    float j = j_all[hd * d_mem + tid];
    float q = q_all[hd * d_mem + tid];

    float u2 = warp_sum(u * u), j2 = warp_sum(j * j), q2 = warp_sum(q * q);
    if ((tid & 31) == 0) { tmp[tid >> 5] = u2; }
    __syncthreads();
    float u_inv = 1.0f / fmaxf(sqrtf(tmp[0] + tmp[1]), 1e-6f);
    if ((tid & 31) == 0) { tmp[tid >> 5] = j2; }
    __syncthreads();
    float j_inv = rsqrtf(tmp[0] + tmp[1] + 1.0f);
    if ((tid & 31) == 0) { tmp[tid >> 5] = q2; }
    __syncthreads();
    float q_inv = 1.0f / fmaxf(sqrtf(tmp[0] + tmp[1]), 1e-6f);

    su[tid] = u * u_inv;
    sj[tid] = j * j_inv;
    sq[tid] = q * q_inv;
    __syncthreads();

    // 3. Column `tid` of A: v_old[tid] = sum_r su[r] * A[r, tid]
    float* A = A_layer + (size_t)hd * d_mem * d_mem;
    float vold = 0.0f;
    for (int r = 0; r < d_mem; ++r) vold += su[r] * A[r * d_mem + tid];
    float gamma = g_h[hd];
    float delta_c = sbeta * (sj[tid] - gamma * vold);
    __syncthreads();

    // 4. Update A[r, tid] = gamma*A[r, tid] + su[r]*delta_c AND accumulate r_raw[tid] = sum_r sq[r]*A[r, tid]
    float rraw = 0.0f;
    for (int r = 0; r < d_mem; ++r) {
        float ac = gamma * A[r * d_mem + tid] + su[r] * delta_c;
        A[r * d_mem + tid] = ac;
        rraw += sq[r] * ac;
    }
    // 5. smooth_unit_ball(rraw)
    float r2 = warp_sum(rraw * rraw);
    if ((tid & 31) == 0) tmp[tid >> 5] = r2;
    __syncthreads();
    float r_inv = rsqrtf(tmp[0] + tmp[1] + 1.0f);
    r_all[hd * d_mem + tid] = rraw * r_inv;
}

// Residual gate + smooth_unit_ball for WY layer: h = ball(h + out_r * sigmoid(gate_raw))
__global__ void k_wy_res_ball(float* __restrict__ h, const float* __restrict__ out_r,
                              const float* __restrict__ gate_raw, int n) {
    __shared__ float ssum[8];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = h[i] + out_r[i] * d_sigmoid(gate_raw[i]);
        h[i] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) ssum[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? ssum[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) ssum[0] = rsqrtf(v + 1.0f);
    }
    __syncthreads();
    float inv = ssum[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[i] *= inv;
}

// Loxo-Rel Normalize Q, K (L2) and V (ball), rotate damped heads, store K/V in rolling cache
__global__ void k_loxo_norm_rot_store(
    float* __restrict__ q, float* __restrict__ k, float* __restrict__ v,
    float* __restrict__ K_base, float* __restrict__ V_base,
    const float* __restrict__ freqs, const int* __restrict__ d_seq_pos,
    int d_model, int n_heads, int d_h)
{
    __shared__ float sq[8], sk[8], sv[8];
    float q2 = 0, k2 = 0, v2 = 0;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        q2 += q[i] * q[i]; k2 += k[i] * k[i]; v2 += v[i] * v[i];
    }
    q2 = warp_sum(q2); k2 = warp_sum(k2); v2 = warp_sum(v2);
    if ((threadIdx.x & 31) == 0) { sq[threadIdx.x >> 5] = q2; sk[threadIdx.x >> 5] = k2; sv[threadIdx.x >> 5] = v2; }
    __syncthreads();
    if (threadIdx.x < 32) {
        float a = (threadIdx.x < (blockDim.x >> 5)) ? sq[threadIdx.x] : 0.0f;
        float b = (threadIdx.x < (blockDim.x >> 5)) ? sk[threadIdx.x] : 0.0f;
        float c = (threadIdx.x < (blockDim.x >> 5)) ? sv[threadIdx.x] : 0.0f;
        a = warp_sum(a); b = warp_sum(b); c = warp_sum(c);
        if (threadIdx.x == 0) {
            sq[0] = 1.0f / fmaxf(sqrtf(a), 1e-6f);
            sk[0] = 1.0f / fmaxf(sqrtf(b), 1e-6f);
            sv[0] = rsqrtf(c + 1.0f);
        }
    }
    __syncthreads();
    float iq = sq[0], ik = sk[0], iv = sv[0];
    int cur_pos = *d_seq_pos;
    int slot = cur_pos % MAX_LOXO_CTX;
    int half_h = n_heads >> 1;
    int half_dh = d_h >> 1;

    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        q[i] *= iq; k[i] *= ik;
        float vi = v[i] * iv;
        v[i] = vi;
        V_base[(size_t)slot * d_model + i] = vi;
    }
    __syncthreads();
    // Rotate pairs for damped heads (hd >= half_h)
    int n_pairs = (n_heads - half_h) * half_dh;
    for (int p = threadIdx.x; p < n_pairs; p += blockDim.x) {
        int hd = half_h + p / half_dh;
        int j = p % half_dh;
        float ang = (float)cur_pos * freqs[j];
        float cs = cosf(ang), sn = sinf(ang);
        int idx0 = hd * d_h + 2 * j;
        float q0 = q[idx0], q1 = q[idx0 + 1];
        q[idx0] = q0 * cs - q1 * sn; q[idx0 + 1] = q0 * sn + q1 * cs;
        float k0 = k[idx0], k1 = k[idx0 + 1];
        k[idx0] = k0 * cs - k1 * sn; k[idx0 + 1] = k0 * sn + k1 * cs;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        K_base[(size_t)slot * d_model + i] = k[i];
    }
}

// Loxo-Rel Attention across rolling KV cache: 1 block per head (blockDim.x = 128)
__global__ void k_loxo_attn(
    const float* __restrict__ h,
    const float* __restrict__ q_loxo,
    const float* __restrict__ K_base, const float* __restrict__ V_base,
    const float* __restrict__ wdec, const float* __restrict__ bdec,
    const float* __restrict__ eps_arr, const float* __restrict__ beta_arr,
    float* __restrict__ cum_decay_layer, // [n_heads, MAX_LOXO_CTX]
    float* __restrict__ attn_out,
    const int* __restrict__ d_seq_pos,
    int d_model, int n_heads, int d_h)
{
    int hd = blockIdx.x;
    int tid = threadIdx.x;
    int cur_pos = *d_seq_pos;
    int slot = cur_pos % MAX_LOXO_CTX;
    int valid_len = min(cur_pos + 1, MAX_LOXO_CTX);
    int start_t = cur_pos - valid_len + 1;
    int half_h = n_heads >> 1;

    __shared__ float smem_red[4];
    __shared__ float s_cur_c, s_max, s_inv_sum;
    __shared__ float s_scores[MAX_LOXO_CTX];
    __shared__ float s_q[128]; // d_h <= 128 (96 in CBV3)

    // 1. Decay update for head `hd`
    const float* wd_h = wdec + (size_t)hd * d_model;
    float ddot = 0.0f;
    for (int i = tid; i < d_model; i += blockDim.x) ddot += wd_h[i] * h[i];
    ddot = warp_sum(ddot);
    if ((tid & 31) == 0) smem_red[tid >> 5] = ddot;
    __syncthreads();
    float* cum_h = cum_decay_layer + (size_t)hd * MAX_LOXO_CTX;
    if (tid == 0) {
        float tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
        float kg = d_softplus(tot + bdec[hd]) * 0.05f;
        float sd = fminf(0.5f, eps_arr[hd] + kg);
        if (hd < half_h) sd *= 0.02f;
        float prev_c = (cur_pos == 0) ? 0.0f : cum_h[(cur_pos - 1) % MAX_LOXO_CTX];
        s_cur_c = prev_c + sd;
        cum_h[slot] = s_cur_c;
    }
    if (tid < d_h) s_q[tid] = q_loxo[hd * d_h + tid];
    __syncthreads();

    // 2. Score all valid_len keys
    float beta = beta_arr[hd];
    float cur_c = s_cur_c;
    float lmax = -1e30f;
    for (int k = tid; k < valid_len; k += blockDim.x) {
        int s_slot = (start_t + k) % MAX_LOXO_CTX;
        const float* ks = K_base + (size_t)s_slot * d_model + hd * d_h;
        float dot = 0.0f;
        for (int c = 0; c < d_h; ++c) dot += s_q[c] * ks[c];
        float sc = dot * beta - (cur_c - cum_h[s_slot]);
        s_scores[k] = sc;
        lmax = fmaxf(lmax, sc);
    }
    lmax = warp_max(lmax);
    if ((tid & 31) == 0) smem_red[tid >> 5] = lmax;
    __syncthreads();
    if (tid == 0) s_max = fmaxf(fmaxf(smem_red[0], smem_red[1]), fmaxf(smem_red[2], smem_red[3]));
    __syncthreads();

    float mx = s_max;
    float lsum = 0.0f;
    for (int k = tid; k < valid_len; k += blockDim.x) {
        float e = expf(s_scores[k] - mx);
        s_scores[k] = e;
        lsum += e;
    }
    lsum = warp_sum(lsum);
    if ((tid & 31) == 0) smem_red[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) s_inv_sum = 1.0f / fmaxf(smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3], 1e-12f);
    __syncthreads();

    // 3. Weighted sum over V (1 thread per output channel c < d_h!)
    float inv_s = s_inv_sum;
    if (tid < d_h) {
        float acc = 0.0f;
        for (int k = 0; k < valid_len; ++k) {
            float w = s_scores[k] * inv_s;
            if (w < 1e-7f) continue;
            int s_slot = (start_t + k) % MAX_LOXO_CTX;
            acc += w * V_base[(size_t)s_slot * d_model + hd * d_h + tid];
        }
        attn_out[hd * d_h + tid] = acc;
    }
}

// Loxo-Rel Möbius hypersphere residual update: h = mobius(l2(h), out_r * sigmoid(gate) * 3.0, 0.55)
__global__ void k_loxo_mobius_res(float* __restrict__ h, float* __restrict__ out_r,
                                  const float* __restrict__ gate_raw, int n) {
    __shared__ float s1[8], s2[8], s3[8];
    float h2 = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) h2 += h[i] * h[i];
    h2 = warp_sum(h2);
    if ((threadIdx.x & 31) == 0) s1[threadIdx.x >> 5] = h2;
    __syncthreads();
    if (threadIdx.x < 32) {
        float a = (threadIdx.x < (blockDim.x >> 5)) ? s1[threadIdx.x] : 0.0f;
        a = warp_sum(a);
        if (threadIdx.x == 0) s1[0] = 1.0f / fmaxf(sqrtf(a), 1e-6f);
    }
    __syncthreads();
    float ih = s1[0];

    float fn2 = 0.0f, qf = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float qi = h[i] * ih;
        float Fi = (out_r[i] * d_sigmoid(gate_raw[i])) * 3.0f;
        h[i] = qi;
        out_r[i] = Fi;
        fn2 += Fi * Fi;
        qf += qi * Fi;
    }
    fn2 = warp_sum(fn2); qf = warp_sum(qf);
    if ((threadIdx.x & 31) == 0) { s2[threadIdx.x >> 5] = fn2; s3[threadIdx.x >> 5] = qf; }
    __syncthreads();
    if (threadIdx.x < 32) {
        float a = (threadIdx.x < (blockDim.x >> 5)) ? s2[threadIdx.x] : 0.0f;
        float b = (threadIdx.x < (blockDim.x >> 5)) ? s3[threadIdx.x] : 0.0f;
        a = warp_sum(a); b = warp_sum(b);
        if (threadIdx.x == 0) {
            float dt = 0.55f;
            float k = dt / (1.0f + dt * dt * a);
            float an2 = k * k * a;
            float qa = k * b;
            float inv_den = 1.0f / fmaxf(1.0f + 2.0f * qa + an2, 1e-6f);
            s2[0] = (1.0f - an2) * inv_den;
            s3[0] = 2.0f * (1.0f + qa) * k * inv_den;
        }
    }
    __syncthreads();
    float cq = s2[0], cf = s3[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        h[i] = cq * h[i] + cf * out_r[i];
    }
}

// Fused Open-Top Zero-sqrt Conformal Spin*(D,1) Mobius Spinor Loop (1 block, 256 threads!)
// Runs ALL k_ticks inside shared memory + writes q_flat AND quantizes u8 in ONE launch!
__global__ void k_spinor_mobius_loop(
    const float* __restrict__ h,
    const float* __restrict__ J_sym,
    float* __restrict__ q_flat,
    uint8_t* __restrict__ act_u8,
    float* __restrict__ s_q_out,
    float* __restrict__ tension_out,
    int* __restrict__ d_seq_pos,
    int c_spin, int d_model, float alpha_val, float gamma_val, int k_ticks, int adaptive_k)
{
    __shared__ float px[256], py[256], pz[256];
    __shared__ float qx[256], qy[256], qz[256];
    __shared__ float nqx[256], nqy[256], nqz[256];
    __shared__ float sred[8];
    __shared__ int stop_flag;

    int tid = threadIdx.x;
    if (tid == 0) { *d_seq_pos = *d_seq_pos + 1; stop_flag = 0; }
    if (tid < c_spin) {
        float x0 = h[tid * 3 + 0], y0 = h[tid * 3 + 1], z0 = h[tid * 3 + 2];
        px[tid] = x0; py[tid] = y0; pz[tid] = z0;
        float tx = x0 + 0.02f, ty = y0 + 0.02f, tz = z0 + 0.02f;
        float inv = 1.0f / fmaxf(sqrtf(tx * tx + ty * ty + tz * tz), 1e-6f);
        qx[tid] = tx * inv; qy[tid] = ty * inv; qz[tid] = tz * inv;
    }
    __syncthreads();

    float dt_m = 0.45f * alpha_val;
    float om_m = -0.35f * gamma_val;

    for (int tick = 0; tick < k_ticks; ++tick) {
        if (stop_flag) break;
        float tens = 0.0f;
        if (tid < c_spin) {
            const float* jrow = J_sym + (size_t)tid * c_spin;
            float jx = 0.0f, jy = 0.0f, jz = 0.0f;
            for (int c = 0; c < c_spin; ++c) {
                float jc = jrow[c];
                jx += jc * qx[c]; jy += jc * qy[c]; jz += jc * qz[c];
            }
            float hx = 0.80f * px[tid] + jx;
            float hy = 0.80f * py[tid] + jy;
            float hz = 0.80f * pz[tid] + jz;
            float sx = qx[tid], sy = qy[tid], sz = qz[tid];

            float prx = sy * hz - sz * hy, pry = sz * hx - sx * hz, prz = sx * hy - sy * hx;
            float dot_qp = sx * prx + sy * pry + sz * prz;
            float vx = prx - dot_qp * sx, vy = pry - dot_qp * sy, vz = prz - dot_qp * sz;
            float vn2 = vx * vx + vy * vy + vz * vz;
            float uk = om_m / (1.0f + vn2);
            float ux = uk * vx, uy = uk * vy, uz = uk * vz;
            float r2 = ux * ux + uy * uy + uz * uz;
            float inv_r = 1.0f / (1.0f + r2);
            float mx = ((1.0f - r2) * sx + 2.0f * ux) * inv_r;
            float my = ((1.0f - r2) * sy + 2.0f * uy) * inv_r;
            float mz = ((1.0f - r2) * sz + 2.0f * uz) * inv_r;

            float fx = 2.5f * hx, fy = 2.5f * hy, fz = 2.5f * hz;
            float fn2 = fx * fx + fy * fy + fz * fz;
            float ak = dt_m / (1.0f + dt_m * dt_m * fn2);
            float ax = ak * fx, ay = ak * fy, az = ak * fz;
            float an2 = ax * ax + ay * ay + az * az;
            float ma = mx * ax + my * ay + mz * az;
            float inv_d = 1.0f / fmaxf(1.0f + 2.0f * ma + an2, 1e-6f);
            float nx = ((1.0f - an2) * mx + 2.0f * (1.0f + ma) * ax) * inv_d;
            float ny = ((1.0f - an2) * my + 2.0f * (1.0f + ma) * ay) * inv_d;
            float nz = ((1.0f - an2) * mz + 2.0f * (1.0f + ma) * az) * inv_d;
            nqx[tid] = nx; nqy[tid] = ny; nqz[tid] = nz;
            float dx = nx - sx, dy = ny - sy, dz = nz - sz;
            tens = dx * dx + dy * dy + dz * dz;
        }
        tens = warp_sum(tens);
        if ((tid & 31) == 0) sred[tid >> 5] = tens;
        __syncthreads();
        if (tid < c_spin) { qx[tid] = nqx[tid]; qy[tid] = nqy[tid]; qz[tid] = nqz[tid]; }
        if (tid < 32) {
            float v = (tid < (blockDim.x >> 5)) ? sred[tid] : 0.0f;
            v = warp_sum(v);
            if (tid == 0) {
                float t_norm = v / (float)d_model;
                *tension_out = t_norm;
                if (adaptive_k && tick >= 1 && t_norm < 0.0020f) stop_flag = 1;
            }
        }
        __syncthreads();
    }

    if (tid < c_spin) {
        q_flat[tid * 3 + 0] = qx[tid];
        q_flat[tid * 3 + 1] = qy[tid];
        q_flat[tid * 3 + 2] = qz[tid];
    }
    __syncthreads();

    // Fused quantize q_flat -> act_u8
    float lm = 0.0f;
    for (int i = tid; i < d_model; i += blockDim.x) lm = fmaxf(lm, fabsf(q_flat[i]));
    lm = warp_max(lm);
    if ((tid & 31) == 0) sred[tid >> 5] = lm;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? sred[tid] : 0.0f;
        v = warp_max(v);
        if (tid == 0) { sred[0] = fmaxf(v, 1e-8f); *s_q_out = sred[0] * (1.0f / 127.0f); }
    }
    __syncthreads();
    float inv_q = 127.0f / sred[0];
    for (int i = tid; i < d_model; i += blockDim.x) {
        act_u8[i] = (uint8_t)fminf(255.0f, fmaxf(1.0f, rintf(q_flat[i] * inv_q) + 128.0f));
    }
}

// Zero-sync GPU-side greedy argmax: writes next byte directly into d_byte_in & out_buf[step]!
__global__ void k_argmax256_store(const float* __restrict__ logits, int* __restrict__ d_byte_in,
                                  uint8_t* __restrict__ out_buf, int step) {
    __shared__ float sval[256];
    __shared__ int sidx[256];
    int tid = threadIdx.x;
    sval[tid] = logits[tid];
    sidx[tid] = tid;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sval[tid + s] > sval[tid]) {
            sval[tid] = sval[tid + s];
            sidx[tid] = sidx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        *d_byte_in = sidx[0];
        if (out_buf) out_buf[step] = (uint8_t)sidx[0];
    }
}

// =============================================================================
// Host Engine Wrapper with Native CUDA Graph Capture (0% PyTorch!)
// =============================================================================
struct CarbonBrainV3Cuda {
    FileHeaderV3 hdr{};
    int vocab = 256, c_spin = 0, d_model = 0, n_layers = 0, n_heads = 0, d_mem = 0, hd_mem = 0, d_head = 0;
    int n_wy = 0, n_loxo = 0;
    size_t file_bytes = 0;

    uint8_t* d_blob = nullptr;
    const float* d_emb = nullptr;
    const float* d_J_sym = nullptr;
    std::vector<DevLayer> layers;
    DevMat d_head_w;
    const float* d_head_b = nullptr;

    // Persistent GPU states
    float *d_conv_hist = nullptr, *d_A_state = nullptr;
    int *d_conv_pos = nullptr, *d_seq_pos = nullptr, *d_byte_in = nullptr;
    float *d_K_cache = nullptr, *d_V_cache = nullptr, *d_cum_decay = nullptr;

    // Reusable GPU scratch
    float *d_h = nullptr, *d_xc = nullptr, *d_tap4 = nullptr, *d_conv_out = nullptr;
    float *d_u = nullptr, *d_j = nullptr, *d_q = nullptr, *d_r = nullptr;
    float *d_out_r = nullptr, *d_gate = nullptr, *d_q_loxo = nullptr, *d_k_loxo = nullptr;
    float *d_v_loxo = nullptr, *d_attn_out = nullptr, *d_q_flat = nullptr, *d_logits = nullptr;
    float *d_sx = nullptr, *d_sx4 = nullptr, *d_tension = nullptr;
    uint8_t *d_u8 = nullptr, *d_u8_4 = nullptr;

    cudaStream_t stream = nullptr;
    cudaGraph_t graph_fixed = nullptr;
    cudaGraphExec_t exec_fixed = nullptr;
    cudaGraph_t graph_adapt = nullptr;
    cudaGraphExec_t exec_adapt = nullptr;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { std::fprintf(stderr, "Cannot open %s\n", path.c_str()); return false; }
        file_bytes = (size_t)f.tellg();
        f.seekg(0);
        std::vector<uint8_t> host_blob(file_bytes);
        if (!f.read((char*)host_blob.data(), file_bytes)) return false;

        std::memcpy(&hdr, host_blob.data(), sizeof(FileHeaderV3));
        if (hdr.magic != MAGIC_V3_Q8GM) { std::fprintf(stderr, "Bad CBV3 magic 0x%x\n", hdr.magic); return false; }

        vocab = hdr.vocab; c_spin = hdr.c_spin; d_model = hdr.d_model;
        n_layers = hdr.n_layers; n_heads = hdr.n_heads; d_mem = hdr.d_mem;
        hd_mem = n_heads * d_mem; d_head = d_model / n_heads;

        // Upload entire 13.20 MB .carbon binary in ONE single cudaMemcpy!
        CUDA_CHECK(cudaMalloc(&d_blob, file_bytes));
        CUDA_CHECK(cudaMemcpy(d_blob, host_blob.data(), file_bytes, cudaMemcpyHostToDevice));

        const uint8_t* base = d_blob;
        size_t off = sizeof(FileHeaderV3);
        auto align64 = [&]() { off = (off + 63u) & ~size_t(63u); };
        auto read_f32 = [&](size_t cnt) -> const float* {
            align64(); const float* p = reinterpret_cast<const float*>(base + off);
            off += cnt * sizeof(float); return p;
        };
        auto read_q8 = [&](int R, int C) -> DevMat {
            DevMat m; m.rows = R; m.cols = C;
            align64(); m.q8 = reinterpret_cast<const int8_t*>(base + off); off += (size_t)R * C;
            align64(); m.scale = reinterpret_cast<const float*>(base + off); off += (size_t)R * sizeof(float);
            align64(); m.sum_q = reinterpret_cast<const int32_t*>(base + off); off += (size_t)R * sizeof(int32_t);
            return m;
        };

        d_emb = read_f32((size_t)vocab * d_model);
        d_J_sym = read_f32((size_t)c_spin * c_spin);
        layers.resize(n_layers);
        n_wy = 0; n_loxo = 0;
        for (int i = 0; i < n_layers; ++i) {
            bool is_l = ((hdr.loxo_mask >> i) & 1u) != 0;
            layers[i].is_loxo = is_l;
            if (!is_l) {
                layers[i].wy_idx = n_wy++;
                layers[i].w_conv = read_q8(d_model, d_model);
                layers[i].b_conv = read_f32(d_model);
                layers[i].w_u    = read_q8(hd_mem, d_model);
                layers[i].w_j    = read_q8(hd_mem, d_model);
                layers[i].w_q    = read_q8(hd_mem, d_model);
                layers[i].w_b    = read_f32((size_t)n_heads * d_model);
                layers[i].b_b    = read_f32(n_heads);
                layers[i].g_h    = read_f32(n_heads);
                layers[i].w_out  = read_q8(d_model, hd_mem);
                layers[i].w_gate = read_q8(d_model, d_model);
            } else {
                layers[i].loxo_idx = n_loxo++;
                layers[i].l_wq    = read_q8(d_model, d_model);
                layers[i].l_wk    = read_q8(d_model, d_model);
                layers[i].l_wv    = read_q8(d_model, d_model);
                layers[i].l_wdec  = read_f32((size_t)n_heads * d_model);
                layers[i].l_bdec  = read_f32(n_heads);
                layers[i].l_eps   = read_f32(n_heads);
                layers[i].l_beta  = read_f32(n_heads);
                layers[i].l_freqs = read_f32(d_head / 2);
                layers[i].l_wout  = read_q8(d_model, d_model);
                layers[i].l_wgate = read_q8(d_model, d_model);
            }
        }
        d_head_w = read_q8(vocab, d_model);
        d_head_b = read_f32(vocab);

        // Allocate state & scratch on GPU
        CUDA_CHECK(cudaMalloc(&d_conv_hist, (size_t)n_wy * 4 * d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_A_state, (size_t)n_wy * n_heads * d_mem * d_mem * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv_pos, (size_t)n_wy * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_seq_pos, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_byte_in, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_K_cache, (size_t)n_loxo * MAX_LOXO_CTX * d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_V_cache, (size_t)n_loxo * MAX_LOXO_CTX * d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cum_decay, (size_t)n_loxo * n_heads * MAX_LOXO_CTX * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_h, d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xc, d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tap4, 4 * d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv_out, d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_u, hd_mem * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_j, hd_mem * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_q, hd_mem * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_r, hd_mem * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_r, d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gate, d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_q_loxo, d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_k_loxo, d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v_loxo, d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_attn_out, d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_q_flat, d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_logits, vocab * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sx, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sx4, 4 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tension, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_u8, std::max(d_model, hd_mem)));
        CUDA_CHECK(cudaMalloc(&d_u8_4, 4 * d_model));

        CUDA_CHECK(cudaStreamCreate(&stream));
        reset_state();
        capture_graphs();
        return true;
    }

    void enqueue_step(int k_ticks, int adaptive_k) {
        const int warps_per_blk = 4;
        const int blk_mv = warps_per_blk * 32;
        k_embed_byte<<<(d_model + 255) / 256, 256, 0, stream>>>(d_emb, d_h, d_byte_in, d_model);

        for (int li = 0; li < n_layers; ++li) {
            const DevLayer& L = layers[li];
            if (!L.is_loxo) {
                int b = L.wy_idx;
                k_wy_conv_prep<<<1, 256, 0, stream>>>(
                    d_h, d_conv_hist + (size_t)b * 4 * d_model, d_conv_pos + b, d_tap4, d_model);
                k_quant_u8_batched4<<<4, 256, 0, stream>>>(d_tap4, d_u8_4, d_sx4, d_model);
                k_wy_conv_matvec<<<(d_model + warps_per_blk - 1) / warps_per_blk, blk_mv, 0, stream>>>(
                    d_conv_out, L.w_conv.q8, L.w_conv.scale, L.b_conv, d_u8_4, d_sx4, d_model);
                k_add_ball_quant<<<1, 256, 0, stream>>>(d_h, d_conv_out, d_xc, d_u8, d_sx, d_model);

                int tot4 = hd_mem * 3 + d_model;
                k_matvec4_q8_dp4a<<<(tot4 + warps_per_blk - 1) / warps_per_blk, blk_mv, 0, stream>>>(
                    d_u, L.w_u.q8, L.w_u.scale, hd_mem,
                    d_j, L.w_j.q8, L.w_j.scale, hd_mem,
                    d_q, L.w_q.q8, L.w_q.scale, hd_mem,
                    d_gate, L.w_gate.q8, L.w_gate.scale, d_model,
                    d_u8, d_sx, d_model);

                k_wy_glial_heads<<<n_heads, d_mem, 0, stream>>>(
                    d_xc, L.w_b, L.b_b, L.g_h, d_u, d_j, d_q,
                    d_A_state + (size_t)b * n_heads * d_mem * d_mem, d_r, d_model, d_mem);

                k_quant_u8<<<1, 256, 0, stream>>>(d_r, d_u8, d_sx, hd_mem);
                k_matvec_q8_dp4a<<<(d_model + warps_per_blk - 1) / warps_per_blk, blk_mv, 0, stream>>>(
                    d_out_r, L.w_out.q8, L.w_out.scale, L.w_out.sum_q, d_u8, d_sx, 0, d_model, hd_mem, nullptr);
                k_wy_res_ball<<<1, 256, 0, stream>>>(d_h, d_out_r, d_gate, d_model);
            } else {
                k_quant_u8<<<1, 256, 0, stream>>>(d_h, d_u8, d_sx, d_model);
                int tot4 = d_model * 4;
                k_matvec4_q8_dp4a<<<(tot4 + warps_per_blk - 1) / warps_per_blk, blk_mv, 0, stream>>>(
                    d_q_loxo, L.l_wq.q8, L.l_wq.scale, d_model,
                    d_k_loxo, L.l_wk.q8, L.l_wk.scale, d_model,
                    d_v_loxo, L.l_wv.q8, L.l_wv.scale, d_model,
                    d_gate, L.l_wgate.q8, L.l_wgate.scale, d_model,
                    d_u8, d_sx, d_model);

                float* Kb = d_K_cache + (size_t)L.loxo_idx * MAX_LOXO_CTX * d_model;
                float* Vb = d_V_cache + (size_t)L.loxo_idx * MAX_LOXO_CTX * d_model;
                k_loxo_norm_rot_store<<<1, 256, 0, stream>>>(
                    d_q_loxo, d_k_loxo, d_v_loxo, Kb, Vb, L.l_freqs, d_seq_pos, d_model, n_heads, d_head);
                k_loxo_attn<<<n_heads, 128, 0, stream>>>(
                    d_h, d_q_loxo, Kb, Vb, L.l_wdec, L.l_bdec, L.l_eps, L.l_beta,
                    d_cum_decay + (size_t)L.loxo_idx * n_heads * MAX_LOXO_CTX,
                    d_attn_out, d_seq_pos, d_model, n_heads, d_head);
                k_quant_u8<<<1, 256, 0, stream>>>(d_attn_out, d_u8, d_sx, d_model);
                k_matvec_q8_dp4a<<<(d_model + warps_per_blk - 1) / warps_per_blk, blk_mv, 0, stream>>>(
                    d_out_r, L.l_wout.q8, L.l_wout.scale, L.l_wout.sum_q, d_u8, d_sx, 0, d_model, d_model, nullptr);
                k_loxo_mobius_res<<<1, 256, 0, stream>>>(d_h, d_out_r, d_gate, d_model);
            }
        }

        k_spinor_mobius_loop<<<1, 256, 0, stream>>>(
            d_h, d_J_sym, d_q_flat, d_u8, d_sx, d_tension, d_seq_pos,
            c_spin, d_model, hdr.alpha_val, hdr.gamma_val, k_ticks, adaptive_k);
        k_matvec_q8_dp4a<<<(vocab + warps_per_blk - 1) / warps_per_blk, blk_mv, 0, stream>>>(
            d_logits, d_head_w.q8, d_head_w.scale, d_head_w.sum_q, d_u8, d_sx, 0, vocab, d_model, d_head_b);
    }

    void capture_graphs() {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        enqueue_step(4, 0);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph_fixed));
        CUDA_CHECK(cudaGraphInstantiate(&exec_fixed, graph_fixed, nullptr, nullptr, 0));

        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        enqueue_step(4, 1);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph_adapt));
        CUDA_CHECK(cudaGraphInstantiate(&exec_adapt, graph_adapt, nullptr, nullptr, 0));
    }

    void reset_state() {
        CUDA_CHECK(cudaMemsetAsync(d_conv_hist, 0, (size_t)n_wy * 4 * d_model * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_A_state, 0, (size_t)n_wy * n_heads * d_mem * d_mem * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_conv_pos, 0, (size_t)n_wy * sizeof(int), stream));
        CUDA_CHECK(cudaMemsetAsync(d_seq_pos, 0, sizeof(int), stream));
        CUDA_CHECK(cudaMemsetAsync(d_cum_decay, 0, (size_t)n_loxo * n_heads * MAX_LOXO_CTX * sizeof(float), stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    float step_byte(uint8_t byte_in, float* logits_out, bool adaptive_k = false) {
        int b = (int)byte_in;
        CUDA_CHECK(cudaMemcpyAsync(d_byte_in, &b, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(adaptive_k ? exec_adapt : exec_fixed, stream));
        CUDA_CHECK(cudaMemcpyAsync(logits_out, d_logits, vocab * sizeof(float), cudaMemcpyDeviceToHost, stream));
        float tens = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&tens, d_tension, sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return tens;
    }

    // Zero-sync prompt prefill (only syncs at the final byte!)
    float prefill(const std::string& s, float* logits_out) {
        for (size_t i = 0; i < s.size(); ++i) {
            int b = (unsigned char)s[i];
            CUDA_CHECK(cudaMemcpyAsync(d_byte_in, &b, sizeof(int), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaGraphLaunch(exec_fixed, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(logits_out, d_logits, vocab * sizeof(float), cudaMemcpyDeviceToHost, stream));
        float tens = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&tens, d_tension, sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return tens;
    }

    // Zero-sync multi-byte GPU greedy decode (eliminates WSL2 WDDM per-byte PCIe sync!)
    std::string generate_greedy_zerosync(int n_bytes, bool adaptive_k = true) {
        uint8_t* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_out, n_bytes));
        for (int i = 0; i < n_bytes; ++i) {
            k_argmax256_store<<<1, 256, 0, stream>>>(d_logits, d_byte_in, d_out, i);
            CUDA_CHECK(cudaGraphLaunch(adaptive_k ? exec_adapt : exec_fixed, stream));
        }
        std::string res(n_bytes, '\0');
        CUDA_CHECK(cudaMemcpyAsync(&res[0], d_out, n_bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(d_out));
        return res;
    }
};

static int argmax256(const float* x) {
    int best = 0;
    for (int i = 1; i < 256; ++i) if (x[i] > x[best]) best = i;
    return best;
}

static int sample_top_p(const float* logits, float temp, float top_p, std::mt19937& rng) {
    if (temp <= 0.05f) return argmax256(logits);
    float m = logits[0];
    for (int i = 1; i < 256; ++i) if (logits[i] > m) m = logits[i];
    std::pair<float, int> arr[256];
    float sum = 0.0f;
    for (int i = 0; i < 256; ++i) { float p = std::exp((logits[i] - m) / temp); arr[i] = {p, i}; sum += p; }
    std::sort(arr, arr + 256, [](auto& a, auto& b) { return a.first > b.first; });
    float cum = 0.0f; int cut = 256;
    for (int i = 0; i < 256; ++i) { arr[i].first /= sum; cum += arr[i].first; if (cum >= top_p) { cut = i + 1; break; } }
    std::uniform_real_distribution<float> uni(0.0f, cum);
    float r = uni(rng), acc = 0.0f;
    for (int i = 0; i < cut; ++i) { acc += arr[i].first; if (acc >= r) return arr[i].second; }
    return arr[0].second;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("Usage: %s <model.carbon> [--bench | --parity | --chat [temp]]\n", argv[0]);
        return 1;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    auto t0 = std::chrono::steady_clock::now();
    CarbonBrainV3Cuda eng;
    if (!eng.load(argv[1])) return 1;
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::printf("==========================================================================\n");
    std::printf("Pure-CUDA CarbonBrain v3 | %s (sm_%d%d) | 0%% Python | 0%% PyTorch\n",
                prop.name, prop.major, prop.minor);
    std::printf("Loaded %.2f MB + CUDA Graph in %.2f ms | d=%d L=%d (%d WY + %d Loxo-Rel)\n",
                eng.file_bytes / (1024.0 * 1024.0), load_ms, eng.d_model, eng.n_layers, eng.n_wy, eng.n_loxo);
    std::printf("==========================================================================\n");

    std::string mode = argv[2];
    float logits[256];
    if (mode == "--bench") {
        std::string p = "User: What is 14 + 23?\nCarbon: ";
        eng.reset_state();
        eng.prefill(p, logits); // warmup
        eng.reset_state();
        auto p0 = std::chrono::steady_clock::now();
        eng.prefill(p, logits);
        double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();

        auto b0 = std::chrono::steady_clock::now();
        int cur = argmax256(logits);
        std::string sample;
        for (int i = 0; i < 250; ++i) {
            sample.push_back((char)cur);
            eng.step_byte((uint8_t)cur, logits, true);
            cur = argmax256(logits);
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - b0).count();

        // Also measure pure GPU zero-sync CUDA-Graph decode (no WSL2 per-byte host sync!)
        eng.reset_state();
        eng.prefill(p, logits);
        auto z0 = std::chrono::steady_clock::now();
        std::string zsample = eng.generate_greedy_zerosync(250, true);
        double zdt = std::chrono::duration<double>(std::chrono::steady_clock::now() - z0).count();

        std::printf("  Prefill (%zu B)             : %.2f ms -> %.0f B/s\n", p.size(), pre_ms, p.size() / (pre_ms / 1000.0));
        std::printf("  Interactive 250 B (1B sync): %.2f ms -> %.1f B/s (~%.0f words/sec)\n",
                    dt * 1000.0, 250.0 / dt, (250.0 / dt) / 5.0);
        std::printf("  Zero-Sync GPU 250 B (Graph): %.2f ms -> %.1f B/s (~%.0f words/sec on RTX 5050!)\n",
                    zdt * 1000.0, 250.0 / zdt, (250.0 / zdt) / 5.0);
        std::string first_line = zsample.substr(0, zsample.find('\n'));
        std::printf("  Greedy output preview      : %s\n", first_line.c_str());
    } else if (mode == "--parity") {
        std::string p = "User: What is 14 + 23?\nCarbon: ";
        eng.reset_state();
        float tens = eng.prefill(p, logits);
        int cur = argmax256(logits);
        std::string gen;
        for (int i = 0; i < 48; ++i) {
            gen.push_back((char)cur);
            eng.step_byte((uint8_t)cur, logits, false);
            cur = argmax256(logits);
        }
        std::printf("  Tension=%.6f | Greedy(48B)=", tens);
        for (unsigned char c : gen) {
            if (c >= 32 && c < 127) std::putchar(c);
            else std::printf("\\x%02x", c);
        }
        std::printf("\n");
    } else if (mode == "--chat") {
        float temp = (argc >= 4) ? std::stof(argv[3]) : 0.30f;
        std::mt19937 rng(42);
        std::string line;
        std::printf("Talk to Pure-CUDA CarbonBrain v3! (0%% Python | 0%% PyTorch | temp=%.2f)\n", temp);
        while (true) {
            std::printf("\nYou> "); std::fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (line == "/quit") break;
            if (line == "/reset") { eng.reset_state(); std::printf("[Memory cleared]\n"); continue; }
            if (line.empty()) continue;
            std::string turn = "User: " + line + "\nCarbon: ";
            auto g0 = std::chrono::steady_clock::now();
            float tens = eng.prefill(turn, logits);
            std::string reply;
            float mean_t = 0.0f; int n_gen = 0; bool stopped_eot = false;
            std::printf("Carbon> ");
            for (int i = 0; i < 360; ++i) {
                float adj[256]; std::memcpy(adj, logits, sizeof(adj));
                if (reply.size() >= 12) {
                    const char* tail = reply.data() + reply.size() - 4;
                    for (size_t pos = 0; pos < reply.size() - 5; ++pos)
                        if (std::memcmp(reply.data() + pos, tail, 4) == 0) adj[(uint8_t)reply[pos + 4]] -= 1.25f;
                }
                int nxt = sample_top_p(adj, temp, 0.90f, rng);
                if (nxt == 4) { eng.step_byte(4, logits, false); stopped_eot = true; break; }
                reply.push_back((char)nxt); n_gen++;
                if (reply.size() >= 6 && reply.compare(reply.size() - 6, 6, "\nUser:") == 0) { reply.resize(reply.size() - 6); break; }
                tens = eng.step_byte((uint8_t)nxt, logits, true);
                mean_t += tens;
            }
            eng.step_byte('\n', logits, false);
            if (!stopped_eot) eng.step_byte('\n', logits, false);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count();
            std::printf("%s\n  [%d B | %.1f ms | %.0f B/s | tension=%.4f | Pure CUDA]\n",
                        reply.c_str(), n_gen, dt * 1000.0, n_gen / std::max(dt, 1e-6), mean_t / std::max(1, n_gen));
        }
    }
    return 0;
}
