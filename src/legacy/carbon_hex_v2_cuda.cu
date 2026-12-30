// =============================================================================
// CarbonHex v2 — Standalone 100% Pure C++17 / CUDA Trainer, Self-Play RL & GTP Engine
// 0% Python | 0% PyTorch | 0% cuBLAS | 0% libtorch | <= 112 KiB QLoRA NF4!
//
// Modes:
//   --grad-check                  : Central finite-difference verification of ALL backward kernels
//   --train [--epochs 8]          : Pure-CUDA supervised training on hex11_master_train.bin
//                                   (488,402 leak-blocked plies) + live untouched S6DT evals
//   --selfplay-rl [--games 640]   : Pure-CUDA 32-game parallel GPU MCTS self-play (with exact
//                                   1-ply win + 2-bridge VC proofs & zero-leakage eval blocklist)
//                                   + 50/50 anchored soft-(pi, q, z) RL fine-tuning!
//   --eval-s6dt <path.s6dt>       : Direct zero-Python eval on v5_val / w3b_val / hex9_val
//   --bench <N>                   : Pure-CUDA raw boards/sec + live MCTS eval/s benchmark
//   (default)                     : GTP v2 Hex 11x11 engine for fair50_match.py!
//
// Compile (RTX 5050 / sm_89+ PTX forward-compatible):
//   nvcc -O3 -std=c++17 -arch=compute_89 -code=compute_89 -Xcompiler -Wall,-Wextra,-O3 carbon_product/hex_arena/carbon_hex_v2_cuda.cu -o carbon_product/hex_arena/carbon_hex_v2_cuda
// =============================================================================

#include "chex2_kernels.cuh"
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
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

static constexpr uint32_t CHEX2_MAGIC = 0x32584843u; // "CHX2"
static constexpr uint32_t HTRN_MAGIC  = 0x4E525448u; // "HTRN"
static constexpr uint32_t S6DT_MAGIC  = 0x54443653u; // "S6DT"

static constexpr int D_MOD   = 64;
static constexpr int D_WY    = 16;
static constexpr int SE_HID  = 32;
static constexpr int POL_HID = 24;
static constexpr int VAL_HID = 64;
static constexpr int N_BLK   = 4;

// =============================================================================
// 1. Flat Contiguous Parameter Buffer + Exact NF4 Packing Accounting
// =============================================================================
struct TensorSpan {
    std::string name;
    int offset;
    int size;
    bool decay;
    bool nf4;
};

struct BlockOffsets {
    int norm_g;
    int conv_w, conv_b;         // [D, 7*D], [D]
    int wy_in_w, wy_in_b;       // [2*D_WY+2, D], [2*D_WY+2]
    int wy_out_w, wy_out_b;     // [D, 3*D_WY], [D]
    int se1_w, se1_b;           // [SE_HID, 2*D], [SE_HID]
    int se2_w, se2_b;           // [D, SE_HID], [D]
    int logit_eta, huber_g, logit_dt; // [D], [D], [1]
};

struct ModelLayout {
    std::vector<TensorSpan> spans;
    int total_params = 0;

    int stem_w, stem_b, stem_ng;
    BlockOffsets blk[N_BLK];
    int out_ng;
    int pol1_w, pol1_b, pol2_w, pol2_b;
    int val1_w, val1_b, val2_w, val2_b;

    int add(const std::string& name, int sz, bool decay, bool nf4) {
        int off = total_params;
        spans.push_back({name, off, sz, decay, nf4});
        total_params += sz;
        return off;
    }

    void build() {
        spans.clear();
        total_params = 0;
        stem_w  = add("stem.w",  D_MOD * IN_CH * 7, true, true);
        stem_b  = add("stem.b",  D_MOD, false, false);
        stem_ng = add("stem.ng", D_MOD, false, false);

        for (int i = 0; i < N_BLK; ++i) {
            std::string p = "b" + std::to_string(i) + ".";
            BlockOffsets& b = blk[i];
            b.norm_g    = add(p + "ng",    D_MOD, false, false);
            b.conv_w    = add(p + "cw",    D_MOD * D_MOD * 7, true, true);
            b.conv_b    = add(p + "cb",    D_MOD, false, false);
            b.wy_in_w   = add(p + "wyiw",  (2 * D_WY + 2) * D_MOD, true, true);
            b.wy_in_b   = add(p + "wyib",  2 * D_WY + 2, false, false);
            b.wy_out_w  = add(p + "wyow",  D_MOD * (3 * D_WY), true, true);
            b.wy_out_b  = add(p + "wyob",  D_MOD, false, false);
            b.se1_w     = add(p + "se1w",  SE_HID * (2 * D_MOD), true, true);
            b.se1_b     = add(p + "se1b",  SE_HID, false, false);
            b.se2_w     = add(p + "se2w",  D_MOD * SE_HID, true, true);
            b.se2_b     = add(p + "se2b",  D_MOD, false, false);
            b.logit_eta = add(p + "eta",   D_MOD, false, false);
            b.huber_g   = add(p + "hub",   D_MOD, false, false);
            b.logit_dt  = add(p + "dt",    1, false, false);
        }

        out_ng = add("out.ng", D_MOD, false, false);
        pol1_w = add("pol1.w", POL_HID * D_MOD * 7, true, true);
        pol1_b = add("pol1.b", POL_HID, false, false);
        pol2_w = add("pol2.w", POL_HID, true, false);
        pol2_b = add("pol2.b", 1, false, false);

        val1_w = add("val1.w", VAL_HID * (2 * D_MOD + 4), true, true);
        val1_b = add("val1.b", VAL_HID, false, false);
        val2_w = add("val2.w", VAL_HID, true, false);
        val2_b = add("val2.b", 1, false, false);
    }

    size_t packed_nf4_bytes() const {
        size_t tot = 64; // header
        for (const auto& s : spans) {
            tot += 12; // per-tensor header
            if (s.nf4) {
                int ng = (s.size + 31) / 32;
                tot += (size_t)ng * 2 + (size_t)((s.size + 1) / 2);
            } else {
                tot += (size_t)s.size * 2; // FP16
            }
        }
        return tot;
    }
};

// Helper: concatenate [pool_2D (2*D), pot_glob (4)] -> [B, 2*D+4]
__global__ void k_concat_val_in(const float* __restrict__ pool, const float* __restrict__ pot,
                                float* __restrict__ out, int B, int P2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int W = P2 + 4;
    if (idx >= B * W) return;
    int b = idx / W, j = idx % W;
    out[idx] = (j < P2) ? pool[(size_t)b * P2 + j] : pot[b * 4 + (j - P2)];
}
__global__ void k_split_val_grad(const float* __restrict__ dvin, float* __restrict__ dpool,
                                 int B, int P2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * P2) return;
    int b = idx / P2, j = idx % P2;
    dpool[idx] = dvin[(size_t)b * (P2 + 4) + j];
}

// Copy/accumulate helper
__global__ void k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// =============================================================================
// 2. Full Pure-CUDA Forward + Exact Backward + Optimizer Engine
// =============================================================================
struct CarbonHexV2 {
    ModelLayout L;
    int max_B = 256;
    cudaStream_t stream = nullptr;

    // Flat GPU parameters, EMA shadow, QAT shadow, grads, AdamW moments, decay mask
    float *d_w = nullptr, *d_w_ema = nullptr, *d_w_qat = nullptr, *d_g = nullptr;
    float *d_m = nullptr, *d_v = nullptr;
    uint8_t* d_decay_mask = nullptr;
    int adam_step = 0;

    // Input & target GPU buffers
    uint8_t *d_ct = nullptr, *d_mv = nullptr, *d_flip = nullptr;
    float *d_soft_pi = nullptr, *d_vtgt = nullptr, *d_vw = nullptr;
    float *d_loss_pol = nullptr, *d_loss_val = nullptr, *d_gnorm = nullptr;

    // Forward activation tape (for exact backward!)
    float *d_feats = nullptr, *d_pot = nullptr, *d_col_in = nullptr;
    float *d_stem_pre = nullptr, *d_stem_rstd = nullptr;
    float *d_x[N_BLK + 1] = {}; // x[0] = stem_out, x[i+1] = blk[i] out
    struct BlkActs {
        float *h, *rstd;
        float *col, *loc;
        float *wy_proj, *wy_v, *wy_u, *wy_unorm, *wy_b, *wy_d, *wy_cat, *wy_out;
        float *pool, *se1_pre, *se1_act, *se_ctx;
        uint8_t *max_idx;
    } ba[N_BLK];

    float *d_z = nullptr, *d_out_rstd = nullptr;
    float *d_pol_col = nullptr, *d_pol1_pre = nullptr, *d_pol1_act = nullptr;
    float *d_pol_logits = nullptr, *d_probs = nullptr;
    float *d_vpool = nullptr, *d_vin = nullptr, *d_v1_pre = nullptr, *d_v1_act = nullptr;
    float *d_vraw = nullptr, *d_vals = nullptr;
    uint8_t *d_vmax_idx = nullptr;

    // Backward scratch buffers
    float *d_dx_cur = nullptr, *d_dx_prev = nullptr, *d_dh = nullptr, *d_dloc = nullptr, *d_dwy = nullptr;
    float *d_dcol = nullptr, *d_dcat = nullptr, *d_dv = nullptr, *d_du = nullptr, *d_dbeta = nullptr, *d_ddec = nullptr, *d_dproj = nullptr;
    float *d_dse_ctx = nullptr, *d_dse1 = nullptr, *d_dpool = nullptr;
    float *d_dlogits = nullptr, *d_dpol1 = nullptr, *d_dvraw = nullptr, *d_dv1 = nullptr, *d_dvin = nullptr;

    void init(int max_batch = 256, uint32_t seed = 42) {
        L.build();
        max_B = max_batch;
        CUDA_CHECK(cudaStreamCreate(&stream));

        size_t pbytes = (size_t)L.total_params * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_w, pbytes));
        CUDA_CHECK(cudaMalloc(&d_w_ema, pbytes));
        CUDA_CHECK(cudaMalloc(&d_w_qat, pbytes));
        CUDA_CHECK(cudaMalloc(&d_g, pbytes));
        CUDA_CHECK(cudaMalloc(&d_m, pbytes));
        CUDA_CHECK(cudaMalloc(&d_v, pbytes));
        CUDA_CHECK(cudaMalloc(&d_decay_mask, L.total_params));
        CUDA_CHECK(cudaMemset(d_m, 0, pbytes));
        CUDA_CHECK(cudaMemset(d_v, 0, pbytes));

        // Deterministic He/Xavier initialization on host
        std::vector<float> hw(L.total_params, 0.0f);
        std::vector<uint8_t> hdec(L.total_params, 0);
        std::mt19937 rng(seed);

        auto init_mat = [&](int off, int rows, int cols, float scale = 1.0f) {
            float stdv = scale * std::sqrt(2.0f / (float)cols);
            std::normal_distribution<float> nd(0.0f, stdv);
            for (int i = 0; i < rows * cols; ++i) hw[off + i] = nd(rng);
        };
        init_mat(L.stem_w, D_MOD, IN_CH * 7, 0.8f);
        for (int i = 0; i < D_MOD; ++i) hw[L.stem_ng + i] = 1.0f;

        for (int b = 0; b < N_BLK; ++b) {
            const auto& bo = L.blk[b];
            for (int i = 0; i < D_MOD; ++i) {
                hw[bo.norm_g + i] = 1.0f;
                hw[bo.logit_eta + i] = -0.3f;
                hw[bo.huber_g + i] = -2.0f;
            }
            hw[bo.logit_dt] = -0.2f;
            init_mat(bo.conv_w, D_MOD, D_MOD * 7, 0.55f);
            init_mat(bo.wy_in_w, 2 * D_WY + 2, D_MOD, 0.7f);
            init_mat(bo.wy_out_w, D_MOD, 3 * D_WY, 0.5f);
            init_mat(bo.se1_w, SE_HID, 2 * D_MOD, 0.8f);
            init_mat(bo.se2_w, D_MOD, SE_HID, 0.4f);
        }
        for (int i = 0; i < D_MOD; ++i) hw[L.out_ng + i] = 1.0f;
        init_mat(L.pol1_w, POL_HID, D_MOD * 7, 0.8f);
        init_mat(L.pol2_w, 1, POL_HID, 0.5f);
        init_mat(L.val1_w, VAL_HID, 2 * D_MOD + 4, 0.8f);
        init_mat(L.val2_w, 1, VAL_HID, 0.4f);

        for (const auto& s : L.spans) {
            for (int i = 0; i < s.size; ++i) hdec[s.offset + i] = s.decay ? 1 : 0;
        }
        CUDA_CHECK(cudaMemcpy(d_w, hw.data(), pbytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w_ema, hw.data(), pbytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_decay_mask, hdec.data(), L.total_params, cudaMemcpyHostToDevice));

        // Allocate activation & scratch buffers for max_B
        size_t BN = (size_t)max_B * MAX_N;
        auto alloc_f = [&](float*& p, size_t n) { CUDA_CHECK(cudaMalloc(&p, n * sizeof(float))); };
        CUDA_CHECK(cudaMalloc(&d_ct, BN));
        CUDA_CHECK(cudaMalloc(&d_mv, max_B));
        CUDA_CHECK(cudaMalloc(&d_flip, max_B));
        alloc_f(d_soft_pi, BN);
        alloc_f(d_vtgt, max_B);
        alloc_f(d_vw, max_B);
        alloc_f(d_loss_pol, 1);
        alloc_f(d_loss_val, 1);
        alloc_f(d_gnorm, 1);

        alloc_f(d_feats, BN * IN_CH);
        alloc_f(d_pot, (size_t)max_B * 4);
        alloc_f(d_col_in, BN * IN_CH * 7);
        alloc_f(d_stem_pre, BN * D_MOD);
        alloc_f(d_stem_rstd, BN);

        for (int i = 0; i <= N_BLK; ++i) alloc_f(d_x[i], BN * D_MOD);
        for (int i = 0; i < N_BLK; ++i) {
            auto& a = ba[i];
            alloc_f(a.h, BN * D_MOD);
            alloc_f(a.rstd, BN);
            alloc_f(a.col, BN * D_MOD * 7);
            alloc_f(a.loc, BN * D_MOD);
            alloc_f(a.wy_proj, BN * (2 * D_WY + 2));
            alloc_f(a.wy_v, BN * D_WY);
            alloc_f(a.wy_u, BN * D_WY);
            alloc_f(a.wy_unorm, BN);
            alloc_f(a.wy_b, BN);
            alloc_f(a.wy_d, BN);
            alloc_f(a.wy_cat, BN * (3 * D_WY));
            alloc_f(a.wy_out, BN * D_MOD);
            alloc_f(a.pool, (size_t)max_B * 2 * D_MOD);
            alloc_f(a.se1_pre, (size_t)max_B * SE_HID);
            alloc_f(a.se1_act, (size_t)max_B * SE_HID);
            alloc_f(a.se_ctx, (size_t)max_B * D_MOD);
            CUDA_CHECK(cudaMalloc(&a.max_idx, (size_t)max_B * D_MOD));
        }

        alloc_f(d_z, BN * D_MOD);
        alloc_f(d_out_rstd, BN);
        alloc_f(d_pol_col, BN * D_MOD * 7);
        alloc_f(d_pol1_pre, BN * POL_HID);
        alloc_f(d_pol1_act, BN * POL_HID);
        alloc_f(d_pol_logits, BN);
        alloc_f(d_probs, BN);
        alloc_f(d_vpool, (size_t)max_B * 2 * D_MOD);
        alloc_f(d_vin, (size_t)max_B * (2 * D_MOD + 4));
        alloc_f(d_v1_pre, (size_t)max_B * VAL_HID);
        alloc_f(d_v1_act, (size_t)max_B * VAL_HID);
        alloc_f(d_vraw, max_B);
        alloc_f(d_vals, max_B);
        CUDA_CHECK(cudaMalloc(&d_vmax_idx, (size_t)max_B * D_MOD));

        alloc_f(d_dx_cur, BN * D_MOD);
        alloc_f(d_dx_prev, BN * D_MOD);
        alloc_f(d_dh, BN * D_MOD);
        alloc_f(d_dloc, BN * D_MOD);
        alloc_f(d_dwy, BN * D_MOD);
        alloc_f(d_dcol, BN * D_MOD * 7);
        alloc_f(d_dcat, BN * (3 * D_WY));
        alloc_f(d_dv, BN * D_WY);
        alloc_f(d_du, BN * D_WY);
        alloc_f(d_dbeta, BN);
        alloc_f(d_ddec, BN);
        alloc_f(d_dproj, BN * (2 * D_WY + 2));
        alloc_f(d_dse_ctx, (size_t)max_B * D_MOD);
        alloc_f(d_dse1, (size_t)max_B * SE_HID);
        alloc_f(d_dpool, (size_t)max_B * 2 * D_MOD);
        alloc_f(d_dlogits, BN);
        alloc_f(d_dpol1, BN * POL_HID);
        alloc_f(d_dvraw, max_B);
        alloc_f(d_dv1, (size_t)max_B * VAL_HID);
        alloc_f(d_dvin, (size_t)max_B * (2 * D_MOD + 4));
    }

    // Build QAT quantized copy of `src_w` into `d_w_qat` (all nf4 spans quantized to NF4 g=32!)
    void prepare_qat_weights(const float* src_w) {
        CUDA_CHECK(cudaMemcpyAsync(d_w_qat, src_w, (size_t)L.total_params * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        for (const auto& s : L.spans) {
            if (s.nf4) {
                int ng = (s.size + 31) / 32;
                k_nf4_g32_quant_dequant<<<(ng + 255) / 256, 256, 0, stream>>>(src_w + s.offset, d_w_qat + s.offset, s.size);
            }
        }
    }

    // Full forward pass given `d_ct` [B, R*R] already on GPU!
    void forward(int B, int R, const float* W, bool use_qat = false) {
        if (use_qat) { prepare_qat_weights(W); W = d_w_qat; }
        int N = R * R, BN = B * N;

        // 1. 22-ch Hex Topological Features + 0-1 Shortest-Path Potential
        k_hex_features_22<<<B, 128, 0, stream>>>(d_ct, d_feats, d_pot, B, R);

        // 2. Stem HexConv7(22 -> 64) + RMSNorm + SiLU -> d_x[0]
        k_hex_im2col<<<(BN * 7 * IN_CH + 255) / 256, 256, 0, stream>>>(d_feats, d_col_in, B, IN_CH, R);
        gpu_linear_fwd(d_col_in, W + L.stem_w, W + L.stem_b, d_stem_pre, BN, D_MOD, IN_CH * 7, stream);
        k_rmsnorm_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(d_stem_pre, W + L.stem_ng, d_x[0], d_stem_rstd, BN, D_MOD, 1);

        // 3. 4 Untied Contractive Spinor-WY Blocks (HexConv7 + 3-Axis Householder-WY + Global SE + Huber ODE)
        for (int i = 0; i < N_BLK; ++i) {
            const auto& bo = L.blk[i];
            auto& a = ba[i];
            k_rmsnorm_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(d_x[i], W + bo.norm_g, a.h, a.rstd, BN, D_MOD, 0);

            // Local 7-tap HexConv
            k_hex_im2col<<<(BN * 7 * D_MOD + 255) / 256, 256, 0, stream>>>(a.h, a.col, B, D_MOD, R);
            gpu_linear_fwd(a.col, W + bo.conv_w, W + bo.conv_b, a.loc, BN, D_MOD, D_MOD * 7, stream);

            // Signature CarbonBrain 3-Axis Bidirectional Householder-WY Sweep
            gpu_linear_fwd(a.h, W + bo.wy_in_w, W + bo.wy_in_b, a.wy_proj, BN, 2 * D_WY + 2, D_MOD, stream);
            k_wy_prep_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(
                a.wy_proj, a.wy_v, a.wy_u, a.wy_unorm, a.wy_b, a.wy_d, BN, D_WY);
            k_wy_3axis_fwd<<<B, 64, 0, stream>>>(a.wy_v, a.wy_u, a.wy_b, a.wy_d, a.wy_cat, B, D_WY, R);
            gpu_linear_fwd(a.wy_cat, W + bo.wy_out_w, W + bo.wy_out_b, a.wy_out, BN, D_MOD, 3 * D_WY, stream);

            // Global Mean+Max Squeeze-Excite
            k_pool_mean_max_fwd<<<(B * D_MOD + 255) / 256, 256, 0, stream>>>(a.h, a.pool, a.max_idx, B, N, D_MOD);
            gpu_linear_fwd(a.pool, W + bo.se1_w, W + bo.se1_b, a.se1_pre, B, SE_HID, 2 * D_MOD, stream);
            k_silu_fwd<<<(B * SE_HID + 255) / 256, 256, 0, stream>>>(a.se1_pre, a.se1_act, B * SE_HID);
            gpu_linear_fwd(a.se1_act, W + bo.se2_w, W + bo.se2_b, a.se_ctx, B, D_MOD, SE_HID, stream);

            // Contractive Anchor (anchored to stem d_x[0]!) + Variational Pseudo-Huber Quartic Brake ODE
            k_contractive_ode_fwd<<<(BN * D_MOD + 255) / 256, 256, 0, stream>>>(
                d_x[i], d_x[0], a.loc, a.wy_out, a.se_ctx,
                W + bo.logit_eta, W + bo.huber_g, W + bo.logit_dt, d_x[i + 1], B, N, D_MOD);
        }

        // 4. Final RMSNorm + Policy & Value Heads
        k_rmsnorm_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(d_x[N_BLK], W + L.out_ng, d_z, d_out_rstd, BN, D_MOD, 0);

        k_hex_im2col<<<(BN * 7 * D_MOD + 255) / 256, 256, 0, stream>>>(d_z, d_pol_col, B, D_MOD, R);
        gpu_linear_fwd(d_pol_col, W + L.pol1_w, W + L.pol1_b, d_pol1_pre, BN, POL_HID, D_MOD * 7, stream);
        k_silu_fwd<<<(BN * POL_HID + 255) / 256, 256, 0, stream>>>(d_pol1_pre, d_pol1_act, BN * POL_HID);
        gpu_linear_fwd(d_pol1_act, W + L.pol2_w, W + L.pol2_b, d_pol_logits, BN, 1, POL_HID, stream);

        k_pool_mean_max_fwd<<<(B * D_MOD + 255) / 256, 256, 0, stream>>>(d_z, d_vpool, d_vmax_idx, B, N, D_MOD);
        k_concat_val_in<<<(B * (2 * D_MOD + 4) + 255) / 256, 256, 0, stream>>>(d_vpool, d_pot, d_vin, B, 2 * D_MOD);
        gpu_linear_fwd(d_vin, W + L.val1_w, W + L.val1_b, d_v1_pre, B, VAL_HID, 2 * D_MOD + 4, stream);
        k_silu_fwd<<<(B * VAL_HID + 255) / 256, 256, 0, stream>>>(d_v1_pre, d_v1_act, B * VAL_HID);
        gpu_linear_fwd(d_v1_act, W + L.val2_w, W + L.val2_b, d_vraw, B, 1, VAL_HID, stream);
    }

    // Exact analytical backward pass (uses `W_fwd` = QAT weights if use_qat else d_w; STE writes grads into d_g!)
    void backward(int B, int R, bool use_soft_pi, bool use_qat, float val_scale, float label_smooth,
                  float* out_pol_loss = nullptr, float* out_val_loss = nullptr) {
        const float* W = use_qat ? d_w_qat : d_w;
        int N = R * R, BN = B * N;
        float inv_B = 1.0f / (float)B;

        CUDA_CHECK(cudaMemsetAsync(d_g, 0, (size_t)L.total_params * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_loss_pol, 0, sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_loss_val, 0, sizeof(float), stream));

        // 1. Policy & Value Loss Gradients
        k_policy_loss_bwd<<<B, 128, 0, stream>>>(
            d_pol_logits, d_ct, use_soft_pi ? nullptr : d_mv, use_soft_pi ? d_soft_pi : nullptr,
            d_probs, d_dlogits, d_loss_pol, B, N, label_smooth, inv_B);
        k_value_loss_bwd<<<(B + 255) / 256, 256, 0, stream>>>(
            d_vraw, d_vtgt, d_vw, d_vals, d_dvraw, d_loss_val, B, val_scale, inv_B);

        // 2. Policy Head Backward -> d_dh (= dz)
        gpu_linear_bwd_dw(d_dlogits, d_pol1_act, d_g + L.pol2_w, BN, 1, POL_HID, stream);
        gpu_bias_grad(d_dlogits, d_g + L.pol2_b, BN, 1, stream);
        gpu_linear_bwd_dx(d_dlogits, W + L.pol2_w, d_dpol1, BN, 1, POL_HID, false, stream);
        k_silu_bwd<<<(BN * POL_HID + 255) / 256, 256, 0, stream>>>(d_pol1_pre, d_dpol1, d_dpol1, BN * POL_HID);
        gpu_linear_bwd_dw(d_dpol1, d_pol_col, d_g + L.pol1_w, BN, POL_HID, D_MOD * 7, stream);
        gpu_bias_grad(d_dpol1, d_g + L.pol1_b, BN, POL_HID, stream);
        gpu_linear_bwd_dx(d_dpol1, W + L.pol1_w, d_dcol, BN, POL_HID, D_MOD * 7, false, stream);
        k_hex_col2im<<<(BN * D_MOD + 255) / 256, 256, 0, stream>>>(d_dcol, d_dh, B, D_MOD, R, 0);

        // 3. Value Head Backward -> accumulate into d_dh (= dz)
        gpu_linear_bwd_dw(d_dvraw, d_v1_act, d_g + L.val2_w, B, 1, VAL_HID, stream);
        gpu_bias_grad(d_dvraw, d_g + L.val2_b, B, 1, stream);
        gpu_linear_bwd_dx(d_dvraw, W + L.val2_w, d_dv1, B, 1, VAL_HID, false, stream);
        k_silu_bwd<<<(B * VAL_HID + 255) / 256, 256, 0, stream>>>(d_v1_pre, d_dv1, d_dv1, B * VAL_HID);
        gpu_linear_bwd_dw(d_dv1, d_vin, d_g + L.val1_w, B, VAL_HID, 2 * D_MOD + 4, stream);
        gpu_bias_grad(d_dv1, d_g + L.val1_b, B, VAL_HID, stream);
        gpu_linear_bwd_dx(d_dv1, W + L.val1_w, d_dvin, B, VAL_HID, 2 * D_MOD + 4, false, stream);
        k_split_val_grad<<<(B * 2 * D_MOD + 255) / 256, 256, 0, stream>>>(d_dvin, d_dpool, B, 2 * D_MOD);
        k_pool_mean_max_bwd<<<(BN * D_MOD + 255) / 256, 256, 0, stream>>>(d_dpool, d_vmax_idx, d_dh, B, N, D_MOD);

        // 4. Out RMSNorm Backward -> d_dx_cur (= dL/dx[N_BLK])
        k_rmsnorm_bwd<<<(BN + 255) / 256, 256, 0, stream>>>(
            d_x[N_BLK], W + L.out_ng, d_out_rstd, d_dh, d_dx_cur, d_g + L.out_ng, BN, D_MOD, 0, 0);

        // Anchor gradient accumulator (d_z holds accumulated d_anchor for d_x[0])
        CUDA_CHECK(cudaMemsetAsync(d_z, 0, (size_t)BN * D_MOD * sizeof(float), stream));

        for (int i = N_BLK - 1; i >= 0; --i) {
            const auto& bo = L.blk[i];
            const auto& a = ba[i];

            CUDA_CHECK(cudaMemsetAsync(d_dx_prev, 0, (size_t)BN * D_MOD * sizeof(float), stream));

            // 5a. Block-Reduced Contractive ODE + Variational Huber Brake backward (B blocks, D_MOD threads!)
            k_contractive_ode_bwd<<<B, D_MOD, 0, stream>>>(
                d_x[i], d_x[0], a.loc, a.wy_out, a.se_ctx,
                W + bo.logit_eta, W + bo.huber_g, W + bo.logit_dt,
                d_dx_cur, d_dx_prev, d_z, d_dloc, d_dwy, d_dse_ctx,
                d_g + bo.logit_eta, d_g + bo.huber_g, d_g + bo.logit_dt, B, N, D_MOD);

            // 5b. Local HexConv7 backward -> d_dh
            gpu_linear_bwd_dw(d_dloc, a.col, d_g + bo.conv_w, BN, D_MOD, D_MOD * 7, stream);
            gpu_bias_grad(d_dloc, d_g + bo.conv_b, BN, D_MOD, stream);
            gpu_linear_bwd_dx(d_dloc, W + bo.conv_w, d_dcol, BN, D_MOD, D_MOD * 7, false, stream);
            k_hex_col2im<<<(BN * D_MOD + 255) / 256, 256, 0, stream>>>(d_dcol, d_dh, B, D_MOD, R, 0);

            // 5c. 3-Axis Bidirectional Householder-WY Exact Adjoint Backward -> accum into d_dh!
            gpu_linear_bwd_dw(d_dwy, a.wy_cat, d_g + bo.wy_out_w, BN, D_MOD, 3 * D_WY, stream);
            gpu_bias_grad(d_dwy, d_g + bo.wy_out_b, BN, D_MOD, stream);
            gpu_linear_bwd_dx(d_dwy, W + bo.wy_out_w, d_dcat, BN, D_MOD, 3 * D_WY, false, stream);

            CUDA_CHECK(cudaMemsetAsync(d_dv, 0, (size_t)BN * D_WY * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_du, 0, (size_t)BN * D_WY * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_dbeta, 0, (size_t)BN * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_ddec, 0, (size_t)BN * sizeof(float), stream));
            k_wy_3axis_bwd<<<B, 64, 0, stream>>>(
                a.wy_v, a.wy_u, a.wy_b, a.wy_d, d_dcat, d_dv, d_du, d_dbeta, d_ddec, B, D_WY, R);
            k_wy_prep_bwd<<<(BN + 255) / 256, 256, 0, stream>>>(
                a.wy_proj, a.wy_u, a.wy_unorm, d_dv, d_du, d_dbeta, d_ddec, d_dproj, BN, D_WY);
            gpu_linear_bwd_dw(d_dproj, a.h, d_g + bo.wy_in_w, BN, 2 * D_WY + 2, D_MOD, stream);
            gpu_bias_grad(d_dproj, d_g + bo.wy_in_b, BN, 2 * D_WY + 2, stream);
            gpu_linear_bwd_dx(d_dproj, W + bo.wy_in_w, d_dh, BN, 2 * D_WY + 2, D_MOD, true, stream);

            // 5d. Global SE Backward -> accum into d_dh!
            gpu_linear_bwd_dw(d_dse_ctx, a.se1_act, d_g + bo.se2_w, B, D_MOD, SE_HID, stream);
            gpu_bias_grad(d_dse_ctx, d_g + bo.se2_b, B, D_MOD, stream);
            gpu_linear_bwd_dx(d_dse_ctx, W + bo.se2_w, d_dse1, B, D_MOD, SE_HID, false, stream);
            k_silu_bwd<<<(B * SE_HID + 255) / 256, 256, 0, stream>>>(a.se1_pre, d_dse1, d_dse1, B * SE_HID);
            gpu_linear_bwd_dw(d_dse1, a.pool, d_g + bo.se1_w, B, SE_HID, 2 * D_MOD, stream);
            gpu_bias_grad(d_dse1, d_g + bo.se1_b, B, SE_HID, stream);
            gpu_linear_bwd_dx(d_dse1, W + bo.se1_w, d_dpool, B, SE_HID, 2 * D_MOD, false, stream);
            k_pool_mean_max_bwd<<<(BN * D_MOD + 255) / 256, 256, 0, stream>>>(d_dpool, a.max_idx, d_dh, B, N, D_MOD);

            // 5e. Block RMSNorm backward -> accum into d_dx_prev!
            k_rmsnorm_bwd<<<(BN + 255) / 256, 256, 0, stream>>>(
                d_x[i], W + bo.norm_g, a.rstd, d_dh, d_dx_prev, d_g + bo.norm_g, BN, D_MOD, 0, 1);

            std::swap(d_dx_cur, d_dx_prev);
        }

        // 6. Add accumulated anchor gradient (d_z) into d_dx_cur (= dL/dx[0]) + Stem Backward!
        k_add_inplace<<<(BN * D_MOD + 255) / 256, 256, 0, stream>>>(d_dx_cur, d_z, BN * D_MOD);
        k_rmsnorm_bwd<<<(BN + 255) / 256, 256, 0, stream>>>(
            d_stem_pre, W + L.stem_ng, d_stem_rstd, d_dx_cur, d_dh, d_g + L.stem_ng, BN, D_MOD, 1, 0);
        gpu_linear_bwd_dw(d_dh, d_col_in, d_g + L.stem_w, BN, D_MOD, IN_CH * 7, stream);
        gpu_bias_grad(d_dh, d_g + L.stem_b, BN, D_MOD, stream);

        if (out_pol_loss || out_val_loss) {
            float lp = 0.0f, lv = 0.0f;
            CUDA_CHECK(cudaMemcpyAsync(&lp, d_loss_pol, sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(&lv, d_loss_val, sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (out_pol_loss) *out_pol_loss = lp;
            if (out_val_loss) *out_val_loss = lv;
        }
    }

    void adamw_step(float lr, float wd = 1e-4f, float clip_norm = 1.5f, float ema_decay = 0.996f) {
        adam_step++;
        CUDA_CHECK(cudaMemsetAsync(d_gnorm, 0, sizeof(float), stream));
        k_grad_norm_sq<<<64, 256, 0, stream>>>(d_g, d_gnorm, L.total_params);
        float gsq = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&gsq, d_gnorm, sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float gn = std::sqrt(gsq);
        float g_scale = (gn > clip_norm && gn > 1e-9f) ? (clip_norm / gn) : 1.0f;
        float b1 = 0.9f, b2 = 0.999f;
        float bc1 = 1.0f - std::pow(b1, (float)adam_step);
        float bc2 = 1.0f - std::pow(b2, (float)adam_step);
        float ed = std::min(ema_decay, (1.0f + (float)adam_step) / (10.0f + (float)adam_step));
        k_adamw_ema_step<<<(L.total_params + 255) / 256, 256, 0, stream>>>(
            d_w, d_w_ema, d_m, d_v, d_g, d_decay_mask, lr, wd, b1, b2, bc1, bc2, g_scale, ed, L.total_params);
    }

    void eval_batch(int B, int R, const uint8_t* h_ct, float* h_probs, float* h_vals,
                    const float* W_use, bool use_qat = false) {
        int N = R * R;
        CUDA_CHECK(cudaMemcpyAsync(d_ct, h_ct, (size_t)B * N, cudaMemcpyHostToDevice, stream));
        forward(B, R, W_use, use_qat);
        k_policy_loss_bwd<<<B, 128, 0, stream>>>(
            d_pol_logits, d_ct, nullptr, nullptr, d_probs, nullptr, nullptr, B, N, 0.0f, 1.0f);
        k_value_loss_bwd<<<(B + 255) / 256, 256, 0, stream>>>(
            d_vraw, nullptr, nullptr, d_vals, nullptr, nullptr, B, 1.0f, 1.0f);
        CUDA_CHECK(cudaMemcpyAsync(h_probs, d_probs, (size_t)B * N * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_vals, d_vals, (size_t)B * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Save/Load compact QLoRA NF4 g=32 + FP16 `.chex2` binary (<= 112 KiB!)
    bool save_chex2(const std::string& path, const float* W_src) {
        std::vector<float> hw(L.total_params);
        CUDA_CHECK(cudaMemcpy(hw.data(), W_src, hw.size() * sizeof(float), cudaMemcpyDeviceToHost));
        static const float lut[16] = {
            -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
            -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
            0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
            0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
        };
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[16] = {CHEX2_MAGIC, 2, D_MOD, D_WY, N_BLK, IN_CH, (uint32_t)L.spans.size(), 32, (uint32_t)L.total_params};
        f.write((char*)hdr, 64);
        for (const auto& s : L.spans) {
            if (s.nf4) {
                int ng = (s.size + 31) / 32;
                int nb_nib = (s.size + 1) / 2;
                uint32_t th[3] = {2u, (uint32_t)s.size, (uint32_t)(ng * 2 + nb_nib)};
                f.write((char*)th, 12);
                std::vector<uint16_t> sc16(ng);
                std::vector<uint8_t> nibs(nb_nib, 0);
                for (int g = 0; g < ng; ++g) {
                    int a = g * 32, e = std::min(s.size, a + 32);
                    float am = 1e-8f;
                    for (int i = a; i < e; ++i) am = std::max(am, std::fabs(hw[s.offset + i]));
                    __half h = __float2half(am);
                    std::memcpy(&sc16[g], &h, 2);
                    float sc = __half2float(h);
                    float inv = 1.0f / std::max(sc, 1e-8f);
                    for (int i = a; i < e; ++i) {
                        float x = std::max(-1.0f, std::min(1.0f, hw[s.offset + i] * inv));
                        int best = 0; float bd = std::fabs(x - lut[0]);
                        for (int k = 1; k < 16; ++k) { float d = std::fabs(x - lut[k]); if (d < bd) { bd = d; best = k; } }
                        if (i & 1) nibs[i >> 1] |= (uint8_t)(best << 4);
                        else       nibs[i >> 1] |= (uint8_t)best;
                    }
                }
                f.write((char*)sc16.data(), ng * 2);
                f.write((char*)nibs.data(), nb_nib);
            } else {
                uint32_t th[3] = {1u, (uint32_t)s.size, (uint32_t)(s.size * 2)};
                f.write((char*)th, 12);
                std::vector<uint16_t> p16(s.size);
                for (int i = 0; i < s.size; ++i) {
                    __half h = __float2half(hw[s.offset + i]);
                    std::memcpy(&p16[i], &h, 2);
                }
                f.write((char*)p16.data(), s.size * 2);
            }
        }
        return true;
    }

    bool load_chex2(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[16]; f.read((char*)hdr, 64);
        if (hdr[0] != CHEX2_MAGIC) return false;
        static const float lut[16] = {
            -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
            -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
            0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
            0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
        };
        std::vector<float> hw(L.total_params, 0.0f);
        for (const auto& s : L.spans) {
            uint32_t th[3]; f.read((char*)th, 12);
            std::vector<uint8_t> raw(th[2]); f.read((char*)raw.data(), th[2]);
            if (th[0] == 1) {
                const uint16_t* p16 = reinterpret_cast<const uint16_t*>(raw.data());
                for (int i = 0; i < s.size; ++i) hw[s.offset + i] = __half2float(*reinterpret_cast<const __half*>(&p16[i]));
            } else {
                int ng = (s.size + 31) / 32;
                const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(raw.data());
                const uint8_t* nibs = raw.data() + ng * 2;
                for (int i = 0; i < s.size; ++i) {
                    float sc = __half2float(*reinterpret_cast<const __half*>(&sc16[i / 32]));
                    uint8_t b = nibs[i >> 1];
                    uint8_t q = (i & 1) ? (b >> 4) : (b & 0x0F);
                    hw[s.offset + i] = lut[q] * sc;
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w_ema, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }
};

// =============================================================================
// 3. Zero-Python S6DT Official Evaluator & Flat Binary Master Loader
// =============================================================================
struct S6EvalSet {
    uint32_t R = 0, N = 0, ns = 0;
    std::vector<uint8_t> ct, best_mask;
    std::vector<float> v_raw;
    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[16]; f.read((char*)hdr, 64);
        if (hdr[0] != S6DT_MAGIC) return false;
        R = hdr[2]; N = hdr[4]; ns = hdr[5];
        ct.resize((size_t)ns * N);
        v_raw.resize(ns);
        best_mask.resize((size_t)ns * N);
        f.read((char*)ct.data(), ct.size());
        f.seekg((size_t)ns * N * 2 + (size_t)ns * 4, std::ios::cur);
        f.read((char*)v_raw.data(), ns * 4);
        f.seekg((size_t)ns * 8 + ns, std::ios::cur); // mar_norm, sw, best_idx
        f.read((char*)best_mask.data(), best_mask.size());
        return true;
    }
};

struct EvalMetrics { double t1, t3, vs, mae, ill, bps; };
static EvalMetrics run_s6dt_eval(CarbonHexV2& net, const S6EvalSet& ds, const float* W, bool use_qat) {
    int bs = std::min(128, net.max_B);
    std::vector<float> gp(bs * ds.N), gv(bs);
    int t1 = 0, t3 = 0, vs_ok = 0, vs_n = 0;
    double mae = 0.0, ill = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t s = 0; s < ds.ns; s += bs) {
        int cur = (int)std::min((uint32_t)bs, ds.ns - s);
        net.eval_batch(cur, ds.R, ds.ct.data() + (size_t)s * ds.N, gp.data(), gv.data(), W, use_qat);
        for (int i = 0; i < cur; ++i) {
            const float* pr = gp.data() + i * ds.N;
            int b1 = 0, b2 = 0, b3 = 0;
            float p1 = -1, p2 = -1, p3 = -1;
            for (uint32_t k = 0; k < ds.N; ++k) {
                if (ds.ct[(size_t)(s + i) * ds.N + k] != 2) ill += pr[k];
                float pk = pr[k];
                if (pk > p1) { p3 = p2; b3 = b2; p2 = p1; b2 = b1; p1 = pk; b1 = k; }
                else if (pk > p2) { p3 = p2; b3 = b2; p2 = pk; b2 = k; }
                else if (pk > p3) { p3 = pk; b3 = k; }
            }
            const uint8_t* bm = ds.best_mask.data() + (size_t)(s + i) * ds.N;
            if (bm[b1]) t1++;
            if (bm[b1] || bm[b2] || bm[b3]) t3++;
            float vr = ds.v_raw[s + i];
            mae += std::fabs(gv[i] - vr);
            if (std::fabs(vr) > 1e-4f) { vs_n++; if ((gv[i] >= 0) == (vr >= 0)) vs_ok++; }
        }
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return {100.0 * t1 / ds.ns, 100.0 * t3 / ds.ns, 100.0 * vs_ok / std::max(1, vs_n),
            mae / ds.ns, 100.0 * ill / ds.ns, ds.ns / sec};
}

// =============================================================================
// 4. Exact Central Finite-Difference Gradient Audit (--grad-check)
// =============================================================================
static int run_grad_check() {
    std::printf("==========================================================================\n");
    std::printf("Agent-4 Pure-CUDA Exact Gradient Audit (Central Finite Difference)\n");
    std::printf("==========================================================================\n");
    CarbonHexV2 net;
    net.init(4, 123);
    int B = 4, R = 11, N = 121;
    std::mt19937 rng(777);
    std::vector<uint8_t> h_ct(B * N), h_mv(B);
    std::vector<float> h_vt(B), h_vw(B, 1.0f);
    for (int b = 0; b < B; ++b) {
        std::vector<int> emp;
        for (int i = 0; i < N; ++i) {
            int v = rng() % 3; h_ct[b * N + i] = (uint8_t)v;
            if (v == 2) emp.push_back(i);
        }
        h_mv[b] = (uint8_t)emp[rng() % emp.size()];
        h_vt[b] = (b % 2 == 0) ? 0.7f : -0.6f;
    }
    CUDA_CHECK(cudaMemcpy(net.d_ct, h_ct.data(), B * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(net.d_mv, h_mv.data(), B, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(net.d_vtgt, h_vt.data(), B * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(net.d_vw, h_vw.data(), B * 4, cudaMemcpyHostToDevice));

    float lp = 0, lv = 0;
    net.forward(B, R, net.d_w, false);
    net.backward(B, R, false, false, 1.25f, 0.03f, &lp, &lv);

    std::vector<float> hw(net.L.total_params), hg(net.L.total_params);
    CUDA_CHECK(cudaMemcpy(hw.data(), net.d_w, hw.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hg.data(), net.d_g, hg.size() * 4, cudaMemcpyDeviceToHost));

    // Check 1 representative weight in EVERY key layer class! (Use b1.eta/b1.dt since b0 has x[0]==anchor!)
    std::vector<std::string> targets = {
        "stem.w", "stem.ng", "b0.ng", "b0.cw", "b0.wyiw", "b0.wyow",
        "b0.se1w", "b0.se2w", "b1.eta", "b0.hub", "b2.dt",
        "b3.wyiw", "b3.cw", "out.ng", "pol1.w", "pol2.w", "val1.w", "val2.w"
    };
    float eps = 3e-3f;
    double max_rel = 0.0;
    int pass = 0, tot = 0;
    for (const auto& tname : targets) {
        for (const auto& s : net.L.spans) {
            if (s.name != tname) continue;
            // Pick element with largest analytical grad magnitude in span for sharp test!
            int best_i = s.offset;
            for (int k = 0; k < std::min(s.size, 512); ++k) {
                if (std::fabs(hg[s.offset + k]) > std::fabs(hg[best_i])) best_i = s.offset + k;
            }
            float orig = hw[best_i];
            float p_val = orig + eps, m_val = orig - eps;
            CUDA_CHECK(cudaMemcpy(net.d_w + best_i, &p_val, 4, cudaMemcpyHostToDevice));
            net.forward(B, R, net.d_w, false);
            float lp1, lv1; net.backward(B, R, false, false, 1.25f, 0.03f, &lp1, &lv1);
            float L1 = lp1 + lv1;

            CUDA_CHECK(cudaMemcpy(net.d_w + best_i, &m_val, 4, cudaMemcpyHostToDevice));
            net.forward(B, R, net.d_w, false);
            float lp2, lv2; net.backward(B, R, false, false, 1.25f, 0.03f, &lp2, &lv2);
            float L2 = lp2 + lv2;

            CUDA_CHECK(cudaMemcpy(net.d_w + best_i, &orig, 4, cudaMemcpyHostToDevice));
            double num = (double)(L1 - L2) / (2.0 * eps);
            double ana = (double)hg[best_i];
            double rel = std::fabs(num - ana) / std::max(1e-4, std::fabs(num) + std::fabs(ana));
            max_rel = std::max(max_rel, rel);
            bool ok = (rel < 0.015);
            if (ok) pass++;
            tot++;
            std::printf("  %-8s idx=%-6d | ana=%+.6f num=%+.6f | rel=%.5f [%s]\n",
                        tname.c_str(), best_i, ana, num, rel, ok ? "PASS" : "FAIL");
        }
    }
    std::printf("Gradient Audit: %d/%d PASS (max_rel=%.5f)\n", pass, tot, max_rel);
    return (pass == tot) ? 0 : 1;
}

// =============================================================================
// 5. Embedded Hex 11x11 Board, Exact 2-Bridge VC Proof, & Parallel GPU MCTS
// =============================================================================
namespace hex_sp {
constexpr int R = 11, N = 121;
constexpr int DR[6] = {-1, 1, 0, 0, -1, 1}, DC[6] = {0, 0, -1, 1, 1, -1};
constexpr int CYC_DR[6] = {-1, -1, 0, 1, 1, 0}, CYC_DC[6] = {0, 1, 1, 0, -1, -1};
constexpr int BR_DR[6]  = {-2, -1, 1, 2, 1, -1}, BR_DC[6] = {1, 2, 1, -1, -2, -1};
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
    bool has_vc_win(uint8_t who) const {
        uint8_t tb[N], buf[N];
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < R; ++c) {
                uint8_t v = (who == 1) ? cell[r * R + c] : cell[c * R + r];
                tb[r * R + c] = (v == who) ? 1 : (v != 0 ? 2 : 0);
            }
        int budget = 5000;
        auto dfs = [&](auto&& self, int r, int c) -> bool {
            if (--budget <= 0) return false;
            if (r == R - 1) return true;
            buf[r * R + c] = 3;
            if (r == R - 2) {
                if (buf[(R - 1) * R + c] == 1) return true;
                if (c > 0 && buf[(R - 1) * R + c - 1] == 1) return true;
                if (c > 0 && buf[(R - 1) * R + c] == 0 && buf[(R - 1) * R + c - 1] == 0) return true;
            }
            for (int d = 0; d < 6; ++d) {
                int nr = r + CYC_DR[d], nc = c + CYC_DC[d];
                if (nr >= 0 && nr < R && nc >= 0 && nc < R && buf[nr * R + nc] == 1 && self(self, nr, nc)) return true;
            }
            for (int d = 0; d < 6; ++d) {
                int br = r + BR_DR[d], bc = c + BR_DC[d];
                if (br >= 0 && br < R && bc >= 0 && bc < R && buf[br * R + bc] == 1) {
                    int d1 = (d + 1) % 6;
                    int e1 = (r + CYC_DR[d]) * R + (c + CYC_DC[d]);
                    int e2 = (r + CYC_DR[d1]) * R + (c + CYC_DC[d1]);
                    if (buf[e1] == 0 && buf[e2] == 0) {
                        buf[e1] = buf[e2] = 2;
                        if (self(self, br, bc)) return true;
                        buf[e1] = buf[e2] = 0;
                    }
                }
            }
            return false;
        };
        for (int c = 0; c < R; ++c) if (tb[c] == 1) { std::memcpy(buf, tb, N); if (dfs(dfs, 0, c)) return true; }
        for (int c = 0; c < R - 1; ++c)
            if (tb[R + c] == 1 && tb[c] == 0 && tb[c + 1] == 0) {
                std::memcpy(buf, tb, N); buf[c] = buf[c + 1] = 2;
                if (dfs(dfs, 1, c)) return true;
            }
        return false;
    }
    void canon(uint8_t* ct) const {
        if (to_move == 1) {
            for (int sq = 0; sq < N; ++sq) ct[sq] = cell[sq] == 0 ? 2 : (cell[sq] == 1 ? 0 : 1);
        } else {
            for (int sq = 0; sq < N; ++sq) { uint8_t v = cell[sq]; ct[tr_sq(sq)] = v == 0 ? 2 : (v == 2 ? 0 : 1); }
        }
    }
    int canon_to_raw(int csq) const { return to_move == 1 ? csq : tr_sq(csq); }
    int raw_to_canon(int sq) const  { return to_move == 1 ? sq  : tr_sq(sq); }
};

struct Edge { int32_t child; uint8_t move; float prior; int32_t visits, vloss; double vsum; };
struct Node { Board board; bool expanded = false; int32_t visits = 0, vloss = 0, first_edge = 0; int16_t num_edges = 0; int8_t term = 0; double vsum = 0; };
struct Pending { int32_t nidx; std::vector<std::pair<int32_t, int32_t>> path; };

struct MctsTree {
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    int32_t root = 0;
    float cpuct = 1.05f, fpu_red = 0.20f;
    int64_t evals = 0;
    MctsTree() { nodes.reserve(16384); edges.reserve(16384 * 32); reset(); }
    void reset() { nodes.clear(); edges.clear(); Node r; r.board.reset(); nodes.push_back(r); root = 0; evals = 0; }
    bool play_root(int sq) {
        Board nb = nodes[root].board;
        if (!nb.play(sq)) return false;
        if (nodes[root].expanded && nodes.size() < 120000) {
            int fe = nodes[root].first_edge, ne = nodes[root].num_edges;
            for (int i = 0; i < ne; ++i)
                if (edges[fe + i].move == sq && edges[fe + i].child >= 0) { root = edges[fe + i].child; return true; }
        }
        nodes.clear(); edges.clear();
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
    void backup(const std::vector<std::pair<int32_t, int32_t>>& path, int32_t leaf, float v, bool dec_vl) {
        if (dec_vl) nodes[leaf].vloss -= 1;
        nodes[leaf].visits += 1; nodes[leaf].vsum += v;
        for (int i = (int)path.size() - 1; i >= 0; --i) {
            v = -v;
            int32_t p = path[i].first, e = path[i].second;
            edges[e].vloss -= 1; nodes[p].vloss -= 1;
            edges[e].visits += 1; edges[e].vsum += v;
            nodes[p].visits += 1; nodes[p].vsum += v;
        }
    }
    // Collect up to `req` pending leaves into `pend_out` and canonical boards into `ct_out`
    int collect(int req, std::vector<Pending>& pend_out, uint8_t* ct_out) {
        int nc = 0, att = req * 3;
        while (nc < req && att-- > 0) {
            int32_t cur = root; std::vector<std::pair<int32_t, int32_t>> path; path.reserve(48);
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
                    for (auto& pp : pend_out) if (pp.nidx == cur) { dup = true; break; }
                    if (dup) {
                        for (auto& pe : path) { nodes[pe.first].vloss -= 1; edges[pe.second].vloss -= 1; }
                        if (cur == root) return nc;
                        break;
                    }
                    nd.vloss += 1; nd.board.canon(ct_out + nc * N);
                    pend_out.push_back({cur, std::move(path)}); nc++; break;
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
        return nc;
    }
    void apply_one(const Pending& p, const float* pp, float val, bool root_noise, std::mt19937* rng) {
        int32_t nidx = p.nidx; Node& nd = nodes[nidx];
        evals++;
        if (!nd.expanded && nd.term == 0) {
            nd.first_edge = (int32_t)edges.size();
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
            if (root_noise && nidx == root && rng && cnt > 1) {
                std::gamma_distribution<float> gd(0.30f, 1.0f);
                std::vector<float> ns(cnt); float s = 0.0f;
                for (int i = 0; i < cnt; ++i) { ns[i] = gd(*rng); s += ns[i]; }
                for (int i = 0; i < cnt; ++i)
                    edges[nd.first_edge + i].prior = 0.78f * edges[nd.first_edge + i].prior + 0.22f * (ns[i] / std::max(s, 1e-9f));
            }
            nd.num_edges = (int16_t)cnt; nd.expanded = true;
        }
        backup(p.path, nidx, val, true);
    }
    int best_move_gtp() const {
        const Node& nd = nodes[root];
        int w = nd.board.find_win(nd.board.to_move);
        if (w >= 0) return w;
        int fe = nd.first_edge, ne = nd.num_edges;
        if (ne <= 0) return -1;
        // Collect top-12 visited moves for 2-bridge VC instant win check!
        std::vector<int> ord(ne);
        for (int i = 0; i < ne; ++i) ord[i] = fe + i;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            return (edges[a].visits != edges[b].visits) ? (edges[a].visits > edges[b].visits) : (edges[a].prior > edges[b].prior);
        });
        if (nd.board.n_stones >= 10) {
            for (int i = 0; i < std::min(ne, 10); ++i) {
                Board b2 = nd.board; b2.play(edges[ord[i]].move);
                if (b2.winner == nd.board.to_move || b2.has_vc_win(nd.board.to_move)) return edges[ord[i]].move;
            }
        }
        return edges[ord[0]].move;
    }
    int search_move_gtp(CarbonHexV2& net, const float* W, double ms_budget, int sims_limit, int batch_sz) {
        std::vector<uint8_t> h_ct(batch_sz * N);
        std::vector<float> h_p(batch_sz * N), h_v(batch_sz);
        std::vector<Pending> pend;
        auto t0 = std::chrono::steady_clock::now();
        int sv = nodes[root].visits;
        if (nodes[root].visits == 0) {
            pend.clear();
            int nc = collect(1, pend, h_ct.data());
            if (nc > 0) {
                net.eval_batch(nc, 11, h_ct.data(), h_p.data(), h_v.data(), W, false);
                apply_one(pend[0], h_p.data(), h_v[0], false, nullptr);
            }
        }
        while (true) {
            if (sims_limit > 0) { if (nodes[root].visits - sv >= sims_limit) break; }
            else {
                double el = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (el >= ms_budget - 3.0) break;
            }
            pend.clear();
            int nc = collect(batch_sz, pend, h_ct.data());
            if (nc == 0) break;
            net.eval_batch(nc, 11, h_ct.data(), h_p.data(), h_v.data(), W, false);
            for (int b = 0; b < nc; ++b) apply_one(pend[b], h_p.data() + b * N, h_v[b], false, nullptr);
        }
        int mv = best_move_gtp();
        if (mv >= 0) play_root(mv);
        return mv;
    }
};
} // namespace hex_sp

// =============================================================================
// 6. Master Dataset Loader + Supervised Pure-CUDA Trainer + Pure-CUDA Self-Play RL!
// =============================================================================
struct MasterDataset {
    uint32_t ns = 0;
    std::vector<uint8_t> ct, mv;
    std::vector<float> val, weight;
    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[4]; f.read((char*)hdr, 16);
        if (hdr[0] != HTRN_MAGIC) return false;
        ns = hdr[3];
        ct.resize((size_t)ns * 121); mv.resize(ns); val.resize(ns); weight.resize(ns);
        f.read((char*)ct.data(), ct.size());
        f.read((char*)mv.data(), mv.size());
        f.read((char*)val.data(), ns * 4);
        f.read((char*)weight.data(), ns * 4);
        return true;
    }
};

struct SelfPlayRow {
    uint8_t ct[121];
    float pi[121];
    float q_target;
};

static double wsd_lr(int step, int total, double lr_max, double lr_min, double warm = 0.05, double qstart = 0.65) {
    double p = std::max(0.0, std::min(1.0, (double)step / std::max(1, total)));
    if (p < warm) return lr_max * (p / warm);
    if (p < qstart) return lr_max;
    double q = std::max(0.0, std::min(1.0, (p - qstart) / std::max(1e-6, 1.0 - qstart)));
    return lr_min + (lr_max - lr_min) * (1.0 - std::sqrt(q));
}

static std::unordered_set<std::string> build_eval_blocklist(const S6EvalSet& v5, const S6EvalSet& w3) {
    std::unordered_set<std::string> blk;
    auto add_set = [&](const S6EvalSet& ds) {
        for (uint32_t i = 0; i < ds.ns; ++i) {
            std::string s((const char*)&ds.ct[(size_t)i * 121], 121);
            blk.insert(s);
            std::reverse(s.begin(), s.end());
            blk.insert(s);
        }
    };
    add_set(v5); add_set(w3);
    return blk;
}

// 32-Game Parallel Pure-CUDA GPU MCTS Self-Play Generator (Zero PyTorch!)
static std::vector<SelfPlayRow> generate_selfplay_gpu(
    CarbonHexV2& net, const float* W, int target_games, int sims_per_move,
    const std::unordered_set<std::string>& blocklist, uint32_t seed)
{
    constexpr int G = 32, N = 121;
    std::mt19937 rng(seed);
    std::vector<hex_sp::MctsTree> trees(G);
    struct GameRec { std::vector<SelfPlayRow> plies; std::vector<uint8_t> sides; };
    std::vector<GameRec> recs(G);

    auto init_game = [&](int g) {
        trees[g].reset();
        recs[g].plies.clear();
        recs[g].sides.clear();
        // Random balanced 2-ply opening to maximize board diversity (zero fair50 overfit!)
        int m1 = rng() % N;
        trees[g].play_root(m1);
        int m2 = rng() % N;
        while (m2 == m1) m2 = rng() % N;
        trees[g].play_root(m2);
    };
    for (int g = 0; g < G; ++g) init_game(g);

    std::vector<SelfPlayRow> dataset;
    dataset.reserve((size_t)target_games * 42);
    int done_games = 0, vc_proofs = 0, blocked_cnt = 0;
    int64_t total_evals = 0;
    auto t0 = std::chrono::steady_clock::now();

    std::vector<uint8_t> batch_ct(G * 4 * N);
    std::vector<float> batch_p(G * 4 * N), batch_v(G * 4);
    std::vector<std::pair<int, hex_sp::Pending>> batch_meta;

    while (done_games < target_games) {
        // Run `sims_per_move` across all G active games in lockstep GPU batches!
        // First expand any unexpanded roots
        batch_meta.clear();
        int nb = 0;
        for (int g = 0; g < G; ++g) {
            if (trees[g].nodes[trees[g].root].visits == 0) {
                std::vector<hex_sp::Pending> tmp;
                int c = trees[g].collect(1, tmp, batch_ct.data() + nb * N);
                if (c > 0) { batch_meta.push_back({g, std::move(tmp[0])}); nb++; }
            }
        }
        if (nb > 0) {
            net.eval_batch(nb, 11, batch_ct.data(), batch_p.data(), batch_v.data(), W, false);
            total_evals += nb;
            for (int k = 0; k < nb; ++k)
                trees[batch_meta[k].first].apply_one(batch_meta[k].second, batch_p.data() + k * N, batch_v[k], true, &rng);
        }

        // Batched parallel MCTS rounds (4 leaves/game x 32 games = 128 boards per GPU call!)
        int rounds = std::max(1, sims_per_move / 4);
        for (int rd = 0; rd < rounds; ++rd) {
            batch_meta.clear(); nb = 0;
            for (int g = 0; g < G; ++g) {
                std::vector<hex_sp::Pending> tmp;
                int c = trees[g].collect(4, tmp, batch_ct.data() + nb * N);
                for (int j = 0; j < c; ++j) { batch_meta.push_back({g, std::move(tmp[j])}); nb++; }
            }
            if (nb == 0) break;
            net.eval_batch(nb, 11, batch_ct.data(), batch_p.data(), batch_v.data(), W, false);
            total_evals += nb;
            for (int k = 0; k < nb; ++k)
                trees[batch_meta[k].first].apply_one(batch_meta[k].second, batch_p.data() + k * N, batch_v[k], false, nullptr);
        }

        // Record (ct, pi_mcts, q_mcts) and step every game!
        for (int g = 0; g < G; ++g) {
            auto& tr = trees[g];
            const auto& nd = tr.nodes[tr.root];
            SelfPlayRow row{};
            nd.board.canon(row.ct);
            float q_root = (nd.visits > 0) ? (float)(nd.vsum / nd.visits) : 0.0f;
            row.q_target = q_root; // will blend with exact game outcome z at game end!

            // Build soft canonical MCTS visit policy pi
            int fe = nd.first_edge, ne = nd.num_edges;
            int tot_v = 0;
            for (int i = 0; i < ne; ++i) tot_v += tr.edges[fe + i].visits;
            int chosen = -1;
            if (tot_v > 0) {
                float inv = 1.0f / (float)tot_v;
                for (int i = 0; i < ne; ++i) {
                    int csq = nd.board.raw_to_canon(tr.edges[fe + i].move);
                    row.pi[csq] = (float)tr.edges[fe + i].visits * inv;
                }
                // Temperature=1.0 on early moves (stones < 14), greedy thereafter
                if (nd.board.n_stones < 14) {
                    std::uniform_real_distribution<float> ud(0.0f, (float)tot_v);
                    float r = ud(rng), acc = 0.0f;
                    for (int i = 0; i < ne; ++i) {
                        acc += (float)tr.edges[fe + i].visits;
                        if (acc >= r) { chosen = tr.edges[fe + i].move; break; }
                    }
                }
                if (chosen < 0) chosen = tr.best_move_gtp();
            } else {
                chosen = nd.board.find_win(nd.board.to_move);
                if (chosen < 0) {
                    for (int sq = 0; sq < N; ++sq) if (nd.board.cell[sq] == 0) { chosen = sq; break; }
                }
                row.pi[nd.board.raw_to_canon(chosen)] = 1.0f;
            }

            recs[g].plies.push_back(row);
            recs[g].sides.push_back(nd.board.to_move);
            uint8_t mover = nd.board.to_move;
            tr.play_root(chosen);

            // Check exact connection win OR exact 2-bridge VC proof termination!
            uint8_t win = tr.nodes[tr.root].board.winner;
            if (win == 0 && tr.nodes[tr.root].board.n_stones >= 16 && tr.nodes[tr.root].board.has_vc_win(mover)) {
                win = mover;
                vc_proofs++;
            }
            if (win != 0 || tr.nodes[tr.root].board.n_stones >= N) {
                if (win != 0) {
                    for (size_t k = 0; k < recs[g].plies.size(); ++k) {
                        std::string key((const char*)recs[g].plies[k].ct, N);
                        if (blocklist.count(key)) { blocked_cnt++; continue; }
                        float z = (recs[g].sides[k] == win) ? 1.0f : -1.0f;
                        // Calibrated RL value target: 50% MCTS root Q + 50% exact outcome z!
                        recs[g].plies[k].q_target = 0.50f * recs[g].plies[k].q_target + 0.50f * z;
                        dataset.push_back(recs[g].plies[k]);
                    }
                    done_games++;
                }
                init_game(g);
            }
        }
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  Self-Play Done: %d games in %.1fs (%.1f games/s | %.0f eval/s | %d exact VC proofs | %zu clean rows | %d eval-blocked)\n",
                done_games, sec, done_games / sec, total_evals / sec, vc_proofs, dataset.size(), blocked_cnt);
    return dataset;
}

static int parse_sq(const std::string& t) { return (std::stoi(t.substr(1)) - 1) * 11 + (std::tolower(t[0]) - 'a'); }
static std::string fmt_sq(int sq) { return std::string(1, char('a' + (sq % 11))) + std::to_string(sq / 11 + 1); }

int main(int argc, char** argv) {
    bool do_grad = false, do_train = false, do_rl = false;
    int epochs = 8, batch_sz = 256, rl_games = 640, rl_sims = 64, rl_epochs = 4, bench_n = 0, sims_limit = 0;
    double lr_max = 2.5e-3, rl_lr = 4.5e-4, ms_budget = 200.0;
    std::string train_bin = "/tmp/carbon_hex_data/hex11_master_train.bin";
    std::string hexode_data = "data";
    std::string ckpt_path = "weights/carbon_hex_v2_109kb_rl2.chex2";
    std::string eval_s6dt;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--grad-check") do_grad = true;
        else if (a == "--train") do_train = true;
        else if (a == "--selfplay-rl") do_rl = true;
        else if (a == "--epochs" && i + 1 < argc) epochs = std::stoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch_sz = std::stoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr_max = std::stod(argv[++i]);
        else if (a == "--rl-games" && i + 1 < argc) rl_games = std::stoi(argv[++i]);
        else if (a == "--rl-sims" && i + 1 < argc) rl_sims = std::stoi(argv[++i]);
        else if (a == "--rl-epochs" && i + 1 < argc) rl_epochs = std::stoi(argv[++i]);
        else if (a == "--rl-lr" && i + 1 < argc) rl_lr = std::stod(argv[++i]);
        else if (a == "--weights" && i + 1 < argc) ckpt_path = argv[++i];
        else if (a == "--eval-s6dt" && i + 1 < argc) eval_s6dt = argv[++i];
        else if (a == "--bench" && i + 1 < argc) bench_n = std::stoi(argv[++i]);
        else if (a == "--ms" && i + 1 < argc) ms_budget = std::stod(argv[++i]);
        else if (a == "--sims" && i + 1 < argc) sims_limit = std::stoi(argv[++i]);
    }

    if (do_grad) return run_grad_check();

    CarbonHexV2 net;
    net.init(std::max(batch_sz, 128), 42);

    if (do_train || do_rl) {
        S6EvalSet v5, w3, h9;
        v5.load(hexode_data + "/v5_val.s6dt");
        w3.load(hexode_data + "/w3b_val.s6dt");
        h9.load(hexode_data + "/hex9_val.s6dt");
        MasterDataset mds;
        if (!mds.load(train_bin)) { std::fprintf(stderr, "Failed loading %s\n", train_bin.c_str()); return 1; }

        std::printf("==========================================================================\n");
        std::printf("CarbonHex v2 PURE-CUDA Trainer & Self-Play RL (0%% Python | 0%% PyTorch!)\n");
        std::printf("  Params: %d -> Packed NF4+FP16 Size: %.2f KiB (<= 128 KiB cap!)\n",
                    net.L.total_params, net.L.packed_nf4_bytes() / 1024.0);
        std::printf("  Master Train: %u plies | Untouched Eval: v5=%u, w3b=%u, hex9=%u\n",
                    mds.ns, v5.ns, w3.ns, h9.ns);
        std::printf("==========================================================================\n");

        std::mt19937 rng(42);
        std::vector<uint8_t> b_ct(batch_sz * 121), b_mv(batch_sz), b_flip(batch_sz);
        std::vector<float> b_vt(batch_sz), b_vw(batch_sz);

        if (do_train) {
            std::vector<uint32_t> idx(mds.ns);
            for (uint32_t i = 0; i < mds.ns; ++i) idx[i] = i;
            int steps_ep = mds.ns / batch_sz;
            int total_steps = epochs * steps_ep;
            int gstep = 0;

            for (int ep = 1; ep <= epochs; ++ep) {
                std::shuffle(idx.begin(), idx.end(), rng);
                bool use_qat = (ep >= epochs); // Final epoch QLoRA NF4 g=32 STE QAT!
                double lp_sum = 0, lv_sum = 0;
                auto e0 = std::chrono::steady_clock::now();

                for (int st = 0; st < steps_ep; ++st) {
                    for (int b = 0; b < batch_sz; ++b) {
                        uint32_t ii = idx[st * batch_sz + b];
                        std::memcpy(&b_ct[b * 121], &mds.ct[(size_t)ii * 121], 121);
                        b_mv[b] = mds.mv[ii];
                        b_vt[b] = mds.val[ii];
                        // Fullness value weighting + Elo suite weight!
                        int nst = 0;
                        for (int k = 0; k < 121; ++k) if (b_ct[b * 121 + k] != 2) nst++;
                        float fw = 0.35f + 0.90f * std::min(1.0f, std::max(0.0f, (float)(nst - 4) / 36.0f));
                        b_vw[b] = fw * std::min(2.0f, mds.weight[ii]);
                        b_flip[b] = (uint8_t)(rng() & 1);
                    }
                    CUDA_CHECK(cudaMemcpyAsync(net.d_ct, b_ct.data(), batch_sz * 121, cudaMemcpyHostToDevice, net.stream));
                    CUDA_CHECK(cudaMemcpyAsync(net.d_mv, b_mv.data(), batch_sz, cudaMemcpyHostToDevice, net.stream));
                    CUDA_CHECK(cudaMemcpyAsync(net.d_vtgt, b_vt.data(), batch_sz * 4, cudaMemcpyHostToDevice, net.stream));
                    CUDA_CHECK(cudaMemcpyAsync(net.d_vw, b_vw.data(), batch_sz * 4, cudaMemcpyHostToDevice, net.stream));
                    CUDA_CHECK(cudaMemcpyAsync(net.d_flip, b_flip.data(), batch_sz, cudaMemcpyHostToDevice, net.stream));
                    k_c2_flip_batch<<<batch_sz, 64, 0, net.stream>>>(net.d_ct, net.d_mv, nullptr, net.d_flip, batch_sz, 121);

                    net.forward(batch_sz, 11, net.d_w, use_qat);
                    float lp = 0, lv = 0;
                    bool read_l = (st % 100 == 0);
                    net.backward(batch_sz, 11, false, use_qat, 1.30f, 0.025f, read_l ? &lp : nullptr, read_l ? &lv : nullptr);
                    if (read_l) { lp_sum += lp; lv_sum += lv; }
                    float cur_lr = (float)wsd_lr(gstep++, total_steps, lr_max, 8e-5);
                    net.adamw_step(cur_lr, 1e-4f, 1.5f, 0.996f);
                }
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - e0).count();
                const float* We = (ep >= 2) ? net.d_w_ema : net.d_w;
                auto m5 = run_s6dt_eval(net, v5, We, use_qat);
                auto m3 = run_s6dt_eval(net, w3, We, use_qat);
                auto m9 = run_s6dt_eval(net, h9, We, use_qat);
                std::printf("Ep %02d/%02d (%5.1fs | qat=%d) | v5 T1=%5.2f%% T3=%5.2f%% VS=%5.2f%% MAE=%.3f | w3b T1=%5.2f%% VS=%5.2f%% | hex9 T1=%5.2f%% VS=%5.2f%%\n",
                            ep, epochs, sec, (int)use_qat, m5.t1, m5.t3, m5.vs, m5.mae, m3.t1, m3.vs, m9.t1, m9.vs);
                std::fflush(stdout);
            }
            net.save_chex2(ckpt_path, net.d_w_ema);
            std::printf("Saved Supervised Pure-CUDA NF4 Checkpoint -> %s (%.2f KiB)\n",
                        ckpt_path.c_str(), net.L.packed_nf4_bytes() / 1024.0);
        } else {
            if (!net.load_chex2(ckpt_path)) { std::fprintf(stderr, "Cannot load %s\n", ckpt_path.c_str()); return 1; }
        }

        if (do_rl) {
            std::printf("\n--- Pure-CUDA Anchored Self-Play RL (32 Parallel Games + Exact 2-Bridge VC Proofs) ---\n");
            auto blk = build_eval_blocklist(v5, w3);
            auto sp_rows = generate_selfplay_gpu(net, net.d_w_ema, rl_games, rl_sims, blk, 2026);
            if (!sp_rows.empty()) {
                // Reset AdamW moments cleanly for low-LR anchored RL quench
                CUDA_CHECK(cudaMemcpy(net.d_w, net.d_w_ema, (size_t)net.L.total_params * 4, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemset(net.d_m, 0, (size_t)net.L.total_params * 4));
                CUDA_CHECK(cudaMemset(net.d_v, 0, (size_t)net.L.total_params * 4));
                net.adam_step = 0;

                std::vector<float> b_pi(batch_sz * 121);
                int steps_ep = std::max(80, (int)(sp_rows.size() * 2) / batch_sz);
                int tot_steps = rl_epochs * steps_ep;
                int gstep = 0;

                for (int ep = 1; ep <= rl_epochs; ++ep) {
                    bool use_qat = (ep == rl_epochs);
                    auto e0 = std::chrono::steady_clock::now();
                    for (int st = 0; st < steps_ep; ++st) {
                        // Alternating 50/50 Anchored Mix: even steps = Master anchor, odd steps = Self-Play soft (pi, q+z)!
                        bool is_sp = (st & 1) != 0;
                        if (is_sp) {
                            for (int b = 0; b < batch_sz; ++b) {
                                const auto& row = sp_rows[rng() % sp_rows.size()];
                                std::memcpy(&b_ct[b * 121], row.ct, 121);
                                std::memcpy(&b_pi[b * 121], row.pi, 121 * sizeof(float));
                                b_vt[b] = row.q_target;
                                b_vw[b] = 1.15f;
                                b_flip[b] = (uint8_t)(rng() & 1);
                            }
                            CUDA_CHECK(cudaMemcpyAsync(net.d_ct, b_ct.data(), batch_sz * 121, cudaMemcpyHostToDevice, net.stream));
                            CUDA_CHECK(cudaMemcpyAsync(net.d_soft_pi, b_pi.data(), batch_sz * 121 * 4, cudaMemcpyHostToDevice, net.stream));
                            CUDA_CHECK(cudaMemcpyAsync(net.d_vtgt, b_vt.data(), batch_sz * 4, cudaMemcpyHostToDevice, net.stream));
                            CUDA_CHECK(cudaMemcpyAsync(net.d_vw, b_vw.data(), batch_sz * 4, cudaMemcpyHostToDevice, net.stream));
                            CUDA_CHECK(cudaMemcpyAsync(net.d_flip, b_flip.data(), batch_sz, cudaMemcpyHostToDevice, net.stream));
                            k_c2_flip_batch<<<batch_sz, 64, 0, net.stream>>>(net.d_ct, nullptr, net.d_soft_pi, net.d_flip, batch_sz, 121);
                        } else {
                            for (int b = 0; b < batch_sz; ++b) {
                                uint32_t ii = rng() % mds.ns;
                                std::memcpy(&b_ct[b * 121], &mds.ct[(size_t)ii * 121], 121);
                                b_mv[b] = mds.mv[ii];
                                b_vt[b] = mds.val[ii];
                                b_vw[b] = 0.85f;
                                b_flip[b] = (uint8_t)(rng() & 1);
                            }
                            CUDA_CHECK(cudaMemcpyAsync(net.d_ct, b_ct.data(), batch_sz * 121, cudaMemcpyHostToDevice, net.stream));
                            CUDA_CHECK(cudaMemcpyAsync(net.d_mv, b_mv.data(), batch_sz, cudaMemcpyHostToDevice, net.stream));
                            CUDA_CHECK(cudaMemcpyAsync(net.d_vtgt, b_vt.data(), batch_sz * 4, cudaMemcpyHostToDevice, net.stream));
                            CUDA_CHECK(cudaMemcpyAsync(net.d_vw, b_vw.data(), batch_sz * 4, cudaMemcpyHostToDevice, net.stream));
                            CUDA_CHECK(cudaMemcpyAsync(net.d_flip, b_flip.data(), batch_sz, cudaMemcpyHostToDevice, net.stream));
                            k_c2_flip_batch<<<batch_sz, 64, 0, net.stream>>>(net.d_ct, net.d_mv, nullptr, net.d_flip, batch_sz, 121);
                        }
                        net.forward(batch_sz, 11, net.d_w, use_qat);
                        net.backward(batch_sz, 11, is_sp, use_qat, 1.40f, 0.02f);
                        float cur_lr = (float)wsd_lr(gstep++, tot_steps, rl_lr, 3e-5, 0.08, 0.55);
                        net.adamw_step(cur_lr, 1e-4f, 1.2f, 0.992f);
                    }
                    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - e0).count();
                    auto m5 = run_s6dt_eval(net, v5, net.d_w_ema, true);
                    auto m3 = run_s6dt_eval(net, w3, net.d_w_ema, true);
                    auto m9 = run_s6dt_eval(net, h9, net.d_w_ema, true);
                    std::printf("RL Ep %02d/%02d (%4.1fs) | NF4 v5 T1=%5.2f%% T3=%5.2f%% VS=%5.2f%% MAE=%.3f | w3b T1=%5.2f%% VS=%5.2f%% | hex9 T1=%5.2f%% VS=%5.2f%%\n",
                                ep, rl_epochs, sec, m5.t1, m5.t3, m5.vs, m5.mae, m3.t1, m3.vs, m9.t1, m9.vs);
                    std::fflush(stdout);
                }
                std::string rl_path = ckpt_path + ".rl";
                net.save_chex2(rl_path, net.d_w_ema);
                std::printf("Saved Pure-CUDA RL Checkpoint -> %s (%.2f KiB)\n",
                            rl_path.c_str(), net.L.packed_nf4_bytes() / 1024.0);
            }
        }
        return 0;
    }

    if (!net.load_chex2(ckpt_path)) { std::fprintf(stderr, "Cannot load %s\n", ckpt_path.c_str()); return 1; }

    if (!eval_s6dt.empty()) {
        S6EvalSet ds;
        if (!ds.load(eval_s6dt)) { std::fprintf(stderr, "Cannot load %s\n", eval_s6dt.c_str()); return 1; }
        auto m = run_s6dt_eval(net, ds, net.d_w, false);
        std::printf("Pure-CUDA CarbonHex-V2 [%s] (%ux%u, %.0f boards/sec): T1=%.2f%% T3=%.2f%% VS=%.2f%% MAE=%.4f Ill=%.4f%%\n",
                    eval_s6dt.c_str(), ds.R, ds.R, m.bps, m.t1, m.t3, m.vs, m.mae, m.ill);
        return 0;
    }

    if (bench_n > 0) {
        std::vector<uint8_t> ct64(64 * 121, 2);
        std::vector<float> p64(64 * 121), v64(64);
        for (int i = 0; i < 5; ++i) net.eval_batch(64, 11, ct64.data(), p64.data(), v64.data(), net.d_w, false);
        auto b0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 100; ++i) net.eval_batch(64, 11, ct64.data(), p64.data(), v64.data(), net.d_w, false);
        double bsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - b0).count();
        std::printf("CarbonHex-V2 Pure-CUDA Raw NN (B=64, %.2f KiB): %.2f ms/batch -> %.0f boards/sec!\n",
                    net.L.packed_nf4_bytes() / 1024.0, bsec * 1000.0 / 100.0, 6400.0 / bsec);

        hex_sp::MctsTree tr;
        auto m0 = std::chrono::steady_clock::now();
        std::printf("CarbonHex-V2 Pure-CUDA MCTS (%d moves @ %.0f ms, B=%d): moves=", bench_n, ms_budget, 64);
        for (int i = 0; i < bench_n; ++i) {
            int mv = tr.search_move_gtp(net, net.d_w, ms_budget, sims_limit, 64);
            std::printf("%s ", fmt_sq(mv).c_str());
        }
        double msec = std::chrono::duration<double>(std::chrono::steady_clock::now() - m0).count();
        std::printf("\n  Total %.1f ms (%.1f ms/mv) | %lld evals (%.0f live MCTS eval/s!)\n",
                    msec * 1000.0, msec * 1000.0 / bench_n, (long long)tr.evals, tr.evals / msec);
        return 0;
    }

    // GTP v2 loop (0% Python, 0% PyTorch!)
    hex_sp::MctsTree tr;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd)) continue;
        if (cmd == "protocol_version") std::printf("= 2\n\n");
        else if (cmd == "name") std::printf("= CarbonHex-V2-PureCUDA\n\n");
        else if (cmd == "version") std::printf("= 2.0-RL\n\n");
        else if (cmd == "boardsize" || cmd == "clear_board") { tr.reset(); std::printf("=\n\n"); }
        else if (cmd == "play") {
            std::string col, sqs; iss >> col >> sqs;
            if (sqs == "pass" || sqs == "resign") std::printf("=\n\n");
            else std::printf(tr.play_root(parse_sq(sqs)) ? "=\n\n" : "? illegal\n\n");
        } else if (cmd == "genmove") {
            int mv = tr.search_move_gtp(net, net.d_w, ms_budget, sims_limit, 64);
            if (mv < 0) std::printf("= resign\n\n");
            else std::printf("= %s\n\n", fmt_sq(mv).c_str());
        } else if (cmd == "stats") {
            std::printf("= evals=%lld warm=0\n\n", (long long)tr.evals);
        } else if (cmd == "quit") { std::printf("=\n\n"); std::fflush(stdout); break; }
        else std::printf("= \n\n");
        std::fflush(stdout);
    }
    return 0;
}
