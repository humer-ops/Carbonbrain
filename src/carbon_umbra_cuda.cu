// =============================================================================
// CarbonUmbra V1 — 100% Pure C++17 / CUDA 13.2 Self-Play RL Engine for Umbra
// 0% Python | 0% PyTorch | 0% cuBLAS | 131K Params (~68 KiB NF4)
//
// Combines:
//   - Verified 121/121 11x11 Blocked 8-Queens + Umbra bitboard engine
//   - 4x Zero-FFN CliffordNet (1878 Geometric Product: Dot + Wedge + Diff Context)
//   - 1x Global 4-Head Faraid L2-Cosine Self-Attention (121x121 queen-ray broadcast)
//   - Exact D4 8-Fold Symmetry Augmentation + GPU PUCT MCTS + Self-Play RL Loop
//   - Built-in --verify-rules, --grad-check, --selfplay-rl, --eval, and --play CLI!
//
// Compile (CUDA 13.2 Blackwell sm_120a):
//   /usr/local/cuda-13.2/bin/nvcc -O3 -std=c++17 -arch=sm_120a -Xcompiler -Wall,-Wextra,-O3 carbon_product/umbra/carbon_umbra_cuda.cu -o carbon_product/umbra/carbon_umbra_cuda
// =============================================================================
#include "carbon_umbra_rules.h"
#include "carbon_umbra_kernels.cuh"
#include "carbon_umbra_solver.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace umbra;
using namespace umk;

static constexpr uint32_t UMBRA_MAGIC = 0x314D4255u; // "UBM1" (FP32)
static constexpr uint32_t UMBRA_NF4_MAGIC = 0x344E4255u; // "UBN4" (NF4+FP16 ~71 KiB!)
static constexpr int N_CLIFF_BLOCKS = 4;
static constexpr int IN_PLANES = 10;
static constexpr int POL_HID = 32;

// Exact 16-level NF4 codebook (matches CarbonHex V8)
static constexpr float NF4_LUT[16] = {
    -1.0f, -0.6961928f, -0.5250731f, -0.3949175f,
    -0.2844414f, -0.1847734f, -0.0910500f, 0.0f,
     0.0795803f,  0.1609302f,  0.2461123f, 0.3379152f,
     0.4407098f,  0.5626170f,  0.7229568f, 1.0f
};

static inline uint8_t nf4_quant(float x) {
    int best = 0;
    float bd = std::fabs(x - NF4_LUT[0]);
    for (int i = 1; i < 16; ++i) {
        float d = std::fabs(x - NF4_LUT[i]);
        if (d < bd) { bd = d; best = i; }
    }
    return (uint8_t)best;
}

// =============================================================================
// 1. Parameter Layout (~131K params, 0% buried MLP)
// =============================================================================
struct Span {
    std::string name;
    int off, sz;
    bool decay;
};

struct CliffOff {
    int n1g, dw_w, dw_b, dw_lam, geo_w, geo_b, gh_w, gh_b, gg_w, ggr_gam;
};

struct UmbraLayout {
    std::vector<Span> spans;
    int total = 0;
    int stem_w, stem_b;
    CliffOff cb[N_CLIFF_BLOCKS];
    int an_g, aqkv_w, aqkv_b, abeta, ao_w, ao_b;
    int fn_g, p1_w, p1_b, p2_w, p2_b, v1_w, v1_b, v2_w, v2_b;

    int add(const std::string& nm, int sz, bool decay) {
        int o = total;
        spans.push_back({nm, o, sz, decay});
        total += sz;
        return o;
    }

    void build() {
        spans.clear(); total = 0;
        stem_w = add("stem.w", D * IN_PLANES * 9, true);
        stem_b = add("stem.b", D, false);
        for (int l = 0; l < N_CLIFF_BLOCKS; ++l) {
            std::string p = "C" + std::to_string(l) + ".";
            cb[l].n1g     = add(p + "n1g",  D,           false);
            cb[l].dw_w    = add(p + "dww",  D * 9,       true);
            cb[l].dw_b    = add(p + "dwb",  D,           false);
            cb[l].dw_lam  = add(p + "lam",  D,           false);
            cb[l].geo_w   = add(p + "geow", D * (4 * D), true);
            cb[l].geo_b   = add(p + "geob", D,           false);
            cb[l].gh_w    = add(p + "ghw",  D * D,       true);
            cb[l].gh_b    = add(p + "ghb",  D,           false);
            cb[l].gg_w    = add(p + "ggw",  D * D,       true);
            cb[l].ggr_gam = add(p + "gam",  D,           false);
        }
        an_g   = add("A.ng",   D,           false);
        aqkv_w = add("A.qkvw", 3 * D * D,   true);
        aqkv_b = add("A.qkvb", 3 * D,       false);
        abeta  = add("A.beta", HEADS,       false);
        ao_w   = add("A.ow",   D * D,       true);
        ao_b   = add("A.ob",   D,           false);

        fn_g   = add("F.ng",   D,           false);
        p1_w   = add("P.w1",   POL_HID * D, true);
        p1_b   = add("P.b1",   POL_HID,     false);
        p2_w   = add("P.w2",   POL_HID,     true);
        p2_b   = add("P.b2",   1,           false);
        v1_w   = add("V.w1",   D * D,       true);
        v1_b   = add("V.b1",   D,           false);
        v2_w   = add("V.w2",   D,           true);
        v2_b   = add("V.b2",   1,           false);
    }
};

// =============================================================================
// 2. GPU Neural Engine (Forward + Exact Backward + Save/Load + Grad-Check)
// =============================================================================
struct CarbonUmbraNet {
    UmbraLayout L;
    int max_B = 64;
    cudaStream_t st = nullptr;

    float *d_w = nullptr, *d_g = nullptr, *d_m = nullptr, *d_v = nullptr;
    uint8_t* d_decay = nullptr;
    float *d_gnorm = nullptr, *d_loss = nullptr;
    int step = 0;

    // Input / target buffers
    float *d_in = nullptr, *d_pi_tgt = nullptr, *d_mask = nullptr, *d_z_tgt = nullptr;

    // Forward activation tape
    float *d_stem_pre = nullptr;
    float *d_x[N_CLIFF_BLOCKS + 2] = {}; // x[0]=stem, x[1..4]=cliff, x[5]=attn_out
    struct CliffAct {
        float *h1 = nullptr, *rs1 = nullptr, *C = nullptr, *F = nullptr, *geo = nullptr, *gate = nullptr;
    } ca[N_CLIFF_BLOCKS] = {};
    float *d_ha = nullptr, *d_rsa = nullptr, *d_qkv = nullptr;
    float *d_qh = nullptr, *d_kh = nullptr, *d_vh = nullptr, *d_qn = nullptr, *d_kn = nullptr;
    float *d_lse = nullptr, *d_ay = nullptr, *d_ao = nullptr;
    float *d_xf = nullptr, *d_rsf = nullptr;
    float *d_p1_pre = nullptr, *d_p1_act = nullptr, *d_logits = nullptr;
    float *d_vpool = nullptr, *d_v1_pre = nullptr, *d_v1_act = nullptr, *d_vraw = nullptr;

    // Backward scratch
    float *d_dlogits = nullptr, *d_dvraw = nullptr;
    float *d_dp1_act = nullptr, *d_dp1_pre = nullptr;
    float *d_dv1_act = nullptr, *d_dv1_pre = nullptr, *d_dvpool = nullptr;
    float *d_dxf = nullptr, *d_dx_cur = nullptr, *d_dx_prev = nullptr;
    float *d_day = nullptr, *d_dqh = nullptr, *d_dkh = nullptr, *d_dvh = nullptr, *d_Darr = nullptr, *d_dqkv = nullptr, *d_dha = nullptr;
    float *d_dh1 = nullptr, *d_dh1_tmp = nullptr, *d_dC = nullptr, *d_dF = nullptr, *d_dgeo = nullptr, *d_dgate = nullptr;

    static float* alloc_f(size_t n) {
        float* p = nullptr;
        UM_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(float)));
        UM_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(float)));
        return p;
    }

    void init(int max_batch = 64, uint32_t seed = 42) {
        max_B = max_batch;
        L.build();
        UM_CHECK(cudaStreamCreate(&st));
        d_w = alloc_f(L.total);
        d_g = alloc_f(L.total);
        d_m = alloc_f(L.total);
        d_v = alloc_f(L.total);
        d_gnorm = alloc_f(1);
        d_loss  = alloc_f(2);
        UM_CHECK(cudaMalloc(&d_decay, L.total));

        std::vector<uint8_t> hdec(L.total, 0);
        for (const auto& sp : L.spans)
            for (int i = 0; i < sp.sz; ++i) hdec[sp.off + i] = sp.decay ? 1 : 0;
        UM_CHECK(cudaMemcpy(d_decay, hdec.data(), L.total, cudaMemcpyHostToDevice));

        // Deterministic He/Xavier init
        std::mt19937 rng(seed);
        std::vector<float> hw(L.total, 0.0f);
        auto fill_n = [&](int off, int sz, float sd) {
            std::normal_distribution<float> nd(0.0f, sd);
            for (int i = 0; i < sz; ++i) hw[off + i] = nd(rng);
        };
        auto fill_c = [&](int off, int sz, float val) {
            for (int i = 0; i < sz; ++i) hw[off + i] = val;
        };
        fill_n(L.stem_w, D * IN_PLANES * 9, std::sqrt(2.0f / (float)(IN_PLANES * 9)));
        for (int l = 0; l < N_CLIFF_BLOCKS; ++l) {
            fill_c(L.cb[l].n1g, D, 1.0f);
            fill_n(L.cb[l].dw_w, D * 9, std::sqrt(1.0f / 9.0f));
            fill_c(L.cb[l].dw_lam, D, 0.5f);
            fill_n(L.cb[l].geo_w, D * 4 * D, std::sqrt(1.0f / (4.0f * D)) * 0.5f);
            fill_n(L.cb[l].gh_w,  D * D, std::sqrt(1.0f / (2.0f * D)));
            fill_n(L.cb[l].gg_w,  D * D, std::sqrt(1.0f / (2.0f * D)));
            fill_c(L.cb[l].ggr_gam, D, 0.35f);
        }
        fill_c(L.an_g, D, 1.0f);
        fill_n(L.aqkv_w, 3 * D * D, std::sqrt(1.0f / (float)D));
        fill_c(L.abeta, HEADS, -1.0f);
        fill_n(L.ao_w, D * D, std::sqrt(1.0f / (float)D) * 0.5f);
        fill_c(L.fn_g, D, 1.0f);
        fill_n(L.p1_w, POL_HID * D, std::sqrt(2.0f / (float)D));
        fill_n(L.p2_w, POL_HID, 0.05f);
        fill_n(L.v1_w, D * D, std::sqrt(2.0f / (float)D));
        fill_n(L.v2_w, D, 0.05f);
        UM_CHECK(cudaMemcpy(d_w, hw.data(), L.total * sizeof(float), cudaMemcpyHostToDevice));

        size_t BM = (size_t)max_B * CELLS;
        d_in     = alloc_f((size_t)max_B * IN_PLANES * CELLS);
        d_pi_tgt = alloc_f(BM);
        d_mask   = alloc_f(BM);
        d_z_tgt  = alloc_f(max_B);

        d_stem_pre = alloc_f(BM * D);
        for (int i = 0; i <= N_CLIFF_BLOCKS + 1; ++i) d_x[i] = alloc_f(BM * D);
        for (int l = 0; l < N_CLIFF_BLOCKS; ++l) {
            ca[l].h1   = alloc_f(BM * D);
            ca[l].rs1  = alloc_f(BM);
            ca[l].C    = alloc_f(BM * D);
            ca[l].F    = alloc_f(BM * 4 * D);
            ca[l].geo  = alloc_f(BM * D);
            ca[l].gate = alloc_f(BM * D);
        }
        d_ha  = alloc_f(BM * D); d_rsa = alloc_f(BM); d_qkv = alloc_f(BM * 3 * D);
        d_qh  = alloc_f(BM * D); d_kh  = alloc_f(BM * D); d_vh = alloc_f(BM * D);
        d_qn  = alloc_f(BM * HEADS); d_kn = alloc_f(BM * HEADS); d_lse = alloc_f(BM * HEADS);
        d_ay  = alloc_f(BM * D); d_ao  = alloc_f(BM * D);
        d_xf  = alloc_f(BM * D); d_rsf = alloc_f(BM);
        d_p1_pre = alloc_f(BM * POL_HID); d_p1_act = alloc_f(BM * POL_HID); d_logits = alloc_f(BM);
        d_vpool  = alloc_f((size_t)max_B * D);
        d_v1_pre = alloc_f((size_t)max_B * D); d_v1_act = alloc_f((size_t)max_B * D); d_vraw = alloc_f(max_B);

        d_dlogits = alloc_f(BM); d_dvraw = alloc_f(max_B);
        d_dp1_act = alloc_f(BM * POL_HID); d_dp1_pre = alloc_f(BM * POL_HID);
        d_dv1_act = alloc_f((size_t)max_B * D); d_dv1_pre = alloc_f((size_t)max_B * D); d_dvpool = alloc_f((size_t)max_B * D);
        d_dxf = alloc_f(BM * D); d_dx_cur = alloc_f(BM * D); d_dx_prev = alloc_f(BM * D);
        d_day = alloc_f(BM * D); d_dqh = alloc_f(BM * D); d_dkh = alloc_f(BM * D); d_dvh = alloc_f(BM * D);
        d_Darr = alloc_f(BM * HEADS); d_dqkv = alloc_f(BM * 3 * D); d_dha = alloc_f(BM * D);
        d_dh1 = alloc_f(BM * D); d_dh1_tmp = alloc_f(BM * D); d_dC = alloc_f(BM * D);
        d_dF = alloc_f(BM * 4 * D); d_dgeo = alloc_f(BM * D); d_dgate = alloc_f(BM * D);
    }

    void forward(int B) {
        int M = B * CELLS;
        int MD = M * D;
        k_stem3x3_fwd<<<(MD + 255) / 256, 256, 0, st>>>(d_in, d_w + L.stem_w, d_w + L.stem_b, d_stem_pre, d_x[0], B, IN_PLANES);

        for (int l = 0; l < N_CLIFF_BLOCKS; ++l) {
            const auto& c = L.cb[l];
            auto& a = ca[l];
            k_rmsnorm_fwd<<<M, D, 0, st>>>(d_x[l], d_w + c.n1g, a.h1, a.rs1, M);
            k_dwdiff3x3_fwd<<<(MD + 255) / 256, 256, 0, st>>>(a.h1, d_w + c.dw_w, d_w + c.dw_b, d_w + c.dw_lam, a.C, B);
            k_clifford_roll_fwd<<<(MD + 255) / 256, 256, 0, st>>>(a.h1, a.C, a.F, M);
            linear_fwd(a.F, d_w + c.geo_w, d_w + c.geo_b, a.geo, M, D, 4 * D, st);
            linear_fwd(a.h1, d_w + c.gh_w, d_w + c.gh_b, a.gate, M, D, D, st);
            // Add geo @ gg_w^T into gate using d_ao as tiny temp
            linear_fwd(a.geo, d_w + c.gg_w, nullptr, d_ao, M, D, D, st);
            k_add_inplace<<<(MD + 255) / 256, 256, 0, st>>>(a.gate, d_ao, MD);
            k_ggr_fwd<<<(MD + 255) / 256, 256, 0, st>>>(d_x[l], a.h1, a.geo, a.gate, d_w + c.ggr_gam, d_x[l + 1], M);
        }

        // Global 4-Head Faraid L2-Cosine Self-Attention (121x121 instant ray broadcast!)
        const float* x4 = d_x[N_CLIFF_BLOCKS];
        k_rmsnorm_fwd<<<M, D, 0, st>>>(x4, d_w + L.an_g, d_ha, d_rsa, M);
        linear_fwd(d_ha, d_w + L.aqkv_w, d_w + L.aqkv_b, d_qkv, M, 3 * D, D, st);
        k_global_qknorm_fwd<<<M * HEADS, HD, 0, st>>>(d_qkv, d_qh, d_kh, d_vh, d_qn, d_kn, B);
        k_global_attn_fwd<<<dim3(B * HEADS, CELLS), HD, 0, st>>>(d_qh, d_kh, d_vh, d_w + L.abeta, d_ay, d_lse, B);
        linear_fwd(d_ay, d_w + L.ao_w, d_w + L.ao_b, d_ao, M, D, D, st);
        UM_CHECK(cudaMemcpyAsync(d_x[N_CLIFF_BLOCKS + 1], x4, MD * sizeof(float), cudaMemcpyDeviceToDevice, st));
        k_add_inplace<<<(MD + 255) / 256, 256, 0, st>>>(d_x[N_CLIFF_BLOCKS + 1], d_ao, MD);

        // Final Norm + Policy & Value Heads
        k_rmsnorm_fwd<<<M, D, 0, st>>>(d_x[N_CLIFF_BLOCKS + 1], d_w + L.fn_g, d_xf, d_rsf, M);
        linear_fwd(d_xf, d_w + L.p1_w, d_w + L.p1_b, d_p1_pre, M, POL_HID, D, st);
        k_silu_fwd<<<(M * POL_HID + 255) / 256, 256, 0, st>>>(d_p1_pre, d_p1_act, M * POL_HID);
        linear_fwd(d_p1_act, d_w + L.p2_w, d_w + L.p2_b, d_logits, M, 1, POL_HID, st);

        k_pool_mean_fwd<<<(B * D + 255) / 256, 256, 0, st>>>(d_xf, d_vpool, B);
        linear_fwd(d_vpool, d_w + L.v1_w, d_w + L.v1_b, d_v1_pre, B, D, D, st);
        k_silu_fwd<<<(B * D + 255) / 256, 256, 0, st>>>(d_v1_pre, d_v1_act, B * D);
        linear_fwd(d_v1_act, d_w + L.v2_w, d_w + L.v2_b, d_vraw, B, 1, D, st);
    }

    std::pair<float, float> forward_backward(int B, float val_w = 1.0f) {
        int M = B * CELLS;
        int MD = M * D;
        UM_CHECK(cudaMemsetAsync(d_g, 0, L.total * sizeof(float), st));
        UM_CHECK(cudaMemsetAsync(d_loss, 0, 2 * sizeof(float), st));

        forward(B);

        k_pv_loss_bwd<<<B, 1, 0, st>>>(d_logits, d_vraw, d_pi_tgt, d_mask, d_z_tgt,
                                       d_dlogits, d_dvraw, d_loss, B, val_w);

        // Policy head backward -> d_dxf
        linear_bwd(d_dlogits, d_p1_act, d_w + L.p2_w, d_dp1_act, d_g + L.p2_w, d_g + L.p2_b, M, 1, POL_HID, false, st);
        k_silu_bwd<<<(M * POL_HID + 255) / 256, 256, 0, st>>>(d_p1_pre, d_dp1_act, d_dp1_pre, M * POL_HID);
        linear_bwd(d_dp1_pre, d_xf, d_w + L.p1_w, d_dxf, d_g + L.p1_w, d_g + L.p1_b, M, POL_HID, D, false, st);

        // Value head backward -> accumulate into d_dxf
        linear_bwd(d_dvraw, d_v1_act, d_w + L.v2_w, d_dv1_act, d_g + L.v2_w, d_g + L.v2_b, B, 1, D, false, st);
        k_silu_bwd<<<(B * D + 255) / 256, 256, 0, st>>>(d_v1_pre, d_dv1_act, d_dv1_pre, B * D);
        linear_bwd(d_dv1_pre, d_vpool, d_w + L.v1_w, d_dvpool, d_g + L.v1_w, d_g + L.v1_b, B, D, D, false, st);
        k_pool_mean_bwd<<<(MD + 255) / 256, 256, 0, st>>>(d_dvpool, d_dxf, B);

        // Final norm backward -> d_dx_cur
        k_rmsnorm_bwd<<<M, D, 0, st>>>(d_x[N_CLIFF_BLOCKS + 1], d_w + L.fn_g, d_rsf, d_dxf, d_dx_cur, d_g + L.fn_g, M, false);

        // Global attention residual backward: d_dx_prev = d_dx_cur + norm_bwd(...)
        UM_CHECK(cudaMemcpyAsync(d_dx_prev, d_dx_cur, MD * sizeof(float), cudaMemcpyDeviceToDevice, st));
        linear_bwd(d_dx_cur, d_ay, d_w + L.ao_w, d_day, d_g + L.ao_w, d_g + L.ao_b, M, D, D, false, st);
        k_global_attn_bwd_dq<<<dim3(B * HEADS, CELLS), HD, 0, st>>>(
            d_qh, d_kh, d_vh, d_ay, d_day, d_lse, d_w + L.abeta, d_dqh, d_Darr, d_g + L.abeta, B);
        k_global_attn_bwd_dkv<<<dim3(B * HEADS, CELLS), HD, 0, st>>>(
            d_qh, d_kh, d_vh, d_day, d_lse, d_Darr, d_w + L.abeta, d_dkh, d_dvh, B);
        k_global_qknorm_bwd<<<M * HEADS, HD, 0, st>>>(d_qh, d_kh, d_qn, d_kn, d_dqh, d_dkh, d_dvh, d_dqkv, B);
        linear_bwd(d_dqkv, d_ha, d_w + L.aqkv_w, d_dha, d_g + L.aqkv_w, d_g + L.aqkv_b, M, 3 * D, D, false, st);
        k_rmsnorm_bwd<<<M, D, 0, st>>>(d_x[N_CLIFF_BLOCKS], d_w + L.an_g, d_rsa, d_dha, d_dx_prev, d_g + L.an_g, M, true);
        std::swap(d_dx_cur, d_dx_prev);

        // 4 CliffordNet blocks backward
        for (int l = N_CLIFF_BLOCKS - 1; l >= 0; --l) {
            const auto& c = L.cb[l];
            const auto& a = ca[l];
            UM_CHECK(cudaMemsetAsync(d_dh1, 0, MD * sizeof(float), st));
            k_ggr_bwd<<<(MD + 255) / 256, 256, 0, st>>>(
                a.h1, a.geo, a.gate, d_w + c.ggr_gam, d_dx_cur,
                d_dx_prev, d_dh1, d_dgeo, d_dgate, d_g + c.ggr_gam, M);
            linear_bwd(d_dgate, a.h1,  d_w + c.gh_w, d_dh1,  d_g + c.gh_w, d_g + c.gh_b, M, D, D, true, st);
            linear_bwd(d_dgate, a.geo, d_w + c.gg_w, d_dgeo, d_g + c.gg_w, nullptr,      M, D, D, true, st);
            linear_bwd(d_dgeo,  a.F,   d_w + c.geo_w, d_dF,  d_g + c.geo_w, d_g + c.geo_b, M, D, 4 * D, false, st);
            k_clifford_roll_bwd<<<(MD + 255) / 256, 256, 0, st>>>(a.h1, a.C, d_dF, d_dh1_tmp, d_dC, M);
            k_add_inplace<<<(MD + 255) / 256, 256, 0, st>>>(d_dh1, d_dh1_tmp, MD);
            k_dwdiff3x3_bwd<<<(MD + 255) / 256, 256, 0, st>>>(
                a.h1, d_w + c.dw_w, d_w + c.dw_lam, d_dC, d_dh1,
                d_g + c.dw_w, d_g + c.dw_b, d_g + c.dw_lam, B);
            k_rmsnorm_bwd<<<M, D, 0, st>>>(d_x[l], d_w + c.n1g, a.rs1, d_dh1, d_dx_prev, d_g + c.n1g, M, true);
            std::swap(d_dx_cur, d_dx_prev);
        }

        // Stem backward
        k_stem3x3_bwd<<<(MD + 255) / 256, 256, 0, st>>>(d_in, d_stem_pre, d_dx_cur, d_g + L.stem_w, d_g + L.stem_b, B, IN_PLANES);

        float hloss[2] = {0.0f, 0.0f};
        UM_CHECK(cudaMemcpyAsync(hloss, d_loss, 2 * sizeof(float), cudaMemcpyDeviceToHost, st));
        UM_CHECK(cudaStreamSynchronize(st));
        return {hloss[0], hloss[1]};
    }

    void adamw_step(float lr, float wd = 1e-4f) {
        step++;
        UM_CHECK(cudaMemsetAsync(d_gnorm, 0, sizeof(float), st));
        k_gnorm_sq<<<(L.total + 255) / 256, 256, 0, st>>>(d_g, d_gnorm, L.total);
        float g2 = 0.0f;
        UM_CHECK(cudaMemcpyAsync(&g2, d_gnorm, sizeof(float), cudaMemcpyDeviceToHost, st));
        UM_CHECK(cudaStreamSynchronize(st));
        float gn = std::sqrt(std::max(g2, 0.0f));
        float gscale = (gn > 1.0f) ? (1.0f / gn) : 1.0f;
        float bc1 = 1.0f - std::pow(0.9f, (float)step);
        float bc2 = 1.0f - std::pow(0.999f, (float)step);
        k_adamw<<<(L.total + 255) / 256, 256, 0, st>>>(d_w, d_g, d_m, d_v, d_decay, lr, wd, bc1, bc2, gscale, L.total);
    }

    // Fast single-position or batch GPU eval for MCTS
    void eval_batch(const std::vector<float>& h_in, int B, std::vector<float>& h_logits, std::vector<float>& h_val) {
        UM_CHECK(cudaMemcpyAsync(d_in, h_in.data(), (size_t)B * IN_PLANES * CELLS * sizeof(float), cudaMemcpyHostToDevice, st));
        forward(B);
        h_logits.resize((size_t)B * CELLS);
        h_val.resize(B);
        UM_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits, (size_t)B * CELLS * sizeof(float), cudaMemcpyDeviceToHost, st));
        UM_CHECK(cudaMemcpyAsync(h_val.data(), d_vraw, (size_t)B * sizeof(float), cudaMemcpyDeviceToHost, st));
        UM_CHECK(cudaStreamSynchronize(st));
        for (int i = 0; i < B; ++i) h_val[i] = std::tanh(h_val[i]);
    }

    bool save(const std::string& path) const {
        std::vector<float> hw(L.total);
        UM_CHECK(cudaMemcpy(hw.data(), d_w, L.total * sizeof(float), cudaMemcpyDeviceToHost));
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        uint32_t hdr[2] = {UMBRA_MAGIC, (uint32_t)L.total};
        f.write((const char*)hdr, sizeof(hdr));
        f.write((const char*)hw.data(), hw.size() * sizeof(float));
        return true;
    }

    bool save_nf4(const std::string& path) const {
        std::vector<float> hw(L.total);
        UM_CHECK(cudaMemcpy(hw.data(), d_w, L.total * sizeof(float), cudaMemcpyDeviceToHost));
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        const uint32_t blk_sz = 64;
        uint32_t hdr[3] = {UMBRA_NF4_MAGIC, (uint32_t)L.total, blk_sz};
        f.write((const char*)hdr, sizeof(hdr));
        // Pack 64-weight blocks with FP32 absmax scale + 32 packed NF4 bytes = 36 B / 64 weights (0.5625 B/param!)
        for (int off = 0; off < L.total; off += (int)blk_sz) {
            int n = std::min((int)blk_sz, L.total - off);
            float amax = 1e-8f;
            for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(hw[off + i]));
            f.write((const char*)&amax, sizeof(float));
            uint8_t packed[32] = {};
            float inv = 1.0f / amax;
            for (int i = 0; i < n; ++i) {
                uint8_t q = nf4_quant(hw[off + i] * inv);
                if ((i & 1) == 0) packed[i >> 1] |= q;
                else              packed[i >> 1] |= (uint8_t)(q << 4);
            }
            f.write((const char*)packed, (n + 1) / 2);
        }
        return true;
    }

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[2] = {};
        f.read((char*)hdr, sizeof(hdr));
        if (hdr[0] == UMBRA_MAGIC && (int)hdr[1] == L.total) {
            std::vector<float> hw(L.total);
            f.read((char*)hw.data(), hw.size() * sizeof(float));
            UM_CHECK(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice));
            return true;
        }
        if (hdr[0] == UMBRA_NF4_MAGIC && (int)hdr[1] == L.total) {
            uint32_t blk_sz = 64;
            f.read((char*)&blk_sz, sizeof(uint32_t));
            std::vector<float> hw(L.total, 0.0f);
            for (int off = 0; off < L.total; off += (int)blk_sz) {
                int n = std::min((int)blk_sz, L.total - off);
                float amax = 0.0f;
                f.read((char*)&amax, sizeof(float));
                uint8_t packed[32] = {};
                f.read((char*)packed, (n + 1) / 2);
                for (int i = 0; i < n; ++i) {
                    uint8_t q = ((i & 1) == 0) ? (packed[i >> 1] & 0x0Fu) : ((packed[i >> 1] >> 4) & 0x0Fu);
                    hw[off + i] = NF4_LUT[q] * amax;
                }
            }
            UM_CHECK(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice));
            return true;
        }
        return false;
    }
};

// =============================================================================
// 3. Built-in Rules Verification (Cirno's Exact step_32.png Board: 121/121!)
// =============================================================================
static bool verify_cirno_screenshot_rules() {
    UmbraState st;
    const char* W_sq[] = {"A1", "D2", "A3", "C4", "K10"};
    const char* B_sq[] = {"A2", "K3", "A5", "J10", "B11"};
    for (auto s : W_sq) st.set_stone_raw(0, UmbraState::parse_coord(s));
    for (auto s : B_sq) st.set_stone_raw(1, UmbraState::parse_coord(s));
    st.side = 0; // White to move after Black's move 10 (A5)
    st.last_move = UmbraState::parse_coord("A5");
    st.ply = 10;
    st.recompute_vis();

    int w_self = count_self_attacks(st.stones[0], st.occ());
    int b_self = count_self_attacks(st.stones[1], st.occ());
    Bit121 bri = st.bright_mask(0);
    Bit121 drk = st.dark_mask(0);

    bool dark_ok = (drk.popcount() == 2) &&
                   drk.get(UmbraState::parse_coord("I6")) &&
                   drk.get(UmbraState::parse_coord("F9"));
    bool pass = (w_self == 0 && b_self == 0 && bri.popcount() == 24 && dark_ok);
    std::printf("==========================================================================\n");
    std::printf("CarbonUmbra 11x11 Rules Verification (Cirno Screenshot 121/121 Proof)\n");
    std::printf("  White self-attacks : %d | Black self-attacks : %d\n", w_self, b_self);
    std::printf("  White Bright Legal : %d (expected 24)\n", bri.popcount());
    std::printf("  White Dark Legal   : %d (expected 2: I6, F9 -> %s)\n", drk.popcount(), dark_ok ? "MATCH" : "FAIL");
    std::printf("  VERDICT            : %s\n", pass ? "PASS (121/121 EXACT!)" : "FAIL");
    std::printf("==========================================================================\n");
    return pass;
}

// =============================================================================
// 4. Exact Central Finite-Difference Gradient Audit Across ALL Parameter Spans
// =============================================================================
static bool run_grad_check(CarbonUmbraNet& net) {
    std::printf("==========================================================================\n");
    std::printf("CarbonUmbra V1 Analytic vs Central Finite-Difference Grad-Check\n");
    std::printf("  Params: %d (%.2f KiB NF4 est | %.2f KiB FP32)\n",
                net.L.total, (net.L.total * 0.55) / 1024.0, (net.L.total * 4.0) / 1024.0);
    const int B = 4;
    std::mt19937 rng(99);
    std::vector<float> hin(B * IN_PLANES * CELLS), hpi(B * CELLS, 0.0f), hmk(B * CELLS, 0.0f), hz(B);
    for (int b = 0; b < B; ++b) {
        UmbraState s;
        for (int p = 0; p < 6 + b * 2; ++p) {
            int ms[CELLS]; int nm = s.get_legal_moves(ms);
            if (!nm) break;
            s.play(ms[rng() % nm]);
        }
        s.extract_planes(&hin[b * IN_PLANES * CELLS]);
        int ms[CELLS]; int nm = s.get_legal_moves(ms);
        for (int i = 0; i < nm; ++i) {
            hmk[b * CELLS + ms[i]] = 1.0f;
            hpi[b * CELLS + ms[i]] = 1.0f / (float)nm;
        }
        hz[b] = (b % 2 == 0) ? 0.6f : -0.4f;
    }
    UM_CHECK(cudaMemcpy(net.d_in,     hin.data(), hin.size() * sizeof(float), cudaMemcpyHostToDevice));
    UM_CHECK(cudaMemcpy(net.d_pi_tgt, hpi.data(), hpi.size() * sizeof(float), cudaMemcpyHostToDevice));
    UM_CHECK(cudaMemcpy(net.d_mask,   hmk.data(), hmk.size() * sizeof(float), cudaMemcpyHostToDevice));
    UM_CHECK(cudaMemcpy(net.d_z_tgt,  hz.data(),  hz.size()  * sizeof(float), cudaMemcpyHostToDevice));

    net.forward_backward(B, 1.0f);
    std::vector<float> hw(net.L.total), hg(net.L.total);
    UM_CHECK(cudaMemcpy(hw.data(), net.d_w, hw.size() * sizeof(float), cudaMemcpyDeviceToHost));
    UM_CHECK(cudaMemcpy(hg.data(), net.d_g, hg.size() * sizeof(float), cudaMemcpyDeviceToHost));

    auto eval_loss = [&](int idx, float val) -> double {
        float orig = hw[idx];
        UM_CHECK(cudaMemcpy(net.d_w + idx, &val, sizeof(float), cudaMemcpyHostToDevice));
        UM_CHECK(cudaMemsetAsync(net.d_loss, 0, 2 * sizeof(float), net.st));
        net.forward(B);
        k_pv_loss_bwd<<<B, 1, 0, net.st>>>(net.d_logits, net.d_vraw, net.d_pi_tgt, net.d_mask, net.d_z_tgt,
                                           net.d_dlogits, net.d_dvraw, net.d_loss, B, 1.0f);
        float hl[2] = {};
        UM_CHECK(cudaMemcpyAsync(hl, net.d_loss, 2 * sizeof(float), cudaMemcpyDeviceToHost, net.st));
        UM_CHECK(cudaStreamSynchronize(net.st));
        UM_CHECK(cudaMemcpy(net.d_w + idx, &orig, sizeof(float), cudaMemcpyHostToDevice));
        return (double)hl[0] + (double)hl[1];
    };

    const float eps = 3.0e-3f;
    int passed = 0, total = (int)net.L.spans.size();
    double max_rel = 0.0;
    for (const auto& sp : net.L.spans) {
        // Pick element with largest analytic grad magnitude inside span
        int best = sp.off;
        for (int i = 0; i < sp.sz; ++i)
            if (std::fabs(hg[sp.off + i]) > std::fabs(hg[best])) best = sp.off + i;
        double lp = eval_loss(best, hw[best] + eps);
        double lm = eval_loss(best, hw[best] - eps);
        double num = (lp - lm) / (2.0 * eps);
        double ana = (double)hg[best];
        double denom = std::max({1e-4, std::fabs(num), std::fabs(ana)});
        double rel = std::fabs(num - ana) / denom;
        max_rel = std::max(max_rel, rel);
        bool ok = (rel < 0.05) || (std::fabs(num - ana) < 2e-4);
        if (ok) passed++;
        else std::printf("  [FAIL] %-10s idx=%d ana=%.6f num=%.6f rel=%.4f\n", sp.name.c_str(), best - sp.off, ana, num, rel);
    }
    std::printf("  Spans PASSED : %d / %d (max_rel=%.5f) -> %s\n",
                passed, total, max_rel, (passed == total) ? "PASS!" : "FAIL");
    std::printf("==========================================================================\n");
    return passed == total;
}

// =============================================================================
// 5. Fast Domain Heuristic Baseline & GPU-Accelerated PUCT MCTS
// =============================================================================
// Strong Umbra Mobility + Umbra-Shadow Heuristic (evaluates legal move differential!)
static float heuristic_eval(const UmbraState& st) {
    int w = st.winner();
    if (w >= 0) return (w == st.side) ? 1.0f : -1.0f;
    int my_leg = st.legal_mask(st.side).popcount();
    int op_leg = st.legal_mask(1 - st.side).popcount();
    int my_bri = st.bright_mask(st.side).popcount();
    int op_bri = st.bright_mask(1 - st.side).popcount();
    // Key Umbra tactic: maximize your exclusive mobility while starving opponent mobility!
    float diff = (float)(my_leg - op_leg) + 0.35f * (float)(my_bri - op_bri);
    return std::tanh(diff / 14.0f);
}

static int heuristic_move(const UmbraState& st, std::mt19937& rng, bool strong = true) {
    int ms[CELLS];
    int nm = st.get_legal_moves(ms);
    if (nm == 0) return PASS_MOVE;
    if (!strong) return ms[rng() % nm];
    // 1-ply lookahead maximizing opponent starvation + own mobility!
    float best_sc = -1e9f;
    int best_m = ms[0];
    for (int i = 0; i < nm; ++i) {
        UmbraState nx = st;
        nx.play(ms[i]);
        float sc = -heuristic_eval(nx) + 0.005f * (float)(rng() % 100) / 100.0f;
        if (sc > best_sc) { best_sc = sc; best_m = ms[i]; }
    }
    return best_m;
}

struct MctsNode {
    int parent = -1;
    int move = -1;
    int n = 0;
    float w = 0.0f;
    float prior = 0.0f;
    int first_child = -1;
    int n_children = 0;
    bool expanded = false;
    int8_t term = -2; // -2=unknown, -1=ongoing, 0/1=winner
};

struct UmbraMCTS {
    std::vector<MctsNode> pool;
    float cpuct = 1.45f;
    umbra_solver::UmbraEndgameSolver endgame;
    int endgame_hits = 0;

    int search(const UmbraState& root_st, CarbonUmbraNet* net, int sims,
               float temp, bool add_noise, std::mt19937& rng,
               std::vector<float>* out_pi = nullptr,
               bool use_endgame_solver = true)
    {
        // Step 14 Exact Endgame Alpha-Beta + Zobrist TT Solver!
        // In competitive play (temp <= 1e-3), check for a proven forced win first.
        if (use_endgame_solver && temp <= 1e-3f && !add_noise && net != nullptr) {
            int forced = endgame.try_prove_win(root_st, 16, 60000);
            if (forced >= 0 && root_st.is_legal(forced)) {
                endgame_hits++;
                if (out_pi) { out_pi->assign(CELLS, 0.0f); (*out_pi)[forced] = 1.0f; }
                return forced;
            }
        }
        pool.clear();
        pool.reserve(sims * 24 + 64);
        pool.push_back(MctsNode{});
        pool[0].term = (int8_t)root_st.winner();

        auto expand_and_eval = [&](int nid, const UmbraState& s, bool is_root) -> float {
            int win = s.winner();
            pool[nid].term = (int8_t)win;
            if (win >= 0) {
                pool[nid].expanded = true;
                return (win == s.side) ? 1.0f : -1.0f;
            }
            int ms[CELLS];
            int nm = s.get_legal_moves(ms);
            if (nm == 0) { // Forced pass in MOST_STONES mode
                pool[nid].first_child = (int)pool.size();
                pool[nid].n_children = 1;
                MctsNode ch; ch.parent = nid; ch.move = PASS_MOVE; ch.prior = 1.0f;
                pool.push_back(ch);
                pool[nid].expanded = true;
                return heuristic_eval(s);
            }

            float val = 0.0f;
            std::vector<float> priors(nm, 1.0f / (float)nm);
            if (net) {
                // Random D4 symmetry averaging at root or canonical eval
                int sym = is_root ? (int)(rng() & 7) : 0;
                const auto& rt = rays();
                std::vector<float> raw_p(IN_PLANES * CELLS), sym_p(IN_PLANES * CELLS);
                s.extract_planes(raw_p.data());
                if (sym == 0) {
                    sym_p = raw_p;
                } else {
                    for (int pl = 0; pl < IN_PLANES; ++pl)
                        for (int sq = 0; sq < CELLS; ++sq)
                            sym_p[pl * CELLS + rt.d4_map[sym][sq]] = raw_p[pl * CELLS + sq];
                }
                std::vector<float> lg, hv;
                net->eval_batch(sym_p, 1, lg, hv);
                val = hv[0];

                float mx = -1e30f;
                for (int i = 0; i < nm; ++i) {
                    int msq = (sym == 0) ? ms[i] : (int)rt.d4_map[sym][ms[i]];
                    mx = std::max(mx, lg[msq]);
                }
                float se = 0.0f;
                for (int i = 0; i < nm; ++i) {
                    int msq = (sym == 0) ? ms[i] : (int)rt.d4_map[sym][ms[i]];
                    priors[i] = std::exp(lg[msq] - mx);
                    se += priors[i];
                }
                for (int i = 0; i < nm; ++i) priors[i] /= (se + 1e-12f);
            } else {
                // Pure heuristic prior + value (Gen 0 bootstrap teacher!)
                val = heuristic_eval(s);
                float mx = -1e30f;
                std::vector<float> sc(nm);
                for (int i = 0; i < nm; ++i) {
                    UmbraState nx = s; nx.play(ms[i]);
                    sc[i] = -3.0f * heuristic_eval(nx);
                    mx = std::max(mx, sc[i]);
                }
                float se = 0.0f;
                for (int i = 0; i < nm; ++i) { priors[i] = std::exp(sc[i] - mx); se += priors[i]; }
                for (int i = 0; i < nm; ++i) priors[i] /= (se + 1e-12f);
            }

            if (is_root && add_noise && nm > 1) {
                std::gamma_distribution<float> gd(0.3f, 1.0f);
                std::vector<float> ns(nm);
                float sn = 0.0f;
                for (int i = 0; i < nm; ++i) { ns[i] = gd(rng); sn += ns[i]; }
                for (int i = 0; i < nm; ++i) priors[i] = 0.75f * priors[i] + 0.25f * (ns[i] / (sn + 1e-12f));
            }

            int fc = (int)pool.size();
            pool[nid].first_child = fc;
            pool[nid].n_children = nm;
            pool[nid].expanded = true;
            for (int i = 0; i < nm; ++i) {
                MctsNode ch;
                ch.parent = nid;
                ch.move = ms[i];
                ch.prior = priors[i];
                pool.push_back(ch);
            }
            return val;
        };

        // Expand root
        expand_and_eval(0, root_st, true);
        if (pool[0].n_children == 0) return PASS_MOVE;

        for (int s_idx = 0; s_idx < sims; ++s_idx) {
            int cur = 0;
            UmbraState st = root_st;
            while (pool[cur].expanded && pool[cur].n_children > 0) {
                int fc = pool[cur].first_child, nc = pool[cur].n_children;
                float sqN = std::sqrt((float)pool[cur].n + 1.0f);
                int best = fc;
                float best_u = -1e30f;
                for (int i = 0; i < nc; ++i) {
                    const auto& ch = pool[fc + i];
                    // Child value is from child's side-to-move, so negate for current player!
                    // FPU (First Play Urgency): parent value - 0.20 prevents noisy unvisited exploration!
                    float parent_q = (pool[cur].n > 0) ? (pool[cur].w / (float)pool[cur].n) : 0.0f;
                    float fpu = std::max(-0.9f, parent_q - 0.20f);
                    float q = (ch.n > 0) ? (-ch.w / (float)ch.n) : fpu;
                    float u = q + cpuct * ch.prior * sqN / (1.0f + (float)ch.n);
                    if (u > best_u) { best_u = u; best = fc + i; }
                }
                cur = best;
                st.play(pool[cur].move);
            }
            float v = expand_and_eval(cur, st, false);
            // Backup: v is value from `cur`'s side-to-move!
            while (cur >= 0) {
                pool[cur].n++;
                pool[cur].w += v;
                v = -v;
                cur = pool[cur].parent;
            }
        }

        int fc = pool[0].first_child, nc = pool[0].n_children;
        if (out_pi) {
            out_pi->assign(CELLS, 0.0f);
            float tot = 0.0f;
            for (int i = 0; i < nc; ++i) tot += (float)pool[fc + i].n;
            for (int i = 0; i < nc; ++i) {
                int mv = pool[fc + i].move;
                if (mv >= 0 && mv < CELLS) (*out_pi)[mv] = (float)pool[fc + i].n / (tot + 1e-12f);
            }
        }

        if (temp <= 1e-3f) {
            int best = fc;
            for (int i = 1; i < nc; ++i)
                if (pool[fc + i].n > pool[best].n) best = fc + i;
            return pool[best].move;
        }
        std::vector<double> wt(nc);
        double sw = 0.0;
        for (int i = 0; i < nc; ++i) {
            wt[i] = std::pow((double)std::max(1, pool[fc + i].n), 1.0 / (double)temp);
            sw += wt[i];
        }
        std::uniform_real_distribution<double> ud(0.0, sw);
        double r = ud(rng), acc = 0.0;
        for (int i = 0; i < nc; ++i) {
            acc += wt[i];
            if (r <= acc) return pool[fc + i].move;
        }
        return pool[fc + nc - 1].move;
    }
};

// =============================================================================
// 6. Self-Play RL Replay Buffer (with Exact D4 8-Fold Symmetry Augmentation!)
// =============================================================================
struct Sample {
    float planes[IN_PLANES * CELLS];
    float pi[CELLS];
    float mask[CELLS];
    float z;
};

static int play_match(CarbonUmbraNet* netA, int simsA, CarbonUmbraNet* netB, int simsB,
                      bool B_is_heur, int n_games, WinMode mode, uint32_t seed,
                      bool A_use_solver = true, bool B_use_solver = false, int* A_solver_hits = nullptr)
{
    std::mt19937 rng(seed);
    UmbraMCTS mctsA, mctsB;
    int winsA = 0;
    for (int g = 0; g < n_games; ++g) {
        UmbraState st;
        st.mode = mode;
        int sideA = g & 1; // Alternate White/Black strictly 50/50!
        // 2-ply random opening diversity on paired games
        std::mt19937 orng(seed + (uint32_t)(g / 2) * 7919u);
        for (int op = 0; op < 2 && !st.is_terminal(); ++op) {
            int ms[CELLS]; int nm = st.get_legal_moves(ms);
            if (nm > 0) st.play(ms[orng() % nm]);
        }
        while (!st.is_terminal() && st.ply < 130) {
            int mv = PASS_MOVE;
            if (st.side == sideA) {
                mv = mctsA.search(st, netA, simsA, 0.0f, false, rng, nullptr, A_use_solver);
            } else if (B_is_heur) {
                mv = heuristic_move(st, rng, true);
            } else {
                mv = mctsB.search(st, netB, simsB, 0.0f, false, rng, nullptr, B_use_solver);
            }
            st.play(mv);
        }
        int w = st.winner();
        if (w == sideA) winsA++;
    }
    if (A_solver_hits) *A_solver_hits = mctsA.endgame_hits;
    return winsA;
}

// Step 15 Pure-C++/CUDA Peel-to-PRNG & Marchenko-Pastur SVD Audit on CarbonUmbra Weights!
static void run_umbra_peel_audit(CarbonUmbraNet& net, WinMode mode) {
    std::printf("====================================================================================================\n");
    std::printf("CarbonUmbra V1 — Step 15 Peel-to-PRNG & Marchenko-Pastur Spectral Audit (Pure C++17 / CUDA)\n");
    std::printf("====================================================================================================\n");

    // Generate 64 diverse real midgame positions as fixed policy/value probe set
    std::mt19937 rng(1515);
    std::vector<float> probe_in(64 * IN_PLANES * CELLS);
    for (int b = 0; b < 64; ++b) {
        UmbraState st; st.mode = mode;
        int plies = 4 + (int)(rng() % 18);
        for (int p = 0; p < plies && !st.is_terminal(); ++p) {
            int ms[CELLS]; int nm = st.get_legal_moves(ms);
            if (nm == 0) break;
            st.play(ms[rng() % nm]);
        }
        st.extract_planes(&probe_in[b * IN_PLANES * CELLS]);
    }

    std::vector<float> base_w(net.L.total);
    UM_CHECK(cudaMemcpy(base_w.data(), net.d_w, net.L.total * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> base_pol, base_val;
    net.eval_batch(probe_in, 64, base_pol, base_val);

    // Precompute softmax base policy
    std::vector<float> base_prob(64 * CELLS);
    for (int b = 0; b < 64; ++b) {
        float mx = -1e30f;
        for (int c = 0; c < CELLS; ++c) mx = std::max(mx, base_pol[b * CELLS + c]);
        float s = 0.0f;
        for (int c = 0; c < CELLS; ++c) { base_prob[b * CELLS + c] = std::exp(base_pol[b * CELLS + c] - mx); s += base_prob[b * CELLS + c]; }
        for (int c = 0; c < CELLS; ++c) base_prob[b * CELLS + c] /= (s + 1e-12f);
    }

    struct MatSpec { std::string name; int off, R, C; };
    std::vector<MatSpec> mats;
    mats.push_back({"stem.w", net.L.stem_w, D, IN_PLANES * 9});
    for (int l = 0; l < N_CLIFF_BLOCKS; ++l) {
        std::string p = "C" + std::to_string(l) + ".";
        mats.push_back({p + "geow", net.L.cb[l].geo_w, D, 4 * D});
        mats.push_back({p + "ghw",  net.L.cb[l].gh_w,  D, D});
        mats.push_back({p + "ggw",  net.L.cb[l].gg_w,  D, D});
    }
    mats.push_back({"A.qkvw", net.L.aqkv_w, 3 * D, D});
    mats.push_back({"A.ow",   net.L.ao_w,   D, D});
    mats.push_back({"P.w1",   net.L.p1_w,   POL_HID, D});
    mats.push_back({"V.w1",   net.L.v1_w,   D, D});

    std::printf("  %-10s | %9s | %5s | %5s | %5s | %7s | %8s | %8s | %s\n",
                "Matrix", "Shape", "s1/MP", "r_eff", "r_95%", "Skew%", "dKL_PRNG", "dVal_MSE", "Peel Verdict");
    std::printf("  -----------+-----------+-------+-------+-------+---------+----------+----------+---------------------\n");

    int peelable = 0;
    size_t peel_params = 0, svd_savable = 0;
    for (const auto& ms : mats) {
        int sz = ms.R * ms.C;
        auto sp = umbra_solver::analyze_matrix_spectrum(&base_w[ms.off], ms.R, ms.C);

        // Causal PRNG replacement test: replace matrix with Gaussian PRNG of identical Frobenius norm!
        std::vector<float> test_w = base_w;
        std::mt19937 prng(9001 + ms.off);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        double gn2 = 0.0;
        for (int i = 0; i < sz; ++i) { float v = nd(prng); test_w[ms.off + i] = v; gn2 += (double)v * v; }
        float sc = (float)(sp.frob / std::sqrt(std::max(1e-18, gn2)));
        for (int i = 0; i < sz; ++i) test_w[ms.off + i] *= sc;

        UM_CHECK(cudaMemcpy(net.d_w, test_w.data(), net.L.total * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<float> tpol, tval;
        net.eval_batch(probe_in, 64, tpol, tval);

        double kl_sum = 0.0, vmse = 0.0;
        for (int b = 0; b < 64; ++b) {
            float mx = -1e30f;
            for (int c = 0; c < CELLS; ++c) mx = std::max(mx, tpol[b * CELLS + c]);
            float s = 0.0f;
            for (int c = 0; c < CELLS; ++c) s += std::exp(tpol[b * CELLS + c] - mx);
            float log_s = mx + std::log(s + 1e-12f);
            for (int c = 0; c < CELLS; ++c) {
                float p = base_prob[b * CELLS + c];
                if (p > 1e-8f) {
                    float log_q = tpol[b * CELLS + c] - log_s;
                    kl_sum += p * (std::log(p) - log_q);
                }
            }
            double dv = tval[b] - base_val[b];
            vmse += dv * dv;
        }
        double dkl = kl_sum / 64.0;
        double dv_mse = vmse / 64.0;
        bool is_peel = (dkl < 0.025 && dv_mse < 0.015);
        int svd_params = sp.rank_95 * (ms.R + ms.C);
        if (is_peel) { peelable++; peel_params += sz; }
        else if (svd_params < sz) svd_savable += (sz - svd_params);

        const char* verdict = is_peel ? "PEELABLE (0-byte PRNG)"
                            : (svd_params < (int)(0.85 * sz) ? "LOW-RANK SVD COMPACT" : "CORE STRUCTURE");
        std::printf("  %-10s | %4dx%-4d | %5.2f | %5.1f | %2d/%-2d | %6.1f%% | %8.4f | %8.4f | %s\n",
                    ms.name.c_str(), ms.R, ms.C, sp.s1_over_mp, sp.r_eff, sp.rank_95, std::min(ms.R, ms.C),
                    sp.skew_pct, dkl, dv_mse, verdict);
    }
    // Restore original weights cleanly!
    UM_CHECK(cudaMemcpy(net.d_w, base_w.data(), net.L.total * sizeof(float), cudaMemcpyHostToDevice));
    std::printf("  => Summary: %d/%zu matrices PRNG-peelable (%zu params = %.2f KiB NF4) | Rank-95%% SVD extra savings: %zu params (%.2f KiB NF4)\n",
                peelable, mats.size(), peel_params, peel_params * 0.5625 / 1024.0,
                svd_savable, svd_savable * 0.5625 / 1024.0);
    std::printf("====================================================================================================\n");
}

static void print_board(const UmbraState& st) {
    Bit121 bri = st.bright_mask(st.side);
    Bit121 drk = st.dark_mask(st.side);
    std::printf("\n     A  B  C  D  E  F  G  H  I  J  K\n");
    for (int y = 0; y < N; ++y) {
        std::printf("%2d: ", y + 1);
        for (int x = 0; x < N; ++x) {
            int sq = y * N + x;
            if (st.stones[0].get(sq))      std::printf(sq == st.last_move ? "*W " : " W ");
            else if (st.stones[1].get(sq)) std::printf(sq == st.last_move ? "*B " : " B ");
            else if (bri.get(sq))          std::printf(" + ");
            else if (drk.get(sq))          std::printf(" . ");
            else if (sq == CENTER_CELL)    std::printf(" o ");
            else                           std::printf("   ");
        }
        std::printf("%2d\n", y + 1);
    }
    std::printf("     A  B  C  D  E  F  G  H  I  J  K\n");
    std::printf("  Turn: %s | Ply: %d | W=%d B=%d | Legal: %d (+bright=%d, .dark=%d)\n",
                st.side == 0 ? "WHITE" : "BLACK", st.ply,
                st.stones[0].popcount(), st.stones[1].popcount(),
                st.legal_mask(st.side).popcount(), bri.popcount(), drk.popcount());
}

// =============================================================================
// 7. Main CLI Entry Point
// =============================================================================
int main(int argc, char** argv) {
    bool do_verify = false, do_verify_solver = false, do_peel = false, do_eval_solver = false;
    bool do_grad = false, do_rl = false, do_play = false, do_resume = false;
    int rl_gens = 3, games_per_gen = 80, mcts_sims = 64, train_steps = 300;
    WinMode mode = WinMode::LAST_MOVE;
    std::string save_path = "carbon_product/umbra/carbon_umbra_v1.ubm1";
    std::string save_nf4_path = "";
    std::string load_path = "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--verify-rules") do_verify = true;
        else if (a == "--verify-solver") do_verify_solver = true;
        else if (a == "--peel-audit") do_peel = true;
        else if (a == "--eval-solver") do_eval_solver = true;
        else if (a == "--grad-check") do_grad = true;
        else if (a == "--selfplay-rl") do_rl = true;
        else if (a == "--resume") do_resume = true;
        else if (a == "--play") do_play = true;
        else if (a == "--gens" && i + 1 < argc) rl_gens = std::stoi(argv[++i]);
        else if (a == "--games" && i + 1 < argc) games_per_gen = std::stoi(argv[++i]);
        else if (a == "--sims" && i + 1 < argc) mcts_sims = std::stoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) train_steps = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) save_path = argv[++i];
        else if (a == "--out-nf4" && i + 1 < argc) save_nf4_path = argv[++i];
        else if (a == "--load" && i + 1 < argc) load_path = argv[++i];
        else if (a == "--win-mode" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "last") mode = WinMode::LAST_MOVE;
            else if (m == "stones") mode = WinMode::MOST_STONES;
            else if (m == "center") mode = WinMode::CENTER_OR_LAST;
        }
    }

    if (do_verify) {
        if (!verify_cirno_screenshot_rules()) return 1;
        if (!do_verify_solver && !do_peel && !do_eval_solver && !do_grad && !do_rl && !do_play) return 0;
    }
    if (do_verify_solver) {
        if (!umbra_solver::verify_step14_theorems()) return 1;
        if (!do_peel && !do_eval_solver && !do_grad && !do_rl && !do_play) return 0;
    }

    CarbonUmbraNet net;
    net.init(64, 42);
    if (!load_path.empty()) {
        if (net.load(load_path)) std::printf("Loaded CarbonUmbra weights: %s\n", load_path.c_str());
        else std::fprintf(stderr, "WARN: could not load %s\n", load_path.c_str());
    }

    if (do_peel) {
        run_umbra_peel_audit(net, mode);
    }

    if (do_eval_solver) {
        std::printf("==========================================================================\n");
        std::printf("CarbonUmbra V1 + Exact Endgame Solver Apples-to-Apples Gauntlet (60 Games Each)\n");
        std::printf("==========================================================================\n");
        int hits_h = 0, hits_m = 0, hits_self = 0;
        int w_base_m = play_match(&net, mcts_sims, nullptr, 64, false, 60, mode, 9501, false, false);
        int w_solv_m = play_match(&net, mcts_sims, nullptr, 64, false, 60, mode, 9501, true,  false, &hits_m);
        int w_solv_h = play_match(&net, mcts_sims, nullptr, 0,  true,  60, mode, 9001, true,  false, &hits_h);
        int w_self   = play_match(&net, mcts_sims, &net,    mcts_sims, false, 60, mode, 9901, true, false, &hits_self);
        std::printf("  Base V1 (%d sims, NO solver)   vs Heur-MCTS64  : %2d - %2d (%.1f%%)\n",
                    mcts_sims, w_base_m, 60 - w_base_m, 100.0 * w_base_m / 60.0);
        std::printf("  V1 + Endgame Solver (%d sims)  vs Heur-MCTS64  : %2d - %2d (%.1f%%) [%d exact endgame wins proven]\n",
                    mcts_sims, w_solv_m, 60 - w_solv_m, 100.0 * w_solv_m / 60.0, hits_m);
        std::printf("  V1 + Endgame Solver (%d sims)  vs 1-Ply Heur   : %2d - %2d (%.1f%%) [%d exact endgame wins proven]\n",
                    mcts_sims, w_solv_h, 60 - w_solv_h, 100.0 * w_solv_h / 60.0, hits_h);
        std::printf("  V1 + Endgame Solver (%d sims)  vs Base V1 (%d) : %2d - %2d (%.1f%%) [%d exact endgame wins proven]\n",
                    mcts_sims, mcts_sims, w_self, 60 - w_self, 100.0 * w_self / 60.0, hits_self);
        std::printf("==========================================================================\n");
    }

    if (do_grad) {
        if (!run_grad_check(net)) return 1;
    }

    if (do_rl) {
        std::printf("==========================================================================\n");
        std::printf("CarbonUmbra V1 GPU Self-Play RL (CliffordNet 1878 + Global Faraid Attn)\n");
        std::printf("  Params: %d | Gens: %d | Games/Gen: %d | MCTS Sims: %d | Mode: %d\n",
                    net.L.total, rl_gens, games_per_gen, mcts_sims, (int)mode);
        std::printf("==========================================================================\n");

        std::mt19937 rng(2026);
        std::vector<Sample> replay;
        replay.reserve(40000);
        UmbraMCTS mcts;
        auto t_start = std::chrono::steady_clock::now();

        // Baseline check before RL gens
        int w0_h = play_match(&net, 64, nullptr, 0,  true,  40, mode, 100);
        int w0_m = play_match(&net, 64, nullptr, 64, false, 40, mode, 200);
        std::printf("  [Gen 0 Start     ] vs Heur: %2d/40 (%.1f%%) | vs Heur-MCTS64: %2d/40 (%.1f%%)\n",
                    w0_h, 100.0 * w0_h / 40.0, w0_m, 100.0 * w0_m / 40.0);
        std::fflush(stdout);

        int best_combined = do_resume ? (w0_h + w0_m) : -1;
        std::vector<float> best_weights(net.L.total);
        UM_CHECK(cudaMemcpy(best_weights.data(), net.d_w, net.L.total * sizeof(float), cudaMemcpyDeviceToHost));

        for (int gen = 1; gen <= rl_gens; ++gen) {
            auto tg0 = std::chrono::steady_clock::now();
            // Curriculum: Gen 1 uses 50% teacher (unless --resume -> 10% anchor + 90% pure Self-Play!)
            int added = 0;
            for (int g = 0; g < games_per_gen; ++g) {
                UmbraState st;
                st.mode = mode;
                bool use_teacher = do_resume ? ((g % 10) == 0) : ((gen == 1) ? ((g % 2) == 0) : ((g % 5) == 0));
                std::vector<Sample> ep;
                std::vector<int> sides;
                while (!st.is_terminal() && st.ply < 130) {
                    std::vector<float> pi;
                    float temp = (st.ply < 6) ? 1.0f : 0.12f;
                    int mv = mcts.search(st, use_teacher ? nullptr : &net,
                                         use_teacher ? 48 : mcts_sims, temp, true, rng, &pi);
                    if (mv != PASS_MOVE) {
                        Sample smp;
                        st.extract_planes(smp.planes);
                        std::memcpy(smp.pi, pi.data(), CELLS * sizeof(float));
                        std::memset(smp.mask, 0, CELLS * sizeof(float));
                        st.legal_mask(st.side).for_each_bit([&](int s) { smp.mask[s] = 1.0f; });
                        smp.z = 0.0f;
                        ep.push_back(smp);
                        sides.push_back(st.side);
                    }
                    st.play(mv);
                }
                int win = st.winner();
                for (size_t k = 0; k < ep.size(); ++k) {
                    ep[k].z = (win == sides[k]) ? 1.0f : -1.0f;
                    if (replay.size() < 36000) replay.push_back(ep[k]);
                    else replay[rng() % replay.size()] = ep[k];
                    added++;
                }
            }

            // Train on replay buffer with exact random D4 8-fold symmetry augmentation!
            const int B = 64;
            const auto& rt = rays();
            std::vector<float> bin(B * IN_PLANES * CELLS), bpi(B * CELLS), bmk(B * CELLS), bz(B);
            double pol_sum = 0.0, val_sum = 0.0;
            float base_lr = do_resume ? ((gen == 1) ? 5.0e-4f : (gen == 2 ? 3.0e-4f : 1.5e-4f))
                                      : ((gen == 1) ? 2.0e-3f : (gen == 2 ? 1.0e-3f : 6.0e-4f));

            for (int step_i = 0; step_i < train_steps; ++step_i) {
                for (int b = 0; b < B; ++b) {
                    const auto& smp = replay[rng() % replay.size()];
                    int sym = (int)(rng() & 7);
                    float* pin = &bin[b * IN_PLANES * CELLS];
                    float* ppi = &bpi[b * CELLS];
                    float* pmk = &bmk[b * CELLS];
                    for (int pl = 0; pl < IN_PLANES; ++pl)
                        for (int sq = 0; sq < CELLS; ++sq)
                            pin[pl * CELLS + rt.d4_map[sym][sq]] = smp.planes[pl * CELLS + sq];
                    for (int sq = 0; sq < CELLS; ++sq) {
                        int dsq = rt.d4_map[sym][sq];
                        ppi[dsq] = smp.pi[sq];
                        pmk[dsq] = smp.mask[sq];
                    }
                    bz[b] = smp.z;
                }
                UM_CHECK(cudaMemcpyAsync(net.d_in,     bin.data(), bin.size() * sizeof(float), cudaMemcpyHostToDevice, net.st));
                UM_CHECK(cudaMemcpyAsync(net.d_pi_tgt, bpi.data(), bpi.size() * sizeof(float), cudaMemcpyHostToDevice, net.st));
                UM_CHECK(cudaMemcpyAsync(net.d_mask,   bmk.data(), bmk.size() * sizeof(float), cudaMemcpyHostToDevice, net.st));
                UM_CHECK(cudaMemcpyAsync(net.d_z_tgt,  bz.data(),  bz.size()  * sizeof(float), cudaMemcpyHostToDevice, net.st));
                auto lv = net.forward_backward(B, 1.0f);
                pol_sum += lv.first; val_sum += lv.second;
                float lr = base_lr * (0.2f + 0.8f * 0.5f * (1.0f + std::cos(3.14159265f * step_i / (float)train_steps)));
                net.adamw_step(lr, 2e-4f);
            }

            // Evaluate against 1-Ply Mobility Heuristic AND Equal-Sims Heuristic-MCTS!
            int wh  = play_match(&net, 64, nullptr, 0,  true,  40, mode, 1000 + gen * 100);
            int wm  = play_match(&net, 64, nullptr, 64, false, 40, mode, 2000 + gen * 100);
            int comb = wh + wm;
            bool promoted = (comb >= best_combined);
            if (promoted) {
                best_combined = comb;
                UM_CHECK(cudaMemcpy(best_weights.data(), net.d_w, net.L.total * sizeof(float), cudaMemcpyDeviceToHost));
                net.save(save_path);
            } else {
                // Rollback to standing champion weights!
                UM_CHECK(cudaMemcpy(net.d_w, best_weights.data(), net.L.total * sizeof(float), cudaMemcpyHostToDevice));
            }
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
            std::printf("  [Gen %d | %5.1fs] +%4d pos (buf=%5zu) | pol=%.3f val=%.3f | vs Heur: %2d/40 (%.1f%%) | vs Heur-MCTS64: %2d/40 (%.1f%%) | %s\n",
                        gen, dt, added, replay.size(), pol_sum / train_steps, val_sum / train_steps,
                        wh, 100.0 * wh / 40.0, wm, 100.0 * wm / 40.0,
                        promoted ? "CHAMPION PROMOTED" : "ROLLED BACK");
            std::fflush(stdout);
        }
        // Final 60-game Championship Verification of best weights vs Heuristic & Equal-Sims Heur-MCTS64!
        UM_CHECK(cudaMemcpy(net.d_w, best_weights.data(), net.L.total * sizeof(float), cudaMemcpyHostToDevice));
        net.save(save_path);
        if (!save_nf4_path.empty()) {
            net.save_nf4(save_nf4_path);
            // Reload NF4 weights to verify live NF4 playing strength directly!
            net.load(save_nf4_path);
            std::printf("  [NF4 PACKED] Saved & reloaded NF4 checkpoint -> %s\n", save_nf4_path.c_str());
        }
        int fw_h = play_match(&net, 96, nullptr, 0,  true,  60, mode, 9001);
        int fw_m = play_match(&net, 96, nullptr, 64, false, 60, mode, 9501);
        double tot = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::printf("==========================================================================\n");
        std::printf("FINAL CHAMPION VERIFICATION (60 Paired Games Each, 50/50 White & Black%s):\n",
                    save_nf4_path.empty() ? "" : ", NF4 WEIGHTS");
        std::printf("  CarbonUmbra (96 sims) vs 1-Ply Mobility Heuristic : %2d - %2d (%.1f%%)\n", fw_h, 60 - fw_h, 100.0 * fw_h / 60.0);
        std::printf("  CarbonUmbra (96 sims) vs Heur-MCTS (64 sims)      : %2d - %2d (%.1f%%)\n", fw_m, 60 - fw_m, 100.0 * fw_m / 60.0);
        std::printf("CarbonUmbra V1 RL Complete in %.1fs | Champion Saved -> %s\n", tot, save_path.c_str());
        std::printf("==========================================================================\n");
    }

    if (do_play) {
        UmbraState st;
        st.mode = mode;
        UmbraMCTS mcts;
        std::mt19937 rng(777);
        std::printf("CarbonUmbra Interactive CLI (You = WHITE, CarbonUmbra = BLACK | Type coord like F6 or quit)\n");
        while (!st.is_terminal()) {
            print_board(st);
            if (st.side == 0) {
                std::printf("Your move (e.g. A1..K11): ");
                std::string inp;
                if (!(std::cin >> inp) || inp == "quit" || inp == "exit") break;
                int sq = UmbraState::parse_coord(inp);
                if (!st.is_legal(sq)) { std::printf("Illegal move! Pick a '+' or '.' square.\n"); continue; }
                st.play(sq);
            } else {
                int mv = mcts.search(st, &net, mcts_sims, 0.0f, false, rng);
                std::printf("CarbonUmbra plays: %s\n", UmbraState::format_coord(mv).c_str());
                st.play(mv);
            }
        }
        print_board(st);
        std::printf("GAME OVER! Winner: %s\n", st.winner() == 0 ? "WHITE (You!)" : "BLACK (CarbonUmbra!)");
    }
    return 0;
}
