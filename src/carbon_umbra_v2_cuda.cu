// =============================================================================
// CarbonUmbra V2 — Peel-to-PRNG Iso-Size (~72.7 KiB NF4) 11x11 Umbra Engine
// 100% Pure C++17 / CUDA 13.2 (0% Python | 0% PyTorch | 0% cuBLAS)
//
// Built directly from our Step-15 Causal Peel-to-PRNG Discovery on V1:
//   - Peels ALL 10 Clifford gate matrices (C0..C4 gh_w & gg_w = 40,960 params)
//     to 0-BYTE deterministic SplitMix64 Gaussian PRNG (frozen, regenerated on load)
//     while keeping channel-wise gh_b and ggr_gam learnable!
//   - Reinvests the 18 KiB freed from V1's peeled gates into HIGHER CORE CAPACITY
//     at virtually identical NF4 footprint (~72.73 KiB vs V1 72.02 KiB):
//       * 5x Zero-FFN 1878 CliffordNet Geometric Blocks (C0, C1, C2, C3, C4)
//       * 2x Interleaved Global 4-Head Faraid L2-Cosine Self-Attention Blocks
//         (A0 after C1, A1 after C4 -> 2x board-wide queen-ray broadcast!)
//       * 173,322 total effective params (+32.2% over V1) in just 132,362 stored params!
//   - Exact D4 8-Fold Symmetry + Step 14 Exact Endgame Alpha-Beta/TT Solver
//   - Built-in V1 loader for direct apples-to-apples V2 vs V1 Championship Matches!
// =============================================================================
#include "carbon_umbra_rules.h"
#include "carbon_umbra_kernels.cuh"
#include "carbon_umbra_solver.h"

#include <cuda_fp16.h>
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

static constexpr uint32_t UMBRA_V1_MAGIC     = 0x314D4255u; // "UBM1"
static constexpr uint32_t UMBRA_V1_NF4_MAGIC = 0x344E4255u; // "UBN4"
static constexpr uint32_t UMBRA_V2_MAGIC      = 0x324D4255u; // "UBM2"
static constexpr uint32_t UMBRA_V2_NF4_MAGIC  = 0x324E4255u; // "UBN2" (legacy flat)
static constexpr uint32_t UMBRA_V2_SPAN_MAGIC = 0x53324D55u; // "UM2S" (Span-Aware NF4 + FP16 1D)

static constexpr int IN_PLANES = 10;
static constexpr int POL_HID   = 32;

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

// Fast exact bias gradient accumulation kernel for frozen-PRNG linear layers (d_b[n] += sum_m dC[m, n])
__global__ void k_accum_bias_grad(const float* __restrict__ dC, float* __restrict__ db, int M, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float acc = 0.0f;
    for (int m = 0; m < M; ++m) acc += dC[(size_t)m * N + n];
    db[n] += acc;
}

// Deterministic SplitMix64 Box-Muller Gaussian PRNG (0 stored bytes for peeled gate matrices!)
static inline void fill_prng_matrix(std::vector<float>& out, int sz, uint64_t seed, float sd) {
    out.resize(sz);
    uint64_t s = seed ? seed : 0x9E3779B97F4A7C15ULL;
    auto nxt_u64 = [&]() -> uint64_t {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    auto u01 = [&]() -> double {
        return (nxt_u64() >> 11) * (1.0 / 9007199254740992.0);
    };
    for (int i = 0; i < sz; i += 2) {
        double u1 = std::max(1e-12, u01());
        double u2 = u01();
        double r = std::sqrt(-2.0 * std::log(u1)) * (double)sd;
        double th = 6.28318530717958647692 * u2;
        out[i] = (float)(r * std::cos(th));
        if (i + 1 < sz) out[i + 1] = (float)(r * std::sin(th));
    }
}

struct UmbraEvalInterface {
    virtual ~UmbraEvalInterface() = default;
    virtual void eval_batch(const std::vector<float>& h_in, int B, std::vector<float>& h_logits, std::vector<float>& h_val) = 0;
};

// =============================================================================
// 1. CarbonUmbra V2: 5x PRNG-Peeled CliffordNet + 2x Global Faraid Attention
//    Sequence: Stem -> C0 -> C1 -> A0 -> C2 -> C3 -> C4 -> A1 -> Head
// =============================================================================
struct Span {
    std::string name;
    int off, sz;
    bool decay;
};

struct CliffV2Off {
    int n1g, dw_w, dw_b, dw_lam, geo_w, geo_b, gh_b, ggr_gam; // gh_w & gg_w are 0-byte PRNG!
};

struct AttnV2Off {
    int ng, qkv_w, qkv_b, beta, o_w, o_b;
};

struct UmbraV2Layout {
    static constexpr int N_CLIFF = 5;
    static constexpr int N_ATTN  = 2;
    std::vector<Span> spans;
    int total = 0;
    int stem_w, stem_b;
    CliffV2Off cb[N_CLIFF];
    AttnV2Off  ab[N_ATTN];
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
        for (int l = 0; l < N_CLIFF; ++l) {
            std::string p = "C" + std::to_string(l) + ".";
            cb[l].n1g     = add(p + "n1g",  D,           false);
            cb[l].dw_w    = add(p + "dww",  D * 9,       true);
            cb[l].dw_b    = add(p + "dwb",  D,           false);
            cb[l].dw_lam  = add(p + "lam",  D,           false);
            cb[l].geo_w   = add(p + "geow", D * (4 * D), true);
            cb[l].geo_b   = add(p + "geob", D,           false);
            cb[l].gh_b    = add(p + "ghb",  D,           false);
            cb[l].ggr_gam = add(p + "gam",  D,           false);
        }
        for (int a = 0; a < N_ATTN; ++a) {
            std::string p = "A" + std::to_string(a) + ".";
            ab[a].ng    = add(p + "ng",   D,         false);
            ab[a].qkv_w = add(p + "qkvw", 3 * D * D, true);
            ab[a].qkv_b = add(p + "qkvb", 3 * D,     false);
            ab[a].beta  = add(p + "beta", HEADS,     false);
            ab[a].o_w   = add(p + "ow",   D * D,     true);
            ab[a].o_b   = add(p + "ob",   D,         false);
        }
        fn_g = add("F.ng", D, false);
        p1_w = add("P.w1", POL_HID * D, true);
        p1_b = add("P.b1", POL_HID, false);
        p2_w = add("P.w2", POL_HID, true);
        p2_b = add("P.b2", 1, false);
        v1_w = add("V.w1", D * D, true);
        v1_b = add("V.b1", D, false);
        v2_w = add("V.w2", D, true);
        v2_b = add("V.b2", 1, false);
    }
};

struct CarbonUmbraV2Net : public UmbraEvalInterface {
    static constexpr int N_CLIFF = UmbraV2Layout::N_CLIFF;
    static constexpr int N_ATTN  = UmbraV2Layout::N_ATTN;
    static constexpr int N_STAGES = N_CLIFF + N_ATTN; // 7 stages: C0,C1,A0,C2,C3,C4,A1

    UmbraV2Layout L;
    int max_B = 64;
    cudaStream_t st = nullptr;

    float *d_w = nullptr, *d_g = nullptr, *d_m = nullptr, *d_v = nullptr;
    uint8_t* d_decay = nullptr;
    float *d_gnorm = nullptr, *d_loss = nullptr;
    int step = 0;

    // 0-Byte Stored Deterministic PRNG Gate Matrices (40,960 free effective params!)
    float *d_prng_gh[N_CLIFF] = {};
    float *d_prng_gg[N_CLIFF] = {};

    // Input / target buffers
    float *d_in = nullptr, *d_pi_tgt = nullptr, *d_mask = nullptr, *d_z_tgt = nullptr;

    // Forward activation tape: x[0]=stem, x[1]=C0, x[2]=C1, x[3]=A0, x[4]=C2, x[5]=C3, x[6]=C4, x[7]=A1
    float *d_stem_pre = nullptr;
    float *d_x[N_STAGES + 1] = {};

    struct CliffAct {
        float *h1 = nullptr, *rs1 = nullptr, *C = nullptr, *F = nullptr, *geo = nullptr, *gate = nullptr;
    } ca[N_CLIFF] = {};

    struct AttnAct {
        float *ha = nullptr, *rsa = nullptr, *qkv = nullptr;
        float *qh = nullptr, *kh = nullptr, *vh = nullptr, *qn = nullptr, *kn = nullptr;
        float *lse = nullptr, *ay = nullptr, *ao = nullptr;
    } aa[N_ATTN] = {};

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
    float *d_tmp_md = nullptr;

    static float* alloc_f(size_t n) {
        float* p = nullptr;
        UM_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(float)));
        UM_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(float)));
        return p;
    }

    void init_prng_gates() {
        float sd = std::sqrt(1.0f / (2.0f * (float)D));
        std::vector<float> buf;
        for (int l = 0; l < N_CLIFF; ++l) {
            fill_prng_matrix(buf, D * D, 0xC0B00001ULL + (uint64_t)l * 1009ULL, sd);
            UM_CHECK(cudaMemcpy(d_prng_gh[l], buf.data(), D * D * sizeof(float), cudaMemcpyHostToDevice));
            fill_prng_matrix(buf, D * D, 0xC0B05001ULL + (uint64_t)l * 2027ULL, sd);
            UM_CHECK(cudaMemcpy(d_prng_gg[l], buf.data(), D * D * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    void init(int max_batch = 64, uint32_t seed = 42) {
        max_B = max_batch;
        L.build();
        UM_CHECK(cudaStreamCreate(&st));
        d_w = alloc_f(L.total); d_g = alloc_f(L.total);
        d_m = alloc_f(L.total); d_v = alloc_f(L.total);
        d_gnorm = alloc_f(1); d_loss = alloc_f(2);
        UM_CHECK(cudaMalloc(&d_decay, L.total));

        std::vector<uint8_t> hdec(L.total, 0);
        for (const auto& sp : L.spans)
            for (int i = 0; i < sp.sz; ++i) hdec[sp.off + i] = sp.decay ? 1 : 0;
        UM_CHECK(cudaMemcpy(d_decay, hdec.data(), L.total, cudaMemcpyHostToDevice));

        for (int l = 0; l < N_CLIFF; ++l) {
            d_prng_gh[l] = alloc_f(D * D);
            d_prng_gg[l] = alloc_f(D * D);
        }
        init_prng_gates();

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
        for (int l = 0; l < N_CLIFF; ++l) {
            fill_c(L.cb[l].n1g, D, 1.0f);
            fill_n(L.cb[l].dw_w, D * 9, std::sqrt(1.0f / 9.0f));
            fill_c(L.cb[l].dw_lam, D, 0.5f);
            fill_n(L.cb[l].geo_w, D * 4 * D, std::sqrt(1.0f / (4.0f * D)) * 0.45f);
            fill_c(L.cb[l].ggr_gam, D, 0.30f);
        }
        for (int a = 0; a < N_ATTN; ++a) {
            fill_c(L.ab[a].ng, D, 1.0f);
            fill_n(L.ab[a].qkv_w, 3 * D * D, std::sqrt(1.0f / (float)D));
            fill_c(L.ab[a].beta, HEADS, -1.0f);
            fill_n(L.ab[a].o_w, D * D, std::sqrt(1.0f / (float)D) * 0.45f);
        }
        fill_c(L.fn_g, D, 1.0f);
        fill_n(L.p1_w, POL_HID * D, std::sqrt(2.0f / (float)D));
        fill_n(L.p2_w, POL_HID, 0.05f);
        fill_n(L.v1_w, D * D, std::sqrt(2.0f / (float)D));
        fill_n(L.v2_w, D, 0.05f);
        UM_CHECK(cudaMemcpy(d_w, hw.data(), L.total * sizeof(float), cudaMemcpyHostToDevice));

        size_t BM = (size_t)max_B * CELLS;
        d_in     = alloc_f((size_t)max_B * IN_PLANES * CELLS);
        d_pi_tgt = alloc_f(BM); d_mask = alloc_f(BM); d_z_tgt = alloc_f(max_B);
        d_stem_pre = alloc_f(BM * D);
        for (int i = 0; i <= N_STAGES; ++i) d_x[i] = alloc_f(BM * D);
        for (int l = 0; l < N_CLIFF; ++l) {
            ca[l].h1 = alloc_f(BM * D); ca[l].rs1 = alloc_f(BM); ca[l].C = alloc_f(BM * D);
            ca[l].F  = alloc_f(BM * 4 * D); ca[l].geo = alloc_f(BM * D); ca[l].gate = alloc_f(BM * D);
        }
        for (int a = 0; a < N_ATTN; ++a) {
            aa[a].ha  = alloc_f(BM * D); aa[a].rsa = alloc_f(BM); aa[a].qkv = alloc_f(BM * 3 * D);
            aa[a].qh  = alloc_f(BM * D); aa[a].kh  = alloc_f(BM * D); aa[a].vh = alloc_f(BM * D);
            aa[a].qn  = alloc_f(BM * HEADS); aa[a].kn = alloc_f(BM * HEADS); aa[a].lse = alloc_f(BM * HEADS);
            aa[a].ay  = alloc_f(BM * D); aa[a].ao  = alloc_f(BM * D);
        }
        d_xf = alloc_f(BM * D); d_rsf = alloc_f(BM);
        d_p1_pre = alloc_f(BM * POL_HID); d_p1_act = alloc_f(BM * POL_HID); d_logits = alloc_f(BM);
        d_vpool = alloc_f((size_t)max_B * D);
        d_v1_pre = alloc_f((size_t)max_B * D); d_v1_act = alloc_f((size_t)max_B * D); d_vraw = alloc_f(max_B);

        d_dlogits = alloc_f(BM); d_dvraw = alloc_f(max_B);
        d_dp1_act = alloc_f(BM * POL_HID); d_dp1_pre = alloc_f(BM * POL_HID);
        d_dv1_act = alloc_f((size_t)max_B * D); d_dv1_pre = alloc_f((size_t)max_B * D); d_dvpool = alloc_f((size_t)max_B * D);
        d_dxf = alloc_f(BM * D); d_dx_cur = alloc_f(BM * D); d_dx_prev = alloc_f(BM * D);
        d_day = alloc_f(BM * D); d_dqh = alloc_f(BM * D); d_dkh = alloc_f(BM * D); d_dvh = alloc_f(BM * D);
        d_Darr = alloc_f(BM * HEADS); d_dqkv = alloc_f(BM * 3 * D); d_dha = alloc_f(BM * D);
        d_dh1 = alloc_f(BM * D); d_dh1_tmp = alloc_f(BM * D); d_dC = alloc_f(BM * D);
        d_dF = alloc_f(BM * 4 * D); d_dgeo = alloc_f(BM * D); d_dgate = alloc_f(BM * D);
        d_tmp_md = alloc_f(BM * D);
    }

    inline void cliff_fwd(int l, int x_in_idx, int x_out_idx, int B) {
        int M = B * CELLS, MD = M * D;
        const auto& c = L.cb[l];
        auto& a = ca[l];
        k_rmsnorm_fwd<<<M, D, 0, st>>>(d_x[x_in_idx], d_w + c.n1g, a.h1, a.rs1, M);
        k_dwdiff3x3_fwd<<<(MD + 255) / 256, 256, 0, st>>>(a.h1, d_w + c.dw_w, d_w + c.dw_b, d_w + c.dw_lam, a.C, B);
        k_clifford_roll_fwd<<<(MD + 255) / 256, 256, 0, st>>>(a.h1, a.C, a.F, M);
        linear_fwd(a.F, d_w + c.geo_w, d_w + c.geo_b, a.geo, M, D, 4 * D, st);
        // Frozen 0-byte PRNG gate matrices + learnable bias gh_b!
        linear_fwd(a.h1,  d_prng_gh[l], d_w + c.gh_b, a.gate,   M, D, D, st);
        linear_fwd(a.geo, d_prng_gg[l], nullptr,      d_tmp_md, M, D, D, st);
        k_add_inplace<<<(MD + 255) / 256, 256, 0, st>>>(a.gate, d_tmp_md, MD);
        k_ggr_fwd<<<(MD + 255) / 256, 256, 0, st>>>(d_x[x_in_idx], a.h1, a.geo, a.gate, d_w + c.ggr_gam, d_x[x_out_idx], M);
    }

    inline void attn_fwd(int ai, int x_in_idx, int x_out_idx, int B) {
        int M = B * CELLS, MD = M * D;
        const auto& ab = L.ab[ai];
        auto& a = aa[ai];
        k_rmsnorm_fwd<<<M, D, 0, st>>>(d_x[x_in_idx], d_w + ab.ng, a.ha, a.rsa, M);
        linear_fwd(a.ha, d_w + ab.qkv_w, d_w + ab.qkv_b, a.qkv, M, 3 * D, D, st);
        k_global_qknorm_fwd<<<M * HEADS, HD, 0, st>>>(a.qkv, a.qh, a.kh, a.vh, a.qn, a.kn, B);
        k_global_attn_fwd<<<dim3(B * HEADS, CELLS), HD, 0, st>>>(a.qh, a.kh, a.vh, d_w + ab.beta, a.ay, a.lse, B);
        linear_fwd(a.ay, d_w + ab.o_w, d_w + ab.o_b, a.ao, M, D, D, st);
        UM_CHECK(cudaMemcpyAsync(d_x[x_out_idx], d_x[x_in_idx], MD * sizeof(float), cudaMemcpyDeviceToDevice, st));
        k_add_inplace<<<(MD + 255) / 256, 256, 0, st>>>(d_x[x_out_idx], a.ao, MD);
    }

    inline void cliff_bwd(int l, int x_in_idx, int B) {
        int M = B * CELLS, MD = M * D;
        const auto& c = L.cb[l];
        const auto& a = ca[l];
        UM_CHECK(cudaMemsetAsync(d_dh1, 0, MD * sizeof(float), st));
        k_ggr_bwd<<<(MD + 255) / 256, 256, 0, st>>>(
            a.h1, a.geo, a.gate, d_w + c.ggr_gam, d_dx_cur,
            d_dx_prev, d_dh1, d_dgeo, d_dgate, d_g + c.ggr_gam, M);
        // Exact backprop through frozen 0-byte PRNG gate weights + learnable gh_b!
        linear_bwd(d_dgate, a.h1,  d_prng_gh[l], d_dh1,  nullptr, nullptr, M, D, D, true, st);
        k_accum_bias_grad<<<(D + 255) / 256, 256, 0, st>>>(d_dgate, d_g + c.gh_b, M, D);
        linear_bwd(d_dgate, a.geo, d_prng_gg[l], d_dgeo, nullptr, nullptr, M, D, D, true, st);
        linear_bwd(d_dgeo,  a.F,   d_w + c.geo_w, d_dF, d_g + c.geo_w, d_g + c.geo_b, M, D, 4 * D, false, st);
        k_clifford_roll_bwd<<<(MD + 255) / 256, 256, 0, st>>>(a.h1, a.C, d_dF, d_dh1_tmp, d_dC, M);
        k_add_inplace<<<(MD + 255) / 256, 256, 0, st>>>(d_dh1, d_dh1_tmp, MD);
        k_dwdiff3x3_bwd<<<(MD + 255) / 256, 256, 0, st>>>(
            a.h1, d_w + c.dw_w, d_w + c.dw_lam, d_dC, d_dh1,
            d_g + c.dw_w, d_g + c.dw_b, d_g + c.dw_lam, B);
        k_rmsnorm_bwd<<<M, D, 0, st>>>(d_x[x_in_idx], d_w + c.n1g, a.rs1, d_dh1, d_dx_prev, d_g + c.n1g, M, true);
        std::swap(d_dx_cur, d_dx_prev);
    }

    inline void attn_bwd(int ai, int x_in_idx, int B) {
        int M = B * CELLS, MD = M * D;
        const auto& ab = L.ab[ai];
        const auto& a = aa[ai];
        UM_CHECK(cudaMemcpyAsync(d_dx_prev, d_dx_cur, MD * sizeof(float), cudaMemcpyDeviceToDevice, st));
        linear_bwd(d_dx_cur, a.ay, d_w + ab.o_w, d_day, d_g + ab.o_w, d_g + ab.o_b, M, D, D, false, st);
        k_global_attn_bwd_dq<<<dim3(B * HEADS, CELLS), HD, 0, st>>>(
            a.qh, a.kh, a.vh, a.ay, d_day, a.lse, d_w + ab.beta, d_dqh, d_Darr, d_g + ab.beta, B);
        k_global_attn_bwd_dkv<<<dim3(B * HEADS, CELLS), HD, 0, st>>>(
            a.qh, a.kh, a.vh, d_day, a.lse, d_Darr, d_w + ab.beta, d_dkh, d_dvh, B);
        k_global_qknorm_bwd<<<M * HEADS, HD, 0, st>>>(a.qh, a.kh, a.qn, a.kn, d_dqh, d_dkh, d_dvh, d_dqkv, B);
        linear_bwd(d_dqkv, a.ha, d_w + ab.qkv_w, d_dha, d_g + ab.qkv_w, d_g + ab.qkv_b, M, 3 * D, D, false, st);
        k_rmsnorm_bwd<<<M, D, 0, st>>>(d_x[x_in_idx], d_w + ab.ng, a.rsa, d_dha, d_dx_prev, d_g + ab.ng, M, true);
        std::swap(d_dx_cur, d_dx_prev);
    }

    void forward(int B) {
        int M = B * CELLS, MD = M * D;
        k_stem3x3_fwd<<<(MD + 255) / 256, 256, 0, st>>>(d_in, d_w + L.stem_w, d_w + L.stem_b, d_stem_pre, d_x[0], B, IN_PLANES);

        // Interleaved Architecture: C0 -> C1 -> A0 -> C2 -> C3 -> C4 -> A1
        cliff_fwd(0, 0, 1, B);
        cliff_fwd(1, 1, 2, B);
        attn_fwd (0, 2, 3, B);
        cliff_fwd(2, 3, 4, B);
        cliff_fwd(3, 4, 5, B);
        cliff_fwd(4, 5, 6, B);
        attn_fwd (1, 6, 7, B);

        k_rmsnorm_fwd<<<M, D, 0, st>>>(d_x[7], d_w + L.fn_g, d_xf, d_rsf, M);
        linear_fwd(d_xf, d_w + L.p1_w, d_w + L.p1_b, d_p1_pre, M, POL_HID, D, st);
        k_silu_fwd<<<(M * POL_HID + 255) / 256, 256, 0, st>>>(d_p1_pre, d_p1_act, M * POL_HID);
        linear_fwd(d_p1_act, d_w + L.p2_w, d_w + L.p2_b, d_logits, M, 1, POL_HID, st);

        k_pool_mean_fwd<<<(B * D + 255) / 256, 256, 0, st>>>(d_xf, d_vpool, B);
        linear_fwd(d_vpool, d_w + L.v1_w, d_w + L.v1_b, d_v1_pre, B, D, D, st);
        k_silu_fwd<<<(B * D + 255) / 256, 256, 0, st>>>(d_v1_pre, d_v1_act, B * D);
        linear_fwd(d_v1_act, d_w + L.v2_w, d_w + L.v2_b, d_vraw, B, 1, D, st);
    }

    std::pair<float, float> forward_backward(int B, float val_w = 1.0f) {
        int M = B * CELLS, MD = M * D;
        UM_CHECK(cudaMemsetAsync(d_g, 0, L.total * sizeof(float), st));
        UM_CHECK(cudaMemsetAsync(d_loss, 0, 2 * sizeof(float), st));

        forward(B);
        k_pv_loss_bwd<<<B, 1, 0, st>>>(d_logits, d_vraw, d_pi_tgt, d_mask, d_z_tgt, d_dlogits, d_dvraw, d_loss, B, val_w);

        linear_bwd(d_dlogits, d_p1_act, d_w + L.p2_w, d_dp1_act, d_g + L.p2_w, d_g + L.p2_b, M, 1, POL_HID, false, st);
        k_silu_bwd<<<(M * POL_HID + 255) / 256, 256, 0, st>>>(d_p1_pre, d_dp1_act, d_dp1_pre, M * POL_HID);
        linear_bwd(d_dp1_pre, d_xf, d_w + L.p1_w, d_dxf, d_g + L.p1_w, d_g + L.p1_b, M, POL_HID, D, false, st);

        linear_bwd(d_dvraw, d_v1_act, d_w + L.v2_w, d_dv1_act, d_g + L.v2_w, d_g + L.v2_b, B, 1, D, false, st);
        k_silu_bwd<<<(B * D + 255) / 256, 256, 0, st>>>(d_v1_pre, d_dv1_act, d_dv1_pre, B * D);
        linear_bwd(d_dv1_pre, d_vpool, d_w + L.v1_w, d_dvpool, d_g + L.v1_w, d_g + L.v1_b, B, D, D, false, st);
        k_pool_mean_bwd<<<(MD + 255) / 256, 256, 0, st>>>(d_dvpool, d_dxf, B);

        k_rmsnorm_bwd<<<M, D, 0, st>>>(d_x[7], d_w + L.fn_g, d_rsf, d_dxf, d_dx_cur, d_g + L.fn_g, M, false);

        // Reverse stages: A1 -> C4 -> C3 -> C2 -> A0 -> C1 -> C0
        attn_bwd (1, 6, B);
        cliff_bwd(4, 5, B);
        cliff_bwd(3, 4, B);
        cliff_bwd(2, 3, B);
        attn_bwd (0, 2, B);
        cliff_bwd(1, 1, B);
        cliff_bwd(0, 0, B);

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

    void eval_batch(const std::vector<float>& h_in, int B, std::vector<float>& h_logits, std::vector<float>& h_val) override {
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
        uint32_t hdr[2] = {UMBRA_V2_MAGIC, (uint32_t)L.total};
        f.write((const char*)hdr, sizeof(hdr));
        f.write((const char*)hw.data(), hw.size() * sizeof(float));
        return true;
    }

    size_t save_span_nf4(const std::string& path, uint32_t blk_sz = 32) const {
        std::vector<float> hw(L.total);
        UM_CHECK(cudaMemcpy(hw.data(), d_w, L.total * sizeof(float), cudaMemcpyDeviceToHost));
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) return 0;
        uint32_t hdr[3] = {UMBRA_V2_SPAN_MAGIC, (uint32_t)L.total, blk_sz};
        f.write((const char*)hdr, sizeof(hdr));
        size_t bytes = sizeof(hdr);
        std::vector<uint8_t> packed((blk_sz + 1) / 2);
        for (const auto& sp : L.spans) {
            if (sp.sz < 256) {
                // Keep all 1D norms, beta, gam, lam, biases, and tiny heads in exact FP16!
                for (int i = 0; i < sp.sz; ++i) {
                    __half h = __float2half(hw[sp.off + i]);
                    f.write((const char*)&h, sizeof(__half));
                }
                bytes += (size_t)sp.sz * sizeof(__half);
            } else {
                // Per-span aligned NF4 with FP16 absmax (zero cross-tensor quantization contamination!)
                for (int off = 0; off < sp.sz; off += (int)blk_sz) {
                    int n = std::min((int)blk_sz, sp.sz - off);
                    float amax = 1e-8f;
                    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(hw[sp.off + off + i]));
                    __half h_amax = __float2half(amax);
                    float eff_amax = std::max(1e-7f, __half2float(h_amax));
                    f.write((const char*)&h_amax, sizeof(__half));
                    std::fill(packed.begin(), packed.end(), 0);
                    float inv = 1.0f / eff_amax;
                    for (int i = 0; i < n; ++i) {
                        uint8_t q = nf4_quant(hw[sp.off + off + i] * inv);
                        if ((i & 1) == 0) packed[i >> 1] |= q;
                        else              packed[i >> 1] |= (uint8_t)(q << 4);
                    }
                    int nb = (n + 1) / 2;
                    f.write((const char*)packed.data(), nb);
                    bytes += sizeof(__half) + (size_t)nb;
                }
            }
        }
        return bytes;
    }

    bool save_nf4(const std::string& path, uint32_t blk_sz = 32) const {
        return save_span_nf4(path, blk_sz) > 0;
    }

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[2] = {};
        f.read((char*)hdr, sizeof(hdr));
        if (hdr[1] != (uint32_t)L.total) return false;
        std::vector<float> hw(L.total, 0.0f);
        if (hdr[0] == UMBRA_V2_MAGIC) {
            f.read((char*)hw.data(), hw.size() * sizeof(float));
        } else if (hdr[0] == UMBRA_V2_SPAN_MAGIC) {
            uint32_t blk_sz = 32;
            f.read((char*)&blk_sz, sizeof(blk_sz));
            std::vector<uint8_t> packed((blk_sz + 1) / 2);
            for (const auto& sp : L.spans) {
                if (sp.sz < 256) {
                    for (int i = 0; i < sp.sz; ++i) {
                        __half h;
                        f.read((char*)&h, sizeof(__half));
                        hw[sp.off + i] = __half2float(h);
                    }
                } else {
                    for (int off = 0; off < sp.sz; off += (int)blk_sz) {
                        int n = std::min((int)blk_sz, sp.sz - off);
                        __half h_amax;
                        f.read((char*)&h_amax, sizeof(__half));
                        float amax = __half2float(h_amax);
                        int nb = (n + 1) / 2;
                        f.read((char*)packed.data(), nb);
                        for (int i = 0; i < n; ++i) {
                            uint8_t q = ((i & 1) == 0) ? (packed[i >> 1] & 0x0Fu) : ((packed[i >> 1] >> 4) & 0x0Fu);
                            hw[sp.off + off + i] = amax * NF4_LUT[q];
                        }
                    }
                }
            }
        } else if (hdr[0] == UMBRA_V2_NF4_MAGIC) {
            uint32_t blk_sz = 64;
            f.read((char*)&blk_sz, sizeof(blk_sz));
            for (int off = 0; off < L.total; off += (int)blk_sz) {
                int n = std::min((int)blk_sz, L.total - off);
                float amax = 0.0f;
                f.read((char*)&amax, sizeof(float));
                uint8_t packed[32] = {};
                f.read((char*)packed, (n + 1) / 2);
                for (int i = 0; i < n; ++i) {
                    uint8_t q = ((i & 1) == 0) ? (packed[i >> 1] & 0x0Fu) : ((packed[i >> 1] >> 4) & 0x0Fu);
                    hw[off + i] = amax * NF4_LUT[q];
                }
            }
        } else return false;
        UM_CHECK(cudaMemcpy(d_w, hw.data(), L.total * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }
};

// =============================================================================
// 2. Minimal V1 Inference Wrapper (for Direct Head-to-Head V2 vs V1 Benchmarks!)
// =============================================================================
struct CarbonUmbraV1Infer : public UmbraEvalInterface {
    static constexpr int N_CLIFF = 4;
    struct CliffOff { int n1g, dw_w, dw_b, dw_lam, geo_w, geo_b, gh_w, gh_b, gg_w, ggr_gam; };
    int total = 0, stem_w, stem_b, an_g, aqkv_w, aqkv_b, abeta, ao_w, ao_b;
    int fn_g, p1_w, p1_b, p2_w, p2_b, v1_w, v1_b, v2_w, v2_b;
    CliffOff cb[N_CLIFF];
    cudaStream_t st = nullptr;
    float *d_w = nullptr, *d_in = nullptr, *d_stem_pre = nullptr;
    float *d_x[N_CLIFF + 2] = {};
    float *d_h1 = nullptr, *d_rs = nullptr, *d_C = nullptr, *d_F = nullptr, *d_geo = nullptr, *d_gate = nullptr;
    float *d_qkv = nullptr, *d_qh = nullptr, *d_kh = nullptr, *d_vh = nullptr, *d_qn = nullptr, *d_kn = nullptr, *d_lse = nullptr, *d_ay = nullptr, *d_ao = nullptr;
    float *d_xf = nullptr, *d_p1_pre = nullptr, *d_p1_act = nullptr, *d_logits = nullptr;
    float *d_vpool = nullptr, *d_v1_pre = nullptr, *d_v1_act = nullptr, *d_vraw = nullptr;

    int add(int sz) { int o = total; total += sz; return o; }
    static float* af(size_t n) { float* p = nullptr; UM_CHECK(cudaMalloc(&p, n * sizeof(float))); return p; }

    bool load_v1(const std::string& path) {
        total = 0;
        stem_w = add(D * IN_PLANES * 9); stem_b = add(D);
        for (int l = 0; l < N_CLIFF; ++l) {
            cb[l].n1g = add(D); cb[l].dw_w = add(D * 9); cb[l].dw_b = add(D); cb[l].dw_lam = add(D);
            cb[l].geo_w = add(D * 4 * D); cb[l].geo_b = add(D);
            cb[l].gh_w = add(D * D); cb[l].gh_b = add(D); cb[l].gg_w = add(D * D); cb[l].ggr_gam = add(D);
        }
        an_g = add(D); aqkv_w = add(3 * D * D); aqkv_b = add(3 * D); abeta = add(HEADS); ao_w = add(D * D); ao_b = add(D);
        fn_g = add(D); p1_w = add(POL_HID * D); p1_b = add(POL_HID); p2_w = add(POL_HID); p2_b = add(1);
        v1_w = add(D * D); v1_b = add(D); v2_w = add(D); v2_b = add(1);

        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[2] = {}; f.read((char*)hdr, sizeof(hdr));
        if (hdr[1] != (uint32_t)total) return false;
        std::vector<float> hw(total, 0.0f);
        if (hdr[0] == UMBRA_V1_MAGIC) {
            f.read((char*)hw.data(), hw.size() * sizeof(float));
        } else if (hdr[0] == UMBRA_V1_NF4_MAGIC) {
            uint32_t blk_sz = 64; f.read((char*)&blk_sz, sizeof(blk_sz));
            for (int off = 0; off < total; off += (int)blk_sz) {
                int n = std::min((int)blk_sz, total - off);
                float amax = 0.0f; f.read((char*)&amax, sizeof(float));
                uint8_t packed[32] = {}; f.read((char*)packed, (n + 1) / 2);
                for (int i = 0; i < n; ++i) {
                    uint8_t q = ((i & 1) == 0) ? (packed[i >> 1] & 0x0Fu) : ((packed[i >> 1] >> 4) & 0x0Fu);
                    hw[off + i] = amax * NF4_LUT[q];
                }
            }
        } else return false;

        UM_CHECK(cudaStreamCreate(&st));
        d_w = af(total);
        UM_CHECK(cudaMemcpy(d_w, hw.data(), total * sizeof(float), cudaMemcpyHostToDevice));
        size_t M = CELLS;
        d_in = af(IN_PLANES * M); d_stem_pre = af(M * D);
        for (int i = 0; i <= N_CLIFF + 1; ++i) d_x[i] = af(M * D);
        d_h1 = af(M * D); d_rs = af(M); d_C = af(M * D); d_F = af(M * 4 * D); d_geo = af(M * D); d_gate = af(M * D);
        d_qkv = af(M * 3 * D); d_qh = af(M * D); d_kh = af(M * D); d_vh = af(M * D);
        d_qn = af(M * HEADS); d_kn = af(M * HEADS); d_lse = af(M * HEADS); d_ay = af(M * D); d_ao = af(M * D);
        d_xf = af(M * D); d_p1_pre = af(M * POL_HID); d_p1_act = af(M * POL_HID); d_logits = af(M);
        d_vpool = af(D); d_v1_pre = af(D); d_v1_act = af(D); d_vraw = af(1);
        return true;
    }

    void eval_batch(const std::vector<float>& h_in, int B, std::vector<float>& h_logits, std::vector<float>& h_val) override {
        // Supports B=1 fast MCTS inference
        int M = B * CELLS, MD = M * D;
        UM_CHECK(cudaMemcpyAsync(d_in, h_in.data(), (size_t)B * IN_PLANES * CELLS * sizeof(float), cudaMemcpyHostToDevice, st));
        k_stem3x3_fwd<<<(MD + 255) / 256, 256, 0, st>>>(d_in, d_w + stem_w, d_w + stem_b, d_stem_pre, d_x[0], B, IN_PLANES);
        for (int l = 0; l < N_CLIFF; ++l) {
            const auto& c = cb[l];
            k_rmsnorm_fwd<<<M, D, 0, st>>>(d_x[l], d_w + c.n1g, d_h1, d_rs, M);
            k_dwdiff3x3_fwd<<<(MD + 255) / 256, 256, 0, st>>>(d_h1, d_w + c.dw_w, d_w + c.dw_b, d_w + c.dw_lam, d_C, B);
            k_clifford_roll_fwd<<<(MD + 255) / 256, 256, 0, st>>>(d_h1, d_C, d_F, M);
            linear_fwd(d_F, d_w + c.geo_w, d_w + c.geo_b, d_geo, M, D, 4 * D, st);
            linear_fwd(d_h1, d_w + c.gh_w, d_w + c.gh_b, d_gate, M, D, D, st);
            linear_fwd(d_geo, d_w + c.gg_w, nullptr, d_ao, M, D, D, st);
            k_add_inplace<<<(MD + 255) / 256, 256, 0, st>>>(d_gate, d_ao, MD);
            k_ggr_fwd<<<(MD + 255) / 256, 256, 0, st>>>(d_x[l], d_h1, d_geo, d_gate, d_w + c.ggr_gam, d_x[l + 1], M);
        }
        k_rmsnorm_fwd<<<M, D, 0, st>>>(d_x[N_CLIFF], d_w + an_g, d_h1, d_rs, M);
        linear_fwd(d_h1, d_w + aqkv_w, d_w + aqkv_b, d_qkv, M, 3 * D, D, st);
        k_global_qknorm_fwd<<<M * HEADS, HD, 0, st>>>(d_qkv, d_qh, d_kh, d_vh, d_qn, d_kn, B);
        k_global_attn_fwd<<<dim3(B * HEADS, CELLS), HD, 0, st>>>(d_qh, d_kh, d_vh, d_w + abeta, d_ay, d_lse, B);
        linear_fwd(d_ay, d_w + ao_w, d_w + ao_b, d_ao, M, D, D, st);
        UM_CHECK(cudaMemcpyAsync(d_x[N_CLIFF + 1], d_x[N_CLIFF], MD * sizeof(float), cudaMemcpyDeviceToDevice, st));
        k_add_inplace<<<(MD + 255) / 256, 256, 0, st>>>(d_x[N_CLIFF + 1], d_ao, MD);
        k_rmsnorm_fwd<<<M, D, 0, st>>>(d_x[N_CLIFF + 1], d_w + fn_g, d_xf, d_rs, M);
        linear_fwd(d_xf, d_w + p1_w, d_w + p1_b, d_p1_pre, M, POL_HID, D, st);
        k_silu_fwd<<<(M * POL_HID + 255) / 256, 256, 0, st>>>(d_p1_pre, d_p1_act, M * POL_HID);
        linear_fwd(d_p1_act, d_w + p2_w, d_w + p2_b, d_logits, M, 1, POL_HID, st);
        k_pool_mean_fwd<<<(B * D + 255) / 256, 256, 0, st>>>(d_xf, d_vpool, B);
        linear_fwd(d_vpool, d_w + v1_w, d_w + v1_b, d_v1_pre, B, D, D, st);
        k_silu_fwd<<<(B * D + 255) / 256, 256, 0, st>>>(d_v1_pre, d_v1_act, B * D);
        linear_fwd(d_v1_act, d_w + v2_w, d_w + v2_b, d_vraw, B, 1, D, st);

        h_logits.resize((size_t)B * CELLS); h_val.resize(B);
        UM_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits, (size_t)B * CELLS * sizeof(float), cudaMemcpyDeviceToHost, st));
        UM_CHECK(cudaMemcpyAsync(h_val.data(), d_vraw, (size_t)B * sizeof(float), cudaMemcpyDeviceToHost, st));
        UM_CHECK(cudaStreamSynchronize(st));
        for (int i = 0; i < B; ++i) h_val[i] = std::tanh(h_val[i]);
    }
};

// =============================================================================
// 3. Exact Analytical Gradient Audit across ALL V2 Parameter Spans!
// =============================================================================
static bool run_grad_check(CarbonUmbraV2Net& net) {
    std::printf("==========================================================================\n");
    std::printf("CarbonUmbra V2 Exact CUDA Gradient Check (PRNG-Peeled Gates + 5C + 2A)\n");
    std::printf("==========================================================================\n");
    const int B = 2;
    std::mt19937 rng(12345);
    std::vector<float> hin(B * IN_PLANES * CELLS, 0.0f), hpi(B * CELLS, 0.0f), hmk(B * CELLS, 0.0f), hz(B);
    for (int b = 0; b < B; ++b) {
        UmbraState s;
        for (int p = 0; p < 6 + b * 3; ++p) {
            int ms[CELLS]; int nm = s.get_legal_moves(ms);
            if (nm == 0) break;
            s.play(ms[rng() % nm]);
        }
        s.extract_planes(&hin[b * IN_PLANES * CELLS]);
        int ms[CELLS]; int nm = s.get_legal_moves(ms);
        for (int i = 0; i < nm; ++i) { hmk[b * CELLS + ms[i]] = 1.0f; hpi[b * CELLS + ms[i]] = 1.0f / (float)nm; }
        hz[b] = (b == 0) ? 0.7f : -0.6f;
    }
    UM_CHECK(cudaMemcpy(net.d_in,     hin.data(), hin.size() * sizeof(float), cudaMemcpyHostToDevice));
    UM_CHECK(cudaMemcpy(net.d_pi_tgt, hpi.data(), hpi.size() * sizeof(float), cudaMemcpyHostToDevice));
    UM_CHECK(cudaMemcpy(net.d_mask,   hmk.data(), hmk.size() * sizeof(float), cudaMemcpyHostToDevice));
    UM_CHECK(cudaMemcpy(net.d_z_tgt,  hz.data(),  hz.size()  * sizeof(float), cudaMemcpyHostToDevice));

    net.forward_backward(B, 1.0f);
    std::vector<float> hg(net.L.total), hw(net.L.total);
    UM_CHECK(cudaMemcpy(hg.data(), net.d_g, net.L.total * sizeof(float), cudaMemcpyDeviceToHost));
    UM_CHECK(cudaMemcpy(hw.data(), net.d_w, net.L.total * sizeof(float), cudaMemcpyDeviceToHost));

    auto eval_loss = [&]() -> double {
        UM_CHECK(cudaMemsetAsync(net.d_loss, 0, 2 * sizeof(float), net.st));
        net.forward(B);
        k_pv_loss_bwd<<<B, 1, 0, net.st>>>(net.d_logits, net.d_vraw, net.d_pi_tgt, net.d_mask, net.d_z_tgt,
                                           net.d_dlogits, net.d_dvraw, net.d_loss, B, 1.0f);
        float hl[2] = {};
        UM_CHECK(cudaMemcpyAsync(hl, net.d_loss, 2 * sizeof(float), cudaMemcpyDeviceToHost, net.st));
        UM_CHECK(cudaStreamSynchronize(net.st));
        return (double)hl[0] + (double)hl[1];
    };

    const float eps = 4e-3f;
    int pass = 0, total = 0;
    double max_rel = 0.0;
    for (const auto& sp : net.L.spans) {
        int idx = sp.off + (sp.sz / 3);
        float orig = hw[idx];
        float vp = orig + eps, vm = orig - eps;
        UM_CHECK(cudaMemcpy(net.d_w + idx, &vp, sizeof(float), cudaMemcpyHostToDevice));
        double lp = eval_loss();
        UM_CHECK(cudaMemcpy(net.d_w + idx, &vm, sizeof(float), cudaMemcpyHostToDevice));
        double lm = eval_loss();
        UM_CHECK(cudaMemcpy(net.d_w + idx, &orig, sizeof(float), cudaMemcpyHostToDevice));
        double num = (lp - lm) / (2.0 * eps);
        double ana = (double)hg[idx];
        double rel = std::fabs(ana - num) / std::max({1e-4, std::fabs(ana), std::fabs(num)});
        bool ok = (rel < 2e-2) || (std::fabs(ana - num) < 3e-4);
        if (ok) pass++;
        else std::printf("  FAIL %-10s: ana=%+.6f num=%+.6f rel=%.4f\n", sp.name.c_str(), ana, num, rel);
        max_rel = std::max(max_rel, rel);
        total++;
    }
    std::printf("  Stored Params: %d (+%d free 0-byte PRNG = %d effective) | NF4 Size: %.2f KiB\n",
                net.L.total, 2 * UmbraV2Layout::N_CLIFF * D * D,
                net.L.total + 2 * UmbraV2Layout::N_CLIFF * D * D,
                (12.0 + ((net.L.total + 63) / 64) * 36.0) / 1024.0);
    std::printf("  Grad-Check Summary: %d / %d spans PASS | max_rel = %.5f [%s]\n",
                pass, total, max_rel, (pass == total) ? "ALL PASS" : "CHECK");
    std::printf("==========================================================================\n");
    return pass == total;
}

// =============================================================================
// 4. Mobility Heuristic + PUCT MCTS + Step 14 Exact Endgame Solver
// =============================================================================
static inline float heuristic_eval(const UmbraState& st) {
    int w = st.winner();
    if (w >= 0) return (w == st.side) ? 1.0f : -1.0f;
    int my_leg = st.legal_mask(st.side).popcount();
    int op_leg = st.legal_mask(1 - st.side).popcount();
    int my_bri = st.bright_mask(st.side).popcount();
    int op_bri = st.bright_mask(1 - st.side).popcount();
    float mob = (float)(my_leg - op_leg) / (float)(my_leg + op_leg + 4);
    float bri = (float)(my_bri - op_bri) / (float)(my_bri + op_bri + 4);
    return std::tanh(1.6f * mob + 0.6f * bri);
}

static int heuristic_move(const UmbraState& st, std::mt19937& rng) {
    int ms[CELLS];
    int nm = st.get_legal_moves(ms);
    if (nm == 0) return PASS_MOVE;
    float best_sc = -1e9f;
    int best_m = ms[0];
    for (int i = 0; i < nm; ++i) {
        UmbraState nx = st; nx.play(ms[i]);
        float sc = -heuristic_eval(nx) + 0.005f * (float)(rng() % 100) / 100.0f;
        if (sc > best_sc) { best_sc = sc; best_m = ms[i]; }
    }
    return best_m;
}

struct MctsNode {
    int parent = -1, move = -1, n = 0;
    float w = 0.0f, prior = 0.0f;
    int first_child = -1, n_children = 0;
    bool expanded = false;
};

struct UmbraMCTS {
    std::vector<MctsNode> pool;
    float cpuct = 1.45f;
    umbra_solver::UmbraEndgameSolver endgame;
    int endgame_hits = 0;

    int search(const UmbraState& root_st, UmbraEvalInterface* net, int sims,
               float temp, bool add_noise, std::mt19937& rng,
               std::vector<float>* out_pi = nullptr, bool use_solver = true)
    {
        if (use_solver && temp <= 1e-3f && !add_noise && net != nullptr) {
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

        auto expand_and_eval = [&](int nid, const UmbraState& s, bool is_root) -> float {
            int win = s.winner();
            if (win >= 0) { pool[nid].expanded = true; return (win == s.side) ? 1.0f : -1.0f; }
            int ms[CELLS];
            int nm = s.get_legal_moves(ms);
            if (nm == 0) {
                pool[nid].first_child = (int)pool.size(); pool[nid].n_children = 1;
                MctsNode ch; ch.parent = nid; ch.move = PASS_MOVE; ch.prior = 1.0f;
                pool.push_back(ch); pool[nid].expanded = true;
                return heuristic_eval(s);
            }
            float val = 0.0f;
            std::vector<float> priors(nm, 1.0f / (float)nm);
            if (net) {
                int sym = is_root ? (int)(rng() & 7) : 0;
                const auto& rt = rays();
                std::vector<float> raw_p(IN_PLANES * CELLS), sym_p(IN_PLANES * CELLS);
                s.extract_planes(raw_p.data());
                if (sym == 0) sym_p = raw_p;
                else {
                    for (int pl = 0; pl < IN_PLANES; ++pl)
                        for (int sq = 0; sq < CELLS; ++sq)
                            sym_p[pl * CELLS + rt.d4_map[sym][sq]] = raw_p[pl * CELLS + sq];
                }
                std::vector<float> lg, hv;
                net->eval_batch(sym_p, 1, lg, hv);
                val = hv[0];
                float mx = -1e30f;
                for (int i = 0; i < nm; ++i) mx = std::max(mx, lg[(sym == 0) ? ms[i] : (int)rt.d4_map[sym][ms[i]]]);
                float se = 0.0f;
                for (int i = 0; i < nm; ++i) {
                    priors[i] = std::exp(lg[(sym == 0) ? ms[i] : (int)rt.d4_map[sym][ms[i]]] - mx);
                    se += priors[i];
                }
                for (int i = 0; i < nm; ++i) priors[i] /= (se + 1e-12f);
            } else {
                val = heuristic_eval(s);
                float mx = -1e30f;
                std::vector<float> sc(nm);
                for (int i = 0; i < nm; ++i) { UmbraState nx = s; nx.play(ms[i]); sc[i] = -3.0f * heuristic_eval(nx); mx = std::max(mx, sc[i]); }
                float se = 0.0f;
                for (int i = 0; i < nm; ++i) { priors[i] = std::exp(sc[i] - mx); se += priors[i]; }
                for (int i = 0; i < nm; ++i) priors[i] /= (se + 1e-12f);
            }

            if (is_root && add_noise && nm > 1) {
                std::gamma_distribution<float> gd(0.3f, 1.0f);
                std::vector<float> ns(nm); float sn = 0.0f;
                for (int i = 0; i < nm; ++i) { ns[i] = gd(rng); sn += ns[i]; }
                for (int i = 0; i < nm; ++i) priors[i] = 0.75f * priors[i] + 0.25f * (ns[i] / (sn + 1e-12f));
            }

            int fc = (int)pool.size();
            pool[nid].first_child = fc; pool[nid].n_children = nm; pool[nid].expanded = true;
            for (int i = 0; i < nm; ++i) {
                MctsNode ch; ch.parent = nid; ch.move = ms[i]; ch.prior = priors[i];
                pool.push_back(ch);
            }
            return val;
        };

        expand_and_eval(0, root_st, true);
        if (pool[0].n_children == 0) return PASS_MOVE;

        for (int s_idx = 0; s_idx < sims; ++s_idx) {
            int cur = 0;
            UmbraState st = root_st;
            while (pool[cur].expanded && pool[cur].n_children > 0) {
                int fc = pool[cur].first_child, nc = pool[cur].n_children;
                float sqN = std::sqrt((float)pool[cur].n + 1.0f);
                float parent_q = (pool[cur].n > 0) ? (pool[cur].w / (float)pool[cur].n) : 0.0f;
                float fpu = std::max(-0.9f, parent_q - 0.20f);
                int best = fc; float best_u = -1e30f;
                for (int i = 0; i < nc; ++i) {
                    const auto& ch = pool[fc + i];
                    float q = (ch.n > 0) ? (-ch.w / (float)ch.n) : fpu;
                    float u = q + cpuct * ch.prior * sqN / (1.0f + (float)ch.n);
                    if (u > best_u) { best_u = u; best = fc + i; }
                }
                cur = best;
                st.play(pool[cur].move);
            }
            float v = expand_and_eval(cur, st, false);
            while (cur >= 0) { pool[cur].n++; pool[cur].w += v; v = -v; cur = pool[cur].parent; }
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
            for (int i = 1; i < nc; ++i) if (pool[fc + i].n > pool[best].n) best = fc + i;
            return pool[best].move;
        }
        std::vector<double> wt(nc); double sw = 0.0;
        for (int i = 0; i < nc; ++i) { wt[i] = std::pow((double)std::max(1, pool[fc + i].n), 1.0 / (double)temp); sw += wt[i]; }
        std::uniform_real_distribution<double> ud(0.0, sw);
        double r = ud(rng), acc = 0.0;
        for (int i = 0; i < nc; ++i) { acc += wt[i]; if (r <= acc) return pool[fc + i].move; }
        return pool[fc + nc - 1].move;
    }
};

struct Sample { float planes[IN_PLANES * CELLS]; float pi[CELLS]; float mask[CELLS]; float z; };

static int play_match(UmbraEvalInterface* netA, int simsA, UmbraEvalInterface* netB, int simsB,
                      bool B_is_heur, int n_games, WinMode mode, uint32_t seed,
                      bool A_solver = true, bool B_solver = true)
{
    std::mt19937 rng(seed);
    UmbraMCTS mA, mB;
    int winsA = 0;
    for (int g = 0; g < n_games; ++g) {
        UmbraState st; st.mode = mode;
        int sideA = g & 1;
        std::mt19937 orng(seed + (uint32_t)(g / 2) * 7919u);
        for (int op = 0; op < 2 && !st.is_terminal(); ++op) {
            int ms[CELLS]; int nm = st.get_legal_moves(ms);
            if (nm > 0) st.play(ms[orng() % nm]);
        }
        while (!st.is_terminal() && st.ply < 130) {
            int mv = PASS_MOVE;
            if (st.side == sideA) mv = mA.search(st, netA, simsA, 0.0f, false, rng, nullptr, A_solver);
            else if (B_is_heur)   mv = heuristic_move(st, rng);
            else                  mv = mB.search(st, netB, simsB, 0.0f, false, rng, nullptr, B_solver);
            st.play(mv);
        }
        if (st.winner() == sideA) winsA++;
    }
    return winsA;
}

int main(int argc, char** argv) {
    bool do_grad = false, do_rl = false, do_vs_v1 = false;
    int rl_gens = 5, games_per_gen = 80, mcts_sims = 64, train_steps = 320;
    WinMode mode = WinMode::LAST_MOVE;
    std::string load_v2, load_v1, out_fp32 = "weights/carbon_umbra_v2.ubm2";
    std::string out_nf4 = "weights/carbon_umbra_v2_77kb.ubn2";
    std::string repack_nf4;
    uint32_t nf4_blk = 32;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--grad-check") do_grad = true;
        else if (a == "--selfplay-rl") do_rl = true;
        else if (a == "--eval-vs-v1") do_vs_v1 = true;
        else if (a == "--load" && i + 1 < argc) load_v2 = argv[++i];
        else if (a == "--v1" && i + 1 < argc) load_v1 = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_fp32 = argv[++i];
        else if (a == "--out-nf4" && i + 1 < argc) out_nf4 = argv[++i];
        else if (a == "--repack-nf4" && i + 1 < argc) repack_nf4 = argv[++i];
        else if (a == "--nf4-blk" && i + 1 < argc) nf4_blk = (uint32_t)std::stoi(argv[++i]);
        else if (a == "--gens" && i + 1 < argc) rl_gens = std::stoi(argv[++i]);
        else if (a == "--games" && i + 1 < argc) games_per_gen = std::stoi(argv[++i]);
        else if (a == "--sims" && i + 1 < argc) mcts_sims = std::stoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) train_steps = std::stoi(argv[++i]);
    }

    CarbonUmbraV2Net net;
    net.init(64, 2026);
    if (!load_v2.empty()) {
        if (net.load(load_v2)) std::printf("Loaded CarbonUmbra V2: %s\n", load_v2.c_str());
        else { std::fprintf(stderr, "Failed to load V2: %s\n", load_v2.c_str()); return 1; }
    }

    if (!repack_nf4.empty()) {
        size_t nb = net.save_span_nf4(repack_nf4, nf4_blk);
        std::printf("Repacked Span-Aware NF4 (g=%u + FP16 1D): %s (%zu B = %.2f KiB)\n",
                    nf4_blk, repack_nf4.c_str(), nb, nb / 1024.0);
        if (!net.load(repack_nf4)) { std::fprintf(stderr, "Failed reload %s\n", repack_nf4.c_str()); return 1; }
        load_v2 = repack_nf4;
    }

    CarbonUmbraV1Infer v1;
    bool has_v1 = false;
    if (!load_v1.empty()) {
        has_v1 = v1.load_v1(load_v1);
        std::printf("Loaded CarbonUmbra V1 opponent/teacher: %s (%s)\n", load_v1.c_str(), has_v1 ? "OK" : "FAIL");
    }

    if (do_grad) {
        if (!run_grad_check(net)) return 1;
        if (!do_rl && !do_vs_v1) return 0;
    }

    if (do_rl) {
        std::printf("==========================================================================\n");
        std::printf("CarbonUmbra V2 GPU Self-Play RL (5C PRNG-Peeled + 2x Global Faraid Attn)\n");
        std::printf("  Stored: %d params (~%.2f KiB NF4) | Effective: %d params (+32.2%%)\n",
                    net.L.total, (12.0 + ((net.L.total + 63) / 64) * 36.0) / 1024.0,
                    net.L.total + 2 * UmbraV2Layout::N_CLIFF * D * D);
        std::printf("==========================================================================\n");

        std::mt19937 rng(202601);
        std::vector<Sample> replay;
        replay.reserve(45000);
        UmbraMCTS mcts;
        auto t_start = std::chrono::steady_clock::now();

        int best_score = -1;
        std::vector<float> best_w(net.L.total);
        UM_CHECK(cudaMemcpy(best_w.data(), net.d_w, net.L.total * sizeof(float), cudaMemcpyDeviceToHost));

        for (int gen = 1; gen <= rl_gens; ++gen) {
            auto tg0 = std::chrono::steady_clock::now();
            int added = 0;
            for (int g = 0; g < games_per_gen; ++g) {
                UmbraState st; st.mode = mode;
                // Gen 1 bootstraps 50% from V1 Champion (if available) + 25% Heur-MCTS + 25% V2 Self-Play!
                // Gen 2+ runs 80% pure V2 Self-Play + 20% V1 sparring!
                int mode_g = 0; // 0 = V2 self-play, 1 = V1 teacher, 2 = Heur-MCTS teacher
                if (gen == 1) {
                    if (has_v1 && (g % 2 == 0)) mode_g = 1;
                    else if (g % 4 == 1) mode_g = 2;
                } else {
                    if (has_v1 && (g % 5 == 0)) mode_g = 1;
                }
                UmbraEvalInterface* actor = (mode_g == 0) ? (UmbraEvalInterface*)&net
                                          : (mode_g == 1 ? (UmbraEvalInterface*)&v1 : nullptr);
                int g_sims = (mode_g == 2) ? 48 : mcts_sims;

                std::vector<Sample> ep;
                std::vector<int> sides;
                while (!st.is_terminal() && st.ply < 130) {
                    std::vector<float> pi;
                    float temp = (st.ply < 6) ? 1.0f : 0.12f;
                    int mv = mcts.search(st, actor, g_sims, temp, true, rng, &pi, false);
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
                    if (replay.size() < 40000) replay.push_back(ep[k]);
                    else replay[rng() % replay.size()] = ep[k];
                    added++;
                }
            }

            // Train on replay buffer with exact D4 8-fold symmetry augmentation
            const int B = 64;
            const auto& rt = rays();
            std::vector<float> bin(B * IN_PLANES * CELLS), bpi(B * CELLS), bmk(B * CELLS), bz(B);
            double pol_s = 0.0, val_s = 0.0;
            float base_lr = (gen == 1) ? 1.8e-3f : (gen == 2 ? 1.0e-3f : (gen == 3 ? 6.0e-4f : 3.5e-4f));

            for (int si = 0; si < train_steps; ++si) {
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
                pol_s += lv.first; val_s += lv.second;
                float lr = base_lr * (0.2f + 0.8f * 0.5f * (1.0f + std::cos(3.14159265f * si / (float)train_steps)));
                net.adamw_step(lr, 2e-4f);
            }

            // Pure-neural evaluation (Solver OFF so neural quality drives promotion cleanly!)
            int wm = play_match(&net, 64, nullptr, 64, false, 40, mode, 3000 + gen * 100, false, false);
            int wv1 = has_v1 ? play_match(&net, 64, &v1, 64, false, 40, mode, 4000 + gen * 100, false, false) : 0;
            int sc = wm + wv1;
            bool promoted = (sc >= best_score);
            if (promoted) {
                best_score = sc;
                UM_CHECK(cudaMemcpy(best_w.data(), net.d_w, net.L.total * sizeof(float), cudaMemcpyDeviceToHost));
                net.save(out_fp32);
            } else {
                UM_CHECK(cudaMemcpy(net.d_w, best_w.data(), net.L.total * sizeof(float), cudaMemcpyHostToDevice));
            }
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
            std::printf("  [Gen %d | %5.1fs] +%4d pos | pol=%.3f val=%.3f | vs Heur-MCTS64: %2d/40 (%.1f%%) | vs V1-72KB: %2d/40 (%.1f%%) | %s\n",
                        gen, dt, added, pol_s / train_steps, val_s / train_steps,
                        wm, 100.0 * wm / 40.0, wv1, 100.0 * wv1 / 40.0,
                        promoted ? "PROMOTED" : "ROLLED BACK");
            std::fflush(stdout);
        }

        UM_CHECK(cudaMemcpy(net.d_w, best_w.data(), net.L.total * sizeof(float), cudaMemcpyHostToDevice));
        net.save(out_fp32);
        size_t nf4_bytes = net.save_span_nf4(out_nf4, nf4_blk);
        net.load(out_nf4);
        load_v2 = out_nf4;
        double tot = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::printf("  [SPAN-NF4 PACKED & RELOADED] %s (%.2f KiB, g=%u + FP16 1D) | Total RL Time: %.1fs\n",
                    out_nf4.c_str(), nf4_bytes / 1024.0, nf4_blk, tot);
        do_vs_v1 = true;
    }

    if (do_vs_v1) {
        std::printf("==========================================================================\n");
        std::printf("FINAL APPLES-TO-APPLES CHAMPIONSHIP (60 Paired Games Each | %s)\n",
                    load_v2.empty() ? "in-memory" : load_v2.c_str());
        std::printf("==========================================================================\n");
        int w_heur  = play_match(&net, 96, nullptr, 0,  true,  60, mode, 9001, true,  false);
        int w_hmcts = play_match(&net, 96, nullptr, 64, false, 60, mode, 9501, true,  false);
        std::printf("  CarbonUmbra V2 (+ Solver) vs 1-Ply Mobility Heur : %2d - %2d (%.1f%%)\n",
                    w_heur,  60 - w_heur,  100.0 * w_heur  / 60.0);
        std::printf("  CarbonUmbra V2 (+ Solver) vs Heur-MCTS64         : %2d - %2d (%.1f%%)\n",
                    w_hmcts, 60 - w_hmcts, 100.0 * w_hmcts / 60.0);
        if (has_v1) {
            int w_v1_pure = play_match(&net, 64, &v1, 64, false, 60, mode, 9701, false, false);
            int w_v1_full = play_match(&net, 64, &v1, 64, false, 60, mode, 9801, true,  true);
            std::printf("  CarbonUmbra V2 vs V1 (72.0 KiB) [Pure Neural]    : %2d - %2d (%.1f%%)\n",
                        w_v1_pure, 60 - w_v1_pure, 100.0 * w_v1_pure / 60.0);
            std::printf("  CarbonUmbra V2 vs V1 (72.0 KiB) [Both+Solver]    : %2d - %2d (%.1f%%)\n",
                        w_v1_full, 60 - w_v1_full, 100.0 * w_v1_full / 60.0);
        }
        std::printf("==========================================================================\n");
    }
    return 0;
}
