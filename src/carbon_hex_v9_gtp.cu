// =============================================================================
// CarbonHex V9 — Standalone 100% Pure C++17 / CUDA Step-15 Peel-to-PRNG +
// Dual-Attention Kirchhoff-Circuit C2-Parity Hybrid Hex 11x11 Engine & RL
// 0% Python | 0% PyTorch | 0% cuBLAS | <= 124.2 KiB NF4 g=32 + FP16 1D!
//
// Original CarbonBrain V9 Breakthroughs (Built from V8 Step-15 MP-Bulk Audit):
//   1. Exact 0-Byte Haar-Orthogonal PRNG Peeling (Q Q^T = I_r, 0 NF4 Error!):
//      Peels all 18 MP-bulk projection/expansion matrices (pde.f1_e/o +
//      b0..b3.{dn_e/o, f1_e/o} = 57,344 exact FP32 orthogonal params = 0 B!).
//   2. Reinvested Core Capacity under the <=124.4 KiB HexODE Cap:
//      - Stage 0: K_PDE = 6 sequential Connectivity PDE steps (12 nonlinear layers)
//      - Stage 1: 4 UNTIED Deep Cross-Channel 7-Tap Tactical Blocks (B0..B3)
//      - 2x Interleaved Global 4-Head Faraid-Yukawa Attention (on B1 AND B3!)
//      - Wider Value Bottleneck Head (VAL_HID = 32, VAL_HID2 = 24)
//      -> 24 sequential nonlinear layers & 277K effective params (+32% over V8)!
//
// Compile (RTX 5050 / Blackwell sm_120a):
//   nvcc -O3 -std=c++17 -arch=sm_120a -Xcompiler -Wall,-Wextra,-O3,-pthread
//     carbon_product/hex_arena/carbon_hex_v8_gtp.cu -o carbon_product/hex_arena/carbon_hex_v8_gtp
// =============================================================================

#include "chex8_kernels.cuh"
#include "carbon_hex_solver.h"
#include <algorithm>
#include <atomic>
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
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static constexpr uint32_t CHEX9_MAGIC = 0x39584843u; // "CHX9"
static constexpr uint32_t HSFT_MAGIC  = 0x54465348u; // "HSFT"
static constexpr uint32_t S6DT_MAGIC  = 0x54443653u; // "S6DT"

static constexpr int D_E      = 64;   // 64E + 64O = 128 total (100% WMMA 64-aligned!)
static constexpr int C_MID    = 32;   // Cross-channel 7-tap C2 bottleneck width (32E+32O -> 224 col!)
static constexpr int FFN_E    = 32;   // Coupled Parity SwiGLU width (32E+32O = 64 -> 100% WMMA!)
static constexpr int D_WY     = 16;   // 3-Axis Householder-WY width (Sum+Throat=96E, Diff=48O)
static constexpr int ATT_DK   = 32;   // 4 heads * (8E + 8O)
static constexpr int ATT_DV   = 32;   // 4 heads * (8E + 8O)
static constexpr int ATT_QKV  = 2 * ATT_DK + ATT_DV; // 96
static constexpr int POL_HID  = 32;
static constexpr int VAL_HID  = 24;   // Exact iso-size 122.31 KiB vs V8 (122.27 KiB) & 2.09 KiB under HexODE S7!
static constexpr int VAL_HID2 = 24;
static constexpr int K_PDE    = 6;    // Stage 0: 6 sequential PDE steps (12 nonlinear layers!)
static constexpr int N_UNTIED = 4;    // Stage 1: 4 untied Cross-Channel 7-Tap blocks (+ 2x Att on B1 & B3!)
static constexpr int N_BLK    = K_PDE + N_UNTIED; // 10 macro-blocks = 24 nonlinear layers!

// Deterministic 0-Byte Exact Haar-Orthogonal Frame Generator (Q Q^T = I_rows, ||row||_2 = 1.0!)
static inline void fill_haar_ortho_prng(float* dst, int rows, int cols, uint64_t seed) {
    uint64_t s = seed ? seed : 0x9E3779B97F4A7C15ULL;
    auto nxt_u64 = [&]() -> uint64_t {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    auto u01 = [&]() -> double { return (nxt_u64() >> 11) * (1.0 / 9007199254740992.0); };
    std::vector<double> M((size_t)rows * cols);
    for (size_t i = 0; i < M.size(); i += 2) {
        double u1 = std::max(1e-12, u01()), u2 = u01();
        double r = std::sqrt(-2.0 * std::log(u1));
        double th = 6.28318530717958647692 * u2;
        M[i] = r * std::cos(th);
        if (i + 1 < M.size()) M[i + 1] = r * std::sin(th);
    }
    // Two-pass Modified Gram-Schmidt for machine-precision row orthonormality (Q Q^T = I_rows)
    for (int r = 0; r < rows; ++r) {
        double* row = &M[(size_t)r * cols];
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < r; ++p) {
                const double* prev = &M[(size_t)p * cols];
                double dot = 0.0;
                for (int c = 0; c < cols; ++c) dot += row[c] * prev[c];
                for (int c = 0; c < cols; ++c) row[c] -= dot * prev[c];
            }
        }
        double nrm = 0.0;
        for (int c = 0; c < cols; ++c) nrm += row[c] * row[c];
        double inv = 1.0 / std::sqrt(std::max(nrm, 1e-18));
        for (int c = 0; c < cols; ++c) row[c] *= inv;
    }
    for (size_t i = 0; i < M.size(); ++i) dst[i] = (float)M[i];
}

// =============================================================================
// 1. Flat Contiguous Parameter Buffer + Exact NF4 Packing & Muon 2D Metadata
// =============================================================================
struct TensorSpan {
    std::string name;
    int offset;
    int size;
    int rows;
    int cols;
    bool decay;
    bool nf4;
    bool use_muon;
    bool peeled;
};

struct PdeStageOffsets {
    int ng1, cg, cb, eb;
    int dw_e, dw_o;               // [19 * D_E] each (DW_K = 1)
    int pw_e, pw_eb, pw_o;        // [D_E, D_E], [D_E], [D_E, D_E]
    int wyi_e, wyi_eb, wyi_o;     // [2*D_WY+2, D_E], [2*D_WY+2], [D_WY, D_E]
    int wyo_e, wyo_eb, wyo_o;     // [D_E, 6*D_WY], [D_E], [D_E, 3*D_WY]
    int ls_sp, dt_sp;             // [2*D_E], [K_PDE]
    int ng2;                      // [2*D_E]
    int f1_e, f1_eb, f1_o;        // [2*FFN_E, D_E], [2*FFN_E], [2*FFN_E, D_E]
    int f2_e, f2_eb, f2_o;        // [D_E, FFN_E], [D_E], [D_E, FFN_E]
    int ls_ch, dt_ch;             // [2*D_E], [K_PDE]
};

struct UntiedBlockOffsets {
    bool has_att;
    int ng1, cg, cb, eb;
    int dn_e, dn_eb, dn_o;        // [C_MID, D_E]
    int c7_e, c7_eb, c7_o;        // [C_MID, 7*C_MID] = [32, 224] (TRUE Cross-Channel 7-Tap!)
    int up_e, up_eb, up_o;        // [D_E, C_MID]
    int dw_e, dw_o;               // [13 * D_E] each (13-Tap Hex+2-Bridge Skip!)
    int qkv_e, qkv_eb, qkv_o;     // [ATT_QKV, D_E] (on B1 only)
    int ao_e, ao_eb, ao_o;        // [D_E, ATT_DV]
    int att_p;                    // [44]
    int ls_sp;                    // [2*D_E]
    int ng2;                      // [2*D_E]
    int f1_e, f1_eb, f1_o;        // [2*FFN_E, D_E]
    int f2_e, f2_eb, f2_o;        // [D_E, FFN_E]
    int ls_ch;                    // [2*D_E]
};

struct ModelLayout {
    std::vector<TensorSpan> spans;
    int total_params = 0;

    int stem_ew, stem_eb, stem_ow, stem_ng;
    PdeStageOffsets pde;
    UntiedBlockOffsets blk[N_UNTIED];
    int out_ng;
    int pol1_w, pol1_b, pol2_w, pol2_b;
    int vatt_w, vatt_b;
    int val1_w, val1_b, val2_w, val2_b, val3_w, val3_b;

    int add1d(const std::string& name, int sz, bool decay, bool nf4) {
        int off = total_params;
        spans.push_back({name, off, sz, 0, 0, decay, nf4, false, false});
        total_params += sz;
        return off;
    }
    int add2d(const std::string& name, int r, int c, bool nf4, bool muon = true, bool peeled = false) {
        int off = total_params;
        bool ok_muon = (!peeled) && muon && (std::min(r, c) >= 16) && (std::min(r, c) <= 64);
        spans.push_back({name, off, r * c, r, c, !peeled, (!peeled) && nf4, ok_muon, peeled});
        total_params += r * c;
        return off;
    }

    void build() {
        spans.clear();
        total_params = 0;
        constexpr int STEM_EW = 4 * chex8::IN_E + 3 * chex8::IN_O; // 120
        constexpr int STEM_OW = 4 * chex8::IN_O + 3 * chex8::IN_E; // 104
        stem_ew = add2d("stem_e.w", D_E, STEM_EW, true, true);
        stem_eb = add1d("stem_e.b", D_E, false, false);
        stem_ow = add2d("stem_o.w", D_E, STEM_OW, true, true);
        stem_ng = add1d("stem.ng",  2 * D_E, false, false);

        // Stage 0: Shared Connectivity PDE (K_PDE = 5 sequential steps)
        {
            std::string p = "pde.";
            pde.ng1    = add1d(p + "ng1",   2 * D_E, false, false);
            pde.cg     = add1d(p + "cg",    6 * D_E, false, true);  // NF4-packed!
            pde.cb     = add1d(p + "cb",    3 * D_E, false, true);
            pde.eb     = add1d(p + "eb",    4 * D_E, false, true);
            pde.dw_e   = add1d(p + "dw_e",  19 * D_E, true, true);
            pde.dw_o   = add1d(p + "dw_o",  19 * D_E, true, true);
            pde.pw_e   = add2d(p + "pw_e",  D_E, D_E, true, true);
            pde.pw_eb  = add1d(p + "pw_eb", D_E, false, false);
            pde.pw_o   = add2d(p + "pw_o",  D_E, D_E, true, true);
            pde.wyi_e  = add2d(p + "wyi_e", 2 * D_WY + 2, D_E, true, true);
            pde.wyi_eb = add1d(p + "wyi_eb", 2 * D_WY + 2, false, false);
            pde.wyi_o  = add2d(p + "wyi_o", D_WY, D_E, true, true);
            pde.wyo_e  = add2d(p + "wyo_e", D_E, 6 * D_WY, true, true);
            pde.wyo_eb = add1d(p + "wyo_eb", D_E, false, false);
            pde.wyo_o  = add2d(p + "wyo_o", D_E, 3 * D_WY, true, true);
            pde.ls_sp  = add1d(p + "ls_sp", 2 * D_E, false, false);
            pde.dt_sp  = add1d(p + "dt_sp", K_PDE, false, false);
            pde.ng2    = add1d(p + "ng2",   2 * D_E, false, false);
            pde.f1_e   = add2d(p + "f1_e",  2 * FFN_E, D_E, false, false, true); // 0-byte Haar-Ortho PRNG!
            pde.f1_eb  = add1d(p + "f1_eb", 2 * FFN_E, false, false);
            pde.f1_o   = add2d(p + "f1_o",  2 * FFN_E, D_E, false, false, true); // 0-byte Haar-Ortho PRNG!
            pde.f2_e   = add2d(p + "f2_e",  D_E, FFN_E, true, true);
            pde.f2_eb  = add1d(p + "f2_eb", D_E, false, false);
            pde.f2_o   = add2d(p + "f2_o",  D_E, FFN_E, true, true);
            pde.ls_ch  = add1d(p + "ls_ch", 2 * D_E, false, false);
            pde.dt_ch  = add1d(p + "dt_ch", K_PDE, false, false);
        }

        // Stage 1: 4 UNTIED Deep Cross-Channel 7-Tap Tactical Blocks (+ 2x Faraid-Yukawa Att on B1 & B3!)
        for (int u = 0; u < N_UNTIED; ++u) {
            std::string p = "b" + std::to_string(u) + ".";
            auto& bo = blk[u];
            bo.has_att = (u == 1 || u == 3);
            bo.ng1    = add1d(p + "ng1",   2 * D_E, false, false);
            bo.cg     = add1d(p + "cg",    6 * D_E, false, true);
            bo.cb     = add1d(p + "cb",    3 * D_E, false, true);
            bo.eb     = add1d(p + "eb",    4 * D_E, false, true);
            bo.dn_e   = add2d(p + "dn_e",  C_MID, D_E, false, false, true); // 0-byte Haar-Ortho PRNG!
            bo.dn_eb  = add1d(p + "dn_eb", C_MID, false, false);
            bo.dn_o   = add2d(p + "dn_o",  C_MID, D_E, false, false, true); // 0-byte Haar-Ortho PRNG!
            bo.c7_e   = add2d(p + "c7_e",  C_MID, 7 * C_MID, true, true);
            bo.c7_eb  = add1d(p + "c7_eb", C_MID, false, false);
            bo.c7_o   = add2d(p + "c7_o",  C_MID, 7 * C_MID, true, true);
            bo.up_e   = add2d(p + "up_e",  D_E, C_MID, true, true);
            bo.up_eb  = add1d(p + "up_eb", D_E, false, false);
            bo.up_o   = add2d(p + "up_o",  D_E, C_MID, true, true);
            bo.dw_e   = add1d(p + "dw_e",  13 * D_E, true, true);
            bo.dw_o   = add1d(p + "dw_o",  13 * D_E, true, true);
            if (bo.has_att) {
                bo.qkv_e  = add2d(p + "qkv_e",  ATT_QKV, D_E, true, true);
                bo.qkv_eb = add1d(p + "qkv_eb", ATT_QKV, false, false);
                bo.qkv_o  = add2d(p + "qkv_o",  ATT_QKV, D_E, true, true);
                bo.ao_e   = add2d(p + "ao_e",   D_E, ATT_DV, true, true);
                bo.ao_eb  = add1d(p + "ao_eb",  D_E, false, false);
                bo.ao_o   = add2d(p + "ao_o",   D_E, ATT_DV, true, true);
                bo.att_p  = add1d(p + "att_p",  44, false, false);
            } else {
                bo.qkv_e = bo.qkv_eb = bo.qkv_o = bo.ao_e = bo.ao_eb = bo.ao_o = bo.att_p = -1;
            }
            bo.ls_sp  = add1d(p + "ls_sp", 2 * D_E, false, false);
            bo.ng2    = add1d(p + "ng2",   2 * D_E, false, false);
            bo.f1_e   = add2d(p + "f1_e",  2 * FFN_E, D_E, false, false, true); // 0-byte Haar-Ortho PRNG!
            bo.f1_eb  = add1d(p + "f1_eb", 2 * FFN_E, false, false);
            bo.f1_o   = add2d(p + "f1_o",  2 * FFN_E, D_E, false, false, true); // 0-byte Haar-Ortho PRNG!
            bo.f2_e   = add2d(p + "f2_e",  D_E, FFN_E, true, true);
            bo.f2_eb  = add1d(p + "f2_eb", D_E, false, false);
            bo.f2_o   = add2d(p + "f2_o",  D_E, FFN_E, true, true);
            bo.ls_ch  = add1d(p + "ls_ch", 2 * D_E, false, false);
        }

        // Exact C2 7-Tap Policy + 8-Way Kirchhoff Value Head
        out_ng = add1d("out.ng", 2 * D_E, false, false);
        pol1_w = add2d("pol1.w", POL_HID, 7 * D_E, true, true);
        pol1_b = add1d("pol1.b", POL_HID, false, false);
        pol2_w = add1d("pol2.w", POL_HID, true, false);
        pol2_b = add1d("pol2.b", 1, false, false);

        vatt_w = add1d("vatt.w", D_E, true, false);
        vatt_b = add1d("vatt.b", 1, false, false);
        val1_w = add2d("val1.w", VAL_HID, 8 * D_E + chex8::POT_GLOB, true, true);
        val1_b = add1d("val1.b", VAL_HID, false, false);
        val2_w = add2d("val2.w", VAL_HID2, VAL_HID, true, true);
        val2_b = add1d("val2.b", VAL_HID2, false, false);
        val3_w = add1d("val3.w", VAL_HID2, true, false);
        val3_b = add1d("val3.b", 1, false, false);
    }

    size_t packed_nf4_bytes() const {
        size_t nb = 64;
        for (const auto& s : spans) {
            if (s.peeled) continue; // 0 stored bytes!
            nb += 12;
            if (s.nf4) nb += (size_t)((s.size + 31) / 32) * 2 + (size_t)((s.size + 1) / 2);
            else       nb += (size_t)s.size * 2;
        }
        return nb;
    }
    int stored_params() const {
        int n = 0;
        for (const auto& s : spans) if (!s.peeled) n += s.size;
        return n;
    }
    int peeled_params() const { return total_params - stored_params(); }
};

// =============================================================================
// 2. GPU Engine (Exact Analytical Training + FP16-WMMA CUDA Graph Inference)
// =============================================================================
struct PdeStepActs {
    float *xn1E, *xn1O, *rstd1, *preE, *preO, *hE, *hO;
    float *dwE, *dwO, *fspE, *fspO;
    float *wy_projE, *wy_vE, *wy_vO, *wy_u, *wy_unorm, *wy_b, *wy_d, *wy_catE, *wy_catO;
    float *xmE, *xmO, *xn2E, *xn2O, *rstd2;
    float *ugE, *ugO, *actE, *actO, *fchE, *fchO;
};

struct UntiedActs {
    float *xn1E, *xn1O, *rstd1, *preE, *preO, *hE, *hO;
    float *dnE, *dnO, *colE, *colO, *c7_preE, *c7_preO, *c7_actE, *c7_actO;
    float *dwE, *dwO, *fspE, *fspO;
    float *qkvE, *qkvO, *attE, *attO; // on B1 only
    float *xmE, *xmO, *xn2E, *xn2O, *rstd2;
    float *ugE, *ugO, *actE, *actO, *fchE, *fchO;
};

struct PdeTcWeights {
    half *pw_e, *pw_o, *wyi_e, *wyi_o, *wyo_e, *wyo_o, *f1_e, *f1_o, *f2_e, *f2_o;
};

struct UntiedTcWeights {
    half *dn_e, *dn_o, *c7_e, *c7_o, *up_e, *up_o, *qkv_e, *qkv_o, *ao_e, *ao_o, *f1_e, *f1_o, *f2_e, *f2_o;
};

struct CarbonHexV8 {
    ModelLayout L;
    int max_B = 128;
    cudaStream_t stream = nullptr;

    float *d_w = nullptr, *d_w_ema = nullptr, *d_w_qat = nullptr;
    float *d_g = nullptr, *d_m = nullptr, *d_v = nullptr;
    float *d_muon_x = nullptr, *d_muon_y = nullptr;
    chex7::MuonMatDesc* d_muon_descs = nullptr;
    int n_muon_mats = 0;
    uint8_t *d_decay_mask = nullptr, *d_muon_mask = nullptr;
    float *d_gnorm = nullptr, *d_loss_pol = nullptr, *d_loss_val = nullptr;
    int opt_step = 0;

    // Transposed FP16 WMMA Inference Weights
    PdeTcWeights tc_pde{};
    UntiedTcWeights tc_blk[N_UNTIED]{};
    half* tc_pol1 = nullptr;
    bool tc_weights_ready = false;

    // Captured CUDA Graphs for B in {1,2,4,8,12,16,24,32,64} x R in {9,11}
    struct GraphEntry { int B, R; cudaGraphExec_t exec; };
    GraphEntry graphs[24]{};
    int n_graphs = 0;

    // Double-buffered pinned host staging
    uint8_t* h_ct_pin[2] = {nullptr, nullptr};
    float*   h_p_pin[2]  = {nullptr, nullptr};
    float*   h_v_pin[2]  = {nullptr, nullptr};

    // Inputs & targets
    uint8_t *d_ct = nullptr, *d_mv = nullptr;
    float *d_soft_pi = nullptr, *d_vtgt = nullptr, *d_vw = nullptr;

    // Feature & Stem tape
    float *d_fe_in = nullptr, *d_fo_in = nullptr, *d_pot = nullptr;
    float *d_col_se = nullptr, *d_col_so = nullptr;
    float *d_stem_pe = nullptr, *d_stem_po = nullptr, *d_stem_rstd = nullptr;

    // State trajectory across all N_BLK=8 macro-blocks (x[0]..x[8])
    float *d_xE[N_BLK + 1]{}, *d_xO[N_BLK + 1]{};
    PdeStepActs pa[K_PDE]{};
    UntiedActs  ua[N_UNTIED]{};

    // Head tape
    float *d_zE = nullptr, *d_zO = nullptr, *d_out_rstd = nullptr;
    float *d_pol_col = nullptr, *d_pol1_pre = nullptr, *d_pol1_act = nullptr, *d_pol_logits = nullptr, *d_probs = nullptr;
    float *d_vatt_logits = nullptr, *d_vatt_probs = nullptr, *d_vpool = nullptr, *d_vin = nullptr;
    uint8_t *d_vmax_idx = nullptr;
    float *d_v1_pre = nullptr, *d_v1_act = nullptr, *d_v2_pre = nullptr, *d_v2_act = nullptr, *d_vraw = nullptr, *d_vals = nullptr;

    // Backward scratch
    float *d_dlogits = nullptr, *d_dvraw = nullptr, *d_dv2 = nullptr, *d_dv1 = nullptr, *d_dvin = nullptr, *d_dpool = nullptr;
    float *d_dvatt_logits = nullptr, *d_dpol1 = nullptr, *d_dpol_col = nullptr;
    float *d_dxE_cur = nullptr, *d_dxO_cur = nullptr, *d_dxE_prev = nullptr, *d_dxO_prev = nullptr;
    float *d_dfE = nullptr, *d_dfO = nullptr, *d_dhE = nullptr, *d_dhO = nullptr;
    float *d_dxnE = nullptr, *d_dxnO = nullptr, *d_ddwE = nullptr, *d_ddwO = nullptr;
    float *d_dugE = nullptr, *d_dugO = nullptr, *d_dactE = nullptr, *d_dactO = nullptr;
    float *d_ddnE = nullptr, *d_ddnO = nullptr, *d_dcolE = nullptr, *d_dcolO = nullptr, *d_dc7E = nullptr, *d_dc7O = nullptr;
    float *d_dcatE = nullptr, *d_dcatO = nullptr, *d_dvE = nullptr, *d_dvO = nullptr;
    float *d_du = nullptr, *d_dbeta = nullptr, *d_ddec = nullptr, *d_dprojE = nullptr;
    float *d_dattE = nullptr, *d_dattO = nullptr, *d_dqkvE = nullptr, *d_dqkvO = nullptr;

    static float* alloc_f(size_t n) { float* p = nullptr; CUDA_CHECK(cudaMalloc(&p, n * sizeof(float))); return p; }
    static half*  alloc_h(size_t n) { half* p  = nullptr; CUDA_CHECK(cudaMalloc(&p, n * sizeof(half)));  return p; }
    static uint8_t* alloc_u8(size_t n) { uint8_t* p = nullptr; CUDA_CHECK(cudaMalloc(&p, n)); return p; }

    void init(int B_max, uint32_t seed = 42) {
        max_B = B_max;
        L.build();
        CUDA_CHECK(cudaStreamCreate(&stream));

        size_t P = (size_t)L.total_params;
        d_w = alloc_f(P); d_w_ema = alloc_f(P); d_w_qat = alloc_f(P);
        d_g = alloc_f(P); d_m = alloc_f(P); d_v = alloc_f(P);
        d_muon_x = alloc_f(P); d_muon_y = alloc_f(P);
        d_decay_mask = alloc_u8(P); d_muon_mask = alloc_u8(P);
        d_gnorm = alloc_f(1); d_loss_pol = alloc_f(1); d_loss_val = alloc_f(1);

        CUDA_CHECK(cudaMemset(d_m, 0, P * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_v, 0, P * sizeof(float)));

        // Transposed FP16 WMMA inference buffers
        tc_pde.pw_e  = alloc_h(D_E * D_E);           tc_pde.pw_o  = alloc_h(D_E * D_E);
        tc_pde.wyi_e = alloc_h(64 * D_E);            tc_pde.wyi_o = alloc_h(32 * D_E);
        tc_pde.wyo_e = alloc_h(D_E * 6 * D_WY);      tc_pde.wyo_o = alloc_h(D_E * 3 * D_WY);
        tc_pde.f1_e  = alloc_h(2 * FFN_E * D_E);     tc_pde.f1_o  = alloc_h(2 * FFN_E * D_E);
        tc_pde.f2_e  = alloc_h(D_E * FFN_E);         tc_pde.f2_o  = alloc_h(D_E * FFN_E);
        for (int u = 0; u < N_UNTIED; ++u) {
            auto& tb = tc_blk[u];
            tb.dn_e = alloc_h(C_MID * D_E);          tb.dn_o = alloc_h(C_MID * D_E);
            tb.c7_e = alloc_h(C_MID * 7 * C_MID);    tb.c7_o = alloc_h(C_MID * 7 * C_MID);
            tb.up_e = alloc_h(D_E * C_MID);          tb.up_o = alloc_h(D_E * C_MID);
            if (L.blk[u].has_att) {
                tb.qkv_e = alloc_h(ATT_QKV * D_E);   tb.qkv_o = alloc_h(ATT_QKV * D_E);
                tb.ao_e  = alloc_h(D_E * ATT_DV);    tb.ao_o  = alloc_h(D_E * ATT_DV);
            }
            tb.f1_e = alloc_h(2 * FFN_E * D_E);      tb.f1_o = alloc_h(2 * FFN_E * D_E);
            tb.f2_e = alloc_h(D_E * FFN_E);          tb.f2_o = alloc_h(D_E * FFN_E);
        }
        tc_pol1 = alloc_h(POL_HID * 7 * D_E);

        for (int s = 0; s < 2; ++s) {
            CUDA_CHECK(cudaMallocHost(&h_ct_pin[s], (size_t)max_B * MAX_N));
            CUDA_CHECK(cudaMallocHost(&h_p_pin[s],  (size_t)max_B * MAX_N * sizeof(float)));
            CUDA_CHECK(cudaMallocHost(&h_v_pin[s],  (size_t)max_B * sizeof(float)));
        }

        // Xavier/Kaiming/LayerScale initialization
        std::mt19937 rng(seed);
        std::vector<float> hw(P, 0.0f);
        std::vector<uint8_t> hdec(P, 0), hmuon(P, 0);
        std::vector<chex7::MuonMatDesc> h_descs;

        auto fill_n = [&](int off, int sz, float sd) {
            std::normal_distribution<float> nd(0.0f, sd);
            for (int i = 0; i < sz; ++i) hw[off + i] = nd(rng);
        };
        for (size_t si = 0; si < L.spans.size(); ++si) {
            const auto& s = L.spans[si];
            for (int i = 0; i < s.size; ++i) {
                hdec[s.offset + i]  = s.decay ? 1 : 0;
                // Peeled spans get hmuon=1 (skipped by AdamW) and are NOT in h_descs (skipped by Muon) -> 100% frozen!
                hmuon[s.offset + i] = (s.use_muon || s.peeled) ? 1 : 0;
            }
            if (s.use_muon && !s.peeled) h_descs.push_back({s.offset, s.rows, s.cols});

            if (s.peeled) {
                fill_haar_ortho_prng(hw.data() + s.offset, s.rows, s.cols,
                                     0xC4B9BEEFCAFE0000ULL ^ ((uint64_t)(si + 1) * 0x9E3779B97F4A7C15ULL));
                continue;
            }
            if (s.name.find(".ng") != std::string::npos) {
                for (int i = 0; i < s.size; ++i) hw[s.offset + i] = 1.0f;
            } else if (s.name.find("ls_sp") != std::string::npos || s.name.find("ls_ch") != std::string::npos) {
                float init_ls = (s.name.rfind("pde.", 0) == 0) ? 0.25f : 0.35f;
                for (int i = 0; i < s.size; ++i) hw[s.offset + i] = init_ls;
            } else if (s.name.find("dt_sp") != std::string::npos || s.name.find("dt_ch") != std::string::npos) {
                for (int i = 0; i < s.size; ++i) hw[s.offset + i] = 0.0f; // 0.25 + 1.5*0.5 = 1.00!
            } else if (s.name.find("att_p") != std::string::npos) {
                for (int h = 0; h < 4; ++h) hw[s.offset + h] = -0.8f;      // beta ~ 5.6
                for (int h = 0; h < 4; ++h) hw[s.offset + 4 + h] = -1.2f + 0.55f * h; // multi-scale Yukawa!
            } else if (s.name.find("dw_") != std::string::npos) {
                fill_n(s.offset, s.size, 0.14f);
            } else if (s.rows > 0 && s.cols > 0) {
                float sd = std::sqrt(2.0f / (float)(s.rows + s.cols));
                if (s.name.find("pw_") != std::string::npos || s.name.find("wyo_") != std::string::npos ||
                    s.name.find("up_") != std::string::npos || s.name.find("f2_") != std::string::npos ||
                    s.name.find("ao_") != std::string::npos) sd *= 0.65f;
                fill_n(s.offset, s.size, sd);
            } else if (s.name == "pol2.w" || s.name == "vatt.w" || s.name == "val3.w") {
                fill_n(s.offset, s.size, 0.08f);
            }
        }
        // Small positive bias on WY decay gate (last of 2*D_WY+2 outputs) for smooth long-range memory!
        hw[L.pde.wyi_eb + 2 * D_WY + 1] = 1.2f;

        n_muon_mats = (int)h_descs.size();
        CUDA_CHECK(cudaMalloc(&d_muon_descs, (size_t)n_muon_mats * sizeof(chex7::MuonMatDesc)));
        CUDA_CHECK(cudaMemcpy(d_muon_descs, h_descs.data(), (size_t)n_muon_mats * sizeof(chex7::MuonMatDesc), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, hw.data(), P * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w_ema, hw.data(), P * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_decay_mask, hdec.data(), P, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_muon_mask, hmuon.data(), P, cudaMemcpyHostToDevice));

        // Allocate activations & backward scratch
        size_t BN = (size_t)max_B * MAX_N;
        constexpr int STEM_EW = 4 * chex8::IN_E + 3 * chex8::IN_O;
        constexpr int STEM_OW = 4 * chex8::IN_O + 3 * chex8::IN_E;

        d_ct = alloc_u8(BN); d_mv = alloc_u8(max_B);
        d_soft_pi = alloc_f(BN); d_vtgt = alloc_f(max_B); d_vw = alloc_f(max_B);

        d_fe_in = alloc_f(BN * chex8::IN_E); d_fo_in = alloc_f(BN * chex8::IN_O);
        d_pot = alloc_f((size_t)max_B * chex8::POT_GLOB);
        d_col_se = alloc_f(BN * STEM_EW); d_col_so = alloc_f(BN * STEM_OW);
        d_stem_pe = alloc_f(BN * D_E); d_stem_po = alloc_f(BN * D_E); d_stem_rstd = alloc_f(BN);

        for (int k = 0; k <= N_BLK; ++k) {
            d_xE[k] = alloc_f(BN * D_E);
            d_xO[k] = alloc_f(BN * D_E);
        }
        for (int k = 0; k < K_PDE; ++k) {
            auto& a = pa[k];
            a.xn1E = alloc_f(BN * D_E); a.xn1O = alloc_f(BN * D_E); a.rstd1 = alloc_f(BN);
            a.preE = alloc_f(BN * D_E); a.preO = alloc_f(BN * D_E);
            a.hE   = alloc_f(BN * D_E); a.hO   = alloc_f(BN * D_E);
            a.dwE  = alloc_f(BN * D_E); a.dwO  = alloc_f(BN * D_E);
            a.fspE = alloc_f(BN * D_E); a.fspO = alloc_f(BN * D_E);
            a.wy_projE = alloc_f(BN * (2 * D_WY + 2));
            a.wy_vE = alloc_f(BN * D_WY); a.wy_vO = alloc_f(BN * D_WY);
            a.wy_u = alloc_f(BN * D_WY); a.wy_unorm = alloc_f(BN);
            a.wy_b = alloc_f(BN); a.wy_d = alloc_f(BN);
            a.wy_catE = alloc_f(BN * 6 * D_WY); a.wy_catO = alloc_f(BN * 3 * D_WY);
            a.xmE  = alloc_f(BN * D_E); a.xmO  = alloc_f(BN * D_E);
            a.xn2E = alloc_f(BN * D_E); a.xn2O = alloc_f(BN * D_E); a.rstd2 = alloc_f(BN);
            a.ugE  = alloc_f(BN * 2 * FFN_E); a.ugO  = alloc_f(BN * 2 * FFN_E);
            a.actE = alloc_f(BN * FFN_E);     a.actO = alloc_f(BN * FFN_E);
            a.fchE = alloc_f(BN * D_E);       a.fchO = alloc_f(BN * D_E);
        }
        for (int u = 0; u < N_UNTIED; ++u) {
            auto& a = ua[u];
            a.xn1E = alloc_f(BN * D_E); a.xn1O = alloc_f(BN * D_E); a.rstd1 = alloc_f(BN);
            a.preE = alloc_f(BN * D_E); a.preO = alloc_f(BN * D_E);
            a.hE   = alloc_f(BN * D_E); a.hO   = alloc_f(BN * D_E);
            a.dnE  = alloc_f(BN * C_MID);     a.dnO  = alloc_f(BN * C_MID);
            a.colE = alloc_f(BN * 7 * C_MID); a.colO = alloc_f(BN * 7 * C_MID);
            a.c7_preE = alloc_f(BN * C_MID);  a.c7_preO = alloc_f(BN * C_MID);
            a.c7_actE = alloc_f(BN * C_MID);  a.c7_actO = alloc_f(BN * C_MID);
            a.dwE  = alloc_f(BN * D_E);       a.dwO  = alloc_f(BN * D_E);
            a.fspE = alloc_f(BN * D_E);       a.fspO = alloc_f(BN * D_E);
            if (L.blk[u].has_att) {
                a.qkvE = alloc_f(BN * ATT_QKV); a.qkvO = alloc_f(BN * ATT_QKV);
                a.attE = alloc_f(BN * ATT_DV);  a.attO = alloc_f(BN * ATT_DV);
            }
            a.xmE  = alloc_f(BN * D_E); a.xmO  = alloc_f(BN * D_E);
            a.xn2E = alloc_f(BN * D_E); a.xn2O = alloc_f(BN * D_E); a.rstd2 = alloc_f(BN);
            a.ugE  = alloc_f(BN * 2 * FFN_E); a.ugO  = alloc_f(BN * 2 * FFN_E);
            a.actE = alloc_f(BN * FFN_E);     a.actO = alloc_f(BN * FFN_E);
            a.fchE = alloc_f(BN * D_E);       a.fchO = alloc_f(BN * D_E);
        }

        d_zE = alloc_f(BN * D_E); d_zO = alloc_f(BN * D_E); d_out_rstd = alloc_f(BN);
        d_pol_col = alloc_f(BN * 7 * D_E);
        d_pol1_pre = alloc_f(BN * POL_HID); d_pol1_act = alloc_f(BN * POL_HID);
        d_pol_logits = alloc_f(BN); d_probs = alloc_f(BN);
        d_vatt_logits = alloc_f(BN); d_vatt_probs = alloc_f(BN);
        d_vpool = alloc_f((size_t)max_B * 8 * D_E);
        d_vin   = alloc_f((size_t)max_B * (8 * D_E + chex8::POT_GLOB));
        d_vmax_idx = alloc_u8((size_t)max_B * D_E);
        d_v1_pre = alloc_f((size_t)max_B * VAL_HID);  d_v1_act = alloc_f((size_t)max_B * VAL_HID);
        d_v2_pre = alloc_f((size_t)max_B * VAL_HID2); d_v2_act = alloc_f((size_t)max_B * VAL_HID2);
        d_vraw = alloc_f(max_B); d_vals = alloc_f(max_B);

        // Backward scratch
        d_dlogits = alloc_f(BN); d_dvraw = alloc_f(max_B);
        d_dv2 = alloc_f((size_t)max_B * VAL_HID2); d_dv1 = alloc_f((size_t)max_B * VAL_HID);
        d_dvin = alloc_f((size_t)max_B * (8 * D_E + chex8::POT_GLOB));
        d_dpool = alloc_f((size_t)max_B * 8 * D_E);
        d_dvatt_logits = alloc_f(BN); d_dpol1 = alloc_f(BN * POL_HID); d_dpol_col = alloc_f(BN * 7 * D_E);
        d_dxE_cur = alloc_f(BN * D_E); d_dxO_cur = alloc_f(BN * D_E);
        d_dxE_prev = alloc_f(BN * D_E); d_dxO_prev = alloc_f(BN * D_E);
        d_dfE = alloc_f(BN * D_E); d_dfO = alloc_f(BN * D_E);
        d_dhE = alloc_f(BN * D_E); d_dhO = alloc_f(BN * D_E);
        d_dxnE = alloc_f(BN * D_E); d_dxnO = alloc_f(BN * D_E);
        d_ddwE = alloc_f(BN * D_E); d_ddwO = alloc_f(BN * D_E);
        d_dugE = alloc_f(BN * 2 * FFN_E); d_dugO = alloc_f(BN * 2 * FFN_E);
        d_dactE = alloc_f(BN * FFN_E); d_dactO = alloc_f(BN * FFN_E);
        d_ddnE = alloc_f(BN * C_MID); d_ddnO = alloc_f(BN * C_MID);
        d_dcolE = alloc_f(BN * 7 * C_MID); d_dcolO = alloc_f(BN * 7 * C_MID);
        d_dc7E = alloc_f(BN * C_MID); d_dc7O = alloc_f(BN * C_MID);
        d_dcatE = alloc_f(BN * 6 * D_WY); d_dcatO = alloc_f(BN * 3 * D_WY);
        d_dvE = alloc_f(BN * D_WY); d_dvO = alloc_f(BN * D_WY); d_du = alloc_f(BN * D_WY);
        d_dbeta = alloc_f(BN); d_ddec = alloc_f(BN); d_dprojE = alloc_f(BN * (2 * D_WY + 2));
        d_dattE = alloc_f(BN * ATT_DV); d_dattO = alloc_f(BN * ATT_DV);
        d_dqkvE = alloc_f(BN * ATT_QKV); d_dqkvO = alloc_f(BN * ATT_QKV);
    }

    void prepare_qat_weights(const float* W_src) {
        CUDA_CHECK(cudaMemcpyAsync(d_w_qat, W_src, (size_t)L.total_params * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        for (const auto& s : L.spans) {
            if (s.nf4 && !s.peeled) {
                int ng = (s.size + 31) / 32;
                k_nf4_g32_quant_dequant<<<(ng + 127) / 128, 128, 0, stream>>>(W_src + s.offset, d_w_qat + s.offset, s.size);
            }
        }
    }

    void clear_graphs() {
        for (int i = 0; i < n_graphs; ++i) cudaGraphExecDestroy(graphs[i].exec);
        n_graphs = 0;
    }

    void prepare_tc_weights(const float* W) {
        auto tr = [&](int off, half* dst, int N, int K, int N_pad) {
            int tot = K * N_pad;
            chex7::k_transpose_pad_f32_to_f16<<<(tot + 255) / 256, 256, 0, stream>>>(W + off, dst, N, K, N_pad);
        };
        tr(L.pde.pw_e,  tc_pde.pw_e,  D_E, D_E, D_E);
        tr(L.pde.pw_o,  tc_pde.pw_o,  D_E, D_E, D_E);
        tr(L.pde.wyi_e, tc_pde.wyi_e, 2 * D_WY + 2, D_E, 64);
        tr(L.pde.wyi_o, tc_pde.wyi_o, D_WY, D_E, 32);
        tr(L.pde.wyo_e, tc_pde.wyo_e, D_E, 6 * D_WY, D_E);
        tr(L.pde.wyo_o, tc_pde.wyo_o, D_E, 3 * D_WY, D_E);
        tr(L.pde.f1_e,  tc_pde.f1_e,  2 * FFN_E, D_E, 2 * FFN_E);
        tr(L.pde.f1_o,  tc_pde.f1_o,  2 * FFN_E, D_E, 2 * FFN_E);
        tr(L.pde.f2_e,  tc_pde.f2_e,  D_E, FFN_E, D_E);
        tr(L.pde.f2_o,  tc_pde.f2_o,  D_E, FFN_E, D_E);
        for (int u = 0; u < N_UNTIED; ++u) {
            const auto& bo = L.blk[u];
            auto& tb = tc_blk[u];
            tr(bo.dn_e, tb.dn_e, C_MID, D_E, C_MID);
            tr(bo.dn_o, tb.dn_o, C_MID, D_E, C_MID);
            tr(bo.c7_e, tb.c7_e, C_MID, 7 * C_MID, C_MID);
            tr(bo.c7_o, tb.c7_o, C_MID, 7 * C_MID, C_MID);
            tr(bo.up_e, tb.up_e, D_E, C_MID, D_E);
            tr(bo.up_o, tb.up_o, D_E, C_MID, D_E);
            if (bo.has_att) {
                tr(bo.qkv_e, tb.qkv_e, ATT_QKV, D_E, ATT_QKV);
                tr(bo.qkv_o, tb.qkv_o, ATT_QKV, D_E, ATT_QKV);
                tr(bo.ao_e,  tb.ao_e,  D_E, ATT_DV, D_E);
                tr(bo.ao_o,  tb.ao_o,  D_E, ATT_DV, D_E);
            }
            tr(bo.f1_e, tb.f1_e, 2 * FFN_E, D_E, 2 * FFN_E);
            tr(bo.f1_o, tb.f1_o, 2 * FFN_E, D_E, 2 * FFN_E);
            tr(bo.f2_e, tb.f2_e, D_E, FFN_E, D_E);
            tr(bo.f2_o, tb.f2_o, D_E, FFN_E, D_E);
        }
        tr(L.pol1_w, tc_pol1, POL_HID, 7 * D_E, POL_HID);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        clear_graphs();
        tc_weights_ready = true;
    }

    // Ultra-Fast FP16-WMMA Inference Forward (captured into CUDA Graphs!)
    void forward_infer_tc(int B, int R, const float* W) {
        int N = R * R, BN = B * N;
        constexpr int STEM_EW = 4 * chex8::IN_E + 3 * chex8::IN_O;
        constexpr int STEM_OW = 4 * chex8::IN_O + 3 * chex8::IN_E;

        chex8::k_hex_features_v8_c2<<<B, 128, 0, stream>>>(d_ct, d_fe_in, d_fo_in, d_pot, B, R);
        chex7::k_c2_im2col_7<<<(BN * STEM_EW + 255) / 256, 256, 0, stream>>>(d_fe_in, d_fo_in, d_col_se, B, chex8::IN_E, chex8::IN_O, R);
        chex7::k_c2_im2col_7<<<(BN * STEM_OW + 255) / 256, 256, 0, stream>>>(d_fo_in, d_fe_in, d_col_so, B, chex8::IN_O, chex8::IN_E, R);
        gpu_linear_fwd(d_col_se, W + L.stem_ew, W + L.stem_eb, d_stem_pe, BN, D_E, STEM_EW, stream);
        gpu_linear_fwd(d_col_so, W + L.stem_ow, nullptr,       d_stem_po, BN, D_E, STEM_OW, stream);
        chex7::k_c2_joint_rmsnorm_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(
            d_stem_pe, d_stem_po, W + L.stem_ng, W + L.stem_ng + D_E, d_xE[0], d_xO[0], d_stem_rstd, BN, D_E, 1);

        // Stage 0: K_PDE = 5 sequential PDE steps (Spatial -> SwiGLU)
        {
            const auto& so = L.pde;
            auto& a = pa[0]; // reuse pa[0] scratch in inference!
            for (int k = 0; k < K_PDE; ++k) {
                chex7::k_c2_joint_rmsnorm_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(
                    d_xE[k], d_xO[k], W + so.ng1, W + so.ng1 + D_E, a.xn1E, a.xn1O, a.rstd1, BN, D_E, 0);
                chex7::k_c2_cond_dirichlet_act_fwd<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
                    a.xn1E, a.xn1O, d_ct, W + so.cg, W + so.cb, W + so.eb, nullptr, nullptr, a.hE, a.hO, B, R, D_E);
                chex7::k_c2_dw_hex_fwd<10, 1><<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
                    a.hE, a.hO, W + so.dw_e, W + so.dw_o, a.dwE, a.dwO, B, R, D_E);
                chex7::infer_wmma(a.dwE, tc_pde.pw_e, W + so.pw_eb, a.fspE, BN, D_E, D_E, D_E, false, stream);
                chex7::infer_wmma(a.dwO, tc_pde.pw_o, nullptr,      a.fspO, BN, D_E, D_E, D_E, false, stream);
                chex7::infer_wmma(a.hE, tc_pde.wyi_e, W + so.wyi_eb, a.wy_projE, BN, 2 * D_WY + 2, D_E, 64, false, stream);
                chex7::infer_wmma(a.hO, tc_pde.wyi_o, nullptr,       a.wy_vO,    BN, D_WY,         D_E, 32, false, stream);
                k_wy_prep_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(a.wy_projE, a.wy_vE, a.wy_u, a.wy_unorm, a.wy_b, a.wy_d, BN, D_WY);
                chex7::k_wy_3axis_c2_fwd<<<B, 64, 0, stream>>>(a.wy_vE, a.wy_vO, a.wy_u, a.wy_b, a.wy_d, a.wy_catE, a.wy_catO, B, D_WY, R);
                chex7::infer_wmma(a.wy_catE, tc_pde.wyo_e, W + so.wyo_eb, a.fspE, BN, D_E, 6 * D_WY, D_E, true, stream);
                chex7::infer_wmma(a.wy_catO, tc_pde.wyo_o, nullptr,       a.fspO, BN, D_E, 3 * D_WY, D_E, true, stream);
                chex8::k_c2_ls_res_fwd<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
                    d_xE[k], d_xO[k], a.fspE, a.fspO, W + so.ls_sp, W + so.ls_sp + D_E, W + so.dt_sp + k, a.xmE, a.xmO, BN, D_E);

                chex7::k_c2_joint_rmsnorm_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(
                    a.xmE, a.xmO, W + so.ng2, W + so.ng2 + D_E, a.xn2E, a.xn2O, a.rstd2, BN, D_E, 0);
                chex7::infer_wmma(a.xn2E, tc_pde.f1_e, W + so.f1_eb, a.ugE, BN, 2 * FFN_E, D_E, 2 * FFN_E, false, stream);
                chex7::infer_wmma(a.xn2O, tc_pde.f1_o, nullptr,      a.ugO, BN, 2 * FFN_E, D_E, 2 * FFN_E, false, stream);
                chex7::k_c2_swiglu_fwd<<<(BN * FFN_E + 255) / 256, 256, 0, stream>>>(a.ugE, a.ugO, a.actE, a.actO, BN, FFN_E);
                chex7::infer_wmma(a.actE, tc_pde.f2_e, W + so.f2_eb, a.fchE, BN, D_E, FFN_E, D_E, false, stream);
                chex7::infer_wmma(a.actO, tc_pde.f2_o, nullptr,      a.fchO, BN, D_E, FFN_E, D_E, false, stream);
                chex8::k_c2_ls_res_fwd<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
                    a.xmE, a.xmO, a.fchE, a.fchO, W + so.ls_ch, W + so.ls_ch + D_E, W + so.dt_ch + k, d_xE[k + 1], d_xO[k + 1], BN, D_E);
            }
        }

        // Stage 1: 3 UNTIED Deep Cross-Channel 7-Tap Tactical Blocks
        for (int u = 0; u < N_UNTIED; ++u) {
            int k = K_PDE + u;
            const auto& bo = L.blk[u];
            const auto& tb = tc_blk[u];
            auto& a = ua[u];

            chex7::k_c2_joint_rmsnorm_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(
                d_xE[k], d_xO[k], W + bo.ng1, W + bo.ng1 + D_E, a.xn1E, a.xn1O, a.rstd1, BN, D_E, 0);
            chex7::k_c2_cond_dirichlet_act_fwd<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
                a.xn1E, a.xn1O, d_ct, W + bo.cg, W + bo.cb, W + bo.eb, nullptr, nullptr, a.hE, a.hO, B, R, D_E);

            // Path 1: TRUE Cross-Channel 7-Tap C2 Bottleneck (64 -> 32 -> 7tap(224)->32 -> SiLU -> 64)
            chex7::infer_wmma(a.hE, tb.dn_e, W + bo.dn_eb, a.dnE, BN, C_MID, D_E, C_MID, false, stream);
            chex7::infer_wmma(a.hO, tb.dn_o, nullptr,      a.dnO, BN, C_MID, D_E, C_MID, false, stream);
            chex7::k_c2_im2col_7<<<(BN * 7 * C_MID + 255) / 256, 256, 0, stream>>>(a.dnE, a.dnO, a.colE, B, C_MID, C_MID, R);
            chex7::k_c2_im2col_7<<<(BN * 7 * C_MID + 255) / 256, 256, 0, stream>>>(a.dnO, a.dnE, a.colO, B, C_MID, C_MID, R);
            chex7::infer_wmma(a.colE, tb.c7_e, W + bo.c7_eb, a.c7_preE, BN, C_MID, 7 * C_MID, C_MID, false, stream);
            chex7::infer_wmma(a.colO, tb.c7_o, nullptr,      a.c7_preO, BN, C_MID, 7 * C_MID, C_MID, false, stream);
            chex8::k_c2_parity_silu_fwd<<<(BN * C_MID + 255) / 256, 256, 0, stream>>>(a.c7_preE, a.c7_preO, a.c7_actE, a.c7_actO, BN * C_MID);
            chex7::infer_wmma(a.c7_actE, tb.up_e, W + bo.up_eb, a.fspE, BN, D_E, C_MID, D_E, false, stream);
            chex7::infer_wmma(a.c7_actO, tb.up_o, nullptr,      a.fspO, BN, D_E, C_MID, D_E, false, stream);

            // Path 2: 13-Tap Hex+2-Bridge C2 Depthwise Skip
            chex7::k_c2_dw_hex_fwd<7, 1><<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
                a.hE, a.hO, W + bo.dw_e, W + bo.dw_o, a.dwE, a.dwO, B, R, D_E);
            chex8::k_add_buf<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(a.fspE, a.dwE, BN * D_E);
            chex8::k_add_buf<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(a.fspO, a.dwO, BN * D_E);

            // Path 3 (B1 only): 4-Head Faraid-Yukawa Global Attention
            if (bo.has_att) {
                chex7::infer_wmma(a.hE, tb.qkv_e, W + bo.qkv_eb, a.qkvE, BN, ATT_QKV, D_E, ATT_QKV, false, stream);
                chex7::infer_wmma(a.hO, tb.qkv_o, nullptr,       a.qkvO, BN, ATT_QKV, D_E, ATT_QKV, false, stream);
                chex7::k_faraid_yukawa_att_fwd<<<B * 4, 128, 0, stream>>>(a.qkvE, a.qkvO, d_ct, W + bo.att_p, a.attE, a.attO, B, R);
                chex7::infer_wmma(a.attE, tb.ao_e, W + bo.ao_eb, a.fspE, BN, D_E, ATT_DV, D_E, true, stream);
                chex7::infer_wmma(a.attO, tb.ao_o, nullptr,      a.fspO, BN, D_E, ATT_DV, D_E, true, stream);
            }
            chex8::k_c2_ls_res_fwd<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
                d_xE[k], d_xO[k], a.fspE, a.fspO, W + bo.ls_sp, W + bo.ls_sp + D_E, nullptr, a.xmE, a.xmO, BN, D_E);

            // Sub-layer B: Sequential Coupled Parity SwiGLU
            chex7::k_c2_joint_rmsnorm_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(
                a.xmE, a.xmO, W + bo.ng2, W + bo.ng2 + D_E, a.xn2E, a.xn2O, a.rstd2, BN, D_E, 0);
            chex7::infer_wmma(a.xn2E, tb.f1_e, W + bo.f1_eb, a.ugE, BN, 2 * FFN_E, D_E, 2 * FFN_E, false, stream);
            chex7::infer_wmma(a.xn2O, tb.f1_o, nullptr,      a.ugO, BN, 2 * FFN_E, D_E, 2 * FFN_E, false, stream);
            chex7::k_c2_swiglu_fwd<<<(BN * FFN_E + 255) / 256, 256, 0, stream>>>(a.ugE, a.ugO, a.actE, a.actO, BN, FFN_E);
            chex7::infer_wmma(a.actE, tb.f2_e, W + bo.f2_eb, a.fchE, BN, D_E, FFN_E, D_E, false, stream);
            chex7::infer_wmma(a.actO, tb.f2_o, nullptr,      a.fchO, BN, D_E, FFN_E, D_E, false, stream);
            chex8::k_c2_ls_res_fwd<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
                a.xmE, a.xmO, a.fchE, a.fchO, W + bo.ls_ch, W + bo.ls_ch + D_E, nullptr, d_xE[k + 1], d_xO[k + 1], BN, D_E);
        }

        // Final Norm + Exact C2 Policy + 8-Way Kirchhoff Value Head
        chex7::k_c2_joint_rmsnorm_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(
            d_xE[N_BLK], d_xO[N_BLK], W + L.out_ng, W + L.out_ng + D_E, d_zE, d_zO, d_out_rstd, BN, D_E, 0);
        chex7::k_c2_im2col_7<<<(BN * 7 * D_E + 255) / 256, 256, 0, stream>>>(d_zE, d_zO, d_pol_col, B, D_E, D_E, R);
        chex7::infer_wmma(d_pol_col, tc_pol1, W + L.pol1_b, d_pol1_pre, BN, POL_HID, 7 * D_E, POL_HID, false, stream);
        k_silu_fwd<<<(BN * POL_HID + 255) / 256, 256, 0, stream>>>(d_pol1_pre, d_pol1_act, BN * POL_HID);
        gpu_linear_fwd(d_pol1_act, W + L.pol2_w, W + L.pol2_b, d_pol_logits, BN, 1, POL_HID, stream);
        k_policy_loss_bwd<<<B, 128, 0, stream>>>(d_pol_logits, d_ct, nullptr, nullptr, d_probs, nullptr, nullptr, B, N, 0.0f, 1.0f);

        gpu_linear_fwd(d_zE, W + L.vatt_w, W + L.vatt_b, d_vatt_logits, BN, 1, D_E, stream);
        chex6::k_softmax_all_fwd<<<B, 128, 0, stream>>>(d_vatt_logits, d_vatt_probs, B, N);
        chex7::k_val_pool_8way_c2_fwd<<<(B * D_E + 255) / 256, 256, 0, stream>>>(d_zE, d_zO, d_ct, d_probs, d_vatt_probs, d_vpool, d_vmax_idx, B, N, D_E);
        chex8::k_concat_val_in8<<<(B * (8 * D_E + chex8::POT_GLOB) + 255) / 256, 256, 0, stream>>>(d_vpool, d_pot, d_vin, B, 8 * D_E);
        gpu_linear_fwd(d_vin, W + L.val1_w, W + L.val1_b, d_v1_pre, B, VAL_HID, 8 * D_E + chex8::POT_GLOB, stream);
        k_silu_fwd<<<(B * VAL_HID + 255) / 256, 256, 0, stream>>>(d_v1_pre, d_v1_act, B * VAL_HID);
        gpu_linear_fwd(d_v1_act, W + L.val2_w, W + L.val2_b, d_v2_pre, B, VAL_HID2, VAL_HID, stream);
        k_silu_fwd<<<(B * VAL_HID2 + 255) / 256, 256, 0, stream>>>(d_v2_pre, d_v2_act, B * VAL_HID2);
        gpu_linear_fwd(d_v2_act, W + L.val3_w, W + L.val3_b, d_vraw, B, 1, VAL_HID2, stream);
        k_value_loss_bwd<<<(B + 255) / 256, 256, 0, stream>>>(d_vraw, nullptr, nullptr, d_vals, nullptr, nullptr, B, 1.0f, 1.0f);
    }

    // Full Training Forward (stores full activation tape for exact analytical backward!)
    void forward(int B, int R, const float* W, bool use_qat = false, bool use_tc = true) {
        if (use_qat) { prepare_qat_weights(W); W = d_w_qat; }
        int N = R * R, BN = B * N;
        constexpr int STEM_EW = 4 * chex8::IN_E + 3 * chex8::IN_O;
        constexpr int STEM_OW = 4 * chex8::IN_O + 3 * chex8::IN_E;

        chex8::k_hex_features_v8_c2<<<B, 128, 0, stream>>>(d_ct, d_fe_in, d_fo_in, d_pot, B, R);
        chex7::k_c2_im2col_7<<<(BN * STEM_EW + 255) / 256, 256, 0, stream>>>(d_fe_in, d_fo_in, d_col_se, B, chex8::IN_E, chex8::IN_O, R);
        chex7::k_c2_im2col_7<<<(BN * STEM_OW + 255) / 256, 256, 0, stream>>>(d_fo_in, d_fe_in, d_col_so, B, chex8::IN_O, chex8::IN_E, R);
        gpu_linear_fwd(d_col_se, W + L.stem_ew, W + L.stem_eb, d_stem_pe, BN, D_E, STEM_EW, stream);
        gpu_linear_fwd(d_col_so, W + L.stem_ow, nullptr,       d_stem_po, BN, D_E, STEM_OW, stream);
        chex7::k_c2_joint_rmsnorm_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(
            d_stem_pe, d_stem_po, W + L.stem_ng, W + L.stem_ng + D_E, d_xE[0], d_xO[0], d_stem_rstd, BN, D_E, 1);

        // Stage 0: K_PDE = 5 sequential PDE steps
        {
            const auto& so = L.pde;
            for (int k = 0; k < K_PDE; ++k) {
                auto& a = pa[k];
                chex7::k_c2_joint_rmsnorm_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(
                    d_xE[k], d_xO[k], W + so.ng1, W + so.ng1 + D_E, a.xn1E, a.xn1O, a.rstd1, BN, D_E, 0);
                chex7::k_c2_cond_dirichlet_act_fwd<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
                    a.xn1E, a.xn1O, d_ct, W + so.cg, W + so.cb, W + so.eb, a.preE, a.preO, a.hE, a.hO, B, R, D_E);
                chex7::k_c2_dw_hex_fwd<10, 1><<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
                    a.hE, a.hO, W + so.dw_e, W + so.dw_o, a.dwE, a.dwO, B, R, D_E);
                chex7::linear_fwd(a.dwE, W + so.pw_e, W + so.pw_eb, a.fspE, BN, D_E, D_E, false, use_tc, stream);
                chex7::linear_fwd(a.dwO, W + so.pw_o, nullptr,      a.fspO, BN, D_E, D_E, false, use_tc, stream);

                gpu_linear_fwd(a.hE, W + so.wyi_e, W + so.wyi_eb, a.wy_projE, BN, 2 * D_WY + 2, D_E, stream);
                gpu_linear_fwd(a.hO, W + so.wyi_o, nullptr,       a.wy_vO,    BN, D_WY,         D_E, stream);
                k_wy_prep_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(a.wy_projE, a.wy_vE, a.wy_u, a.wy_unorm, a.wy_b, a.wy_d, BN, D_WY);
                chex7::k_wy_3axis_c2_fwd<<<B, 64, 0, stream>>>(a.wy_vE, a.wy_vO, a.wy_u, a.wy_b, a.wy_d, a.wy_catE, a.wy_catO, B, D_WY, R);
                chex7::linear_fwd(a.wy_catE, W + so.wyo_e, W + so.wyo_eb, a.fspE, BN, D_E, 6 * D_WY, true, use_tc, stream);
                gpu_linear_fwd_accum(a.wy_catO, W + so.wyo_o, nullptr,    a.fspO, BN, D_E, 3 * D_WY, stream);
                chex8::k_c2_ls_res_fwd<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
                    d_xE[k], d_xO[k], a.fspE, a.fspO, W + so.ls_sp, W + so.ls_sp + D_E, W + so.dt_sp + k, a.xmE, a.xmO, BN, D_E);

                chex7::k_c2_joint_rmsnorm_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(
                    a.xmE, a.xmO, W + so.ng2, W + so.ng2 + D_E, a.xn2E, a.xn2O, a.rstd2, BN, D_E, 0);
                chex7::linear_fwd(a.xn2E, W + so.f1_e, W + so.f1_eb, a.ugE, BN, 2 * FFN_E, D_E, false, use_tc, stream);
                chex7::linear_fwd(a.xn2O, W + so.f1_o, nullptr,      a.ugO, BN, 2 * FFN_E, D_E, false, use_tc, stream);
                chex7::k_c2_swiglu_fwd<<<(BN * FFN_E + 255) / 256, 256, 0, stream>>>(a.ugE, a.ugO, a.actE, a.actO, BN, FFN_E);
                chex7::linear_fwd(a.actE, W + so.f2_e, W + so.f2_eb, a.fchE, BN, D_E, FFN_E, false, use_tc, stream);
                chex7::linear_fwd(a.actO, W + so.f2_o, nullptr,      a.fchO, BN, D_E, FFN_E, false, use_tc, stream);
                chex8::k_c2_ls_res_fwd<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
                    a.xmE, a.xmO, a.fchE, a.fchO, W + so.ls_ch, W + so.ls_ch + D_E, W + so.dt_ch + k, d_xE[k + 1], d_xO[k + 1], BN, D_E);
            }
        }

        // Stage 1: 3 UNTIED Deep Cross-Channel 7-Tap Tactical Blocks
        for (int u = 0; u < N_UNTIED; ++u) {
            int k = K_PDE + u;
            const auto& bo = L.blk[u];
            auto& a = ua[u];

            chex7::k_c2_joint_rmsnorm_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(
                d_xE[k], d_xO[k], W + bo.ng1, W + bo.ng1 + D_E, a.xn1E, a.xn1O, a.rstd1, BN, D_E, 0);
            chex7::k_c2_cond_dirichlet_act_fwd<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
                a.xn1E, a.xn1O, d_ct, W + bo.cg, W + bo.cb, W + bo.eb, a.preE, a.preO, a.hE, a.hO, B, R, D_E);

            chex7::linear_fwd(a.hE, W + bo.dn_e, W + bo.dn_eb, a.dnE, BN, C_MID, D_E, false, use_tc, stream);
            chex7::linear_fwd(a.hO, W + bo.dn_o, nullptr,      a.dnO, BN, C_MID, D_E, false, use_tc, stream);
            chex7::k_c2_im2col_7<<<(BN * 7 * C_MID + 255) / 256, 256, 0, stream>>>(a.dnE, a.dnO, a.colE, B, C_MID, C_MID, R);
            chex7::k_c2_im2col_7<<<(BN * 7 * C_MID + 255) / 256, 256, 0, stream>>>(a.dnO, a.dnE, a.colO, B, C_MID, C_MID, R);
            chex7::linear_fwd(a.colE, W + bo.c7_e, W + bo.c7_eb, a.c7_preE, BN, C_MID, 7 * C_MID, false, use_tc, stream);
            chex7::linear_fwd(a.colO, W + bo.c7_o, nullptr,      a.c7_preO, BN, C_MID, 7 * C_MID, false, use_tc, stream);
            chex8::k_c2_parity_silu_fwd<<<(BN * C_MID + 255) / 256, 256, 0, stream>>>(a.c7_preE, a.c7_preO, a.c7_actE, a.c7_actO, BN * C_MID);
            chex7::linear_fwd(a.c7_actE, W + bo.up_e, W + bo.up_eb, a.fspE, BN, D_E, C_MID, false, use_tc, stream);
            chex7::linear_fwd(a.c7_actO, W + bo.up_o, nullptr,      a.fspO, BN, D_E, C_MID, false, use_tc, stream);

            chex7::k_c2_dw_hex_fwd<7, 1><<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
                a.hE, a.hO, W + bo.dw_e, W + bo.dw_o, a.dwE, a.dwO, B, R, D_E);
            chex8::k_add_buf<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(a.fspE, a.dwE, BN * D_E);
            chex8::k_add_buf<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(a.fspO, a.dwO, BN * D_E);

            if (bo.has_att) {
                chex7::linear_fwd(a.hE, W + bo.qkv_e, W + bo.qkv_eb, a.qkvE, BN, ATT_QKV, D_E, false, use_tc, stream);
                chex7::linear_fwd(a.hO, W + bo.qkv_o, nullptr,       a.qkvO, BN, ATT_QKV, D_E, false, use_tc, stream);
                chex7::k_faraid_yukawa_att_fwd<<<B * 4, 128, 0, stream>>>(a.qkvE, a.qkvO, d_ct, W + bo.att_p, a.attE, a.attO, B, R);
                chex7::linear_fwd(a.attE, W + bo.ao_e, W + bo.ao_eb, a.fspE, BN, D_E, ATT_DV, true, use_tc, stream);
                chex7::linear_fwd(a.attO, W + bo.ao_o, nullptr,      a.fspO, BN, D_E, ATT_DV, true, use_tc, stream);
            }
            chex8::k_c2_ls_res_fwd<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
                d_xE[k], d_xO[k], a.fspE, a.fspO, W + bo.ls_sp, W + bo.ls_sp + D_E, nullptr, a.xmE, a.xmO, BN, D_E);

            chex7::k_c2_joint_rmsnorm_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(
                a.xmE, a.xmO, W + bo.ng2, W + bo.ng2 + D_E, a.xn2E, a.xn2O, a.rstd2, BN, D_E, 0);
            chex7::linear_fwd(a.xn2E, W + bo.f1_e, W + bo.f1_eb, a.ugE, BN, 2 * FFN_E, D_E, false, use_tc, stream);
            chex7::linear_fwd(a.xn2O, W + bo.f1_o, nullptr,      a.ugO, BN, 2 * FFN_E, D_E, false, use_tc, stream);
            chex7::k_c2_swiglu_fwd<<<(BN * FFN_E + 255) / 256, 256, 0, stream>>>(a.ugE, a.ugO, a.actE, a.actO, BN, FFN_E);
            chex7::linear_fwd(a.actE, W + bo.f2_e, W + bo.f2_eb, a.fchE, BN, D_E, FFN_E, false, use_tc, stream);
            chex7::linear_fwd(a.actO, W + bo.f2_o, nullptr,      a.fchO, BN, D_E, FFN_E, false, use_tc, stream);
            chex8::k_c2_ls_res_fwd<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
                a.xmE, a.xmO, a.fchE, a.fchO, W + bo.ls_ch, W + bo.ls_ch + D_E, nullptr, d_xE[k + 1], d_xO[k + 1], BN, D_E);
        }

        // Final Norm + Exact C2 Policy + 8-Way Kirchhoff Value Head
        chex7::k_c2_joint_rmsnorm_fwd<<<(BN + 255) / 256, 256, 0, stream>>>(
            d_xE[N_BLK], d_xO[N_BLK], W + L.out_ng, W + L.out_ng + D_E, d_zE, d_zO, d_out_rstd, BN, D_E, 0);
        chex7::k_c2_im2col_7<<<(BN * 7 * D_E + 255) / 256, 256, 0, stream>>>(d_zE, d_zO, d_pol_col, B, D_E, D_E, R);
        chex7::linear_fwd(d_pol_col, W + L.pol1_w, W + L.pol1_b, d_pol1_pre, BN, POL_HID, 7 * D_E, false, use_tc, stream);
        k_silu_fwd<<<(BN * POL_HID + 255) / 256, 256, 0, stream>>>(d_pol1_pre, d_pol1_act, BN * POL_HID);
        gpu_linear_fwd(d_pol1_act, W + L.pol2_w, W + L.pol2_b, d_pol_logits, BN, 1, POL_HID, stream);
        k_policy_loss_bwd<<<B, 128, 0, stream>>>(d_pol_logits, d_ct, nullptr, nullptr, d_probs, nullptr, nullptr, B, N, 0.0f, 1.0f);

        gpu_linear_fwd(d_zE, W + L.vatt_w, W + L.vatt_b, d_vatt_logits, BN, 1, D_E, stream);
        chex6::k_softmax_all_fwd<<<B, 128, 0, stream>>>(d_vatt_logits, d_vatt_probs, B, N);
        chex7::k_val_pool_8way_c2_fwd<<<(B * D_E + 255) / 256, 256, 0, stream>>>(d_zE, d_zO, d_ct, d_probs, d_vatt_probs, d_vpool, d_vmax_idx, B, N, D_E);
        chex8::k_concat_val_in8<<<(B * (8 * D_E + chex8::POT_GLOB) + 255) / 256, 256, 0, stream>>>(d_vpool, d_pot, d_vin, B, 8 * D_E);
        gpu_linear_fwd(d_vin, W + L.val1_w, W + L.val1_b, d_v1_pre, B, VAL_HID, 8 * D_E + chex8::POT_GLOB, stream);
        k_silu_fwd<<<(B * VAL_HID + 255) / 256, 256, 0, stream>>>(d_v1_pre, d_v1_act, B * VAL_HID);
        gpu_linear_fwd(d_v1_act, W + L.val2_w, W + L.val2_b, d_v2_pre, B, VAL_HID2, VAL_HID, stream);
        k_silu_fwd<<<(B * VAL_HID2 + 255) / 256, 256, 0, stream>>>(d_v2_pre, d_v2_act, B * VAL_HID2);
        gpu_linear_fwd(d_v2_act, W + L.val3_w, W + L.val3_b, d_vraw, B, 1, VAL_HID2, stream);
    }

    // Exact Analytical Backward Pass!
    void backward(int B, int R, bool use_soft_pi, bool use_qat, float val_scale, float label_smooth,
                  float* out_pol_loss = nullptr, float* out_val_loss = nullptr, bool use_tc = true) {
        const float* W = use_qat ? d_w_qat : d_w;
        int N = R * R, BN = B * N;
        float inv_B = 1.0f / (float)B;

        CUDA_CHECK(cudaMemsetAsync(d_g, 0, (size_t)L.total_params * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_loss_pol, 0, sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_loss_val, 0, sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_dhE, 0, (size_t)BN * D_E * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_dhO, 0, (size_t)BN * D_E * sizeof(float), stream));

        // 1. Policy & Value Losses
        k_policy_loss_bwd<<<B, 128, 0, stream>>>(
            d_pol_logits, d_ct, use_soft_pi ? nullptr : d_mv, use_soft_pi ? d_soft_pi : nullptr,
            d_probs, d_dlogits, d_loss_pol, B, N, label_smooth, inv_B);
        k_value_loss_bwd<<<(B + 255) / 256, 256, 0, stream>>>(
            d_vraw, d_vtgt, d_vw, d_vals, d_dvraw, d_loss_val, B, val_scale, inv_B);

        // 2. 8-Way Value Head Backward FIRST -> adds into d_dlogits, d_dvatt_logits, d_dhE, d_dhO
        gpu_linear_bwd_dw(d_dvraw, d_v2_act, d_g + L.val3_w, B, 1, VAL_HID2, stream);
        gpu_bias_grad(d_dvraw, d_g + L.val3_b, B, 1, stream);
        gpu_linear_bwd_dx(d_dvraw, W + L.val3_w, d_dv2, B, 1, VAL_HID2, false, stream);
        k_silu_bwd<<<(B * VAL_HID2 + 255) / 256, 256, 0, stream>>>(d_v2_pre, d_dv2, d_dv2, B * VAL_HID2);

        gpu_linear_bwd_dw(d_dv2, d_v1_act, d_g + L.val2_w, B, VAL_HID2, VAL_HID, stream);
        gpu_bias_grad(d_dv2, d_g + L.val2_b, B, VAL_HID2, stream);
        gpu_linear_bwd_dx(d_dv2, W + L.val2_w, d_dv1, B, VAL_HID2, VAL_HID, false, stream);
        k_silu_bwd<<<(B * VAL_HID + 255) / 256, 256, 0, stream>>>(d_v1_pre, d_dv1, d_dv1, B * VAL_HID);

        gpu_linear_bwd_dw(d_dv1, d_vin, d_g + L.val1_w, B, VAL_HID, 8 * D_E + chex8::POT_GLOB, stream);
        gpu_bias_grad(d_dv1, d_g + L.val1_b, B, VAL_HID, stream);
        gpu_linear_bwd_dx(d_dv1, W + L.val1_w, d_dvin, B, VAL_HID, 8 * D_E + chex8::POT_GLOB, false, stream);
        chex8::k_split_val_grad8<<<(B * 8 * D_E + 255) / 256, 256, 0, stream>>>(d_dvin, d_dpool, B, 8 * D_E);

        chex7::k_val_pool_8way_c2_bwd_dz<<<(BN * D_E + 255) / 256, 256, 0, stream>>>(
            d_zO, d_dpool, d_ct, d_probs, d_vatt_probs, d_vmax_idx, d_dhE, d_dhO, B, N, D_E);
        chex7::k_val_pool_8way_c2_bwd_att<<<B, 128, 0, stream>>>(
            d_zE, d_zO, d_dpool, d_probs, d_vatt_probs, d_dlogits, d_dvatt_logits, B, N, D_E);

        chex7::linear_bwd_dw(d_dvatt_logits, d_zE, d_g + L.vatt_w, BN, 1, D_E, false, stream);
        gpu_bias_grad(d_dvatt_logits, d_g + L.vatt_b, BN, 1, stream);
        gpu_linear_bwd_dx(d_dvatt_logits, W + L.vatt_w, d_dhE, BN, 1, D_E, true, stream);

        // 3. Policy Head Backward -> accum into d_dhE, d_dhO
        chex7::linear_bwd_dw(d_dlogits, d_pol1_act, d_g + L.pol2_w, BN, 1, POL_HID, false, stream);
        gpu_bias_grad(d_dlogits, d_g + L.pol2_b, BN, 1, stream);
        gpu_linear_bwd_dx(d_dlogits, W + L.pol2_w, d_dpol1, BN, 1, POL_HID, false, stream);
        k_silu_bwd<<<(BN * POL_HID + 255) / 256, 256, 0, stream>>>(d_pol1_pre, d_dpol1, d_dpol1, BN * POL_HID);
        chex7::linear_bwd_dw(d_dpol1, d_pol_col, d_g + L.pol1_w, BN, POL_HID, 7 * D_E, use_tc, stream);
        gpu_bias_grad(d_dpol1, d_g + L.pol1_b, BN, POL_HID, stream);
        chex7::linear_bwd_dx(d_dpol1, W + L.pol1_w, d_dpol_col, BN, POL_HID, 7 * D_E, false, use_tc, stream);
        chex7::k_c2_col2im_7<<<(BN * 2 * D_E + 255) / 256, 256, 0, stream>>>(d_dpol_col, d_dhE, d_dhO, B, D_E, D_E, R);

        // 4. Out Joint RMSNorm Backward -> d_dxE_cur, d_dxO_cur (= dL/dx[N_BLK])
        chex7::k_c2_joint_rmsnorm_bwd<<<(BN + 255) / 256, 256, 0, stream>>>(
            d_xE[N_BLK], d_xO[N_BLK], W + L.out_ng, W + L.out_ng + D_E, d_out_rstd,
            d_dhE, d_dhO, d_dxE_cur, d_dxO_cur, d_g + L.out_ng, d_g + L.out_ng + D_E, BN, D_E, 0, 0);

        // 5. Reverse-Time Backward through Stage 1: 3 UNTIED Deep Cross-Channel Blocks
        for (int u = N_UNTIED - 1; u >= 0; --u) {
            int k = K_PDE + u;
            const auto& bo = L.blk[u];
            const auto& a = ua[u];

            // 5a. Sub-layer B (Coupled SwiGLU) Backward -> d_dxE_prev, d_dxO_prev (= dL/dxm)
            chex8::k_c2_ls_res_bwd<<<B, D_E, 0, stream>>>(
                a.fchE, a.fchO, W + bo.ls_ch, W + bo.ls_ch + D_E, nullptr,
                d_dxE_cur, d_dxO_cur, d_dxE_prev, d_dxO_prev, d_dfE, d_dfO,
                d_g + bo.ls_ch, d_g + bo.ls_ch + D_E, nullptr, B, N, D_E);

            chex7::linear_bwd_dw(d_dfE, a.actE, d_g + bo.f2_e, BN, D_E, FFN_E, use_tc, stream);
            gpu_bias_grad(d_dfE, d_g + bo.f2_eb, BN, D_E, stream);
            chex7::linear_bwd_dx(d_dfE, W + bo.f2_e, d_dactE, BN, D_E, FFN_E, false, use_tc, stream);
            chex7::linear_bwd_dw(d_dfO, a.actO, d_g + bo.f2_o, BN, D_E, FFN_E, use_tc, stream);
            chex7::linear_bwd_dx(d_dfO, W + bo.f2_o, d_dactO, BN, D_E, FFN_E, false, use_tc, stream);

            chex7::k_c2_swiglu_bwd<<<(BN * FFN_E + 255) / 256, 256, 0, stream>>>(a.ugE, a.ugO, d_dactE, d_dactO, d_dugE, d_dugO, BN, FFN_E);

            // f1_e & f1_o are 0-byte frozen Haar-orthogonal PRNG frames (skip dW GEMM; keep bias grad & dX!)
            gpu_bias_grad(d_dugE, d_g + bo.f1_eb, BN, 2 * FFN_E, stream);
            chex7::linear_bwd_dx(d_dugE, W + bo.f1_e, d_dxnE, BN, 2 * FFN_E, D_E, false, use_tc, stream);
            chex7::linear_bwd_dx(d_dugO, W + bo.f1_o, d_dxnO, BN, 2 * FFN_E, D_E, false, use_tc, stream);

            chex7::k_c2_joint_rmsnorm_bwd<<<(BN + 255) / 256, 256, 0, stream>>>(
                a.xmE, a.xmO, W + bo.ng2, W + bo.ng2 + D_E, a.rstd2,
                d_dxnE, d_dxnO, d_dxE_prev, d_dxO_prev, d_g + bo.ng2, d_g + bo.ng2 + D_E, BN, D_E, 0, 1);
            std::swap(d_dxE_cur, d_dxE_prev);
            std::swap(d_dxO_cur, d_dxO_prev);

            // 5b. Sub-layer A (Cross-Channel 7-Tap + 13-Tap DW + Optional Att) Backward
            chex8::k_c2_ls_res_bwd<<<B, D_E, 0, stream>>>(
                a.fspE, a.fspO, W + bo.ls_sp, W + bo.ls_sp + D_E, nullptr,
                d_dxE_cur, d_dxO_cur, d_dxE_prev, d_dxO_prev, d_dfE, d_dfO,
                d_g + bo.ls_sp, d_g + bo.ls_sp + D_E, nullptr, B, N, D_E);

            CUDA_CHECK(cudaMemsetAsync(d_dhE, 0, (size_t)BN * D_E * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_dhO, 0, (size_t)BN * D_E * sizeof(float), stream));

            // Path 1 Backward: Cross-Channel 7-Tap Bottleneck
            chex7::linear_bwd_dw(d_dfE, a.c7_actE, d_g + bo.up_e, BN, D_E, C_MID, use_tc, stream);
            gpu_bias_grad(d_dfE, d_g + bo.up_eb, BN, D_E, stream);
            chex7::linear_bwd_dx(d_dfE, W + bo.up_e, d_dc7E, BN, D_E, C_MID, false, use_tc, stream);
            chex7::linear_bwd_dw(d_dfO, a.c7_actO, d_g + bo.up_o, BN, D_E, C_MID, use_tc, stream);
            chex7::linear_bwd_dx(d_dfO, W + bo.up_o, d_dc7O, BN, D_E, C_MID, false, use_tc, stream);

            chex8::k_c2_parity_silu_bwd<<<(BN * C_MID + 255) / 256, 256, 0, stream>>>(
                a.c7_preE, a.c7_preO, d_dc7E, d_dc7O, d_dc7E, d_dc7O, BN * C_MID);

            chex7::linear_bwd_dw(d_dc7E, a.colE, d_g + bo.c7_e, BN, C_MID, 7 * C_MID, use_tc, stream);
            gpu_bias_grad(d_dc7E, d_g + bo.c7_eb, BN, C_MID, stream);
            chex7::linear_bwd_dx(d_dc7E, W + bo.c7_e, d_dcolE, BN, C_MID, 7 * C_MID, false, use_tc, stream);
            chex7::linear_bwd_dw(d_dc7O, a.colO, d_g + bo.c7_o, BN, C_MID, 7 * C_MID, use_tc, stream);
            chex7::linear_bwd_dx(d_dc7O, W + bo.c7_o, d_dcolO, BN, C_MID, 7 * C_MID, false, use_tc, stream);

            CUDA_CHECK(cudaMemsetAsync(d_ddnE, 0, (size_t)BN * C_MID * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_ddnO, 0, (size_t)BN * C_MID * sizeof(float), stream));
            chex7::k_c2_col2im_7<<<(BN * 2 * C_MID + 255) / 256, 256, 0, stream>>>(d_dcolE, d_ddnE, d_ddnO, B, C_MID, C_MID, R);
            chex7::k_c2_col2im_7<<<(BN * 2 * C_MID + 255) / 256, 256, 0, stream>>>(d_dcolO, d_ddnO, d_ddnE, B, C_MID, C_MID, R);

            // dn_e & dn_o are 0-byte frozen Haar-orthogonal PRNG frames (skip dW GEMM; keep bias grad & dX!)
            gpu_bias_grad(d_ddnE, d_g + bo.dn_eb, BN, C_MID, stream);
            chex7::linear_bwd_dx(d_ddnE, W + bo.dn_e, d_dhE, BN, C_MID, D_E, true, use_tc, stream);
            chex7::linear_bwd_dx(d_ddnO, W + bo.dn_o, d_dhO, BN, C_MID, D_E, true, use_tc, stream);

            // Path 2 Backward: 13-Tap Hex+2-Bridge Depthwise Skip (uses d_dfE, d_dfO directly!)
            chex7::k_c2_dw_hex_bwd_dw<7, 1><<<dim3(B, 1), D_E, 0, stream>>>(a.hE, a.hO, d_dfE, d_dfO, d_g + bo.dw_e, d_g + bo.dw_o, B, R, D_E);
            chex7::k_c2_dw_hex_bwd_dx<7, 1><<<(BN * D_E + 255) / 256, 256, 0, stream>>>(d_dfE, d_dfO, W + bo.dw_e, W + bo.dw_o, d_dhE, d_dhO, B, R, D_E);

            // Path 3 Backward (B1 only): 4-Head Faraid-Yukawa Attention
            if (bo.has_att) {
                chex7::linear_bwd_dw(d_dfE, a.attE, d_g + bo.ao_e, BN, D_E, ATT_DV, use_tc, stream);
                gpu_bias_grad(d_dfE, d_g + bo.ao_eb, BN, D_E, stream);
                chex7::linear_bwd_dx(d_dfE, W + bo.ao_e, d_dattE, BN, D_E, ATT_DV, false, use_tc, stream);
                chex7::linear_bwd_dw(d_dfO, a.attO, d_g + bo.ao_o, BN, D_E, ATT_DV, use_tc, stream);
                chex7::linear_bwd_dx(d_dfO, W + bo.ao_o, d_dattO, BN, D_E, ATT_DV, false, use_tc, stream);

                chex7::k_faraid_yukawa_att_bwd<<<B * 4, 128, 0, stream>>>(
                    a.qkvE, a.qkvO, d_ct, W + bo.att_p, a.attE, a.attO, d_dattE, d_dattO,
                    d_dqkvE, d_dqkvO, d_g + bo.att_p, B, R);

                chex7::linear_bwd_dw(d_dqkvE, a.hE, d_g + bo.qkv_e, BN, ATT_QKV, D_E, use_tc, stream);
                gpu_bias_grad(d_dqkvE, d_g + bo.qkv_eb, BN, ATT_QKV, stream);
                chex7::linear_bwd_dx(d_dqkvE, W + bo.qkv_e, d_dhE, BN, ATT_QKV, D_E, true, use_tc, stream);
                chex7::linear_bwd_dw(d_dqkvO, a.hO, d_g + bo.qkv_o, BN, ATT_QKV, D_E, use_tc, stream);
                chex7::linear_bwd_dx(d_dqkvO, W + bo.qkv_o, d_dhO, BN, ATT_QKV, D_E, true, use_tc, stream);
            }

            chex7::k_c2_cond_dirichlet_act_bwd<<<B, D_E, 0, stream>>>(
                a.xn1E, a.xn1O, a.preE, a.preO, d_ct, W + bo.cg, d_dhE, d_dhO,
                d_dxnE, d_dxnO, d_g + bo.cg, d_g + bo.cb, d_g + bo.eb, B, R, D_E);
            chex7::k_c2_joint_rmsnorm_bwd<<<(BN + 255) / 256, 256, 0, stream>>>(
                d_xE[k], d_xO[k], W + bo.ng1, W + bo.ng1 + D_E, a.rstd1,
                d_dxnE, d_dxnO, d_dxE_prev, d_dxO_prev, d_g + bo.ng1, d_g + bo.ng1 + D_E, BN, D_E, 0, 1);
            std::swap(d_dxE_cur, d_dxE_prev);
            std::swap(d_dxO_cur, d_dxO_prev);
        }

        // 6. Reverse-Time Backward through Stage 0: K_PDE = 5 Sequential PDE Steps
        {
            const auto& so = L.pde;
            for (int k = K_PDE - 1; k >= 0; --k) {
                const auto& a = pa[k];

                // 6a. Sub-layer B (Coupled SwiGLU) Backward
                chex8::k_c2_ls_res_bwd<<<B, D_E, 0, stream>>>(
                    a.fchE, a.fchO, W + so.ls_ch, W + so.ls_ch + D_E, W + so.dt_ch + k,
                    d_dxE_cur, d_dxO_cur, d_dxE_prev, d_dxO_prev, d_dfE, d_dfO,
                    d_g + so.ls_ch, d_g + so.ls_ch + D_E, d_g + so.dt_ch + k, B, N, D_E);

                chex7::linear_bwd_dw(d_dfE, a.actE, d_g + so.f2_e, BN, D_E, FFN_E, use_tc, stream);
                gpu_bias_grad(d_dfE, d_g + so.f2_eb, BN, D_E, stream);
                chex7::linear_bwd_dx(d_dfE, W + so.f2_e, d_dactE, BN, D_E, FFN_E, false, use_tc, stream);
                chex7::linear_bwd_dw(d_dfO, a.actO, d_g + so.f2_o, BN, D_E, FFN_E, use_tc, stream);
                chex7::linear_bwd_dx(d_dfO, W + so.f2_o, d_dactO, BN, D_E, FFN_E, false, use_tc, stream);

                chex7::k_c2_swiglu_bwd<<<(BN * FFN_E + 255) / 256, 256, 0, stream>>>(a.ugE, a.ugO, d_dactE, d_dactO, d_dugE, d_dugO, BN, FFN_E);

                // pde.f1_e & pde.f1_o are 0-byte frozen Haar-orthogonal PRNG frames (skip dW GEMM; keep bias grad & dX!)
                gpu_bias_grad(d_dugE, d_g + so.f1_eb, BN, 2 * FFN_E, stream);
                chex7::linear_bwd_dx(d_dugE, W + so.f1_e, d_dxnE, BN, 2 * FFN_E, D_E, false, use_tc, stream);
                chex7::linear_bwd_dx(d_dugO, W + so.f1_o, d_dxnO, BN, 2 * FFN_E, D_E, false, use_tc, stream);

                chex7::k_c2_joint_rmsnorm_bwd<<<(BN + 255) / 256, 256, 0, stream>>>(
                    a.xmE, a.xmO, W + so.ng2, W + so.ng2 + D_E, a.rstd2,
                    d_dxnE, d_dxnO, d_dxE_prev, d_dxO_prev, d_g + so.ng2, d_g + so.ng2 + D_E, BN, D_E, 0, 1);
                std::swap(d_dxE_cur, d_dxE_prev);
                std::swap(d_dxO_cur, d_dxO_prev);

                // 6b. Sub-layer A (19-Tap DW + PW + 3-Axis WY) Backward
                chex8::k_c2_ls_res_bwd<<<B, D_E, 0, stream>>>(
                    a.fspE, a.fspO, W + so.ls_sp, W + so.ls_sp + D_E, W + so.dt_sp + k,
                    d_dxE_cur, d_dxO_cur, d_dxE_prev, d_dxO_prev, d_dfE, d_dfO,
                    d_g + so.ls_sp, d_g + so.ls_sp + D_E, d_g + so.dt_sp + k, B, N, D_E);

                CUDA_CHECK(cudaMemsetAsync(d_dhE, 0, (size_t)BN * D_E * sizeof(float), stream));
                CUDA_CHECK(cudaMemsetAsync(d_dhO, 0, (size_t)BN * D_E * sizeof(float), stream));

                // 19-Tap DW + PW Backward
                chex7::linear_bwd_dw(d_dfE, a.dwE, d_g + so.pw_e, BN, D_E, D_E, use_tc, stream);
                gpu_bias_grad(d_dfE, d_g + so.pw_eb, BN, D_E, stream);
                chex7::linear_bwd_dx(d_dfE, W + so.pw_e, d_ddwE, BN, D_E, D_E, false, use_tc, stream);
                chex7::linear_bwd_dw(d_dfO, a.dwO, d_g + so.pw_o, BN, D_E, D_E, use_tc, stream);
                chex7::linear_bwd_dx(d_dfO, W + so.pw_o, d_ddwO, BN, D_E, D_E, false, use_tc, stream);

                chex7::k_c2_dw_hex_bwd_dw<10, 1><<<dim3(B, 1), D_E, 0, stream>>>(a.hE, a.hO, d_ddwE, d_ddwO, d_g + so.dw_e, d_g + so.dw_o, B, R, D_E);
                chex7::k_c2_dw_hex_bwd_dx<10, 1><<<(BN * D_E + 255) / 256, 256, 0, stream>>>(d_ddwE, d_ddwO, W + so.dw_e, W + so.dw_o, d_dhE, d_dhO, B, R, D_E);

                // 3-Axis Householder-WY Backward
                chex7::linear_bwd_dw(d_dfE, a.wy_catE, d_g + so.wyo_e, BN, D_E, 6 * D_WY, use_tc, stream);
                gpu_bias_grad(d_dfE, d_g + so.wyo_eb, BN, D_E, stream);
                chex7::linear_bwd_dx(d_dfE, W + so.wyo_e, d_dcatE, BN, D_E, 6 * D_WY, false, use_tc, stream);
                chex7::linear_bwd_dw(d_dfO, a.wy_catO, d_g + so.wyo_o, BN, D_E, 3 * D_WY, false, stream);
                gpu_linear_bwd_dx(d_dfO, W + so.wyo_o, d_dcatO, BN, D_E, 3 * D_WY, false, stream);

                CUDA_CHECK(cudaMemsetAsync(d_dvE, 0, (size_t)BN * D_WY * sizeof(float), stream));
                CUDA_CHECK(cudaMemsetAsync(d_dvO, 0, (size_t)BN * D_WY * sizeof(float), stream));
                CUDA_CHECK(cudaMemsetAsync(d_du,  0, (size_t)BN * D_WY * sizeof(float), stream));
                CUDA_CHECK(cudaMemsetAsync(d_dbeta, 0, (size_t)BN * sizeof(float), stream));
                CUDA_CHECK(cudaMemsetAsync(d_ddec,  0, (size_t)BN * sizeof(float), stream));
                chex7::k_wy_3axis_c2_bwd<<<B, 64, 0, stream>>>(
                    a.wy_vE, a.wy_vO, a.wy_u, a.wy_b, a.wy_d, a.wy_catE, a.wy_catO,
                    d_dcatE, d_dcatO, d_dvE, d_dvO, d_du, d_dbeta, d_ddec, B, D_WY, R);

                k_wy_prep_bwd<<<(BN + 255) / 256, 256, 0, stream>>>(
                    a.wy_projE, a.wy_u, a.wy_unorm, d_dvE, d_du, d_dbeta, d_ddec, d_dprojE, BN, D_WY);
                chex7::linear_bwd_dw(d_dprojE, a.hE, d_g + so.wyi_e, BN, 2 * D_WY + 2, D_E, false, stream);
                gpu_bias_grad(d_dprojE, d_g + so.wyi_eb, BN, 2 * D_WY + 2, stream);
                gpu_linear_bwd_dx(d_dprojE, W + so.wyi_e, d_dhE, BN, 2 * D_WY + 2, D_E, true, stream);
                chex7::linear_bwd_dw(d_dvO, a.hO, d_g + so.wyi_o, BN, D_WY, D_E, false, stream);
                gpu_linear_bwd_dx(d_dvO, W + so.wyi_o, d_dhO, BN, D_WY, D_E, true, stream);

                chex7::k_c2_cond_dirichlet_act_bwd<<<B, D_E, 0, stream>>>(
                    a.xn1E, a.xn1O, a.preE, a.preO, d_ct, W + so.cg, d_dhE, d_dhO,
                    d_dxnE, d_dxnO, d_g + so.cg, d_g + so.cb, d_g + so.eb, B, R, D_E);
                chex7::k_c2_joint_rmsnorm_bwd<<<(BN + 255) / 256, 256, 0, stream>>>(
                    d_xE[k], d_xO[k], W + so.ng1, W + so.ng1 + D_E, a.rstd1,
                    d_dxnE, d_dxnO, d_dxE_prev, d_dxO_prev, d_g + so.ng1, d_g + so.ng1 + D_E, BN, D_E, 0, 1);
                std::swap(d_dxE_cur, d_dxE_prev);
                std::swap(d_dxO_cur, d_dxO_prev);
            }
        }

        // 7. Stem Backward!
        chex7::k_c2_joint_rmsnorm_bwd<<<(BN + 255) / 256, 256, 0, stream>>>(
            d_stem_pe, d_stem_po, W + L.stem_ng, W + L.stem_ng + D_E, d_stem_rstd,
            d_dxE_cur, d_dxO_cur, d_dhE, d_dhO, d_g + L.stem_ng, d_g + L.stem_ng + D_E, BN, D_E, 1, 0);
        constexpr int STEM_EW = 4 * chex8::IN_E + 3 * chex8::IN_O;
        constexpr int STEM_OW = 4 * chex8::IN_O + 3 * chex8::IN_E;
        chex7::linear_bwd_dw(d_dhE, d_col_se, d_g + L.stem_ew, BN, D_E, STEM_EW, false, stream);
        gpu_bias_grad(d_dhE, d_g + L.stem_eb, BN, D_E, stream);
        chex7::linear_bwd_dw(d_dhO, d_col_so, d_g + L.stem_ow, BN, D_E, STEM_OW, false, stream);

        if (out_pol_loss || out_val_loss) {
            float lp = 0.0f, lv = 0.0f;
            CUDA_CHECK(cudaMemcpyAsync(&lp, d_loss_pol, sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(&lv, d_loss_val, sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (out_pol_loss) *out_pol_loss = lp;
            if (out_val_loss) *out_val_loss = lv;
        }
    }

    // Pure-CUDA Hybrid muP Muon-NS5 + AdamW Step!
    float last_gnorm = 0.0f;
    int skipped_steps = 0;
    void muon_adamw_step(float lr_adam, float lr_muon, float wd = 2e-4f, float clip_norm = 1.5f,
                         float ema_decay = 0.996f, bool enable_muon = true) {
        opt_step++;
        CUDA_CHECK(cudaMemsetAsync(d_gnorm, 0, sizeof(float), stream));
        k_grad_norm_sq<<<64, 256, 0, stream>>>(d_g, d_gnorm, L.total_params);
        float gsq = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&gsq, d_gnorm, sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!std::isfinite(gsq) || gsq > 1e8f) { opt_step--; skipped_steps++; return; }
        float gn = std::sqrt(gsq);
        last_gnorm = gn;
        float g_scale = (gn > clip_norm && gn > 1e-9f) ? (clip_norm / gn) : 1.0f;
        float b1 = 0.9f, b2 = 0.999f;
        float bc1 = 1.0f - std::pow(b1, (float)opt_step);
        float bc2 = 1.0f - std::pow(b2, (float)opt_step);
        float ed = std::min(ema_decay, (1.0f + (float)opt_step) / (10.0f + (float)opt_step));

        if (enable_muon && n_muon_mats > 0) {
            chex8::k_adamw_ema_masked_step<<<(L.total_params + 255) / 256, 256, 0, stream>>>(
                d_w, d_w_ema, d_m, d_v, d_g, d_decay_mask, d_muon_mask,
                lr_adam, wd, b1, b2, bc1, bc2, g_scale, ed, L.total_params);
            chex8::k_muon_ns5_mup_batched<<<n_muon_mats, 256, 0, stream>>>(
                d_w, d_w_ema, d_m, d_g, d_muon_x, d_muon_y, d_muon_descs, n_muon_mats,
                lr_muon, 0.005f, 0.92f, g_scale, ed);
        } else {
            k_adamw_ema_step<<<(L.total_params + 255) / 256, 256, 0, stream>>>(
                d_w, d_w_ema, d_m, d_v, d_g, d_decay_mask,
                lr_adam, wd, b1, b2, bc1, bc2, g_scale, ed, L.total_params);
        }
    }

    void launch_eval_tc_async(int B, int R, const uint8_t* h_ct_pinned, float* h_p_pinned, float* h_v_pinned) {
        int N = R * R;
        if (!tc_weights_ready) prepare_tc_weights(d_w);
        int B_cap = (B <= 1) ? 1 : ((B <= 2) ? 2 : ((B <= 4) ? 4 : ((B <= 8) ? 8 :
                    ((B <= 12) ? 12 : ((B <= 16) ? 16 : ((B <= 24) ? 24 : ((B <= 32) ? 32 : ((B <= 64) ? 64 : max_B))))))));
        if (B_cap > max_B) B_cap = max_B;
        cudaGraphExec_t exec = nullptr;
        for (int i = 0; i < n_graphs; ++i) {
            if (graphs[i].B == B_cap && graphs[i].R == R) { exec = graphs[i].exec; break; }
        }
        if (!exec && n_graphs < 24) {
            CUDA_CHECK(cudaMemsetAsync(d_ct, 2, (size_t)B_cap * N, stream));
            forward_infer_tc(B_cap, R, d_w);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaGraph_t gr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            forward_infer_tc(B_cap, R, d_w);
            CUDA_CHECK(cudaStreamEndCapture(stream, &gr));
            CUDA_CHECK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
            cudaGraphDestroy(gr);
            graphs[n_graphs++] = {B_cap, R, exec};
        }
        CUDA_CHECK(cudaMemcpyAsync(d_ct, h_ct_pinned, (size_t)B * N, cudaMemcpyHostToDevice, stream));
        if (B < B_cap) CUDA_CHECK(cudaMemsetAsync(d_ct + (size_t)B * N, 2, (size_t)(B_cap - B) * N, stream));
        if (exec) CUDA_CHECK(cudaGraphLaunch(exec, stream));
        else      forward_infer_tc(B, R, d_w);
        CUDA_CHECK(cudaMemcpyAsync(h_p_pinned, d_probs, (size_t)B * N * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_v_pinned, d_vals, (size_t)B * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }

    void sync_eval_tc() { CUDA_CHECK(cudaStreamSynchronize(stream)); }

    void eval_batch(int B, int R, const uint8_t* h_ct, float* h_probs, float* h_vals,
                    const float* W_use, bool use_qat = false) {
        int N = R * R;
        if (!use_qat && W_use == d_w) {
            std::memcpy(h_ct_pin[0], h_ct, (size_t)B * N);
            launch_eval_tc_async(B, R, h_ct_pin[0], h_p_pin[0], h_v_pin[0]);
            sync_eval_tc();
            std::memcpy(h_probs, h_p_pin[0], (size_t)B * N * sizeof(float));
            std::memcpy(h_vals, h_v_pin[0], (size_t)B * sizeof(float));
            return;
        }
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

    // Save/Load compact QLoRA NF4 g=32 + FP16 `.chex9` binary (0 bytes for Haar-Ortho PRNG spans!)
    bool save_chex8(const std::string& path, const float* W_src) {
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
        uint32_t n_stored_spans = 0;
        for (const auto& s : L.spans) if (!s.peeled) n_stored_spans++;
        uint32_t hdr[16] = {CHEX9_MAGIC, 9, 2 * D_E, C_MID, N_BLK, chex8::IN_E + chex8::IN_O, n_stored_spans, 32, (uint32_t)L.stored_params()};
        f.write((char*)hdr, 64);
        for (const auto& s : L.spans) {
            if (s.peeled) continue; // 0 stored bytes — exact FP32 Haar-Ortho regenerated on load!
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

    bool load_chex8(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[16]; f.read((char*)hdr, 64);
        if (hdr[0] != CHEX9_MAGIC) return false;
        static const float lut[16] = {
            -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
            -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
            0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
            0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
        };
        std::vector<float> hw(L.total_params, 0.0f);
        for (size_t si = 0; si < L.spans.size(); ++si) {
            const auto& s = L.spans[si];
            if (s.peeled) {
                fill_haar_ortho_prng(hw.data() + s.offset, s.rows, s.cols,
                                     0xC4B9BEEFCAFE0000ULL ^ ((uint64_t)(si + 1) * 0x9E3779B97F4A7C15ULL));
                continue;
            }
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
        tc_weights_ready = false;
        return true;
    }
};

// =============================================================================
// 3. Zero-Python S6DT Evaluator, Exact C2 Symmetry Audit & Gradient Audit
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
        ct.resize((size_t)ns * N); v_raw.resize(ns); best_mask.resize((size_t)ns * N);
        f.read((char*)ct.data(), ct.size());
        f.seekg((size_t)ns * N * 2 + (size_t)ns * 4, std::ios::cur);
        f.read((char*)v_raw.data(), ns * 4);
        f.seekg((size_t)ns * 8 + ns, std::ios::cur);
        f.read((char*)best_mask.data(), best_mask.size());
        return true;
    }
};

struct EvalMetrics { double t1, t3, vs, mae, ill, bps; };
static EvalMetrics run_s6dt_eval(CarbonHexV8& net, const S6EvalSet& ds, const float* W, bool use_qat) {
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
            int b1 = 0, b2 = 0, b3 = 0; float p1 = -1, p2 = -1, p3 = -1;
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

static int run_sym_and_grad_check() {
    std::printf("==========================================================================\n");
    std::printf("CarbonHex V9 Exact C2 Symmetry & Central Finite-Difference Gradient Audit\n");
    std::printf("==========================================================================\n");
    CarbonHexV8 net;
    net.init(8, 123);
    std::printf("  Effective Params: %d (%d stored + %d 0-byte Haar-Ortho PRNG) | Packed NF4+FP16 Size: %zu B = %.2f KiB (<= 124.4 KiB cap!)\n",
                net.L.total_params, net.L.stored_params(), net.L.peeled_params(),
                net.L.packed_nf4_bytes(), net.L.packed_nf4_bytes() / 1024.0);

    // 1. Exact C2 180-deg Equivariance Test on BOTH 11x11 and 9x9, FP32 & WMMA-TC!
    std::mt19937 rng(777);
    double max_p_err = 0.0, max_v_err = 0.0, max_tc_err = 0.0;
    for (int R : {11, 9}) {
        int N = R * R;
        std::vector<uint8_t> ct(8 * N);
        for (int b = 0; b < 4; ++b) {
            for (int i = 0; i < N; ++i) ct[b * N + i] = (uint8_t)(rng() % 3);
            for (int i = 0; i < N; ++i) ct[(b + 4) * N + i] = ct[b * N + (N - 1 - i)];
        }
        std::vector<float> p_fp(8 * N), v_fp(8), p_tc(8 * N), v_tc(8);
        net.eval_batch(8, R, ct.data(), p_fp.data(), v_fp.data(), net.d_w_ema, false);
        net.eval_batch(8, R, ct.data(), p_tc.data(), v_tc.data(), net.d_w, false);
        for (int b = 0; b < 4; ++b) {
            max_v_err  = std::max(max_v_err,  (double)std::fabs(v_fp[b] - v_fp[b + 4]));
            max_tc_err = std::max(max_tc_err, (double)std::fabs(v_fp[b] - v_tc[b]));
            for (int i = 0; i < N; ++i) {
                max_p_err  = std::max(max_p_err,  (double)std::fabs(p_fp[b * N + i] - p_fp[(b + 4) * N + (N - 1 - i)]));
                max_tc_err = std::max(max_tc_err, (double)std::fabs(p_fp[b * N + i] - p_tc[b * N + i]));
            }
        }
    }
    bool sym_ok = (max_p_err < 1e-4 && max_v_err < 1e-4 && max_tc_err < 5e-3);
    std::printf("  [C2 Symmetry 11x11 & 9x9] max_p_err=%.2e max_v_err=%.2e | WMMA-TC max_diff=%.2e -> %s\n",
                max_p_err, max_v_err, max_tc_err, sym_ok ? "PASS" : "FAIL");

    // 2. Central Finite-Difference Gradient Check across EVERY SINGLE tensor span!
    int B = 4, R = 11, N = 121;
    std::vector<uint8_t> hct(B * N);
    std::vector<float> hpi(B * N, 0.0f), hvt(B), hvw(B, 1.0f);
    for (int b = 0; b < B; ++b) {
        int leg = 0;
        for (int i = 0; i < N; ++i) { hct[b * N + i] = (uint8_t)(rng() % 3); if (hct[b * N + i] == 2) leg++; }
        if (leg == 0) { hct[b * N] = 2; leg = 1; }
        int first_leg = 0; for (int i = 0; i < N; ++i) if (hct[b * N + i] == 2) { first_leg = i; break; }
        hpi[b * N + first_leg] = 1.0f;
        hvt[b] = (b % 2 == 0) ? 0.65f : -0.45f;
    }
    CUDA_CHECK(cudaMemcpy(net.d_ct, hct.data(), B * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(net.d_soft_pi, hpi.data(), B * N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(net.d_vtgt, hvt.data(), B * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(net.d_vw, hvw.data(), B * 4, cudaMemcpyHostToDevice));

    // Perturb zero-init biases slightly so every gradient path is non-degenerate
    std::vector<float> hw(net.L.total_params);
    CUDA_CHECK(cudaMemcpy(hw.data(), net.d_w, hw.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < hw.size(); ++i) if (hw[i] == 0.0f) hw[i] = ((rng() % 1000) / 1000.0f - 0.5f) * 0.04f;
    CUDA_CHECK(cudaMemcpy(net.d_w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));

    auto eval_loss_fp64 = [&](bool use_tc) -> double {
        net.forward(B, R, net.d_w, false, use_tc);
        std::vector<float> hlog(B * N), hvr(B);
        CUDA_CHECK(cudaMemcpy(hlog.data(), net.d_pol_logits, B * N * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hvr.data(), net.d_vraw, B * 4, cudaMemcpyDeviceToHost));
        double tot = 0.0;
        for (int b = 0; b < B; ++b) {
            double mx = -1e30;
            for (int i = 0; i < N; ++i) if (hct[b * N + i] == 2) mx = std::max(mx, (double)hlog[b * N + i]);
            double s = 0.0;
            for (int i = 0; i < N; ++i) if (hct[b * N + i] == 2) s += std::exp((double)hlog[b * N + i] - mx);
            double lse = mx + std::log(s);
            for (int i = 0; i < N; ++i)
                if (hct[b * N + i] == 2 && hpi[b * N + i] > 0.0f)
                    tot += -(double)hpi[b * N + i] * ((double)hlog[b * N + i] - lse) / (double)B;
            double rv = (double)hvr[b], v = std::tanh(rv), tgt = (double)hvt[b];
            double p01 = 1.0 / (1.0 + std::exp(-2.0 * rv)), t01 = 0.5 * (tgt + 1.0);
            double bce = -(t01 * std::log(std::max(p01, 1e-12)) + (1.0 - t01) * std::log(std::max(1.0 - p01, 1e-12)));
            double mse = (v - tgt) * (v - tgt);
            tot += 4.0 * (0.6 * bce + 0.4 * mse) / (double)B;
        }
        return tot;
    };

    int passed = 0, total = 0;
    double max_rel = 0.0;
    for (bool use_tc : {false, true}) {
        net.forward(B, R, net.d_w, false, use_tc);
        net.backward(B, R, true, false, 4.0f, 0.0f, nullptr, nullptr, use_tc);
        std::vector<float> hg(net.L.total_params);
        CUDA_CHECK(cudaMemcpy(hg.data(), net.d_g, hg.size() * 4, cudaMemcpyDeviceToHost));
        double eps = 2.5e-3;
        int sp_pass = 0, sp_tot = 0;
        for (const auto& sp : net.L.spans) {
            if (sp.peeled) {
                float mx_g = 0.0f;
                for (int k = 0; k < sp.size; ++k) mx_g = std::max(mx_g, std::fabs(hg[sp.offset + k]));
                if (mx_g == 0.0f) sp_pass++;
                else std::printf("    [FAIL peeled tc=%d] %-16s expected zero grad, got %.3e\n", (int)use_tc, sp.name.c_str(), mx_g);
                sp_tot++;
                continue;
            }
            int idx = sp.offset;
            for (int k = 0; k < std::min(sp.size, 512); ++k)
                if (std::fabs(hg[sp.offset + k]) > std::fabs(hg[idx])) idx = sp.offset + k;
            float orig = hw[idx];
            float p_plus = orig + (float)eps, p_minus = orig - (float)eps;
            CUDA_CHECK(cudaMemcpy(net.d_w + idx, &p_plus, 4, cudaMemcpyHostToDevice));
            double lp = eval_loss_fp64(false);
            CUDA_CHECK(cudaMemcpy(net.d_w + idx, &p_minus, 4, cudaMemcpyHostToDevice));
            double lm = eval_loss_fp64(false);
            CUDA_CHECK(cudaMemcpy(net.d_w + idx, &orig, 4, cudaMemcpyHostToDevice));
            double num = (lp - lm) / (2.0 * eps);
            double ana = (double)hg[idx];
            double rel = std::fabs(ana - num) / std::max(1e-4, std::fabs(ana) + std::fabs(num));
            double thr = use_tc ? 0.04 : 0.015;
            bool ok = (rel < thr) || (std::fabs(ana - num) < 2e-5);
            if (!ok) {
                std::printf("    [FAIL tc=%d] %-16s idx=%d ana=%.6e num=%.6e rel=%.4f\n",
                            (int)use_tc, sp.name.c_str(), idx - sp.offset, ana, num, rel);
            } else {
                sp_pass++;
            }
            max_rel = std::max(max_rel, rel);
            sp_tot++;
        }
        std::printf("  [GradCheck tc=%d] %d / %d spans PASS!\n", (int)use_tc, sp_pass, sp_tot);
        passed += sp_pass; total += sp_tot;
    }
    std::printf("  OVERALL: Sym=%s | Grads=%d/%d (max_rel=%.5f)\n",
                sym_ok ? "PASS" : "FAIL", passed, total, max_rel);
    return (sym_ok && passed == total) ? 0 : 1;
}

// =============================================================================
// 4. Zero-Livelock + Exact Hex Transposition DAG MCTS + Solver v3 + Self-Play RL
// =============================================================================
namespace hex_sp {
static constexpr int R = 11, N = 121;
static constexpr int DR[6] = {-1, -1, 0, 0, 1, 1};
static constexpr int DC[6] = {0, 1, -1, 1, -1, 0};
static constexpr int CYC_DR[6] = {-1, -1, 0, 1, 1, 0};
static constexpr int CYC_DC[6] = {0, 1, 1, 0, -1, -1};
static constexpr int BR_DR[6]  = {-2, -1, 1, 2, 1, -1};
static constexpr int BR_DC[6]  = {1, 2, 1, -1, -2, -1};
static inline int tr_sq(int sq) { return (sq % R) * R + (sq / R); }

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
    bool has_vc_win(uint8_t who, int max_budget = 5000) const {
        uint8_t tb[N], buf[N];
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < R; ++c) {
                uint8_t v = (who == 1) ? cell[r * R + c] : cell[c * R + r];
                tb[r * R + c] = (v == who) ? 1 : (v != 0 ? 2 : 0);
            }
        int budget = max_budget;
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
struct Node {
    Board board;
    bool expanded = false;
    int32_t parent = -1;
    int32_t visits = 0, vloss = 0, first_edge = 0;
    int16_t num_edges = 0;
    int8_t term = 0;
    float raw_v = 0.0f;
    double vsum = 0.0, v2sum = 0.0;
};
struct Pending { int32_t nidx; int16_t plen; int32_t pn[128], pe[128]; };
struct NnCacheEntry { uint64_t key = 0; uint8_t ct[N]; float probs[N]; float val = 0.0f; bool valid = false; };

struct MctsTree {
    static constexpr size_t CACHE_SZ = 32768;
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    std::vector<NnCacheEntry> nn_cache;
    std::unordered_map<uint64_t, int32_t> dag_tt;
    int32_t root = 0;
    bool use_dyncpuct = true;
    bool use_async_mcts = true;
    bool use_bg_dfpn = true;
    int64_t evals = 0, cache_hits = 0, dag_hits = 0;
    const std::atomic<int8_t>* root_loss_shield = nullptr;
    carbon_hex::HSearcher hsearch;
    carbon_hex::DfpnSolver dfpn;

    MctsTree() : nn_cache(CACHE_SZ) { nodes.reserve(32768); edges.reserve(32768 * 32); dag_tt.reserve(32768); reset(); }
    static uint64_t hash_ct(const uint8_t* ct) {
        uint64_t h = 14695981039346656037ULL;
        for (int i = 0; i < N; ++i) { h ^= (uint64_t)(ct[i] + 1); h *= 1099511628211ULL; }
        return h ? h : 1ULL;
    }
    static uint64_t hash_board(const Board& b) {
        uint64_t h = 14695981039346656037ULL ^ (uint64_t)b.to_move;
        for (int i = 0; i < N; ++i) { h ^= (uint64_t)(b.cell[i] + 1); h *= 1099511628211ULL; }
        return h ? h : 1ULL;
    }
    void reset() {
        nodes.clear(); edges.clear(); dag_tt.clear();
        Node r; r.board.reset(); nodes.push_back(r); root = 0;
        dag_tt[hash_board(r.board)] = 0;
        evals = 0; cache_hits = 0; dag_hits = 0;
    }
    bool play_root(int sq) {
        Board nb = nodes[root].board;
        if (!nb.play(sq)) return false;
        if (nodes[root].expanded && nodes.size() < 120000) {
            int fe = nodes[root].first_edge, ne = nodes[root].num_edges;
            for (int i = 0; i < ne; ++i)
                if (edges[fe + i].move == sq && edges[fe + i].child >= 0) {
                    root = edges[fe + i].child;
                    nodes[root].parent = -1;
                    return true;
                }
        }
        nodes.clear(); edges.clear(); dag_tt.clear();
        Node r; r.board = nb; if (nb.winner) r.term = (nb.winner == nb.to_move) ? 1 : -1;
        nodes.push_back(r); root = 0; dag_tt[hash_board(r.board)] = 0; return true;
    }
    int32_t sel_edge(int32_t nidx, bool is_root) const {
        const Node& nd = nodes[nidx];
        float pq = nd.visits > 0 ? float(nd.vsum / nd.visits) : nd.raw_v;
        float total_w = 0.0f, vis_p = 0.0f;
        for (int i = 0; i < nd.num_edges; ++i) {
            const Edge& e = edges[nd.first_edge + i];
            float ew = (float)e.visits + (float)e.vloss;
            if (ew > 0.0f) { total_w += ew; vis_p += e.prior; }
        }
        float vp = std::min(1.0f, vis_p);
        float fpu = 0.0f, explore_scale = 0.0f;
        if (use_dyncpuct) {
            float avg_w = vp * vp;
            float base_u = avg_w * pq + (1.0f - avg_w) * nd.raw_v;
            fpu = base_u - (is_root ? 0.25f : 0.40f) * std::sqrt(vp);
            float cpuct_eff = 0.80f + 0.45f * std::log((total_w + 500.0f) / 500.0f);
            constexpr float stdev_prior = 0.40f, var_prior = 0.16f, pwt = 2.0f;
            float stdev = stdev_prior;
            if (nd.visits > 1) {
                float q2 = pq * pq;
                float u2 = std::max((float)(nd.v2sum / (double)nd.visits), q2);
                float var = (var_prior * pwt + (u2 - q2) * (float)nd.visits) / (pwt + (float)nd.visits - 1.0f);
                stdev = std::sqrt(std::max(0.0f, var));
            }
            float stdev_fac = 1.0f + 0.40f * (stdev / stdev_prior - 1.0f);
            explore_scale = cpuct_eff * std::sqrt(total_w + 0.01f) * stdev_fac;
        } else {
            fpu = pq - (is_root ? 0.15f : 0.32f) * std::sqrt(std::min(1.0f, vp + 0.05f));
            explore_scale = (is_root ? 0.95f : 0.85f) * std::sqrt(float(std::max(1, nd.visits + nd.vloss)));
        }

        int32_t best = -1; float bs = -1e30f;
        bool any_non_losing = false;
        if (is_root && root_loss_shield) {
            for (int i = 0; i < nd.num_edges; ++i)
                if (root_loss_shield[edges[nd.first_edge + i].move].load(std::memory_order_relaxed) != -1) { any_non_losing = true; break; }
        }
        for (int i = 0; i < nd.num_edges; ++i) {
            const Edge& e = edges[nd.first_edge + i];
            if (any_non_losing && root_loss_shield[e.move].load(std::memory_order_relaxed) == -1) continue;
            if (e.child >= 0 && !nodes[e.child].expanded && nodes[e.child].term == 0 && nodes[e.child].vloss > 0) continue;
            float v_eff = (float)e.visits;
            double vsum_eff = e.vsum;
            if (e.child >= 0 && nodes[e.child].visits > e.visits) {
                const Node& cnd = nodes[e.child];
                v_eff = (float)cnd.visits;
                vsum_eff = -cnd.vsum;
            }
            float ev = v_eff + 2.0f * (float)e.vloss;
            float q = ev > 0.0f ? (float)((vsum_eff - 2.0 * (double)e.vloss) / (double)ev) : fpu;
            float sc = q + explore_scale * e.prior / (1.0f + ev);
            if (sc > bs) { bs = sc; best = nd.first_edge + i; }
        }
        return best;
    }
    void backup_term(const Pending& p, float val) {
        float v = val;
        for (int k = p.plen - 1; k >= 0; --k) {
            Node& nd = nodes[p.pn[k]];
            nd.visits++; nd.vsum += v; nd.v2sum += (double)v * (double)v;
            if (p.pe[k] >= 0) {
                Edge& ed = edges[p.pe[k]];
                ed.visits++; ed.vsum += v;
            }
            v = -v;
        }
    }
    int collect(int max_batch, std::vector<Pending>& out, uint8_t* ct_buf, bool use_cache = false) {
        int nb = 0, tries = 0;
        while (nb < max_batch && tries < max_batch * 6) {
            ++tries;
            Pending p{}; p.plen = 0;
            int32_t cur = root;
            bool aborted = false;
            while (true) {
                if (nodes[cur].term != 0) {
                    p.pn[p.plen] = cur; p.pe[p.plen] = -1; p.plen++;
                    backup_term(p, (float)nodes[cur].term);
                    aborted = true; break;
                }
                if (!nodes[cur].expanded) {
                    if (nodes[cur].vloss > 0) { aborted = true; break; }
                    p.pn[p.plen] = cur; p.pe[p.plen] = -1; p.plen++;
                    break;
                }
                if (nodes[cur].num_edges == 0) { aborted = true; break; }
                int32_t eidx = sel_edge(cur, cur == root);
                if (eidx < 0) { aborted = true; break; }
                p.pn[p.plen] = cur; p.pe[p.plen] = eidx; p.plen++;
                int32_t ch = edges[eidx].child;
                if (ch < 0) {
                    Board nb_b = nodes[cur].board;
                    nb_b.play(edges[eidx].move);
                    uint64_t bh = hash_board(nb_b);
                    auto it = dag_tt.find(bh);
                    if (it != dag_tt.end() && it->second < (int32_t)nodes.size() &&
                        nodes[it->second].board.to_move == nb_b.to_move &&
                        std::memcmp(nodes[it->second].board.cell, nb_b.cell, N) == 0) {
                        ch = it->second;
                        edges[eidx].child = ch;
                        dag_hits++;
                    } else {
                        Node cn; cn.board = nb_b; cn.parent = cur;
                        if (cn.board.winner) cn.term = (cn.board.winner == cn.board.to_move) ? 1 : -1;
                        else {
                            if (cn.board.find_win(cn.board.to_move) >= 0) cn.term = +1;
                            else if (cn.board.n_stones >= 14 && cn.board.has_vc_win((uint8_t)(3 - cn.board.to_move), 1600)) cn.term = -1;
                        }
                        ch = (int32_t)nodes.size();
                        nodes.push_back(cn);
                        edges[eidx].child = ch;
                        dag_tt[bh] = ch;
                    }
                }
                cur = ch;
            }
            if (aborted) continue;
            p.nidx = p.pn[p.plen - 1];
            uint8_t tmp_ct[N];
            nodes[p.nidx].board.canon(tmp_ct);
            if (use_cache) {
                uint64_t hk = hash_ct(tmp_ct);
                const auto& ce = nn_cache[hk & (CACHE_SZ - 1)];
                if (ce.valid && ce.key == hk && std::memcmp(ce.ct, tmp_ct, N) == 0) {
                    cache_hits++;
                    for (int k = 0; k < p.plen; ++k) { nodes[p.pn[k]].vloss++; if (p.pe[k] >= 0) edges[p.pe[k]].vloss++; }
                    apply_one(p, ce.probs, ce.val, false, nullptr);
                    continue;
                }
            }
            for (int k = 0; k < p.plen; ++k) { nodes[p.pn[k]].vloss++; if (p.pe[k] >= 0) edges[p.pe[k]].vloss++; }
            std::memcpy(ct_buf + nb * N, tmp_ct, N);
            out.push_back(p);
            nb++;
        }
        return nb;
    }
    static void apply_dirichlet(std::vector<Edge>& edges, int32_t fe, int cnt, std::mt19937& rg) {
        std::gamma_distribution<float> gd(0.30f, 1.0f);
        std::vector<float> ns(cnt); float s = 0.0f;
        for (int i = 0; i < cnt; ++i) { ns[i] = gd(rg); s += ns[i]; }
        if (s > 1e-9f) for (int i = 0; i < cnt; ++i) edges[fe + i].prior = 0.75f * edges[fe + i].prior + 0.25f * (ns[i] / s);
    }
    void apply_one(const Pending& p, const float* probs, float val, bool add_dir, std::mt19937* rng) {
        Node& leaf = nodes[p.nidx];
        if (!leaf.expanded && leaf.term == 0) {
            leaf.expanded = true; leaf.raw_v = val;
            int32_t fe = (int32_t)edges.size(); int cnt = 0; float psum = 0.0f;
            for (int csq = 0; csq < N; ++csq) {
                int rsq = leaf.board.canon_to_raw(csq);
                if (leaf.board.cell[rsq] != 0) continue;
                float pr = std::max(1e-6f, probs[csq]);
                edges.push_back({-1, (uint8_t)rsq, pr, 0, 0, 0.0});
                psum += pr; cnt++;
            }
            if (psum > 0.0f) for (int i = 0; i < cnt; ++i) edges[fe + i].prior /= psum;
            if (add_dir && rng != nullptr && cnt > 1) apply_dirichlet(edges, fe, cnt, *rng);
            leaf.first_edge = fe; leaf.num_edges = (int16_t)cnt;
        }
        float v = val;
        for (int k = p.plen - 1; k >= 0; --k) {
            Node& nd = nodes[p.pn[k]];
            nd.vloss--; nd.visits++; nd.vsum += v; nd.v2sum += (double)v * (double)v;
            if (p.pe[k] >= 0) {
                Edge& ed = edges[p.pe[k]];
                ed.vloss--; ed.visits++; ed.vsum += v;
            }
            v = -v;
        }
        evals++;
    }
    int best_move_gtp() const {
        const Node& nd = nodes[root];
        int w1 = nd.board.find_win(nd.board.to_move);
        if (w1 >= 0) return w1;
        uint8_t opp = (uint8_t)(3 - nd.board.to_move);
        int opp_w = nd.board.find_win(opp);
        int fe = nd.first_edge, ne = nd.num_edges;
        if (ne <= 0) {
            if (opp_w >= 0) return opp_w;
            for (int sq = 0; sq < N; ++sq) if (nd.board.cell[sq] == 0) return sq;
            return -1;
        }
        std::vector<int> ord(ne);
        for (int i = 0; i < ne; ++i) ord[i] = fe + i;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            if (edges[a].visits != edges[b].visits) return edges[a].visits > edges[b].visits;
            return edges[a].prior > edges[b].prior;
        });
        if (opp_w >= 0) {
            for (int i = 0; i < ne; ++i) {
                Board b2 = nd.board; b2.play(edges[ord[i]].move);
                if (b2.find_win(opp) < 0) return edges[ord[i]].move;
            }
            return opp_w;
        }
        bool any_ok = false;
        if (root_loss_shield) {
            for (int i = 0; i < ne; ++i)
                if (root_loss_shield[edges[ord[i]].move].load(std::memory_order_relaxed) != -1) { any_ok = true; break; }
        }
        int best_e = ord[0];
        if (any_ok) {
            for (int i = 0; i < ne; ++i)
                if (root_loss_shield[edges[ord[i]].move].load(std::memory_order_relaxed) != -1) { best_e = ord[i]; break; }
        }
        int max_v = edges[best_e].visits;
        if (max_v >= 20) {
            double best_lcb = -1e30;
            for (int i = 0; i < std::min(ne, 8); ++i) {
                const Edge& e = edges[ord[i]];
                if (any_ok && root_loss_shield[e.move].load(std::memory_order_relaxed) == -1) continue;
                if (e.visits < max_v / 2) continue;
                double q = e.vsum / (double)std::max(1, e.visits);
                double lcb = q - 0.35 / std::sqrt((double)e.visits);
                if (lcb > best_lcb) { best_lcb = lcb; best_e = ord[i]; }
            }
        }
        return edges[best_e].move;
    }
    int search_move_gtp(CarbonHexV8& net, const float* W, double ms_budget, int sims_limit, int batch_sz) {
        auto t0 = std::chrono::steady_clock::now();
        Board rb = nodes[root].board;
        uint8_t tm = rb.to_move, opp = (uint8_t)(3 - tm);

        int w1 = rb.find_win(tm);
        if (w1 >= 0) { play_root(w1); return w1; }

        carbon_hex::HSearchResult op_hs{};
        if (rb.n_stones >= 8) {
            auto my_hs = hsearch.analyze(rb.cell, 11, tm, 22000, 10, false);
            if (my_hs.svc_key >= 0 && rb.legal(my_hs.svc_key)) { play_root(my_hs.svc_key); return my_hs.svc_key; }
            op_hs = hsearch.analyze(rb.cell, 11, opp, 22000, 10, true);
            if (op_hs.has_mustplay && !op_hs.has_vc && op_hs.mustplay.popcount() == 1) {
                int fm = op_hs.mustplay.lsb();
                if (rb.legal(fm)) { play_root(fm); return fm; }
            }
        }

        std::vector<Pending> pend[2];
        int sv = nodes[root].visits;

        if (nodes[root].visits == 0 || !nodes[root].expanded) {
            pend[0].clear();
            int nc = collect(1, pend[0], net.h_ct_pin[0]);
            if (nc > 0) {
                if (W == net.d_w) {
                    net.launch_eval_tc_async(1, 11, net.h_ct_pin[0], net.h_p_pin[0], net.h_v_pin[0]);
                    net.sync_eval_tc();
                } else {
                    net.eval_batch(1, 11, net.h_ct_pin[0], net.h_p_pin[0], net.h_v_pin[0], W, false);
                }
                apply_one(pend[0][0], net.h_p_pin[0], net.h_v_pin[0][0], false, nullptr);
            }
        }

        float root_priors_bg[N] = {};
        uint8_t root_cell_bg[N] = {};
        bool can_bg_dfpn = false;
        if (nodes[root].expanded && nodes[root].num_edges > 1) {
            Node& rnd = nodes[root];
            int fe = rnd.first_edge, ne = rnd.num_edges;
            bool use_mp = (op_hs.has_mustplay && !op_hs.has_vc && !op_hs.mustplay.empty());
            carbon_hex::Bit128 inf = carbon_hex::find_inferior_cells(rnd.board.cell, 11, tm);
            int keep_cnt = 0;
            for (int i = 0; i < ne; ++i) {
                int mv = edges[fe + i].move;
                if (use_mp && !op_hs.mustplay.test(mv)) continue;
                if (inf.test(mv)) continue;
                keep_cnt++;
            }
            if (keep_cnt == 0) {
                inf = carbon_hex::find_dead_cells(rnd.board.cell, 11);
                for (int i = 0; i < ne; ++i) {
                    int mv = edges[fe + i].move;
                    if (use_mp && !op_hs.mustplay.test(mv)) continue;
                    if (inf.test(mv)) continue;
                    keep_cnt++;
                }
            }
            if (keep_cnt > 0 && keep_cnt < ne) {
                int w = 0; float psum = 0.0f;
                for (int i = 0; i < ne; ++i) {
                    int mv = edges[fe + i].move;
                    if (use_mp && !op_hs.mustplay.test(mv)) continue;
                    if (inf.test(mv)) continue;
                    edges[fe + w] = edges[fe + i]; psum += edges[fe + w].prior; w++;
                }
                rnd.num_edges = (int16_t)w;
                if (psum > 1e-9f) for (int i = 0; i < w; ++i) edges[fe + i].prior /= psum;
                ne = w;
            }
            if (ne == 1) { int only_m = edges[fe].move; play_root(only_m); return only_m; }

            Board root_b_snap = rnd.board;
            if (root_b_snap.n_stones >= 14) {
                std::vector<int> top_e(ne);
                for (int i = 0; i < ne; ++i) top_e[i] = fe + i;
                int k_chk = std::min(ne, 12);
                std::partial_sort(top_e.begin(), top_e.begin() + k_chk, top_e.end(), [&](int a, int b) {
                    return (edges[a].visits != edges[b].visits) ? (edges[a].visits > edges[b].visits) : (edges[a].prior > edges[b].prior);
                });
                for (int i = 0; i < k_chk; ++i) {
                    int eidx = top_e[i], mv = edges[eidx].move;
                    Board b2 = root_b_snap; b2.play(mv);
                    if (b2.winner == tm) { play_root(mv); return mv; }
                    auto mh2 = hsearch.analyze(b2.cell, 11, tm, 6000, 10, false);
                    if (mh2.has_vc) { play_root(mv); return mv; }
                    if (root_b_snap.n_stones >= 16 && edges[eidx].child < 0) {
                        auto oh2 = hsearch.analyze(b2.cell, 11, opp, 6000, 10, false);
                        if (oh2.has_vc || oh2.svc_key >= 0) {
                            Node cn; cn.board = b2; cn.parent = root; cn.term = +1;
                            int32_t nxt = (int32_t)nodes.size();
                            nodes.push_back(cn); edges[eidx].child = nxt; edges[eidx].prior *= 0.001f;
                        }
                    }
                }
            }
            for (int i = 0; i < ne; ++i) root_priors_bg[edges[fe + i].move] = edges[fe + i].prior;
            std::memcpy(root_cell_bg, root_b_snap.cell, N);
            can_bg_dfpn = (use_bg_dfpn && sims_limit == 0 && root_b_snap.n_stones >= 18 && ms_budget >= 40.0);
        }

        std::atomic<bool> df_stop{false};
        std::atomic<int> df_win_mv{-1};
        std::atomic<int8_t> df_child_st[128];
        for (int i = 0; i < 128; ++i) df_child_st[i].store(0, std::memory_order_relaxed);
        std::thread df_thr;
        if (can_bg_dfpn) {
            root_loss_shield = df_child_st;
            double df_ms = std::max(20.0, ms_budget - 8.0);
            df_thr = std::thread([this, root_cell_bg, root_priors_bg, tm, df_ms, &df_stop, &df_win_mv, &df_child_st]() {
                auto dr = dfpn.solve(root_cell_bg, 11, tm, 50000, df_ms, 7500, root_priors_bg, &df_stop, df_child_st);
                if (dr.status == +1 && dr.best_move >= 0) df_win_mv.store(dr.best_move, std::memory_order_release);
            });
        }

        auto should_stop = [&](int inflight) -> bool {
            if (df_win_mv.load(std::memory_order_relaxed) >= 0) return true;
            if (sims_limit > 0) return (nodes[root].visits - sv + inflight) >= sims_limit;
            double el = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (el >= ms_budget - 3.0) return true;
            double min_frac = (rb.n_stones < 34) ? 0.72 : 0.45;
            int min_ratio   = (rb.n_stones < 34) ? 6 : 4;
            int min_pct     = (rb.n_stones < 34) ? 88 : 78;
            if (el >= ms_budget * min_frac && nodes[root].visits - sv >= 500 && nodes[root].num_edges >= 2) {
                int fe = nodes[root].first_edge, ne = nodes[root].num_edges;
                int v1 = 0, v2 = 0, vtot = 0;
                for (int i = 0; i < ne; ++i) {
                    int ev = edges[fe + i].visits; vtot += ev;
                    if (ev > v1) { v2 = v1; v1 = ev; } else if (ev > v2) { v2 = ev; }
                }
                if (v1 >= min_ratio * std::max(1, v2) && v1 * 100 >= vtot * min_pct) return true;
            }
            return false;
        };

        auto finish_slot = [&](int slot, int nc) {
            for (int b = 0; b < nc; ++b) {
                const uint8_t* ctb = net.h_ct_pin[slot] + b * N;
                uint64_t hk = hash_ct(ctb);
                auto& ce = nn_cache[hk & (CACHE_SZ - 1)];
                ce.key = hk; ce.val = net.h_v_pin[slot][b]; ce.valid = true;
                std::memcpy(ce.ct, ctb, N);
                std::memcpy(ce.probs, net.h_p_pin[slot] + b * N, N * sizeof(float));
                apply_one(pend[slot][b], net.h_p_pin[slot] + b * N, net.h_v_pin[slot][b], false, nullptr);
            }
        };

        if (use_async_mcts && W == net.d_w) {
            int cur_slot = 0, inflight_slot = -1, inflight_nc = 0;
            while (!should_stop(inflight_nc)) {
                int cur_b = batch_sz;
                if (sims_limit > 0) cur_b = std::min(batch_sz, std::max(1, sims_limit - (nodes[root].visits - sv) - inflight_nc));
                pend[cur_slot].clear();
                int nc = collect(cur_b, pend[cur_slot], net.h_ct_pin[cur_slot], true);
                if (inflight_slot >= 0) {
                    net.sync_eval_tc();
                    finish_slot(inflight_slot, inflight_nc);
                    inflight_slot = -1; inflight_nc = 0;
                }
                if (nc == 0) break;
                net.launch_eval_tc_async(nc, 11, net.h_ct_pin[cur_slot], net.h_p_pin[cur_slot], net.h_v_pin[cur_slot]);
                inflight_slot = cur_slot; inflight_nc = nc;
                cur_slot ^= 1;
            }
            if (inflight_slot >= 0) { net.sync_eval_tc(); finish_slot(inflight_slot, inflight_nc); }
        } else {
            while (!should_stop(0)) {
                int cur_b = (sims_limit > 0) ? std::min(batch_sz, std::max(1, sims_limit - (nodes[root].visits - sv))) : batch_sz;
                pend[0].clear();
                int nc = collect(cur_b, pend[0], net.h_ct_pin[0], true);
                if (nc == 0) break;
                net.eval_batch(nc, 11, net.h_ct_pin[0], net.h_p_pin[0], net.h_v_pin[0], W, false);
                finish_slot(0, nc);
            }
        }

        if (can_bg_dfpn) { df_stop.store(true, std::memory_order_relaxed); if (df_thr.joinable()) df_thr.join(); }
        int proven_mv = df_win_mv.load(std::memory_order_acquire);
        int mv = (proven_mv >= 0 && rb.legal(proven_mv)) ? proven_mv : best_move_gtp();
        root_loss_shield = nullptr;
        if (mv >= 0) play_root(mv);
        return mv;
    }
};
} // namespace hex_sp

// =============================================================================
// 5. Soft Dataset Loader, WSD Schedule & 32-Game Parallel GPU Self-Play RL
// =============================================================================
struct SoftSample {
    uint8_t ct[121];
    uint8_t top_idx[16];
    float   top_p[16];
    float   val;
};

struct SoftDataset {
    uint32_t ns = 0;
    std::vector<SoftSample> rows;
    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[4]; f.read((char*)hdr, 16);
        if (hdr[0] != HSFT_MAGIC) return false;
        ns = hdr[3];
        rows.resize(ns);
        f.read((char*)rows.data(), (size_t)ns * sizeof(SoftSample));
        return true;
    }
};

static double wsd_lr(int step, int total_steps, double max_lr, double min_lr = 1e-5, double warm_f = 0.04, double hold_f = 0.55) {
    int warm = std::max(1, (int)(total_steps * warm_f));
    int hold = std::max(warm, (int)(total_steps * (warm_f + hold_f)));
    if (step < warm) return max_lr * (double)(step + 1) / (double)warm;
    if (step < hold) return max_lr;
    double p = (double)(step - hold) / (double)std::max(1, total_steps - hold);
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + std::cos(3.14159265358979323846 * std::min(1.0, p)));
}

struct SelfPlayRow { uint8_t ct[121]; float pi[121]; float q_target; };

static std::unordered_set<std::string> build_eval_blocklist(const S6EvalSet& v5, const S6EvalSet& w3) {
    std::unordered_set<std::string> blk;
    for (const auto* ds : {&v5, &w3}) {
        for (uint32_t i = 0; i < ds->ns; ++i) {
            std::string s((const char*)&ds->ct[(size_t)i * ds->N], ds->N);
            blk.insert(s); std::reverse(s.begin(), s.end()); blk.insert(s);
        }
    }
    return blk;
}

static std::vector<SelfPlayRow> generate_selfplay_gpu(
    CarbonHexV8& net, const float* W, int target_games, int sims_per_move,
    const std::unordered_set<std::string>& blocklist, uint32_t seed)
{
    constexpr int G = 32, N = 121;
    std::mt19937 rng(seed);
    std::vector<hex_sp::MctsTree> trees(G);
    struct GameRec { std::vector<SelfPlayRow> plies; std::vector<uint8_t> sides; };
    std::vector<GameRec> recs(G);
    auto init_game = [&](int g) {
        trees[g].reset(); recs[g].plies.clear(); recs[g].sides.clear();
        int n_open = 1 + (rng() % 2);
        for (int k = 0; k < n_open; ++k) {
            int sq = (1 + (rng() % 9)) * 11 + (1 + (rng() % 9));
            if (trees[g].nodes[trees[g].root].board.legal(sq)) trees[g].play_root(sq);
        }
    };
    for (int g = 0; g < G; ++g) init_game(g);

    std::vector<SelfPlayRow> dataset;
    int done_games = 0, vc_proofs = 0, blocked_cnt = 0;
    int64_t total_evals = 0;
    auto t0 = std::chrono::steady_clock::now();

    std::vector<uint8_t> batch_ct(G * 4 * N);
    std::vector<float> batch_p(G * 4 * N), batch_v(G * 4);
    std::vector<std::pair<int, hex_sp::Pending>> batch_meta;

    while (done_games < target_games) {
        batch_meta.clear(); int nb = 0;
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
        for (int g = 0; g < G; ++g) {
            auto& tr = trees[g]; const auto& nd = tr.nodes[tr.root];
            SelfPlayRow row{}; nd.board.canon(row.ct);
            row.q_target = (nd.visits > 0) ? (float)(nd.vsum / nd.visits) : 0.0f;
            int fe = nd.first_edge, ne = nd.num_edges, tot_v = 0;
            for (int i = 0; i < ne; ++i) tot_v += tr.edges[fe + i].visits;
            int chosen = -1;
            if (tot_v > 0) {
                float inv = 1.0f / (float)tot_v;
                for (int i = 0; i < ne; ++i) row.pi[nd.board.raw_to_canon(tr.edges[fe + i].move)] = (float)tr.edges[fe + i].visits * inv;
                if (nd.board.n_stones < 14) {
                    std::uniform_real_distribution<float> ud(0.0f, (float)tot_v);
                    float r = ud(rng), acc = 0.0f;
                    for (int i = 0; i < ne; ++i) { acc += (float)tr.edges[fe + i].visits; if (acc >= r) { chosen = tr.edges[fe + i].move; break; } }
                }
                if (chosen < 0) chosen = tr.best_move_gtp();
            } else {
                chosen = nd.board.find_win(nd.board.to_move);
                if (chosen < 0) for (int sq = 0; sq < N; ++sq) if (nd.board.cell[sq] == 0) { chosen = sq; break; }
                row.pi[nd.board.raw_to_canon(chosen)] = 1.0f;
            }
            recs[g].plies.push_back(row); recs[g].sides.push_back(nd.board.to_move);
            uint8_t mover = nd.board.to_move; tr.play_root(chosen);
            uint8_t win = tr.nodes[tr.root].board.winner;
            if (win == 0 && tr.nodes[tr.root].board.n_stones >= 16 && tr.nodes[tr.root].board.has_vc_win(mover)) { win = mover; vc_proofs++; }
            if (win != 0 || tr.nodes[tr.root].board.n_stones >= N) {
                if (win != 0) {
                    for (size_t k = 0; k < recs[g].plies.size(); ++k) {
                        std::string key((const char*)recs[g].plies[k].ct, N);
                        if (blocklist.count(key)) { blocked_cnt++; continue; }
                        float z = (recs[g].sides[k] == win) ? 1.0f : -1.0f;
                        recs[g].plies[k].q_target = 0.50f * recs[g].plies[k].q_target + 0.50f * z;
                        dataset.push_back(recs[g].plies[k]);
                    }
                    done_games++;
                    if (done_games % 100 == 0 || done_games == target_games) {
                        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        std::printf("  [Self-Play %d/%d games | %.1fs | %.1f g/s | %.0f eval/s | %d VC | %zu rows]\n",
                                    done_games, target_games, el, done_games / el, total_evals / el, vc_proofs, dataset.size());
                        std::fflush(stdout);
                    }
                }
                init_game(g);
            }
        }
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  Self-Play Done: %d games in %.1fs (%.1f g/s | %.0f eval/s | %d VC | %zu rows | %d blocked)\n",
                done_games, sec, done_games / sec, total_evals / sec, vc_proofs, dataset.size(), blocked_cnt);
    return dataset;
}

static int parse_sq(const std::string& t) { return (std::stoi(t.substr(1)) - 1) * 11 + (std::tolower(t[0]) - 'a'); }
static std::string fmt_sq(int sq) { return std::string(1, char('a' + (sq % 11))) + std::to_string(sq / 11 + 1); }

int main(int argc, char** argv) {
    bool do_grad = false, do_train_soft = false, do_rl = false, surgical_rl = false;
    bool use_dyncpuct = true, use_sync_mcts = false, use_bg_dfpn = true, use_muon = true;
    int epochs = 26, batch_sz = 128, rl_games = 800, rl_sims = 128, rl_epochs = 4, bench_n = 0, sims_limit = 0, mcts_batch = 16;
    int qat_epochs = 4;
    uint32_t rl_seed = 2026;
    double lr_adam = 2.5e-3, lr_muon = 1.2e-2, rl_lr = 2.0e-4, ms_budget = 200.0;
    float val_scale = 5.5f, soup_alpha = 0.50f;
    std::string soft_bin   = "./data/hex11_v8_clean_640k.bin";
    std::string data_dir   = "./data";
    std::string ckpt_path  = "weights/carbon_hex_v9_rl1_122kb.chex9";
    std::string out_path   = "weights/carbon_hex_v9_rl1_122kb.chex9";
    std::string eval_s6dt;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--grad-check") do_grad = true;
        else if (a == "--train-soft") do_train_soft = true;
        else if (a == "--soft-bin" && i + 1 < argc) soft_bin = argv[++i];
        else if (a == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
        else if (a == "--selfplay-rl") do_rl = true;
        else if (a == "--surgical-rl") { do_rl = true; surgical_rl = true; }
        else if (a == "--no-muon") use_muon = false;
        else if (a == "--epochs" && i + 1 < argc) epochs = std::stoi(argv[++i]);
        else if (a == "--qat-epochs" && i + 1 < argc) qat_epochs = std::stoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch_sz = std::stoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr_adam = std::stod(argv[++i]);
        else if (a == "--lr-muon" && i + 1 < argc) lr_muon = std::stod(argv[++i]);
        else if (a == "--val-scale" && i + 1 < argc) val_scale = std::stof(argv[++i]);
        else if (a == "--rl-games" && i + 1 < argc) rl_games = std::stoi(argv[++i]);
        else if (a == "--rl-sims" && i + 1 < argc) rl_sims = std::stoi(argv[++i]);
        else if (a == "--rl-epochs" && i + 1 < argc) rl_epochs = std::stoi(argv[++i]);
        else if (a == "--rl-lr" && i + 1 < argc) rl_lr = std::stod(argv[++i]);
        else if (a == "--rl-seed" && i + 1 < argc) rl_seed = (uint32_t)std::stoul(argv[++i]);
        else if (a == "--soup" && i + 1 < argc) soup_alpha = std::stof(argv[++i]);
        else if (a == "--weights" && i + 1 < argc) ckpt_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--eval-s6dt" && i + 1 < argc) eval_s6dt = argv[++i];
        else if (a == "--bench" && i + 1 < argc) bench_n = std::stoi(argv[++i]);
        else if (a == "--ms" && i + 1 < argc) ms_budget = std::stod(argv[++i]);
        else if (a == "--sims" && i + 1 < argc) sims_limit = std::stoi(argv[++i]);
        else if (a == "--mcts-batch" && i + 1 < argc) mcts_batch = std::stoi(argv[++i]);
        else if (a == "--dyncpuct") use_dyncpuct = true;
        else if (a == "--no-dyncpuct") use_dyncpuct = false;
        else if (a == "--sync-mcts") use_sync_mcts = true;
        else if (a == "--no-bg-dfpn") use_bg_dfpn = false;
    }

    if (do_grad) return run_sym_and_grad_check();

    CarbonHexV8 net;
    net.init(std::max(batch_sz, 128), 42);

    if (do_train_soft || do_rl) {
        S6EvalSet v5, w3, h9;
        v5.load(data_dir + "/v5_val.s6dt");
        w3.load(data_dir + "/w3b_val.s6dt");
        h9.load(data_dir + "/hex9_val.s6dt");
        SoftDataset sds;
        if (!sds.load(soft_bin)) { std::fprintf(stderr, "Failed loading %s\n", soft_bin.c_str()); return 1; }

        std::printf("==========================================================================\n");
        std::printf("CarbonHex V9 PURE-CUDA Trainer (Peel-to-PRNG 6PDE+4U+2Att + Muon-NS5)\n");
        std::printf("  Effective: %d (%d stored + %d 0B PRNG) -> Packed NF4+FP16 Size: %.2f KiB (<= 124.4 KiB cap!)\n",
                    net.L.total_params, net.L.stored_params(), net.L.peeled_params(), net.L.packed_nf4_bytes() / 1024.0);
        std::printf("  Dataset: %u boards | Muon=%d (lr_m=%.4f lr_a=%.4f) | val_scale=%.2f\n",
                    sds.ns, (int)use_muon, lr_muon, lr_adam, val_scale);
        std::printf("  Untouched Eval: v5=%u, w3b=%u, hex9=%u\n", v5.ns, w3.ns, h9.ns);
        std::printf("==========================================================================\n");
        std::fflush(stdout);

        std::mt19937 rng(42);
        std::vector<uint8_t> b_ct(batch_sz * 121);
        std::vector<float> b_pi(batch_sz * 121), b_vt(batch_sz), b_vw(batch_sz);

        if (do_train_soft) {
            if (net.load_chex8(ckpt_path)) std::printf("Warm-started from %s\n", ckpt_path.c_str());
            else                           std::printf("Training fresh from scratch!\n");
            std::vector<uint32_t> idx(sds.ns);
            for (uint32_t i = 0; i < sds.ns; ++i) idx[i] = i;
            int steps_ep = sds.ns / batch_sz;
            int total_steps = epochs * steps_ep;
            int gstep = 0;
            double best_score = -1e9;

            for (int ep = 1; ep <= epochs; ++ep) {
                std::shuffle(idx.begin(), idx.end(), rng);
                bool use_qat = (ep > epochs - qat_epochs);
                auto e0 = std::chrono::steady_clock::now();
                for (int st = 0; st < steps_ep; ++st) {
                    std::fill(b_pi.begin(), b_pi.end(), 0.0f);
                    for (int b = 0; b < batch_sz; ++b) {
                        const auto& row = sds.rows[idx[st * batch_sz + b]];
                        std::memcpy(&b_ct[b * 121], row.ct, 121);
                        for (int k = 0; k < 16; ++k)
                            if (row.top_idx[k] < 121) b_pi[b * 121 + row.top_idx[k]] = row.top_p[k];
                        b_vt[b] = row.val;
                        b_vw[b] = 1.0f;
                    }
                    CUDA_CHECK(cudaMemcpyAsync(net.d_ct, b_ct.data(), batch_sz * 121, cudaMemcpyHostToDevice, net.stream));
                    CUDA_CHECK(cudaMemcpyAsync(net.d_soft_pi, b_pi.data(), batch_sz * 121 * 4, cudaMemcpyHostToDevice, net.stream));
                    CUDA_CHECK(cudaMemcpyAsync(net.d_vtgt, b_vt.data(), batch_sz * 4, cudaMemcpyHostToDevice, net.stream));
                    CUDA_CHECK(cudaMemcpyAsync(net.d_vw, b_vw.data(), batch_sz * 4, cudaMemcpyHostToDevice, net.stream));

                    net.forward(batch_sz, 11, net.d_w, use_qat);
                    bool log_st = ((st + 1) % 800 == 0) || (ep == 1 && (st + 1) == 200);
                    float lp = 0.0f, lv = 0.0f;
                    net.backward(batch_sz, 11, true, use_qat, val_scale, 0.0f, log_st ? &lp : nullptr, log_st ? &lv : nullptr);
                    double ratio = wsd_lr(gstep++, total_steps, 1.0, 0.015, 0.04, 0.56);
                    net.muon_adamw_step((float)(lr_adam * ratio), (float)(lr_muon * ratio), 2e-4f, 1.5f, 0.996f, use_muon);
                    if (log_st) {
                        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - e0).count();
                        std::vector<float> hw_d(net.L.total_params);
                        CUDA_CHECK(cudaMemcpy(hw_d.data(), net.d_w, hw_d.size() * 4, cudaMemcpyDeviceToHost));
                        float mw = 0.0f; std::string wn;
                        for (const auto& sp : net.L.spans) {
                            float sw = 0.0f;
                            for (int i = 0; i < sp.size; ++i) sw = std::max(sw, std::fabs(hw_d[sp.offset + i]));
                            if (sw > mw) { mw = sw; wn = sp.name; }
                        }
                        std::printf("  [Ep %02d step %4d/%4d | %.1f ms/st | %.0f b/s | lp=%.3f lv=%.3f gn=%.2f maxW=%.2f(%s) skip=%d]\n",
                                    ep, st + 1, steps_ep, 1000.0 * el / (st + 1), (st + 1) * batch_sz / el,
                                    lp, lv, net.last_gnorm, mw, wn.c_str(), net.skipped_steps);
                        std::fflush(stdout);
                    }
                }
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - e0).count();
                const float* We = (ep >= 2) ? net.d_w_ema : net.d_w;
                auto m5_fp = run_s6dt_eval(net, v5, We, false);
                auto m5 = run_s6dt_eval(net, v5, We, true);
                auto m3 = run_s6dt_eval(net, w3, We, true);
                auto m9 = run_s6dt_eval(net, h9, We, true);
                double comp = m5.t1 + m5.vs + 1.25 * (m3.t1 + m3.vs) + 0.5 * (m9.t1 + m9.vs);
                std::printf("V9 Ep %02d/%02d (%4.1fs | qat=%d) | FP32 v5 T1=%5.2f%% VS=%5.2f%% | NF4 v5 T1=%5.2f%% T3=%5.2f%% VS=%5.2f%% MAE=%.3f | w3b T1=%5.2f%% VS=%5.2f%% | hex9 T1=%5.2f%% VS=%5.2f%%\n",
                            ep, epochs, sec, (int)use_qat, m5_fp.t1, m5_fp.vs, m5.t1, m5.t3, m5.vs, m5.mae, m3.t1, m3.vs, m9.t1, m9.vs);
                std::fflush(stdout);
                if (comp >= best_score || use_qat) {
                    best_score = std::max(best_score, comp);
                    net.save_chex8(out_path, We);
                }
            }
            ckpt_path = out_path;
            std::printf("Saved CarbonHex V9 NF4 Checkpoint -> %s (%.2f KiB)\n",
                        out_path.c_str(), net.L.packed_nf4_bytes() / 1024.0);
        } else {
            if (!net.load_chex8(ckpt_path)) { std::fprintf(stderr, "Cannot load %s\n", ckpt_path.c_str()); return 1; }
        }

        if (do_rl) {
            std::printf("\n--- Pure-CUDA Anchored Self-Play RL (32 Parallel Games) ---\n");
            CUDA_CHECK(cudaMemcpy(net.d_w, net.d_w_ema, (size_t)net.L.total_params * 4, cudaMemcpyDeviceToDevice));
            net.tc_weights_ready = false;
            std::vector<float> h_w_champ(net.L.total_params);
            CUDA_CHECK(cudaMemcpy(h_w_champ.data(), net.d_w_ema, (size_t)net.L.total_params * 4, cudaMemcpyDeviceToHost));
            auto blk = build_eval_blocklist(v5, w3);
            auto sp_rows = generate_selfplay_gpu(net, net.d_w, rl_games, rl_sims, blk, rl_seed);
            if (!sp_rows.empty()) {
                int steps_ep = std::max(100, (int)(sp_rows.size() * 2) / batch_sz);
                int tot_steps = rl_epochs * steps_ep, gstep = 0;
                for (int ep = 1; ep <= rl_epochs; ++ep) {
                    bool use_qat = (ep >= rl_epochs - 1);
                    auto e0 = std::chrono::steady_clock::now();
                    for (int st = 0; st < steps_ep; ++st) {
                        bool is_sp = (st & 1) != 0;
                        if (is_sp) {
                            for (int b = 0; b < batch_sz; ++b) {
                                const auto& row = sp_rows[rng() % sp_rows.size()];
                                std::memcpy(&b_ct[b * 121], row.ct, 121);
                                std::memcpy(&b_pi[b * 121], row.pi, 121 * 4);
                                b_vt[b] = row.q_target; b_vw[b] = 1.15f;
                            }
                        } else {
                            std::fill(b_pi.begin(), b_pi.end(), 0.0f);
                            for (int b = 0; b < batch_sz; ++b) {
                                const auto& row = sds.rows[rng() % sds.ns];
                                std::memcpy(&b_ct[b * 121], row.ct, 121);
                                for (int k = 0; k < 16; ++k) if (row.top_idx[k] < 121) b_pi[b * 121 + row.top_idx[k]] = row.top_p[k];
                                b_vt[b] = row.val; b_vw[b] = 1.0f;
                            }
                        }
                        CUDA_CHECK(cudaMemcpyAsync(net.d_ct, b_ct.data(), batch_sz * 121, cudaMemcpyHostToDevice, net.stream));
                        CUDA_CHECK(cudaMemcpyAsync(net.d_soft_pi, b_pi.data(), batch_sz * 121 * 4, cudaMemcpyHostToDevice, net.stream));
                        CUDA_CHECK(cudaMemcpyAsync(net.d_vtgt, b_vt.data(), batch_sz * 4, cudaMemcpyHostToDevice, net.stream));
                        CUDA_CHECK(cudaMemcpyAsync(net.d_vw, b_vw.data(), batch_sz * 4, cudaMemcpyHostToDevice, net.stream));
                        net.forward(batch_sz, 11, net.d_w, use_qat);
                        net.backward(batch_sz, 11, true, use_qat, 4.0f, 0.0f);
                        float cur_lr = (float)wsd_lr(gstep++, tot_steps, rl_lr, 2e-5, 0.08, 0.55);
                        net.muon_adamw_step(cur_lr, cur_lr * 3.0f, surgical_rl ? 0.0f : 1e-4f, 0.8f, 0.996f, false);
                    }
                    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - e0).count();
                    auto m5 = run_s6dt_eval(net, v5, net.d_w_ema, true);
                    auto m3 = run_s6dt_eval(net, w3, net.d_w_ema, true);
                    auto m9 = run_s6dt_eval(net, h9, net.d_w_ema, true);
                    std::printf("RL Ep %02d/%02d (%4.1fs) | NF4 v5 T1=%5.2f%% T3=%5.2f%% VS=%5.2f%% MAE=%.3f | w3b T1=%5.2f%% VS=%5.2f%% | hex9 T1=%5.2f%% VS=%5.2f%%\n",
                                ep, rl_epochs, sec, m5.t1, m5.t3, m5.vs, m5.mae, m3.t1, m3.vs, m9.t1, m9.vs);
                    std::fflush(stdout);
                }
                if (surgical_rl && soup_alpha > 0.0f && soup_alpha < 1.0f) {
                    std::vector<float> h_w_new(net.L.total_params);
                    CUDA_CHECK(cudaMemcpy(h_w_new.data(), net.d_w_ema, (size_t)net.L.total_params * 4, cudaMemcpyDeviceToHost));
                    for (int i = 0; i < net.L.total_params; ++i)
                        h_w_new[i] = (1.0f - soup_alpha) * h_w_champ[i] + soup_alpha * h_w_new[i];
                    CUDA_CHECK(cudaMemcpy(net.d_w_ema, h_w_new.data(), (size_t)net.L.total_params * 4, cudaMemcpyHostToDevice));
                    auto m5s = run_s6dt_eval(net, v5, net.d_w_ema, true);
                    auto m3s = run_s6dt_eval(net, w3, net.d_w_ema, true);
                    auto m9s = run_s6dt_eval(net, h9, net.d_w_ema, true);
                    std::printf("Surgical Soup (a=%.2f) | NF4 v5 T1=%5.2f%% T3=%5.2f%% VS=%5.2f%% MAE=%.3f | w3b T1=%5.2f%% VS=%5.2f%% | hex9 T1=%5.2f%% VS=%5.2f%%\n",
                                soup_alpha, m5s.t1, m5s.t3, m5s.vs, m5s.mae, m3s.t1, m3s.vs, m9s.t1, m9s.vs);
                }
                net.save_chex8(out_path, net.d_w_ema);
            }
        }
        return 0;
    }

    if (!net.load_chex8(ckpt_path)) {
        if (bench_n > 0) std::printf("(No ckpt at %s — benchmarking initialized weights)\n", ckpt_path.c_str());
        else { std::fprintf(stderr, "Cannot load %s\n", ckpt_path.c_str()); return 1; }
    }

    if (!eval_s6dt.empty()) {
        S6EvalSet ds;
        if (!ds.load(eval_s6dt)) { std::fprintf(stderr, "Cannot load %s\n", eval_s6dt.c_str()); return 1; }
        auto m = run_s6dt_eval(net, ds, net.d_w, false);
        std::printf("CarbonHex-V9 [%s] (%ux%u, %.0f b/s): T1=%.2f%% T3=%.2f%% VS=%.2f%% MAE=%.4f Ill=%.4f%%\n",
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
        std::printf("CarbonHex-V9 Raw NN (B=64, %.2f KiB): %.2f ms/batch -> %.0f boards/sec!\n",
                    net.L.packed_nf4_bytes() / 1024.0, bsec * 1000.0 / 100.0, 6400.0 / bsec);

        int BP = std::min(batch_sz, net.max_B);
        CUDA_CHECK(cudaMemset(net.d_ct, 2, (size_t)BP * 121));
        CUDA_CHECK(cudaMemset(net.d_soft_pi, 0, (size_t)BP * 121 * 4));
        CUDA_CHECK(cudaMemset(net.d_vtgt, 0, (size_t)BP * 4));
        CUDA_CHECK(cudaMemset(net.d_vw, 0, (size_t)BP * 4));
        net.forward(BP, 11, net.d_w, false, true);
        net.backward(BP, 11, true, false, 5.5f, 0.0f, nullptr, nullptr, true);
        net.muon_adamw_step(2e-3f, 1e-2f, 1e-4f, 1.5f, 0.996f, true);
        CUDA_CHECK(cudaStreamSynchronize(net.stream));
        cudaEvent_t e0, e1, e2, e3;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);
        cudaEventRecord(e0, net.stream);
        for (int r = 0; r < 10; ++r) net.forward(BP, 11, net.d_w, false, true);
        cudaEventRecord(e1, net.stream);
        for (int r = 0; r < 10; ++r) net.backward(BP, 11, true, false, 5.5f, 0.0f, nullptr, nullptr, true);
        cudaEventRecord(e2, net.stream);
        for (int r = 0; r < 10; ++r) net.muon_adamw_step(2e-3f, 1e-2f, 1e-4f, 1.5f, 0.996f, true);
        cudaEventRecord(e3, net.stream);
        CUDA_CHECK(cudaStreamSynchronize(net.stream));
        float tf = 0, tb = 0, to = 0;
        cudaEventElapsedTime(&tf, e0, e1); cudaEventElapsedTime(&tb, e1, e2); cudaEventElapsedTime(&to, e2, e3);
        std::printf("Train Profile (B=%d): fwd=%.2f ms | bwd=%.2f ms | muon+adam=%.2f ms | TOTAL=%.2f ms (%.0f b/s)\n",
                    BP, tf / 10, tb / 10, to / 10, (tf + tb + to) / 10, BP * 10000.0 / (tf + tb + to));
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);

        hex_sp::MctsTree tr;
        tr.use_dyncpuct = use_dyncpuct;
        tr.use_async_mcts = !use_sync_mcts;
        tr.use_bg_dfpn = use_bg_dfpn;
        auto m0 = std::chrono::steady_clock::now();
        std::printf("CarbonHex-V9 Async-DAG MCTS (%d moves @ %.0f ms, B=%d, bg_dfpn=%d): moves=",
                    bench_n, ms_budget, mcts_batch, (int)tr.use_bg_dfpn);
        for (int i = 0; i < bench_n; ++i) {
            int mv = tr.search_move_gtp(net, net.d_w, ms_budget, sims_limit, mcts_batch);
            std::printf("%s ", fmt_sq(mv).c_str());
        }
        double msec = std::chrono::duration<double>(std::chrono::steady_clock::now() - m0).count();
        std::printf("\n  Total %.1f ms (%.1f ms/mv) | %lld evals (%.0f eval/s | dag=%lld | cache=%lld)\n",
                    msec * 1000.0, msec * 1000.0 / bench_n, (long long)tr.evals, tr.evals / msec,
                    (long long)tr.dag_hits, (long long)tr.cache_hits);
        return 0;
    }

    // GTP v2 loop
    hex_sp::MctsTree tr;
    tr.use_dyncpuct = use_dyncpuct;
    tr.use_async_mcts = !use_sync_mcts;
    tr.use_bg_dfpn = use_bg_dfpn;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd)) continue;
        if (cmd == "protocol_version") std::printf("= 2\n\n");
        else if (cmd == "name") std::printf("= CarbonHex-V9-PeelPRNG-DualAtt\n\n");
        else if (cmd == "version") std::printf("= 9.0-PureCUDA\n\n");
        else if (cmd == "boardsize" || cmd == "clear_board") { tr.reset(); std::printf("=\n\n"); }
        else if (cmd == "play") {
            std::string col, sqs; iss >> col >> sqs;
            if (sqs == "pass" || sqs == "resign") std::printf("=\n\n");
            else std::printf(tr.play_root(parse_sq(sqs)) ? "=\n\n" : "? illegal\n\n");
        } else if (cmd == "genmove") {
            int mv = tr.search_move_gtp(net, net.d_w, ms_budget, sims_limit, mcts_batch);
            if (mv < 0) std::printf("= resign\n\n");
            else std::printf("= %s\n\n", fmt_sq(mv).c_str());
        } else if (cmd == "stats") {
            std::printf("= evals=%lld dag=%lld cache=%lld\n\n", (long long)tr.evals, (long long)tr.dag_hits, (long long)tr.cache_hits);
        } else if (cmd == "quit") { std::printf("=\n\n"); std::fflush(stdout); break; }
        else std::printf("= \n\n");
        std::fflush(stdout);
    }
    return 0;
}
