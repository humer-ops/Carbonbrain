// =============================================================================
// CarbonBrain v5-Lang ("CB5L") — Pure C++17 / CUDA 13.2 Blackwell sm_120a Engine
// 0% Python | 0% PyTorch | 0% cuBLAS | 0% External Tokenizer!
//
// Architecture:
//   - Stride-4 UV Byte Front-End (E_in[256,64] + Causal Conv4 + Pack4[256] -> W_in[384,256])
//   - 8-Layer Multi-Timescale In-Register Householder-WY Geometric State-Space + SwiGLU
//     (D=384, F=768, H=12, L=8 -> 12.19M Core Params; O(1) constant VRAM even at 1M bytes!)
//   - Causal 6-Pair Intra-Patch UV Scribe + SiLU -> W_lm[256,64] (exact zero-leakage byte LM!)
//   - L2-Resident Blackwell Decode Bank (FP32 / FP16=23.2 MiB / INT8=11.6 MiB = 36% of 32 MiB L2!)
//     with Single-Submission CUDA Graph Capture for AdvancePatch!
//   - Grow-On-Demand Modular Skill Chips (+0.94 MB FP16 each, frozen = 0.00% forgetting)
//     + Faraid Cosine Routing + Barzakh Nullspace Sleep + 3-Layer Promotion Gate!
//
// Compile (CUDA 13.2 native Blackwell sm_120a):
//   /usr/local/cuda-13.2/bin/nvcc -O3 -std=c++17 -arch=sm_120a -Xcompiler -Wall,-Wextra,-O3 carbon_product/core/carbon_v5_cuda.cu -o carbon_product/core/carbon_v5_cuda
// =============================================================================
#include "carbon_v5_kernels.cuh"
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

static constexpr uint32_t CB5L_MAGIC = 0x4C354243u; // "CB5L"
static constexpr int VOCAB      = 256;
static constexpr int STRIDE     = 4;
static constexpr int D_BYTE     = 64;
static constexpr int P_DIM      = STRIDE * D_BYTE; // 256 = 4 x 64 exact WMMA!
static constexpr int D_MOD      = 384;             // 6 x 64 exact WMMA!
static constexpr int FFN_HID    = 768;             // 2*F = 1536 = 24 x 64 exact WMMA!
static constexpr int N_HEADS    = 12;              // 12 x 32 = 384 exact!
static constexpr int N_LAYERS   = 8;
static constexpr int CHIP_RANK  = 32;              // +0.94 MB FP16 per growable Skill Chip!
static constexpr int BARZAKH_K  = 16;

struct TensorSpan {
    std::string name;
    int offset, size;
    bool decay;
};

struct LayerOff {
    int norm1_g, conv_w, conv_b;
    int wy_vug_w, wy_vug_b; // [3*D, D], [3*D]
    int wy_bd_w,  wy_bd_b;  // [2*H, D], [2*H]
    int wy_out_w, wy_out_b; // [D, D],   [D]
    int norm2_g;
    int ffn1_w, ffn1_b;     // [2*F, D], [2*F]
    int ffn2_w, ffn2_b;     // [D, F],   [D]
};

struct CoreLayout {
    std::vector<TensorSpan> spans;
    int total = 0;
    int uv_emb, uv_cw, uv_cb, uv_win_w, uv_win_b;
    LayerOff lay[N_LAYERS];
    int out_ng, uv_bos, uv_wunp_w, uv_wunp_b, uv_wintra, uv_lm_w, uv_lm_b;

    int add(const std::string& name, int sz, bool decay) {
        int o = total;
        spans.push_back({name, o, sz, decay});
        total += sz;
        return o;
    }

    void build() {
        spans.clear(); total = 0;
        uv_emb   = add("uv.E",      VOCAB * D_BYTE, false);
        uv_cw    = add("uv.cw",     4 * D_BYTE,     true);
        uv_cb    = add("uv.cb",     D_BYTE,         false);
        uv_win_w = add("uv.Win",    D_MOD * P_DIM,  true);
        uv_win_b = add("uv.bin",    D_MOD,          false);
        for (int l = 0; l < N_LAYERS; ++l) {
            std::string p = "L" + std::to_string(l) + ".";
            auto& lo = lay[l];
            lo.norm1_g  = add(p + "n1g",  D_MOD,              false);
            lo.conv_w   = add(p + "cw",   4 * D_MOD,          true);
            lo.conv_b   = add(p + "cb",   D_MOD,              false);
            lo.wy_vug_w = add(p + "wyvw", 3 * D_MOD * D_MOD,  true);
            lo.wy_vug_b = add(p + "wyvb", 3 * D_MOD,          false);
            lo.wy_bd_w  = add(p + "wybw", 2 * N_HEADS * D_MOD,true);
            lo.wy_bd_b  = add(p + "wybb", 2 * N_HEADS,        false);
            lo.wy_out_w = add(p + "wyow", D_MOD * D_MOD,      true);
            lo.wy_out_b = add(p + "wyob", D_MOD,              false);
            lo.norm2_g  = add(p + "n2g",  D_MOD,              false);
            lo.ffn1_w   = add(p + "f1w",  2 * FFN_HID * D_MOD,true);
            lo.ffn1_b   = add(p + "f1b",  2 * FFN_HID,        false);
            lo.ffn2_w   = add(p + "f2w",  D_MOD * FFN_HID,    true);
            lo.ffn2_b   = add(p + "f2b",  D_MOD,              false);
        }
        out_ng    = add("out.ng",    D_MOD,              false);
        uv_bos    = add("uv.bos",    D_MOD,              false);
        uv_wunp_w = add("uv.Wunp",   P_DIM * D_MOD,      true);
        uv_wunp_b = add("uv.bunp",   P_DIM,              false);
        uv_wintra = add("uv.Wintra", 6 * D_BYTE * D_BYTE,true);
        uv_lm_w   = add("uv.Wlm",    VOCAB * D_BYTE,     true);
        uv_lm_b   = add("uv.blm",    VOCAB,              false);
    }
};

struct ChipLayerOff {
    int wy_A, wy_B;   // [R, D], [D, R]
    int ffn_A, ffn_B; // [R, F], [D, R]
};

struct ChipLayout {
    ChipLayerOff lay[N_LAYERS];
    int total = 0;
    void build() {
        total = 0;
        for (int l = 0; l < N_LAYERS; ++l) {
            lay[l].wy_A  = total; total += CHIP_RANK * D_MOD;
            lay[l].wy_B  = total; total += D_MOD * CHIP_RANK;
            lay[l].ffn_A = total; total += CHIP_RANK * FFN_HID;
            lay[l].ffn_B = total; total += D_MOD * CHIP_RANK;
        }
    }
};

struct SkillChipHost {
    char name[32] = {};
    uint8_t frozen = 0;
    float key[D_MOD] = {};
    std::vector<float> params;
};

// Compact L2-Resident Decode Weight View (0=FP32, 1=FP16, 2=INT8)
struct DecodeMatView {
    int N = 0, K = 0;
    const float*  f32 = nullptr;
    const __half* f16 = nullptr;
    const int8_t* i8  = nullptr;
    const float*  sc  = nullptr;
};

struct CarbonV5Engine {
    CoreLayout L;
    ChipLayout CL;
    int max_B = 16, max_M = 256; // max_T = 4 * max_M bytes!
    cudaStream_t stream = nullptr;

    // Core GPU weights + AdamW
    float *d_w = nullptr, *d_w_snap = nullptr, *d_g = nullptr, *d_m = nullptr, *d_v = nullptr;
    uint8_t* d_decay = nullptr;
    int core_step = 0;
    float last_loss_scale = 1.0f;

    // Modular Skill Chip GPU weights + host bank
    std::vector<SkillChipHost> chips;
    int active_chip = -1;
    float *d_cw = nullptr, *d_cg = nullptr, *d_cm = nullptr, *d_cv = nullptr;
    uint8_t* d_cdecay = nullptr;
    int chip_step = 0;

    // Barzakh nullspace basis
    float* d_barzakh_U = nullptr;
    int barzakh_rank = 0;

    // Training input/loss buffers
    uint8_t* d_tok = nullptr; // [max_B * max_M * 4]
    float *d_loss = nullptr, *d_gnorm = nullptr;

    // Forward activation tape
    float *d_packed = nullptr;        // [BM, P_DIM]
    float *d_x[N_LAYERS + 1] = {};    // [BM, D_MOD]
    struct LayAct {
        float *h1, *rs1, *c4_pre, *c4;
        float *vug, *bd, *s_hist, *wy, *wy_out, *x_mid;
        float *h2, *rs2, *ffn_ug, *ffn_act, *ffn_out;
        float *chip_wy_mid, *chip_ffn_mid;
    } la[N_LAYERS] = {};
    float *d_out_rs = nullptr, *d_z = nullptr, *d_s_prev = nullptr;
    float *d_base_slot = nullptr, *d_scribe_pre = nullptr, *d_scribe_act = nullptr;
    float *d_logits = nullptr; // [BT, VOCAB]

    // Shared backward scratch
    float *d_dlogits = nullptr, *d_dscribe_act = nullptr, *d_dbase_slot = nullptr;
    float *d_ds_prev = nullptr, *d_dz = nullptr, *d_dpacked = nullptr;
    float *d_dx_cur = nullptr, *d_dx_prev = nullptr, *d_dmid = nullptr;
    float *d_dh = nullptr, *d_dc4 = nullptr, *d_dvug = nullptr, *d_dbd = nullptr, *d_dwy = nullptr;
    float *d_dffn_act = nullptr, *d_dffn_ug = nullptr, *d_dchip_mid = nullptr;

    // Fast L2-Resident Streaming B=1 Decode State + Quantized Bank + CUDA Graph!
    int decode_mode = 1; // 0=FP32, 1=FP16, 2=INT8
    __half* d_q_f16 = nullptr;
    int8_t* d_q_i8  = nullptr;
    float*  d_q_sc  = nullptr;
    size_t  decode_weight_bytes = 0;

    DecodeMatView dv_win, dv_wunp, dv_wlm;
    struct DevLayViews { DecodeMatView wy_vug, wy_bd, wy_out, ffn1, ffn2; } dv_lay[N_LAYERS];

    float *d_ring3[N_LAYERS] = {}; // [3, D_MOD] rolling Conv4 history per layer
    float *d_wys[N_LAYERS]   = {}; // [D_MOD] persistent O(1) Householder-WY state per layer
    uint8_t *d_hist7 = nullptr, *d_cell4 = nullptr;
    int *d_valid_prev = nullptr;
    float *d_dec_base = nullptr, *d_dec_act64 = nullptr, *d_dec_logits = nullptr;
    uint8_t h_cell4[4] = {};
    int cur_slot = 0;

    cudaGraphExec_t patch_graph = nullptr;
    int graph_mode = -1, graph_chip = -2;

    static void alloc_f(float*& p, size_t n) { CB4_CHECK(cudaMalloc(&p, n * sizeof(float))); }

    void invalidate_graph() {
        if (patch_graph) { cudaGraphExecDestroy(patch_graph); patch_graph = nullptr; }
        graph_mode = -1; graph_chip = -2;
    }

    void init(int B_max, int M_max, uint32_t seed = 42) {
        max_B = B_max; max_M = M_max;
        L.build(); CL.build();
        CB4_CHECK(cudaStreamCreate(&stream));

        alloc_f(d_w, L.total); alloc_f(d_w_snap, L.total);
        alloc_f(d_g, L.total); alloc_f(d_m, L.total); alloc_f(d_v, L.total);
        CB4_CHECK(cudaMalloc(&d_decay, L.total));
        CB4_CHECK(cudaMemset(d_m, 0, (size_t)L.total * 4));
        CB4_CHECK(cudaMemset(d_v, 0, (size_t)L.total * 4));

        alloc_f(d_cw, CL.total); alloc_f(d_cg, CL.total);
        alloc_f(d_cm, CL.total); alloc_f(d_cv, CL.total);
        CB4_CHECK(cudaMalloc(&d_cdecay, CL.total));
        CB4_CHECK(cudaMemset(d_cw, 0, (size_t)CL.total * 4));
        CB4_CHECK(cudaMemset(d_cm, 0, (size_t)CL.total * 4));
        CB4_CHECK(cudaMemset(d_cv, 0, (size_t)CL.total * 4));
        CB4_CHECK(cudaMemset(d_cdecay, 1, CL.total));

        alloc_f(d_barzakh_U, (size_t)N_LAYERS * BARZAKH_K * D_MOD);

        // Deterministic stable init
        std::vector<float> hw(L.total, 0.0f);
        std::vector<uint8_t> hd(L.total, 0);
        std::mt19937 rng(seed);
        auto init_mat = [&](int off, int rows, int cols, float scale) {
            float s = scale / std::sqrt((float)cols);
            std::normal_distribution<float> nd(0.0f, s);
            for (int i = 0; i < rows * cols; ++i) hw[off + i] = nd(rng);
        };
        init_mat(L.uv_emb, VOCAB, D_BYTE, 0.6f);
        for (int d = 0; d < D_BYTE; ++d) hw[L.uv_cw + d] = 0.85f;
        init_mat(L.uv_cw + D_BYTE, 3, D_BYTE, 0.15f);
        init_mat(L.uv_win_w, D_MOD, P_DIM, 0.85f);

        float res_sc = 1.0f / std::sqrt(2.0f * (float)N_LAYERS);
        for (int l = 0; l < N_LAYERS; ++l) {
            const auto& lo = L.lay[l];
            for (int d = 0; d < D_MOD; ++d) {
                hw[lo.norm1_g + d] = 1.0f;
                hw[lo.norm2_g + d] = 1.0f;
                hw[lo.conv_w + d]  = 0.8f;
            }
            init_mat(lo.conv_w + D_MOD, 3, D_MOD, 0.15f);
            init_mat(lo.wy_vug_w, 3 * D_MOD, D_MOD, 0.85f);
            init_mat(lo.wy_bd_w, 2 * N_HEADS, D_MOD, 0.35f);
            for (int h = 0; h < N_HEADS; ++h) {
                hw[lo.wy_bd_b + h] = -0.3f;
                hw[lo.wy_bd_b + N_HEADS + h] = -1.5f + 4.2f * ((float)h / (float)(N_HEADS - 1));
            }
            init_mat(lo.wy_out_w, D_MOD, D_MOD, 0.8f * res_sc);
            init_mat(lo.ffn1_w, 2 * FFN_HID, D_MOD, 0.9f);
            init_mat(lo.ffn2_w, D_MOD, FFN_HID, 0.8f * res_sc);
        }
        for (int d = 0; d < D_MOD; ++d) hw[L.out_ng + d] = 1.0f;
        init_mat(L.uv_bos, 1, D_MOD, 0.2f);
        init_mat(L.uv_wunp_w, P_DIM, D_MOD, 0.85f);
        for (int k = 0; k < 6; ++k) init_mat(L.uv_wintra + k * D_BYTE * D_BYTE, D_BYTE, D_BYTE, 0.45f);
        init_mat(L.uv_lm_w, VOCAB, D_BYTE, 0.6f);

        for (const auto& s : L.spans)
            for (int i = 0; i < s.size; ++i) hd[s.offset + i] = s.decay ? 1 : 0;

        CB4_CHECK(cudaMemcpy(d_w, hw.data(), (size_t)L.total * 4, cudaMemcpyHostToDevice));
        CB4_CHECK(cudaMemcpy(d_decay, hd.data(), L.total, cudaMemcpyHostToDevice));

        size_t BM = (size_t)max_B * max_M;
        size_t BT = BM * STRIDE;
        CB4_CHECK(cudaMalloc(&d_tok, BT));
        alloc_f(d_loss, 1); alloc_f(d_gnorm, 1);

        alloc_f(d_packed, BM * P_DIM);
        for (int l = 0; l <= N_LAYERS; ++l) alloc_f(d_x[l], BM * D_MOD);
        for (int l = 0; l < N_LAYERS; ++l) {
            auto& a = la[l];
            alloc_f(a.h1, BM * D_MOD); alloc_f(a.rs1, BM);
            alloc_f(a.c4_pre, BM * D_MOD); alloc_f(a.c4, BM * D_MOD);
            alloc_f(a.vug, BM * 3 * D_MOD); alloc_f(a.bd, BM * 2 * N_HEADS);
            alloc_f(a.s_hist, BM * D_MOD); alloc_f(a.wy, BM * D_MOD);
            alloc_f(a.wy_out, BM * D_MOD); alloc_f(a.x_mid, BM * D_MOD);
            alloc_f(a.h2, BM * D_MOD); alloc_f(a.rs2, BM);
            alloc_f(a.ffn_ug, BM * 2 * FFN_HID); alloc_f(a.ffn_act, BM * FFN_HID);
            alloc_f(a.ffn_out, BM * D_MOD);
            alloc_f(a.chip_wy_mid, BM * CHIP_RANK);
            alloc_f(a.chip_ffn_mid, BM * CHIP_RANK);
        }
        alloc_f(d_out_rs, BM); alloc_f(d_z, BM * D_MOD); alloc_f(d_s_prev, BM * D_MOD);
        alloc_f(d_base_slot, BM * P_DIM);
        alloc_f(d_scribe_pre, BT * D_BYTE); alloc_f(d_scribe_act, BT * D_BYTE);
        alloc_f(d_logits, BT * VOCAB);

        alloc_f(d_dlogits, BT * VOCAB);
        alloc_f(d_dscribe_act, BT * D_BYTE);
        alloc_f(d_dbase_slot, BM * P_DIM);
        alloc_f(d_ds_prev, BM * D_MOD);
        alloc_f(d_dz, BM * D_MOD);
        alloc_f(d_dpacked, BM * P_DIM);
        alloc_f(d_dx_cur, BM * D_MOD); alloc_f(d_dx_prev, BM * D_MOD); alloc_f(d_dmid, BM * D_MOD);
        alloc_f(d_dh, BM * D_MOD); alloc_f(d_dc4, BM * D_MOD);
        alloc_f(d_dvug, BM * 3 * D_MOD); alloc_f(d_dbd, BM * 2 * N_HEADS); alloc_f(d_dwy, BM * D_MOD);
        alloc_f(d_dffn_act, BM * FFN_HID); alloc_f(d_dffn_ug, BM * 2 * FFN_HID);
        alloc_f(d_dchip_mid, BM * CHIP_RANK);

        for (int l = 0; l < N_LAYERS; ++l) {
            alloc_f(d_ring3[l], 3 * D_MOD);
            alloc_f(d_wys[l], D_MOD);
        }
        CB4_CHECK(cudaMalloc(&d_hist7, 8));
        CB4_CHECK(cudaMalloc(&d_cell4, 4));
        CB4_CHECK(cudaMalloc(&d_valid_prev, sizeof(int)));
        alloc_f(d_dec_base, P_DIM);
        alloc_f(d_dec_act64, D_BYTE);
        alloc_f(d_dec_logits, VOCAB);
    }

    // =========================================================================
    // Modular Growable Skill Chips + Faraid Cosine Routing
    // =========================================================================
    void sync_chip_from_gpu() {
        if (active_chip >= 0 && active_chip < (int)chips.size()) {
            chips[active_chip].params.resize(CL.total);
            CB4_CHECK(cudaMemcpy(chips[active_chip].params.data(), d_cw, (size_t)CL.total * 4, cudaMemcpyDeviceToHost));
        }
    }
    void load_chip_to_gpu(int cid) {
        if (cid == active_chip) return;
        sync_chip_from_gpu();
        active_chip = cid;
        if (cid >= 0 && cid < (int)chips.size()) {
            CB4_CHECK(cudaMemcpy(d_cw, chips[cid].params.data(), (size_t)CL.total * 4, cudaMemcpyHostToDevice));
            CB4_CHECK(cudaMemset(d_cm, 0, (size_t)CL.total * 4));
            CB4_CHECK(cudaMemset(d_cv, 0, (size_t)CL.total * 4));
            chip_step = 0;
        }
        invalidate_graph();
    }
    int spawn_chip(const std::string& name, uint32_t seed = 1337, bool nonzero_B = false) {
        sync_chip_from_gpu();
        for (auto& c : chips) c.frozen = 1;
        SkillChipHost nc{};
        std::strncpy(nc.name, name.c_str(), 31);
        nc.frozen = 0;
        nc.params.assign(CL.total, 0.0f);
        std::mt19937 rng(seed + (uint32_t)chips.size() * 97u);
        for (int l = 0; l < N_LAYERS; ++l) {
            auto& cl = CL.lay[l];
            std::normal_distribution<float> nd_d(0.0f, 0.25f / std::sqrt((float)D_MOD));
            std::normal_distribution<float> nd_f(0.0f, 0.25f / std::sqrt((float)FFN_HID));
            std::normal_distribution<float> nd_r(0.0f, 0.15f / std::sqrt((float)CHIP_RANK));
            for (int i = 0; i < CHIP_RANK * D_MOD; ++i) nc.params[cl.wy_A + i] = nd_d(rng);
            for (int i = 0; i < CHIP_RANK * FFN_HID; ++i) nc.params[cl.ffn_A + i] = nd_f(rng);
            if (nonzero_B) {
                for (int i = 0; i < D_MOD * CHIP_RANK; ++i) nc.params[cl.wy_B + i] = nd_r(rng);
                for (int i = 0; i < D_MOD * CHIP_RANK; ++i) nc.params[cl.ffn_B + i] = nd_r(rng);
            }
        }
        int cid = (int)chips.size();
        chips.push_back(std::move(nc));
        active_chip = cid;
        CB4_CHECK(cudaMemcpy(d_cw, chips[cid].params.data(), (size_t)CL.total * 4, cudaMemcpyHostToDevice));
        CB4_CHECK(cudaMemset(d_cm, 0, (size_t)CL.total * 4));
        CB4_CHECK(cudaMemset(d_cv, 0, (size_t)CL.total * 4));
        chip_step = 0;
        invalidate_graph();
        return cid;
    }

    // =========================================================================
    // Batch Forward & Exact Adjoint Backward (Stride-4 UV + 8L WY + SwiGLU!)
    // =========================================================================
    void forward(int B, int M, bool use_tc = true) {
        int BM = B * M;
        int T  = M * STRIDE;
        int BT = B * T;
        bool use_chip = (active_chip >= 0);

        cb5::k_uv_encode_fwd<<<(BT * D_BYTE + 255) / 256, 256, 0, stream>>>(
            d_tok, d_w + L.uv_emb, d_w + L.uv_cw, d_w + L.uv_cb, d_packed, B, T, D_BYTE);
        cb4::linear_fwd(d_packed, d_w + L.uv_win_w, d_w + L.uv_win_b, d_x[0], BM, D_MOD, P_DIM, false, use_tc, stream);

        for (int l = 0; l < N_LAYERS; ++l) {
            const auto& lo = L.lay[l];
            const auto& cl = CL.lay[l];
            auto& a = la[l];

            cb4::k_rmsnorm_fwd<<<BM, 128, 0, stream>>>(d_x[l], d_w + lo.norm1_g, a.h1, a.rs1, BM, D_MOD);
            cb4::k_causal_conv4_fwd<<<(BM * D_MOD + 255) / 256, 256, 0, stream>>>(
                a.h1, d_w + lo.conv_w, d_w + lo.conv_b, a.c4_pre, a.c4, B, M, D_MOD);

            cb4::linear_fwd(a.c4, d_w + lo.wy_vug_w, d_w + lo.wy_vug_b, a.vug, BM, 3 * D_MOD, D_MOD, false, use_tc, stream);
            cb4::linear_fwd(a.c4, d_w + lo.wy_bd_w,  d_w + lo.wy_bd_b,  a.bd,  BM, 2 * N_HEADS, D_MOD, false, false, stream);
            cb4::k_causal_wy_fwd<<<B * N_HEADS, 32, 0, stream>>>(a.vug, a.bd, a.s_hist, a.wy, B, M, N_HEADS);

            cb4::linear_fwd(a.wy, d_w + lo.wy_out_w, d_w + lo.wy_out_b, a.wy_out, BM, D_MOD, D_MOD, false, use_tc, stream);
            if (use_chip) {
                cb4::linear_fwd(a.wy, d_cw + cl.wy_A, nullptr, a.chip_wy_mid, BM, CHIP_RANK, D_MOD, false, false, stream);
                cb4::linear_fwd(a.chip_wy_mid, d_cw + cl.wy_B, nullptr, a.wy_out, BM, D_MOD, CHIP_RANK, true, use_tc, stream);
            }
            cb4::k_add_vec<<<(BM * D_MOD + 255) / 256, 256, 0, stream>>>(a.x_mid, d_x[l], a.wy_out, BM * D_MOD);

            cb4::k_rmsnorm_fwd<<<BM, 128, 0, stream>>>(a.x_mid, d_w + lo.norm2_g, a.h2, a.rs2, BM, D_MOD);
            cb4::linear_fwd(a.h2, d_w + lo.ffn1_w, d_w + lo.ffn1_b, a.ffn_ug, BM, 2 * FFN_HID, D_MOD, false, use_tc, stream);
            cb4::k_swiglu_fwd<<<(BM * FFN_HID + 255) / 256, 256, 0, stream>>>(a.ffn_ug, a.ffn_act, BM, FFN_HID);
            cb4::linear_fwd(a.ffn_act, d_w + lo.ffn2_w, d_w + lo.ffn2_b, a.ffn_out, BM, D_MOD, FFN_HID, false, use_tc, stream);
            if (use_chip) {
                cb4::linear_fwd(a.ffn_act, d_cw + cl.ffn_A, nullptr, a.chip_ffn_mid, BM, CHIP_RANK, FFN_HID, false, false, stream);
                cb4::linear_fwd(a.chip_ffn_mid, d_cw + cl.ffn_B, nullptr, a.ffn_out, BM, D_MOD, CHIP_RANK, true, use_tc, stream);
            }
            cb4::k_add_vec<<<(BM * D_MOD + 255) / 256, 256, 0, stream>>>(d_x[l + 1], a.x_mid, a.ffn_out, BM * D_MOD);
        }

        cb4::k_rmsnorm_fwd<<<BM, 128, 0, stream>>>(d_x[N_LAYERS], d_w + L.out_ng, d_z, d_out_rs, BM, D_MOD);
        cb5::k_shift_bos_fwd<<<(BM * D_MOD + 255) / 256, 256, 0, stream>>>(d_z, d_w + L.uv_bos, d_s_prev, B, M, D_MOD);
        cb4::linear_fwd(d_s_prev, d_w + L.uv_wunp_w, d_w + L.uv_wunp_b, d_base_slot, BM, P_DIM, D_MOD, false, use_tc, stream);
        cb5::k_uv_scribe_fwd<D_BYTE><<<BM, D_BYTE, 0, stream>>>(
            d_base_slot, d_tok, d_w + L.uv_emb, d_w + L.uv_wintra, d_scribe_pre, d_scribe_act, BM);
        cb4::linear_fwd(d_scribe_act, d_w + L.uv_lm_w, d_w + L.uv_lm_b, d_logits, BT, VOCAB, D_BYTE, false, use_tc, stream);
    }

    float backward(int B, int M, bool train_core, bool train_chip, bool use_tc = true, bool read_loss = true, float loss_scale = 1.0f) {
        int BM = B * M;
        int T  = M * STRIDE;
        int BT = B * T;
        float inv_BT = 1.0f / (float)BT;
        last_loss_scale = loss_scale;
        bool use_chip = (active_chip >= 0);

        if (train_core) CB4_CHECK(cudaMemsetAsync(d_g, 0, (size_t)L.total * 4, stream));
        if (train_chip) CB4_CHECK(cudaMemsetAsync(d_cg, 0, (size_t)CL.total * 4, stream));
        CB4_CHECK(cudaMemsetAsync(d_loss, 0, 4, stream));

        // Exact autoregressive CE loss predicting tok[0..BT-1] from strictly causal logits[0..BT-1]!
        cb4::k_ce_loss_bwd<<<BT, 256, 0, stream>>>(d_logits, d_tok, d_dlogits, d_loss, BT, inv_BT, inv_BT * loss_scale);

        if (train_core) {
            cb4::linear_bwd_dw(d_dlogits, d_scribe_act, d_g + L.uv_lm_w, BT, VOCAB, D_BYTE, use_tc, stream);
            cb4::k_bias_grad<<<(VOCAB + 255) / 256, 256, 0, stream>>>(d_dlogits, d_g + L.uv_lm_b, BT, VOCAB);
        }
        cb4::linear_bwd_dx(d_dlogits, d_w + L.uv_lm_w, d_dscribe_act, BT, VOCAB, D_BYTE, false, use_tc, stream);

        cb5::k_uv_scribe_bwd_dp<D_BYTE><<<BM, D_BYTE, 0, stream>>>(
            d_scribe_pre, d_dscribe_act, d_tok, d_w + L.uv_emb, d_w + L.uv_wintra,
            d_dbase_slot, d_g + L.uv_emb, train_core ? (d_g + L.uv_wintra) : nullptr, BM);

        if (train_core) {
            cb4::linear_bwd_dw(d_dbase_slot, d_s_prev, d_g + L.uv_wunp_w, BM, P_DIM, D_MOD, use_tc, stream);
            cb4::k_bias_grad<<<(P_DIM + 255) / 256, 256, 0, stream>>>(d_dbase_slot, d_g + L.uv_wunp_b, BM, P_DIM);
        }
        cb4::linear_bwd_dx(d_dbase_slot, d_w + L.uv_wunp_w, d_ds_prev, BM, P_DIM, D_MOD, false, use_tc, stream);

        cb5::k_shift_bos_bwd<<<(BM * D_MOD + 255) / 256, 256, 0, stream>>>(d_ds_prev, d_dz, d_g + L.uv_bos, B, M, D_MOD);
        cb4::k_rmsnorm_bwd<<<BM, 128, 0, stream>>>(
            d_x[N_LAYERS], d_w + L.out_ng, d_out_rs, d_dz, d_dx_cur, d_g + L.out_ng, BM, D_MOD, 0);

        for (int l = N_LAYERS - 1; l >= 0; --l) {
            const auto& lo = L.lay[l];
            const auto& cl = CL.lay[l];
            const auto& a  = la[l];

            CB4_CHECK(cudaMemcpyAsync(d_dmid, d_dx_cur, (size_t)BM * D_MOD * 4, cudaMemcpyDeviceToDevice, stream));
            if (train_core) {
                cb4::linear_bwd_dw(d_dx_cur, a.ffn_act, d_g + lo.ffn2_w, BM, D_MOD, FFN_HID, use_tc, stream);
                cb4::k_bias_grad<<<(D_MOD + 255) / 256, 256, 0, stream>>>(d_dx_cur, d_g + lo.ffn2_b, BM, D_MOD);
            }
            cb4::linear_bwd_dx(d_dx_cur, d_w + lo.ffn2_w, d_dffn_act, BM, D_MOD, FFN_HID, false, use_tc, stream);

            if (use_chip) {
                if (train_chip) cb4::linear_bwd_dw(d_dx_cur, a.chip_ffn_mid, d_cg + cl.ffn_B, BM, D_MOD, CHIP_RANK, false, stream);
                cb4::linear_bwd_dx(d_dx_cur, d_cw + cl.ffn_B, d_dchip_mid, BM, D_MOD, CHIP_RANK, false, false, stream);
                if (train_chip) cb4::linear_bwd_dw(d_dchip_mid, a.ffn_act, d_cg + cl.ffn_A, BM, CHIP_RANK, FFN_HID, false, stream);
                cb4::linear_bwd_dx(d_dchip_mid, d_cw + cl.ffn_A, d_dffn_act, BM, CHIP_RANK, FFN_HID, true, use_tc, stream);
            }

            cb4::k_swiglu_bwd<<<(BM * FFN_HID + 255) / 256, 256, 0, stream>>>(a.ffn_ug, d_dffn_act, d_dffn_ug, BM, FFN_HID);
            if (train_core) {
                cb4::linear_bwd_dw(d_dffn_ug, a.h2, d_g + lo.ffn1_w, BM, 2 * FFN_HID, D_MOD, use_tc, stream);
                cb4::k_bias_grad<<<(2 * FFN_HID + 255) / 256, 256, 0, stream>>>(d_dffn_ug, d_g + lo.ffn1_b, BM, 2 * FFN_HID);
            }
            cb4::linear_bwd_dx(d_dffn_ug, d_w + lo.ffn1_w, d_dh, BM, 2 * FFN_HID, D_MOD, false, use_tc, stream);
            cb4::k_rmsnorm_bwd<<<BM, 128, 0, stream>>>(a.x_mid, d_w + lo.norm2_g, a.rs2, d_dh, d_dmid, d_g + lo.norm2_g, BM, D_MOD, 1);

            CB4_CHECK(cudaMemcpyAsync(d_dx_prev, d_dmid, (size_t)BM * D_MOD * 4, cudaMemcpyDeviceToDevice, stream));
            if (train_core) {
                cb4::linear_bwd_dw(d_dmid, a.wy, d_g + lo.wy_out_w, BM, D_MOD, D_MOD, use_tc, stream);
                cb4::k_bias_grad<<<(D_MOD + 255) / 256, 256, 0, stream>>>(d_dmid, d_g + lo.wy_out_b, BM, D_MOD);
            }
            cb4::linear_bwd_dx(d_dmid, d_w + lo.wy_out_w, d_dwy, BM, D_MOD, D_MOD, false, use_tc, stream);

            if (use_chip) {
                if (train_chip) cb4::linear_bwd_dw(d_dmid, a.chip_wy_mid, d_cg + cl.wy_B, BM, D_MOD, CHIP_RANK, false, stream);
                cb4::linear_bwd_dx(d_dmid, d_cw + cl.wy_B, d_dchip_mid, BM, D_MOD, CHIP_RANK, false, false, stream);
                if (train_chip) cb4::linear_bwd_dw(d_dchip_mid, a.wy, d_cg + cl.wy_A, BM, CHIP_RANK, D_MOD, false, stream);
                cb4::linear_bwd_dx(d_dchip_mid, d_cw + cl.wy_A, d_dwy, BM, CHIP_RANK, D_MOD, true, use_tc, stream);
            }

            cb4::k_causal_wy_bwd<<<B * N_HEADS, 32, 0, stream>>>(a.vug, a.bd, a.s_hist, d_dwy, d_dvug, d_dbd, B, M, N_HEADS);

            if (train_core) {
                cb4::linear_bwd_dw(d_dvug, a.c4, d_g + lo.wy_vug_w, BM, 3 * D_MOD, D_MOD, use_tc, stream);
                cb4::k_bias_grad<<<(3 * D_MOD + 255) / 256, 256, 0, stream>>>(d_dvug, d_g + lo.wy_vug_b, BM, 3 * D_MOD);
                cb4::linear_bwd_dw(d_dbd,  a.c4, d_g + lo.wy_bd_w,  BM, 2 * N_HEADS, D_MOD, false, stream);
                cb4::k_bias_grad<<<(2 * N_HEADS + 255) / 256, 256, 0, stream>>>(d_dbd, d_g + lo.wy_bd_b, BM, 2 * N_HEADS);
            }
            cb4::linear_bwd_dx(d_dvug, d_w + lo.wy_vug_w, d_dc4, BM, 3 * D_MOD, D_MOD, false, use_tc, stream);
            cb4::linear_bwd_dx(d_dbd,  d_w + lo.wy_bd_w,  d_dc4, BM, 2 * N_HEADS, D_MOD, true, false, stream);

            cb4::k_causal_conv4_bwd<<<(BM * D_MOD + 255) / 256, 256, 0, stream>>>(
                a.h1, d_w + lo.conv_w, a.c4_pre, d_dc4, d_dh, d_g + lo.conv_w, d_g + lo.conv_b, B, M, D_MOD);
            cb4::k_rmsnorm_bwd<<<BM, 128, 0, stream>>>(d_x[l], d_w + lo.norm1_g, a.rs1, d_dh, d_dx_prev, d_g + lo.norm1_g, BM, D_MOD, 1);

            std::swap(d_dx_cur, d_dx_prev);
        }

        if (train_core) {
            cb4::linear_bwd_dw(d_dx_cur, d_packed, d_g + L.uv_win_w, BM, D_MOD, P_DIM, use_tc, stream);
            cb4::k_bias_grad<<<(D_MOD + 255) / 256, 256, 0, stream>>>(d_dx_cur, d_g + L.uv_win_b, BM, D_MOD);
        }
        cb4::linear_bwd_dx(d_dx_cur, d_w + L.uv_win_w, d_dpacked, BM, D_MOD, P_DIM, false, use_tc, stream);
        if (train_core) {
            cb5::k_uv_encode_bwd<<<(BT * D_BYTE + 255) / 256, 256, 0, stream>>>(
                d_tok, d_w + L.uv_emb, d_w + L.uv_cw, d_dpacked,
                d_g + L.uv_emb, d_g + L.uv_cw, d_g + L.uv_cb, B, T, D_BYTE);
        }

        float loss_v = 0.0f;
        if (read_loss) {
            CB4_CHECK(cudaMemcpyAsync(&loss_v, d_loss, 4, cudaMemcpyDeviceToHost, stream));
            CB4_CHECK(cudaStreamSynchronize(stream));
        }
        return loss_v;
    }

    bool step_opt(bool is_core, float lr, float wd = 1e-2f, float clip = 0.5f, float barzakh_str = 0.0f) {
        float *W = is_core ? d_w : d_cw, *G = is_core ? d_g : d_cg;
        float *M = is_core ? d_m : d_cm, *V = is_core ? d_v : d_cv;
        uint8_t* Dec = is_core ? d_decay : d_cdecay;
        int n = is_core ? L.total : CL.total;
        int& st = is_core ? core_step : chip_step;

        CB4_CHECK(cudaMemsetAsync(d_gnorm, 0, 4, stream));
        cb4::k_grad_norm_sq<<<64, 256, 0, stream>>>(G, d_gnorm, n);
        float gsq = 0.0f;
        CB4_CHECK(cudaMemcpyAsync(&gsq, d_gnorm, 4, cudaMemcpyDeviceToHost, stream));
        CB4_CHECK(cudaStreamSynchronize(stream));
        if (!std::isfinite(gsq) || gsq > 1e14f) return false;

        if (is_core && barzakh_str > 0.0f && barzakh_rank > 0)
            CB4_CHECK(cudaMemcpyAsync(d_w_snap, d_w, (size_t)L.total * 4, cudaMemcpyDeviceToDevice, stream));

        st++;
        float inv_ls = 1.0f / std::max(1.0f, last_loss_scale);
        float gn = std::sqrt(gsq) * inv_ls;
        if (!std::isfinite(gn) || gn > 1e4f) return false;
        float gs = inv_ls * ((gn > clip && gn > 1e-9f) ? (clip / gn) : 1.0f);
        float b1 = 0.9f, b2 = 0.999f;
        float bc1 = 1.0f - std::pow(b1, (float)st);
        float bc2 = 1.0f - std::pow(b2, (float)st);
        cb4::k_adamw_step<<<(n + 255) / 256, 256, 0, stream>>>(W, M, V, G, Dec, lr, wd, b1, b2, bc1, bc2, gs, n);

        if (is_core && barzakh_str > 0.0f && barzakh_rank > 0) {
            for (int l = 0; l < N_LAYERS; ++l) {
                int off = L.lay[l].wy_out_w;
                cb4::k_barzakh_project_delta<<<D_MOD, 128, D_MOD * sizeof(float), stream>>>(
                    d_w_snap + off, d_w + off, d_barzakh_U + (size_t)l * BARZAKH_K * D_MOD,
                    D_MOD, D_MOD, barzakh_rank, barzakh_str);
            }
        }
        return true;
    }

    double eval_bpc(const std::vector<uint8_t>& data, int B, int M, int n_batches = 8) {
        int T = M * STRIDE;
        if ((int)data.size() < T + 8) return 8.0;
        std::vector<uint8_t> htok((size_t)B * T);
        double tot = 0.0;
        int cnt = 0;
        size_t stride_pos = std::max<size_t>(1, (data.size() - T) / std::max(1, B * n_batches));
        for (int nb = 0; nb < n_batches; ++nb) {
            for (int b = 0; b < B; ++b) {
                size_t pos = ((size_t)(nb * B + b) * stride_pos) % (data.size() - T);
                std::memcpy(&htok[(size_t)b * T], &data[pos], T);
            }
            CB4_CHECK(cudaMemcpyAsync(d_tok, htok.data(), (size_t)B * T, cudaMemcpyHostToDevice, stream));
            forward(B, M, false);
            CB4_CHECK(cudaMemsetAsync(d_loss, 0, 4, stream));
            cb4::k_ce_loss_bwd<<<B * T, 256, 0, stream>>>(d_logits, d_tok, nullptr, d_loss, B * T, 1.0f / (float)(B * T));
            float lv = 0.0f;
            CB4_CHECK(cudaMemcpyAsync(&lv, d_loss, 4, cudaMemcpyDeviceToHost, stream));
            CB4_CHECK(cudaStreamSynchronize(stream));
            tot += lv / 0.6931471805599453;
            cnt++;
        }
        return tot / std::max(1, cnt);
    }

    // =========================================================================
    // Build Contiguous L2-Resident Decode Weight Bank (FP32 / FP16 / Per-Row INT8!)
    // =========================================================================
    void build_decode_bank(int mode) {
        decode_mode = mode;
        invalidate_graph();
        if (d_q_f16) { cudaFree(d_q_f16); d_q_f16 = nullptr; }
        if (d_q_i8)  { cudaFree(d_q_i8);  d_q_i8  = nullptr; }
        if (d_q_sc)  { cudaFree(d_q_sc);  d_q_sc  = nullptr; }

        std::vector<float> hw(L.total);
        CB4_CHECK(cudaMemcpy(hw.data(), d_w, (size_t)L.total * 4, cudaMemcpyDeviceToHost));

        struct MatSpec { DecodeMatView* dst; int off, N, K; };
        std::vector<MatSpec> mats;
        mats.push_back({&dv_win,  L.uv_win_w,  D_MOD, P_DIM});
        mats.push_back({&dv_wunp, L.uv_wunp_w, P_DIM, D_MOD});
        mats.push_back({&dv_wlm,  L.uv_lm_w,   VOCAB, D_BYTE});
        for (int l = 0; l < N_LAYERS; ++l) {
            const auto& lo = L.lay[l];
            auto& dv = dv_lay[l];
            mats.push_back({&dv.wy_vug, lo.wy_vug_w, 3 * D_MOD, D_MOD});
            mats.push_back({&dv.wy_bd,  lo.wy_bd_w,  2 * N_HEADS, D_MOD});
            mats.push_back({&dv.wy_out, lo.wy_out_w, D_MOD, D_MOD});
            mats.push_back({&dv.ffn1,   lo.ffn1_w,   2 * FFN_HID, D_MOD});
            mats.push_back({&dv.ffn2,   lo.ffn2_w,   D_MOD, FFN_HID});
        }

        size_t tot_elems = 0, tot_rows = 0;
        for (const auto& m : mats) { tot_elems += (size_t)m.N * m.K; tot_rows += (size_t)m.N; }

        if (mode == 0) {
            for (const auto& m : mats) *m.dst = {m.N, m.K, d_w + m.off, nullptr, nullptr, nullptr};
            decode_weight_bytes = (size_t)L.total * 4;
        } else if (mode == 1) {
            std::vector<__half> hf(tot_elems);
            CB4_CHECK(cudaMalloc(&d_q_f16, tot_elems * sizeof(__half)));
            size_t cur = 0;
            for (const auto& m : mats) {
                size_t sz = (size_t)m.N * m.K;
                for (size_t i = 0; i < sz; ++i) hf[cur + i] = __float2half_rn(hw[m.off + i]);
                *m.dst = {m.N, m.K, nullptr, d_q_f16 + cur, nullptr, nullptr};
                cur += sz;
            }
            CB4_CHECK(cudaMemcpy(d_q_f16, hf.data(), tot_elems * sizeof(__half), cudaMemcpyHostToDevice));
            decode_weight_bytes = tot_elems * 2 + (size_t)(L.total - tot_elems) * 4;
        } else {
            std::vector<int8_t> hi(tot_elems);
            std::vector<float>  hs(tot_rows);
            CB4_CHECK(cudaMalloc(&d_q_i8, tot_elems));
            CB4_CHECK(cudaMalloc(&d_q_sc, tot_rows * sizeof(float)));
            size_t cur_e = 0, cur_r = 0;
            for (const auto& m : mats) {
                for (int r = 0; r < m.N; ++r) {
                    const float* row = &hw[m.off + (size_t)r * m.K];
                    float amax = 1e-8f;
                    for (int k = 0; k < m.K; ++k) amax = std::max(amax, std::fabs(row[k]));
                    float sc = amax / 127.0f;
                    float inv = 127.0f / amax;
                    hs[cur_r + r] = sc;
                    for (int k = 0; k < m.K; ++k) {
                        int q = (int)std::lrint(row[k] * inv);
                        hi[cur_e + (size_t)r * m.K + k] = (int8_t)std::max(-127, std::min(127, q));
                    }
                }
                *m.dst = {m.N, m.K, nullptr, nullptr, d_q_i8 + cur_e, d_q_sc + cur_r};
                cur_e += (size_t)m.N * m.K;
                cur_r += (size_t)m.N;
            }
            CB4_CHECK(cudaMemcpy(d_q_i8, hi.data(), tot_elems, cudaMemcpyHostToDevice));
            CB4_CHECK(cudaMemcpy(d_q_sc, hs.data(), tot_rows * sizeof(float), cudaMemcpyHostToDevice));
            decode_weight_bytes = tot_elems + tot_rows * 4 + (size_t)(L.total - tot_elems) * 4;
        }
    }

    inline void launch_dec_gemv(const float* x, const DecodeMatView& W, const float* b, float* y, bool accum = false) {
        int acc = accum ? 1 : 0;
        int grid = (W.N + 3) / 4;
        if (decode_mode == 0)
            cb4::k_gemv_f32<<<grid, 128, 0, stream>>>(x, W.f32, b, y, W.N, W.K, acc);
        else if (decode_mode == 1)
            cb5::k_gemv_fp16_vec<<<grid, 128, 0, stream>>>(x, W.f16, b, y, W.N, W.K, acc);
        else
            cb5::k_gemv_i8_vec<<<grid, 128, 0, stream>>>(x, W.i8, W.sc, b, y, W.N, W.K, acc);
    }

    void emit_advance_patch_ops() {
        bool use_chip = (active_chip >= 0);
        cb5::k_uv_encode_cell_b1<<<(D_BYTE + 63) / 64, 64, 0, stream>>>(
            d_hist7, d_valid_prev, d_w + L.uv_emb, d_w + L.uv_cw, d_w + L.uv_cb, d_packed, D_BYTE);
        launch_dec_gemv(d_packed, dv_win, d_w + L.uv_win_b, d_x[0]);

        for (int l = 0; l < N_LAYERS; ++l) {
            const auto& lo = L.lay[l];
            const auto& cl = CL.lay[l];
            const auto& dv = dv_lay[l];
            auto& a = la[l];

            cb4::k_rmsnorm_fwd<<<1, 128, 0, stream>>>(d_x[l], d_w + lo.norm1_g, a.h1, nullptr, 1, D_MOD);
            cb5::k_conv4_step_b1<<<(D_MOD + 255) / 256, 256, 0, stream>>>(
                a.h1, d_w + lo.conv_w, d_w + lo.conv_b, d_ring3[l], a.c4, D_MOD);

            launch_dec_gemv(a.c4, dv.wy_vug, d_w + lo.wy_vug_b, a.vug);
            launch_dec_gemv(a.c4, dv.wy_bd,  d_w + lo.wy_bd_b,  a.bd);
            cb4::k_causal_wy_step<<<N_HEADS, 32, 0, stream>>>(a.vug, a.bd, d_wys[l], a.wy, N_HEADS);

            launch_dec_gemv(a.wy, dv.wy_out, d_w + lo.wy_out_b, a.wy_out);
            if (use_chip) {
                cb4::k_gemv_f32<<<(CHIP_RANK + 3) / 4, 128, 0, stream>>>(a.wy, d_cw + cl.wy_A, nullptr, a.chip_wy_mid, CHIP_RANK, D_MOD, 0);
                cb4::k_gemv_f32<<<(D_MOD + 3) / 4, 128, 0, stream>>>(a.chip_wy_mid, d_cw + cl.wy_B, nullptr, a.wy_out, D_MOD, CHIP_RANK, 1);
            }
            cb4::k_add_vec<<<(D_MOD + 255) / 256, 256, 0, stream>>>(a.x_mid, d_x[l], a.wy_out, D_MOD);

            cb4::k_rmsnorm_fwd<<<1, 128, 0, stream>>>(a.x_mid, d_w + lo.norm2_g, a.h2, nullptr, 1, D_MOD);
            launch_dec_gemv(a.h2, dv.ffn1, d_w + lo.ffn1_b, a.ffn_ug);
            cb4::k_swiglu_fwd<<<(FFN_HID + 255) / 256, 256, 0, stream>>>(a.ffn_ug, a.ffn_act, 1, FFN_HID);
            launch_dec_gemv(a.ffn_act, dv.ffn2, d_w + lo.ffn2_b, a.ffn_out);
            if (use_chip) {
                cb4::k_gemv_f32<<<(CHIP_RANK + 3) / 4, 128, 0, stream>>>(a.ffn_act, d_cw + cl.ffn_A, nullptr, a.chip_ffn_mid, CHIP_RANK, FFN_HID, 0);
                cb4::k_gemv_f32<<<(D_MOD + 3) / 4, 128, 0, stream>>>(a.chip_ffn_mid, d_cw + cl.ffn_B, nullptr, a.ffn_out, D_MOD, CHIP_RANK, 1);
            }
            cb4::k_add_vec<<<(D_MOD + 255) / 256, 256, 0, stream>>>(d_x[l + 1], a.x_mid, a.ffn_out, D_MOD);
        }

        cb4::k_rmsnorm_fwd<<<1, 128, 0, stream>>>(d_x[N_LAYERS], d_w + L.out_ng, d_z, nullptr, 1, D_MOD);
        launch_dec_gemv(d_z, dv_wunp, d_w + L.uv_wunp_b, d_dec_base);
        cb5::k_uv_commit_hist_b1<<<1, 1, 0, stream>>>(d_hist7, d_valid_prev);
    }

    void advance_patch_device_only(const uint8_t cell4[4], bool use_graph = true) {
        CB4_CHECK(cudaMemcpyAsync(d_hist7 + 3, cell4, 4, cudaMemcpyHostToDevice, stream));
        if (use_graph) {
            if (!patch_graph || graph_mode != decode_mode || graph_chip != active_chip) {
                invalidate_graph();
                cudaGraph_t g = nullptr;
                CB4_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                emit_advance_patch_ops();
                CB4_CHECK(cudaStreamEndCapture(stream, &g));
                CB4_CHECK(cudaGraphInstantiate(&patch_graph, g, 0));
                CB4_CHECK(cudaGraphDestroy(g));
                graph_mode = decode_mode;
                graph_chip = active_chip;
            }
            CB4_CHECK(cudaGraphLaunch(patch_graph, stream));
        } else {
            emit_advance_patch_ops();
        }
    }

    void decode_reset() {
        for (int l = 0; l < N_LAYERS; ++l) {
            CB4_CHECK(cudaMemsetAsync(d_ring3[l], 0, (size_t)3 * D_MOD * 4, stream));
            CB4_CHECK(cudaMemsetAsync(d_wys[l],   0, (size_t)D_MOD * 4, stream));
        }
        CB4_CHECK(cudaMemsetAsync(d_hist7, 0, 8, stream));
        CB4_CHECK(cudaMemsetAsync(d_cell4, 0, 4, stream));
        CB4_CHECK(cudaMemsetAsync(d_valid_prev, 0, sizeof(int), stream));
        // Initial patch uses learned BOS state!
        launch_dec_gemv(d_w + L.uv_bos, dv_wunp, d_w + L.uv_wunp_b, d_dec_base);
        std::memset(h_cell4, 0, 4);
        cur_slot = 0;
    }

    void eval_current_byte_logits(float out_256[VOCAB]) {
        cb5::k_uv_scribe_slot_b1<D_BYTE><<<1, D_BYTE, 0, stream>>>(
            d_dec_base, d_cell4, d_w + L.uv_emb, d_w + L.uv_wintra, d_dec_act64, cur_slot);
        launch_dec_gemv(d_dec_act64, dv_wlm, d_w + L.uv_lm_b, d_dec_logits);
        CB4_CHECK(cudaMemcpyAsync(out_256, d_dec_logits, VOCAB * 4, cudaMemcpyDeviceToHost, stream));
        CB4_CHECK(cudaStreamSynchronize(stream));
    }

    void commit_byte(uint8_t b, bool use_graph = true) {
        h_cell4[cur_slot] = b;
        CB4_CHECK(cudaMemcpyAsync(d_cell4 + cur_slot, &b, 1, cudaMemcpyHostToDevice, stream));
        cur_slot++;
        if (cur_slot == STRIDE) {
            advance_patch_device_only(h_cell4, use_graph);
            cur_slot = 0;
        }
    }

    // Save/Load compact FP16 `.cb5` Modular Brain
    bool save_cb5(const std::string& path) {
        sync_chip_from_gpu();
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[16] = {
            CB5L_MAGIC, 1u, (uint32_t)STRIDE, (uint32_t)D_BYTE, (uint32_t)D_MOD,
            (uint32_t)FFN_HID, (uint32_t)N_HEADS, (uint32_t)N_LAYERS,
            (uint32_t)CHIP_RANK, (uint32_t)L.total, (uint32_t)chips.size()
        };
        f.write((char*)hdr, 64);
        std::vector<float> hw(L.total);
        CB4_CHECK(cudaMemcpy(hw.data(), d_w, (size_t)L.total * 4, cudaMemcpyDeviceToHost));
        std::vector<uint16_t> h16(L.total);
        for (int i = 0; i < L.total; ++i) { __half h = __float2half_rn(hw[i]); std::memcpy(&h16[i], &h, 2); }
        f.write((char*)h16.data(), (size_t)L.total * 2);

        std::vector<uint16_t> c16(CL.total);
        for (const auto& c : chips) {
            f.write(c.name, 32);
            f.write((const char*)&c.frozen, 1);
            f.write((const char*)c.key, D_MOD * 4);
            for (int i = 0; i < CL.total; ++i) { __half h = __float2half_rn(c.params[i]); std::memcpy(&c16[i], &h, 2); }
            f.write((char*)c16.data(), (size_t)CL.total * 2);
        }
        return true;
    }

    bool load_cb5(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[16]; f.read((char*)hdr, 64);
        if (hdr[0] != CB5L_MAGIC || hdr[2] != STRIDE || hdr[3] != D_BYTE || hdr[4] != D_MOD || hdr[7] != N_LAYERS)
            return false;
        std::vector<uint16_t> h16(L.total);
        f.read((char*)h16.data(), (size_t)L.total * 2);
        std::vector<float> hw(L.total);
        for (int i = 0; i < L.total; ++i) hw[i] = __half2float(*reinterpret_cast<const __half*>(&h16[i]));
        CB4_CHECK(cudaMemcpy(d_w, hw.data(), (size_t)L.total * 4, cudaMemcpyHostToDevice));

        uint32_t nc = hdr[10];
        chips.clear();
        std::vector<uint16_t> c16(CL.total);
        for (uint32_t ci = 0; ci < nc; ++ci) {
            SkillChipHost c{};
            f.read(c.name, 32);
            f.read((char*)&c.frozen, 1);
            f.read((char*)c.key, D_MOD * 4);
            f.read((char*)c16.data(), (size_t)CL.total * 2);
            c.params.resize(CL.total);
            for (int i = 0; i < CL.total; ++i) c.params[i] = __half2float(*reinterpret_cast<const __half*>(&c16[i]));
            chips.push_back(std::move(c));
        }
        active_chip = chips.empty() ? -1 : (int)chips.size() - 1;
        if (active_chip >= 0) load_chip_to_gpu(active_chip);
        invalidate_graph();
        return true;
    }
};

static std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint8_t> buf(sz);
    f.read((char*)buf.data(), sz);
    return buf;
}

static double wsd_lr(int step, int total, double lr_max, double lr_min) {
    double p = std::max(0.0, std::min(1.0, (double)step / std::max(1, total)));
    if (p < 0.06) return lr_max * (p / 0.06);
    if (p < 0.55) return lr_max;
    double q = (p - 0.55) / 0.45;
    return lr_min + (lr_max - lr_min) * (1.0 - std::sqrt(q));
}

// =============================================================================
// Dual-Mode (FP32 Exact + WMMA Tensor Core) Central Finite-Difference Audit!
// Plus Exact Prefill vs Streaming CUDA-Graph Decode Parity Check!
// =============================================================================
static int run_grad_check() {
    std::printf("==========================================================================\n");
    std::printf("CarbonBrain v5-Lang (CB5L) Pure-CUDA Exact Gradient & Decode Parity Audit\n");
    std::printf("==========================================================================\n");
    CarbonV5Engine eng;
    eng.init(2, 32, 123); // B=2, M=32 patches (T=128 bytes -> BM=64 exact WMMA!)
    eng.spawn_chip("audit_chip", 555, true);
    int B = 2, M = 32, T = M * STRIDE, BT = B * T;
    std::mt19937 rng(999);
    std::vector<uint8_t> htok(BT);
    for (int i = 0; i < BT; ++i) htok[i] = (uint8_t)(32 + (rng() % 90));
    CB4_CHECK(cudaMemcpy(eng.d_tok, htok.data(), BT, cudaMemcpyHostToDevice));

    // 1. Exact Prefill vs Streaming Decode Parity Check (FP32)
    eng.load_chip_to_gpu(-1); // Core-only parity check
    eng.forward(1, 16, false); // T = 64 bytes
    std::vector<float> l_pre(64 * VOCAB), l_str(64 * VOCAB);
    CB4_CHECK(cudaMemcpy(l_pre.data(), eng.d_logits, 64 * VOCAB * 4, cudaMemcpyDeviceToHost));
    eng.build_decode_bank(0);
    eng.decode_reset();
    for (int t = 0; t < 64; ++t) {
        eng.eval_current_byte_logits(&l_str[t * VOCAB]);
        eng.commit_byte(htok[t], true);
    }
    float max_dec_diff = 0.0f;
    for (size_t i = 0; i < l_pre.size(); ++i) max_dec_diff = std::max(max_dec_diff, std::fabs(l_pre[i] - l_str[i]));
    bool dec_ok = (max_dec_diff < 1e-4f);
    std::printf("  [DECODE PARITY] Batch Prefill vs CUDA-Graph Streaming (T=64 B, FP32): max_diff=%.2e [%s]\n",
                max_dec_diff, dec_ok ? "PASS" : "FAIL");

    // 2. Dual-Mode Central Finite-Difference Gradient Check (with Skill Chip active!)
    eng.load_chip_to_gpu(0);
    std::vector<float> hw(eng.L.total), hg(eng.L.total), hcw(eng.CL.total), hcg(eng.CL.total);
    CB4_CHECK(cudaMemcpy(hw.data(), eng.d_w, hw.size() * 4, cudaMemcpyDeviceToHost));
    CB4_CHECK(cudaMemcpy(hcw.data(), eng.d_cw, hcw.size() * 4, cudaMemcpyDeviceToHost));

    std::vector<std::string> targets = {
        "uv.E", "uv.cw", "uv.cb", "uv.Win",
        "L0.n1g", "L0.cw", "L0.wyvw", "L0.wybw", "L0.wyow", "L0.f1w", "L0.f2w",
        "L4.wyvw", "L7.wyow", "out.ng", "uv.bos", "uv.Wunp", "uv.Wintra", "uv.Wlm"
    };

    auto eval_fp64_loss = [&]() -> double {
        eng.forward(B, M, false);
        std::vector<float> hl(BT * VOCAB);
        CB4_CHECK(cudaMemcpy(hl.data(), eng.d_logits, (size_t)BT * VOCAB * 4, cudaMemcpyDeviceToHost));
        double tot_l = 0.0;
        for (int t = 0; t < BT; ++t) {
            const float* row = &hl[(size_t)t * VOCAB];
            double mx = row[0];
            for (int v = 1; v < VOCAB; ++v) if (row[v] > mx) mx = row[v];
            double z = 0.0;
            for (int v = 0; v < VOCAB; ++v) z += std::exp((double)row[v] - mx);
            tot_l += (mx + std::log(z) - (double)row[htok[t]]);
        }
        return tot_l / (double)BT;
    };

    int pass = dec_ok ? 1 : 0, tot = 1;
    double max_rel = 0.0;
    for (int mode = 0; mode < 2; ++mode) {
        bool use_tc = (mode == 1);
        float ls = use_tc ? 1024.0f : 1.0f;
        std::printf("\n--- Mode %d: %s (loss_scale=%.0f) ---\n", mode + 1,
                    use_tc ? "Mixed-Precision WMMA Tensor Cores" : "Exact FP32 Reference", ls);
        eng.forward(B, M, use_tc);
        eng.backward(B, M, true, true, use_tc, true, ls);
        CB4_CHECK(cudaMemcpy(hg.data(), eng.d_g, hg.size() * 4, cudaMemcpyDeviceToHost));
        CB4_CHECK(cudaMemcpy(hcg.data(), eng.d_cg, hcg.size() * 4, cudaMemcpyDeviceToHost));
        float inv_ls = 1.0f / ls;
        for (float& g : hg) g *= inv_ls;
        for (float& g : hcg) g *= inv_ls;

        float eps = 2e-3f;
        for (const auto& tname : targets) {
            const TensorSpan* sp = nullptr;
            for (const auto& s : eng.L.spans) if (s.name == tname) { sp = &s; break; }
            if (!sp) continue;
            int bi = sp->offset;
            float best_g = -1.0f;
            for (int i = 0; i < sp->size; i += std::max(1, sp->size / 257)) {
                float ag = std::fabs(hg[sp->offset + i]);
                if (ag > best_g) { best_g = ag; bi = sp->offset + i; }
            }
            float orig = hw[bi], pv = orig + eps, mv = orig - eps;
            CB4_CHECK(cudaMemcpy(eng.d_w + bi, &pv, 4, cudaMemcpyHostToDevice)); double L1 = eval_fp64_loss();
            CB4_CHECK(cudaMemcpy(eng.d_w + bi, &mv, 4, cudaMemcpyHostToDevice)); double L2 = eval_fp64_loss();
            CB4_CHECK(cudaMemcpy(eng.d_w + bi, &orig, 4, cudaMemcpyHostToDevice));
            double num = (double)(L1 - L2) / (2.0 * eps), ana = (double)hg[bi];
            double rel = std::fabs(num - ana) / std::max(1e-4, std::fabs(num) + std::fabs(ana));
            max_rel = std::max(max_rel, rel);
            bool ok = (rel < (use_tc ? 0.035 : 0.015));
            if (ok) pass++;
            tot++;
            std::printf("  %-9s idx=%-8d | ana=%+.6f num=%+.6f | rel=%.5f [%s]\n",
                        tname.c_str(), bi, ana, num, rel, ok ? "PASS" : "FAIL");
        }
        struct CT { const char* name; int off, sz; };
        CT cts[4] = {
            {"chip.wyA",  eng.CL.lay[3].wy_A,  CHIP_RANK * D_MOD},
            {"chip.wyB",  eng.CL.lay[3].wy_B,  D_MOD * CHIP_RANK},
            {"chip.ffnA", eng.CL.lay[6].ffn_A, CHIP_RANK * FFN_HID},
            {"chip.ffnB", eng.CL.lay[6].ffn_B, D_MOD * CHIP_RANK}
        };
        for (const auto& ct : cts) {
            int bi = ct.off; float best_g = -1.0f;
            for (int i = 0; i < ct.sz; i += std::max(1, ct.sz / 127)) {
                float ag = std::fabs(hcg[ct.off + i]);
                if (ag > best_g) { best_g = ag; bi = ct.off + i; }
            }
            float orig = hcw[bi], pv = orig + eps, mv = orig - eps;
            CB4_CHECK(cudaMemcpy(eng.d_cw + bi, &pv, 4, cudaMemcpyHostToDevice)); double L1 = eval_fp64_loss();
            CB4_CHECK(cudaMemcpy(eng.d_cw + bi, &mv, 4, cudaMemcpyHostToDevice)); double L2 = eval_fp64_loss();
            CB4_CHECK(cudaMemcpy(eng.d_cw + bi, &orig, 4, cudaMemcpyHostToDevice));
            double num = (double)(L1 - L2) / (2.0 * eps), ana = (double)hcg[bi];
            double rel = std::fabs(num - ana) / std::max(1e-4, std::fabs(num) + std::fabs(ana));
            max_rel = std::max(max_rel, rel);
            bool ok = (rel < (use_tc ? 0.035 : 0.015));
            if (ok) pass++;
            tot++;
            std::printf("  %-9s idx=%-8d | ana=%+.6f num=%+.6f | rel=%.5f [%s]\n",
                        ct.name, bi, ana, num, rel, ok ? "PASS" : "FAIL");
        }
    }
    std::printf("\nTotal CarbonBrain v5-Lang Audit: %d/%d PASS (max_rel=%.5f | Core=%d params / %.2f MiB FP16 / %.2f MiB INT8)\n",
                pass, tot, max_rel, eng.L.total, eng.L.total * 2.0 / 1048576.0, eng.L.total * 1.0 / 1048576.0);
    return (pass == tot) ? 0 : 1;
}

static void run_bench_decode(CarbonV5Engine& eng) {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    double l2_mib = prop.l2CacheSize / 1048576.0;
    std::printf("==========================================================================\n");
    std::printf("CarbonBrain v5-Lang LIVE Blackwell CUDA-Graph Decode Benchmark (%s | L2=%.1f MiB)\n",
                prop.name, l2_mib);
    std::printf("==========================================================================\n");

    uint8_t tok[256];
    for (int i = 0; i < 256; ++i) tok[i] = (uint8_t)('a' + (i % 26));
    const char* names[3] = {"CB5L_12M_FP32", "CB5L_12M_FP16", "CB5L_12M_INT8"};

    // Reference FP32 prefill logits for T=64
    CB4_CHECK(cudaMemcpy(eng.d_tok, tok, 64, cudaMemcpyHostToDevice));
    eng.forward(1, 16, false);
    std::vector<float> ref64(64 * VOCAB);
    CB4_CHECK(cudaMemcpy(ref64.data(), eng.d_logits, 64 * VOCAB * 4, cudaMemcpyDeviceToHost));

    for (int m = 0; m < 3; ++m) {
        eng.build_decode_bank(m);
        // Parity check T=64
        std::vector<float> str64(64 * VOCAB);
        eng.decode_reset();
        for (int t = 0; t < 64; ++t) {
            eng.eval_current_byte_logits(&str64[t * VOCAB]);
            eng.commit_byte(tok[t], true);
        }
        float mdiff = 0.0f;
        for (size_t i = 0; i < ref64.size(); ++i) mdiff = std::max(mdiff, std::fabs(ref64[i] - str64[i]));

        // Warmup & Timed CUDA-Graph AdvancePatch (64 cells = 256 bytes, same metric as SpinorFlow!)
        eng.decode_reset();
        for (int c = 0; c < 8; ++c) eng.advance_patch_device_only(tok + c * 4, true);
        CB4_CHECK(cudaStreamSynchronize(eng.stream));

        eng.decode_reset();
        CB4_CHECK(cudaStreamSynchronize(eng.stream));
        auto t0 = std::chrono::steady_clock::now();
        for (int c = 0; c < 64; ++c) eng.advance_patch_device_only(tok + c * 4, true);
        CB4_CHECK(cudaStreamSynchronize(eng.stream));
        double ms_patch = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        // Full end-to-end streaming byte decode (including all 256 intra-patch scribe + W_lm + D2H logits!)
        float logits[VOCAB];
        eng.decode_reset();
        CB4_CHECK(cudaStreamSynchronize(eng.stream));
        auto e0 = std::chrono::steady_clock::now();
        for (int t = 0; t < 256; ++t) {
            eng.eval_current_byte_logits(logits);
            eng.commit_byte(tok[t], true);
        }
        CB4_CHECK(cudaStreamSynchronize(eng.stream));
        double ms_e2e = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - e0).count();

        double w_mib = eng.decode_weight_bytes / 1048576.0;
        std::printf("[RTX5050 CarbonV5]   %-14s | W=%5.2f MiB (%4.1f%% L2) | diff=%.2e | CellGraph=%5.3f ms/cell (%7.0f B/s) | FullChat=%6.0f B/s | O(1) VRAM\n",
                    names[m], w_mib, 100.0 * w_mib / l2_mib, mdiff,
                    ms_patch / 64.0, 256.0 / (ms_patch * 1e-3), 256.0 / (ms_e2e * 1e-3));
    }
}

int main(int argc, char** argv) {
    bool do_grad = false, do_bench = false, do_chat = false, do_info = false;
    std::string train_file, eval_file, extrap_file, niah_file, weights_in, weights_out, reply_str;
    int steps = 1500, batch = 32, patches = 256, gen_len = 220, seed = -1, dec_mode = 1;
    double lr_max = 1.2e-3, temp = 0.55, top_p = 0.85;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--grad-check") do_grad = true;
        else if (a == "--bench-decode") do_bench = true;
        else if (a == "--chat") do_chat = true;
        else if (a == "--info") do_info = true;
        else if (a == "--train" && i + 1 < argc) train_file = argv[++i];
        else if (a == "--eval" && i + 1 < argc) eval_file = argv[++i];
        else if (a == "--eval-extrap" && i + 1 < argc) extrap_file = argv[++i];
        else if (a == "--eval-niah" && i + 1 < argc) niah_file = argv[++i];
        else if (a == "--weights" && i + 1 < argc) weights_in = argv[++i];
        else if (a == "--out" && i + 1 < argc) weights_out = argv[++i];
        else if (a == "--reply" && i + 1 < argc) reply_str = argv[++i];
        else if (a == "--steps" && i + 1 < argc) steps = std::stoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch = std::stoi(argv[++i]);
        else if (a == "--patches" && i + 1 < argc) patches = std::stoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr_max = std::stod(argv[++i]);
        else if (a == "--gen" && i + 1 < argc) gen_len = std::stoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::stod(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = std::stod(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoi(argv[++i]);
        else if (a == "--fp32") dec_mode = 0;
        else if (a == "--fp16") dec_mode = 1;
        else if (a == "--int8") dec_mode = 2;
    }

    if (do_grad) return run_grad_check();

    CarbonV5Engine eng;
    int init_B = (!train_file.empty() || !eval_file.empty()) ? batch : 1;
    int init_M = (!train_file.empty() || !eval_file.empty()) ? patches : 16;
    eng.init(init_B, init_M, 42);
    if (!weights_in.empty()) {
        if (!eng.load_cb5(weights_in)) {
            std::fprintf(stderr, "Failed to load CB5L: %s\n", weights_in.c_str());
            return 1;
        }
        std::printf("Loaded CB5L %s (Core=%d params / %.2f MiB FP16 / %.2f MiB INT8 | Chips=%zu)\n",
                    weights_in.c_str(), eng.L.total, eng.L.total * 2.0 / 1048576.0,
                    eng.L.total * 1.0 / 1048576.0, eng.chips.size());
    }

    if (do_info) return 0;
    if (do_bench) { run_bench_decode(eng); return 0; }
    if (!niah_file.empty()) {
        std::ifstream nf(niah_file);
        if (!nf) { std::fprintf(stderr, "Cannot open NIAH: %s\n", niah_file.c_str()); return 1; }
        std::string raw((std::istreambuf_iterator<char>(nf)), std::istreambuf_iterator<char>());
        eng.build_decode_bank(dec_mode);
        auto exs = [&](size_t pos, const std::string& key, std::string& val) -> size_t {
            size_t k = raw.find("\"" + key + "\"", pos); if (k == std::string::npos) return std::string::npos;
            size_t q1 = raw.find('"', raw.find(':', k) + 1); if (q1 == std::string::npos) return std::string::npos;
            val.clear();
            for (size_t i = q1 + 1; i < raw.size(); ++i) {
                if (raw[i] == '\\' && i + 1 < raw.size()) { char c = raw[++i]; val.push_back(c == 'n' ? '\n' : (c == 't' ? '\t' : c)); }
                else if (raw[i] == '"') return i + 1;
                else val.push_back(raw[i]);
            }
            return std::string::npos;
        };
        size_t cur = 0; int pass = 0, total = 0; float lg[VOCAB];
        std::printf("=== CB5L Needle-in-a-Haystack (Passkey) Audit ===\n");
        while (true) {
            std::string ans, pr;
            size_t p1 = exs(cur, "answer", ans); if (p1 == std::string::npos) break;
            size_t p2 = exs(p1, "prompt", pr); if (p2 == std::string::npos) break;
            cur = p2; eng.decode_reset();
            for (char c : pr) eng.commit_byte((uint8_t)c, true);
            std::string pred;
            for (int k = 0; k < (int)ans.size(); ++k) {
                eng.eval_current_byte_logits(lg);
                int best = 0; for (int v = 1; v < VOCAB; ++v) if (lg[v] > lg[best]) best = v;
                pred.push_back((char)best); eng.commit_byte((uint8_t)best, true);
            }
            bool ok = (pred == ans); if (ok) pass++; total++;
            std::printf("  Case %2d (%4zu B): expected=%s got=%s [%s]\n", total, pr.size(), ans.c_str(), pred.c_str(), ok ? "PASS" : "FAIL");
        }
        std::printf("  CB5L NIAH Total: %d / %d (%.1f%%)\n", pass, total, total ? 100.0 * pass / total : 0.0);
        return 0;
    }

    // Pure-CUDA Stride-4 WMMA Pre-training (--train): T = 4 * patches bytes per sequence!
    if (!train_file.empty()) {
        auto all_bytes = read_file_bytes(train_file);
        int T = patches * STRIDE;
        if ((int)all_bytes.size() < T + 64) { std::fprintf(stderr, "Corpus too small: %s\n", train_file.c_str()); return 1; }
        size_t split = (all_bytes.size() * 92) / 100;
        std::vector<uint8_t> tr(all_bytes.begin(), all_bytes.begin() + split);
        std::vector<uint8_t> va(all_bytes.begin() + split, all_bytes.end());
        std::printf("==========================================================================\n");
        std::printf("CarbonBrain v5-Lang STRIDE-4 PURE-CUDA Trainer (Blackwell sm_120a | 0%% PyTorch)\n");
        std::printf("  Core: %d params (%.2f MiB FP16) | Train=%zu B | Val=%zu B | B=%d M=%d (T=%d B!)\n",
                    eng.L.total, eng.L.total * 2.0 / 1048576.0, tr.size(), va.size(), batch, patches, T);
        std::printf("==========================================================================\n");

        std::mt19937 rng(2026);
        int BT = batch * T;
        std::vector<uint8_t> htok(BT);
        auto t0 = std::chrono::steady_clock::now();
        double val0 = eng.eval_bpc(va, std::min(batch, 8), patches, 8);
        double best_val = val0;
        if (!weights_out.empty()) eng.save_cb5(weights_out);
        std::printf("  Step 0000/%04d | Val BPC = %.4f (init)\n", steps, val0);
        std::fflush(stdout);

        double lr_scale = 1.0;
        int log_every = std::max(1, std::min(150, steps / 10));
        for (int st = 1; st <= steps; ++st) {
            for (int b = 0; b < batch; ++b) {
                size_t pos = rng() % (tr.size() - T);
                std::memcpy(&htok[(size_t)b * T], &tr[pos], T);
            }
            CB4_CHECK(cudaMemcpyAsync(eng.d_tok, htok.data(), BT, cudaMemcpyHostToDevice, eng.stream));
            eng.forward(batch, patches, true);
            bool log_it = (st % log_every == 0 || st == steps);
            float lv = eng.backward(batch, patches, true, false, true, log_it, 1024.0f);
            float cur_lr = (float)(wsd_lr(st, steps, lr_max, std::min(lr_max * 0.1, 8e-5)) * lr_scale);
            eng.step_opt(true, cur_lr, 1e-2f, 0.5f, 0.0f);
            if (log_it) {
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double vbpc = eng.eval_bpc(va, std::min(batch, 8), patches, 8);
                bool saved_best = false, rolled_back = false;
                if (std::isfinite(vbpc) && vbpc < best_val && !weights_out.empty()) {
                    best_val = vbpc;
                    eng.save_cb5(weights_out);
                    saved_best = true;
                } else if ((!std::isfinite(vbpc) || vbpc > best_val + 0.35) && !weights_out.empty()) {
                    eng.load_cb5(weights_out);
                    CB4_CHECK(cudaMemset(eng.d_m, 0, (size_t)eng.L.total * 4));
                    CB4_CHECK(cudaMemset(eng.d_v, 0, (size_t)eng.L.total * 4));
                    eng.core_step = 0;
                    lr_scale *= 0.5;
                    rolled_back = true;
                }
                std::printf("  Step %04d/%04d (%5.1fs | %7.0f B/s | lr=%.2e) | Train BPC=%.4f | Val BPC=%.4f%s%s\n",
                            st, steps, sec, (double)st * BT / sec, cur_lr, lv / 0.69314718, vbpc,
                            saved_best ? " [BEST SAVED]" : "",
                            rolled_back ? " [SPIKE GUARD -> LR/2]" : "");
                std::fflush(stdout);
            }
        }
        if (!weights_out.empty())
            std::printf("Best Pure-CUDA CarbonBrain v5-Lang (Val BPC=%.4f) -> %s\n", best_val, weights_out.c_str());
        return 0;
    }

    // Long-Context Extrapolation Sweep (1K -> 4K -> 8K -> 16K -> 32K bytes, O(1) VRAM!)
    if (!extrap_file.empty()) {
        auto eb = read_file_bytes(extrap_file);
        if (eb.size() < 32768) { std::fprintf(stderr, "Need >=32768 bytes for extrapolation sweep\n"); return 1; }
        eng.build_decode_bank(dec_mode);
        eng.decode_reset();
        std::printf("==========================================================================\n");
        std::printf("CarbonBrain v5-Lang Long-Context Extrapolation Sweep (1K -> 32K B | O(1) VRAM!)\n");
        std::printf("==========================================================================\n");
        double sum_nats = 0.0;
        double win_nats[5] = {}; int win_cnt[5] = {};
        float logits[VOCAB];
        auto t0 = std::chrono::steady_clock::now();
        for (int t = 0; t < 32768; ++t) {
            eng.eval_current_byte_logits(logits);
            float mx = logits[0]; for (int v = 1; v < VOCAB; ++v) mx = std::max(mx, logits[v]);
            double z = 0.0; for (int v = 0; v < VOCAB; ++v) z += std::exp((double)(logits[v] - mx));
            double nll = (double)mx + std::log(z) - (double)logits[eb[t]];
            sum_nats += nll;
            int w = (t < 1024) ? 0 : (t < 4096) ? 1 : (t < 8192) ? 2 : (t < 16384) ? 3 : 4;
            win_nats[w] += nll; win_cnt[w]++;
            eng.commit_byte(eb[t], true);
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const char* wlbl[5] = {"0-1K", "1K-4K", "4K-8K", "8K-16K", "16K-32K"};
        for (int w = 0; w < 5; ++w)
            std::printf("  Window %-7s : BPC = %.4f\n", wlbl[w], (win_nats[w] / win_cnt[w]) / std::log(2.0));
        std::printf("  Overall 32K    : BPC = %.4f | Speed = %.0f B/s (%.2fs) | Constant O(1) VRAM!\n",
                    (sum_nats / 32768.0) / std::log(2.0), 32768.0 / sec, sec);
        return 0;
    }

    // Streaming L2-Resident CUDA-Graph Reply / Multi-Turn Chat
    if (!reply_str.empty() || do_chat) {
        eng.build_decode_bank(dec_mode);
        std::mt19937 rng(seed >= 0 ? (uint32_t)seed : std::random_device{}());

        auto sample_top_p = [&](const float logits[VOCAB]) -> uint8_t {
            float mx = -1e30f;
            for (int v = 0; v < VOCAB; ++v) mx = std::max(mx, logits[v]);
            struct Cand { uint8_t id; double p; };
            Cand cands[VOCAB];
            double sum = 0.0, inv_t = 1.0 / std::max(0.05, temp);
            for (int v = 0; v < VOCAB; ++v) {
                double p = std::exp((logits[v] - mx) * inv_t);
                cands[v] = {(uint8_t)v, p}; sum += p;
            }
            for (int v = 0; v < VOCAB; ++v) cands[v].p /= sum;
            std::sort(cands, cands + VOCAB, [](const Cand& a, const Cand& b) { return a.p > b.p; });
            double keep = 0.0; int cut = 0;
            for (; cut < VOCAB; ++cut) { keep += cands[cut].p; if (keep >= top_p) { ++cut; break; } }
            std::uniform_real_distribution<double> ud(0.0, keep);
            double r = ud(rng), acc = 0.0;
            for (int i = 0; i < cut; ++i) { acc += cands[i].p; if (acc >= r) return cands[i].id; }
            return cands[0].id;
        };

        auto generate = [&](const std::string& ptxt, bool reset_state) -> bool {
            if (reset_state) eng.decode_reset();
            auto t0 = std::chrono::steady_clock::now();
            for (char c : ptxt) eng.commit_byte((uint8_t)c, true);
            float logits[VOCAB];
            std::string out_buf;
            bool ended_user = false;
            int emitted = 0;
            for (int i = 0; i < gen_len; ++i) {
                eng.eval_current_byte_logits(logits);
                uint8_t nxt = sample_top_p(logits);
                out_buf.push_back((char)nxt);
                emitted++;
                if (out_buf.size() >= 6 && out_buf.compare(out_buf.size() - 6, 6, "\nUser:") == 0) {
                    out_buf.resize(out_buf.size() - 6); ended_user = true; break;
                }
                if (out_buf.size() >= 2 && out_buf[out_buf.size() - 1] == '\n' && out_buf[out_buf.size() - 2] == '\n') {
                    out_buf.resize(out_buf.size() - 2); break;
                }
                eng.commit_byte(nxt, true);
            }
            while (!out_buf.empty() && (out_buf.back() == '\n' || out_buf.back() == '\r')) out_buf.pop_back();
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("%s\n  [%d B | %.1f ms | %.0f B/s | CB5L Stride-4 CUDA-Graph | O(1) VRAM]\n",
                        out_buf.c_str(), emitted, sec * 1000.0, (ptxt.size() + emitted) / std::max(1e-6, sec));
            std::fflush(stdout);
            return ended_user;
        };

        if (!reply_str.empty()) {
            std::printf("User> %s\nCarbon> ", reply_str.c_str());
            generate("User: " + reply_str + "\nCarbon: ", true);
        } else {
            eng.decode_reset();
            std::string line;
            bool first_turn = true, prev_user = false;
            std::printf("CarbonBrain v5-Lang Blackwell CUDA-Graph Chat (Stride-4 | 0%% PyTorch). Commands: /reset, quit\n");
            while (true) {
                std::printf("\nYou> "); std::fflush(stdout);
                if (!std::getline(std::cin, line) || line == "quit") break;
                if (line == "/reset") { eng.decode_reset(); first_turn = true; prev_user = false; std::printf("[Reset]\n"); continue; }
                std::printf("Carbon> ");
                std::string turn = first_turn ? ("User: " + line + "\nCarbon: ")
                                 : (prev_user ? (": " + line + "\nCarbon: ") : ("\nUser: " + line + "\nCarbon: "));
                prev_user = generate(turn, false);
                first_turn = false;
            }
        }
    }
    return 0;
}
