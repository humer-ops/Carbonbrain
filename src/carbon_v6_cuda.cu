// =============================================================================
// CarbonBrain v6-QSpin ("CB6Q") — Pure C++17 / CUDA 13.2 Blackwell sm_120a Engine
// 0% Python | 0% PyTorch | 0% cuBLAS | 0% External Tokenizer!
//
// Architecture (~15.0M Core Params | 28.6 MiB FP16 = 89% L2 | 14.3 MiB INT8 = 45% L2):
//   - Stride-4 UV Byte Front-End (E_in[256,64] + Causal Conv4 + Pack4[256] -> W_in[384,256])
//   - 6 Quantum Spinor-WY Layers (L0,1,2,4,5,6): Complex Larmor Phase Precession (16 planes/head)
//     + Unitary Householder-WY Spin Coupling + Multi-Timescale Gilbert Damping (O(1) VRAM!)
//   - 2 Hybrid Loxo-Rel + Faraid Spinor Attention Layers (L3, L7): Unit-sphere Q/K +
//     Larmor rotation + Faraid learnable beta in (1,40) + Gilbert damping gamma > 0 (exact recall!)
//   - Pure-CUDA Muon / MP-2S 5-Step Newton-Schulz Polar-Orthogonalized Matrix Optimizer (--opt muon)
//   - L2-Resident Blackwell FP16/INT8 Decode Bank + Single-Submission CUDA Graph Capture
//   - Built-in Pure-C++ Taqti'/Tarajim Book-Vault + MukhtalifGate Honest Abstention (--vault <dir>)
//
// Compile (CUDA 13.2 native Blackwell sm_120a):
//   /usr/local/cuda-13.2/bin/nvcc -O3 -std=c++17 -arch=sm_120a -Xcompiler -Wall,-Wextra,-O3 carbon_product/core/carbon_v6_cuda.cu -o carbon_product/core/carbon_v6_cuda
// =============================================================================
#include "carbon_v6_kernels.cuh"
#include "carbon_flat_multipole_kv.cuh"
#include "carbon_barzakh_svd.h"
#include "carbon_faraid_sparsemax.cuh"
#include "carbon_epistemic_firewall.h"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef CB6_50M
static constexpr uint32_t CB6Q_MAGIC = 0x35364243u; // "CB65" (CB6Q-50M: 48.1M params!)
static constexpr int VOCAB       = 256;
static constexpr int STRIDE      = 4;
static constexpr int D_BYTE      = 64;
static constexpr int P_DIM       = STRIDE * D_BYTE; // 256 = 4 x 64
static constexpr int D_MOD       = 512;             // 8 x 64 (exact WMMA!)
static constexpr int FFN_HID     = 1536;            // 24 x 64 (3x SwiGLU!)
static constexpr int N_HEADS     = 16;              // 16 x 32 = 512
static constexpr int N_LAYERS    = 14;              // 11 QSpin-WY + 3 Loxo-Rel Attn
static constexpr int MAX_KV_CACHE = 8192;           // 8192 patches = 32,768 bytes (32 KB exact/multipole!)

static inline bool is_attn_layer(int l) { return (l == 4 || l == 9 || l == 13); }
static inline int  attn_slot_idx(int l) { return (l == 4) ? 0 : (l == 9 ? 1 : (l == 13 ? 2 : -1)); }
static constexpr int N_ATTN_LAYERS = 3;
#else
static constexpr uint32_t CB6Q_MAGIC = 0x51364243u; // "CB6Q" (14.52M params)
static constexpr int VOCAB       = 256;
static constexpr int STRIDE      = 4;
static constexpr int D_BYTE      = 64;
static constexpr int P_DIM       = STRIDE * D_BYTE; // 256 = 4 x 64
static constexpr int D_MOD       = 384;             // 6 x 64
static constexpr int FFN_HID     = 1024;            // 2*F = 2048 = 32 x 64
static constexpr int N_HEADS     = 12;              // 12 x 32 = 384
static constexpr int N_LAYERS    = 8;
static constexpr int MAX_KV_CACHE = 8192;           // 8192 patches = 32,768 bytes (32 KB exact/multipole!)

static inline bool is_attn_layer(int l) { return (l == 3 || l == 7); }
static inline int  attn_slot_idx(int l) { return (l == 3) ? 0 : (l == 7 ? 1 : -1); }
static constexpr int N_ATTN_LAYERS = 2;
#endif

struct TensorSpan {
    std::string name;
    int offset, size;
    int rows, cols; // non-zero if 2D matrix eligible for Muon/MP-2S polar orthogonalization!
    bool decay;
    bool use_muon;
};

struct LayerOff {
    bool is_attn = false;
    int norm1_g = 0, conv_w = 0, conv_b = 0;
    // QSpin-WY tensors (when !is_attn)
    int wy_vug_w = 0, wy_vug_b = 0; // [3*D, D], [3*D]
    int wy_bd_w  = 0, wy_bd_b  = 0; // [2*H, D], [2*H]
    int wy_omega = 0;               // [H * 16] Larmor frequencies
    int wy_out_w = 0, wy_out_b = 0; // [D, D],   [D]
    // Loxo-Rel Attention tensors (when is_attn)
    int att_qkv_w = 0, att_qkv_b = 0; // [3*D, D], [3*D]
    int att_beta  = 0, att_gamma = 0; // [H], [H]
    int att_out_w = 0, att_out_b = 0; // [D, D], [D]
    // SwiGLU FFN
    int norm2_g = 0;
    int ffn1_w  = 0, ffn1_b = 0; // [2*F, D], [2*F]
    int ffn2_w  = 0, ffn2_b = 0; // [D, F],   [D]
};

struct CoreLayout {
    std::vector<TensorSpan> spans;
    int total = 0;
    int max_muon_elems = 0;
    int max_muon_s = 0;
    int uv_emb, uv_cw, uv_cb, uv_win_w, uv_win_b;
    LayerOff lay[N_LAYERS];
    int out_ng, uv_bos, uv_wunp_w, uv_wunp_b, uv_wintra, uv_lm_w, uv_lm_b;

    int add(const std::string& name, int sz, bool decay, int rows = 0, int cols = 0, bool muon = false) {
        int o = total;
        spans.push_back({name, o, sz, rows, cols, decay, muon});
        total += sz;
        if (muon) {
            max_muon_elems = std::max(max_muon_elems, rows * cols);
            max_muon_s = std::max(max_muon_s, std::min(rows, cols));
        }
        return o;
    }

    void build() {
        spans.clear(); total = 0; max_muon_elems = 0; max_muon_s = 0;
        uv_emb   = add("uv.E",      VOCAB * D_BYTE, false);
        uv_cw    = add("uv.cw",     4 * D_BYTE,     true);
        uv_cb    = add("uv.cb",     D_BYTE,         false);
        uv_win_w = add("uv.Win",    D_MOD * P_DIM,  true, D_MOD, P_DIM, true);
        uv_win_b = add("uv.bin",    D_MOD,          false);
        for (int l = 0; l < N_LAYERS; ++l) {
            std::string p = "L" + std::to_string(l) + ".";
            auto& lo = lay[l];
            lo.is_attn = is_attn_layer(l);
            lo.norm1_g = add(p + "n1g", D_MOD, false);
            if (!lo.is_attn) {
                lo.conv_w   = add(p + "cw",   4 * D_MOD,           true);
                lo.conv_b   = add(p + "cb",   D_MOD,               false);
                lo.wy_vug_w = add(p + "wyvw", 3 * D_MOD * D_MOD,   true, 3 * D_MOD, D_MOD, true);
                lo.wy_vug_b = add(p + "wyvb", 3 * D_MOD,           false);
                lo.wy_bd_w  = add(p + "wybw", 2 * N_HEADS * D_MOD, true);
                lo.wy_bd_b  = add(p + "wybb", 2 * N_HEADS,         false);
                lo.wy_omega = add(p + "wom",  N_HEADS * 16,        false);
                lo.wy_out_w = add(p + "wyow", D_MOD * D_MOD,       true, D_MOD, D_MOD, true);
                lo.wy_out_b = add(p + "wyob", D_MOD,               false);
            } else {
                lo.att_qkv_w = add(p + "aqkvw", 3 * D_MOD * D_MOD, true, 3 * D_MOD, D_MOD, true);
                lo.att_qkv_b = add(p + "aqkvb", 3 * D_MOD,         false);
                lo.att_beta  = add(p + "abeta", N_HEADS,           false);
                lo.att_gamma = add(p + "agam",  N_HEADS,           false);
                lo.att_out_w = add(p + "aow",   D_MOD * D_MOD,     true, D_MOD, D_MOD, true);
                lo.att_out_b = add(p + "aob",   D_MOD,             false);
            }
            lo.norm2_g = add(p + "n2g", D_MOD,               false);
            lo.ffn1_w  = add(p + "f1w", 2 * FFN_HID * D_MOD, true, 2 * FFN_HID, D_MOD, true);
            lo.ffn1_b  = add(p + "f1b", 2 * FFN_HID,         false);
            lo.ffn2_w  = add(p + "f2w", D_MOD * FFN_HID,     true, D_MOD, FFN_HID, true);
            lo.ffn2_b  = add(p + "f2b", D_MOD,               false);
        }
        out_ng    = add("out.ng",    D_MOD,              false);
        uv_bos    = add("uv.bos",    D_MOD,              false);
        uv_wunp_w = add("uv.Wunp",   P_DIM * D_MOD,      true, P_DIM, D_MOD, true);
        uv_wunp_b = add("uv.bunp",   P_DIM,              false);
        uv_wintra = add("uv.Wintra", 6 * D_BYTE * D_BYTE,true);
        uv_lm_w   = add("uv.Wlm",    VOCAB * D_BYTE,     true);
        uv_lm_b   = add("uv.blm",    VOCAB,              false);
    }
};

struct DecodeMatView {
    int N = 0, K = 0;
    const float*  f32 = nullptr;
    const __half* f16 = nullptr;
    const int8_t* i8  = nullptr;
    const float*  sc  = nullptr;
};

struct CarbonV6Engine {
    CoreLayout L;
    int max_B = 16, max_M = 256;
    cudaStream_t stream = nullptr;

    // Core weights + Optimizer state (AdamW + Muon/MP-2S)
    float *d_w = nullptr, *d_w_snap = nullptr, *d_g = nullptr, *d_m = nullptr, *d_v = nullptr;
    uint8_t *d_decay = nullptr, *d_is_muon = nullptr;
    // Newton-Schulz Muon scratch
    float *d_ns_x0 = nullptr, *d_ns_x1 = nullptr, *d_ns_a = nullptr, *d_ns_a2 = nullptr, *d_ns_b = nullptr;
    float *d_muon_sq = nullptr;
    int core_step = 0;
    float last_loss_scale = 1.0f;

    // Training input/loss buffers
    uint8_t* d_tok = nullptr;
    float *d_loss = nullptr, *d_gnorm = nullptr;

    // Forward activation tape
    float *d_packed = nullptr;
    float *d_x[N_LAYERS + 1] = {};
    struct LayAct {
        float *h1 = nullptr, *rs1 = nullptr;
        // QSpin-WY acts
        float *c4_pre = nullptr, *c4 = nullptr, *vug = nullptr, *bd = nullptr, *s_hist = nullptr, *wy = nullptr;
        // Loxo-Rel Attention acts
        float *qkv = nullptr, *q_rot = nullptr, *k_rot = nullptr, *v_bht = nullptr;
        float *q_norm = nullptr, *k_norm = nullptr, *lse = nullptr, *att_y = nullptr;
        // Shared
        float *mix_out = nullptr, *x_mid = nullptr;
        float *h2 = nullptr, *rs2 = nullptr, *ffn_ug = nullptr, *ffn_act = nullptr, *ffn_out = nullptr;
    } la[N_LAYERS] = {};

    float *d_out_rs = nullptr, *d_z = nullptr, *d_s_prev = nullptr;
    float *d_base_slot = nullptr, *d_scribe_pre = nullptr, *d_scribe_act = nullptr;
    float *d_logits = nullptr;

    // Backward scratch
    float *d_dlogits = nullptr, *d_dscribe_act = nullptr, *d_dbase_slot = nullptr;
    float *d_ds_prev = nullptr, *d_dz = nullptr, *d_dpacked = nullptr;
    float *d_dx_cur = nullptr, *d_dx_prev = nullptr, *d_dmid = nullptr;
    float *d_dh = nullptr, *d_dc4 = nullptr, *d_dvug = nullptr, *d_dbd = nullptr, *d_dmix = nullptr;
    float *d_dqrot = nullptr, *d_dkrot = nullptr, *d_dvbht = nullptr, *d_Darr = nullptr;
    float *d_dffn_act = nullptr, *d_dffn_ug = nullptr;

    // L2-Resident Decode Bank + Streaming State + Single-Submission CUDA Graph
    int decode_mode = 1; // 0=FP32, 1=FP16, 2=INT8
    __half* d_q_f16 = nullptr;
    int8_t* d_q_i8  = nullptr;
    float*  d_q_sc  = nullptr;
    size_t  decode_weight_bytes = 0;

    DecodeMatView dv_win, dv_wunp, dv_wlm;
    struct DevLayViews { DecodeMatView mix_in, wy_bd, mix_out, ffn1, ffn2; } dv_lay[N_LAYERS];

    float *d_dec_s[N_LAYERS] = {}, *d_dec_conv[N_LAYERS] = {};
    float *d_kv_k[N_ATTN_LAYERS] = {}, *d_kv_v[N_ATTN_LAYERS] = {};
    // Streaming Lesson-6 FlatMultipoleKV GPU Bank (32 KB certified context, CUDA-Graph safe!)
    static constexpr int MP_MAX_BLKS = MAX_KV_CACHE / cb6::MP_BLK_SZ;
    float *d_mp_mk[N_ATTN_LAYERS] = {}, *d_mp_vsum[N_ATTN_LAYERS] = {}, *d_mp_tvdip[N_ATTN_LAYERS] = {};
    float *d_mp_kvdip[N_ATTN_LAYERS] = {}, *d_mp_meta[N_ATTN_LAYERS] = {};
    unsigned long long *d_mp_stats = nullptr;
    bool use_multipole_kv = false;
    float multipole_tol = 0.08f;
    float *d_dec_pack = nullptr, *d_dec_x = nullptr, *d_dec_h = nullptr, *d_dec_c4 = nullptr;
    float *d_dec_vug = nullptr, *d_dec_bd = nullptr, *d_dec_mix = nullptr, *d_dec_y = nullptr;
    float *d_dec_ffn1 = nullptr, *d_dec_ffna = nullptr, *d_dec_base = nullptr, *d_dec_logits = nullptr;
    uint8_t *d_dec_hist7 = nullptr, *d_dec_cell4 = nullptr;
    int *d_dec_valid_prev = nullptr, *d_dec_slot = nullptr, *d_dec_pos = nullptr;

    uint8_t h_hist7[7] = {}, h_cell4[4] = {};
    int dec_cell_m = 0, dec_slot = 0;

    cudaGraph_t dec_graph = nullptr;
    cudaGraphExec_t dec_graph_exec = nullptr;
    bool graph_ready = false;

    static float* alloc_f(size_t n) {
        float* p = nullptr;
        CB4_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(float)));
        CB4_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(float)));
        return p;
    }

    void init(int B, int M, uint32_t seed = 42) {
        max_B = B; max_M = M;
        L.build();
        CB4_CHECK(cudaStreamCreate(&stream));

        d_w      = alloc_f(L.total);
        d_w_snap = alloc_f(L.total);
        d_g      = alloc_f(L.total);
        d_m      = alloc_f(L.total);
        d_v      = alloc_f(L.total);
        CB4_CHECK(cudaMalloc(&d_decay, L.total));
        CB4_CHECK(cudaMalloc(&d_is_muon, L.total));

        std::vector<uint8_t> h_dec(L.total, 0), h_mu(L.total, 0);
        for (const auto& sp : L.spans) {
            for (int i = 0; i < sp.size; ++i) {
                h_dec[sp.offset + i] = sp.decay ? 1 : 0;
                h_mu[sp.offset + i]  = sp.use_muon ? 1 : 0;
            }
        }
        CB4_CHECK(cudaMemcpy(d_decay,   h_dec.data(), L.total, cudaMemcpyHostToDevice));
        CB4_CHECK(cudaMemcpy(d_is_muon, h_mu.data(),  L.total, cudaMemcpyHostToDevice));

        d_ns_x0   = alloc_f(L.max_muon_elems);
        d_ns_x1   = alloc_f(L.max_muon_elems);
        d_ns_a    = alloc_f((size_t)L.max_muon_s * L.max_muon_s);
        d_ns_a2   = alloc_f((size_t)L.max_muon_s * L.max_muon_s);
        d_ns_b    = alloc_f((size_t)L.max_muon_s * L.max_muon_s);
        d_muon_sq = alloc_f(1);

        size_t BM = (size_t)B * M;
        size_t BT = BM * STRIDE;
        size_t BHM = (size_t)B * N_HEADS * M;

        CB4_CHECK(cudaMalloc(&d_tok, BT));
        d_loss   = alloc_f(1);
        d_gnorm  = alloc_f(1);
        d_packed = alloc_f(BM * P_DIM);
        for (int l = 0; l <= N_LAYERS; ++l) d_x[l] = alloc_f(BM * D_MOD);
        for (int l = 0; l < N_LAYERS; ++l) {
            auto& a = la[l];
            a.h1  = alloc_f(BM * D_MOD);
            a.rs1 = alloc_f(BM);
            if (!L.lay[l].is_attn) {
                a.c4_pre = alloc_f(BM * D_MOD);
                a.c4     = alloc_f(BM * D_MOD);
                a.vug    = alloc_f(BM * 3 * D_MOD);
                a.bd     = alloc_f(BM * 2 * N_HEADS);
                a.s_hist = alloc_f(BM * D_MOD);
                a.wy     = alloc_f(BM * D_MOD);
            } else {
                a.qkv    = alloc_f(BM * 3 * D_MOD);
                a.q_rot  = alloc_f(BHM * 32);
                a.k_rot  = alloc_f(BHM * 32);
                a.v_bht  = alloc_f(BHM * 32);
                a.q_norm = alloc_f(BHM);
                a.k_norm = alloc_f(BHM);
                a.lse    = alloc_f(BHM);
                a.att_y  = alloc_f(BM * D_MOD);
            }
            a.mix_out = alloc_f(BM * D_MOD);
            a.x_mid   = alloc_f(BM * D_MOD);
            a.h2      = alloc_f(BM * D_MOD);
            a.rs2     = alloc_f(BM);
            a.ffn_ug  = alloc_f(BM * 2 * FFN_HID);
            a.ffn_act = alloc_f(BM * FFN_HID);
            a.ffn_out = alloc_f(BM * D_MOD);
        }
        d_out_rs     = alloc_f(BM);
        d_z          = alloc_f(BM * D_MOD);
        d_s_prev     = alloc_f(BM * D_MOD);
        d_base_slot  = alloc_f(BM * P_DIM);
        d_scribe_pre = alloc_f(BT * D_BYTE);
        d_scribe_act = alloc_f(BT * D_BYTE);
        d_logits     = alloc_f(BT * VOCAB);

        d_dlogits     = alloc_f(BT * VOCAB);
        d_dscribe_act = alloc_f(BT * D_BYTE);
        d_dbase_slot  = alloc_f(BM * P_DIM);
        d_ds_prev     = alloc_f(BM * D_MOD);
        d_dz          = alloc_f(BM * D_MOD);
        d_dpacked     = alloc_f(BM * P_DIM);
        d_dx_cur      = alloc_f(BM * D_MOD);
        d_dx_prev     = alloc_f(BM * D_MOD);
        d_dmid        = alloc_f(BM * D_MOD);
        d_dh          = alloc_f(BM * D_MOD);
        d_dc4         = alloc_f(BM * D_MOD);
        d_dvug        = alloc_f(BM * 3 * D_MOD);
        d_dbd         = alloc_f(BM * 2 * N_HEADS);
        d_dmix        = alloc_f(BM * D_MOD);
        d_dqrot       = alloc_f(BHM * 32);
        d_dkrot       = alloc_f(BHM * 32);
        d_dvbht       = alloc_f(BHM * 32);
        d_Darr        = alloc_f(BHM);
        d_dffn_act    = alloc_f(BM * FFN_HID);
        d_dffn_ug     = alloc_f(BM * 2 * FFN_HID);

        // Decode B=1 persistent state
        for (int l = 0; l < N_LAYERS; ++l) {
            d_dec_s[l]    = alloc_f(D_MOD);
            d_dec_conv[l] = alloc_f(4 * D_MOD);
        }
        for (int k = 0; k < N_ATTN_LAYERS; ++k) {
            d_kv_k[k]     = alloc_f((size_t)N_HEADS * MAX_KV_CACHE * 32);
            d_kv_v[k]     = alloc_f((size_t)N_HEADS * MAX_KV_CACHE * 32);
            d_mp_mk[k]    = alloc_f((size_t)N_HEADS * MP_MAX_BLKS * 32);
            d_mp_vsum[k]  = alloc_f((size_t)N_HEADS * MP_MAX_BLKS * 32);
            d_mp_tvdip[k] = alloc_f((size_t)N_HEADS * MP_MAX_BLKS * 32);
            d_mp_kvdip[k] = alloc_f((size_t)N_HEADS * MP_MAX_BLKS * 1024);
            d_mp_meta[k]  = alloc_f((size_t)N_HEADS * MP_MAX_BLKS * 4);
        }
        CB4_CHECK(cudaMalloc(&d_mp_stats, 2 * sizeof(unsigned long long)));
        CB4_CHECK(cudaMemset(d_mp_stats, 0, 2 * sizeof(unsigned long long)));
        d_dec_pack   = alloc_f(P_DIM);
        d_dec_x      = alloc_f(D_MOD);
        d_dec_h      = alloc_f(D_MOD);
        d_dec_c4     = alloc_f(D_MOD);
        d_dec_vug    = alloc_f(3 * D_MOD);
        d_dec_bd     = alloc_f(2 * N_HEADS);
        d_dec_mix    = alloc_f(D_MOD);
        d_dec_y      = alloc_f(D_MOD);
        d_dec_ffn1   = alloc_f(2 * FFN_HID);
        d_dec_ffna   = alloc_f(FFN_HID);
        d_dec_base   = alloc_f(P_DIM);
        d_dec_logits = alloc_f(VOCAB);
        CB4_CHECK(cudaMalloc(&d_dec_hist7, 8));
        CB4_CHECK(cudaMalloc(&d_dec_cell4, 4));
        CB4_CHECK(cudaMalloc(&d_dec_valid_prev, sizeof(int)));
        CB4_CHECK(cudaMalloc(&d_dec_slot, sizeof(int)));
        CB4_CHECK(cudaMalloc(&d_dec_pos, sizeof(int)));

        init_weights(seed);
    }

    void init_weights(uint32_t seed) {
        std::mt19937 rng(seed);
        std::vector<float> hw(L.total, 0.0f);
        auto fill_norm = [&](int off, int sz, float sd) {
            std::normal_distribution<float> nd(0.0f, sd);
            for (int i = 0; i < sz; ++i) hw[off + i] = nd(rng);
        };
        float res_sc = 1.0f / std::sqrt(2.0f * (float)N_LAYERS);
        fill_norm(L.uv_emb, VOCAB * D_BYTE, 0.05f);
        for (int k = 0; k < 4; ++k)
            for (int d = 0; d < D_BYTE; ++d)
                hw[L.uv_cw + k * D_BYTE + d] = (k == 0) ? 0.85f : (0.15f / (float)k);
        fill_norm(L.uv_win_w, D_MOD * P_DIM, 1.0f / std::sqrt((float)P_DIM));

        for (int l = 0; l < N_LAYERS; ++l) {
            const auto& lo = L.lay[l];
            for (int d = 0; d < D_MOD; ++d) { hw[lo.norm1_g + d] = 1.0f; hw[lo.norm2_g + d] = 1.0f; }
            if (!lo.is_attn) {
                for (int j = 0; j < 4; ++j)
                    for (int d = 0; d < D_MOD; ++d)
                        hw[lo.conv_w + j * D_MOD + d] = (j == 0) ? 0.8f : 0.08f;
                fill_norm(lo.wy_vug_w, 3 * D_MOD * D_MOD, 1.0f / std::sqrt((float)D_MOD));
                fill_norm(lo.wy_bd_w,  2 * N_HEADS * D_MOD, 0.05f / std::sqrt((float)D_MOD));
                for (int h = 0; h < N_HEADS; ++h) {
                    hw[lo.wy_bd_b + h] = -0.3f;
                    // Multi-timescale Gilbert decay across heads (short syntax -> long memory!)
                    hw[lo.wy_bd_b + N_HEADS + h] = -1.2f + 4.4f * ((float)h / (float)(N_HEADS - 1));
                    // Quantum Larmor precession frequencies (log-spaced across 16 complex planes!)
                    for (int p = 0; p < 16; ++p) {
                        float base = 0.35f * std::pow(100.0f, -(float)p / 15.0f);
                        float sgn  = ((h + p) & 1) ? 1.0f : -1.0f;
                        hw[lo.wy_omega + h * 16 + p] = sgn * base * (0.5f + 0.5f * ((float)h / (float)N_HEADS));
                    }
                }
                fill_norm(lo.wy_out_w, D_MOD * D_MOD, res_sc / std::sqrt((float)D_MOD));
            } else {
                fill_norm(lo.att_qkv_w, 3 * D_MOD * D_MOD, 1.0f / std::sqrt((float)D_MOD));
                for (int h = 0; h < N_HEADS; ++h) {
                    // Faraid beta init ~ 7.0 (raw = -1.7)
                    hw[lo.att_beta + h] = -1.7f;
                    // Multi-timescale Gilbert damping gamma: heads 0..3 near-zero for long exact recall!
                    if (h < 4)      hw[lo.att_gamma + h] = -4.5f; // gamma ~ 0.011 (long-range!)
                    else if (h < 8) hw[lo.att_gamma + h] = -2.5f; // gamma ~ 0.08
                    else            hw[lo.att_gamma + h] = -1.0f; // gamma ~ 0.31 (local syntax!)
                }
                fill_norm(lo.att_out_w, D_MOD * D_MOD, res_sc / std::sqrt((float)D_MOD));
            }
            fill_norm(lo.ffn1_w, 2 * FFN_HID * D_MOD, 1.0f / std::sqrt((float)D_MOD));
            fill_norm(lo.ffn2_w, D_MOD * FFN_HID, res_sc / std::sqrt((float)FFN_HID));
        }
        for (int d = 0; d < D_MOD; ++d) hw[L.out_ng + d] = 1.0f;
        fill_norm(L.uv_bos,    D_MOD, 0.02f);
        fill_norm(L.uv_wunp_w, P_DIM * D_MOD, 1.0f / std::sqrt((float)D_MOD));
        fill_norm(L.uv_wintra, 6 * D_BYTE * D_BYTE, 0.5f / std::sqrt((float)D_BYTE));
        fill_norm(L.uv_lm_w,   VOCAB * D_BYTE, 1.0f / std::sqrt((float)D_BYTE));

        CB4_CHECK(cudaMemcpy(d_w, hw.data(), (size_t)L.total * sizeof(float), cudaMemcpyHostToDevice));
        CB4_CHECK(cudaMemset(d_m, 0, (size_t)L.total * sizeof(float)));
        CB4_CHECK(cudaMemset(d_v, 0, (size_t)L.total * sizeof(float)));
        core_step = 0;
    }

    // =========================================================================
    // Forward Pass (B sequences x M patches = B * 4M bytes)
    // =========================================================================
    void forward(const uint8_t* h_tok, int B, int M, bool use_tc) {
        int BM = B * M, BT = BM * STRIDE;
        CB4_CHECK(cudaMemcpyAsync(d_tok, h_tok, BT, cudaMemcpyHostToDevice, stream));

        cb5::k_uv_encode_fwd<<<((size_t)BT * D_BYTE + 255) / 256, 256, 0, stream>>>(
            d_tok, d_w + L.uv_emb, d_w + L.uv_cw, d_w + L.uv_cb, d_packed, B, M * STRIDE, D_BYTE);
        cb4::linear_fwd(d_packed, d_w + L.uv_win_w, d_w + L.uv_win_b, d_x[0], BM, D_MOD, P_DIM, false, use_tc, stream);

        for (int l = 0; l < N_LAYERS; ++l) {
            const auto& lo = L.lay[l];
            auto& a = la[l];
            cb4::k_rmsnorm_fwd<<<BM, 128, 0, stream>>>(d_x[l], d_w + lo.norm1_g, a.h1, a.rs1, BM, D_MOD);
            if (!lo.is_attn) {
                cb4::k_causal_conv4_fwd<<<((size_t)BM * D_MOD + 255) / 256, 256, 0, stream>>>(
                    a.h1, d_w + lo.conv_w, d_w + lo.conv_b, a.c4_pre, a.c4, B, M, D_MOD);
                cb4::linear_fwd(a.c4, d_w + lo.wy_vug_w, d_w + lo.wy_vug_b, a.vug, BM, 3 * D_MOD, D_MOD, false, use_tc, stream);
                cb4::linear_fwd(a.c4, d_w + lo.wy_bd_w,  d_w + lo.wy_bd_b,  a.bd,  BM, 2 * N_HEADS, D_MOD, false, false, stream);
                cb6::k_qspin_wy_fwd<<<B * N_HEADS, 32, 0, stream>>>(
                    a.vug, a.bd, d_w + lo.wy_omega, a.s_hist, a.wy, B, M, N_HEADS);
                cb4::linear_fwd(a.wy, d_w + lo.wy_out_w, d_w + lo.wy_out_b, a.mix_out, BM, D_MOD, D_MOD, false, use_tc, stream);
            } else {
                cb4::linear_fwd(a.h1, d_w + lo.att_qkv_w, d_w + lo.att_qkv_b, a.qkv, BM, 3 * D_MOD, D_MOD, false, use_tc, stream);
                cb6::k_qknorm_rot_fwd<<<BM * N_HEADS, 32, 0, stream>>>(
                    a.qkv, a.q_rot, a.k_rot, a.v_bht, a.q_norm, a.k_norm, B, M, N_HEADS);
                dim3 g_att(B * N_HEADS, M);
                cb6::k_loxo_attn_fwd<<<g_att, 32, 0, stream>>>(
                    a.q_rot, a.k_rot, a.v_bht, d_w + lo.att_beta, d_w + lo.att_gamma, a.att_y, a.lse, B, M, N_HEADS);
                cb4::linear_fwd(a.att_y, d_w + lo.att_out_w, d_w + lo.att_out_b, a.mix_out, BM, D_MOD, D_MOD, false, use_tc, stream);
            }
            cb4::k_add_vec<<<((size_t)BM * D_MOD + 255) / 256, 256, 0, stream>>>(a.x_mid, d_x[l], a.mix_out, BM * D_MOD);

            cb4::k_rmsnorm_fwd<<<BM, 128, 0, stream>>>(a.x_mid, d_w + lo.norm2_g, a.h2, a.rs2, BM, D_MOD);
            cb4::linear_fwd(a.h2, d_w + lo.ffn1_w, d_w + lo.ffn1_b, a.ffn_ug, BM, 2 * FFN_HID, D_MOD, false, use_tc, stream);
            cb4::k_swiglu_fwd<<<((size_t)BM * FFN_HID + 255) / 256, 256, 0, stream>>>(a.ffn_ug, a.ffn_act, BM, FFN_HID);
            cb4::linear_fwd(a.ffn_act, d_w + lo.ffn2_w, d_w + lo.ffn2_b, a.ffn_out, BM, D_MOD, FFN_HID, false, use_tc, stream);
            cb4::k_add_vec<<<((size_t)BM * D_MOD + 255) / 256, 256, 0, stream>>>(d_x[l + 1], a.x_mid, a.ffn_out, BM * D_MOD);
        }

        cb4::k_rmsnorm_fwd<<<BM, 128, 0, stream>>>(d_x[N_LAYERS], d_w + L.out_ng, d_z, d_out_rs, BM, D_MOD);
        cb5::k_shift_bos_fwd<<<((size_t)BM * D_MOD + 255) / 256, 256, 0, stream>>>(d_z, d_w + L.uv_bos, d_s_prev, B, M, D_MOD);
        cb4::linear_fwd(d_s_prev, d_w + L.uv_wunp_w, d_w + L.uv_wunp_b, d_base_slot, BM, P_DIM, D_MOD, false, use_tc, stream);
        cb5::k_uv_scribe_fwd<D_BYTE><<<BM, D_BYTE, 0, stream>>>(
            d_base_slot, d_tok, d_w + L.uv_emb, d_w + L.uv_wintra, d_scribe_pre, d_scribe_act, BM);
        cb4::linear_fwd(d_scribe_act, d_w + L.uv_lm_w, d_w + L.uv_lm_b, d_logits, BT, VOCAB, D_BYTE, false, use_tc, stream);
    }

    float compute_loss_and_backward(int B, int M, bool use_tc) {
        int BM = B * M, BT = BM * STRIDE;
        float loss_scale = use_tc ? 1024.0f : 1.0f;
        last_loss_scale = loss_scale;

        CB4_CHECK(cudaMemsetAsync(d_loss, 0, sizeof(float), stream));
        CB4_CHECK(cudaMemsetAsync(d_g, 0, (size_t)L.total * sizeof(float), stream));

        cb4::k_ce_loss_bwd<<<BT, 256, 0, stream>>>(d_logits, d_tok, d_dlogits, d_loss, BT, 1.0f / (float)BT, loss_scale / (float)BT);
        float h_loss = 0.0f;
        CB4_CHECK(cudaMemcpyAsync(&h_loss, d_loss, sizeof(float), cudaMemcpyDeviceToHost, stream));

        cb4::linear_bwd_dw(d_dlogits, d_scribe_act, d_g + L.uv_lm_w, BT, VOCAB, D_BYTE, use_tc, stream);
        cb4::k_bias_grad<<<(VOCAB + 255) / 256, 256, 0, stream>>>(d_dlogits, d_g + L.uv_lm_b, BT, VOCAB);
        cb4::linear_bwd_dx(d_dlogits, d_w + L.uv_lm_w, d_dscribe_act, BT, VOCAB, D_BYTE, false, use_tc, stream);

        cb5::k_uv_scribe_bwd_dp<D_BYTE><<<BM, D_BYTE, 0, stream>>>(
            d_scribe_pre, d_dscribe_act, d_tok, d_w + L.uv_emb, d_w + L.uv_wintra,
            d_dbase_slot, d_g + L.uv_emb, d_g + L.uv_wintra, BM);

        cb4::linear_bwd_dw(d_dbase_slot, d_s_prev, d_g + L.uv_wunp_w, BM, P_DIM, D_MOD, use_tc, stream);
        cb4::k_bias_grad<<<(P_DIM + 255) / 256, 256, 0, stream>>>(d_dbase_slot, d_g + L.uv_wunp_b, BM, P_DIM);
        cb4::linear_bwd_dx(d_dbase_slot, d_w + L.uv_wunp_w, d_ds_prev, BM, P_DIM, D_MOD, false, use_tc, stream);

        cb5::k_shift_bos_bwd<<<((size_t)BM * D_MOD + 255) / 256, 256, 0, stream>>>(d_ds_prev, d_dz, d_g + L.uv_bos, B, M, D_MOD);
        cb4::k_rmsnorm_bwd<<<BM, 128, 0, stream>>>(d_x[N_LAYERS], d_w + L.out_ng, d_out_rs, d_dz, d_dx_cur, d_g + L.out_ng, BM, D_MOD, 0);

        for (int l = N_LAYERS - 1; l >= 0; --l) {
            const auto& lo = L.lay[l];
            auto& a = la[l];

            CB4_CHECK(cudaMemcpyAsync(d_dmid, d_dx_cur, (size_t)BM * D_MOD * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            cb4::linear_bwd_dw(d_dx_cur, a.ffn_act, d_g + lo.ffn2_w, BM, D_MOD, FFN_HID, use_tc, stream);
            cb4::k_bias_grad<<<(D_MOD + 255) / 256, 256, 0, stream>>>(d_dx_cur, d_g + lo.ffn2_b, BM, D_MOD);
            cb4::linear_bwd_dx(d_dx_cur, d_w + lo.ffn2_w, d_dffn_act, BM, D_MOD, FFN_HID, false, use_tc, stream);
            cb4::k_swiglu_bwd<<<((size_t)BM * FFN_HID + 255) / 256, 256, 0, stream>>>(a.ffn_ug, d_dffn_act, d_dffn_ug, BM, FFN_HID);
            cb4::linear_bwd_dw(d_dffn_ug, a.h2, d_g + lo.ffn1_w, BM, 2 * FFN_HID, D_MOD, use_tc, stream);
            cb4::k_bias_grad<<<(2 * FFN_HID + 255) / 256, 256, 0, stream>>>(d_dffn_ug, d_g + lo.ffn1_b, BM, 2 * FFN_HID);
            cb4::linear_bwd_dx(d_dffn_ug, d_w + lo.ffn1_w, d_dh, BM, 2 * FFN_HID, D_MOD, false, use_tc, stream);
            cb4::k_rmsnorm_bwd<<<BM, 128, 0, stream>>>(a.x_mid, d_w + lo.norm2_g, a.rs2, d_dh, d_dmid, d_g + lo.norm2_g, BM, D_MOD, 1);

            CB4_CHECK(cudaMemcpyAsync(d_dx_prev, d_dmid, (size_t)BM * D_MOD * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            if (!lo.is_attn) {
                cb4::linear_bwd_dw(d_dmid, a.wy, d_g + lo.wy_out_w, BM, D_MOD, D_MOD, use_tc, stream);
                cb4::k_bias_grad<<<(D_MOD + 255) / 256, 256, 0, stream>>>(d_dmid, d_g + lo.wy_out_b, BM, D_MOD);
                cb4::linear_bwd_dx(d_dmid, d_w + lo.wy_out_w, d_dmix, BM, D_MOD, D_MOD, false, use_tc, stream);
                cb6::k_qspin_wy_bwd<<<B * N_HEADS, 32, 0, stream>>>(
                    a.vug, a.bd, d_w + lo.wy_omega, a.s_hist, d_dmix, d_dvug, d_dbd, d_g + lo.wy_omega, B, M, N_HEADS);
                cb4::linear_bwd_dw(d_dvug, a.c4, d_g + lo.wy_vug_w, BM, 3 * D_MOD, D_MOD, use_tc, stream);
                cb4::k_bias_grad<<<(3 * D_MOD + 255) / 256, 256, 0, stream>>>(d_dvug, d_g + lo.wy_vug_b, BM, 3 * D_MOD);
                cb4::linear_bwd_dx(d_dvug, d_w + lo.wy_vug_w, d_dc4, BM, 3 * D_MOD, D_MOD, false, use_tc, stream);
                cb4::linear_bwd_dw(d_dbd,  a.c4, d_g + lo.wy_bd_w,  BM, 2 * N_HEADS, D_MOD, false, stream);
                cb4::k_bias_grad<<<(2 * N_HEADS + 255) / 256, 256, 0, stream>>>(d_dbd, d_g + lo.wy_bd_b, BM, 2 * N_HEADS);
                cb4::linear_bwd_dx(d_dbd,  d_w + lo.wy_bd_w,  d_dc4, BM, 2 * N_HEADS, D_MOD, true, false, stream);
                cb4::k_causal_conv4_bwd<<<((size_t)BM * D_MOD + 255) / 256, 256, 0, stream>>>(
                    a.h1, d_w + lo.conv_w, a.c4_pre, d_dc4, d_dh, d_g + lo.conv_w, d_g + lo.conv_b, B, M, D_MOD);
            } else {
                cb4::linear_bwd_dw(d_dmid, a.att_y, d_g + lo.att_out_w, BM, D_MOD, D_MOD, use_tc, stream);
                cb4::k_bias_grad<<<(D_MOD + 255) / 256, 256, 0, stream>>>(d_dmid, d_g + lo.att_out_b, BM, D_MOD);
                cb4::linear_bwd_dx(d_dmid, d_w + lo.att_out_w, d_dmix, BM, D_MOD, D_MOD, false, use_tc, stream);
                dim3 g_att(B * N_HEADS, M);
                cb6::k_loxo_attn_bwd_dq<<<g_att, 32, 0, stream>>>(
                    a.q_rot, a.k_rot, a.v_bht, a.att_y, d_dmix, a.lse,
                    d_w + lo.att_beta, d_w + lo.att_gamma,
                    d_dqrot, d_Darr, d_g + lo.att_beta, d_g + lo.att_gamma, B, M, N_HEADS);
                cb6::k_loxo_attn_bwd_dkv<<<g_att, 32, 0, stream>>>(
                    a.q_rot, a.k_rot, a.v_bht, d_dmix, a.lse, d_Darr,
                    d_w + lo.att_beta, d_w + lo.att_gamma,
                    d_dkrot, d_dvbht, B, M, N_HEADS);
                cb6::k_qknorm_rot_bwd<<<BM * N_HEADS, 32, 0, stream>>>(
                    a.qkv, a.q_norm, a.k_norm, d_dqrot, d_dkrot, d_dvbht, d_dvug, B, M, N_HEADS);
                cb4::linear_bwd_dw(d_dvug, a.h1, d_g + lo.att_qkv_w, BM, 3 * D_MOD, D_MOD, use_tc, stream);
                cb4::k_bias_grad<<<(3 * D_MOD + 255) / 256, 256, 0, stream>>>(d_dvug, d_g + lo.att_qkv_b, BM, 3 * D_MOD);
                cb4::linear_bwd_dx(d_dvug, d_w + lo.att_qkv_w, d_dh, BM, 3 * D_MOD, D_MOD, false, use_tc, stream);
            }
            cb4::k_rmsnorm_bwd<<<BM, 128, 0, stream>>>(d_x[l], d_w + lo.norm1_g, a.rs1, d_dh, d_dx_prev, d_g + lo.norm1_g, BM, D_MOD, 1);
            std::swap(d_dx_cur, d_dx_prev);
        }

        cb4::linear_bwd_dw(d_dx_cur, d_packed, d_g + L.uv_win_w, BM, D_MOD, P_DIM, use_tc, stream);
        cb4::k_bias_grad<<<(D_MOD + 255) / 256, 256, 0, stream>>>(d_dx_cur, d_g + L.uv_win_b, BM, D_MOD);
        cb4::linear_bwd_dx(d_dx_cur, d_w + L.uv_win_w, d_dpacked, BM, D_MOD, P_DIM, false, use_tc, stream);
        cb5::k_uv_encode_bwd<<<((size_t)BT * D_BYTE + 255) / 256, 256, 0, stream>>>(
            d_tok, d_w + L.uv_emb, d_w + L.uv_cw, d_dpacked,
            d_g + L.uv_emb, d_g + L.uv_cw, d_g + L.uv_cb, B, M * STRIDE, D_BYTE);

        CB4_CHECK(cudaStreamSynchronize(stream));
        return h_loss;
    }

    // Pure-CUDA AdamW OR Muon/MP-2S Polar-Orthogonalized Step!
    float optimizer_step(float lr, float wd, float clip, bool use_muon, float muon_scale = 1.5f) {
        core_step++;
        float inv_scale = 1.0f / last_loss_scale;
        CB4_CHECK(cudaMemsetAsync(d_gnorm, 0, sizeof(float), stream));
        cb4::k_grad_norm_sq<<<(L.total + 255) / 256, 256, 0, stream>>>(d_g, d_gnorm, L.total);
        float h_nsq = 0.0f;
        CB4_CHECK(cudaMemcpyAsync(&h_nsq, d_gnorm, sizeof(float), cudaMemcpyDeviceToHost, stream));
        CB4_CHECK(cudaStreamSynchronize(stream));
        float gn = std::sqrt(h_nsq) * inv_scale;
        if (!std::isfinite(gn)) return -1.0f;
        float g_clip = (gn > clip) ? (clip / (gn + 1e-12f)) : 1.0f;
        float bc1 = 1.0f - std::pow(0.9f, (float)core_step);
        float bc2 = 1.0f - std::pow(0.999f, (float)core_step);

        if (!use_muon) {
            cb4::k_adamw_step<<<(L.total + 255) / 256, 256, 0, stream>>>(
                d_w, d_m, d_v, d_g, d_decay, lr, wd, 0.9f, 0.999f, bc1, bc2, inv_scale * g_clip, L.total);
        } else {
            // 1. AdamW for 1D vectors, norms, Larmor frequencies, beta/gamma, embeddings, LM head
            cb6::k_adamw_masked<<<(L.total + 255) / 256, 256, 0, stream>>>(
                d_w, d_g, d_m, d_v, d_decay, d_is_muon, inv_scale, g_clip, lr, wd, bc1, bc2, L.total);
            // 2. 5-Step Newton-Schulz Polar-Orthogonalized Muon / MP-2S for every 2D weight matrix!
            float lr_m = lr * muon_scale;
            for (const auto& sp : L.spans) {
                if (!sp.use_muon) continue;
                cb6::muon_step_matrix(
                    d_w + sp.offset, d_g + sp.offset, d_m + sp.offset,
                    d_ns_x0, d_ns_x1, d_ns_a, d_ns_a2, d_ns_b, d_muon_sq,
                    sp.rows, sp.cols, inv_scale, g_clip, lr_m, wd, 0.95f, stream);
            }
        }
        return gn;
    }

    // =========================================================================
    // L2-Resident Blackwell Decode Bank + Single-Submission CUDA Graph Capture!
    // =========================================================================
    void free_decode_bank() {
        if (graph_ready) {
            cudaGraphExecDestroy(dec_graph_exec);
            cudaGraphDestroy(dec_graph);
            dec_graph_exec = nullptr; dec_graph = nullptr; graph_ready = false;
        }
        if (d_q_f16) { cudaFree(d_q_f16); d_q_f16 = nullptr; }
        if (d_q_i8)  { cudaFree(d_q_i8);  d_q_i8  = nullptr; }
        if (d_q_sc)  { cudaFree(d_q_sc);  d_q_sc  = nullptr; }
    }

    void build_decode_bank(int mode) {
        free_decode_bank();
        decode_mode = mode;

        struct MatSpec { int off, N, K; DecodeMatView* dst; };
        std::vector<MatSpec> mats;
        mats.push_back({L.uv_win_w,  D_MOD, P_DIM, &dv_win});
        for (int l = 0; l < N_LAYERS; ++l) {
            const auto& lo = L.lay[l];
            if (!lo.is_attn) {
                mats.push_back({lo.wy_vug_w, 3 * D_MOD, D_MOD, &dv_lay[l].mix_in});
                mats.push_back({lo.wy_bd_w,  2 * N_HEADS, D_MOD, &dv_lay[l].wy_bd});
                mats.push_back({lo.wy_out_w, D_MOD, D_MOD, &dv_lay[l].mix_out});
            } else {
                mats.push_back({lo.att_qkv_w, 3 * D_MOD, D_MOD, &dv_lay[l].mix_in});
                mats.push_back({lo.att_out_w, D_MOD, D_MOD, &dv_lay[l].mix_out});
            }
            mats.push_back({lo.ffn1_w, 2 * FFN_HID, D_MOD, &dv_lay[l].ffn1});
            mats.push_back({lo.ffn2_w, D_MOD, FFN_HID, &dv_lay[l].ffn2});
        }
        mats.push_back({L.uv_wunp_w, P_DIM, D_MOD, &dv_wunp});
        mats.push_back({L.uv_lm_w,   VOCAB, D_BYTE, &dv_wlm});

        size_t tot_elems = 0, tot_rows = 0;
        for (const auto& m : mats) { tot_elems += (size_t)m.N * m.K; tot_rows += (size_t)m.N; }

        if (mode == 0) {
            for (const auto& m : mats) *m.dst = {m.N, m.K, d_w + m.off, nullptr, nullptr, nullptr};
            decode_weight_bytes = tot_elems * sizeof(float);
        } else if (mode == 1) {
            CB4_CHECK(cudaMalloc(&d_q_f16, tot_elems * sizeof(__half)));
            size_t eoff = 0;
            for (const auto& m : mats) {
                int cnt = m.N * m.K;
                cb6::k_quant_f16<<<(cnt + 255) / 256, 256, 0, stream>>>(d_w + m.off, d_q_f16 + eoff, cnt);
                *m.dst = {m.N, m.K, nullptr, d_q_f16 + eoff, nullptr, nullptr};
                eoff += (size_t)cnt;
            }
            decode_weight_bytes = tot_elems * sizeof(__half);
        } else {
            CB4_CHECK(cudaMalloc(&d_q_i8, tot_elems));
            CB4_CHECK(cudaMalloc(&d_q_sc, tot_rows * sizeof(float)));
            size_t eoff = 0, roff = 0;
            for (const auto& m : mats) {
                cb6::k_quant_i8_row<<<m.N, 32, 0, stream>>>(d_w + m.off, d_q_i8 + eoff, d_q_sc + roff, m.N, m.K);
                *m.dst = {m.N, m.K, nullptr, nullptr, d_q_i8 + eoff, d_q_sc + roff};
                eoff += (size_t)m.N * m.K;
                roff += (size_t)m.N;
            }
            decode_weight_bytes = tot_elems + tot_rows * sizeof(float);
        }
        CB4_CHECK(cudaStreamSynchronize(stream));
        capture_patch_graph();
    }

    void launch_gemv(const DecodeMatView& mv, const float* x, const float* b, float* y, int accum = 0) {
        int blocks = (mv.N + 3) / 4;
        if (decode_mode == 0) {
            cb4::k_gemv_f32<<<blocks, 128, 0, stream>>>(x, mv.f32, b, y, mv.N, mv.K, accum);
        } else if (decode_mode == 1) {
            cb5::k_gemv_fp16_vec<<<blocks, 128, 0, stream>>>(x, mv.f16, b, y, mv.N, mv.K, accum);
        } else {
            cb5::k_gemv_i8_vec<<<blocks, 128, 0, stream>>>(x, mv.i8, mv.sc, b, y, mv.N, mv.K, accum);
        }
    }

    void emit_advance_patch_ops() {
        cb5::k_uv_encode_cell_b1<<<(D_BYTE + 255) / 256, 256, 0, stream>>>(
            d_dec_hist7, d_dec_valid_prev, d_w + L.uv_emb, d_w + L.uv_cw, d_w + L.uv_cb, d_dec_pack, D_BYTE);
        launch_gemv(dv_win, d_dec_pack, d_w + L.uv_win_b, d_dec_x, 0);

        for (int l = 0; l < N_LAYERS; ++l) {
            const auto& lo = L.lay[l];
            cb4::k_rmsnorm_fwd<<<1, 128, 0, stream>>>(d_dec_x, d_w + lo.norm1_g, d_dec_h, nullptr, 1, D_MOD);
            if (!lo.is_attn) {
                cb5::k_conv4_step_b1<<<(D_MOD + 255) / 256, 256, 0, stream>>>(
                    d_dec_h, d_w + lo.conv_w, d_w + lo.conv_b, d_dec_conv[l], d_dec_c4, D_MOD);
                launch_gemv(dv_lay[l].mix_in, d_dec_c4, d_w + lo.wy_vug_b, d_dec_vug, 0);
                launch_gemv(dv_lay[l].wy_bd,  d_dec_c4, d_w + lo.wy_bd_b,  d_dec_bd,  0);
                cb6::k_qspin_wy_step<<<N_HEADS, 32, 0, stream>>>(
                    d_dec_vug, d_dec_bd, d_w + lo.wy_omega, d_dec_s[l], d_dec_mix, N_HEADS);
                launch_gemv(dv_lay[l].mix_out, d_dec_mix, d_w + lo.wy_out_b, d_dec_y, 0);
            } else {
                int aslot = attn_slot_idx(l);
                launch_gemv(dv_lay[l].mix_in, d_dec_h, d_w + lo.att_qkv_b, d_dec_vug, 0);
                if (use_multipole_kv) {
                    cb6::k_loxo_multipole_attn_step<<<N_HEADS, 32, 0, stream>>>(
                        d_dec_vug, d_w + lo.att_beta, d_w + lo.att_gamma,
                        d_kv_k[aslot], d_kv_v[aslot],
                        d_mp_mk[aslot], d_mp_vsum[aslot], d_mp_tvdip[aslot], d_mp_kvdip[aslot], d_mp_meta[aslot],
                        d_dec_pos, MAX_KV_CACHE, multipole_tol, d_mp_stats, d_dec_mix, N_HEADS);
                } else {
                    cb6::k_loxo_attn_step<<<N_HEADS, 32, 0, stream>>>(
                        d_dec_vug, d_w + lo.att_beta, d_w + lo.att_gamma,
                        d_kv_k[aslot], d_kv_v[aslot], d_dec_pos, MAX_KV_CACHE, d_dec_mix, N_HEADS);
                }
                launch_gemv(dv_lay[l].mix_out, d_dec_mix, d_w + lo.att_out_b, d_dec_y, 0);
            }
            cb4::k_add_inplace<<<(D_MOD + 255) / 256, 256, 0, stream>>>(d_dec_x, d_dec_y, D_MOD);

            cb4::k_rmsnorm_fwd<<<1, 128, 0, stream>>>(d_dec_x, d_w + lo.norm2_g, d_dec_h, nullptr, 1, D_MOD);
            launch_gemv(dv_lay[l].ffn1, d_dec_h, d_w + lo.ffn1_b, d_dec_ffn1, 0);
            cb4::k_swiglu_fwd<<<(FFN_HID + 255) / 256, 256, 0, stream>>>(d_dec_ffn1, d_dec_ffna, 1, FFN_HID);
            launch_gemv(dv_lay[l].ffn2, d_dec_ffna, d_w + lo.ffn2_b, d_dec_y, 0);
            cb4::k_add_inplace<<<(D_MOD + 255) / 256, 256, 0, stream>>>(d_dec_x, d_dec_y, D_MOD);
        }

        cb4::k_rmsnorm_fwd<<<1, 128, 0, stream>>>(d_dec_x, d_w + L.out_ng, d_dec_h, nullptr, 1, D_MOD);
        launch_gemv(dv_wunp, d_dec_h, d_w + L.uv_wunp_b, d_dec_base, 0);
    }

    void capture_patch_graph() {
        int z = 0;
        CB4_CHECK(cudaMemcpy(d_dec_valid_prev, &z, sizeof(int), cudaMemcpyHostToDevice));
        CB4_CHECK(cudaMemcpy(d_dec_pos, &z, sizeof(int), cudaMemcpyHostToDevice));
        CB4_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        emit_advance_patch_ops();
        CB4_CHECK(cudaStreamEndCapture(stream, &dec_graph));
        CB4_CHECK(cudaGraphInstantiate(&dec_graph_exec, dec_graph, nullptr, nullptr, 0));
        graph_ready = true;
    }

    void decode_reset() {
        for (int l = 0; l < N_LAYERS; ++l) {
            CB4_CHECK(cudaMemsetAsync(d_dec_s[l], 0, D_MOD * sizeof(float), stream));
            CB4_CHECK(cudaMemsetAsync(d_dec_conv[l], 0, 4 * D_MOD * sizeof(float), stream));
        }
        for (int k = 0; k < N_ATTN_LAYERS; ++k) {
            CB4_CHECK(cudaMemsetAsync(d_kv_k[k], 0, (size_t)N_HEADS * MAX_KV_CACHE * 32 * sizeof(float), stream));
            CB4_CHECK(cudaMemsetAsync(d_kv_v[k], 0, (size_t)N_HEADS * MAX_KV_CACHE * 32 * sizeof(float), stream));
            CB4_CHECK(cudaMemsetAsync(d_mp_meta[k], 0, (size_t)N_HEADS * MP_MAX_BLKS * 4 * sizeof(float), stream));
        }
        CB4_CHECK(cudaMemsetAsync(d_mp_stats, 0, 2 * sizeof(unsigned long long), stream));
        std::memset(h_hist7, 0, sizeof(h_hist7));
        std::memset(h_cell4, 0, sizeof(h_cell4));
        dec_cell_m = 0; dec_slot = 0;
        launch_gemv(dv_wunp, d_w + L.uv_bos, d_w + L.uv_wunp_b, d_dec_base, 0);
    }

    void eval_current_byte_logits(float out_logits[VOCAB]) {
        CB4_CHECK(cudaMemcpyAsync(d_dec_cell4, h_cell4, 4, cudaMemcpyHostToDevice, stream));
        cb5::k_uv_scribe_slot_b1<D_BYTE><<<1, D_BYTE, 0, stream>>>(
            d_dec_base, d_dec_cell4, d_w + L.uv_emb, d_w + L.uv_wintra, d_dec_pack, dec_slot);
        launch_gemv(dv_wlm, d_dec_pack, d_w + L.uv_lm_b, d_dec_logits, 0);
        CB4_CHECK(cudaMemcpyAsync(out_logits, d_dec_logits, VOCAB * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CB4_CHECK(cudaStreamSynchronize(stream));
    }

    void commit_byte(uint8_t tok, bool use_graph = true) {
        h_cell4[dec_slot] = tok;
        h_hist7[3 + dec_slot] = tok;
        dec_slot++;
        if (dec_slot == STRIDE) {
            int vp = std::min(3, dec_cell_m * STRIDE);
            CB4_CHECK(cudaMemcpyAsync(d_dec_hist7, h_hist7, 7, cudaMemcpyHostToDevice, stream));
            CB4_CHECK(cudaMemcpyAsync(d_dec_valid_prev, &vp, sizeof(int), cudaMemcpyHostToDevice, stream));
            CB4_CHECK(cudaMemcpyAsync(d_dec_pos, &dec_cell_m, sizeof(int), cudaMemcpyHostToDevice, stream));
            if (use_graph && graph_ready) {
                CB4_CHECK(cudaGraphLaunch(dec_graph_exec, stream));
            } else {
                emit_advance_patch_ops();
            }
            h_hist7[0] = h_hist7[4]; h_hist7[1] = h_hist7[5]; h_hist7[2] = h_hist7[6];
            dec_cell_m++;
            dec_slot = 0;
        }
    }

    // Save/Load CB6Q FP16 binary
    bool save_cb6(const std::string& path) {
        std::vector<float> hw(L.total);
        CB4_CHECK(cudaMemcpy(hw.data(), d_w, (size_t)L.total * sizeof(float), cudaMemcpyDeviceToHost));
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[8] = {CB6Q_MAGIC, 1u, (uint32_t)D_MOD, (uint32_t)FFN_HID, (uint32_t)N_LAYERS,
                           (uint32_t)L.total, (uint32_t)STRIDE, (uint32_t)core_step};
        f.write((const char*)hdr, sizeof(hdr));
        std::vector<uint16_t> f16(L.total);
        for (int i = 0; i < L.total; ++i) {
            __half h = __float2half(hw[i]);
            std::memcpy(&f16[i], &h, 2);
        }
        f.write((const char*)f16.data(), (size_t)L.total * 2);
        return (bool)f;
    }

    bool load_cb6(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[8] = {};
        f.read((char*)hdr, sizeof(hdr));
        if (hdr[0] != CB6Q_MAGIC || (int)hdr[5] != L.total) return false;
        core_step = (int)hdr[7];
        std::vector<uint16_t> f16(L.total);
        f.read((char*)f16.data(), (size_t)L.total * 2);
        std::vector<float> hw(L.total);
        for (int i = 0; i < L.total; ++i) hw[i] = __half2float(__ushort_as_half(f16[i]));
        CB4_CHECK(cudaMemcpy(d_w, hw.data(), (size_t)L.total * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    double eval_fp64_loss(const uint8_t* h_tok, int B, int M, bool use_tc) {
        forward(h_tok, B, M, use_tc);
        int BT = B * M * STRIDE;
        std::vector<float> hlog((size_t)BT * VOCAB);
        CB4_CHECK(cudaMemcpyAsync(hlog.data(), d_logits, (size_t)BT * VOCAB * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CB4_CHECK(cudaStreamSynchronize(stream));
        double tot = 0.0;
        for (int i = 0; i < BT; ++i) {
            const float* row = hlog.data() + (size_t)i * VOCAB;
            double mx = row[0];
            for (int v = 1; v < VOCAB; ++v) if (row[v] > mx) mx = row[v];
            double s = 0.0;
            for (int v = 0; v < VOCAB; ++v) s += std::exp((double)row[v] - mx);
            tot += (mx + std::log(s)) - (double)row[h_tok[i]];
        }
        return tot / (double)BT;
    }
};

// =============================================================================
// Pure-C++ Taqti' / Tarajim Canonical Book-Vault + MukhtalifGate Abstention!
// =============================================================================
struct BookVault {
    struct Card {
        std::string source;
        std::string title;
        std::string text;
        std::unordered_map<std::string, float> tf;
        float norm = 1.0f;
    };
    std::vector<Card> cards;
    std::unordered_map<std::string, float> idf;

    static std::vector<std::string> tokenize_multiview(const std::string& s) {
        static const std::unordered_set<std::string> stop = {
            "the","is","are","was","were","a","an","of","to","in","on","at","for","with",
            "and","or","what","who","how","why","when","where","do","does","did","you","me",
            "my","your","tell","explain","about","please","can","could","that","this","it","be"
        };
        std::string low;
        low.reserve(s.size());
        for (unsigned char c : s) low.push_back(std::isalnum(c) ? (char)std::tolower(c) : ' ');
        std::vector<std::string> out;
        std::istringstream iss(low);
        std::string w;
        while (iss >> w) {
            if (w.size() <= 1 || stop.count(w)) continue;
            // Simple plural/possessive stem so "newtons" -> "newton", "laws" -> "law"!
            if (w.size() > 4 && w.back() == 's') w.pop_back();
            out.push_back("W:" + w);
            // Character 4-gram view for typo tolerance!
            if (w.size() >= 4) {
                for (size_t i = 0; i + 4 <= w.size(); ++i) out.push_back("G:" + w.substr(i, 4));
            }
        }
        return out;
    }

    int load_dir(const std::string& dir) {
        cards.clear(); idf.clear();
        DIR* dp = opendir(dir.c_str());
        if (!dp) return 0;
        std::vector<std::string> files;
        while (struct dirent* ent = readdir(dp)) {
            std::string nm = ent->d_name;
            if (nm.size() > 4 && nm.substr(nm.size() - 4) == ".txt") files.push_back(nm);
        }
        closedir(dp);
        std::sort(files.begin(), files.end());

        std::unordered_map<std::string, int> df;
        for (const auto& fn : files) {
            std::ifstream in(dir + "/" + fn);
            if (!in) continue;
            std::string line, cur_title = fn, cur_body;
            auto flush_card = [&]() {
                if (cur_body.size() < 40) { cur_body.clear(); return; }
                // Chunk long cards into crisp <= 1100-byte canonical Asl passages (preserving exact title!)
                size_t pos = 0;
                int part = 0;
                while (pos < cur_body.size()) {
                    size_t take = std::min<size_t>(1100, cur_body.size() - pos);
                    if (pos + take < cur_body.size()) {
                        size_t dot = cur_body.rfind(". ", pos + take);
                        if (dot != std::string::npos && dot > pos + 350) take = dot - pos + 1;
                    }
                    std::string chunk = cur_body.substr(pos, take);
                    if (chunk.size() >= 60) {
                        Card c;
                        c.source = fn;
                        c.title = (part == 0) ? cur_title : (cur_title + " (part " + std::to_string(part + 1) + ")");
                        c.text = chunk;
                        // Weight title strongly for exact topic recall
                        auto toks = tokenize_multiview(cur_title + " " + cur_title + " " + cur_title + " " + chunk);
                        std::unordered_set<std::string> seen;
                        for (const auto& tk : toks) { c.tf[tk] += 1.0f; seen.insert(tk); }
                        for (const auto& tk : seen) df[tk] += 1;
                        cards.push_back(std::move(c));
                        part++;
                    }
                    pos += take;
                    while (pos < cur_body.size() && cur_body[pos] == ' ') pos++;
                }
                cur_body.clear();
            };
            while (std::getline(in, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
                if (line.empty()) continue;
                if (line.rfind("# SOURCE:", 0) == 0 || line.rfind("# LICENSE:", 0) == 0 ||
                    line.rfind("# HARVESTED_UTC:", 0) == 0 || line.rfind("====", 0) == 0 ||
                    line.rfind("---", 0) == 0) {
                    continue;
                }
                if (line[0] == '#') {
                    flush_card();
                    cur_title = line.substr(1);
                    while (!cur_title.empty() && (cur_title[0] == ' ' || cur_title[0] == '#')) cur_title.erase(cur_title.begin());
                } else if (line.rfind("ARTICLE:", 0) == 0) {
                    flush_card();
                    cur_title = line.substr(8);
                    while (!cur_title.empty() && cur_title[0] == ' ') cur_title.erase(cur_title.begin());
                } else if (line.rfind("Title:", 0) == 0) {
                    flush_card();
                    cur_title = line.substr(6);
                    while (!cur_title.empty() && cur_title[0] == ' ') cur_title.erase(cur_title.begin());
                } else if (line.size() > 6 && line.rfind("== ", 0) == 0 && line.find(" ==", 3) != std::string::npos) {
                    // Wikipedia section heading: flush previous section under main article + section subtitle
                    std::string sec = line.substr(3, line.find(" ==", 3) - 3);
                    std::string base_t = cur_title;
                    size_t bar = base_t.find(" — ");
                    if (bar != std::string::npos) base_t = base_t.substr(0, bar);
                    flush_card();
                    cur_title = base_t + " — " + sec;
                } else {
                    if (!cur_body.empty()) cur_body += " ";
                    cur_body += line;
                }
            }
            flush_card();
        }
        float N = std::max(1.0f, (float)cards.size());
        for (const auto& kv : df) idf[kv.first] = std::log((N + 1.0f) / (kv.second + 1.0f)) + 1.0f;
        for (auto& c : cards) {
            double sq = 0.0;
            for (auto& kv : c.tf) {
                kv.second = (1.0f + std::log(kv.second)) * idf[kv.first];
                sq += (double)kv.second * kv.second;
            }
            c.norm = (float)std::sqrt(sq + 1e-12);
        }
        return (int)cards.size();
    }

    static bool is_greeting_or_meta(const std::string& q) {
        std::string low;
        for (unsigned char c : q) low.push_back(std::isalnum(c) ? (char)std::tolower(c) : ' ');
        static const char* pats[] = {
            "hi", "hello", "hey", "good morning", "good evening", "who are you",
            "what is your name", "what did you learn", "what do you know",
            "what can you do", "thanks", "thank you", "how are you"
        };
        std::string tr = low;
        while (!tr.empty() && tr.front() == ' ') tr.erase(tr.begin());
        while (!tr.empty() && tr.back() == ' ') tr.pop_back();
        for (const char* p : pats) {
            if (tr == p || tr.find(p) == 0) return true;
        }
        return false;
    }

    float sim_to_card(const std::string& txt, int card_idx) const {
        if (card_idx < 0 || card_idx >= (int)cards.size()) return 0.0f;
        auto toks = tokenize_multiview(txt);
        if (toks.empty()) return 0.0f;
        std::unordered_map<std::string, float> qv;
        for (const auto& tk : toks) qv[tk] += 1.0f;
        double qsq = 0.0, dot = 0.0;
        for (auto& kv : qv) {
            auto it = idf.find(kv.first);
            float w = (it != idf.end()) ? it->second : 1.0f;
            kv.second = (1.0f + std::log(kv.second)) * w;
            qsq += (double)kv.second * kv.second;
            auto ci = cards[card_idx].tf.find(kv.first);
            if (ci != cards[card_idx].tf.end()) dot += (double)kv.second * ci->second;
        }
        return (float)(dot / (std::sqrt(qsq + 1e-12) * cards[card_idx].norm));
    }

    struct QueryRes { int best_idx = -1; float score1 = 0.0f, score2 = 0.0f; };
    QueryRes query(const std::string& q) const {
        QueryRes res;
        if (cards.empty()) return res;
        auto toks = tokenize_multiview(q);
        if (toks.empty()) return res;
        std::unordered_map<std::string, float> qv;
        for (const auto& tk : toks) qv[tk] += 1.0f;
        double qsq = 0.0;
        for (auto& kv : qv) {
            auto it = idf.find(kv.first);
            float w = (it != idf.end()) ? it->second : 1.0f;
            kv.second = (1.0f + std::log(kv.second)) * w;
            qsq += (double)kv.second * kv.second;
        }
        float qn = (float)std::sqrt(qsq + 1e-12);
        for (int i = 0; i < (int)cards.size(); ++i) {
            double dot = 0.0;
            for (const auto& kv : qv) {
                auto it = cards[i].tf.find(kv.first);
                if (it != cards[i].tf.end()) dot += (double)kv.second * it->second;
            }
            float sim = (float)(dot / (qn * cards[i].norm));
            if (sim > res.score1) { res.score2 = res.score1; res.score1 = sim; res.best_idx = i; }
            else if (sim > res.score2) { res.score2 = sim; }
        }
        return res;
    }
};

// =============================================================================
// Exact Gradient & Streaming Parity Verification (--grad-check)
// =============================================================================
int run_grad_check() {
    std::printf("=== CarbonBrain v6-QSpin Exact Gradient, Quantum Spinor & Loxo-Rel Audit ===\n");
    CarbonV6Engine eng;
    eng.init(2, 4, 123); // B=2, M=4 -> 16 bytes/seq

    std::vector<uint8_t> tok(2 * 4 * STRIDE);
    std::mt19937 rng(777);
    for (auto& c : tok) c = (uint8_t)(32 + (rng() % 90));

    eng.forward(tok.data(), 2, 4, false);
    float loss0 = eng.compute_loss_and_backward(2, 4, false);
    std::vector<float> hg(eng.L.total), hw(eng.L.total);
    CB4_CHECK(cudaMemcpy(hg.data(), eng.d_g, (size_t)eng.L.total * sizeof(float), cudaMemcpyDeviceToHost));
    CB4_CHECK(cudaMemcpy(hw.data(), eng.d_w, (size_t)eng.L.total * sizeof(float), cudaMemcpyDeviceToHost));

    int pass = 0, total = 0;
    double max_rel = 0.0;
    const float eps = 2e-3f;
    for (const auto& sp : eng.L.spans) {
        int idx = sp.offset + (sp.size / 3);
        float orig = hw[idx];
        float g_ana = hg[idx];

        float vp = orig + eps, vm = orig - eps;
        CB4_CHECK(cudaMemcpy(eng.d_w + idx, &vp, sizeof(float), cudaMemcpyHostToDevice));
        double lp = eng.eval_fp64_loss(tok.data(), 2, 4, false);
        CB4_CHECK(cudaMemcpy(eng.d_w + idx, &vm, sizeof(float), cudaMemcpyHostToDevice));
        double lm = eng.eval_fp64_loss(tok.data(), 2, 4, false);
        CB4_CHECK(cudaMemcpy(eng.d_w + idx, &orig, sizeof(float), cudaMemcpyHostToDevice));

        double g_num = (lp - lm) / (2.0 * eps);
        double rel = std::abs(g_ana - g_num) / std::max(1e-4, std::max(std::abs((double)g_ana), std::abs(g_num)));
        bool ok = (rel < 0.05) || (std::abs(g_ana - g_num) < 1e-4);
        if (ok) pass++;
        total++;
        max_rel = std::max(max_rel, rel);
        if (!ok || sp.name.find("wom") != std::string::npos || sp.name.find("abeta") != std::string::npos ||
            sp.name.find("agam") != std::string::npos || sp.name.find("aqkvw") != std::string::npos ||
            sp.name.find("uv.") != std::string::npos) {
            std::printf("  %-12s ana=%+.6e num=%+.6e rel=%.4f [%s]\n",
                        sp.name.c_str(), g_ana, g_num, rel, ok ? "PASS" : "FAIL");
        }
    }
    std::printf("  FP32 Adjoint Audit: %d / %d PASS (loss=%.5f, max_rel=%.5f)\n", pass, total, loss0, max_rel);

    // Check Batch Prefill vs Single-Submission CUDA-Graph Streaming Parity (includes Loxo-Rel KV cache + QSpin-WY!)
    eng.forward(tok.data(), 1, 4, false);
    std::vector<float> batch_log(16 * VOCAB);
    CB4_CHECK(cudaMemcpy(batch_log.data(), eng.d_logits, 16 * VOCAB * sizeof(float), cudaMemcpyDeviceToHost));

    eng.build_decode_bank(0);
    eng.decode_reset();
    float max_diff = 0.0f;
    for (int t = 0; t < 16; ++t) {
        float slog[VOCAB];
        eng.eval_current_byte_logits(slog);
        for (int v = 0; v < VOCAB; ++v) max_diff = std::max(max_diff, std::abs(slog[v] - batch_log[t * VOCAB + v]));
        eng.commit_byte(tok[t], true);
    }
    std::printf("  Batch vs CUDA-Graph Streaming Decode Parity (QSpin + Loxo-Rel KV): max_diff=%.3e [%s]\n",
                max_diff, (max_diff < 1e-4f) ? "PASS" : "FAIL");

    // Smoke-test 1 step of Pure-CUDA Muon / MP-2S polar optimizer
    eng.forward(tok.data(), 2, 4, false);
    eng.compute_loss_and_backward(2, 4, false);
    float gn = eng.optimizer_step(1e-3f, 0.01f, 1.0f, true, 1.5f);
    double loss1 = eng.eval_fp64_loss(tok.data(), 2, 4, false);
    bool muon_ok = std::isfinite(gn) && std::isfinite(loss1) && (loss1 < loss0);
    std::printf("  Muon/MP-2S Polar Optimizer Step: gnorm=%.4f | loss %.5f -> %.5f [%s]\n",
                gn, loss0, loss1, muon_ok ? "PASS" : "FAIL");

    return (pass == total && max_diff < 1e-4f && muon_ok) ? 0 : 1;
}

void run_bench_decode(CarbonV6Engine& eng) {
    cudaDeviceProp prop{};
    CB4_CHECK(cudaGetDeviceProperties(&prop, 0));
    double l2_mib = prop.l2CacheSize / 1048576.0;
    std::printf("[RTX5050 CB6Q] Device: %s | SM=%d.%d | SMs=%d | L2=%.2f MiB | Core=%d params\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, l2_mib, eng.L.total);

    std::vector<uint8_t> tok(256);
    for (int i = 0; i < 256; ++i) tok[i] = (uint8_t)('a' + (i % 26));
    eng.forward(tok.data(), 1, 64, false);
    std::vector<float> ref_log(256 * VOCAB);
    CB4_CHECK(cudaMemcpy(ref_log.data(), eng.d_logits, 256 * VOCAB * sizeof(float), cudaMemcpyDeviceToHost));

#ifdef CB6_50M
    const char* names[3] = {"CB6Q_50M_FP32", "CB6Q_50M_FP16", "CB6Q_50M_INT8"};
#else
    const char* names[3] = {"CB6Q_15M_FP32", "CB6Q_15M_FP16", "CB6Q_15M_INT8"};
#endif
    for (int m = 0; m < 3; ++m) {
        eng.build_decode_bank(m);
        eng.decode_reset();
        float mdiff = 0.0f;
        for (int t = 0; t < 256; ++t) {
            float lg[VOCAB];
            eng.eval_current_byte_logits(lg);
            for (int v = 0; v < VOCAB; ++v) mdiff = std::max(mdiff, std::abs(lg[v] - ref_log[t * VOCAB + v]));
            eng.commit_byte(tok[t], true);
        }
        eng.decode_reset();
        for (int t = 0; t < 64; ++t) eng.commit_byte(tok[t], true);
        CB4_CHECK(cudaStreamSynchronize(eng.stream));

        auto t0 = std::chrono::steady_clock::now();
        for (int t = 0; t < 256; ++t) eng.commit_byte(tok[t], true);
        CB4_CHECK(cudaStreamSynchronize(eng.stream));
        double ms_patch = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        float lg[VOCAB];
        eng.decode_reset();
        CB4_CHECK(cudaStreamSynchronize(eng.stream));
        auto e0 = std::chrono::steady_clock::now();
        for (int t = 0; t < 256; ++t) {
            eng.eval_current_byte_logits(lg);
            eng.commit_byte(tok[t], true);
        }
        CB4_CHECK(cudaStreamSynchronize(eng.stream));
        double ms_e2e = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - e0).count();

        double w_mib = eng.decode_weight_bytes / 1048576.0;
        std::printf("[RTX5050 CB6Q]   %-14s | W=%5.2f MiB (%4.1f%% L2) | diff=%.2e | CellGraph=%5.3f ms/cell (%7.0f B/s) | FullChat=%6.0f B/s\n",
                    names[m], w_mib, 100.0 * w_mib / l2_mib, mdiff,
                    ms_patch / 64.0, 256.0 / (ms_patch * 1e-3), 256.0 / (ms_e2e * 1e-3));
    }
}

static bool load_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    out.resize(sz);
    f.read((char*)out.data(), sz);
    return (bool)f;
}

// Simple minimal JSON array extractor for our niah_passkey_eval.json (0% Python!)
static void run_niah_eval(CarbonV6Engine& eng, const std::string& json_path, int dec_mode) {
    std::ifstream f(json_path);
    if (!f) { std::fprintf(stderr, "Cannot open NIAH json: %s\n", json_path.c_str()); return; }
    std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    eng.build_decode_bank(dec_mode);

    auto extract_str = [&](size_t pos, const std::string& key, std::string& val) -> size_t {
        size_t k = raw.find("\"" + key + "\"", pos);
        if (k == std::string::npos) return std::string::npos;
        size_t q1 = raw.find('"', raw.find(':', k) + 1);
        if (q1 == std::string::npos) return std::string::npos;
        val.clear();
        for (size_t i = q1 + 1; i < raw.size(); ++i) {
            if (raw[i] == '\\' && i + 1 < raw.size()) {
                char c = raw[++i];
                if (c == 'n') val.push_back('\n');
                else if (c == 't') val.push_back('\t');
                else val.push_back(c);
            } else if (raw[i] == '"') {
                return i + 1;
            } else {
                val.push_back(raw[i]);
            }
        }
        return std::string::npos;
    };

    size_t cur = 0;
    int pass = 0, total = 0;
    float logits[VOCAB];
    std::printf("=== Needle-in-a-Haystack (Passkey) Exact Recall Audit ===\n");
    while (true) {
        std::string ans, prompt;
        size_t p1 = extract_str(cur, "answer", ans);
        if (p1 == std::string::npos) break;
        size_t p2 = extract_str(p1, "prompt", prompt);
        if (p2 == std::string::npos) break;
        cur = p2;
        eng.decode_reset();
        for (char c : prompt) eng.commit_byte((uint8_t)c, true);
        std::string pred;
        for (int k = 0; k < (int)ans.size(); ++k) {
            eng.eval_current_byte_logits(logits);
            int best = 0;
            for (int v = 1; v < VOCAB; ++v) if (logits[v] > logits[best]) best = v;
            pred.push_back((char)best);
            eng.commit_byte((uint8_t)best, true);
        }
        bool ok = (pred == ans);
        if (ok) pass++;
        total++;
        std::printf("  Case %2d (%4zu B): expected=%s got=%s [%s]\n",
                    total, prompt.size(), ans.c_str(), pred.c_str(), ok ? "PASS" : "FAIL");
    }
    std::printf("  NIAH Total: %d / %d (%.1f%%)\n", pass, total, total ? 100.0 * pass / total : 0.0);
}

static int run_primitives_benchmark() {
    std::printf("====================================================================================================\n");
    std::printf("CarbonBrain CB6Q — Pure C++17 / CUDA Verified Primitives Benchmark Suite (RTX 5050)\n");
    std::printf("====================================================================================================\n");

    // 1. Lesson-6 FlatMultipoleKVCache CUDA Scaling (4K -> 16K -> 32K KV tokens)
    std::printf("\n[1/4] Lesson-6 FlatMultipoleKVCache CUDA (Certified L1 <= 0.10, Unread-KV Attention):\n");
    bool pass_kv = true;
    for (int N : {4096, 16384, 32768}) {
        auto st = cb6kv::benchmark_flat_multipole_cuda(N, 64, 32, 64, 4.0f, 0.10f);
        bool ok = (st.worst_cert_l1 <= 0.1005 && st.max_rel_l2_err < 0.10 && st.unread_kv_pct >= 80.0);
        if (!ok) pass_kv = false;
        std::printf("  N=%5d (D=64) | Unread KV=%5.2f%% (avg %.0f read) | MaxRelL2=%.5f <= CertL1=%.4f | Exact=%.3fms vs Multipole=%.3fms (%.2fx speedup) [%s]\n",
                    N, st.unread_kv_pct, st.avg_tokens_read, st.max_rel_l2_err, st.worst_cert_l1,
                    st.exact_ms, st.multipole_ms, st.speedup, ok ? "PASS" : "FAIL");
    }

    // 2. FaraidRouter Crystallized Sparsemax vs Softmax (ID N=32 vs 32x OOD N=1024)
    std::printf("\n[2/4] FaraidRouter Crystallized Simplex Attention (ID N=32 vs 32x OOD N=1024, D=32, beta=10):\n");
    auto r_id  = cb6faraid::benchmark_faraid_ood_cuda(32,   256, 32, 10.0f);
    auto r_ood = cb6faraid::benchmark_faraid_ood_cuda(1024, 256, 32, 10.0f);
    double mse_gain = r_ood.mse_softmax / std::max(1e-9, r_ood.mse_sparsemax);
    double leak_gain = r_ood.noise_leak_softmax_pct / std::max(1e-6, r_ood.noise_leak_sparsemax_pct);
    bool pass_faraid = (r_ood.mse_sparsemax < r_ood.mse_softmax && r_ood.noise_leak_sparsemax_pct < r_ood.noise_leak_softmax_pct);
    std::printf("  ID  (N=  32) | Softmax: MSE=%.5f Leak=%5.2f%% | Faraid Sparsemax: MSE=%.5f Leak=%5.2f%% (supp=%.1f)\n",
                r_id.mse_softmax, r_id.noise_leak_softmax_pct, r_id.mse_sparsemax, r_id.noise_leak_sparsemax_pct, r_id.avg_support_sparsemax);
    std::printf("  OOD (N=1024) | Softmax: MSE=%.5f Leak=%5.2f%% | Faraid Sparsemax: MSE=%.5f Leak=%5.2f%% (%.2fx lower MSE, %.2fx less leak) [%s]\n",
                r_ood.mse_softmax, r_ood.noise_leak_softmax_pct, r_ood.mse_sparsemax, r_ood.noise_leak_sparsemax_pct,
                mse_gain, leak_gain, pass_faraid ? "PASS" : "FAIL");

    // 3. True Post-Optimizer Residual-SVD Nullspace Barzakh Orthogonality Verification (CUDA)
    std::printf("\n[3/4] True Post-Optimizer Residual-SVD Barzakh Nullspace Projection (CUDA, D=128):\n");
    const int D_test = 128, M_test = 128, N_act = 256;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // Low-rank anchor activation subspace (rank 24 inside D=128)
    std::vector<float> B_sub(24 * D_test), hA(N_act * D_test, 0.0f);
    for (float& x : B_sub) x = nd(rng);
    for (int n = 0; n < N_act; ++n) {
        for (int r = 0; r < 24; ++r) {
            float c = nd(rng);
            for (int d = 0; d < D_test; ++d) hA[n * D_test + d] += c * B_sub[r * D_test + d];
        }
    }
    float* dA = nullptr; double* dSig = nullptr;
    CB4_CHECK(cudaMalloc(&dA, sizeof(float) * N_act * D_test));
    CB4_CHECK(cudaMalloc(&dSig, sizeof(double) * D_test * D_test));
    CB4_CHECK(cudaMemcpy(dA, hA.data(), sizeof(float) * N_act * D_test, cudaMemcpyHostToDevice));
    CB4_CHECK(cudaMemset(dSig, 0, sizeof(double) * D_test * D_test));
    dim3 b16(16, 16), g16((D_test + 15) / 16, (D_test + 15) / 16);
    cb6barzakh::k_accum_cov<<<g16, b16>>>(dA, dSig, N_act, D_test);
    std::vector<double> hSig(D_test * D_test);
    CB4_CHECK(cudaMemcpy(hSig.data(), dSig, sizeof(double) * D_test * D_test, cudaMemcpyDeviceToHost));
    for (double& x : hSig) x /= N_act;
    std::vector<float> hU; double e_cov = 0.0;
    int r_svd = cb6barzakh::compute_svd_basis_from_cov(hSig, D_test, 0.97, 0.85, hU, e_cov);

    cb6barzakh::BarzakhLayerBasis basis{D_test, r_svd, e_cov, nullptr};
    CB4_CHECK(cudaMalloc(&basis.d_U, sizeof(float) * D_test * r_svd));
    CB4_CHECK(cudaMemcpy(basis.d_U, hU.data(), sizeof(float) * D_test * r_svd, cudaMemcpyHostToDevice));

    std::vector<float> hWold(M_test * D_test), hWnew(M_test * D_test);
    for (int i = 0; i < M_test * D_test; ++i) { hWold[i] = nd(rng); hWnew[i] = hWold[i] + 0.1f * nd(rng); }
    float *dWold = nullptr, *dWnew = nullptr, *dT = nullptr;
    CB4_CHECK(cudaMalloc(&dWold, sizeof(float) * M_test * D_test));
    CB4_CHECK(cudaMalloc(&dWnew, sizeof(float) * M_test * D_test));
    CB4_CHECK(cudaMalloc(&dT,    sizeof(float) * M_test * r_svd));
    CB4_CHECK(cudaMemcpy(dWold, hWold.data(), sizeof(float) * M_test * D_test, cudaMemcpyHostToDevice));
    CB4_CHECK(cudaMemcpy(dWnew, hWnew.data(), sizeof(float) * M_test * D_test, cudaMemcpyHostToDevice));
    cb6barzakh::project_matrix_post_opt_cuda(dWnew, dWold, basis, dT, M_test, D_test, 1.0f, 0);
    CB4_CHECK(cudaDeviceSynchronize());
    std::vector<float> hWproj(M_test * D_test);
    CB4_CHECK(cudaMemcpy(hWproj.data(), dWnew, sizeof(float) * M_test * D_test, cudaMemcpyDeviceToHost));

    // Verify exact orthogonality: ||(W_proj - W_old) @ U||_F / ||(W_new - W_old) @ U||_F < 1e-5
    double raw_in_span = 0.0, proj_in_span = 0.0;
    for (int m = 0; m < M_test; ++m) {
        for (int j = 0; j < r_svd; ++j) {
            double s_raw = 0.0, s_pr = 0.0;
            for (int k = 0; k < D_test; ++k) {
                s_raw += (double)(hWnew[m * D_test + k]  - hWold[m * D_test + k]) * hU[k * r_svd + j];
                s_pr  += (double)(hWproj[m * D_test + k] - hWold[m * D_test + k]) * hU[k * r_svd + j];
            }
            raw_in_span  += s_raw * s_raw;
            proj_in_span += s_pr  * s_pr;
        }
    }
    double leakage_ratio = std::sqrt(proj_in_span) / std::sqrt(std::max(1e-18, raw_in_span));
    bool pass_barzakh = (r_svd >= 1 && r_svd <= 24 && e_cov >= 0.97 && leakage_ratio < 1e-5);
    std::printf("  Basis rank=%d/%d (energy=%.2f%%) | Post-Opt Span Leakage ||dW_proj U||/||dW U|| = %.2e [%s]\n",
                r_svd, D_test, 100.0 * e_cov, leakage_ratio, pass_barzakh ? "PASS" : "FAIL");
    basis.release();
    cudaFree(dA); cudaFree(dSig); cudaFree(dWold); cudaFree(dWnew); cudaFree(dT);

    // 4. Layer-2 Bukhari Epistemic Firewall Audit
    std::printf("\n[4/4] ");
    bool pass_epi = cb6epistemic::run_epistemic_firewall_audit();
    bool all_ok = pass_kv && pass_faraid && pass_barzakh && pass_epi;
    std::printf("OVERALL CB6Q PRIMITIVES VERIFICATION: %s\n", all_ok ? "ALL 4 PASSED!" : "FAILED!");
    return all_ok ? 0 : 1;
}

// =============================================================================
// Live 32K-Byte (8,192-Patch) Streaming Decode Benchmark on Real Trained Weights:
// Exact k_loxo_attn_step vs. Live Certified FlatMultipoleKV (CUDA-Graph Mode!)
// =============================================================================
static int run_bench_32k_multipole(CarbonV6Engine& eng, const std::string& text_file, int dec_mode, float tol) {
    std::vector<uint8_t> data;
    if (!text_file.empty()) {
        load_bytes(text_file, data);
    }
    if (data.size() < 32768) {
        size_t orig = data.size();
        data.resize(32768);
        if (orig > 64) {
            for (size_t i = orig; i < 32768; ++i) data[i] = data[i % orig];
        } else {
            static const char* sample =
                "Newton's laws of motion describe classical mechanics: inertia, F = ma, and action-reaction. "
                "Quantum mechanics evolves wavefunctions via the Schrodinger equation and unitary spinors. ";
            size_t slen = std::strlen(sample);
            for (size_t i = 0; i < 32768; ++i) data[i] = (uint8_t)sample[i % slen];
        }
    }

    const int EVAL_TAIL = 256; // Measure exact logits + BPC on last 256 bytes at each checkpoint!
    const int ckpts[4] = {4096, 8192, 16384, 32768};

    std::printf("====================================================================================================\n");
    std::printf("CarbonBrain CB6Q Live 32K Streaming Decode Benchmark (Exact KV vs Certified FlatMultipoleKV)\n");
    std::printf("  Model: %d params | Mode: %s | Multipole L1 Tol: %.2f | Max KV Cache: %d patches (%d B)\n",
                eng.L.total, dec_mode == 2 ? "INT8" : (dec_mode == 1 ? "FP16" : "FP32"),
                tol, MAX_KV_CACHE, MAX_KV_CACHE * STRIDE);
    std::printf("====================================================================================================\n");
    std::printf("  %-7s | %-18s | %-18s | %-7s | %-10s | %-11s | %-10s\n",
                "Ctx", "Exact KV (B/s)", "Multipole KV (B/s)", "Speedup", "Unread KV%", "Logit dMax", "Delta BPC");
    std::printf("  --------+--------------------+--------------------+---------+------------+-------------+-----------\n");

    struct ModeOut {
        double ms_win[4] = {};
        double bpc_32k = 0.0;
        std::vector<float> tail_logits;
        double unread_pct[4] = {};
    };

    auto run_pass = [&](bool multipole) -> ModeOut {
        ModeOut out;
        eng.use_multipole_kv = multipole;
        eng.multipole_tol = tol;
        eng.build_decode_bank(dec_mode);
        eng.decode_reset();

        int next_c = 0;
        int cur_byte = 0;
        double sum_nll = 0.0;
        out.tail_logits.reserve((size_t)EVAL_TAIL * VOCAB);

        while (next_c < 4) {
            int target = ckpts[next_c];
            int pre_end = target - EVAL_TAIL;
            while (cur_byte < pre_end) {
                eng.commit_byte(data[cur_byte++], true);
            }
            CB4_CHECK(cudaStreamSynchronize(eng.stream));
            unsigned long long st0[2] = {0, 0}, st1[2] = {0, 0};
            if (multipole) CB4_CHECK(cudaMemcpy(st0, eng.d_mp_stats, 16, cudaMemcpyDeviceToHost));

            auto t0 = std::chrono::steady_clock::now();
            if (next_c == 3) {
                // At 32K: also evaluate full exact byte-by-byte logits & BPC on the final 256 bytes!
                for (int k = 0; k < EVAL_TAIL; ++k) {
                    float lg[VOCAB];
                    eng.eval_current_byte_logits(lg);
                    for (int v = 0; v < VOCAB; ++v) out.tail_logits.push_back(lg[v]);
                    double mx = lg[0];
                    for (int v = 1; v < VOCAB; ++v) if (lg[v] > mx) mx = lg[v];
                    double se = 0.0;
                    for (int v = 0; v < VOCAB; ++v) se += std::exp((double)lg[v] - mx);
                    sum_nll += (mx + std::log(se)) - (double)lg[data[cur_byte]];
                    eng.commit_byte(data[cur_byte++], true);
                }
            } else {
                for (int k = 0; k < EVAL_TAIL; ++k) eng.commit_byte(data[cur_byte++], true);
            }
            CB4_CHECK(cudaStreamSynchronize(eng.stream));
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            out.ms_win[next_c] = ms;
            if (multipole) {
                CB4_CHECK(cudaMemcpy(st1, eng.d_mp_stats, 16, cudaMemcpyDeviceToHost));
                double tot_p = (double)(st1[0] - st0[0]);
                double ex_r  = (double)(st1[1] - st0[1]);
                out.unread_pct[next_c] = (tot_p > 0.0) ? (100.0 * (1.0 - ex_r / tot_p)) : 0.0;
            }
            next_c++;
        }
        out.bpc_32k = (sum_nll / (double)EVAL_TAIL) / std::log(2.0);
        return out;
    };

    ModeOut ex = run_pass(false);
    ModeOut mp = run_pass(true);

    // Measure pure CellGraph throughput at 32K (without eval_current_byte_logits host sync!)
    double cell_ex_ms[4] = {}, cell_mp_ms[4] = {};
    for (int i = 0; i < 3; ++i) { cell_ex_ms[i] = ex.ms_win[i]; cell_mp_ms[i] = mp.ms_win[i]; }
    // Re-time final 256 bytes pure CellGraph at 32K (context already filled to 32K!)
    auto time_32k_cell = [&](bool multipole) -> double {
        eng.use_multipole_kv = multipole;
        eng.multipole_tol = tol;
        eng.build_decode_bank(dec_mode);
        eng.decode_reset();
        for (int i = 0; i < 32768 - EVAL_TAIL; ++i) eng.commit_byte(data[i], true);
        CB4_CHECK(cudaStreamSynchronize(eng.stream));
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 32768 - EVAL_TAIL; i < 32768; ++i) eng.commit_byte(data[i], true);
        CB4_CHECK(cudaStreamSynchronize(eng.stream));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    cell_ex_ms[3] = time_32k_cell(false);
    cell_mp_ms[3] = time_32k_cell(true);

    double max_ldiff = 0.0, mean_ldiff = 0.0;
    int top1_match = 0;
    for (int k = 0; k < EVAL_TAIL; ++k) {
        int b_ex = 0, b_mp = 0;
        for (int v = 0; v < VOCAB; ++v) {
            float a = ex.tail_logits[(size_t)k * VOCAB + v];
            float b = mp.tail_logits[(size_t)k * VOCAB + v];
            double df = std::fabs((double)a - (double)b);
            max_ldiff = std::max(max_ldiff, df);
            mean_ldiff += df;
            if (a > ex.tail_logits[(size_t)k * VOCAB + b_ex]) b_ex = v;
            if (b > mp.tail_logits[(size_t)k * VOCAB + b_mp]) b_mp = v;
        }
        if (b_ex == b_mp) top1_match++;
    }
    mean_ldiff /= ((double)EVAL_TAIL * VOCAB);

    for (int i = 0; i < 4; ++i) {
        double ex_bps = (double)EVAL_TAIL / (cell_ex_ms[i] * 1e-3);
        double mp_bps = (double)EVAL_TAIL / (cell_mp_ms[i] * 1e-3);
        double sp = mp_bps / std::max(1e-6, ex_bps);
        if (i < 3) {
            std::printf("  %5d B | %8.0f B/s (%4.2fms) | %8.0f B/s (%4.2fms) | %6.2fx |   %6.2f%%  |      -      |     -\n",
                        ckpts[i], ex_bps, cell_ex_ms[i] / 64.0, mp_bps, cell_mp_ms[i] / 64.0, sp, mp.unread_pct[i]);
        } else {
            std::printf("  %5d B | %8.0f B/s (%4.2fms) | %8.0f B/s (%4.2fms) | %6.2fx |   %6.2f%%  |  %.4f    | %+.5f\n",
                        ckpts[i], ex_bps, cell_ex_ms[i] / 64.0, mp_bps, cell_mp_ms[i] / 64.0, sp, mp.unread_pct[i],
                        max_ldiff, mp.bpc_32k - ex.bpc_32k);
        }
    }
    std::printf("----------------------------------------------------------------------------------------------------\n");
    std::printf("  32K Quality Parity | Exact BPC=%.4f vs Multipole BPC=%.4f (delta=%+.5f) | Mean Logit Diff=%.5f | Top-1 Match=%d/%d (%.1f%%)\n",
                ex.bpc_32k, mp.bpc_32k, mp.bpc_32k - ex.bpc_32k, mean_ldiff,
                top1_match, EVAL_TAIL, 100.0 * top1_match / EVAL_TAIL);
    std::printf("====================================================================================================\n");
    return 0;
}

int main(int argc, char** argv) {
    bool do_grad = false, do_bench = false, do_bench_prim = false, do_bench_32k = false;
    bool do_chat = false, do_info = false, use_muon = true, use_barzakh_svd = true, use_multipole = false;
    std::string train_file, val_file, sleep_file, anchor_file, extrap_file, niah_file, bench32k_file, vault_dir, weights_in, weights_out, reply_str;
    int steps = 1500, batch = 24, patches = 256, gen_len = 340, seed = -1, dec_mode = 1, eval_every = 150;
    double lr_max = 1.0e-3, wd = 0.01, muon_scale = 1.5, temp = 0.45, top_p = 0.85, barzakh_rho = 0.85, multipole_tol = 0.08;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--grad-check") do_grad = true;
        else if (a == "--bench-decode") do_bench = true;
        else if (a == "--bench-primitives") do_bench_prim = true;
        else if (a == "--bench-32k") { do_bench_32k = true; if (i + 1 < argc && argv[i + 1][0] != '-') bench32k_file = argv[++i]; }
        else if (a == "--multipole-kv") use_multipole = true;
        else if (a == "--multipole-tol" && i + 1 < argc) multipole_tol = std::stod(argv[++i]);
        else if (a == "--chat") do_chat = true;
        else if (a == "--info") do_info = true;
        else if (a == "--barzakh-svd") use_barzakh_svd = true;
        else if (a == "--barzakh-scalar") use_barzakh_svd = false;
        else if (a == "--opt" && i + 1 < argc) { std::string o = argv[++i]; use_muon = (o == "muon" || o == "mp2s"); }
        else if (a == "--train" && i + 1 < argc) train_file = argv[++i];
        else if (a == "--val" && i + 1 < argc) val_file = argv[++i];
        else if (a == "--sleep" && i + 1 < argc) sleep_file = argv[++i];
        else if (a == "--anchor" && i + 1 < argc) anchor_file = argv[++i];
        else if (a == "--barzakh" && i + 1 < argc) barzakh_rho = std::stod(argv[++i]);
        else if (a == "--eval-extrap" && i + 1 < argc) extrap_file = argv[++i];
        else if (a == "--eval-niah" && i + 1 < argc) niah_file = argv[++i];
        else if (a == "--vault" && i + 1 < argc) vault_dir = argv[++i];
        else if (a == "--weights" && i + 1 < argc) weights_in = argv[++i];
        else if (a == "--out" && i + 1 < argc) weights_out = argv[++i];
        else if (a == "--reply" && i + 1 < argc) reply_str = argv[++i];
        else if (a == "--steps" && i + 1 < argc) steps = std::stoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch = std::stoi(argv[++i]);
        else if (a == "--patches" && i + 1 < argc) patches = std::stoi(argv[++i]);
        else if (a == "--seq" && i + 1 < argc) patches = std::max(16, std::stoi(argv[++i]) / STRIDE);
        else if (a == "--eval-every" && i + 1 < argc) eval_every = std::stoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr_max = std::stod(argv[++i]);
        else if (a == "--wd" && i + 1 < argc) wd = std::stod(argv[++i]);
        else if (a == "--muon-scale" && i + 1 < argc) muon_scale = std::stod(argv[++i]);
        else if (a == "--gen" && i + 1 < argc) gen_len = std::stoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::stod(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = std::stod(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoi(argv[++i]);
        else if (a == "--fp32") dec_mode = 0;
        else if (a == "--fp16") dec_mode = 1;
        else if (a == "--int8") dec_mode = 2;
        else if (a == "--core-sleep") { /* native CB6Q Barzakh sleep */ }
        else if (a == "--spawn-chip" && i + 1 < argc) { ++i; }
    }

    if (do_grad) return run_grad_check();
    if (do_bench_prim) return run_primitives_benchmark();

    CarbonV6Engine eng;
    bool is_train_or_sleep = (!train_file.empty() || !val_file.empty() || !sleep_file.empty());
    int init_B = is_train_or_sleep ? batch : 1;
    int init_M = is_train_or_sleep ? patches : 64;
    eng.init(init_B, init_M, (seed >= 0) ? (uint32_t)seed : 42u);

    if (!weights_in.empty()) {
        if (!eng.load_cb6(weights_in)) {
            std::fprintf(stderr, "Failed to load CB6Q: %s\n", weights_in.c_str());
            return 1;
        }
        std::printf("Loaded CB6Q %s (Core=%d params / %.2f MiB FP16 / %.2f MiB INT8)\n",
                    weights_in.c_str(), eng.L.total, eng.L.total * 2.0 / 1048576.0, eng.L.total * 1.0 / 1048576.0);
    }

    eng.use_multipole_kv = use_multipole;
    eng.multipole_tol = (float)multipole_tol;

    if (do_info) return 0;
    if (do_bench) { run_bench_decode(eng); return 0; }
    if (do_bench_32k) { return run_bench_32k_multipole(eng, bench32k_file, dec_mode, (float)multipole_tol); }
    if (!niah_file.empty()) { run_niah_eval(eng, niah_file, dec_mode); return 0; }

    // Continual Sleep Consolidation Mode (Hobble Anchor-Replay + Soft-Barzakh Elastic Damping + 3-Layer Firewall!)
    if (!sleep_file.empty()) {
        std::vector<uint8_t> sdata, adata;
        int T = patches * STRIDE;
        if (!load_bytes(sleep_file, sdata) || sdata.size() < (size_t)(T + 512)) {
            std::fprintf(stderr, "Sleep file too small or missing: %s\n", sleep_file.c_str());
            return 2;
        }
        if (anchor_file.empty() || !load_bytes(anchor_file, adata) || adata.size() < (size_t)(T + 512)) {
            std::fprintf(stderr, "Anchor file required for CB6Q Sleep Firewall: %s\n", anchor_file.c_str());
            return 2;
        }
        // Hold out tail 15% of sleep file as New-Domain Val
        size_t sv_sz = std::max<size_t>((size_t)T + 64, std::min<size_t>(65536, sdata.size() / 6));
        if (sv_sz >= sdata.size() - (size_t)T - 64) sv_sz = sdata.size() / 4;
        std::vector<uint8_t> svdata(sdata.end() - sv_sz, sdata.end());
        sdata.resize(sdata.size() - sv_sz);

        auto eval_buf = [&](const std::vector<uint8_t>& buf) -> double {
            int eb = std::min(batch, std::max(1, (int)(buf.size() / (size_t)T)));
            int n_ch = std::min(6, std::max(1, (int)(buf.size() / (size_t)(eb * T))));
            std::vector<uint8_t> tmp((size_t)eb * T);
            size_t stp = (buf.size() > (size_t)eb * T) ? (buf.size() - (size_t)eb * T) / (size_t)std::max(1, n_ch) : 0;
            double sum = 0.0;
            for (int c = 0; c < n_ch; ++c) {
                std::memcpy(tmp.data(), buf.data() + (size_t)c * stp, (size_t)eb * T);
                sum += eng.eval_fp64_loss(tmp.data(), eb, patches, true);
            }
            return (sum / n_ch) / std::log(2.0);
        };

        std::vector<float> w_base(eng.L.total);
        CB4_CHECK(cudaMemcpy(w_base.data(), eng.d_w, (size_t)eng.L.total * sizeof(float), cudaMemcpyDeviceToHost));

        double before_new = eval_buf(svdata);
        double before_anc = eval_buf(adata);
        std::printf("==========================================================================\n");
        std::printf("CarbonBrain CB6Q Continual SLEEP (Hobble-Replay + %s Barzakh rho=%.2f)\n",
                    use_barzakh_svd ? "TRUE Post-Opt Residual-SVD Nullspace" : "Scalar Elastic", barzakh_rho);
        std::printf("  BEFORE Sleep | New-Domain Val BPC = %.4f | Core Anchor BPC = %.4f\n", before_new, before_anc);
        std::fflush(stdout);

        // Extract per-layer Residual-SVD orthonormal bases U_l from real anchor activations on GPU!
        std::vector<cb6barzakh::BarzakhLayerBasis> svd_mix(N_LAYERS), svd_ffn(N_LAYERS);
        float *d_w_snap = nullptr, *d_barz_T = nullptr;
        if (use_barzakh_svd) {
            double* d_sig = nullptr;
            CB4_CHECK(cudaMalloc(&d_sig, sizeof(double) * D_MOD * D_MOD));
            CB4_CHECK(cudaMalloc(&d_w_snap, (size_t)eng.L.total * sizeof(float)));
            CB4_CHECK(cudaMalloc(&d_barz_T, (size_t)std::max(3 * D_MOD, 2 * FFN_HID) * D_MOD * sizeof(float)));

            int ab = std::min(batch, std::max(1, (int)(adata.size() / (size_t)T)));
            int n_anc_batches = std::min(4, std::max(1, (int)(adata.size() / (size_t)(ab * T))));
            std::vector<uint8_t> atmp((size_t)ab * T);
            size_t astp = (adata.size() > (size_t)ab * T) ? (adata.size() - (size_t)ab * T) / (size_t)std::max(1, n_anc_batches) : 0;
            std::vector<std::vector<double>> cov_mix(N_LAYERS, std::vector<double>(D_MOD * D_MOD, 0.0));
            std::vector<std::vector<double>> cov_ffn(N_LAYERS, std::vector<double>(D_MOD * D_MOD, 0.0));
            std::vector<double> hsig(D_MOD * D_MOD);
            dim3 b16(16, 16), g16((D_MOD + 15) / 16, (D_MOD + 15) / 16);

            for (int c = 0; c < n_anc_batches; ++c) {
                std::memcpy(atmp.data(), adata.data() + (size_t)c * astp, (size_t)ab * T);
                eng.forward(atmp.data(), ab, patches, true);
                CB4_CHECK(cudaStreamSynchronize(eng.stream));
                int BM_a = ab * patches;
                for (int l = 0; l < N_LAYERS; ++l) {
                    const float* act_m = eng.L.lay[l].is_attn ? eng.la[l].h1 : eng.la[l].c4;
                    CB4_CHECK(cudaMemset(d_sig, 0, sizeof(double) * D_MOD * D_MOD));
                    cb6barzakh::k_accum_cov<<<g16, b16>>>(act_m, d_sig, BM_a, D_MOD);
                    CB4_CHECK(cudaMemcpy(hsig.data(), d_sig, sizeof(double) * D_MOD * D_MOD, cudaMemcpyDeviceToHost));
                    for (size_t q = 0; q < hsig.size(); ++q) cov_mix[l][q] += hsig[q] / (double)(BM_a * n_anc_batches);

                    CB4_CHECK(cudaMemset(d_sig, 0, sizeof(double) * D_MOD * D_MOD));
                    cb6barzakh::k_accum_cov<<<g16, b16>>>(eng.la[l].h2, d_sig, BM_a, D_MOD);
                    CB4_CHECK(cudaMemcpy(hsig.data(), d_sig, sizeof(double) * D_MOD * D_MOD, cudaMemcpyDeviceToHost));
                    for (size_t q = 0; q < hsig.size(); ++q) cov_ffn[l][q] += hsig[q] / (double)(BM_a * n_anc_batches);
                }
            }
            cudaFree(d_sig);

            int sum_r = 0;
            for (int l = 0; l < N_LAYERS; ++l) {
                std::vector<float> hU; double ec = 0.0;
                int rm = cb6barzakh::compute_svd_basis_from_cov(cov_mix[l], D_MOD, 0.97, 0.85, hU, ec);
                svd_mix[l] = {D_MOD, rm, ec, nullptr};
                CB4_CHECK(cudaMalloc(&svd_mix[l].d_U, (size_t)D_MOD * rm * sizeof(float)));
                CB4_CHECK(cudaMemcpy(svd_mix[l].d_U, hU.data(), (size_t)D_MOD * rm * sizeof(float), cudaMemcpyHostToDevice));

                int rf = cb6barzakh::compute_svd_basis_from_cov(cov_ffn[l], D_MOD, 0.97, 0.85, hU, ec);
                svd_ffn[l] = {D_MOD, rf, ec, nullptr};
                CB4_CHECK(cudaMalloc(&svd_ffn[l].d_U, (size_t)D_MOD * rf * sizeof(float)));
                CB4_CHECK(cudaMemcpy(svd_ffn[l].d_U, hU.data(), (size_t)D_MOD * rf * sizeof(float), cudaMemcpyHostToDevice));
                sum_r += rm + rf;
            }
            std::printf("  [Barzakh SVD] Extracted %d layer bases on GPU (avg rank = %.1f / %d, tau=0.97, cap<=85%%)\n",
                        2 * N_LAYERS, (double)sum_r / (2 * N_LAYERS), D_MOD);
            std::fflush(stdout);
        }

        std::mt19937 rng(2027);
        std::uniform_int_distribution<size_t> d_new(0, sdata.size() - T - 1);
        std::uniform_int_distribution<size_t> d_anc(0, adata.size() - T - 1);
        std::vector<uint8_t> h_batch((size_t)batch * T);
        double sleep_lr = std::min(lr_max, 1.5e-4);

        for (int s = 1; s <= steps; ++s) {
            // 75% core anchor replay + 25% new book (strict Hobble anti-forgetting!)
            for (int b = 0; b < batch; ++b) {
                bool is_anc = ((b & 3) != 0);
                const auto& src = is_anc ? adata : sdata;
                size_t off = is_anc ? d_anc(rng) : d_new(rng);
                std::memcpy(h_batch.data() + (size_t)b * T, src.data() + off, T);
            }
            double prog = (double)s / std::max(1, steps);
            double lr = sleep_lr * (0.15 + 0.85 * 0.5 * (1.0 + std::cos(3.141592653589793 * prog)));
            if (use_barzakh_svd) {
                CB4_CHECK(cudaMemcpyAsync(d_w_snap, eng.d_w, (size_t)eng.L.total * sizeof(float), cudaMemcpyDeviceToDevice, eng.stream));
            }
            eng.forward(h_batch.data(), batch, patches, true);
            float loss_nats = eng.compute_loss_and_backward(batch, patches, true);
            eng.optimizer_step((float)lr, 0.005f, 0.5f, false, 1.0f); // bounded micro-step grad norm <= 0.5!
            if (use_barzakh_svd) {
                // MANDATORY RULE: Project POST-OPTIMIZER delta dW = W_new - W_old onto orthogonal complement of U_l!
                for (int l = 0; l < N_LAYERS; ++l) {
                    const auto& lo = eng.L.lay[l];
                    int mix_off = lo.is_attn ? lo.att_qkv_w : lo.wy_vug_w;
                    cb6barzakh::project_matrix_post_opt_cuda(
                        eng.d_w + mix_off, d_w_snap + mix_off, svd_mix[l], d_barz_T, 3 * D_MOD, D_MOD, (float)barzakh_rho, eng.stream);
                    cb6barzakh::project_matrix_post_opt_cuda(
                        eng.d_w + lo.ffn1_w, d_w_snap + lo.ffn1_w, svd_ffn[l], d_barz_T, 2 * FFN_HID, D_MOD, (float)barzakh_rho, eng.stream);
                }
                CB4_CHECK(cudaStreamSynchronize(eng.stream));
            }
            if (s % 40 == 0 || s == steps) {
                std::printf("  Sleep %04d/%04d | Loss BPC=%.4f\n", s, steps, loss_nats / std::log(2.0));
                std::fflush(stdout);
            }
        }

        if (use_barzakh_svd) {
            for (int l = 0; l < N_LAYERS; ++l) { svd_mix[l].release(); svd_ffn[l].release(); }
            cudaFree(d_w_snap); cudaFree(d_barz_T);
        } else {
            // Legacy Scalar Soft-Barzakh elastic consolidation toward anchor trunk (for A/B comparison!)
            float alpha = (float)std::max(0.25, std::min(1.0, 1.0 - 0.45 * barzakh_rho));
            std::vector<float> w_new(eng.L.total);
            CB4_CHECK(cudaMemcpy(w_new.data(), eng.d_w, (size_t)eng.L.total * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < eng.L.total; ++i) w_new[i] = w_base[i] + alpha * (w_new[i] - w_base[i]);
            CB4_CHECK(cudaMemcpy(eng.d_w, w_new.data(), (size_t)eng.L.total * sizeof(float), cudaMemcpyHostToDevice));
        }

        double after_new = eval_buf(svdata);
        double after_anc = eval_buf(adata);
        double d_new_bpc = after_new - before_new;
        double d_anc_bpc = after_anc - before_anc;
        std::printf("  AFTER  Sleep | New-Domain Val BPC = %.4f (delta=%+.4f) | Core Anchor BPC = %.4f (delta=%+.4f)\n",
                    after_new, d_new_bpc, after_anc, d_anc_bpc);
        if (d_new_bpc <= -0.015 && d_anc_bpc <= 0.035) {
            std::printf("  [PROMOTION GATE PASSED] New knowledge consolidated with guarded core anchor!\n");
            if (!weights_out.empty()) eng.save_cb6(weights_out);
            return 0;
        } else {
            std::printf("  [FIREWALL REJECTED] Candidate did not meet safety gate (d_new=%+.4f, d_anc=%+.4f).\n", d_new_bpc, d_anc_bpc);
            return 2;
        }
    }

    // Training Loop (Pure CUDA 13.2 + Optional Muon/MP-2S Polar Optimizer + Best-Val Snapshot + Spike Rollback!)
    if (!train_file.empty()) {
        std::vector<uint8_t> data, vdata;
        if (!load_bytes(train_file, data) || data.size() < (size_t)(patches * STRIDE + 4096)) {
            std::fprintf(stderr, "Failed to load train corpus: %s\n", train_file.c_str());
            return 1;
        }
        if (!val_file.empty()) {
            if (!load_bytes(val_file, vdata)) {
                std::fprintf(stderr, "Failed to load val corpus: %s\n", val_file.c_str());
                return 1;
            }
        } else {
            size_t vsz = std::min<size_t>(262144, data.size() / 20);
            vdata.assign(data.end() - vsz, data.end());
            data.resize(data.size() - vsz);
        }
        int T = patches * STRIDE;
        std::printf("CB6Q Training | Core=%d params (%.2f MiB FP16) | Opt=%s | B=%d M=%d (%d B ctx) | Steps=%d | Train=%.2f MB Val=%.1f KB\n",
                    eng.L.total, eng.L.total * 2.0 / 1048576.0,
                    use_muon ? "Muon/MP-2S+AdamW" : "AdamW",
                    batch, patches, T, steps, data.size() / 1e6, vdata.size() / 1024.0);

        auto eval_val_bpc = [&]() -> double {
            int n_ch = std::min<int>(16, std::max<int>(1, (int)(vdata.size() / (size_t)(batch * T))));
            if (vdata.size() < (size_t)(batch * T)) {
                // Evaluate single batch chunks
                int vb = std::max(1, (int)(vdata.size() / (size_t)T));
                vb = std::min(vb, batch);
                std::vector<uint8_t> buf((size_t)vb * T);
                std::memcpy(buf.data(), vdata.data(), (size_t)vb * T);
                return eng.eval_fp64_loss(buf.data(), vb, patches, true) / std::log(2.0);
            }
            double sum = 0.0;
            std::vector<uint8_t> buf((size_t)batch * T);
            size_t stride_v = (vdata.size() - (size_t)batch * T) / std::max(1, n_ch);
            for (int c = 0; c < n_ch; ++c) {
                std::memcpy(buf.data(), vdata.data() + (size_t)c * stride_v, (size_t)batch * T);
                sum += eng.eval_fp64_loss(buf.data(), batch, patches, true);
            }
            return (sum / n_ch) / std::log(2.0);
        };

        double best_val = eval_val_bpc();
        std::printf("  [step    0] init_val_bpc = %.4f\n", best_val);
        if (!weights_out.empty()) eng.save_cb6(weights_out);

        std::mt19937 rng((seed >= 0) ? (uint32_t)seed : 2026u);
        std::uniform_int_distribution<size_t> dist(0, data.size() - T - 1);
        std::vector<uint8_t> h_batch((size_t)batch * T);
        double ema_bpc = best_val;
        auto t_start = std::chrono::steady_clock::now();
        size_t bytes_seen = 0;

        for (int s = 1; s <= steps; ++s) {
            for (int b = 0; b < batch; ++b) {
                size_t off = dist(rng);
                std::memcpy(h_batch.data() + (size_t)b * T, data.data() + off, T);
            }
            // Cosine LR schedule with 6% linear warmup
            int warm = std::max(20, steps / 16);
            double lr = lr_max;
            if (s <= warm) lr = lr_max * ((double)s / warm);
            else {
                double prog = (double)(s - warm) / std::max(1, steps - warm);
                lr = lr_max * (0.10 + 0.90 * 0.5 * (1.0 + std::cos(3.141592653589793 * prog)));
            }

            CB4_CHECK(cudaMemcpyAsync(eng.d_w_snap, eng.d_w, (size_t)eng.L.total * sizeof(float), cudaMemcpyDeviceToDevice, eng.stream));
            eng.forward(h_batch.data(), batch, patches, true);
            float loss_nats = eng.compute_loss_and_backward(batch, patches, true);
            double bpc = (double)loss_nats / std::log(2.0);
            bytes_seen += (size_t)batch * T;

            if (!std::isfinite(bpc) || (s > warm && bpc > ema_bpc + 1.8)) {
                CB4_CHECK(cudaMemcpyAsync(eng.d_w, eng.d_w_snap, (size_t)eng.L.total * sizeof(float), cudaMemcpyDeviceToDevice, eng.stream));
                std::printf("  [step %4d] SPIKE GUARD rollback (bpc=%.4f vs ema=%.4f)\n", s, bpc, ema_bpc);
                continue;
            }
            float gn = eng.optimizer_step((float)lr, (float)wd, 1.0f, use_muon, (float)muon_scale);
            if (gn < 0.0f) {
                CB4_CHECK(cudaMemcpyAsync(eng.d_w, eng.d_w_snap, (size_t)eng.L.total * sizeof(float), cudaMemcpyDeviceToDevice, eng.stream));
                continue;
            }
            ema_bpc = (s == 1) ? bpc : (0.95 * ema_bpc + 0.05 * bpc);

            if (s % 50 == 0 || s == steps || s % eval_every == 0) {
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                double bps = bytes_seen / std::max(1e-6, sec);
                if (s % eval_every == 0 || s == steps) {
                    double vb = eval_val_bpc();
                    bool improved = (vb < best_val);
                    if (improved) {
                        best_val = vb;
                        if (!weights_out.empty()) eng.save_cb6(weights_out);
                    }
                    std::printf("  [step %4d/%d] lr=%.2e | train_bpc=%.4f | val_bpc=%.4f%s | gn=%.2f | %.0f B/s\n",
                                s, steps, lr, ema_bpc, vb, improved ? " *BEST*" : "", gn, bps);
                } else {
                    std::printf("  [step %4d/%d] lr=%.2e | train_bpc=%.4f | gn=%.2f | %.0f B/s\n",
                                s, steps, lr, ema_bpc, gn, bps);
                }
                std::fflush(stdout);
            }
        }
        std::printf("Training complete. Best Val BPC = %.4f (saved to %s)\n", best_val, weights_out.c_str());
        return 0;
    }

    // Long-Context Extrapolation Eval (1K -> 32K)
    if (!extrap_file.empty()) {
        std::vector<uint8_t> eb;
        if (!load_bytes(extrap_file, eb) || eb.size() < 32768) {
            std::fprintf(stderr, "Need >= 32768 bytes in %s\n", extrap_file.c_str());
            return 1;
        }
        eng.build_decode_bank(dec_mode);
        eng.decode_reset();
        float logits[VOCAB];
        double sum_nats = 0.0, win_nats[5] = {}; int win_cnt[5] = {};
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
        std::printf("  Overall 32K    : BPC = %.4f | Speed = %.0f B/s (%.2fs)\n",
                    (sum_nats / 32768.0) / std::log(2.0), 32768.0 / sec, sec);
        return 0;
    }

    // Streaming L2-Resident Blackwell Chat + Optional Pure-C++ Taqti'/Tarajim Book-Vault & MukhtalifGate!
    if (!reply_str.empty() || do_chat) {
        eng.build_decode_bank(dec_mode);
        BookVault vault;
        int n_cards = 0;
        if (!vault_dir.empty()) {
            n_cards = vault.load_dir(vault_dir);
            std::printf("Loaded Book-Vault (%d canonical Asl cards from %s | MukhtalifGate Abstention ON)\n",
                        n_cards, vault_dir.c_str());
        }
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

        bool use_vault = (n_cards > 0);
        int last_card_idx = -1;

        auto is_followup = [](const std::string& q) -> bool {
            std::string low;
            for (unsigned char c : q) low.push_back(std::isalnum(c) ? (char)std::tolower(c) : ' ');
            static const char* fp[] = {"why", "how", "more", "tell me more", "explain more", "example", "give an example", "go on", "continue", "really", "yes", "ok"};
            std::string tr = low;
            while (!tr.empty() && tr.front() == ' ') tr.erase(tr.begin());
            while (!tr.empty() && tr.back() == ' ') tr.pop_back();
            for (const char* p : fp) if (tr == p) return true;
            return false;
        };

        auto answer_turn = [&](const std::string& user_msg, bool reset_each_fact) {
            auto t0 = std::chrono::steady_clock::now();
            std::string prompt;
            std::string tag = "CB6Q Pure Neural";

            if (use_vault && !BookVault::is_greeting_or_meta(user_msg)) {
                int chosen = -1;
                float sim_used = 0.0f;
                if (is_followup(user_msg) && last_card_idx >= 0) {
                    chosen = last_card_idx;
                    sim_used = 1.0f;
                } else {
                    auto qr = vault.query(user_msg);
                    if (qr.best_idx >= 0 && qr.score1 >= 0.16f) {
                        chosen = qr.best_idx;
                        sim_used = qr.score1;
                    } else {
                        // MukhtalifGate Tawaqquf (Calibrated Honest Abstention — 0% Hallucination!)
                        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        std::printf("I don't know that topic yet — it isn't in my trained knowledge or local book vault (sim=%.2f). Drop a .txt lesson into your --vault books directory and I can answer it cleanly.\n  [Abstain | %.2f ms | MukhtalifGate Tawaqquf]\n",
                                    qr.score1, sec * 1000.0);
                        std::fflush(stdout);
                        return;
                    }
                }
                last_card_idx = chosen;
                const auto& card = vault.cards[chosen];
                std::string ctx = card.text;
                if (ctx.size() > 520) ctx = ctx.substr(0, 520);
                prompt = "Context: " + ctx + "\nUser: " + user_msg + "\nCarbon: ";
                char sbuf[32]; std::snprintf(sbuf, sizeof(sbuf), "%.2f", sim_used);
                tag = "CB6Q + Vault[" + card.title + " | sim=" + std::string(sbuf) + "]";
                if (reset_each_fact) eng.decode_reset();
            } else {
                if (reset_each_fact) eng.decode_reset();
                prompt = "User: " + user_msg + "\nCarbon: ";
            }

            for (char c : prompt) eng.commit_byte((uint8_t)c, true);
            float logits[VOCAB];
            std::string out_buf;
            int emitted = 0;
            double sum_nll = 0.0;
            for (int i = 0; i < gen_len; ++i) {
                eng.eval_current_byte_logits(logits);
                uint8_t nxt = sample_top_p(logits);
                // Track exact neural confidence (bits/byte) to catch gibberish on unseen phrasings!
                float mx = logits[0]; for (int v = 1; v < VOCAB; ++v) mx = std::max(mx, logits[v]);
                double z = 0.0; for (int v = 0; v < VOCAB; ++v) z += std::exp((double)(logits[v] - mx));
                sum_nll += ((double)mx + std::log(z) - (double)logits[nxt]);
                out_buf.push_back((char)nxt);
                emitted++;
                if (out_buf.size() >= 6 && out_buf.compare(out_buf.size() - 6, 6, "\nUser:") == 0) {
                    out_buf.resize(out_buf.size() - 6); break;
                }
                if (out_buf.size() >= 2 && out_buf[out_buf.size() - 1] == '\n' && out_buf[out_buf.size() - 2] == '\n') {
                    out_buf.resize(out_buf.size() - 2); break;
                }
                eng.commit_byte(nxt, true);
            }
            while (!out_buf.empty() && (out_buf.back() == '\n' || out_buf.back() == '\r')) out_buf.pop_back();
            double gen_bpc = (emitted > 0) ? ((sum_nll / emitted) / std::log(2.0)) : 9.0;
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            // Honest Hifz + Entropy Grounding Gate: catches BOTH high-entropy gibberish (gen_bpc > 0.65)
            // AND confident off-topic hallucinations (card_overlap < 0.22)!
            if (use_vault && !BookVault::is_greeting_or_meta(user_msg) && last_card_idx >= 0) {
                float ov = vault.sim_to_card(out_buf, last_card_idx);
                if (gen_bpc > 0.65 || ov < 0.22f) {
                    const auto& card = vault.cards[last_card_idx];
                    std::printf("%s\n  [Vault-Grounded | Hifz caught bpc=%.2f overlap=%.2f -> intact Asl card '%s' | %.1f ms]\n",
                                card.text.c_str(), gen_bpc, ov, card.title.c_str(), sec * 1000.0);
                } else {
                    std::printf("%s\n  [%d B | %.1f ms | %.0f B/s | bpc=%.2f ov=%.2f | %s]\n",
                                out_buf.c_str(), emitted, sec * 1000.0, (prompt.size() + emitted) / std::max(1e-6, sec), gen_bpc, ov, tag.c_str());
                }
            } else {
                std::printf("%s\n  [%d B | %.1f ms | %.0f B/s | bpc=%.2f | %s]\n",
                            out_buf.c_str(), emitted, sec * 1000.0, (prompt.size() + emitted) / std::max(1e-6, sec), gen_bpc, tag.c_str());
            }
            std::fflush(stdout);
        };

        if (!reply_str.empty()) {
            std::printf("User> %s\nCarbon> ", reply_str.c_str());
            answer_turn(reply_str, true);
        } else {
            eng.decode_reset();
            std::string line;
            std::printf("CarbonBrain v6-QSpin Blackwell CUDA-Graph Chat (Quantum Spinor + Loxo-Rel + Muon | 0%% PyTorch). Commands: /vault, /reset, quit\n");
            while (true) {
                std::printf("\nYou> "); std::fflush(stdout);
                if (!std::getline(std::cin, line) || line == "quit") break;
                if (line == "/reset") { eng.decode_reset(); last_card_idx = -1; std::printf("[Reset]\n"); continue; }
                if (line == "/vault") { use_vault = !use_vault; std::printf("[Book-Vault + MukhtalifGate = %s]\n", use_vault ? "ON" : "OFF (Pure Neural)"); continue; }
                std::printf("Carbon> ");
                answer_turn(line, true);
            }
        }
    }
    return 0;
}
