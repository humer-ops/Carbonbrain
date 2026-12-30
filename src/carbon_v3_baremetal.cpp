// =============================================================================
// CarbonBrain v3 — Bare-Metal C++20 AVX-VNNI Hybrid Engine ("CBV3")
// Zero Python | Zero PyTorch | Zero Tokenizer | Zero LayerNorm | Zero RoPE!
//
// Runs our full 12.4M Hybrid Spinformer on 1 CPU core:
//   - 6 x O(1) Chunked-WY Householder Glial blocks (fixed L2 memory slate)
//   - 2 x Haar-Calibrated Passive e-Loxo-Rel Lookup layers (tiny 2-layer KV cache)
//   - Fused Zero-sqrt Conformal Spin*(D,1) Mobius Spinor Loop + Adaptive-K Tension!
//   - Gauss-Markov Q8_0 weights + MAP_SHARED zero-copy mmap!
//
// Compile:
//   g++ -O3 -std=c++20 -march=native -mavxvnni -ffast-math -Wall -Wextra src/carbon_v3_baremetal.cpp -o src/carbon_v3
// =============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static constexpr uint32_t MAGIC_V3_Q8GM = 0x43425633u; // "CBV3"
static constexpr int MAX_LOXO_CTX = 2048;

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

struct MatView {
    int rows = 0, cols = 0;
    const int8_t* q8 = nullptr;
    const float* scale = nullptr;
    const int32_t* sum_q = nullptr;
};

struct LayerView {
    bool is_loxo = false;
    // WY fields
    MatView w_conv, w_u, w_j, w_q, w_out, w_gate;
    const float* b_conv = nullptr;
    const float* w_b = nullptr;
    const float* b_b = nullptr;
    const float* g_h = nullptr;
    // Loxo-Rel fields
    MatView l_wq, l_wk, l_wv, l_wout, l_wgate;
    const float* l_wdec = nullptr;
    const float* l_bdec = nullptr;
    const float* l_eps = nullptr;
    const float* l_beta = nullptr;
    const float* l_freqs = nullptr;
    int loxo_idx = -1;
};

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

static inline float dot_avx2(const float* __restrict__ a, const float* __restrict__ b, int n) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float res = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

static inline float quantize_act_u8(const float* __restrict__ x, uint8_t* __restrict__ u8_out, int n) {
    __m256 vmax = _mm256_setzero_ps();
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (int i = 0; i + 8 <= n; i += 8) vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(x + i), abs_mask));
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vmax);
    float amax = std::max({tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7], 1e-8f});
    float s_x = amax * (1.0f / 127.0f);
    const __m256 vinv = _mm256_set1_ps(127.0f / amax);
    const __m256 v128 = _mm256_set1_ps(128.0f), vmin = _mm256_set1_ps(1.0f), vmax_u = _mm256_set1_ps(255.0f);
    for (int i = 0; i + 8 <= n; i += 8) {
        __m256 q = _mm256_add_ps(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv),
                                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), v128);
        q = _mm256_min_ps(vmax_u, _mm256_max_ps(vmin, q));
        __m256i qi = _mm256_cvtps_epi32(q);
        alignas(32) int32_t qbuf[8];
        _mm256_store_si256((__m256i*)qbuf, qi);
        for (int k = 0; k < 8; ++k) u8_out[i + k] = static_cast<uint8_t>(qbuf[k]);
    }
    return s_x;
}

static inline void matvec_q8(
    float* __restrict__ out, const MatView& W, const uint8_t* __restrict__ x_u8,
    float s_x, int row_start = 0, int row_count = -1, const float* __restrict__ bias = nullptr)
{
    const int R = (row_count < 0) ? W.rows : row_count;
    const int C = W.cols;
    for (int r = 0; r < R; ++r) {
        const int gr = row_start + r;
        const int8_t* wrow = W.q8 + static_cast<size_t>(gr) * C;
        __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
#if defined(__AVXVNNI__)
        int c = 0;
        for (; c + 64 <= C; c += 64) {
            acc0 = _mm256_dpbusd_epi32(acc0, _mm256_loadu_si256((const __m256i*)(x_u8 + c)),
                                             _mm256_loadu_si256((const __m256i*)(wrow + c)));
            acc1 = _mm256_dpbusd_epi32(acc1, _mm256_loadu_si256((const __m256i*)(x_u8 + c + 32)),
                                             _mm256_loadu_si256((const __m256i*)(wrow + c + 32)));
        }
        for (; c + 32 <= C; c += 32) {
            acc0 = _mm256_dpbusd_epi32(acc0, _mm256_loadu_si256((const __m256i*)(x_u8 + c)),
                                             _mm256_loadu_si256((const __m256i*)(wrow + c)));
        }
        int32_t dot = hsum256_epi32(_mm256_add_epi32(acc0, acc1));
#else
        const __m256i ones = _mm256_set1_epi16(1);
        for (int c = 0; c + 32 <= C; c += 32) {
            __m256i p16 = _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(x_u8 + c)),
                                               _mm256_loadu_si256((const __m256i*)(wrow + c)));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p16, ones));
        }
        int32_t dot = hsum256_epi32(acc0);
#endif
        float val = static_cast<float>(dot - 128 * W.sum_q[gr]) * (s_x * W.scale[gr]);
        if (bias) val += bias[gr];
        out[r] = val;
    }
}

static inline void smooth_unit_ball_inplace(float* __restrict__ x, int n) {
    float inv = 1.0f / std::sqrt(dot_avx2(x, x, n) + 1.0f);
    __m256 vinv = _mm256_set1_ps(inv);
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv));
    for (; i < n; ++i) x[i] *= inv;
}

static inline void l2_normalize_inplace(float* __restrict__ x, int n) {
    float inv = 1.0f / std::max(std::sqrt(dot_avx2(x, x, n)), 1e-6f);
    __m256 vinv = _mm256_set1_ps(inv);
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv));
    for (; i < n; ++i) x[i] *= inv;
}

static inline float fast_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float fast_softplus(float x) { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }

// Fused Zero-sqrt Mobius boost on S^{D-1}
static inline void mobius_hypersphere_inplace(float* __restrict__ q, const float* __restrict__ F, int n, float dt) {
    float fn2 = dot_avx2(F, F, n);
    float qf = dot_avx2(q, F, n);
    float k = dt / (1.0f + dt * dt * fn2);
    float an2 = k * k * fn2;
    float qa = k * qf;
    float inv_den = 1.0f / std::max(1.0f + 2.0f * qa + an2, 1e-6f);
    float cq = (1.0f - an2) * inv_den;
    float cf = 2.0f * (1.0f + qa) * k * inv_den;
    __m256 vcq = _mm256_set1_ps(cq), vcf = _mm256_set1_ps(cf);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(q + i, _mm256_fmadd_ps(vcf, _mm256_loadu_ps(F + i), _mm256_mul_ps(vcq, _mm256_loadu_ps(q + i))));
    }
    for (; i < n; ++i) q[i] = cq * q[i] + cf * F[i];
}

struct CarbonBrainV3Engine {
    int fd = -1;
    void* map_ptr = nullptr;
    size_t map_size = 0;
    FileHeaderV3 hdr{};
    int vocab = 256, c_spin = 0, d_model = 0, n_layers = 0, n_heads = 0, d_mem = 0, hd_mem = 0, d_h = 0;
    int n_wy = 0, n_loxo = 0;

    const float* emb = nullptr;
    const float* J_sym = nullptr;
    std::vector<LayerView> layers;
    MatView head_w;
    const float* head_b = nullptr;

    // O(1) WY state
    std::vector<float> conv_hist, A_state;
    std::vector<int> conv_pos, wy_map;

    // Tiny 2-layer Loxo-Rel rolling KV cache
    int seq_pos = 0;
    std::vector<float> K_cache, V_cache, cum_decay; // [n_loxo * MAX_LOXO_CTX * d_model], [n_loxo * n_heads * MAX_LOXO_CTX]
    std::vector<float> attn_scores;

    // Reusable scratch
    std::vector<float> h, xc, tap_vec, conv_out, u_all, j_all, q_all, r_all, out_r, gate_raw;
    std::vector<float> v_old, delta, r_raw, q_loxo, k_loxo, v_loxo, attn_out;
    std::vector<float> px, py, pz, qx, qy, qz, nqx, nqy, nqz, q_flat;
    std::vector<uint8_t> act_u8;

    size_t wy_state_bytes() const { return (conv_hist.size() + A_state.size()) * sizeof(float); }
    size_t kv_cap_bytes() const { return (K_cache.size() + V_cache.size() + cum_decay.size()) * sizeof(float); }

    bool load_mmap(const std::string& path) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { perror("open"); return false; }
        struct stat st{};
        if (fstat(fd, &st) != 0) { perror("fstat"); close(fd); return false; }
        map_size = static_cast<size_t>(st.st_size);
        map_ptr = mmap(nullptr, map_size, PROT_READ, MAP_SHARED, fd, 0);
        if (map_ptr == MAP_FAILED) { perror("mmap"); close(fd); return false; }
        madvise(map_ptr, map_size, MADV_WILLNEED);

        const uint8_t* base = static_cast<const uint8_t*>(map_ptr);
        size_t off = 0;
        auto align64 = [&]() { off = (off + 63u) & ~size_t(63u); };
        auto read_f32 = [&](size_t count) -> const float* {
            align64();
            const float* p = reinterpret_cast<const float*>(base + off);
            off += count * sizeof(float);
            return p;
        };
        auto read_q8 = [&](int R, int C) -> MatView {
            MatView m; m.rows = R; m.cols = C;
            align64(); m.q8 = reinterpret_cast<const int8_t*>(base + off); off += static_cast<size_t>(R) * C;
            align64(); m.scale = reinterpret_cast<const float*>(base + off); off += static_cast<size_t>(R) * sizeof(float);
            align64(); m.sum_q = reinterpret_cast<const int32_t*>(base + off); off += static_cast<size_t>(R) * sizeof(int32_t);
            return m;
        };

        std::memcpy(&hdr, base, sizeof(FileHeaderV3));
        off = sizeof(FileHeaderV3);
        align64();
        if (hdr.magic != MAGIC_V3_Q8GM) { std::fprintf(stderr, "Bad CBV3 magic 0x%x\n", hdr.magic); return false; }

        vocab = hdr.vocab; c_spin = hdr.c_spin; d_model = hdr.d_model;
        n_layers = hdr.n_layers; n_heads = hdr.n_heads; d_mem = hdr.d_mem;
        hd_mem = n_heads * d_mem; d_h = d_model / n_heads;

        emb = read_f32(static_cast<size_t>(vocab) * d_model);
        J_sym = read_f32(static_cast<size_t>(c_spin) * c_spin);
        layers.resize(n_layers);
        wy_map.assign(n_layers, -1);
        n_wy = 0; n_loxo = 0;

        for (int i = 0; i < n_layers; ++i) {
            bool is_l = ((hdr.loxo_mask >> i) & 1u) != 0;
            layers[i].is_loxo = is_l;
            if (!is_l) {
                wy_map[i] = n_wy++;
                layers[i].w_conv = read_q8(d_model, d_model);
                layers[i].b_conv = read_f32(d_model);
                layers[i].w_u    = read_q8(hd_mem, d_model);
                layers[i].w_j    = read_q8(hd_mem, d_model);
                layers[i].w_q    = read_q8(hd_mem, d_model);
                layers[i].w_b    = read_f32(static_cast<size_t>(n_heads) * d_model);
                layers[i].b_b    = read_f32(n_heads);
                layers[i].g_h    = read_f32(n_heads);
                layers[i].w_out  = read_q8(d_model, hd_mem);
                layers[i].w_gate = read_q8(d_model, d_model);
            } else {
                layers[i].loxo_idx = n_loxo++;
                layers[i].l_wq    = read_q8(d_model, d_model);
                layers[i].l_wk    = read_q8(d_model, d_model);
                layers[i].l_wv    = read_q8(d_model, d_model);
                layers[i].l_wdec  = read_f32(static_cast<size_t>(n_heads) * d_model);
                layers[i].l_bdec  = read_f32(n_heads);
                layers[i].l_eps   = read_f32(n_heads);
                layers[i].l_beta  = read_f32(n_heads);
                layers[i].l_freqs = read_f32(d_h / 2);
                layers[i].l_wout  = read_q8(d_model, d_model);
                layers[i].l_wgate = read_q8(d_model, d_model);
            }
        }
        head_w = read_q8(vocab, d_model);
        head_b = read_f32(vocab);

        conv_hist.assign(static_cast<size_t>(n_wy) * 4 * d_model, 0.0f);
        A_state.assign(static_cast<size_t>(n_wy) * n_heads * d_mem * d_mem, 0.0f);
        conv_pos.assign(n_wy, 0);

        K_cache.assign(static_cast<size_t>(n_loxo) * MAX_LOXO_CTX * d_model, 0.0f);
        V_cache.assign(static_cast<size_t>(n_loxo) * MAX_LOXO_CTX * d_model, 0.0f);
        cum_decay.assign(static_cast<size_t>(n_loxo) * n_heads * MAX_LOXO_CTX, 0.0f);
        attn_scores.resize(MAX_LOXO_CTX);

        h.resize(d_model); xc.resize(d_model); tap_vec.resize(d_model); conv_out.resize(d_model);
        u_all.resize(hd_mem); j_all.resize(hd_mem); q_all.resize(hd_mem); r_all.resize(hd_mem);
        out_r.resize(d_model); gate_raw.resize(d_model);
        v_old.resize(d_mem); delta.resize(d_mem); r_raw.resize(d_mem);
        q_loxo.resize(d_model); k_loxo.resize(d_model); v_loxo.resize(d_model); attn_out.resize(d_model);
        px.resize(c_spin); py.resize(c_spin); pz.resize(c_spin);
        qx.resize(c_spin); qy.resize(c_spin); qz.resize(c_spin);
        nqx.resize(c_spin); nqy.resize(c_spin); nqz.resize(c_spin);
        q_flat.resize(d_model);
        act_u8.resize(std::max(d_model, hd_mem));
        return true;
    }

    ~CarbonBrainV3Engine() {
        if (map_ptr && map_ptr != MAP_FAILED) munmap(map_ptr, map_size);
        if (fd >= 0) close(fd);
    }

    void reset_state() {
        std::fill(conv_hist.begin(), conv_hist.end(), 0.0f);
        std::fill(A_state.begin(), A_state.end(), 0.0f);
        std::fill(conv_pos.begin(), conv_pos.end(), 0);
        std::fill(cum_decay.begin(), cum_decay.end(), 0.0f);
        seq_pos = 0;
    }

    float step_byte(uint8_t byte_in, float* __restrict__ logits_out, int k_ticks = 4, bool adaptive_k = false) {
        std::memcpy(h.data(), emb + static_cast<size_t>(byte_in) * d_model, d_model * sizeof(float));
        const int grp_ch = d_model / 4;
        const int cur_pos = seq_pos;
        const int slot = cur_pos % MAX_LOXO_CTX;
        const int valid_len = std::min(cur_pos + 1, MAX_LOXO_CTX);

        for (int li = 0; li < n_layers; ++li) {
            const LayerView& L = layers[li];
            if (!L.is_loxo) {
                int b = wy_map[li];
                float* b_hist = conv_hist.data() + static_cast<size_t>(b) * 4 * d_model;
                int cur = conv_pos[b];
                std::memcpy(b_hist + static_cast<size_t>(cur) * d_model, h.data(), d_model * sizeof(float));
                int t0 = (cur + 1) & 3, t1 = (cur + 2) & 3, t2 = (cur + 3) & 3, t3 = cur;
                conv_pos[b] = (cur + 1) & 3;

                for (int g = 0; g < 4; ++g) {
                    const int go = g * grp_ch;
                    std::memcpy(tap_vec.data() + 0 * grp_ch, b_hist + static_cast<size_t>(t0) * d_model + go, grp_ch * sizeof(float));
                    std::memcpy(tap_vec.data() + 1 * grp_ch, b_hist + static_cast<size_t>(t1) * d_model + go, grp_ch * sizeof(float));
                    std::memcpy(tap_vec.data() + 2 * grp_ch, b_hist + static_cast<size_t>(t2) * d_model + go, grp_ch * sizeof(float));
                    std::memcpy(tap_vec.data() + 3 * grp_ch, b_hist + static_cast<size_t>(t3) * d_model + go, grp_ch * sizeof(float));
                    float sx = quantize_act_u8(tap_vec.data(), act_u8.data(), d_model);
                    matvec_q8(conv_out.data() + go, L.w_conv, act_u8.data(), sx, go, grp_ch, L.b_conv);
                }
                for (int i = 0; i < d_model; ++i) xc[i] = h[i] + conv_out[i];
                smooth_unit_ball_inplace(xc.data(), d_model);

                float sx = quantize_act_u8(xc.data(), act_u8.data(), d_model);
                matvec_q8(u_all.data(), L.w_u, act_u8.data(), sx);
                matvec_q8(j_all.data(), L.w_j, act_u8.data(), sx);
                matvec_q8(q_all.data(), L.w_q, act_u8.data(), sx);
                matvec_q8(gate_raw.data(), L.w_gate, act_u8.data(), sx);

                for (int hd = 0; hd < n_heads; ++hd) {
                    float* uh = u_all.data() + hd * d_mem;
                    float* jh = j_all.data() + hd * d_mem;
                    float* qh = q_all.data() + hd * d_mem;
                    float* rh = r_all.data() + hd * d_mem;
                    l2_normalize_inplace(uh, d_mem);
                    smooth_unit_ball_inplace(jh, d_mem);
                    l2_normalize_inplace(qh, d_mem);
                    float beta = fast_sigmoid(dot_avx2(L.w_b + static_cast<size_t>(hd) * d_model, xc.data(), d_model) + L.b_b[hd]);
                    float gamma = L.g_h[hd];
                    float* A = A_state.data() + (static_cast<size_t>(b) * n_heads + hd) * d_mem * d_mem;

                    std::fill(v_old.begin(), v_old.end(), 0.0f);
                    for (int r = 0; r < d_mem; ++r) {
                        __m256 ur = _mm256_set1_ps(uh[r]);
                        const float* Arow = A + r * d_mem;
                        for (int c = 0; c < d_mem; c += 8) {
                            _mm256_storeu_ps(v_old.data() + c, _mm256_fmadd_ps(ur, _mm256_loadu_ps(Arow + c), _mm256_loadu_ps(v_old.data() + c)));
                        }
                    }
                    __m256 vbeta = _mm256_set1_ps(beta), vgam = _mm256_set1_ps(gamma);
                    for (int c = 0; c < d_mem; c += 8) {
                        __m256 dj = _mm256_fnmadd_ps(vgam, _mm256_loadu_ps(v_old.data() + c), _mm256_loadu_ps(jh + c));
                        _mm256_storeu_ps(delta.data() + c, _mm256_mul_ps(vbeta, dj));
                    }
                    std::fill(r_raw.begin(), r_raw.end(), 0.0f);
                    for (int r = 0; r < d_mem; ++r) {
                        __m256 ur = _mm256_set1_ps(uh[r]), qr = _mm256_set1_ps(qh[r]);
                        float* Arow = A + r * d_mem;
                        for (int c = 0; c < d_mem; c += 8) {
                            __m256 ac = _mm256_fmadd_ps(ur, _mm256_loadu_ps(delta.data() + c), _mm256_mul_ps(vgam, _mm256_loadu_ps(Arow + c)));
                            _mm256_storeu_ps(Arow + c, ac);
                            _mm256_storeu_ps(r_raw.data() + c, _mm256_fmadd_ps(qr, ac, _mm256_loadu_ps(r_raw.data() + c)));
                        }
                    }
                    smooth_unit_ball_inplace(r_raw.data(), d_mem);
                    std::memcpy(rh, r_raw.data(), d_mem * sizeof(float));
                }
                float sr = quantize_act_u8(r_all.data(), act_u8.data(), hd_mem);
                matvec_q8(out_r.data(), L.w_out, act_u8.data(), sr);
                for (int i = 0; i < d_model; ++i) h[i] += out_r[i] * fast_sigmoid(gate_raw[i]);
                smooth_unit_ball_inplace(h.data(), d_model);
            } else {
                // Global Haar-Calibrated Passive e-Loxo-Rel Lookup Layer!
                float sx = quantize_act_u8(h.data(), act_u8.data(), d_model);
                matvec_q8(q_loxo.data(), L.l_wq, act_u8.data(), sx);
                matvec_q8(k_loxo.data(), L.l_wk, act_u8.data(), sx);
                matvec_q8(v_loxo.data(), L.l_wv, act_u8.data(), sx);
                matvec_q8(gate_raw.data(), L.l_wgate, act_u8.data(), sx);

                l2_normalize_inplace(q_loxo.data(), d_model);
                l2_normalize_inplace(k_loxo.data(), d_model);
                smooth_unit_ball_inplace(v_loxo.data(), d_model);

                // Rotate damped loxodromic heads (hd >= n_heads/2); keep global needle heads unrotated!
                const int half_h = n_heads / 2;
                const int half_dh = d_h / 2;
                for (int hd = half_h; hd < n_heads; ++hd) {
                    float* qh = q_loxo.data() + hd * d_h;
                    float* kh = k_loxo.data() + hd * d_h;
                    for (int j = 0; j < half_dh; ++j) {
                        float ang = static_cast<float>(cur_pos) * L.l_freqs[j];
                        float c = std::cos(ang), s = std::sin(ang);
                        float q0 = qh[2*j], q1 = qh[2*j+1];
                        qh[2*j] = q0 * c - q1 * s; qh[2*j+1] = q0 * s + q1 * c;
                        float k0 = kh[2*j], k1 = kh[2*j+1];
                        kh[2*j] = k0 * c - k1 * s; kh[2*j+1] = k0 * s + k1 * c;
                    }
                }

                // Store K, V in rolling cache slot
                float* K_base = K_cache.data() + static_cast<size_t>(L.loxo_idx) * MAX_LOXO_CTX * d_model;
                float* V_base = V_cache.data() + static_cast<size_t>(L.loxo_idx) * MAX_LOXO_CTX * d_model;
                std::memcpy(K_base + static_cast<size_t>(slot) * d_model, k_loxo.data(), d_model * sizeof(float));
                std::memcpy(V_base + static_cast<size_t>(slot) * d_model, v_loxo.data(), d_model * sizeof(float));

                for (int hd = 0; hd < n_heads; ++hd) {
                    float* cum_h = cum_decay.data() + (static_cast<size_t>(L.loxo_idx) * n_heads + hd) * MAX_LOXO_CTX;
                    float kg = fast_softplus(dot_avx2(L.l_wdec + static_cast<size_t>(hd) * d_model, h.data(), d_model) + L.l_bdec[hd]) * 0.05f;
                    float sd = std::min(0.5f, L.l_eps[hd] + kg);
                    if (hd < half_h) sd *= 0.02f;
                    float prev_c = (cur_pos == 0) ? 0.0f : cum_h[(cur_pos - 1) % MAX_LOXO_CTX];
                    float cur_c = prev_c + sd;
                    cum_h[slot] = cur_c;

                    const float* qh = q_loxo.data() + hd * d_h;
                    float beta = L.l_beta[hd];
                    float max_sc = -1e30f;
                    int start_t = cur_pos - valid_len + 1;
                    for (int k = 0; k < valid_len; ++k) {
                        int s_slot = (start_t + k) % MAX_LOXO_CTX;
                        const float* ks = K_base + static_cast<size_t>(s_slot) * d_model + hd * d_h;
                        float sc = dot_avx2(qh, ks, d_h) * beta - (cur_c - cum_h[s_slot]);
                        attn_scores[k] = sc;
                        if (sc > max_sc) max_sc = sc;
                    }
                    float sum_e = 0.0f;
                    for (int k = 0; k < valid_len; ++k) {
                        float e = std::exp(attn_scores[k] - max_sc);
                        attn_scores[k] = e;
                        sum_e += e;
                    }
                    float inv_sum = 1.0f / std::max(sum_e, 1e-12f);
                    float* oh = attn_out.data() + hd * d_h;
                    std::memset(oh, 0, d_h * sizeof(float));
                    for (int k = 0; k < valid_len; ++k) {
                        float w = attn_scores[k] * inv_sum;
                        if (w < 1e-7f) continue;
                        int s_slot = (start_t + k) % MAX_LOXO_CTX;
                        const float* vs = V_base + static_cast<size_t>(s_slot) * d_model + hd * d_h;
                        __m256 vw = _mm256_set1_ps(w);
                        int c = 0;
                        for (; c + 8 <= d_h; c += 8) {
                            _mm256_storeu_ps(oh + c, _mm256_fmadd_ps(vw, _mm256_loadu_ps(vs + c), _mm256_loadu_ps(oh + c)));
                        }
                        for (; c < d_h; ++c) oh[c] += w * vs[c];
                    }
                }

                float so = quantize_act_u8(attn_out.data(), act_u8.data(), d_model);
                matvec_q8(out_r.data(), L.l_wout, act_u8.data(), so);
                for (int i = 0; i < d_model; ++i) out_r[i] = (out_r[i] * fast_sigmoid(gate_raw[i])) * 3.0f;
                l2_normalize_inplace(h.data(), d_model);
                mobius_hypersphere_inplace(h.data(), out_r.data(), d_model, 0.55f);
            }
        }
        seq_pos++;

        // Open-Top Fused Zero-sqrt Conformal Mobius Spinor Loop (+ Adaptive-K early exit!)
        for (int c = 0; c < c_spin; ++c) {
            px[c] = h[c*3 + 0]; py[c] = h[c*3 + 1]; pz[c] = h[c*3 + 2];
            float tx = px[c] + 0.02f, ty = py[c] + 0.02f, tz = pz[c] + 0.02f;
            float inv = 1.0f / std::max(std::sqrt(tx*tx + ty*ty + tz*tz), 1e-6f);
            qx[c] = tx * inv; qy[c] = ty * inv; qz[c] = tz * inv;
        }
        const float dt_m = 0.45f * hdr.alpha_val;
        const float om_m = -0.35f * hdr.gamma_val;
        float tension = 0.0f;
        for (int tick = 0; tick < k_ticks; ++tick) {
            float tens_acc = 0.0f;
            for (int o = 0; o < c_spin; ++o) {
                const float* jrow = J_sym + static_cast<size_t>(o) * c_spin;
                float hx = 0.80f * px[o] + dot_avx2(jrow, qx.data(), c_spin);
                float hy = 0.80f * py[o] + dot_avx2(jrow, qy.data(), c_spin);
                float hz = 0.80f * pz[o] + dot_avx2(jrow, qz.data(), c_spin);
                float sx = qx[o], sy = qy[o], sz = qz[o];
                // Step 1: Coherent tangent precession (q x h_eff), zero sqrt!
                float prx = sy*hz - sz*hy, pry = sz*hx - sx*hz, prz = sx*hy - sy*hx;
                float dot_qp = sx*prx + sy*pry + sz*prz;
                float vx = prx - dot_qp*sx, vy = pry - dot_qp*sy, vz = prz - dot_qp*sz;
                float vn2 = vx*vx + vy*vy + vz*vz;
                float uk = om_m / (1.0f + vn2);
                float ux = uk*vx, uy = uk*vy, uz = uk*vz;
                float r2 = ux*ux + uy*uy + uz*uz;
                float inv_r = 1.0f / (1.0f + r2);
                float mx = ((1.0f - r2)*sx + 2.0f*ux) * inv_r;
                float my = ((1.0f - r2)*sy + 2.0f*uy) * inv_r;
                float mz = ((1.0f - r2)*sz + 2.0f*uz) * inv_r;
                // Step 2: Zero-sqrt Mobius boost toward F = 2.5 * h_eff
                float fx = 2.5f*hx, fy = 2.5f*hy, fz = 2.5f*hz;
                float fn2 = fx*fx + fy*fy + fz*fz;
                float ak = dt_m / (1.0f + dt_m*dt_m*fn2);
                float ax = ak*fx, ay = ak*fy, az = ak*fz;
                float an2 = ax*ax + ay*ay + az*az;
                float ma = mx*ax + my*ay + mz*az;
                float inv_d = 1.0f / std::max(1.0f + 2.0f*ma + an2, 1e-6f);
                float nx = ((1.0f - an2)*mx + 2.0f*(1.0f + ma)*ax) * inv_d;
                float ny = ((1.0f - an2)*my + 2.0f*(1.0f + ma)*ay) * inv_d;
                float nz = ((1.0f - an2)*mz + 2.0f*(1.0f + ma)*az) * inv_d;
                nqx[o] = nx; nqy[o] = ny; nqz[o] = nz;
                float dx = nx - sx, dy = ny - sy, dz = nz - sz;
                tens_acc += dx*dx + dy*dy + dz*dz;
            }
            qx.swap(nqx); qy.swap(nqy); qz.swap(nqz);
            tension = tens_acc / static_cast<float>(d_model);
            if (adaptive_k && tick >= 1 && tension < 0.0020f) break;
        }

        for (int c = 0; c < c_spin; ++c) {
            q_flat[c*3 + 0] = qx[c]; q_flat[c*3 + 1] = qy[c]; q_flat[c*3 + 2] = qz[c];
        }
        float sq = quantize_act_u8(q_flat.data(), act_u8.data(), d_model);
        matvec_q8(logits_out, head_w, act_u8.data(), sq, 0, vocab, head_b);
        return tension;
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
        std::printf("Usage: %s <model_v3.bin> [--verify <parity.bin> | --bench | --chat [temp]]\n", argv[0]);
        return 1;
    }
    auto t0 = std::chrono::steady_clock::now();
    CarbonBrainV3Engine eng;
    if (!eng.load_mmap(argv[1])) return 1;
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::printf("==========================================================================\n");
    std::printf("Bare-Metal C++20 CarbonBrain v3 | d=%d L=%d (%d WY + %d Loxo-Rel) | Q8_0 AVX-VNNI\n",
                eng.d_model, eng.n_layers, eng.n_wy, eng.n_loxo);
    std::printf("Mapped %.2f MB in %.3f ms (MAP_SHARED) | WY State=%.1f KB | 2L KV Cap=%.1f MB\n",
                eng.map_size / (1024.0 * 1024.0), load_ms, eng.wy_state_bytes() / 1024.0, eng.kv_cap_bytes() / (1024.0 * 1024.0));
    std::printf("==========================================================================\n");

    std::string mode = argv[2];
    float logits[256];
    if (mode == "--verify" && argc >= 4) {
        std::ifstream pf(argv[3], std::ios::binary);
        uint32_t plen = 0, glen = 0; float pt_tens = 0.0f;
        pf.read((char*)&plen, 4); pf.read((char*)&glen, 4); pf.read((char*)&pt_tens, 4);
        std::vector<uint8_t> prompt(plen), pt_greedy(glen);
        float pt_logits[256];
        pf.read((char*)prompt.data(), plen);
        pf.read((char*)pt_greedy.data(), glen);
        pf.read((char*)pt_logits, sizeof(pt_logits));
        eng.reset_state();
        float tens = 0.0f;
        for (uint8_t b : prompt) tens = eng.step_byte(b, logits, 4, false);
        float dot = 0, na = 0, nb = 0;
        for (int i = 0; i < 256; ++i) { dot += logits[i]*pt_logits[i]; na += logits[i]*logits[i]; nb += pt_logits[i]*pt_logits[i]; }
        int cur = argmax256(logits), matches = 0;
        std::string out;
        for (uint32_t i = 0; i < glen; ++i) {
            if (cur == pt_greedy[i]) matches++;
            out.push_back((char)cur);
            eng.step_byte((uint8_t)cur, logits, 4, false);
            cur = argmax256(logits);
        }
        std::printf("  Cosine Sim vs PyTorch FP32 : %.7f\n", dot / (std::sqrt(na*nb) + 1e-12f));
        std::printf("  Spinor Tension (C++ vs PT) : %.6f vs %.6f\n", tens, pt_tens);
        std::printf("  Greedy Match               : %d / %u bytes\n", matches, glen);
    } else if (mode == "--bench") {
        std::string p = "User: What is 14 + 23?\nCarbon: ";
        eng.reset_state();
        for (char c : p) eng.step_byte((uint8_t)c, logits, 4, false);
        auto b0 = std::chrono::steady_clock::now();
        int cur = argmax256(logits);
        for (int i = 0; i < 250; ++i) { eng.step_byte((uint8_t)cur, logits, 4, true); cur = argmax256(logits); }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - b0).count();
        std::printf("  Generate 250 B (Adaptive-K): %.2f ms -> %.1f B/s (~%.0f words/sec on 1 CPU core!)\n",
                    dt * 1000.0, 250.0 / dt, (250.0 / dt) / 5.0);
    } else if (mode == "--chat") {
        float temp = (argc >= 4) ? std::stof(argv[3]) : 0.30f;
        std::mt19937 rng(42);
        std::string line;
        std::printf("Talk to CarbonBrain v3! (0%% PyTorch | temp=%.2f | commands: /reset /temp <v> /quit)\n", temp);
        while (true) {
            std::printf("\nYou> ");
            std::fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (line == "/quit") break;
            if (line == "/reset") { eng.reset_state(); std::printf("[Memory cleared]\n"); continue; }
            if (line.rfind("/temp ", 0) == 0) { temp = std::stof(line.substr(6)); std::printf("[temp=%.2f]\n", temp); continue; }
            if (line.empty()) continue;

            std::string turn = "User: " + line + "\nCarbon: ";
            auto g0 = std::chrono::steady_clock::now();
            float tens = 0.0f;
            for (unsigned char c : turn) tens = eng.step_byte(c, logits, 4, false);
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
                if (nxt == 4) { eng.step_byte(4, logits, 4, false); stopped_eot = true; break; }
                reply.push_back((char)nxt); n_gen++;
                if (reply.size() >= 6 && reply.compare(reply.size() - 6, 6, "\nUser:") == 0) { reply.resize(reply.size() - 6); break; }
                tens = eng.step_byte((uint8_t)nxt, logits, 4, true);
                mean_t += tens;
            }
            eng.step_byte('\n', logits, 4, false);
            if (!stopped_eot) eng.step_byte('\n', logits, 4, false);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count();
            std::printf("%s\n", reply.c_str());
            std::printf("  [%d B | %.1f ms | %.0f B/s | tension=%.4f | 0%% PyTorch]\n",
                        n_gen, dt * 1000.0, n_gen / std::max(dt, 1e-6), mean_t / std::max(1, n_gen));
        }
    }
    return 0;
}
