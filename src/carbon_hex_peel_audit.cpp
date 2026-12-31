// =============================================================================
// CarbonHex V8 — Step 15 Spectral SVD & Marchenko-Pastur Peel-to-PRNG Audit
// 100% Pure C++17 (0% Python | 0% External Libraries)
//
// Decodes any packed CarbonHex V8 QLoRA NF4 (g=32) `.chex8` checkpoint
// (e.g., `weights/carbon_hex_v8_rl1_122kb.chex8`, 122.27 KiB champion that beat
// #1 HexODE S7 38-26 = 59.4%) and computes for every 2D weight matrix:
//   - Frobenius norm, singular values (exact cyclic Jacobi SVD)
//   - Marchenko-Pastur upper bulk edge sigma_MP and outlier count
//   - Effective spectral rank r_eff = exp(H(p)) and 95%-energy rank r_95
//   - Symmetric vs. Skew-symmetric energy ratio (square matrices)
//   - Exact NF4 byte budget recoverable via low-rank SVD / PRNG peeling
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static constexpr uint32_t CHEX8_MAGIC = 0x38584843u; // "CHX8"

static constexpr int D_E      = 64;
static constexpr int C_MID    = 32;
static constexpr int FFN_E    = 32;
static constexpr int D_WY     = 16;
static constexpr int ATT_DK   = 32;
static constexpr int ATT_DV   = 32;
static constexpr int ATT_QKV  = 2 * ATT_DK + ATT_DV; // 96
static constexpr int POL_HID  = 32;
static constexpr int VAL_HID  = 24;
static constexpr int VAL_HID2 = 24;
static constexpr int K_PDE    = 5;
static constexpr int N_UNTIED = 3;
static constexpr int IN_E     = 24;
static constexpr int IN_O     = 8;
static constexpr int POT_GLOB = 8;

static constexpr float NF4_LUT[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
     0.07958029955625534f,  0.16093020141124725f,  0.24611230194568634f, 0.33791524171829224f,
     0.44070982933044434f,  0.5626170039176941f,   0.7229568362236023f,  1.0f
};

// Exact IEEE-754 binary16 -> float32 decoder (zero CUDA/hardware deps)
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            float v = std::ldexp((float)m, -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, 4);
    return out;
}

struct SpanDesc {
    std::string name;
    int offset, size, rows, cols;
    bool nf4;
};

static std::vector<SpanDesc> build_v8_layout(int& total_out) {
    std::vector<SpanDesc> spans;
    int tot = 0;
    auto add1d = [&](const std::string& nm, int sz, bool nf4) {
        spans.push_back({nm, tot, sz, 0, 0, nf4});
        tot += sz;
    };
    auto add2d = [&](const std::string& nm, int r, int c, bool nf4) {
        spans.push_back({nm, tot, r * c, r, c, nf4});
        tot += r * c;
    };

    const int STEM_EW = 4 * IN_E + 3 * IN_O; // 120
    const int STEM_OW = 4 * IN_O + 3 * IN_E; // 104
    add2d("stem_e.w", D_E, STEM_EW, true);
    add1d("stem_e.b", D_E, false);
    add2d("stem_o.w", D_E, STEM_OW, true);
    add1d("stem.ng",  2 * D_E, false);

    // Stage 0: Shared PDE
    {
        std::string p = "pde.";
        add1d(p + "ng1",    2 * D_E, false);
        add1d(p + "cg",     6 * D_E, true);
        add1d(p + "cb",     3 * D_E, true);
        add1d(p + "eb",     4 * D_E, true);
        add1d(p + "dw_e",   19 * D_E, true);
        add1d(p + "dw_o",   19 * D_E, true);
        add2d(p + "pw_e",   D_E, D_E, true);
        add1d(p + "pw_eb",  D_E, false);
        add2d(p + "pw_o",   D_E, D_E, true);
        add2d(p + "wyi_e",  2 * D_WY + 2, D_E, true);
        add1d(p + "wyi_eb", 2 * D_WY + 2, false);
        add2d(p + "wyi_o",  D_WY, D_E, true);
        add2d(p + "wyo_e",  D_E, 6 * D_WY, true);
        add1d(p + "wyo_eb", D_E, false);
        add2d(p + "wyo_o",  D_E, 3 * D_WY, true);
        add1d(p + "ls_sp",  2 * D_E, false);
        add1d(p + "dt_sp",  K_PDE, false);
        add1d(p + "ng2",    2 * D_E, false);
        add2d(p + "f1_e",   2 * FFN_E, D_E, true);
        add1d(p + "f1_eb",  2 * FFN_E, false);
        add2d(p + "f1_o",   2 * FFN_E, D_E, true);
        add2d(p + "f2_e",   D_E, FFN_E, true);
        add1d(p + "f2_eb",  D_E, false);
        add2d(p + "f2_o",   D_E, FFN_E, true);
        add1d(p + "ls_ch",  2 * D_E, false);
        add1d(p + "dt_ch",  K_PDE, false);
    }

    // Stage 1: 3 Untied Cross-Channel 7-Tap Blocks (+ Att on B1)
    for (int u = 0; u < N_UNTIED; ++u) {
        std::string p = "b" + std::to_string(u) + ".";
        add1d(p + "ng1",   2 * D_E, false);
        add1d(p + "cg",    6 * D_E, true);
        add1d(p + "cb",    3 * D_E, true);
        add1d(p + "eb",    4 * D_E, true);
        add2d(p + "dn_e",  C_MID, D_E, true);
        add1d(p + "dn_eb", C_MID, false);
        add2d(p + "dn_o",  C_MID, D_E, true);
        add2d(p + "c7_e",  C_MID, 7 * C_MID, true);
        add1d(p + "c7_eb", C_MID, false);
        add2d(p + "c7_o",  C_MID, 7 * C_MID, true);
        add2d(p + "up_e",  D_E, C_MID, true);
        add1d(p + "up_eb", D_E, false);
        add2d(p + "up_o",  D_E, C_MID, true);
        add1d(p + "dw_e",  13 * D_E, true);
        add1d(p + "dw_o",  13 * D_E, true);
        if (u == 1) {
            add2d(p + "qkv_e",  ATT_QKV, D_E, true);
            add1d(p + "qkv_eb", ATT_QKV, false);
            add2d(p + "qkv_o",  ATT_QKV, D_E, true);
            add2d(p + "ao_e",   D_E, ATT_DV, true);
            add1d(p + "ao_eb",  D_E, false);
            add2d(p + "ao_o",   D_E, ATT_DV, true);
            add1d(p + "att_p",  44, false);
        }
        add1d(p + "ls_sp", 2 * D_E, false);
        add1d(p + "ng2",   2 * D_E, false);
        add2d(p + "f1_e",  2 * FFN_E, D_E, true);
        add1d(p + "f1_eb", 2 * FFN_E, false);
        add2d(p + "f1_o",  2 * FFN_E, D_E, true);
        add2d(p + "f2_e",  D_E, FFN_E, true);
        add1d(p + "f2_eb", D_E, false);
        add2d(p + "f2_o",  D_E, FFN_E, true);
        add1d(p + "ls_ch", 2 * D_E, false);
    }

    add1d("out.ng", 2 * D_E, false);
    add2d("pol1.w", POL_HID, 7 * D_E, true);
    add1d("pol1.b", POL_HID, false);
    add1d("pol2.w", POL_HID, false);
    add1d("pol2.b", 1, false);
    add1d("vatt.w", D_E, false);
    add1d("vatt.b", 1, false);
    add2d("val1.w", VAL_HID, 8 * D_E + POT_GLOB, true);
    add1d("val1.b", VAL_HID, false);
    add2d("val2.w", VAL_HID2, VAL_HID, true);
    add1d("val2.b", VAL_HID2, false);
    add1d("val3.w", VAL_HID2, false);
    add1d("val3.b", 1, false);

    total_out = tot;
    return spans;
}

struct MatSpectrum {
    double frob = 0.0, s1_over_mp = 0.0, r_eff = 0.0, skew_pct = 50.0;
    int mp_outliers = 0, r_95 = 0, r_90 = 0;
};

static MatSpectrum svd_audit(const float* W, int R, int C) {
    MatSpectrum st;
    int K = std::min(R, C), M = std::max(R, C);
    bool tall = (R >= C);

    double frob2 = 0.0;
    for (int i = 0; i < R * C; ++i) frob2 += (double)W[i] * W[i];
    st.frob = std::sqrt(frob2);

    if (R == C) {
        double sy2 = 0.0, sk2 = 0.0;
        for (int i = 0; i < R; ++i)
            for (int j = 0; j < C; ++j) {
                double a = W[i * C + j], b = W[j * C + i];
                double sy = 0.5 * (a + b), sk = 0.5 * (a - b);
                sy2 += sy * sy; sk2 += sk * sk;
            }
        st.skew_pct = 100.0 * sk2 / std::max(1e-18, sy2 + sk2);
    }

    std::vector<double> G((size_t)K * K, 0.0);
    if (tall) {
        for (int r = 0; r < R; ++r) {
            const float* row = W + (size_t)r * C;
            for (int i = 0; i < K; ++i) {
                double wi = row[i];
                for (int j = i; j < K; ++j) G[(size_t)i * K + j] += wi * row[j];
            }
        }
    } else {
        for (int i = 0; i < K; ++i) {
            const float* ri = W + (size_t)i * C;
            for (int j = i; j < K; ++j) {
                const float* rj = W + (size_t)j * C;
                double acc = 0.0;
                for (int c = 0; c < C; ++c) acc += (double)ri[c] * rj[c];
                G[(size_t)i * K + j] = acc;
            }
        }
    }
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < i; ++j)
            G[(size_t)i * K + j] = G[(size_t)j * K + i];

    for (int sw = 0; sw < 14; ++sw) {
        double off = 0.0;
        for (int p = 0; p < K - 1; ++p) {
            for (int q = p + 1; q < K; ++q) {
                double gpq = G[(size_t)p * K + q];
                off += gpq * gpq;
                if (std::fabs(gpq) < 1e-12) continue;
                double gpp = G[(size_t)p * K + p], gqq = G[(size_t)q * K + q];
                double tau = (gqq - gpp) / (2.0 * gpq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                G[(size_t)p * K + p] = gpp - t * gpq;
                G[(size_t)q * K + q] = gqq + t * gpq;
                G[(size_t)p * K + q] = G[(size_t)q * K + p] = 0.0;
                for (int r = 0; r < K; ++r) {
                    if (r == p || r == q) continue;
                    double grp = G[(size_t)r * K + p], grq = G[(size_t)r * K + q];
                    G[(size_t)r * K + p] = G[(size_t)p * K + r] = c * grp - s * grq;
                    G[(size_t)r * K + q] = G[(size_t)q * K + r] = s * grp + c * grq;
                }
            }
        }
        if (off < 1e-18) break;
    }

    std::vector<double> sv(K);
    for (int i = 0; i < K; ++i) sv[i] = std::sqrt(std::max(0.0, G[(size_t)i * K + i]));
    std::sort(sv.begin(), sv.end(), std::greater<double>());

    double rms = st.frob / std::sqrt((double)R * C);
    double s_mp = rms * (std::sqrt((double)M) + std::sqrt((double)K));
    st.s1_over_mp = (s_mp > 1e-12) ? (sv[0] / s_mp) : 0.0;
    for (double s : sv) if (s > s_mp) st.mp_outliers++;

    double s2 = 0.0;
    for (double s : sv) s2 += s * s;
    double H = 0.0, acc = 0.0;
    st.r_95 = K; st.r_90 = K;
    for (int i = 0; i < K; ++i) {
        double p = (s2 > 1e-18) ? (sv[i] * sv[i] / s2) : 0.0;
        if (p > 1e-15) H -= p * std::log(p);
        acc += p;
        if (st.r_90 == K && acc >= 0.90) st.r_90 = i + 1;
        if (st.r_95 == K && acc >= 0.95) st.r_95 = i + 1;
    }
    st.r_eff = std::exp(H);
    return st;
}

int main(int argc, char** argv) {
    std::string path = (argc > 1) ? argv[1] : "weights/carbon_hex_v8_rl1_122kb.chex8";
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Could not open .chex8 file: %s\n", path.c_str());
        return 1;
    }
    uint32_t hdr[16] = {};
    f.read((char*)hdr, 64);
    if (hdr[0] != CHEX8_MAGIC) {
        std::fprintf(stderr, "Invalid CHEX8 magic: 0x%08x\n", hdr[0]);
        return 1;
    }
    int tot_params = 0;
    auto spans = build_v8_layout(tot_params);
    if ((int)hdr[6] != (int)spans.size() || (int)hdr[8] != tot_params) {
        std::fprintf(stderr, "Layout mismatch: file spans=%u params=%u vs expected %zu / %d\n",
                     hdr[6], hdr[8], spans.size(), tot_params);
        return 1;
    }

    std::vector<float> W(tot_params, 0.0f);
    size_t total_file_bytes = 64;
    for (const auto& s : spans) {
        uint32_t th[3] = {};
        f.read((char*)th, 12);
        total_file_bytes += 12 + th[2];
        if (th[0] == 2u) {
            int ng = (s.size + 31) / 32;
            int nb_nib = (s.size + 1) / 2;
            std::vector<uint16_t> sc16(ng);
            std::vector<uint8_t> nibs(nb_nib);
            f.read((char*)sc16.data(), ng * 2);
            f.read((char*)nibs.data(), nb_nib);
            for (int i = 0; i < s.size; ++i) {
                float sc = fp16_to_fp32(sc16[i >> 5]);
                uint8_t nib = (i & 1) ? (nibs[i >> 1] >> 4) : (nibs[i >> 1] & 0x0Fu);
                W[s.offset + i] = sc * NF4_LUT[nib];
            }
        } else {
            std::vector<uint16_t> p16(s.size);
            f.read((char*)p16.data(), s.size * 2);
            for (int i = 0; i < s.size; ++i) W[s.offset + i] = fp16_to_fp32(p16[i]);
        }
    }

    std::printf("====================================================================================================\n");
    std::printf("CarbonHex V8 — Step 15 Marchenko-Pastur & Spectral SVD Peel Audit (Pure C++17 | 0%% Python)\n");
    std::printf("  File: %s | Params: %d | Packed Size: %.2f KiB\n",
                path.c_str(), tot_params, total_file_bytes / 1024.0);
    std::printf("====================================================================================================\n");
    std::printf("  %-12s | %8s | %5s | %4s | %5s | %5s | %5s | %6s | %s\n",
                "Tensor", "Shape", "s1/MP", "Outl", "r_eff", "r_90%", "r_95%", "Skew%", "Spectral Class");
    std::printf("  -------------+----------+-------+------+-------+-------+-------+--------+------------------------\n");

    int n_2d = 0, n_lowrank = 0, n_bulk = 0;
    size_t orig_2d_params = 0, r90_savable = 0, r95_savable = 0, bulk_params = 0;

    for (const auto& s : spans) {
        if (s.rows <= 0 || s.cols <= 0) continue;
        ++n_2d;
        orig_2d_params += (size_t)s.size;
        auto sp = svd_audit(&W[s.offset], s.rows, s.cols);
        int K = std::min(s.rows, s.cols);
        int p90 = sp.r_90 * (s.rows + s.cols);
        int p95 = sp.r_95 * (s.rows + s.cols);
        if (p90 < s.size) r90_savable += (s.size - p90);
        if (p95 < s.size) r95_savable += (s.size - p95);

        const char* cls = "FULL-RANK CORE";
        if (sp.s1_over_mp < 1.15 && sp.mp_outliers == 0) {
            cls = "MP-BULK (PRNG CANDIDATE)";
            ++n_bulk;
            bulk_params += (size_t)s.size;
        } else if (p95 < (int)(0.85 * s.size)) {
            cls = "LOW-RANK SVD COMPRESSIBLE";
            ++n_lowrank;
        }

        std::printf("  %-12s | %3dx%-4d | %5.2f | %4d | %5.1f | %2d/%-2d | %2d/%-2d | %5.1f%% | %s\n",
                    s.name.c_str(), s.rows, s.cols, sp.s1_over_mp, sp.mp_outliers,
                    sp.r_eff, sp.r_90, K, sp.r_95, K,
                    (s.rows == s.cols ? sp.skew_pct : 0.0), cls);
    }

    std::printf("----------------------------------------------------------------------------------------------------\n");
    std::printf("  2D Matrices Audited: %d (%zu params = %.2f KiB NF4)\n",
                n_2d, orig_2d_params, orig_2d_params * 0.5625 / 1024.0);
    std::printf("  MP-Bulk PRNG Candidates  : %2d matrices (%zu params = %.2f KiB NF4)\n",
                n_bulk, bulk_params, bulk_params * 0.5625 / 1024.0);
    std::printf("  Low-Rank SVD Compressible: %2d matrices | Savings @95%% energy: %.2f KiB | @90%% energy: %.2f KiB\n",
                n_lowrank, r95_savable * 0.5625 / 1024.0, r90_savable * 0.5625 / 1024.0);
    std::printf("====================================================================================================\n");
    return 0;
}
