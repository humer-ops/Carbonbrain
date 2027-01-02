#pragma once
// =============================================================================
// CarbonBrain Hot-Swappable Binary Socratic Memory Cartridge (".cbcart" v1)
// 100% Pure C++17 | 0% Python | 0% External Dependencies | 0 B Core Bloat!
//
// Combines:
//   - Arbiter1 L2-Cache Split-Brain Memory Cartridge (up to 262,144 entries)
//   - Taqti' / Tarajim Canonical Asl Deduplication + 3-View Bottleneck Signatures
//     (64-dim Word-Stem View + 32-dim Char-4gram View + 32-dim Title/Focal View,
//      quantized to INT8 [128 B/entry] with query-energy view weighting!)
//   - MukhtalifGate 4-Stage Belief Revision (Jam' Scope -> Naskh Chronology ->
//     Tarjih Isnad Trust -> Tawaqquf Calibrated Abstention)
//   - Instant binary load (< 5 ms), hot-swap (/swap), and live /teach append!
// =============================================================================
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cb_cart {

static constexpr uint32_t CART_MAGIC   = 0x31434243u; // "CBC1"
static constexpr uint32_t CART_VERSION = 1u;
static constexpr int D_VIEW_W = 64; // Word-stem bottleneck view
static constexpr int D_VIEW_G = 32; // Char-4gram typo-tolerant view
static constexpr int D_VIEW_T = 32; // Title / focal-question view
static constexpr int D_SIG    = D_VIEW_W + D_VIEW_G + D_VIEW_T; // 128 bytes/entry!

struct CartridgeEntry {
    uint64_t asl_hash = 0;
    uint32_t timestamp = 0;
    uint16_t domain_id = 0; // 0=General, 1=Physics, 2=Quantum, 3=Math, 4=AI/Code, 5=Finance
    uint16_t flags = 0;     // bit0: socratic QA pair, bit1: user-taught
    float    trust = 0.90f; // IsnadFlow provenance reliability
    std::string source;
    std::string title;
    std::string question;
    std::string answer;
};

struct QueryResult {
    int   best_idx = -1;
    int   second_idx = -1;
    float score1 = 0.0f;
    float score2 = 0.0f;
    bool  abstain = true;
    std::string gate_stage; // "Tawaqquf(low_sim)", "Clear", "Jam(scope)", "Naskh(recency)", "Tarjih(trust)", "Tawaqquf(conflict)"
};

static inline uint64_t fnv1a_64(const char* s, size_t n, uint64_t seed = 14695981039346656037ULL) {
    uint64_t h = seed;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t hash_str(const std::string& s, uint64_t seed = 14695981039346656037ULL) {
    return fnv1a_64(s.data(), s.size(), seed);
}

static inline uint16_t infer_domain(const std::string& txt) {
    std::string low;
    low.reserve(txt.size());
    for (unsigned char c : txt) low.push_back((char)std::tolower(c));
    auto has = [&](const char* k) { return low.find(k) != std::string::npos; };
    if (has("quantum") || has("schrodinger") || has("qubit") || has("spinor") || has("entangl") || has("planck") || has("dirac")) return 2;
    if (has("newton") || has("relativity") || has("gravity") || has("photon") || has("lorentz") || has("thermodyn") || has("einstein")) return 1;
    if (has("stock") || has("market") || has("sharpe") || has("drawdown") || has("trading") || has("equity") || has("portfolio")) return 5;
    if (has("cuda") || has("kernel") || has("transformer") || has("neural") || has("matrix") || has("gradient") || has("compiler")) return 4;
    if (has("theorem") || has("integral") || has("algebra") || has("eigen") || has("manifold") || has("group")) return 3;
    return 0;
}

static inline const char* domain_name(uint16_t d) {
    switch (d) {
        case 1: return "Physics";
        case 2: return "Quantum";
        case 3: return "Math";
        case 4: return "AI/Code";
        case 5: return "Finance";
        default: return "General";
    }
}

struct SocraticCartridge {
    std::vector<CartridgeEntry> entries;
    // Contiguous cache-friendly INT8 signature bank [N * 128] for ultra-fast scan!
    std::vector<int8_t> sig_bank;
    // Fast exact-keyword inverted index for sub-millisecond reranking of top candidates
    std::unordered_map<uint64_t, float> idf_word;
    std::vector<std::vector<std::pair<uint64_t, float>>> sparse_terms;
    std::vector<float> sparse_norms;
    std::unordered_set<uint64_t> seen_hashes;
    std::string loaded_path;

    void clear() {
        entries.clear();
        sig_bank.clear();
        idf_word.clear();
        sparse_terms.clear();
        sparse_norms.clear();
        seen_hashes.clear();
        loaded_path.clear();
    }

    static std::vector<std::string> extract_words(const std::string& s) {
        static const std::unordered_set<std::string> stop = {
            "the","is","are","was","were","a","an","of","to","in","on","at","for","with",
            "and","or","what","who","how","why","when","where","do","does","did","you","me",
            "my","your","tell","explain","about","please","can","could","that","this","it",
            "be","as","by","from","into","have","has","had","not","but","if","then","so"
        };
        std::string low;
        low.reserve(s.size());
        for (unsigned char c : s) low.push_back(std::isalnum(c) ? (char)std::tolower(c) : ' ');
        std::vector<std::string> out;
        std::istringstream iss(low);
        std::string w;
        while (iss >> w) {
            if (w.size() <= 1 || stop.count(w)) continue;
            if (w.size() > 4 && w.back() == 's') w.pop_back();
            out.push_back(w);
        }
        return out;
    }

    // Build 3-view L2-normalized dense INT8 signature (Taqti'/Tarajim multi-view bottleneck!)
    static void encode_multiview_sig(const std::string& focal_txt, const std::string& body_txt,
                                     int8_t out_sig[D_SIG], float view_energy[3] = nullptr) {
        float vw[D_VIEW_W] = {};
        float vg[D_VIEW_G] = {};
        float vt[D_VIEW_T] = {};

        auto add_word_hash = [](float* vec, int dim, const std::string& tk, float w, uint64_t seed) {
            uint64_t h1 = hash_str(tk, seed);
            uint64_t h2 = hash_str(tk, seed ^ 0x9e3779b97f4a7c15ULL);
            int i1 = (int)(h1 % (uint64_t)dim);
            int i2 = (int)(h2 % (uint64_t)dim);
            float s1 = ((h1 >> 63) ? -1.0f : 1.0f);
            float s2 = ((h2 >> 63) ? -1.0f : 1.0f);
            vec[i1] += s1 * w;
            vec[i2] += s2 * (0.7f * w);
        };

        auto f_words = extract_words(focal_txt);
        auto b_words = extract_words(body_txt);

        // View 0: Word-stem semantic view (focal weighted 2.5x + body)
        for (const auto& w : f_words) add_word_hash(vw, D_VIEW_W, w, 2.5f, 0x11111111ULL);
        for (const auto& w : b_words) add_word_hash(vw, D_VIEW_W, w, 1.0f, 0x11111111ULL);

        // View 1: Char-4gram morphological/typo-tolerant view
        auto add_4grams = [&](const std::vector<std::string>& ws, float wt) {
            for (const auto& w : ws) {
                if (w.size() >= 4) {
                    for (size_t i = 0; i + 4 <= w.size(); ++i)
                        add_word_hash(vg, D_VIEW_G, w.substr(i, 4), wt, 0x22222222ULL);
                } else {
                    add_word_hash(vg, D_VIEW_G, w, wt, 0x22222222ULL);
                }
            }
        };
        add_4grams(f_words, 2.0f);
        add_4grams(b_words, 0.6f);

        // View 2: Title / Socratic Question focal view (bigrams + focal terms)
        for (size_t i = 0; i < f_words.size(); ++i) {
            add_word_hash(vt, D_VIEW_T, f_words[i], 1.5f, 0x33333333ULL);
            if (i + 1 < f_words.size())
                add_word_hash(vt, D_VIEW_T, f_words[i] + "_" + f_words[i + 1], 2.0f, 0x44444444ULL);
        }
        if (f_words.empty()) {
            for (size_t i = 0; i < std::min<size_t>(12, b_words.size()); ++i)
                add_word_hash(vt, D_VIEW_T, b_words[i], 1.0f, 0x33333333ULL);
        }

        auto quant_view = [](const float* v, int dim, int8_t* dst) -> float {
            double sq = 0.0;
            for (int i = 0; i < dim; ++i) sq += (double)v[i] * v[i];
            float nrm = (float)std::sqrt(sq);
            if (nrm < 1e-8f) {
                std::memset(dst, 0, dim);
                return 0.0f;
            }
            float sc = 127.0f / nrm;
            for (int i = 0; i < dim; ++i) {
                int q = (int)std::lrintf(v[i] * sc);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                dst[i] = (int8_t)q;
            }
            return nrm;
        };

        float e0 = quant_view(vw, D_VIEW_W, out_sig);
        float e1 = quant_view(vg, D_VIEW_G, out_sig + D_VIEW_W);
        float e2 = quant_view(vt, D_VIEW_T, out_sig + D_VIEW_W + D_VIEW_G);
        if (view_energy) { view_energy[0] = e0; view_energy[1] = e1; view_energy[2] = e2; }
    }

    void rebuild_sparse_index() {
        size_t N = entries.size();
        idf_word.clear();
        sparse_terms.assign(N, {});
        sparse_norms.assign(N, 1.0f);
        std::unordered_map<uint64_t, int> df;

        std::vector<std::unordered_map<uint64_t, float>> raw_tf(N);
        for (size_t i = 0; i < N; ++i) {
            const auto& e = entries[i];
            auto fw = extract_words(e.title + " " + e.question);
            auto bw = extract_words(e.answer);
            auto& m = raw_tf[i];
            for (const auto& w : fw) m[hash_str(w)] += 3.0f;
            for (const auto& w : bw) m[hash_str(w)] += 1.0f;
            for (const auto& kv : m) df[kv.first] += 1;
        }
        float fN = std::max(1.0f, (float)N);
        for (const auto& kv : df) idf_word[kv.first] = std::log((fN + 1.0f) / (kv.second + 1.0f)) + 1.0f;
        for (size_t i = 0; i < N; ++i) {
            double sq = 0.0;
            sparse_terms[i].reserve(raw_tf[i].size());
            for (const auto& kv : raw_tf[i]) {
                float w = (1.0f + std::log(kv.second)) * idf_word[kv.first];
                sparse_terms[i].push_back({kv.first, w});
                sq += (double)w * w;
            }
            std::sort(sparse_terms[i].begin(), sparse_terms[i].end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            sparse_norms[i] = (float)std::sqrt(sq + 1e-12);
        }
    }

    bool add_entry(const std::string& source, const std::string& title,
                   const std::string& question, const std::string& answer,
                   float trust = 0.90f, uint32_t ts = 0, uint16_t flags = 0,
                   int16_t domain_override = -1) {
        if (answer.size() < 12) return false;
        uint64_t h = hash_str(title + "|" + question + "|" + answer.substr(0, std::min<size_t>(200, answer.size())));
        if (seen_hashes.count(h)) return false;
        seen_hashes.insert(h);

        CartridgeEntry e;
        e.asl_hash  = h;
        e.timestamp = ts ? ts : (uint32_t)(entries.size() + 1);
        e.domain_id = (domain_override >= 0) ? (uint16_t)domain_override
                                             : infer_domain(title + " " + question + " " + answer);
        e.flags     = flags;
        e.trust     = trust;
        e.source    = source;
        e.title     = title;
        e.question  = question;
        e.answer    = answer;

        int8_t sig[D_SIG];
        encode_multiview_sig(title + " " + question, answer, sig);
        entries.push_back(std::move(e));
        sig_bank.insert(sig_bank.end(), sig, sig + D_SIG);
        return true;
    }

    // Ingest either a Qwen-distilled Socratic Q&A file ("User: ... / Carbon: ...") OR book .txt!
    int ingest_file(const std::string& path, float default_trust = 0.90f) {
        std::ifstream in(path);
        if (!in) return 0;
        std::string fname = path;
        size_t sl = fname.find_last_of("/\\");
        if (sl != std::string::npos) fname = fname.substr(sl + 1);

        int added = 0;
        std::string line, cur_user, cur_carbon;
        bool has_socratic = false;

        // First peek for Socratic "User:" / "Carbon:" format
        std::vector<std::string> lines;
        while (std::getline(in, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (line.rfind("User:", 0) == 0 || line.rfind("Carbon:", 0) == 0) has_socratic = true;
            lines.push_back(std::move(line));
        }

        if (has_socratic) {
            auto flush_qa = [&]() {
                if (!cur_user.empty() && cur_carbon.size() >= 15) {
                    if (add_entry(fname, cur_user, cur_user, cur_carbon, default_trust, 0, 1)) added++;
                }
                cur_user.clear(); cur_carbon.clear();
            };
            bool in_c = false;
            for (const auto& ln : lines) {
                if (ln.rfind("User:", 0) == 0) {
                    flush_qa();
                    cur_user = ln.substr(5);
                    while (!cur_user.empty() && cur_user[0] == ' ') cur_user.erase(cur_user.begin());
                    in_c = false;
                } else if (ln.rfind("Carbon:", 0) == 0) {
                    cur_carbon = ln.substr(7);
                    while (!cur_carbon.empty() && cur_carbon[0] == ' ') cur_carbon.erase(cur_carbon.begin());
                    in_c = true;
                } else if (!ln.empty() && in_c) {
                    cur_carbon += " " + ln;
                }
            }
            flush_qa();
            return added;
        }

        // Otherwise canonical Taqti' book-passage chunking (preserving intact Asl context!)
        std::string cur_title = fname, cur_body;
        auto flush_book = [&]() {
            if (cur_body.size() < 40) { cur_body.clear(); return; }
            size_t pos = 0;
            int part = 0;
            while (pos < cur_body.size()) {
                size_t take = std::min<size_t>(950, cur_body.size() - pos);
                if (pos + take < cur_body.size()) {
                    size_t dot = cur_body.rfind(". ", pos + take);
                    if (dot != std::string::npos && dot > pos + 320) take = dot - pos + 1;
                }
                std::string chunk = cur_body.substr(pos, take);
                if (chunk.size() >= 50) {
                    std::string t = (part == 0) ? cur_title : (cur_title + " (part " + std::to_string(part + 1) + ")");
                    if (add_entry(fname, t, "", chunk, default_trust, 0, 0)) added++;
                    part++;
                }
                pos += take;
                while (pos < cur_body.size() && cur_body[pos] == ' ') pos++;
            }
            cur_body.clear();
        };

        for (const auto& ln : lines) {
            if (ln.empty()) continue;
            if (ln.rfind("# SOURCE:", 0) == 0 || ln.rfind("# LICENSE:", 0) == 0 ||
                ln.rfind("# HARVESTED_UTC:", 0) == 0 || ln.rfind("====", 0) == 0 ||
                ln.rfind("---", 0) == 0) continue;
            if (ln[0] == '#') {
                flush_book();
                cur_title = ln.substr(1);
                while (!cur_title.empty() && (cur_title[0] == ' ' || cur_title[0] == '#')) cur_title.erase(cur_title.begin());
            } else if (ln.rfind("ARTICLE:", 0) == 0) {
                flush_book();
                cur_title = ln.substr(8);
                while (!cur_title.empty() && cur_title[0] == ' ') cur_title.erase(cur_title.begin());
            } else if (ln.rfind("Title:", 0) == 0) {
                flush_book();
                cur_title = ln.substr(6);
                while (!cur_title.empty() && cur_title[0] == ' ') cur_title.erase(cur_title.begin());
            } else if (ln.size() > 6 && ln.rfind("== ", 0) == 0 && ln.find(" ==", 3) != std::string::npos) {
                std::string sec = ln.substr(3, ln.find(" ==", 3) - 3);
                std::string base_t = cur_title;
                size_t bar = base_t.find(" — ");
                if (bar != std::string::npos) base_t = base_t.substr(0, bar);
                flush_book();
                cur_title = base_t + " — " + sec;
            } else {
                if (!cur_body.empty()) cur_body += " ";
                cur_body += ln;
            }
        }
        flush_book();
        return added;
    }

    int ingest_path(const std::string& path, float default_trust = 0.90f) {
        DIR* dp = opendir(path.c_str());
        int total = 0;
        if (dp) {
            std::vector<std::string> files;
            while (struct dirent* ent = readdir(dp)) {
                std::string nm = ent->d_name;
                if (nm.size() > 4 && (nm.substr(nm.size() - 4) == ".txt" || nm.substr(nm.size() - 3) == ".md"))
                    files.push_back(nm);
            }
            closedir(dp);
            std::sort(files.begin(), files.end());
            for (const auto& fn : files) total += ingest_file(path + "/" + fn, default_trust);
        } else {
            total += ingest_file(path, default_trust);
        }
        rebuild_sparse_index();
        return total;
    }

    bool save_binary(const std::string& path) const {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        uint32_t magic = CART_MAGIC, ver = CART_VERSION, n = (uint32_t)entries.size(), d = (uint32_t)D_SIG;
        f.write((const char*)&magic, 4);
        f.write((const char*)&ver, 4);
        f.write((const char*)&n, 4);
        f.write((const char*)&d, 4);
        if (n > 0) f.write((const char*)sig_bank.data(), (size_t)n * D_SIG);
        auto wr_str = [&](const std::string& s) {
            uint32_t len = (uint32_t)s.size();
            f.write((const char*)&len, 4);
            if (len) f.write(s.data(), len);
        };
        for (const auto& e : entries) {
            f.write((const char*)&e.asl_hash, 8);
            f.write((const char*)&e.timestamp, 4);
            f.write((const char*)&e.domain_id, 2);
            f.write((const char*)&e.flags, 2);
            f.write((const char*)&e.trust, 4);
            wr_str(e.source);
            wr_str(e.title);
            wr_str(e.question);
            wr_str(e.answer);
        }
        return (bool)f;
    }

    bool load_binary(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0, ver = 0, n = 0, d = 0;
        f.read((char*)&magic, 4);
        f.read((char*)&ver, 4);
        f.read((char*)&n, 4);
        f.read((char*)&d, 4);
        if (magic != CART_MAGIC || ver != CART_VERSION || d != (uint32_t)D_SIG) return false;
        clear();
        entries.resize(n);
        sig_bank.resize((size_t)n * D_SIG);
        if (n > 0) f.read((char*)sig_bank.data(), (size_t)n * D_SIG);
        auto rd_str = [&](std::string& s) {
            uint32_t len = 0;
            f.read((char*)&len, 4);
            s.resize(len);
            if (len) f.read(&s[0], len);
        };
        for (uint32_t i = 0; i < n; ++i) {
            auto& e = entries[i];
            f.read((char*)&e.asl_hash, 8);
            f.read((char*)&e.timestamp, 4);
            f.read((char*)&e.domain_id, 2);
            f.read((char*)&e.flags, 2);
            f.read((char*)&e.trust, 4);
            rd_str(e.source);
            rd_str(e.title);
            rd_str(e.question);
            rd_str(e.answer);
            seen_hashes.insert(e.asl_hash);
        }
        if (!f) { clear(); return false; }
        loaded_path = path;
        rebuild_sparse_index();
        return true;
    }

    // Fast 2-Stage Lookup:
    //   1. Contiguous INT8 Multi-View Bottleneck Scan (query-energy routed alpha_v!)
    //   2. Top-32 exact TF-IDF rerank + 4-Stage MukhtalifGate Belief Revision!
    QueryResult query(const std::string& q, float min_sim = 0.24f) const {
        QueryResult res;
        size_t N = entries.size();
        if (N == 0) { res.gate_stage = "Tawaqquf(empty)"; return res; }

        int8_t qsig[D_SIG];
        float q_en[3] = {};
        encode_multiview_sig(q, q, qsig, q_en);

        // Query-energy view routing alpha_v = softmax(gamma * ||E_v q||)
        float mx_e = std::max({q_en[0], q_en[1], q_en[2], 1e-6f});
        float a0 = std::exp(0.8f * (q_en[0] / mx_e));
        float a1 = std::exp(0.8f * (q_en[1] / mx_e)) * 0.70f;
        float a2 = std::exp(0.8f * (q_en[2] / mx_e)) * 1.15f;
        float inv_a = 1.0f / (a0 + a1 + a2);
        float w0 = a0 * inv_a / (127.0f * 127.0f);
        float w1 = a1 * inv_a / (127.0f * 127.0f);
        float w2 = a2 * inv_a / (127.0f * 127.0f);

        // Stage 1: Tight cache-friendly INT8 dot-product scan over all N signatures
        constexpr int TOPK = 32;
        struct Cand { int idx; float sc; };
        std::vector<Cand> top;
        top.reserve(TOPK + 1);
        float min_top = -1e9f;

        for (size_t i = 0; i < N; ++i) {
            const int8_t* s = sig_bank.data() + i * D_SIG;
            int d0 = 0, d1 = 0, d2 = 0;
            for (int k = 0; k < D_VIEW_W; ++k) d0 += (int)qsig[k] * (int)s[k];
            for (int k = 0; k < D_VIEW_G; ++k) d1 += (int)qsig[D_VIEW_W + k] * (int)s[D_VIEW_W + k];
            for (int k = 0; k < D_VIEW_T; ++k) d2 += (int)qsig[D_VIEW_W + D_VIEW_G + k] * (int)s[D_VIEW_W + D_VIEW_G + k];
            float sc = w0 * (float)d0 + w1 * (float)d1 + w2 * (float)d2;
            if ((int)top.size() < TOPK || sc > min_top) {
                top.push_back({(int)i, sc});
                if ((int)top.size() > TOPK) {
                    auto it = std::min_element(top.begin(), top.end(),
                                               [](const Cand& a, const Cand& b) { return a.sc < b.sc; });
                    top.erase(it);
                }
                min_top = 1e9f;
                for (const auto& c : top) if (c.sc < min_top) min_top = c.sc;
            }
        }

        // Stage 2: Exact Query-Coverage + TF-IDF sparse fusion on top-32 candidates
        auto qw = extract_words(q);
        std::unordered_map<uint64_t, float> qtf;
        for (const auto& w : qw) qtf[hash_str(w)] += 1.0f;
        std::vector<std::pair<uint64_t, float>> qvec;
        double qsq = 0.0, q_idf_sum = 0.0;
        for (const auto& kv : qtf) {
            auto it = idf_word.find(kv.first);
            float idf = (it != idf_word.end()) ? it->second : 2.5f;
            float val = (1.0f + std::log(kv.second)) * idf;
            qvec.push_back({kv.first, val});
            qsq += (double)val * val;
            q_idf_sum += (double)idf;
        }
        std::sort(qvec.begin(), qvec.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        float qnorm = (float)std::sqrt(qsq + 1e-12);

        for (auto& c : top) {
            const auto& dv = sparse_terms[c.idx];
            size_t a = 0, b = 0;
            double dot = 0.0, cov_idf = 0.0;
            while (a < qvec.size() && b < dv.size()) {
                if (qvec[a].first == dv[b].first) {
                    dot += (double)qvec[a].second * dv[b].second;
                    auto it = idf_word.find(qvec[a].first);
                    cov_idf += (it != idf_word.end()) ? (double)it->second : 1.0;
                    ++a; ++b;
                }
                else if (qvec[a].first < dv[b].first) ++a;
                else ++b;
            }
            float sp_cos = (float)(dot / (qnorm * sparse_norms[c.idx]));
            float q_cov  = (q_idf_sum > 1e-9) ? (float)(cov_idf / q_idf_sum) : 0.0f;
            c.sc = 0.25f * std::max(0.0f, c.sc) + 0.30f * sp_cos + 0.45f * q_cov;
        }
        std::sort(top.begin(), top.end(), [](const Cand& a, const Cand& b) { return a.sc > b.sc; });

        if (top.empty()) { res.gate_stage = "Tawaqquf(no_cand)"; return res; }
        res.best_idx = top[0].idx;
        res.score1   = top[0].sc;
        if (top.size() > 1) { res.second_idx = top[1].idx; res.score2 = top[1].sc; }

        if (res.score1 < min_sim) {
            res.abstain = true;
            res.gate_stage = "Tawaqquf(low_sim)";
            return res;
        }

        // 4-Stage MukhtalifGate Belief Revision when top-2 compete on the same topic!
        bool same_topic = (res.second_idx >= 0) &&
                          ((res.score1 - res.score2) < 0.16f ||
                           entries[res.best_idx].title == entries[res.second_idx].title);
        if (same_topic) {
            const auto& e1 = entries[res.best_idx];
            const auto& e2 = entries[res.second_idx];
            if (e1.asl_hash != e2.asl_hash) {
                uint16_t qdom = infer_domain(q);
                // Stage 1: Jam' (Scope Split)
                if (e1.domain_id != e2.domain_id && qdom != 0) {
                    if (e2.domain_id == qdom && e1.domain_id != qdom) {
                        std::swap(res.best_idx, res.second_idx);
                        std::swap(res.score1, res.score2);
                    }
                    res.abstain = false;
                    res.gate_stage = "Jam(scope)";
                    return res;
                }
                // Stage 2: Naskh (Verified Chronology)
                if (e1.timestamp != e2.timestamp) {
                    if (e2.timestamp > e1.timestamp) {
                        std::swap(res.best_idx, res.second_idx);
                        std::swap(res.score1, res.score2);
                    }
                    res.abstain = false;
                    res.gate_stage = "Naskh(recency)";
                    return res;
                }
                // Stage 3: Tarjih (Independent Isnad Trust Gap)
                if (std::fabs(e1.trust - e2.trust) >= 0.08f) {
                    if (e2.trust > e1.trust) {
                        std::swap(res.best_idx, res.second_idx);
                        std::swap(res.score1, res.score2);
                    }
                    res.abstain = false;
                    res.gate_stage = "Tarjih(trust)";
                    return res;
                }
                // Stage 4: Tawaqquf (Unresolved Tie Conflict -> Honest Abstention!)
                res.abstain = true;
                res.gate_stage = "Tawaqquf(conflict)";
                return res;
            }
        }

        res.abstain = false;
        res.gate_stage = "Clear";
        return res;
    }

    float sim_to_entry(const std::string& txt, int idx) const {
        if (idx < 0 || idx >= (int)entries.size()) return 0.0f;
        auto qw = extract_words(txt);
        if (qw.empty()) return 0.0f;
        std::unordered_map<uint64_t, float> qtf;
        for (const auto& w : qw) qtf[hash_str(w)] += 1.0f;
        double qsq = 0.0, dot = 0.0;
        const auto& dv = sparse_terms[idx];
        for (const auto& kv : qtf) {
            auto it = idf_word.find(kv.first);
            float idf = (it != idf_word.end()) ? it->second : 1.0f;
            float val = (1.0f + std::log(kv.second)) * idf;
            qsq += (double)val * val;
            auto lb = std::lower_bound(dv.begin(), dv.end(), kv.first,
                                       [](const auto& a, uint64_t k) { return a.first < k; });
            if (lb != dv.end() && lb->first == kv.first) dot += (double)val * lb->second;
        }
        return (float)(dot / (std::sqrt(qsq + 1e-12) * sparse_norms[idx]));
    }
};

} // namespace cb_cart
