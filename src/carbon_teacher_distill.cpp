// =============================================================================
// CarbonBrain Local GPU Teacher Book-to-Q&A Distiller — 100% Pure C++17 (0% Python!)
// Reads verified public-domain / open-access books from <books_dir>, chunks clean
// passages, queries local Ollama (default qwen3:8b @ 100% RTX 5050 VRAM, think=false),
// verifies grounding overlap (Isnad/Hifz anti-hallucination filter), and streams
// crisp User:/Carbon: teaching dialogues to <out_file> on D: drive!
//
// Compile:
//   g++ -O3 -std=c++17 -Wall -Wextra carbon_product/core/carbon_teacher_distill.cpp \
//       -o carbon_product/core/carbon_teacher_distill
// =============================================================================
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 32);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') {}
        else if (c == '\t') out += " ";
        else if (c >= 32 && c <= 126) out.push_back((char)c);
        else out.push_back(' ');
    }
    return out;
}

static std::string json_get_response(const std::string& js) {
    const std::string key = "\"response\":\"";
    size_t p = js.find(key);
    if (p == std::string::npos) return "";
    p += key.size();
    std::string out;
    for (size_t i = p; i < js.size(); ++i) {
        char c = js[i];
        if (c == '\\' && i + 1 < js.size()) {
            char nx = js[++i];
            if (nx == 'n') out.push_back('\n');
            else if (nx == 't') out.push_back('\t');
            else if (nx == '"') out.push_back('"');
            else if (nx == '\\') out.push_back('\\');
            else if (nx == 'u' && i + 4 < js.size()) {
                unsigned int code = (unsigned int)std::strtoul(js.substr(i + 1, 4).c_str(), nullptr, 16);
                if (code >= 32 && code <= 126) out.push_back((char)code);
                else if (code == 0x2013 || code == 0x2014) out.push_back('-');
                else if (code == 0x2018 || code == 0x2019) out.push_back('\'');
                else if (code == 0x201C || code == 0x201D) out.push_back('"');
                else out.push_back(' ');
                i += 4;
            }
        } else if (c == '"') {
            break;
        } else {
            out.push_back(c);
        }
    }
    return out;
}

static std::string ollama_generate(const std::string& model, const std::string& prompt, int num_predict) {
    std::string tmp_req = "/tmp/cb_distill_req.json";
    {
        std::ofstream f(tmp_req, std::ios::binary | std::ios::trunc);
        f << "{\"model\":\"" << json_escape(model) << "\","
          << "\"prompt\":\"" << json_escape(prompt) << "\","
          << "\"stream\":false,\"think\":false,"
          << "\"options\":{\"num_predict\":" << num_predict << ",\"temperature\":0.35,\"top_p\":0.9}}";
    }
    std::string cmd = "curl -sS --max-time 60 http://127.0.0.1:11434/api/generate "
                      "-H 'Content-Type: application/json' --data-binary @" + tmp_req + " 2>/dev/null";
    FILE* fp = popen(cmd.c_str(), "r");
    if (!fp) return "";
    std::string raw;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), fp)) raw.append(buf, n);
    pclose(fp);
    return json_get_response(raw);
}

static void ollama_unload(const std::string& model) {
    std::string cmd = "curl -sS --max-time 10 http://127.0.0.1:11434/api/generate "
                      "-d '{\"model\":\"" + model + "\",\"keep_alive\":0}' >/dev/null 2>&1";
    int rc = std::system(cmd.c_str());
    (void)rc;
}

static std::unordered_set<std::string> word_set(const std::string& s) {
    std::unordered_set<std::string> ws;
    std::string cur;
    for (unsigned char c : s) {
        if (std::isalnum(c)) cur.push_back((char)std::tolower(c));
        else {
            if (cur.size() >= 4) ws.insert(cur);
            cur.clear();
        }
    }
    if (cur.size() >= 4) ws.insert(cur);
    return ws;
}

// Hifz Grounding Check: ensures teacher Q&A shares meaningful domain terms with source passage!
static double grounding_overlap(const std::string& src, const std::string& gen) {
    auto sw = word_set(src);
    auto gw = word_set(gen);
    if (gw.empty()) return 0.0;
    int hit = 0;
    for (const auto& w : gw) if (sw.count(w)) hit++;
    return (double)hit / (double)gw.size();
}

static std::string normalize_qa_block(const std::string& resp) {
    // Keep clean ASCII lines containing User: / Carbon: dialogue pairs
    std::istringstream iss(resp);
    std::ostringstream oss;
    std::string line;
    int u_cnt = 0, c_cnt = 0;
    while (std::getline(iss, line)) {
        // Strip markdown bold **User:** -> User:
        std::string cl;
        for (size_t i = 0; i < line.size(); ++i) {
            if (line[i] == '*') continue;
            unsigned char ch = (unsigned char)line[i];
            if (ch >= 32 && ch <= 126) cl.push_back((char)ch);
            else if (ch >= 128) cl.push_back(' ');
        }
        size_t a = cl.find_first_not_of(" \t");
        if (a == std::string::npos) { oss << "\n"; continue; }
        cl = cl.substr(a);
        if (cl.rfind("User:", 0) == 0) u_cnt++;
        if (cl.rfind("Carbon:", 0) == 0) c_cnt++;
        oss << cl << "\n";
    }
    if (u_cnt < 1 || c_cnt < 1) return "";
    return oss.str();
}

int main(int argc, char** argv) {
    std::string books_dir = "/mnt/d/carbonbrain_vault/books";
    std::string out_file  = "/mnt/d/carbonbrain_vault/corpora/qwen8b_distilled_books_qa.txt";
    std::string model     = "qwen3:8b";
    int max_chunks = 60;
    bool unload_after = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--books" && i + 1 < argc) books_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_file = argv[++i];
        else if (a == "--model" && i + 1 < argc) model = argv[++i];
        else if (a == "--max-chunks" && i + 1 < argc) max_chunks = std::stoi(argv[++i]);
        else if (a == "--keep-loaded") unload_after = false;
    }

    // Prioritize high-signal STEM / Quantum / Physics / Math / AI books first!
    static const std::vector<std::string> priority_files = {
        "wiki_quantum_and_physics.txt",
        "wiki_math_geometry_and_cs.txt",
        "gutenberg_30155_einstein_relativity.txt",
        "gutenberg_28233_newton_principia_motte.txt",
        "gutenberg_14725_galileo_two_new_sciences.txt",
        "gutenberg_14474_faraday_candle_physics.txt",
        "gutenberg_37729_poincare_science_hypothesis.txt",
        "arxiv_quant_ph_compendium.txt",
        "arxiv_math_ph_compendium.txt",
        "arxiv_cslg_compendium.txt",
        "podcast_spinor_loop_transformer_transcript.txt",
        "04_quantum_mechanics.txt",
        "02_classical_physics.txt",
        "01_maths_foundations.txt",
        "03_computing_ai.txt",
    };

    struct Chunk { std::string src, text; };
    std::vector<Chunk> chunks;

    for (const auto& fn : priority_files) {
        fs::path p = fs::path(books_dir) / fn;
        if (!fs::exists(p)) continue;
        std::ifstream f(p, std::ios::binary);
        std::string body((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (body.size() < 600) continue;

        // Sample evenly spaced 1,400-byte windows across each book so every chapter is covered!
        int per_book = (fn.find("wiki_") == 0) ? 10 : (fn.find("gutenberg_") == 0 ? 5 : 4);
        size_t start_off = std::min<size_t>(body.size() / 15, 2500);
        size_t span = (body.size() > start_off + 1500) ? (body.size() - start_off - 1500) : 1;
        for (int k = 0; k < per_book; ++k) {
            size_t off = start_off + (span * (size_t)k) / (size_t)std::max(1, per_book);
            // Snap to newline
            size_t nl = body.find('\n', off);
            if (nl != std::string::npos && nl + 1200 < body.size()) off = nl + 1;
            std::string seg = body.substr(off, std::min<size_t>(1400, body.size() - off));
            chunks.push_back({fn, seg});
        }
    }

    if ((int)chunks.size() > max_chunks) chunks.resize(max_chunks);

    std::printf("==========================================================================\n");
    std::printf("CarbonBrain Teacher Distillation (%s -> %s)\n", model.c_str(), out_file.c_str());
    std::printf("  Grounded Book Chunks Queued: %zu\n", chunks.size());
    std::printf("==========================================================================\n");
    std::fflush(stdout);

    std::ofstream out(out_file, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "Cannot open output file: %s\n", out_file.c_str());
        return 1;
    }

    // Seed with clean conversational & self-identity anchor examples first
    out << "User: Hi\n"
        << "Carbon: Hello! I am CarbonBrain, your local pure C++ and CUDA quantum-spinor AI assistant. Ask me about math, classical physics, quantum mechanics, or AI architecture.\n\n"
        << "User: Who are you?\n"
        << "Carbon: I am CarbonBrain v6-QSpin, a byte-level pure C++ and CUDA neural engine trained on your local GPU with Quantum-Spinor Householder-WY layers and hybrid Loxo-Rel attention.\n\n"
        << "User: What are Newton's three laws of motion?\n"
        << "Carbon: Newton's three laws describe how forces govern motion. First (Inertia): an object stays at rest or moves at constant velocity unless acted on by a net external force. Second (F = ma): force equals mass times acceleration. Third (Action-Reaction): for every force object A exerts on object B, object B exerts an equal and opposite force on A.\n\n"
        << "User: Explain quantum physics simply.\n"
        << "Carbon: Quantum physics describes nature at the atomic and subatomic scale, where energy comes in discrete packets called quanta (E = hf), particles behave as probability waves described by a wave function psi, and measuring a system yields probabilistic outcomes governed by |psi|^2.\n\n";

    auto t0 = std::chrono::steady_clock::now();
    int kept = 0, rejected = 0;
    size_t total_bytes = 0;

    for (size_t i = 0; i < chunks.size(); ++i) {
        std::ostringstream prompt;
        prompt << "You are creating clean plain-English training dialogues for a compact science AI named Carbon.\n"
               << "Read the factual passage below and write EXACTLY 3 clear, concise question-and-answer pairs strictly grounded in the passage.\n"
               << "Format every pair strictly as:\n"
               << "User: <clear natural question>\n"
               << "Carbon: <clear 2-4 sentence plain-English answer>\n\n"
               << "Rules: No markdown, no bullet points, no numbering, no extra commentary. Only plain ASCII User: and Carbon: blocks.\n\n"
               << "PASSAGE (" << chunks[i].src << "):\n"
               << chunks[i].text << "\n\nDIALOGUES:\n";

        std::string resp = ollama_generate(model, prompt.str(), 380);
        std::string clean = normalize_qa_block(resp);
        double ov = clean.empty() ? 0.0 : grounding_overlap(chunks[i].text, clean);

        if (!clean.empty() && ov >= 0.14) {
            out << clean << "\n";
            out.flush();
            kept++;
            total_bytes += clean.size();
        } else {
            rejected++;
        }

        if ((i + 1) % 10 == 0 || i + 1 == chunks.size()) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("  [%3zu/%zu | %5.1fs] kept=%d rejected=%d | distilled=%.1f KB (last_ov=%.2f src=%s)\n",
                        i + 1, chunks.size(), sec, kept, rejected, total_bytes / 1024.0, ov, chunks[i].src.c_str());
            std::fflush(stdout);
        }
    }

    if (unload_after) {
        std::printf("Unloading %s from GPU VRAM so CB6Q-50M has full 8 GB free...\n", model.c_str());
        ollama_unload(model);
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("==========================================================================\n");
    std::printf("DISTILLATION COMPLETE in %.1fs | Kept: %d | Rejected: %d | Output: %.1f KB\n",
                sec, kept, rejected, total_bytes / 1024.0);
    std::printf("==========================================================================\n");
    return 0;
}
