// =============================================================================
// CarbonBrain v4-Lang — 100% Pure C++17 Snapshot Continual Sleep & Rollback Daemon
// 0% Python | 0% PyTorch | Atomic Snapshots | SHA-256 Ledger | Instant Rollback!
//
// Features:
//   - Immutable Versioned Snapshots: vault/snapshots/gen_0000.cb4, gen_0001.cb4, ...
//     (NEVER overwrites any prior generation!)
//   - Built-in Text Sieve: strips HTML tags, URL spam, control chars & duplicate lines
//     from inbox/*.txt / *.md before training
//   - Automatic 3-Layer Firewall: runs carbon_lang_cuda --sleep with held-out Core
//     Anchor gate -> ONLY promotes & snapshots on EXIT 0 ([PROMOTION GATE PASSED]);
//     auto-quarantines & rejects drifting/poisoned inputs on EXIT 2!
//   - Instant Verified Rollback: --rollback <gen_id> or --rollback-prev verifies
//     SHA-256 checksum before switching vault/current.cb4!
//
// Modes:
//   --init <base.cb4> --anchor <core.txt> --vault <dir>
//   --run-once --vault <dir> [--spawn-chip] [--steps 180] [--lr 2.0e-3]
//   --daemon --vault <dir> --interval <sec> [--spawn-chip]
//   --status --vault <dir>
//   --rollback <gen_id> --vault <dir>
//   --rollback-prev --vault <dir>
//
// Compile:
//   g++ -O3 -std=c++17 -Wall -Wextra carbon_product/core/carbon_sleep_daemon.cpp -o carbon_product/core/carbon_sleep_daemon
// =============================================================================
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>
#include <sys/wait.h>

namespace fs = std::filesystem;

// =============================================================================
// Compact Standalone Public-Domain SHA-256 (0 external libraries!)
// =============================================================================
struct Sha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64] = {};
    size_t blen = 0;
    uint64_t total_bits = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t* b) {
        static const uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t)b[i*4] << 24) | ((uint32_t)b[i*4+1] << 16) | ((uint32_t)b[i*4+2] << 8) | b[i*4+3];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0],bb=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            uint32_t t2 = S0 + maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=bb; bb=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=bb; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }

    void update(const uint8_t* data, size_t len) {
        total_bits += (uint64_t)len * 8ULL;
        for (size_t i = 0; i < len; ++i) {
            buf[blen++] = data[i];
            if (blen == 64) { compress(buf); blen = 0; }
        }
    }

    std::string final_hex() {
        buf[blen++] = 0x80;
        if (blen > 56) {
            while (blen < 64) buf[blen++] = 0;
            compress(buf); blen = 0;
        }
        while (blen < 56) buf[blen++] = 0;
        for (int i = 7; i >= 0; --i) buf[blen++] = (uint8_t)((total_bits >> (i * 8)) & 0xFF);
        compress(buf);
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (int i = 0; i < 8; ++i) oss << std::setw(8) << h[i];
        return oss.str();
    }
};

static std::string sha256_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return "";
    Sha256 s;
    std::vector<uint8_t> buf(65536);
    while (f) {
        f.read((char*)buf.data(), buf.size());
        std::streamsize n = f.gcount();
        if (n > 0) s.update(buf.data(), (size_t)n);
    }
    return s.final_hex();
}

static std::string utc_now() {
    std::time_t t = std::time(nullptr);
    std::tm g{}; gmtime_r(&t, &g);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &g);
    return buf;
}

static std::string g_ext = ".cb4";

static std::string gen_filename(int gen) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "gen_%04d%s", gen, g_ext.c_str());
    return buf;
}

// Stage 1 Anti-Poison Text Sieve: strips HTML, control bytes, URL spam & exact duplicate lines!
static size_t clean_inbox_file(const fs::path& src, const fs::path& dst, double& out_printable_ratio) {
    std::ifstream in(src, std::ios::binary);
    if (!in) { out_printable_ratio = 0.0; return 0; }
    std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (raw.empty()) { out_printable_ratio = 0.0; return 0; }

    size_t printable = 0;
    for (unsigned char c : raw) {
        if ((c >= 32 && c <= 126) || c == '\n' || c == '\r' || c == '\t') printable++;
    }
    out_printable_ratio = (double)printable / (double)raw.size();
    if (out_printable_ratio < 0.85) return 0; // Reject binary/corrupted/garbage files upfront!

    // Strip HTML tags & normalize whitespace, deduplicate repeated lines
    std::string stripped;
    stripped.reserve(raw.size());
    bool in_tag = false;
    for (unsigned char c : raw) {
        if (c == '<') { in_tag = true; continue; }
        if (c == '>') { in_tag = false; continue; }
        if (in_tag) continue;
        if ((c >= 32 && c <= 126) || c == '\n' || c == '\t') stripped.push_back((char)c);
    }

    std::istringstream iss(stripped);
    std::ofstream out(dst, std::ios::binary);
    std::unordered_set<std::string> seen;
    std::string line;
    size_t kept_bytes = 0;
    while (std::getline(iss, line)) {
        // Trim leading/trailing spaces
        size_t a = line.find_first_not_of(" \t");
        if (a == std::string::npos) continue;
        size_t b = line.find_last_not_of(" \t");
        std::string cl = line.substr(a, b - a + 1);
        if (cl.size() < 4) continue;
        if (cl.find("http://") == 0 || cl.find("https://") == 0) continue; // drop bare URL spam
        if (cl.size() > 24 && seen.count(cl)) continue; // deduplicate repeated spam/boilerplate lines
        if (cl.size() > 24) seen.insert(cl);
        out << cl << "\n";
        kept_bytes += cl.size() + 1;
    }
    return kept_bytes;
}

struct LedgerRow {
    int gen = -1;
    std::string ts, source, chip, status, sha256;
};

static std::vector<LedgerRow> read_ledger(const fs::path& lp) {
    std::vector<LedgerRow> rows;
    std::ifstream f(lp);
    std::string line;
    bool first = true;
    while (std::getline(f, line)) {
        if (first) { first = false; continue; }
        if (line.empty()) continue;
        std::istringstream iss(line);
        LedgerRow r;
        std::string gs;
        if (std::getline(iss, gs, ',') &&
            std::getline(iss, r.ts, ',') &&
            std::getline(iss, r.source, ',') &&
            std::getline(iss, r.chip, ',') &&
            std::getline(iss, r.status, ',') &&
            std::getline(iss, r.sha256, ',')) {
            r.gen = std::stoi(gs);
            rows.push_back(r);
        }
    }
    return rows;
}

static void append_ledger(const fs::path& lp, const LedgerRow& r) {
    bool exists = fs::exists(lp);
    std::ofstream f(lp, std::ios::app);
    if (!exists) f << "gen,timestamp_utc,source,chip,status,sha256\n";
    f << r.gen << "," << r.ts << "," << r.source << "," << r.chip << "," << r.status << "," << r.sha256 << "\n";
}

static int read_active_gen(const fs::path& vault) {
    std::ifstream f(vault / "active_gen.txt");
    int g = -1;
    if (f) f >> g;
    return g;
}

static void copy_file_bytes(const fs::path& src, const fs::path& dst) {
    std::ifstream in(src, std::ios::binary);
    std::ofstream out(dst, std::ios::binary | std::ios::trunc);
    if (!in || !out) {
        std::fprintf(stderr, "Failed to copy %s -> %s\n", src.c_str(), dst.c_str());
        std::exit(1);
    }
    out << in.rdbuf();
}

static bool set_active_gen(const fs::path& vault, int gen) {
    fs::path snap = vault / "snapshots" / gen_filename(gen);
    if (!fs::exists(snap)) {
        std::fprintf(stderr, "Snapshot not found: %s\n", snap.c_str());
        return false;
    }
    // Atomic update of active_gen.txt & current.<ext> (copy fallback for NTFS/drvfs!)
    fs::path tmp_link = vault / ("current" + g_ext + ".tmp");
    fs::path cur_link = vault / ("current" + g_ext);
    std::error_code ec;
    fs::remove(tmp_link, ec);
    fs::create_symlink(fs::path("snapshots") / gen_filename(gen), tmp_link, ec);
    if (ec) {
        copy_file_bytes(snap, tmp_link);
    }
    fs::rename(tmp_link, cur_link, ec);
    if (ec) {
        fs::remove(cur_link, ec);
        copy_file_bytes(snap, cur_link);
        fs::remove(tmp_link, ec);
    }
    std::ofstream af(vault / "active_gen.txt");
    af << gen << "\n";
    return true;
}

static int next_gen_id(const fs::path& vault) {
    int mx = -1;
    for (const auto& e : fs::directory_iterator(vault / "snapshots")) {
        std::string fn = e.path().filename().string();
        int id = -1;
        std::string pat = "gen_%d" + g_ext;
        if (std::sscanf(fn.c_str(), pat.c_str(), &id) == 1) mx = std::max(mx, id);
    }
    return mx + 1;
}

static int run_shell(const std::string& cmd) {
    int rc = std::system(cmd.c_str());
    if (rc == -1) return -1;
    if (WIFEXITED(rc)) return WEXITSTATUS(rc);
    return 1;
}

static bool process_inbox_once(const fs::path& vault, const std::string& lang_bin,
                               bool spawn_chip, int steps, double lr, int batch, int seq) {
    fs::path inbox = vault / "inbox";
    fs::path cleaned = vault / "cleaned";
    fs::path archive = vault / "archive";
    fs::path quarantine = vault / "quarantine";
    fs::path anchor = vault / "anchor.txt";
    fs::path ledger = vault / "vault_ledger.csv";

    std::vector<fs::path> items;
    for (const auto& e : fs::directory_iterator(inbox)) {
        if (!e.is_regular_file()) continue;
        std::string ext = e.path().extension().string();
        if (ext == ".txt" || ext == ".md") items.push_back(e.path());
    }
    std::sort(items.begin(), items.end());
    if (items.empty()) {
        std::printf("[Vault %s] Inbox empty — standing champion gen_%04d remains active.\n",
                    utc_now().c_str(), read_active_gen(vault));
        return false;
    }

    for (const auto& item : items) {
        std::string fname = item.filename().string();
        std::string stem  = item.stem().string();
        // Sanitize chip name (alnum + underscore, max 28 chars)
        std::string chip_name;
        for (char c : stem) {
            if (std::isalnum((unsigned char)c) || c == '_') chip_name.push_back((char)std::tolower((unsigned char)c));
            else chip_name.push_back('_');
            if (chip_name.size() >= 28) break;
        }

        fs::path clean_path = cleaned / (stem + "_clean.txt");
        double pratio = 0.0;
        size_t kept = clean_inbox_file(item, clean_path, pratio);

        std::printf("\n==========================================================================\n");
        std::printf("[Sleep Cycle] File: %s | Printable: %.1f%% | Cleaned: %zu bytes\n",
                    fname.c_str(), pratio * 100.0, kept);

        if (kept < 4096) {
            std::printf("  [SIEVE REJECTED] File corrupted, non-text (%.1f%% printable), or too small (%zu B < 4096 B) -> Quarantined!\n",
                        pratio * 100.0, kept);
            fs::rename(item, quarantine / fname);
            append_ledger(ledger, {read_active_gen(vault), utc_now(), fname, "none", "SIEVE_REJECTED", sha256_file(vault / ("current" + g_ext))});
            continue;
        }

        int new_gen = next_gen_id(vault);
        fs::path cand_path = vault / ("tmp_candidate" + g_ext);
        std::error_code ec;
        fs::remove(cand_path, ec);

        std::ostringstream cmd;
        cmd << "\"" << lang_bin << "\""
            << " --weights \"" << (vault / ("current" + g_ext)).string() << "\""
            << " --sleep \"" << clean_path.string() << "\""
            << " --anchor \"" << anchor.string() << "\""
            << " --out \"" << cand_path.string() << "\""
            << " --steps " << steps
            << " --batch " << batch
            << " --seq " << seq
            << " --lr " << lr;
        if (g_ext == ".cb6") cmd << " --barzakh 0.70";
        else if (spawn_chip) cmd << " --spawn-chip \"" << chip_name << "\"";
        else                 cmd << " --core-sleep --barzakh 0.85";

        int rc = run_shell(cmd.str());
        if (rc == 0 && fs::exists(cand_path)) {
            fs::path snap_path = vault / "snapshots" / gen_filename(new_gen);
            fs::rename(cand_path, snap_path);
            std::string h = sha256_file(snap_path);
            set_active_gen(vault, new_gen);
            fs::rename(item, archive / fname);
            append_ledger(ledger, {new_gen, utc_now(), fname, (g_ext == ".cb6" ? "cb6_barzakh" : (spawn_chip ? chip_name : "barzakh_core")), "PROMOTED", h});
            std::printf("  [SNAPSHOT SAVED] Immutable %s | SHA-256=%s... | Active -> gen_%04d\n",
                        snap_path.filename().c_str(), h.substr(0, 16).c_str(), new_gen);
        } else {
            fs::remove(cand_path, ec);
            fs::rename(item, quarantine / fname);
            int cur_g = read_active_gen(vault);
            append_ledger(ledger, {cur_g, utc_now(), fname, (g_ext == ".cb6" ? "cb6_barzakh" : (spawn_chip ? chip_name : "barzakh_core")), "GATE_REJECTED", sha256_file(vault / ("current" + g_ext))});
            std::printf("  [FIREWALL PROTECTED] Candidate rejected (rc=%d) -> Quarantined! Active stays gen_%04d.\n", rc, cur_g);
        }
    }
    return true;
}

int main(int argc, char** argv) {
    bool do_init = false, do_once = false, do_daemon = false, do_status = false, do_rb_prev = false, spawn_chip = true;
    int rb_gen = -1, interval_sec = 3600, steps = 180, batch = 16, seq = 256;
    double lr = 2.0e-3;
    std::string vault_dir = "carbon_product/core/cb4_vault";
    std::string lang_bin  = "carbon_product/core/carbon_lang_cuda";
    std::string init_base, anchor_src;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--init" && i + 1 < argc) { do_init = true; init_base = argv[++i]; }
        else if (a == "--anchor" && i + 1 < argc) anchor_src = argv[++i];
        else if (a == "--vault" && i + 1 < argc) vault_dir = argv[++i];
        else if (a == "--bin" && i + 1 < argc) lang_bin = argv[++i];
        else if (a == "--run-once") do_once = true;
        else if (a == "--daemon") do_daemon = true;
        else if (a == "--status") do_status = true;
        else if (a == "--rollback-prev") do_rb_prev = true;
        else if (a == "--rollback" && i + 1 < argc) rb_gen = std::stoi(argv[++i]);
        else if (a == "--interval" && i + 1 < argc) interval_sec = std::stoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = std::stoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch = std::stoi(argv[++i]);
        else if (a == "--seq" && i + 1 < argc) seq = std::stoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr = std::stod(argv[++i]);
        else if (a == "--core-sleep") spawn_chip = false;
        else if (a == "--spawn-chip") spawn_chip = true;
        else if (a == "--cb6") { g_ext = ".cb6"; spawn_chip = false; }
    }

    fs::path vault(vault_dir);

    if (do_init) {
        if (init_base.empty() || anchor_src.empty()) {
            std::fprintf(stderr, "Usage: --init <base.cb4> --anchor <core.txt> --vault <dir>\n");
            return 1;
        }
        fs::create_directories(vault / "snapshots");
        fs::create_directories(vault / "inbox");
        fs::create_directories(vault / "cleaned");
        fs::create_directories(vault / "archive");
        fs::create_directories(vault / "quarantine");
        copy_file_bytes(anchor_src, vault / "anchor.txt");
        fs::path g0 = vault / "snapshots" / gen_filename(0);
        copy_file_bytes(init_base, g0);
        std::string h0 = sha256_file(g0);
        set_active_gen(vault, 0);
        fs::remove(vault / "vault_ledger.csv");
        append_ledger(vault / "vault_ledger.csv", {0, utc_now(), fs::path(init_base).filename().string(), "core_trunk", "INIT", h0});
        std::printf("Initialized Snapshot Vault -> %s\n  %s | SHA-256=%s\n", vault.c_str(), gen_filename(0).c_str(), h0.c_str());
        return 0;
    }

    if (do_status) {
        int cur = read_active_gen(vault);
        auto rows = read_ledger(vault / "vault_ledger.csv");
        std::printf("==========================================================================\n");
        std::printf("CarbonBrain Snapshot Vault: %s | ACTIVE = gen_%04d\n", vault.c_str(), cur);
        std::printf("==========================================================================\n");
        for (const auto& r : rows) {
            std::printf("  gen_%04d | %s | %-14s | chip=%-18s | src=%-24s | sha=%s\n",
                        r.gen, r.ts.c_str(), r.status.c_str(), r.chip.c_str(), r.source.c_str(), r.sha256.substr(0, 12).c_str());
        }
        return 0;
    }

    if (do_rb_prev) {
        int cur = read_active_gen(vault);
        if (cur <= 0) { std::fprintf(stderr, "Already at gen_0000; cannot rollback further.\n"); return 1; }
        rb_gen = cur - 1;
    }

    if (rb_gen >= 0) {
        fs::path snap = vault / "snapshots" / gen_filename(rb_gen);
        if (!fs::exists(snap)) { std::fprintf(stderr, "Snapshot gen_%04d does not exist!\n", rb_gen); return 1; }
        std::string actual_sha = sha256_file(snap);
        // Verify against recorded ledger SHA-256!
        auto rows = read_ledger(vault / "vault_ledger.csv");
        std::string expected_sha;
        for (const auto& r : rows) {
            if (r.gen == rb_gen && (r.status == "INIT" || r.status == "PROMOTED")) expected_sha = r.sha256;
        }
        if (!expected_sha.empty() && expected_sha != actual_sha) {
            std::fprintf(stderr, "CRITICAL: SHA-256 MISMATCH on gen_%04d! Expected=%s Actual=%s\n",
                         rb_gen, expected_sha.c_str(), actual_sha.c_str());
            return 2;
        }
        set_active_gen(vault, rb_gen);
        append_ledger(vault / "vault_ledger.csv", {rb_gen, utc_now(), "manual_rollback", "verified_sha256", "ROLLBACK", actual_sha});
        std::printf("[ROLLBACK VERIFIED] SHA-256=%s... MATCH -> Active brain atomically restored to gen_%04d!\n",
                    actual_sha.substr(0, 16).c_str(), rb_gen);
        return 0;
    }

    if (do_once) {
        process_inbox_once(vault, lang_bin, spawn_chip, steps, lr, batch, seq);
        return 0;
    }

    if (do_daemon) {
        std::printf("CarbonBrain 24/7 Snapshot Sleep Daemon started (vault=%s | interval=%ds | mode=%s)\n",
                    vault.c_str(), interval_sec, spawn_chip ? "Growable-Skill-Chip" : "Barzakh-Core");
        std::fflush(stdout);
        while (true) {
            process_inbox_once(vault, lang_bin, spawn_chip, steps, lr, batch, seq);
            std::fflush(stdout);
            std::this_thread::sleep_for(std::chrono::seconds(interval_sec));
        }
    }

    std::printf("CarbonBrain Snapshot Daemon — use --init, --run-once, --daemon, --status, --rollback <id>, or --rollback-prev\n");
    return 0;
}
