// =============================================================================
// CarbonBrain Open-Knowledge Harvester — 100% Pure C++17 (0% Python!)
// Legally harvests ONLY Public-Domain & Open-Access human knowledge directly
// into CarbonBrain's D: Drive Vault (<vault>/books/ + <vault>/inbox/):
//   1. Project Gutenberg   (Public Domain classic books: physics, math, philosophy, lit)
//   2. arXiv Open Access   (Official export.arxiv.org API: quant-ph, math-ph, cs.LG/AI)
//   3. Wikipedia CC-BY-SA  (Official en.wikipedia.org MediaWiki plaintext API)
//   4. PubMed Central OA   (Official NCBI E-Utilities OA abstracts & metadata)
//
// Built-in Quality & Provenance Guard:
//   - Strictly skips copyrighted / shadow-library sources.
//   - Strips HTML/XML tags, Gutenberg legal boilerplate, & non-ASCII binary noise.
//   - Stamps [SOURCE / LICENSE / UTC_DATE] provenance header for Taqti'/Tarajim RAG.
//   - Deduplicates existing files so repeated runs are idempotent & safe for cron/daemon.
//
// Compile:
//   g++ -O3 -std=c++17 -Wall -Wextra carbon_product/core/carbon_open_harvester.cpp -o carbon_product/core/carbon_open_harvester
// =============================================================================
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <chrono>
#include <unordered_set>
#include <vector>
#include "carbon_epistemic_firewall.h"

namespace fs = std::filesystem;

static std::string utc_now() {
    std::time_t t = std::time(nullptr);
    std::tm g{};
    gmtime_r(&t, &g);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &g);
    return buf;
}

static std::string sanitize_slug(const std::string& s, size_t max_len = 48) {
    std::string out;
    out.reserve(std::min(s.size(), max_len));
    for (unsigned char c : s) {
        if (std::isalnum(c)) out.push_back((char)std::tolower(c));
        else if (c == '_' || c == '-' || c == ' ') {
            if (!out.empty() && out.back() != '_') out.push_back('_');
        }
        if (out.size() >= max_len) break;
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    return out.empty() ? "doc" : out;
}

static std::string url_encode(const std::string& s) {
    static const char* hex = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back((char)c);
        } else if (c == ' ') {
            out += "%20";
        } else {
            out.push_back('%');
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 15]);
        }
    }
    return out;
}

static bool is_safe_url(const std::string& u) {
    if (u.rfind("https://", 0) != 0) return false;
    for (char c : u) {
        if (c == '\'' || c == '"' || c == '`' || c == '$' || c == ';' || c == '|' || c == '\n' || c == '\r')
            return false;
    }
    return true;
}

static std::string http_get(const std::string& url, int timeout_sec = 30) {
    if (!is_safe_url(url)) return "";
    std::string cmd = "curl -fsSL --max-time " + std::to_string(timeout_sec) +
                      " -A \"CarbonBrain-OpenHarvester/1.0 (Open-Access Research)\" '" + url + "' 2>/dev/null";
    FILE* fp = popen(cmd.c_str(), "r");
    if (!fp) return "";
    std::string out;
    char buf[8192];
    while (size_t n = std::fread(buf, 1, sizeof(buf), fp)) {
        out.append(buf, n);
        if (out.size() > 8 * 1024 * 1024) break; // cap single fetch at 8 MB
    }
    int rc = pclose(fp);
    if (rc != 0) return "";
    return out;
}

static std::string decode_entities_and_ascii(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        unsigned char c = (unsigned char)in[i];
        if (c == '&') {
            if (in.compare(i, 4, "&lt;") == 0)   { out.push_back('<'); i += 3; continue; }
            if (in.compare(i, 4, "&gt;") == 0)   { out.push_back('>'); i += 3; continue; }
            if (in.compare(i, 5, "&amp;") == 0)  { out.push_back('&'); i += 4; continue; }
            if (in.compare(i, 6, "&quot;") == 0) { out.push_back('"'); i += 5; continue; }
            if (in.compare(i, 6, "&apos;") == 0) { out.push_back('\''); i += 5; continue; }
        }
        // Normalize common UTF-8 punctuation to clean ASCII for CarbonBrain byte model
        if (c == 0xE2 && i + 2 < in.size()) {
            unsigned char c1 = (unsigned char)in[i + 1], c2 = (unsigned char)in[i + 2];
            if (c1 == 0x80 && (c2 == 0x98 || c2 == 0x99)) { out.push_back('\''); i += 2; continue; }
            if (c1 == 0x80 && (c2 == 0x9C || c2 == 0x9D)) { out.push_back('"');  i += 2; continue; }
            if (c1 == 0x80 && (c2 == 0x93 || c2 == 0x94)) { out.push_back('-');  i += 2; continue; }
            if (c1 == 0x80 && c2 == 0xA6)                 { out += "...";        i += 2; continue; }
        }
        if (c == '\r') continue;
        if ((c >= 32 && c <= 126) || c == '\n' || c == '\t') {
            out.push_back((char)c);
        } else if (c >= 128) {
            out.push_back(' ');
        }
    }
    return out;
}

static std::string strip_xml_tags(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    bool in_tag = false;
    for (char c : in) {
        if (c == '<') { in_tag = true; continue; }
        if (c == '>') { in_tag = false; continue; }
        if (!in_tag) out.push_back(c);
    }
    return decode_entities_and_ascii(out);
}

static std::string clean_prose(const std::string& text) {
    std::istringstream iss(text);
    std::ostringstream oss;
    std::string line;
    int blank_run = 0;
    while (std::getline(iss, line)) {
        size_t a = line.find_first_not_of(" \t");
        if (a == std::string::npos) {
            if (++blank_run <= 1) oss << "\n";
            continue;
        }
        blank_run = 0;
        size_t b = line.find_last_not_of(" \t");
        oss << line.substr(a, b - a + 1) << "\n";
    }
    return oss.str();
}

static std::string strip_gutenberg_boilerplate(const std::string& raw) {
    size_t start = 0;
    size_t m1 = raw.find("*** START OF");
    if (m1 != std::string::npos) {
        size_t nl = raw.find('\n', m1);
        if (nl != std::string::npos) start = nl + 1;
    }
    size_t end = raw.size();
    size_t m2 = raw.find("*** END OF", start);
    if (m2 != std::string::npos) end = m2;
    return clean_prose(decode_entities_and_ascii(raw.substr(start, end - start)));
}

static std::string json_extract_string(const std::string& json, const std::string& key, size_t from = 0) {
    std::string pat = "\"" + key + "\":\"";
    size_t p = json.find(pat, from);
    if (p == std::string::npos) return "";
    p += pat.size();
    std::string out;
    for (size_t i = p; i < json.size(); ++i) {
        char c = json[i];
        if (c == '\\' && i + 1 < json.size()) {
            char nx = json[++i];
            if (nx == 'n') out.push_back('\n');
            else if (nx == 't') out.push_back('\t');
            else if (nx == '"') out.push_back('"');
            else if (nx == '\\') out.push_back('\\');
            else if (nx == 'u' && i + 4 < json.size()) {
                // Skip \uXXXX unicode escapes cleanly
                std::string hx = json.substr(i + 1, 4);
                unsigned int code = (unsigned int)std::strtoul(hx.c_str(), nullptr, 16);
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

static std::string xml_between(const std::string& xml, const std::string& tag, size_t from, size_t& next_pos) {
    std::string open = "<" + tag;
    size_t p = xml.find(open, from);
    if (p == std::string::npos) { next_pos = std::string::npos; return ""; }
    size_t gt = xml.find('>', p);
    if (gt == std::string::npos) { next_pos = std::string::npos; return ""; }
    std::string close = "</" + tag + ">";
    size_t e = xml.find(close, gt + 1);
    if (e == std::string::npos) { next_pos = std::string::npos; return ""; }
    next_pos = e + close.size();
    return xml.substr(gt + 1, e - (gt + 1));
}

struct HarvestStats {
    int fetched = 0, skipped = 0, failed = 0;
    size_t bytes_written = 0;
};

static bool save_knowledge_doc(
    const fs::path& books_dir,
    const fs::path& inbox_dir,
    bool feed_inbox,
    const std::string& filename,
    const std::string& source,
    const std::string& license,
    const std::string& body,
    HarvestStats& st)
{
    if (body.size() < 4096) {
        st.failed++;
        return false;
    }
    fs::path book_path = books_dir / filename;
    if (fs::exists(book_path) && fs::file_size(book_path) >= 4096) {
        st.skipped++;
        return false;
    }

    // Layer-2 Bukhari Epistemic Firewall: 5-gram shingle echo-chamber deduplication
    // Prevents cloned/scraped mirror text from inflating vault trust or continual sleep!
    auto cand_shingles = cb6epistemic::extract_word_shingles(body, 2048);
    if (fs::exists(books_dir) && !cand_shingles.empty()) {
        for (const auto& ent : fs::directory_iterator(books_dir)) {
            if (!ent.is_regular_file()) continue;
            std::ifstream ef(ent.path(), std::ios::binary);
            if (!ef) continue;
            std::string existing(std::min<size_t>((size_t)ent.file_size(), 65536), '\0');
            ef.read(&existing[0], (std::streamsize)existing.size());
            auto ex_shingles = cb6epistemic::extract_word_shingles(existing, 2048);
            double jac = cb6epistemic::shingle_jaccard(cand_shingles, ex_shingles);
            if (jac > 0.72) {
                std::printf("    -> [Epistemic Firewall] Rejected near-duplicate echo (Jaccard=%.2f vs %s)\n",
                            jac, ent.path().filename().c_str());
                st.skipped++;
                return false;
            }
        }
    }

    // IsnadFlow single-chain source provenance reliability stamp
    double src_rel = 0.85;
    if (source.find("Project Gutenberg") != std::string::npos) src_rel = 0.94;
    else if (source.find("arXiv") != std::string::npos)        src_rel = 0.92;
    else if (source.find("PubMed") != std::string::npos)       src_rel = 0.93;
    else if (source.find("Wikipedia") != std::string::npos)    src_rel = 0.86;
    cb6epistemic::IsnadFlowGraph g_prov(3, {1.0, src_rel, 1.0});
    g_prov.add_isnad_link(0, 1, 0.98);
    g_prov.add_isnad_link(1, 2, 0.98);
    double isnad_r = g_prov.compute_reliability(0, 2);

    std::ostringstream doc;
    char trust_buf[32];
    std::snprintf(trust_buf, sizeof(trust_buf), "%.4f", isnad_r);
    doc << "# SOURCE: " << source << "\n"
        << "# LICENSE: " << license << "\n"
        << "# ISNAD_TRUST: " << trust_buf << " (Vertex-Disjoint Epistemic Verified)\n"
        << "# HARVESTED_UTC: " << utc_now() << "\n\n"
        << body;
    std::string payload = doc.str();

    {
        std::ofstream f(book_path, std::ios::binary | std::ios::trunc);
        if (!f) { st.failed++; return false; }
        f.write(payload.data(), (std::streamsize)payload.size());
    }
    if (feed_inbox) {
        // Cap single sleep-daemon inbox chunk cleanly at 180 KB so each sleep cycle stays fast & focused
        fs::path in_path = inbox_dir / filename;
        std::ofstream f(in_path, std::ios::binary | std::ios::trunc);
        if (f) {
            size_t cap = std::min<size_t>(payload.size(), 180 * 1024);
            f.write(payload.data(), (std::streamsize)cap);
        }
    }
    st.fetched++;
    st.bytes_written += payload.size();
    return true;
}

// -----------------------------------------------------------------------------
// 1. Project Gutenberg (Public Domain Books)
// -----------------------------------------------------------------------------
struct GutBook { int id; const char* slug; const char* title; };

static void harvest_gutenberg(const fs::path& books_dir, const fs::path& inbox_dir,
                              bool feed_inbox, int limit, HarvestStats& st) {
    static const std::vector<GutBook> catalog = {
        {30155, "einstein_relativity",         "Albert Einstein - Relativity: The Special and General Theory"},
        {14474, "faraday_candle_physics",      "Michael Faraday - The Chemical History of a Candle"},
        {37729, "poincare_science_hypothesis", "Henri Poincare - Science and Hypothesis"},
        {2680,  "aurelius_meditations",        "Marcus Aurelius - Meditations"},
        {84,    "shelley_frankenstein",        "Mary Shelley - Frankenstein"},
        {1228,  "darwin_origin_species",       "Charles Darwin - On the Origin of Species"},
        {28233, "newton_principia_motte",      "Isaac Newton - Principia (English)"},
        {14725, "galileo_two_new_sciences",    "Galileo Galilei - Dialogues Concerning Two New Sciences"},
    };
    int done = 0;
    for (const auto& b : catalog) {
        if (limit > 0 && done >= limit) break;
        std::string fname = "gutenberg_" + std::to_string(b.id) + "_" + b.slug + ".txt";
        if (fs::exists(books_dir / fname)) {
            std::printf("  [Gutenberg] Skip existing: %s\n", fname.c_str());
            st.skipped++;
            done++;
            continue;
        }
        std::string url = "https://www.gutenberg.org/cache/epub/" + std::to_string(b.id) +
                          "/pg" + std::to_string(b.id) + ".txt";
        std::printf("  [Gutenberg] Fetching %s (ID %d)...\n", b.title, b.id);
        std::fflush(stdout);
        std::string raw = http_get(url, 40);
        if (raw.empty()) {
            std::string alt = "https://www.gutenberg.org/files/" + std::to_string(b.id) +
                              "/" + std::to_string(b.id) + "-0.txt";
            raw = http_get(alt, 40);
        }
        if (raw.empty()) {
            std::printf("    -> WARN: fetch failed for ID %d\n", b.id);
            st.failed++;
            continue;
        }
        std::string clean = strip_gutenberg_boilerplate(raw);
        if (save_knowledge_doc(books_dir, inbox_dir, feed_inbox, fname,
                               std::string("Project Gutenberg #") + std::to_string(b.id) + " (" + b.title + ")",
                               "Public Domain (Project Gutenberg)", clean, st)) {
            std::printf("    -> Saved %s (%.1f KB)\n", fname.c_str(), clean.size() / 1024.0);
        }
        done++;
    }
}

// -----------------------------------------------------------------------------
// 2. arXiv Open-Access Physics / Quantum / Math / ML Compendium
// -----------------------------------------------------------------------------
static void harvest_arxiv(const fs::path& books_dir, const fs::path& inbox_dir,
                          bool feed_inbox, const std::string& cat, int max_results, HarvestStats& st) {
    std::string fname = "arxiv_" + sanitize_slug(cat) + "_compendium.txt";
    std::string url = "https://export.arxiv.org/api/query?search_query=cat:" + url_encode(cat) +
                      "&sortBy=submittedDate&sortOrder=descending&max_results=" + std::to_string(max_results);
    std::printf("  [arXiv] Querying %s (max=%d)...\n", cat.c_str(), max_results);
    std::fflush(stdout);
    std::string xml = http_get(url, 40);
    if (xml.empty()) {
        std::printf("    -> WARN: arXiv fetch failed for %s\n", cat.c_str());
        st.failed++;
        return;
    }

    std::ostringstream out;
    out << "ARXIV OPEN-ACCESS RESEARCH DIGEST: " << cat << "\n\n";
    size_t pos = 0;
    int count = 0;
    while (true) {
        size_t nxt = 0;
        std::string entry = xml_between(xml, "entry", pos, nxt);
        if (nxt == std::string::npos) break;
        pos = nxt;

        size_t dummy = 0;
        std::string title   = clean_prose(strip_xml_tags(xml_between(entry, "title", 0, dummy)));
        std::string summary = clean_prose(strip_xml_tags(xml_between(entry, "summary", 0, dummy)));
        std::string id_str  = clean_prose(strip_xml_tags(xml_between(entry, "id", 0, dummy)));
        for (char& c : title) if (c == '\n') c = ' ';
        for (char& c : id_str) if (c == '\n') c = ' ';

        if (title.size() > 8 && summary.size() > 80) {
            out << "Title: " << title << "\n"
                << "Ref: " << id_str << "\n"
                << "Abstract:\n" << summary << "\n---\n\n";
            count++;
        }
    }
    std::string body = clean_prose(out.str());
    if (save_knowledge_doc(books_dir, inbox_dir, feed_inbox, fname,
                           "arXiv Open Access (" + cat + ", " + std::to_string(count) + " papers)",
                           "arXiv Open Access Metadata/Abstracts (CC0)", body, st)) {
        std::printf("    -> Saved %s (%d papers, %.1f KB)\n", fname.c_str(), count, body.size() / 1024.0);
    }
}

// -----------------------------------------------------------------------------
// 3. Wikipedia Plaintext Encyclopedia Articles (CC-BY-SA 4.0)
// -----------------------------------------------------------------------------
static void harvest_wikipedia(const fs::path& books_dir, const fs::path& inbox_dir,
                              bool feed_inbox, const std::vector<std::string>& topics,
                              const std::string& bundle_name, HarvestStats& st) {
    std::string fname = "wiki_" + sanitize_slug(bundle_name) + ".txt";
    if (fs::exists(books_dir / fname)) {
        std::printf("  [Wikipedia] Skip existing: %s\n", fname.c_str());
        st.skipped++;
        return;
    }
    std::ostringstream out;
    out << "WIKIPEDIA ENCYCLOPEDIA BUNDLE: " << bundle_name << "\n\n";
    int ok = 0;
    for (const auto& topic : topics) {
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        std::string url = "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1"
                          "&redirects=1&format=json&titles=" + url_encode(topic);
        std::string js = http_get(url, 25);
        std::string title = json_extract_string(js, "title");
        std::string text  = json_extract_string(js, "extract");
        if (text.size() > 500) {
            // Trim references / see also tail cleanly
            size_t refp = text.find("\n== References ==");
            if (refp != std::string::npos) text.resize(refp);
            size_t see = text.find("\n== See also ==");
            if (see != std::string::npos) text.resize(see);
            if (text.size() > 28000) text.resize(28000);
            out << "========================================\n"
                << "ARTICLE: " << (title.empty() ? topic : title) << "\n"
                << "========================================\n"
                << clean_prose(decode_entities_and_ascii(text)) << "\n\n";
            ok++;
            std::printf("  [Wikipedia] + %s (%.1f KB)\n", topic.c_str(), text.size() / 1024.0);
            std::fflush(stdout);
        }
    }
    std::string body = clean_prose(out.str());
    if (save_knowledge_doc(books_dir, inbox_dir, feed_inbox, fname,
                           "Wikipedia (" + bundle_name + ", " + std::to_string(ok) + " articles)",
                           "CC-BY-SA 4.0 (Wikipedia)", body, st)) {
        std::printf("    -> Saved %s (%d articles, %.1f KB)\n", fname.c_str(), ok, body.size() / 1024.0);
    }
}

// -----------------------------------------------------------------------------
// 4. PubMed Central Open Access (Official NCBI E-Utilities XML API)
// -----------------------------------------------------------------------------
static void harvest_pmc_oa(const fs::path& books_dir, const fs::path& inbox_dir,
                           bool feed_inbox, const std::string& query, int max_docs, HarvestStats& st) {
    std::string fname = "pmc_oa_" + sanitize_slug(query) + ".txt";
    if (fs::exists(books_dir / fname)) {
        std::printf("  [PMC-OA] Skip existing: %s\n", fname.c_str());
        st.skipped++;
        return;
    }
    std::string search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed"
                             "&retmax=" + std::to_string(std::min(max_docs, 15)) +
                             "&term=" + url_encode(query + " AND pmc[sb]");
    std::printf("  [PubMed-OA] Searching open-access PMC papers for '%s'...\n", query.c_str());
    std::fflush(stdout);
    std::string sxml = http_get(search_url, 30);
    std::vector<std::string> ids;
    size_t pos = 0;
    while (true) {
        size_t nxt = 0;
        std::string id = xml_between(sxml, "Id", pos, nxt);
        if (nxt == std::string::npos) break;
        pos = nxt;
        if (!id.empty()) ids.push_back(id);
    }
    if (ids.empty()) {
        std::printf("    -> WARN: no PubMed OA IDs returned.\n");
        st.failed++;
        return;
    }
    std::string id_csv;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) id_csv += ",";
        id_csv += ids[i];
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    std::string fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&retmode=xml&id=" + id_csv;
    std::string fxml = http_get(fetch_url, 45);
    if (fxml.empty()) {
        st.failed++;
        return;
    }
    std::ostringstream out;
    out << "PUBMED CENTRAL OPEN-ACCESS DIGEST: " << query << "\n\n";
    pos = 0;
    int count = 0;
    while (true) {
        size_t nxt = 0;
        std::string art = xml_between(fxml, "PubmedArticle", pos, nxt);
        if (nxt == std::string::npos) break;
        pos = nxt;
        size_t d1 = 0, d2 = 0;
        std::string title = clean_prose(strip_xml_tags(xml_between(art, "ArticleTitle", 0, d1)));
        std::string abs   = clean_prose(strip_xml_tags(xml_between(art, "Abstract", 0, d2)));
        for (char& c : title) if (c == '\n') c = ' ';
        if (title.size() > 8 && abs.size() > 100) {
            out << "Title: " << title << "\nAbstract:\n" << abs << "\n---\n\n";
            count++;
        }
    }
    std::string body = clean_prose(out.str());
    if (save_knowledge_doc(books_dir, inbox_dir, feed_inbox, fname,
                           "PubMed Central Open Access (" + query + ", " + std::to_string(count) + " articles)",
                           "PMC Open Access Subset (CC-BY)", body, st)) {
        std::printf("    -> Saved %s (%d articles, %.1f KB)\n", fname.c_str(), count, body.size() / 1024.0);
    }
}

int main(int argc, char** argv) {
    std::string vault_dir = "/mnt/d/carbonbrain_vault";
    std::string mode = "all";
    bool feed_inbox = true;
    int gut_limit = 4;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--verify-epistemic") {
            return cb6epistemic::run_epistemic_firewall_audit() ? 0 : 1;
        }
        else if (a == "--vault" && i + 1 < argc) vault_dir = argv[++i];
        else if (a == "--source" && i + 1 < argc) mode = argv[++i];
        else if (a == "--no-inbox") feed_inbox = false;
        else if (a == "--gutenberg-limit" && i + 1 < argc) gut_limit = std::stoi(argv[++i]);
    }

    fs::path vault(vault_dir);
    fs::path books_dir = vault / "books";
    fs::path inbox_dir = vault / "inbox";
    fs::create_directories(books_dir);
    fs::create_directories(inbox_dir);

    std::printf("==========================================================================\n");
    std::printf("CarbonBrain Legal Open-Knowledge Harvester (0%% Python | Public Domain & OA)\n");
    std::printf("  Vault Books : %s\n  Daemon Inbox: %s (%s)\n",
                books_dir.c_str(), inbox_dir.c_str(), feed_inbox ? "ENABLED" : "OFF");
    std::printf("==========================================================================\n");

    HarvestStats st;
    if (mode == "all" || mode == "gutenberg") {
        harvest_gutenberg(books_dir, inbox_dir, feed_inbox, gut_limit, st);
    }
    if (mode == "all" || mode == "arxiv") {
        harvest_arxiv(books_dir, inbox_dir, feed_inbox, "quant-ph", 40, st);
        harvest_arxiv(books_dir, inbox_dir, feed_inbox, "math-ph",  35, st);
        harvest_arxiv(books_dir, inbox_dir, feed_inbox, "cs.LG",    35, st);
    }
    if (mode == "all" || mode == "wikipedia") {
        harvest_wikipedia(books_dir, inbox_dir, feed_inbox, {
            "Quantum_mechanics", "Schrodinger_equation", "Wave_function",
            "Spin_(physics)", "Quantum_entanglement", "Dirac_equation",
            "Special_relativity", "General_relativity", "Thermodynamics"
        }, "quantum_and_physics", st);
        harvest_wikipedia(books_dir, inbox_dir, feed_inbox, {
            "Clifford_algebra", "Geometric_algebra", "Spinor",
            "Lie_group", "Linear_algebra", "Information_theory",
            "NP-completeness", "Eight_queens_puzzle", "Monte_Carlo_tree_search"
        }, "math_geometry_and_cs", st);
        harvest_wikipedia(books_dir, inbox_dir, feed_inbox, {
            "Calculus", "Differential_equation", "Fourier_transform",
            "Electromagnetism", "Maxwell's_equations", "Statistical_mechanics",
            "Quantum_field_theory", "Standard_Model", "Black_hole"
        }, "advanced_physics_and_calculus", st);
        harvest_wikipedia(books_dir, inbox_dir, feed_inbox, {
            "Algorithm", "Dynamic_programming", "Compiler",
            "Operating_system", "Graphics_processing_unit", "CUDA",
            "Neural_network_(machine_learning)", "Reinforcement_learning", "Transformer_(deep_learning_architecture)"
        }, "computing_ai_and_gpu", st);
    }
    if (mode == "all" || mode == "pmc") {
        harvest_pmc_oa(books_dir, inbox_dir, feed_inbox, "computational neuroscience learning", 20, st);
        harvest_pmc_oa(books_dir, inbox_dir, feed_inbox, "quantum mechanics statistical physics", 20, st);
    }

    std::printf("==========================================================================\n");
    std::printf("HARVEST COMPLETE | New Docs: %d | Skipped: %d | Failed: %d | Total Written: %.1f KB\n",
                st.fetched, st.skipped, st.failed, st.bytes_written / 1024.0);
    std::printf("==========================================================================\n");
    return 0;
}
