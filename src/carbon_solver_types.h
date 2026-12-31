#pragma once
// =============================================================================
// CarbonSolver — Pure C++17 / CUDA 13.2 Hybrid Symbolic, Algebraic & Spinor Engine
// 0% Python | 0% PyTorch | 0% External Dependencies
//
// Core CNF types, deterministic O(m) witness verifier, SplitMix64/Xoshiro PRNG,
// DIMACS & named Boolean parser, and benchmark formula generators.
// =============================================================================

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace csolver {

using Clause = std::vector<int>;
using CNF    = std::vector<Clause>;

struct FastRng {
    uint64_t s;
    explicit FastRng(uint64_t seed = 42) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline double uniform01() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline double uniform(double lo, double hi) {
        return lo + (hi - lo) * uniform01();
    }
    inline int randint(int lo, int hi_excl) {
        if (hi_excl <= lo) return lo;
        return lo + static_cast<int>(next_u64() % static_cast<uint64_t>(hi_excl - lo));
    }
    inline double normal01() {
        double u1 = std::max(1e-12, uniform01());
        double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    }
    template <typename T>
    void shuffle(std::vector<T>& v) {
        for (size_t i = v.size(); i > 1; --i) {
            size_t j = static_cast<size_t>(next_u64() % i);
            std::swap(v[i - 1], v[j]);
        }
    }
};

// Deterministic O(total_literals) witness verifier: witness[v] in {-1, +1} for 0-based v
inline bool verify_witness(const CNF& clauses, const std::vector<int>& assign_0based) {
    for (const auto& cl : clauses) {
        bool sat = false;
        for (int lt : cl) {
            int v = std::abs(lt) - 1;
            if (v < 0 || v >= static_cast<int>(assign_0based.size())) return false;
            if ((assign_0based[v] > 0) == (lt > 0)) {
                sat = true;
                break;
            }
        }
        if (!sat) return false;
    }
    return true;
}

// Deduplicate literals in each clause and drop tautologies (+x and -x in same clause)
inline CNF clean_cnf(const CNF& raw, bool& has_empty) {
    has_empty = false;
    CNF out;
    out.reserve(raw.size());
    for (const auto& cl : raw) {
        if (cl.empty()) {
            has_empty = true;
            return {};
        }
        Clause dc;
        dc.reserve(cl.size());
        bool taut = false;
        for (int lt : cl) {
            bool dup = false;
            for (int e : dc) {
                if (e == lt) { dup = true; break; }
                if (e == -lt) { taut = true; break; }
            }
            if (taut) break;
            if (!dup) dc.push_back(lt);
        }
        if (!taut) out.push_back(std::move(dc));
    }
    return out;
}

// Randomly permute variable IDs (1..n_vars), literal signs (optional), and clause order
inline CNF scramble_cnf(int n_vars, const CNF& cls, uint64_t seed, bool flip_signs = false) {
    FastRng rng(seed);
    std::vector<int> perm(n_vars);
    std::iota(perm.begin(), perm.end(), 1);
    rng.shuffle(perm);
    std::vector<int> sgn(n_vars + 1, 1);
    if (flip_signs) {
        for (int v = 1; v <= n_vars; ++v) sgn[v] = (rng.next_u64() & 1ULL) ? 1 : -1;
    }
    CNF out;
    out.reserve(cls.size());
    for (const auto& cl : cls) {
        Clause nc;
        nc.reserve(cl.size());
        for (int lt : cl) {
            int ov = std::abs(lt);
            int nv = perm[ov - 1];
            int s = (lt > 0 ? 1 : -1) * sgn[ov];
            nc.push_back(s > 0 ? nv : -nv);
        }
        rng.shuffle(nc);
        out.push_back(std::move(nc));
    }
    rng.shuffle(out);
    return out;
}

// =============================================================================
// Parsers: DIMACS .cnf and Chat Queries ("CNF: [1,-2],[2,3]" / "SAT: (a or ~b) and ...")
// =============================================================================
inline bool parse_dimacs_file(const std::string& path, int& n_vars, CNF& clauses) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    clauses.clear();
    n_vars = 0;
    Clause cur;
    std::string line;
    while (std::getline(ifs, line)) {
        size_t p = 0;
        while (p < line.size() && std::isspace(static_cast<unsigned char>(line[p]))) ++p;
        if (p >= line.size() || line[p] == 'c' || line[p] == '%') continue;
        if (line[p] == 'p') {
            std::istringstream iss(line.substr(p));
            std::string tok, fmt;
            int m = 0;
            iss >> tok >> fmt >> n_vars >> m;
            continue;
        }
        std::istringstream iss(line.substr(p));
        int lt = 0;
        while (iss >> lt) {
            if (lt == 0) {
                if (!cur.empty()) {
                    clauses.push_back(std::move(cur));
                    cur.clear();
                }
            } else {
                n_vars = std::max(n_vars, std::abs(lt));
                cur.push_back(lt);
            }
        }
    }
    if (!cur.empty()) clauses.push_back(std::move(cur));
    return !clauses.empty();
}

inline bool parse_query_string(
    const std::string& text,
    int& n_vars,
    CNF& clauses,
    std::vector<std::string>& var_names)
{
    clauses.clear();
    var_names.clear();
    n_vars = 0;
    std::string body = text;
    auto colon = body.find(':');
    if (colon != std::string::npos) {
        std::string pre = body.substr(0, colon);
        std::string low;
        for (char c : pre) if (!std::isspace(static_cast<unsigned char>(c))) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        if (low == "sat" || low == "cnf" || low == "solve_sat") {
            body = body.substr(colon + 1);
        }
    }

    // Format A: Integer bracket clauses "[1, -2], [2, 3]"
    if (body.find('[') != std::string::npos && body.find(']') != std::string::npos) {
        size_t pos = 0;
        while (true) {
            size_t l = body.find('[', pos);
            if (l == std::string::npos) break;
            size_t r = body.find(']', l + 1);
            if (r == std::string::npos) break;
            std::string sub = body.substr(l + 1, r - l - 1);
            for (char& c : sub) if (c == ',' || c == ';') c = ' ';
            std::istringstream iss(sub);
            Clause cl;
            int lt = 0;
            while (iss >> lt) {
                if (lt != 0) {
                    cl.push_back(lt);
                    n_vars = std::max(n_vars, std::abs(lt));
                }
            }
            if (!cl.empty()) clauses.push_back(std::move(cl));
            pos = r + 1;
        }
        for (int v = 1; v <= n_vars; ++v) var_names.push_back("x" + std::to_string(v));
        return !clauses.empty() && n_vars > 0;
    }

    // Format B: Named Boolean CNF "(a or not b) and (~b or c)"
    std::unordered_map<std::string, int> vmap;
    std::vector<std::string> tokens;
    std::string cur;
    for (size_t i = 0; i < body.size(); ++i) {
        char c = body[i];
        if (c == '(' || c == ')' || c == '&' || c == '|' || c == '~' || c == '!' || c == ',') {
            if (!cur.empty()) { tokens.push_back(cur); cur.clear(); }
            if (c == '&' && i + 1 < body.size() && body[i + 1] == '&') { tokens.push_back("AND"); ++i; }
            else if (c == '&') tokens.push_back("AND");
            else if (c == '|' && i + 1 < body.size() && body[i + 1] == '|') { tokens.push_back("OR"); ++i; }
            else if (c == '|') tokens.push_back("OR");
            else if (c == '~' || c == '!') tokens.push_back("NOT");
        } else if (std::isspace(static_cast<unsigned char>(c))) {
            if (!cur.empty()) { tokens.push_back(cur); cur.clear(); }
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) tokens.push_back(cur);

    Clause cur_cl;
    bool neg_next = false;
    for (const auto& raw_tok : tokens) {
        std::string low;
        for (char c : raw_tok) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        if (low == "and" || low == "^") {
            if (!cur_cl.empty()) { clauses.push_back(std::move(cur_cl)); cur_cl.clear(); }
            neg_next = false;
        } else if (low == "or" || low == "v") {
            continue;
        } else if (low == "not") {
            neg_next = !neg_next;
        } else {
            std::string name = raw_tok;
            if (!name.empty() && name[0] == '-') {
                neg_next = !neg_next;
                name = name.substr(1);
            }
            if (name.empty()) continue;
            auto it = vmap.find(name);
            int vid = 0;
            if (it == vmap.end()) {
                vid = static_cast<int>(var_names.size()) + 1;
                vmap[name] = vid;
                var_names.push_back(name);
            } else {
                vid = it->second;
            }
            cur_cl.push_back(neg_next ? -vid : vid);
            neg_next = false;
        }
    }
    if (!cur_cl.empty()) clauses.push_back(std::move(cur_cl));
    n_vars = static_cast<int>(var_names.size());
    return !clauses.empty() && n_vars > 0;
}

// =============================================================================
// Standard Benchmark Formula Generators (100% deterministic, zero external files)
// =============================================================================

// Pigeonhole Principle PHP(holes): (holes + 1) pigeons into `holes` holes (UNSAT)
inline void make_php(int holes, int& n_vars, CNF& cls, bool sat_control = false) {
    int pigeons = sat_control ? holes : (holes + 1);
    n_vars = pigeons * holes;
    cls.clear();
    for (int p = 0; p < pigeons; ++p) {
        Clause c;
        for (int h = 0; h < holes; ++h) c.push_back(p * holes + h + 1);
        cls.push_back(std::move(c));
    }
    for (int h = 0; h < holes; ++h) {
        for (int p1 = 0; p1 < pigeons; ++p1) {
            for (int p2 = p1 + 1; p2 < pigeons; ++p2) {
                cls.push_back({-(p1 * holes + h + 1), -(p2 * holes + h + 1)});
            }
        }
    }
}

// 3-Regular Tseitin Expander over V vertices (even V): odd charge = UNSAT, even charge = SAT
inline void make_tseitin_3sat(int n_verts, uint64_t seed, int& n_vars, CNF& cls, bool sat_control = false) {
    FastRng rng(seed);
    std::vector<std::vector<int>> adj(n_verts);
    int eid = 0;
    for (int i = 0; i < n_verts; ++i) {
        ++eid;
        adj[i].push_back(eid);
        adj[(i + 1) % n_verts].push_back(eid);
    }
    std::vector<int> rem(n_verts);
    std::iota(rem.begin(), rem.end(), 0);
    rng.shuffle(rem);
    for (int k = 0; k < n_verts; k += 2) {
        ++eid;
        adj[rem[k]].push_back(eid);
        adj[rem[k + 1]].push_back(eid);
    }
    n_vars = eid;
    cls.clear();
    for (int v = 0; v < n_verts; ++v) {
        int e1 = adj[v][0], e2 = adj[v][1], e3 = adj[v][2];
        int rhs = (!sat_control && v == 0) ? 1 : 0;
        for (int b1 = 0; b1 <= 1; ++b1) {
            for (int b2 = 0; b2 <= 1; ++b2) {
                for (int b3 = 0; b3 <= 1; ++b3) {
                    if ((b1 ^ b2 ^ b3) != rhs) {
                        cls.push_back({
                            b1 == 0 ? e1 : -e1,
                            b2 == 0 ? e2 : -e2,
                            b3 == 0 ? e3 : -e3
                        });
                    }
                }
            }
        }
    }
}

// Random k-SAT at clause-to-variable ratio alpha (critical 3-SAT alpha = 4.26)
inline CNF make_random_ksat(int n_vars, int k, double alpha, uint64_t seed) {
    FastRng rng(seed);
    int m = static_cast<int>(std::llround(alpha * n_vars));
    CNF cls;
    cls.reserve(m);
    for (int i = 0; i < m; ++i) {
        Clause c;
        c.reserve(k);
        while (static_cast<int>(c.size()) < k) {
            int v = rng.randint(1, n_vars + 1);
            bool dup = false;
            for (int lt : c) if (std::abs(lt) == v) { dup = true; break; }
            if (!dup) c.push_back((rng.next_u64() & 1ULL) ? v : -v);
        }
        cls.push_back(std::move(c));
    }
    return cls;
}

// Planted critical 3-SAT (guaranteed SAT with known planted witness)
inline CNF make_planted_3sat(int n_vars, double alpha, uint64_t seed, std::vector<int>* planted_out = nullptr) {
    FastRng rng(seed);
    int m = static_cast<int>(std::llround(alpha * n_vars));
    std::vector<int> planted(n_vars);
    for (int i = 0; i < n_vars; ++i) planted[i] = (rng.next_u64() & 1ULL) ? 1 : -1;
    if (planted_out) *planted_out = planted;

    CNF cls;
    cls.reserve(m);
    while (static_cast<int>(cls.size()) < m) {
        int v[3];
        int cnt = 0;
        while (cnt < 3) {
            int x = rng.randint(1, n_vars + 1);
            bool dup = false;
            for (int j = 0; j < cnt; ++j) if (v[j] == x) dup = true;
            if (!dup) v[cnt++] = x;
        }
        Clause c(3);
        bool ok = false;
        for (int j = 0; j < 3; ++j) {
            int s = (rng.next_u64() & 1ULL) ? 1 : -1;
            c[j] = s * v[j];
            if (s == planted[v[j] - 1]) ok = true;
        }
        if (ok) cls.push_back(std::move(c));
    }
    return cls;
}

// Modular 'Medina' Federal Community 3-SAT (one hidden UNSAT clan + sparse bridges, fully scrambled)
inline void make_medina_unsat(int n_clans, int clan_sz, uint64_t seed, int& n_vars, CNF& cls) {
    FastRng rng(seed);
    n_vars = n_clans * clan_sz;
    std::vector<int> planted(n_vars + 1);
    for (int i = 1; i <= n_vars; ++i) planted[i] = (rng.next_u64() & 1ULL) ? 1 : -1;

    CNF raw;
    int bad_clan = n_clans / 2;
    for (int c_idx = 0; c_idx < n_clans; ++c_idx) {
        int base = c_idx * clan_sz;
        if (c_idx == bad_clan) {
            // Dense local UNSAT core inside interior variables 3..(clan_sz-2)
            for (int t = 0; t < 115; ++t) {
                int v[3], cnt = 0;
                while (cnt < 3) {
                    int x = base + rng.randint(3, clan_sz - 1);
                    bool dup = false;
                    for (int j = 0; j < cnt; ++j) if (v[j] == x) dup = true;
                    if (!dup) v[cnt++] = x;
                }
                raw.push_back({
                    (rng.next_u64() & 1ULL) ? v[0] : -v[0],
                    (rng.next_u64() & 1ULL) ? v[1] : -v[1],
                    (rng.next_u64() & 1ULL) ? v[2] : -v[2]
                });
            }
        } else {
            for (int t = 0; t < 75; ++t) {
                int v[3], cnt = 0;
                while (cnt < 3) {
                    int x = base + rng.randint(1, clan_sz + 1);
                    bool dup = false;
                    for (int j = 0; j < cnt; ++j) if (v[j] == x) dup = true;
                    if (!dup) v[cnt++] = x;
                }
                Clause cl(3);
                cl[0] = (planted[v[0]] > 0) ? v[0] : -v[0];
                cl[1] = (rng.next_u64() & 1ULL) ? v[1] : -v[1];
                cl[2] = (rng.next_u64() & 1ULL) ? v[2] : -v[2];
                rng.shuffle(cl);
                raw.push_back(std::move(cl));
            }
        }
    }
    for (int c_idx = 0; c_idx < n_clans - 1; ++c_idx) {
        int u = c_idx * clan_sz + clan_sz;
        int v = (c_idx + 1) * clan_sz + 1;
        int w = (c_idx + 1) * clan_sz + 2;
        int lu = (planted[u] > 0) ? u : -u;
        raw.push_back({lu, v, -w});
    }
    cls = scramble_cnf(n_vars, raw, seed ^ 0x55AA55AAULL, false);
}

} // namespace csolver
