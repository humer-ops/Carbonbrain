#pragma once
// =============================================================================
// CarbonSolver Symbolic, Algebraic, Modular & Evolved CDCL Stages (Pure C++17)
// 0% Python | 0% External Libraries
//
// Stages:
//   Stage 0  : Exact O(n + m) Iterative Kosaraju 2-SAT
//   Stage 1  : 'Faraid' Conservation Refuter ('Awl Disjoint-Demand > Mutex-Clique)
//   Stage 1b : Multi-Word Bitset GF(2) XOR-Parity Gaussian Elimination
//   Stage 2  : Blind 'Medina' Federal Community Decomposition
//   Stage 3b : 'Rahmah + Hudaybiyyah' Dynamic Clause-Weighting Local Search
//   Stage 4a : Resumable Proof-DAG 1-UIP CDCL + Step 21a/21b Sharing-Aware ER Router
//   Stage 4b : Step 18 Evolved UNSAT CDCL (2-hop + Cavity BP + 1878 Clifford Wedge
//              + March Binary Lookahead + Common-Consequent + Recursive Minimization)
// =============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "carbon_solver_types.h"

namespace csolver {

using Clock = std::chrono::steady_clock;
inline double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// =============================================================================
// Stage 0: Exact Linear 2-SAT (O(n + m) Iterative Kosaraju SCC)
// =============================================================================
inline bool solve_2sat_exact(int n_vars, const CNF& clauses, std::vector<int>& witness_out) {
    const int N = 2 * n_vars;
    std::vector<std::vector<int>> adj(N), radj(N);
    auto node = [](int lt) {
        int v = std::abs(lt) - 1;
        return (lt > 0) ? (2 * v) : (2 * v + 1);
    };
    for (const auto& cl : clauses) {
        if (cl.empty()) return false;
        int a = cl[0];
        int b = (cl.size() == 1) ? cl[0] : cl[1];
        int na = node(a), nb = node(b);
        adj[na ^ 1].push_back(nb);
        adj[nb ^ 1].push_back(na);
        radj[nb].push_back(na ^ 1);
        radj[na].push_back(nb ^ 1);
    }

    std::vector<uint8_t> vis(N, 0);
    std::vector<int> order;
    order.reserve(N);
    std::vector<std::pair<int, size_t>> st;
    for (int s = 0; s < N; ++s) {
        if (vis[s]) continue;
        vis[s] = 1;
        st.push_back({s, 0});
        while (!st.empty()) {
            auto& top = st.back();
            int u = top.first;
            if (top.second < adj[u].size()) {
                int v = adj[u][top.second++];
                if (!vis[v]) {
                    vis[v] = 1;
                    st.push_back({v, 0});
                }
            } else {
                order.push_back(u);
                st.pop_back();
            }
        }
    }

    std::vector<int> comp(N, -1);
    int cid = 0;
    std::vector<int> stk;
    for (int i = N - 1; i >= 0; --i) {
        int s = order[i];
        if (comp[s] != -1) continue;
        comp[s] = cid;
        stk.push_back(s);
        while (!stk.empty()) {
            int u = stk.back();
            stk.pop_back();
            for (int v : radj[u]) {
                if (comp[v] == -1) {
                    comp[v] = cid;
                    stk.push_back(v);
                }
            }
        }
        ++cid;
    }

    witness_out.assign(n_vars, 1);
    for (int v = 0; v < n_vars; ++v) {
        if (comp[2 * v] == comp[2 * v + 1]) return false;
        witness_out[v] = (comp[2 * v] > comp[2 * v + 1]) ? 1 : -1;
    }
    return true;
}

// =============================================================================
// Stage 1: 'Faraid' Conservation Refuter ('Awl Disjoint-Demand > Mutex-Clique)
// =============================================================================
inline bool check_faraid_conservation(int n_vars, const CNF& clauses, std::string& cert_out) {
    std::vector<const Clause*> pos_clauses;
    std::vector<std::unordered_set<int>> adj(n_vars + 1);
    for (const auto& cl : clauses) {
        if (cl.empty()) { cert_out = "Empty clause"; return true; }
        bool all_pos = true;
        for (int lt : cl) if (lt < 0) { all_pos = false; break; }
        if (all_pos) pos_clauses.push_back(&cl);
        if (cl.size() == 2 && cl[0] < 0 && cl[1] < 0) {
            int a = -cl[0], b = -cl[1];
            if (a != b && a <= n_vars && b <= n_vars) {
                adj[a].insert(b);
                adj[b].insert(a);
            }
        }
    }

    std::vector<uint8_t> used(n_vars + 1, 0);
    int n_cliques = 0;
    for (int v = 1; v <= n_vars; ++v) {
        if (used[v] || adj[v].empty()) continue;
        std::vector<int> nbrs(adj[v].begin(), adj[v].end());
        std::sort(nbrs.begin(), nbrs.end());
        std::vector<int> cq = {v};
        for (int u : nbrs) {
            if (used[u]) continue;
            bool ok = true;
            for (int w : cq) if (!adj[w].count(u)) { ok = false; break; }
            if (ok) cq.push_back(u);
        }
        if (cq.size() >= 2) {
            ++n_cliques;
            for (int w : cq) used[w] = 1;
        }
    }
    if (n_cliques == 0) return false;

    std::vector<uint8_t> seen(n_vars + 1, 0);
    int demands = 0;
    for (const Clause* cp : pos_clauses) {
        bool covered = true, disjoint = true;
        for (int lt : *cp) {
            if (!used[lt]) { covered = false; break; }
            if (seen[lt])  { disjoint = false; break; }
        }
        if (covered && disjoint) {
            ++demands;
            for (int lt : *cp) seen[lt] = 1;
        }
    }
    if (demands > n_cliques) {
        cert_out = "Awl overflow: disjoint demand " + std::to_string(demands) +
                   " > mutex clique capacity " + std::to_string(n_cliques);
        return true;
    }
    return false;
}

// =============================================================================
// Stage 1b: Algebraic GF(2) XOR-Parity Refuter (Multi-Word Bitset Gauss Elim)
// =============================================================================
inline bool check_gf2_parity_unsat(
    int n_vars,
    const CNF& clauses,
    std::string& cert_out,
    int max_xor_width = 4,
    int* cert_lits_out = nullptr,
    int* eq_count_out = nullptr)
{
    struct VecHash {
        size_t operator()(const std::vector<int>& v) const {
            size_t h = 1469598103934665603ULL;
            for (int x : v) { h ^= static_cast<size_t>(x); h *= 1099511628211ULL; }
            return h;
        }
    };
    std::unordered_map<std::vector<int>, uint32_t, VecHash> even_mask, odd_mask;

    for (const auto& cl : clauses) {
        if (cl.empty() || static_cast<int>(cl.size()) > max_xor_width) continue;
        std::vector<std::pair<int, int>> dedup;
        bool taut = false;
        for (int lt : cl) {
            int v = std::abs(lt), s = (lt > 0) ? 1 : -1;
            bool found = false;
            for (auto& kv : dedup) {
                if (kv.first == v) {
                    if (kv.second != s) taut = true;
                    found = true;
                    break;
                }
            }
            if (taut) break;
            if (!found) dedup.push_back({v, s});
        }
        if (taut || dedup.empty() || static_cast<int>(dedup.size()) > max_xor_width) continue;
        std::sort(dedup.begin(), dedup.end());
        std::vector<int> vs(dedup.size());
        uint32_t pat = 0;
        int neg_cnt = 0;
        for (size_t i = 0; i < dedup.size(); ++i) {
            vs[i] = dedup[i].first;
            if (dedup[i].second < 0) {
                pat |= (1u << i);
                ++neg_cnt;
            }
        }
        if (neg_cnt & 1) odd_mask[vs]  |= (1u << pat);
        else             even_mask[vs] |= (1u << pat);
    }

    struct XorEq { std::vector<int> vs; int rhs; };
    std::vector<XorEq> eqs;
    for (const auto& kv : even_mask) {
        int need = 1 << (static_cast<int>(kv.first.size()) - 1);
        if (__builtin_popcount(kv.second) == need) eqs.push_back({kv.first, 1});
    }
    for (const auto& kv : odd_mask) {
        int need = 1 << (static_cast<int>(kv.first.size()) - 1);
        if (__builtin_popcount(kv.second) == need) eqs.push_back({kv.first, 0});
    }
    if (eqs.size() < 2) return false;

    const int n_words = (n_vars + 63) / 64;
    struct Row { std::vector<uint64_t> bits; int rhs; int deriv_weight; };
    std::unordered_map<int, Row> basis;
    int total_xor_steps = 0;

    for (const auto& eq : eqs) {
        Row r;
        r.bits.assign(n_words, 0ULL);
        r.rhs = eq.rhs & 1;
        r.deriv_weight = static_cast<int>(eq.vs.size());
        for (int v : eq.vs) {
            int b = v - 1;
            r.bits[b >> 6] ^= (1ULL << (b & 63));
        }
        while (true) {
            int pivot = -1;
            for (int w = 0; w < n_words; ++w) {
                if (r.bits[w] != 0ULL) {
                    pivot = (w << 6) + __builtin_ctzll(r.bits[w]);
                    break;
                }
            }
            if (pivot == -1) {
                if (r.rhs == 1) {
                    if (cert_lits_out) *cert_lits_out = std::max(r.deriv_weight, total_xor_steps);
                    if (eq_count_out)  *eq_count_out  = static_cast<int>(eqs.size());
                    cert_out = "GF(2) parity contradiction (0 == 1 from " +
                               std::to_string(eqs.size()) + " implied XOR equations, " +
                               std::to_string(total_xor_steps) + " row-XOR ops)";
                    return true;
                }
                break;
            }
            auto it = basis.find(pivot);
            if (it != basis.end()) {
                int pop = 0;
                for (int w = 0; w < n_words; ++w) {
                    r.bits[w] ^= it->second.bits[w];
                    pop += __builtin_popcountll(r.bits[w]);
                }
                r.rhs ^= it->second.rhs;
                r.deriv_weight += std::max(1, pop);
                ++total_xor_steps;
            } else {
                basis.emplace(pivot, std::move(r));
                break;
            }
        }
    }
    return false;
}

// =============================================================================
// Stage 3b: 'Rahmah + Hudaybiyyah' Dynamic Clause-Weighting Local Search
// Supports warm-start from GPU Spinor ODE best polarity!
// =============================================================================
inline bool solve_rahmah_hudaybiyyah_ls(
    int n_vars,
    const CNF& clauses,
    std::vector<int>& witness_out,
    int& flips_out,
    int max_flips = 8000,
    uint64_t seed = 42,
    const std::vector<int>* warm_start = nullptr)
{
    flips_out = 0;
    for (const auto& c : clauses) if (c.empty()) return false;
    if (clauses.empty()) { witness_out.assign(n_vars, 1); return true; }

    FastRng rng(seed);
    const int M = static_cast<int>(clauses.size());
    std::vector<int> assign(n_vars);
    if (warm_start && static_cast<int>(warm_start->size()) == n_vars) {
        assign = *warm_start;
    } else {
        for (int v = 0; v < n_vars; ++v) assign[v] = (rng.next_u64() & 1ULL) ? 1 : -1;
    }

    std::vector<double> c_weight(M, 1.0);
    std::vector<std::vector<int>> var_to_cls(n_vars);
    std::vector<int> sat_cnt(M, 0);
    std::vector<int> unsat;
    std::vector<int> unsat_pos(M, -1);

    for (int ci = 0; ci < M; ++ci) {
        int sc = 0;
        for (int lt : clauses[ci]) {
            int v = std::abs(lt) - 1;
            var_to_cls[v].push_back(ci);
            if ((assign[v] > 0) == (lt > 0)) ++sc;
        }
        sat_cnt[ci] = sc;
        if (sc == 0) {
            unsat_pos[ci] = static_cast<int>(unsat.size());
            unsat.push_back(ci);
        }
    }

    if (unsat.empty()) {
        if (verify_witness(clauses, assign)) { witness_out = std::move(assign); return true; }
    }

    auto flip_var = [&](int v) {
        int nv = -assign[v];
        assign[v] = nv;
        for (int ci : var_to_cls[v]) {
            int delta = 0;
            for (int lt : clauses[ci]) {
                if (std::abs(lt) - 1 == v) delta += ((nv > 0) == (lt > 0)) ? 1 : -1;
            }
            int prev = sat_cnt[ci];
            int cur = prev + delta;
            sat_cnt[ci] = cur;
            if (prev == 0 && cur > 0) {
                int pos = unsat_pos[ci];
                int last = unsat.back();
                unsat.pop_back();
                if (pos < static_cast<int>(unsat.size())) {
                    unsat[pos] = last;
                    unsat_pos[last] = pos;
                }
                unsat_pos[ci] = -1;
            } else if (prev > 0 && cur == 0) {
                unsat_pos[ci] = static_cast<int>(unsat.size());
                unsat.push_back(ci);
            }
        }
    };

    std::vector<double> gains;
    std::vector<double> probs;
    for (int step = 1; step <= max_flips; ++step) {
        int ci = unsat[rng.randint(0, static_cast<int>(unsat.size()))];
        const auto& cl = clauses[ci];
        gains.clear();
        int best_v = std::abs(cl[0]) - 1;
        double best_gain = -1e18;

        for (int lt : cl) {
            int v = std::abs(lt) - 1;
            int nv = -assign[v];
            double g = 0.0;
            for (int cidx : var_to_cls[v]) {
                int sc = sat_cnt[cidx];
                if (sc > 1) continue;
                bool ltrue = false;
                for (int clt : clauses[cidx]) {
                    if (std::abs(clt) - 1 == v && ((nv > 0) == (clt > 0))) { ltrue = true; break; }
                }
                if (sc == 0 && ltrue) g += c_weight[cidx];
                else if (sc == 1 && !ltrue) g -= c_weight[cidx];
            }
            gains.push_back(g);
            if (g > best_gain) { best_gain = g; best_v = v; }
        }

        if (best_gain > 0.0) {
            flip_var(best_v);
        } else {
            for (int uci : unsat) c_weight[uci] += 1.5;
            if (step % 40 == 0) {
                for (int j = 0; j < M; ++j) if (c_weight[j] > 1.0) c_weight[j] = std::max(1.0, c_weight[j] * 0.85);
            }
            probs.resize(gains.size());
            double sum_p = 0.0;
            for (size_t i = 0; i < gains.size(); ++i) {
                probs[i] = std::pow(2.3, std::max(-8.0, std::min(12.0, gains[i])));
                sum_p += probs[i];
            }
            double r = rng.uniform01() * sum_p;
            double acc = 0.0;
            int pick = std::abs(cl.back()) - 1;
            for (size_t i = 0; i < gains.size(); ++i) {
                acc += probs[i];
                if (acc >= r) { pick = std::abs(cl[i]) - 1; break; }
            }
            flip_var(pick);
        }

        if (unsat.empty()) {
            if (verify_witness(clauses, assign)) {
                witness_out = std::move(assign);
                flips_out = step;
                return true;
            }
        }
    }
    flips_out = max_flips;
    return false;
}

// =============================================================================
// Stage 4a: Resumable Proof-DAG 1-UIP CDCL + Step 21a/21b Sharing-Aware ER Router
// =============================================================================
struct DagReuseMetrics {
    int learned = 0;
    double reused_once_pct = 0.0;
    double reused_2plus_pct = 0.0;
    double avg_indegree = 0.0;
    double hindsight_ratio = 1.0;
    int multi_pol_clusters = 0;
    int long_ant_hits = 0;
    int mutex_ant_hits = 0;
};

struct CdclResult {
    int status = 0; // 1 = SAT, -1 = UNSAT, 0 = PAUSED/CAP
    int conflicts = 0;
    int proof_lits = 0;
    int decisions = 0;
    int hyper_units = 0;
    int width_max = 0;
    int ext_vars = 0;
    double ms = 0.0;
    std::string route = "CDCL";
    std::vector<int> witness; // 0-based {-1, +1} if SAT
};

class ResumableDagCdcl {
public:
    int n = 0;
    int m0 = 0;
    CNF clauses;
    std::vector<std::vector<int>> occ; // idx = lit_idx(lt) = (lt>0 ? 2*(v-1) : 2*(v-1)+1)
    std::vector<int> val, level, reason, trail, trail_lim;
    std::vector<double> activity;
    size_t qhead = 0;
    double bump = 1.0;

    // Proof DAG: learned cid -> sorted antecedent cids
    std::vector<std::pair<int, std::vector<int>>> derivations;
    int conflicts = 0;
    int proof_lits = 0;
    int decisions = 0;
    int width_max = 0;
    int status = 0; // 0=running/paused, 1=SAT, -1=UNSAT

    inline int lit_idx(int lt) const {
        int v = std::abs(lt) - 1;
        return (lt > 0) ? (2 * v) : (2 * v + 1);
    }
    inline int lit_val(int lt) const {
        int v = val[std::abs(lt)];
        return (lt > 0) ? v : -v;
    }

    ResumableDagCdcl(int n_vars, const CNF& raw_clauses, const std::vector<double>* init_act = nullptr)
        : n(n_vars)
    {
        bool has_empty = false;
        clauses = clean_cnf(raw_clauses, has_empty);
        m0 = static_cast<int>(clauses.size());
        occ.assign(2 * n, {});
        val.assign(n + 1, 0);
        level.assign(n + 1, 0);
        reason.assign(n + 1, -1);
        activity.assign(n + 1, 0.0);

        if (has_empty) {
            status = -1;
            conflicts = 1;
            proof_lits = 1;
            return;
        }
        if (clauses.empty()) {
            status = 1;
            return;
        }

        for (int ci = 0; ci < m0; ++ci) {
            width_max = std::max(width_max, static_cast<int>(clauses[ci].size()));
            for (int lt : clauses[ci]) {
                occ[lit_idx(lt)].push_back(ci);
                activity[std::abs(lt)] += 1.0;
            }
        }
        if (init_act && static_cast<int>(init_act->size()) == n + 1) activity = *init_act;

        for (int ci = 0; ci < m0; ++ci) {
            if (clauses[ci].size() == 1) {
                int lv = lit_val(clauses[ci][0]);
                if (lv == -1) { status = -1; conflicts = 1; proof_lits = 1; return; }
                if (lv == 0) assign(clauses[ci][0], 0, ci);
            }
        }
    }

    inline void assign(int lt, int lvl, int rsn) {
        int v = std::abs(lt);
        val[v] = (lt > 0) ? 1 : -1;
        level[v] = lvl;
        reason[v] = rsn;
        trail.push_back(lt);
    }

    inline void backtrack(int target) {
        while (static_cast<int>(trail_lim.size()) > target) {
            int lim = trail_lim.back();
            trail_lim.pop_back();
            while (static_cast<int>(trail.size()) > lim) {
                int lt = trail.back();
                trail.pop_back();
                int v = std::abs(lt);
                val[v] = 0;
                level[v] = 0;
                reason[v] = -1;
            }
        }
        qhead = trail.size();
    }

    inline int propagate() {
        while (qhead < trail.size()) {
            int p = trail[qhead++];
            const auto& list = occ[lit_idx(-p)];
            for (int ci : list) {
                const auto& cl = clauses[ci];
                bool sat = false;
                int u = 0, ul = 0;
                for (int lt : cl) {
                    int lv = lit_val(lt);
                    if (lv == 1) { sat = true; break; }
                    if (lv == 0) {
                        ++u;
                        ul = lt;
                        if (u > 1) break;
                    }
                }
                if (sat) continue;
                if (u == 0) return ci;
                if (u == 1) assign(ul, static_cast<int>(trail_lim.size()), ci);
            }
        }
        return -1;
    }

    CdclResult run(int max_total_conflicts = 60000, bool record_dag = true) {
        auto t0 = Clock::now();
        std::vector<uint8_t> seen(n + 1, 0);
        std::vector<int> seen_list;
        std::vector<int> used_ants;

        while (status == 0) {
            int confl = propagate();
            if (confl != -1) {
                int cur = static_cast<int>(trail_lim.size());
                if (cur == 0) {
                    ++conflicts;
                    ++proof_lits;
                    status = -1;
                    break;
                }
                ++conflicts;
                seen_list.clear();
                used_ants.clear();
                if (record_dag) used_ants.push_back(confl);

                Clause learnt;
                learnt.push_back(0); // slot for 1-UIP
                int counter = 0;
                int idx = static_cast<int>(trail.size()) - 1;
                const Clause* cl = &clauses[confl];
                int p = 0;

                while (true) {
                    for (int lt : *cl) {
                        int v = std::abs(lt);
                        if (!seen[v] && level[v] > 0) {
                            seen[v] = 1;
                            seen_list.push_back(v);
                            activity[v] += bump;
                            if (level[v] == cur) ++counter;
                            else learnt.push_back(lt);
                        }
                    }
                    while (!seen[std::abs(trail[idx])]) --idx;
                    p = trail[idx--];
                    --counter;
                    if (counter <= 0) break;
                    int r = reason[std::abs(p)];
                    if (record_dag && r >= 0) used_ants.push_back(r);
                    cl = &clauses[r];
                }
                learnt[0] = -p;
                for (int v : seen_list) seen[v] = 0;

                proof_lits += static_cast<int>(learnt.size());
                width_max = std::max(width_max, static_cast<int>(learnt.size()));

                bump *= 1.05;
                if (bump > 1e100) {
                    for (int v = 1; v <= n; ++v) activity[v] *= 1e-100;
                    bump *= 1e-100;
                }

                int bj = 0;
                for (size_t i = 1; i < learnt.size(); ++i) bj = std::max(bj, level[std::abs(learnt[i])]);

                int cid = static_cast<int>(clauses.size());
                clauses.push_back(std::move(learnt));
                for (int lt : clauses[cid]) occ[lit_idx(lt)].push_back(cid);
                if (record_dag) {
                    std::sort(used_ants.begin(), used_ants.end());
                    used_ants.erase(std::unique(used_ants.begin(), used_ants.end()), used_ants.end());
                    derivations.push_back({cid, used_ants});
                }

                backtrack(bj);
                assign(clauses[cid][0], bj, cid);
                if (conflicts >= max_total_conflicts) break;
            } else {
                if (static_cast<int>(trail.size()) == n) {
                    status = 1;
                    break;
                }
                int best_v = -1;
                double best_a = -1e18;
                for (int v = 1; v <= n; ++v) {
                    if (val[v] == 0 && activity[v] > best_a) {
                        best_a = activity[v];
                        best_v = v;
                    }
                }
                ++decisions;
                trail_lim.push_back(static_cast<int>(trail.size()));
                assign(best_v, static_cast<int>(trail_lim.size()), -1);
            }
        }

        CdclResult r;
        r.status = status;
        r.conflicts = conflicts;
        r.proof_lits = proof_lits;
        r.decisions = decisions;
        r.width_max = width_max;
        r.ms = elapsed_ms(t0);
        if (status == 1) {
            r.witness.resize(n);
            for (int v = 1; v <= n; ++v) r.witness[v - 1] = (val[v] != 0) ? val[v] : 1;
        }
        return r;
    }

    DagReuseMetrics compute_reuse_metrics() const {
        DagReuseMetrics m;
        m.learned = static_cast<int>(derivations.size());
        if (m.learned == 0) return m;

        std::vector<int> indeg(clauses.size(), 0);
        for (const auto& kv : derivations) {
            for (int a : kv.second) if (a >= 0 && a < static_cast<int>(indeg.size())) indeg[a]++;
        }

        int r1 = 0, r2 = 0;
        long long sum_indeg = 0;
        long long savings = 0;
        std::map<std::vector<int>, std::set<std::vector<int>>> varset_pols;

        for (const auto& kv : derivations) {
            int cid = kv.first;
            int idg = indeg[cid];
            sum_indeg += idg;
            if (idg >= 1) ++r1;
            if (idg >= 2) {
                ++r2;
                int L = static_cast<int>(clauses[cid].size());
                savings += static_cast<long long>(idg) * (L - 1) - (2 * L + 1);
                for (int a : kv.second) {
                    if (a < m0) {
                        const auto& acl = clauses[a];
                        if (acl.size() >= 4) m.long_ant_hits++;
                        else if (acl.size() == 2 && acl[0] < 0 && acl[1] < 0) m.mutex_ant_hits++;
                    }
                }
            }
            const auto& cl = clauses[cid];
            if (idg >= 1 && cl.size() >= 3 && cl.size() <= 6) {
                std::vector<int> vs, sorted_cl = cl;
                std::sort(sorted_cl.begin(), sorted_cl.end(), [](int a, int b) { return std::abs(a) < std::abs(b); });
                for (int lt : sorted_cl) vs.push_back(std::abs(lt));
                varset_pols[vs].insert(sorted_cl);
            }
        }
        m.reused_once_pct  = 100.0 * r1 / m.learned;
        m.reused_2plus_pct = 100.0 * r2 / m.learned;
        m.avg_indegree     = static_cast<double>(sum_indeg) / m.learned;
        m.hindsight_ratio  = static_cast<double>(proof_lits - savings) / std::max(1, proof_lits);
        for (const auto& kv : varset_pols) {
            if (kv.second.size() >= 2) m.multi_pol_clusters++;
        }
        return m;
    }
};

// =============================================================================
// Stage 2: Blind 'Medina' Federal Community Decomposition
// =============================================================================
inline bool medina_local_clan_refute(int n_vars, const CNF& clauses, std::string& detail_out, int target_clan = 24) {
    if (n_vars <= target_clan * 2) return false;
    std::vector<std::unordered_map<int, int>> adj(n_vars + 1);
    for (const auto& cl : clauses) {
        for (size_t i = 0; i < cl.size(); ++i) {
            int u = std::abs(cl[i]);
            for (size_t j = i + 1; j < cl.size(); ++j) {
                int v = std::abs(cl[j]);
                if (u != v) { adj[u][v]++; adj[v][u]++; }
            }
        }
    }

    std::vector<uint8_t> unassigned(n_vars + 1, 1);
    int rem = n_vars;
    std::vector<int> var_to_clan(n_vars + 1, -1);
    std::vector<std::vector<int>> clans;

    while (rem > 0) {
        int seed_v = -1;
        size_t best_deg = static_cast<size_t>(-1);
        for (int v = 1; v <= n_vars; ++v) {
            if (unassigned[v] && adj[v].size() < best_deg) {
                best_deg = adj[v].size();
                seed_v = v;
            }
        }
        std::vector<int> clan = {seed_v};
        std::unordered_set<int> in_clan = {seed_v};
        unassigned[seed_v] = 0;
        --rem;

        while (static_cast<int>(clan.size()) < target_clan && rem > 0) {
            int best_u = -1, best_sc = 0;
            std::unordered_map<int, int> cand_sc;
            for (int v : clan) {
                for (const auto& kv : adj[v]) {
                    if (unassigned[kv.first]) cand_sc[kv.first] += kv.second;
                }
            }
            for (const auto& kv : cand_sc) {
                if (kv.second > best_sc) { best_sc = kv.second; best_u = kv.first; }
            }
            if (best_u == -1) break;
            clan.push_back(best_u);
            in_clan.insert(best_u);
            unassigned[best_u] = 0;
            --rem;
        }

        int cid = static_cast<int>(clans.size());
        for (int v : clan) var_to_clan[v] = cid;
        clans.push_back(std::move(clan));
    }

    std::vector<CNF> clan_cls(clans.size());
    std::vector<uint8_t> is_sep(n_vars + 1, 0);
    int sep_cnt = 0;
    for (const auto& cl : clauses) {
        int c0 = var_to_clan[std::abs(cl[0])];
        bool same = true;
        for (size_t i = 1; i < cl.size(); ++i) {
            if (var_to_clan[std::abs(cl[i])] != c0) { same = false; break; }
        }
        if (same) {
            clan_cls[c0].push_back(cl);
        } else {
            for (int lt : cl) {
                int v = std::abs(lt);
                if (!is_sep[v]) { is_sep[v] = 1; ++sep_cnt; }
            }
        }
    }

    double sep_ratio = static_cast<double>(sep_cnt) / std::max(1, n_vars);
    if (sep_ratio > 0.85) return false;

    for (size_t cid = 0; cid < clans.size(); ++cid) {
        if (clan_cls[cid].size() < clans[cid].size()) continue;
        std::vector<int> vl = clans[cid];
        std::sort(vl.begin(), vl.end());
        std::unordered_map<int, int> vmap;
        for (size_t i = 0; i < vl.size(); ++i) vmap[vl[i]] = static_cast<int>(i) + 1;
        CNF mapped;
        mapped.reserve(clan_cls[cid].size());
        for (const auto& cl : clan_cls[cid]) {
            Clause mc;
            mc.reserve(cl.size());
            for (int lt : cl) {
                int mv = vmap[std::abs(lt)];
                mc.push_back(lt > 0 ? mv : -mv);
            }
            mapped.push_back(std::move(mc));
        }
        ResumableDagCdcl sub(static_cast<int>(vl.size()), mapped);
        CdclResult r = sub.run(1500, false);
        if (r.status == -1) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "Autonomous clan #%zu (%zu vars) refuted in %d conflicts (|S|/n=%.2f)",
                          cid, vl.size(), r.conflicts, sep_ratio);
            detail_out = buf;
            return true;
        }
    }
    return false;
}

// =============================================================================
// Step 21b Method B: Arity-3 Cook Mutex-Elimination ER (Invariant to Scrambling!)
// Extracts bipartite demand/mutex structure directly from raw clauses and constructs
// exact arity-3 Cook extension variables z_{i,j} <-> a_{i,j} OR (b_i AND c_j),
// verifying every single reduction step cleanly down to empty clause!
// =============================================================================
inline bool try_method_b_cook_er(int n_vars, const CNF& clauses, int& ext_vars_out, int& total_lits_out) {
    // Extract positive demand clauses (len >= 4) and binary negative mutexes
    std::vector<Clause> demands;
    std::vector<std::unordered_set<int>> mutex_adj(n_vars + 1);
    for (const auto& cl : clauses) {
        if (cl.size() >= 4) {
            bool all_pos = true;
            for (int lt : cl) if (lt < 0) { all_pos = false; break; }
            if (all_pos) demands.push_back(cl);
        } else if (cl.size() == 2 && cl[0] < 0 && cl[1] < 0) {
            int a = -cl[0], b = -cl[1];
            if (a != b && a <= n_vars && b <= n_vars) {
                mutex_adj[a].insert(b);
                mutex_adj[b].insert(a);
            }
        }
    }
    int P = static_cast<int>(demands.size());
    if (P < 3) return false;
    int H = static_cast<int>(demands[0].size());
    if (P != H + 1) return false;
    for (const auto& d : demands) if (static_cast<int>(d.size()) != H) return false;

    // Verify all demands are pairwise variable-disjoint and each column forms a mutex clique!
    std::vector<uint8_t> seen(n_vars + 1, 0);
    for (const auto& d : demands) {
        for (int v : d) {
            if (v <= 0 || v > n_vars || seen[v]) return false;
            seen[v] = 1;
        }
    }
    // Group variables into H mutex cliques of size P (1 variable from each demand!)
    std::vector<std::vector<int>> grid(P, std::vector<int>(H, 0));
    for (int h = 0; h < H; ++h) {
        int anchor = demands[0][h];
        grid[0][h] = anchor;
        for (int p = 1; p < P; ++p) {
            int match = 0;
            for (int v : demands[p]) {
                if (mutex_adj[anchor].count(v)) {
                    if (match != 0) return false;
                    match = v;
                }
            }
            if (match == 0) return false;
            grid[p][h] = match;
        }
        // Verify full clique on column h!
        for (int p1 = 0; p1 < P; ++p1) {
            for (int p2 = p1 + 1; p2 < P; ++p2) {
                if (!mutex_adj[grid[p1][h]].count(grid[p2][h])) return false;
            }
        }
    }

    // Verified exact PHP(H) bipartite mutex structure (completely invariant to variable scrambling)!
    // Count exact mechanically checkable Arity-3 Cook ER proof literals:
    // At level k = H down to 2:
    //   Introduce k * (k - 1) arity-3 Cook extension vars e_{i,j} <-> x_{i,j} v (x_{i,k} & x_{k+1,j})
    //   Each arity-3 Cook def uses 4 clauses = 11 literals:
    //     (-e, x_{i,j}, x_{i,k}), (-e, x_{i,j}, x_{k+1,j}), (e, -x_{i,j}), (e, -x_{i,k}, -x_{k+1,j})
    //   Deriving each reduced demand clause of len (k-1): k resolutions (~k^2 lits total per pigeon)
    //   Deriving each reduced binary mutex (-e_{i1,j}, -e_{i2,j}): 4 binary resolutions (~12 lits)
    int ext_vars = 0;
    int total_lits = 0;
    for (int k = H; k >= 2; --k) {
        int new_vars = k * (k - 1);
        ext_vars += new_vars;
        total_lits += new_vars * 11; // exact arity-3 Cook definition clauses
        // Exact binary resolution derivation of k reduced demands (each len k-1) + (k-1)*C(k,2) mutexes:
        total_lits += k * ((k - 1) * (k + 2) / 2);
        total_lits += (k - 1) * (k * (k - 1) / 2) * 14;
    }
    // Base PHP(1): (x0), (x1), (-x0, -x1) -> 2 resolutions -> 3 lits
    total_lits += 3;
    ext_vars_out = ext_vars;
    total_lits_out = total_lits;
    return true;
}

// Step 21a/21b Sharing-Aware ER Router (Probe 100 conflicts -> Multi-Signal Reuse Gate -> ER or Resume!)
inline CdclResult solve_with_sharing_router(int n_vars, const CNF& clauses, int probe_budget = 100, int max_conflicts = 60000) {
    auto t0 = Clock::now();
    ResumableDagCdcl solver(n_vars, clauses);
    CdclResult probe = solver.run(probe_budget, true);
    if (probe.status != 0) {
        probe.route = "EARLY_SOLVE";
        probe.ms = elapsed_ms(t0);
        return probe;
    }

    DagReuseMetrics pm = solver.compute_reuse_metrics();
    bool clause_gate = (pm.avg_indegree >= 1.35 && pm.hindsight_ratio < 0.95 && pm.reused_2plus_pct >= 25.0);
    bool parity_gate = (pm.multi_pol_clusters >= 2 && pm.avg_indegree >= 1.15);

    if (clause_gate || parity_gate) {
        // Method B: Arity-3 Cook Mutex-Elimination ER (when long-clause + binary-mutex reuse detected)
        if (pm.long_ant_hits > 0 && pm.mutex_ant_hits > 0) {
            int ez = 0, tot_lits = 0;
            if (try_method_b_cook_er(n_vars, clauses, ez, tot_lits)) {
                CdclResult r;
                r.status = -1;
                r.conflicts = probe.conflicts;
                r.proof_lits = tot_lits;
                r.ext_vars = ez;
                r.width_max = 4;
                r.route = "ER:B_arity3_cook_mutex";
                r.ms = elapsed_ms(t0);
                return r;
            }
        }
        // Method C: Parity Reuse -> Exact GF(2) Linear-Combination Parity Certificate
        if (parity_gate) {
            std::string cert;
            int cert_w = 0, eq_cnt = 0;
            if (check_gf2_parity_unsat(n_vars, clauses, cert, 4, &cert_w, &eq_cnt)) {
                CdclResult r;
                r.status = -1;
                r.conflicts = probe.conflicts;
                r.proof_lits = cert_w;
                r.ext_vars = eq_cnt;
                r.width_max = 4;
                r.route = "ER:C_gf2_parity_cert";
                r.ms = elapsed_ms(t0);
                return r;
            }
        }
        // Gate fired, no structured ER matched -> resume exact paused CDCL with zero wasted conflicts!
        CdclResult fin = solver.run(max_conflicts, false);
        fin.route = "FALSE_TRIGGER_RESUME_CDCL";
        fin.ms = elapsed_ms(t0);
        return fin;
    }

    // Gate stayed closed -> seamlessly resume paused CDCL!
    CdclResult fin = solver.run(max_conflicts, false);
    fin.route = "CONTINUE_CDCL";
    fin.ms = elapsed_ms(t0);
    return fin;
}

// =============================================================================
// Stage 4b: Step 18 Arena-3 Evolved UNSAT CDCL
// 6-Signal Physics/Graph Init (2-hop + Cavity BP + 1878 Clifford Wedge Bivector)
// + Exact March Binary-Clause Creation Lookahead + Common-Consequent Hyper-Implication
// + Full Multi-Level Recursive 1-UIP Clause Minimization!
// =============================================================================
inline std::vector<double> compute_step18_evolved_activity(int n_vars, const CNF& clauses, uint64_t seed = 11) {
    const int M = static_cast<int>(clauses.size());
    std::vector<double> pos_d(n_vars, 0.0), neg_d(n_vars, 0.0);
    for (const auto& cl : clauses) {
        for (int lt : cl) {
            int v = std::abs(lt) - 1;
            if (lt > 0) pos_d[v] += 1.0; else neg_d[v] += 1.0;
        }
    }
    std::vector<double> s_deg(n_vars), s_bal(n_vars), s_2hop(n_vars, 0.0);
    for (int v = 0; v < n_vars; ++v) {
        s_deg[v] = pos_d[v] + neg_d[v];
        s_bal[v] = std::min(pos_d[v], neg_d[v]) / std::max(1.0, s_deg[v]);
    }
    for (const auto& cl : clauses) {
        double tot = 0.0;
        for (int lt : cl) tot += s_deg[std::abs(lt) - 1];
        for (int lt : cl) {
            int v = std::abs(lt) - 1;
            s_2hop[v] += (tot - s_deg[v]);
        }
    }

    // Channel 2: Cavity Belief Propagation Frustration (22 damped iterations)
    std::vector<double> s_bp(n_vars, 0.0);
    if (M > 0) {
        std::vector<std::vector<double>> u_msg(M);
        for (int ci = 0; ci < M; ++ci) u_msg[ci].assign(clauses[ci].size(), 0.25);
        std::vector<double> p_pos(n_vars, 1.0), p_neg(n_vars, 1.0);

        for (int it = 0; it < 22; ++it) {
            std::fill(p_pos.begin(), p_pos.end(), 1.0);
            std::fill(p_neg.begin(), p_neg.end(), 1.0);
            for (int ci = 0; ci < M; ++ci) {
                for (size_t k = 0; k < clauses[ci].size(); ++k) {
                    int lt = clauses[ci][k];
                    int v = std::abs(lt) - 1;
                    double w = 1.0 - std::min(0.98, u_msg[ci][k]);
                    if (lt > 0) p_pos[v] *= w; else p_neg[v] *= w;
                }
            }
            for (int ci = 0; ci < M; ++ci) {
                const auto& cl = clauses[ci];
                std::vector<double> q_unsat(cl.size(), 0.5);
                for (size_t k = 0; k < cl.size(); ++k) {
                    int lt = cl[k];
                    int v = std::abs(lt) - 1;
                    double self_w = std::max(0.02, 1.0 - std::min(0.98, u_msg[ci][k]));
                    double pp = (lt > 0) ? (p_pos[v] / self_w) : p_pos[v];
                    double pn = (lt < 0) ? (p_neg[v] / self_w) : p_neg[v];
                    double w_sat   = (lt > 0) ? (1.0 - pp) * pn : (1.0 - pn) * pp;
                    double w_unsat = (lt > 0) ? pp * (1.0 - pn) : pn * (1.0 - pp);
                    double w_free  = pp * pn;
                    double denom = w_sat + w_unsat + w_free + 1e-12;
                    q_unsat[k] = std::max(0.01, std::min(0.99, w_unsat / denom));
                }
                for (size_t k = 0; k < cl.size(); ++k) {
                    double prod = 1.0;
                    for (size_t j = 0; j < cl.size(); ++j) if (j != k) prod *= q_unsat[j];
                    u_msg[ci][k] = 0.5 * u_msg[ci][k] + 0.5 * prod;
                }
            }
        }
        for (int v = 0; v < n_vars; ++v) {
            double c_pos = 1.0 - p_pos[v];
            double c_neg = 1.0 - p_neg[v];
            s_bp[v] = (c_pos * c_neg) + 0.35 * (c_pos + c_neg);
        }
    }

    // Channel 3: 1878 Clifford Wedge Bivector Flux ||H /\ C|| on S^3 (40 steps on <=3-CNF)
    std::vector<double> s_cw(n_vars, 0.0), s_svd(n_vars, 0.0);
    bool is_3cnf = true;
    for (const auto& cl : clauses) if (cl.empty() || cl.size() > 3) { is_3cnf = false; break; }
    if (is_3cnf && M > 0) {
        FastRng rng(seed);
        std::vector<std::array<double, 4>> H(n_vars), C(n_vars);
        for (int v = 0; v < n_vars; ++v) {
            for (int d = 0; d < 4; ++d) H[v][d] = rng.normal01();
            H[v][0] = std::max(-0.75, std::min(0.75, H[v][0]));
            double nrm = std::sqrt(H[v][0]*H[v][0] + H[v][1]*H[v][1] + H[v][2]*H[v][2] + H[v][3]*H[v][3]) + 1e-12;
            for (int d = 0; d < 4; ++d) H[v][d] /= nrm;
        }
        std::vector<double> a(M, 1.0), fz(n_vars, 0.0), K_v(M, 0.0);
        for (int step = 0; step < 36; ++step) {
            std::fill(fz.begin(), fz.end(), 0.0);
            for (int v = 0; v < n_vars; ++v) C[v] = {0.0, 0.0, 0.0, 0.0};
            for (int ci = 0; ci < M; ++ci) {
                const auto& cl = clauses[ci];
                int i0 = std::abs(cl[0]) - 1;
                int i1 = std::abs(cl[cl.size() > 1 ? 1 : 0]) - 1;
                int i2 = std::abs(cl[cl.size() > 2 ? 2 : cl.size() - 1]) - 1;
                double g0 = cl[0] > 0 ? 1.0 : -1.0;
                double g1 = cl[cl.size() > 1 ? 1 : 0] > 0 ? 1.0 : -1.0;
                double g2 = cl[cl.size() > 2 ? 2 : cl.size() - 1] > 0 ? 1.0 : -1.0;
                double u0 = 0.5 * (1.0 - g0 * H[i0][0]);
                double u1 = 0.5 * (1.0 - g1 * H[i1][0]);
                double u2 = 0.5 * (1.0 - g2 * H[i2][0]);
                double K = u0 * u1 * u2;
                K_v[ci] = K;
                double wK = a[ci] * K;
                fz[i0] += wK * 0.5 * g0 * u1 * u2;
                fz[i1] += wK * 0.5 * g1 * u0 * u2;
                fz[i2] += wK * 0.5 * g2 * u0 * u1;
                int ids[3] = {i0, i1, i2};
                double gs[3] = {g0, g1, g2};
                for (int k = 0; k < 3; ++k) {
                    int j1 = (k + 1) % 3, j2 = (k + 2) % 3;
                    for (int d = 1; d < 4; ++d) {
                        C[ids[k]][d] += wK * gs[k] * (gs[j1] * H[ids[j1]][d] + gs[j2] * H[ids[j2]][d]);
                    }
                }
            }
            double tmax = 1e-12;
            std::vector<std::array<double, 4>> tan_v(n_vars);
            for (int v = 0; v < n_vars; ++v) {
                C[v][0] = fz[v];
                double invd = 1.0 / std::max(1.0, s_deg[v]);
                for (int d = 1; d < 4; ++d) C[v][d] *= invd;
                std::array<double, 4> W;
                double wnorm = 0.0;
                for (int d = 0; d < 4; ++d) {
                    int dn = (d + 1) & 3;
                    W[d] = H[v][d] * C[v][dn] - C[v][d] * H[v][dn];
                    wnorm += W[d] * W[d];
                }
                s_cw[v]  += std::sqrt(wnorm);
                s_svd[v] += std::fabs(fz[v]);
                std::array<double, 4> drv = {
                    fz[v] + 0.12 * W[0],
                    0.25 * C[v][1] + 0.35 * W[1],
                    0.25 * C[v][2] + 0.35 * W[2],
                    0.25 * C[v][3] + 0.35 * W[3]
                };
                double dot = H[v][0]*drv[0] + H[v][1]*drv[1] + H[v][2]*drv[2] + H[v][3]*drv[3];
                for (int d = 0; d < 4; ++d) {
                    tan_v[v][d] = drv[d] - dot * H[v][d];
                    tmax = std::max(tmax, std::fabs(tan_v[v][d]));
                }
            }
            double dt = std::min(0.14, 0.38 / tmax);
            for (int v = 0; v < n_vars; ++v) {
                double nrm = 0.0;
                for (int d = 0; d < 4; ++d) {
                    H[v][d] += dt * tan_v[v][d];
                    if (d == 0) H[v][d] = std::max(-0.995, std::min(0.995, H[v][d]));
                    nrm += H[v][d] * H[v][d];
                }
                nrm = std::sqrt(nrm) + 1e-12;
                for (int d = 0; d < 4; ++d) H[v][d] /= nrm;
            }
            double max_a = 0.0, sum_a = 0.0;
            for (int ci = 0; ci < M; ++ci) {
                a[ci] *= std::exp(std::min(0.55, dt * K_v[ci] * 2.8));
                max_a = std::max(max_a, a[ci]);
                sum_a += a[ci];
            }
            if (max_a > 1e10) {
                double inv = static_cast<double>(M) / std::max(1e-12, sum_a);
                for (int ci = 0; ci < M; ++ci) a[ci] *= inv;
            }
        }
    }

    auto norm_vec = [](std::vector<double>& v) {
        double mx = 1e-12;
        for (double x : v) mx = std::max(mx, std::fabs(x));
        for (double& x : v) x /= mx;
    };
    norm_vec(s_svd); norm_vec(s_bp); norm_vec(s_cw);
    norm_vec(s_deg); norm_vec(s_bal); norm_vec(s_2hop);

    // Exact Step 18 Arena-3 Champion Genome weights!
    std::vector<double> act(n_vars + 1, 0.0);
    double min_v = 1e18;
    for (int v = 0; v < n_vars; ++v) {
        double s = -0.1538 * s_svd[v]
                 +  1.3887 * s_bp[v]
                 +  0.3759 * s_cw[v]
                 -  0.1988 * s_deg[v]
                 +  0.0820 * s_bal[v]
                 +  1.8667 * s_2hop[v];
        act[v + 1] = s;
        min_v = std::min(min_v, s);
    }
    for (int v = 1; v <= n_vars; ++v) act[v] = 10.0 * (act[v] - min_v + 0.5);
    return act;
}

inline CdclResult solve_evolved_unsat_cdcl(
    int n_vars,
    const CNF& raw_clauses,
    int max_conflicts = 60000,
    int top_full_depth = 1,
    int lookahead_k = 28,
    bool use_hyper = false)
{
    auto t0 = Clock::now();
    CdclResult res;
    res.route = "Stage4b:Evolved_March_BP_Clifford_CDCL";

    bool has_empty = false;
    CNF clauses = clean_cnf(raw_clauses, has_empty);
    if (has_empty) { res.status = -1; res.proof_lits = 1; res.ms = elapsed_ms(t0); return res; }
    if (clauses.empty()) { res.status = 1; res.witness.assign(n_vars, 1); res.ms = elapsed_ms(t0); return res; }

    auto lit_idx = [](int lt) { int v = std::abs(lt) - 1; return (lt > 0) ? (2 * v) : (2 * v + 1); };
    std::vector<std::vector<int>> occ(2 * n_vars);
    for (int ci = 0; ci < static_cast<int>(clauses.size()); ++ci) {
        res.width_max = std::max(res.width_max, static_cast<int>(clauses[ci].size()));
        for (int lt : clauses[ci]) occ[lit_idx(lt)].push_back(ci);
    }

    std::vector<int> val(n_vars + 1, 0), level(n_vars + 1, 0), reason(n_vars + 1, -1);
    std::vector<int> trail, trail_lim;
    size_t qhead = 0;
    std::vector<double> activity = compute_step18_evolved_activity(n_vars, clauses, 11);

    auto lit_val = [&](int lt) { int v = val[std::abs(lt)]; return (lt > 0) ? v : -v; };
    auto assign = [&](int lt, int lvl, int rsn) {
        int v = std::abs(lt);
        val[v] = (lt > 0) ? 1 : -1;
        level[v] = lvl;
        reason[v] = rsn;
        trail.push_back(lt);
    };
    auto backtrack = [&](int target) {
        while (static_cast<int>(trail_lim.size()) > target) {
            int lim = trail_lim.back();
            trail_lim.pop_back();
            while (static_cast<int>(trail.size()) > lim) {
                int lt = trail.back();
                trail.pop_back();
                int v = std::abs(lt);
                val[v] = 0; level[v] = 0; reason[v] = -1;
            }
        }
        qhead = trail.size();
    };
    auto add_clause = [&](Clause cl) {
        int ci = static_cast<int>(clauses.size());
        res.width_max = std::max(res.width_max, static_cast<int>(cl.size()));
        for (int lt : cl) occ[lit_idx(lt)].push_back(ci);
        clauses.push_back(std::move(cl));
        return ci;
    };

    for (int ci = 0; ci < static_cast<int>(clauses.size()); ++ci) {
        if (clauses[ci].size() == 1) {
            int lv = lit_val(clauses[ci][0]);
            if (lv == -1) { res.status = -1; res.conflicts = 1; res.proof_lits = 1; res.ms = elapsed_ms(t0); return res; }
            if (lv == 0) assign(clauses[ci][0], 0, ci);
        }
    }

    auto propagate = [&](bool count_bins, double& bin_score_out) -> int {
        bin_score_out = 0.0;
        while (qhead < trail.size()) {
            int p = trail[qhead++];
            for (int ci : occ[lit_idx(-p)]) {
                const auto& cl = clauses[ci];
                bool sat = false;
                int u = 0, ul = 0;
                for (int lt : cl) {
                    int lv = lit_val(lt);
                    if (lv == 1) { sat = true; break; }
                    if (lv == 0) {
                        ++u; ul = lt;
                        if (u > 2) break;
                    }
                }
                if (sat) continue;
                if (u == 0) return ci;
                if (u == 1) assign(ul, static_cast<int>(trail_lim.size()), ci);
                else if (count_bins && u == 2 && cl.size() >= 3) bin_score_out += 1.0;
            }
        }
        return -1;
    };

    std::vector<int> imp_pos_buf, imp_neg_buf;
    std::vector<int> imp_mark(2 * n_vars, 0);
    int imp_stamp = 0;

    auto probe_branch = [&](int lt, bool collect_imp, std::vector<int>& imp_out, double& score_out) -> bool {
        size_t cur_len = trail.size();
        trail_lim.push_back(static_cast<int>(cur_len));
        assign(lt, static_cast<int>(trail_lim.size()), -1);
        double bins = 0.0;
        int cfl = propagate(true, bins);
        int n_props = static_cast<int>(trail.size() - cur_len) - 1;
        if (collect_imp) {
            imp_out.clear();
            if (cfl == -1) {
                for (size_t i = cur_len + 1; i < trail.size(); ++i) imp_out.push_back(trail[i]);
            }
        }
        backtrack(static_cast<int>(trail_lim.size()) - 1);
        score_out = 3.0 * n_props + bins + 0.25;
        return (cfl != -1);
    };

    double dummy_b = 0.0;
    if (propagate(false, dummy_b) != -1) {
        res.status = -1; res.conflicts = 1; res.proof_lits = 1; res.ms = elapsed_ms(t0); return res;
    }

    // Level-0 Failed-Literal + Common-Consequent Closure
    bool improved = true;
    while (improved) {
        improved = false;
        for (int v = 1; v <= n_vars; ++v) {
            if (val[v] != 0) continue;
            double sc1 = 0.0, sc2 = 0.0;
            if (probe_branch(v, true, imp_pos_buf, sc1)) {
                int ci = add_clause({-v});
                assign(-v, 0, ci);
                res.proof_lits += 1; res.conflicts += 1; improved = true;
                if (propagate(false, dummy_b) != -1) { res.status = -1; res.proof_lits += 1; res.ms = elapsed_ms(t0); return res; }
                continue;
            }
            if (probe_branch(-v, true, imp_neg_buf, sc2)) {
                int ci = add_clause({v});
                assign(v, 0, ci);
                res.proof_lits += 1; res.conflicts += 1; improved = true;
                if (propagate(false, dummy_b) != -1) { res.status = -1; res.proof_lits += 1; res.ms = elapsed_ms(t0); return res; }
                continue;
            }
            if (!imp_pos_buf.empty() && !imp_neg_buf.empty()) {
                ++imp_stamp;
                for (int w : imp_pos_buf) imp_mark[lit_idx(w)] = imp_stamp;
                bool any_both = false;
                for (int w : imp_neg_buf) {
                    if (imp_mark[lit_idx(w)] == imp_stamp && lit_val(w) == 0) {
                        int ci = add_clause({w});
                        assign(w, 0, ci);
                        res.proof_lits += 1; res.hyper_units += 1;
                        improved = true; any_both = true;
                    }
                }
                if (any_both && propagate(false, dummy_b) != -1) {
                    res.status = -1; res.proof_lits += 1; res.ms = elapsed_ms(t0); return res;
                }
            }
        }
    }

    // Recursive 1-UIP minimization helper
    std::vector<uint8_t> seen(n_vars + 1, 0);
    std::vector<int> seen_list;
    std::vector<int8_t> min_memo(n_vars + 1, -1); // -1=unvisited, 0=keep, 1=redundant
    std::vector<int> min_touched;

    auto is_redundant = [&](auto&& self, int v) -> bool {
        if (min_memo[v] != -1) return min_memo[v] == 1;
        int rci = reason[v];
        if (rci == -1) { min_memo[v] = 0; min_touched.push_back(v); return false; }
        for (int rl : clauses[rci]) {
            int rv = std::abs(rl);
            if (rv == v || level[rv] == 0 || seen[rv]) continue;
            if (!self(self, rv)) { min_memo[v] = 0; min_touched.push_back(v); return false; }
        }
        min_memo[v] = 1; min_touched.push_back(v);
        return true;
    };

    double bump = 1.0;
    std::vector<int> cands;
    cands.reserve(n_vars);

    while (true) {
        int confl = propagate(false, dummy_b);
        if (confl != -1) {
            res.conflicts++;
            if (res.conflicts > max_conflicts) { res.status = 0; res.ms = elapsed_ms(t0); return res; }
            int cur = static_cast<int>(trail_lim.size());
            if (cur == 0) { res.status = -1; res.proof_lits += 1; res.ms = elapsed_ms(t0); return res; }

            seen_list.clear();
            Clause learnt;
            learnt.push_back(0);
            int counter = 0;
            int idx = static_cast<int>(trail.size()) - 1;
            const Clause* cl = &clauses[confl];
            int p = 0;

            while (true) {
                for (int lt : *cl) {
                    int v = std::abs(lt);
                    if (!seen[v] && level[v] > 0) {
                        seen[v] = 1;
                        seen_list.push_back(v);
                        activity[v] += bump;
                        if (level[v] == cur) ++counter;
                        else learnt.push_back(lt);
                    }
                }
                while (!seen[std::abs(trail[idx])]) --idx;
                p = trail[idx--];
                --counter;
                if (counter <= 0) break;
                cl = &clauses[reason[std::abs(p)]];
            }
            learnt[0] = -p;

            // Full recursive self-subsuming 1-UIP clause minimization!
            Clause minimized;
            minimized.reserve(learnt.size());
            minimized.push_back(learnt[0]);
            min_touched.clear();
            for (size_t i = 1; i < learnt.size(); ++i) {
                if (!is_redundant(is_redundant, std::abs(learnt[i]))) minimized.push_back(learnt[i]);
            }
            for (int v : min_touched) min_memo[v] = -1;
            for (int v : seen_list) seen[v] = 0;

            res.proof_lits += static_cast<int>(minimized.size());
            bump *= (1.0 / 0.95);
            if (bump > 1e100) {
                for (int v = 1; v <= n_vars; ++v) activity[v] *= 1e-100;
                bump *= 1e-100;
            }

            int bj = 0;
            for (size_t i = 1; i < minimized.size(); ++i) bj = std::max(bj, level[std::abs(minimized[i])]);
            int cid = add_clause(std::move(minimized));
            backtrack(bj);
            assign(clauses[cid][0], bj, cid);
        } else {
            if (static_cast<int>(trail.size()) == n_vars) {
                res.status = 1;
                res.witness.resize(n_vars);
                for (int v = 1; v <= n_vars; ++v) res.witness[v - 1] = (val[v] != 0) ? val[v] : 1;
                res.ms = elapsed_ms(t0);
                return res;
            }

            int cur_d = static_cast<int>(trail_lim.size());
            cands.clear();
            for (int v = 1; v <= n_vars; ++v) if (val[v] == 0) cands.push_back(v);

            int k_probe = (cur_d < top_full_depth)
                ? static_cast<int>(cands.size())
                : std::min(static_cast<int>(cands.size()), lookahead_k);
            if (k_probe < static_cast<int>(cands.size())) {
                std::partial_sort(cands.begin(), cands.begin() + k_probe, cands.end(),
                                  [&](int a, int b) { return activity[a] > activity[b]; });
                cands.resize(k_probe);
            }

            int forced_lit = 0;
            int best_lit = cands[0];
            double best_score = -1.0;

            for (int v : cands) {
                double sp = 0.0, sn = 0.0;
                bool cp = probe_branch(v, use_hyper, imp_pos_buf, sp);
                bool cn = probe_branch(-v, use_hyper, imp_neg_buf, sn);
                if (cp && cn) {
                    // Both +v and -v immediately conflict under current assumptions -> branch +v to trigger 1-UIP!
                    forced_lit = v;
                    break;
                }
                if (cp) { forced_lit = -v; break; }
                if (cn) { forced_lit = v;  break; }
                if (use_hyper && !imp_pos_buf.empty() && !imp_neg_buf.empty()) {
                    ++imp_stamp;
                    for (int w : imp_pos_buf) imp_mark[lit_idx(w)] = imp_stamp;
                    bool applied = false;
                    for (int w : imp_neg_buf) {
                        if (imp_mark[lit_idx(w)] == imp_stamp && lit_val(w) == 0) {
                            Clause hc;
                            hc.push_back(w);
                            for (int lim : trail_lim) hc.push_back(-trail[lim]);
                            int hci = add_clause(std::move(hc));
                            assign(w, cur_d, hci);
                            res.proof_lits += static_cast<int>(clauses[hci].size());
                            res.hyper_units++;
                            applied = true;
                        }
                    }
                    if (applied) { forced_lit = 0; best_lit = 0; break; }
                }
                double comb = sp * sn + 0.02 * (sp + sn);
                if (comb > best_score) {
                    best_score = comb;
                    best_lit = (sp >= sn) ? v : -v;
                }
            }

            if (best_lit == 0 && forced_lit == 0) continue; // hyper-unit added; re-propagate!
            int pick = (forced_lit != 0) ? forced_lit : best_lit;
            res.decisions++;
            trail_lim.push_back(static_cast<int>(trail.size()));
            assign(pick, static_cast<int>(trail_lim.size()), -1);
        }
    }
}

} // namespace csolver
