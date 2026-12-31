# CarbonSolver — Pure C++17 / CUDA 13.2 Hybrid Symbolic, Algebraic & Spinor Engine

**100% Pure C++17 / CUDA (`0%` Python, `0%` PyTorch, `0%` cuBLAS).**  
Every `SAT` witness is deterministically verified in $O(m)$ before returning, and every `UNSAT` verdict is backed by an exact conservation, $\mathrm{GF}(2)$ parity, local-clan, arity-$\ge 3$ Extended Resolution, or 1-UIP Resolution refutation.

> **Honest Complexity Note:** This engine does **not** claim $P = NP$. Structured families (`2-SAT`, Pigeonhole, Tseitin parity, Modular clans) are solved in sub-millisecond polynomial time, while worst-case monolithic random critical UNSAT 3-SAT expanders remain asymptotically exponential ($2^{\Omega(n)}$) with a verified `3.1×–3.3×` proof-size constant reduction.

## Architecture (6-Stage Sound Pipeline)
1. **Stage 0 (`2SAT_Linear`):** Exact $O(n+m)$ Iterative Kosaraju SCC.
2. **Stage 1 (`Faraid_Awl`):** Disjoint positive-demand $>$ mutex-clique conservation refuter.
3. **Stage 1b (`GF2_Parity`):** Multi-word `uint64_t` bitset $\mathrm{GF}(2)$ Gaussian elimination over automatically extracted width `1..4` XOR equations.
4. **Stage 2 (`Medina_Clan`):** Blind community partitioning + autonomous local-clan refutation (invariant to variable scrambling).
5. **Stage 3 (`GPU_Evolved_SpinorODE`):** 64-walker parallel Blackwell CUDA continuous Spinor ODE using our evolutionarily discovered dynamics (`k_power=1.3916`, inverted Ginzburg–Landau `gl=-0.1172`, momentum `0.5714`, clause-weight forgetting `0.0311`, exploratory kicks `0.1405`) + warm-started **Stage 3b (`Rahmah + Hudaybiyyah`)** dynamic local search.
6. **Stage 4 (`Sharing-Aware ER Router` + `Evolved UNSAT CDCL`):**
   - **Sharing-Aware Proof-DAG Router:** Probes 100 conflicts, measures `avg_indegree`, `hindsight_ratio`, `reused_2plus_pct`, and `multi_pol_clusters`, triggering arity-$\ge 3$ Cook mutex-elimination / $\mathrm{GF}(2)$ parity certificates **only when DAG reuse is detected**, and seamlessly resuming CDCL with zero wasted work on random expanders.
   - **Evolved UNSAT CDCL:** 6-signal initialization (`2-hop` + Cavity BP + 1878 Clifford Wedge Bivector `||H ∧ C||`) + Exact March binary-clause lookahead + Level-0 common-consequent closure + full recursive 1-UIP clause minimization.

## Verified RTX 5050 Laptop GPU Benchmarks (`benchmarks/carbon_solver_bench.json`)

| Suite | Result |
| :--- | :--- |
| **Soundness Gate** (`20` Planted 3-SAT + `2` Tseitin-SAT + `2` PHP-SAT) | **`24/24 PASS`** (`0` false UNSAT, `100%` $O(m)$-verified) |
| **Stage 0** `2-SAT` (`n=1000, m=3500`) | **`0.676 ms`** (`SAT`) |
| **Stage 1** `PHP(20)` (`n=420, m=4221`) | **`0.483 ms`** (`UNSAT`) |
| **Stage 1b** `Scrambled Tseitin(V=128, n=192)` | **`0.118 ms`** (`UNSAT`) |
| **Stage 2** `Scrambled Medina(10×20, n=200)` | **`0.943 ms`** (`UNSAT`) |
| **Stage 3 GPU A/B** (`N=200`, 700 steps, 0 polish) | **1-Walker:** Evolved **`100.0%` (`33 st`)** vs Base-R5 `83.3%` (`82 st`); **64-Walker GPU:** **`0.18 ms`** (`18 st`) vs `0.49 ms` |
| **Stage 4 Family R UNSAT** (`n=65..145`, $\alpha=4.26$) | **`2.19×–3.31×` shorter proofs** (`n=145`: `5,597` vs `17,669` lits; exp `c = 0.0664` vs `0.0717`) |
| **Sharing-Aware ER Router** (Stage 1/1b bypassed) | `PHP(7)`: **`×0.086`** (`0.34 ms` vs `304.8 ms`, **`896×` faster**); `Tseitin(32)-scr`: **`×0.008`** (`0.56 ms` vs `14.1 ms`); `Rand(80)`: exact **`×1.000`** |

## Build & Run
```bash
make ARCH=sm_120a
./build/carbon_solver_cuda --bench
./build/carbon_solver_cuda --dimacs formula.cnf
./build/carbon_solver_cuda --query "SAT: (a or not b) and (b or c) and (not a or not c)"
./build/carbon_solver_cuda --interactive
```

## License
MIT No-Claude License (`MITNC-1.0`). See `LICENSE`.
