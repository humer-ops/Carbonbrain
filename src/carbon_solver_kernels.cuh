#pragma once
// =============================================================================
// CarbonSolver GPU Kernels — Pure CUDA 13.2 (Blackwell sm_120a)
// 64-Walker Parallel Step-18 Evolved Continuous Spinor ODE Engine
//
// Physics discovered by Darwinian Evolution (Step 18 Arena 2, 960 sims):
//   - Sub-quadratic violation potential H = sum a_m * K_m^p (p = 1.3916)
//   - Inverted Ginzburg-Landau equator softening (gl_coeff = -0.1172)
//   - Momentum inertia (0.5714) + midpoint damping (mid_mix = 0.0683)
//   - Clause-weight forgetting (a_decay = 0.0311) + adaptive growth (a_rate = 3.5725)
//   - Periodic Levy-style exploratory spin kicks (kick_noise = 0.1405 every 25 steps)
//   - Dual readout: sign(z) AND Period-2 midpoint sign(0.5 * (z + z_prev))
//
// Each CUDA block executes 1 independent Spinor ODE walker in parallel on GPU!
// Zero cuBLAS, zero PyTorch, O(n + m) per walker.
// =============================================================================

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <vector>
#include "carbon_solver_types.h"

namespace csolver {

struct SpinorOdeParams {
    float k_power;
    float a_rate;
    float a_decay;
    float momentum;
    float gl_coeff;
    float mid_mix;
    float kick_noise;
    float dt_cap;
    float step_scale;
};

// Step 18 Arena-2 Evolved Champion Genome (75.0% blind N=150 single-walker vs 41.7% Base-R5!)
inline SpinorOdeParams evolved_spinor_params() {
    return {
        1.3916f,  // k_power
        3.5725f,  // a_rate
        0.0311f,  // a_decay
        0.5714f,  // momentum
        -0.1172f, // gl_coeff (inverted Ginzburg-Landau equator softening!)
        0.0683f,  // mid_mix
        0.1405f,  // kick_noise
        0.1930f,  // dt_cap
        0.4652f   // step_scale
    };
}

// Baseline R5 CTDS Spinor ODE (for apples-to-apples GPU A/B benchmarking!)
inline SpinorOdeParams base_r5_spinor_params() {
    return {
        2.0000f,  // k_power (quadratic)
        2.8000f,  // a_rate
        0.0000f,  // a_decay
        0.0000f,  // momentum
        0.0000f,  // gl_coeff
        0.0000f,  // mid_mix
        0.0000f,  // kick_noise
        0.1000f,  // dt_cap
        0.3500f   // step_scale
    };
}

__device__ __forceinline__ uint32_t d_hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ float d_u01(uint32_t& st) {
    st = d_hash32(st + 0x9e3779b9u);
    return (st >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float d_normal(uint32_t& st) {
    float u1 = fmaxf(1e-6f, d_u01(st));
    float u2 = d_u01(st);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * u2);
}

// 1 block = 1 independent Spinor ODE walker (128 threads/block)
// Workspace layout in global memory per walker w:
//   z[w*N], z_prev[w*N], v_mom[w*N], fz[w*N], a[w*M], K_buf[w*M]
__global__ void k_spinor_ode_walkers(
    const int* __restrict__ cl_idx,     // [M * 3]
    const float* __restrict__ cl_sgn,   // [M * 3]
    int N, int M, int max_steps,
    SpinorOdeParams P,
    uint32_t base_seed,
    float* __restrict__ ws_z,           // [W * N]
    float* __restrict__ ws_zprev,       // [W * N]
    float* __restrict__ ws_vmom,        // [W * N]
    float* __restrict__ ws_fz,          // [W * N]
    float* __restrict__ ws_a,           // [W * M]
    float* __restrict__ ws_K,           // [W * M]
    int* __restrict__ out_solved,       // [W] 1 if solved, else 0
    int* __restrict__ out_steps,        // [W] step solved or max_steps
    int* __restrict__ out_best_unsat,   // [W] minimum unsat count seen
    int* __restrict__ out_best_assign,  // [W * N] best {-1, +1} polarity
    int* __restrict__ global_stop,      // [1] early-exit flag when any walker solves (if early_stop)
    int early_stop)
{
    int w = blockIdx.x;
    int tid = threadIdx.x;
    int nthr = blockDim.x;

    float* z      = ws_z     + (size_t)w * N;
    float* z_prev = ws_zprev + (size_t)w * N;
    float* v_mom  = ws_vmom  + (size_t)w * N;
    float* fz     = ws_fz    + (size_t)w * N;
    float* a      = ws_a     + (size_t)w * M;
    float* K_buf  = ws_K     + (size_t)w * M;
    int* best_asg = out_best_assign + (size_t)w * N;

    __shared__ int s_u1;
    __shared__ int s_u2;
    __shared__ float s_red[128];
    __shared__ float s_fmax;
    __shared__ float s_mean_a;
    __shared__ float s_max_a;
    __shared__ int s_best_u;
    __shared__ int s_done;

    if (tid == 0) {
        s_best_u = M + 1;
        s_done = 0;
        out_solved[w] = 0;
        out_steps[w] = max_steps;
    }

    // Initialize spins z in [-0.75, +0.75] and clause weights a = 1
    uint32_t rng = base_seed ^ (uint32_t)(w * 2654435761u) ^ (uint32_t)(tid * 2246822519u);
    for (int i = tid; i < N; i += nthr) {
        float zv = -0.75f + 1.50f * d_u01(rng);
        z[i] = zv;
        z_prev[i] = zv;
        v_mom[i] = 0.0f;
        best_asg[i] = (zv >= 0.0f) ? 1 : -1;
    }
    for (int c = tid; c < M; c += nthr) {
        a[c] = 1.0f;
    }
    __syncthreads();

    for (int step = 1; step <= max_steps; ++step) {
        if (early_stop && (step & 7) == 1) {
            if (tid == 0) s_done = atomicAdd(global_stop, 0);
            __syncthreads();
            if (s_done) break;
        }

        // 1. Check discrete SAT readout for BOTH sign(z) and Period-2 midpoint sign(z + z_prev)
        int loc_u1 = 0, loc_u2 = 0;
        for (int c = tid; c < M; c += nthr) {
            int i0 = cl_idx[3 * c + 0], i1 = cl_idx[3 * c + 1], i2 = cl_idx[3 * c + 2];
            float s0 = cl_sgn[3 * c + 0], s1 = cl_sgn[3 * c + 1], s2 = cl_sgn[3 * c + 2];

            float b0 = (z[i0] >= 0.0f) ? 1.0f : -1.0f;
            float b1 = (z[i1] >= 0.0f) ? 1.0f : -1.0f;
            float b2 = (z[i2] >= 0.0f) ? 1.0f : -1.0f;
            if (s0 * b0 < 0.0f && s1 * b1 < 0.0f && s2 * b2 < 0.0f) loc_u1++;

            float m0 = ((z[i0] + z_prev[i0]) >= 0.0f) ? 1.0f : -1.0f;
            float m1 = ((z[i1] + z_prev[i1]) >= 0.0f) ? 1.0f : -1.0f;
            float m2 = ((z[i2] + z_prev[i2]) >= 0.0f) ? 1.0f : -1.0f;
            if (s0 * m0 < 0.0f && s1 * m1 < 0.0f && s2 * m2 < 0.0f) loc_u2++;
        }
        if (tid == 0) { s_u1 = 0; s_u2 = 0; }
        __syncthreads();
        atomicAdd(&s_u1, loc_u1);
        atomicAdd(&s_u2, loc_u2);
        __syncthreads();

        int u1 = s_u1, u2 = s_u2;
        if (u1 == 0 || u2 == 0) {
            bool use_mid = (u1 != 0);
            for (int i = tid; i < N; i += nthr) {
                float zv = use_mid ? (z[i] + z_prev[i]) : z[i];
                best_asg[i] = (zv >= 0.0f) ? 1 : -1;
            }
            if (tid == 0) {
                out_solved[w] = 1;
                out_steps[w] = step;
                out_best_unsat[w] = 0;
                if (early_stop) atomicExch(global_stop, 1);
            }
            __syncthreads();
            return;
        }
        if (u1 < s_best_u) {
            for (int i = tid; i < N; i += nthr) best_asg[i] = (z[i] >= 0.0f) ? 1 : -1;
            if (tid == 0) s_best_u = u1;
            __syncthreads();
        }

        // 2. Zero forces & compute clause violations K_m and scatter forces onto spins
        for (int i = tid; i < N; i += nthr) fz[i] = 0.0f;
        __syncthreads();

        float loc_sum_a = 0.0f;
        for (int c = tid; c < M; c += nthr) {
            int i0 = cl_idx[3 * c + 0], i1 = cl_idx[3 * c + 1], i2 = cl_idx[3 * c + 2];
            float s0 = cl_sgn[3 * c + 0], s1 = cl_sgn[3 * c + 1], s2 = cl_sgn[3 * c + 2];
            float u0 = 0.5f * (1.0f - s0 * z[i0]);
            float u1v = 0.5f * (1.0f - s1 * z[i1]);
            float u2v = 0.5f * (1.0f - s2 * z[i2]);
            float K = u0 * u1v * u2v;
            K_buf[c] = K;
            float ac = a[c];
            loc_sum_a += ac;

            float wKp = ac * powf(fmaxf(K, 1e-12f), P.k_power - 1.0f);
            atomicAdd(&fz[i0], wKp * (0.5f * s0) * u1v * u2v);
            atomicAdd(&fz[i1], wKp * (0.5f * s1) * u0  * u2v);
            atomicAdd(&fz[i2], wKp * (0.5f * s2) * u0  * u1v);
        }

        // Reduce sum(a) -> mean_a
        s_red[tid] = loc_sum_a;
        __syncthreads();
        for (int s = nthr >> 1; s > 0; s >>= 1) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        if (tid == 0) s_mean_a = s_red[0] / (float)M;
        __syncthreads();
        float mean_a = s_mean_a;

        // 3. Add inverted Ginzburg-Landau equator term & reduce fmax
        float loc_fmax = 0.0f;
        for (int i = tid; i < N; i += nthr) {
            float zv = z[i];
            float f = fz[i] + P.gl_coeff * mean_a * (1.0f - zv * zv) * zv;
            fz[i] = f;
            loc_fmax = fmaxf(loc_fmax, fabsf(f));
        }
        s_red[tid] = loc_fmax;
        __syncthreads();
        for (int s = nthr >> 1; s > 0; s >>= 1) {
            if (tid < s) s_red[tid] = fmaxf(s_red[tid], s_red[tid + s]);
            __syncthreads();
        }
        if (tid == 0) s_fmax = s_red[0] + 1e-12f;
        __syncthreads();

        float dt = fminf(P.dt_cap, P.step_scale / s_fmax);
        bool do_kick = (P.kick_noise > 0.0f && (step % 25 == 0));

        // 4. Momentum + optional spin kick + midpoint blend + clamp to (-0.995, 0.995)
        for (int i = tid; i < N; i += nthr) {
            float zv = z[i];
            float zp = z_prev[i];
            float vm = P.momentum * v_mom[i] + dt * fz[i];
            v_mom[i] = vm;
            float zc = zv + vm;
            if (do_kick) zc += P.kick_noise * d_normal(rng);
            float zn = (1.0f - P.mid_mix) * zc + P.mid_mix * zp;
            zn = fminf(0.995f, fmaxf(-0.995f, zn));
            z_prev[i] = zv;
            z[i] = zn;
        }

        // 5. Update clause Lagrange weights a_m with forgetting & anti-overflow normalization
        float loc_max_a = 0.0f;
        float loc_sum_a2 = 0.0f;
        for (int c = tid; c < M; c += nthr) {
            float ac = a[c] * expf(fminf(0.65f, dt * K_buf[c] * P.a_rate));
            if (P.a_decay > 0.0f) {
                ac = (1.0f - P.a_decay) * ac + P.a_decay * mean_a;
            }
            a[c] = ac;
            loc_max_a = fmaxf(loc_max_a, ac);
            loc_sum_a2 += ac;
        }
        s_red[tid] = loc_max_a;
        __syncthreads();
        for (int s = nthr >> 1; s > 0; s >>= 1) {
            if (tid < s) s_red[tid] = fmaxf(s_red[tid], s_red[tid + s]);
            __syncthreads();
        }
        if (tid == 0) s_max_a = s_red[0];
        __syncthreads();

        if (s_max_a > 1e12f) {
            s_red[tid] = loc_sum_a2;
            __syncthreads();
            for (int s = nthr >> 1; s > 0; s >>= 1) {
                if (tid < s) s_red[tid] += s_red[tid + s];
                __syncthreads();
            }
            float inv_m = (float)M / fmaxf(s_red[0], 1e-12f);
            for (int c = tid; c < M; c += nthr) a[c] *= inv_m;
            __syncthreads();
        }
    }

    if (tid == 0) out_best_unsat[w] = s_best_u;
}

struct GpuSpinorResult {
    bool solved = false;
    int walkers_solved = 0;
    int best_steps = 0;
    int best_unsat = 0;
    std::vector<int> best_assign; // 0-based {-1, +1}
    double gpu_ms = 0.0;
};

// Reusable GPU runner for <= 3-CNF formulas across W parallel Spinor ODE walkers
inline GpuSpinorResult run_gpu_spinor_ode(
    int n_vars,
    const CNF& clauses,
    const SpinorOdeParams& params,
    int n_walkers = 64,
    int max_steps = 700,
    uint32_t seed = 42,
    bool early_stop = true)
{
    GpuSpinorResult res;
    int M = static_cast<int>(clauses.size());
    if (n_vars <= 0 || M <= 0) return res;
    for (const auto& cl : clauses) {
        if (cl.empty() || cl.size() > 3) return res;
    }

    std::vector<int> h_idx(3 * M);
    std::vector<float> h_sgn(3 * M);
    for (int c = 0; c < M; ++c) {
        const auto& cl = clauses[c];
        for (int k = 0; k < 3; ++k) {
            int lt = (k < static_cast<int>(cl.size())) ? cl[k] : cl.back();
            h_idx[3 * c + k] = std::abs(lt) - 1;
            h_sgn[3 * c + k] = (lt > 0) ? 1.0f : -1.0f;
        }
    }

    int *d_idx = nullptr, *d_solved = nullptr, *d_steps = nullptr, *d_best_u = nullptr;
    int *d_best_asg = nullptr, *d_stop = nullptr;
    float *d_sgn = nullptr, *d_z = nullptr, *d_zp = nullptr, *d_vm = nullptr;
    float *d_fz = nullptr, *d_a = nullptr, *d_K = nullptr;

    cudaMalloc(&d_idx, sizeof(int) * 3 * M);
    cudaMalloc(&d_sgn, sizeof(float) * 3 * M);
    cudaMalloc(&d_z,   sizeof(float) * n_walkers * n_vars);
    cudaMalloc(&d_zp,  sizeof(float) * n_walkers * n_vars);
    cudaMalloc(&d_vm,  sizeof(float) * n_walkers * n_vars);
    cudaMalloc(&d_fz,  sizeof(float) * n_walkers * n_vars);
    cudaMalloc(&d_a,   sizeof(float) * n_walkers * M);
    cudaMalloc(&d_K,   sizeof(float) * n_walkers * M);
    cudaMalloc(&d_solved, sizeof(int) * n_walkers);
    cudaMalloc(&d_steps,  sizeof(int) * n_walkers);
    cudaMalloc(&d_best_u, sizeof(int) * n_walkers);
    cudaMalloc(&d_best_asg, sizeof(int) * n_walkers * n_vars);
    cudaMalloc(&d_stop, sizeof(int));

    cudaMemcpy(d_idx, h_idx.data(), sizeof(int) * 3 * M, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sgn, h_sgn.data(), sizeof(float) * 3 * M, cudaMemcpyHostToDevice);
    cudaMemset(d_stop, 0, sizeof(int));

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    k_spinor_ode_walkers<<<n_walkers, 128>>>(
        d_idx, d_sgn, n_vars, M, max_steps, params, seed,
        d_z, d_zp, d_vm, d_fz, d_a, d_K,
        d_solved, d_steps, d_best_u, d_best_asg, d_stop, early_stop ? 1 : 0);

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    res.gpu_ms = ms;

    std::vector<int> h_solved(n_walkers), h_steps(n_walkers), h_best_u(n_walkers);
    cudaMemcpy(h_solved.data(), d_solved, sizeof(int) * n_walkers, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_steps.data(),  d_steps,  sizeof(int) * n_walkers, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_best_u.data(), d_best_u, sizeof(int) * n_walkers, cudaMemcpyDeviceToHost);

    int pick = 0;
    int min_u = M + 1;
    int min_steps = max_steps + 1;
    for (int w = 0; w < n_walkers; ++w) {
        if (h_solved[w]) {
            res.walkers_solved++;
            if (!res.solved || h_steps[w] < min_steps) {
                res.solved = true;
                min_steps = h_steps[w];
                min_u = 0;
                pick = w;
            }
        } else if (!res.solved && h_best_u[w] < min_u) {
            min_u = h_best_u[w];
            pick = w;
        }
    }

    res.best_unsat = min_u;
    res.best_steps = res.solved ? min_steps : max_steps;
    res.best_assign.resize(n_vars);
    cudaMemcpy(
        res.best_assign.data(),
        d_best_asg + (size_t)pick * n_vars,
        sizeof(int) * n_vars,
        cudaMemcpyDeviceToHost);

    // 100% deterministic CPU O(m) soundness verification!
    if (res.solved && !verify_witness(clauses, res.best_assign)) {
        res.solved = false;
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_idx); cudaFree(d_sgn); cudaFree(d_z); cudaFree(d_zp);
    cudaFree(d_vm);  cudaFree(d_fz);  cudaFree(d_a); cudaFree(d_K);
    cudaFree(d_solved); cudaFree(d_steps); cudaFree(d_best_u);
    cudaFree(d_best_asg); cudaFree(d_stop);
    return res;
}

} // namespace csolver
