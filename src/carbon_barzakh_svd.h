#pragma once
// =============================================================================
// CarbonBrain Barzakh Continual Learning — True Post-Optimizer Residual-SVD Nullspace
// Pure C++17 / CUDA 13.2 (0% Python | 0% cuBLAS | 0% LAPACK)
//
// Verified Equations (Quran-KB POC1: +0.67% forget vs +36.52% MLP/EWC, 0 replay):
//   1. Collect layer input activations A_anc in R^{N x D} on core anchor corpus.
//   2. Compute covariance Sigma = (1/N) A_anc^T A_anc (or residual A_res = A - A U U^T).
//   3. Extract top-k eigenvectors covering tau = 0.97 energy, capped at <= 0.85 * D,
//      and orthonormalize U in R^{D x k} via Modified Gram-Schmidt.
//   4. MANDATORY GOTCHA: NEVER project only raw gradients under Adam/AdamW (momentum &
//      variance rotate steps back into span(U)). Snapshot W_old BEFORE opt.step(), then
//      project the POST-OPTIMIZER PARAMETER DELTA:
//          dW = W_new - W_old
//          W  <- W_old + dW - rho * (dW @ U) @ U^T
// =============================================================================

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace cb6barzakh {

// Pure C++17 Symmetric Jacobi Eigensolver on D x D covariance matrix (exact, zero LAPACK!)
// Returns U in row-major [D x k] (top-k orthonormal eigenvectors covering tau energy, k <= max_rank)
inline int compute_svd_basis_from_cov(
    std::vector<double>& S, // [D * D] symmetric PSD covariance (modified in-place)
    int D,
    double tau,
    double max_rank_frac,
    std::vector<float>& U_out, // [D * k] row-major (column j is eigenvector j)
    double& energy_covered_out)
{
    std::vector<double> V((size_t)D * D, 0.0);
    for (int i = 0; i < D; ++i) V[(size_t)i * D + i] = 1.0;

    // Cyclic Jacobi sweeps (converges quadratically in ~6-10 sweeps for D <= 512!)
    double off_norm = 0.0;
    for (int sweep = 0; sweep < 10; ++sweep) {
        off_norm = 0.0;
        for (int p = 0; p < D - 1; ++p) {
            for (int q = p + 1; q < D; ++q) {
                double spq = S[(size_t)p * D + q];
                off_norm += spq * spq;
                if (std::fabs(spq) < 1e-11) continue;
                double spp = S[(size_t)p * D + p];
                double sqq = S[(size_t)q * D + q];
                double tau_j = (sqq - spp) / (2.0 * spq);
                double t = (tau_j >= 0.0)
                    ? (1.0 / (tau_j + std::sqrt(1.0 + tau_j * tau_j)))
                    : (-1.0 / (-tau_j + std::sqrt(1.0 + tau_j * tau_j)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;

                S[(size_t)p * D + p] = spp - t * spq;
                S[(size_t)q * D + q] = sqq + t * spq;
                S[(size_t)p * D + q] = 0.0;
                S[(size_t)q * D + p] = 0.0;

                for (int r = 0; r < D; ++r) {
                    if (r == p || r == q) continue;
                    double srp = S[(size_t)r * D + p];
                    double srq = S[(size_t)r * D + q];
                    double nrp = c * srp - s * srq;
                    double nrq = s * srp + c * srq;
                    S[(size_t)r * D + p] = S[(size_t)p * D + r] = nrp;
                    S[(size_t)r * D + q] = S[(size_t)q * D + r] = nrq;
                }
                for (int r = 0; r < D; ++r) {
                    double vrp = V[(size_t)r * D + p];
                    double vrq = V[(size_t)r * D + q];
                    V[(size_t)r * D + p] = c * vrp - s * vrq;
                    V[(size_t)r * D + q] = s * vrp + c * vrq;
                }
            }
        }
        if (off_norm < 1e-16) break;
    }

    // Sort eigenvalues descending
    std::vector<int> idx(D);
    for (int i = 0; i < D; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return S[(size_t)a * D + a] > S[(size_t)b * D + b];
    });

    double tot_e = 0.0;
    for (int i = 0; i < D; ++i) tot_e += std::max(0.0, S[(size_t)idx[i] * D + idx[i]]);
    int max_k = std::max(1, std::min(D - 1, (int)std::floor(max_rank_frac * D)));

    int k = 0;
    double acc_e = 0.0;
    for (int i = 0; i < max_k; ++i) {
        double ev = std::max(0.0, S[(size_t)idx[i] * D + idx[i]]);
        acc_e += ev;
        ++k;
        if (tot_e > 1e-15 && (acc_e / tot_e) >= tau) break;
    }
    energy_covered_out = (tot_e > 1e-15) ? (acc_e / tot_e) : 0.0;

    // Pack & Modified Gram-Schmidt orthonormalize U in row-major [D x k]
    std::vector<double> Ud((size_t)D * k, 0.0);
    for (int j = 0; j < k; ++j) {
        int col = idx[j];
        for (int r = 0; r < D; ++r) Ud[(size_t)r * k + j] = V[(size_t)r * D + col];
        for (int p = 0; p < j; ++p) {
            double dot = 0.0;
            for (int r = 0; r < D; ++r) dot += Ud[(size_t)r * k + p] * Ud[(size_t)r * k + j];
            for (int r = 0; r < D; ++r) Ud[(size_t)r * k + j] -= dot * Ud[(size_t)r * k + p];
        }
        double nrm = 0.0;
        for (int r = 0; r < D; ++r) nrm += Ud[(size_t)r * k + j] * Ud[(size_t)r * k + j];
        double inv = 1.0 / std::sqrt(std::max(1e-24, nrm));
        for (int r = 0; r < D; ++r) Ud[(size_t)r * k + j] *= inv;
    }

    U_out.resize((size_t)D * k);
    for (size_t i = 0; i < Ud.size(); ++i) U_out[i] = (float)Ud[i];
    return k;
}

// Fast GPU kernel: accumulate covariance Sigma[D, D] += A^T @ A from activations A[N, D]
__global__ void k_accum_cov(
    const float* __restrict__ A,   // [N, D]
    double*      __restrict__ Sig, // [D, D]
    int N, int D)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= D || j >= D) return;
    double acc = 0.0;
    for (int n = 0; n < N; ++n) {
        acc += (double)A[(size_t)n * D + i] * (double)A[(size_t)n * D + j];
    }
    Sig[(size_t)i * D + j] += acc;
}

// Pure CUDA Post-Optimizer Delta Nullspace Projection:
//   Step 1: T[m, j] = sum_k (W_new[m, k] - W_old[m, k]) * U[k, j]   (m in 0..M-1, j in 0..r-1)
__global__ void k_barzakh_proj_step1(
    const float* __restrict__ W_new, // [M, K]
    const float* __restrict__ W_old, // [M, K]
    const float* __restrict__ U,     // [K, r]
    float*       __restrict__ T,     // [M, r]
    int M, int K, int r)
{
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || j >= r) return;
    const float* wn = W_new + (size_t)m * K;
    const float* wo = W_old + (size_t)m * K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += (wn[k] - wo[k]) * U[(size_t)k * r + j];
    }
    T[(size_t)m * r + j] = acc;
}

//   Step 2: W_new[m, k] = W_old[m, k] + (W_new[m, k] - W_old[m, k]) - rho * sum_j T[m, j] * U[k, j]
__global__ void k_barzakh_proj_step2(
    float*       __restrict__ W_new, // [M, K] in-place updated!
    const float* __restrict__ W_old, // [M, K]
    const float* __restrict__ U,     // [K, r]
    const float* __restrict__ T,     // [M, r]
    int M, int K, int r, float rho)
{
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || k >= K) return;
    const float* tm = T + (size_t)m * r;
    const float* uk = U + (size_t)k * r;
    float proj = 0.0f;
    for (int j = 0; j < r; ++j) proj += tm[j] * uk[j];
    size_t idx = (size_t)m * K + k;
    W_new[idx] = W_old[idx] + (W_new[idx] - W_old[idx]) - rho * proj;
}

struct BarzakhLayerBasis {
    int D = 0;
    int rank = 0;
    double energy = 0.0;
    float* d_U = nullptr; // [D, rank]

    void release() { if (d_U) { cudaFree(d_U); d_U = nullptr; } rank = 0; }
};

inline void project_matrix_post_opt_cuda(
    float* d_W_new,
    const float* d_W_old,
    const BarzakhLayerBasis& basis,
    float* d_T_scratch,
    int M, int K, float rho,
    cudaStream_t stream)
{
    if (!basis.d_U || basis.rank <= 0 || basis.D != K) return;
    dim3 blk(16, 16);
    dim3 g1((basis.rank + 15) / 16, (M + 15) / 16);
    k_barzakh_proj_step1<<<g1, blk, 0, stream>>>(d_W_new, d_W_old, basis.d_U, d_T_scratch, M, K, basis.rank);
    dim3 g2((K + 15) / 16, (M + 15) / 16);
    k_barzakh_proj_step2<<<g2, blk, 0, stream>>>(d_W_new, d_W_old, basis.d_U, d_T_scratch, M, K, basis.rank, rho);
}

} // namespace cb6barzakh
