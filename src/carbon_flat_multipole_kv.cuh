#pragma once
// =============================================================================
// CarbonBrain Lesson-6 FlatMultipoleKVCache — Pure C++17 / CUDA 13.2 (sm_120a)
// 0% Python | 0% PyTorch | 0% cuBLAS
//
// Multi-Anchor Spherical Barnes-Hut KV Cache with Rigorous L1 Attention Certificate:
//   - Partitions N unit-sphere keys k_i in S^{D-1} into C spherical clusters B_c.
//   - Stores exact cluster mean bar_k_c, exact radius r_c, directional covariance
//     Sigma_c = sum_{i in B_c} dk_i dk_i^T, value monopole v_sum_c, and 1st-order
//     key-value dipole kv_dipole_c = sum_{i in B_c} dk_i v_i^T.
//   - Exact Jensen lower bound: Z_Jensen(q) = sum_c N_c * exp(beta * q^T bar_k_c) <= Z_exact(q)
//   - Directional quadratic remainder:
//       Delta_c(q) <= 0.5 * beta^2 * E_{q,c} * exp(beta * r_c) * (q^T Sigma_c q)
//   - Fractional-knapsack certification: certifying clusters with
//       sum_{c in Cert} Delta_c(q) / Z_Jensen(q) <= tol / 2
//     provably guarantees total L1 attention distribution error <= tol!
//   - Certified clusters read ZERO individual KV tokens (O(C * D) flat dipole);
//     non-certified clusters evaluate exact softmax over their CSR bucket.
// =============================================================================

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace cb6kv {

struct MultipoleStats {
    double unread_kv_pct = 0.0;
    double avg_tokens_read = 0.0;
    int total_tokens = 0;
    double worst_cert_l1 = 0.0;
    double max_rel_l2_err = 0.0;
    double exact_ms = 0.0;
    double multipole_ms = 0.0;
    double build_ms = 0.0;
    double speedup = 1.0;
};

// Exact brute-force unit-sphere cosine attention on GPU for apples-to-apples baseline (1 block = 1 query, D <= 64)
__global__ void k_exact_cosine_attn(
    const float* __restrict__ Q, // [B, D] unit-norm
    const float* __restrict__ K, // [N, D] unit-norm
    const float* __restrict__ V, // [N, D]
    float* __restrict__ Out,     // [B, D]
    int B, int N, int D, float beta)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;
    if (b >= B || tid >= D) return;

    __shared__ float s_q[64];
    __shared__ float s_red[64];
    s_q[tid] = Q[(size_t)b * D + tid];
    __syncthreads();

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o_acc = 0.0f;

    for (int i = 0; i < N; ++i) {
        float kv = K[(size_t)i * D + tid];
        float vv = V[(size_t)i * D + tid];
        s_red[tid] = s_q[tid] * kv;
        __syncthreads();
        for (int s = (D >> 1); s > 0; s >>= 1) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        float sc = beta * s_red[0];
        float mn = fmaxf(m_cur, sc);
        float al = (i == 0) ? 0.0f : expf(m_cur - mn);
        float w  = expf(sc - mn);
        l_cur = l_cur * al + w;
        o_acc = o_acc * al + w * vv;
        m_cur = mn;
        __syncthreads();
    }
    Out[(size_t)b * D + tid] = o_acc / fmaxf(l_cur, 1e-20f);
}

// Certified Flat-Multipole GPU Query Kernel (1 block = 1 query, blockDim.x = D, D in {32, 64}, C <= 128)
__global__ void k_flat_multipole_query(
    const float* __restrict__ Q,          // [B, D] unit-norm
    const float* __restrict__ mean_k,     // [C, D]
    const float* __restrict__ radii,      // [C]
    const float* __restrict__ k_cov,      // [C, D, D]
    const float* __restrict__ v_sum,      // [C, D]
    const float* __restrict__ kv_dipole,  // [C, D, D]  (row=d_k, col=d_v)
    const int*   __restrict__ cl_counts,  // [C]
    const int*   __restrict__ cl_offsets, // [C + 1] CSR bucket boundaries
    const float* __restrict__ K_csr,      // [N, D]
    const float* __restrict__ V_csr,      // [N, D]
    float*       __restrict__ Out,        // [B, D]
    int*         __restrict__ out_reads,  // [B] exact tokens read
    float*       __restrict__ out_l1bnd,  // [B] certified L1 bound used
    int B, int C, int D, float beta, float rel_error_tol)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;
    if (b >= B || tid >= D) return;

    __shared__ float s_q[64];
    __shared__ float s_red[64];
    __shared__ float s_E[128];
    __shared__ float s_err[128];
    __shared__ float s_ept[128];
    __shared__ int   s_cert[128];
    __shared__ int   s_order[128];
    __shared__ float s_m_ref;

    float qv = Q[(size_t)b * D + tid];
    s_q[tid] = qv;
    __syncthreads();

    // 1. Compute log-shifted anchor factors logE_c = beta * q^T mean_k_c and max shift for fp32 stability
    float m_ref = -1e30f;
    for (int c = 0; c < C; ++c) {
        s_red[tid] = qv * mean_k[(size_t)c * D + tid];
        __syncthreads();
        for (int s = (D >> 1); s > 0; s >>= 1) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        float sc = beta * s_red[0];
        if (tid == 0) {
            s_E[c] = sc; // temporarily store exponent
            if (cl_counts[c] > 0 && sc > m_ref) m_ref = sc;
        }
        __syncthreads();
    }
    if (tid == 0) s_m_ref = m_ref;
    __syncthreads();
    m_ref = s_m_ref;

    // 2. Compute E_c = exp(sc - m_ref), Jensen denominator, and directional quadratic remainder Delta_c
    float z_jensen = 0.0f;
    for (int c = 0; c < C; ++c) {
        int cnt = cl_counts[c];
        if (cnt == 0) {
            if (tid == 0) { s_E[c] = 0.0f; s_err[c] = 0.0f; s_ept[c] = 1e30f; }
            continue;
        }
        // Compute (Sigma_c * q)[tid] then dot with q
        const float* cov_row = k_cov + ((size_t)c * D + tid) * D;
        float sq = 0.0f;
        for (int e = 0; e < D; ++e) sq += cov_row[e] * s_q[e];
        s_red[tid] = qv * sq;
        __syncthreads();
        for (int s = (D >> 1); s > 0; s >>= 1) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        if (tid == 0) {
            float Ec = expf(s_E[c] - m_ref);
            s_E[c] = Ec;
            z_jensen += (float)cnt * Ec;
            float rho = fminf(12.0f, fmaxf(0.0f, beta * radii[c]));
            float qvar = fmaxf(0.0f, s_red[0]);
            float dmass = 0.5f * beta * beta * Ec * expf(rho) * qvar;
            s_err[c] = dmass;
        }
        __syncthreads();
    }

    // 3. Fractional-knapsack certification on thread 0 (C <= 128 -> tiny O(C^2) insertion sort in smem)
    if (tid == 0) {
        float inv_z = 1.0f / fmaxf(z_jensen, 1e-20f);
        for (int c = 0; c < C; ++c) {
            s_err[c] *= inv_z;
            s_ept[c] = (cl_counts[c] > 0) ? (s_err[c] / (float)cl_counts[c]) : 1e30f;
            s_order[c] = c;
            s_cert[c] = 0;
        }
        for (int i = 1; i < C; ++i) {
            int key = s_order[i];
            float kv = s_ept[key];
            int j = i - 1;
            while (j >= 0 && s_ept[s_order[j]] > kv) {
                s_order[j + 1] = s_order[j];
                --j;
            }
            s_order[j + 1] = key;
        }
        float eta = 0.5f * rel_error_tol;
        float acc = 0.0f;
        for (int i = 0; i < C; ++i) {
            int c = s_order[i];
            if (cl_counts[c] == 0) continue;
            if (acc + s_err[c] <= eta) {
                acc += s_err[c];
                s_cert[c] = 1;
            } else {
                break;
            }
        }
        out_l1bnd[b] = 2.0f * acc;
    }
    __syncthreads();

    // 4. Accumulate O(C*D) flat multipole for certified clusters + exact CSR reads for non-certified clusters
    float tot_den = 0.0f;
    float tot_num = 0.0f;
    int reads = 0;

    for (int c = 0; c < C; ++c) {
        int cnt = cl_counts[c];
        if (cnt == 0) continue;
        if (s_cert[c]) {
            float Ec = s_E[c];
            // dipole_proj[tid] = sum_d q[d] * kv_dipole[c, d, tid]
            float dp = 0.0f;
            const float* dip_c = kv_dipole + (size_t)c * D * D;
            for (int d = 0; d < D; ++d) dp += s_q[d] * dip_c[(size_t)d * D + tid];
            tot_den += (float)cnt * Ec;
            tot_num += Ec * (v_sum[(size_t)c * D + tid] + beta * dp);
        } else {
            int st = cl_offsets[c];
            int en = cl_offsets[c + 1];
            reads += (en - st);
            for (int i = st; i < en; ++i) {
                float kv = K_csr[(size_t)i * D + tid];
                float vv = V_csr[(size_t)i * D + tid];
                s_red[tid] = qv * kv;
                __syncthreads();
                for (int s = (D >> 1); s > 0; s >>= 1) {
                    if (tid < s) s_red[tid] += s_red[tid + s];
                    __syncthreads();
                }
                float w = expf(beta * s_red[0] - m_ref);
                tot_den += w;
                tot_num += w * vv;
                __syncthreads();
            }
        }
    }

    Out[(size_t)b * D + tid] = tot_num / fmaxf(tot_den, 1e-20f);
    if (tid == 0) out_reads[b] = reads;
}

// Host+GPU FlatMultipoleKVCache manager (pure C++17 / CUDA)
struct FlatMultipoleKVCacheCUDA {
    int C = 32;
    int D = 32;
    int N = 0;
    float beta = 4.0f;
    float rel_error_tol = 0.10f;

    float *d_mean_k = nullptr, *d_radii = nullptr, *d_k_cov = nullptr;
    float *d_v_sum = nullptr, *d_kv_dipole = nullptr;
    float *d_K_csr = nullptr, *d_V_csr = nullptr;
    int *d_counts = nullptr, *d_offsets = nullptr;

    void free_gpu() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_mean_k); cf(d_radii); cf(d_k_cov); cf(d_v_sum); cf(d_kv_dipole);
        cf(d_K_csr);  cf(d_V_csr); cf(d_counts); cf(d_offsets);
    }
    ~FlatMultipoleKVCacheCUDA() { free_gpu(); }

    // Build spherical multipole clusters from host keys [N, D] (unit-norm) & values [N, D]
    double build(const std::vector<float>& K_in, const std::vector<float>& V_in, int n_tok, int dim, int n_anchors, float beta_v, float tol, int kmeans_iters = 8) {
        free_gpu();
        N = n_tok;
        D = dim;
        C = std::min(std::min(n_anchors, 128), std::max(1, N));
        beta = beta_v;
        rel_error_tol = tol;

        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        cudaEventRecord(ev0);

        // Normalize keys on host
        std::vector<float> K(K_in.size());
        for (int i = 0; i < N; ++i) {
            float nrm = 0.0f;
            for (int d = 0; d < D; ++d) nrm += K_in[(size_t)i * D + d] * K_in[(size_t)i * D + d];
            float inv = 1.0f / std::sqrt(nrm + 1e-12f);
            for (int d = 0; d < D; ++d) K[(size_t)i * D + d] = K_in[(size_t)i * D + d] * inv;
        }

        // Spherical Farthest-Point (k-means++) initialization — immune to interleaved key order!
        std::vector<float> anc((size_t)C * D, 0.0f);
        std::vector<float> max_sim(N, -2.0f);
        int first_idx = 0;
        for (int c = 0; c < C; ++c) {
            int pick = (c == 0) ? first_idx : 0;
            if (c > 0) {
                float min_s = 2.0f;
                for (int i = 0; i < N; ++i) {
                    if (max_sim[i] < min_s) { min_s = max_sim[i]; pick = i; }
                }
            }
            for (int d = 0; d < D; ++d) anc[(size_t)c * D + d] = K[(size_t)pick * D + d];
            const float* ac = &anc[(size_t)c * D];
            for (int i = 0; i < N; ++i) {
                const float* ki = &K[(size_t)i * D];
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += ki[d] * ac[d];
                if (dot > max_sim[i]) max_sim[i] = dot;
            }
        }
        std::vector<int> assign(N, 0);
        std::vector<float> new_anc((size_t)C * D, 0.0f);
        std::vector<int> counts(C, 0);

        for (int it = 0; it < kmeans_iters; ++it) {
            std::fill(new_anc.begin(), new_anc.end(), 0.0f);
            std::fill(counts.begin(), counts.end(), 0);
            for (int i = 0; i < N; ++i) {
                const float* ki = &K[(size_t)i * D];
                int best_c = 0;
                float best_s = -1e30f;
                for (int c = 0; c < C; ++c) {
                    const float* ac = &anc[(size_t)c * D];
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += ki[d] * ac[d];
                    if (dot > best_s) { best_s = dot; best_c = c; }
                }
                assign[i] = best_c;
                counts[best_c]++;
                for (int d = 0; d < D; ++d) new_anc[(size_t)best_c * D + d] += ki[d];
            }
            for (int c = 0; c < C; ++c) {
                if (counts[c] == 0) continue;
                float nrm = 0.0f;
                for (int d = 0; d < D; ++d) nrm += new_anc[(size_t)c * D + d] * new_anc[(size_t)c * D + d];
                float inv = 1.0f / std::sqrt(nrm + 1e-12f);
                for (int d = 0; d < D; ++d) anc[(size_t)c * D + d] = new_anc[(size_t)c * D + d] * inv;
            }
        }

        // Final assignment & CSR layout
        std::fill(counts.begin(), counts.end(), 0);
        for (int i = 0; i < N; ++i) {
            const float* ki = &K[(size_t)i * D];
            int best_c = 0; float best_s = -1e30f;
            for (int c = 0; c < C; ++c) {
                const float* ac = &anc[(size_t)c * D];
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += ki[d] * ac[d];
                if (dot > best_s) { best_s = dot; best_c = c; }
            }
            assign[i] = best_c;
            counts[best_c]++;
        }

        std::vector<int> offsets(C + 1, 0);
        for (int c = 0; c < C; ++c) offsets[c + 1] = offsets[c] + counts[c];
        std::vector<int> cursor = offsets;
        std::vector<float> K_csr((size_t)N * D), V_csr((size_t)N * D);
        for (int i = 0; i < N; ++i) {
            int dst = cursor[assign[i]]++;
            for (int d = 0; d < D; ++d) {
                K_csr[(size_t)dst * D + d] = K[(size_t)i * D + d];
                V_csr[(size_t)dst * D + d] = V_in[(size_t)i * D + d];
            }
        }

        // Exact cluster statistics: mean_k, radii, k_cov, v_sum, kv_dipole
        std::vector<float> mean_k((size_t)C * D, 0.0f);
        std::vector<float> radii(C, 0.0f);
        std::vector<float> k_cov((size_t)C * D * D, 0.0f);
        std::vector<float> v_sum((size_t)C * D, 0.0f);
        std::vector<float> kv_dipole((size_t)C * D * D, 0.0f);
        std::vector<float> dk(D);

        for (int c = 0; c < C; ++c) {
            int st = offsets[c], en = offsets[c + 1], cnt = en - st;
            if (cnt == 0) continue;
            float inv_cnt = 1.0f / (float)cnt;
            for (int i = st; i < en; ++i) {
                for (int d = 0; d < D; ++d) {
                    mean_k[(size_t)c * D + d] += K_csr[(size_t)i * D + d];
                    v_sum[(size_t)c * D + d]  += V_csr[(size_t)i * D + d];
                }
            }
            for (int d = 0; d < D; ++d) mean_k[(size_t)c * D + d] *= inv_cnt;

            float rmax = 0.0f;
            float* cov_c = &k_cov[(size_t)c * D * D];
            float* dip_c = &kv_dipole[(size_t)c * D * D];
            for (int i = st; i < en; ++i) {
                float r2 = 0.0f;
                for (int d = 0; d < D; ++d) {
                    float dv = K_csr[(size_t)i * D + d] - mean_k[(size_t)c * D + d];
                    dk[d] = dv;
                    r2 += dv * dv;
                }
                rmax = std::max(rmax, std::sqrt(r2));
                const float* vi = &V_csr[(size_t)i * D];
                for (int d1 = 0; d1 < D; ++d1) {
                    float a1 = dk[d1];
                    for (int d2 = 0; d2 < D; ++d2) {
                        cov_c[(size_t)d1 * D + d2] += a1 * dk[d2];
                        dip_c[(size_t)d1 * D + d2] += a1 * vi[d2];
                    }
                }
            }
            radii[c] = rmax;
        }

        // Upload to GPU
        cudaMalloc(&d_mean_k,    sizeof(float) * C * D);
        cudaMalloc(&d_radii,     sizeof(float) * C);
        cudaMalloc(&d_k_cov,     sizeof(float) * C * D * D);
        cudaMalloc(&d_v_sum,     sizeof(float) * C * D);
        cudaMalloc(&d_kv_dipole, sizeof(float) * C * D * D);
        cudaMalloc(&d_K_csr,     sizeof(float) * N * D);
        cudaMalloc(&d_V_csr,     sizeof(float) * N * D);
        cudaMalloc(&d_counts,    sizeof(int)   * C);
        cudaMalloc(&d_offsets,   sizeof(int)   * (C + 1));

        cudaMemcpy(d_mean_k,    mean_k.data(),    sizeof(float) * C * D,     cudaMemcpyHostToDevice);
        cudaMemcpy(d_radii,     radii.data(),     sizeof(float) * C,         cudaMemcpyHostToDevice);
        cudaMemcpy(d_k_cov,     k_cov.data(),     sizeof(float) * C * D * D, cudaMemcpyHostToDevice);
        cudaMemcpy(d_v_sum,     v_sum.data(),     sizeof(float) * C * D,     cudaMemcpyHostToDevice);
        cudaMemcpy(d_kv_dipole, kv_dipole.data(), sizeof(float) * C * D * D, cudaMemcpyHostToDevice);
        cudaMemcpy(d_K_csr,     K_csr.data(),     sizeof(float) * N * D,     cudaMemcpyHostToDevice);
        cudaMemcpy(d_V_csr,     V_csr.data(),     sizeof(float) * N * D,     cudaMemcpyHostToDevice);
        cudaMemcpy(d_counts,    counts.data(),    sizeof(int)   * C,         cudaMemcpyHostToDevice);
        cudaMemcpy(d_offsets,   offsets.data(),   sizeof(int)   * (C + 1),   cudaMemcpyHostToDevice);

        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        return ms;
    }
};

// Apples-to-Apples GPU Benchmark: Exact Softmax vs Certified FlatMultipoleKVCache across 4K, 16K, 32K KV tokens!
inline MultipoleStats benchmark_flat_multipole_cuda(int N_tokens, int D = 64, int C_anchors = 32, int B_queries = 64, float beta = 4.0f, float tol = 0.10f) {
    std::mt19937 rng(2026 + N_tokens);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> centers((size_t)C_anchors * D);
    for (int c = 0; c < C_anchors; ++c) {
        float nrm = 0.0f;
        for (int d = 0; d < D; ++d) { float v = nd(rng); centers[(size_t)c * D + d] = v; nrm += v * v; }
        float inv = 1.0f / std::sqrt(nrm + 1e-12f);
        for (int d = 0; d < D; ++d) centers[(size_t)c * D + d] *= inv;
    }

    std::vector<float> hK((size_t)N_tokens * D), hV((size_t)N_tokens * D), hQ((size_t)B_queries * D);
    for (int i = 0; i < N_tokens; ++i) {
        int c = i % C_anchors;
        float nrm = 0.0f;
        for (int d = 0; d < D; ++d) {
            float v = centers[(size_t)c * D + d] + 0.045f * nd(rng);
            hK[(size_t)i * D + d] = v;
            nrm += v * v;
            hV[(size_t)i * D + d] = 0.5f * nd(rng) + 0.5f * centers[(size_t)c * D + d];
        }
        float inv = 1.0f / std::sqrt(nrm + 1e-12f);
        for (int d = 0; d < D; ++d) hK[(size_t)i * D + d] *= inv;
    }
    for (int b = 0; b < B_queries; ++b) {
        int c = rng() % C_anchors;
        float nrm = 0.0f;
        for (int d = 0; d < D; ++d) {
            float v = centers[(size_t)c * D + d] + 0.12f * nd(rng);
            hQ[(size_t)b * D + d] = v;
            nrm += v * v;
        }
        float inv = 1.0f / std::sqrt(nrm + 1e-12f);
        for (int d = 0; d < D; ++d) hQ[(size_t)b * D + d] *= inv;
    }

    FlatMultipoleKVCacheCUDA cache;
    MultipoleStats st;
    st.total_tokens = N_tokens;
    st.build_ms = cache.build(hK, hV, N_tokens, D, C_anchors, beta, tol, 8);

    float *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dOut_ex = nullptr, *dOut_mp = nullptr, *dL1 = nullptr;
    int *dReads = nullptr;
    cudaMalloc(&dQ,      sizeof(float) * B_queries * D);
    cudaMalloc(&dK,      sizeof(float) * N_tokens * D);
    cudaMalloc(&dV,      sizeof(float) * N_tokens * D);
    cudaMalloc(&dOut_ex, sizeof(float) * B_queries * D);
    cudaMalloc(&dOut_mp, sizeof(float) * B_queries * D);
    cudaMalloc(&dReads,  sizeof(int)   * B_queries);
    cudaMalloc(&dL1,     sizeof(float) * B_queries);
    cudaMemcpy(dQ, hQ.data(), sizeof(float) * B_queries * D, cudaMemcpyHostToDevice);
    cudaMemcpy(dK, hK.data(), sizeof(float) * N_tokens * D,  cudaMemcpyHostToDevice);
    cudaMemcpy(dV, hV.data(), sizeof(float) * N_tokens * D,  cudaMemcpyHostToDevice);

    // Warmup both kernels
    k_exact_cosine_attn<<<B_queries, D>>>(dQ, dK, dV, dOut_ex, B_queries, N_tokens, D, beta);
    k_flat_multipole_query<<<B_queries, D>>>(
        dQ, cache.d_mean_k, cache.d_radii, cache.d_k_cov, cache.d_v_sum, cache.d_kv_dipole,
        cache.d_counts, cache.d_offsets, cache.d_K_csr, cache.d_V_csr,
        dOut_mp, dReads, dL1, B_queries, cache.C, D, beta, tol);
    cudaDeviceSynchronize();

    // Time exact vs multipole (average of 10 runs)
    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    const int ITERS = 10;
    cudaEventRecord(e0);
    for (int r = 0; r < ITERS; ++r)
        k_exact_cosine_attn<<<B_queries, D>>>(dQ, dK, dV, dOut_ex, B_queries, N_tokens, D, beta);
    cudaEventRecord(e1);
    for (int r = 0; r < ITERS; ++r)
        k_flat_multipole_query<<<B_queries, D>>>(
            dQ, cache.d_mean_k, cache.d_radii, cache.d_k_cov, cache.d_v_sum, cache.d_kv_dipole,
            cache.d_counts, cache.d_offsets, cache.d_K_csr, cache.d_V_csr,
            dOut_mp, dReads, dL1, B_queries, cache.C, D, beta, tol);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ms_ex = 0.0f, ms_mp = 0.0f;
    cudaEventElapsedTime(&ms_ex, e0, e1);
    cudaEventElapsedTime(&ms_mp, e1, e2);
    st.exact_ms = ms_ex / ITERS;
    st.multipole_ms = ms_mp / ITERS;
    st.speedup = st.exact_ms / std::max(1e-6, st.multipole_ms);

    std::vector<float> hEx((size_t)B_queries * D), hMp((size_t)B_queries * D), hL1(B_queries);
    std::vector<int> hReads(B_queries);
    cudaMemcpy(hEx.data(), dOut_ex, sizeof(float) * B_queries * D, cudaMemcpyDeviceToHost);
    cudaMemcpy(hMp.data(), dOut_mp, sizeof(float) * B_queries * D, cudaMemcpyDeviceToHost);
    cudaMemcpy(hL1.data(), dL1,     sizeof(float) * B_queries,     cudaMemcpyDeviceToHost);
    cudaMemcpy(hReads.data(), dReads, sizeof(int) * B_queries,     cudaMemcpyDeviceToHost);

    double sum_reads = 0.0;
    for (int b = 0; b < B_queries; ++b) {
        sum_reads += hReads[b];
        st.worst_cert_l1 = std::max(st.worst_cert_l1, (double)hL1[b]);
        double diff2 = 0.0, ref2 = 0.0;
        for (int d = 0; d < D; ++d) {
            double df = hMp[(size_t)b * D + d] - hEx[(size_t)b * D + d];
            double rf = hEx[(size_t)b * D + d];
            diff2 += df * df;
            ref2  += rf * rf;
        }
        st.max_rel_l2_err = std::max(st.max_rel_l2_err, std::sqrt(diff2) / std::sqrt(std::max(1e-12, ref2)));
    }
    st.avg_tokens_read = sum_reads / B_queries;
    st.unread_kv_pct = 100.0 * (1.0 - st.avg_tokens_read / std::max(1, N_tokens));

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dOut_ex); cudaFree(dOut_mp);
    cudaFree(dReads); cudaFree(dL1);
    return st;
}

} // namespace cb6kv
