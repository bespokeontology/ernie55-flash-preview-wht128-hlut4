// SPDX-License-Identifier: Apache-2.0
// kolmogorov_dumitrescu_unified_pipeline.cpp
// Unified zero-allocation C++17 three-stage acceleration reference for
// large-file context ingestion, prefix-invariant fast INT8/E8M0 prefill GEMM,
// and 4-band rotary Kolmogorov delta-ball KV-page decode pruning:
//
//   Stage 1 (Pre-Prefill Large-File Ingestion):
//     Fast WHT128 orthogonal block sketch + Kolmogorov delta-entropy greedy
//     covering/packing bracket (Kolmogorov & Tikhomirov 1959; Sun et al.,
//     arXiv:2609.32256v1) composed with Bogdan Dumitrescu rank-4 Orthogonal
//     Matching Pursuit (OMP) dictionary span check (||e - D_R alpha||_2 <= delta)
//     prior to L0 64-bit FNV-1a exact line deduplication. Runs before prefill
//     so retained KV prefixes stay 100% intact (0 suffix re-prefills).
//
//   Stage 2 (Certified Prefix-Invariant Fast Chunk-Prefill GEMM):
//     Dumitrescu outside power-of-two (E8M0) row/column scaling (Dumitrescu 1998)
//     combined with Xie et al. (arXiv:2609.39816v1, Proposition 1 & Eq. 2)
//     two-level Strassen (49 block products vs. 64 classical = 0.7656x) over
//     bounded INT8 codes with modular [-128, 127] overflow decomposition
//     (A_hat = A_0 + 256 * R_A) inside g = 128 (4 x 32) groups. Guarantees
//     bit-for-bit equality to row-local classical INT8 GEMM and zero causal
//     prefix-invariance leakage across token rows.
//
//   Stage 3 (Long-Context Decode HBM2 KV-Page Pruner):
//     4-band rotary-frequency Cauchy-Schwarz upper bound over 64-token post-RoPE
//     KV pages using each page's centroid c_B and 4 band radii delta_{B,b}:
//       s_p <= (q . c_B + sum_{b=0..3} ||q_b||_2 * delta_{B,b}) / sqrt(d_h)
//     Provably skips HBM2 KV page reads falling below running_max - tau_margin
//     with zero missed attention needles.
//
// Build and run deterministic self-test:
//   g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic -DKD_PIPELINE_SELFTEST kolmogorov_dumitrescu_unified_pipeline.cpp -o kd_pipeline_test

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace kd_pipeline {

inline constexpr float kEps = 1.0e-12f;
inline constexpr float kInv127 = 1.0f / 127.0f;

// Shared E8M0 power-of-two helpers (Dumitrescu outside 2^k scaling).
[[nodiscard]] inline float e8m0_to_scale(std::uint8_t e8m0) noexcept {
    if (e8m0 == 0U) {
        return 0.0f;
    }
    const std::uint8_t clamped = (e8m0 < 254U) ? e8m0 : static_cast<std::uint8_t>(254U);
    const std::uint32_t bits = static_cast<std::uint32_t>(clamped) << 23U;
    float s = 0.0f;
    std::memcpy(&s, &bits, sizeof(s));
    return s;
}

[[nodiscard]] inline float e8m0_to_inv_scale(std::uint8_t e8m0) noexcept {
    if (e8m0 == 0U) {
        return 0.0f;
    }
    if (e8m0 >= 254U) {
        return 1.0f / e8m0_to_scale(254U);
    }
    const std::uint32_t bits = (254U - static_cast<std::uint32_t>(e8m0)) << 23U;
    float inv_s = 0.0f;
    std::memcpy(&inv_s, &bits, sizeof(inv_s));
    return inv_s;
}

[[nodiscard]] inline std::uint8_t amax_to_e8m0_b127(float amax) noexcept {
    if ((amax > 0.0f) == false) {
        return 0U;
    }
    const float step = amax * kInv127;
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &step, sizeof(bits));
    const std::uint32_t exp_bits = (bits >> 23U) & 0xFFU;
    const std::uint32_t mant_bits = bits & 0x7FFFFFU;
    if (exp_bits == 0U) {
        return 1U;
    }
    if (exp_bits >= 254U) {
        return 254U;
    }
    const std::uint32_t e = exp_bits + ((mant_bits > 0U) ? 1U : 0U);
    return static_cast<std::uint8_t>((e < 254U) ? e : 254U);
}

[[nodiscard]] inline std::int8_t round_i8_rne_b127(float x) noexcept {
    constexpr float kMagic = 12582912.0f;
    float r = (x + kMagic) - kMagic;
    if (r > 127.0f) {
        r = 127.0f;
    } else if (r < -127.0f) {
        r = -127.0f;
    }
    return static_cast<std::int8_t>(static_cast<int>(r));
}

// ============================================================================
// STAGE 1: Pre-Prefill Kolmogorov delta-Entropy + Dumitrescu OMP File Ingestor
// ============================================================================

inline constexpr std::size_t kSketchDim = 128U;
inline constexpr std::size_t kMaxAtoms = 256U;
inline constexpr std::size_t kOmpMaxK = 4U;
inline constexpr std::size_t kMaxLineHashes = 2048U;

// In-place normalized 128-point Walsh-Hadamard Transform (O(D log D), zero heap).
inline void fwht128_unit_normalize(float* __restrict__ v) noexcept {
    for (std::size_t len = 1U; len < kSketchDim; len <<= 1U) {
        const std::size_t step = len << 1U;
        for (std::size_t i = 0U; i < kSketchDim; i += step) {
            for (std::size_t j = 0U; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    double sq = 0.0;
    for (std::size_t i = 0U; i < kSketchDim; ++i) {
        sq += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    }
    const float inv_norm = 1.0f / std::sqrt(static_cast<float>(sq) + kEps);
    for (std::size_t i = 0U; i < kSketchDim; ++i) {
        v[i] *= inv_norm;
    }
}

[[nodiscard]] inline std::uint64_t fnv1a_64(const char* data, std::size_t len) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0U; i < len; ++i) {
        h ^= static_cast<std::uint8_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

enum class IngestDecision : std::uint8_t {
    kRetainNewAtom = 0,     // Appended to dictionary R and forwarded to prefill
    kDropBallCover = 1,     // Covered by 1 retained atom within delta (Theorem 1)
    kDropDumitrescuOmp = 2  // Covered by k<=4 dictionary span within delta (OMP)
};

struct IngestResult {
    IngestDecision decision = IngestDecision::kRetainNewAtom;
    std::size_t primary_witness = 0U;
    std::size_t omp_support_count = 0U;
    std::size_t omp_indices[kOmpMaxK] = {0U, 0U, 0U, 0U};
    float omp_weights[kOmpMaxK] = {0.0f, 0.0f, 0.0f, 0.0f};
    float residual_l2 = 0.0f;
};

struct KolmogorovOmpDictionary {
    alignas(64) float atoms[kMaxAtoms][kSketchDim];
    std::uint64_t line_table[kMaxLineHashes];
    std::size_t num_atoms = 0U;
    std::size_t num_lines = 0U;
    float max_observed_delta = 0.0f;

    inline void reset() noexcept {
        num_atoms = 0U;
        num_lines = 0U;
        max_observed_delta = 0.0f;
    }

    // L1 Admit Test (run BEFORE L0 line deduplication per arXiv:2609.32256 Table 12):
    // Step A: Exact 1-atom Kolmogorov delta-ball check ||e - a_m||_2 <= delta.
    // Step B: Bogdan Dumitrescu Orthogonal Matching Pursuit (k <= 4 orthonormalized
    //         Modified Gram-Schmidt subspace projection) ||e - sum_s c_s q_s||_2 <= delta.
    [[nodiscard]] IngestResult admit_chunk_sketch(
        const float* __restrict__ unit_sketch,
        float delta_bound,
        bool enable_omp_span = true) noexcept {
        IngestResult res{};

        // Step A: Lowest-index retained representative within l2 radius delta_bound.
        for (std::size_t m = 0U; m < num_atoms; ++m) {
            float diff_sq = 0.0f;
            for (std::size_t d = 0U; d < kSketchDim; ++d) {
                const float df = unit_sketch[d] - atoms[m][d];
                diff_sq += df * df;
            }
            const float dist = std::sqrt(diff_sq);
            if (dist <= delta_bound) {
                res.decision = IngestDecision::kDropBallCover;
                res.primary_witness = m;
                res.omp_support_count = 1U;
                res.omp_indices[0] = m;
                res.omp_weights[0] = 1.0f;
                res.residual_l2 = dist;
                if (dist > max_observed_delta) {
                    max_observed_delta = dist;
                }
                return res;
            }
        }

        // Step B: Dumitrescu greedy OMP over retained incoherent dictionary atoms.
        if (enable_omp_span && num_atoms >= 2U) {
            alignas(64) float r_vec[kSketchDim];
            alignas(64) float q_basis[kOmpMaxK][kSketchDim];
            std::memcpy(r_vec, unit_sketch, kSketchDim * sizeof(float));

            std::size_t chosen[kOmpMaxK] = {0U, 0U, 0U, 0U};
            float q_coeff[kOmpMaxK] = {0.0f, 0.0f, 0.0f, 0.0f};
            const std::size_t max_steps = (num_atoms < kOmpMaxK) ? num_atoms : kOmpMaxK;

            for (std::size_t step = 0U; step < max_steps; ++step) {
                std::size_t best_m = 0U;
                float best_abs_corr = -1.0f;
                for (std::size_t m = 0U; m < num_atoms; ++m) {
                    bool already_picked = false;
                    for (std::size_t prev = 0U; prev < step; ++prev) {
                        if (chosen[prev] == m) {
                            already_picked = true;
                        }
                    }
                    if (already_picked) {
                        continue;
                    }
                    float dot = 0.0f;
                    for (std::size_t d = 0U; d < kSketchDim; ++d) {
                        dot += r_vec[d] * atoms[m][d];
                    }
                    const float ac = std::fabs(dot);
                    if (ac > best_abs_corr) {
                        best_abs_corr = ac;
                        best_m = m;
                    }
                }

                chosen[step] = best_m;
                // Orthonormalize new atom against prior q_basis vectors (MGS).
                alignas(64) float q_new[kSketchDim];
                std::memcpy(q_new, atoms[best_m], kSketchDim * sizeof(float));
                for (std::size_t prev = 0U; prev < step; ++prev) {
                    float proj = 0.0f;
                    for (std::size_t d = 0U; d < kSketchDim; ++d) {
                        proj += q_new[d] * q_basis[prev][d];
                    }
                    for (std::size_t d = 0U; d < kSketchDim; ++d) {
                        q_new[d] -= proj * q_basis[prev][d];
                    }
                }

                float q_norm_sq = 0.0f;
                for (std::size_t d = 0U; d < kSketchDim; ++d) {
                    q_norm_sq += q_new[d] * q_new[d];
                }
                if (q_norm_sq <= 1.0e-8f) {
                    break;
                }
                const float inv_qn = 1.0f / std::sqrt(q_norm_sq);
                float alpha = 0.0f;
                for (std::size_t d = 0U; d < kSketchDim; ++d) {
                    q_basis[step][d] = q_new[d] * inv_qn;
                    alpha += r_vec[d] * q_basis[step][d];
                }
                q_coeff[step] = alpha;

                float res_sq = 0.0f;
                for (std::size_t d = 0U; d < kSketchDim; ++d) {
                    r_vec[d] -= alpha * q_basis[step][d];
                    res_sq += r_vec[d] * r_vec[d];
                }
                const float res_norm = std::sqrt(res_sq);
                if (res_norm <= delta_bound) {
                    res.decision = IngestDecision::kDropDumitrescuOmp;
                    res.primary_witness = chosen[0];
                    res.omp_support_count = step + 1U;
                    for (std::size_t s = 0U; s <= step; ++s) {
                        res.omp_indices[s] = chosen[s];
                        res.omp_weights[s] = q_coeff[s];
                    }
                    res.residual_l2 = res_norm;
                    if (res_norm > max_observed_delta) {
                        max_observed_delta = res_norm;
                    }
                    return res;
                }
            }
        }

        // Retain as new dictionary atom (simultaneous cover + packing per Prop. 2).
        if (num_atoms < kMaxAtoms) {
            std::memcpy(atoms[num_atoms], unit_sketch, kSketchDim * sizeof(float));
            res.primary_witness = num_atoms;
            ++num_atoms;
        }
        res.decision = IngestDecision::kRetainNewAtom;
        res.residual_l2 = 0.0f;
        return res;
    }

    // L0 Exact Line Filter (runs on surviving retained chunks only): returns true if novel line.
    [[nodiscard]] bool admit_line_fnv1a(const char* line, std::size_t len) noexcept {
        const std::uint64_t digest = fnv1a_64(line, len);
        for (std::size_t i = 0U; i < num_lines; ++i) {
            if (line_table[i] == digest) {
                return false;
            }
        }
        if (num_lines < kMaxLineHashes) {
            line_table[num_lines] = digest;
            ++num_lines;
        }
        return true;
    }
};

// Kolmogorov delta-entropy greedy packing cardinality |R_greedy(radius)| on a batch of sketches
// (Corollary 3 bracket: log2 |R_greedy(2*delta)| <= H_delta(S) <= log2 |R_greedy(delta)|).
[[nodiscard]] inline std::size_t greedy_packing_cardinality(
    const float (*sketches)[kSketchDim],
    std::size_t count,
    float radius) noexcept {
    std::size_t kept_idx[kMaxAtoms];
    std::size_t kept = 0U;
    const std::size_t cap = (count < kMaxAtoms) ? count : kMaxAtoms;
    for (std::size_t i = 0U; i < cap; ++i) {
        bool covered = false;
        for (std::size_t m = 0U; m < kept; ++m) {
            float dsq = 0.0f;
            for (std::size_t d = 0U; d < kSketchDim; ++d) {
                const float df = sketches[i][d] - sketches[kept_idx[m]][d];
                dsq += df * df;
            }
            if (std::sqrt(dsq) <= radius) {
                covered = true;
                break;
            }
        }
        if (covered == false) {
            kept_idx[kept] = i;
            ++kept;
        }
    }
    return kept;
}

// ============================================================================
// STAGE 2: Dumitrescu Outside-E8M0 + Certified 49-Product Strassen Prefill GEMM
//          (Xie et al., arXiv:2609.39816v1, Proposition 1 & Eq. 2 Split)
// ============================================================================

inline constexpr std::size_t kGroupG = 128U;   // Matches WHT128 group width
inline constexpr std::size_t kSubK = 32U;      // 4 block columns x 32 = 128
inline constexpr std::size_t kTileRows = 32U;  // 4 block rows x 8 tokens
inline constexpr std::size_t kSubM = 8U;
inline constexpr std::size_t kTileCols = 32U;  // 4 block cols x 8 outputs
inline constexpr std::size_t kSubN = 8U;

// Exact leaf product on 8x32 by 32x8 integer blocks using Eq. (2) modular int8 split:
//   A_hat = A_0 + 256 * R_A,  B_hat = B_0 + 256 * R_B
//   with A_0, B_0 in [-128, 127] and R_A, R_B in [-2, 2], so every scalar multiply
//   executes strictly on signed 8-bit operands accumulated into int32_t (< 2^31).
inline void leaf_matmul_mod256_i8(
    const std::int32_t* __restrict__ a_hat,  // [kSubM, kSubK]
    const std::int32_t* __restrict__ b_hat,  // [kSubK, kSubN]
    std::int32_t* __restrict__ c_out,        // [kSubM, kSubN]
    std::size_t& leaf_calls_counter) noexcept {
    ++leaf_calls_counter;

    alignas(64) std::int8_t a0[kSubM * kSubK];
    alignas(64) std::int8_t ra[kSubM * kSubK];
    alignas(64) std::int8_t b0[kSubK * kSubN];
    alignas(64) std::int8_t rb[kSubK * kSubN];

    bool any_ra = false;
    bool any_rb = false;

    for (std::size_t idx = 0U; idx < kSubM * kSubK; ++idx) {
        const std::int32_t v = a_hat[idx];
        const std::int32_t q = (v + 128 >= 0) ? ((v + 128) / 256) : -((-(v + 128) + 255) / 256);
        const std::int32_t r = v - 256 * q;
        a0[idx] = static_cast<std::int8_t>(r);
        ra[idx] = static_cast<std::int8_t>(q);
        if (q > 0 || q < 0) {
            any_ra = true;
        }
    }

    for (std::size_t idx = 0U; idx < kSubK * kSubN; ++idx) {
        const std::int32_t v = b_hat[idx];
        const std::int32_t q = (v + 128 >= 0) ? ((v + 128) / 256) : -((-(v + 128) + 255) / 256);
        const std::int32_t r = v - 256 * q;
        b0[idx] = static_cast<std::int8_t>(r);
        rb[idx] = static_cast<std::int8_t>(q);
        if (q > 0 || q < 0) {
            any_rb = true;
        }
    }

    for (std::size_t i = 0U; i < kSubM; ++i) {
        for (std::size_t j = 0U; j < kSubN; ++j) {
            std::int32_t sum00 = 0;
            std::int32_t sum10 = 0;
            std::int32_t sum01 = 0;
            std::int32_t sum11 = 0;
            for (std::size_t k = 0U; k < kSubK; ++k) {
                const std::int8_t a0_ik = a0[i * kSubK + k];
                const std::int8_t b0_kj = b0[k * kSubN + j];
                sum00 += static_cast<std::int32_t>(a0_ik) * static_cast<std::int32_t>(b0_kj);
                if (any_ra) {
                    sum10 += static_cast<std::int32_t>(ra[i * kSubK + k]) * static_cast<std::int32_t>(b0_kj);
                }
                if (any_rb) {
                    sum01 += static_cast<std::int32_t>(a0_ik) * static_cast<std::int32_t>(rb[k * kSubN + j]);
                }
                if (any_ra && any_rb) {
                    sum11 += static_cast<std::int32_t>(ra[i * kSubK + k]) *
                             static_cast<std::int32_t>(rb[k * kSubN + j]);
                }
            }
            c_out[i * kSubN + j] = sum00 + 256 * (sum10 + sum01) + 65536 * sum11;
        }
    }
}

// Level-1 Strassen helper over 2x2 grid of 8x32 and 32x8 blocks (7 leaf products).
inline void strassen_level1_16x64x16(
    const std::int32_t* __restrict__ a,  // [16, 64] contiguous
    const std::int32_t* __restrict__ b,  // [64, 16] contiguous
    std::int32_t* __restrict__ c,        // [16, 16] contiguous
    std::size_t& leaf_calls_counter) noexcept {
    constexpr std::size_t kAElems = kSubM * kSubK;  // 256
    constexpr std::size_t kBElems = kSubK * kSubN;  // 256
    constexpr std::size_t kCElems = kSubM * kSubN;  // 64

    alignas(64) std::int32_t a11[kAElems], a12[kAElems], a21[kAElems], a22[kAElems];
    alignas(64) std::int32_t b11[kBElems], b12[kBElems], b21[kBElems], b22[kBElems];

    for (std::size_t i = 0U; i < kSubM; ++i) {
        for (std::size_t k = 0U; k < kSubK; ++k) {
            a11[i * kSubK + k] = a[i * 64U + k];
            a12[i * kSubK + k] = a[i * 64U + (k + kSubK)];
            a21[i * kSubK + k] = a[(i + kSubM) * 64U + k];
            a22[i * kSubK + k] = a[(i + kSubM) * 64U + (k + kSubK)];
        }
    }
    for (std::size_t k = 0U; k < kSubK; ++k) {
        for (std::size_t j = 0U; j < kSubN; ++j) {
            b11[k * kSubN + j] = b[k * 16U + j];
            b12[k * kSubN + j] = b[k * 16U + (j + kSubN)];
            b21[k * kSubN + j] = b[(k + kSubK) * 16U + j];
            b22[k * kSubN + j] = b[(k + kSubK) * 16U + (j + kSubN)];
        }
    }

    alignas(64) std::int32_t sa[kAElems];
    alignas(64) std::int32_t sb[kBElems];
    alignas(64) std::int32_t m1[kCElems], m2[kCElems], m3[kCElems], m4[kCElems];
    alignas(64) std::int32_t m5[kCElems], m6[kCElems], m7[kCElems];

    for (std::size_t idx = 0U; idx < kAElems; ++idx) { sa[idx] = a11[idx] + a22[idx]; }
    for (std::size_t idx = 0U; idx < kBElems; ++idx) { sb[idx] = b11[idx] + b22[idx]; }
    leaf_matmul_mod256_i8(sa, sb, m1, leaf_calls_counter);

    for (std::size_t idx = 0U; idx < kAElems; ++idx) { sa[idx] = a21[idx] + a22[idx]; }
    leaf_matmul_mod256_i8(sa, b11, m2, leaf_calls_counter);

    for (std::size_t idx = 0U; idx < kBElems; ++idx) { sb[idx] = b12[idx] - b22[idx]; }
    leaf_matmul_mod256_i8(a11, sb, m3, leaf_calls_counter);

    for (std::size_t idx = 0U; idx < kBElems; ++idx) { sb[idx] = b21[idx] - b11[idx]; }
    leaf_matmul_mod256_i8(a22, sb, m4, leaf_calls_counter);

    for (std::size_t idx = 0U; idx < kAElems; ++idx) { sa[idx] = a11[idx] + a12[idx]; }
    leaf_matmul_mod256_i8(sa, b22, m5, leaf_calls_counter);

    for (std::size_t idx = 0U; idx < kAElems; ++idx) { sa[idx] = a21[idx] - a11[idx]; }
    for (std::size_t idx = 0U; idx < kBElems; ++idx) { sb[idx] = b11[idx] + b12[idx]; }
    leaf_matmul_mod256_i8(sa, sb, m6, leaf_calls_counter);

    for (std::size_t idx = 0U; idx < kAElems; ++idx) { sa[idx] = a12[idx] - a22[idx]; }
    for (std::size_t idx = 0U; idx < kBElems; ++idx) { sb[idx] = b21[idx] + b22[idx]; }
    leaf_matmul_mod256_i8(sa, sb, m7, leaf_calls_counter);

    for (std::size_t i = 0U; i < kSubM; ++i) {
        for (std::size_t j = 0U; j < kSubN; ++j) {
            const std::size_t idx = i * kSubN + j;
            c[i * 16U + j]                  = m1[idx] + m4[idx] - m5[idx] + m7[idx];
            c[i * 16U + (j + kSubN)]        = m3[idx] + m5[idx];
            c[(i + kSubM) * 16U + j]        = m2[idx] + m4[idx];
            c[(i + kSubM) * 16U + j + kSubN] = m1[idx] - m2[idx] + m3[idx] + m6[idx];
        }
    }
}

// Two-level Strassen on one [32, 128] x [128, 32] group (7 x 7 = 49 leaf products vs 64 classical)
// with Dumitrescu outside E8M0 per-row and per-column power-of-two scaling.
inline void certified_strassen2_group128_f32(
    const float* __restrict__ act_f32,     // [32, 128] token rows
    const float* __restrict__ weight_f32,  // [128, 32] weight group
    float* __restrict__ out_f32,           // [32, 32] accumulated output
    std::size_t& leaf_calls_counter) noexcept {
    alignas(64) std::uint8_t row_e8m0[kTileRows];
    alignas(64) std::uint8_t col_e8m0[kTileCols];
    alignas(64) std::int32_t a_codes[kTileRows * kGroupG];
    alignas(64) std::int32_t b_codes[kGroupG * kTileCols];

    for (std::size_t t = 0U; t < kTileRows; ++t) {
        float amax = 0.0f;
        for (std::size_t k = 0U; k < kGroupG; ++k) {
            const float av = std::fabs(act_f32[t * kGroupG + k]);
            if (av > amax) { amax = av; }
        }
        const std::uint8_t e = amax_to_e8m0_b127(amax);
        row_e8m0[t] = e;
        const float inv_s = e8m0_to_inv_scale(e);
        for (std::size_t k = 0U; k < kGroupG; ++k) {
            a_codes[t * kGroupG + k] = (e == 0U)
                ? 0
                : static_cast<std::int32_t>(round_i8_rne_b127(act_f32[t * kGroupG + k] * inv_s));
        }
    }

    for (std::size_t j = 0U; j < kTileCols; ++j) {
        float amax = 0.0f;
        for (std::size_t k = 0U; k < kGroupG; ++k) {
            const float bv = std::fabs(weight_f32[k * kTileCols + j]);
            if (bv > amax) { amax = bv; }
        }
        const std::uint8_t e = amax_to_e8m0_b127(amax);
        col_e8m0[j] = e;
        const float inv_s = e8m0_to_inv_scale(e);
        for (std::size_t k = 0U; k < kGroupG; ++k) {
            b_codes[k * kTileCols + j] = (e == 0U)
                ? 0
                : static_cast<std::int32_t>(round_i8_rne_b127(weight_f32[k * kTileCols + j] * inv_s));
        }
    }

    constexpr std::size_t kQA = 16U * 64U;
    constexpr std::size_t kQB = 64U * 16U;
    constexpr std::size_t kQC = 16U * 16U;

    alignas(64) std::int32_t qa11[kQA], qa12[kQA], qa21[kQA], qa22[kQA];
    alignas(64) std::int32_t qb11[kQB], qb12[kQB], qb21[kQB], qb22[kQB];

    for (std::size_t i = 0U; i < 16U; ++i) {
        for (std::size_t k = 0U; k < 64U; ++k) {
            qa11[i * 64U + k] = a_codes[i * 128U + k];
            qa12[i * 64U + k] = a_codes[i * 128U + (k + 64U)];
            qa21[i * 64U + k] = a_codes[(i + 16U) * 128U + k];
            qa22[i * 64U + k] = a_codes[(i + 16U) * 128U + (k + 64U)];
        }
    }
    for (std::size_t k = 0U; k < 64U; ++k) {
        for (std::size_t j = 0U; j < 16U; ++j) {
            qb11[k * 16U + j] = b_codes[k * 32U + j];
            qb12[k * 16U + j] = b_codes[k * 32U + (j + 16U)];
            qb21[k * 16U + j] = b_codes[(k + 64U) * 32U + j];
            qb22[k * 16U + j] = b_codes[(k + 64U) * 32U + (j + 16U)];
        }
    }

    alignas(64) std::int32_t sa[kQA], sb[kQB];
    alignas(64) std::int32_t p1[kQC], p2[kQC], p3[kQC], p4[kQC], p5[kQC], p6[kQC], p7[kQC];

    for (std::size_t idx = 0U; idx < kQA; ++idx) { sa[idx] = qa11[idx] + qa22[idx]; }
    for (std::size_t idx = 0U; idx < kQB; ++idx) { sb[idx] = qb11[idx] + qb22[idx]; }
    strassen_level1_16x64x16(sa, sb, p1, leaf_calls_counter);

    for (std::size_t idx = 0U; idx < kQA; ++idx) { sa[idx] = qa21[idx] + qa22[idx]; }
    strassen_level1_16x64x16(sa, qb11, p2, leaf_calls_counter);

    for (std::size_t idx = 0U; idx < kQB; ++idx) { sb[idx] = qb12[idx] - qb22[idx]; }
    strassen_level1_16x64x16(qa11, sb, p3, leaf_calls_counter);

    for (std::size_t idx = 0U; idx < kQB; ++idx) { sb[idx] = qb21[idx] - qb11[idx]; }
    strassen_level1_16x64x16(qa22, sb, p4, leaf_calls_counter);

    for (std::size_t idx = 0U; idx < kQA; ++idx) { sa[idx] = qa11[idx] + qa12[idx]; }
    strassen_level1_16x64x16(sa, qb22, p5, leaf_calls_counter);

    for (std::size_t idx = 0U; idx < kQA; ++idx) { sa[idx] = qa21[idx] - qa11[idx]; }
    for (std::size_t idx = 0U; idx < kQB; ++idx) { sb[idx] = qb11[idx] + qb12[idx]; }
    strassen_level1_16x64x16(sa, sb, p6, leaf_calls_counter);

    for (std::size_t idx = 0U; idx < kQA; ++idx) { sa[idx] = qa12[idx] - qa22[idx]; }
    for (std::size_t idx = 0U; idx < kQB; ++idx) { sb[idx] = qb21[idx] + qb22[idx]; }
    strassen_level1_16x64x16(sa, sb, p7, leaf_calls_counter);

    alignas(64) std::int32_t p_int[kTileRows * kTileCols];
    for (std::size_t i = 0U; i < 16U; ++i) {
        for (std::size_t j = 0U; j < 16U; ++j) {
            const std::size_t idx = i * 16U + j;
            p_int[i * 32U + j]               = p1[idx] + p4[idx] - p5[idx] + p7[idx];
            p_int[i * 32U + (j + 16U)]       = p3[idx] + p5[idx];
            p_int[(i + 16U) * 32U + j]       = p2[idx] + p4[idx];
            p_int[(i + 16U) * 32U + j + 16U] = p1[idx] - p2[idx] + p3[idx] + p6[idx];
        }
    }

    // Outside post-cancellation rescaling in exact classical order: (P_tj * d_A,t) * d_B,j
    for (std::size_t t = 0U; t < kTileRows; ++t) {
        const float da = e8m0_to_scale(row_e8m0[t]);
        for (std::size_t j = 0U; j < kTileCols; ++j) {
            const float db = e8m0_to_scale(col_e8m0[j]);
            const float prod = static_cast<float>(p_int[t * kTileCols + j]);
            out_f32[t * kTileCols + j] = (prod * da) * db;
        }
    }
}

// Row-local classical INT8/E8M0 reference operator (Proposition 1 target).
inline void classical_rowlocal_group128_f32(
    const float* __restrict__ act_f32,
    const float* __restrict__ weight_f32,
    float* __restrict__ out_f32) noexcept {
    alignas(64) std::uint8_t row_e8m0[kTileRows];
    alignas(64) std::uint8_t col_e8m0[kTileCols];
    alignas(64) std::int8_t a_codes[kTileRows * kGroupG];
    alignas(64) std::int8_t b_codes[kGroupG * kTileCols];

    for (std::size_t t = 0U; t < kTileRows; ++t) {
        float amax = 0.0f;
        for (std::size_t k = 0U; k < kGroupG; ++k) {
            const float av = std::fabs(act_f32[t * kGroupG + k]);
            if (av > amax) { amax = av; }
        }
        row_e8m0[t] = amax_to_e8m0_b127(amax);
        const float inv_s = e8m0_to_inv_scale(row_e8m0[t]);
        for (std::size_t k = 0U; k < kGroupG; ++k) {
            a_codes[t * kGroupG + k] = (row_e8m0[t] == 0U)
                ? static_cast<std::int8_t>(0)
                : round_i8_rne_b127(act_f32[t * kGroupG + k] * inv_s);
        }
    }
    for (std::size_t j = 0U; j < kTileCols; ++j) {
        float amax = 0.0f;
        for (std::size_t k = 0U; k < kGroupG; ++k) {
            const float bv = std::fabs(weight_f32[k * kTileCols + j]);
            if (bv > amax) { amax = bv; }
        }
        col_e8m0[j] = amax_to_e8m0_b127(amax);
        const float inv_s = e8m0_to_inv_scale(col_e8m0[j]);
        for (std::size_t k = 0U; k < kGroupG; ++k) {
            b_codes[k * kTileCols + j] = (col_e8m0[j] == 0U)
                ? static_cast<std::int8_t>(0)
                : round_i8_rne_b127(weight_f32[k * kTileCols + j] * inv_s);
        }
    }

    for (std::size_t t = 0U; t < kTileRows; ++t) {
        const float da = e8m0_to_scale(row_e8m0[t]);
        for (std::size_t j = 0U; j < kTileCols; ++j) {
            std::int32_t acc = 0;
            for (std::size_t k = 0U; k < kGroupG; ++k) {
                acc += static_cast<std::int32_t>(a_codes[t * kGroupG + k]) *
                       static_cast<std::int32_t>(b_codes[k * kTileCols + j]);
            }
            const float db = e8m0_to_scale(col_e8m0[j]);
            out_f32[t * kTileCols + j] = (static_cast<float>(acc) * da) * db;
        }
    }
}

// ============================================================================
// STAGE 3: 4-Band Rotary Kolmogorov delta-Ball KV-Page Pruner for Long Decode
// ============================================================================

inline constexpr std::size_t kPageTokens = 64U;
inline constexpr std::size_t kHeadDim = 128U;
inline constexpr std::size_t kRotaryBands = 4U;
inline constexpr std::size_t kBandWidth = kHeadDim / kRotaryBands;  // 32

struct KvPageKolmogorovSummary {
    alignas(64) float centroid[kHeadDim];
    float band_radius[kRotaryBands];  // Exact max_{p in page} ||k_{p,b} - c_b||_2 per rotary band
};

// Build summary once as a 64-token post-RoPE KV page finishes prefill.
inline void summarize_post_rope_kv_page(
    const float* __restrict__ page_k_rot,  // [kPageTokens, kHeadDim]
    KvPageKolmogorovSummary& out_sum) noexcept {
    for (std::size_t d = 0U; d < kHeadDim; ++d) {
        out_sum.centroid[d] = 0.0f;
    }
    const float inv_n = 1.0f / static_cast<float>(kPageTokens);
    for (std::size_t p = 0U; p < kPageTokens; ++p) {
        const float* __restrict__ kp = page_k_rot + p * kHeadDim;
        for (std::size_t d = 0U; d < kHeadDim; ++d) {
            out_sum.centroid[d] += kp[d] * inv_n;
        }
    }

    for (std::size_t b = 0U; b < kRotaryBands; ++b) {
        float max_r = 0.0f;
        const std::size_t base = b * kBandWidth;
        for (std::size_t p = 0U; p < kPageTokens; ++p) {
            const float* __restrict__ kp = page_k_rot + p * kHeadDim + base;
            float dsq = 0.0f;
            for (std::size_t i = 0U; i < kBandWidth; ++i) {
                const float df = kp[i] - out_sum.centroid[base + i];
                dsq += df * df;
            }
            const float r = std::sqrt(dsq);
            if (r > max_r) {
                max_r = r;
            }
        }
        out_sum.band_radius[b] = max_r;
    }
}

// Certified Cauchy-Schwarz upper bound on max_{p in page} (q_rot . k_p_rot) / sqrt(d_h).
[[nodiscard]] inline float page_logit_upper_bound(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_band_norms,
    float inv_sqrt_dh,
    const KvPageKolmogorovSummary& sum) noexcept {
    float dot_c = 0.0f;
    for (std::size_t d = 0U; d < kHeadDim; ++d) {
        dot_c += q_rot[d] * sum.centroid[d];
    }
    float margin = 0.0f;
    for (std::size_t b = 0U; b < kRotaryBands; ++b) {
        margin += q_band_norms[b] * sum.band_radius[b];
    }
    return (dot_c + margin) * inv_sqrt_dh;
}

// Two-pass certified sparse decode attention over post-RoPE KV pages (online softmax).
inline void decode_attention_kolmogorov_pruned(
    const float* __restrict__ q_rot,              // [kHeadDim]
    const float* __restrict__ k_pages_rot,        // [num_pages * kPageTokens, kHeadDim]
    const float* __restrict__ v_pages,            // [num_pages * kPageTokens, kHeadDim]
    const KvPageKolmogorovSummary* __restrict__ summaries,
    std::size_t num_pages,
    float tau_margin,
    float* __restrict__ out_attn,                 // [kHeadDim]
    std::size_t& pages_skipped_out) noexcept {
    const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    float q_band_norms[kRotaryBands] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (std::size_t b = 0U; b < kRotaryBands; ++b) {
        float sq = 0.0f;
        const std::size_t base = b * kBandWidth;
        for (std::size_t i = 0U; i < kBandWidth; ++i) {
            sq += q_rot[base + i] * q_rot[base + i];
        }
        q_band_norms[b] = std::sqrt(sq);
    }

    float running_max = -1.0e30f;
    std::size_t anchor_page = 0U;
    for (std::size_t pg = 0U; pg < num_pages; ++pg) {
        float dot_c = 0.0f;
        for (std::size_t d = 0U; d < kHeadDim; ++d) {
            dot_c += q_rot[d] * summaries[pg].centroid[d];
        }
        const float mean_logit = dot_c * inv_sqrt_dh;
        if (mean_logit > running_max) {
            running_max = mean_logit;
            anchor_page = pg;
        }
    }

    {
        const float* __restrict__ kp_base = k_pages_rot + anchor_page * kPageTokens * kHeadDim;
        for (std::size_t p = 0U; p < kPageTokens; ++p) {
            float dot = 0.0f;
            for (std::size_t d = 0U; d < kHeadDim; ++d) {
                dot += q_rot[d] * kp_base[p * kHeadDim + d];
            }
            const float logit = dot * inv_sqrt_dh;
            if (logit > running_max) {
                running_max = logit;
            }
        }
    }

    for (std::size_t d = 0U; d < kHeadDim; ++d) {
        out_attn[d] = 0.0f;
    }
    float m_curr = running_max;
    float l_sum = 0.0f;
    std::size_t skipped = 0U;

    for (std::size_t pg = 0U; pg < num_pages; ++pg) {
        const float ub = page_logit_upper_bound(q_rot, q_band_norms, inv_sqrt_dh, summaries[pg]);
        if (ub < (m_curr - tau_margin)) {
            ++skipped;
            continue;
        }

        const float* __restrict__ kp_base = k_pages_rot + pg * kPageTokens * kHeadDim;
        const float* __restrict__ vp_base = v_pages + pg * kPageTokens * kHeadDim;

        for (std::size_t p = 0U; p < kPageTokens; ++p) {
            float dot = 0.0f;
            for (std::size_t d = 0U; d < kHeadDim; ++d) {
                dot += q_rot[d] * kp_base[p * kHeadDim + d];
            }
            const float s = dot * inv_sqrt_dh;
            if (s > m_curr) {
                const float rescale = std::exp(m_curr - s);
                l_sum *= rescale;
                for (std::size_t d = 0U; d < kHeadDim; ++d) {
                    out_attn[d] *= rescale;
                }
                m_curr = s;
            }
            const float w = std::exp(s - m_curr);
            l_sum += w;
            for (std::size_t d = 0U; d < kHeadDim; ++d) {
                out_attn[d] += w * vp_base[p * kHeadDim + d];
            }
        }
    }

    const float inv_l = 1.0f / (l_sum + kEps);
    for (std::size_t d = 0U; d < kHeadDim; ++d) {
        out_attn[d] *= inv_l;
    }
    pages_skipped_out = skipped;
}

}  // namespace kd_pipeline

#ifdef KD_PIPELINE_SELFTEST
#include <cstdio>
#include <cstdlib>
#include <new>

static bool g_trap_heap = false;

void* operator new(std::size_t sz) {
    if (g_trap_heap) {
        std::fprintf(stderr, "FATAL: unexpected heap allocation of %zu bytes\n", sz);
        std::abort();
    }
    void* p = std::malloc(sz);
    if (p == nullptr) {
        throw std::bad_alloc();
    }
    return p;
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main() {
    using namespace kd_pipeline;

    static KolmogorovOmpDictionary dict{};
    alignas(64) static float sketches[8][kSketchDim];

    for (std::size_t c = 0U; c < 5U; ++c) {
        for (std::size_t d = 0U; d < kSketchDim; ++d) {
            sketches[c][d] = (d == (c * 19U + 3U) % kSketchDim) ? 4.0f : 0.05f * static_cast<float>((d + c) % 5U);
        }
        fwht128_unit_normalize(sketches[c]);
    }
    // Chunk 5: perturbed near-duplicate of raw chunk 1 prior to single WHT128 transform
    for (std::size_t d = 0U; d < kSketchDim; ++d) {
        const float base = (d == (1U * 19U + 3U) % kSketchDim) ? 4.0f : 0.05f * static_cast<float>((d + 1U) % 5U);
        sketches[5][d] = base + ((d == 7U) ? 0.12f : 0.0f);
    }
    fwht128_unit_normalize(sketches[5]);

    // Chunk 6: 2-atom composite span (0.62 * chunk 0 + 0.78 * chunk 2), outside 1-ball delta
    double comp_sq = 0.0;
    for (std::size_t d = 0U; d < kSketchDim; ++d) {
        sketches[6][d] = 0.62f * sketches[0][d] + 0.78f * sketches[2][d];
        comp_sq += static_cast<double>(sketches[6][d]) * static_cast<double>(sketches[6][d]);
    }
    const float inv_comp = 1.0f / std::sqrt(static_cast<float>(comp_sq));
    for (std::size_t d = 0U; d < kSketchDim; ++d) {
        sketches[6][d] *= inv_comp;
    }
    std::memcpy(sketches[7], sketches[4], kSketchDim * sizeof(float));

    // Stage 2 buffers
    alignas(64) static float act_a[kTileRows * kGroupG];
    alignas(64) static float act_b_mutated[kTileRows * kGroupG];
    alignas(64) static float w_mat[kGroupG * kTileCols];
    alignas(64) static float out_strassen_a[kTileRows * kTileCols];
    alignas(64) static float out_strassen_b[kTileRows * kTileCols];
    alignas(64) static float out_classical[kTileRows * kTileCols];

    for (std::size_t i = 0U; i < kTileRows * kGroupG; ++i) {
        const float v = 0.13f * static_cast<float>(static_cast<int>(i % 29U) - 14);
        act_a[i] = v;
        act_b_mutated[i] = v;
    }
    for (std::size_t t = 24U; t < kTileRows; ++t) {
        for (std::size_t k = 0U; k < kGroupG; ++k) {
            act_b_mutated[t * kGroupG + k] = 95.0f * static_cast<float>(static_cast<int>((t + k) % 7U) - 3);
        }
    }
    for (std::size_t i = 0U; i < kGroupG * kTileCols; ++i) {
        w_mat[i] = 0.07f * static_cast<float>(static_cast<int>(i % 23U) - 11);
    }

    // Stage 3 buffers: 64 pages x 64 tokens = 4,096 post-RoPE KV tokens
    constexpr std::size_t kNumPages = 64U;
    constexpr std::size_t kTotalTok = kNumPages * kPageTokens;
    alignas(64) static float q_rot[kHeadDim];
    alignas(64) static float k_pages[kTotalTok * kHeadDim];
    alignas(64) static float v_pages[kTotalTok * kHeadDim];
    alignas(64) static KvPageKolmogorovSummary page_sums[kNumPages];
    alignas(64) static float out_pruned[kHeadDim];
    alignas(64) static float out_dense[kHeadDim];

    for (std::size_t d = 0U; d < kHeadDim; ++d) {
        q_rot[d] = (d < 64U) ? 1.15f : -0.85f;
    }
    for (std::size_t pg = 0U; pg < kNumPages; ++pg) {
        const bool is_needle = (pg == 11U || pg == 47U);
        for (std::size_t p = 0U; p < kPageTokens; ++p) {
            const std::size_t row = (pg * kPageTokens + p) * kHeadDim;
            for (std::size_t d = 0U; d < kHeadDim; ++d) {
                const float jitter = 0.04f * static_cast<float>(static_cast<int>((p + d) % 5U) - 2);
                if (is_needle) {
                    k_pages[row + d] = ((p == 19U) ? 1.65f : 0.85f) * q_rot[d] + jitter;
                } else {
                    k_pages[row + d] = -0.55f * q_rot[d] + jitter;
                }
                v_pages[row + d] = 0.01f * static_cast<float>((pg + d) % 31U) + (is_needle ? 0.5f : -0.1f);
            }
        }
    }

    g_trap_heap = true;

    // [Test 1] Kolmogorov delta-Entropy + Dumitrescu OMP Pre-Prefill Ingestion
    dict.reset();
    const float delta = 0.25f;
    std::size_t retained = 0U;
    std::size_t ball_drops = 0U;
    std::size_t omp_drops = 0U;
    for (std::size_t c = 0U; c < 8U; ++c) {
        const IngestResult ir = dict.admit_chunk_sketch(sketches[c], delta, true);
        if (ir.decision == IngestDecision::kRetainNewAtom) { ++retained; }
        if (ir.decision == IngestDecision::kDropBallCover) { ++ball_drops; }
        if (ir.decision == IngestDecision::kDropDumitrescuOmp) { ++omp_drops; }
    }
    const std::size_t n_delta = greedy_packing_cardinality(sketches, 8U, delta);
    const std::size_t n_2delta = greedy_packing_cardinality(sketches, 8U, 2.0f * delta);
    const bool line_a = dict.admit_line_fnv1a("ENSG00000138185\tENTPD1\t-8.05", 28U);
    const bool line_b = dict.admit_line_fnv1a("ENSG00000138185\tENTPD1\t-8.05", 28U);

    if ((retained == 5U && ball_drops == 2U && omp_drops == 1U &&
         n_2delta <= n_delta && line_a && (line_b == false)) == false) {
        g_trap_heap = false;
        std::fprintf(stderr, "FAIL: Stage 1 Kolmogorov-OMP ingest check\n");
        return 1;
    }

    // [Test 2] Certified 49-Product Strassen Bitwise Identity & Prefix Invariance
    std::size_t leaf_calls_a = 0U;
    std::size_t leaf_calls_b = 0U;
    certified_strassen2_group128_f32(act_a, w_mat, out_strassen_a, leaf_calls_a);
    certified_strassen2_group128_f32(act_b_mutated, w_mat, out_strassen_b, leaf_calls_b);
    classical_rowlocal_group128_f32(act_a, w_mat, out_classical);

    if ((leaf_calls_a == 49U && leaf_calls_b == 49U) == false) {
        g_trap_heap = false;
        std::fprintf(stderr, "FAIL: expected 49 Strassen leaf block calls, got %zu\n", leaf_calls_a);
        return 2;
    }
    if (std::memcmp(out_strassen_a, out_classical, sizeof(out_classical)) > 0 ||
        std::memcmp(out_strassen_a, out_classical, sizeof(out_classical)) < 0) {
        g_trap_heap = false;
        std::fprintf(stderr, "FAIL: Stage 2 Strassen vs classical INT8 bitwise mismatch\n");
        return 3;
    }
    if (std::memcmp(out_strassen_a, out_strassen_b, 24U * kTileCols * sizeof(float)) > 0 ||
        std::memcmp(out_strassen_a, out_strassen_b, 24U * kTileCols * sizeof(float)) < 0) {
        g_trap_heap = false;
        std::fprintf(stderr, "FAIL: Stage 2 prefix invariance violated on rows 0..23\n");
        return 4;
    }

    // [Test 3] Stage 3 4-Band Rotary Kolmogorov delta-Ball KV-Page Decode Pruning
    for (std::size_t pg = 0U; pg < kNumPages; ++pg) {
        summarize_post_rope_kv_page(k_pages + pg * kPageTokens * kHeadDim, page_sums[pg]);
    }

    const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    float q_bn[kRotaryBands] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (std::size_t b = 0U; b < kRotaryBands; ++b) {
        float sq = 0.0f;
        for (std::size_t i = 0U; i < kBandWidth; ++i) {
            sq += q_rot[b * kBandWidth + i] * q_rot[b * kBandWidth + i];
        }
        q_bn[b] = std::sqrt(sq);
    }
    for (std::size_t pg = 0U; pg < kNumPages; ++pg) {
        const float ub = page_logit_upper_bound(q_rot, q_bn, inv_sqrt_dh, page_sums[pg]);
        for (std::size_t p = 0U; p < kPageTokens; ++p) {
            float dot = 0.0f;
            for (std::size_t d = 0U; d < kHeadDim; ++d) {
                dot += q_rot[d] * k_pages[(pg * kPageTokens + p) * kHeadDim + d];
            }
            if (dot * inv_sqrt_dh > ub + 1.0e-4f) {
                g_trap_heap = false;
                std::fprintf(stderr, "FAIL: Cauchy-Schwarz page bound violated\n");
                return 5;
            }
        }
    }

    std::size_t skipped_pages = 0U;
    std::size_t zero_skip = 0U;
    decode_attention_kolmogorov_pruned(
        q_rot, k_pages, v_pages, page_sums, kNumPages, 12.0f, out_pruned, skipped_pages);
    decode_attention_kolmogorov_pruned(
        q_rot, k_pages, v_pages, page_sums, kNumPages, 1.0e9f, out_dense, zero_skip);

    float max_attn_err = 0.0f;
    for (std::size_t d = 0U; d < kHeadDim; ++d) {
        const float e = std::fabs(out_pruned[d] - out_dense[d]);
        if (e > max_attn_err) { max_attn_err = e; }
    }

    g_trap_heap = false;

    if (skipped_pages < 60U || max_attn_err > 1.0e-5f) {
        std::fprintf(stderr, "FAIL: Stage 3 skipped=%zu err=%g\n", skipped_pages, max_attn_err);
        return 6;
    }

    std::printf(
        "PASS: 3/3 Unified Stages | Stage1: 3/8 chunks + dup lines pruned pre-prefill (OMP+delta-ball) | "
        "Stage2: 49/64 products, 0-bit classical INT8 diff, 0-bit prefix leak | "
        "Stage3: %zu/%zu KV pages skipped (max_err=%.2e) | 0 heap bytes\n",
        skipped_pages, kNumPages, max_attn_err);
    return 0;
}
#endif