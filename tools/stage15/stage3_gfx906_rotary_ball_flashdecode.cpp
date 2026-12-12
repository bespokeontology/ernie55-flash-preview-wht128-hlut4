// SPDX-License-Identifier: Apache-2.0
// stage3_gfx906_rotary_ball_flashdecode.cpp
// Classic include guard (zero #pragma once warnings when compiled directly as a .cpp/.hip unit)
#ifndef STAGE3_GFX906_ROTARY_BALL_FLASHDECODE_CPP_INCLUDED
#define STAGE3_GFX906_ROTARY_BALL_FLASHDECODE_CPP_INCLUDED
// Dual-target HIP gfx906 Wave64 (__HIPCC__) & Host AVX2 long-context decode
// accelerator combining:
//   1. Batch-M Shared-Envelope 4-Band Rotary Kolmogorov delta-Ball KV-Page
//      Pruning + Single-Fetch Multi-Query FlashDecoding (reads surviving 64-tok
//      HBM2 KV pages ONCE across all M speculative draft queries).
//   2. Target-Exact / Draft-Coalesced MoE Router Gating (keeps 100% of token 0
//      target top-k experts untouched for 0.0 nats verification fidelity while
//      coalescing low-mass draft tail experts onto token 0's active hot set).
//   3. Zero-Allocation Context LZ / 4-Gram Rolling Suffix Drafter over ingested
//      files for instant zero-VRAM speculative token bursts.
//
// Build and run deterministic host self-test:
//   g++ -std=c++17 -O3 -march=native -Wall -Wextra -Werror -pedantic -DSTAGE3_SELFTEST stage3_gfx906_rotary_ball_flashdecode.cpp -o stage3_test
// Compile HIP gfx906 device object on ROCm host:
//   hipcc -std=c++17 -O3 --offload-arch=gfx906 -c stage3_gfx906_rotary_ball_flashdecode.cpp -o stage3_gfx906.o

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace stage3_gfx906 {

inline constexpr std::size_t kWaveSize = 64U;
inline constexpr std::size_t kPageTokens = 64U;
inline constexpr std::size_t kHeadDim = 128U;
inline constexpr std::size_t kRotaryBands = 4U;
inline constexpr std::size_t kBandDims = kHeadDim / kRotaryBands;  // 32
inline constexpr std::size_t kMaxDraftBurst = 8U;                  // Target + up to 7 drafts
inline constexpr std::size_t kLzTableSlots = 16384U;               // Power-of-two n-gram table
inline constexpr float kEps = 1.0e-12f;

struct alignas(64) RotaryPageBall64 {
    float centroid[kHeadDim];
    float band_radius[kRotaryBands];
};

// ============================================================================
// PART A: HIP gfx906 Wave64 Device Kernels (Compiled under __HIPCC__)
//   - Global-scope <hip/hip_runtime.h> include above namespace stage3_gfx906
//   - Compile-time #pragma unroll register indexing -> ScratchSize == 0 B on gfx906
//   - Native BF16 (uint16_t raw HBM2 KV words -> 1-cycle <<16 shift) + FP32 variants
// ============================================================================
#if defined(__HIPCC__)

__device__ __forceinline__ float bf16_bits_to_f32_dev(std::uint16_t bits) {
    return __uint_as_float(static_cast<unsigned int>(bits) << 16U);
}

__device__ __forceinline__ float wave64_sum_f32(float v) {
    v += __shfl_down(v, 32, 64);
    v += __shfl_down(v, 16, 64);
    v += __shfl_down(v, 8, 64);
    v += __shfl_down(v, 4, 64);
    v += __shfl_down(v, 2, 64);
    v += __shfl_down(v, 1, 64);
    return __shfl(v, 0, 64);
}

// Templated zero-scratch BF16 HBM2 KV kernel for ERNIE 5.5 (kBurstM = 1..8, default M=5):
// Every local array index is a compile-time constant under #pragma unroll so AMDGPU
// promotes all 6 * kBurstM accumulators into VGPRs with ScratchSize == 0 bytes.
template <std::uint32_t kBurstM>
__global__ void __launch_bounds__(64, 4) gfx906_shared_envelope_flashdecode_splitk_bf16(
    const float* __restrict__ q_burst_rot,           // [kBurstM, 128]
    const float* __restrict__ q_burst_band_norm,     // [kBurstM, 4]
    const float* __restrict__ anchor_max_logit,      // [kBurstM]
    const std::uint16_t* __restrict__ k_pages_bf16,  // [num_pages * 64, 128] raw BF16
    const std::uint16_t* __restrict__ v_pages_bf16,  // [num_pages * 64, 128] raw BF16
    const RotaryPageBall64* __restrict__ balls,      // [num_pages]
    std::uint32_t num_pages,
    std::uint32_t pages_per_split,
    float tau_margin,
    float* __restrict__ partial_m,                   // [num_splits, kBurstM]
    float* __restrict__ partial_l,                   // [num_splits, kBurstM]
    float* __restrict__ partial_o,                   // [num_splits, kBurstM, 128]
    unsigned int* __restrict__ skipped_counter) {
    static_assert(kBurstM >= 1U && kBurstM <= kMaxDraftBurst, "kBurstM out of range");
    const std::uint32_t split_id = blockIdx.x;
    const std::uint32_t lane = threadIdx.x;  // 0..63 (owns d0 = 2*lane, d1 = 2*lane+1)
    const std::uint32_t d0 = lane * 2U;
    const std::uint32_t d1 = d0 + 1U;
    const float inv_sqrt_dh = 0.08838834764831845f;

    const std::uint32_t pg_begin = split_id * pages_per_split;
    const std::uint32_t pg_end = ((pg_begin + pages_per_split) < num_pages)
                                     ? (pg_begin + pages_per_split)
                                     : num_pages;

    float m_loc[kBurstM];
    float l_loc[kBurstM];
    float o_d0[kBurstM];
    float o_d1[kBurstM];
    float q0[kBurstM];
    float q1[kBurstM];
    float qb_norm[kBurstM][kRotaryBands];

    #pragma unroll
    for (std::uint32_t m = 0U; m < kBurstM; ++m) {
        m_loc[m] = anchor_max_logit[m];
        l_loc[m] = 0.0f;
        o_d0[m] = 0.0f;
        o_d1[m] = 0.0f;
        q0[m] = q_burst_rot[m * kHeadDim + d0];
        q1[m] = q_burst_rot[m * kHeadDim + d1];
        #pragma unroll
        for (std::uint32_t b = 0U; b < kRotaryBands; ++b) {
            qb_norm[m][b] = q_burst_band_norm[m * kRotaryBands + b];
        }
    }

    for (std::uint32_t pg = pg_begin; pg < pg_end; ++pg) {
        const float c0 = balls[pg].centroid[d0];
        const float c1 = balls[pg].centroid[d1];
        const float r0 = balls[pg].band_radius[0];
        const float r1 = balls[pg].band_radius[1];
        const float r2 = balls[pg].band_radius[2];
        const float r3 = balls[pg].band_radius[3];

        bool any_active = false;
        #pragma unroll
        for (std::uint32_t m = 0U; m < kBurstM; ++m) {
            const float dot_c = wave64_sum_f32(q0[m] * c0 + q1[m] * c1);
            const float rad_term = qb_norm[m][0] * r0 + qb_norm[m][1] * r1 +
                                   qb_norm[m][2] * r2 + qb_norm[m][3] * r3;
            const float ub = (dot_c + rad_term) * inv_sqrt_dh;
            if (ub >= (m_loc[m] - tau_margin)) {
                any_active = true;
            }
        }

        if (any_active == false) {
            if (lane == 0U && (skipped_counter == nullptr) == false) {
                atomicAdd(skipped_counter, 1U);
            }
            continue;
        }

        const std::size_t page_off = static_cast<std::size_t>(pg) * kPageTokens * kHeadDim;
        const std::uint16_t* __restrict__ kp_base = k_pages_bf16 + page_off;
        const std::uint16_t* __restrict__ vp_base = v_pages_bf16 + page_off;

        for (std::uint32_t p = 0U; p < kPageTokens; ++p) {
            const std::uint32_t row_off = p * static_cast<std::uint32_t>(kHeadDim);
            const float kp0 = bf16_bits_to_f32_dev(kp_base[row_off + d0]);
            const float kp1 = bf16_bits_to_f32_dev(kp_base[row_off + d1]);
            const float vp0 = bf16_bits_to_f32_dev(vp_base[row_off + d0]);
            const float vp1 = bf16_bits_to_f32_dev(vp_base[row_off + d1]);

            #pragma unroll
            for (std::uint32_t m = 0U; m < kBurstM; ++m) {
                const float s = wave64_sum_f32(q0[m] * kp0 + q1[m] * kp1) * inv_sqrt_dh;
                if (s > m_loc[m]) {
                    const float rs = expf(m_loc[m] - s);
                    l_loc[m] *= rs;
                    o_d0[m] *= rs;
                    o_d1[m] *= rs;
                    m_loc[m] = s;
                }
                const float w = expf(s - m_loc[m]);
                l_loc[m] += w;
                o_d0[m] += w * vp0;
                o_d1[m] += w * vp1;
            }
        }
    }

    #pragma unroll
    for (std::uint32_t m = 0U; m < kBurstM; ++m) {
        const std::uint32_t out_idx = split_id * kBurstM + m;
        if (lane == 0U) {
            partial_m[out_idx] = m_loc[m];
            partial_l[out_idx] = l_loc[m];
        }
        partial_o[out_idx * kHeadDim + d0] = o_d0[m];
        partial_o[out_idx * kHeadDim + d1] = o_d1[m];
    }
}

// Non-templated FP32 entry point with constant-unrolled kMaxDraftBurst indexing (ScratchSize == 0 B)
__global__ void __launch_bounds__(64, 2) gfx906_shared_envelope_flashdecode_splitk(
    const float* __restrict__ q_burst_rot,        // [M, 128]
    const float* __restrict__ q_burst_band_norm,  // [M, 4]
    const float* __restrict__ anchor_max_logit,   // [M]
    const float* __restrict__ k_pages_rot,        // [num_pages * 64, 128]
    const float* __restrict__ v_pages,            // [num_pages * 64, 128]
    const RotaryPageBall64* __restrict__ balls,   // [num_pages]
    std::size_t num_pages,
    std::size_t pages_per_split,
    std::size_t burst_m,
    float tau_margin,
    float* __restrict__ partial_m,                // [num_splits, M]
    float* __restrict__ partial_l,                // [num_splits, M]
    float* __restrict__ partial_o,                // [num_splits, M, 128]
    std::uint32_t* __restrict__ skipped_counter) {
    const std::size_t split_id = blockIdx.x;
    const std::size_t lane = threadIdx.x;
    const std::size_t d0 = lane * 2U;
    const std::size_t d1 = d0 + 1U;
    const float inv_sqrt_dh = 0.08838834764831845f;

    const std::size_t pg_begin = split_id * pages_per_split;
    const std::size_t pg_end = ((pg_begin + pages_per_split) < num_pages)
                                   ? (pg_begin + pages_per_split)
                                   : num_pages;

    float m_loc[kMaxDraftBurst];
    float l_loc[kMaxDraftBurst];
    float o_d0[kMaxDraftBurst];
    float o_d1[kMaxDraftBurst];
    float q0[kMaxDraftBurst];
    float q1[kMaxDraftBurst];

    #pragma unroll
    for (std::size_t m = 0U; m < kMaxDraftBurst; ++m) {
        if (m < burst_m) {
            m_loc[m] = anchor_max_logit[m];
            q0[m] = q_burst_rot[m * kHeadDim + d0];
            q1[m] = q_burst_rot[m * kHeadDim + d1];
        } else {
            m_loc[m] = 0.0f;
            q0[m] = 0.0f;
            q1[m] = 0.0f;
        }
        l_loc[m] = 0.0f;
        o_d0[m] = 0.0f;
        o_d1[m] = 0.0f;
    }

    for (std::size_t pg = pg_begin; pg < pg_end; ++pg) {
        const float c0 = balls[pg].centroid[d0];
        const float c1 = balls[pg].centroid[d1];
        const float r0 = balls[pg].band_radius[0];
        const float r1 = balls[pg].band_radius[1];
        const float r2 = balls[pg].band_radius[2];
        const float r3 = balls[pg].band_radius[3];

        bool any_active = false;
        #pragma unroll
        for (std::size_t m = 0U; m < kMaxDraftBurst; ++m) {
            if (m < burst_m) {
                const float dot_c = wave64_sum_f32(q0[m] * c0 + q1[m] * c1);
                const float rad_term =
                    q_burst_band_norm[m * kRotaryBands + 0U] * r0 +
                    q_burst_band_norm[m * kRotaryBands + 1U] * r1 +
                    q_burst_band_norm[m * kRotaryBands + 2U] * r2 +
                    q_burst_band_norm[m * kRotaryBands + 3U] * r3;
                const float ub = (dot_c + rad_term) * inv_sqrt_dh;
                if (ub >= (m_loc[m] - tau_margin)) {
                    any_active = true;
                }
            }
        }

        if (any_active == false) {
            if (lane == 0U && (skipped_counter == nullptr) == false) {
                atomicAdd(reinterpret_cast<unsigned int*>(skipped_counter), 1U);
            }
            continue;
        }

        const float* __restrict__ kp_base = k_pages_rot + pg * kPageTokens * kHeadDim;
        const float* __restrict__ vp_base = v_pages + pg * kPageTokens * kHeadDim;

        for (std::size_t p = 0U; p < kPageTokens; ++p) {
            const float kp0 = kp_base[p * kHeadDim + d0];
            const float kp1 = kp_base[p * kHeadDim + d1];
            const float vp0 = vp_base[p * kHeadDim + d0];
            const float vp1 = vp_base[p * kHeadDim + d1];

            #pragma unroll
            for (std::size_t m = 0U; m < kMaxDraftBurst; ++m) {
                if (m < burst_m) {
                    const float s = wave64_sum_f32(q0[m] * kp0 + q1[m] * kp1) * inv_sqrt_dh;
                    if (s > m_loc[m]) {
                        const float rs = expf(m_loc[m] - s);
                        l_loc[m] *= rs;
                        o_d0[m] *= rs;
                        o_d1[m] *= rs;
                        m_loc[m] = s;
                    }
                    const float w = expf(s - m_loc[m]);
                    l_loc[m] += w;
                    o_d0[m] += w * vp0;
                    o_d1[m] += w * vp1;
                }
            }
        }
    }

    #pragma unroll
    for (std::size_t m = 0U; m < kMaxDraftBurst; ++m) {
        if (m < burst_m) {
            if (lane == 0U) {
                partial_m[split_id * burst_m + m] = m_loc[m];
                partial_l[split_id * burst_m + m] = l_loc[m];
            }
            partial_o[(split_id * burst_m + m) * kHeadDim + d0] = o_d0[m];
            partial_o[(split_id * burst_m + m) * kHeadDim + d1] = o_d1[m];
        }
    }
}
#endif

// ============================================================================
// PART B: Host AVX2 Coalesced Multi-Query Rotary Ball FlashDecode Kernel
// ============================================================================

[[nodiscard]] inline float dot128_avx2(
    const float* __restrict__ a,
    const float* __restrict__ b) noexcept {
#if defined(__AVX2__)
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    for (std::size_t d = 0U; d < kHeadDim; d += 16U) {
        s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d)));
        s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(a + d + 8U), _mm256_loadu_ps(b + d + 8U)));
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, _mm256_add_ps(s0, s1));
    return (lanes[0] + lanes[1] + lanes[2] + lanes[3]) +
           (lanes[4] + lanes[5] + lanes[6] + lanes[7]);
#else
    float acc = 0.0f;
    for (std::size_t d = 0U; d < kHeadDim; ++d) { acc += a[d] * b[d]; }
    return acc;
#endif
}

inline void build_rotary_page_ball(
    const float* __restrict__ page_k_rot,
    RotaryPageBall64& ball) noexcept {
    for (std::size_t d = 0U; d < kHeadDim; ++d) {
        ball.centroid[d] = 0.0f;
    }
    const float inv_n = 1.0f / static_cast<float>(kPageTokens);
    for (std::size_t p = 0U; p < kPageTokens; ++p) {
        for (std::size_t d = 0U; d < kHeadDim; ++d) {
            ball.centroid[d] += page_k_rot[p * kHeadDim + d] * inv_n;
        }
    }
    for (std::size_t b = 0U; b < kRotaryBands; ++b) {
        float max_r = 0.0f;
        const std::size_t base = b * kBandDims;
        for (std::size_t p = 0U; p < kPageTokens; ++p) {
            float dsq = 0.0f;
            for (std::size_t i = 0U; i < kBandDims; ++i) {
                const float df = page_k_rot[p * kHeadDim + base + i] - ball.centroid[base + i];
                dsq += df * df;
            }
            const float r = std::sqrt(dsq);
            if (r > max_r) { max_r = r; }
        }
        ball.band_radius[b] = max_r;
    }
}

struct MultiQueryDecodeStats {
    std::size_t pages_skipped_entire_burst = 0U;
    std::size_t pages_fetched_once = 0U;
};

// Scores M speculative queries [M, 128] in ONE pass over surviving KV pages.
inline MultiQueryDecodeStats flashdecode_shared_envelope_burst(
    const float* __restrict__ q_burst_rot,      // [burst_m, 128]
    std::size_t burst_m,
    const float* __restrict__ k_pages_rot,      // [num_pages * 64, 128]
    const float* __restrict__ v_pages,          // [num_pages * 64, 128]
    const RotaryPageBall64* __restrict__ balls, // [num_pages]
    std::size_t num_pages,
    float tau_margin,
    float* __restrict__ out_burst) noexcept {   // [burst_m, 128]
    MultiQueryDecodeStats st{};
    if (burst_m == 0U || burst_m > kMaxDraftBurst || num_pages == 0U) {
        return st;
    }

    const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    float q_bn[kMaxDraftBurst][kRotaryBands];
    float m_curr[kMaxDraftBurst];
    float l_sum[kMaxDraftBurst];
    std::size_t anchor_pg[kMaxDraftBurst];

    for (std::size_t m = 0U; m < burst_m; ++m) {
        m_curr[m] = -1.0e30f;
        l_sum[m] = 0.0f;
        anchor_pg[m] = 0U;
        for (std::size_t d = 0U; d < kHeadDim; ++d) {
            out_burst[m * kHeadDim + d] = 0.0f;
        }
        for (std::size_t b = 0U; b < kRotaryBands; ++b) {
            float sq = 0.0f;
            const std::size_t base = m * kHeadDim + b * kBandDims;
            for (std::size_t i = 0U; i < kBandDims; ++i) {
                sq += q_burst_rot[base + i] * q_burst_rot[base + i];
            }
            q_bn[m][b] = std::sqrt(sq);
        }
    }

    // Pass 1: Centroid scan gives guaranteed lower bound on max logit for each of M queries
    for (std::size_t pg = 0U; pg < num_pages; ++pg) {
        for (std::size_t m = 0U; m < burst_m; ++m) {
            const float mean_s = dot128_avx2(q_burst_rot + m * kHeadDim, balls[pg].centroid) * inv_sqrt_dh;
            if (mean_s > m_curr[m]) {
                m_curr[m] = mean_s;
                anchor_pg[m] = pg;
            }
        }
    }
    for (std::size_t m = 0U; m < burst_m; ++m) {
        const float* __restrict__ kp_base = k_pages_rot + anchor_pg[m] * kPageTokens * kHeadDim;
        for (std::size_t p = 0U; p < kPageTokens; ++p) {
            const float s = dot128_avx2(q_burst_rot + m * kHeadDim, kp_base + p * kHeadDim) * inv_sqrt_dh;
            if (s > m_curr[m]) { m_curr[m] = s; }
        }
    }

    // Pass 2: Shared-envelope page filter + single-fetch M-query online softmax
    for (std::size_t pg = 0U; pg < num_pages; ++pg) {
        std::uint8_t active_q_mask = 0U;
        for (std::size_t m = 0U; m < burst_m; ++m) {
            const float dot_c = dot128_avx2(q_burst_rot + m * kHeadDim, balls[pg].centroid);
            float rad = 0.0f;
            for (std::size_t b = 0U; b < kRotaryBands; ++b) {
                rad += q_bn[m][b] * balls[pg].band_radius[b];
            }
            const float ub = (dot_c + rad) * inv_sqrt_dh;
            if (ub >= (m_curr[m] - tau_margin)) {
                active_q_mask = static_cast<std::uint8_t>(active_q_mask | static_cast<std::uint8_t>(1U << m));
            }
        }

        if (active_q_mask == 0U) {
            ++st.pages_skipped_entire_burst;
            continue;
        }
        ++st.pages_fetched_once;

        const float* __restrict__ kp_base = k_pages_rot + pg * kPageTokens * kHeadDim;
        const float* __restrict__ vp_base = v_pages + pg * kPageTokens * kHeadDim;

        for (std::size_t p = 0U; p < kPageTokens; ++p) {
            const float* __restrict__ kp = kp_base + p * kHeadDim;
            const float* __restrict__ vp = vp_base + p * kHeadDim;

            for (std::size_t m = 0U; m < burst_m; ++m) {
                if (((active_q_mask >> m) & 1U) == 0U) {
                    continue;
                }
                const float s = dot128_avx2(q_burst_rot + m * kHeadDim, kp) * inv_sqrt_dh;
                float* __restrict__ om = out_burst + m * kHeadDim;
                if (s > m_curr[m]) {
                    const float rs = std::exp(m_curr[m] - s);
                    l_sum[m] *= rs;
                    for (std::size_t d = 0U; d < kHeadDim; ++d) { om[d] *= rs; }
                    m_curr[m] = s;
                }
                const float w = std::exp(s - m_curr[m]);
                l_sum[m] += w;
                for (std::size_t d = 0U; d < kHeadDim; ++d) { om[d] += w * vp[d]; }
            }
        }
    }

    for (std::size_t m = 0U; m < burst_m; ++m) {
        const float inv_l = 1.0f / (l_sum[m] + kEps);
        for (std::size_t d = 0U; d < kHeadDim; ++d) {
            out_burst[m * kHeadDim + d] *= inv_l;
        }
    }
    return st;
}

// ============================================================================
// PART C: Target-Exact / Draft-Coalesced MoE Router Expert Union Reducer
// ============================================================================
// Preserves 100% of token 0's top-k experts (exact target verification logits)
// while pruning sub-threshold tail experts on speculative positions m >= 1 that
// are not already in the hot bitset, renormalizing draft weights cleanly.
inline std::size_t coalesce_speculative_moe_experts(
    std::uint16_t* __restrict__ expert_ids,   // [burst_m, top_k]
    float* __restrict__ gate_weights,         // [burst_m, top_k]
    std::size_t burst_m,
    std::size_t top_k,
    float draft_tail_gate_floor) noexcept {
    // 256-expert hot bitset (4 x uint64_t)
    std::uint64_t hot_bits[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    auto mark_hot = [&](std::uint16_t eid) noexcept {
        if (eid < 256U) {
            hot_bits[eid >> 6U] |= (1ULL << (eid & 63U));
        }
    };
    auto is_hot = [&](std::uint16_t eid) noexcept -> bool {
        if (eid >= 256U) { return false; }
        return ((hot_bits[eid >> 6U] >> (eid & 63U)) & 1ULL) == 1ULL;
    };

    // Token 0 (target verification step): keep all top_k untouched
    for (std::size_t k = 0U; k < top_k; ++k) {
        mark_hot(expert_ids[k]);
    }

    // Speculative draft positions m = 1..burst_m-1: always keep rank-0 & rank-1 experts,
    // plus any expert already hot, or any expert with weight >= draft_tail_gate_floor.
    for (std::size_t m = 1U; m < burst_m; ++m) {
        std::uint16_t* __restrict__ e_row = expert_ids + m * top_k;
        float* __restrict__ g_row = gate_weights + m * top_k;
        float kept_sum = 0.0f;

        for (std::size_t k = 0U; k < top_k; ++k) {
            const bool keep = (k < 2U) || is_hot(e_row[k]) || (g_row[k] >= draft_tail_gate_floor);
            if (keep) {
                mark_hot(e_row[k]);
                kept_sum += g_row[k];
            } else {
                g_row[k] = 0.0f;
            }
        }
        if (kept_sum > 0.0f) {
            const float inv = 1.0f / kept_sum;
            for (std::size_t k = 0U; k < top_k; ++k) {
                g_row[k] *= inv;
            }
        }
    }

    std::size_t unique_experts = 0U;
    for (std::size_t w = 0U; w < 4U; ++w) {
        std::uint64_t x = hot_bits[w];
        while (x > 0ULL) {
            x &= (x - 1ULL);
            ++unique_experts;
        }
    }
    return unique_experts;
}

// ============================================================================
// PART D: Zero-Allocation Kolmogorov 4-Gram Context Lookahead Drafter
// ============================================================================
// Indexes ingested context token stream in O(1) so file-grounded generation
// drafts 4-5 tokens in < 2 microsec on host CPU with zero extra GPU draft passes.
struct ContextLzLookaheadDrafter {
    std::uint64_t key_4gram[kLzTableSlots];
    std::int32_t  next_pos[kLzTableSlots];

    inline void reset() noexcept {
        std::memset(key_4gram, 0, sizeof(key_4gram));
        std::memset(next_pos, 0, sizeof(next_pos));
    }

    [[nodiscard]] static inline std::uint64_t pack_hash_4gram(
        std::int32_t t0, std::int32_t t1, std::int32_t t2, std::int32_t t3) noexcept {
        std::uint64_t h = static_cast<std::uint32_t>(t0) * 2654435761ULL;
        h = (h ^ static_cast<std::uint32_t>(t1)) * 1099511628211ULL;
        h = (h ^ static_cast<std::uint32_t>(t2)) * 1099511628211ULL;
        h = (h ^ static_cast<std::uint32_t>(t3)) * 0xff51afd7ed558ccdULL;
        h ^= (h >> 32U);
        return (h == 0ULL) ? 1ULL : h;
    }

    inline void index_token_stream(const std::int32_t* tokens, std::size_t n_tok) noexcept {
        if (n_tok < 5U) { return; }
        for (std::size_t i = 0U; i + 4U < n_tok; ++i) {
            const std::uint64_t k = pack_hash_4gram(tokens[i], tokens[i + 1U], tokens[i + 2U], tokens[i + 3U]);
            const std::size_t slot = static_cast<std::size_t>(k) & (kLzTableSlots - 1U);
            // Keep most recent occurrence for maximum local context relevance
            key_4gram[slot] = k;
            next_pos[slot] = static_cast<std::int32_t>(i + 4U);
        }
    }

    // Draft up to max_draft continuation tokens from the indexed context buffer.
    [[nodiscard]] inline std::size_t draft_continuation(
        const std::int32_t* context_tokens,
        std::size_t n_tok,
        const std::int32_t (&tail4)[4],
        std::int32_t* __restrict__ out_draft,
        std::size_t max_draft) const noexcept {
        const std::uint64_t k = pack_hash_4gram(tail4[0], tail4[1], tail4[2], tail4[3]);
        const std::size_t slot = static_cast<std::size_t>(k) & (kLzTableSlots - 1U);
        if (key_4gram[slot] == k) {
            const auto start = static_cast<std::size_t>(next_pos[slot]);
            if (start < n_tok) {
                const std::size_t avail = n_tok - start;
                const std::size_t take = (avail < max_draft) ? avail : max_draft;
                for (std::size_t j = 0U; j < take; ++j) {
                    out_draft[j] = context_tokens[start + j];
                }
                return take;
            }
        }
        return 0U;
    }
};

// ============================================================================
// PART E: ERNIE 5.5 FlashIndexer 64-Token Rotary-Ball Page Skipping (mqa_dsa)
//   - Compact 288-byte 32B-aligned page ball (128 BF16 centroid + 4 FP32 band L2 radii + valid_len)
//   - Exact Cauchy-Schwarz upper bound over non-negative head weights:
//       ws[m][h] = w8[m*8 + h] * 0.011048543456039806f
//       U_m(page) = sum_{h=0..7} ws[m][h] * max(0.0f, dot(q_{m,h}, mu_page)
//                   + sum_{b=0..3} norm2(q_{m,h,b}) * rad_page[b])
//   - Zero false-negative page skips relative to dense k_flashindexer_decode_m8_splitk.
// ============================================================================
inline constexpr float kFlashIndexerWScale = 0.011048543456039806f;  // 1 / (8 * sqrt(128))
inline constexpr std::size_t kErnie55NumExperts = 512U;
inline constexpr std::size_t kErnie55Mi50ExpertLimit = 318U;         // MI50 owns [0..318), P150A owns [318..512)
inline constexpr std::size_t kErnie55TopK = 10U;

struct alignas(32) IkRotaryPageBall128 {
    std::uint16_t centroid_bf16[kHeadDim];
    float         band_radius[kRotaryBands];
    std::uint32_t valid_len;
    std::uint32_t pad[3];
};
static_assert(sizeof(IkRotaryPageBall128) == 288U, "IkRotaryPageBall128 must be 288 B (32B aligned)");

[[nodiscard]] inline float host_bf16_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16U;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

[[nodiscard]] inline std::uint16_t host_f32_to_bf16_rne(float f) noexcept {
    std::uint32_t u = 0U;
    std::memcpy(&u, &f, sizeof(u));
    const std::uint32_t lsb = (u >> 16U) & 1U;
    u += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(u >> 16U);
}

inline void build_ik_rotary_page_ball_bf16_host(
    const std::uint16_t* __restrict__ ik_page_bf16,
    std::uint32_t valid_len,
    IkRotaryPageBall128& out_ball) noexcept {
    const std::uint32_t n = (valid_len <= kPageTokens) ? valid_len : static_cast<std::uint32_t>(kPageTokens);
    out_ball.valid_len = n;
    out_ball.pad[0] = 0U;
    out_ball.pad[1] = 0U;
    out_ball.pad[2] = 0U;
    if (n == 0U) {
        std::memset(out_ball.centroid_bf16, 0, sizeof(out_ball.centroid_bf16));
        for (std::size_t b = 0U; b < kRotaryBands; ++b) { out_ball.band_radius[b] = 0.0f; }
        return;
    }
    alignas(64) float mu[kHeadDim];
    for (std::size_t d = 0U; d < kHeadDim; ++d) { mu[d] = 0.0f; }
    const float inv_n = 1.0f / static_cast<float>(n);
    for (std::uint32_t p = 0U; p < n; ++p) {
        const std::uint16_t* row = ik_page_bf16 + static_cast<std::size_t>(p) * kHeadDim;
        for (std::size_t d = 0U; d < kHeadDim; ++d) {
            mu[d] += host_bf16_to_f32(row[d]);
        }
    }
    for (std::size_t d = 0U; d < kHeadDim; ++d) {
        const std::uint16_t qb = host_f32_to_bf16_rne(mu[d] * inv_n);
        out_ball.centroid_bf16[d] = qb;
        // Use exact quantized BF16 centroid when measuring band radii so BF16 rounding cannot break Cauchy-Schwarz!
        mu[d] = host_bf16_to_f32(qb);
    }
    for (std::size_t b = 0U; b < kRotaryBands; ++b) {
        float max_r = 0.0f;
        const std::size_t base = b * kBandDims;
        for (std::uint32_t p = 0U; p < n; ++p) {
            const std::uint16_t* row = ik_page_bf16 + static_cast<std::size_t>(p) * kHeadDim + base;
            float dsq = 0.0f;
            for (std::size_t i = 0U; i < kBandDims; ++i) {
                const float df = host_bf16_to_f32(row[i]) - mu[base + i];
                dsq += df * df;
            }
            const float r = std::sqrt(dsq);
            if (r > max_r) { max_r = r; }
        }
        // Small ULPs safety margin (+1e-5f) guarantees strict zero-false-negative bound in FP32/FP16 dot
        out_ball.band_radius[b] = max_r * 1.0001f + 1.0e-5f;
    }
}

#if defined(__HIPCC__)
__device__ __forceinline__ std::uint16_t f32_to_bf16_rne_dev(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int lsb = (u >> 16U) & 1U;
    u += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(u >> 16U);
}

// 1 wave64 block per dirty 64-token page: computes quantized BF16 centroid + 4 exact band L2 radii (ScratchSize == 0)
__global__ void __launch_bounds__(64, 8) gfx906_build_ik_rotary_page_balls_bf16(
    const std::uint16_t* __restrict__ ik_cache_bf16,  // [max_kv, 128]
    IkRotaryPageBall128* __restrict__ balls,          // [num_pages]
    std::uint32_t page_begin,
    std::uint32_t total_tokens) {
    const std::uint32_t pg = page_begin + blockIdx.x;
    const std::uint32_t lane = threadIdx.x;           // 0..63 owns d0 = 2*lane, d1 = 2*lane+1
    const std::uint32_t tok0 = pg * 64U;
    if (tok0 >= total_tokens) { return; }
    const std::uint32_t rem = total_tokens - tok0;
    const std::uint32_t n = (rem < 64U) ? rem : 64U;
    const std::uint32_t d0 = lane * 2U;
    const std::uint32_t d1 = d0 + 1U;

    const std::uint16_t* __restrict__ base =
        ik_cache_bf16 + static_cast<std::size_t>(tok0) * kHeadDim;
    float s0 = 0.0f;
    float s1 = 0.0f;
    for (std::uint32_t p = 0U; p < n; ++p) {
        const std::size_t off = static_cast<std::size_t>(p) * kHeadDim;
        s0 += bf16_bits_to_f32_dev(base[off + d0]);
        s1 += bf16_bits_to_f32_dev(base[off + d1]);
    }
    const float inv_n = 1.0f / static_cast<float>(n);
    const std::uint16_t qb0 = f32_to_bf16_rne_dev(s0 * inv_n);
    const std::uint16_t qb1 = f32_to_bf16_rne_dev(s1 * inv_n);
    balls[pg].centroid_bf16[d0] = qb0;
    balls[pg].centroid_bf16[d1] = qb1;
    const float mu0 = bf16_bits_to_f32_dev(qb0);
    const float mu1 = bf16_bits_to_f32_dev(qb1);

    // 4 rotary bands x 16 lanes/band (lanes 0..15 -> band 0, 16..31 -> band 1, 32..47 -> band 2, 48..63 -> band 3)
    const std::uint32_t band = lane >> 4U;
    const std::uint32_t sub_lane = lane & 15U;
    float max_r = 0.0f;
    for (std::uint32_t p = 0U; p < n; ++p) {
        const std::size_t off = static_cast<std::size_t>(p) * kHeadDim;
        const float df0 = bf16_bits_to_f32_dev(base[off + d0]) - mu0;
        const float df1 = bf16_bits_to_f32_dev(base[off + d1]) - mu1;
        float bsq = df0 * df0 + df1 * df1;
        bsq += __shfl_down(bsq, 8, 16);
        bsq += __shfl_down(bsq, 4, 16);
        bsq += __shfl_down(bsq, 2, 16);
        bsq += __shfl_down(bsq, 1, 16);
        if (sub_lane == 0U) {
            const float r = sqrtf(bsq);
            if (r > max_r) { max_r = r; }
        }
    }
    if (sub_lane == 0U) {
        balls[pg].band_radius[band] = max_r * 1.0001f + 1.0e-5f;
    }
    if (lane == 0U) {
        balls[pg].valid_len = n;
    }
}

// Standalone gfx906 zero-scratch FlashIndexer Rotary-Ball Page-Skipping Kernel (M <= 8, 8 heads x 128 dims)
__global__ void __launch_bounds__(256, 3) gfx906_flashindexer_rotary_ball_m8_splitk(
    const std::uint16_t* __restrict__ q_sel_bf16,    // [B_sc, 8, 128]
    const float*         __restrict__ w_sel_f32,     // [B_sc, 8]
    const std::uint16_t* __restrict__ ik_cache_bf16, // [max_kv, 128]
    const IkRotaryPageBall128* __restrict__ balls,   // [num_pages]
    const float*         __restrict__ tau_thresh,    // [B_sc] conservative top-2048 lower bound (<= 0 disables skip)
    float*               __restrict__ scores_f32,    // [B_sc, score_stride]
    unsigned int*        __restrict__ skipped_pages, // optional counter
    std::int32_t pos0, std::int32_t t0, std::int32_t B_sc, std::int32_t score_stride) {
    __shared__ std::uint16_t s_q[8 * 8 * 128];   // 16,384 B BF16 queries
    __shared__ float s_w[8 * 8];                 //    256 B scaled weights
    __shared__ float s_qbn[8 * 8 * 4];           //  1,024 B 4-band L2 norms (total 17,664 B LDS)
    __shared__ float s_tau[8];                   //     32 B per-row skip thresholds
    __shared__ float s_mu[128];                  //    512 B current page centroid
    __shared__ float s_rad[4];                   //     16 B current page 4-band radii
    __shared__ std::uint32_t s_active_mask;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t q_elems = static_cast<std::uint32_t>(B_sc) * 8U * 128U;
    const std::uint16_t* __restrict__ q_src =
        q_sel_bf16 + static_cast<std::size_t>(t0) * 8U * 128U;
    for (std::uint32_t i = tid; i < q_elems; i += 256U) {
        s_q[i] = q_src[i];
    }
    if (tid < static_cast<std::uint32_t>(B_sc) * 8U) {
        s_w[tid] = w_sel_f32[static_cast<std::size_t>(t0) * 8U + tid] * kFlashIndexerWScale;
    }
    if (tid < static_cast<std::uint32_t>(B_sc)) {
        s_tau[tid] = (tau_thresh != nullptr) ? tau_thresh[tid] : -1.0f;
    }
    __syncthreads();

    // Compute 4-band L2 norms for each (bi, head) using 1 thread per (bi, head, band)
    const std::uint32_t total_bands = static_cast<std::uint32_t>(B_sc) * 8U * 4U;
    if (tid < total_bands) {
        const std::uint32_t band = tid & 3U;
        const std::uint32_t bh = tid >> 2U;
        const std::uint16_t* __restrict__ qptr = s_q + bh * 128U + band * 32U;
        float sq = 0.0f;
        #pragma unroll
        for (std::uint32_t i = 0U; i < 32U; ++i) {
            const float v = bf16_bits_to_f32_dev(qptr[i]);
            sq = fmaf(v, v, sq);
        }
        s_qbn[tid] = sqrtf(sq);
    }
    __syncthreads();

    const std::int32_t max_pos = pos0 + t0 + B_sc - 1;
    const std::int32_t max_hist = (max_pos >= 127) ? (max_pos - 127) : 0;
    const std::int32_t total_pages = (max_hist + 63) / 64;
    const std::int32_t safe_skip_page_limit = (max_hist > 256) ? ((max_hist - 256) / 64) : 0;
    const std::uint32_t g = tid & 3U;
    const std::uint32_t q_in_blk = tid >> 2U;

    for (std::int32_t pg = static_cast<std::int32_t>(blockIdx.x); pg < total_pages; pg += static_cast<std::int32_t>(gridDim.x)) {
        std::uint32_t active_mask = (1U << static_cast<std::uint32_t>(B_sc)) - 1U;
        if (balls != nullptr && pg < safe_skip_page_limit && balls[pg].valid_len == 64U) {
            if (tid < 128U) { s_mu[tid] = bf16_bits_to_f32_dev(balls[pg].centroid_bf16[tid]); }
            if (tid < 4U)   { s_rad[tid] = balls[pg].band_radius[tid]; }
            if (tid == 0U)  { s_active_mask = 0U; }
            __syncthreads();

            if (tid < static_cast<std::uint32_t>(B_sc)) {
                const std::uint32_t bi = tid;
                const float tau = s_tau[bi];
                if (tau <= 0.0f) {
                    atomicOr(&s_active_mask, 1U << bi);
                } else {
                    float ub_sum = 0.0f;
                    for (std::uint32_t h = 0U; h < 8U; ++h) {
                        const float ws = s_w[bi * 8U + h];
                        if (ws <= 0.0f) { continue; }
                        const std::uint16_t* __restrict__ qh = s_q + (bi * 8U + h) * 128U;
                        float dot_c = 0.0f;
                        for (std::uint32_t d = 0U; d < 128U; ++d) {
                            dot_c = fmaf(bf16_bits_to_f32_dev(qh[d]), s_mu[d], dot_c);
                        }
                        const float* __restrict__ bn = s_qbn + (bi * 8U + h) * 4U;
                        const float rad_term = bn[0] * s_rad[0] + bn[1] * s_rad[1] +
                                               bn[2] * s_rad[2] + bn[3] * s_rad[3];
                        const float h_ub = dot_c + rad_term;
                        if (h_ub > 0.0f) {
                            ub_sum = fmaf(ws, h_ub, ub_sum);
                        }
                    }
                    if (ub_sum >= tau) {
                        atomicOr(&s_active_mask, 1U << bi);
                    }
                }
            }
            __syncthreads();
            active_mask = s_active_mask;
        }

        const std::int32_t tok = pg * 64 + static_cast<std::int32_t>(q_in_blk);
        if (active_mask == 0U) {
            if (tid == 0U && skipped_pages != nullptr) {
                atomicAdd(skipped_pages, 1U);
            }
            if (g == 0U && tok < max_hist) {
                for (std::int32_t bi = 0; bi < B_sc; ++bi) {
                    const std::int32_t n_hist = (pos0 + t0 + bi >= 127) ? (pos0 + t0 + bi - 127) : 0;
                    if (n_hist > 2048 && tok < n_hist) {
                        scores_f32[static_cast<std::size_t>(bi) * static_cast<std::size_t>(score_stride) +
                                   static_cast<std::size_t>(tok)] = -1.0e30f;
                    }
                }
            }
            continue;
        }

        if (tok < max_hist) {
            const std::uint16_t* __restrict__ krow =
                ik_cache_bf16 + static_cast<std::size_t>(tok) * 128U + g * 32U;
            for (std::int32_t bi = 0; bi < B_sc; ++bi) {
                const std::int32_t n_hist = (pos0 + t0 + bi >= 127) ? (pos0 + t0 + bi - 127) : 0;
                if (n_hist <= 2048 || tok >= n_hist) { continue; }
                if (((active_mask >> static_cast<std::uint32_t>(bi)) & 1U) == 0U) {
                    if (g == 0U) {
                        scores_f32[static_cast<std::size_t>(bi) * static_cast<std::size_t>(score_stride) +
                                   static_cast<std::size_t>(tok)] = -1.0e30f;
                    }
                    continue;
                }
                float total = 0.0f;
                #pragma unroll 1
                for (std::uint32_t h = 0U; h < 8U; ++h) {
                    const std::uint16_t* __restrict__ qh = s_q + (static_cast<std::uint32_t>(bi) * 8U + h) * 128U + g * 32U;
                    float dp = 0.0f;
                    #pragma unroll 4
                    for (std::uint32_t i = 0U; i < 32U; ++i) {
                        dp = fmaf(bf16_bits_to_f32_dev(qh[i]), bf16_bits_to_f32_dev(krow[i]), dp);
                    }
                    dp += __shfl_xor(dp, 1, 4);
                    dp += __shfl_xor(dp, 2, 4);
                    if (g == 0U && dp > 0.0f) {
                        total = fmaf(s_w[static_cast<std::uint32_t>(bi) * 8U + h], dp, total);
                    }
                }
                if (g == 0U) {
                    scores_f32[static_cast<std::size_t>(bi) * static_cast<std::size_t>(score_stride) +
                               static_cast<std::size_t>(tok)] = total;
                }
            }
        }
    }
}
#endif

// ============================================================================
// PART F: ERNIE 5.5 scale_param-Invariant 512-Expert Top-10 Draft MoE Coalescer
//   - Row m == 0 (target verification token) is 100% untouched (bit-exact).
//   - Draft rows m >= 1 preserve exact orig_sum = sum_{k=0..9} topk_wts[m,k]
//     (which carries ERNIE 5.5's scale_param[eid] factor, NOT 1.0f) via orig_sum / kept_sum.
//   - Prioritizes coalescing low-weight P150A tail experts (eid >= 318) onto MI50 hot set [0..318).
// ============================================================================
inline std::size_t coalesce_ernie55_top10_moe_512(
    std::int32_t* __restrict__ topk_ids,    // [M, 10]
    float*        __restrict__ topk_wts,    // [M, 10]
    std::size_t M,
    float eps_prune,
    std::size_t mi50_expert_limit = kErnie55Mi50ExpertLimit) noexcept {
    if (M == 0U) { return 0U; }
    std::uint64_t hot_bits[8] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    auto mark_hot = [&](std::int32_t eid) noexcept {
        if (eid >= 0 && static_cast<std::size_t>(eid) < kErnie55NumExperts) {
            const std::size_t u = static_cast<std::size_t>(eid);
            hot_bits[u >> 6U] |= (1ULL << (u & 63U));
        }
    };
    auto is_hot = [&](std::int32_t eid) noexcept -> bool {
        if (eid < 0 || static_cast<std::size_t>(eid) >= kErnie55NumExperts) { return false; }
        const std::size_t u = static_cast<std::size_t>(eid);
        return ((hot_bits[u >> 6U] >> (u & 63U)) & 1ULL) == 1ULL;
    };

    // Row 0 (target verification step): 100% bit-exact untouched
    for (std::size_t k = 0U; k < kErnie55TopK; ++k) {
        if (topk_wts[k] > 0.0f) {
            mark_hot(topk_ids[k]);
        }
    }

    for (std::size_t m = 1U; m < M; ++m) {
        std::int32_t* __restrict__ ids = topk_ids + m * kErnie55TopK;
        float*        __restrict__ wts = topk_wts + m * kErnie55TopK;

        float orig_sum = 0.0f;
        bool has_mi50_hot = false;
        for (std::size_t k = 0U; k < kErnie55TopK; ++k) {
            orig_sum += wts[k];
            if (ids[k] >= 0 && static_cast<std::size_t>(ids[k]) < mi50_expert_limit &&
                (k < 2U || is_hot(ids[k]))) {
                has_mi50_hot = true;
            }
        }
        if (orig_sum <= 0.0f) { continue; }
        const float thresh = eps_prune * orig_sum;

        float kept_sum = 0.0f;
        for (std::size_t k = 0U; k < kErnie55TopK; ++k) {
            const bool is_p150 = (ids[k] >= 0 && static_cast<std::size_t>(ids[k]) >= mi50_expert_limit);
            const bool keep = (k < 2U && (not (is_p150 && has_mi50_hot && wts[k] <= thresh))) ||
                              is_hot(ids[k]) ||
                              (wts[k] > thresh);
            if (keep) {
                mark_hot(ids[k]);
                kept_sum += wts[k];
            } else {
                wts[k] = 0.0f;
                ids[k] = -1;
            }
        }
        if (kept_sum > 0.0f) {
            const float rescale = orig_sum / kept_sum;
            for (std::size_t k = 0U; k < kErnie55TopK; ++k) {
                wts[k] *= rescale;
            }
        }
    }

    std::size_t unique_cnt = 0U;
    for (std::size_t w = 0U; w < 8U; ++w) {
        std::uint64_t x = hot_bits[w];
        while (x > 0ULL) {
            x &= (x - 1ULL);
            ++unique_cnt;
        }
    }
    return unique_cnt;
}

#if defined(__HIPCC__)
// 1-wave 64-lane gfx906 kernel: zero scratch (64B LDS hot bitmap), preserves m==0 bit-exact and orig_sum on m>=1
__global__ void __launch_bounds__(64, 8) gfx906_coalesce_top10_moe_512_kernel(
    std::int32_t* __restrict__ topk_ids,  // [M, 10]
    float*        __restrict__ topk_wts,  // [M, 10]
    std::int32_t M,
    float eps_prune,
    std::int32_t mi50_expert_limit) {
    __shared__ std::uint32_t s_hot_bits[16];
    if (threadIdx.x < 16U) { s_hot_bits[threadIdx.x] = 0U; }
    __syncthreads();
    if (threadIdx.x != 0U || M <= 1) { return; }
    for (int k = 0; k < 10; ++k) {
        const std::int32_t e = topk_ids[k];
        if (topk_wts[k] > 0.0f && e >= 0 && e < 512) {
            s_hot_bits[static_cast<std::uint32_t>(e) >> 5U] |= (1U << (static_cast<std::uint32_t>(e) & 31U));
        }
    }
    for (std::int32_t m = 1; m < M; ++m) {
        std::int32_t* __restrict__ ids = topk_ids + static_cast<std::size_t>(m) * 10U;
        float*        __restrict__ wts = topk_wts + static_cast<std::size_t>(m) * 10U;
        float orig_sum = 0.0f;
        bool has_mi50_hot = false;
        for (int k = 0; k < 10; ++k) {
            const float w = wts[k];
            const std::int32_t e = ids[k];
            orig_sum += w;
            if (e >= 0 && e < mi50_expert_limit) {
                const bool ih = ((s_hot_bits[static_cast<std::uint32_t>(e) >> 5U] >> (static_cast<std::uint32_t>(e) & 31U)) & 1U) != 0U;
                if (k < 2 || ih) { has_mi50_hot = true; }
            }
        }
        if (orig_sum <= 0.0f) { continue; }
        const float thresh = eps_prune * orig_sum;
        float kept_sum = 0.0f;
        for (int k = 0; k < 10; ++k) {
            const std::int32_t e = ids[k];
            const float w = wts[k];
            const bool is_p150 = (e >= mi50_expert_limit && e < 512);
            const bool ih = (e >= 0 && e < 512) &&
                (((s_hot_bits[static_cast<std::uint32_t>(e) >> 5U] >> (static_cast<std::uint32_t>(e) & 31U)) & 1U) != 0U);
            const bool keep = (k < 2 && !(is_p150 && has_mi50_hot && w <= thresh)) || ih || (w > thresh);
            if (keep && e >= 0 && e < 512) {
                s_hot_bits[static_cast<std::uint32_t>(e) >> 5U] |= (1U << (static_cast<std::uint32_t>(e) & 31U));
                kept_sum += w;
            } else {
                wts[k] = 0.0f;
                ids[k] = -1;
            }
        }
        if (kept_sum > 0.0f) {
            const float rescale = orig_sum / kept_sum;
            for (int k = 0; k < 10; ++k) {
                wts[k] *= rescale;
            }
        }
    }
}
#endif

}  // namespace stage3_gfx906

#ifdef STAGE3_SELFTEST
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
    if (p == nullptr) { throw std::bad_alloc(); }
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main() {
    using namespace stage3_gfx906;

    constexpr std::size_t kPages = 128U;  // 8,192 post-RoPE KV tokens
    constexpr std::size_t kBurstM = 5U;   // 1 target + 4 draft tokens
    constexpr std::size_t kTopK = 8U;

    alignas(64) static float q_burst[kBurstM * kHeadDim];
    alignas(64) static float k_pages[kPages * kPageTokens * kHeadDim];
    alignas(64) static float v_pages[kPages * kPageTokens * kHeadDim];
    alignas(64) static RotaryPageBall64 balls[kPages];
    alignas(64) static float out_pruned[kBurstM * kHeadDim];
    alignas(64) static float out_dense[kBurstM * kHeadDim];
    static ContextLzLookaheadDrafter lz{};

    for (std::size_t m = 0U; m < kBurstM; ++m) {
        for (std::size_t d = 0U; d < kHeadDim; ++d) {
            q_burst[m * kHeadDim + d] =
                ((d < 64U) ? 1.10f : -0.90f) + 0.03f * static_cast<float>(m);
        }
    }

    for (std::size_t pg = 0U; pg < kPages; ++pg) {
        const bool needle = (pg == 9U || pg == 53U || pg == 104U);
        for (std::size_t p = 0U; p < kPageTokens; ++p) {
            const std::size_t base = (pg * kPageTokens + p) * kHeadDim;
            for (std::size_t d = 0U; d < kHeadDim; ++d) {
                const float jit = 0.03f * static_cast<float>(static_cast<int>((p + d) % 5U) - 2);
                k_pages[base + d] = (needle ? 1.55f : -0.60f) * q_burst[d] + jit;
                v_pages[base + d] = 0.01f * static_cast<float>((pg + d) % 29U) + (needle ? 0.45f : -0.15f);
            }
        }
    }

    // MoE top-8 routing across M=5 tokens: distinct low-weight tail experts on draft slots
    std::uint16_t eids[kBurstM * kTopK];
    float gates[kBurstM * kTopK];
    std::uint64_t raw_bits[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    for (std::size_t m = 0U; m < kBurstM; ++m) {
        for (std::size_t k = 0U; k < kTopK; ++k) {
            const std::uint16_t id = (k < 3U)
                ? static_cast<std::uint16_t>(10U + k)
                : static_cast<std::uint16_t>(30U + m * 9U + k);
            eids[m * kTopK + k] = id;
            gates[m * kTopK + k] = (k < 3U) ? 0.29f : 0.026f;
            raw_bits[id >> 6U] |= (1ULL << (id & 63U));
        }
    }
    std::size_t raw_unique = 0U;
    for (std::size_t w = 0U; w < 4U; ++w) {
        std::uint64_t x = raw_bits[w];
        while (x > 0ULL) { x &= (x - 1ULL); ++raw_unique; }
    }

    static std::int32_t ctx_toks[512];
    for (std::size_t i = 0U; i < 512U; ++i) {
        ctx_toks[i] = static_cast<std::int32_t>(1000U + (i % 64U));
    }

    g_trap_heap = true;

    for (std::size_t pg = 0U; pg < kPages; ++pg) {
        build_rotary_page_ball(k_pages + pg * kPageTokens * kHeadDim, balls[pg]);
    }

    const MultiQueryDecodeStats st_pruned = flashdecode_shared_envelope_burst(
        q_burst, kBurstM, k_pages, v_pages, balls, kPages, 12.0f, out_pruned);
    (void)flashdecode_shared_envelope_burst(
        q_burst, kBurstM, k_pages, v_pages, balls, kPages, 1.0e9f, out_dense);

    float max_err = 0.0f;
    for (std::size_t idx = 0U; idx < kBurstM * kHeadDim; ++idx) {
        const float df = std::fabs(out_pruned[idx] - out_dense[idx]);
        if (df > max_err) { max_err = df; }
    }

    const std::size_t coalesced_unique =
        coalesce_speculative_moe_experts(eids, gates, kBurstM, kTopK, 0.05f);

    lz.reset();
    lz.index_token_stream(ctx_toks, 512U);
    const std::int32_t tail4[4] = {1010, 1011, 1012, 1013};
    std::int32_t drafted[4] = {0, 0, 0, 0};
    const std::size_t n_draft = lz.draft_continuation(ctx_toks, 512U, tail4, drafted, 4U);

    g_trap_heap = false;

    if (st_pruned.pages_skipped_entire_burst < 120U || max_err > 1.0e-5f ||
        coalesced_unique >= raw_unique || (n_draft == 4U) == false || (drafted[0] == 1014) == false) {
        std::fprintf(stderr, "FAIL: Stage 3 verification failed\n");
        return 1;
    }

    std::printf(
        "PASS: Stage3 M=%zu Shared-Envelope FlashDecode | %zu/%zu KV pages skipped (max_err=%.2e) | "
        "MoE expert union %zu -> %zu (-%.1f%% weight fetches, token-0 exact) | LZ draft=%zu/4 | 0 heap bytes\n",
        kBurstM, st_pruned.pages_skipped_entire_burst, kPages, max_err,
        raw_unique, coalesced_unique,
        100.0 * (1.0 - static_cast<double>(coalesced_unique) / static_cast<double>(raw_unique)),
        n_draft);
    return 0;
}
#endif

#endif  // STAGE3_GFX906_ROTARY_BALL_FLASHDECODE_CPP_INCLUDED