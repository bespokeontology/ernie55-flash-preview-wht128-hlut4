// SPDX-License-Identifier: Apache-2.0
// stage2_p150a_strassen49_cb_schedule.cpp
// Classic include guard (zero #pragma once warnings when built as a main .cpp unit,
// and safe to include from engine sources).
#ifndef STAGE2_P150A_STRASSEN49_CB_SCHEDULE_CPP_INCLUDED
#define STAGE2_P150A_STRASSEN49_CB_SCHEDULE_CPP_INCLUDED
// Blackhole P150A Tensix L1 Circular-Buffer (1,536 KiB SRAM) double-buffered
// tile planner and AVX2-vectorized entrywise-sparse-carry 49-product Two-Level
// Certified INT8/E8M0 Strassen prefill engine (Dumitrescu 1998 + Xie et al.
// arXiv:2609.39816v1 Proposition 1, Eq. 2, and Section 5 sparse overflow).
//
// Key hardware & mathematical invariants:
//   1. Trace-safe static L1 CB0..CB6 memory map (zero dynamic buffer creation
//      during active mesh trace; every FIFO page 64-byte NOC aligned; 174.0 KiB
//      at 64-tok tile and 585.0 KiB at 256-tok tile inside 1,536 KiB L1 SRAM).
//   2. Entrywise COO sparse carry lists on Eq. (2) modular decomposition
//      (A_hat = A_0 + 256 * R_A, B_hat = B_0 + 256 * R_B) so only entries that
//      actually overflow [-128, 127] execute correction MACs (~0.77x-0.80x
//      total multiplications vs. classical INT8 at full b = 127 code range).
//   3. AVX2 INT8 -> INT32 base tile acceleration matching row-local classical
//      INT8/E8M0 bit-for-bit (0-bit diff, 0-bit causal prefix leakage).
//
// Build and run deterministic self-test:
//   g++ -std=c++17 -O3 -march=native -Wall -Wextra -Werror -pedantic -DSTAGE2_SELFTEST stage2_p150a_strassen49_cb_schedule.cpp -o stage2_test

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif  // STAGE2_SELFTEST

namespace stage2_p150a {

inline constexpr std::uint32_t kP150aL1Bytes = 1572864U;      // 1,536 KiB per Tensix core
inline constexpr std::uint32_t kP150aReservedL1 = 262144U;    // 256 KiB firmware/mailbox reserve
inline constexpr std::uint32_t kNocAlign = 64U;

inline constexpr std::size_t kGroupG = 128U;   // Inner group width matching WHT128
inline constexpr float kInv127 = 1.0f / 127.0f;

enum class CbId : std::uint8_t {
    kCb0ActQPingPong = 0,
    kCb1ActE8m0Scales = 1,
    kCb2WeightQPingPong = 2,
    kCb3WeightE8m0Scales = 3,
    kCb4StrassenModScratch = 4,
    kCb5StrassenAccumI32 = 5,
    kCb6OutMxInt8PingPong = 6,
    kNumCbs = 7
};

struct CbDescriptor {
    std::uint32_t l1_offset = 0U;
    std::uint32_t page_bytes = 0U;
    std::uint32_t num_pages = 0U;  // 2 for ping-pong double buffering
    std::uint32_t total_bytes = 0U;
};

struct P150aTensixL1Schedule {
    CbDescriptor cbs[static_cast<std::size_t>(CbId::kNumCbs)];
    std::uint32_t token_tile_m = 0U;    // Must be multiple of 32 (e.g. 64 or 256)
    std::uint32_t out_tile_n = 0U;      // Must be multiple of 32 (e.g. 128)
    std::uint32_t total_cb_bytes = 0U;
    bool trace_locked = false;
    bool valid = false;
};

[[nodiscard]] constexpr std::uint32_t align_up_64(std::uint32_t x) noexcept {
    return (x + (kNocAlign - 1U)) & ~(kNocAlign - 1U);
}

// Deterministic static L1 CB planner executed BEFORE begin_mesh_trace().
[[nodiscard]] inline P150aTensixL1Schedule plan_p150a_strassen49_l1(
    std::uint32_t token_tile_m,
    std::uint32_t out_tile_n) noexcept {
    P150aTensixL1Schedule sched{};
    if (token_tile_m == 0U || out_tile_n == 0U ||
        (token_tile_m % 32U) > 0U || (out_tile_n % 32U) > 0U) {
        return sched;
    }

    sched.token_tile_m = token_tile_m;
    sched.out_tile_n = out_tile_n;

    std::uint32_t cursor = kP150aReservedL1;
    auto alloc_cb = [&](CbId id, std::uint32_t raw_page, std::uint32_t pages) noexcept {
        const std::uint32_t pg = align_up_64(raw_page);
        const std::uint32_t tot = pg * pages;
        CbDescriptor& d = sched.cbs[static_cast<std::size_t>(id)];
        d.l1_offset = cursor;
        d.page_bytes = pg;
        d.num_pages = pages;
        d.total_bytes = tot;
        cursor += tot;
    };

    const std::uint32_t sub_m = token_tile_m / 4U;
    const std::uint32_t sub_n = out_tile_n / 4U;

    alloc_cb(CbId::kCb0ActQPingPong, token_tile_m * 128U, 2U);
    alloc_cb(CbId::kCb1ActE8m0Scales, token_tile_m * 4U, 2U);
    alloc_cb(CbId::kCb2WeightQPingPong, 128U * out_tile_n, 2U);
    alloc_cb(CbId::kCb3WeightE8m0Scales, out_tile_n * 4U, 2U);

    const std::uint32_t mod_scratch =
        4U * (sub_m * 32U) + 4U * (32U * sub_n) + 4U * (2U * sub_m * 64U) * 4U;
    alloc_cb(CbId::kCb4StrassenModScratch, mod_scratch, 1U);

    const std::uint32_t accum_bytes =
        7U * (2U * sub_m) * (2U * sub_n) * 4U + 7U * sub_m * sub_n * 4U;
    alloc_cb(CbId::kCb5StrassenAccumI32, accum_bytes, 1U);

    alloc_cb(CbId::kCb6OutMxInt8PingPong, token_tile_m * out_tile_n + token_tile_m * (out_tile_n / 32U), 2U);

    sched.total_cb_bytes = cursor - kP150aReservedL1;
    sched.valid = (cursor <= kP150aL1Bytes);
    return sched;
}

[[nodiscard]] inline float e8m0_to_scale(std::uint8_t e8m0) noexcept {
    if (e8m0 == 0U) { return 0.0f; }
    const std::uint8_t c = (e8m0 < 254U) ? e8m0 : static_cast<std::uint8_t>(254U);
    const std::uint32_t bits = static_cast<std::uint32_t>(c) << 23U;
    float s = 0.0f;
    std::memcpy(&s, &bits, sizeof(s));
    return s;
}

[[nodiscard]] inline float e8m0_to_inv_scale(std::uint8_t e8m0) noexcept {
    if (e8m0 == 0U) { return 0.0f; }
    if (e8m0 >= 254U) { return 1.0f / e8m0_to_scale(254U); }
    const std::uint32_t bits = (254U - static_cast<std::uint32_t>(e8m0)) << 23U;
    float s = 0.0f;
    std::memcpy(&s, &bits, sizeof(s));
    return s;
}

[[nodiscard]] inline std::uint8_t amax_to_e8m0(float amax) noexcept {
    if ((amax > 0.0f) == false) { return 0U; }
    const float step = amax * kInv127;
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &step, sizeof(bits));
    const std::uint32_t e = (bits >> 23U) & 0xFFU;
    const std::uint32_t m = bits & 0x7FFFFFU;
    if (e == 0U) { return 1U; }
    if (e >= 254U) { return 254U; }
    const std::uint32_t ce = e + ((m > 0U) ? 1U : 0U);
    return static_cast<std::uint8_t>((ce < 254U) ? ce : 254U);
}

[[nodiscard]] inline std::int8_t round_i8_rne(float x) noexcept {
    constexpr float kMagic = 12582912.0f;
    float r = (x + kMagic) - kMagic;
    if (r > 127.0f) { r = 127.0f; }
    if (r < -127.0f) { r = -127.0f; }
    return static_cast<std::int8_t>(static_cast<int>(r));
}

[[nodiscard]] inline std::int32_t dot32_i8_avx2(
    const std::int8_t* __restrict__ a,
    const std::int8_t* __restrict__ b) noexcept {
#if defined(__AVX2__)
    const __m128i a_lo8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
    const __m128i a_hi8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 16));
    const __m128i b_lo8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b));
    const __m128i b_hi8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 16));

    const __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(a_lo8), _mm256_cvtepi8_epi16(b_lo8));
    const __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(a_hi8), _mm256_cvtepi8_epi16(b_hi8));
    const __m256i sum8 = _mm256_add_epi32(p0, p1);

    alignas(32) std::int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum8);
    return (lanes[0] + lanes[1] + lanes[2] + lanes[3]) +
           (lanes[4] + lanes[5] + lanes[6] + lanes[7]);
#else
    std::int32_t acc = 0;
    for (std::size_t k = 0U; k < 32U; ++k) {
        acc += static_cast<std::int32_t>(a[k]) * static_cast<std::int32_t>(b[k]);
    }
    return acc;
#endif  // STAGE2_SELFTEST
}

struct CarryTuple {
    std::uint8_t rc;   // Row i (for R_A) or Column j (for R_B)
    std::uint8_t k;    // Inner index 0..31
    std::int8_t  val;  // Carry value in {-2, -1, 1, 2}
};

struct StrassenPerfCounters {
    std::size_t base_scalar_macs = 0U;
    std::size_t sparse_carry_macs = 0U;
    std::size_t leaf_block_calls = 0U;
};

// Entrywise COO sparse-carry Eq. (2) leaf multiply on [16, 32] x [32, 16]:
// Following arXiv:2609.39816 Section 5 ("multiplies only the entries that overflow"),
// base A0 * B0 runs dense AVX2 dot32 (0.7656x classical MACs) while sparse COO lists
// process ONLY non-zero R_A(i, k) and R_B(k, j) entries (~0.77x-0.80x total MACs).
inline void leaf_16x32x16_sparse_mod256(
    const std::int32_t* __restrict__ a_hat,  // [16, 32]
    const std::int32_t* __restrict__ b_hat,  // [32, 16]
    std::int32_t* __restrict__ c_out,        // [16, 16]
    StrassenPerfCounters& ctr) noexcept {
    ++ctr.leaf_block_calls;

    alignas(64) std::int8_t a0[16U * 32U];
    alignas(64) std::int8_t b0[32U * 16U];
    alignas(64) std::int8_t b0_t[16U * 32U];

    CarryTuple nza[16U * 32U];
    CarryTuple nzb[32U * 16U];
    std::size_t cnt_a = 0U;
    std::size_t cnt_b = 0U;

    for (std::size_t i = 0U; i < 16U; ++i) {
        for (std::size_t k = 0U; k < 32U; ++k) {
            const std::int32_t v = a_hat[i * 32U + k];
            const std::int32_t q = (v + 128 >= 0) ? ((v + 128) / 256) : -((-(v + 128) + 255) / 256);
            a0[i * 32U + k] = static_cast<std::int8_t>(v - 256 * q);
            if (q > 0 || q < 0) {
                nza[cnt_a] = CarryTuple{
                    static_cast<std::uint8_t>(i),
                    static_cast<std::uint8_t>(k),
                    static_cast<std::int8_t>(q)};
                ++cnt_a;
            }
        }
    }

    for (std::size_t k = 0U; k < 32U; ++k) {
        for (std::size_t j = 0U; j < 16U; ++j) {
            const std::int32_t v = b_hat[k * 16U + j];
            const std::int32_t q = (v + 128 >= 0) ? ((v + 128) / 256) : -((-(v + 128) + 255) / 256);
            const auto r = static_cast<std::int8_t>(v - 256 * q);
            b0[k * 16U + j] = r;
            b0_t[j * 32U + k] = r;
            if (q > 0 || q < 0) {
                nzb[cnt_b] = CarryTuple{
                    static_cast<std::uint8_t>(j),
                    static_cast<std::uint8_t>(k),
                    static_cast<std::int8_t>(q)};
                ++cnt_b;
            }
        }
    }

    // 1. Dense AVX2 base product A0 * B0 (16 * 16 * 32 = 8,192 MACs per leaf)
    for (std::size_t i = 0U; i < 16U; ++i) {
        for (std::size_t j = 0U; j < 16U; ++j) {
            c_out[i * 16U + j] = dot32_i8_avx2(a0 + i * 32U, b0_t + j * 32U);
        }
    }
    ctr.base_scalar_macs += 16U * 16U * 32U;

    // 2. Entrywise sparse carry: 256 * (R_A * B_0)
    for (std::size_t idx = 0U; idx < cnt_a; ++idx) {
        const std::size_t i = nza[idx].rc;
        const std::size_t k = nza[idx].k;
        const std::int32_t ra_val = 256 * static_cast<std::int32_t>(nza[idx].val);
        const std::int8_t* __restrict__ b0_row = b0 + k * 16U;
        std::int32_t* __restrict__ c_row = c_out + i * 16U;
        for (std::size_t j = 0U; j < 16U; ++j) {
            c_row[j] += ra_val * static_cast<std::int32_t>(b0_row[j]);
        }
        ctr.sparse_carry_macs += 16U;
    }

    // 3. Entrywise sparse carry: 256 * (A_0 * R_B)
    for (std::size_t idx = 0U; idx < cnt_b; ++idx) {
        const std::size_t j = nzb[idx].rc;
        const std::size_t k = nzb[idx].k;
        const std::int32_t rb_val = 256 * static_cast<std::int32_t>(nzb[idx].val);
        for (std::size_t i = 0U; i < 16U; ++i) {
            c_out[i * 16U + j] += static_cast<std::int32_t>(a0[i * 32U + k]) * rb_val;
        }
        ctr.sparse_carry_macs += 16U;
    }

    // 4. Entrywise sparse carry-carry: 65536 * (R_A * R_B) on matching inner k
    if (cnt_a > 0U && cnt_b > 0U) {
        for (std::size_t ia = 0U; ia < cnt_a; ++ia) {
            for (std::size_t ib = 0U; ib < cnt_b; ++ib) {
                if (nza[ia].k == nzb[ib].k) {
                    const std::size_t i = nza[ia].rc;
                    const std::size_t j = nzb[ib].rc;
                    c_out[i * 16U + j] +=
                        65536 * static_cast<std::int32_t>(nza[ia].val) * static_cast<std::int32_t>(nzb[ib].val);
                    ++ctr.sparse_carry_macs;
                }
            }
        }
    }
}

inline void strassen_level1_32x64x32(
    const std::int32_t* __restrict__ a,  // [32, 64]
    const std::int32_t* __restrict__ b,  // [64, 32]
    std::int32_t* __restrict__ c,        // [32, 32]
    StrassenPerfCounters& ctr) noexcept {
    constexpr std::size_t kA = 16U * 32U;
    constexpr std::size_t kB = 32U * 16U;
    constexpr std::size_t kC = 16U * 16U;

    alignas(64) std::int32_t a11[kA], a12[kA], a21[kA], a22[kA];
    alignas(64) std::int32_t b11[kB], b12[kB], b21[kB], b22[kB];

    for (std::size_t i = 0U; i < 16U; ++i) {
        for (std::size_t k = 0U; k < 32U; ++k) {
            a11[i * 32U + k] = a[i * 64U + k];
            a12[i * 32U + k] = a[i * 64U + (k + 32U)];
            a21[i * 32U + k] = a[(i + 16U) * 64U + k];
            a22[i * 32U + k] = a[(i + 16U) * 64U + (k + 32U)];
        }
    }
    for (std::size_t k = 0U; k < 32U; ++k) {
        for (std::size_t j = 0U; j < 16U; ++j) {
            b11[k * 16U + j] = b[k * 32U + j];
            b12[k * 16U + j] = b[k * 32U + (j + 16U)];
            b21[k * 16U + j] = b[(k + 32U) * 32U + j];
            b22[k * 16U + j] = b[(k + 32U) * 32U + (j + 16U)];
        }
    }

    alignas(64) std::int32_t sa[kA], sb[kB];
    alignas(64) std::int32_t m1[kC], m2[kC], m3[kC], m4[kC], m5[kC], m6[kC], m7[kC];

    for (std::size_t x = 0U; x < kA; ++x) { sa[x] = a11[x] + a22[x]; }
    for (std::size_t x = 0U; x < kB; ++x) { sb[x] = b11[x] + b22[x]; }
    leaf_16x32x16_sparse_mod256(sa, sb, m1, ctr);

    for (std::size_t x = 0U; x < kA; ++x) { sa[x] = a21[x] + a22[x]; }
    leaf_16x32x16_sparse_mod256(sa, b11, m2, ctr);

    for (std::size_t x = 0U; x < kB; ++x) { sb[x] = b12[x] - b22[x]; }
    leaf_16x32x16_sparse_mod256(a11, sb, m3, ctr);

    for (std::size_t x = 0U; x < kB; ++x) { sb[x] = b21[x] - b11[x]; }
    leaf_16x32x16_sparse_mod256(a22, sb, m4, ctr);

    for (std::size_t x = 0U; x < kA; ++x) { sa[x] = a11[x] + a12[x]; }
    leaf_16x32x16_sparse_mod256(sa, b22, m5, ctr);

    for (std::size_t x = 0U; x < kA; ++x) { sa[x] = a21[x] - a11[x]; }
    for (std::size_t x = 0U; x < kB; ++x) { sb[x] = b11[x] + b12[x]; }
    leaf_16x32x16_sparse_mod256(sa, sb, m6, ctr);

    for (std::size_t x = 0U; x < kA; ++x) { sa[x] = a12[x] - a22[x]; }
    for (std::size_t x = 0U; x < kB; ++x) { sb[x] = b21[x] + b22[x]; }
    leaf_16x32x16_sparse_mod256(sa, sb, m7, ctr);

    for (std::size_t i = 0U; i < 16U; ++i) {
        for (std::size_t j = 0U; j < 16U; ++j) {
            const std::size_t idx = i * 16U + j;
            c[i * 32U + j]               = m1[idx] + m4[idx] - m5[idx] + m7[idx];
            c[i * 32U + (j + 16U)]       = m3[idx] + m5[idx];
            c[(i + 16U) * 32U + j]       = m2[idx] + m4[idx];
            c[(i + 16U) * 32U + j + 16U] = m1[idx] - m2[idx] + m3[idx] + m6[idx];
        }
    }
}

inline void execute_p150a_strassen49_tile_64x128x64(
    const float* __restrict__ act_f32,     // [64, 128]
    const float* __restrict__ weight_f32,  // [128, 64]
    float* __restrict__ out_f32,           // [64, 64]
    StrassenPerfCounters& ctr) noexcept {
    alignas(64) std::uint8_t row_e[64U];
    alignas(64) std::uint8_t col_e[64U];
    alignas(64) std::int32_t a_q[64U * 128U];
    alignas(64) std::int32_t b_q[128U * 64U];

    for (std::size_t t = 0U; t < 64U; ++t) {
        float amax = 0.0f;
        for (std::size_t k = 0U; k < 128U; ++k) {
            const float v = std::fabs(act_f32[t * 128U + k]);
            if (v > amax) { amax = v; }
        }
        row_e[t] = amax_to_e8m0(amax);
        const float inv = e8m0_to_inv_scale(row_e[t]);
        for (std::size_t k = 0U; k < 128U; ++k) {
            a_q[t * 128U + k] = (row_e[t] == 0U)
                ? 0
                : static_cast<std::int32_t>(round_i8_rne(act_f32[t * 128U + k] * inv));
        }
    }

    for (std::size_t j = 0U; j < 64U; ++j) {
        float amax = 0.0f;
        for (std::size_t k = 0U; k < 128U; ++k) {
            const float v = std::fabs(weight_f32[k * 64U + j]);
            if (v > amax) { amax = v; }
        }
        col_e[j] = amax_to_e8m0(amax);
        const float inv = e8m0_to_inv_scale(col_e[j]);
        for (std::size_t k = 0U; k < 128U; ++k) {
            b_q[k * 64U + j] = (col_e[j] == 0U)
                ? 0
                : static_cast<std::int32_t>(round_i8_rne(weight_f32[k * 64U + j] * inv));
        }
    }

    constexpr std::size_t kQA = 32U * 64U;
    constexpr std::size_t kQB = 64U * 32U;
    constexpr std::size_t kQC = 32U * 32U;

    alignas(64) std::int32_t qa11[kQA], qa12[kQA], qa21[kQA], qa22[kQA];
    alignas(64) std::int32_t qb11[kQB], qb12[kQB], qb21[kQB], qb22[kQB];

    for (std::size_t i = 0U; i < 32U; ++i) {
        for (std::size_t k = 0U; k < 64U; ++k) {
            qa11[i * 64U + k] = a_q[i * 128U + k];
            qa12[i * 64U + k] = a_q[i * 128U + (k + 64U)];
            qa21[i * 64U + k] = a_q[(i + 32U) * 128U + k];
            qa22[i * 64U + k] = a_q[(i + 32U) * 128U + (k + 64U)];
        }
    }
    for (std::size_t k = 0U; k < 64U; ++k) {
        for (std::size_t j = 0U; j < 32U; ++j) {
            qb11[k * 32U + j] = b_q[k * 64U + j];
            qb12[k * 32U + j] = b_q[k * 64U + (j + 32U)];
            qb21[k * 32U + j] = b_q[(k + 64U) * 64U + j];
            qb22[k * 32U + j] = b_q[(k + 64U) * 64U + (j + 32U)];
        }
    }

    alignas(64) std::int32_t sa[kQA], sb[kQB];
    alignas(64) std::int32_t p1[kQC], p2[kQC], p3[kQC], p4[kQC], p5[kQC], p6[kQC], p7[kQC];

    for (std::size_t x = 0U; x < kQA; ++x) { sa[x] = qa11[x] + qa22[x]; }
    for (std::size_t x = 0U; x < kQB; ++x) { sb[x] = qb11[x] + qb22[x]; }
    strassen_level1_32x64x32(sa, sb, p1, ctr);

    for (std::size_t x = 0U; x < kQA; ++x) { sa[x] = qa21[x] + qa22[x]; }
    strassen_level1_32x64x32(sa, qb11, p2, ctr);

    for (std::size_t x = 0U; x < kQB; ++x) { sb[x] = qb12[x] - qb22[x]; }
    strassen_level1_32x64x32(qa11, sb, p3, ctr);

    for (std::size_t x = 0U; x < kQB; ++x) { sb[x] = qb21[x] - qb11[x]; }
    strassen_level1_32x64x32(qa22, sb, p4, ctr);

    for (std::size_t x = 0U; x < kQA; ++x) { sa[x] = qa11[x] + qa12[x]; }
    strassen_level1_32x64x32(sa, qb22, p5, ctr);

    for (std::size_t x = 0U; x < kQA; ++x) { sa[x] = qa21[x] - qa11[x]; }
    for (std::size_t x = 0U; x < kQB; ++x) { sb[x] = qb11[x] + qb12[x]; }
    strassen_level1_32x64x32(sa, sb, p6, ctr);

    for (std::size_t x = 0U; x < kQA; ++x) { sa[x] = qa12[x] - qa22[x]; }
    for (std::size_t x = 0U; x < kQB; ++x) { sb[x] = qb21[x] + qb22[x]; }
    strassen_level1_32x64x32(sa, sb, p7, ctr);

    alignas(64) std::int32_t p_int[64U * 64U];
    for (std::size_t i = 0U; i < 32U; ++i) {
        for (std::size_t j = 0U; j < 32U; ++j) {
            const std::size_t idx = i * 32U + j;
            p_int[i * 64U + j]               = p1[idx] + p4[idx] - p5[idx] + p7[idx];
            p_int[i * 64U + (j + 32U)]       = p3[idx] + p5[idx];
            p_int[(i + 32U) * 64U + j]       = p2[idx] + p4[idx];
            p_int[(i + 32U) * 64U + j + 32U] = p1[idx] - p2[idx] + p3[idx] + p6[idx];
        }
    }

    for (std::size_t t = 0U; t < 64U; ++t) {
        const float da = e8m0_to_scale(row_e[t]);
        for (std::size_t j = 0U; j < 64U; ++j) {
            const float db = e8m0_to_scale(col_e[j]);
            out_f32[t * 64U + j] = (static_cast<float>(p_int[t * 64U + j]) * da) * db;
        }
    }
}

inline void classical_rowlocal_64x128x64(
    const float* __restrict__ act_f32,
    const float* __restrict__ weight_f32,
    float* __restrict__ out_f32) noexcept {
    alignas(64) std::uint8_t row_e[64U];
    alignas(64) std::uint8_t col_e[64U];
    alignas(64) std::int8_t a_q[64U * 128U];
    alignas(64) std::int8_t b_qt[64U * 128U];

    for (std::size_t t = 0U; t < 64U; ++t) {
        float amax = 0.0f;
        for (std::size_t k = 0U; k < 128U; ++k) {
            const float v = std::fabs(act_f32[t * 128U + k]);
            if (v > amax) { amax = v; }
        }
        row_e[t] = amax_to_e8m0(amax);
        const float inv = e8m0_to_inv_scale(row_e[t]);
        for (std::size_t k = 0U; k < 128U; ++k) {
            a_q[t * 128U + k] = (row_e[t] == 0U)
                ? static_cast<std::int8_t>(0)
                : round_i8_rne(act_f32[t * 128U + k] * inv);
        }
    }
    for (std::size_t j = 0U; j < 64U; ++j) {
        float amax = 0.0f;
        for (std::size_t k = 0U; k < 128U; ++k) {
            const float v = std::fabs(weight_f32[k * 64U + j]);
            if (v > amax) { amax = v; }
        }
        col_e[j] = amax_to_e8m0(amax);
        const float inv = e8m0_to_inv_scale(col_e[j]);
        for (std::size_t k = 0U; k < 128U; ++k) {
            b_qt[j * 128U + k] = (col_e[j] == 0U)
                ? static_cast<std::int8_t>(0)
                : round_i8_rne(weight_f32[k * 64U + j] * inv);
        }
    }

    for (std::size_t t = 0U; t < 64U; ++t) {
        const float da = e8m0_to_scale(row_e[t]);
        for (std::size_t j = 0U; j < 64U; ++j) {
            std::int32_t acc = 0;
            for (std::size_t sub = 0U; sub < 4U; ++sub) {
                acc += dot32_i8_avx2(a_q + t * 128U + sub * 32U, b_qt + j * 128U + sub * 32U);
            }
            out_f32[t * 64U + j] = (static_cast<float>(acc) * da) * e8m0_to_scale(col_e[j]);
        }
    }
}

}  // namespace stage2_p150a

#ifdef STAGE2_SELFTEST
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
    using namespace stage2_p150a;

    alignas(64) static float act_a[64U * 128U];
    alignas(64) static float act_b_spike[64U * 128U];
    alignas(64) static float w_tile[128U * 64U];
    alignas(64) static float out_str_a[64U * 64U];
    alignas(64) static float out_str_b[64U * 64U];
    alignas(64) static float out_ref[64U * 64U];

    for (std::size_t t = 0U; t < 64U; ++t) {
        for (std::size_t k = 0U; k < 128U; ++k) {
            float v = 0.02f * static_cast<float>(static_cast<int>((t * 19U + k * 7U) % 29U) - 14);
            if (k == (t % 128U)) {
                v = 3.6f;
            }
            act_a[t * 128U + k] = v;
            act_b_spike[t * 128U + k] = v;
        }
    }
    for (std::size_t t = 48U; t < 64U; ++t) {
        for (std::size_t k = 0U; k < 128U; ++k) {
            act_b_spike[t * 128U + k] = -77.5f * static_cast<float>(static_cast<int>((t + k) % 5U) - 2);
        }
    }
    for (std::size_t k = 0U; k < 128U; ++k) {
        for (std::size_t j = 0U; j < 64U; ++j) {
            float w = 0.015f * static_cast<float>(static_cast<int>((k * 13U + j * 11U) % 23U) - 11);
            if (k == ((j * 2U) % 128U)) {
                w = -2.4f;
            }
            w_tile[k * 64U + j] = w;
        }
    }

    g_trap_heap = true;

    const P150aTensixL1Schedule sched64 = plan_p150a_strassen49_l1(64U, 128U);
    const P150aTensixL1Schedule sched256 = plan_p150a_strassen49_l1(256U, 128U);

    if ((sched64.valid && sched256.valid) == false) {
        g_trap_heap = false;
        std::fprintf(stderr, "FAIL: P150A L1 CB planner overflowed 1,536 KiB SRAM\n");
        return 1;
    }

    StrassenPerfCounters ctr_a{};
    StrassenPerfCounters ctr_b{};
    execute_p150a_strassen49_tile_64x128x64(act_a, w_tile, out_str_a, ctr_a);
    execute_p150a_strassen49_tile_64x128x64(act_b_spike, w_tile, out_str_b, ctr_b);
    classical_rowlocal_64x128x64(act_a, w_tile, out_ref);

    g_trap_heap = false;

    if (ctr_a.leaf_block_calls > 49U || ctr_a.leaf_block_calls < 49U) {
        std::fprintf(stderr, "FAIL: expected 49 leaf calls, got %zu\n", ctr_a.leaf_block_calls);
        return 2;
    }
    if (std::memcmp(out_str_a, out_ref, sizeof(out_ref)) > 0 ||
        std::memcmp(out_str_a, out_ref, sizeof(out_ref)) < 0) {
        std::fprintf(stderr, "FAIL: bitwise mismatch vs classical row-local INT8\n");
        return 3;
    }
    if (std::memcmp(out_str_a, out_str_b, 48U * 64U * sizeof(float)) > 0 ||
        std::memcmp(out_str_a, out_str_b, 48U * 64U * sizeof(float)) < 0) {
        std::fprintf(stderr, "FAIL: causal prefix invariance violated on rows 0..47\n");
        return 4;
    }

    const std::size_t classical_macs = 64U * 64U * 128U;  // 524,288 scalar MACs
    const std::size_t total_strassen_macs = ctr_a.base_scalar_macs + ctr_a.sparse_carry_macs;
    const double mac_ratio =
        static_cast<double>(total_strassen_macs) / static_cast<double>(classical_macs);

    if (mac_ratio > 0.80) {
        std::fprintf(stderr, "FAIL: expected <= 0.80x MAC ratio, got %.4f\n", mac_ratio);
        return 5;
    }

    std::printf(
        "PASS: Stage2 P150A L1 CB + Strassen49 | L1(M=64)=%.1f KiB L1(M=256)=%.1f KiB / 1536 KiB | "
        "MACs=%zu/%zu (%.4fx incl. entrywise COO carry) | 0-bit classical diff | 0-bit prefix leak | 0 heap bytes\n",
        static_cast<double>(sched64.total_cb_bytes) / 1024.0,
        static_cast<double>(sched256.total_cb_bytes) / 1024.0,
        total_strassen_macs, classical_macs, mac_ratio);
    return 0;
}
#endif  // STAGE2_SELFTEST
#endif  // STAGE2_P150A_STRASSEN49_CB_SCHEDULE_CPP_INCLUDED
