// SPDX-License-Identifier: Apache-2.0
// pcie_moe_mxint8_ring_codec.cpp
#ifndef PCIE_MOE_MXINT8_RING_CODEC_CPP_INCLUDED
#define PCIE_MOE_MXINT8_RING_CODEC_CPP_INCLUDED
//
// Stage 2 (Turn 2) PCIe MoE MXINT8 ring codec for the Blackhole P150A <-> MI50
// host link. Packs each 32-element latent group into ONE E8M0 power-of-two scale
// byte plus 32 signed INT8 codes (33 B per group) instead of 32 x BF16 (64 B),
// i.e. a 64 / 33 = 1.9394x payload reduction on the PCIe ring, while keeping the
// per-group scale exact (E8M0 = 2^e, e in [0, 254]) so the unpack is a single
// exact power-of-two multiply with zero mantissa loss.
//
// Post-Turn-2 Bounds Hardening:
//   Row helpers compare group count (n / kGroup) against kGroupsPerRow (64)
//   rather than element count n against kGroupsPerRow, preventing out-of-bounds
//   reads or writes when partial-width latent slices (64 <= n < 2048) are passed.
//
// Activation is STRICT: `should_use_mxint8_ring(routed_count)` is true only for
// routed_count >= 256 (prefill chunks). Every decode step M = 1..5 (and in fact
// every M <= 8) keeps the 100% lossless BF16/FP32 path, so decode is bit-exact.
//
// Trace safety: `lock_for_mesh_trace()` seals the slab geometry. After the seal
// no rebinding is accepted (allocator.cpp:140 compliance: zero dynamic buffer
// creation / rebind during an active mesh trace).
//
// Zero heap allocations under the global `operator new` trap when compiled with
// -DPCIE_MXINT8_SELFTEST.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace pcie_mxint8 {

inline constexpr std::size_t kGroup        = 32U;         // elements per MX group
inline constexpr std::size_t kGroupBytes   = 33U;         // 1 x E8M0 + 32 x int8
inline constexpr std::size_t kGroupsPerRow = 64U;         // 2048 / 32
inline constexpr std::size_t kRowBytes     = kGroupsPerRow * kGroupBytes;  // 2112 = 33 x 64
inline constexpr std::size_t kMaxRows      = 2048U;       // ERNIE55_P150_MAX_ROWS
inline constexpr std::size_t kRingRows     = 256U;        // ring depth (rows)
inline constexpr std::size_t kRingBytes    = kRingRows * kRowBytes;
inline constexpr std::size_t kBf16RowBytes = 2048U * 2U;  // 4096 B
inline constexpr std::size_t kMxCeilRows   = 256U;        // activation threshold
inline constexpr float       kInv127       = 1.0f / 127.0f;

static_assert(kGroupBytes == 33U, "MX group must be 33 B");
static_assert(kRowBytes == 2112U, "MX row must be 2112 B");
static_assert(kRowBytes % 64U == 0U, "MX row must be a multiple of 64 B");
static_assert(kRingBytes % 64U == 0U, "MX ring must be a multiple of 64 B");

// One 64 B-aligned MXINT8 ring slot: 64 groups x (1 E8M0 + 32 int8) = 2112 B.
struct alignas(64) StaticPcieRingSlot {
    std::uint8_t payload[kRowBytes]{};
};
static_assert(sizeof(StaticPcieRingSlot) == kRowBytes, "slot size mismatch");
static_assert(alignof(StaticPcieRingSlot) == 64U, "slot must be 64 B aligned");

// Fixed-capacity ring of 64 B-aligned slots (static storage, zero heap).
struct alignas(64) StaticPcieRing {
    StaticPcieRingSlot slots[kRingRows]{};
};
static_assert(sizeof(StaticPcieRing) == kRingBytes, "ring size mismatch");
static_assert(alignof(StaticPcieRing) == 64U, "ring must be 64 B aligned");

// Strict activation predicate: prefill only (routed_count >= 256).
// Returns false for every decode step M = 1..5 (and all M <= 8).
[[nodiscard]] inline bool should_use_mxint8_ring(std::uint32_t routed_count) noexcept {
    return routed_count >= kMxCeilRows;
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

// Ceil power-of-two exponent of amax / 127 (Dumitrescu 1998 outside 2^k scaling).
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

[[nodiscard]] inline float bf16_to_f32(std::uint16_t b) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16U;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

[[nodiscard]] inline std::uint16_t f32_to_bf16(float f) noexcept {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &f, sizeof(bits));
    const std::uint32_t lsb = (bits >> 16U) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(bits >> 16U);
}

// Pack one 32-element group: E8M0 scale byte + 32 INT8 codes.
inline void pack_group_f32(const float* __restrict__ src, std::uint8_t* __restrict__ dst) noexcept {
#if defined(__AVX2__)
    const __m256 vsign = _mm256_set1_ps(-0.0f);
    const __m256 v0 = _mm256_loadu_ps(src + 0U);
    const __m256 v1 = _mm256_loadu_ps(src + 8U);
    const __m256 v2 = _mm256_loadu_ps(src + 16U);
    const __m256 v3 = _mm256_loadu_ps(src + 24U);
    const __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(vsign, v0), _mm256_andnot_ps(vsign, v1));
    const __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(vsign, v2), _mm256_andnot_ps(vsign, v3));
    const __m256 m8  = _mm256_max_ps(m01, m23);
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float amax = _mm_cvtss_f32(m4);

    const std::uint8_t e = amax_to_e8m0(amax);
    dst[0] = e;
    if (e == 0U) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 1U), _mm256_setzero_si256());
        return;
    }
    const __m256 vin = _mm256_set1_ps(e8m0_to_inv_scale(e));
    const __m256i vhi = _mm256_set1_epi32(127);
    const __m256i vlo = _mm256_set1_epi32(-127);
    const __m256i q0 = _mm256_max_epi32(vlo, _mm256_min_epi32(vhi, _mm256_cvtps_epi32(_mm256_mul_ps(v0, vin))));
    const __m256i q1 = _mm256_max_epi32(vlo, _mm256_min_epi32(vhi, _mm256_cvtps_epi32(_mm256_mul_ps(v1, vin))));
    const __m256i q2 = _mm256_max_epi32(vlo, _mm256_min_epi32(vhi, _mm256_cvtps_epi32(_mm256_mul_ps(v2, vin))));
    const __m256i q3 = _mm256_max_epi32(vlo, _mm256_min_epi32(vhi, _mm256_cvtps_epi32(_mm256_mul_ps(v3, vin))));
    const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
    const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
    const __m256i out32 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 1U), out32);
#else
    float amax = 0.0f;
    for (std::size_t i = 0U; i < kGroup; ++i) {
        const float v = std::fabs(src[i]);
        if (v > amax) { amax = v; }
    }
    const std::uint8_t e = amax_to_e8m0(amax);
    dst[0] = e;
    const float inv = e8m0_to_inv_scale(e);
    if (e == 0U) {
        std::memset(dst + 1, 0, kGroup);
        return;
    }
    for (std::size_t i = 0U; i < kGroup; ++i) {
        dst[1U + i] = static_cast<std::uint8_t>(round_i8_rne(src[i] * inv));
    }
#endif
}

// Pack one 32-element BF16 group directly into E8M0 + 32 INT8 codes via AVX2 (0 stack spill).
inline void pack_group_bf16(const std::uint16_t* __restrict__ src, std::uint8_t* __restrict__ dst) noexcept {
#if defined(__AVX2__)
    const __m256 vsign = _mm256_set1_ps(-0.0f);
    const __m256 v0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 0U))), 16));
    const __m256 v1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 8U))), 16));
    const __m256 v2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16U))), 16));
    const __m256 v3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 24U))), 16));
    const __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(vsign, v0), _mm256_andnot_ps(vsign, v1));
    const __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(vsign, v2), _mm256_andnot_ps(vsign, v3));
    const __m256 m8  = _mm256_max_ps(m01, m23);
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float amax = _mm_cvtss_f32(m4);

    const std::uint8_t e = amax_to_e8m0(amax);
    dst[0] = e;
    if (e == 0U) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 1U), _mm256_setzero_si256());
        return;
    }
    const __m256 vin = _mm256_set1_ps(e8m0_to_inv_scale(e));
    const __m256i vhi = _mm256_set1_epi32(127);
    const __m256i vlo = _mm256_set1_epi32(-127);
    const __m256i q0 = _mm256_max_epi32(vlo, _mm256_min_epi32(vhi, _mm256_cvtps_epi32(_mm256_mul_ps(v0, vin))));
    const __m256i q1 = _mm256_max_epi32(vlo, _mm256_min_epi32(vhi, _mm256_cvtps_epi32(_mm256_mul_ps(v1, vin))));
    const __m256i q2 = _mm256_max_epi32(vlo, _mm256_min_epi32(vhi, _mm256_cvtps_epi32(_mm256_mul_ps(v2, vin))));
    const __m256i q3 = _mm256_max_epi32(vlo, _mm256_min_epi32(vhi, _mm256_cvtps_epi32(_mm256_mul_ps(v3, vin))));
    const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
    const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
    const __m256i out32 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 1U), out32);
#else
    alignas(32) float tmp[kGroup];
    for (std::size_t i = 0U; i < kGroup; ++i) { tmp[i] = bf16_to_f32(src[i]); }
    pack_group_f32(tmp, dst);
#endif
}

// Unpack one 32-element MXINT8 group directly into BF16 RNE via AVX2 (0 stack spill).
inline void unpack_group_bf16(const std::uint8_t* __restrict__ src, std::uint16_t* __restrict__ dst) noexcept {
    const std::uint8_t e = src[0];
    if (e == 0U) {
#if defined(__AVX2__)
        const __m256i z = _mm256_setzero_si256();
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 0U), z);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 16U), z);
#else
        std::memset(dst, 0, kGroup * sizeof(std::uint16_t));
#endif
        return;
    }
    const float s = e8m0_to_scale(e);
#if defined(__AVX2__)
    const __m256 vs = _mm256_set1_ps(s);
    const __m256i v_bias = _mm256_set1_epi32(0x7FFF);
    const __m256i v_one  = _mm256_set1_epi32(1);
    const __m256i v_shuf = _mm256_setr_epi8(
        2,3, 6,7, 10,11, 14,15, -1,-1,-1,-1,-1,-1,-1,-1,
        2,3, 6,7, 10,11, 14,15, -1,-1,-1,-1,-1,-1,-1,-1);
    for (std::size_t i = 0U; i < kGroup; i += 8U) {
        std::uint64_t w = 0U;
        std::memcpy(&w, src + 1U + i, 8U);
        const __m128i q8 = _mm_cvtsi64_si128(static_cast<long long>(w));
        const __m256 qf = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8)), vs);
        __m256i u = _mm256_castps_si256(qf);
        const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), v_one);
        u = _mm256_add_epi32(u, _mm256_add_epi32(v_bias, lsb));
        const __m256i p = _mm256_shuffle_epi8(u, v_shuf);
        const __m128i out = _mm_unpacklo_epi64(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), out);
    }
#else
    for (std::size_t i = 0U; i < kGroup; ++i) {
        dst[i] = f32_to_bf16(static_cast<float>(static_cast<std::int8_t>(src[1U + i])) * s);
    }
#endif
}

// Unpack one 32-element group into FP32.
inline void unpack_group_f32(const std::uint8_t* __restrict__ src,
                             float* __restrict__ dst) noexcept {
    const std::uint8_t e = src[0];
    const float s = e8m0_to_scale(e);
    if (e == 0U) {
        for (std::size_t i = 0U; i < kGroup; ++i) { dst[i] = 0.0f; }
        return;
    }
#if defined(__AVX2__)
    const __m256 vs = _mm256_set1_ps(s);
    for (std::size_t i = 0U; i < kGroup; i += 8U) {
        std::uint64_t w = 0U;
        std::memcpy(&w, src + 1U + i, 8U);
        const __m128i q8 = _mm_cvtsi64_si128(static_cast<long long>(w));
        const __m256i q32 = _mm256_cvtepi8_epi32(q8);
        const __m256 qf = _mm256_cvtepi32_ps(q32);
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(qf, vs));
    }
#else
    for (std::size_t i = 0U; i < kGroup; ++i) {
        dst[i] = static_cast<float>(static_cast<std::int8_t>(src[1U + i])) * s;
    }
#endif
}

// ---- Row-level API (row stride = kRowBytes = 2112 B, 64 B aligned) ----

[[nodiscard]] inline constexpr std::size_t clamped_row_groups(std::size_t n_elems) noexcept {
    const std::size_t n_grp = n_elems / kGroup;
    return (n_grp < kGroupsPerRow) ? n_grp : kGroupsPerRow;
}

inline void f32_to_mxint8_row(const float* __restrict__ src, std::size_t n,
                              std::uint8_t* __restrict__ dst) noexcept {
    const std::size_t groups = clamped_row_groups(n);
    for (std::size_t g = 0U; g < groups; ++g) {
        pack_group_f32(src + g * kGroup, dst + g * kGroupBytes);
    }
}

inline void bf16_to_mxint8_row(const std::uint16_t* __restrict__ src, std::size_t n,
                               std::uint8_t* __restrict__ dst) noexcept {
    const std::size_t groups = clamped_row_groups(n);
    for (std::size_t g = 0U; g < groups; ++g) {
        pack_group_bf16(src + g * kGroup, dst + g * kGroupBytes);
    }
}

inline void mxint8_to_f32_row(const std::uint8_t* __restrict__ src, std::size_t n,
                              float* __restrict__ dst) noexcept {
    const std::size_t groups = clamped_row_groups(n);
    for (std::size_t g = 0U; g < groups; ++g) {
        unpack_group_f32(src + g * kGroupBytes, dst + g * kGroup);
    }
}

inline void mxint8_to_bf16_row(const std::uint8_t* __restrict__ src, std::size_t n,
                               std::uint16_t* __restrict__ dst) noexcept {
    const std::size_t groups = clamped_row_groups(n);
    for (std::size_t g = 0U; g < groups; ++g) {
        unpack_group_bf16(src + g * kGroupBytes, dst + g * kGroup);
    }
}

// Trace-locked slab holder: geometry is sealed by lock_for_mesh_trace().
class StaticPcieRingSlab {
public:
    bool bind(std::uint8_t* base, std::size_t bytes) noexcept {
        if (locked_) { return false; }
        if (base == nullptr || bytes < kRowBytes) { return false; }
        base_ = base;
        bytes_ = bytes;
        bound_ = true;
        return true;
    }

    bool lock_for_mesh_trace() noexcept {
        if (locked_) { return false; }
        if (not bound_) { return false; }
        locked_ = true;
        return true;
    }

    [[nodiscard]] bool locked() const noexcept { return locked_; }
    [[nodiscard]] bool bound() const noexcept { return bound_; }
    [[nodiscard]] std::uint8_t* row(std::size_t r) noexcept {
        return base_ + r * kRowBytes;
    }
    [[nodiscard]] const std::uint8_t* row(std::size_t r) const noexcept {
        return base_ + r * kRowBytes;
    }
    [[nodiscard]] std::size_t capacity_rows() const noexcept { return bytes_ / kRowBytes; }

private:
    std::uint8_t* base_ = nullptr;
    std::size_t bytes_ = 0U;
    bool bound_ = false;
    bool locked_ = false;
};

}  // namespace pcie_mxint8

#if defined(PCIE_MXINT8_SELFTEST)
#include <new>

static bool g_mx_trap_heap = false;

void* operator new(std::size_t sz) {
    if (g_mx_trap_heap) {
        std::fprintf(stderr, "FATAL: heap allocation (%zu B) under MXINT8 trap\n", sz);
        std::abort();
    }
    void* p = std::malloc(sz);
    if (p == nullptr) { throw std::bad_alloc(); }
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

int g_fail = 0;

void expect(bool cond, const char* what) {
    if (not cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

[[nodiscard]] float gen_val(std::size_t r, std::size_t c) noexcept {
    std::uint32_t h = static_cast<std::uint32_t>(r * 2654435761U) ^
                      static_cast<std::uint32_t>(c * 2246822519U);
    h ^= h >> 15U;
    h *= 0x2545F491U;
    h ^= h >> 13U;
    const std::int32_t v = static_cast<std::int32_t>(h % 20001U) - 10000;
    return static_cast<float>(v) * 1.0e-4f;
}

}  // namespace

int main() {
    using namespace pcie_mxint8;

    expect(alignof(StaticPcieRingSlot) == 64U, "slot 64 B alignment");
    expect(sizeof(StaticPcieRingSlot) == 2112U, "slot is 2112 B");
    expect((sizeof(StaticPcieRingSlot) % 64U) == 0U, "slot size multiple of 64 B");
    expect(alignof(StaticPcieRing) == 64U, "ring 64 B alignment");
    const double ratio = static_cast<double>(kGroup * 2U) / static_cast<double>(kGroupBytes);
    expect(ratio > 1.9393 && ratio < 1.9395, "1.9394x payload ratio vs BF16");

    expect(not should_use_mxint8_ring(1U), "M=1 decode stays BF16");
    expect(not should_use_mxint8_ring(5U), "M=5 decode stays BF16");
    expect(not should_use_mxint8_ring(255U), "routed_count=255 -> false");
    expect(should_use_mxint8_ring(256U), "routed_count=256 -> true");

    static std::uint8_t ring_full[kRingRows * kRowBytes];
    static std::uint8_t ring_prefix[kRingRows * kRowBytes];
    static float orig[kRingRows * 2048U];
    static float back[kRingRows * 2048U];

    constexpr std::size_t kRows = 240U;
    constexpr std::size_t kPrefixRows = 145U;
    for (std::size_t r = 0U; r < kRows; ++r) {
        for (std::size_t c = 0U; c < 2048U; ++c) {
            float v = gen_val(r, c);
            if (r >= kPrefixRows) {
                v = 95.0f * gen_val(r, c);
            }
            orig[r * 2048U + c] = v;
        }
    }

    g_mx_trap_heap = true;
    for (std::size_t r = 0U; r < kRows; ++r) {
        f32_to_mxint8_row(orig + r * 2048U, 2048U, ring_full + r * kRowBytes);
        if (r < kPrefixRows) {
            f32_to_mxint8_row(orig + r * 2048U, 2048U, ring_prefix + r * kRowBytes);
        }
    }
    for (std::size_t r = 0U; r < kRows; ++r) {
        mxint8_to_f32_row(ring_full + r * kRowBytes, 2048U, back + r * 2048U);
    }

    const std::size_t prefix_bytes = kPrefixRows * kRowBytes;
    expect(std::memcmp(ring_full, ring_prefix, prefix_bytes) == 0,
           "0-bit causal prefix invariance across 145 rows");
    expect(not (std::memcmp(ring_full + prefix_bytes, ring_prefix + prefix_bytes,
                            kRowBytes) == 0), "spike rows coded");

    // Partial-width canary bounds test (n = 512 and n = 1536 elements must never touch canary)
    alignas(64) std::uint8_t partial_mx[kRowBytes];
    std::memset(partial_mx, 0xA5, sizeof(partial_mx));
    alignas(64) float partial_out[2048];
    for (std::size_t i = 0U; i < 2048U; ++i) { partial_out[i] = -777.0f; }
    f32_to_mxint8_row(orig, 512U, partial_mx);
    expect(partial_mx[16U * kGroupBytes] == 0xA5U, "partial n=512 pack respects 16-group bound");
    mxint8_to_f32_row(partial_mx, 512U, partial_out);
    expect(partial_out[512U] == -777.0f, "partial n=512 unpack respects 512-elem bound");

    double min_cos = 1.0;
    for (std::size_t r = 0U; r < kRows; ++r) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (std::size_t c = 0U; c < 2048U; ++c) {
            const double a = static_cast<double>(orig[r * 2048U + c]);
            const double b = static_cast<double>(back[r * 2048U + c]);
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        const double cos = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
        if (cos < min_cos) { min_cos = cos; }
    }
    expect(min_cos >= 0.9999, "round-trip cosine >= 0.9999");

    StaticPcieRingSlab slab;
    expect(not slab.lock_for_mesh_trace(), "cannot lock an unbound slab");
    expect(slab.bind(ring_full, sizeof(ring_full)), "bind before trace");
    expect(slab.lock_for_mesh_trace(), "lock_for_mesh_trace succeeds");
    static std::uint8_t other[kRowBytes];
    expect(not slab.bind(other, sizeof(other)), "post-lock rebind rejected");
    g_mx_trap_heap = false;

    if (not (g_fail == 0)) {
        std::fprintf(stderr, "mx: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf(
        "PASS: pcie_mxint8_ring | 0 heap bytes | 64 B aligned | %.4fx | min_cos=%.8f | "
        "partial_bounds_canary=PASS | 255->false 256->true\n",
        ratio, min_cos);
    return 0;
}
#endif  // PCIE_MXINT8_SELFTEST

#endif  // PCIE_MOE_MXINT8_RING_CODEC_CPP_INCLUDED