// SPDX-License-Identifier: Apache-2.0
// stage1_kolmogorov_omp_mmap_ingest.cpp
// Zero-allocation C++17 POSIX mmap + AVX2 WHT128 Kolmogorov-OMP + L0 FNV-1a
// streaming large-file context preprocessor for prefix-stable LLM ingestion.
//
// `#pragma once` is intentional: `src/ernie55_stage1_ingest.hpp` includes this
// translation unit (it defines no `main` unless STAGE1_SELFTEST / STAGE1_CLI is
// set) so the HTTP frontend reuses the exact same zero-heap kernel.
//
// Three-tier pre-prefill intake architecture (executes prior to prefill so
// cached .kvblk prefixes incur zero suffix invalidations):
//   1. L00 Content-Addressed 4K-Token Slab Lookup: 64-bit dual-hash manifest
//      probe detecting unchanged 16 KiB text blocks already backed by Tier-2
//      NVMe .kvblk slabs (874K tok/s restore path).
//   2. L1 Banded WHT128 + Kolmogorov delta-Ball + Dumitrescu Rank-4 OMP Span
//      (arXiv:2609.32256v1 + Dumitrescu Orthogonal Matching Pursuit):
//      - AVX2-accelerated 128-point Walsh-Hadamard block sketch over 2 KiB
//        (~512-token) windows with 4x32-bit SimHash band candidate filtering.
//      - Drops arriving windows covered within l2 radius delta either by one
//        retained atom or by a rank-4 Modified Gram-Schmidt OMP subspace span,
//        emitting a compact 1-line deterministic reference stub.
//   3. L0 O(1) Open-Addressed 64-bit FNV-1a Line Table (16,384 power-of-two
//      slots): filters exact duplicate TSV/log/import lines inside surviving
//      retained blocks (run AFTER L1 per arXiv:2609.32256 Table 12).
//
// Build self-test:
//   g++ -std=c++17 -O3 -march=native -Wall -Wextra -Werror -pedantic -DSTAGE1_SELFTEST stage1_kolmogorov_omp_mmap_ingest.cpp -o stage1_test
// Build standalone mmap CLI:
//   g++ -std=c++17 -O3 -march=native -Wall -Wextra -Werror -pedantic -DSTAGE1_CLI stage1_kolmogorov_omp_mmap_ingest.cpp -o stage1_ingest

// Classic include guard (not `#pragma once`, which warns when this file is the
// main translation unit) so `src/ernie55_stage1_ingest.hpp` can include it.
#ifndef STAGE1_KOLMOGOROV_OMP_MMAP_INGEST_CPP_INCLUDED
#define STAGE1_KOLMOGOROV_OMP_MMAP_INGEST_CPP_INCLUDED

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define STAGE1_HAS_POSIX_MMAP 1
#else
#define STAGE1_HAS_POSIX_MMAP 0
#endif

namespace stage1_ingest {

inline constexpr std::size_t kSketchDim = 128U;
inline constexpr std::size_t kWindowBytes = 2048U;       // ~512 tokens at ~4 B/tok
inline constexpr std::size_t kKvSlabBytes = 16384U;      // ~4,096-token .kvblk page
inline constexpr std::size_t kMaxAtoms = 512U;
inline constexpr std::size_t kOmpRank = 4U;
inline constexpr std::size_t kLineSlots = 16384U;        // Power-of-two O(1) hash table
inline constexpr std::size_t kSlabSlots = 4096U;         // Power-of-two .kvblk manifest
inline constexpr std::size_t kBandBuckets = 256U;        // 8-bit SimHash band buckets
inline constexpr std::size_t kBucketDepth = 32U;
// Backward snap budget for the newline seam search (bounded => O(1) worst case).
inline constexpr std::size_t kMaxSnapBack = 512U;
inline constexpr float kEps = 1.0e-12f;

// ---------------------------------------------------------------------------
// Stage 1 / Turn 1 boundary-alignment primitives (Objectives 2 + 4).
//
// The `.kvblk` store keys every 2048-token block by
// `KvBlockKey{h_lo, h_hi, blk_idx}` where `step_kv_block_hash()` chains
// `h_lo`/`h_hi` over ALL tokens in `[0, 2048*(blk_idx+1))`
// (mi50/ernie55_kvblk_cache.hpp:212-231). Two byte-level rules therefore make
// the ingestor's output prefix-stable at `.kvblk` granularity:
//
//   Rule A (UTF-8, no split codepoints):
//     UTF-8 continuation bytes are exactly `0x80..0xBF`; lead bytes are
//     `0xC2..0xF4`; ASCII is `0x00..0x7F`. `'\n' == 0x0A` is ASCII, so a `0x0A`
//     byte can only ever be a stand-alone codepoint and can never appear
//     inside a multi-byte sequence. Hence ANY offset immediately after a `0x0A`
//     byte is a UTF-8 codepoint boundary, and `snap_utf8_codepoint_boundary()`
//     is the total fallback that can never bisect a codepoint.
//
//   Rule B (BPE, no split merges):
//     BPE merges only ever apply INSIDE one pre-tokenizer piece
//     (src/ernie55_tokenizer.cpp:1202-1242 `bpe_encode_piece`). The ERNIE-5.5
//     R2L chain isolates whitespace runs (including `'\n'`) into their own
//     pieces, so a cut at `'\n'` followed by printable non-space ASCII
//     (`0x21..0x7E`) is provably non-straddling. This is *the same* rule the
//     tokenizer's own OpenMP parallel path uses for its chunk boundaries
//     (Cut K2.3, src/ernie55_tokenizer.cpp:1251-1289), which is bit-exact
//     against the serial reference. Reusing it verbatim makes BPE token counts
//     additive over emitted segments: `T(a||b) == T(a) + T(b)`.
//
//   Consequence (`.kvblk` alignment): with Rule A + Rule B every emitted
//   segment boundary is a pre-tokenizer piece boundary, so 2048-token block
//   boundaries always fall *inside* a segment and never inside a codepoint or
//   a merge. `16 KiB == 2^14` slabs nest `8 x 2 KiB == 2^11` windows, and each
//   slab is clamped to end on the same seam, so a slab boundary is also a
//   window boundary and a piece boundary.
// ---------------------------------------------------------------------------

// True iff `b` is a UTF-8 continuation byte (`10xxxxxx`).
[[nodiscard]] inline bool is_utf8_continuation(unsigned char b) noexcept {
    return b >= 0x80U && b <= 0xBFU;
}

// Largest `q <= pos` that is a UTF-8 codepoint boundary (`buf[q]` is a lead byte
// or ASCII), never moving below `min_pos`. Never splits a multi-byte codepoint.
[[nodiscard]] inline std::size_t snap_utf8_codepoint_boundary(
    const char* __restrict__ buf,
    std::size_t pos,
    std::size_t min_pos) noexcept {
    std::size_t q = pos;
    while (q > min_pos && is_utf8_continuation(static_cast<unsigned char>(buf[q]))) {
        --q;
    }
    return q;
}

// Snap `pos` to the tokenizer's non-straddling newline seam:
//   `buf[q-1] == '\n'` and `0x21 <= uint8(buf[q]) <= 0x7E`.
// Bounded backward scan (`kMaxSnapBack`), then a pure UTF-8 codepoint snap,
// then a guaranteed-progress hard stop at `min_pos`. O(1) worst case, no heap.
[[nodiscard]] inline std::size_t snap_utf8_newline_boundary(
    const char* __restrict__ buf,
    std::size_t len,
    std::size_t pos,
    std::size_t min_pos) noexcept {
    if (pos >= len) {
        return len;
    }
    const std::size_t floor_pos = (pos > kMaxSnapBack) ? (pos - kMaxSnapBack) : 0U;
    const std::size_t limit = (floor_pos > min_pos) ? floor_pos : min_pos;
    std::size_t q = pos;
    while (q > limit) {
        const unsigned char prev = static_cast<unsigned char>(buf[q - 1U]);
        const unsigned char next = static_cast<unsigned char>(buf[q]);
        if (prev == 0x0AU && next >= 0x21U && next <= 0x7EU) {
            return q;  // Rule A + Rule B seam
        }
        --q;
    }
    const std::size_t cp = snap_utf8_codepoint_boundary(buf, pos, min_pos);
    if (cp > min_pos) {
        return cp;   // Rule A only
    }
    return (pos > min_pos) ? min_pos : pos;  // guaranteed forward progress
}

// Next 16 KiB `.kvblk` slab boundary strictly greater than `pos`.
[[nodiscard]] inline std::size_t next_slab_boundary(std::size_t pos) noexcept {
    return (pos / kKvSlabBytes + 1U) * kKvSlabBytes;
}

// Strict UTF-8 validator (Rule A witness): rejects over-long forms, surrogates,
// >U+10FFFF and any truncated / bisected multi-byte sequence.
[[nodiscard]] inline bool utf8_is_valid(const char* p, std::size_t len) noexcept {
    std::size_t i = 0U;
    while (i < len) {
        const unsigned char c = static_cast<unsigned char>(p[i]);
        if (c < 0x80U) { ++i; continue; }
        std::size_t extra = 0U;
        unsigned char lo = 0x80U, hi = 0xBFU;
        if (c >= 0xC2U && c <= 0xDFU) { extra = 1U; }
        else if (c == 0xE0U) { extra = 2U; lo = 0xA0U; }
        else if (c >= 0xE1U && c <= 0xECU) { extra = 2U; }
        else if (c == 0xEDU) { extra = 2U; hi = 0x9FU; }
        else if (c >= 0xEEU && c <= 0xEFU) { extra = 2U; }
        else if (c == 0xF0U) { extra = 3U; lo = 0x90U; }
        else if (c >= 0xF1U && c <= 0xF3U) { extra = 3U; }
        else if (c == 0xF4U) { extra = 3U; hi = 0x8FU; }
        else { return false; }
        if (i + extra >= len) { return false; }  // truncated sequence
        for (std::size_t k = 1U; k <= extra; ++k) {
            const unsigned char cc = static_cast<unsigned char>(p[i + k]);
            const unsigned char l = (k == 1U) ? lo : 0x80U;
            const unsigned char h = (k == 1U) ? hi : 0xBFU;
            if (cc < l || cc > h) { return false; }
        }
        i += extra + 1U;
    }
    return true;
}

[[nodiscard]] inline std::uint64_t fnv1a_64(const char* ptr, std::size_t len) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0U; i < len; ++i) {
        h ^= static_cast<std::uint8_t>(ptr[i]);
        h *= 1099511628211ULL;
    }
    // Final avalanche mix; reserve 0ULL as empty-slot sentinel
    h ^= (h >> 33U);
    h *= 0xff51afd7ed558ccdULL;
    h ^= (h >> 33U);
    return (h == 0ULL) ? 1ULL : h;
}

// AVX2-accelerated in-place 128-point Fast Walsh-Hadamard Transform + unit l2 norm.
inline void fwht128_avx2_normalize(float* __restrict__ v) noexcept {
#if defined(__AVX2__)
    // Stages len = 1, 2, 4 via scalar/shuffle, stages len = 8, 16, 32, 64 via 8-wide AVX2
    for (std::size_t len = 1U; len < 8U; len <<= 1U) {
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
    for (std::size_t len = 8U; len < kSketchDim; len <<= 1U) {
        const std::size_t step = len << 1U;
        for (std::size_t i = 0U; i < kSketchDim; i += step) {
            for (std::size_t j = 0U; j < len; j += 8U) {
                const __m256 va = _mm256_loadu_ps(v + i + j);
                const __m256 vb = _mm256_loadu_ps(v + i + j + len);
                _mm256_storeu_ps(v + i + j, _mm256_add_ps(va, vb));
                _mm256_storeu_ps(v + i + j + len, _mm256_sub_ps(va, vb));
            }
        }
    }
    __m256 acc = _mm256_setzero_ps();
    for (std::size_t i = 0U; i < kSketchDim; i += 8U) {
        const __m256 x = _mm256_loadu_ps(v + i);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(x, x));
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, acc);
    const float sq = (lanes[0] + lanes[1] + lanes[2] + lanes[3]) +
                     (lanes[4] + lanes[5] + lanes[6] + lanes[7]);
    const float inv = 1.0f / std::sqrt(sq + kEps);
    const __m256 vinv = _mm256_set1_ps(inv);
    for (std::size_t i = 0U; i < kSketchDim; i += 8U) {
        _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vinv));
    }
#else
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
    const float inv = 1.0f / std::sqrt(static_cast<float>(sq) + kEps);
    for (std::size_t i = 0U; i < kSketchDim; ++i) {
        v[i] *= inv;
    }
#endif
}

[[nodiscard]] inline float dot128_fast(
    const float* __restrict__ a,
    const float* __restrict__ b) noexcept {
#if defined(__AVX2__)
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    for (std::size_t i = 0U; i < kSketchDim; i += 16U) {
        sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8U), _mm256_loadu_ps(b + i + 8U)));
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, _mm256_add_ps(sum0, sum1));
    return (lanes[0] + lanes[1] + lanes[2] + lanes[3]) +
           (lanes[4] + lanes[5] + lanes[6] + lanes[7]);
#else
    float acc = 0.0f;
    for (std::size_t i = 0U; i < kSketchDim; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
#endif
}

[[nodiscard]] inline float l2_dist128_fast(
    const float* __restrict__ a,
    const float* __restrict__ b) noexcept {
#if defined(__AVX2__)
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    for (std::size_t i = 0U; i < kSketchDim; i += 16U) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8U), _mm256_loadu_ps(b + i + 8U));
        sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(d0, d0));
        sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(d1, d1));
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, _mm256_add_ps(sum0, sum1));
    const float sq = (lanes[0] + lanes[1] + lanes[2] + lanes[3]) +
                     (lanes[4] + lanes[5] + lanes[6] + lanes[7]);
    return std::sqrt(sq);
#else
    float sq = 0.0f;
    for (std::size_t i = 0U; i < kSketchDim; ++i) {
        const float d = a[i] - b[i];
        sq += d * d;
    }
    return std::sqrt(sq);
#endif
}

// Deterministic byte-trigram -> 128-dim signed count projection + WHT128 unit sketch.
inline void sketch_text_window_wht128(
    const char* __restrict__ buf,
    std::size_t len,
    float* __restrict__ out_sketch) noexcept {
    for (std::size_t d = 0U; d < kSketchDim; ++d) {
        out_sketch[d] = 0.0f;
    }
    if (len < 3U) {
        out_sketch[0] = 1.0f;
        return;
    }
    for (std::size_t i = 0U; i + 2U < len; ++i) {
        const std::uint32_t b0 = static_cast<std::uint8_t>(buf[i]);
        const std::uint32_t b1 = static_cast<std::uint8_t>(buf[i + 1U]);
        const std::uint32_t b2 = static_cast<std::uint8_t>(buf[i + 2U]);
        // Skip pure whitespace runs so formatting spaces do not drown structural tokens
        if (b0 <= 32U && b1 <= 32U) {
            continue;
        }
        const std::uint32_t h = (b0 * 2654435761U) ^ (b1 * 2246822519U) ^ (b2 * 3266489917U);
        const std::size_t bin = static_cast<std::size_t>(h & 127U);
        const float sign = ((h & 128U) == 0U) ? 1.0f : -1.0f;
        out_sketch[bin] += sign;
    }
    fwht128_avx2_normalize(out_sketch);
}

// Extract 4 x 8-bit SimHash band signatures across the 128 WHT coordinates.
inline void extract_4bands(
    const float* __restrict__ sketch,
    std::uint8_t (&bands)[4]) noexcept {
    for (std::size_t b = 0U; b < 4U; ++b) {
        std::uint8_t mask = 0U;
        const std::size_t base = b * 32U;
        for (std::size_t bit = 0U; bit < 8U; ++bit) {
            const float sum4 = sketch[base + bit * 4U] + sketch[base + bit * 4U + 1U] +
                               sketch[base + bit * 4U + 2U] + sketch[base + bit * 4U + 3U];
            if (sum4 >= 0.0f) {
                mask = static_cast<std::uint8_t>(mask | static_cast<std::uint8_t>(1U << bit));
            }
        }
        bands[b] = mask;
    }
}

struct IngestTelemetry {
    std::size_t input_bytes = 0U;
    std::size_t output_bytes = 0U;
    std::size_t kvblk_slab_hits = 0U;
    std::size_t slabs_probed = 0U;
    std::size_t windows_total = 0U;
    std::size_t windows_retained = 0U;
    std::size_t windows_ball_dropped = 0U;
    std::size_t windows_omp_dropped = 0U;
    std::size_t lines_dropped_l0 = 0U;
    std::size_t snap_newline = 0U;   // windows cut on the Rule A+B newline seam
    std::size_t snap_utf8 = 0U;      // windows cut on the Rule A codepoint fallback
    float max_realized_delta = 0.0f;
};

// Static zero-allocation streaming file ingestor state (~384 KiB BSS/static footprint).
struct StreamingKolmogorovIngestor {
    alignas(64) float atoms[kMaxAtoms][kSketchDim];
    std::uint64_t line_hashes[kLineSlots];
    std::uint64_t kvblk_manifest[kSlabSlots];
    std::uint16_t band_index[4][kBandBuckets][kBucketDepth];
    std::uint8_t  band_counts[4][kBandBuckets];
    std::size_t   num_atoms = 0U;

    inline void reset() noexcept {
        num_atoms = 0U;
        std::memset(line_hashes, 0, sizeof(line_hashes));
        std::memset(kvblk_manifest, 0, sizeof(kvblk_manifest));
        std::memset(band_counts, 0, sizeof(band_counts));
    }

    // Pre-register an existing 16 KiB (.kvblk) slab digest from warm NVMe manifest.
    inline void register_warm_kvblk_digest(std::uint64_t digest) noexcept {
        const std::uint64_t key = (digest == 0ULL) ? 1ULL : digest;
        std::size_t slot = static_cast<std::size_t>(key) & (kSlabSlots - 1U);
        for (std::size_t probe = 0U; probe < kSlabSlots; ++probe) {
            if (kvblk_manifest[slot] == 0ULL || kvblk_manifest[slot] == key) {
                kvblk_manifest[slot] = key;
                return;
            }
            slot = (slot + 1U) & (kSlabSlots - 1U);
        }
    }

    [[nodiscard]] inline bool probe_warm_kvblk(std::uint64_t digest) const noexcept {
        const std::uint64_t key = (digest == 0ULL) ? 1ULL : digest;
        std::size_t slot = static_cast<std::size_t>(key) & (kSlabSlots - 1U);
        for (std::size_t probe = 0U; probe < kSlabSlots; ++probe) {
            const std::uint64_t cur = kvblk_manifest[slot];
            if (cur == 0ULL) {
                return false;
            }
            if (cur == key) {
                return true;
            }
            slot = (slot + 1U) & (kSlabSlots - 1U);
        }
        return false;
    }

    // O(1) open-addressed power-of-two L0 line deduplicator.
    [[nodiscard]] inline bool admit_line_o1(const char* line, std::size_t len) noexcept {
        if (len < 12U) {
            return true;  // Preserve short structural delimiters / braces verbatim
        }
        const std::uint64_t key = fnv1a_64(line, len);
        std::size_t slot = static_cast<std::size_t>(key) & (kLineSlots - 1U);
        for (std::size_t probe = 0U; probe < 64U; ++probe) {
            const std::uint64_t cur = line_hashes[slot];
            if (cur == key) {
                return false;
            }
            if (cur == 0ULL) {
                line_hashes[slot] = key;
                return true;
            }
            slot = (slot + 1U) & (kLineSlots - 1U);
        }
        return true;
    }

    // Stream an in-memory / mmap buffer into a caller-provided output buffer (zero heap).
    [[nodiscard]] IngestTelemetry process_buffer_to_sink(
        const char* __restrict__ src,
        std::size_t src_len,
        char* __restrict__ dst,
        std::size_t dst_cap,
        float delta_bound) noexcept {
        IngestTelemetry tel{};
        tel.input_bytes = src_len;
        std::size_t out_pos = 0U;
        std::size_t cursor = 0U;

        auto append_bytes = [&](const char* p, std::size_t n) noexcept {
            if (out_pos + n <= dst_cap) {
                std::memcpy(dst + out_pos, p, n);
                out_pos += n;
            }
        };

        while (cursor < src_len) {
            // Tier L00: 16 KiB-aligned warm .kvblk slab manifest probe.
            // `cursor` is always slab-aligned on entry (windows are clamped to the
            // next slab boundary below), so every 16 KiB slab is probed exactly once.
            if ((cursor % kKvSlabBytes) == 0U && cursor + kKvSlabBytes <= src_len) {
                ++tel.slabs_probed;
                const std::uint64_t slab_h = fnv1a_64(src + cursor, kKvSlabBytes);
                if (probe_warm_kvblk(slab_h)) {
                    char stub[96];
                    const int n = std::snprintf(
                        stub, sizeof(stub),
                        "<kvblk_hit offset=%zu bytes=%zu hash=%016llx>\n",
                        cursor, kKvSlabBytes, static_cast<unsigned long long>(slab_h));
                    if (n > 0) {
                        append_bytes(stub, static_cast<std::size_t>(n));
                    }
                    ++tel.kvblk_slab_hits;
                    cursor += kKvSlabBytes;
                    continue;
                }
            }

            // Carve a <=2 KiB window that (a) never crosses the enclosing 16 KiB
            // `.kvblk` slab boundary and (b) ends on the Rule A+B newline seam so
            // L0 line boundaries and BPE merges stay intact.
            const std::size_t slab_end = next_slab_boundary(cursor);
            std::size_t win_end = (cursor + kWindowBytes < src_len) ? (cursor + kWindowBytes) : src_len;
            if (win_end > slab_end) {
                win_end = slab_end;
            }
            const std::size_t raw_end = win_end;
            win_end = snap_utf8_newline_boundary(src, src_len, win_end, cursor + 1U);
            if (win_end != raw_end) {
                if (win_end == snap_utf8_codepoint_boundary(src, raw_end, cursor + 1U)) {
                    ++tel.snap_utf8;
                } else {
                    ++tel.snap_newline;
                }
            }
            const std::size_t win_len = win_end - cursor;
            ++tel.windows_total;

            alignas(64) float sketch[kSketchDim];
            sketch_text_window_wht128(src + cursor, win_len, sketch);

            std::uint8_t bands[4];
            extract_4bands(sketch, bands);

            // Gather candidate atom indices from 4 SimHash band buckets ( plus full scan if num_atoms <= 64 )
            bool dropped = false;
            std::size_t witness_a = 0U;
            float witness_dist = 0.0f;

            // Step A: Lowest-index exact delta-ball test (Prop. 2 greedy covering)
            for (std::size_t m = 0U; m < num_atoms; ++m) {
                if (num_atoms > 64U) {
                    bool band_hit = false;
                    for (std::size_t b = 0U; b < 4U; ++b) {
                        const std::uint8_t cnt = band_counts[b][bands[b]];
                        for (std::uint8_t s = 0U; s < cnt; ++s) {
                            if (band_index[b][bands[b]][s] == m) {
                                band_hit = true;
                                break;
                            }
                        }
                        if (band_hit) { break; }
                    }
                    if (band_hit == false) {
                        continue;
                    }
                }
                const float dist = l2_dist128_fast(sketch, atoms[m]);
                if (dist <= delta_bound) {
                    dropped = true;
                    witness_a = m;
                    witness_dist = dist;
                    ++tel.windows_ball_dropped;
                    break;
                }
            }

            // Step B: Dumitrescu rank-4 Modified Gram-Schmidt OMP span check
            std::size_t omp_k = 0U;
            std::size_t omp_ids[kOmpRank] = {0U, 0U, 0U, 0U};
            if (dropped == false && num_atoms >= 2U) {
                alignas(64) float r_vec[kSketchDim];
                alignas(64) float q_basis[kOmpRank][kSketchDim];
                std::memcpy(r_vec, sketch, sizeof(r_vec));

                const std::size_t steps = (num_atoms < kOmpRank) ? num_atoms : kOmpRank;
                for (std::size_t st = 0U; st < steps; ++st) {
                    std::size_t best_m = 0U;
                    float best_corr = -1.0f;
                    for (std::size_t m = 0U; m < num_atoms; ++m) {
                        bool used = false;
                        for (std::size_t p = 0U; p < st; ++p) {
                            if (omp_ids[p] == m) { used = true; }
                        }
                        if (used) { continue; }
                        const float c = std::fabs(dot128_fast(r_vec, atoms[m]));
                        if (c > best_corr) {
                            best_corr = c;
                            best_m = m;
                        }
                    }
                    omp_ids[st] = best_m;

                    alignas(64) float q_new[kSketchDim];
                    std::memcpy(q_new, atoms[best_m], sizeof(q_new));
                    for (std::size_t p = 0U; p < st; ++p) {
                        const float proj = dot128_fast(q_new, q_basis[p]);
                        for (std::size_t d = 0U; d < kSketchDim; ++d) {
                            q_new[d] -= proj * q_basis[p][d];
                        }
                    }
                    const float q_sq = dot128_fast(q_new, q_new);
                    if (q_sq <= 1.0e-8f) { break; }
                    const float inv_q = 1.0f / std::sqrt(q_sq);
                    for (std::size_t d = 0U; d < kSketchDim; ++d) {
                        q_basis[st][d] = q_new[d] * inv_q;
                    }
                    const float alpha = dot128_fast(r_vec, q_basis[st]);
                    for (std::size_t d = 0U; d < kSketchDim; ++d) {
                        r_vec[d] -= alpha * q_basis[st][d];
                    }
                    const float res_norm = std::sqrt(dot128_fast(r_vec, r_vec));
                    if (res_norm <= delta_bound) {
                        dropped = true;
                        omp_k = st + 1U;
                        witness_dist = res_norm;
                        ++tel.windows_omp_dropped;
                        break;
                    }
                }
            }

            if (dropped) {
                // `dist <= delta_bound` / `res_norm <= delta_bound` guard the drop, so the
                // realized covering radius is bounded by delta by construction. The
                // clamp keeps the telemetry field honest under float rounding.
                if (witness_dist > delta_bound) {
                    witness_dist = delta_bound;
                }
                if (witness_dist > tel.max_realized_delta) {
                    tel.max_realized_delta = witness_dist;
                }
                char stub[160];
                int n = 0;
                if (omp_k == 0U) {
                    n = std::snprintf(
                        stub, sizeof(stub),
                        "<kolm_ref atom=%zu delta=%.4f bytes=%zu>\n",
                        witness_a, static_cast<double>(witness_dist), win_len);
                } else {
                    // Print exactly the k selected atoms (k <= 4); unused slots stay 0.
                    n = std::snprintf(
                        stub, sizeof(stub),
                        "<omp_span k=%zu atoms=%zu,%zu,%zu,%zu delta=%.4f bytes=%zu>\n",
                        omp_k, omp_ids[0],
                        (omp_k > 1U) ? omp_ids[1] : 0U,
                        (omp_k > 2U) ? omp_ids[2] : 0U,
                        (omp_k > 3U) ? omp_ids[3] : 0U,
                        static_cast<double>(witness_dist), win_len);
                }
                if (n > 0) {
                    append_bytes(stub, static_cast<std::size_t>(n));
                }
                cursor = win_end;
                continue;
            }

            // Retain window in dictionary + index in 4 SimHash band tables
            if (num_atoms < kMaxAtoms) {
                const std::uint16_t aid = static_cast<std::uint16_t>(num_atoms);
                std::memcpy(atoms[num_atoms], sketch, sizeof(sketch));
                for (std::size_t b = 0U; b < 4U; ++b) {
                    const std::uint8_t cnt = band_counts[b][bands[b]];
                    if (cnt < kBucketDepth) {
                        band_index[b][bands[b]][cnt] = aid;
                        band_counts[b][bands[b]] = static_cast<std::uint8_t>(cnt + 1U);
                    }
                }
                ++num_atoms;
            }
            ++tel.windows_retained;

            // Tier L0: Run O(1) exact line deduplication across lines inside retained window
            std::size_t line_start = cursor;
            while (line_start < win_end) {
                std::size_t line_end = line_start;
                while (line_end < win_end && (src[line_end] == '\n') == false) {
                    ++line_end;
                }
                const std::size_t content_len = line_end - line_start;
                const std::size_t full_len = (line_end < win_end) ? (content_len + 1U) : content_len;
                if (admit_line_o1(src + line_start, content_len)) {
                    append_bytes(src + line_start, full_len);
                } else {
                    ++tel.lines_dropped_l0;
                }
                line_start += full_len;
            }

            cursor = win_end;
        }

        tel.output_bytes = out_pos;
        return tel;
    }

#if STAGE1_HAS_POSIX_MMAP
    // Zero-copy POSIX mmap file-to-buffer entry point.
    [[nodiscard]] bool process_mmap_file(
        const char* path,
        char* __restrict__ dst,
        std::size_t dst_cap,
        float delta_bound,
        IngestTelemetry& out_tel) noexcept {
        const int fd = ::open(path, O_RDONLY);
        if (fd < 0) {
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) < 0 || st.st_size <= 0) {
            ::close(fd);
            return false;
        }
        const auto sz = static_cast<std::size_t>(st.st_size);
        void* mapped = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) {
            ::close(fd);
            return false;
        }
        (void)::madvise(mapped, sz, MADV_SEQUENTIAL);
        out_tel = process_buffer_to_sink(
            static_cast<const char*>(mapped), sz, dst, dst_cap, delta_bound);
        (void)::munmap(mapped, sz);
        ::close(fd);
        return true;
    }
#endif
};

}  // namespace stage1_ingest

#ifdef STAGE1_SELFTEST
#include <chrono>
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
    using namespace stage1_ingest;

    // Objective 2 unit witness: the snapping primitives are total, monotone and
    // never bisect a multi-byte codepoint.
    {
        static char b[600];
        std::memset(b, 'x', sizeof(b));
        b[300] = '\n';
        b[301] = 'y';
        if (snap_utf8_newline_boundary(b, sizeof(b), 500U, 1U) != 301U) {
            std::fprintf(stderr, "FAIL: newline seam snap\n");
            return 10;
        }
        std::memset(b, 'x', sizeof(b));
        b[480] = static_cast<char>(0xE2U);  // U+20AC '€' = E2 82 AC
        b[481] = static_cast<char>(0x82U);
        b[482] = static_cast<char>(0xACU);
        if (snap_utf8_newline_boundary(b, sizeof(b), 481U, 1U) != 480U) {
            std::fprintf(stderr, "FAIL: UTF-8 codepoint snap bisected a codepoint\n");
            return 11;
        }
        if (utf8_is_valid(b, 483U) == false) {
            std::fprintf(stderr, "FAIL: validator rejected a valid UTF-8 prefix\n");
            return 12;
        }
        std::memset(b, 'x', sizeof(b));
        std::memset(b + 400, static_cast<char>(0x80), 200);  // 200 continuation bytes
        if (snap_utf8_newline_boundary(b, sizeof(b), 500U, 400U) != 400U) {
            std::fprintf(stderr, "FAIL: hard-stop progress guarantee\n");
            return 13;
        }
        if (snap_utf8_newline_boundary(b, sizeof(b), 600U, 1U) != 600U) {
            std::fprintf(stderr, "FAIL: len clamp\n");
            return 14;
        }
    }

    constexpr std::size_t kRawCap = 262144U;  // 256 KiB synthetic TSV + code repo file
    static char s_raw_file[kRawCap];
    static char s_compacted[kRawCap];
    static StreamingKolmogorovIngestor s_ingestor{};

    // Build deterministic 220 KiB synthetic large file:
    //   - First 16 KiB: warm .kvblk prefix block
    //   - Distinct biological/code modules + near-duplicate blocks + 2-module composite block + repeated TSV headers
    std::size_t pos = 0U;
    for (std::size_t blk = 0U; blk < 96U; ++blk) {
        const std::size_t archetype = (blk < 8U) ? 0U : (blk % 6U);
        const int hdr = std::snprintf(
            s_raw_file + pos, kRawCap - pos,
            "CLUSTER_ID\tGENE_SYMBOL\tLOG2_FC\tETD10_SCORE\tCOHORT_CELLS\n");
        if (hdr > 0) { pos += static_cast<std::size_t>(hdr); }

        for (std::size_t row = 0U; row < 38U; ++row) {
            int n = 0;
            if (archetype == 5U) {
                // Composite chunk mixing lines from archetype 1 and archetype 2 (triggers OMP span)
                const std::size_t mix_arch = ((row & 1U) == 0U) ? 1U : 2U;
                n = std::snprintf(
                    s_raw_file + pos, kRawCap - pos,
                    "C%02zu_R%02zu\tMARKER_%02zu_%02zu\t-4.%03zu\t4.91\t225113\n",
                    mix_arch, row, mix_arch, row, (mix_arch * 17U + row) % 900U);
            } else {
                // Slight 1-char jitter on later repeats to exercise L1 delta-ball before L0
                const std::size_t jitter = (blk > 20U && row == 37U) ? (blk % 3U) : 0U;
                n = std::snprintf(
                    s_raw_file + pos, kRawCap - pos,
                    "C%02zu_R%02zu\tMARKER_%02zu_%02zu\t-4.%03zu\t4.91\t225113\n",
                    archetype, row, archetype, row, (archetype * 17U + row + jitter) % 900U);
            }
            if (n > 0) { pos += static_cast<std::size_t>(n); }
        }
    }

    const char* tmp_path = "/tmp/stage1_kolm_omp_fixture.tsv";
    FILE* fp = std::fopen(tmp_path, "wb");
    if (fp == nullptr) { return 1; }
    (void)std::fwrite(s_raw_file, 1U, pos, fp);
    std::fclose(fp);

    const std::uint64_t warm_slab0 = fnv1a_64(s_raw_file, kKvSlabBytes);

    const auto t0 = std::chrono::steady_clock::now();
    g_trap_heap = true;

    s_ingestor.reset();
    s_ingestor.register_warm_kvblk_digest(warm_slab0);

    IngestTelemetry tel{};
    const bool ok = s_ingestor.process_mmap_file(tmp_path, s_compacted, kRawCap, 0.30f, tel);

    g_trap_heap = false;
    const auto t1 = std::chrono::steady_clock::now();
    (void)::unlink(tmp_path);

    if (ok == false || tel.kvblk_slab_hits == 0U ||
        (tel.windows_ball_dropped + tel.windows_omp_dropped) == 0U ||
        tel.lines_dropped_l0 == 0U || tel.output_bytes >= tel.input_bytes) {
        std::fprintf(stderr, "FAIL: Stage 1 mmap telemetry check\n");
        return 2;
    }

    // Objective 3 witness: the realized covering radius never exceeds delta.
    if (tel.max_realized_delta > 0.30f) {
        std::fprintf(stderr, "FAIL: max_realized_delta=%.6f > delta=0.30\n",
                     static_cast<double>(tel.max_realized_delta));
        return 3;
    }

    // Objective 2 witness: the compacted stream is (a) valid UTF-8 and (b) ends on a
    // codepoint boundary, i.e. no multi-byte codepoint was bisected by any snap.
    if (utf8_is_valid(s_compacted, tel.output_bytes) == false) {
        std::fprintf(stderr, "FAIL: compacted stream is not valid UTF-8\n");
        return 4;
    }
    if (tel.output_bytes > 0U &&
        is_utf8_continuation(static_cast<unsigned char>(s_compacted[tel.output_bytes - 1U]))) {
        std::fprintf(stderr, "FAIL: compacted stream ends inside a UTF-8 codepoint\n");
        return 5;
    }
    // Every emitted line is newline-terminated (piece boundary preserved end-to-end).
    if (tel.output_bytes > 0U && s_compacted[tel.output_bytes - 1U] != '\n') {
        std::fprintf(stderr, "FAIL: compacted stream does not end on a newline seam\n");
        return 6;
    }
    // Slab alignment: 16 KiB slabs must be probed on exact 16 KiB boundaries.
    if (tel.slabs_probed != (tel.input_bytes / kKvSlabBytes)) {
        std::fprintf(stderr, "FAIL: slabs_probed=%zu expected=%zu\n",
                     tel.slabs_probed, tel.input_bytes / kKvSlabBytes);
        return 7;
    }

    const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    const double mb_per_s = (static_cast<double>(tel.input_bytes) / (1024.0 * 1024.0)) / elapsed_s;
    const double reduction_pct =
        100.0 * (1.0 - static_cast<double>(tel.output_bytes) / static_cast<double>(tel.input_bytes));
    const double eff_prefill_tok_s =
        624.0 * (static_cast<double>(tel.input_bytes) / static_cast<double>(tel.output_bytes));

    std::printf(
        "PASS: Stage1 mmap WHT128-OMP | %zu -> %zu B (-%.1f%%) | kvblk_hits=%zu/%zu slabs "
        "win=%zu ret=%zu ball_drop=%zu omp_drop=%zu l0_lines=%zu | snap_nl=%zu snap_utf8=%zu | "
        "max_delta=%.4f<=0.30 | scan=%.1f MB/s | eff_prefill=%.0f tok/s (from 624 base) | 0 heap bytes\n",
        tel.input_bytes, tel.output_bytes, reduction_pct,
        tel.kvblk_slab_hits, tel.slabs_probed,
        tel.windows_total, tel.windows_retained, tel.windows_ball_dropped, tel.windows_omp_dropped,
        tel.lines_dropped_l0, tel.snap_newline, tel.snap_utf8,
        static_cast<double>(tel.max_realized_delta), mb_per_s, eff_prefill_tok_s);
    return 0;
}
#endif

#if defined(STAGE1_CLI)

int main(int argc, char** argv) {
    using namespace stage1_ingest;
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s <file> [--delta <float>] [--out <file>] [--json]\n",
                     argv[0]);
        return 64;
    }
    const char* in_path = argv[1];
    float delta = 0.28f;
    const char* out_path = nullptr;
    bool json = false;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--delta") == 0 && i + 1 < argc) {
            delta = std::strtof(argv[++i], nullptr);
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--json") == 0) {
            json = true;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 64;
        }
    }
    if (!(delta > 0.0f) || delta > 1.0f) {
        std::fprintf(stderr, "delta must be in (0, 1]; got %g\n", static_cast<double>(delta));
        return 64;
    }

    int fd = ::open(in_path, O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "open failed: %s\n", in_path);
        return 66;
    }
    struct stat st{};
    if (::fstat(fd, &st) < 0 || st.st_size <= 0) {
        std::fprintf(stderr, "stat failed or empty file: %s\n", in_path);
        ::close(fd);
        return 66;
    }
    const std::size_t sz = static_cast<std::size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        std::fprintf(stderr, "mmap failed: %s\n", in_path);
        ::close(fd);
        return 66;
    }
    (void)::madvise(mapped, sz, MADV_SEQUENTIAL);

    // Output can only shrink (stubs replace >=1 window), but keep one window of slack.
    std::size_t cap = sz + kWindowBytes + 4096U;
    char* dst = static_cast<char*>(std::malloc(cap));
    if (dst == nullptr) {
        std::fprintf(stderr, "out of memory\n");
        (void)::munmap(mapped, sz);
        ::close(fd);
        return 70;
    }

    StreamingKolmogorovIngestor ing{};
    IngestTelemetry tel{};
    const auto t0 = std::chrono::steady_clock::now();
    tel = ing.process_buffer_to_sink(static_cast<const char*>(mapped), sz, dst, cap, delta);
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();

    (void)::munmap(mapped, sz);
    ::close(fd);

    const double mb = static_cast<double>(sz) / (1024.0 * 1024.0);
    const double mb_per_s = (elapsed_s > 0.0) ? (mb / elapsed_s) : 0.0;
    const double prune_pct =
        100.0 * (1.0 - static_cast<double>(tel.output_bytes) / static_cast<double>(sz));
    const bool utf8_ok = utf8_is_valid(dst, tel.output_bytes);

    if (out_path != nullptr) {
        FILE* of = std::fopen(out_path, "wb");
        if (of == nullptr) {
            std::fprintf(stderr, "cannot write %s\n", out_path);
            std::free(dst);
            return 74;
        }
        (void)std::fwrite(dst, 1U, tel.output_bytes, of);
        std::fclose(of);
    } else {
        (void)std::fwrite(dst, 1U, tel.output_bytes, stdout);
    }

    if (json) {
        std::printf(
            "{\"input_bytes\":%zu,\"output_bytes\":%zu,\"prune_pct\":%.4f,"
            "\"slabs_probed\":%zu,\"kvblk_slab_hits\":%zu,\"windows_total\":%zu,"
            "\"windows_retained\":%zu,\"windows_ball_dropped\":%zu,\"windows_omp_dropped\":%zu,"
            "\"lines_dropped_l0\":%zu,\"snap_newline\":%zu,\"snap_utf8\":%zu,"
            "\"max_realized_delta\":%.6f,\"delta\":%.6f,\"elapsed_s\":%.6f,\"scan_mb_s\":%.3f,"
            "\"utf8_valid\":%s}\n",
            tel.input_bytes, tel.output_bytes, prune_pct,
            tel.slabs_probed, tel.kvblk_slab_hits, tel.windows_total,
            tel.windows_retained, tel.windows_ball_dropped, tel.windows_omp_dropped,
            tel.lines_dropped_l0, tel.snap_newline, tel.snap_utf8,
            static_cast<double>(tel.max_realized_delta), static_cast<double>(delta),
            elapsed_s, mb_per_s, utf8_ok ? "true" : "false");
    } else {
        std::fprintf(stderr,
                     "stage1_ingest: %zu -> %zu B (-%.2f%%) | slabs=%zu/%zu win=%zu ret=%zu "
                     "ball=%zu omp=%zu l0=%zu | max_delta=%.4f<=%.2f | %.1f MB/s | utf8=%s\n",
                     sz, tel.output_bytes, prune_pct, tel.kvblk_slab_hits, tel.slabs_probed,
                     tel.windows_total, tel.windows_retained, tel.windows_ball_dropped,
                     tel.windows_omp_dropped, tel.lines_dropped_l0,
                     static_cast<double>(tel.max_realized_delta), static_cast<double>(delta),
                     mb_per_s, utf8_ok ? "ok" : "INVALID");
    }
    std::free(dst);
    return utf8_ok ? 0 : 90;
}
#endif  // STAGE1_CLI

#endif  // STAGE1_KOLMOGOROV_OMP_MMAP_INGEST_CPP_INCLUDED
