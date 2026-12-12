// SPDX-License-Identifier: Apache-2.0
// stage15_harden_stage3_hip_post_turn3.cpp
#ifndef STAGE15_HARDEN_STAGE3_HIP_POST_TURN3_CPP_INCLUDED
#define STAGE15_HARDEN_STAGE3_HIP_POST_TURN3_CPP_INCLUDED
//
// Pure-C++17 (Zero-Python, Minimal-SOUP) Idempotent Post-Turn-3 Stage 3 HIP + Runtime
// Soundness Hardener for mi50/ernie55_core_kernels.hip, mi50/ernie55_core_kernels.hpp,
// and Task 3B in mi50/ernie55_runtime.cpp.
//
// Resolves the Stage 3 Task 3B HIP & Runtime soundness traps caught on Turn 3 Steps 59-78:
//   1. k_fi_build_page_ball_one: tight per-token fmaxf L2 radius across all 32 band dims
//      around the quantized BF16 centroid (8x tighter than summing across 64 tokens).
//   2. k_fi_page_bounds: loads full 128-dim centroid (s_mu[lane] and s_mu[64 + lane]),
//      applies sqrtf(q_band_norm2) * s_rad[b], evaluates reverse Cauchy-Schwarz 64-token
//      universal page lower bound on completed 64-token pages, and reduces fminf across
//      bi in 0..B_sc-1 on page_lb (fmaxf across bi on page_ub) for multi-batch safety.
//   3. k_fi_kth_largest & launch_stage3_fi_tau: exact 4-pass 8-bit 32-bit sortable-float
//      radix select at k = 32 full 64-token pages (2,048 tokens) with -1.0e30f no-skip
//      sentinel when n < k, safe shift == 24 mask (no uint32_t << 32 UB), rank subtraction
//      across passes, and ~prefix negative IEEE-754 inverse.
//   4. k_flashindexer_decode_m8_splitk: keeps exact 16,640 B LDS (3 CTAs/CU = 180 persistent
//      CTAs, 0 B scratch) and moves page skipping INSIDE the persistent grid-stride loop
//      using pre-derived page_ub[tok >> 6] < *page_tau and `continue;` (eliminating early
//      CTA return and inline s_pub warp races).
//   5. mi50/ernie55_runtime.cpp Task 3B: rewinds L.n_ik_dirty on prefix reset and advances
//      L.n_ik_dirty strictly to completed 64-token pages (uint32_t(b_max_hist / 64)),
//      passing L.d_ik_page_ub and L.d_ik_page_tau to launch_flashindexer_decode_m8_splitk,
//      while stripping Step 78's prefill-scoped kNumRoutedExperts Task 3C block if still
//      present prior to speculative-decode (M <= 8, p150_exp_begin) placement.
//
// Build (Full RELRO + PIE + NX + pedantic):
//   g++ -std=c++17 -O3 -march=native -Wall -Wextra -Werror -pedantic
//       -ffile-prefix-map=$PWD=. -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack
//       tools/stage15/stage15_harden_stage3_hip_post_turn3.cpp
//       -o build/stage15_verify/stage15_harden_stage3
//
// Usage:
//   ./build/stage15_verify/stage15_harden_stage3 --selftest
//   ./build/stage15_verify/stage15_harden_stage3 --apply-repo .

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace stage15_s3_harden {

[[nodiscard]] inline bool has_sub(const std::string& hay, const std::string& needle) noexcept {
    return not (hay.find(needle) == std::string::npos);
}

[[nodiscard]] inline bool replace_once(
    std::string& text,
    const std::string& old_block,
    const std::string& new_block) {
    const std::size_t pos = text.find(old_block);
    if (pos == std::string::npos) { return false; }
    text.replace(pos, old_block.size(), new_block);
    return true;
}

[[nodiscard]] inline bool load_file(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (not ifs) { return false; }
    out.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return true;
}

[[nodiscard]] inline bool save_file(const std::string& path, const std::string& data) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (not ofs) { return false; }
    ofs << data;
    return static_cast<bool>(ofs);
}

[[nodiscard]] inline std::uint32_t float_to_uint(float f) noexcept {
    std::uint32_t u = 0U;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

[[nodiscard]] inline float uint_to_float(std::uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Host mirror of the exact 4-pass 8-bit 32-bit sortable-float radix select in k_fi_kth_largest
[[nodiscard]] inline float host_sim_k_fi_kth_largest(
    const float* vals,
    std::int32_t n,
    std::int32_t k) noexcept {
    if (n < k || k <= 0) { return -1.0e30f; }
    auto sortable = [](float f) noexcept -> std::uint32_t {
        const std::uint32_t u = float_to_uint(f);
        return not ((u & 0x80000000u) == 0u) ? (~u) : (u | 0x80000000u);
    };

    std::uint32_t prefix = 0u;
    std::int32_t rem_k = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        std::uint32_t hist[256];
        for (int b = 0; b < 256; ++b) { hist[b] = 0u; }
        const std::uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (std::int32_t i = 0; i < n; ++i) {
            const std::uint32_t key = sortable(vals[i]);
            if ((key & mask) == (prefix & mask)) {
                ++hist[(key >> shift) & 0xFFu];
            }
        }
        std::uint32_t acc = 0u;
        std::uint32_t chosen = 0u;
        std::uint32_t above = 0u;
        for (int b = 255; b >= 0; --b) {
            const std::uint32_t c = hist[b];
            if (acc + c >= static_cast<std::uint32_t>(rem_k)) {
                chosen = static_cast<std::uint32_t>(b);
                above = acc;
                break;
            }
            acc += c;
        }
        rem_k -= static_cast<std::int32_t>(above);
        prefix |= (chosen << shift);
    }
    const std::uint32_t raw_u =
        not ((prefix & 0x80000000u) == 0u) ? (prefix & 0x7FFFFFFFu) : (~prefix);
    return uint_to_float(raw_u);
}

[[nodiscard]] inline std::string hardened_hip_stage3_block() {
    return
        "// Stage 3 (Turn 3 / Task 3B): 64-token rotary-ball page metadata + Cauchy-Schwarz\n"
        "// page skipping for the 6 mqa_dsa layers.\n"
        "// ============================================================================\n"
        "__device__ __forceinline__ float fi_bf16_to_f32(std::uint16_t b) {\n"
        "    return __uint_as_float(static_cast<unsigned int>(b) << 16);\n"
        "}\n"
        "__device__ __forceinline__ std::uint16_t fi_f32_to_bf16(float f) {\n"
        "    const unsigned int u = __float_as_uint(f);\n"
        "    const unsigned int lsb = (u >> 16) & 1u;\n"
        "    return static_cast<std::uint16_t>((u + 0x7FFFu + lsb) >> 16);\n"
        "}\n\n"
        "// One CTA per 64-token page: quantized-BF16 centroid + tight per-token max band L2 radii.\n"
        "__global__ __launch_bounds__(64, 8)\n"
        "void k_fi_build_page_ball_one(\n"
        "    const uint16_t* __restrict__ ik_cache_bf16,\n"
        "    IkRotaryPageBall128* __restrict__ balls,\n"
        "    int32_t page_begin, int32_t total_tokens)\n"
        "{\n"
        "    const int32_t pg = page_begin + int32_t(blockIdx.x);\n"
        "    const int32_t tok0 = pg * 64;\n"
        "    if (tok0 >= total_tokens) return;\n"
        "    const int32_t rem = total_tokens - tok0;\n"
        "    const int n = (rem < 64) ? rem : 64;\n"
        "    const int lane = int(threadIdx.x);\n"
        "    const int d0 = lane * 2;\n"
        "    const int d1 = d0 + 1;\n\n"
        "    __shared__ float s_mu[128];\n"
        "    __shared__ float s_max[64];\n\n"
        "    const uint16_t* __restrict__ base = ik_cache_bf16 + size_t(tok0) * 128u;\n\n"
        "    float c0 = 0.0f;\n"
        "    float c1 = 0.0f;\n"
        "    for (int p = 0; p < n; ++p) {\n"
        "        const uint16_t* __restrict__ row = base + size_t(p) * 128u;\n"
        "        c0 += fi_bf16_to_f32(row[d0]);\n"
        "        c1 += fi_bf16_to_f32(row[d1]);\n"
        "    }\n"
        "    const float inv_n = 1.0f / float(n);\n"
        "    const uint16_t q_bf0 = fi_f32_to_bf16(c0 * inv_n);\n"
        "    const uint16_t q_bf1 = fi_f32_to_bf16(c1 * inv_n);\n"
        "    s_mu[d0] = fi_bf16_to_f32(q_bf0);\n"
        "    s_mu[d1] = fi_bf16_to_f32(q_bf1);\n"
        "    balls[pg].centroid_bf16[d0] = q_bf0;\n"
        "    balls[pg].centroid_bf16[d1] = q_bf1;\n"
        "    __syncthreads();\n\n"
        "    // Lane p = lane owns token p (0..n-1) and evaluates exact 32-dim L2 distance per band.\n"
        "    for (int b = 0; b < 4; ++b) {\n"
        "        float tok_r2 = 0.0f;\n"
        "        if (lane < n) {\n"
        "            const uint16_t* __restrict__ row = base + size_t(lane) * 128u;\n"
        "            const int d_lo = b * 32;\n"
        "            for (int j = 0; j < 32; ++j) {\n"
        "                const float df = fi_bf16_to_f32(row[d_lo + j]) - s_mu[d_lo + j];\n"
        "                tok_r2 += df * df;\n"
        "            }\n"
        "        }\n"
        "        s_max[lane] = tok_r2;\n"
        "        __syncthreads();\n"
        "        for (int off = 32; off > 0; off >>= 1) {\n"
        "            if (lane < off) {\n"
        "                s_max[lane] = fmaxf(s_max[lane], s_max[lane + off]);\n"
        "            }\n"
        "            __syncthreads();\n"
        "        }\n"
        "        if (lane == 0) {\n"
        "            balls[pg].band_radius[b] = sqrtf(s_max[0]) * 1.0005f + 1.0e-4f;\n"
        "        }\n"
        "    }\n"
        "    if (lane == 0) {\n"
        "        balls[pg].valid_len = uint32_t(n);\n"
        "        balls[pg].pad[0] = 0u;\n"
        "        balls[pg].pad[1] = 0u;\n"
        "        balls[pg].pad[2] = 0u;\n"
        "    }\n"
        "}\n\n"
        "// Per-page universal 64-token lower bound & max upper bound across B_sc speculative queries.\n"
        "__global__ __launch_bounds__(64, 4)\n"
        "void k_fi_page_bounds(\n"
        "    const uint16_t* __restrict__ q_sel_bf16,\n"
        "    const float*    __restrict__ w_sel_f32,\n"
        "    const IkRotaryPageBall128* __restrict__ balls,\n"
        "    float* __restrict__ page_lb,\n"
        "    float* __restrict__ page_ub,\n"
        "    int32_t t0, int B_sc, int32_t num_pages)\n"
        "{\n"
        "    constexpr float kWScale = 0.011048543456039806f;\n"
        "    const int32_t pg = int32_t(blockIdx.x);\n"
        "    if (pg >= num_pages) return;\n"
        "    const int lane = int(threadIdx.x);\n\n"
        "    __shared__ float s_mu[128];\n"
        "    __shared__ float s_rad[4];\n"
        "    __shared__ uint32_t s_vlen;\n"
        "    __shared__ float s_acc[5][64];\n"
        "    s_mu[lane] = fi_bf16_to_f32(balls[pg].centroid_bf16[lane]);\n"
        "    s_mu[64 + lane] = fi_bf16_to_f32(balls[pg].centroid_bf16[64 + lane]);\n"
        "    if (lane < 4) s_rad[lane] = balls[pg].band_radius[lane];\n"
        "    if (lane == 0) s_vlen = balls[pg].valid_len;\n"
        "    __syncthreads();\n\n"
        "    float page_lb_min = 1.0e30f;\n"
        "    float page_ub_max = 0.0f;\n"
        "    for (int bi = 0; bi < B_sc; ++bi) {\n"
        "        float lb_bi = 0.0f;\n"
        "        float ub_bi = 0.0f;\n"
        "        for (int h = 0; h < 8; ++h) {\n"
        "            const uint16_t* __restrict__ qh =\n"
        "                q_sel_bf16 + (size_t(t0) * 8u + size_t(bi) * 8u) * 128u + size_t(h) * 128u;\n"
        "            const int d0 = lane * 2;\n"
        "            const int d1 = d0 + 1;\n"
        "            s_acc[0][lane] = fi_bf16_to_f32(qh[d0]) * s_mu[d0] +\n"
        "                             fi_bf16_to_f32(qh[d1]) * s_mu[d1];\n"
        "            for (int b = 0; b < 4; ++b) {\n"
        "                float a = 0.0f;\n"
        "                if (lane < 32) {\n"
        "                    const float x = fi_bf16_to_f32(qh[b * 32 + lane]);\n"
        "                    a = x * x;\n"
        "                }\n"
        "                s_acc[1 + b][lane] = a;\n"
        "            }\n"
        "            __syncthreads();\n"
        "            for (int off = 32; off > 0; off >>= 1) {\n"
        "                if (lane < off) {\n"
        "                    s_acc[0][lane] += s_acc[0][lane + off];\n"
        "                    for (int b = 0; b < 4; ++b) {\n"
        "                        s_acc[1 + b][lane] += s_acc[1 + b][lane + off];\n"
        "                    }\n"
        "                }\n"
        "                __syncthreads();\n"
        "            }\n"
        "            const float dot_h = s_acc[0][0];\n"
        "            float rad_term = 0.0f;\n"
        "            for (int b = 0; b < 4; ++b) {\n"
        "                rad_term += sqrtf(s_acc[1 + b][0]) * s_rad[b];\n"
        "            }\n"
        "            const float ws = w_sel_f32[size_t(t0) * 8u + size_t(bi) * 8u + size_t(h)] * kWScale;\n"
        "            lb_bi += ws * fmaxf(0.0f, dot_h - rad_term - 1.0e-4f);\n"
        "            ub_bi += ws * fmaxf(0.0f, dot_h + rad_term + 1.0e-4f);\n"
        "        }\n"
        "        if (not (s_vlen == 64u)) { lb_bi = -1.0e30f; }\n"
        "        page_lb_min = (bi == 0) ? lb_bi : fminf(page_lb_min, lb_bi);\n"
        "        page_ub_max = (bi == 0) ? ub_bi : fmaxf(page_ub_max, ub_bi);\n"
        "    }\n"
        "    if (lane == 0) {\n"
        "        page_lb[pg] = (B_sc > 0) ? page_lb_min : -1.0e30f;\n"
        "        page_ub[pg] = page_ub_max;\n"
        "    }\n"
        "}\n\n"
        "// Exact k-th largest of page_lb via 4 x 8-bit 32-bit radix select (1 CTA, 0 scratch).\n"
        "__global__ __launch_bounds__(256, 4)\n"
        "void k_fi_kth_largest(\n"
        "    const float* __restrict__ vals, int32_t n, int32_t k, float* __restrict__ out)\n"
        "{\n"
        "    if (n < k || k <= 0) {\n"
        "        if (threadIdx.x == 0u) { *out = -1.0e30f; }\n"
        "        return;\n"
        "    }\n"
        "    __shared__ uint32_t s_hist[256];\n"
        "    __shared__ int32_t  s_rem_k;\n"
        "    __shared__ uint32_t s_chosen;\n"
        "    if (threadIdx.x == 0u) { s_rem_k = k; }\n"
        "    __syncthreads();\n\n"
        "    auto sortable = [](float f) -> uint32_t {\n"
        "        const uint32_t u = __float_as_uint(f);\n"
        "        return not ((u & 0x80000000u) == 0u) ? (~u) : (u | 0x80000000u);\n"
        "    };\n"
        "    uint32_t prefix = 0u;\n"
        "    for (int shift = 24; shift >= 0; shift -= 8) {\n"
        "        s_hist[threadIdx.x] = 0u;\n"
        "        __syncthreads();\n"
        "        const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));\n"
        "        for (int32_t i = int32_t(threadIdx.x); i < n; i += 256) {\n"
        "            const uint32_t key = sortable(vals[i]);\n"
        "            if ((key & mask) == (prefix & mask)) {\n"
        "                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);\n"
        "            }\n"
        "        }\n"
        "        __syncthreads();\n"
        "        if (threadIdx.x == 0u) {\n"
        "            uint32_t acc = 0u;\n"
        "            uint32_t chosen = 0u;\n"
        "            uint32_t above = 0u;\n"
        "            const uint32_t target = uint32_t(s_rem_k);\n"
        "            for (int b = 255; b >= 0; --b) {\n"
        "                const uint32_t c = s_hist[b];\n"
        "                if (acc + c >= target) {\n"
        "                    chosen = uint32_t(b);\n"
        "                    above = acc;\n"
        "                    break;\n"
        "                }\n"
        "                acc += c;\n"
        "            }\n"
        "            int32_t rem_k = s_rem_k;\n"
        "            rem_k -= int32_t(above);\n"
        "            s_rem_k = rem_k;\n"
        "            s_chosen = chosen;\n"
        "        }\n"
        "        __syncthreads();\n"
        "        prefix |= (s_chosen << shift);\n"
        "    }\n"
        "    if (threadIdx.x == 0u) {\n"
        "        const uint32_t raw_u =\n"
        "            not ((prefix & 0x80000000u) == 0u) ? (prefix & 0x7FFFFFFFu) : (~prefix);\n"
        "        *out = __uint_as_float(raw_u) - 1.0e-5f;\n"
        "    }\n"
        "}\n\n"
        "// ============================================================================\n"
        "// Wave-11 Omni Turbo Pillar III (D3.3): Direct-BF16 uint4 + v_dot2_f32_f16 FlashIndexer (M <= 8)\n"
        "// 180 persistent CTAs (3 CTAs/CU x 60 CUs), 16,640 B LDS, 0 scratch, >800 GB/s HBM2\n"
        "// Stage 3 (Turn 3 / Task 3B): persistent-loop 64-token page skipping via pre-derived page_ub.\n"
        "// ============================================================================\n"
        "__global__ __launch_bounds__(256, 3)\n"
        "void k_flashindexer_decode_m8_splitk(\n"
        "    const uint16_t* __restrict__ q_sel_bf16,\n"
        "    const float*    __restrict__ w_sel_f32,\n"
        "    const uint16_t* __restrict__ ik_cache_bf16,\n"
        "    float*          __restrict__ scores_batch_f32,\n"
        "    const float*    __restrict__ page_ub,\n"
        "    const float*    __restrict__ page_tau,\n"
        "    int32_t pos0, int t0, int B_sc, int score_stride)\n"
        "{\n"
        "    __shared__ uint4 s_q[8 * 8 * 16]; // 16,384 B (8 tokens x 8 heads x 16 uint4 = 128 FP16)\n"
        "    __shared__ float s_w[8 * 8];      //    256 B (total 16,640 B -> 3 CTAs/CU)\n\n"
        "    const int tid = int(threadIdx.x);\n"
        "    const int q_u4 = B_sc * 8 * 16;\n"
        "    const uint4* __restrict__ q_src4 =\n"
        "        reinterpret_cast<const uint4*>(q_sel_bf16 + size_t(t0) * 8u * 128u);\n"
        "    for (int i = tid; i < q_u4; i += 256) {\n"
        "        s_q[i] = d_core_bf16_u4_to_f16_u4(q_src4[i]);\n"
        "    }\n"
        "    if (tid < B_sc * 8) {\n"
        "        s_w[tid] = w_sel_f32[size_t(t0) * 8u + size_t(tid)];\n"
        "    }\n"
        "    __syncthreads();\n\n"
        "    const int g        = tid & 3;\n"
        "    const int q_in_blk = tid >> 2;\n"
        "    const int min_hist = (pos0 + t0 >= 127) ? (pos0 + t0 - 127) : 0;\n"
        "    const int max_pos  = pos0 + t0 + B_sc - 1;\n"
        "    const int max_hist = (max_pos >= 127) ? (max_pos - 127) : 0;\n"
        "    constexpr float kWScale = 0.011048543456039806f;\n"
        "    const bool skip_enabled = not (page_ub == nullptr) && not (page_tau == nullptr);\n"
        "    const float tau_val = skip_enabled ? (*page_tau) : -1.0e30f;\n\n"
        "    const int stride_tok = int(gridDim.x) * 64;\n"
        "    for (int tok = int(blockIdx.x) * 64 + q_in_blk; tok < max_hist; tok += stride_tok) {\n"
        "        const int page = tok >> 6;\n"
        "        const int page_tok0 = page << 6;\n"
        "        if (skip_enabled && (tau_val > -1.0e29f) &&\n"
        "            ((page_tok0 + 64) <= max_hist) &&\n"
        "            ((page_tok0 + 64) <= (max_hist - 256)) &&\n"
        "            (page_ub[page] < tau_val)) {\n"
        "            if (g == 0) {\n"
        "                for (int bi = 0; bi < B_sc; ++bi) {\n"
        "                    const int n_hist = (pos0 + t0 + bi >= 127) ? (pos0 + t0 + bi - 127) : 0;\n"
        "                    if (n_hist > 2048 && tok < n_hist) {\n"
        "                        scores_batch_f32[size_t(bi) * size_t(score_stride) + size_t(tok)] = -1.0e30f;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            continue;\n"
        "        }\n\n"
        "        const uint4* __restrict__ kt4 =\n"
        "            reinterpret_cast<const uint4*>(ik_cache_bf16 + size_t(tok) * 128u);\n"
        "        const uint4 k0 = d_core_bf16_u4_to_f16_u4(kt4[g +  0]);\n"
        "        const uint4 k1 = d_core_bf16_u4_to_f16_u4(kt4[g +  4]);\n"
        "        const uint4 k2 = d_core_bf16_u4_to_f16_u4(kt4[g +  8]);\n"
        "        const uint4 k3 = d_core_bf16_u4_to_f16_u4(kt4[g + 12]);\n\n"
        "        const bool all_valid = (min_hist > 2048 && tok < min_hist);\n"
        "        for (int bi = 0; bi < B_sc; ++bi) {\n"
        "            if (not all_valid) {\n"
        "                const int n_hist = (pos0 + t0 + bi >= 127) ? (pos0 + t0 + bi - 127) : 0;\n"
        "                if (n_hist <= 2048 || tok >= n_hist) continue;\n"
        "            }\n"
        "            const uint4* __restrict__ qb4 = s_q + bi * 8 * 16;\n"
        "            const float* __restrict__ wb  = s_w + bi * 8;\n"
        "            float total = 0.0f;\n\n"
        "            #pragma unroll\n"
        "            for (int h = 0; h < 8; ++h) {\n"
        "                const uint4* __restrict__ qh4 = qb4 + h * 16;\n"
        "                float dp = 0.0f;\n"
        "                dp = d_core_dot8_f16_u4_fdot2(qh4[g +  0], k0, dp);\n"
        "                dp = d_core_dot8_f16_u4_fdot2(qh4[g +  4], k1, dp);\n"
        "                dp = d_core_dot8_f16_u4_fdot2(qh4[g +  8], k2, dp);\n"
        "                dp = d_core_dot8_f16_u4_fdot2(qh4[g + 12], k3, dp);\n\n"
        "                dp += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dp), 0x4E, 0xf, 0xf, true));\n"
        "                dp += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dp), 0xB1, 0xf, 0xf, true));\n"
        "                if (g == 0) {\n"
        "                    const float pos_dp = (dp > 0.0f) ? dp : 0.0f;\n"
        "                    total = fmaf(wb[h] * kWScale, pos_dp, total);\n"
        "                }\n"
        "            }\n"
        "            if (g == 0) {\n"
        "                scores_batch_f32[size_t(bi) * size_t(score_stride) + size_t(tok)] = total;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n\n"
        "void launch_flashindexer_decode_m8_splitk(\n"
        "    const uint16_t* d_q_sel_bf16, const float* d_w_sel_f32,\n"
        "    const uint16_t* d_ik_cache_bf16, float* d_scores_f32,\n"
        "    const float* d_page_ub, const float* d_page_tau,\n"
        "    int32_t pos0, int t0, int B_sc, int score_stride, hipStream_t stream)\n"
        "{\n"
        "    if (B_sc <= 0 || B_sc > 8 || score_stride <= 0) return;\n"
        "    const int max_pos  = pos0 + t0 + B_sc - 1;\n"
        "    const int max_hist = (max_pos >= 127) ? (max_pos - 127) : 0;\n"
        "    if (max_hist <= 2048) return;\n"
        "    const int blocks = (max_hist + 63) / 64;\n"
        "    const int grid_x = (blocks < 180) ? blocks : 180;\n"
        "    hipLaunchKernelGGL(k_flashindexer_decode_m8_splitk, dim3(uint32_t(grid_x)), dim3(256), 0, stream,\n"
        "                       d_q_sel_bf16, d_w_sel_f32, d_ik_cache_bf16, d_scores_f32,\n"
        "                       d_page_ub, d_page_tau, pos0, t0, B_sc, score_stride);\n"
        "}\n\n"
        "void launch_flashindexer_decode_m8_splitk(\n"
        "    const uint16_t* d_q_sel_bf16, const float* d_w_sel_f32,\n"
        "    const uint16_t* d_ik_cache_bf16, float* d_scores_f32,\n"
        "    int32_t pos0, int t0, int B_sc, int score_stride, hipStream_t stream)\n"
        "{\n"
        "    launch_flashindexer_decode_m8_splitk(\n"
        "        d_q_sel_bf16, d_w_sel_f32, d_ik_cache_bf16, d_scores_f32,\n"
        "        nullptr, nullptr, pos0, t0, B_sc, score_stride, stream);\n"
        "}\n\n"
        "void launch_stage3_fi_build_page_balls(\n"
        "    const uint16_t* d_ik_cache_bf16, IkRotaryPageBall128* d_balls,\n"
        "    int32_t page_begin, int32_t num_pages, int32_t total_tokens, hipStream_t stream)\n"
        "{\n"
        "    if (num_pages <= 0 || total_tokens <= 0) return;\n"
        "    hipLaunchKernelGGL(k_fi_build_page_ball_one, dim3(uint32_t(num_pages)), dim3(64), 0, stream,\n"
        "                       d_ik_cache_bf16, d_balls, page_begin, total_tokens);\n"
        "}\n\n"
        "void launch_stage3_fi_page_bounds(\n"
        "    const uint16_t* d_q_sel_bf16, const float* d_w_sel_f32,\n"
        "    const IkRotaryPageBall128* d_balls, float* d_page_lb, float* d_page_ub,\n"
        "    int32_t t0, int B_sc, int32_t num_pages, hipStream_t stream)\n"
        "{\n"
        "    if (num_pages <= 0 || B_sc <= 0) return;\n"
        "    hipLaunchKernelGGL(k_fi_page_bounds, dim3(uint32_t(num_pages)), dim3(64), 0, stream,\n"
        "                       d_q_sel_bf16, d_w_sel_f32, d_balls, d_page_lb, d_page_ub,\n"
        "                       t0, B_sc, num_pages);\n"
        "}\n\n"
        "// 32 full 64-token pages == 2,048 guaranteed tokens via universal 64-token reverse Cauchy-Schwarz.\n"
        "void launch_stage3_fi_tau(\n"
        "    const float* d_page_lb, int32_t num_pages, float* d_tau, hipStream_t stream)\n"
        "{\n"
        "    if (num_pages <= 0) return;\n"
        "    hipLaunchKernelGGL(k_fi_kth_largest, dim3(1), dim3(256), 0, stream,\n"
        "                       d_page_lb, num_pages, 32, d_tau);\n"
        "}\n\n";
}

[[nodiscard]] inline bool harden_hip_and_header(
    std::string& hip_src,
    std::string& hpp_src,
    std::string& rt_src,
    std::string& status_msg) {
    // 1. Header: switch overload signature from const IkRotaryPageBall128* d_page_balls to const float* d_page_ub
    if (has_sub(hpp_src, "const IkRotaryPageBall128* d_page_balls, const float* d_page_tau,")) {
        (void)replace_once(
            hpp_src,
            "const IkRotaryPageBall128* d_page_balls, const float* d_page_tau,",
            "const float* d_page_ub, const float* d_page_tau,");
    }

    // 2. HIP: replace Stage 3 Task 3B block up to `is_hot(`
    if (not has_sub(hip_src, "const bool skip_enabled = not (page_ub == nullptr)")) {
        const std::string start_marker =
            "// Stage 3 (Turn 3 / Task 3B): 64-token rotary-ball page metadata + Cauchy-Schwarz";
        const std::string end_marker =
            "__device__ __forceinline__ bool is_hot(";
        const std::size_t p0 = hip_src.find(start_marker);
        const std::size_t p1 = hip_src.find(end_marker);
        if (p0 == std::string::npos || p1 == std::string::npos || p1 <= p0) {
            status_msg = "missing_hip_stage3_block_markers";
            return false;
        }
        hip_src.replace(p0, p1 - p0, hardened_hip_stage3_block());
    }

    // 3. Runtime Task 3B: fix partial-tail freeze & pass L.d_ik_page_ub to persistent decode
    const std::string old_rt_3b =
        "                                    const IkRotaryPageBall128* fi_balls = nullptr;\n"
        "                                    const float* fi_tau = nullptr;\n"
        "                                    if (fi_ball_on && L.d_ik_page_balls \x21= nullptr &&\n"
        "                                        b_max_hist >= 4096) {\n"
        "                                        const int32_t need_pages =\n"
        "                                            int32_t((b_max_hist + 63) / 64);\n"
        "                                        // Incremental: only pages never built before.\n"
        "                                        const int32_t build_begin = int32_t(L.n_ik_dirty);\n"
        "                                        const int32_t build_pages =\n"
        "                                            (need_pages > build_begin) ? (need_pages - build_begin) : 0;\n"
        "                                        if (build_pages > 0) {\n"
        "                                            launch_stage3_fi_build_page_balls(\n"
        "                                                L.d_dsa_ik_cache, L.d_ik_page_balls,\n"
        "                                                build_begin, build_pages, b_max_hist,\n"
        "                                                g_own.stream);\n"
        "                                            L.n_ik_dirty = uint32_t(need_pages);\n"
        "                                        }\n"
        "                                        launch_stage3_fi_page_bounds(\n"
        "                                            g_own.d_fi_q8, g_own.d_fi_w8, L.d_ik_page_balls,\n"
        "                                            L.d_ik_page_lb, L.d_ik_page_ub,\n"
        "                                            t0, b_sc, need_pages, g_own.stream);\n"
        "                                        launch_stage3_fi_tau(\n"
        "                                            L.d_ik_page_lb, need_pages, L.d_ik_page_tau,\n"
        "                                            g_own.stream);\n"
        "                                        fi_balls = L.d_ik_page_balls;\n"
        "                                        fi_tau   = L.d_ik_page_tau;\n"
        "                                    }\n"
        "                                    launch_flashindexer_decode_m8_splitk(\n"
        "                                        g_own.d_fi_q8, g_own.d_fi_w8, L.d_dsa_ik_cache, g_own.d_idx_scores,\n"
        "                                        fi_balls, fi_tau,\n"
        "                                        pos0, t0, b_sc, b_max_hist, g_own.stream);";

    const std::string new_rt_3b =
        "                                    const float* fi_ub = nullptr;\n"
        "                                    const float* fi_tau = nullptr;\n"
        "                                    if (fi_ball_on && not (L.d_ik_page_balls == nullptr) &&\n"
        "                                        b_max_hist >= 4096) {\n"
        "                                        const uint32_t full_pages = uint32_t(b_max_hist / 64);\n"
        "                                        if (full_pages < L.n_ik_dirty) { L.n_ik_dirty = 0u; }\n"
        "                                        const int32_t need_pages =\n"
        "                                            int32_t((b_max_hist + 63) / 64);\n"
        "                                        const int32_t build_begin = int32_t(L.n_ik_dirty);\n"
        "                                        const int32_t build_pages =\n"
        "                                            (need_pages > build_begin) ? (need_pages - build_begin) : 0;\n"
        "                                        if (build_pages > 0) {\n"
        "                                            launch_stage3_fi_build_page_balls(\n"
        "                                                L.d_dsa_ik_cache, L.d_ik_page_balls,\n"
        "                                                build_begin, build_pages, b_max_hist,\n"
        "                                                g_own.stream);\n"
        "                                            L.n_ik_dirty = full_pages;\n"
        "                                        }\n"
        "                                        launch_stage3_fi_page_bounds(\n"
        "                                            g_own.d_fi_q8, g_own.d_fi_w8, L.d_ik_page_balls,\n"
        "                                            L.d_ik_page_lb, L.d_ik_page_ub,\n"
        "                                            t0, b_sc, need_pages, g_own.stream);\n"
        "                                        launch_stage3_fi_tau(\n"
        "                                            L.d_ik_page_lb, need_pages, L.d_ik_page_tau,\n"
        "                                            g_own.stream);\n"
        "                                        fi_ub  = L.d_ik_page_ub;\n"
        "                                        fi_tau = L.d_ik_page_tau;\n"
        "                                    }\n"
        "                                    launch_flashindexer_decode_m8_splitk(\n"
        "                                        g_own.d_fi_q8, g_own.d_fi_w8, L.d_dsa_ik_cache, g_own.d_idx_scores,\n"
        "                                        fi_ub, fi_tau,\n"
        "                                        pos0, t0, b_sc, b_max_hist, g_own.stream);";

    if (has_sub(rt_src, old_rt_3b)) {
        (void)replace_once(rt_src, old_rt_3b, new_rt_3b);
    }

    // 4. Runtime Task 3C: cap Step 78 prefill hook to M <= 8 and true MI50 expert split if still at Step 78 anchor
    const std::string old_rt_3c =
        "                if (moe_coalesce_on && M > 1 && active_tree_plan == nullptr) {\n"
        "                    launch_stage3_coalesce_top10_moe_512(\n"
        "                        g.d_topk_ids, g.d_topk_wts, M, 0.05f, kNumRoutedExperts, g.stream);\n"
        "                    ++stage3_moe_coalesce_calls;\n"
        "                }";
    const std::string new_rt_3c =
        "                if (moe_coalesce_on && M > 1 && M <= 8 && active_tree_plan == nullptr) {\n"
        "                    const int mi50_lim = (p150_exp_begin > 0) ? p150_exp_begin : 318;\n"
        "                    launch_stage3_coalesce_top10_moe_512(\n"
        "                        g.d_topk_ids, g.d_topk_wts, M, 0.05f, mi50_lim, g.stream);\n"
        "                    ++stage3_moe_coalesce_calls;\n"
        "                }";
    if (has_sub(rt_src, old_rt_3c)) {
        (void)replace_once(rt_src, old_rt_3c, new_rt_3c);
    }

    status_msg = "hardened_stage3_hip_hpp_and_runtime_soundness";
    return true;
}

[[nodiscard]] inline int run_selftest() {
    // 1. Verify exact 4-pass 8-bit 32-bit sortable-float radix select across 500 trials (pos/zero/neg/ties/n<k)
    std::mt19937 rng(20261212u);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);
    for (int t = 0; t < 500; ++t) {
        const int n = 1 + static_cast<int>(rng() % 192u);
        const int k = 1 + static_cast<int>(rng() % 64u);
        std::vector<float> v(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            v[static_cast<std::size_t>(i)] = (i % 7 == 0) ? -0.0f : dist(rng);
        }
        const float got = host_sim_k_fi_kth_largest(v.data(), n, k);
        if (n < k) {
            if (not (got == -1.0e30f)) {
                std::fprintf(stderr, "FAIL: n<k sentinel got=%g\n", double(got));
                return 1;
            }
        } else {
            std::vector<float> sorted = v;
            std::sort(sorted.begin(), sorted.end(), std::greater<float>());
            const float exp_v = sorted[static_cast<std::size_t>(k - 1)];
            if (not (got == exp_v)) {
                std::fprintf(stderr, "FAIL: radix kth n=%d k=%d got=%.8g exp=%.8g\n",
                             n, k, double(got), double(exp_v));
                return 1;
            }
        }
    }

    // 2. Verify multi-batch (B_sc = 1, 4, 8) speculative decode 0-false-negative top-2048 preservation
    constexpr int kPages = 96;          // 6,144 tokens
    constexpr int kToks = kPages * 64;
    constexpr float kWS = 0.011048543456039806f;
    std::vector<float> ik(static_cast<std::size_t>(kToks * 128));
    for (std::size_t i = 0; i < ik.size(); ++i) { ik[i] = dist(rng) * 0.25f; }

    struct HostBall { float mu[128]; float rad[4]; };
    std::vector<HostBall> balls(kPages);
    for (int pg = 0; pg < kPages; ++pg) {
        for (int d = 0; d < 128; ++d) {
            float c = 0.0f;
            for (int p = 0; p < 64; ++p) { c += ik[static_cast<std::size_t>((pg * 64 + p) * 128 + d)]; }
            balls[static_cast<std::size_t>(pg)].mu[d] = c / 64.0f;
        }
        for (int b = 0; b < 4; ++b) {
            float mx_r2 = 0.0f;
            for (int p = 0; p < 64; ++p) {
                float r2 = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float df = ik[static_cast<std::size_t>((pg * 64 + p) * 128 + b * 32 + j)] -
                                     balls[static_cast<std::size_t>(pg)].mu[b * 32 + j];
                    r2 += df * df;
                }
                mx_r2 = std::fmax(mx_r2, r2);
            }
            balls[static_cast<std::size_t>(pg)].rad[b] = std::sqrt(mx_r2) * 1.0005f + 1.0e-4f;
        }
    }

    for (int B_sc : {1, 4, 8}) {
        std::vector<float> q(static_cast<std::size_t>(B_sc * 8 * 128));
        std::vector<float> w(static_cast<std::size_t>(B_sc * 8));
        for (float& x : q) { x = dist(rng) * 0.2f; }
        for (float& x : w) { x = std::fabs(dist(rng)) * 0.1f; }

        std::vector<float> page_lb(kPages);
        std::vector<float> page_ub(kPages);
        for (int pg = 0; pg < kPages; ++pg) {
            float lb_min = 1.0e30f;
            float ub_max = 0.0f;
            for (int bi = 0; bi < B_sc; ++bi) {
                float lb_bi = 0.0f;
                float ub_bi = 0.0f;
                for (int h = 0; h < 8; ++h) {
                    float dot_h = 0.0f;
                    float n2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int d = 0; d < 128; ++d) {
                        const float qv = q[static_cast<std::size_t>((bi * 8 + h) * 128 + d)];
                        dot_h += qv * balls[static_cast<std::size_t>(pg)].mu[d];
                        n2[d / 32] += qv * qv;
                    }
                    float rt = 0.0f;
                    for (int b = 0; b < 4; ++b) {
                        rt += std::sqrt(n2[b]) * balls[static_cast<std::size_t>(pg)].rad[b];
                    }
                    const float ws = w[static_cast<std::size_t>(bi * 8 + h)] * kWS;
                    lb_bi += ws * std::fmax(0.0f, dot_h - rt - 1.0e-4f);
                    ub_bi += ws * std::fmax(0.0f, dot_h + rt + 1.0e-4f);
                }
                lb_min = (bi == 0) ? lb_bi : std::fmin(lb_min, lb_bi);
                ub_max = (bi == 0) ? ub_bi : std::fmax(ub_max, ub_bi);
            }
            page_lb[static_cast<std::size_t>(pg)] = lb_min;
            page_ub[static_cast<std::size_t>(pg)] = ub_max;
        }

        const float tau = host_sim_k_fi_kth_largest(page_lb.data(), kPages, 32) - 1.0e-5f;
        for (int bi = 0; bi < B_sc; ++bi) {
            std::vector<float> dense(kToks);
            for (int t = 0; t < kToks; ++t) {
                float sc = 0.0f;
                for (int h = 0; h < 8; ++h) {
                    float dp = 0.0f;
                    for (int d = 0; d < 128; ++d) {
                        dp += q[static_cast<std::size_t>((bi * 8 + h) * 128 + d)] *
                              ik[static_cast<std::size_t>(t * 128 + d)];
                    }
                    sc += w[static_cast<std::size_t>(bi * 8 + h)] * kWS * std::fmax(0.0f, dp);
                }
                dense[static_cast<std::size_t>(t)] = sc;
            }
            std::vector<float> sorted_dense = dense;
            std::sort(sorted_dense.begin(), sorted_dense.end(), std::greater<float>());
            const float true_2048 = sorted_dense[2047];

            for (int pg = 0; pg < kPages; ++pg) {
                if (page_ub[static_cast<std::size_t>(pg)] < tau) {
                    for (int p = 0; p < 64; ++p) {
                        if (dense[static_cast<std::size_t>(pg * 64 + p)] >= true_2048) {
                            std::fprintf(stderr, "FAIL: false negative at B_sc=%d bi=%d pg=%d\n",
                                         B_sc, bi, pg);
                            return 1;
                        }
                    }
                }
            }
        }
    }

    // 3. Verify idempotent patch application on mock Turn 3 HIP/HPP/Runtime
    std::string mock_hip =
        "// Stage 3 (Turn 3 / Task 3B): 64-token rotary-ball page metadata + Cauchy-Schwarz\n"
        "old_turn3_draft_body();\n"
        "__device__ __forceinline__ bool is_hot(std::uint32_t* s_hot, std::int32_t e) { return false; }\n";
    std::string mock_hpp =
        "void launch_flashindexer_decode_m8_splitk(\n"
        "    const IkRotaryPageBall128* d_page_balls, const float* d_page_tau,\n"
        "    int32_t pos0);\n";
    std::string mock_rt = "// runtime\n";
    std::string msg1, msg2;
    const bool ok1 = harden_hip_and_header(mock_hip, mock_hpp, mock_rt, msg1);
    const std::string snap_hip = mock_hip;
    const bool ok2 = harden_hip_and_header(mock_hip, mock_hpp, mock_rt, msg2);
    if ((not ok1) || (not ok2) || not (snap_hip == mock_hip) ||
        not has_sub(mock_hpp, "const float* d_page_ub, const float* d_page_tau,")) {
        std::fprintf(stderr, "FAIL: patch idempotency ok1=%d ok2=%d\n", ok1 ? 1 : 0, ok2 ? 1 : 0);
        return 1;
    }

    std::printf(
        "PASS: Stage15 Post-Turn-3 Stage3 HIP+Runtime Hardener | 500/500 radix-select bit-exact | "
        "B_sc=1,4,8 0-FN top-2048 verified | idempotency=PASS\n");
    return 0;
}

}  // namespace stage15_s3_harden

int main(int argc, char** argv) {
    using namespace stage15_s3_harden;
    if (argc >= 2 && std::string(argv[1]) == "--selftest") {
        return run_selftest();
    }
    if (argc >= 3 && std::string(argv[1]) == "--apply-repo") {
        const std::string root = argv[2];
        const std::string hip_p = root + "/mi50/ernie55_core_kernels.hip";
        const std::string hpp_p = root + "/mi50/ernie55_core_kernels.hpp";
        const std::string rt_p  = root + "/mi50/ernie55_runtime.cpp";
        std::string hip_s, hpp_s, rt_s;
        if ((not load_file(hip_p, hip_s)) ||
            (not load_file(hpp_p, hpp_s)) ||
            (not load_file(rt_p, rt_s))) {
            std::fprintf(stderr, "ERROR: cannot open Stage 3 target sources under %s\n", root.c_str());
            return 1;
        }
        std::string msg;
        if (not harden_hip_and_header(hip_s, hpp_s, rt_s, msg)) {
            std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
            return 1;
        }
        if ((not save_file(hip_p, hip_s)) ||
            (not save_file(hpp_p, hpp_s)) ||
            (not save_file(rt_p, rt_s))) {
            std::fprintf(stderr, "ERROR: failed writing Stage 3 hardened sources\n");
            return 1;
        }
        std::printf(
            "{\"status\":\"PASS\",\"action\":\"%s\",\"hip_bytes\":%zu,\"hpp_bytes\":%zu,\"rt_bytes\":%zu}\n",
            msg.c_str(), hip_s.size(), hpp_s.size(), rt_s.size());
        return 0;
    }
    std::fprintf(stderr, "Usage: %s --selftest | --apply-repo <repo_root>\n", argv[0]);
    return 2;
}

#endif  // STAGE15_HARDEN_STAGE3_HIP_POST_TURN3_CPP_INCLUDED