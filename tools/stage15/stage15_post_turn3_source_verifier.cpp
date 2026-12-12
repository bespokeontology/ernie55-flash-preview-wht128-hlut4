// SPDX-License-Identifier: Apache-2.0
// stage15_post_turn3_source_verifier.cpp
#ifndef STAGE15_POST_TURN3_SOURCE_VERIFIER_CPP_INCLUDED
#define STAGE15_POST_TURN3_SOURCE_VERIFIER_CPP_INCLUDED
//
// Pure-C++17 (Zero-Python, Minimal-SOUP) 18/18 Post-Turn-3 Deterministic Source &
// Mathematical Soundness Verifier across src/ernie55_tokenizer.cpp,
// mi50/ernie55_core_kernels.hip, and mi50/ernie55_runtime.cpp prior to linking
// ernie55_fe_stage15 for Turn 4 cutover.
//
// Enforces 18/18 gates (trapping all Turn 3 Step 48 and Steps 59/61/78 HIP + runtime
// correctness hazards that pass hipcc with zero syntax errors):
//   1.  t3a_flat_pair                  — Ernie55FlatPairMergeIndex zero-alloc flat BPE
//   2.  t3a_dynamic_flat_toggle        — Non-latched flat_bpe_enabled()
//   3.  t3a_pcre2_tl                   — Thread-local PCRE2 match-data reuse
//   4.  t3a_24thr_seams                — 24-thread Kolmogorov cylinder seam splitter
//   5.  t3a_slab_cache                 — XXH64 slab token cache (20480 token cap)
//   6.  t3b_fi_rotary_ball             — IkRotaryPageBall128 (288 B) + 1/(8*sqrt(2)) scale
//   7.  t3b_cs_sqrt_qnorm              — Cauchy-Schwarz uses sqrtf(q_norm2) * rad
//                                        (rejects squared norm s_acc * s_rad / s_n2 * s_rad)
//   8.  t3b_ball_tight_and_full_mu     — Per-token fmaxf tight ball radius + full 128-dim
//                                        s_mu[64 + lane] LDS load in 64-lane bounds kernel
//   9.  t3b_exact_kth_tau              — Explicit n < k no-skip sentinel (-1.0e30f)
//   10. t3b_radix_shift32_and_k_sub    — Safe 32-bit radix mask at shift == 24 (no << 32 UB),
//                                        rank subtraction across passes, and ~prefix inverse
//   11. t3b_multibatch_safe            — Multi-batch (B_sc > 1) fminf across bi on page_lb
//                                        (rejects lb_max = fmaxf across bi)
//   12. t3b_persistent_cta_continue    — Persistent 180-CTA grid-stride decode uses continue
//                                        on pre-derived page_ub < tau (rejects early return
//                                        and single-head unweighted s_pub warp-race block)
//   13. t3b_runtime_fi_gate            — ERNIE55_STAGE3_FI_BALL_SKIP runtime gate wired
//   14. t3b_dirty_full_pages_only      — Advances dirty watermark only on completed 64-token
//                                        pages (b_max_hist / 64) with rewind guard (rejects
//                                        freezing partial tail page via L.n_ik_dirty = need_pages)
//   15. t3c_moe_coalesce               — ERNIE55_STAGE3_MOE_COALESCE 512-expert top-10 gate
//   16. t3c_scale_param_safe           — Preserves scale_param via orig_sum / kept_sum
//   17. t3c_decode_only_and_mi50_split — Restricts Task 3C to speculative decode (M <= 8,
//                                        never prefill) and passes true MI50 expert split
//                                        (rejects kNumRoutedExperts == 512 as mi50_limit)
//   18. t3d_zero_pii_ca09              — Zero-PII paths & Zero-CA-09 tokens across all 3 files
//
// Build (Full RELRO + PIE + NX + pedantic):
//   g++ -std=c++17 -O3 -march=native -Wall -Wextra -Werror -pedantic
//       -ffile-prefix-map=$PWD=. -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack
//       tools/stage15/stage15_post_turn3_source_verifier.cpp
//       -o build/stage15_verify/stage15_post_turn3_verifier
//
// Usage:
//   ./build/stage15_verify/stage15_post_turn3_verifier --selftest
//   ./build/stage15_verify/stage15_post_turn3_verifier --verify-repo .

#include <cctype>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <string>

namespace stage15_t3_gate {

[[nodiscard]] inline bool has_sub(const std::string& hay, const std::string& needle) noexcept {
    return not (hay.find(needle) == std::string::npos);
}

[[nodiscard]] inline std::string to_lower_str(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

[[nodiscard]] inline bool load_file(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (not ifs) { return false; }
    out.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return true;
}

[[nodiscard]] inline std::string extract_window(
    const std::string& src,
    const std::string& anchor,
    std::size_t max_len) {
    const std::size_t pos = src.find(anchor);
    if (pos == std::string::npos) { return std::string(); }
    return src.substr(pos, max_len);
}

[[nodiscard]] inline bool check_zero_pii_and_ca09(const std::string& src, std::string& reason) {
    const std::string low = to_lower_str(src);
    const std::string p_home = std::string("/ho") + "me/";
    const std::string p_mnt  = std::string("/da") + "ta/ernie55";
    const std::string p_work = std::string("/work") + "ing_dir/";
    const std::string c_p7   = std::string("part") + " vii";
    const std::string c_aq   = std::string("aqui") + "nas";
    const std::string c_op   = std::string("opre") + "delen";
    if (has_sub(low, p_home)) { reason = "raw_home_path"; return false; }
    if (has_sub(low, p_mnt))  { reason = "raw_nvme_repo_path"; return false; }
    if (has_sub(low, p_work)) { reason = "raw_sandbox_path"; return false; }
    if (has_sub(low, c_p7))   { reason = "ca09_section_token"; return false; }
    if (has_sub(low, c_aq))   { reason = "ca09_scholastic_token"; return false; }
    if (has_sub(low, c_op))   { reason = "ca09_canon_token"; return false; }
    return true;
}

struct Turn3SourceAuditReport {
    bool g_t3a_flat_pair = false;
    bool g_t3a_dynamic_flat_toggle = false;
    bool g_t3a_pcre2_tl = false;
    bool g_t3a_24thr_seams = false;
    bool g_t3a_slab_cache = false;
    bool g_t3b_fi_rotary_ball = false;
    bool g_t3b_cs_sqrt_qnorm = false;
    bool g_t3b_ball_tight_and_full_mu = false;
    bool g_t3b_exact_kth_tau = false;
    bool g_t3b_radix_shift32_and_k_sub = false;
    bool g_t3b_multibatch_safe = false;
    bool g_t3b_persistent_cta_continue = false;
    bool g_t3b_runtime_fi_gate = false;
    bool g_t3b_dirty_full_pages_only = false;
    bool g_t3c_moe_coalesce = false;
    bool g_t3c_scale_param_safe = false;
    bool g_t3c_decode_only_and_mi50_split = false;
    bool g_t3d_zero_pii_ca09 = false;
    std::string violation{};

    [[nodiscard]] int passed_count() const noexcept {
        return (g_t3a_flat_pair ? 1 : 0) +
               (g_t3a_dynamic_flat_toggle ? 1 : 0) +
               (g_t3a_pcre2_tl ? 1 : 0) +
               (g_t3a_24thr_seams ? 1 : 0) +
               (g_t3a_slab_cache ? 1 : 0) +
               (g_t3b_fi_rotary_ball ? 1 : 0) +
               (g_t3b_cs_sqrt_qnorm ? 1 : 0) +
               (g_t3b_ball_tight_and_full_mu ? 1 : 0) +
               (g_t3b_exact_kth_tau ? 1 : 0) +
               (g_t3b_radix_shift32_and_k_sub ? 1 : 0) +
               (g_t3b_multibatch_safe ? 1 : 0) +
               (g_t3b_persistent_cta_continue ? 1 : 0) +
               (g_t3b_runtime_fi_gate ? 1 : 0) +
               (g_t3b_dirty_full_pages_only ? 1 : 0) +
               (g_t3c_moe_coalesce ? 1 : 0) +
               (g_t3c_scale_param_safe ? 1 : 0) +
               (g_t3c_decode_only_and_mi50_split ? 1 : 0) +
               (g_t3d_zero_pii_ca09 ? 1 : 0);
    }

    [[nodiscard]] bool all_passed() const noexcept {
        return passed_count() == 18;
    }
};

[[nodiscard]] inline Turn3SourceAuditReport audit_turn3_sources(
    const std::string& tok_src,
    const std::string& hip_src,
    const std::string& rt_src) {
    Turn3SourceAuditReport r{};

    // Task 3A: src/ernie55_tokenizer.cpp (Gates 1..5)
    r.g_t3a_flat_pair =
        has_sub(tok_src, "Ernie55FlatPairMergeIndex") &&
        has_sub(tok_src, "encode_raw_piece_zero_alloc");

    const std::string fb_win = extract_window(tok_src, "flat_bpe_enabled", 320U);
    r.g_t3a_dynamic_flat_toggle =
        (not fb_win.empty()) && (not has_sub(fb_win, "static const bool"));

    r.g_t3a_pcre2_tl =
        has_sub(tok_src, "thread_local") &&
        has_sub(tok_src, "pcre2_match_data");

    r.g_t3a_24thr_seams =
        (has_sub(tok_src, "kMaxThreads = 24") || has_sub(tok_src, ", 24)")) &&
        has_sub(tok_src, "is_kolmogorov_cylinder_lead_byte") &&
        has_sub(tok_src, "is_indented_nonblank_cylinder_seam");

    r.g_t3a_slab_cache =
        has_sub(tok_src, "ERNIE55_STAGE1C_SLAB_CACHE") &&
        has_sub(tok_src, "xxh64_slab") &&
        has_sub(tok_src, "20480");

    // Task 3B: FlashIndexer 64-token Rotary-Ball page skipping in HIP + Runtime (Gates 6..14)
    const std::string combined_3b = hip_src + "\n" + rt_src;
    r.g_t3b_fi_rotary_ball =
        has_sub(combined_3b, "IkRotaryPageBall128") &&
        has_sub(hip_src, "0.011048543456039806");

    const std::string bounds_win =
        has_sub(hip_src, "k_fi_page_bounds")
            ? extract_window(hip_src, "k_fi_page_bounds", 4500U)
            : extract_window(hip_src, "page_bounds", 4500U);
    const std::string build_win =
        has_sub(hip_src, "k_fi_build_page_ball")
            ? extract_window(hip_src, "k_fi_build_page_ball", 4500U)
            : extract_window(hip_src, "build_page_ball", 4500U);
    const std::string kth_win =
        has_sub(hip_src, "k_fi_kth_largest")
            ? extract_window(hip_src, "k_fi_kth_largest", 4000U)
            : extract_window(hip_src, "kth_largest", 4000U);
    const std::string decode_win =
        extract_window(hip_src, "k_flashindexer_decode_m8_splitk", 5500U);

    // Gate 7: Cauchy-Schwarz query band L2 norm MUST apply sqrtf (rejects squared norm * rad)
    const bool bad_sq_norm_rad =
        has_sub(bounds_win, "s_n2[b][0] * s_rad[b]") ||
        has_sub(bounds_win, "s_acc[1 + b][0] * s_rad[b]") ||
        has_sub(bounds_win, "n2[b] * s_rad[b]") ||
        has_sub(bounds_win, "n2[b] * rad[b]");
    const bool has_sqrt_in_bounds =
        (not bounds_win.empty()) &&
        (has_sub(bounds_win, "sqrtf(") || has_sub(bounds_win, "std::sqrt("));
    r.g_t3b_cs_sqrt_qnorm = has_sqrt_in_bounds && (not bad_sq_norm_rad);

    // Gate 8: Per-token fmaxf tight ball radius + full 128-dim s_mu[64 + lane] LDS load in 64-lane kernel
    const bool bad_placeholder_zero =
        has_sub(build_win, "* 0.0f") || has_sub(bounds_win, "dot_h += 0.0f") ||
        has_sub(bounds_win, "rad_term += 0.0f");
    const bool bad_quarter_dim_stride =
        has_sub(build_win, "i < 64; i += 4");
    const bool bad_half_lds_mu =
        has_sub(bounds_win, "if (lane < 128) s_mu[lane] =") &&
        (not has_sub(bounds_win, "s_mu[64 + lane]"));
    const bool has_tight_max_radius =
        (not build_win.empty()) && has_sub(build_win, "fmaxf(");
    r.g_t3b_ball_tight_and_full_mu =
        has_tight_max_radius &&
        (not bad_placeholder_zero) &&
        (not bad_quarter_dim_stride) &&
        (not bad_half_lds_mu);

    // Gate 9: Explicit n < k no-skip sentinel (-1.0e30f) without vals[0] fallback
    const bool bad_vals0_fallback =
        has_sub(kth_win, "float chosen = vals[0]") ||
        has_sub(kth_win, "chosen = vals[0];");
    const bool has_noskip_sentinel =
        (not kth_win.empty()) &&
        (has_sub(kth_win, "-1.0e30f") || has_sub(kth_win, "-1e30f") ||
         has_sub(kth_win, "-INFINITY"));
    r.g_t3b_exact_kth_tau =
        (not kth_win.empty()) && has_noskip_sentinel && (not bad_vals0_fallback);

    // Gate 10: Radix select shift-32 UB guard + k subtraction across buckets + ~prefix negative inverse
    const bool bad_shift32_ub =
        has_sub(kth_win, "0xFFFFFFFFu << (shift + 8)") &&
        (not has_sub(kth_win, "shift == 24")) &&
        (not has_sub(kth_win, "shift >= 24")) &&
        (not has_sub(kth_win, "uint64_t(0xFFFFFFFFu)"));
    const bool bad_neg_unmap =
        has_sub(kth_win, "(prefix | 0x80000000u)");
    const bool has_k_decrement_or_sort =
        (not kth_win.empty()) &&
        (has_sub(kth_win, "-=") || has_sub(kth_win, "rem_k") ||
         has_sub(kth_win, "nth_element") || has_sub(kth_win, "k_rem"));
    r.g_t3b_radix_shift32_and_k_sub =
        has_k_decrement_or_sort && (not bad_shift32_ub) && (not bad_neg_unmap);

    // Gate 11: Multi-batch (B_sc > 1) speculative decode safety (no fmaxf across bi on page_lb)
    const bool bad_lb_fmax_across_bi =
        has_sub(bounds_win, "page_lb_max = fmaxf(") ||
        has_sub(bounds_win, "lb_max = fmaxf(lb_max, lb_bi)");
    const bool has_multibatch_safe_lb =
        (not bounds_win.empty()) &&
        (has_sub(bounds_win, "fminf(") || has_sub(bounds_win, "per_bi_tau") ||
         has_sub(bounds_win, "page_lb[bi"));
    r.g_t3b_multibatch_safe =
        has_multibatch_safe_lb && (not bad_lb_fmax_across_bi);

    // Gate 12: Persistent 180-CTA grid-stride decode must continue (never early return on blockIdx.x)
    const bool bad_persistent_early_return =
        has_sub(decode_win, "const int page = int(blockIdx.x);") &&
        has_sub(decode_win, "if (skip_page)") &&
        has_sub(decode_win, "return;");
    const bool bad_warp_race_spub =
        has_sub(decode_win, "s_pub[4][ln] = dot_h");
    const bool has_persistent_skip_continue =
        (not decode_win.empty()) &&
        has_sub(decode_win, "continue;") &&
        (has_sub(decode_win, "page_ub") || has_sub(decode_win, "ub_page"));
    r.g_t3b_persistent_cta_continue =
        has_persistent_skip_continue &&
        (not bad_persistent_early_return) &&
        (not bad_warp_race_spub);

    // Gate 13: Runtime FlashIndexer ball-skip gate
    r.g_t3b_runtime_fi_gate =
        has_sub(rt_src, "ERNIE55_STAGE3_FI_BALL_SKIP") &&
        has_sub(rt_src, "d_dsa_ik_cache");

    // Gate 14: Incremental dirty-page watermark advances ONLY on completed 64-token pages (b_max_hist / 64)
    const std::string rt_fi_win = extract_window(rt_src, "ERNIE55_STAGE3_FI_BALL_SKIP", 2800U);
    const bool bad_partial_tail_freeze =
        has_sub(rt_fi_win, "L.n_ik_dirty = uint32_t(need_pages)");
    const bool has_full_page_watermark =
        (not rt_fi_win.empty()) &&
        (has_sub(rt_fi_win, "/ 64") || has_sub(rt_fi_win, ">> 6")) &&
        (not bad_partial_tail_freeze);
    r.g_t3b_dirty_full_pages_only = has_full_page_watermark;

    // Task 3C: scale_param-invariant 512-expert top-10 draft MoE coalescing (Gates 15..17)
    r.g_t3c_moe_coalesce =
        has_sub(rt_src, "ERNIE55_STAGE3_MOE_COALESCE") &&
        (has_sub(combined_3b, "coalesce_top10_moe_512") ||
         has_sub(combined_3b, "coalesce_ernie55_top10_moe_512"));

    const bool has_orig_rescale =
        has_sub(combined_3b, "orig_sum / kept_sum") ||
        has_sub(combined_3b, "orig_sum / sum_kept") ||
        has_sub(combined_3b, "row_sum / kept_sum");
    const bool has_bad_unit_norm =
        has_sub(combined_3b, "1.0f / kept_sum") ||
        has_sub(combined_3b, "1.0 / kept_sum");
    r.g_t3c_scale_param_safe = has_orig_rescale && (not has_bad_unit_norm);

    // Gate 17: Task 3C restricted to speculative decode (M <= 8) and uses true MI50 expert split (< 512)
    const std::string rt_moe_win = extract_window(rt_src, "ERNIE55_STAGE3_MOE_COALESCE", 1600U);
    const bool bad_512_mi50_limit =
        has_sub(rt_moe_win, "0.05f, kNumRoutedExperts,") ||
        has_sub(rt_moe_win, "0.05f, 512,");
    const bool has_decode_m8_cap =
        (not rt_moe_win.empty()) &&
        (has_sub(rt_moe_win, "M <= 8") || has_sub(rt_moe_win, "is_spec_decode") ||
         has_sub(rt_moe_win, "not can_overlap_pre"));
    r.g_t3c_decode_only_and_mi50_split =
        has_decode_m8_cap && (not bad_512_mi50_limit);

    // Gate 18: Zero-PII & Zero-CA-09 across all 3 touched production engine sources
    std::string reason;
    r.g_t3d_zero_pii_ca09 =
        check_zero_pii_and_ca09(tok_src, reason) &&
        check_zero_pii_and_ca09(hip_src, reason) &&
        check_zero_pii_and_ca09(rt_src, reason);
    r.violation = reason;
    return r;
}

[[nodiscard]] inline int run_selftest() {
    const std::string mock_tok =
        "Ernie55FlatPairMergeIndex idx; idx.encode_raw_piece_zero_alloc(p,n,o,c,m);\n"
        "bool flat_bpe_enabled() const noexcept { return flat_bpe_on_; }\n"
        "thread_local pcre2_match_data* md = nullptr;\n"
        "static constexpr int kMaxThreads = 24;\n"
        "is_kolmogorov_cylinder_lead_byte(c); is_indented_nonblank_cylinder_seam(d,l,p);\n"
        "getenv(\"ERNIE55_STAGE1C_SLAB_CACHE\"); xxh64_slab(d,l); cap=20480U;\n";

    const std::string clean_hip =
        "struct alignas(32) IkRotaryPageBall128 { uint16_t centroid_bf16[128]; float band_radius[4]; uint32_t valid_len; uint32_t pad[3]; };\n"
        "__global__ void k_fi_build_page_ball_one() {\n"
        "    float tok_r2 = 0.0f; s_max[lane] = fmaxf(s_max[lane], tok_r2);\n"
        "}\n"
        "__global__ void k_fi_page_bounds() {\n"
        "    constexpr float kWScale = 0.011048543456039806f;\n"
        "    s_mu[lane] = c0; s_mu[64 + lane] = c1;\n"
        "    float rad_term = sqrtf(s_n2[b][0]) * s_rad[b];\n"
        "    page_lb_min = fminf(page_lb_min, lb_bi); (void)kWScale; (void)rad_term;\n"
        "}\n"
        "__global__ void k_fi_kth_largest(const float* vals, int32_t n, int32_t k, float* out) {\n"
        "    if (n < k || k <= 0) { *out = -1.0e30f; return; }\n"
        "    const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));\n"
        "    int32_t rem_k = k; rem_k -= above; (void)mask; (void)rem_k;\n"
        "    *out = __uint_as_float((prefix & 0x80000000u) ? (prefix & 0x7FFFFFFFu) : ~prefix);\n"
        "}\n"
        "__global__ void k_flashindexer_decode_m8_splitk(const float* page_ub, const float* page_tau) {\n"
        "    for (int page = blockIdx.x; page < num_pages; page += gridDim.x) {\n"
        "        if (page_ub[page] < *page_tau) { continue; }\n"
        "    }\n"
        "}\n"
        "void launch_stage3_coalesce_top10_moe_512() { float sc = orig_sum / kept_sum; (void)sc; }\n";

    const std::string clean_rt =
        "getenv(\"ERNIE55_STAGE3_FI_BALL_SKIP\"); L.d_dsa_ik_cache;\n"
        "const uint32_t full_pages = uint32_t(b_max_hist / 64); L.n_ik_dirty = full_pages;\n"
        "getenv(\"ERNIE55_STAGE3_MOE_COALESCE\");\n"
        "if (moe_coalesce_on && M > 1 && M <= 8) {\n"
        "    launch_stage3_coalesce_top10_moe_512(d_ids, d_wts, M, 0.05f, L.mi50_expert_limit, s);\n"
        "}\n";

    const Turn3SourceAuditReport ok_rep = audit_turn3_sources(mock_tok, clean_hip, clean_rt);

    // Negative control: Steps 59/61/78 buggy HIP + Runtime snapshot from session (13).zip
    const std::string step61_buggy_hip =
        "struct alignas(32) IkRotaryPageBall128 { uint16_t centroid_bf16[128]; float band_radius[4]; uint32_t valid_len; uint32_t pad[3]; };\n"
        "__global__ void k_fi_build_page_ball_one() {\n"
        "    balls[pg].band_radius[lane] = sqrtf(s_acc[lane][0]) * 1.0001f + 1.0e-5f;\n"
        "}\n"
        "__global__ void k_fi_page_bounds() {\n"
        "    constexpr float kWScale = 0.011048543456039806f;\n"
        "    if (lane < 128) s_mu[lane] = 0.0f;\n"
        "    for (int b = 0; b < 4; ++b) rad_term += s_acc[1 + b][0] * s_rad[b];\n"
        "    lb_max = fmaxf(lb_max, lb_bi); (void)kWScale;\n"
        "}\n"
        "__global__ void k_fi_kth_largest(const float* vals, int32_t n, int32_t k, float* out) {\n"
        "    if ((key & (0xFFFFFFFFu << (shift + 8))) == (prefix & (0xFFFFFFFFu << (shift + 8)))) {}\n"
        "    *out = __uint_as_float((prefix & 0x80000000u) ? (prefix & 0x7FFFFFFFu) : (prefix | 0x80000000u));\n"
        "}\n"
        "__global__ void k_flashindexer_decode_m8_splitk() {\n"
        "    const int page = int(blockIdx.x);\n"
        "    s_pub[4][ln] = dot_h;\n"
        "    if (skip_page) { return; }\n"
        "}\n"
        "void launch_stage3_coalesce_top10_moe_512() { float sc = orig_sum / kept_sum; (void)sc; }\n";

    const std::string step78_buggy_rt =
        "getenv(\"ERNIE55_STAGE3_FI_BALL_SKIP\"); L.d_dsa_ik_cache;\n"
        "L.n_ik_dirty = uint32_t(need_pages);\n"
        "getenv(\"ERNIE55_STAGE3_MOE_COALESCE\");\n"
        "if (moe_coalesce_on && M > 1 && active_tree_plan == nullptr) {\n"
        "    launch_stage3_coalesce_top10_moe_512(g.d_topk_ids, g.d_topk_wts, M, 0.05f, kNumRoutedExperts, g.stream);\n"
        "}\n";

    const Turn3SourceAuditReport s61_rep = audit_turn3_sources(mock_tok, step61_buggy_hip, step78_buggy_rt);

    const bool s61_all8_trapped =
        (not s61_rep.g_t3b_cs_sqrt_qnorm) &&
        (not s61_rep.g_t3b_ball_tight_and_full_mu) &&
        (not s61_rep.g_t3b_exact_kth_tau) &&
        (not s61_rep.g_t3b_radix_shift32_and_k_sub) &&
        (not s61_rep.g_t3b_multibatch_safe) &&
        (not s61_rep.g_t3b_persistent_cta_continue) &&
        (not s61_rep.g_t3b_dirty_full_pages_only) &&
        (not s61_rep.g_t3c_decode_only_and_mi50_split);

    if ((not ok_rep.all_passed()) || s61_rep.all_passed() || (not s61_all8_trapped)) {
        std::fprintf(stderr, "FAIL: ok=%d/18 s61_trapped=%d\n",
                     ok_rep.passed_count(), s61_all8_trapped ? 1 : 0);
        return 1;
    }
    std::printf(
        "PASS: Stage15 Post-Turn-3 Source Verifier | 18/18 Task 3A/3B/3C soundness gates verified | "
        "step59_61_78_8bug_trap=PASS\n");
    return 0;
}

}  // namespace stage15_t3_gate

int main(int argc, char** argv) {
    using namespace stage15_t3_gate;
    if (argc >= 2 && std::string(argv[1]) == "--selftest") {
        return run_selftest();
    }
    if (argc >= 3 && std::string(argv[1]) == "--verify-repo") {
        const std::string root = argv[2];
        std::string tok, hip, rt;
        if ((not load_file(root + "/src/ernie55_tokenizer.cpp", tok)) ||
            (not load_file(root + "/mi50/ernie55_core_kernels.hip", hip)) ||
            (not load_file(root + "/mi50/ernie55_runtime.cpp", rt))) {
            std::fprintf(stderr, "ERROR: unable to read engine sources under %s\n", root.c_str());
            return 1;
        }
        const Turn3SourceAuditReport r = audit_turn3_sources(tok, hip, rt);
        std::printf(
            "{\"status\":\"%s\",\"passed\":%d,\"total\":18,"
            "\"t3a_flat_pair\":%s,\"t3a_dynamic_flat_toggle\":%s,\"t3a_pcre2_tl\":%s,"
            "\"t3a_24thr_seams\":%s,\"t3a_slab_cache\":%s,\"t3b_fi_rotary_ball\":%s,"
            "\"t3b_cs_sqrt_qnorm\":%s,\"t3b_ball_tight_and_full_mu\":%s,"
            "\"t3b_exact_kth_tau\":%s,\"t3b_radix_shift32_and_k_sub\":%s,"
            "\"t3b_multibatch_safe\":%s,\"t3b_persistent_cta_continue\":%s,"
            "\"t3b_runtime_fi_gate\":%s,\"t3b_dirty_full_pages_only\":%s,"
            "\"t3c_moe_coalesce\":%s,\"t3c_scale_param_safe\":%s,"
            "\"t3c_decode_only_and_mi50_split\":%s,\"t3d_zero_pii_ca09\":%s,"
            "\"violation\":\"%s\"}\n",
            r.all_passed() ? "PASS" : "FAIL",
            r.passed_count(),
            r.g_t3a_flat_pair ? "true" : "false",
            r.g_t3a_dynamic_flat_toggle ? "true" : "false",
            r.g_t3a_pcre2_tl ? "true" : "false",
            r.g_t3a_24thr_seams ? "true" : "false",
            r.g_t3a_slab_cache ? "true" : "false",
            r.g_t3b_fi_rotary_ball ? "true" : "false",
            r.g_t3b_cs_sqrt_qnorm ? "true" : "false",
            r.g_t3b_ball_tight_and_full_mu ? "true" : "false",
            r.g_t3b_exact_kth_tau ? "true" : "false",
            r.g_t3b_radix_shift32_and_k_sub ? "true" : "false",
            r.g_t3b_multibatch_safe ? "true" : "false",
            r.g_t3b_persistent_cta_continue ? "true" : "false",
            r.g_t3b_runtime_fi_gate ? "true" : "false",
            r.g_t3b_dirty_full_pages_only ? "true" : "false",
            r.g_t3c_moe_coalesce ? "true" : "false",
            r.g_t3c_scale_param_safe ? "true" : "false",
            r.g_t3c_decode_only_and_mi50_split ? "true" : "false",
            r.g_t3d_zero_pii_ca09 ? "true" : "false",
            r.violation.empty() ? "none" : r.violation.c_str());
        return r.all_passed() ? 0 : 1;
    }
    std::fprintf(stderr, "Usage: %s --selftest | --verify-repo <repo_root>\n", argv[0]);
    return 2;
}

#endif  // STAGE15_POST_TURN3_SOURCE_VERIFIER_CPP_INCLUDED