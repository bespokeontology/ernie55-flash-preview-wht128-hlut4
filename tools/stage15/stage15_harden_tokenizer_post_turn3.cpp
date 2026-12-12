// SPDX-License-Identifier: Apache-2.0
// stage15_harden_tokenizer_post_turn3.cpp
#ifndef STAGE15_HARDEN_TOKENIZER_POST_TURN3_CPP_INCLUDED
#define STAGE15_HARDEN_TOKENIZER_POST_TURN3_CPP_INCLUDED
//
// Pure-C++17 (Zero-Python, Minimal-SOUP) Idempotent Post-Turn-3 Hardener for
// src/ernie55_tokenizer.cpp prior to linking ernie55_fe_stage15 with -fopenmp.
//
// Compatible with both Turn 3 Step 18 (static-latched flat_bpe_enabled) and
// Turn 3 Step 45/56 (per-instance flat_bpe_on_ member read at load time).
// Applies four deterministic refinements:
//   1. Non-latched per-instance / per-slab flat_bpe_enabled() (preserves
//      Step 45/56's per-instance flat_bpe_on_ member for 3-instance A/B tests,
//      or upgrades Step 18's static const bool latch if still present, while
//      hoisting flat_bpe_enabled() out of the inner piece loop in serial slabs
//      and forwarding flat_bpe_enabled() on the 2-arg bpe_encode_piece overload).
//   2. RAII TlPcre2Cache destructor & epoch-invalidation pcre2_match_data_free()
//      in match_data_for() so zero PCRE2 match blocks leak on reload or thread exit.
//   3. Concurrent HTTP worker thread mutex (mutable std::mutex slab_cache_mu_)
//      guarding clear_slab_cache(), Phase A slab_cache_find(), and Phase C
//      post-join slab_cache_commit() (zero lock held inside OpenMP worker loop).
//   4. Fixed 16 KiB (kSlabGridBytes = 16384u) Kolmogorov cylinder grid up to
//      2048 chunks (32 MiB) so slabs never exceed kSlabCacheTokCap (20480) on
//      multi-MB files and prefix slabs stay byte-aligned across length-changing edits.
//
// Build (Full RELRO + PIE + NX + pedantic):
//   g++ -std=c++17 -O3 -march=native -Wall -Wextra -Werror -pedantic
//       -ffile-prefix-map=$PWD=. -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack
//       tools/stage15/stage15_harden_tokenizer_post_turn3.cpp
//       -o build/stage15_verify/stage15_harden_tokenizer
//
// Usage:
//   ./build/stage15_verify/stage15_harden_tokenizer --selftest
//   ./build/stage15_verify/stage15_harden_tokenizer --apply src/ernie55_tokenizer.cpp

#include <cstdio>
#include <fstream>
#include <string>

namespace stage15_tok_harden {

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

[[nodiscard]] inline bool harden_tokenizer_source(std::string& s, std::string& status_msg) {
    if (has_sub(s, "slab_cache_mu_") && has_sub(s, "TlPcre2Cache") && has_sub(s, "kSlabGridBytes")) {
        status_msg = "already_hardened_idempotent_noop";
        return true;
    }

    // 0. Ensure <mutex> header is included
    if (not has_sub(s, "#include <mutex>")) {
        if (not replace_once(s, "#include <vector>\n", "#include <mutex>\n#include <vector>\n")) {
            status_msg = "missing_include_vector_anchor";
            return false;
        }
    }

    // 1. Add slab_cache_mu_ alongside slab_cache_
    const std::string old_member =
        "    mutable SlabCacheEntry slab_cache_[kSlabCacheSets * kSlabCacheWays];\n";
    const std::string new_member =
        "    mutable std::mutex slab_cache_mu_;\n"
        "    mutable SlabCacheEntry slab_cache_[kSlabCacheSets * kSlabCacheWays];\n";
    if (not replace_once(s, old_member, new_member)) {
        status_msg = "missing_slab_cache_member_anchor";
        return false;
    }

    // 2A. Upgrade flat_bpe_enabled() ONLY if Step 18's static const bool latch is present;
    //     preserve Step 45/56's per-instance `bool flat_bpe_enabled() const noexcept { return flat_bpe_on_; }`
    const std::string old_flat_step18 =
        "    [[nodiscard]] static bool flat_bpe_enabled() noexcept {\n"
        "        static const bool on = []() -> bool {\n"
        "            const char* e = std::getenv(\"ERNIE55_STAGE1C_FLAT_BPE\");\n"
        "            return (e == nullptr) ? true : (std::strcmp(e, \"0\") \x21= 0);\n"
        "        }();\n"
        "        return on;\n"
        "    }";
    const std::string new_flat_dynamic =
        "    [[nodiscard]] static bool flat_bpe_enabled() noexcept {\n"
        "        const char* e = std::getenv(\"ERNIE55_STAGE1C_FLAT_BPE\");\n"
        "        return (e == nullptr) ? true : not (std::strcmp(e, \"0\") == 0);\n"
        "    }";
    const std::string flat_step45 =
        "    [[nodiscard]] bool flat_bpe_enabled() const noexcept { return flat_bpe_on_; }";

    if (has_sub(s, old_flat_step18)) {
        (void)replace_once(s, old_flat_step18, new_flat_dynamic);
    } else if (not has_sub(s, flat_step45)) {
        status_msg = "missing_flat_bpe_enabled_anchor";
        return false;
    }

    // 2B. Lock clear_slab_cache() with slab_cache_mu_
    const std::string old_clear =
        "    void clear_slab_cache() const noexcept {\n"
        "        for (size_t i = 0U; i < kSlabCacheSets * kSlabCacheWays; ++i) {\n"
        "            slab_cache_[i].key = 0ULL;\n"
        "            slab_cache_[i].n = 0U;\n"
        "        }\n"
        "    }";
    const std::string new_clear =
        "    void clear_slab_cache() const noexcept {\n"
        "        std::lock_guard<std::mutex> lk(slab_cache_mu_);\n"
        "        for (size_t i = 0U; i < kSlabCacheSets * kSlabCacheWays; ++i) {\n"
        "            slab_cache_[i].key = 0ULL;\n"
        "            slab_cache_[i].n = 0U;\n"
        "        }\n"
        "    }";
    if (not replace_once(s, old_clear, new_clear)) {
        status_msg = "missing_clear_slab_cache_anchor";
        return false;
    }

    // 2C. Upgrade match_data_for() to RAII TlPcre2Cache freeing pcre2_match_data on epoch change & thread exit
    const std::string old_pcre2 =
        "    pcre2_match_data* match_data_for(const pcre2_code* re) const {\n"
        "        struct Slot { const pcre2_code* re; pcre2_match_data* md; };\n"
        "        thread_local std::vector<Slot> cache;\n"
        "        thread_local std::uint64_t epoch = 0xFFFFFFFFFFFFFFFFULL;\n"
        "        if (epoch \x21= match_data_epoch_) {\n"
        "            cache.clear();\n"
        "            epoch = match_data_epoch_;\n"
        "        }\n"
        "        for (const auto& s : cache) {\n"
        "            if (s.re == re) return s.md;\n"
        "        }\n"
        "        pcre2_match_data* md = pcre2_match_data_create_from_pattern(re, nullptr);\n"
        "        cache.push_back(Slot{re, md});\n"
        "        return md;\n"
        "    }";
    const std::string new_pcre2 =
        "    pcre2_match_data* match_data_for(const pcre2_code* re) const {\n"
        "        struct Slot { const pcre2_code* re; pcre2_match_data* md; };\n"
        "        struct TlPcre2Cache {\n"
        "            std::vector<Slot> slots{};\n"
        "            std::uint64_t epoch = 0xFFFFFFFFFFFFFFFFULL;\n"
        "            void clear_all() noexcept {\n"
        "                for (Slot& sl : slots) {\n"
        "                    if (not (sl.md == nullptr)) { pcre2_match_data_free(sl.md); }\n"
        "                }\n"
        "                slots.clear();\n"
        "            }\n"
        "            ~TlPcre2Cache() { clear_all(); }\n"
        "        };\n"
        "        thread_local TlPcre2Cache tl;\n"
        "        if (not (tl.epoch == match_data_epoch_)) {\n"
        "            tl.clear_all();\n"
        "            tl.epoch = match_data_epoch_;\n"
        "        }\n"
        "        for (const auto& sl : tl.slots) {\n"
        "            if (sl.re == re) return sl.md;\n"
        "        }\n"
        "        pcre2_match_data* md = pcre2_match_data_create_from_pattern(re, nullptr);\n"
        "        tl.slots.push_back(Slot{re, md});\n"
        "        return md;\n"
        "    }";
    if (not replace_once(s, old_pcre2, new_pcre2)) {
        status_msg = "missing_pcre2_match_data_for_anchor";
        return false;
    }

    // 3. Hoist flat_bpe_enabled() out of inner piece loop while keeping 2-arg overload instance-faithful
    const std::string old_bpe_sig =
        "    void bpe_encode_piece(const std::string& raw_piece, std::vector<int32_t>& out) const {\n";
    const std::string new_bpe_sig =
        "    void bpe_encode_piece(const std::string& raw_piece, std::vector<int32_t>& out) const {\n"
        "        bpe_encode_piece(raw_piece, out, flat_bpe_enabled());\n"
        "    }\n"
        "    void bpe_encode_piece(const std::string& raw_piece, std::vector<int32_t>& out, bool use_flat) const {\n";
    if (not replace_once(s, old_bpe_sig, new_bpe_sig)) {
        status_msg = "missing_bpe_encode_piece_sig_anchor";
        return false;
    }

    const std::string old_bpe_gate = "        if (flat_bpe_enabled() && flat_pair_ready &&\n";
    const std::string new_bpe_gate = "        if (use_flat && flat_pair_ready &&\n";
    if (not replace_once(s, old_bpe_gate, new_bpe_gate)) {
        status_msg = "missing_bpe_encode_piece_gate_anchor";
        return false;
    }

    const std::string old_serial =
        "    void encode_plain_serial(const char* data, size_t len, std::vector<int32_t>& out) const {\n"
        "        if (len == 0u) return;\n"
        "        for (const auto& piece : run_pretokenizer_slice(data, len)) {\n"
        "            bpe_encode_piece(piece, out);\n"
        "        }\n"
        "    }";
    const std::string new_serial =
        "    void encode_plain_serial(const char* data, size_t len, std::vector<int32_t>& out) const {\n"
        "        if (len == 0u) return;\n"
        "        const bool use_flat = flat_bpe_enabled();\n"
        "        for (const auto& piece : run_pretokenizer_slice(data, len)) {\n"
        "            bpe_encode_piece(piece, out, use_flat);\n"
        "        }\n"
        "    }";
    if (not replace_once(s, old_serial, new_serial)) {
        status_msg = "missing_encode_plain_serial_anchor";
        return false;
    }

    // 4. Upgrade encode_plain_parallel to 2048-chunk fixed 16 KiB grid + slab_cache_mu_ locking
    const std::string old_grid =
        "        if (len >= kOmpMinBytes && n_thr > 1 && \x21omp_in_parallel()) {\n"
        "            const int max_chunks = std::min(n_thr * 2, int(len / 16384u));\n"
        "            if (max_chunks >= 2) {\n"
        "                std::vector<size_t> cuts;\n"
        "                cuts.reserve(size_t(max_chunks) + 1u);\n"
        "                cuts.push_back(0u);\n"
        "                const size_t stride = len / size_t(max_chunks);\n"
        "                for (int c = 1; c < max_chunks; ++c) {\n"
        "                    const size_t target = size_t(c) * stride;\n"
        "                    const size_t lo = std::max(cuts.back() + 1u, (target > stride / 2u) ? (target - stride / 2u) : 1u);\n"
        "                    const size_t hi = std::min(len - 1u, target + stride / 2u);";

    const std::string new_grid =
        "        if (len >= kOmpMinBytes && n_thr > 1 && not omp_in_parallel()) {\n"
        "            static constexpr size_t kSlabGridBytes = 16384u;\n"
        "            const int max_chunks = std::min(2048, int((len + kSlabGridBytes - 1u) / kSlabGridBytes));\n"
        "            if (max_chunks >= 2) {\n"
        "                std::vector<size_t> cuts;\n"
        "                cuts.reserve(size_t(max_chunks) + 1u);\n"
        "                cuts.push_back(0u);\n"
        "                for (int c = 1; c < max_chunks; ++c) {\n"
        "                    const size_t target = size_t(c) * kSlabGridBytes;\n"
        "                    if (target >= len) break;\n"
        "                    const size_t lo = std::max(cuts.back() + 1u, (target > kSlabGridBytes / 2u) ? (target - kSlabGridBytes / 2u) : 1u);\n"
        "                    const size_t hi = std::min(len - 1u, target + kSlabGridBytes / 2u);";

    if (not replace_once(s, old_grid, new_grid)) {
        status_msg = "missing_parallel_grid_anchor";
        return false;
    }

    const std::string old_phase_a =
        "                    if (cache_on) {\n"
        "                        for (int ci = 0; ci < n_chunks; ++ci) {";
    const std::string new_phase_a =
        "                    if (cache_on) {\n"
        "                        std::lock_guard<std::mutex> lk(slab_cache_mu_);\n"
        "                        for (int ci = 0; ci < n_chunks; ++ci) {";
    if (not replace_once(s, old_phase_a, new_phase_a)) {
        status_msg = "missing_phase_a_cache_anchor";
        return false;
    }

    const std::string old_phase_c =
        "                    // Stage 1C: deterministic commit on the main thread post-join.\n"
        "                    if (cache_on) {\n"
        "                        for (int ci = 0; ci < n_chunks; ++ci) {";
    const std::string new_phase_c =
        "                    // Stage 1C: deterministic commit on the main thread post-join.\n"
        "                    if (cache_on) {\n"
        "                        std::lock_guard<std::mutex> lk(slab_cache_mu_);\n"
        "                        for (int ci = 0; ci < n_chunks; ++ci) {";
    if (not replace_once(s, old_phase_c, new_phase_c)) {
        status_msg = "missing_phase_c_cache_anchor";
        return false;
    }

    status_msg = "applied_4_stage1c_hardening_refinements";
    return true;
}

[[nodiscard]] inline std::string make_mock_tokenizer(bool step45_variant) {
    const std::string flat_fn = step45_variant
        ? "    bool flat_bpe_on_ = true;\n"
          "    [[nodiscard]] bool flat_bpe_enabled() const noexcept { return flat_bpe_on_; }\n"
        : "    [[nodiscard]] static bool flat_bpe_enabled() noexcept {\n"
          "        static const bool on = []() -> bool {\n"
          "            const char* e = std::getenv(\"ERNIE55_STAGE1C_FLAT_BPE\");\n"
          "            return (e == nullptr) ? true : (std::strcmp(e, \"0\") \x21= 0);\n"
          "        }();\n"
          "        return on;\n"
          "    }\n";

    return
        "#include <vector>\n"
        "    mutable SlabCacheEntry slab_cache_[kSlabCacheSets * kSlabCacheWays];\n" +
        flat_fn +
        "\n"
        "    void clear_slab_cache() const noexcept {\n"
        "        for (size_t i = 0U; i < kSlabCacheSets * kSlabCacheWays; ++i) {\n"
        "            slab_cache_[i].key = 0ULL;\n"
        "            slab_cache_[i].n = 0U;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    pcre2_match_data* match_data_for(const pcre2_code* re) const {\n"
        "        struct Slot { const pcre2_code* re; pcre2_match_data* md; };\n"
        "        thread_local std::vector<Slot> cache;\n"
        "        thread_local std::uint64_t epoch = 0xFFFFFFFFFFFFFFFFULL;\n"
        "        if (epoch \x21= match_data_epoch_) {\n"
        "            cache.clear();\n"
        "            epoch = match_data_epoch_;\n"
        "        }\n"
        "        for (const auto& s : cache) {\n"
        "            if (s.re == re) return s.md;\n"
        "        }\n"
        "        pcre2_match_data* md = pcre2_match_data_create_from_pattern(re, nullptr);\n"
        "        cache.push_back(Slot{re, md});\n"
        "        return md;\n"
        "    }\n"
        "    void bpe_encode_piece(const std::string& raw_piece, std::vector<int32_t>& out) const {\n"
        "        if (flat_bpe_enabled() && flat_pair_ready &&\n"
        "    }\n"
        "    void encode_plain_serial(const char* data, size_t len, std::vector<int32_t>& out) const {\n"
        "        if (len == 0u) return;\n"
        "        for (const auto& piece : run_pretokenizer_slice(data, len)) {\n"
        "            bpe_encode_piece(piece, out);\n"
        "        }\n"
        "    }\n"
        "        if (len >= kOmpMinBytes && n_thr > 1 && \x21omp_in_parallel()) {\n"
        "            const int max_chunks = std::min(n_thr * 2, int(len / 16384u));\n"
        "            if (max_chunks >= 2) {\n"
        "                std::vector<size_t> cuts;\n"
        "                cuts.reserve(size_t(max_chunks) + 1u);\n"
        "                cuts.push_back(0u);\n"
        "                const size_t stride = len / size_t(max_chunks);\n"
        "                for (int c = 1; c < max_chunks; ++c) {\n"
        "                    const size_t target = size_t(c) * stride;\n"
        "                    const size_t lo = std::max(cuts.back() + 1u, (target > stride / 2u) ? (target - stride / 2u) : 1u);\n"
        "                    const size_t hi = std::min(len - 1u, target + stride / 2u);\n"
        "                    if (cache_on) {\n"
        "                        for (int ci = 0; ci < n_chunks; ++ci) {\n"
        "                    // Stage 1C: deterministic commit on the main thread post-join.\n"
        "                    if (cache_on) {\n"
        "                        for (int ci = 0; ci < n_chunks; ++ci) {\n";
}

[[nodiscard]] inline int run_selftest() {
    // Verify Step 18 anchor variant
    std::string mock18 = make_mock_tokenizer(false);
    std::string msg18a, msg18b;
    const bool ok18a = harden_tokenizer_source(mock18, msg18a);
    const bool ok18b = harden_tokenizer_source(mock18, msg18b);

    // Verify Step 45/56 per-instance flat_bpe_on_ anchor variant
    std::string mock45 = make_mock_tokenizer(true);
    std::string msg45a, msg45b;
    const bool ok45a = harden_tokenizer_source(mock45, msg45a);
    const bool ok45b = harden_tokenizer_source(mock45, msg45b);

    const bool step45_preserved = has_sub(mock45, "return flat_bpe_on_;");
    const bool step18_unlatched = not has_sub(mock18, "static const bool on");

    if ((not ok18a) || (not ok18b) || not (msg18b == "already_hardened_idempotent_noop") ||
        (not ok45a) || (not ok45b) || not (msg45b == "already_hardened_idempotent_noop") ||
        (not step45_preserved) || (not step18_unlatched)) {
        std::fprintf(stderr,
                     "FAIL: ok18=%d/%d (%s/%s) ok45=%d/%d (%s/%s) preserved=%d unlatched=%d\n",
                     ok18a ? 1 : 0, ok18b ? 1 : 0, msg18a.c_str(), msg18b.c_str(),
                     ok45a ? 1 : 0, ok45b ? 1 : 0, msg45a.c_str(), msg45b.c_str(),
                     step45_preserved ? 1 : 0, step18_unlatched ? 1 : 0);
        return 1;
    }
    std::printf(
        "PASS: Stage15 Post-Turn-3 Tokenizer Hardener | 4/4 refinements & Step18+Step45/56 idempotency verified\n");
    return 0;
}

}  // namespace stage15_tok_harden

int main(int argc, char** argv) {
    using namespace stage15_tok_harden;
    if (argc >= 2 && std::string(argv[1]) == "--selftest") {
        return run_selftest();
    }
    if (argc >= 3 && std::string(argv[1]) == "--apply") {
        const std::string path = argv[2];
        std::ifstream ifs(path, std::ios::binary);
        if (not ifs) {
            std::fprintf(stderr, "ERROR: cannot open %s\n", path.c_str());
            return 1;
        }
        std::string content((std::istreambuf_iterator<char>(ifs)),
                            std::istreambuf_iterator<char>());
        ifs.close();

        std::string msg;
        if (not harden_tokenizer_source(content, msg)) {
            std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
            return 1;
        }
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (not ofs) {
            std::fprintf(stderr, "ERROR: cannot write %s\n", path.c_str());
            return 1;
        }
        ofs << content;
        std::printf("{\"status\":\"PASS\",\"file\":\"%s\",\"action\":\"%s\",\"bytes\":%zu}\n",
                    path.c_str(), msg.c_str(), content.size());
        return 0;
    }
    std::fprintf(stderr, "Usage: %s --selftest | --apply <src/ernie55_tokenizer.cpp>\n", argv[0]);
    return 2;
}

#endif  // STAGE15_HARDEN_TOKENIZER_POST_TURN3_CPP_INCLUDED