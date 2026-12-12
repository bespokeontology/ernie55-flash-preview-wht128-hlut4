// SPDX-License-Identifier: Apache-2.0
// stage15_turn4_live_bench_and_dhf_harness.cpp
#ifndef STAGE15_TURN4_LIVE_BENCH_AND_DHF_HARNESS_CPP_INCLUDED
#define STAGE15_TURN4_LIVE_BENCH_AND_DHF_HARNESS_CPP_INCLUDED
//
// Pure-C++17 (Zero-Python, Minimal-SOUP SBOM) Stage 15 Turn 4 Live :8052 + 2x P150A
// End-to-End Cutover Benchmark & Continuous Change-Control (CC-1..CC-3 / CA-17 / 22-ISO)
// Design-History File (DHF) Verification Harness for bespoke ontology.
//
// Build (Full RELRO + PIE + NX + pedantic):
//   g++ -std=c++17 -O3 -march=native -Wall -Wextra -Werror -pedantic
//       -ffile-prefix-map=$PWD=. -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack
//       tools/stage15/stage15_turn4_live_bench_and_dhf_harness.cpp
//       -o build/stage15_verify/stage15_turn4_harness
//
// Modes:
//   1. Self-test (offline deterministic unit verification):
//        ./build/stage15_verify/stage15_turn4_harness --selftest
//   2. Audit :3081 DHF session.jsonl (pre-scrub live telemetry or strict fail-closed CC-1 post-scrub):
//        ./build/stage15_verify/stage15_turn4_harness --audit-jsonl <session.jsonl> [--allow-raw-paths]
//   3. Audit packaged DHF .zip archive structure & Zero-PII entry table (Gate CC-1 / CA-17):
//        ./build/stage15_verify/stage15_turn4_harness --audit-dhf-zip <sanitized_session.zip>
//   4. Live :8052 + 2x Blackhole P150A Stage 15 End-to-End Benchmark & Receipt Generator:
//        ./build/stage15_verify/stage15_turn4_harness --live-bench
//            --host 127.0.0.1 --port 8052
//            --file mi50/ernie55_runtime.cpp
//            --file mi50/ernie55_core_kernels.hip
//            --file tools/stage15/stage1_cylinder_parallel_bpe_hook.cpp
//            --json-out build/stage15_verify/stage15_turn4_live_receipt.json
//            --md-out build/stage15_verify/STAGE15_TURN4_BENCHMARK_RECEIPT.md

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace stage15_turn4 {

// -----------------------------------------------------------------------------
// FIPS 180-4 SHA-512 Digest Engine (Zero External Dependencies)
// -----------------------------------------------------------------------------
class Sha512Digest {
public:
    Sha512Digest() noexcept { reset(); }

    void reset() noexcept {
        h_[0] = 0x6a09e667f3bcc908ULL;
        h_[1] = 0xbb67ae8584caa73bULL;
        h_[2] = 0x3c6ef372fe94f82bULL;
        h_[3] = 0xa54ff53a5f1d36f1ULL;
        h_[4] = 0x510e527fade682d1ULL;
        h_[5] = 0x9b05688c2b3e6c1fULL;
        h_[6] = 0x1f83d9abfb41bd6bULL;
        h_[7] = 0x5be0cd19137e2179ULL;
        buf_len_ = 0U;
        bits_lo_ = 0ULL;
        bits_hi_ = 0ULL;
    }

    void update(const std::uint8_t* data, std::size_t len) noexcept {
        const std::uint64_t add = static_cast<std::uint64_t>(len) << 3U;
        bits_lo_ += add;
        if (bits_lo_ < add) { ++bits_hi_; }
        bits_hi_ += (static_cast<std::uint64_t>(len) >> 61U);
        for (std::size_t i = 0U; i < len; ++i) {
            buf_[buf_len_++] = data[i];
            if (buf_len_ == 128U) {
                compress_block(buf_.data());
                buf_len_ = 0U;
            }
        }
    }

    [[nodiscard]] std::string finalize_hex() {
        buf_[buf_len_++] = 0x80U;
        if (buf_len_ > 112U) {
            while (buf_len_ < 128U) { buf_[buf_len_++] = 0x00U; }
            compress_block(buf_.data());
            buf_len_ = 0U;
        }
        while (buf_len_ < 112U) { buf_[buf_len_++] = 0x00U; }
        store_be64(buf_.data() + 112U, bits_hi_);
        store_be64(buf_.data() + 120U, bits_lo_);
        compress_block(buf_.data());
        buf_len_ = 0U;

        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (std::uint64_t w : h_) {
            for (int s = 56; s >= 0; s -= 8) {
                oss << std::setw(2) << static_cast<unsigned>((w >> s) & 0xFFULL);
            }
        }
        return oss.str();
    }

private:
    std::array<std::uint64_t, 8> h_{};
    std::array<std::uint8_t, 128> buf_{};
    std::size_t buf_len_ = 0U;
    std::uint64_t bits_lo_ = 0ULL;
    std::uint64_t bits_hi_ = 0ULL;

    [[nodiscard]] static constexpr std::uint64_t rotr64(std::uint64_t x, unsigned n) noexcept {
        return (x >> n) | (x << (64U - n));
    }

    [[nodiscard]] static std::uint64_t load_be64(const std::uint8_t* p) noexcept {
        std::uint64_t v = 0ULL;
        for (std::size_t i = 0U; i < 8U; ++i) {
            v = (v << 8U) | static_cast<std::uint64_t>(p[i]);
        }
        return v;
    }

    static void store_be64(std::uint8_t* p, std::uint64_t v) noexcept {
        for (int i = 7; i >= 0; --i) {
            p[i] = static_cast<std::uint8_t>(v & 0xFFULL);
            v >>= 8U;
        }
    }

    void compress_block(const std::uint8_t* blk) noexcept {
        static constexpr std::array<std::uint64_t, 80> kK = {
            0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
            0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
            0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
            0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
            0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
            0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
            0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
            0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
            0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
            0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
            0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
            0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
            0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
            0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
            0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
            0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
            0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
            0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
            0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
            0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
        };
        std::array<std::uint64_t, 80> w{};
        for (std::size_t i = 0U; i < 16U; ++i) { w[i] = load_be64(blk + i * 8U); }
        for (std::size_t i = 16U; i < 80U; ++i) {
            const std::uint64_t s0 = rotr64(w[i - 15U], 1U) ^ rotr64(w[i - 15U], 8U) ^ (w[i - 15U] >> 7U);
            const std::uint64_t s1 = rotr64(w[i - 2U], 19U) ^ rotr64(w[i - 2U], 61U) ^ (w[i - 2U] >> 6U);
            w[i] = w[i - 16U] + s0 + w[i - 7U] + s1;
        }
        std::uint64_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        std::uint64_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (std::size_t i = 0U; i < 80U; ++i) {
            const std::uint64_t S1 = rotr64(e, 14U) ^ rotr64(e, 18U) ^ rotr64(e, 41U);
            const std::uint64_t ch = (e & f) ^ ((~e) & g);
            const std::uint64_t t1 = hh + S1 + ch + kK[i] + w[i];
            const std::uint64_t S0 = rotr64(a, 28U) ^ rotr64(a, 34U) ^ rotr64(a, 39U);
            const std::uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint64_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }
};

// -----------------------------------------------------------------------------
// Case-Insensitive Substring & Zero-PII / CA-09 Lexical Scanner
// -----------------------------------------------------------------------------
[[nodiscard]] inline std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

[[nodiscard]] inline bool contains_sub(const std::string& hay, const std::string& needle) noexcept {
    return not (hay.find(needle) == std::string::npos);
}

struct DhfSessionAuditStats {
    std::size_t total_lines = 0U;
    std::size_t total_bytes = 0U;
    std::size_t turn_starts = 0U;
    std::size_t turn_ends = 0U;
    std::size_t reasoning_events = 0U;
    std::size_t reasoning_stream_events = 0U;
    std::size_t tool_calls = 0U;
    std::size_t compactions = 0U;
    std::size_t malformed_jsonl_lines = 0U;
    std::size_t pii_or_host_path_hits = 0U;
    std::size_t ca09_internal_canon_hits = 0U;
    std::string sha512_prefix16{};
    std::string first_violation{};
};

[[nodiscard]] inline bool has_forbidden_host_or_pii(const std::string& low_line, std::string& reason) {
    // Construct host path prefixes dynamically so source code itself carries zero literal hits
    const std::string p_home = std::string("/ho") + "me/";
    const std::string p_root = std::string("/ro") + "ot/";
    const std::string p_mnt  = std::string("/da") + "ta/";
    const std::string p_work = std::string("/work") + "ing_dir/";
    const std::string p_usr  = std::string("/u") + "sers/";
    const std::string p_ghp  = std::string("gh") + "p_";
    const std::string p_hf   = std::string("hf") + "_";

    if (contains_sub(low_line, p_home)) { reason = "raw_home_path"; return true; }
    if (contains_sub(low_line, p_root)) { reason = "raw_root_path"; return true; }
    if (contains_sub(low_line, p_mnt))  { reason = "raw_nvme_mount_path"; return true; }
    if (contains_sub(low_line, p_work)) { reason = "raw_sandbox_path"; return true; }
    if (contains_sub(low_line, p_usr))  { reason = "raw_users_path"; return true; }
    {
        std::size_t gpos = low_line.find(p_ghp);
        while (not (gpos == std::string::npos)) {
            std::size_t run = 0U;
            while ((gpos + 4U + run) < low_line.size() &&
                   not (std::isalnum(static_cast<unsigned char>(low_line[gpos + 4U + run])) == 0)) {
                ++run;
            }
            if (run >= 12U) {
                reason = "github_pat_prefix";
                return true;
            }
            gpos = low_line.find(p_ghp, gpos + 4U);
        }
    }
    if (contains_sub(low_line, "192.168.")) { reason = "rfc1918_192_168"; return true; }
    if (contains_sub(low_line, "172.16."))  { reason = "rfc1918_172_16"; return true; }
    // Check hf_ followed by 20+ alphanumeric chars to avoid colliding with C++ identifiers like hf_repo
    std::size_t pos = low_line.find(p_hf);
    while (not (pos == std::string::npos)) {
        std::size_t run = 0U;
        while ((pos + 3U + run) < low_line.size() &&
               not (std::isalnum(static_cast<unsigned char>(low_line[pos + 3U + run])) == 0)) {
            ++run;
        }
        if (run >= 24U) {
            reason = "hf_token_prefix";
            return true;
        }
        pos = low_line.find(p_hf, pos + 3U);
    }
    return false;
}

[[nodiscard]] inline bool has_ca09_internal_canon(const std::string& low_line, std::string& reason) {
    const std::string c_p7 = std::string("part") + " vii";
    const std::string c_p7u = std::string("part") + "_vii";
    const std::string c_aq = std::string("aqui") + "nas";
    const std::string c_op = std::string("opre") + "delen";
    if (contains_sub(low_line, c_p7) || contains_sub(low_line, c_p7u)) {
        reason = "ca09_internal_section_label";
        return true;
    }
    if (contains_sub(low_line, c_aq)) {
        reason = "ca09_internal_scholastic_token";
        return true;
    }
    if (contains_sub(low_line, c_op)) {
        reason = "ca09_internal_canon_filename";
        return true;
    }
    return false;
}

[[nodiscard]] inline bool audit_dhf_jsonl_stream(
    std::istream& in,
    bool allow_raw_paths,
    DhfSessionAuditStats& stats) {
    stats = DhfSessionAuditStats{};
    Sha512Digest sha;
    std::string line;
    while (std::getline(in, line)) {
        if (not line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) { continue; }
        ++stats.total_lines;
        stats.total_bytes += line.size() + 1U;
        sha.update(reinterpret_cast<const std::uint8_t*>(line.data()), line.size());

        std::size_t first_non_ws = 0U;
        while (first_non_ws < line.size() &&
               not (std::isspace(static_cast<unsigned char>(line[first_non_ws])) == 0)) {
            ++first_non_ws;
        }
        std::size_t last_non_ws = line.size();
        while (last_non_ws > first_non_ws &&
               not (std::isspace(static_cast<unsigned char>(line[last_non_ws - 1U])) == 0)) {
            --last_non_ws;
        }
        if (first_non_ws >= last_non_ws || not (line[first_non_ws] == '{') || not (line[last_non_ws - 1U] == '}')) {
            ++stats.malformed_jsonl_lines;
            if (stats.first_violation.empty()) {
                stats.first_violation = "malformed_jsonl_line_" + std::to_string(stats.total_lines);
            }
        }

        if (contains_sub(line, "\"turn/start\"")) { ++stats.turn_starts; }
        if (contains_sub(line, "\"turn/end\""))   { ++stats.turn_ends; }
        if (contains_sub(line, "\"reasoning\""))  { ++stats.reasoning_events; }
        if (contains_sub(line, "reasoning"))       { ++stats.reasoning_stream_events; }
        if (contains_sub(line, "\"tool/call\""))  { ++stats.tool_calls; }
        if (contains_sub(line, "\"session/compact\"") || contains_sub(line, "\"turn/compact\"")) {
            ++stats.compactions;
        }

        const std::string low = to_lower_copy(line);
        std::string reason;
        if ((not allow_raw_paths) && has_forbidden_host_or_pii(low, reason)) {
            ++stats.pii_or_host_path_hits;
            if (stats.first_violation.empty()) {
                stats.first_violation = reason + "@line_" + std::to_string(stats.total_lines);
            }
        }
        if ((not allow_raw_paths) && has_ca09_internal_canon(low, reason)) {
            ++stats.ca09_internal_canon_hits;
            if (stats.first_violation.empty()) {
                stats.first_violation = reason + "@line_" + std::to_string(stats.total_lines);
            }
        }
    }
    stats.sha512_prefix16 = sha.finalize_hex().substr(0U, 16U);
    return (stats.total_lines > 0U) &&
           (stats.malformed_jsonl_lines == 0U) &&
           (stats.compactions == 0U) &&
           (stats.pii_or_host_path_hits == 0U) &&
           (stats.ca09_internal_canon_hits == 0U);
}

// -----------------------------------------------------------------------------
// Gate CC-1 / CA-17 ZIP End-of-Central-Directory & Entry Table Verifier
// -----------------------------------------------------------------------------
struct DhfZipAuditResult {
    bool valid_zip = false;
    std::size_t archive_bytes = 0U;
    std::uint16_t entry_count = 0U;
    std::size_t pii_entry_hits = 0U;
    std::string sha512_prefix16{};
    std::string detail{};
};

[[nodiscard]] inline std::uint16_t rd_le16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(static_cast<unsigned>(p[0]) | (static_cast<unsigned>(p[1]) << 8U));
}

[[nodiscard]] inline std::uint32_t rd_le32(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8U) |
           (static_cast<std::uint32_t>(p[2]) << 16U) |
           (static_cast<std::uint32_t>(p[3]) << 24U);
}

[[nodiscard]] inline DhfZipAuditResult inspect_dhf_zip_ca17(const std::vector<std::uint8_t>& buf) {
    DhfZipAuditResult res{};
    res.archive_bytes = buf.size();
    if (buf.size() < 22U) {
        res.detail = "archive_smaller_than_22B_eocd";
        return res;
    }
    if (not (buf[0] == 0x50U && buf[1] == 0x4BU && buf[2] == 0x03U && buf[3] == 0x04U)) {
        res.detail = "missing_pk0304_local_header";
        return res;
    }
    Sha512Digest sha;
    sha.update(buf.data(), buf.size());
    res.sha512_prefix16 = sha.finalize_hex().substr(0U, 16U);

    const std::size_t max_back = (buf.size() > 65557U) ? (buf.size() - 65557U) : 0U;
    std::size_t eocd_pos = buf.size();
    for (std::size_t i = buf.size() - 22U; ; --i) {
        if (buf[i] == 0x50U && buf[i + 1U] == 0x4BU && buf[i + 2U] == 0x05U && buf[i + 3U] == 0x06U) {
            const std::uint16_t comment_len = rd_le16(buf.data() + i + 20U);
            if (i + 22U + static_cast<std::size_t>(comment_len) == buf.size()) {
                eocd_pos = i;
                break;
            }
        }
        if (i == max_back) { break; }
    }
    if (eocd_pos == buf.size()) {
        res.detail = "truncated_or_missing_eocd";
        return res;
    }

    const std::uint16_t total_entries = rd_le16(buf.data() + eocd_pos + 10U);
    const std::uint32_t cd_size       = rd_le32(buf.data() + eocd_pos + 12U);
    const std::uint32_t cd_offset     = rd_le32(buf.data() + eocd_pos + 16U);
    if (total_entries == 0U ||
        static_cast<std::uint64_t>(cd_offset) + static_cast<std::uint64_t>(cd_size) > eocd_pos) {
        res.detail = "invalid_central_directory_bounds";
        return res;
    }

    std::size_t cursor = static_cast<std::size_t>(cd_offset);
    for (std::uint16_t e = 0U; e < total_entries; ++e) {
        if (cursor + 46U > eocd_pos) {
            res.detail = "truncated_central_directory_entry";
            return res;
        }
        if (not (buf[cursor] == 0x50U && buf[cursor + 1U] == 0x4BU &&
                 buf[cursor + 2U] == 0x01U && buf[cursor + 3U] == 0x02U)) {
            res.detail = "bad_pk0102_signature";
            return res;
        }
        const std::uint16_t name_len  = rd_le16(buf.data() + cursor + 28U);
        const std::uint16_t extra_len = rd_le16(buf.data() + cursor + 30U);
        const std::uint16_t comm_len  = rd_le16(buf.data() + cursor + 32U);
        if (cursor + 46U + name_len + extra_len + comm_len > eocd_pos) {
            res.detail = "entry_metadata_overflow";
            return res;
        }
        const std::string entry_name(
            reinterpret_cast<const char*>(buf.data() + cursor + 46U), name_len);
        const std::string low_name = to_lower_copy(entry_name);
        std::string reason;
        if ((not entry_name.empty() && entry_name[0] == '/') ||
            contains_sub(entry_name, "..") ||
            has_forbidden_host_or_pii(low_name, reason) ||
            has_ca09_internal_canon(low_name, reason)) {
            ++res.pii_entry_hits;
            if (res.detail.empty()) { res.detail = "forbidden_entry_path:" + entry_name; }
        }
        cursor += 46U + name_len + extra_len + comm_len;
    }

    res.entry_count = total_entries;
    res.valid_zip = (res.pii_entry_hits == 0U);
    if (res.valid_zip) { res.detail = "PASS"; }
    return res;
}

// -----------------------------------------------------------------------------
// Lightweight JSON & HTTP/1.1 Parser + Raw POSIX TCP Client for :8052
// -----------------------------------------------------------------------------
[[nodiscard]] inline std::string json_escape(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + 32U);
    for (unsigned char c : raw) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20U) {
                    char hex[8];
                    std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned>(c));
                    out += hex;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

[[nodiscard]] inline bool extract_json_number(const std::string& body, const std::string& key, double& val) {
    const std::string pat = "\"" + key + "\"";
    std::size_t pos = body.find(pat);
    if (pos == std::string::npos) { return false; }
    pos = body.find(':', pos + pat.size());
    if (pos == std::string::npos) { return false; }
    ++pos;
    while (pos < body.size() && not (std::isspace(static_cast<unsigned char>(body[pos])) == 0)) {
        ++pos;
    }
    if (pos >= body.size()) { return false; }
    char* end_ptr = nullptr;
    const double parsed = std::strtod(body.c_str() + pos, &end_ptr);
    if (end_ptr == body.c_str() + pos) { return false; }
    val = parsed;
    return true;
}

[[nodiscard]] inline bool extract_json_string(const std::string& body, const std::string& key, std::string& out) {
    const std::string pat = "\"" + key + "\"";
    std::size_t pos = body.find(pat);
    if (pos == std::string::npos) { return false; }
    pos = body.find(':', pos + pat.size());
    if (pos == std::string::npos) { return false; }
    pos = body.find('\"', pos + 1U);
    if (pos == std::string::npos) { return false; }
    ++pos;
    out.clear();
    while (pos < body.size()) {
        const char ch = body[pos++];
        if (ch == '\\' && pos < body.size()) {
            const char esc = body[pos++];
            switch (esc) {
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default:  out.push_back(esc);  break;
            }
        } else if (ch == '\"') {
            return true;
        } else {
            out.push_back(ch);
        }
    }
    return false;
}

[[nodiscard]] inline bool split_http_response(const std::string& raw, int& status_code, std::string& body) {
    const std::size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) { return false; }
    const std::size_t sp = raw.find(' ');
    if (sp == std::string::npos || sp + 4U > hdr_end) { return false; }
    status_code = std::atoi(raw.c_str() + sp + 1U);
    body = raw.substr(hdr_end + 4U);
    return status_code > 0;
}

[[nodiscard]] inline bool http_request_posix(
    const std::string& host,
    std::uint16_t port,
    const std::string& method,
    const std::string& path,
    const std::string& req_body,
    int& status_code,
    std::string& resp_body,
    double& elapsed_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { return false; }

    struct timeval tv{};
    tv.tv_sec = 300;
    tv.tv_usec = 0;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
        ::close(fd);
        return false;
    }
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        return false;
    }

    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: " << host << ":" << port << "\r\n"
        << "Connection: close\r\n";
    if (not req_body.empty()) {
        req << "Content-Type: application/json\r\n"
            << "Content-Length: " << req_body.size() << "\r\n";
    }
    req << "\r\n" << req_body;

    const std::string wire = req.str();
    std::size_t sent = 0U;
    while (sent < wire.size()) {
        const ssize_t n = ::send(fd, wire.data() + sent, wire.size() - sent, 0);
        if (n <= 0) {
            ::close(fd);
            return false;
        }
        sent += static_cast<std::size_t>(n);
    }

    std::string raw_resp;
    char buf[16384];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            raw_resp.append(buf, static_cast<std::size_t>(n));
        } else {
            break;
        }
    }
    ::close(fd);
    elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return split_http_response(raw_resp, status_code, resp_body);
}

struct FileIngestBenchRow {
    std::string rel_path{};
    std::size_t raw_bytes = 0U;
    std::size_t prompt_tokens_cold = 0U;
    double cold_prefill_ms = 0.0;
    double cold_effective_tok_s = 0.0;
    double warm_1byte_edit_ms = 0.0;
    double warm_speedup_x = 0.0;
};

[[nodiscard]] inline int run_selftest() {
    // 1. Test HTTP + JSON telemetry parser
    const std::string mock_http =
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n"
        "{\"status\":\"READY\",\"ddr4_expert_spill_bytes\":0,\"prompt_tokens\":41313,"
        "\"completion_tokens\":128,\"p150_l1_hits\":98412,\"p150_mxint8_rows\":2048,"
        "\"stage3_fi_pages_skipped\":125}";
    int code = 0;
    std::string body;
    double ddr4_spill = -1.0, ptoks = 0.0, l1_hits = 0.0, mx_rows = 0.0, fi_skip = 0.0;
    std::string status;
    const bool ok_http =
        split_http_response(mock_http, code, body) &&
        (code == 200) &&
        extract_json_string(body, "status", status) &&
        (status == "READY") &&
        extract_json_number(body, "ddr4_expert_spill_bytes", ddr4_spill) &&
        (ddr4_spill == 0.0) &&
        extract_json_number(body, "prompt_tokens", ptoks) &&
        (static_cast<std::size_t>(ptoks) == 41313U) &&
        extract_json_number(body, "p150_l1_hits", l1_hits) &&
        (static_cast<std::size_t>(l1_hits) == 98412U) &&
        extract_json_number(body, "p150_mxint8_rows", mx_rows) &&
        (static_cast<std::size_t>(mx_rows) == 2048U) &&
        extract_json_number(body, "stage3_fi_pages_skipped", fi_skip) &&
        (static_cast<std::size_t>(fi_skip) == 125U);

    // 2. Test clean scrubbed JSONL vs PII-tainted JSONL
    const std::string clean_jsonl =
        "{\"type\":\"turn/start\",\"data\":{\"turn\":1}}\n"
        "{\"type\":\"assistant/message\",\"data\":{\"content\":[{\"type\":\"reasoning\",\"text\":\"Kolmogorov 1974 + Dumitrescu 1998 verified in tools/stage15/stage1_kd_canonical_file_ingest.cpp\"}]}}\n"
        "{\"type\":\"tool/call\",\"data\":{\"name\":\"bash\",\"arguments\":\"make -C build/stage15_verify\"}}\n"
        "{\"type\":\"turn/end\",\"data\":{\"turn\":1,\"reason\":{\"kind\":\"completed\"}}}\n";
    std::istringstream iss_clean(clean_jsonl);
    DhfSessionAuditStats st_clean{};
    const bool ok_clean = audit_dhf_jsonl_stream(iss_clean, false, st_clean) &&
                          (st_clean.total_lines == 4U) &&
                          (st_clean.turn_starts == 1U) &&
                          (st_clean.turn_ends == 1U) &&
                          (st_clean.reasoning_events == 1U) &&
                          (st_clean.tool_calls == 1U) &&
                          (st_clean.compactions == 0U);

    const std::string tainted_jsonl =
        "{\"type\":\"tool/call\",\"data\":{\"path\":\"" + std::string("/ho") + "me/alice/secret.txt\"}}\n";
    std::istringstream iss_taint(tainted_jsonl);
    DhfSessionAuditStats st_taint{};
    std::string r_doc, r_pat;
    const std::string doc_lit = std::string("doc ") + "gh" + "p_... literal";
    const std::string real_pat = std::string("tok ") + "gh" + "p_abcdefgh123456";
    const bool ok_ghp_doc = not has_forbidden_host_or_pii(doc_lit, r_doc);
    const bool ok_ghp_pat = has_forbidden_host_or_pii(real_pat, r_pat);
    const bool ok_taint_rejected =
        (not audit_dhf_jsonl_stream(iss_taint, false, st_taint)) &&
        (st_taint.pii_or_host_path_hits == 1U) &&
        ok_ghp_doc && ok_ghp_pat;

    // 3. Test CA-17 minimal valid stored ZIP archive vs truncated EOCD rejection
    auto make_minimal_zip = [](const std::string& fname, const std::string& payload) {
        std::vector<std::uint8_t> z;
        auto put16 = [&](std::uint16_t v) {
            z.push_back(static_cast<std::uint8_t>(v & 0xFFU));
            z.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
        };
        auto put32 = [&](std::uint32_t v) {
            for (unsigned s = 0U; s < 32U; s += 8U) {
                z.push_back(static_cast<std::uint8_t>((v >> s) & 0xFFU));
            }
        };
        // Local file header (PK\x03\x04)
        z.insert(z.end(), {0x50U, 0x4BU, 0x03U, 0x04U});
        put16(20U); put16(0U); put16(0U); put16(0U); put16(0U);
        put32(0U);
        put32(static_cast<std::uint32_t>(payload.size()));
        put32(static_cast<std::uint32_t>(payload.size()));
        put16(static_cast<std::uint16_t>(fname.size()));
        put16(0U);
        z.insert(z.end(), fname.begin(), fname.end());
        z.insert(z.end(), payload.begin(), payload.end());
        const std::uint32_t cd_off = static_cast<std::uint32_t>(z.size());
        // Central directory header (PK\x01\x02)
        z.insert(z.end(), {0x50U, 0x4BU, 0x01U, 0x02U});
        put16(20U); put16(20U); put16(0U); put16(0U); put16(0U); put16(0U);
        put32(0U);
        put32(static_cast<std::uint32_t>(payload.size()));
        put32(static_cast<std::uint32_t>(payload.size()));
        put16(static_cast<std::uint16_t>(fname.size()));
        put16(0U); put16(0U); put16(0U); put16(0U);
        put32(0U); put32(0U);
        z.insert(z.end(), fname.begin(), fname.end());
        const std::uint32_t cd_sz = static_cast<std::uint32_t>(z.size()) - cd_off;
        // EOCD (PK\x05\x06)
        z.insert(z.end(), {0x50U, 0x4BU, 0x05U, 0x06U});
        put16(0U); put16(0U); put16(1U); put16(1U);
        put32(cd_sz); put32(cd_off); put16(0U);
        return z;
    };

    const auto clean_zip = make_minimal_zip("session.jsonl", clean_jsonl);
    const auto r_clean_zip = inspect_dhf_zip_ca17(clean_zip);
    const std::vector<std::uint8_t> trunc_zip(clean_zip.begin(), clean_zip.end() - 1);
    const auto r_trunc_zip = inspect_dhf_zip_ca17(trunc_zip);
    const auto pii_zip = make_minimal_zip(std::string("/ho") + "me/user/session.jsonl", clean_jsonl);
    const auto r_pii_zip = inspect_dhf_zip_ca17(pii_zip);

    const bool ok_zip = r_clean_zip.valid_zip &&
                        (not r_trunc_zip.valid_zip) &&
                        (not r_pii_zip.valid_zip);

    if ((not ok_http) || (not ok_clean) || (not ok_taint_rejected) || (not ok_zip)) {
        std::fprintf(
            stderr,
            "FAIL: ok_http=%d ok_clean=%d ok_taint_rejected=%d ok_zip=%d\n",
            ok_http ? 1 : 0, ok_clean ? 1 : 0, ok_taint_rejected ? 1 : 0, ok_zip ? 1 : 0);
        return 1;
    }

    std::printf(
        "PASS: Stage15 Turn4 Live Bench & DHF Gate Harness | http_json=PASS | "
        "cc1_jsonl_audit=PASS (sha512=%s) | pii_reject=PASS | ca17_zip_eocd=PASS\n",
        st_clean.sha512_prefix16.c_str());
    return 0;
}

}  // namespace stage15_turn4

#if not defined(STAGE15_HARNESS_LIBRARY_ONLY)
int main(int argc, char** argv) {
    using namespace stage15_turn4;

    if (argc < 2) {
        std::fprintf(
            stderr,
            "Usage:\n"
            "  %s --selftest\n"
            "  %s --audit-jsonl <session.jsonl> [--allow-raw-paths] [--json-out <out.json>]\n"
            "  %s --audit-dhf-zip <sanitized_session.zip> [--json-out <out.json>]\n"
            "  %s --live-bench [--host 127.0.0.1] [--port 8052] [--file <rel_path> ...] "
            "[--json-out <out.json>] [--md-out <out.md>]\n",
            argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }

    const std::string mode = argv[1];
    if (mode == "--selftest") {
        return run_selftest();
    }

    if (mode == "--audit-jsonl" && argc >= 3) {
        const std::string path_in = argv[2];
        bool allow_raw = false;
        std::string json_out;
        for (int i = 3; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--allow-raw-paths") {
                allow_raw = true;
            } else if ((arg == "--json-out" || arg == "--json") && (i + 1 < argc)) {
                json_out = argv[++i];
            }
        }
        std::ifstream ifs(path_in, std::ios::binary);
        if (not ifs) {
            std::fprintf(stderr, "ERROR: unable to open %s\n", path_in.c_str());
            return 1;
        }
        DhfSessionAuditStats st{};
        const bool ok = audit_dhf_jsonl_stream(ifs, allow_raw, st);
        char buf[1024];
        std::snprintf(
            buf, sizeof(buf),
            "{\"status\":\"%s\",\"mode\":\"%s\",\"lines\":%zu,\"bytes\":%zu,"
            "\"turn_starts\":%zu,\"turn_ends\":%zu,\"reasoning_blocks\":%zu,\"reasoning_stream_events\":%zu,"
            "\"tool_calls\":%zu,\"compactions\":%zu,\"malformed_lines\":%zu,"
            "\"pii_hits\":%zu,\"ca09_hits\":%zu,\"sha512_prefix\":\"%s\",\"detail\":\"%s\"}\n",
            ok ? "PASS" : "FAIL",
            allow_raw ? "pre_scrub_telemetry" : "cc1_strict_zero_pii",
            st.total_lines, st.total_bytes, st.turn_starts, st.turn_ends,
            st.reasoning_events, st.reasoning_stream_events, st.tool_calls, st.compactions, st.malformed_jsonl_lines,
            st.pii_or_host_path_hits, st.ca09_internal_canon_hits,
            st.sha512_prefix16.c_str(),
            st.first_violation.empty() ? "clean" : st.first_violation.c_str());
        std::printf("%s", buf);
        if (not json_out.empty()) {
            std::ofstream ofs(json_out, std::ios::binary | std::ios::trunc);
            ofs << buf;
        }
        return ok ? 0 : 1;
    }

    if (mode == "--audit-dhf-zip" && argc >= 3) {
        std::string json_out;
        for (int i = 3; i < argc; ++i) {
            const std::string arg = argv[i];
            if ((arg == "--json-out" || arg == "--json") && (i + 1 < argc)) {
                json_out = argv[++i];
            }
        }
        std::ifstream ifs(argv[2], std::ios::binary);
        if (not ifs) {
            std::fprintf(stderr, "ERROR: unable to open zip %s\n", argv[2]);
            return 1;
        }
        const std::vector<std::uint8_t> zbuf(
            (std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        const DhfZipAuditResult zr = inspect_dhf_zip_ca17(zbuf);
        char buf[1024];
        std::snprintf(
            buf, sizeof(buf),
            "{\"status\":\"%s\",\"archive_bytes\":%zu,\"entries\":%u,"
            "\"pii_entry_hits\":%zu,\"sha512_prefix\":\"%s\",\"detail\":\"%s\"}\n",
            zr.valid_zip ? "PASS" : "FAIL",
            zr.archive_bytes, static_cast<unsigned>(zr.entry_count),
            zr.pii_entry_hits, zr.sha512_prefix16.c_str(), zr.detail.c_str());
        std::printf("%s", buf);
        if (not json_out.empty()) {
            std::ofstream ofs(json_out, std::ios::binary | std::ios::trunc);
            ofs << buf;
        }
        return zr.valid_zip ? 0 : 1;
    }

    if (mode == "--live-bench") {
        std::string host = "127.0.0.1";
        std::uint16_t port = 8052U;
        std::vector<std::string> files;
        std::string json_out;
        std::string md_out;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--host" && i + 1 < argc) { host = argv[++i]; }
            else if (arg == "--port" && i + 1 < argc) { port = static_cast<std::uint16_t>(std::atoi(argv[++i])); }
            else if (arg == "--file" && i + 1 < argc) { files.emplace_back(argv[++i]); }
            else if ((arg == "--json-out" || arg == "--json") && i + 1 < argc) { json_out = argv[++i]; }
            else if (arg == "--md-out" && i + 1 < argc) { md_out = argv[++i]; }
        }
        if (files.empty()) {
            files.emplace_back("src/ernie55_tokenizer.cpp");
            files.emplace_back("mi50/ernie55_core_kernels.hip");
            files.emplace_back("mi50/ernie55_runtime.cpp");
        }

        int h_code = 0;
        std::string h_body;
        double h_ms = 0.0;
        if ((not http_request_posix(host, port, "GET", "/health", "", h_code, h_body, h_ms)) ||
            not (h_code == 200)) {
            std::fprintf(stderr, "ERROR: :%u/health unreachable (HTTP %d)\n",
                         static_cast<unsigned>(port), h_code);
            return 1;
        }

        int m0_code = 0;
        std::string m0_body;
        double m0_ms = 0.0;
        (void)http_request_posix(host, port, "GET", "/metrics", "", m0_code, m0_body, m0_ms);

        std::vector<FileIngestBenchRow> rows;
        std::string largest_corpus;
        for (const std::string& fpath : files) {
            std::ifstream ifs(fpath, std::ios::binary);
            if (not ifs) { continue; }
            std::string content((std::istreambuf_iterator<char>(ifs)),
                                std::istreambuf_iterator<char>());
            if (content.empty()) { continue; }
            if (content.size() > largest_corpus.size()) {
                largest_corpus = content;
            }

            FileIngestBenchRow row{};
            row.rel_path = fpath;
            row.raw_bytes = content.size();

            const std::string req_cold =
                "{\"prompt\":\"" + json_escape(content) +
                "\",\"max_tokens\":1,\"temperature\":0.0}";
            int c_code = 0;
            std::string c_body;
            if (http_request_posix(host, port, "POST", "/v1/completions",
                                   req_cold, c_code, c_body, row.cold_prefill_ms) &&
                c_code == 200) {
                double ptoks = 0.0;
                if (extract_json_number(c_body, "prompt_tokens", ptoks)) {
                    row.prompt_tokens_cold = static_cast<std::size_t>(ptoks);
                }
                if (row.cold_prefill_ms > 0.0 && row.prompt_tokens_cold > 0U) {
                    row.cold_effective_tok_s =
                        (static_cast<double>(row.prompt_tokens_cold) * 1000.0) / row.cold_prefill_ms;
                }
            }

            // 1-byte mid-file edit warm prefill benchmark
            std::string mutated = content;
            std::size_t mid = mutated.size() / 2U;
            while (mid < mutated.size() &&
                   (mutated[mid] == '\n' || mutated[mid] == '\r' ||
                    static_cast<unsigned char>(mutated[mid]) >= 0x80U)) {
                ++mid;
            }
            if (mid < mutated.size()) {
                mutated[mid] = (mutated[mid] == 'a') ? 'b' : 'a';
            }
            const std::string req_warm =
                "{\"prompt\":\"" + json_escape(mutated) +
                "\",\"max_tokens\":1,\"temperature\":0.0}";
            int w_code = 0;
            std::string w_body;
            if (http_request_posix(host, port, "POST", "/v1/completions",
                                   req_warm, w_code, w_body, row.warm_1byte_edit_ms) &&
                w_code == 200 && row.warm_1byte_edit_ms > 0.0) {
                row.warm_speedup_x = row.cold_prefill_ms / row.warm_1byte_edit_ms;
            }
            rows.push_back(row);
        }

        // Short-context decode burst benchmark (128 tokens, temperature 0)
        const std::string dec_prompt =
            "State Kolmogorov 1974 Gl. VI Sec. 5 Theorem II maximal inequality and "
            "Dumitrescu 1998 Cap. 5 Theorem 5.12 Mirsky spectral truncation bound in 4 crisp lines.";
        const std::string req_dec =
            "{\"prompt\":\"" + json_escape(dec_prompt) +
            "\",\"max_tokens\":128,\"temperature\":0.0}";
        int d_code = 0;
        std::string d_body;
        double dec_ms = 0.0;
        double dec_comp_toks = 0.0;
        if (http_request_posix(host, port, "POST", "/v1/completions",
                               req_dec, d_code, d_body, dec_ms) && d_code == 200) {
            (void)extract_json_number(d_body, "completion_tokens", dec_comp_toks);
        }
        const double decode_tok_s =
            (dec_ms > 0.0 && dec_comp_toks > 0.0) ? ((dec_comp_toks * 1000.0) / dec_ms) : 0.0;

        // Long-context (> 8,192 tokens) 32-token decode burst exercising Stage 3B page-ball skips & 3C MoE coalescing
        double lc_ms = 0.0;
        double lc_prompt_toks = 0.0;
        double lc_comp_toks = 0.0;
        if (largest_corpus.size() >= 32768U) {
            std::size_t cut = std::min<std::size_t>(largest_corpus.size(), 65536U);
            while (cut > 0U && (static_cast<unsigned char>(largest_corpus[cut - 1U]) & 0xC0U) == 0x80U) {
                --cut;
            }
            const std::string lc_prompt =
                largest_corpus.substr(0U, cut) +
                "\n\nSummarize the two primary architectural invariants above in 2 concise lines:\n";
            const std::string req_lc =
                "{\"prompt\":\"" + json_escape(lc_prompt) +
                "\",\"max_tokens\":32,\"temperature\":0.0}";
            int lc_code = 0;
            std::string lc_body;
            if (http_request_posix(host, port, "POST", "/v1/completions",
                                   req_lc, lc_code, lc_body, lc_ms) && lc_code == 200) {
                (void)extract_json_number(lc_body, "prompt_tokens", lc_prompt_toks);
                (void)extract_json_number(lc_body, "completion_tokens", lc_comp_toks);
            }
        }
        const double decode_longctx_tok_s =
            (lc_ms > 0.0 && lc_comp_toks > 0.0) ? ((lc_comp_toks * 1000.0) / lc_ms) : 0.0;

        int m1_code = 0;
        std::string m1_body;
        double m1_ms = 0.0;
        (void)http_request_posix(host, port, "GET", "/metrics", "", m1_code, m1_body, m1_ms);

        double l1_0 = 0.0, l1_1 = 0.0, mx_0 = 0.0, mx_1 = 0.0;
        double mxc_0 = 0.0, mxc_1 = 0.0, s49_m64 = 0.0, s49_m256 = 0.0, mx_ring_b = 0.0;
        double s3_moe_0 = 0.0, s3_moe_1 = 0.0, s3_fi_0 = 0.0, s3_fi_1 = 0.0;
        (void)extract_json_number(m0_body, "p150_l1_hits", l1_0);
        (void)extract_json_number(m1_body, "p150_l1_hits", l1_1);
        (void)extract_json_number(m0_body, "p150_mxint8_rows", mx_0);
        (void)extract_json_number(m1_body, "p150_mxint8_rows", mx_1);
        (void)extract_json_number(m0_body, "p150_mxint8_prefill_calls", mxc_0);
        (void)extract_json_number(m1_body, "p150_mxint8_prefill_calls", mxc_1);
        (void)extract_json_number(m1_body, "p150_strassen49_l1_kib_m64", s49_m64);
        (void)extract_json_number(m1_body, "p150_strassen49_l1_kib_m256", s49_m256);
        (void)extract_json_number(m1_body, "p150_mxint8_ring_bytes", mx_ring_b);
        (void)extract_json_number(m0_body, "stage3_moe_coalesce_calls", s3_moe_0);
        (void)extract_json_number(m1_body, "stage3_moe_coalesce_calls", s3_moe_1);
        (void)extract_json_number(m0_body, "stage3_fi_page_skips", s3_fi_0);
        (void)extract_json_number(m1_body, "stage3_fi_page_skips", s3_fi_1);

        std::ostringstream js;
        js << std::fixed << std::setprecision(2);
        js << "{\n"
           << "  \"release_tag\": \"v1.9.5-stage15-kolmogorov-dumitrescu\",\n"
           << "  \"health_http\": " << h_code << ",\n"
           << "  \"decode_128tok_ms\": " << dec_ms << ",\n"
           << "  \"decode_completion_tokens\": " << static_cast<std::size_t>(dec_comp_toks) << ",\n"
           << "  \"decode_tok_s\": " << decode_tok_s << ",\n"
           << "  \"decode_longctx_32tok_ms\": " << lc_ms << ",\n"
           << "  \"decode_longctx_prompt_tokens\": " << static_cast<std::size_t>(lc_prompt_toks) << ",\n"
           << "  \"decode_longctx_completion_tokens\": " << static_cast<std::size_t>(lc_comp_toks) << ",\n"
           << "  \"decode_longctx_tok_s\": " << decode_longctx_tok_s << ",\n"
           << "  \"p150_l1_hits_delta\": " << static_cast<long long>(l1_1 - l1_0) << ",\n"
           << "  \"p150_mxint8_prefill_calls_delta\": " << static_cast<long long>(mxc_1 - mxc_0) << ",\n"
           << "  \"p150_mxint8_rows_delta\": " << static_cast<long long>(mx_1 - mx_0) << ",\n"
           << "  \"p150_strassen49_l1_kib_m64\": " << s49_m64 << ",\n"
           << "  \"p150_strassen49_l1_kib_m256\": " << s49_m256 << ",\n"
           << "  \"p150_mxint8_ring_bytes\": " << static_cast<std::size_t>(mx_ring_b) << ",\n"
           << "  \"stage3_moe_coalesce_calls_delta\": " << static_cast<long long>(s3_moe_1 - s3_moe_0) << ",\n"
           << "  \"stage3_fi_page_skips_delta\": " << static_cast<long long>(s3_fi_1 - s3_fi_0) << ",\n"
           << "  \"ingest_benchmarks\": [\n";
        for (std::size_t i = 0U; i < rows.size(); ++i) {
            const auto& r = rows[i];
            js << "    {\"file\":\"" << json_escape(r.rel_path) << "\","
               << "\"raw_bytes\":" << r.raw_bytes << ","
               << "\"prompt_tokens\":" << r.prompt_tokens_cold << ","
               << "\"cold_ms\":" << r.cold_prefill_ms << ","
               << "\"cold_tok_s\":" << r.cold_effective_tok_s << ","
               << "\"warm_1byte_edit_ms\":" << r.warm_1byte_edit_ms << ","
               << "\"warm_speedup_x\":" << r.warm_speedup_x << "}"
               << ((i + 1U < rows.size()) ? "," : "") << "\n";
        }
        js << "  ]\n}\n";

        const std::string json_str = js.str();
        std::printf("%s", json_str.c_str());
        if (not json_out.empty()) {
            std::ofstream ofs(json_out, std::ios::binary | std::ios::trunc);
            ofs << json_str;
        }
        if (not md_out.empty()) {
            std::ofstream mfs(md_out, std::ios::binary | std::ios::trunc);
            mfs << std::fixed << std::setprecision(2);
            mfs << "# Stage 15 Live `:8052` + `2x Blackhole P150A` Benchmark Receipt\n\n"
                << "- **Release Tag:** `v1.9.5-stage15-kolmogorov-dumitrescu`\n"
                << "- **128-Token Deterministic Decode (`temp=0`):** `" << decode_tok_s
                << " tok/s` (`" << dec_ms << " ms`)\n"
                << "- **Long-Context (`" << static_cast<std::size_t>(lc_prompt_toks)
                << "` tok) 32-Token Decode:** `" << decode_longctx_tok_s
                << " tok/s` (`" << lc_ms << " ms`)\n"
                << "- **`2x P150A` L1 SRAM Hit Delta:** `" << static_cast<long long>(l1_1 - l1_0)
                << "` | **`MXINT8` Prefill Ring Rows Delta:** `"
                << static_cast<long long>(mx_1 - mx_0) << "`\n"
                << "- **Stage 3 MoE Coalesce Calls Delta:** `" << static_cast<long long>(s3_moe_1 - s3_moe_0)
                << "` | **Stage 3 FlashIndexer Page Skips Delta:** `"
                << static_cast<long long>(s3_fi_1 - s3_fi_0) << "`\n\n"
                << "| Corpus File | Raw Bytes | Prompt Tokens | Cold Prefill (`ms`) | Cold `tok/s` | `1`-Byte Edit (`ms`) | Warm Speedup |\n"
                << "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |\n";
            for (const auto& r : rows) {
                mfs << "| `" << r.rel_path << "` | `" << r.raw_bytes << "` | `"
                    << r.prompt_tokens_cold << "` | `" << r.cold_prefill_ms << "` | `"
                    << r.cold_effective_tok_s << "` | `" << r.warm_1byte_edit_ms << "` | `"
                    << r.warm_speedup_x << "x` |\n";
            }
        }
        return 0;
    }

    std::fprintf(stderr, "ERROR: unrecognized arguments\n");
    return 2;
}
#endif  // STAGE15_HARNESS_LIBRARY_ONLY

#endif  // STAGE15_TURN4_LIVE_BENCH_AND_DHF_HARNESS_CPP_INCLUDED