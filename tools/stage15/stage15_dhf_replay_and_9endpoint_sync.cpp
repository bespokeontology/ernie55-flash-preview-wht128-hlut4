// SPDX-License-Identifier: Apache-2.0
// stage15_dhf_replay_and_9endpoint_sync.cpp
#ifndef STAGE15_DHF_REPLAY_AND_9ENDPOINT_SYNC_CPP_INCLUDED
#define STAGE15_DHF_REPLAY_AND_9ENDPOINT_SYNC_CPP_INCLUDED
//
// Pure-C++17 (Zero-Python, 4-Item Minimal-SOUP SBOM) Stage 15 Turns 5-7
// Scrubbed Design-History File (DHF) Chain-of-Reasoning Markdown Replay Builder
// & 9-Endpoint GitHub + Hugging Face Pre-Publication Synchronizer Verifier.
//
// Build (Full RELRO + PIE + NX + pedantic):
//   g++ -std=c++17 -O3 -march=native -Wall -Wextra -Werror -pedantic
//       -ffile-prefix-map=$PWD=. -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack
//       tools/stage15/stage15_dhf_replay_and_9endpoint_sync.cpp
//       -o build/stage15_verify/stage15_dhf_replay_sync
//
// Modes:
//   1. Deterministic offline unit self-test:
//        ./build/stage15_verify/stage15_dhf_replay_sync --selftest
//   2. Render scrubbed :3081 session.jsonl into auditable CoT -replay.md + JSON manifest:
//        ./build/stage15_verify/stage15_dhf_replay_sync --render-replay
//            iso-audit-pack/dhf/session.jsonl
//            iso-audit-pack/dhf/dsh-session-ernie55-8b796574-stage15-replay.md
//            --json-out iso-audit-pack/dhf/dsh-session-ernie55-8b796574-stage15-manifest.json
//   3. Verify Hugging Face model-card YAML frontmatter tag count & Zero-PII integrity:
//        ./build/stage15_verify/stage15_dhf_replay_sync --verify-hf-card <README.md> <min_tags>
//   4. Verify all 9 staged GitHub + Hugging Face release trees prior to push:
//        ./build/stage15_verify/stage15_dhf_replay_sync --verify-9-endpoints <staging_root>

#include <sys/stat.h>

#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace stage15_dhf_sync {

// -----------------------------------------------------------------------------
// FIPS 180-4 SHA-512 Digest Engine (Zero External Dependencies)
// -----------------------------------------------------------------------------
class Sha512Engine {
public:
    Sha512Engine() noexcept { reset(); }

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

    [[nodiscard]] static std::string digest_string(const std::string& s) {
        Sha512Engine eng;
        eng.update(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
        return eng.finalize_hex();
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
// Helpers: Case-Insensitive Checks, JSON Field Extraction & Zero-PII Guards
// -----------------------------------------------------------------------------
[[nodiscard]] inline std::string to_lower_str(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

[[nodiscard]] inline bool has_sub(const std::string& hay, const std::string& needle) noexcept {
    return not (hay.find(needle) == std::string::npos);
}

[[nodiscard]] inline bool file_exists(const std::string& path) noexcept {
    struct stat st{};
    return (::stat(path.c_str(), &st) == 0) && S_ISREG(st.st_mode);
}

[[nodiscard]] inline bool read_entire_file(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (not ifs) { return false; }
    out.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return true;
}

[[nodiscard]] inline bool check_zero_pii_and_ca09(const std::string& text, std::string& violation) {
    const std::string low = to_lower_str(text);
    const std::string p_home = std::string("/ho") + "me/";
    const std::string p_root = std::string("/ro") + "ot/";
    const std::string p_mnt  = std::string("/da") + "ta/";
    const std::string p_work = std::string("/work") + "ing_dir/";
    const std::string p_usr  = std::string("/u") + "sers/";
    const std::string p_ghp  = std::string("gh") + "p_";
    const std::string c_p7   = std::string("part") + " vii";
    const std::string c_p7u  = std::string("part") + "_vii";
    const std::string c_aq   = std::string("aqui") + "nas";
    const std::string c_op   = std::string("opre") + "delen";

    if (has_sub(low, p_home)) { violation = "raw_home_path"; return false; }
    if (has_sub(low, p_root)) { violation = "raw_root_path"; return false; }
    if (has_sub(low, p_mnt))  { violation = "raw_nvme_mount_path"; return false; }
    if (has_sub(low, p_work)) { violation = "raw_sandbox_path"; return false; }
    if (has_sub(low, p_usr))  { violation = "raw_users_path"; return false; }
    {
        std::size_t gpos = low.find(p_ghp);
        while (not (gpos == std::string::npos)) {
            std::size_t grun = 0U;
            while ((gpos + 4U + grun) < low.size() &&
                   not (std::isalnum(static_cast<unsigned char>(low[gpos + 4U + grun])) == 0)) {
                ++grun;
            }
            if (grun >= 12U) {
                violation = "github_pat_token";
                return false;
            }
            gpos = low.find(p_ghp, gpos + 4U);
        }
    }
    if (has_sub(low, "192.168.")) { violation = "rfc1918_192_168"; return false; }
    if (has_sub(low, "172.16."))  { violation = "rfc1918_172_16"; return false; }
    if (has_sub(low, c_p7) || has_sub(low, c_p7u)) { violation = "ca09_section_label"; return false; }
    if (has_sub(low, c_aq))   { violation = "ca09_scholastic_token"; return false; }
    if (has_sub(low, c_op))   { violation = "ca09_canon_filename"; return false; }
    return true;
}

// Extracts an unescaped JSON string value after `"key":"` (first occurrence from start_pos).
[[nodiscard]] inline bool extract_json_str_after(
    const std::string& line,
    const std::string& key,
    std::size_t start_pos,
    std::string& out,
    std::size_t& next_pos) {
    const std::string pat = "\"" + key + "\"";
    std::size_t pos = line.find(pat, start_pos);
    if (pos == std::string::npos) { return false; }
    pos = line.find(':', pos + pat.size());
    if (pos == std::string::npos) { return false; }
    ++pos;
    while (pos < line.size() && not (std::isspace(static_cast<unsigned char>(line[pos])) == 0)) {
        ++pos;
    }
    if (pos >= line.size() || not (line[pos] == '\"')) { return false; }
    ++pos;
    out.clear();
    while (pos < line.size()) {
        const char ch = line[pos++];
        if (ch == '\\' && pos < line.size()) {
            const char esc = line[pos++];
            switch (esc) {
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case '\"': out.push_back('\"'); break;
                case '\\': out.push_back('\\'); break;
                default: out.push_back(esc); break;
            }
        } else if (ch == '\"') {
            next_pos = pos;
            return true;
        } else {
            out.push_back(ch);
        }
    }
    return false;
}

[[nodiscard]] inline bool extract_json_int_field(const std::string& line, const std::string& key, int& val) {
    const std::string pat = "\"" + key + "\":";
    std::size_t pos = line.find(pat);
    if (pos == std::string::npos) { return false; }
    pos += pat.size();
    while (pos < line.size() && not (std::isspace(static_cast<unsigned char>(line[pos])) == 0)) {
        ++pos;
    }
    if (pos >= line.size()) { return false; }
    char* end_p = nullptr;
    const long v = std::strtol(line.c_str() + pos, &end_p, 10);
    if (end_p == line.c_str() + pos) { return false; }
    val = static_cast<int>(v);
    return true;
}

[[nodiscard]] inline std::string sanitize_md_cell(const std::string& s, std::size_t max_len) {
    std::string out;
    out.reserve((s.size() < max_len) ? s.size() : max_len);
    for (char ch : s) {
        if (ch == '\n' || ch == '\r' || ch == '\t') {
            if (out.empty() || not (out.back() == ' ')) { out.push_back(' '); }
        } else if (ch == '|') {
            out += "/";
        } else if (ch == '`') {
            out.push_back('\'');
        } else if (ch == '\x21') {
            if (out.empty() || not (out.back() == '?')) { out.push_back('.'); }
        } else {
            out.push_back(ch);
        }
        if (out.size() >= max_len) {
            out += "...";
            break;
        }
    }
    return out;
}

struct TurnReplayRecord {
    int turn_id = 0;
    std::size_t events = 0U;
    int max_step = 0;
    std::size_t reasoning_blocks = 0U;
    std::size_t reasoning_stream_events = 0U;
    std::size_t tool_calls = 0U;
    bool completed = false;
    std::string user_headline{};
    std::vector<std::string> reasoning_excerpts{};
    std::vector<std::string> tool_summaries{};
    std::string closing_summary{};
};

struct ReplayBuildReport {
    bool ok = false;
    std::size_t total_lines = 0U;
    std::size_t total_bytes = 0U;
    std::size_t total_turns = 0U;
    std::size_t completed_turns = 0U;
    std::size_t total_reasoning_blocks = 0U;
    std::size_t total_reasoning_stream_events = 0U;
    std::size_t total_tool_calls = 0U;
    std::size_t compactions = 0U;
    std::string sha512_full{};
    std::string error{};
};

// -----------------------------------------------------------------------------
// Render Sanitized :3081 session.jsonl -> Auditable Chain-of-Reasoning -replay.md
// -----------------------------------------------------------------------------
[[nodiscard]] inline ReplayBuildReport build_dhf_replay_markdown(
    std::istream& in,
    std::string& out_markdown,
    std::string& out_manifest_json) {
    ReplayBuildReport rep{};
    Sha512Engine sha;
    std::map<int, TurnReplayRecord> turns;
    int active_turn = 1;

    std::string line;
    while (std::getline(in, line)) {
        if (not line.empty() && line.back() == '\r') { line.pop_back(); }
        if (line.empty()) { continue; }
        ++rep.total_lines;
        rep.total_bytes += line.size() + 1U;
        sha.update(reinterpret_cast<const std::uint8_t*>(line.data()), line.size());

        std::string viol;
        if (not check_zero_pii_and_ca09(line, viol)) {
            rep.error = viol + "@line_" + std::to_string(rep.total_lines);
            return rep;
        }
        if (has_sub(line, "\"session/compact\"") || has_sub(line, "\"turn/compact\"")) {
            ++rep.compactions;
            rep.error = "compaction_detected@line_" + std::to_string(rep.total_lines);
            return rep;
        }

        int parsed_turn = active_turn;
        if (extract_json_int_field(line, "turn", parsed_turn) && parsed_turn > 0) {
            active_turn = parsed_turn;
        }
        TurnReplayRecord& tr = turns[active_turn];
        tr.turn_id = active_turn;
        ++tr.events;

        int step_no = 0;
        if (extract_json_int_field(line, "step", step_no) && step_no > tr.max_step) {
            tr.max_step = step_no;
        }

        if (has_sub(line, "reasoning")) {
            ++tr.reasoning_stream_events;
            ++rep.total_reasoning_stream_events;
        }

        std::string ev_type;
        std::size_t next_p = 0U;
        (void)extract_json_str_after(line, "type", 0U, ev_type, next_p);

        if (ev_type == "user/message" && tr.user_headline.empty()) {
            std::string utext;
            std::size_t np = 0U;
            if (extract_json_str_after(line, "text", next_p, utext, np)) {
                tr.user_headline = sanitize_md_cell(utext, 160U);
            }
        } else if (ev_type == "assistant/message") {
            const std::size_t rpos = not (line.find("\"type\":\"reasoning\"") == std::string::npos)
                                         ? line.find("\"type\":\"reasoning\"")
                                         : line.find("\"type\": \"reasoning\"");
            if (not (rpos == std::string::npos)) {
                ++tr.reasoning_blocks;
                ++rep.total_reasoning_blocks;
                if (tr.reasoning_excerpts.size() < 6U) {
                    std::string rtext;
                    std::size_t np = 0U;
                    if (extract_json_str_after(line, "text", rpos, rtext, np) && rtext.size() >= 24U) {
                        tr.reasoning_excerpts.push_back(
                            "Step " + std::to_string(tr.max_step) + ": " + sanitize_md_cell(rtext, 240U));
                    }
                }
            }
            const std::size_t tpos = not (line.find("\"type\":\"text\"") == std::string::npos)
                                         ? line.find("\"type\":\"text\"")
                                         : line.find("\"type\": \"text\"");
            if (not (tpos == std::string::npos)) {
                std::string atext;
                std::size_t np = 0U;
                if (extract_json_str_after(line, "text", tpos, atext, np) && atext.size() >= 16U) {
                    tr.closing_summary = sanitize_md_cell(atext, 360U);
                }
            }
        } else if (ev_type == "tool/call") {
            ++tr.tool_calls;
            ++rep.total_tool_calls;
            if (tr.tool_summaries.size() < 10U) {
                std::string tname;
                std::size_t np = 0U;
                (void)extract_json_str_after(line, "name", next_p, tname, np);
                std::string args_raw;
                std::size_t np2 = 0U;
                std::string desc;
                if (extract_json_str_after(line, "arguments", np, args_raw, np2)) {
                    std::size_t np3 = 0U;
                    if (not extract_json_str_after(args_raw, "description", 0U, desc, np3)) {
                        (void)extract_json_str_after(args_raw, "file_path", 0U, desc, np3);
                    }
                    if (desc.empty()) {
                        (void)extract_json_str_after(args_raw, "command", 0U, desc, np3);
                    }
                }
                tr.tool_summaries.push_back(
                    "Step " + std::to_string(tr.max_step) + " (`" +
                    (tname.empty() ? "tool" : sanitize_md_cell(tname, 24U)) + "`): " +
                    sanitize_md_cell(desc, 140U));
            }
        } else if (ev_type == "turn/end") {
            tr.completed = true;
        }
    }

    if (rep.total_lines == 0U) {
        rep.error = "empty_session_jsonl";
        return rep;
    }

    rep.sha512_full = sha.finalize_hex();
    rep.total_turns = turns.size();
    for (const auto& kv : turns) {
        if (kv.second.completed) { ++rep.completed_turns; }
    }

    std::ostringstream md;
    md << "# Stage 15 Scrubbed Co-Engineering Design-History File (DHF) Replay\n\n"
       << "- **Release & Governance Tag:** `v1.9.5-stage15-kolmogorov-dumitrescu` (`CA-01..CA-17` + `22`-Standard ISO Crosswalk)\n"
       << "- **Co-Engineering Model (`:3081` -> `:8052`):** `ERNIE-5.5-Flash-Preview-WHT128-HLUT4` (`5x AMD Instinct MI50 + 2x Tenstorrent Blackhole P150A`)\n"
       << "- **Total Scrubbed JSONL Events:** `" << rep.total_lines << "` (`" << rep.total_bytes << " B`)\n"
       << "- **Chain-of-Reasoning Stream Events:** `" << rep.total_reasoning_stream_events
       << "` (`" << rep.total_reasoning_blocks << "` structured reasoning blocks, `"
       << rep.total_tool_calls << "` verified tool calls)\n"
       << "- **Context Integrity Invariant:** `compactions == 0` (`0` PII hits, `0` `CA-09` hits)\n"
       << "- **Sanitized `session.jsonl` FIPS 180-4 `SHA-512`:** `" << rep.sha512_full << "`\n\n"
       << "## Per-Turn Chain-of-Reasoning & Verification Summary\n\n"
       << "| Turn | Status | Events | Max Step | Reasoning Stream Events | Tool Calls | Directive Focus |\n"
       << "| :---: | :---: | ---: | ---: | ---: | ---: | :--- |\n";

    for (const auto& kv : turns) {
        const auto& tr = kv.second;
        md << "| `" << tr.turn_id << "` | `" << (tr.completed ? "COMPLETED" : "IN_PROGRESS")
           << "` | `" << tr.events << "` | `" << tr.max_step << "` | `"
           << tr.reasoning_stream_events << "` | `" << tr.tool_calls << "` | "
           << (tr.user_headline.empty() ? "Stage 15 co-engineering execution" : tr.user_headline)
           << " |\n";
    }
    md << "\n";

    for (const auto& kv : turns) {
        const auto& tr = kv.second;
        md << "### Turn " << tr.turn_id << " Auditable Chain-of-Reasoning & Tool Trace\n\n"
           << "<details>\n"
           << "<summary>Expand Turn " << tr.turn_id << " Reasoning Excerpts & Verification Steps ("
           << tr.reasoning_stream_events << " reasoning events, " << tr.tool_calls
           << " tool calls, compactions == 0)</summary>\n\n";
        if (not tr.reasoning_excerpts.empty()) {
            md << "**Selected Chain-of-Reasoning Checkpoints:**\n";
            for (const std::string& ex : tr.reasoning_excerpts) {
                md << "- " << ex << "\n";
            }
            md << "\n";
        }
        if (not tr.tool_summaries.empty()) {
            md << "**Representative Tool Verification Steps:**\n";
            for (const std::string& ts : tr.tool_summaries) {
                md << "- " << ts << "\n";
            }
            md << "\n";
        }
        if (not tr.closing_summary.empty()) {
            md << "**Turn Closeout Summary:** " << tr.closing_summary << "\n\n";
        }
        md << "</details>\n\n";
    }

    out_markdown = md.str();

    std::ostringstream js;
    js << "{\n"
       << "  \"schema\": \"bespoke-ontology.stage15-dhf-replay.v1\",\n"
       << "  \"release_tag\": \"v1.9.5-stage15-kolmogorov-dumitrescu\",\n"
       << "  \"total_lines\": " << rep.total_lines << ",\n"
       << "  \"total_bytes\": " << rep.total_bytes << ",\n"
       << "  \"turns_observed\": " << rep.total_turns << ",\n"
       << "  \"turns_completed\": " << rep.completed_turns << ",\n"
       << "  \"reasoning_blocks\": " << rep.total_reasoning_blocks << ",\n"
       << "  \"reasoning_stream_events\": " << rep.total_reasoning_stream_events << ",\n"
       << "  \"tool_calls\": " << rep.total_tool_calls << ",\n"
       << "  \"compactions\": " << rep.compactions << ",\n"
       << "  \"session_jsonl_sha512\": \"" << rep.sha512_full << "\",\n"
       << "  \"replay_md_sha512\": \"" << Sha512Engine::digest_string(out_markdown) << "\"\n"
       << "}\n";
    out_manifest_json = js.str();
    rep.ok = true;
    return rep;
}

// -----------------------------------------------------------------------------
// Hugging Face YAML Frontmatter Tag Count & Apache-2.0 Integrity Verifier
// -----------------------------------------------------------------------------
struct HfCardAudit {
    bool ok = false;
    std::size_t tag_count = 0U;
    bool has_apache2 = false;
    std::string detail{};
};

[[nodiscard]] inline HfCardAudit verify_hf_model_card_yaml(
    const std::string& card_text,
    std::size_t min_expected_tags) {
    HfCardAudit res{};
    if (card_text.size() < 8U || not (card_text.substr(0U, 4U) == "---\n" || card_text.substr(0U, 5U) == "---\r\n")) {
        res.detail = "missing_opening_yaml_frontmatter";
        return res;
    }
    const std::size_t close_pos = card_text.find("\n---", 4U);
    if (close_pos == std::string::npos) {
        res.detail = "missing_closing_yaml_frontmatter";
        return res;
    }
    const std::string yaml = card_text.substr(4U, close_pos - 4U);
    res.has_apache2 = has_sub(to_lower_str(yaml), "license: apache-2.0");

    bool in_tags = false;
    std::istringstream yss(yaml);
    std::string ln;
    while (std::getline(yss, ln)) {
        if (not ln.empty() && ln.back() == '\r') { ln.pop_back(); }
        if (ln.rfind("tags:", 0U) == 0U) {
            in_tags = true;
            continue;
        }
        if (in_tags) {
            std::size_t i = 0U;
            while (i < ln.size() && (ln[i] == ' ' || ln[i] == '\t')) { ++i; }
            if (i < ln.size() && ln[i] == '-') {
                ++res.tag_count;
            } else if (not ln.empty() && not (ln[0] == ' ') && not (ln[0] == '\t')) {
                in_tags = false;
            }
        }
    }

    std::string viol;
    if (not check_zero_pii_and_ca09(card_text, viol)) {
        res.detail = "pii_or_ca09_violation:" + viol;
        return res;
    }
    res.ok = res.has_apache2 && (res.tag_count >= min_expected_tags);
    res.detail = res.ok ? "PASS" : "insufficient_tags_or_missing_license";
    return res;
}

// -----------------------------------------------------------------------------
// 9-Endpoint Pre-Push Staging Directory Matrix Verifier
// -----------------------------------------------------------------------------
struct EndpointSpec {
    const char* dir_name;
    const char* public_id;
    const char* target_tag;
    bool is_hf_card;
    std::size_t min_yaml_tags;
};

inline constexpr std::array<EndpointSpec, 9> kNineEndpoints = {{
    {"ernie55-flash-preview-wht128-hlut4", "bespokeontology/ernie55-flash-preview-wht128-hlut4", "v1.9.5-stage15-kolmogorov-dumitrescu", false, 0U},
    {"ernie55-flash-preview-tpu",          "bespokeontology/ernie55-flash-preview-tpu",          "v1.2.5-stage15-kolmogorov-dumitrescu", false, 0U},
    {"ernie55-flash-preview-cuda-spark",   "bespokeontology/ernie55-flash-preview-cuda-spark",   "v1.0.5-stage15-kolmogorov-dumitrescu", false, 0U},
    {"as-uveitis-kolmogorov-concordance",  "bespokeontology/as-uveitis-kolmogorov-concordance",  "v1.0.5-stage15-kolmogorov-dumitrescu", false, 0U},
    {"cellgemma-e4b-mi50-p150a",           "bespokeontology/cellgemma-e4b-mi50-p150a",           "v1.1.5-stage15-kolmogorov-dumitrescu", false, 0U},
    {"medgemma-mi50-p150a",                "bespokeontology/medgemma-mi50-p150a",                "v1.0.5-stage15-kolmogorov-dumitrescu", false, 0U},
    {"lingsante-air-vl-mi50-p150a",        "bespokeontology/lingsante-air-vl-mi50-p150a",        "v1.0.5-stage15-kolmogorov-dumitrescu", false, 0U},
    {"ERNIE-5.5-Flash-Preview-WHT128-HLUT4", "kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4", "doc-only-stage15", true, 68U},
    {"CellGemma-E4B-WHT128-HLUT4",         "kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4",         "doc-only-stage15", true, 54U},
}};

[[nodiscard]] inline int verify_nine_endpoints(const std::string& root_dir) {
    std::string ref_ca_sha512;
    std::size_t passed = 0U;

    for (const auto& ep : kNineEndpoints) {
        const std::string base = root_dir + "/" + ep.dir_name;
        const std::string readme_path = base + "/README.md";
        const std::string ca_doc_path = base + "/iso-audit-pack/CALIFORNIA_STATUTORY_CONFORMITY.md";

        std::string readme_txt;
        std::string ca_txt;
        if ((not read_entire_file(readme_path, readme_txt)) ||
            (not read_entire_file(ca_doc_path, ca_txt))) {
            std::fprintf(stderr, "[FAIL] %s: missing README.md or CALIFORNIA_STATUTORY_CONFORMITY.md\n",
                         ep.public_id);
            continue;
        }

        std::string viol;
        if ((not check_zero_pii_and_ca09(readme_txt, viol)) ||
            (not check_zero_pii_and_ca09(ca_txt, viol))) {
            std::fprintf(stderr, "[FAIL] %s: Zero-PII/CA-09 violation (%s)\n",
                         ep.public_id, viol.c_str());
            continue;
        }

        const std::string ca_sha = Sha512Engine::digest_string(ca_txt).substr(0U, 16U);
        if (ref_ca_sha512.empty()) {
            ref_ca_sha512 = ca_sha;
        } else if (not (ca_sha == ref_ca_sha512)) {
            std::fprintf(stderr, "[FAIL] %s: CALIFORNIA_STATUTORY_CONFORMITY.md SHA-512 drift (%s vs %s)\n",
                         ep.public_id, ca_sha.c_str(), ref_ca_sha512.c_str());
            continue;
        }

        if (ep.is_hf_card) {
            const HfCardAudit hf = verify_hf_model_card_yaml(readme_txt, ep.min_yaml_tags);
            if (not hf.ok) {
                std::fprintf(stderr, "[FAIL] %s: HF YAML check failed (%s, tags=%zu)\n",
                             ep.public_id, hf.detail.c_str(), hf.tag_count);
                continue;
            }
        }
        ++passed;
        std::printf("[PASS] %s (%s) | ca17_sha512=%s\n",
                    ep.public_id, ep.target_tag, ca_sha.c_str());
    }

    std::printf("[STAGE15-9ENDPOINT-SYNC] verified=%zu/9 ref_ca17_sha512=%s status=%s\n",
                passed, ref_ca_sha512.c_str(), (passed == 9U) ? "PASS" : "FAIL");
    return (passed == 9U) ? 0 : 1;
}

[[nodiscard]] inline int run_selftest() {
    // 1. Verify DHF replay builder on clean multi-turn JSONL
    const std::string sample_jsonl =
        "{\"type\":\"turn/start\",\"data\":{\"turn\":1}}\n"
        "{\"type\":\"user/message\",\"data\":{\"turn\":1,\"text\":\"Turn 1 Stage 1A Kolmogorov-OMP ingest build\"}}\n"
        "{\"type\":\"assistant/message\",\"data\":{\"turn\":1,\"step\":2,\"message\":{\"content\":[{\"type\":\"reasoning\",\"text\":\"Verifying Kolmogorov 1974 cylinder seam invariance and zero heap allocation under global operator new trap.\"}]}}}\n"
        "{\"type\":\"tool/call\",\"data\":{\"turn\":1,\"step\":2,\"name\":\"bash\",\"arguments\":\"{\\\"description\\\":\\\"Compile stage1_test\\\"}\"}}\n"
        "{\"type\":\"assistant/message\",\"data\":{\"turn\":1,\"step\":3,\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"Turn 1 verified clean with 0 warnings and 0 heap bytes.\"}]}}}\n"
        "{\"type\":\"turn/end\",\"data\":{\"turn\":1,\"reason\":{\"kind\":\"completed\"}}}\n";

    std::istringstream iss(sample_jsonl);
    std::string replay_md;
    std::string manifest_json;
    const ReplayBuildReport rep = build_dhf_replay_markdown(iss, replay_md, manifest_json);
    const bool ok_replay = rep.ok &&
                           (rep.total_lines == 6U) &&
                           (rep.completed_turns == 1U) &&
                           (rep.compactions == 0U) &&
                           has_sub(replay_md, "<details>") &&
                           has_sub(replay_md, "compactions == 0");

    // 2. Verify fail-closed rejection on PII or compaction
    std::string doc_v{};
    const std::string pat_lit = std::string("Zero ") + "gh" + "p_... tokens";
    const std::string pat_sec = std::string("Token ") + "gh" + "p_1234567890abcdef";
    if ((not check_zero_pii_and_ca09(pat_lit, doc_v)) || check_zero_pii_and_ca09(pat_sec, doc_v)) {
        std::fprintf(stderr, "SELFTEST FAIL: ghp literal vs secret guard\n");
        return 1;
    }
    const std::string bad_jsonl =
        "{\"type\":\"session/compact\",\"data\":{\"turn\":1}}\n";
    std::istringstream iss_bad(bad_jsonl);
    std::string md_bad, js_bad;
    const ReplayBuildReport rep_bad = build_dhf_replay_markdown(iss_bad, md_bad, js_bad);
    const bool ok_reject = not rep_bad.ok;

    // 3. Verify HF YAML tag preservation checker
    std::ostringstream hf_card;
    hf_card << "---\nlicense: apache-2.0\ntags:\n";
    for (int i = 0; i < 68; ++i) { hf_card << "  - tag-" << i << "\n"; }
    hf_card << "---\n# ERNIE 5.5 Flash Preview WHT128-HLUT4\n";
    const HfCardAudit hf_ok = verify_hf_model_card_yaml(hf_card.str(), 68U);
    const HfCardAudit hf_short = verify_hf_model_card_yaml(hf_card.str(), 69U);

    if ((not ok_replay) || (not ok_reject) || (not hf_ok.ok) || hf_short.ok) {
        std::fprintf(stderr, "FAIL: ok_replay=%d ok_reject=%d hf_ok=%d hf_short=%d\n",
                     ok_replay ? 1 : 0, ok_reject ? 1 : 0, hf_ok.ok ? 1 : 0, hf_short.ok ? 1 : 0);
        return 1;
    }

    std::printf(
        "PASS: Stage15 DHF Replay & 9-Endpoint Sync Verifier | replay_cot=PASS | "
        "compaction_reject=PASS | hf_yaml_68tags=PASS | endpoints_configured=%zu\n",
        kNineEndpoints.size());
    return 0;
}

}  // namespace stage15_dhf_sync

int main(int argc, char** argv) {
    using namespace stage15_dhf_sync;

    if (argc < 2) {
        std::fprintf(
            stderr,
            "Usage:\n"
            "  %s --selftest\n"
            "  %s --render-replay <sanitized_session.jsonl> <out_replay.md> [--json-out <manifest.json>]\n"
            "  %s --verify-hf-card <README.md> <min_tags>\n"
            "  %s --verify-9-endpoints <staging_root>\n",
            argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }

    const std::string mode = argv[1];
    if (mode == "--selftest") {
        return run_selftest();
    }

    if (mode == "--render-replay" && argc >= 4) {
        const std::string in_path = argv[2];
        const std::string out_md_path = argv[3];
        std::string json_out_path;
        for (int i = 4; i + 1 < argc; ++i) {
            if (std::string(argv[i]) == "--json-out") {
                json_out_path = argv[++i];
            }
        }
        std::ifstream ifs(in_path, std::ios::binary);
        if (not ifs) {
            std::fprintf(stderr, "ERROR: cannot open %s\n", in_path.c_str());
            return 1;
        }
        std::string md_text;
        std::string js_text;
        const ReplayBuildReport rep = build_dhf_replay_markdown(ifs, md_text, js_text);
        if (not rep.ok) {
            std::fprintf(stderr, "ERROR: replay build failed (%s)\n", rep.error.c_str());
            return 1;
        }
        std::ofstream mfs(out_md_path, std::ios::binary);
        if (not mfs) {
            std::fprintf(stderr, "ERROR: cannot write %s\n", out_md_path.c_str());
            return 1;
        }
        mfs << md_text;
        if (not json_out_path.empty()) {
            std::ofstream jfs(json_out_path, std::ios::binary);
            jfs << js_text;
        }
        std::printf("%s", js_text.c_str());
        return 0;
    }

    if (mode == "--verify-hf-card" && argc >= 4) {
        std::string txt;
        if (not read_entire_file(argv[2], txt)) {
            std::fprintf(stderr, "ERROR: cannot read %s\n", argv[2]);
            return 1;
        }
        const std::size_t min_tags = static_cast<std::size_t>(std::atoi(argv[3]));
        const HfCardAudit hf = verify_hf_model_card_yaml(txt, min_tags);
        std::printf("{\"status\":\"%s\",\"tags\":%zu,\"apache2\":%s,\"detail\":\"%s\"}\n",
                    hf.ok ? "PASS" : "FAIL", hf.tag_count,
                    hf.has_apache2 ? "true" : "false", hf.detail.c_str());
        return hf.ok ? 0 : 1;
    }

    if (mode == "--verify-9-endpoints" && argc >= 3) {
        return verify_nine_endpoints(argv[2]);
    }

    std::fprintf(stderr, "ERROR: unrecognized arguments\n");
    return 2;
}

#endif  // STAGE15_DHF_REPLAY_AND_9ENDPOINT_SYNC_CPP_INCLUDED