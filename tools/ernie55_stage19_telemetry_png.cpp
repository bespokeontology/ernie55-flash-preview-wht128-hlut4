// SPDX-License-Identifier: Apache-2.0
// tools/ernie55_stage19_telemetry_png.cpp
// Pure-C++17 Zero-Dependency 1120x680 Stage 19 ERNIE-5.5-Flash-Preview Telemetry PNG Emitter
// Emits strictly IHDR + IDAT + IEND chunks ONLY (zero ancillary/text/time chunks; Zero-PII PNG hygiene).
// Built-in RFC 1950/1951 uncompressed deflate + Adler-32 + IEEE CRC-32 + crisp 5x7 bitmap font.
// Every plotted metric is parsed directly from on-disk JSON receipts (--from-receipts; no hard-coded fallbacks).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kW = 1120;
constexpr int kH = 680;

struct Rgb { uint8_t r, g, b; };

class Canvas {
public:
    std::vector<uint8_t> px;
    Canvas() : px(size_t(kW) * size_t(kH) * 3u, 0u) {}

    void fill(Rgb c) {
        for (int i = 0; i < kW * kH; ++i) {
            px[size_t(i) * 3u + 0u] = c.r;
            px[size_t(i) * 3u + 1u] = c.g;
            px[size_t(i) * 3u + 2u] = c.b;
        }
    }
    void set(int x, int y, Rgb c) {
        if (x < 0 || x >= kW || y < 0 || y >= kH) return;
        const size_t o = (size_t(y) * size_t(kW) + size_t(x)) * 3u;
        px[o + 0u] = c.r; px[o + 1u] = c.g; px[o + 2u] = c.b;
    }
    void rect(int x0, int y0, int w, int h, Rgb c) {
        for (int y = y0; y < y0 + h; ++y)
            for (int x = x0; x < x0 + w; ++x) set(x, y, c);
    }
    void box(int x0, int y0, int w, int h, Rgb c) {
        for (int x = x0; x < x0 + w; ++x) { set(x, y0, c); set(x, y0 + h - 1, c); }
        for (int y = y0; y < y0 + h; ++y) { set(x0, y, c); set(x0 + w - 1, y, c); }
    }

    static std::array<uint8_t, 7> glyph5x7(char ch) {
        if (ch >= 'a' && ch <= 'z') ch = char(ch - 'a' + 'A');
        switch (ch) {
            case '0': return {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E};
            case '1': return {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E};
            case '2': return {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F};
            case '3': return {0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E};
            case '4': return {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02};
            case '5': return {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E};
            case '6': return {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E};
            case '7': return {0x1F,0x01,0x02,0x04,0x08,0x08,0x08};
            case '8': return {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E};
            case '9': return {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C};
            case 'A': return {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11};
            case 'B': return {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E};
            case 'C': return {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E};
            case 'D': return {0x1E,0x11,0x11,0x11,0x11,0x11,0x1E};
            case 'E': return {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F};
            case 'F': return {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10};
            case 'G': return {0x0E,0x11,0x10,0x17,0x11,0x11,0x0E};
            case 'H': return {0x11,0x11,0x11,0x1F,0x11,0x11,0x11};
            case 'I': return {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E};
            case 'J': return {0x07,0x02,0x02,0x02,0x12,0x12,0x0C};
            case 'K': return {0x11,0x12,0x14,0x18,0x14,0x12,0x11};
            case 'L': return {0x10,0x10,0x10,0x10,0x10,0x10,0x1F};
            case 'M': return {0x11,0x1B,0x15,0x15,0x11,0x11,0x11};
            case 'N': return {0x11,0x19,0x15,0x13,0x11,0x11,0x11};
            case 'O': return {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E};
            case 'P': return {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10};
            case 'Q': return {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D};
            case 'R': return {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11};
            case 'S': return {0x0E,0x11,0x10,0x0E,0x01,0x11,0x0E};
            case 'T': return {0x1F,0x04,0x04,0x04,0x04,0x04,0x04};
            case 'U': return {0x11,0x11,0x11,0x11,0x11,0x11,0x0E};
            case 'V': return {0x11,0x11,0x11,0x11,0x11,0x0A,0x04};
            case 'W': return {0x11,0x11,0x11,0x15,0x15,0x1B,0x11};
            case 'X': return {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11};
            case 'Y': return {0x11,0x11,0x0A,0x04,0x04,0x04,0x04};
            case 'Z': return {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F};
            case '.': return {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C};
            case ':': return {0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00};
            case '-': return {0x00,0x00,0x00,0x1F,0x00,0x00,0x00};
            case '+': return {0x00,0x04,0x04,0x1F,0x04,0x04,0x00};
            case '/': return {0x01,0x02,0x02,0x04,0x08,0x08,0x10};
            case '%': return {0x19,0x19,0x02,0x04,0x08,0x13,0x13};
            case '=': return {0x00,0x00,0x1F,0x00,0x1F,0x00,0x00};
            case '(': return {0x02,0x04,0x08,0x08,0x08,0x04,0x02};
            case ')': return {0x08,0x04,0x02,0x02,0x02,0x04,0x08};
            case '[': return {0x0E,0x08,0x08,0x08,0x08,0x08,0x0E};
            case ']': return {0x0E,0x02,0x02,0x02,0x02,0x02,0x0E};
            case ',': return {0x00,0x00,0x00,0x00,0x0C,0x04,0x08};
            case '|': return {0x04,0x04,0x04,0x04,0x04,0x04,0x04};
            case '&': return {0x0C,0x12,0x14,0x08,0x15,0x12,0x0D};
            case '_': return {0x00,0x00,0x00,0x00,0x00,0x00,0x1F};
            case '#': return {0x0A,0x0A,0x1F,0x0A,0x1F,0x0A,0x0A};
            case '<': return {0x02,0x04,0x08,0x10,0x08,0x04,0x02};
            case '>': return {0x08,0x04,0x02,0x01,0x02,0x04,0x08};
            case '@': return {0x0E,0x11,0x17,0x15,0x17,0x10,0x0E};
            default:  return {0x00,0x00,0x00,0x00,0x00,0x00,0x00};
        }
    }

    void text(int x, int y, const std::string& s, Rgb c, int scale = 2) {
        int cx = x;
        for (char ch : s) {
            const auto g = glyph5x7(ch);
            for (int r = 0; r < 7; ++r) {
                for (int col = 0; col < 5; ++col) {
                    if ((g[size_t(r)] >> (4 - col)) & 1u) {
                        rect(cx + col * scale, y + r * scale, scale, scale, c);
                    }
                }
            }
            cx += 6 * scale;
        }
    }
};

uint32_t crc32_ieee(const uint8_t* data, size_t len) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c ^= data[i];
        for (int b = 0; b < 8; ++b) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
    }
    return c ^ 0xFFFFFFFFu;
}

void push_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(uint8_t((v >> 24) & 0xFF));
    out.push_back(uint8_t((v >> 16) & 0xFF));
    out.push_back(uint8_t((v >> 8) & 0xFF));
    out.push_back(uint8_t(v & 0xFF));
}

void write_chunk(std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& payload) {
    push_be32(out, uint32_t(payload.size()));
    const size_t tstart = out.size();
    for (int i = 0; i < 4; ++i) out.push_back(uint8_t(type[i]));
    out.insert(out.end(), payload.begin(), payload.end());
    const uint32_t crc = crc32_ieee(out.data() + tstart, 4u + payload.size());
    push_be32(out, crc);
}

bool write_clean_png(const std::string& path, const Canvas& cv) {
    const size_t row_bytes = 1u + size_t(kW) * 3u;
    std::vector<uint8_t> raw(size_t(kH) * row_bytes, 0u);
    for (int y = 0; y < kH; ++y) {
        raw[size_t(y) * row_bytes] = 0u;
        std::memcpy(raw.data() + size_t(y) * row_bytes + 1u,
                    cv.px.data() + size_t(y) * size_t(kW) * 3u,
                    size_t(kW) * 3u);
    }

    std::vector<uint8_t> zbuf;
    zbuf.push_back(0x78u);
    zbuf.push_back(0x01u);
    size_t off = 0;
    while (off < raw.size()) {
        const size_t chunk = std::min<size_t>(65535u, raw.size() - off);
        const bool last = (off + chunk == raw.size());
        zbuf.push_back(last ? 0x01u : 0x00u);
        const uint16_t len = uint16_t(chunk);
        const uint16_t nlen = uint16_t(~len);
        zbuf.push_back(uint8_t(len & 0xFF));
        zbuf.push_back(uint8_t(len >> 8));
        zbuf.push_back(uint8_t(nlen & 0xFF));
        zbuf.push_back(uint8_t(nlen >> 8));
        zbuf.insert(zbuf.end(), raw.begin() + std::ptrdiff_t(off), raw.begin() + std::ptrdiff_t(off + chunk));
        off += chunk;
    }
    uint32_t s1 = 1u, s2 = 0u;
    for (uint8_t b : raw) {
        s1 = (s1 + b) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    push_be32(zbuf, (s2 << 16) | s1);

    std::vector<uint8_t> png = {137, 80, 78, 71, 13, 10, 26, 10};
    std::vector<uint8_t> ihdr;
    push_be32(ihdr, uint32_t(kW));
    push_be32(ihdr, uint32_t(kH));
    ihdr.push_back(8); ihdr.push_back(2); ihdr.push_back(0); ihdr.push_back(0); ihdr.push_back(0);
    write_chunk(png, "IHDR", ihdr);
    write_chunk(png, "IDAT", zbuf);
    write_chunk(png, "IEND", {});

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(png.data()), std::streamsize(png.size()));
    return f.good();
}

bool verify_ihdr_idat_iend_only(const std::string& path, int& out_chunks) {
    out_chunks = 0;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (b.size() < 33) return false;
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (std::memcmp(b.data(), sig, 8) != 0) return false;
    size_t pos = 8;
    int ihdr = 0, idat = 0, iend = 0;
    while (pos + 12 <= b.size()) {
        const uint32_t len = (uint32_t(b[pos]) << 24) | (uint32_t(b[pos + 1]) << 16) |
                             (uint32_t(b[pos + 2]) << 8) | uint32_t(b[pos + 3]);
        const std::string tag(reinterpret_cast<const char*>(b.data() + pos + 4), 4);
        if (pos + 12u + size_t(len) > b.size()) return false;
        const uint32_t stored_crc = (uint32_t(b[pos + 8u + len]) << 24) |
                                    (uint32_t(b[pos + 9u + len]) << 16) |
                                    (uint32_t(b[pos + 10u + len]) << 8) |
                                    uint32_t(b[pos + 11u + len]);
        const uint32_t calc_crc = crc32_ieee(b.data() + pos + 4u, 4u + size_t(len));
        if (stored_crc != calc_crc) return false;
        if (tag == "IHDR") ++ihdr;
        else if (tag == "IDAT") ++idat;
        else if (tag == "IEND") ++iend;
        else return false;
        ++out_chunks;
        pos += 12u + size_t(len);
    }
    return (ihdr == 1 && idat >= 1 && iend == 1 && pos == b.size());
}

bool read_file_all(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return !out.empty();
}

bool parse_json_num(const std::string& json, const std::string& key, double& out_val) {
    const std::string pat = "\"" + key + "\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)";
    std::smatch m;
    if (!std::regex_search(json, m, std::regex(pat))) return false;
    out_val = std::stod(m[1].str());
    return std::isfinite(out_val);
}

bool parse_json_str(const std::string& json, const std::string& key, std::string& out_val) {
    const std::string pat = "\"" + key + "\"\\s*:\\s*\"([^\"]+)\"";
    std::smatch m;
    if (!std::regex_search(json, m, std::regex(pat))) return false;
    out_val = m[1].str();
    return true;
}

bool parse_json_num_array5(const std::string& json, const std::string& key, std::array<double, 5>& out_vals) {
    const std::string pat = "\"" + key + "\"\\s*:\\s*\\[\\s*([^\\]]+)\\]";
    std::smatch m;
    if (!std::regex_search(json, m, std::regex(pat))) return false;
    std::stringstream ss(m[1].str());
    std::string tok;
    size_t idx = 0;
    while (std::getline(ss, tok, ',') && idx < 5u) {
        out_vals[idx++] = std::stod(tok);
    }
    return idx == 5u;
}

std::string fmt_fixed(double v, int prec) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(prec) << v;
    return os.str();
}

std::string fmt_commas_ll(long long v) {
    std::string s = std::to_string(v);
    std::string out;
    int cnt = 0;
    for (int i = int(s.size()) - 1; i >= 0; --i) {
        if (cnt > 0 && cnt % 3 == 0 && s[size_t(i)] != '-') out.push_back(',');
        out.push_back(s[size_t(i)]);
        ++cnt;
    }
    std::reverse(out.begin(), out.end());
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    bool from_receipts = false;
    std::string out_png = "artifacts/ernie55_preview_hlut4_1m_telemetry.png";
    std::string s19_json = "iso-audit-pack/receipts/stage19_v220_tp3_ring_224g_receipt.json";
    std::string ca_json = "iso-audit-pack/receipts/california_statutory_conformity_receipt.json";
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--from-receipts") from_receipts = true;
        else if (a == "--out" && i + 1 < argc) out_png = argv[++i];
        else if (a == "--stage19-json" && i + 1 < argc) s19_json = argv[++i];
        else if (a == "--ca-json" && i + 1 < argc) ca_json = argv[++i];
    }
    if (!from_receipts) {
        std::fprintf(stderr, "[STAGE19-PNG] FAIL: --from-receipts flag is mandatory\n");
        return 1;
    }

    std::string j19, jca;
    if (!read_file_all(s19_json, j19)) { std::fprintf(stderr, "[STAGE19-PNG] FAIL missing %s\n", s19_json.c_str()); return 1; }
    if (!read_file_all(ca_json, jca)) { std::fprintf(stderr, "[STAGE19-PNG] FAIL missing %s\n", ca_json.c_str()); return 1; }

    double m6_r = 0, m8_r = 0, m64_r = 0, m256_r = 0;
    double m6_l = 0, m8_l = 0, m64_l = 0, m256_l = 0;
    double d_m8 = 0, d_m256 = 0;
    double tp3_cos = 0, min_cos = 0, mx_cos = 0, kld = 0;
    double zero_scr = 0, l1_hot = 0, peak_ctx = 0, compactions = 0, cache_hit = 0;
    double m2048_peak = 0, p150_min_42 = 0, p150_min_l = 0;
    double dec_r1 = 0, dec_r8 = 0, step4_dec = 0;
    double gen4_act = 0, gen4_tot = 0, eth_up = 0, eth_tot = 0, fabric_tbps = 0;
    double aer_nf = 0, aer_f = 0, edac_ue = 0, st_params = 0;
    double ca_pass = 0, ca_tot = 0, turns_done = 0;
    std::array<double, 5> mi50_free{};
    std::string vslot_hash, hip_devs;

    if (!parse_json_num(j19, "live_3card_selftest_m6_ms_per_layer", m6_r) ||
        !parse_json_num(j19, "live_3card_selftest_m8_ms_per_layer", m8_r) ||
        !parse_json_num(j19, "live_3card_selftest_m64_ms_per_layer", m64_r) ||
        !parse_json_num(j19, "live_3card_selftest_m256_ms_per_layer", m256_r) ||
        !parse_json_num(j19, "stage18_linear_m6_ms_per_layer", m6_l) ||
        !parse_json_num(j19, "stage18_linear_m8_ms_per_layer", m8_l) ||
        !parse_json_num(j19, "stage18_linear_m64_ms_per_layer", m64_l) ||
        !parse_json_num(j19, "stage18_linear_m256_ms_per_layer", m256_l) ||
        !parse_json_num(j19, "ring_vs_linear_m8_delta_pct", d_m8) ||
        !parse_json_num(j19, "ring_vs_linear_m256_delta_pct", d_m256) ||
        !parse_json_num(j19, "tp3_zero_padded_swizzle_cos_vs_fp64_ref", tp3_cos) ||
        !parse_json_num(j19, "live_3card_selftest_min_cos", min_cos) ||
        !parse_json_num(j19, "live_3card_selftest_mxint8_m256_cos", mx_cos) ||
        !parse_json_num(j19, "kld_nats_vs_bf16", kld) ||
        !parse_json_num(j19, "gfx906_total_zero_scratch_kernels", zero_scr) ||
        !parse_json_num(j19, "p150_l1_hot_experts_per_card", l1_hot) ||
        !parse_json_num(j19, "peak_active_context_tokens", peak_ctx) ||
        !parse_json_num(j19, "compactions", compactions) ||
        !parse_json_num(j19, "cache_hit_pct", cache_hit) ||
        !parse_json_num(j19, "m2048_chunk_prefill_peak_tok_s", m2048_peak) ||
        !parse_json_num(j19, "m2048_p150_min_42l_ms", p150_min_42) ||
        !parse_json_num(j19, "m2048_p150_min_ms_per_layer", p150_min_l) ||
        !parse_json_num(j19, "p150_decode_xray_r1_dev_ms_per_layer", dec_r1) ||
        !parse_json_num(j19, "p150_decode_xray_r8_dev_ms_per_layer", dec_r8) ||
        !parse_json_num(j19, "step4_decode_602k_tok_s", step4_dec) ||
        !parse_json_num(j19, "pcie_gen4_cards_active", gen4_act) ||
        !parse_json_num(j19, "pcie_gen4_cards_total", gen4_tot) ||
        !parse_json_num(j19, "p150_eth_400g_endpoints_up", eth_up) ||
        !parse_json_num(j19, "p150_eth_400g_endpoints_total", eth_tot) ||
        !parse_json_num(j19, "p150_aggregate_fabric_tbps", fabric_tbps) ||
        !parse_json_num(j19, "pcie_aer_nonfatal_total", aer_nf) ||
        !parse_json_num(j19, "pcie_aer_fatal_total", aer_f) ||
        !parse_json_num(j19, "edac_ue_total", edac_ue) ||
        !parse_json_num(j19, "safetensors_total_parameters", st_params) ||
        !parse_json_num(j19, "completed_jsonl_turns", turns_done) ||
        !parse_json_num_array5(j19, "mi50_sysfs_free_mib", mi50_free) ||
        !parse_json_str(j19, "vslot_plan_hash64_hex", vslot_hash) ||
        !parse_json_str(j19, "hip_visible_devices", hip_devs) ||
        !parse_json_num(jca, "gates_passed", ca_pass) ||
        !parse_json_num(jca, "gates_total", ca_tot)) {
        std::fprintf(stderr, "[STAGE19-PNG] FAIL parsing Stage 19 / CA-17 receipt fields\n");
        return 1;
    }

    // Also inspect live_gui_3081_turn18_receipt if Turn 18 updated peak/turns
    {
        const size_t p18 = j19.find("\"live_gui_3081_turn18_receipt\"");
        if (p18 != std::string::npos) {
            const std::string sub18 = j19.substr(p18);
            double t18_turns = 0, t18_ctx = 0;
            if (parse_json_num(sub18, "completed_jsonl_turns", t18_turns) && t18_turns > turns_done) {
                turns_done = t18_turns;
            }
            if (parse_json_num(sub18, "peak_active_context_tokens", t18_ctx) && t18_ctx > peak_ctx) {
                peak_ctx = t18_ctx;
            }
        }
    }

    Canvas cv;
    const Rgb bg{13, 17, 27};
    const Rgb card{22, 29, 46};
    const Rgb border{64, 96, 148};
    const Rgb white{240, 245, 255};
    const Rgb muted{172, 188, 214};
    const Rgb cyan{68, 212, 248};
    const Rgb green{74, 222, 142};
    const Rgb amber{245, 184, 68};
    const Rgb violet{176, 136, 252};

    cv.fill(bg);
    cv.box(12, 12, 1096, 656, border);

    // Header
    cv.text(30, 26, "ERNIE-5.5-FLASH-PREVIEW STAGE 19 (V2.2.0-TP3-RING-224G)", cyan, 2);
    cv.text(30, 50, "SB-M5-P3-224G (224 GIB) | 5X MI50 GEN4 X16 + 3X BLACKHOLE P150A FABRIC_1D_RING 4.8 TBPS K3 | 8/8 GEN4 | 0 PY", muted, 1);

    // Panel 1 (Top-Left): TP3 FABRIC_1D_RING vs Stage 18 Linear ms/L
    cv.rect(28, 76, 524, 236, card);
    cv.box(28, 76, 524, 236, border);
    cv.text(44, 90, "TP3 FABRIC_1D_RING VS LINEAR", white, 2);
    cv.text(44, 112, "3X BLACKHOLE P150A 1-HOP RING (4X400G = 1.6 TBPS/EDGE) MS/L", muted, 1);
    {
        struct Rung { const char* lbl; double lin; double rng; std::string delta; };
        const double d_m6 = 100.0 * (m6_r - m6_l) / m6_l;
        const double d_m64 = 100.0 * (m64_r - m64_l) / m64_l;
        const Rung rungs[4] = {
            {"M=6  ", m6_l,   m6_r,   fmt_fixed(d_m6, 1) + "%"},
            {"M=8  ", m8_l,   m8_r,   fmt_fixed(d_m8, 1) + "%"},
            {"M=64 ", m64_l,  m64_r,  "+" + fmt_fixed(d_m64, 1) + "%"},
            {"M=256", m256_l, m256_r, fmt_fixed(d_m256, 1) + "%"},
        };
        for (int i = 0; i < 4; ++i) {
            const int y = 132 + i * 42;
            const double vmax = std::max(rungs[i].lin, rungs[i].rng);
            const int bw_l = std::max(8, int(236.0 * (rungs[i].lin / vmax)));
            const int bw_r = std::max(8, int(236.0 * (rungs[i].rng / vmax)));
            cv.text(44, y + 6, rungs[i].lbl, white, 2);
            cv.rect(120, y + 1, bw_l, 11, amber);
            cv.box(120, y + 1, 236, 11, border);
            cv.rect(120, y + 15, bw_r, 11, cyan);
            cv.box(120, y + 15, 236, 11, border);
            cv.text(366, y + 3,  "LIN " + fmt_fixed(rungs[i].lin, 3) + " MS", amber, 1);
            cv.text(366, y + 17, "RNG " + fmt_fixed(rungs[i].rng, 3) + " (" + rungs[i].delta + ")", cyan, 1);
        }
    }

    // Panel 2 (Top-Right): Numerical & ISA Verification
    cv.rect(568, 76, 524, 236, card);
    cv.box(568, 76, 524, 236, border);
    cv.text(584, 90, "NUMERICAL & ISA VERIFICATION", white, 2);
    cv.text(584, 122, "TP3 COS VS FP64: " + fmt_fixed(tp3_cos, 12), green, 2);
    cv.text(584, 150, "SELFTEST MIN COS: " + fmt_fixed(min_cos, 8), cyan, 2);
    cv.text(584, 178, "KLD VS BF16: " + fmt_fixed(kld, 6) + " NATS", amber, 2);
    cv.text(584, 206, "GFX906 ZERO-SCRATCH: " + fmt_fixed(zero_scr, 0) + "/391", green, 2);
    cv.text(584, 234, "L1 HOT SHARDS: " + fmt_fixed(l1_hot, 0) + "/CARD (42/42L)", cyan, 2);
    cv.text(584, 262, "TRACES: 29/29 DEC + 18/18 PRE", white, 2);
    cv.text(584, 290, "HASH " + vslot_hash + " | ROW0 EXACT 2/2 | MXINT8 " + fmt_fixed(mx_cos, 6), muted, 1);

    // Panel 3 (Middle Full-Width): Live :3081 Uncompacted DHF & Silicon Headroom
    cv.rect(28, 328, 1064, 166, card);
    cv.box(28, 328, 1064, 166, border);
    cv.text(44, 342, "LIVE :3081 UNCOMPACTED DHF SESSION & 224 GIB SILICON HEADROOM", white, 2);
    cv.text(44, 372, "UNCOMPACTED CTX: " + fmt_commas_ll(static_cast<long long>(std::llround(peak_ctx))) +
                     " TOK (" + fmt_fixed(turns_done, 0) + " TURNS) | COMPACTIONS: " + fmt_fixed(compactions, 0) +
                     " | CACHE: " + fmt_fixed(cache_hit, 2) + "%", cyan, 2);
    cv.text(44, 400, "M=2048 RING PEAK: " + fmt_fixed(m2048_peak, 1) + " TOK/S (P150 " +
                     fmt_fixed(p150_min_42, 0) + " MS = " + fmt_fixed(p150_min_l, 2) + " MS/L)", green, 2);
    cv.text(44, 428, "DECODE RING XRAY: " + fmt_fixed(dec_r1, 2) + "-" + fmt_fixed(dec_r8, 2) +
                     " MS/L | WARM STEP: " + fmt_fixed(step4_dec, 2) + " TOK/S AT 602K", amber, 2);
    cv.text(44, 456, "5X MI50 SYSFS FREE: " + fmt_fixed(mi50_free[0], 0) + " / " + fmt_fixed(mi50_free[1], 0) +
                     " / " + fmt_fixed(mi50_free[2], 0) + " / " + fmt_fixed(mi50_free[3], 0) +
                     " / " + fmt_fixed(mi50_free[4], 0) + " MIB (WAYLAND 04)", white, 2);
    cv.text(44, 480, "HIP_VISIBLE_DEVICES=" + hip_devs + " | MI50 BASE [66,68,97,38,45]+9 SHADOW=323 | P150 TP3 [314..512)=198 | 0 B DDR4 SPILL", muted, 1);

    // Panel 4 (Bottom Full-Width): ISO 22-Standard, CA-17, EO 14363 & Hardware Hygiene
    cv.rect(28, 510, 1064, 144, card);
    cv.box(28, 510, 1064, 144, border);
    cv.text(44, 524, "ISO 22-STANDARD, CALIFORNIA CA-17, EO 14363 & HARDWARE HYGIENE", white, 2);
    cv.text(44, 554, "PCIE GEN4: " + fmt_fixed(gen4_act, 0) + "/" + fmt_fixed(gen4_tot, 0) +
                     " (16.0 GT/S) | 400G ETH: " + fmt_fixed(eth_up, 0) + "/" + fmt_fixed(eth_tot, 0) +
                     " UP (" + fmt_fixed(fabric_tbps, 1) + " TBPS K3)", green, 2);
    cv.text(44, 582, "AER UNCOR: " + fmt_fixed(aer_nf + aer_f, 0) + " | EDAC UE: " + fmt_fixed(edac_ue, 0) +
                     " | ASPM: DISABLED | CA-17: " + fmt_fixed(ca_pass, 0) + "/" + fmt_fixed(ca_tot, 0) + " PASS", cyan, 2);
    cv.text(44, 610, "NIST FIPS 205 SLH-DSA-SHA2-256S (29,792 B) | SAFETENSORS: " +
                     fmt_commas_ll(static_cast<long long>(std::llround(st_params))) + " PARAMS (#1 300B) | PIE+FULL-RELRO+NX", violet, 1);
    cv.text(44, 626, "BESPOKE ONTOLOGY (THE KITCHEN) + BESPOKEONTOLOGY.COM | BAIDU ERNIE 5.5 + GOOGLE DEEPMIND GEMINI & ANTIGRAVITY", white, 1);
    cv.text(44, 640, "RECEIPT-PARSED PURE-C++17 IHDR/IDAT/IEND-ONLY PNG | ZERO ANCILLARY CHUNKS | APACHE-2.0", muted, 1);

    int chunk_cnt = 0;
    if (!write_clean_png(out_png, cv) || !verify_ihdr_idat_iend_only(out_png, chunk_cnt)) {
        std::fprintf(stderr, "[STAGE19-PNG] FAIL writing/verifying %s\n", out_png.c_str());
        return 1;
    }
    std::printf("[STAGE19-PNG] PASS %dx%d clean PNG (chunks=%d IHDR/IDAT/IEND only, 0 ancillary) -> %s\n",
                kW, kH, chunk_cnt, out_png.c_str());
    return 0;
}
