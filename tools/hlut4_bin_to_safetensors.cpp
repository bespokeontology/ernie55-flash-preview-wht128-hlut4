// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Lossless 4,096 B Page-Aligned Safetensors Wrapper & Root Index Builder
// for ERNIE-5.5-Flash-Preview WHT128-HLUT4 (4.125 bpw) Expert Shards.
//
// Zero re-quantization, zero data loss, zero Python:
//   - Prepends an exact 4,096 B safetensors JSON header (uint64_t N = 4088 + space-padded JSON)
//     ahead of the bit-identical 3,321,892,864 B hlut4_layer_XX.bin file:
//       * offset [0, 4096)        : Safetensors JSON header
//       * offset [4096, 8192)     : Tensor 1 (*.wht128_hlut4_header.weight_scale, U8, [4096])
//                                   = bit-exact original Ernie55Hlut4LayerHeader ('E5H4' + WHT128 signs)
//       * offset [8192, EOF)      : Tensor 2 (*.wht128_hlut4_weight, U8, [512, 3, 4096, 528])
//                                   = bit-exact original 3,321,888,768 B WHT128-HLUT4 payload (8,192 B aligned)
//   - Also builds root model.safetensors.index.json spanning all 45 packed_spine/*.safetensors
//     and all 45 experts_hlut4/hlut4_layer_01..45.safetensors (90 shards total) with exact
//     logical parameter total = exact_spine_params + 45 * 512 * 3 * 2048 * 2048 = 299,567,118,278 (~300B).

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint32_t kHlut4Magic = 0x34483545u; // 'E5H4'
constexpr uint32_t kHlut4Version = 1u;
constexpr uint64_t kStHeaderTotalBytes = 4096ull;
constexpr uint64_t kStJsonBytes = kStHeaderTotalBytes - 8ull; // 4088
constexpr uint64_t kBinHeaderBytes = 4096ull;
constexpr uint64_t kPayloadBytes = 512ull * 3ull * 4096ull * 528ull; // 3,321,888,768
constexpr uint64_t kExpectedBinBytes = kBinHeaderBytes + kPayloadBytes; // 3,321,892,864
constexpr uint64_t kExpectedOutBytes = kStHeaderTotalBytes + kExpectedBinBytes; // 3,321,896,960
constexpr uint64_t kLogicalExpertParamsPerLayer = 512ull * 3ull * 2048ull * 2048ull; // 6,442,450,944

struct Sha256 {
    uint32_t h[8];
    uint64_t total_len = 0;
    uint8_t buf[64]{};
    size_t buf_len = 0;

    Sha256() {
        h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u; h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu; h[5] = 0x9b05688cu; h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
    }

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t blk[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[4*i]) << 24) | (uint32_t(blk[4*i+1]) << 16) |
                   (uint32_t(blk[4*i+2]) << 8) | uint32_t(blk[4*i+3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            const uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) {
        total_len += len;
        size_t pos = 0;
        if (buf_len > 0) {
            const size_t take = std::min(64 - buf_len, len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            pos += take;
            if (buf_len == 64) { compress(buf); buf_len = 0; }
        }
        while (pos + 64 <= len) {
            compress(data + pos);
            pos += 64;
        }
        if (pos < len) {
            buf_len = len - pos;
            std::memcpy(buf, data + pos, buf_len);
        }
    }

    std::string final_hex() {
        const uint64_t bit_len = total_len * 8ull;
        uint8_t pad[128]{};
        pad[0] = 0x80u;
        const size_t pad_len = (buf_len < 56) ? (56 - buf_len) : (120 - buf_len);
        update(pad, pad_len);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = uint8_t((bit_len >> (56 - 8*i)) & 0xFFu);
        update(len_be, 8);
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (int i = 0; i < 8; ++i) oss << std::setw(8) << h[i];
        return oss.str();
    }
};

std::string layer_prefix(int layer_id) {
    char buf[64];
    if (layer_id <= 42) {
        std::snprintf(buf, sizeof(buf), "model.layers.%d.mlp.experts", layer_id);
    } else {
        std::snprintf(buf, sizeof(buf), "model.mtp.%d.mlp.experts", layer_id - 43);
    }
    return std::string(buf);
}

std::string build_safetensors_header(int layer_id) {
    const std::string pfx = layer_prefix(layer_id);
    std::ostringstream js;
    js << "{"
       << "\"__metadata__\":{"
       << "\"format\":\"wht128_hlut4\","
       << "\"bits\":\"4\","
       << "\"bpw\":\"4.125\","
       << "\"logical_parameters\":\"" << kLogicalExpertParamsPerLayer << "\","
       << "\"e5h4_header_offset\":\"4096\","
       << "\"payload_offset\":\"8192\","
       << "\"layer_index\":\"" << layer_id << "\""
       << "},"
       << "\"" << pfx << ".wht128_hlut4_header.weight_scale\":{"
       << "\"dtype\":\"U8\","
       << "\"shape\":[4096],"
       << "\"data_offsets\":[0,4096]"
       << "},"
       << "\"" << pfx << ".wht128_hlut4_weight\":{"
       << "\"dtype\":\"U8\","
       << "\"shape\":[512,3,4096,528],"
       << "\"data_offsets\":[4096," << kExpectedBinBytes << "]"
       << "}"
       << "}";
    std::string body = js.str();
    if (body.size() > kStJsonBytes) {
        std::fprintf(stderr, "ERROR: safetensors header exceeds %llu bytes\n",
                     static_cast<unsigned long long>(kStJsonBytes));
        std::exit(2);
    }
    body.append(static_cast<size_t>(kStJsonBytes - body.size()), ' ');
    std::string hdr(static_cast<size_t>(kStHeaderTotalBytes), '\0');
    const uint64_t n = kStJsonBytes;
    std::memcpy(hdr.data(), &n, 8);
    std::memcpy(hdr.data() + 8, body.data(), body.size());
    return hdr;
}

bool write_all(int fd, const uint8_t* ptr, size_t n) {
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::write(fd, ptr + done, n - done);
        if (w <= 0) {
            if (errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

int convert_one_layer(int layer_id, const std::string& in_path, const std::string& out_path) {
    const int in_fd = ::open(in_path.c_str(), O_RDONLY);
    if (in_fd < 0) {
        std::fprintf(stderr, "ERROR: cannot open %s: %s\n", in_path.c_str(), std::strerror(errno));
        return 1;
    }
    struct stat st{};
    if (::fstat(in_fd, &st) != 0) {
        std::fprintf(stderr, "ERROR: fstat failed on %s\n", in_path.c_str());
        ::close(in_fd);
        return 1;
    }
    if (static_cast<uint64_t>(st.st_size) != kExpectedBinBytes) {
        std::fprintf(stderr, "ERROR: unexpected size for %s: got %lld expected %llu\n",
                     in_path.c_str(), static_cast<long long>(st.st_size),
                     static_cast<unsigned long long>(kExpectedBinBytes));
        ::close(in_fd);
        return 1;
    }

    uint32_t magic_ver[2]{0, 0};
    if (::pread(in_fd, magic_ver, 8, 0) != 8 ||
        magic_ver[0] != kHlut4Magic || magic_ver[1] != kHlut4Version) {
        std::fprintf(stderr, "ERROR: invalid E5H4 magic/version in %s (0x%08x / %u)\n",
                     in_path.c_str(), magic_ver[0], magic_ver[1]);
        ::close(in_fd);
        return 1;
    }

    const std::string st_hdr = build_safetensors_header(layer_id);
    const int out_fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
        std::fprintf(stderr, "ERROR: cannot create %s: %s\n", out_path.c_str(), std::strerror(errno));
        ::close(in_fd);
        return 1;
    }

    Sha256 out_sha;
    if (!write_all(out_fd, reinterpret_cast<const uint8_t*>(st_hdr.data()), st_hdr.size())) {
        std::fprintf(stderr, "ERROR: write header failed on %s\n", out_path.c_str());
        ::close(in_fd); ::close(out_fd);
        return 1;
    }
    out_sha.update(reinterpret_cast<const uint8_t*>(st_hdr.data()), st_hdr.size());

    constexpr size_t kChunk = 64u * 1024u * 1024u;
    std::vector<uint8_t> buf(kChunk);
    uint64_t copied = 0;
    while (copied < kExpectedBinBytes) {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(kChunk, kExpectedBinBytes - copied));
        const ssize_t r = ::read(in_fd, buf.data(), want);
        if (r < 0) {
            if (errno == EINTR) continue;
            std::fprintf(stderr, "ERROR: read failed on %s: %s\n", in_path.c_str(), std::strerror(errno));
            ::close(in_fd); ::close(out_fd);
            return 1;
        }
        if (r == 0) break;
        if (!write_all(out_fd, buf.data(), static_cast<size_t>(r))) {
            std::fprintf(stderr, "ERROR: write failed on %s: %s\n", out_path.c_str(), std::strerror(errno));
            ::close(in_fd); ::close(out_fd);
            return 1;
        }
        out_sha.update(buf.data(), static_cast<size_t>(r));
        copied += static_cast<uint64_t>(r);
    }

    ::close(in_fd);
    if (::fsync(out_fd) != 0) {
        std::fprintf(stderr, "ERROR: fsync failed on %s\n", out_path.c_str());
        ::close(out_fd);
        return 1;
    }
    ::close(out_fd);

    if (copied != kExpectedBinBytes) {
        std::fprintf(stderr, "ERROR: short copy on %s (%llu / %llu)\n",
                     out_path.c_str(), static_cast<unsigned long long>(copied),
                     static_cast<unsigned long long>(kExpectedBinBytes));
        return 1;
    }

    struct stat ost{};
    if (::stat(out_path.c_str(), &ost) != 0 || static_cast<uint64_t>(ost.st_size) != kExpectedOutBytes) {
        std::fprintf(stderr, "ERROR: output size mismatch on %s\n", out_path.c_str());
        return 1;
    }

    const int vfd = ::open(out_path.c_str(), O_RDONLY);
    uint64_t vlen = 0;
    uint32_t vmagic[2]{0, 0};
    if (vfd < 0 || ::pread(vfd, &vlen, 8, 0) != 8 || vlen != kStJsonBytes ||
        ::pread(vfd, vmagic, 8, static_cast<off_t>(kStHeaderTotalBytes)) != 8 ||
        vmagic[0] != kHlut4Magic || vmagic[1] != kHlut4Version) {
        std::fprintf(stderr, "ERROR: post-write verification failed on %s\n", out_path.c_str());
        if (vfd >= 0) ::close(vfd);
        return 1;
    }
    ::close(vfd);

    const std::string hex = out_sha.final_hex();
    std::printf("%s  experts_hlut4/hlut4_layer_%02d.safetensors\n", hex.c_str(), layer_id);
    std::fflush(stdout);
    return 0;
}

// Extract top-level tensor names and compute exact element sum from a safetensors header
struct SpineHeaderSummary {
    std::vector<std::string> keys;
    uint64_t total_elems = 0;
    uint64_t file_size = 0;
};

bool parse_spine_safetensors_header(const std::string& path, SpineHeaderSummary& out) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return false;
    out.file_size = static_cast<uint64_t>(st.st_size);
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint64_t hlen = 0;
    if (::pread(fd, &hlen, 8, 0) != 8 || hlen == 0 || hlen > 64ull * 1024ull * 1024ull) {
        ::close(fd);
        return false;
    }
    std::string js(static_cast<size_t>(hlen), '\0');
    size_t got = 0;
    while (got < js.size()) {
        const ssize_t r = ::pread(fd, &js[got], js.size() - got, static_cast<off_t>(8 + got));
        if (r <= 0) { ::close(fd); return false; }
        got += static_cast<size_t>(r);
    }
    ::close(fd);

    // Lightweight exact JSON scanner for safetensors top-level object:
    // { "tensor_name": { "dtype": "...", "shape": [d0, d1, ...], "data_offsets": [...] }, ... }
    size_t i = 0;
    auto skip_ws = [&]() {
        while (i < js.size() && (js[i] == ' ' || js[i] == '\n' || js[i] == '\r' || js[i] == '\t')) ++i;
    };
    auto read_str = [&]() -> std::string {
        std::string s;
        if (i >= js.size() || js[i] != '"') return s;
        ++i;
        while (i < js.size() && js[i] != '"') {
            if (js[i] == '\\' && i + 1 < js.size()) { ++i; }
            s.push_back(js[i++]);
        }
        if (i < js.size() && js[i] == '"') ++i;
        return s;
    };

    skip_ws();
    if (i >= js.size() || js[i] != '{') return false;
    ++i;
    while (i < js.size()) {
        skip_ws();
        if (i < js.size() && js[i] == '}') break;
        const std::string key = read_str();
        skip_ws();
        if (i >= js.size() || js[i] != ':') return false;
        ++i;
        skip_ws();
        if (i >= js.size() || js[i] != '{') return false;
        const size_t obj_start = i;
        int depth = 0;
        bool in_str = false;
        while (i < js.size()) {
            const char c = js[i++];
            if (in_str) {
                if (c == '\\') { if (i < js.size()) ++i; }
                else if (c == '"') in_str = false;
            } else {
                if (c == '"') in_str = true;
                else if (c == '{') ++depth;
                else if (c == '}') { if (--depth == 0) break; }
            }
        }
        const std::string obj = js.substr(obj_start, i - obj_start);
        if (key != "__metadata__") {
            out.keys.push_back(key);
            const size_t sp = obj.find("\"shape\"");
            if (sp != std::string::npos) {
                const size_t lb = obj.find('[', sp);
                const size_t rb = obj.find(']', lb);
                if (lb != std::string::npos && rb != std::string::npos) {
                    const std::string arr = obj.substr(lb + 1, rb - lb - 1);
                    uint64_t prod = 1;
                    bool any = false;
                    size_t p = 0;
                    while (p < arr.size()) {
                        while (p < arr.size() && (arr[p] < '0' || arr[p] > '9')) ++p;
                        if (p >= arr.size()) break;
                        uint64_t val = 0;
                        while (p < arr.size() && arr[p] >= '0' && arr[p] <= '9') {
                            val = val * 10ull + static_cast<uint64_t>(arr[p++] - '0');
                        }
                        prod *= val;
                        any = true;
                    }
                    if (any) out.total_elems += prod;
                }
            }
        }
        skip_ws();
        if (i < js.size() && js[i] == ',') ++i;
    }
    return !out.keys.empty();
}

int generate_root_index(const std::string& spine_dir, const std::string& out_index_path) {
    struct Entry { std::string key; std::string shard; };
    std::vector<Entry> weight_map;
    uint64_t total_spine_params = 0;
    uint64_t total_size = 0;
    int spine_shards = 0;

    auto add_spine = [&](const std::string& fname, const std::string& key_prefix) -> bool {
        SpineHeaderSummary sum;
        const std::string full = spine_dir + "/" + fname;
        if (!parse_spine_safetensors_header(full, sum)) {
            std::fprintf(stderr, "ERROR: failed to parse %s\n", full.c_str());
            return false;
        }
        total_spine_params += sum.total_elems;
        total_size += sum.file_size;
        ++spine_shards;
        for (const auto& k : sum.keys) {
            weight_map.push_back({key_prefix + k, "packed_spine/" + fname});
        }
        return true;
    };

    if (!add_spine("spine_shared.safetensors", "")) return 1;
    for (int l = 0; l <= 42; ++l) {
        char fn[64], pfx[64];
        std::snprintf(fn, sizeof(fn), "spine_layer_%02d.safetensors", l);
        std::snprintf(pfx, sizeof(pfx), "model.layers.%d.", l);
        if (!add_spine(fn, pfx)) return 1;
    }
    if (!add_spine("spine_dspark.safetensors", "")) return 1;

    uint64_t total_expert_params = 0;
    for (int l = 1; l <= 45; ++l) {
        char fn[64];
        std::snprintf(fn, sizeof(fn), "experts_hlut4/hlut4_layer_%02d.safetensors", l);
        const std::string pfx = layer_prefix(l);
        weight_map.push_back({pfx + ".wht128_hlut4_header.weight_scale", fn});
        weight_map.push_back({pfx + ".wht128_hlut4_weight", fn});
        total_expert_params += kLogicalExpertParamsPerLayer;
        total_size += kExpectedOutBytes;
    }

    const uint64_t total_params = total_spine_params + total_expert_params;
    std::ofstream ofs(out_index_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "ERROR: cannot write %s\n", out_index_path.c_str());
        return 1;
    }
    ofs << "{\n"
        << "  \"metadata\": {\n"
        << "    \"total_parameters\": \"" << total_params << "\",\n"
        << "    \"total_size\": " << total_size << "\n"
        << "  },\n"
        << "  \"weight_map\": {\n";
    for (size_t i = 0; i < weight_map.size(); ++i) {
        ofs << "    \"" << weight_map[i].key << "\": \"" << weight_map[i].shard << "\""
            << (i + 1 < weight_map.size() ? "," : "") << "\n";
    }
    ofs << "  }\n}\n";
    ofs.close();

    std::printf("[INDEX-OK] spine_shards=%d expert_shards=45 total_shards=%d entries=%zu "
                "spine_params=%llu expert_params=%llu total_params=%llu total_bytes=%llu\n",
                spine_shards, spine_shards + 45, weight_map.size(),
                static_cast<unsigned long long>(total_spine_params),
                static_cast<unsigned long long>(total_expert_params),
                static_cast<unsigned long long>(total_params),
                static_cast<unsigned long long>(total_size));
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 5 && std::string(argv[1]) == "--convert-range") {
        const int first_l = std::atoi(argv[2]);
        const int last_l = std::atoi(argv[3]);
        // argv[4] = "in_dir:out_dir"
        const std::string dirs(argv[4]);
        const size_t colon = dirs.find(':');
        if (colon == std::string::npos || first_l < 1 || last_l > 45 || first_l > last_l) {
            std::fprintf(stderr, "Usage: %s --convert-range <first> <last> <in_dir>:<out_dir>\n", argv[0]);
            return 2;
        }
        const std::string in_dir = dirs.substr(0, colon);
        const std::string out_dir = dirs.substr(colon + 1);
        for (int l = first_l; l <= last_l; ++l) {
            char in_f[512], out_f[512];
            std::snprintf(in_f, sizeof(in_f), "%s/hlut4_layer_%02d.bin", in_dir.c_str(), l);
            std::snprintf(out_f, sizeof(out_f), "%s/hlut4_layer_%02d.safetensors", out_dir.c_str(), l);
            const int rc = convert_one_layer(l, in_f, out_f);
            if (rc != 0) return rc;
        }
        return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "--generate-index") {
        return generate_root_index(argv[2], argv[3]);
    }
    std::fprintf(stderr,
        "Usage:\n"
        "  %s --convert-range <1..45> <1..45> <in_experts_dir>:<out_experts_dir>\n"
        "  %s --generate-index <packed_spine_dir> <out_model.safetensors.index.json>\n",
        argv[0], argv[0]);
    return 2;
}
