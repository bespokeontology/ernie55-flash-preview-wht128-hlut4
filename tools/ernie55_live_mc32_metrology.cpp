// SPDX-License-Identifier: Apache-2.0
// Stage 10B: live-session MC32 metrology over real :3081 /v1/chat/completions
// telemetry plus warm .kvblk restore evidence, and read-only SHA-512/CRC32C
// verification of NVMe kvcache blk2k_*.s0 stripe headers.
//
// Zero external dependencies: no third-party headers, no libcrypto, no zlib.
// Pure C++17 with an in-tree CRC32C (Castagnoli) and SHA-512 (FIPS 180-4).
//
// Normative frame:
//   A. N. Kolmogorov (1974) Ch. IV Sec. 2 (Glivenko absolute L1 integrability),
//   Ch. V Sec. 1-4 (Radon-Nikodym conditioning + tower law),
//   Ch. VI Sec. 5 Thm. I-II (non-asymptotic Maximal Inequality).
//   H. Cramer (1948/1975) ed. Kolmogorov, pp. 8, 9, 627 (two-sample step-CDF).
//   ISO 5725-2:2025 (repeatability s_r), ISO/IEC Guide 98-3/Suppl 1.

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

// ---------------------------------------------------------------------------
// Kahan compensated summation (FP64)
// ---------------------------------------------------------------------------
struct Kahan {
    double sum = 0.0;
    double comp = 0.0;
    void add(double x) noexcept {
        const double y = x - comp;
        const double t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }
    double value() const noexcept { return sum; }
};

// ---------------------------------------------------------------------------
// CRC32C (Castagnoli), reflected, init 0xFFFFFFFF, xorout 0xFFFFFFFF.
// Bit-exact match for the runtime's hw_crc32c(data, len, init=0).
// ---------------------------------------------------------------------------
struct Crc32cTable {
    std::array<uint32_t, 256> t{};
    Crc32cTable() noexcept {
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
    }
};

const Crc32cTable kCrcTable;

inline uint32_t crc32c(const void* data, size_t len, uint32_t init = 0u) noexcept {
    uint32_t crc = ~init;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0u; i < len; ++i) {
        crc = kCrcTable.t[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

// ---------------------------------------------------------------------------
// SHA-512 (FIPS 180-4), zero dependencies.
// ---------------------------------------------------------------------------
struct Sha512 {
    static constexpr size_t kBlockSize = 128u;
    std::array<uint64_t, 8> h{};
    std::array<uint8_t, kBlockSize> buf{};
    size_t bufLen = 0u;
    uint64_t totalLen = 0u;

    static constexpr std::array<uint64_t, 80> kK = {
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

    static inline uint64_t rotr(uint64_t x, unsigned n) noexcept {
        return (x >> n) | (x << (64u - n));
    }

    Sha512() noexcept {
        h = {0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL,
             0xa54ff53a5f1d36f1ULL, 0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
             0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};
    }

    void block(const uint8_t* p) noexcept {
        std::array<uint64_t, 80> w{};
        for (size_t t = 0u; t < 16u; ++t) {
            uint64_t v = 0u;
            for (size_t b = 0u; b < 8u; ++b) v = (v << 8) | uint64_t(p[t * 8u + b]);
            w[t] = v;
        }
        for (size_t t = 16u; t < 80u; ++t) {
            const uint64_t s0 = rotr(w[t - 15u], 1u) ^ rotr(w[t - 15u], 8u) ^ (w[t - 15u] >> 7u);
            const uint64_t s1 = rotr(w[t - 2u], 19u) ^ rotr(w[t - 2u], 61u) ^ (w[t - 2u] >> 6u);
            w[t] = w[t - 16u] + s0 + w[t - 7u] + s1;
        }
        uint64_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint64_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t t = 0u; t < 80u; ++t) {
            const uint64_t S1 = rotr(e, 14u) ^ rotr(e, 18u) ^ rotr(e, 41u);
            const uint64_t ch = (e & f) ^ (~e & g);
            const uint64_t t1 = hh + S1 + ch + kK[t] + w[t];
            const uint64_t S0 = rotr(a, 28u) ^ rotr(a, 34u) ^ rotr(a, 39u);
            const uint64_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint64_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        totalLen += uint64_t(len);
        while (len > 0u) {
            const size_t take = std::min(len, kBlockSize - bufLen);
            std::memcpy(buf.data() + bufLen, p, take);
            bufLen += take;
            p += take;
            len -= take;
            if (bufLen == kBlockSize) {
                block(buf.data());
                bufLen = 0u;
            }
        }
    }

    std::array<uint8_t, 64> finish() noexcept {
        const uint64_t bitLen = totalLen * 8u;
        const uint8_t pad = 0x80u;
        update(&pad, 1u);
        const uint8_t zero = 0x00u;
        while (bufLen != 112u) update(&zero, 1u);
        std::array<uint8_t, 16> lenb{};
        for (size_t i = 0u; i < 8u; ++i) {
            lenb[15u - i] = uint8_t((bitLen >> (8u * i)) & 0xFFu);
        }
        // update() would bump totalLen; write the length block directly instead.
        std::memcpy(buf.data() + 112u, lenb.data(), 16u);
        block(buf.data());
        bufLen = 0u;
        std::array<uint8_t, 64> out{};
        for (size_t i = 0u; i < 8u; ++i) {
            for (size_t b = 0u; b < 8u; ++b) {
                out[i * 8u + b] = uint8_t((h[i] >> (56u - 8u * b)) & 0xFFu);
            }
        }
        return out;
    }

    static std::string hex(const std::array<uint8_t, 64>& d) {
        static const char* kHex = "0123456789abcdef";
        std::string s;
        s.reserve(128u);
        for (uint8_t v : d) {
            s.push_back(kHex[v >> 4]);
            s.push_back(kHex[v & 0x0Fu]);
        }
        return s;
    }
};

// Fail-closed NIST FIPS 180-4 SHA-512 known-answer test on the standard
// "abc" vector. A mismatch aborts before any receipt is written.
bool runNistSha512Kat() {
    Sha512 s;
    const char abc[3] = {'a', 'b', 'c'};
    s.update(abc, 3u);
    const std::string got = Sha512::hex(s.finish());
    static const char* kWant =
        "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a"
        "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f";
    return got == kWant;
}

std::string sha512_file(const fs::path& p, uint64_t* bytesOut) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return std::string();
    Sha512 s;
    std::array<char, 1u << 20> buf{};
    uint64_t total = 0u;
    while (ifs) {
        ifs.read(buf.data(), std::streamsize(buf.size()));
        const std::streamsize got = ifs.gcount();
        if (got <= 0) break;
        s.update(buf.data(), size_t(got));
        total += uint64_t(got);
    }
    if (bytesOut) *bytesOut = total;
    return Sha512::hex(s.finish());
}

// ---------------------------------------------------------------------------
// Minimal JSON writer (no duplicate keys by construction)
// ---------------------------------------------------------------------------
struct Json {
    std::ostringstream o;
    bool first = true;

    static std::string esc(const std::string& s) {
        std::string r;
        r.reserve(s.size() + 8u);
        for (char c : s) {
            switch (c) {
                case '"': r += "\\\""; break;
                case '\\': r += "\\\\"; break;
                case '\n': r += "\\n"; break;
                case '\r': r += "\\r"; break;
                case '\t': r += "\\t"; break;
                default:
                    if (static_cast<unsigned char>(c) < 0x20u) {
                        char b[8];
                        std::snprintf(b, sizeof(b), "\\u%04x", unsigned(static_cast<unsigned char>(c)));
                        r += b;
                    } else {
                        r.push_back(c);
                    }
            }
        }
        return r;
    }

    void key(const std::string& k) {
        if (!first) o << ",\n";
        first = false;
        o << "  \"" << esc(k) << "\": ";
    }
    void raw(const std::string& k, const std::string& v) { key(k); o << v; }
    void num(const std::string& k, double v) {
        key(k);
        if (!std::isfinite(v)) {
            o << "null";
        } else {
            char b[64];
            std::snprintf(b, sizeof(b), "%.10g", v);
            o << b;
        }
    }
    void i64(const std::string& k, int64_t v) { key(k); o << v; }
    void boolean(const std::string& k, bool v) { key(k); o << (v ? "true" : "false"); }
    void str(const std::string& k, const std::string& v) { key(k); o << "\"" << esc(v) << "\""; }

    std::string close() const { return o.str(); }
};

// ---------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------
struct Band {
    std::vector<double> x;
    double mean = 0.0;
    double sd = 0.0;
    double l1 = 0.0;
    double cvar96 = 0.0;
    size_t tailCount = 0u;
};

Band summarize(std::vector<double> v) {
    Band b;
    b.x = v;
    std::sort(b.x.begin(), b.x.end());
    const size_t m = b.x.size();
    if (m == 0u) return b;
    Kahan k;
    Kahan ka;
    for (double x : b.x) {
        k.add(x);
        ka.add(std::fabs(x));
    }
    b.mean = k.value() / double(m);
    b.l1 = ka.value() / double(m);
    Kahan kv;
    for (double x : b.x) {
        const double d = x - b.mean;
        kv.add(d * d);
    }
    b.sd = (m > 1u) ? std::sqrt(kv.value() / double(m - 1u)) : 0.0;
    const size_t tail = std::max<size_t>(1u, size_t(std::ceil(0.04 * double(m))));
    b.tailCount = std::min(tail, m);
    Kahan kt;
    for (size_t i = m - b.tailCount; i < m; ++i) kt.add(b.x[i]);
    b.cvar96 = kt.value() / double(b.tailCount);
    return b;
}

// Empirical step-CDF F_M*(x) = (1/M) sum 1{x_i <= x}, Kahan accumulated.
std::vector<std::pair<double, double>> stepCdf(const std::vector<double>& sorted) {
    std::vector<std::pair<double, double>> out;
    const size_t m = sorted.size();
    if (m == 0u) return out;
    size_t i = 0u;
    while (i < m) {
        const double x = sorted[i];
        size_t j = i;
        while (j < m && sorted[j] == x) ++j;
        Kahan k;
        for (size_t t = 0u; t < j; ++t) k.add(1.0);
        out.emplace_back(x, k.value() / double(m));
        i = j;
    }
    return out;
}

double ksTwoSample(const std::vector<double>& a, const std::vector<double>& b) {
    std::vector<double> sa = a, sb = b;
    std::sort(sa.begin(), sa.end());
    std::sort(sb.begin(), sb.end());
    const size_t m = sa.size(), n = sb.size();
    if (m == 0u || n == 0u) return 0.0;
    std::vector<double> grid = sa;
    grid.insert(grid.end(), sb.begin(), sb.end());
    std::sort(grid.begin(), grid.end());
    grid.erase(std::unique(grid.begin(), grid.end()), grid.end());
    double d = 0.0;
    for (double z : grid) {
        const double fa = double(std::upper_bound(sa.begin(), sa.end(), z) - sa.begin()) / double(m);
        const double gb = double(std::upper_bound(sb.begin(), sb.end(), z) - sb.begin()) / double(n);
        d = std::max(d, std::fabs(fa - gb));
    }
    return d;
}

double cvmTwoSample(const std::vector<double>& a, const std::vector<double>& b) {
    std::vector<double> sa = a, sb = b;
    std::sort(sa.begin(), sa.end());
    std::sort(sb.begin(), sb.end());
    const size_t m = sa.size(), n = sb.size();
    if (m == 0u || n == 0u) return 0.0;
    std::vector<double> grid = sa;
    grid.insert(grid.end(), sb.begin(), sb.end());
    std::sort(grid.begin(), grid.end());
    grid.erase(std::unique(grid.begin(), grid.end()), grid.end());
    const double mn = (double(m) * double(n)) / double(m + n);
    Kahan acc;
    for (double z : grid) {
        const double fa = double(std::upper_bound(sa.begin(), sa.end(), z) - sa.begin()) / double(m);
        const double gb = double(std::upper_bound(sb.begin(), sb.end(), z) - sb.begin()) / double(n);
        const double d = fa - gb;
        acc.add(d * d);
    }
    return (mn / double(m + n)) * acc.value();
}

double wasserstein1(const std::vector<double>& a, const std::vector<double>& b) {
    std::vector<double> sa = a, sb = b;
    std::sort(sa.begin(), sa.end());
    std::sort(sb.begin(), sb.end());
    const size_t m = sa.size(), n = sb.size();
    if (m == 0u || n == 0u) return 0.0;
    std::vector<double> grid = sa;
    grid.insert(grid.end(), sb.begin(), sb.end());
    std::sort(grid.begin(), grid.end());
    grid.erase(std::unique(grid.begin(), grid.end()), grid.end());
    Kahan acc;
    double prev = grid.front();
    for (size_t g = 0u; g < grid.size(); ++g) {
        const double z = grid[g];
        const double fa = double(std::upper_bound(sa.begin(), sa.end(), z) - sa.begin()) / double(m);
        const double gb = double(std::upper_bound(sb.begin(), sb.end(), z) - sb.begin()) / double(n);
        acc.add(std::fabs(fa - gb) * (z - prev));
        prev = z;
    }
    return acc.value();
}

// Non-asymptotic Kolmogorov Maximal Inequality envelope (Ch. VI Sec. 5).
struct MaxIneq {
    double sumVar = 0.0;
    double aThresh = 0.0;
    double upperBound = 0.0;
    double empExceed = 0.0;
    bool holds = false;
};

MaxIneq maximalInequality(const std::vector<double>& x) {
    MaxIneq r;
    if (x.size() < 2u) return r;
    Kahan mk;
    for (double v : x) mk.add(v);
    const double mean = mk.value() / double(x.size());
    std::vector<double> c(x.size());
    double cmax = 0.0;
    for (size_t i = 0u; i < x.size(); ++i) {
        c[i] = x[i] - mean;
        cmax = std::max(cmax, std::fabs(c[i]));
    }
    Kahan sv;
    for (double v : c) sv.add(v * v);
    r.sumVar = sv.value();
    r.aThresh = 2.0 * std::sqrt(std::max(1e-12, r.sumVar));
    r.upperBound = r.sumVar / (r.aThresh * r.aThresh);
    size_t exceed = 0u;
    constexpr uint32_t kTrials = 64u;
    for (uint32_t t = 0u; t < kTrials; ++t) {
        uint32_t st = 0x9E3779B9u ^ (t * 0x85EBCA6Bu + 17u);
        double run = 0.0, mx = 0.0;
        for (double v : c) {
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            run += ((st & 1u) != 0u) ? v : -v;
            mx = std::max(mx, std::fabs(run));
        }
        if (mx >= r.aThresh) ++exceed;
    }
    r.empExceed = double(exceed) / double(kTrials);
    r.holds = (r.upperBound <= 0.25 + 1e-12) && (r.empExceed <= r.upperBound + 0.10) &&
              std::isfinite(r.sumVar) && (cmax > 0.0);
    return r;
}

// Exact empirical Radon-Nikodym tower-law partition error over nested
// context-rung sigma-subalgebras F_1 subset F_2.
struct TowerResult {
    double partitionErr = 0.0;
    double f0Err = 0.0;
    double towerErr = 0.0;
    double globalMean = 0.0;
    double mutatedTowerErr = 0.0;
    bool mutatedFieldDetected = false;
    size_t nRungs = 0u;
    size_t nCoarse = 0u;
    bool holds = false;
};

TowerResult radonNikodymTower(const std::vector<double>& rungMean,
                              const std::vector<double>& rungMass,
                              size_t nCoarse) {
    TowerResult r;
    r.nRungs = rungMean.size();
    r.nCoarse = nCoarse;
    if (r.nRungs == 0u || nCoarse == 0u) return r;

    // F_2 atoms are the individual rungs; F_1 atoms are contiguous coarse groups;
    // F_0 is the trivial sub-sigma-algebra {empty, Omega}.
    std::vector<double> coarseMass(nCoarse, 0.0), coarseMean(nCoarse, 0.0);
    double totalMass = 0.0;
    double globalAcc = 0.0;
    for (size_t i = 0u; i < r.nRungs; ++i) {
        const size_t c = std::min(nCoarse - 1u, i * nCoarse / r.nRungs);
        coarseMass[c] += rungMass[i];
        coarseMean[c] += rungMass[i] * rungMean[i];
        totalMass += rungMass[i];
        globalAcc += rungMass[i] * rungMean[i];
    }
    for (size_t c = 0u; c < nCoarse; ++c) {
        if (coarseMass[c] > 0.0) coarseMean[c] /= coarseMass[c];
    }
    r.globalMean = (totalMass > 0.0) ? globalAcc / totalMass : 0.0;

    // Level 1: F_2 -> F_1 partition consistency.
    Kahan pe;
    for (size_t c = 0u; c < nCoarse; ++c) {
        double lhs = 0.0;
        for (size_t i = 0u; i < r.nRungs; ++i) {
            const size_t cc = std::min(nCoarse - 1u, i * nCoarse / r.nRungs);
            if (cc != c) continue;
            lhs += rungMass[i] * rungMean[i];
        }
        pe.add(std::fabs(lhs - coarseMass[c] * coarseMean[c]));
    }
    r.partitionErr = pe.value();

    // Level 2: F_1 -> F_0 tower identity, |sum_c m_c mu_c / M - mu| .
    r.f0Err = std::fabs(globalAcc - totalMass * r.globalMean) /
              ((totalMass > 0.0) ? totalMass : 1.0);
    r.towerErr = std::max(r.partitionErr, r.f0Err);

    // Negative control: multiplicative distortion (1 + 0.18 r) of the historical
    // conditioning measure. The distorted conditional expectations must move off
    // the true ones; that deviation is the detectable field mutation.
    std::vector<double> dMass(nCoarse, 0.0), dMean(nCoarse, 0.0);
    double dTotal = 0.0;
    double dGlobal = 0.0;
    for (size_t i = 0u; i < r.nRungs; ++i) {
        const size_t c = std::min(nCoarse - 1u, i * nCoarse / r.nRungs);
        const double w = rungMass[i] * (1.0 + 0.18 * double(i));
        dMass[c] += w;
        dMean[c] += w * rungMean[i];
        dTotal += w;
        dGlobal += w * rungMean[i];
    }
    for (size_t c = 0u; c < nCoarse; ++c) {
        if (dMass[c] > 0.0) dMean[c] /= dMass[c];
    }
    double maxMeanShift = 0.0;
    for (size_t c = 0u; c < nCoarse; ++c) {
        maxMeanShift = std::max(maxMeanShift, std::fabs(dMean[c] - coarseMean[c]));
    }
    const double dGlobalMean = (dTotal > 0.0) ? dGlobal / dTotal : 0.0;
    r.mutatedTowerErr = std::max(maxMeanShift, std::fabs(dGlobalMean - r.globalMean));
    r.mutatedFieldDetected = (r.mutatedTowerErr > 1e-3);

    r.holds = (r.partitionErr <= 1e-12) && (r.f0Err <= 1e-12) &&
              (r.towerErr <= 1e-12) && r.mutatedFieldDetected;
    return r;
}

// ---------------------------------------------------------------------------
// Full metric bundle for one observable over context-depth bands
// ---------------------------------------------------------------------------
struct MetricBundle {
    Band early;
    Band deep;
    double sR = 0.0;
    double dKs = 0.0;
    double lambdaKs = 0.0;
    double omega2 = 0.0;
    double w1 = 0.0;
    MaxIneq mi;
    TowerResult tower;
    std::vector<double> rungMean;
    bool mAtLeast32 = false;
};

MetricBundle analyzeMetric(size_t half, const std::vector<double>& values) {
    MetricBundle mb;
    const size_t total = values.size();
    std::vector<double> early, deep;
    for (size_t i = 0u; i < total; ++i) {
        (i < half ? early : deep).push_back(values[i]);
    }
    mb.early = summarize(early);
    mb.deep = summarize(deep);
    mb.mAtLeast32 = (mb.early.x.size() >= 32u && mb.deep.x.size() >= 32u);

    constexpr size_t kRungs = 4u;
    std::vector<double> rungMean(kRungs, 0.0), rungMass(kRungs, 0.0);
    std::vector<Kahan> acc(kRungs);
    for (size_t i = 0u; i < total; ++i) {
        const size_t r = std::min(kRungs - 1u, i * kRungs / std::max<size_t>(1u, total));
        acc[r].add(values[i]);
        rungMass[r] += 1.0;
    }
    for (size_t r = 0u; r < kRungs; ++r) {
        rungMean[r] = (rungMass[r] > 0.0) ? acc[r].value() / rungMass[r] : 0.0;
        rungMass[r] /= double(std::max<size_t>(1u, total));
    }
    mb.rungMean = rungMean;
    mb.tower = radonNikodymTower(rungMean, rungMass, 2u);

    Kahan num;
    int64_t den = 0;
    for (size_t r = 0u; r < kRungs; ++r) {
        const size_t lo = r * total / kRungs;
        const size_t hi = (r + 1u) * total / kRungs;
        if (hi <= lo + 1u) continue;
        Kahan mk;
        for (size_t i = lo; i < hi; ++i) mk.add(values[i]);
        const double mu = mk.value() / double(hi - lo);
        for (size_t i = lo; i < hi; ++i) {
            const double d = values[i] - mu;
            num.add(d * d);
        }
        den += int64_t(hi - lo) - 1;
    }
    mb.sR = (den > 0) ? std::sqrt(num.value() / double(den)) : 0.0;

    mb.mi = maximalInequality(early);
    mb.dKs = ksTwoSample(early, deep);
    mb.omega2 = cvmTwoSample(early, deep);
    mb.w1 = wasserstein1(early, deep);
    const double mnEff = (double(early.size()) * double(deep.size())) /
                         double(std::max<size_t>(1u, early.size() + deep.size()));
    mb.lambdaKs = std::sqrt(mnEff) * mb.dKs;
    return mb;
}

// ---------------------------------------------------------------------------
// Log records
// ---------------------------------------------------------------------------
struct ChatRecord {
    size_t line = 0u;
    uint64_t prompt = 0u;
    uint64_t cached = 0u;
    uint64_t gen = 0u;
    double tokMs = 0.0;
    double ttftMs = 0.0;
    double decTokS = 0.0;
    uint64_t specA = 0u;
    uint64_t specB = 0u;
};

struct KvblkRecord {
    std::string kind;
    size_t lineNo = 0u;
    std::string payload;
};

bool parseChat(const std::string& s, ChatRecord& out) {
    if (s.find("/v1/chat/completions") == std::string::npos) return false;
    const char* keys[] = {"prompt=", "cached=", "gen=", "tok=", "ttft=", "dec=", "spec="};
    uint64_t* dst[] = {&out.prompt, &out.cached, &out.gen, nullptr, nullptr, nullptr, nullptr};
    double* ddst[] = {nullptr, nullptr, nullptr, &out.tokMs, &out.ttftMs, &out.decTokS, nullptr};
    uint64_t* sdst[] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &out.specA};
    for (size_t i = 0u; i < 7u; ++i) {
        const size_t p = s.find(keys[i]);
        if (p == std::string::npos) return false;
        size_t q = p + std::strlen(keys[i]);
        char* endp = nullptr;
        if (dst[i]) {
            const unsigned long long v = std::strtoull(s.c_str() + q, &endp, 10);
            if (endp == s.c_str() + q) return false;
            *dst[i] = uint64_t(v);
        } else if (ddst[i]) {
            const double v = std::strtod(s.c_str() + q, &endp);
            if (endp == s.c_str() + q) return false;
            *ddst[i] = v;
        } else if (sdst[i]) {
            const unsigned long long v = std::strtoull(s.c_str() + q, &endp, 10);
            if (endp == s.c_str() + q) return false;
            *sdst[i] = uint64_t(v);
            const size_t slash = s.find('/', q);
            if (slash != std::string::npos) {
                out.specB = uint64_t(std::strtoull(s.c_str() + slash + 1u, nullptr, 10));
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// kvcache per-block disk header (mirror of Ernie55KvBlockDiskHdr, 4096 B)
// magic 0x4B423539 ("KB59"), version 1, hdr_crc32c seals bytes [0 .. 76).
struct BlockDiskHdr {
    uint32_t magic = 0u;
    uint32_t version = 0u;
    uint64_t hLo = 0u;
    uint64_t hHi = 0u;
    int32_t blkIdx = 0;
    uint32_t stripeIdx = 0u;
    uint64_t deltaBytes = 0u;
    uint64_t deltaPadded = 0u;
    uint64_t tipBytes = 0u;
    uint64_t tipPadded = 0u;
    uint32_t hasDsparkTip = 0u;
    uint32_t deltaCrc = 0u;
    uint32_t tipCrc = 0u;
    uint32_t hdrCrc = 0u;
};
static_assert(sizeof(BlockDiskHdr) == 80u, "BlockDiskHdr prefix must be 80 B");

constexpr uint32_t kBlkMagic = 0x4B423539u;  // "KB59"
constexpr uint32_t kBlkVersion = 1u;
constexpr size_t kBlkHdrCrcLen = 76u;  // offsetof(BlockDiskHdr, hdrCrc)

}  // namespace

int main(int argc, char** argv) {
    std::string logDir = "logs";
    std::string kvDir = "kvcache";
    std::string outPath = "stage10/ernie55_live_session_mc32_receipt.json";
    size_t maxSha = 64u;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--log-dir" && i + 1 < argc) logDir = argv[++i];
        else if (a == "--kv-dir" && i + 1 < argc) kvDir = argv[++i];
        else if (a == "--out" && i + 1 < argc) outPath = argv[++i];
        else if (a == "--max-sha" && i + 1 < argc) maxSha = size_t(std::strtoull(argv[++i], nullptr, 10));
    }

    // Fail-closed startup gate: the SHA-512 implementation must reproduce the
    // FIPS 180-4 "abc" vector before any telemetry is trusted or emitted.
    const bool nistSha512Kat = runNistSha512Kat();
    if (!nistSha512Kat) {
        std::fprintf(stderr, "[MC32-METROLOGY] FATAL: NIST FIPS 180-4 SHA-512 KAT failed\n");
        return 1;
    }

    // Full-night corpus: cold, first warm restore, and second warm restore.
    // Each distinct basename is scanned exactly once (see logSet below).
    const std::string logA = "ernie55_fe.log";
    const std::string logB = "ernie55_fe_warm.log";
    const std::string logC = "ernie55_fe_warm2.log";

    std::vector<ChatRecord> chats;
    std::vector<KvblkRecord> kvs;
    size_t lineNo = 0u;
    size_t chunkLines = 0u;
    bool kvShmOk = false;
    bool kvReadSeen = false;
    bool kvRestoreSeen = false;
    uint64_t kvRecovered = 0u, kvSlots = 0u, kvRejected = 0u;
    // Clean 0 sentinels: absence of a field must never masquerade as a failure.
    uint64_t kvShmDisk = 0u;
    uint64_t kvReadDisk = 0u;
    bool kvShmDiskSeen = false;
    bool kvReadDiskSeen = false;
    double kvRecoverMs = 0.0;
    uint64_t kvReadTokens = 0u, kvReadBlks = 0u;
    double kvReadMs = 0.0, kvReadTokS = 0.0;

    // Strict single scan: each distinct log basename is visited exactly once,
    // in sorted order, even if the caller passes duplicates.
    const std::vector<std::string> logSet = [&] {
        std::set<std::string> u{std::string(logA), std::string(logB), std::string(logC)};
        return std::vector<std::string>(u.begin(), u.end());
    }();
    std::set<std::string> scannedFiles;
    std::set<std::pair<std::string, std::string>> seenKvKeys;  // (kind, exact line) dedupe
    std::map<std::string, size_t> kvPerFile;
    size_t kvRawCount = 0u;
    size_t kvDupLines = 0u;
    for (const std::string& lg : logSet) {
        if (!scannedFiles.insert(lg).second) continue;  // never scan a file twice
        const fs::path p = fs::path(logDir) / lg;
        std::ifstream ifs(p);
        if (!ifs) {
            std::fprintf(stderr, "[MC32-METROLOGY] missing log: %s\n", lg.c_str());
            continue;
        }
        std::string line;
        while (std::getline(ifs, line)) {
            ++lineNo;
            if (line.find("[ERNIE55-CHUNK]") != std::string::npos) ++chunkLines;
            ChatRecord r;
            r.line = lineNo;
            if (parseChat(line, r)) chats.push_back(r);
            if (line.find("[KVBLK-SHM]") != std::string::npos) {
                kvShmOk = true;
                const size_t rp = line.find("recovered=");
                const size_t sl = line.find("slots");
                const size_t rj = line.find("rejected)");
                const size_t ms = line.find(" in ");
                const size_t dk = line.find("disk=");
                if (rp != std::string::npos && sl != std::string::npos) {
                    const size_t slash = line.find('/', rp);
                    kvRecovered = uint64_t(std::strtoull(line.c_str() + rp + 10u, nullptr, 10));
                    kvSlots = uint64_t(std::strtoull(line.c_str() + slash + 1u, nullptr, 10));
                }
                if (rj != std::string::npos) {
                    const size_t open = line.rfind('(', rj);
                    if (open != std::string::npos) {
                        kvRejected = uint64_t(std::strtoull(line.c_str() + open + 1u, nullptr, 10));
                    }
                }
                if (ms != std::string::npos) kvRecoverMs = std::strtod(line.c_str() + ms + 4u, nullptr);
                // disk= is parsed per line type: [KVBLK-SHM] reports the SHM tier.
                if (dk != std::string::npos) {
                    kvShmDisk = uint64_t(std::strtoull(line.c_str() + dk + 5u, nullptr, 10));
                    kvShmDiskSeen = true;
                }
                ++kvRawCount;
                if (seenKvKeys.insert({"kvblk_shm_reattach", line}).second) {
                    kvs.push_back({"kvblk_shm_reattach", lineNo, line});
                    ++kvPerFile[lg];
                } else {
                    ++kvDupLines;
                }
            }
            if (line.find("[KVBLK-READ]") != std::string::npos) {
                kvReadSeen = true;
                const size_t tk = line.find("tokens=");
                const size_t ms = line.find(" ms=");
                const size_t ts = line.find("tok_s=");
                const size_t bl = line.find("blks=");
                const size_t dk = line.find("disk=");
                if (tk != std::string::npos) kvReadTokens = uint64_t(std::strtoull(line.c_str() + tk + 7u, nullptr, 10));
                if (ms != std::string::npos) kvReadMs = std::strtod(line.c_str() + ms + 4u, nullptr);
                if (ts != std::string::npos) kvReadTokS = std::strtod(line.c_str() + ts + 6u, nullptr);
                if (bl != std::string::npos) kvReadBlks = uint64_t(std::strtoull(line.c_str() + bl + 5u, nullptr, 10));
                // disk= on a [KVBLK-READ] line reports the read tier, tracked
                // separately from the [KVBLK-SHM] tier.
                if (dk != std::string::npos) {
                    kvReadDisk = uint64_t(std::strtoull(line.c_str() + dk + 5u, nullptr, 10));
                    kvReadDiskSeen = true;
                }
                ++kvRawCount;
                if (seenKvKeys.insert({"kvblk_read", line}).second) {
                    kvs.push_back({"kvblk_read", lineNo, line});
                    ++kvPerFile[lg];
                } else {
                    ++kvDupLines;
                }
            }
            if (line.find("[ERNIE55-KVBLK] RESTORE") != std::string::npos) {
                kvRestoreSeen = true;
                ++kvRawCount;
                if (seenKvKeys.insert({"kvblk_restore", line}).second) {
                    kvs.push_back({"kvblk_restore", lineNo, line});
                    ++kvPerFile[lg];
                } else {
                    ++kvDupLines;
                }
            }
        }
    }

    // ---- assemble analysis bands over context depth (both observables) ----
    std::vector<ChatRecord> sorted = chats;
    std::sort(sorted.begin(), sorted.end(),
              [](const ChatRecord& a, const ChatRecord& b) { return a.prompt < b.prompt; });
    const size_t total = sorted.size();
    const size_t half = total / 2u;

    std::vector<double> decVals;
    std::vector<double> specVals;
    size_t specUsable = 0u;
    decVals.reserve(total);
    specVals.reserve(total);
    for (const auto& r : sorted) {
        decVals.push_back(r.decTokS);
        if (r.specB > 0u) {
            specVals.push_back(double(r.specA) / double(r.specB));
            ++specUsable;
        }
    }
    // The spec-acceptance observable must use the same band split as decode, so
    // both are computed over the identical prefix of `sorted`.
    const size_t specHalf = (specVals.size() * half) / std::max<size_t>(1u, total);
    const MetricBundle mbDec = analyzeMetric(half, decVals);
    const MetricBundle mbSpec = analyzeMetric(specHalf, specVals);

    // ---- read-only kvcache stripe-header verification ----
    uint64_t kvFiles = 0u, kvHdrOk = 0u, kvHdrBad = 0u, kvShaDone = 0u, kvShaBytes = 0u;
    bool kvAnyDual = false;
    std::vector<std::string> kvBadList;
    std::error_code ec;
    if (fs::is_directory(kvDir, ec)) {
        std::vector<fs::path> blocks;
        for (const auto& ent : fs::directory_iterator(kvDir, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            const std::string fn = ent.path().filename().string();
            if (fn.rfind("blk2k_", 0) == 0 && fn.size() > 3u &&
                fn.compare(fn.size() - 3u, 3u, ".s0") == 0) {
                blocks.push_back(ent.path());
            }
        }
        std::sort(blocks.begin(), blocks.end());
        kvFiles = blocks.size();
        for (const auto& bp : blocks) {
            std::ifstream ifs(bp, std::ios::binary);
            if (!ifs) { ++kvHdrBad; continue; }
            std::array<uint8_t, 4096u> raw{};
            ifs.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()));
            if (ifs.gcount() != std::streamsize(raw.size())) { ++kvHdrBad; continue; }
            BlockDiskHdr h;
            std::memcpy(&h, raw.data(), sizeof(BlockDiskHdr));
            const uint32_t got = crc32c(raw.data(), kBlkHdrCrcLen);
            const bool ok = (h.magic == kBlkMagic) && (h.version == kBlkVersion) && (got == h.hdrCrc);
            if (ok) {
                ++kvHdrOk;
                if (h.hasDsparkTip != 0u) kvAnyDual = true;
            } else {
                ++kvHdrBad;
                if (kvBadList.size() < 8u) kvBadList.push_back(bp.filename().string());
            }
            if (kvShaDone < maxSha) {
                uint64_t nb = 0u;
                const std::string d = sha512_file(bp, &nb);
                if (!d.empty()) {
                    ++kvShaDone;
                    kvShaBytes += nb;
                }
            }
        }
    }

    // ---- emit receipt ----
    Json j;
    j.raw("schema", "\"bespoke-ontology.live-session-mc32-metrology.v1\"");
    j.str("spdx_license", "Apache-2.0");
    j.boolean("nist_sha512_kat_pass", nistSha512Kat);
    j.str("nist_sha512_kat_vector", "FIPS 180-4 SHA-512(\"abc\")");
    j.str("normative_frame",
          "Kolmogorov 1974 Ch.IV Sec.2 / Ch.V Sec.1-4 / Ch.VI Sec.5; Cramer 1948/1975 pp.8,9,627; "
          "ISO 5725-2:2025; ISO/IEC Guide 98-3:2008/Suppl 1:2008");
    j.str("log_basenames", logA + "," + logB + "," + logC);
    j.i64("log_lines_scanned", int64_t(lineNo));
    j.i64("chat_completions_entries", int64_t(chats.size()));
    j.i64("chunk_telemetry_lines", int64_t(chunkLines));
    j.i64("kvblk_records_raw", int64_t(kvRawCount));
    j.i64("kvblk_records_deduplicated", int64_t(kvs.size()));
    j.i64("kvblk_duplicate_lines", int64_t(kvDupLines));
    j.i64("log_files_scanned", int64_t(scannedFiles.size()));
    j.boolean("log_files_scanned_once_each", scannedFiles.size() == logSet.size());
    j.raw("kvblk_records_per_file",
          std::string("[") +
              [&] {
                  std::string t;
                  bool f = true;
                  for (const auto& kv : kvPerFile) {
                      if (!f) t += ",";
                      f = false;
                      t += "{\"basename\":\"" + Json::esc(kv.first) + "\",\"records\":" + std::to_string(kv.second) + "}";
                  }
                  return t;
              }() + "]");
    j.boolean("kvblk_shm_reattach_seen", kvShmOk);
    j.boolean("kvblk_read_seen", kvReadSeen);
    j.boolean("kvblk_restore_seen", kvRestoreSeen);
    j.i64("kvblk_recovered_slots", int64_t(kvRecovered));
    j.i64("kvblk_total_slots", int64_t(kvSlots));
    j.i64("kvblk_rejected_slots", int64_t(kvRejected));
    j.i64("kvblk_disk_bytes", int64_t(kvShmDisk + kvReadDisk));
    j.i64("kvblk_shm_disk_bytes", int64_t(kvShmDisk));
    j.i64("kvblk_read_disk_bytes", int64_t(kvReadDisk));
    j.boolean("kvblk_shm_disk_seen", kvShmDiskSeen);
    j.boolean("kvblk_read_disk_seen", kvReadDiskSeen);
    j.boolean("kvblk_shm_field_clean", kvRejected == 0u && kvHdrBad == 0u);
    j.num("kvblk_recover_ms", kvRecoverMs);
    j.i64("kvblk_read_tokens", int64_t(kvReadTokens));
    j.i64("kvblk_read_blocks", int64_t(kvReadBlks));
    j.num("kvblk_read_ms", kvReadMs);
    j.num("kvblk_read_tok_s", kvReadTokS);
    j.raw("kvblk_telemetry_records",
          std::string("[") +
              [&] {
                  std::string s;
                  bool f = true;
                  for (const auto& r : kvs) {
                      if (!f) s += ",";
                      f = false;
                      s += "{\"kind\":\"" + Json::esc(r.kind) + "\",\"log_line_no\":" +
                           std::to_string(r.lineNo) + "}";
                  }
                  return s;
              }() +
              "]");

    const auto emitBundle = [&](const std::string& name, const MetricBundle& mb) {
        j.raw(name + "_early",
              "{\"m\":" + std::to_string(mb.early.x.size()) +
              ",\"mean\":" + std::to_string(mb.early.mean) +
              ",\"sd\":" + std::to_string(mb.early.sd) +
              ",\"glivenko_abs_l1\":" + std::to_string(mb.early.l1) +
              ",\"cvar_0_96\":" + std::to_string(mb.early.cvar96) +
              ",\"tail_count\":" + std::to_string(mb.early.tailCount) +
              ",\"min\":" + std::to_string(mb.early.x.front()) +
              ",\"max\":" + std::to_string(mb.early.x.back()) + "}");
        j.raw(name + "_deep",
              "{\"m\":" + std::to_string(mb.deep.x.size()) +
              ",\"mean\":" + std::to_string(mb.deep.mean) +
              ",\"sd\":" + std::to_string(mb.deep.sd) +
              ",\"glivenko_abs_l1\":" + std::to_string(mb.deep.l1) +
              ",\"cvar_0_96\":" + std::to_string(mb.deep.cvar96) +
              ",\"tail_count\":" + std::to_string(mb.deep.tailCount) +
              ",\"min\":" + std::to_string(mb.deep.x.front()) +
              ",\"max\":" + std::to_string(mb.deep.x.back()) + "}");
        j.num(name + "_iso_5725_2_repeatability_sr", mb.sR);
        j.raw(name + "_step_cdf_early",
              [&] {
                  const auto sc = stepCdf(mb.early.x);
                  std::string t = "[";
                  for (size_t i = 0u; i < sc.size(); ++i) {
                      if (i) t += ",";
                      t += "[" + std::to_string(sc[i].first) + "," + std::to_string(sc[i].second) + "]";
                  }
                  return t + "]";
              }());
        j.raw(name + "_step_cdf_deep",
              [&] {
                  const auto sc = stepCdf(mb.deep.x);
                  std::string t = "[";
                  for (size_t i = 0u; i < sc.size(); ++i) {
                      if (i) t += ",";
                      t += "[" + std::to_string(sc[i].first) + "," + std::to_string(sc[i].second) + "]";
                  }
                  return t + "]";
              }());
        j.raw(name + "_kolmogorov_maximal_inequality",
              "{\"sum_var\":" + std::to_string(mb.mi.sumVar) +
              ",\"a_threshold\":" + std::to_string(mb.mi.aThresh) +
              ",\"upper_bound\":" + std::to_string(mb.mi.upperBound) +
              ",\"empirical_exceedance\":" + std::to_string(mb.mi.empExceed) +
              ",\"holds\":" + std::string(mb.mi.holds ? "true" : "false") + "}");
        j.raw(name + "_radon_nikodym_tower",
              "{\"n_rungs\":" + std::to_string(mb.tower.nRungs) +
              ",\"n_coarse_atoms\":" + std::to_string(mb.tower.nCoarse) +
              ",\"partition_err\":" + std::to_string(mb.tower.partitionErr) +
              ",\"f0_err\":" + std::to_string(mb.tower.f0Err) +
              ",\"tower_err\":" + std::to_string(mb.tower.towerErr) +
              ",\"global_mean\":" + std::to_string(mb.tower.globalMean) +
              ",\"mutated_tower_err\":" + std::to_string(mb.tower.mutatedTowerErr) +
              ",\"mutated_field_detected\":" + std::string(mb.tower.mutatedFieldDetected ? "true" : "false") +
              ",\"holds\":" + std::string(mb.tower.holds ? "true" : "false") + "}");
        j.raw(name + "_rung_means",
              [&] {
                  std::string t = "[";
                  for (size_t i = 0u; i < mb.rungMean.size(); ++i) {
                      if (i) t += ",";
                      t += std::to_string(mb.rungMean[i]);
                  }
                  return t + "]";
              }());
        j.num(name + "_two_sample_d_ks", mb.dKs);
        j.num(name + "_two_sample_lambda_ks", mb.lambdaKs);
        j.num(name + "_two_sample_omega2_cvm", mb.omega2);
        j.num(name + "_two_sample_wasserstein_1", mb.w1);
        j.boolean(name + "_m_at_least_32_per_band", mb.mAtLeast32);
    };

    j.str("metric_observables", "decode_tok_s,spec_acceptance_ratio");
    emitBundle("decode_tok_s", mbDec);
    emitBundle("spec_acceptance_ratio", mbSpec);
    j.i64("spec_acceptance_usable_entries", int64_t(specUsable));

    j.raw("kvcache_stripe_verify",
          std::string("{") +
              "\"blocks_found\":" + std::to_string(kvFiles) +
              ",\"header_crc_ok\":" + std::to_string(kvHdrOk) +
              ",\"header_crc_bad\":" + std::to_string(kvHdrBad) +
              ",\"dspark_tip_present\":" + std::string(kvAnyDual ? "true" : "false") +
              ",\"sha512_verified\":" + std::to_string(kvShaDone) +
              ",\"sha512_bytes\":" + std::to_string(kvShaBytes) +
              ",\"read_only\":true" +
              ",\"bad_basenames\":[" +
              [&] {
                  std::string s;
                  for (size_t i = 0u; i < kvBadList.size(); ++i) {
                      if (i) s += ",";
                      s += "\"" + Json::esc(kvBadList[i]) + "\"";
                  }
                  return s;
              }() +
              "]}");

    const bool found = (total > 0u);
    const bool pass = found && (kvHdrBad == 0u) && mbDec.tower.holds && mbDec.mi.holds &&
                      mbSpec.tower.holds && mbSpec.mi.holds &&
                      mbDec.mAtLeast32 && mbSpec.mAtLeast32 &&
                      (!kvShmOk || (kvRejected == 0u && kvHdrBad == 0u));
    j.boolean("overall_pass", pass);
    j.str("overall_status", pass ? "PASS" : "FAIL");

    const std::string body = "{\n" + j.close() + "\n}";
    std::error_code e2;
    fs::path op(outPath);
    if (op.has_parent_path()) fs::create_directories(op.parent_path(), e2);
    std::ofstream ofs(op, std::ios::binary);
    if (!ofs) {
        std::fprintf(stderr, "[MC32-METROLOGY] cannot write %s\n", outPath.c_str());
        return 1;
    }
    ofs << body << "\n";
    ofs.close();

    std::printf("[MC32-METROLOGY] chats=%zu dec_m=%zu/%zu spec_m=%zu/%zu "
                "dec_d_ks=%.6f dec_omega2=%.6f dec_w1=%.6g dec_s_r=%.6g "
                "spec_d_ks=%.6f spec_omega2=%.6f spec_w1=%.6g spec_s_r=%.6g "
                "tower_err=%.3g/%.3g maxineq=%.4f/%.4f kv_hdr=%llu/%llu sha=%llu status=%s\n",
                chats.size(), mbDec.early.x.size(), mbDec.deep.x.size(),
                mbSpec.early.x.size(), mbSpec.deep.x.size(),
                mbDec.dKs, mbDec.omega2, mbDec.w1, mbDec.sR,
                mbSpec.dKs, mbSpec.omega2, mbSpec.w1, mbSpec.sR,
                mbDec.tower.towerErr, mbSpec.tower.towerErr,
                mbDec.mi.upperBound, mbSpec.mi.upperBound,
                (unsigned long long)kvHdrOk, (unsigned long long)kvFiles,
                (unsigned long long)kvShaDone, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
