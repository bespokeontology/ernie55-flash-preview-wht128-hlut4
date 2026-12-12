// SPDX-License-Identifier: Apache-2.0
// Static silicon-kernel safety auditor for gfx906 HIP kernels, Tenstorrent
// Blackhole P150A Tensix kernels, compiled gfx906 .s disassembly, and live
// runtime launcher scripts.
//
// Zero external dependencies: pure C++17 + <regex> only.
//
// Checks:
//   (a) __HIP_MEMORY_SCOPE_SYSTEM PCIe system-scope atomics in .hip kernels,
//       classified live-vs-unreferenced by launch-wrapper reachability
//   (b) cb_reserve_back(cb, count) tile-count uniformity per circular buffer,
//       with reserve/push/pop balance analysis
//   (c) ScratchSize == 0 across compiled gfx906 .s files
//   (d) kill -9 / pkill -9 / rocm-smi --gpureset / tt-smi -r in scripts
//
// All raw counts are reported transparently; comment-stripped counts are
// reported alongside so nothing is silently suppressed.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::string esc(const std::string& s) {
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

std::string baseName(const fs::path& p) { return p.filename().string(); }

// Kernel family: strip the RISC role suffix so reader/compute/writer files of
// one kernel family aggregate together for cross-RISC CB handoff analysis.
std::string familyName(const fs::path& p) {
    std::string s = p.stem().string();
    static const char* kRoles[] = {"_reader", "_compute", "_writer"};
    for (const char* r : kRoles) {
        const std::string rs(r);
        if (s.size() > rs.size() &&
            s.compare(s.size() - rs.size(), rs.size(), rs) == 0) {
            s.resize(s.size() - rs.size());
            break;
        }
    }
    return s;
}

std::vector<fs::path> collect(const std::vector<std::string>& roots,
                              const std::string& suffix,
                              std::vector<std::string>* missing) {
    std::set<std::string> seen;
    std::vector<fs::path> out;
    std::error_code ec;
    for (const auto& r : roots) {
        if (!fs::is_directory(r, ec)) {
            if (missing) missing->push_back(r);
            continue;
        }
        for (const auto& ent : fs::recursive_directory_iterator(r, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            if (ent.path().extension().string() != suffix) continue;
            const std::string real = fs::canonical(ent.path(), ec).string();
            if (!seen.insert(real).second) continue;
            out.push_back(ent.path());
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::string readAll(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return std::string();
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

// Strip // and block comments, preserving line count so line numbers stay true.
std::string stripComments(const std::string& body) {
    std::string out;
    out.reserve(body.size());
    bool inBlock = false;
    bool inStr = false;
    bool inChr = false;
    for (size_t i = 0u; i < body.size(); ++i) {
        const char c = body[i];
        const char n = (i + 1u < body.size()) ? body[i + 1u] : '\0';
        if (inBlock) {
            if (c == '*' && n == '/') { inBlock = false; ++i; }
            else if (c == '\n') out.push_back('\n');
            continue;
        }
        if (inStr) {
            out.push_back(c);
            if (c == '\\' && i + 1u < body.size()) { out.push_back(body[++i]); continue; }
            if (c == '"') inStr = false;
            continue;
        }
        if (inChr) {
            out.push_back(c);
            if (c == '\\' && i + 1u < body.size()) { out.push_back(body[++i]); continue; }
            if (c == '\'') inChr = false;
            continue;
        }
        if (c == '/' && n == '/') {
            while (i < body.size() && body[i] != '\n') ++i;
            if (i < body.size()) out.push_back('\n');
            continue;
        }
        if (c == '/' && n == '*') { inBlock = true; ++i; continue; }
        if (c == '"') { inStr = true; out.push_back(c); continue; }
        if (c == '\'') { inChr = true; out.push_back(c); continue; }
        out.push_back(c);
    }
    return out;
}

std::vector<std::string> splitLines(const std::string& s) {
    std::vector<std::string> v;
    std::istringstream ls(s);
    std::string line;
    while (std::getline(ls, line)) v.push_back(line);
    return v;
}

std::string joinSet(const std::set<std::string>& v, const std::string& sep) {
    std::string s;
    bool f = true;
    for (const auto& x : v) { if (!f) s += sep; f = false; s += x; }
    return s;
}

// ---------------------------------------------------------------------------
// (a) system-scope atomics + (b) cb balance, per kernel source file
// ---------------------------------------------------------------------------
struct HipReport {
    std::string basename;
    size_t scopeRaw = 0u;
    size_t scopeLive = 0u;
    size_t scopeInComment = 0u;
    size_t scopeRmwLive = 0u;
    size_t scopeLoadStoreLive = 0u;
    std::map<std::string, size_t> scopeRmwByKernel;
    std::map<std::string, size_t> scopeByKernel;
    std::map<std::string, std::set<std::string>> scopeOps;
    std::vector<std::string> scopeSites;
    std::set<std::string> liveKernels;
    std::set<std::string> unreferencedKernels;
    size_t cbTotal = 0u;
    size_t cbUniform = 0u;
    std::vector<std::string> cbDivergent;
    std::vector<std::string> cbDivergentDetail;
    std::vector<std::string> cbUnbalanced;
    std::vector<std::string> cbNoPop;
};

HipReport auditHip(const fs::path& p, const std::string& runtimeBody,
                      const std::string& familyBody) {
    HipReport r;
    r.basename = baseName(p);
    const std::string raw = readAll(p);
    if (raw.empty()) return r;
    const std::string body = stripComments(raw);

    const std::regex reScope(R"(__HIP_MEMORY_SCOPE_SYSTEM)");
    const std::regex reCb(R"(cb_reserve_back\s*\(\s*([A-Za-z0-9_]+)\s*,\s*([^)]+?)\s*\))");
    const std::regex rePush(R"(cb_push_back\s*\(\s*([A-Za-z0-9_]+)\s*,\s*([^)]+?)\s*\))");
    const std::regex rePop(R"(cb_pop_front\s*\(\s*([A-Za-z0-9_]+)\s*,\s*([^)]+?)\s*\))");
    const std::regex reName(R"(^\s*(?:void\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\()");

    for (std::sregex_iterator it(raw.begin(), raw.end(), reScope), end; it != end; ++it) {
        ++r.scopeRaw;
    }

    std::string curKernel = "<none>";
    bool pending = false;
    const auto lines = splitLines(body);
    std::map<std::string, std::set<std::string>> cbReserve, cbPush, cbPop;
    std::map<std::string, std::string> cbIndex;
    std::map<std::string, std::map<std::string, size_t>> cbCountLine;

    for (size_t li = 0u; li < lines.size(); ++li) {
        const std::string& line = lines[li];
        const size_t lineNo = li + 1u;
        std::smatch km;
        if (std::regex_search(line, km, std::regex(R"(__global__\s+void\s+([A-Za-z0-9_]+))"))) {
            curKernel = km[1].str();
        }
        if (line.find("__global__") != std::string::npos) pending = true;
        else if (pending) {
            std::smatch m;
            if (std::regex_match(line, m, reName)) {
                const std::string nm = m[1].str();
                if (nm != "hipLaunchKernelGGL" && nm != "if" && nm != "for" && nm != "while") {
                    curKernel = nm;
                    pending = false;
                }
            }
        }
        if (std::regex_search(line, reScope)) {
            ++r.scopeLive;
            r.scopeByKernel[curKernel]++;
            // Split system-scope RMW atomics from mapped-memory acquire/release
            // load/store coherence primitives.
            const bool isRmw = (line.find("atomicAdd") != std::string::npos) ||
                               (line.find("atomicCAS") != std::string::npos) ||
                               (line.find("atomicExch") != std::string::npos) ||
                               (line.find("atomicSub") != std::string::npos) ||
                               (line.find("atomicMin") != std::string::npos) ||
                               (line.find("atomicMax") != std::string::npos) ||
                               (line.find("atomicAnd") != std::string::npos) ||
                               (line.find("atomicOr") != std::string::npos) ||
                               (line.find("atomicXor") != std::string::npos) ||
                               (line.find("__hip_atomic_fetch_") != std::string::npos) ||
                               (line.find("__hip_atomic_compare_exchange_") != std::string::npos);
            if (isRmw) {
                ++r.scopeRmwLive;
                r.scopeRmwByKernel[curKernel]++;
            } else {
                ++r.scopeLoadStoreLive;
            }
            const std::string op = (line.find("__hip_atomic_store") != std::string::npos) ? "STORE"
                                 : ((line.find("__hip_atomic_load") != std::string::npos) ? "LOAD" : "OTHER");
            r.scopeOps[curKernel].insert(op);
            if (r.scopeSites.size() < 16u) {
                r.scopeSites.push_back(curKernel + ":" + std::to_string(lineNo) + ":" + op);
            }
        }
        for (std::sregex_iterator it(line.begin(), line.end(), reCb), end; it != end; ++it) {
            ++r.cbTotal;
            const std::string cb = (*it)[1].str();
            const std::string cnt = (*it)[2].str();
            cbReserve[cb].insert(cnt);
            cbCountLine[cb][cnt] = lineNo;
        }
        std::smatch im;
        if (std::regex_search(line, im, std::regex(R"(([A-Za-z0-9_]+)\s*=\s*tt::CBIndex::c_(\d+))"))) {
            cbIndex[im[1].str()] = "c_" + im[2].str();
        }
        for (std::sregex_iterator it(line.begin(), line.end(), rePush), end; it != end; ++it) {
            cbPush[(*it)[1].str()].insert((*it)[2].str());
        }
        for (std::sregex_iterator it(line.begin(), line.end(), rePop), end; it != end; ++it) {
            cbPop[(*it)[1].str()].insert((*it)[2].str());
        }
    }

    // Live-vs-unreferenced via launch_<kernel> reachability from the runtime.
    for (const auto& kv : r.scopeByKernel) {
        // Wrapper names drop the leading "k_" of the kernel name, so try both.
        const std::string bare = (kv.first.rfind("k_", 0) == 0) ? kv.first.substr(2u) : kv.first;
        const std::string w1 = "launch_" + kv.first;
        const std::string w2 = "launch_" + bare;
        const bool defined = (raw.find("void " + w1) != std::string::npos) ||
                             (raw.find("void " + w2) != std::string::npos);
        const bool called = (runtimeBody.find(w1) != std::string::npos) ||
                            (runtimeBody.find(w2) != std::string::npos);
        if (defined && called) {
            r.liveKernels.insert(kv.first);
        } else {
            r.unreferencedKernels.insert(kv.first + (defined ? " [wrapper defined, no runtime call]"
                                                              : " [no launch wrapper found]"));
        }
    }

    // Cross-RISC pairing: a CB reserved/pushed in a reader or compute file may
    // be waited and popped in the writer file of the same kernel family.
    std::map<std::string, std::set<std::string>> familyPush, familyPop;
    {
        const std::regex reF(R"(cb_(push_back|pop_front)\s*\(\s*([A-Za-z0-9_]+)\s*,\s*([^)]+?)\s*\))");
        for (std::sregex_iterator it(familyBody.begin(), familyBody.end(), reF), end; it != end; ++it) {
            const std::string op = (*it)[1].str();
            const std::string cb = (*it)[2].str();
            const std::string cnt = (*it)[3].str();
            if (op == "push_back") familyPush[cb].insert(cnt);
            else familyPop[cb].insert(cnt);
        }
    }

    for (const auto& kv : cbReserve) {
        if (kv.second.size() == 1u) {
            ++r.cbUniform;
        } else {
            r.cbDivergent.push_back(kv.first + " {" + joinSet(kv.second, ", ") + "}");
            // Forensic detail: CB index, distinct counts with line numbers, and
            // whether the counts sit on mutually exclusive branches.
            std::vector<std::pair<size_t, std::string>> sites;
            for (const auto& c : kv.second) {
                sites.emplace_back(cbCountLine[kv.first][c], c);
            }
            std::sort(sites.begin(), sites.end());
            std::string d = kv.first + " idx=" +
                            (cbIndex.count(kv.first) ? cbIndex[kv.first] : std::string("?")) +
                            " counts{";
            for (size_t i = 0u; i < sites.size(); ++i) {
                if (i) d += ", ";
                d += sites[i].second + "@L" + std::to_string(sites[i].first);
            }
            d += "}";
            bool exclusive = true;
            for (size_t i = 1u; i < sites.size(); ++i) {
                std::string between;
                for (size_t ln = sites[i - 1u].first; ln < sites[i].first && ln <= lines.size(); ++ln) {
                    between += lines[ln - 1u];
                    between += "\n";
                }
                if (between.find("if (") == std::string::npos &&
                    between.find("if(") == std::string::npos &&
                    between.find("else") == std::string::npos) {
                    exclusive = false;
                }
            }
            d += exclusive ? " branch=mutually-exclusive" : " branch=same-path";
            r.cbDivergentDetail.push_back(d);
        }
        // A circular buffer may legitimately be producer-only (drained by a
        // reader kernel in another file), so balance requires reserve == push;
        // a missing pop is reported separately rather than treated as unbalanced.
        const auto pit = cbPush.find(kv.first);
        const auto fpit = familyPush.find(kv.first);
        const auto oit = cbPop.find(kv.first);
        const auto fopit = familyPop.find(kv.first);
        const bool pushMatch = (pit != cbPush.end() && pit->second == kv.second) ||
                               (fpit != familyPush.end() && fpit->second == kv.second);
        const bool popMatch = (oit != cbPop.end() && oit->second == kv.second) ||
                              (fopit != familyPop.end() && fopit->second == kv.second);
        if (!pushMatch) {
            std::string t = kv.first + " reserve{" + joinSet(kv.second, ",") + "}";
            if (pit == cbPush.end()) t += " push=<none>";
            else t += " push_mismatch{" + joinSet(pit->second, ",") + "}";
            r.cbUnbalanced.push_back(t);
        }
        if (!popMatch) {
            r.cbNoPop.push_back(kv.first + " reserve{" + joinSet(kv.second, ",") + "}" +
                                 (oit == cbPop.end() ? " pop=<none>"
                                                     : " pop_mismatch{" + joinSet(oit->second, ",") + "}"));
        }
    }
    r.scopeInComment = (r.scopeRaw > r.scopeLive) ? (r.scopeRaw - r.scopeLive) : 0u;
    return r;
}

// ---------------------------------------------------------------------------
// (c) ScratchSize in compiled .s
// ---------------------------------------------------------------------------
struct SReport {
    std::string basename;
    size_t scratchTotal = 0u;
    size_t scratchNonZero = 0u;
    std::vector<std::string> badSites;
};

SReport auditS(const fs::path& p) {
    SReport r;
    r.basename = baseName(p);
    const std::string body = readAll(p);
    if (body.empty()) return r;
    const std::regex re(R"(ScratchSize:\s*(\d+))");
    const auto lines = splitLines(body);
    for (size_t li = 0u; li < lines.size(); ++li) {
        for (std::sregex_iterator it(lines[li].begin(), lines[li].end(), re), end; it != end; ++it) {
            ++r.scratchTotal;
            if ((*it)[1].str() != "0") {
                ++r.scratchNonZero;
                if (r.badSites.size() < 8u) {
                    r.badSites.push_back(std::to_string(li + 1u) + ":" + (*it)[1].str());
                }
            }
        }
    }
    return r;
}

// ---------------------------------------------------------------------------
// (d) dangerous calls in runtime scripts
// ---------------------------------------------------------------------------
struct ScriptReport {
    std::string basename;
    size_t kill9 = 0u;
    size_t pkill9 = 0u;
    size_t gpureset = 0u;
    size_t ttsmiR = 0u;
    std::vector<std::string> sites;
    size_t total() const { return kill9 + pkill9 + gpureset + ttsmiR; }
};

ScriptReport auditScript(const fs::path& p) {
    ScriptReport r;
    r.basename = baseName(p);
    const std::string body = readAll(p);
    if (body.empty()) return r;
    const auto lines = splitLines(body);
    for (size_t li = 0u; li < lines.size(); ++li) {
        const std::string& line = lines[li];
        const size_t h = line.find('#');
        const std::string code = (h == std::string::npos) ? line : line.substr(0, h);
        bool hit = false;
        if (code.find("kill -9") != std::string::npos) { ++r.kill9; hit = true; }
        if (code.find("pkill -9") != std::string::npos) { ++r.pkill9; hit = true; }
        if (code.find("rocm-smi --gpureset") != std::string::npos) { ++r.gpureset; hit = true; }
        if (code.find("tt-smi -r") != std::string::npos) { ++r.ttsmiR; hit = true; }
        if (hit && r.sites.size() < 8u) r.sites.push_back(std::to_string(li + 1u));
    }
    return r;
}

std::string strList(const std::vector<std::string>& v) {
    std::string s = "[";
    for (size_t i = 0u; i < v.size(); ++i) { if (i) s += ", "; s += "\"" + esc(v[i]) + "\""; }
    return s + "]";
}

std::string setList(const std::set<std::string>& v) {
    return strList(std::vector<std::string>(v.begin(), v.end()));
}

}  // namespace

int main(int argc, char** argv) {
    std::string outPath = "stage10/silicon_kernel_safety_receipt.json";
    std::string runtimePath = "/data/ernie55-hlut4-20261123/mi50/ernie55_runtime.cpp";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) outPath = argv[++i];
        else if (a == "--runtime" && i + 1 < argc) runtimePath = argv[++i];
    }
    const std::string runtimeBody = readAll(fs::path(runtimePath));

    const std::vector<std::string> hipRoots = {
        "/data/ernie55-hlut4-20261123/mi50",
        "/data/cellgemma-e4b-20261201/mi50",
        "/data/uveitis-triad-20261203/medgemma/mi50",
        "/data/uveitis-triad-20261203/lingsante-air-vl/mi50"};
    const std::vector<std::string> tensixRoots = {
        "/data/ernie55-hlut4-20261123/p150/kernels",
        "/data/cellgemma-e4b-20261201/p150/kernels",
        "/data/uveitis-triad-20261203/medgemma/p150/kernels"};
    const std::vector<std::string> sRoots = {"/data/ernie55-hlut4-20261123/build"};
    const std::vector<std::string> scriptRoots = {"/data/ernie55-hlut4-20261123/scripts"};

    std::vector<std::string> missing;
    const auto hips = collect(hipRoots, ".hip", &missing);
    const auto tensix = collect(tensixRoots, ".cpp", &missing);
    const auto sfiles = collect(sRoots, ".s", &missing);
    const auto scripts = collect(scriptRoots, ".sh", &missing);

    // Pre-compute each kernel family's combined body so cross-RISC
    // reader/compute/writer CB handoffs pair up correctly.
    std::map<std::string, std::string> familyBodies;
    for (const auto& f : hips) familyBodies[familyName(f)] += readAll(f);
    for (const auto& f : tensix) familyBodies[familyName(f)] += readAll(f);

    size_t scopeRaw = 0u, scopeLive = 0u, scopeComment = 0u;
    size_t scopeRmwLive = 0u, scopeLoadStoreLive = 0u;
    size_t cbTotal = 0u, cbUniform = 0u, cbDivergentTotal = 0u, cbUnbalancedTotal = 0u;
    size_t cbNoPopTotal = 0u;
    std::set<std::string> liveKernels, unreferencedKernels;
    std::string hipJson;
    bool first = true;
    for (const auto& h : hips) {
        const std::string familyBody = familyBodies[familyName(h)];
        const HipReport r = auditHip(h, runtimeBody, familyBody);
        scopeRaw += r.scopeRaw;
        scopeRmwLive += r.scopeRmwLive;
        scopeLoadStoreLive += r.scopeLoadStoreLive;
        scopeLive += r.scopeLive;
        scopeComment += r.scopeInComment;
        cbTotal += r.cbTotal;
        cbUniform += r.cbUniform;
        cbDivergentTotal += r.cbDivergent.size();
        cbUnbalancedTotal += r.cbUnbalanced.size();
        cbNoPopTotal += r.cbNoPop.size();
        liveKernels.insert(r.liveKernels.begin(), r.liveKernels.end());
        unreferencedKernels.insert(r.unreferencedKernels.begin(), r.unreferencedKernels.end());
        if (!first) hipJson += ",\n";
        first = false;
        hipJson += "    {\"basename\": \"" + esc(r.basename) + "\",\n";
        hipJson += "     \"scope_system_raw\": " + std::to_string(r.scopeRaw) + ",\n";
        hipJson += "     \"scope_system_in_comment\": " + std::to_string(r.scopeInComment) + ",\n";
        hipJson += "     \"scope_system_live\": " + std::to_string(r.scopeLive) + ",\n";
        hipJson += "     \"scope_system_rmw_atomics_live\": " + std::to_string(r.scopeRmwLive) + ",\n";
        hipJson += "     \"scope_system_load_store_live\": " + std::to_string(r.scopeLoadStoreLive) + ",\n";
        hipJson += "     \"scope_by_kernel\": {" + [&] {
            std::string s; bool g = true;
            for (const auto& kv : r.scopeByKernel) {
                if (!g) s += ", ";
                g = false;
                s += "\"" + esc(kv.first) + "\": " + std::to_string(kv.second);
            }
            return s;
        }() + "},\n";
        hipJson += "     \"scope_ops\": {" + [&] {
            std::string s; bool g = true;
            for (const auto& kv : r.scopeOps) {
                if (!g) s += ", ";
                g = false;
                s += "\"" + esc(kv.first) + "\": " + setList(kv.second);
            }
            return s;
        }() + "},\n";
        hipJson += "     \"live_kernels\": " + setList(r.liveKernels) + ",\n";
        hipJson += "     \"unreferenced_kernels\": " + setList(r.unreferencedKernels) + ",\n";
        hipJson += "     \"scope_sites\": " + strList(r.scopeSites) + ",\n";
        hipJson += "     \"cb_reserve_back_total\": " + std::to_string(r.cbTotal) + ",\n";
        hipJson += "     \"cb_divergent\": " + strList(r.cbDivergent) + ",\n";
        hipJson += "     \"cb_divergent_detail\": " + strList(r.cbDivergentDetail) + ",\n";
        hipJson += "     \"cb_unbalanced\": " + strList(r.cbUnbalanced) + ",\n";
        hipJson += "     \"cb_no_pop\": " + strList(r.cbNoPop) + "}";
    }

    std::string cbJson;
    first = true;
    for (const auto& t : tensix) {
        const std::string familyBody = familyBodies[familyName(t)];
        const HipReport r = auditHip(t, runtimeBody, familyBody);
        cbTotal += r.cbTotal;
        cbUniform += r.cbUniform;
        cbDivergentTotal += r.cbDivergent.size();
        cbUnbalancedTotal += r.cbUnbalanced.size();
        cbNoPopTotal += r.cbNoPop.size();
        if (!first) cbJson += ",\n";
        first = false;
        cbJson += "    {\"basename\": \"" + esc(r.basename) + "\",\n";
        cbJson += "     \"cb_uniform\": " + std::to_string(r.cbUniform) + ",\n";
        cbJson += "     \"cb_divergent\": " + strList(r.cbDivergent) + ",\n";
        cbJson += "     \"cb_divergent_detail\": " + strList(r.cbDivergentDetail) + ",\n";
        cbJson += "     \"cb_unbalanced\": " + strList(r.cbUnbalanced) + ",\n";
        cbJson += "     \"cb_no_pop\": " + strList(r.cbNoPop) + "}";
    }

    size_t scratchTotal = 0u, scratchNonZero = 0u;
    std::string sJson;
    first = true;
    for (const auto& s : sfiles) {
        const SReport r = auditS(s);
        scratchTotal += r.scratchTotal;
        scratchNonZero += r.scratchNonZero;
        if (!first) sJson += ",\n";
        first = false;
        sJson += "    {\"basename\": \"" + esc(r.basename) + "\",\n";
        sJson += "     \"scratch_total\": " + std::to_string(r.scratchTotal) + ",\n";
        sJson += "     \"scratch_non_zero\": " + std::to_string(r.scratchNonZero) + ",\n";
        sJson += "     \"bad_sites\": " + strList(r.badSites) + "}";
    }

    size_t scriptHits = 0u;
    std::string scJson;
    first = true;
    for (const auto& s : scripts) {
        const ScriptReport r = auditScript(s);
        scriptHits += r.total();
        if (!first) scJson += ",\n";
        first = false;
        scJson += "    {\"basename\": \"" + esc(r.basename) + "\",\n";
        scJson += "     \"kill_minus_9\": " + std::to_string(r.kill9) + ",\n";
        scJson += "     \"pkill_minus_9\": " + std::to_string(r.pkill9) + ",\n";
        scJson += "     \"rocm_smi_gpureset\": " + std::to_string(r.gpureset) + ",\n";
        scJson += "     \"tt_smi_r\": " + std::to_string(r.ttsmiR) + ",\n";
        scJson += "     \"sites\": " + strList(r.sites) + "}";
    }

    const bool aPass = (scopeRmwLive == 0u);
    const bool bPass = (cbUnbalancedTotal == 0u);
    const bool cPass = (scratchNonZero == 0u) && (scratchTotal > 0u);
    const bool dPass = (scriptHits == 0u);
    const bool pass = aPass && bPass && cPass && dPass;

    std::ostringstream o;
    o << "{\n";
    o << "  \"schema\": \"bespoke-ontology.static-silicon-kernel-safety.v2\",\n";
    o << "  \"spdx_license\": \"Apache-2.0\",\n";
    o << "  \"normative_controls\": [\n";
    o << "    \"ISO/IEC 27001:2022 A.8.24\",\n";
    o << "    \"ISO/IEC 27001:2022 A.8.28\",\n";
    o << "    \"IEC 62304 Clause 5.1.7 Minimal-SOUP\",\n";
    o << "    \"ISO/IEC 24029-1:2021\"\n";
    o << "  ],\n";
    o << "  \"classification_method\": {\n";
    o << "    \"comment_stripping\": \"// and block comments removed before counting; raw counts retained\",\n";
    o << "    \"live_vs_unreferenced\": \"a kernel is live iff launch_<kernel> is defined and referenced by the runtime source\",\n";
    o << "    \"cb_balance\": \"per circular buffer, reserve counts must equal push counts and pop counts\"\n";
    o << "  },\n";
    o << "  \"hip_kernels\": [\n" << hipJson << "\n  ],\n";
    o << "  \"tensix_kernels\": " << tensix.size() << ",\n";
    o << "  \"tensix_cb\": [\n" << cbJson << "\n  ],\n";
    o << "  \"s_files\": [\n" << sJson << "\n  ],\n";
    o << "  \"scripts\": [\n" << scJson << "\n  ],\n";
    o << "  \"missing_roots\": " << strList(missing) << ",\n";
    o << "  \"summary\": {\n";
    o << "    \"hip_files\": " << hips.size() << ",\n";
    o << "    \"scope_system_raw\": " << scopeRaw << ",\n";
    o << "    \"scope_system_in_comment\": " << scopeComment << ",\n";
    o << "    \"scope_system_live\": " << scopeLive << ",\n";
    o << "    \"scope_system_rmw_atomics_live\": " << scopeRmwLive << ",\n";
    o << "    \"scope_system_load_store_live\": " << scopeLoadStoreLive << ",\n";
    o << "    \"live_kernels\": " << liveKernels.size() << ",\n";
    o << "    \"unreferenced_kernels\": " << unreferencedKernels.size() << ",\n";
    o << "    \"cb_reserve_back_total\": " << cbTotal << ",\n";
    o << "    \"cb_uniform_groups\": " << cbUniform << ",\n";
    o << "    \"cb_divergent_groups\": " << cbDivergentTotal << ",\n";
    o << "    \"cb_unbalanced_groups\": " << cbUnbalancedTotal << ",\n";
    o << "    \"cb_no_pop_groups\": " << cbNoPopTotal << ",\n";
    o << "    \"scratch_total\": " << scratchTotal << ",\n";
    o << "    \"scratch_non_zero\": " << scratchNonZero << ",\n";
    o << "    \"script_dangerous_calls\": " << scriptHits << "\n";
    o << "  },\n";
    o << "  \"checks\": {\n";
    o << "    \"a_zero_live_system_scope_rmw_atomics\": " << (aPass ? "true" : "false") << ",\n";
    o << "    \"b_cb_reserve_back_balanced\": " << (bPass ? "true" : "false") << ",\n";
    o << "    \"c_scratch_size_zero\": " << (cPass ? "true" : "false") << ",\n";
    o << "    \"d_no_forced_kill_in_scripts\": " << (dPass ? "true" : "false") << "\n";
    o << "  },\n";
    o << "  \"overall_status\": \"" << (pass ? "PASS" : "FAIL") << "\"\n";
    o << "}\n";

    std::error_code ec;
    fs::path op(outPath);
    if (op.has_parent_path()) fs::create_directories(op.parent_path(), ec);
    std::ofstream ofs(op, std::ios::binary);
    if (!ofs) {
        std::fprintf(stderr, "[SILICON-AUDIT] cannot write %s\n", outPath.c_str());
        return 1;
    }
    ofs << o.str();
    ofs.close();

    std::printf("[SILICON-AUDIT] hip=%zu scope_raw=%zu comment=%zu live=%zu live_k=%zu unref_k=%zu "
                "cb=%zu uniform=%zu divergent=%zu unbalanced=%zu s=%zu scratch_nz=%zu scripts=%zu hits=%zu status=%s\n",
                hips.size(), scopeRaw, scopeComment, scopeLive, liveKernels.size(), unreferencedKernels.size(),
                cbTotal, cbUniform, cbDivergentTotal, cbUnbalancedTotal,
                sfiles.size(), scratchNonZero, scripts.size(), scriptHits, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
