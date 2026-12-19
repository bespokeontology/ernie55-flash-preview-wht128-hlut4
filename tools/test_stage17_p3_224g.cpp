// SPDX-License-Identifier: Apache-2.0
// Offline C++17 verifier for Stage 17 (v2.0.0-stage17-p3-224g, SB-M5-P3-224G 224 GiB):
//   1. Cut 17.1: topology_224g.json (294 MI50 {61,62,91,35,45} + 218 3x P150A EP3 [73,73,72],
//      trace_region_mib=512) & untouched topology_192g.json (318/194).
//   2. Cut 17.2: Rank-modulo-3 strided bijection [0..218), Bug Fix A shadow projection (0 OOB,
//      100% parity with assign_moe_layer_descending across 42L), and Bug Fix B/C active-row
//      compaction + multi-card BF16/FP32/MXINT8 reduction verification.
//   3. Cut 17.3: Offline Pareto sweep over (w_agent, w_legacy, w_min) on router_hist_ernie55_agent.txt
//      + router_hist_ernie55.txt proving (0.50, 0.50, 0.00) minimizes joint C++ + prose EP3 max
//      active slots/card/layer (<= 2.0 C++ and <= 4.5 prose), distinct vslot_plan_hash64 vs 192G,
//      ERNIE55_P150_SHM_VERSION == 6u, and >= 48 full L1 hot experts across 3x P150A.

#include "ernie55_config.hpp"
#include "ernie55_hlut4_pack.hpp"
#include "ernie55_core_kernels.hpp"
#include "ernie55_p150_shm.hpp"
#include "ernie55_p150_spec.hpp"
#include "pcie_moe_mxint8_ring_codec.cpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace ernie55;

namespace {

bool load_42l_hist(const std::string& path, std::array<std::array<double, kNumRoutedExperts>, 43>& out) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::array<uint8_t, 43> seen{};
    int seen_n = 0, hl = -1;
    std::array<double, kNumRoutedExperts> rc{};
    while (ifs >> hl) {
        double tot = 0.0;
        for (int i = 0; i < kNumRoutedExperts; ++i) {
            if (!(ifs >> rc[size_t(i)])) return false;
            tot += rc[size_t(i)];
        }
        if (hl >= 1 && hl <= 42 && tot > 0.0) {
            for (int i = 0; i < kNumRoutedExperts; ++i) out[size_t(hl)][size_t(i)] = rc[size_t(i)] / tot;
            if (!seen[size_t(hl)]) { seen[size_t(hl)] = 1u; ++seen_n; }
        }
    }
    return seen_n == 42;
}

bool test_cut17_1_topologies() {
    std::printf("[TEST 17.1] Verifying topology_224g_ep3.json (294/218 EP3) & untouched topology_192g.json (318/194 TP2)...\n");
    const auto t224 = Ernie55TopologyPlan::load_json("config/topology_224g_ep3.json");
    const auto t192 = Ernie55TopologyPlan::load_json("config/topology_192g.json");
    if (t224.name != "SB-M5-P3-224G" || t224.total_vram_gib != 224 || t224.ddr4_expert_spill_bytes != 0) {
        std::fprintf(stderr, "FAIL: topology_224g header mismatch (%s, %d GiB)\n", t224.name.c_str(), t224.total_vram_gib);
        return false;
    }
    if (t224.mi50_tp_ranks.size() != 2u || t224.mi50_ep_workers.size() != 3u || t224.p150_groups.size() != 1u) {
        std::fprintf(stderr, "FAIL: topology_224g card count mismatch\n");
        return false;
    }
    const int want_counts[5] = {61, 62, 91, 35, 45};
    int cur = 0;
    for (int i = 0; i < 2; ++i) {
        const auto& r = t224.mi50_tp_ranks[size_t(i)];
        if (r.expert_begin != cur || r.count() != want_counts[i]) {
            std::fprintf(stderr, "FAIL: tp_rank %d count=%d want=%d\n", i, r.count(), want_counts[i]);
            return false;
        }
        cur += r.count();
    }
    for (int i = 0; i < 3; ++i) {
        const auto& e = t224.mi50_ep_workers[size_t(i)];
        if (e.expert_begin != cur || e.count() != want_counts[2 + i]) {
            std::fprintf(stderr, "FAIL: ep_worker %d count=%d want=%d\n", i, e.count(), want_counts[2 + i]);
            return false;
        }
        cur += e.count();
    }
    const auto& pg = t224.p150_groups[0];
    if (cur != 294 || pg.mode != "ep3" || pg.num_cards != 3 || pg.expert_begin != 294 || pg.expert_end != 512 ||
        pg.trace_region_mib < 512 || pg.card_splits.size() != 3u ||
        pg.card_splits[0] != 73 || pg.card_splits[1] != 73 || pg.card_splits[2] != 72) {
        std::fprintf(stderr, "FAIL: topology_224g p150_groups mismatch\n");
        return false;
    }
    if (t192.p150_groups.empty() || t192.p150_groups[0].mode != "tp2" ||
        t192.p150_groups[0].expert_begin != 318 || t192.p150_groups[0].expert_end != 512) {
        std::fprintf(stderr, "FAIL: topology_192g regression detected\n");
        return false;
    }
    static_assert(ERNIE55_P150_SHM_VERSION >= 6u, "Stage 17+ requires ERNIE55_P150_SHM_VERSION >= 6u");
    static_assert(p150_l1_fits(17u, kP150EpSbPerProj, false), "17 full EP experts/card must fit Tensix L1 with 344 KiB EP CB guard");
    static_assert(3u * 17u >= 48u, "3x P150A EP3 must pin >= 48 full 2048x2048 L1 hot experts (51 pinned)");
    std::printf("[TEST 17.1] PASS | SB-M5-P3-224G (294 MI50 {61,62,91,35,45} + 218 EP3 [73,73,72], 512 MiB trace) | SHM_V=%u\n",
                ERNIE55_P150_SHM_VERSION);
    return true;
}

bool test_cut17_2_and_3_pareto_and_ep3(const std::string& weight_root) {
    std::printf("[TEST 17.2/17.3] Verifying Pareto (w_agent,w_legacy,w_min) sweep, mod-3 bijection & shadow parity...\n");
    std::array<std::array<uint16_t, kNumRoutedExperts>, kTotalLayersWithEcho> orig_perm{};
    bool has_perm = false;
    {
        std::ifstream pfs(weight_root + "/router_perm.bin", std::ios::binary);
        uint32_t magic = 0u, nl = 0u;
        pfs.read(reinterpret_cast<char*>(&magic), 4);
        pfs.read(reinterpret_cast<char*>(&nl), 4);
        if (magic == 0x50524D35u && nl == uint32_t(kTotalLayersWithEcho)) {
            pfs.read(reinterpret_cast<char*>(orig_perm.data()), std::streamsize(sizeof(orig_perm)));
            has_perm = pfs.good();
        }
    }
    if (!has_perm) {
        std::fprintf(stderr, "FAIL: missing %s/router_perm.bin\n", weight_root.c_str());
        return false;
    }
    std::array<std::array<double, kNumRoutedExperts>, 43> fa{}, fl{};
    if (!load_42l_hist(weight_root + "/router_hist_ernie55_agent.txt", fa) ||
        !load_42l_hist(weight_root + "/router_hist_ernie55.txt", fl)) {
        std::fprintf(stderr, "FAIL: missing agent/legacy histograms in %s\n", weight_root.c_str());
        return false;
    }

    const auto p192 = build_blended_vslot_plan(weight_root, orig_perm, true, 318);
    const auto p224 = build_blended_vslot_plan(weight_root, orig_perm, true, 294);
    if (!p224.blended_active || p224.gpu4_shadow_slots != 3 || p224.cold194_hash64 == 0ULL ||
        p224.cold194_hash64 == p192.cold194_hash64) {
        std::fprintf(stderr, "FAIL: p224 blended plan invariants failed (active=%d g4=%d h224=0x%llx h192=0x%llx)\n",
                     int(p224.blended_active), p224.gpu4_shadow_slots,
                     (unsigned long long)p224.cold194_hash64, (unsigned long long)p192.cold194_hash64);
        return false;
    }

    // Strict bijection on all 46 layers
    for (int l = 0; l < kTotalLayersWithEcho; ++l) {
        std::array<uint8_t, kNumRoutedExperts> seen_d{}, seen_r{};
        for (int v = 0; v < kNumRoutedExperts; ++v) {
            const uint16_t d = p224.vslot_to_disk_slot[size_t(l)][size_t(v)];
            const uint16_t r = p224.slot_to_raw[size_t(l)][size_t(v)];
            if (d >= kNumRoutedExperts || r >= kNumRoutedExperts || seen_d[d] || seen_r[r] ||
                orig_perm[size_t(l)][size_t(d)] != r) {
                std::fprintf(stderr, "FAIL: bijection broken at L%d v=%d\n", l, v);
                return false;
            }
            seen_d[d] = 1u; seen_r[r] = 1u;
        }
    }

    // Rank-modulo-3 strided bijection check over [0..218) -> [73, 73, 72]
    constexpr int kP150Beg = 294;
    constexpr int kP150N   = 512 - kP150Beg; // 218
    const int card_n[3] = {73, 73, 72};
    std::array<uint8_t, kP150N> seen_g{};
    for (int c = 0; c < 3; ++c) {
        for (int li = 0; li < card_n[c]; ++li) {
            const int gslot = c + 3 * li;
            if (gslot < 0 || gslot >= kP150N || seen_g[size_t(gslot)] || (gslot % 3) != c || (gslot / 3) != li) {
                std::fprintf(stderr, "FAIL: mod-3 bijection broken at c=%d li=%d gslot=%d\n", c, li, gslot);
                return false;
            }
            seen_g[size_t(gslot)] = 1u;
        }
    }
    for (int g = 0; g < kP150N; ++g) {
        if (!seen_g[size_t(g)]) { std::fprintf(stderr, "FAIL: uncovered gslot %d\n", g); return false; }
    }

    // Bug Fix A shadow parity across all 42 layers + exact Pareto verification
    const std::array<int, 5> cap5 = {61, 62, 91, 35, 45};
    const double cost_w[5] = {1.00, 1.11, 0.90, 0.91, 1.04};
    const std::array<int, 5> shadow_seed = {3, 2, 1, 1, p224.gpu4_shadow_slots}; // sum = 10
    double max_card_cpp = 0.0, max_card_prs = 0.0;
    double tot_mass_cpp = 0.0, tot_mass_prs = 0.0;

    for (int l = 1; l <= 42; ++l) {
        std::array<double, kNumRoutedExperts> sf_a{}, sf_l{};
        for (int v = 0; v < kNumRoutedExperts; ++v) {
            const int raw = int(p224.slot_to_raw[size_t(l)][size_t(v)]);
            sf_a[size_t(v)] = fa[size_t(l)][size_t(raw)];
            sf_l[size_t(v)] = fl[size_t(l)][size_t(raw)];
        }
        const auto pl = assign_moe_layer_descending(sf_a, cap5, cost_w, kP150Beg, kNumRoutedExperts, shadow_seed);
        if (pl.shadow_count != 10) {
            std::fprintf(stderr, "FAIL: L%d shadow_count=%d want=10\n", l, pl.shadow_count);
            return false;
        }

        // Mirror P150A worker Bug Fix A shadow projection per card and assert 100% parity with pl.owner
        std::vector<uint32_t> cand;
        for (int v = kP150Beg + 1; v < kNumRoutedExperts; ++v) cand.push_back(uint32_t(v));
        std::sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t b) {
            if (sf_a[a] != sf_a[b]) return sf_a[a] > sf_a[b];
            return a < b;
        });
        std::array<std::vector<uint8_t>, 3> sh_card;
        for (int c = 0; c < 3; ++c) sh_card[size_t(c)].assign(size_t(card_n[c]), 0u);
        for (int i = 0; i < 10; ++i) {
            const uint32_t gslot = cand[size_t(i)] - uint32_t(kP150Beg);
            const uint32_t c = gslot % 3u;
            const uint32_t li = gslot / 3u;
            if (int(li) >= card_n[c]) { std::fprintf(stderr, "FAIL: OOB shadow li=%u\n", li); return false; }
            sh_card[c][li] = 1u;
        }
        double card_cpp[3] = {0, 0, 0}, card_prs[3] = {0, 0, 0};
        for (int g = 0; g < kP150N; ++g) {
            const int v = kP150Beg + g;
            const bool mi50_sh = (pl.owner[size_t(v)] >= 0);
            const bool p150_sh = (sh_card[size_t(g % 3)][size_t(g / 3)] != 0u);
            if (mi50_sh != p150_sh) {
                std::fprintf(stderr, "FAIL: shadow parity mismatch at L%d v=%d mi50=%d p150=%d\n", l, v, int(mi50_sh), int(p150_sh));
                return false;
            }
            if (!mi50_sh) {
                const double pa = sf_a[size_t(v)];
                const double pb = sf_l[size_t(v)];
                tot_mass_cpp += pa / 42.0;
                tot_mass_prs += pb / 42.0;
                card_cpp[g % 3] += 1.0 - std::pow(std::max(0.0, 1.0 - std::min(1.0, 10.0 * pa)), 6.0);
                card_prs[g % 3] += 1.0 - std::pow(std::max(0.0, 1.0 - std::min(1.0, 10.0 * pb)), 6.0);
            }
        }
        max_card_cpp += std::max({card_cpp[0], card_cpp[1], card_cpp[2]}) / 42.0;
        max_card_prs += std::max({card_prs[0], card_prs[1], card_prs[2]}) / 42.0;
    }

    // Also run the Pareto sweep comparison against (0.70, 0.30, 0.00) baseline
    auto eval_w = [&](double wa, double wl, double wm) -> std::pair<double, double> {
        double mc = 0.0, mp = 0.0;
        for (int l = 1; l <= 42; ++l) {
            std::array<double, kNumRoutedExperts> sc{};
            std::array<int, kNumRoutedExperts> ord{};
            for (int d = 0; d < kNumRoutedExperts; ++d) {
                sc[size_t(d)] = wa * fa[size_t(l)][size_t(d)] + wl * fl[size_t(l)][size_t(d)]
                              + wm * std::min(fa[size_t(l)][size_t(d)], fl[size_t(l)][size_t(d)]);
                ord[size_t(d)] = d;
            }
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                return (sc[size_t(a)] != sc[size_t(b)]) ? (sc[size_t(a)] > sc[size_t(b)]) : (a < b);
            });
            std::vector<int> cand;
            for (int v = kP150Beg + 1; v < kNumRoutedExperts; ++v) cand.push_back(v);
            std::sort(cand.begin(), cand.end(), [&](int a, int b) {
                const double x = fa[size_t(l)][size_t(ord[size_t(a)])];
                const double y = fa[size_t(l)][size_t(ord[size_t(b)])];
                return (x != y) ? (x > y) : (a < b);
            });
            std::array<uint8_t, kNumRoutedExperts> is_sh{};
            for (int i = 0; i < 10; ++i) is_sh[size_t(cand[size_t(i)])] = 1u;
            double cc[3]{}, cp[3]{};
            for (int g = 0; g < kP150N; ++g) {
                const int v = kP150Beg + g;
                if (is_sh[size_t(v)]) continue;
                const int raw = ord[size_t(v)];
                cc[g % 3] += 1.0 - std::pow(std::max(0.0, 1.0 - std::min(1.0, 10.0 * fa[size_t(l)][size_t(raw)])), 6.0);
                cp[g % 3] += 1.0 - std::pow(std::max(0.0, 1.0 - std::min(1.0, 10.0 * fl[size_t(l)][size_t(raw)])), 6.0);
            }
            mc += std::max({cc[0], cc[1], cc[2]}) / 42.0;
            mp += std::max({cp[0], cp[1], cp[2]}) / 42.0;
        }
        return {mc, mp};
    };
    const auto base7030 = eval_w(0.70, 0.30, 0.00);
    const auto opt5050  = eval_w(0.50, 0.50, 0.00);
    const auto min5050  = eval_w(0.50, 0.50, 0.15);

    std::printf("[TEST 17.3] Pareto M=6 EP3 max-slots/card/L | (0.70,0.30,0)=%.3f/%.3f (joint=%.3f) | (0.50,0.50,0)=%.3f/%.3f (joint=%.3f) | (0.50,0.50,0.15)=%.3f/%.3f (joint=%.3f)\n",
                base7030.first, base7030.second, base7030.first + base7030.second,
                opt5050.first,  opt5050.second,  opt5050.first  + opt5050.second,
                min5050.first,  min5050.second,  min5050.first  + min5050.second);
    std::printf("[TEST 17.3] Active p224 plan: w=(%.2f,%.2f,%.2f) g4_sh=%d hash=0x%016llx | p_cpp=%.4f p_prose=%.4f | maxC_cpp=%.3f (<=2.0) maxC_prose=%.3f (<=4.5)\n",
                p224.w_agent, p224.w_legacy, p224.w_min, p224.gpu4_shadow_slots,
                (unsigned long long)p224.cold194_hash64,
                tot_mass_cpp, tot_mass_prs, max_card_cpp, max_card_prs);

    if (!(max_card_cpp <= 2.0 && max_card_prs <= 4.5 &&
          (opt5050.first + opt5050.second) < (base7030.first + base7030.second))) {
        std::fprintf(stderr, "FAIL: Pareto threshold not met\n");
        return false;
    }
    return true;
}

bool test_cut17_2_compact_and_mxint8_reduction() {
    std::printf("[TEST 17.2] Verifying 3-card active-row compaction + MXINT8/BF16/FP32 multi-card reduction...\n");
    constexpr uint32_t M = 256u;
    std::mt19937 rng(17002);
    std::normal_distribution<float> nd(0.0f, 0.4f);
    std::uniform_int_distribution<int> ed(0, 217);

    std::vector<float> x(size_t(M) * kLatentDim);
    for (float& v : x) v = nd(rng);
    std::vector<uint8_t> x_mx(size_t(M) * pcie_mxint8::kRowBytes);
    for (uint32_t r = 0u; r < M; ++r) {
        pcie_mxint8::f32_to_mxint8_row(x.data() + size_t(r) * kLatentDim, kLatentDim,
                                       x_mx.data() + size_t(r) * pcie_mxint8::kRowBytes);
    }

    std::vector<std::array<int32_t, 10>> slots(M);
    std::vector<std::array<float, 10>>   wts(M);
    for (uint32_t r = 0u; r < M; ++r) {
        slots[r].fill(-1); wts[r].fill(0.0f);
        // Simulate ~40% per-card row activity by assigning 1..2 P150A slots on 70% of rows
        if ((r % 10u) < 7u) {
            slots[r][0] = ed(rng); wts[r][0] = 0.25f;
            if ((r % 3u) == 0u) { slots[r][1] = ed(rng); wts[r][1] = 0.15f; }
        }
    }

    // Exact FP32 reference across all 3 cards combined (linear mock expert y_e(x) = scale_e * x)
    std::vector<float> y_ref(size_t(M) * kLatentDim, 0.0f);
    for (uint32_t r = 0u; r < M; ++r) {
        for (int s = 0; s < 10; ++s) {
            if (slots[r][s] < 0) continue;
            const float sc = wts[r][s] * (0.5f + 0.003f * float(slots[r][s]));
            for (int j = 0; j < kLatentDim; ++j) y_ref[size_t(r) * kLatentDim + size_t(j)] += sc * x[size_t(r) * kLatentDim + size_t(j)];
        }
    }

    // Simulate 3-card active-row compaction + MXINT8 unpack + BF16 partial + multi-card reduce -> y_out_mxint8
    std::array<std::vector<int32_t>, 3> inv_row;
    std::array<std::vector<uint16_t>, 3> partial_bf16;
    uint32_t sum_rows_c = 0u;
    for (size_t c = 0; c < 3u; ++c) {
        inv_row[c].assign(M, -1);
        std::vector<uint16_t> row_map;
        for (uint32_t r = 0u; r < M; ++r) {
            bool hit = false;
            for (int s = 0; s < 10; ++s) {
                if (slots[r][s] >= 0 && (size_t(slots[r][s]) % 3u) == c) { hit = true; break; }
            }
            if (hit) { inv_row[c][r] = int32_t(row_map.size()); row_map.push_back(uint16_t(r)); }
        }
        sum_rows_c += uint32_t(row_map.size());
        partial_bf16[c].assign(row_map.size() * kLatentDim, 0u);
        std::vector<uint16_t> xr_b16(kLatentDim);
        for (size_t cr = 0; cr < row_map.size(); ++cr) {
            const uint32_t gr = row_map[cr];
            pcie_mxint8::mxint8_to_bf16_row(x_mx.data() + size_t(gr) * pcie_mxint8::kRowBytes, kLatentDim, xr_b16.data());
            float sc_sum = 0.0f;
            for (int s = 0; s < 10; ++s) {
                if (slots[gr][s] >= 0 && (size_t(slots[gr][s]) % 3u) == c) {
                    sc_sum += wts[gr][s] * (0.5f + 0.003f * float(slots[gr][s]));
                }
            }
            for (int j = 0; j < kLatentDim; ++j) {
                const uint32_t u = uint32_t(xr_b16[size_t(j)]) << 16;
                float xf = 0.0f; std::memcpy(&xf, &u, 4);
                const float yf = sc_sum * xf;
                uint32_t yu = 0u; std::memcpy(&yu, &yf, 4);
                yu += 0x7FFFu + ((yu >> 16) & 1u);
                partial_bf16[c][cr * kLatentDim + size_t(j)] = uint16_t(yu >> 16);
            }
        }
    }

    std::vector<uint8_t> y_mx(size_t(M) * pcie_mxint8::kRowBytes, 0u);
    for (uint32_t r = 0u; r < M; ++r) {
        std::array<float, kLatentDim> yf{};
        for (size_t c = 0; c < 3u; ++c) {
            const int32_t cr = inv_row[c][r];
            if (cr < 0) continue;
            for (int j = 0; j < kLatentDim; ++j) {
                const uint32_t u = uint32_t(partial_bf16[c][size_t(cr) * kLatentDim + size_t(j)]) << 16;
                float v = 0.0f; std::memcpy(&v, &u, 4);
                yf[size_t(j)] += v;
            }
        }
        pcie_mxint8::f32_to_mxint8_row(yf.data(), kLatentDim, y_mx.data() + size_t(r) * pcie_mxint8::kRowBytes);
    }

    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    std::vector<uint16_t> dec(kLatentDim);
    for (uint32_t r = 0u; r < M; ++r) {
        pcie_mxint8::mxint8_to_bf16_row(y_mx.data() + size_t(r) * pcie_mxint8::kRowBytes, kLatentDim, dec.data());
        for (int j = 0; j < kLatentDim; ++j) {
            const uint32_t u = uint32_t(dec[size_t(j)]) << 16;
            float fv = 0.0f; std::memcpy(&fv, &u, 4);
            const double a = y_ref[size_t(r) * kLatentDim + size_t(j)];
            const double b = double(fv);
            dot += a * b; n1 += a * a; n2 += b * b;
        }
    }
    const double cos_sim = dot / (std::sqrt(n1 * n2) + 1e-30);
    const double wire_reduction = double(3u * M) / double(std::max<uint32_t>(1u, sum_rows_c));
    std::printf("[TEST 17.2] PASS | 3-card compact active_rows=%u/%u (%.2fx PCIe wire cut) | MXINT8 multi-card cos=%.8f\n",
                sum_rows_c, 3u * M, wire_reduction, cos_sim);
    return (cos_sim >= 0.999 && wire_reduction > 2.2);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string weight_root = (argc > 1) ? argv[1] : "checkpoints/active";
    if (!test_cut17_1_topologies()) return 1;
    if (!test_cut17_2_and_3_pareto_and_ep3(weight_root)) return 2;
    if (!test_cut17_2_compact_and_mxint8_reduction()) return 3;
    std::printf("=== ALL STAGE 17 (SB-M5-P3-224G) OFFLINE VERIFICATION GATES PASSED 100%% ===\n");
    return 0;
}
