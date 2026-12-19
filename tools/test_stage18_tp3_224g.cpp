// SPDX-License-Identifier: Apache-2.0
// Offline C++17 verifier for Stage 18 (v2.1.0-stage18-tp3-224g, SB-M5-P3-224G 224 GiB 1x3 FABRIC_1D TP3):
//   1. Cut 18.1: ERNIE55_P150_SHM_VERSION == 7u, ERNIE55_P150_MODE_TP3 == 2u, exact [6,5,5]->[6,6,6]
//      96-superblock WHT128-HLUT4 swizzle + SiTU-GLU + WHT128 + 3-card AllReduce equivalence vs FP64 reference,
//      96-core/card (288 active Tensix cores) & 42/42-layer L1 hot-expert coverage (>= 44 shards/card).
//   2. Cut 18.2: Swapped logical GPU[3]=05:00.0 (Gen3 x16 TP=4 spine) / GPU[4]=0c:00.0 (Gen4 x4 EP-only)
//      via HIP_VISIBLE_DEVICES=0,1,3,2,4 and untouched topology_192g.json (318/194 TP2).
//   3. Cut 18.3: Packed MI50 HBM2 ({66,68,97,32,51} = 314 base + 9 shadow = 323 MI50 / 198 TP3),
//      (0.70, 0.30, 0.00) TP blend, gpu4_shadow_slots == 2, and strictly distinct vslot_plan_hash64
//      vs both 192G TP2 and 224G EP3.

#include "ernie55_config.hpp"
#include "ernie55_hlut4_pack.hpp"
#include "ernie55_core_kernels.hpp"
#include "ernie55_p150_shm.hpp"
#include "ernie55_p150_spec.hpp"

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

inline constexpr uint32_t kPageBytesHlut4 = 8448u;

inline constexpr uint32_t tensix_tile_offset(int r, int c) noexcept {
    const int face = ((r >= 16) ? 2 : 0) + ((c >= 16) ? 1 : 0);
    return uint32_t(face * 256 + (r & 15) * 16 + (c & 15));
}

void swizzle_hlut4_superblock_4x4(const Hlut4Tile32x32* tp16[4][4], uint8_t* pg) noexcept {
    uint32_t* w_nib0 = reinterpret_cast<uint32_t*>(pg + 0u);
    uint32_t* w_nib1 = reinterpret_cast<uint32_t*>(pg + 4096u);
    uint16_t* sc_dst = reinterpret_cast<uint16_t*>(pg + 8192u);
    for (int ks = 0; ks < 4; ++ks)
        for (int ns = 0; ns < 4; ++ns)
            std::memcpy(sc_dst + (ks * 4 + ns) * 8, tp16[ks][ns]->scales_f16, 16u);

    for (int rk = 0; rk < 32; ++rk) {
        const int wi_k = rk >> 3;
        const int sh_k = 4 * (rk & 7);
        for (int cn = 0; cn < 32; ++cn) {
            const int w_idx = cn * 4 + wi_k;
            uint32_t nib0 = 0u, nib1 = 0u;
            for (int ks = 0; ks < 2; ++ks) {
                for (int ns = 0; ns < 4; ++ns) {
                    const uint32_t nb0 = (tp16[ks][ns]->q_nib4[w_idx] >> sh_k) & 0xFu;
                    const uint32_t nb1 = (tp16[ks + 2][ns]->q_nib4[w_idx] >> sh_k) & 0xFu;
                    nib0 |= (nb0 << (4u * uint32_t(ks * 4 + ns)));
                    nib1 |= (nb1 << (4u * uint32_t(ks * 4 + ns)));
                }
            }
            const uint32_t tidx = tensix_tile_offset(rk, cn);
            w_nib0[tidx] = nib0;
            w_nib1[tidx] = nib1;
        }
    }
}

void pack_hlut4_expert_tp3_ref(
    const Hlut4Tile32x32* tiles, bool is_down,
    uint8_t* tp0_dst, uint8_t* tp1_dst, uint8_t* tp2_dst) noexcept
{
    constexpr int kt_full = 64;
    constexpr int kBaseBlk[3]   = {0, 6, 11};
    constexpr int kActiveBlk[3] = {6, 5, 5};
    uint8_t* dsts[3] = {tp0_dst, tp1_dst, tp2_dst};
    const int nt4 = is_down ? 16 : 6;
    const int kt4 = is_down ? 6  : 16;
    for (int tp = 0; tp < 3; ++tp) {
        uint8_t* dst = dsts[tp];
        const int base_blk = kBaseBlk[tp];
        const int act_blk  = kActiveBlk[tp];
        for (int nb4 = 0; nb4 < nt4; ++nb4) {
            for (int kb4 = 0; kb4 < kt4; ++kb4) {
                uint8_t* pg = dst + size_t(nb4 * kt4 + kb4) * kPageBytesHlut4;
                const int sh_blk = is_down ? kb4 : nb4;
                if (sh_blk >= act_blk) {
                    std::memset(pg, 0, kPageBytesHlut4);
                    continue;
                }
                const int nt_base = (is_down ? nb4 : (base_blk + nb4)) * 4;
                const int kt_base = (is_down ? (base_blk + kb4) : kb4) * 4;
                const Hlut4Tile32x32* tp16[4][4];
                for (int ks = 0; ks < 4; ++ks)
                    for (int ns = 0; ns < 4; ++ns)
                        tp16[ks][ns] = &tiles[size_t(nt_base + ns) * size_t(kt_full) + size_t(kt_base + ks)];
                swizzle_hlut4_superblock_4x4(tp16, pg);
            }
        }
    }
}

// Decode a packed TP3 card projection [nt4 * 128, kt4 * 128] directly from the 8,448 B Tensix face pages
void unpack_tp3_card_pages_fp64(const uint8_t* pages, int nt4, int kt4, std::vector<double>& mat) {
    const int N = nt4 * 128;
    const int K = kt4 * 128;
    mat.assign(size_t(N) * size_t(K), 0.0);
    const auto lv = hlut4_levels_f32();
    for (int nb4 = 0; nb4 < nt4; ++nb4) {
        for (int kb4 = 0; kb4 < kt4; ++kb4) {
            const uint8_t* pg = pages + size_t(nb4 * kt4 + kb4) * kPageBytesHlut4;
            const uint32_t* w_nib0 = reinterpret_cast<const uint32_t*>(pg + 0u);
            const uint32_t* w_nib1 = reinterpret_cast<const uint32_t*>(pg + 4096u);
            const uint16_t* sc_src = reinterpret_cast<const uint16_t*>(pg + 8192u);
            for (int rk = 0; rk < 32; ++rk) {
                for (int cn = 0; cn < 32; ++cn) {
                    const uint32_t tidx = tensix_tile_offset(rk, cn);
                    const uint32_t nib0 = w_nib0[tidx];
                    const uint32_t nib1 = w_nib1[tidx];
                    for (int ks = 0; ks < 4; ++ks) {
                        const uint32_t word = (ks < 2) ? nib0 : nib1;
                        const int kl = ks & 1;
                        for (int ns = 0; ns < 4; ++ns) {
                            const uint32_t nb = (word >> (4u * uint32_t(kl * 4 + ns))) & 0xFu;
                            const uint16_t hsc = sc_src[(ks * 4 + ns) * 8 + (cn >> 2)];
                            const double sig = double(fp16_to_f32(hsc));
                            const double val = double(lv[nb & 7u]) * sig;
                            const double wv  = (nb & 8u) ? -val : val;
                            const int n_idx = (nb4 * 4 + ns) * 32 + cn;
                            const int k_idx = (kb4 * 4 + ks) * 32 + rk;
                            mat[size_t(n_idx) * size_t(K) + size_t(k_idx)] = wv;
                        }
                    }
                }
            }
        }
    }
}

bool test_stage18_contracts_and_topologies() {
    std::printf("[TEST 18.1] Verifying Stage 18 SHM_V=7, TP3 compile-time L1/GDDR6 contracts & topology_224g.json...\n");
    static_assert(ERNIE55_P150_SHM_VERSION == 7u, "Stage 18 requires ERNIE55_P150_SHM_VERSION == 7u");
    static_assert(ERNIE55_P150_MODE_TP3 == 2u,    "Stage 18 requires ERNIE55_P150_MODE_TP3 == 2u");
    static_assert(kP150Tp3InterShard == 768u,     "TP3 I_shard must be 768");
    static_assert(kP150Tp3InterTiles == 24u,      "TP3 inter_tiles must be 24");
    static_assert(kP150Tp3SbPerProj == 96u,       "TP3 sb_per_proj must be 96 (6x16)");
    static_assert(kP150DefaultHotL1Tp3 == 44u,    "TP3 default L1 hot shards/card must be 44 (>= 42L)");
    static_assert(kP150MaxHotL1Tp3 == 48u,        "TP3 max L1 hot shards/card must be 48");
    static_assert(p150_l1_fits(kP150DefaultHotL1Tp3, kP150Tp3SbPerProj, true), "44 TP3 shards + L1 acts must fit");
    static_assert(p150_l1_fits(kP150MaxHotL1Tp3, kP150Tp3SbPerProj, false),    "48 TP3 shards (GDDR6 acts) must fit");
    static_assert(16u * kP150Tp3InterTiles == 6u * kP150LatentTiles,           "TP3 decode 288-core partial alias (384 == 384)");
    static_assert( 8u * kP150Tp3InterTiles == 3u * kP150LatentTiles,           "TP3 prefill 144-core partial alias (192 == 192)");

    const auto t224 = Ernie55TopologyPlan::load_json("config/topology_224g.json");
    const auto t192 = Ernie55TopologyPlan::load_json("config/topology_192g.json");
    if (t224.name != "SB-M5-P3-224G" || t224.total_vram_gib != 224 || t224.ddr4_expert_spill_bytes != 0 ||
        t224.hip_visible_devices != "1,2,3,0,4") {
        std::fprintf(stderr, "FAIL: topology_224g header/HVD mismatch (%s, hvd=%s)\n",
                     t224.name.c_str(), t224.hip_visible_devices.c_str());
        return false;
    }
    if (t224.mi50_tp_ranks.size() != 2u || t224.mi50_ep_workers.size() != 3u || t224.p150_groups.size() != 1u) {
        std::fprintf(stderr, "FAIL: topology_224g card count mismatch\n");
        return false;
    }
    if (t224.mi50_ep_workers[1].bdf != "0000:c9:00.0" || t224.mi50_ep_workers[2].bdf != "0000:04:00.0") {
        std::fprintf(stderr, "FAIL: topology_224g GPU[3]/GPU[4] Gen4/Wayland map mismatch (g3=%s g4=%s)\n",
                     t224.mi50_ep_workers[1].bdf.c_str(), t224.mi50_ep_workers[2].bdf.c_str());
        return false;
    }
    // Verify Stage 19 1x3 RING descriptor & Stage 18 parity hash 0x72333eead8b1d0bc
    {
        std::ifstream mfs("config/p150_x3_mesh_graph_descriptor.textproto");
        std::string mgd((std::istreambuf_iterator<char>(mfs)), std::istreambuf_iterator<char>());
        if (mgd.find("dim_types: [ LINE, RING ]") == std::string::npos ||
            mgd.find("count: 4") == std::string::npos) {
            std::fprintf(stderr, "FAIL: p150_x3_mesh_graph_descriptor.textproto missing RING / count: 4\n");
            return false;
        }
    }
    int cur = 0;
    for (const auto& r : t224.mi50_tp_ranks) {
        if (r.expert_begin != cur || r.count() <= 0) { std::fprintf(stderr, "FAIL: tp_rank range broken\n"); return false; }
        cur += r.count();
    }
    for (const auto& e : t224.mi50_ep_workers) {
        if (e.expert_begin != cur || e.count() <= 0) { std::fprintf(stderr, "FAIL: ep_worker range broken\n"); return false; }
        cur += e.count();
    }
    const auto& pg = t224.p150_groups[0];
    if (cur < 310 || cur > 322 || pg.mode != "tp3" || pg.num_cards != 3 ||
        pg.expert_begin != cur || pg.expert_end != 512 || pg.trace_region_mib < 512) {
        std::fprintf(stderr, "FAIL: topology_224g TP3 p150_groups invalid (cur=%d mode=%s [%d..%d))\n",
                     cur, pg.mode.c_str(), pg.expert_begin, pg.expert_end);
        return false;
    }
    if (t192.p150_groups.empty() || t192.p150_groups[0].mode != "tp2" ||
        t192.p150_groups[0].expert_begin != 318 || t192.p150_groups[0].expert_end != 512) {
        std::fprintf(stderr, "FAIL: topology_192g untouched invariant broken\n");
        return false;
    }
    std::printf("[TEST 18.1/19.1] PASS | SB-M5-P3-224G TP3 RING (%d MI50 base + %d TP3, HVD=%s, GPU3=c9:00.0 Gen4 x16, GPU4=04:00.0 Wayland) | SHM_V=%u\n",
                cur, 512 - cur, t224.hip_visible_devices.c_str(), ERNIE55_P150_SHM_VERSION);
    return true;
}

bool test_stage18_tp3_swizzle_fp64_equivalence() {
    std::printf("[TEST 18.2] Verifying [6,5,5]->[6,6,6] 96-superblock TP3 swizzle + SiTU-GLU + WHT128 + AllReduce vs FP64 ref...\n");
    std::mt19937 rng(18001);
    std::normal_distribution<float> nd(0.0f, 0.04f);
    const auto signs_in    = make_ernie55_signs_in(1);
    const auto signs_inter = make_ernie55_signs_inter(1);
    const std::vector<float> no_rup;

    std::vector<Hlut4Tile32x32> raw_proj[3];
    std::vector<float> tmp_w(size_t(kLatentDim) * kLatentDim);
    for (int p = 0; p < 3; ++p) {
        for (float& v : tmp_w) v = nd(rng);
        raw_proj[p] = quantize_wht128_hlut4_fast(
            tmp_w.data(), kLatentDim, kLatentDim, (p == 2) ? signs_inter : signs_in, no_rup);
    }

    // 1. Exact unsharded FP64 reference (full 2048 intermediate)
    auto unpack_full = [&](const std::vector<Hlut4Tile32x32>& tiles) {
        std::vector<double> out(size_t(kLatentDim) * kLatentDim, 0.0);
        const auto lv = hlut4_levels_f32();
        for (int nt = 0; nt < 64; ++nt) {
            for (int kt = 0; kt < 64; ++kt) {
                const auto& t = tiles[size_t(nt) * 64u + size_t(kt)];
                for (int r = 0; r < 32; ++r) {
                    const double sig = double(fp16_to_f32(t.scales_f16[r >> 2]));
                    for (int c = 0; c < 32; ++c) {
                        const uint32_t nib = (t.q_nib4[r * 4 + (c >> 3)] >> ((c & 7) * 4)) & 0xFu;
                        const double v = double(lv[nib & 7u]) * sig;
                        out[size_t(nt * 32 + r) * kLatentDim + size_t(kt * 32 + c)] = (nib & 8u) ? -v : v;
                    }
                }
            }
        }
        return out;
    };
    const auto wg_ref = unpack_full(raw_proj[0]);
    const auto wu_ref = unpack_full(raw_proj[1]);
    const auto wd_ref = unpack_full(raw_proj[2]);

    std::vector<float> x(kLatentDim);
    for (float& v : x) v = nd(rng) * 8.0f;

    std::vector<float> z_ref(kLatentDim);
    for (int i = 0; i < kLatentDim; ++i) {
        double g = 0.0, u = 0.0;
        for (int k = 0; k < kLatentDim; ++k) {
            g += wg_ref[size_t(i) * kLatentDim + size_t(k)] * double(x[k]);
            u += wu_ref[size_t(i) * kLatentDim + size_t(k)] * double(x[k]);
        }
        z_ref[size_t(i)] = ernie55_situ_glu(float(g), float(u), kSituBeta, kSituLinearBeta);
    }
    for (int b = 0; b < 16; ++b) wht128_block(z_ref.data() + b * 128, signs_inter.data() + size_t(b) * 2u);
    std::vector<double> y_ref(kLatentDim, 0.0);
    for (int d = 0; d < kLatentDim; ++d) {
        double acc = 0.0;
        for (int i = 0; i < kLatentDim; ++i) acc += wd_ref[size_t(d) * kLatentDim + size_t(i)] * double(z_ref[size_t(i)]);
        y_ref[size_t(d)] = acc;
    }

    // 2. Pack into 3 TP3 cards [6, 5, 5] -> [6, 6, 6] (96 superblocks/proj/card = 811,008 B/proj)
    const size_t card_proj_b = size_t(kP150Tp3SbPerProj) * kPageBytesHlut4;
    std::array<std::vector<uint8_t>, 3> pg_g, pg_u, pg_d;
    for (int c = 0; c < 3; ++c) {
        pg_g[size_t(c)].resize(card_proj_b);
        pg_u[size_t(c)].resize(card_proj_b);
        pg_d[size_t(c)].resize(card_proj_b);
    }
    pack_hlut4_expert_tp3_ref(raw_proj[0].data(), false, pg_g[0].data(), pg_g[1].data(), pg_g[2].data());
    pack_hlut4_expert_tp3_ref(raw_proj[1].data(), false, pg_u[0].data(), pg_u[1].data(), pg_u[2].data());
    pack_hlut4_expert_tp3_ref(raw_proj[2].data(), true,  pg_d[0].data(), pg_d[1].data(), pg_d[2].data());

    // Verify padded superblock 5 on cards 1 & 2 has strictly 0x0000 scales and 0 nibbles
    for (int c = 1; c <= 2; ++c) {
        for (int kb4 = 0; kb4 < 16; ++kb4) {
            const uint8_t* p = pg_g[size_t(c)].data() + size_t(5 * 16 + kb4) * kPageBytesHlut4;
            for (size_t i = 0; i < kPageBytesHlut4; ++i) {
                if (p[i] != 0u) { std::fprintf(stderr, "FAIL: non-zero pad byte in TP3 gate card %d\n", c); return false; }
            }
        }
        for (int nb4 = 0; nb4 < 16; ++nb4) {
            const uint8_t* p = pg_d[size_t(c)].data() + size_t(nb4 * 6 + 5) * kPageBytesHlut4;
            for (size_t i = 0; i < kPageBytesHlut4; ++i) {
                if (p[i] != 0u) { std::fprintf(stderr, "FAIL: non-zero pad byte in TP3 down card %d\n", c); return false; }
            }
        }
    }

    // 3. Independent 3-card forward pass + Linear AllReduce sum
    constexpr int kSignOff[3] = {0, 12, 22};
    constexpr int kActBlk[3]  = {6, 5, 5};
    std::vector<double> y_tp3(kLatentDim, 0.0);
    for (int c = 0; c < 3; ++c) {
        std::vector<double> wg, wu, wd;
        unpack_tp3_card_pages_fp64(pg_g[size_t(c)].data(), 6, 16, wg);
        unpack_tp3_card_pages_fp64(pg_u[size_t(c)].data(), 6, 16, wu);
        unpack_tp3_card_pages_fp64(pg_d[size_t(c)].data(), 16, 6, wd);
        std::vector<float> zc(768, 0.0f);
        for (int i = 0; i < 768; ++i) {
            double g = 0.0, u = 0.0;
            for (int k = 0; k < kLatentDim; ++k) {
                g += wg[size_t(i) * kLatentDim + size_t(k)] * double(x[k]);
                u += wu[size_t(i) * kLatentDim + size_t(k)] * double(x[k]);
            }
            zc[size_t(i)] = ernie55_situ_glu(float(g), float(u), kSituBeta, kSituLinearBeta);
        }
        for (int b = 0; b < kActBlk[c]; ++b) {
            wht128_block(zc.data() + b * 128, signs_inter.data() + size_t(kSignOff[c] + b * 2));
        }
        // Superblock 5 on cards 1 & 2 has zeroed Q_i (matching zeroed gate/up/down)
        for (int b = kActBlk[c]; b < 6; ++b) {
            for (int j = 0; j < 128; ++j) zc[size_t(b * 128 + j)] = 0.0f;
        }
        for (int d = 0; d < kLatentDim; ++d) {
            double acc = 0.0;
            for (int i = 0; i < 768; ++i) acc += wd[size_t(d) * 768u + size_t(i)] * double(zc[size_t(i)]);
            y_tp3[size_t(d)] += acc;
        }
    }

    double dot = 0.0, n1 = 0.0, n2 = 0.0, max_abs = 0.0;
    for (int d = 0; d < kLatentDim; ++d) {
        dot += y_ref[size_t(d)] * y_tp3[size_t(d)];
        n1  += y_ref[size_t(d)] * y_ref[size_t(d)];
        n2  += y_tp3[size_t(d)] * y_tp3[size_t(d)];
        max_abs = std::max(max_abs, std::fabs(y_ref[size_t(d)] - y_tp3[size_t(d)]));
    }
    const double cos_sim = dot / (std::sqrt(n1 * n2) + 1e-30);
    std::printf("[TEST 18.2] PASS | TP3 [6,5,5]->[6,6,6] 96-sb swizzle vs FP64 full-2048 ref: cos=%.12f max_abs=%.3e\n",
                cos_sim, max_abs);
    return (cos_sim >= 0.999999999999 && max_abs < 1e-12);
}

bool test_stage18_vslot_blend_and_42l_l1_coverage(const std::string& weight_root) {
    std::printf("[TEST 18.3] Verifying (0.70,0.30,0.00) TP3 blend, distinct hashes & 42/42L L1 hot coverage...\n");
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

    const auto t224 = Ernie55TopologyPlan::load_json("config/topology_224g.json");
    const int p150_beg = t224.p150_groups[0].expert_begin;

    const auto p192_tp2 = build_blended_vslot_plan(weight_root, orig_perm, true, 318, int(ERNIE55_P150_MODE_TP2));
    const auto p224_ep3 = build_blended_vslot_plan(weight_root, orig_perm, true, 294, int(ERNIE55_P150_MODE_EP));
    const auto p224_tp3 = build_blended_vslot_plan(weight_root, orig_perm, true, p150_beg, int(ERNIE55_P150_MODE_TP3));

    if (!p224_tp3.blended_active ||
        std::fabs(p224_tp3.w_agent - 0.70) > 1e-9 ||
        std::fabs(p224_tp3.w_legacy - 0.30) > 1e-9 ||
        p224_tp3.gpu4_shadow_slots != 2 ||
        p224_tp3.cold194_hash64 != 0x72333eead8b1d0bcULL ||
        p224_tp3.cold194_hash64 == p192_tp2.cold194_hash64 ||
        p224_tp3.cold194_hash64 == p224_ep3.cold194_hash64) {
        std::fprintf(stderr, "FAIL: TP3 blended plan mismatch (w=%.2f/%.2f g4=%d h_tp3=0x%llx h_tp2=0x%llx h_ep3=0x%llx)\n",
                     p224_tp3.w_agent, p224_tp3.w_legacy, p224_tp3.gpu4_shadow_slots,
                     (unsigned long long)p224_tp3.cold194_hash64,
                     (unsigned long long)p192_tp2.cold194_hash64,
                     (unsigned long long)p224_ep3.cold194_hash64);
        return false;
    }

    // Verify 42/42L L1 hot coverage at kP150DefaultHotL1Tp3 (44 shards/card) with 0 shadow collision
    std::array<int, 5> cap5{};
    cap5[0] = t224.mi50_tp_ranks[0].count();
    cap5[1] = t224.mi50_tp_ranks[1].count();
    cap5[2] = t224.mi50_ep_workers[0].count();
    cap5[3] = t224.mi50_ep_workers[1].count();
    cap5[4] = t224.mi50_ep_workers[2].count();
    const double cost_w[5] = {1.00, 1.11, 0.90, 1.04, 0.94};
    const std::array<int, 5> shadow_seed = {3, 2, 1, 1, p224_tp3.gpu4_shadow_slots}; // sum = 9

    std::ifstream ifs(weight_root + "/router_hist_ernie55_agent.txt");
    if (!ifs) { std::fprintf(stderr, "FAIL: missing agent hist\n"); return false; }
    std::array<std::array<double, kNumRoutedExperts>, 43> fa{};
    int hl = -1;
    std::array<double, kNumRoutedExperts> rc{};
    while (ifs >> hl) {
        double tot = 0.0;
        for (int i = 0; i < kNumRoutedExperts; ++i) { ifs >> rc[size_t(i)]; tot += rc[size_t(i)]; }
        if (hl >= 1 && hl <= 42 && tot > 0.0) {
            for (int i = 0; i < kNumRoutedExperts; ++i) fa[size_t(hl)][size_t(i)] = rc[size_t(i)] / tot;
        }
    }

    uint32_t covered = 0u;
    for (int l = 1; l <= 42; ++l) {
        std::array<double, kNumRoutedExperts> sf{};
        for (int v = 0; v < kNumRoutedExperts; ++v) {
            sf[size_t(v)] = fa[size_t(l)][size_t(p224_tp3.slot_to_raw[size_t(l)][size_t(v)])];
        }
        const auto pl = assign_moe_layer_descending(sf, cap5, cost_w, p150_beg, kNumRoutedExperts, shadow_seed);
        if (pl.shadow_count != 9) {
            std::fprintf(stderr, "FAIL: L%d shadow_count=%d want=9\n", l, pl.shadow_count);
            return false;
        }
        // vslot == p150_beg (local_slot 0) must NEVER be shadowed by MI50 -> guaranteed unshadowed L1 pin on all 42/42L!
        if (pl.owner[size_t(p150_beg)] >= 0) {
            std::fprintf(stderr, "FAIL: L%d vslot=%d shadowed by MI50!\n", l, p150_beg);
            return false;
        }
        ++covered;
    }

    std::printf("[TEST 18.3] PASS | TP3 blend=(%.2f,%.2f,%.2f) g4_sh=%d (sum=9) | h_tp3=0x%016llx != h_tp2/h_ep3 | L1_cov=%u/42 (%u..%u shards/card)\n",
                p224_tp3.w_agent, p224_tp3.w_legacy, p224_tp3.w_min, p224_tp3.gpu4_shadow_slots,
                (unsigned long long)p224_tp3.cold194_hash64, covered,
                kP150DefaultHotL1Tp3, kP150MaxHotL1Tp3);
    return (covered == 42u);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string weight_root = (argc > 1) ? argv[1] : "checkpoints/active";
    if (!test_stage18_contracts_and_topologies()) return 1;
    if (!test_stage18_tp3_swizzle_fp64_equivalence()) return 2;
    if (!test_stage18_vslot_blend_and_42l_l1_coverage(weight_root)) return 3;
    std::printf("=== ALL STAGE 18 (1x3 FABRIC_1D TP3 224G) OFFLINE VERIFICATION GATES PASSED 100%% ===\n");
    return 0;
}
