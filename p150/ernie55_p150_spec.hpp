// SPDX-License-Identifier: Apache-2.0
#pragma once
// Compile-Checked Tenstorrent Blackhole P150A Hardware Contract for baidu/ERNIE-5.5-Flash (ernie5_5_moe)
// 100% uniform WHT128-HLUT4 (4.125 bpw, 8,448 B/superblock) across ALL experts (0 B CPU DDR4).
// Supports ALL THREE topologies:
//   - 192G (2x P150A FABRIC_1D TP2): I_shard=1024, 128 sb/proj/card, 3.09375 MiB/expert/card (198/L = 25.12 GiB/card)
//   - 224G (3x P150A FABRIC_1D TP3): I_shard=768,   96 sb/proj/card, 2.32031 MiB/expert/card (198/L = 18.84 GiB/card 42L, 20.19 GiB/card 45L)
//   - 224G/240G (3x P150A EP3):      I=2048,       256 sb/proj/card, 6.18750 MiB/expert/card (100/L/card = 25.37 GiB/card)
// Wave-17 Cut W17.1 adds the exact Tensix L1 SRAM budget model (hot-expert pins + L1-resident
// activation/accumulator/control tensors) and the runtime ERNIE55_P150_HOT_SHARDS override
// (TP2 default 33 shards/card = 102.09 MiB/card).

#include "../src/ernie55_config.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace ernie55 {

inline constexpr uint32_t kP150CoresPerCard           = 110u;       // Blackhole P150A active Tensix grid under FABRIC_1D
inline constexpr uint32_t kP150Fabric1DBankBytes      = 1'459'200u; // Live verified main-L1 bank ceiling per core
inline constexpr uint32_t kP150Fabric1DCbGuardPerCore = 204'800u;   // 200 KiB/core TP2 (num_sb_core=2) Circular Buffer guard
inline constexpr uint32_t kP150EpCbGuardPerCore       = 352'256u;   // 344 KiB/core EP3 (num_sb_core=4) Circular Buffer guard (>322.5 KiB actual CBs)
inline constexpr uint64_t kP150Gddr6CapPerCard        = 31ULL * 1024ULL * 1024ULL * 1024ULL;

// Latent MoE geometry: H_lat = 2048, I_moe = 2048
inline constexpr uint32_t kP150LatentK                = uint32_t(kLatentDim);         // 2048
inline constexpr uint32_t kP150LatentTiles            = kP150LatentK / 32u;           // 64
inline constexpr uint32_t kP150Tp2InterShard          = uint32_t(kMoeInterSize / 2);  // 1024
inline constexpr uint32_t kP150Tp2InterTiles          = kP150Tp2InterShard / 32u;     // 32
inline constexpr uint32_t kP150Tp3InterShard          = 768u;                         // 6 x 128 WHT128 blocks ([6,5,5] zero-padded to [6,6,6])
inline constexpr uint32_t kP150Tp3InterTiles          = kP150Tp3InterShard / 32u;     // 24
inline constexpr uint32_t kP150EpInterFull            = uint32_t(kMoeInterSize);      // 2048
inline constexpr uint32_t kP150EpInterTiles           = kP150EpInterFull / 32u;       // 64

inline constexpr uint32_t kP150Tp2SbPerProj           = (kP150Tp2InterShard / 128u) * (kP150LatentK / 128u);  // 8 * 16 = 128
inline constexpr uint32_t kP150Tp3SbPerProj           = (kP150Tp3InterShard / 128u) * (kP150LatentK / 128u);  // 6 * 16 = 96
inline constexpr uint32_t kP150EpSbPerProj            = (kP150EpInterFull / 128u)   * (kP150LatentK / 128u);  // 16 * 16 = 256
static_assert(kP150Tp2SbPerProj == 128u, "ERNIE-5.5 TP2 projection must be 128 superblocks (8x16)");
static_assert(kP150Tp3SbPerProj ==  96u, "ERNIE-5.5 TP3 projection must be 96 superblocks (6x16)");
static_assert(kP150EpSbPerProj  == 256u, "ERNIE-5.5 EP projection must be 256 superblocks (16x16)");

inline constexpr uint64_t kP150Hlut4Tp2CardExpBytes   = 3ULL * kP150Tp2SbPerProj * kHlut4SuperBytes;  // 3,244,032 B (3.09375 MiB)
inline constexpr uint64_t kP150Hlut4Tp3CardExpBytes   = 3ULL * kP150Tp3SbPerProj * kHlut4SuperBytes;  // 2,433,024 B (2.3203125 MiB)
inline constexpr uint64_t kP150Hlut4EpCardExpBytes    = 3ULL * kP150EpSbPerProj  * kHlut4SuperBytes;  // 6,488,064 B (6.18750 MiB)
static_assert(kP150Hlut4Tp2CardExpBytes == kHlut4ExpertBytes / 2ULL, "TP2 card bytes must be exact half of expert bytes");
static_assert(kP150Hlut4Tp3CardExpBytes == (kHlut4ExpertBytes * 3ULL) / 8ULL, "TP3 card bytes must be exact 6/16 of expert bytes");
static_assert(kP150Hlut4EpCardExpBytes  == kHlut4ExpertBytes,        "EP card bytes must equal full expert bytes");

// Compile-time GDDR6 fit checks for 192G TP2, 224G TP3 (45L x 198), and 224G/240G EP3 (42L x 100)
static_assert(uint64_t(kNumMoeLayers) * 198ULL * kP150Hlut4Tp2CardExpBytes <= kP150Gddr6CapPerCard,
              "192G TP2: 42 x 198 WHT128-HLUT4 experts (25.12 GiB/card) must fit 31 GiB P150A GDDR6");
static_assert(uint64_t(kNumMoeTotalWithDspark) * 198ULL * kP150Hlut4Tp3CardExpBytes <= kP150Gddr6CapPerCard,
              "224G TP3: 45 x 198 WHT128-HLUT4 experts (20.19 GiB/card) must fit 31 GiB P150A GDDR6");
static_assert(uint64_t(kNumMoeLayers) * 100ULL * kP150Hlut4EpCardExpBytes <= kP150Gddr6CapPerCard,
              "224G/240G EP3: 42 x 100 WHT128-HLUT4 experts (25.37 GiB/card) must fit 31 GiB P150A GDDR6");

// Exact Tensix L1 SRAM Hot-Expert Pinning Capacity per card (across 110 active cores)
inline constexpr size_t p150_l1_per_bank_bytes(uint32_t hot_shards, uint32_t sb_per_proj) noexcept {
    const size_t pages = size_t(hot_shards) * size_t(sb_per_proj);
    const size_t per_core_pages = (pages + kP150CoresPerCard - 1u) / kP150CoresPerCard;
    // Runtime L1 overhead + CB guard 200 KiB/core + 3 projections (gate/up/down)
    return 32'768u + kP150Fabric1DCbGuardPerCore + 3u * per_core_pages * size_t(kHlut4SuperBytes);
}

// ============================================================================
// Wave-17 Cut W17.1: Runtime-Configurable Hot-Expert Pinning
// ============================================================================
// TP2 default drops 41 -> 33 shards/card (126.84 -> 102.09 MiB/card) so the freed
// 24.75 MiB/card can host the L1-resident activation/accumulator/control tensors.
// ERNIE55_P150_HOT_SHARDS overrides the pin count at runtime (clamped to [2, max]).
inline constexpr uint32_t kP150DefaultHotL1Tp2 = 33u;  // 33 * 3.094 MiB = 102.09 MiB/card (204.2 MiB across 2x P150A)
inline constexpr uint32_t kP150MaxHotL1Tp2     = 41u;  // legacy ceiling (126.84 MiB/card, no L1 activations)
inline constexpr uint32_t kP150MinHotL1Tp2     = 2u;
inline constexpr uint32_t kP150DefaultHotL1Tp3 = 44u;  // 44 * 2.320 MiB = 102.09 MiB/card (306.3 MiB across 3x P150A, 42/42 layers!)
inline constexpr uint32_t kP150MaxHotL1Tp3     = 48u;  // 48 * 2.320 MiB = 111.38 MiB/card (334.1 MiB across 3x P150A, GDDR6 acts)
inline constexpr uint32_t kP150MinHotL1Tp3     = 2u;
inline constexpr uint32_t kP150DefaultHotL1Ep  = 17u;  // 17 * 6.188 MiB = 105.19 MiB/card (315.6 MiB / 51 full experts across 3x P150A)
inline constexpr uint32_t kP150MaxHotL1Ep      = 18u;
inline constexpr uint32_t kP150MinHotL1Ep      = 2u;

inline uint32_t p150_hot_shards_from_env(uint32_t default_shards, uint32_t max_shards) noexcept {
    uint32_t shards = (default_shards >= kP150MinHotL1Tp2) ? default_shards : kP150MinHotL1Tp2;
    if (const char* ev = std::getenv("ERNIE55_P150_HOT_SHARDS")) {
        const long parsed = std::strtol(ev, nullptr, 10);
        if (parsed >= long(kP150MinHotL1Tp2) && parsed <= long(max_shards)) shards = uint32_t(parsed);
    }
    if (shards > max_shards) shards = max_shards;
    return shards;
}

// ============================================================================
// Wave-17 Cut W17.1: Exact L1-Resident Tensor Byte Model (per card, 110 cores)
// ============================================================================
// Prefill / decode activation + accumulator tensors placed directly in Tensix L1 SRAM:
inline constexpr uint64_t kP150L1XrmDstBytes        = 8ULL << 20;    // x_rm_dst_      [2048, 2048] BF16   = 8.00 MiB
inline constexpr uint64_t kP150L1YAccumF32Bytes     = 16ULL << 20;   // y_accum_f32_   [2048, 2048] FP32   = 16.00 MiB
// Metadata / control / decode tensors (slot_meta_dst_, l1_lut_, slot_ids_, x_decode_,
// weights_decode64_, combined_f32_, dummy_hot_):
inline constexpr uint64_t kP150L1SlotMetaBytes      = 163'840ULL;    // [1, 1, 640, 64] UINT32 ROW_MAJOR
inline constexpr uint64_t kP150L1LutBytes           = 23'552ULL;     // [1, 46, 256] UINT16 ROW_MAJOR
inline constexpr uint64_t kP150L1SlotIdsBytes       = 1'344ULL;      // [1, 1, 1, 672] UINT16 (640 ids + 64 B ldesc)
inline constexpr uint64_t kP150L1XDecodeBytes       = 131'072ULL;    // [1, 1, 32, 2048] BF16 TILE
inline constexpr uint64_t kP150L1WeightsDecodeBytes = 262'144ULL;    // [1, 64, 32, 32] FP32 TILE
inline constexpr uint64_t kP150L1CombinedBytes      = 262'144ULL;    // [1, 1, 32, 2048] FP32 TILE
inline constexpr uint64_t kP150L1DummyHotBytes      = 8'448ULL;      // [1, 1, 2112] UINT32 ROW_MAJOR
// The K-split partial reduction itself needs no L1 arena: ksplit_combine_compute keeps the
// ks = 0..k_splits-1 partials in the FP32 Dest register file (add_binary_tile) and applies the
// router weight in place, so the reduction, the exact SiTU-GLU(4.0, 25.0) and the WHT128
// butterfly all stay on-chip in L1/Dest for decode (M = 1..8) and micro-batches.
inline constexpr uint64_t kP150L1RuntimeOverhead    = 32'768ULL;    // per-core runtime L1 overhead
inline constexpr uint64_t kP150L1AlignBytes         = 32ULL;         // per-core allocation granularity

inline constexpr uint64_t p150_l1_control_bytes() noexcept {
    return kP150L1SlotMetaBytes + kP150L1LutBytes + kP150L1SlotIdsBytes + kP150L1XDecodeBytes +
           kP150L1WeightsDecodeBytes + kP150L1CombinedBytes + kP150L1DummyHotBytes;
}

inline constexpr uint64_t p150_l1_activation_bytes() noexcept {
    return kP150L1XrmDstBytes + kP150L1YAccumF32Bytes;
}

inline constexpr uint64_t p150_l1_align_up(uint64_t value, uint64_t align) noexcept {
    return (value + align - 1ULL) / align * align;
}

// Exact per-core L1 bytes for a given hot-pin count, including the 200 KiB CB guard and the
// per-core runtime overhead. `l1_activations` adds x_rm_dst_ + y_accum_f32_.
inline constexpr uint64_t p150_l1_per_core_bytes(uint32_t hot_shards, uint32_t sb_per_proj, bool l1_activations) noexcept {
    const uint64_t hot = 3ULL * uint64_t(hot_shards) * uint64_t(sb_per_proj) * uint64_t(kHlut4SuperBytes);
    const uint64_t total = hot + p150_l1_control_bytes() + (l1_activations ? p150_l1_activation_bytes() : 0ULL);
    const uint64_t per_core = p150_l1_align_up(
        (total + uint64_t(kP150CoresPerCard) - 1ULL) / uint64_t(kP150CoresPerCard), kP150L1AlignBytes);
    const uint64_t cb_guard = (sb_per_proj == kP150EpSbPerProj) ? uint64_t(kP150EpCbGuardPerCore) : uint64_t(kP150Fabric1DCbGuardPerCore);
    return per_core + cb_guard + kP150L1RuntimeOverhead;
}

inline constexpr uint64_t p150_l1_card_bytes(uint32_t hot_shards, uint32_t sb_per_proj, bool l1_activations) noexcept {
    return uint64_t(kP150CoresPerCard) * p150_l1_per_core_bytes(hot_shards, sb_per_proj, l1_activations);
}

inline constexpr bool p150_l1_fits(uint32_t hot_shards, uint32_t sb_per_proj, bool l1_activations) noexcept {
    return p150_l1_per_core_bytes(hot_shards, sb_per_proj, l1_activations) <= uint64_t(kP150Fabric1DBankBytes);
}

// Exact Bank-0 worst-case page-rounded L1 footprint (TT-Metalium stripes whole pages round-robin
// across 110 banks starting at Bank 0, so Bank 0 receives ceil(N_pages / 110) * page_bytes per tensor).
inline constexpr uint64_t p150_l1_bank0_tensor_bytes(uint64_t n_pages, uint64_t page_bytes) noexcept {
    return ((n_pages + uint64_t(kP150CoresPerCard) - 1ULL) / uint64_t(kP150CoresPerCard)) * page_bytes;
}

inline constexpr uint64_t p150_l1_bank0_bytes(uint32_t hot_shards, uint32_t sb_per_proj, bool l1_activations) noexcept {
    const uint64_t hot_bank0 = 3ULL * p150_l1_bank0_tensor_bytes(uint64_t(hot_shards) * uint64_t(sb_per_proj), uint64_t(kHlut4SuperBytes));
    const uint64_t ctrl_bank0 =
        p150_l1_bank0_tensor_bytes(640ULL, 256ULL) +                       // slot_meta_dst_
        p150_l1_bank0_tensor_bytes(uint64_t(kTotalLayersWithEcho), 512ULL) + // l1_lut_
        p150_l1_bank0_tensor_bytes(1ULL, 1344ULL) +                        // slot_ids_
        p150_l1_bank0_tensor_bytes(64ULL, 2048ULL) +                       // x_decode_
        p150_l1_bank0_tensor_bytes(64ULL, 4096ULL) +                       // weights_decode64_
        p150_l1_bank0_tensor_bytes(64ULL, 4096ULL) +                       // combined_f32_
        p150_l1_bank0_tensor_bytes(1ULL, uint64_t(kHlut4SuperBytes));      // dummy_hot_
    const uint64_t act_bank0 = l1_activations
        ? (p150_l1_bank0_tensor_bytes(4096ULL, 2048ULL) +                  // x_rm_dst_ (38 * 2048 = 77,824 B)
           p150_l1_bank0_tensor_bytes(4096ULL, 4096ULL))                   // y_accum_f32_ (38 * 4096 = 155,648 B)
        : 0ULL;
    return hot_bank0 + ctrl_bank0 + act_bank0 + uint64_t(kP150Fabric1DCbGuardPerCore) + kP150L1RuntimeOverhead;
}

// Hot-pin arena bytes for one card (3 projections x sb_per_proj superblocks x 8,448 B).
inline constexpr uint64_t p150_l1_hot_arena_bytes(uint32_t hot_shards, uint32_t sb_per_proj) noexcept {
    return 3ULL * uint64_t(hot_shards) * uint64_t(sb_per_proj) * uint64_t(kHlut4SuperBytes);
}

static_assert(p150_l1_bank0_bytes(32u, kP150Tp2SbPerProj, true) <= kP150Fabric1DBankBytes,
              "W17.1 Bank-0 worst-case page rounding must fit 1,459,200 B at 32 TP2 shards + L1 activations + 200 KiB CB guard");

static_assert(p150_l1_fits(kP150MaxHotL1Tp2, kP150Tp2SbPerProj, false),
              "41 hot HLUT4 TP2 shards/card must fit 1,459,200 B FABRIC_1D L1 bank with 200 KiB CB guard");
static_assert(p150_l1_fits(kP150DefaultHotL1Tp2, kP150Tp2SbPerProj, true),
              "33 hot HLUT4 TP2 shards/card + L1 activations must fit 1,459,200 B with 200 KiB CB guard");
static_assert(p150_l1_fits(kP150DefaultHotL1Tp3, kP150Tp3SbPerProj, true),
              "44 hot HLUT4 TP3 shards/card (42/42L) + L1 activations must fit 1,459,200 B with 200 KiB CB guard");
static_assert(p150_l1_fits(kP150MaxHotL1Tp3, kP150Tp3SbPerProj, false),
              "48 hot HLUT4 TP3 shards/card must fit 1,459,200 B FABRIC_1D L1 bank with 200 KiB CB guard");
static_assert(p150_l1_bank0_bytes(43u, kP150Tp3SbPerProj, true) <= kP150Fabric1DBankBytes,
              "Stage 18 TP3 Bank-0 worst-case page rounding must fit 1,459,200 B at >=43 TP3 shards (>=42/42L) + L1 activations");
static_assert(!p150_l1_fits(kP150MaxHotL1Tp2, kP150Tp2SbPerProj, true),
              "41 hot TP2 shards cannot coexist with L1-resident activations (must fall back to GDDR6)");
static_assert(p150_l1_fits(kP150MaxHotL1Ep, kP150EpSbPerProj, false),
              "18 hot HLUT4 EP shards/card must fit 1,459,200 B L1 bank with 344 KiB EP CB guard");
static_assert(!p150_l1_fits(kP150MaxHotL1Ep, kP150EpSbPerProj, true),
              "18 hot EP shards cannot coexist with L1-resident activations (must fall back to GDDR6)");
static_assert(p150_l1_per_core_bytes(kP150DefaultHotL1Tp2, kP150Tp2SbPerProj, true) < kP150Fabric1DBankBytes,
              "W17.1 TP2 default L1 budget must keep a strictly positive per-core headroom");
static_assert(p150_l1_card_bytes(kP150DefaultHotL1Tp2, kP150Tp2SbPerProj, true) < uint64_t(kP150CoresPerCard) * kP150Fabric1DBankBytes,
              "W17.1 TP2 default L1 budget must stay below the aggregate 110-core L1 bank");

}  // namespace ernie55
