// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wave-17 Cut W17.5: compact 2-branch M = 8 speculative verification tree plan.
// M <= 8, so the intra-batch causal mask fits in ONE uint64_t: bit (i * 8 + j) is 1 iff
// query slot i attends to KV slot (pos0 + j). Default mask_8x8 == 0 means "standard linear
// causal", which keeps the linear decode path at zero overhead.
// Each slot i writes its KV to temporary slot pos0 + i; hca_safe_k >= 7 guarantees
// pos0 + 7 <= 126 mod 128, so a tree step NEVER crosses a 128-token HCA compressor boundary.

#include <cstdint>

namespace ernie55 {

struct TreeSpecPlan {
    static constexpr int kMaxSlots = 8;

    int32_t  tok[kMaxSlots]   = {};
    int32_t  pos[kMaxSlots]   = {};
    int8_t   parent[kMaxSlots] = {};
    uint64_t mask_8x8         = 0u;   // 0 => standard linear causal mask
    int      branch_a_len     = 0;
    int      branch_b_off     = 0;
    int      branch_b_len     = 0;
    int      branch_b_root_slot = 0;

    void clear() noexcept {
        for (int i = 0; i < kMaxSlots; ++i) { tok[i] = 0; pos[i] = 0; parent[i] = -1; }
        mask_8x8 = 0u;
        branch_a_len = 0;
        branch_b_off = 0;
        branch_b_len = 0;
        branch_b_root_slot = 0;
    }

    // Standard linear causal mask over M slots (bit i*8+j set iff j <= i).
    static uint64_t linear_causal_mask(int m) noexcept {
        uint64_t msk = 0u;
        for (int i = 0; i < m && i < kMaxSlots; ++i)
            for (int j = 0; j <= i && j < kMaxSlots; ++j) msk |= (1ULL << (i * kMaxSlots + j));
        return msk;
    }

    // 2-branch mask: branch A occupies slots [0 .. branch_a_len), branch B branches at
    // `root` (the branch point slot in [0 .. branch_a_len - 1]) and occupies
    // [branch_b_off .. branch_b_off + branch_b_len). Strictly causal for every root >= 0.
    static uint64_t two_branch_mask(int branch_a_len, int root, int branch_b_off, int branch_b_len) noexcept {
        uint64_t msk = 0u;
        for (int i = 0; i < kMaxSlots; ++i) {
            const bool in_a = (i < branch_a_len);
            const bool in_b = (i >= branch_b_off && i < branch_b_off + branch_b_len);
            if (!in_a && !in_b) continue;
            if (in_a) {
                for (int j = 0; j <= i && j < branch_a_len; ++j) {
                    msk |= (1ULL << (i * kMaxSlots + j));
                }
            } else {
                for (int j = 0; j <= root && j < branch_a_len; ++j) {
                    msk |= (1ULL << (i * kMaxSlots + j));
                }
                for (int j = branch_b_off; j <= i && j < kMaxSlots; ++j) {
                    msk |= (1ULL << (i * kMaxSlots + j));
                }
            }
        }
        return msk;
    }

    // Pack 8 logical depth offsets (pos[i] - pos0 in [0..7]) into one 32-bit scalar kernel arg.
    uint32_t pack_pos_offsets(int32_t pos0, int m) const noexcept {
        uint32_t packed = 0u;
        for (int i = 0; i < m && i < kMaxSlots; ++i) {
            int32_t d = pos[i] - pos0;
            if (d < 0) d = 0;
            if (d > 15) d = 15;
            packed |= (uint32_t(d) << (i * 4));
        }
        return packed;
    }

    bool attends(int i, int j) const noexcept {
        return ((mask_8x8 >> (i * kMaxSlots + j)) & 1ULL) != 0u;
    }
};

}  // namespace ernie55
