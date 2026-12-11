// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wave-17 Cut W17.2: zero-VRAM online EMA hot-expert shadow promotion (host-side, opt-in).
// Tracks per-layer routing frequency with an EMA and promotes a P150A-resident hot expert into
// the MI50 shadow set when its EMA exceeds the current shadow minimum by `kPromoFactor` for
// `kPromoWindows` consecutive windows. The promoted expert is copied from the persistent
// /dev/shm weight image into the EXISTING shadow slab, so 0 B of new GPU VRAM is requested.

#include "ernie55_config.hpp"

#include <array>
#include <cstdint>

namespace ernie55 {

struct ShadowPromoTracker {
    static constexpr int      kMaxLayers  = kTotalLayersWithEcho;
    static constexpr int      kMaxExperts = kNumRoutedExperts;
    static constexpr double   kPromoFactor  = 4.0;   // hot EMA must exceed shadow min by 4x
    static constexpr int      kPromoWindows = 3;     // consecutive windows before promotion
    static constexpr double   kEmaAlpha     = 0.25;  // EMA smoothing

    bool  enabled = false;
    int   window  = 0;
    std::array<std::array<double, kMaxExperts>, kMaxLayers> ema{};
    std::array<std::array<uint8_t, kMaxExperts>, kMaxLayers> is_shadow{};
    std::array<std::array<uint8_t, kMaxExperts>, kMaxLayers> streak{};
    std::array<std::array<uint8_t, kMaxExperts>, kMaxLayers> promoted{};
    uint64_t promotions = 0;
    uint64_t blocked    = 0;

    explicit ShadowPromoTracker(bool on) : enabled(on) {}

    void set_shadow(int l, int e, bool on) {
        if (l < 0 || l >= kMaxLayers || e < 0 || e >= kMaxExperts) return;
        is_shadow[size_t(l)][size_t(e)] = on ? 1u : 0u;
    }

    // One routing observation (called once per expert hit inside a window).
    void observe(int l, int e) {
        if (!enabled || l < 0 || l >= kMaxLayers || e < 0 || e >= kMaxExperts) return;
        auto& a = ema[size_t(l)][size_t(e)];
        a = (window == 0) ? 1.0 : (kEmaAlpha + (1.0 - kEmaAlpha) * a);
    }

    // Decay every EMA at the end of a window and evaluate the promotion rule.
    void end_window() {
        if (!enabled) return;
        ++window;
        for (int l = 0; l < kMaxLayers; ++l) {
            double smin = 1e300;
            for (int e = 0; e < kMaxExperts; ++e) {
                auto& a = ema[size_t(l)][size_t(e)];
                a *= (1.0 - kEmaAlpha);
                if (is_shadow[size_t(l)][size_t(e)] != 0u && a < smin) smin = a;
            }
            if (smin > 1e299) continue;
            for (int e = 0; e < kMaxExperts; ++e) {
                auto& st = streak[size_t(l)][size_t(e)];
                const double a = ema[size_t(l)][size_t(e)];
                if (is_shadow[size_t(l)][size_t(e)] != 0u || promoted[size_t(l)][size_t(e)] != 0u) { st = 0; continue; }
                if (a >= kPromoFactor * smin) {
                    if (++st >= kPromoWindows) { promoted[size_t(l)][size_t(e)] = 1u; ++promotions; st = 0; }
                } else {
                    st = 0;
                }
            }
        }
    }

    bool take_promotion(int l, int e) {
        if (l < 0 || l >= kMaxLayers || e < 0 || e >= kMaxExperts) return false;
        if (promoted[size_t(l)][size_t(e)] == 0u) return false;
        promoted[size_t(l)][size_t(e)] = 0u;
        return true;
    }
};

}  // namespace ernie55
