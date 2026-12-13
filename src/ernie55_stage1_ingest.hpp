// SPDX-License-Identifier: Apache-2.0
// Classic include guard (never #pragma once)
#ifndef ERNIE55_STAGE1_INGEST_HPP_INCLUDED
#define ERNIE55_STAGE1_INGEST_HPP_INCLUDED
// Stage 15 (`v1.9.5-stage15-kolmogorov-dumitrescu`) / Stage 1B integration shim.
//
// Wraps BOTH pre-prefill ingest engines behind one thread-safe, reusable-buffer
// facade for the `:8052` HTTP frontend:
//
//   * `kd_canonical` (DEFAULT): `stage1_kd_canonical::
//     CanonicalKolmogorovDumitrescuIngestor`
//     (tools/stage15/stage1_kd_canonical_file_ingest.cpp) — Kolmogorov (1974)
//     cylinder-slab alignment + Dumitrescu/Popeea/Jora (1998) online rank-revealing
//     QR subspace with a Mirsky numerical-rank cutoff `eps_mirsky` and Kolmogorov's
//     Maximal Inequality envelope `maximal_envelope`, folding only inside the
//     certified subspace while preserving 100% of Sufficient-Partition anchors.
//   * `lam_static` (LEGACY): `stage1_ingest::StreamingKolmogorovIngestor`
//     (tools/stage15/stage1_kolmogorov_omp_mmap_ingest.cpp) — static-LAM
//     WHT128 delta-ball + rank-4 OMP covering.
//
//   * Zero per-request hot-path heap churn: the engines are function-local
//     statics and the destination arena is a `unique_ptr<char[]>` that is only
//     (re)allocated when a strictly larger request arrives. The caller's
//     `std::string` output keeps its capacity across requests (`assign`).
//   * L00 warm slab registration from `.kvblk` digests for BOTH engines.
//   * JSON telemetry receipt (`JsonValue`) for `POST /v1/ingest/mmap`, including
//     `eps_mirsky`, `maximal_envelope`, `numerical_rank_r`,
//     `subspace_cond_kappa2`, `qr_orthogonality_backward_err`,
//     `glivenko_mean_abs_innovation`, `maximal_partial_sum_sup` and
//     `anchor_lines_preserved`.
//
// Fail-closed contract: the L00 manifest is only ever a *prefilter*. A hit is
// confirmed by `KvBlockKey` equality inside
// `Ernie55BlockKvCache::restore_longest_prefix()`, so a false positive costs one
// re-prefill and can never corrupt a cached prefix.
//
// Prefix-stability argument (Objective 3 of Turn 1, still binding):
//   Let S_t = (A_t, M_t, L_t) be the ingestor state after turn t. Turn t+1 is
//   evaluated STRICTLY on the newly appended payload delta_{t+1}:
//       O_{t+1} = I(delta_{t+1}; S_t),   S_{t+1} = S_t (+) O_{t+1}
//   with (+) append-only. The emitted stream O_1..O_t is never recomputed, hence
//   bit-identical across turns; because `step_kv_block_hash()` chains
//   (h_lo, h_hi) over tokens [0, 2048*(blk_idx+1)), every `KvBlockKey` is
//   unchanged and `restore_longest_prefix()` resolves the same warm blocks:
//   0 invalidated `.kvblk` positions. L1 runs BEFORE L0 so the state update is a
//   function of the emitted stream alone (Radon-Nikodym conditioning field
//   invariant).
//
// The Stage 1 kernels are pulled in as translation units (neither defines `main`
// unless its SELFTEST / CLI macro is set). When a tool file is not on the include
// path the shim degrades to a no-op so `make` keeps building.

#include "ernie55_json.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#if defined(__has_include)
#if __has_include("stage1_kd_canonical_file_ingest.cpp")
#include "stage1_kd_canonical_file_ingest.cpp"
#define ERNIE55_STAGE1_KD_AVAILABLE 1
#endif
#if __has_include("stage1_kolmogorov_omp_mmap_ingest.cpp")
#include "stage1_kolmogorov_omp_mmap_ingest.cpp"
#define ERNIE55_STAGE1_LAM_AVAILABLE 1
#endif
#endif

#ifndef ERNIE55_STAGE1_KD_AVAILABLE
#define ERNIE55_STAGE1_KD_AVAILABLE 0
#endif
#ifndef ERNIE55_STAGE1_LAM_AVAILABLE
#define ERNIE55_STAGE1_LAM_AVAILABLE 0
#endif
#define ERNIE55_STAGE1_INGEST_AVAILABLE \
    ((ERNIE55_STAGE1_KD_AVAILABLE != 0) || (ERNIE55_STAGE1_LAM_AVAILABLE != 0))

#if ERNIE55_STAGE1_INGEST_AVAILABLE
#include <sys/stat.h>
#include <unistd.h>
#include <limits.h>
#endif

namespace ernie55 {
namespace stage1_wrap {

inline constexpr float    kDefaultDelta        = 0.28f;   // `--kolm-delta` default (LAM)
inline constexpr float    kMinDelta            = 0.02f;
inline constexpr float    kMaxDelta            = 0.95f;
inline constexpr double   kDefaultEpsMirsky    = 0.62;    // KD Mirsky numerical-rank cutoff
inline constexpr double   kDefaultMaximalEnv   = 1.35;    // KD Kolmogorov maximal envelope
inline constexpr double   kMinEpsMirsky        = 0.05;
inline constexpr double   kMaxEpsMirsky        = 0.95;
inline constexpr double   kMinMaximalEnv       = 0.10;
inline constexpr double   kMaxMaximalEnv       = 8.00;
inline constexpr std::size_t kMinPreIngestBytes = 64U * 1024U;      // 64 KiB opt-in threshold
inline constexpr std::size_t kMinSegmentIngestBytes = 4U * 1024U;   // per-message floor once armed
inline constexpr std::size_t kMaxRequestBytes   = 512U * 1024U * 1024U;  // 512 MiB hard cap
inline constexpr std::size_t kArenaSlackBytes   = 64U * 1024U;      // stub expansion slack

// Engine selection: `kd_canonical` is the default, `lam_static` the legacy path.
enum class Stage1Engine : std::uint8_t { kKdCanonical = 0, kLamStatic = 1 };

[[nodiscard]] inline const char* engine_name(Stage1Engine e) noexcept {
    return (e == Stage1Engine::kLamStatic) ? "lam_static" : "kd_canonical";
}

[[nodiscard]] inline bool parse_engine(const std::string& s, Stage1Engine& out) noexcept {
    if (s == "kd_canonical") { out = Stage1Engine::kKdCanonical; return true; }
    if (s == "lam_static")   { out = Stage1Engine::kLamStatic;   return true; }
    return false;
}

[[nodiscard]] inline float clamp_delta(float d) noexcept {
    if (!(d == d)) { return kDefaultDelta; }                 // NaN
    if (d < kMinDelta) { return kMinDelta; }
    if (d > kMaxDelta) { return kMaxDelta; }
    return d;
}

[[nodiscard]] inline double clamp_eps(double d) noexcept {
    if (!(d == d)) { return kDefaultEpsMirsky; }             // NaN
    if (d < kMinEpsMirsky) { return kMinEpsMirsky; }
    if (d > kMaxEpsMirsky) { return kMaxEpsMirsky; }
    return d;
}

[[nodiscard]] inline double clamp_maximal(double d) noexcept {
    if (!(d == d)) { return kDefaultMaximalEnv; }            // NaN
    if (d < kMinMaximalEnv) { return kMinMaximalEnv; }
    if (d > kMaxMaximalEnv) { return kMaxMaximalEnv; }
    return d;
}

struct Stage1IngestTelemetry {
    // ---- common ----
    std::size_t input_bytes          = 0U;
    std::size_t output_bytes         = 0U;
    std::size_t slabs_probed         = 0U;
    std::size_t kvblk_slab_hits      = 0U;
    std::size_t lines_dropped_l0     = 0U;
    std::size_t snap_newline         = 0U;
    std::size_t snap_utf8            = 0U;
    double      elapsed_ms           = 0.0;
    double      scan_mb_s            = 0.0;
    double      prune_pct            = 0.0;
    bool        utf8_valid           = true;
    Stage1Engine engine              = Stage1Engine::kKdCanonical;
    double      eps_mirsky           = kDefaultEpsMirsky;
    double      maximal_envelope     = kDefaultMaximalEnv;
    // ---- LAM static engine ----
    std::size_t windows_total        = 0U;
    std::size_t windows_retained     = 0U;
    std::size_t windows_ball_dropped = 0U;
    std::size_t windows_omp_dropped  = 0U;
    float       max_realized_delta   = 0.0f;
    float       delta_bound          = 0.0f;
    // ---- KD canonical engine ----
    std::size_t windows_verbatim_rank    = 0U;
    std::size_t windows_verbatim_maximal = 0U;
    std::size_t windows_skeleton_folded  = 0U;
    std::size_t anchor_lines_preserved     = 0U;
    std::size_t numerical_rank_r           = 0U;
    double      subspace_cond_kappa2       = 1.0;
    double      qr_orthogonality_backward_err = 0.0;
    double      glivenko_mean_abs_innovation  = 0.0;
    double      maximal_partial_sum_sup       = 0.0;
    double      maximal_envelope_bound        = 0.0;
    double      max_folded_residual           = 0.0;
    // ---- cumulative session counters ----
    std::uint64_t requests           = 0U;
    std::uint64_t cum_input_bytes    = 0U;
    std::uint64_t cum_output_bytes   = 0U;
    std::uint64_t cum_slab_hits      = 0U;
    std::uint64_t cum_lines_dropped  = 0U;
};

[[nodiscard]] inline JsonValue telemetry_to_json(const Stage1IngestTelemetry& t) {
    JsonValue o = JsonValue::make_object();
    o.set("engine",               JsonValue::make_string(engine_name(t.engine)));
    o.set("eps_mirsky",           JsonValue::make_double(t.eps_mirsky));
    o.set("maximal_envelope",     JsonValue::make_double(t.maximal_envelope));
    o.set("input_bytes",          JsonValue::make_int(int64_t(t.input_bytes)));
    o.set("output_bytes",         JsonValue::make_int(int64_t(t.output_bytes)));
    o.set("prune_pct",            JsonValue::make_double(t.prune_pct));
    o.set("slabs_probed",         JsonValue::make_int(int64_t(t.slabs_probed)));
    o.set("kvblk_slab_hits",      JsonValue::make_int(int64_t(t.kvblk_slab_hits)));
    o.set("lines_dropped_l0",     JsonValue::make_int(int64_t(t.lines_dropped_l0)));
    o.set("snap_newline",         JsonValue::make_int(int64_t(t.snap_newline)));
    o.set("snap_utf8",            JsonValue::make_int(int64_t(t.snap_utf8)));
    o.set("elapsed_ms",           JsonValue::make_double(t.elapsed_ms));
    o.set("scan_mb_s",            JsonValue::make_double(t.scan_mb_s));
    o.set("utf8_valid",           JsonValue::make_bool(t.utf8_valid));
    // LAM static receipt
    o.set("windows_total",        JsonValue::make_int(int64_t(t.windows_total)));
    o.set("windows_retained",     JsonValue::make_int(int64_t(t.windows_retained)));
    o.set("windows_ball_dropped", JsonValue::make_int(int64_t(t.windows_ball_dropped)));
    o.set("windows_omp_dropped",  JsonValue::make_int(int64_t(t.windows_omp_dropped)));
    o.set("max_realized_delta",   JsonValue::make_double(double(t.max_realized_delta)));
    o.set("delta",                JsonValue::make_double(double(t.delta_bound)));
    // KD canonical receipt
    o.set("windows_verbatim_rank",    JsonValue::make_int(int64_t(t.windows_verbatim_rank)));
    o.set("windows_verbatim_maximal", JsonValue::make_int(int64_t(t.windows_verbatim_maximal)));
    o.set("windows_skeleton_folded",  JsonValue::make_int(int64_t(t.windows_skeleton_folded)));
    o.set("anchor_lines_preserved",   JsonValue::make_int(int64_t(t.anchor_lines_preserved)));
    o.set("numerical_rank_r",         JsonValue::make_int(int64_t(t.numerical_rank_r)));
    o.set("subspace_cond_kappa2",     JsonValue::make_double(t.subspace_cond_kappa2));
    o.set("qr_orthogonality_backward_err", JsonValue::make_double(t.qr_orthogonality_backward_err));
    o.set("glivenko_mean_abs_innovation",  JsonValue::make_double(t.glivenko_mean_abs_innovation));
    o.set("maximal_partial_sum_sup",  JsonValue::make_double(t.maximal_partial_sum_sup));
    o.set("maximal_envelope_bound",   JsonValue::make_double(t.maximal_envelope_bound));
    o.set("max_folded_residual",      JsonValue::make_double(t.max_folded_residual));
    // cumulative
    o.set("requests",             JsonValue::make_int(int64_t(t.requests)));
    o.set("cum_input_bytes",      JsonValue::make_int(int64_t(t.cum_input_bytes)));
    o.set("cum_output_bytes",     JsonValue::make_int(int64_t(t.cum_output_bytes)));
    o.set("cum_slab_hits",        JsonValue::make_int(int64_t(t.cum_slab_hits)));
    o.set("cum_lines_dropped",    JsonValue::make_int(int64_t(t.cum_lines_dropped)));
    return o;
}

class Stage1Ingest {
public:
    explicit Stage1Ingest(float default_delta = kDefaultDelta)
        : delta_(clamp_delta(default_delta)) {}

    Stage1Ingest(const Stage1Ingest&) = delete;
    Stage1Ingest& operator=(const Stage1Ingest&) = delete;

    void set_delta(float d) noexcept { delta_ = clamp_delta(d); }
    [[nodiscard]] float delta() const noexcept { return delta_; }
    void set_eps_mirsky(double d) noexcept { eps_ = clamp_eps(d); }
    [[nodiscard]] double eps_mirsky() const noexcept { return eps_; }
    void set_maximal_envelope(double d) noexcept { env_ = clamp_maximal(d); }
    [[nodiscard]] double maximal_envelope() const noexcept { return env_; }
    void set_engine(Stage1Engine e) noexcept { engine_ = e; }
    [[nodiscard]] Stage1Engine engine() const noexcept { return engine_; }

    void reset() {
#if ERNIE55_STAGE1_INGEST_AVAILABLE
        std::lock_guard<std::mutex> lk(mtx_);
#if ERNIE55_STAGE1_KD_AVAILABLE
        kd_.reset_all();
#endif
#if ERNIE55_STAGE1_LAM_AVAILABLE
        lam_.reset();
#endif
        last_ = Stage1IngestTelemetry{};
#endif
    }

    void reset_subspace_keep_warm_slabs() {
#if ERNIE55_STAGE1_INGEST_AVAILABLE
        std::lock_guard<std::mutex> lk(mtx_);
#if ERNIE55_STAGE1_KD_AVAILABLE
        kd_.reset_session_subspace();
#endif
#if ERNIE55_STAGE1_LAM_AVAILABLE
        lam_.num_atoms = 0U;
        std::memset(lam_.line_hashes, 0, sizeof(lam_.line_hashes));
        std::memset(lam_.band_counts, 0, sizeof(lam_.band_counts));
#endif
#endif
    }

    // In-memory buffer -> compacted buffer. Reuses the arena and `out` capacity.
    bool process(const char* data, std::size_t len, std::string& out,
                 Stage1IngestTelemetry& tel) {
#if ERNIE55_STAGE1_INGEST_AVAILABLE
        std::lock_guard<std::mutex> lk(mtx_);
        tel = Stage1IngestTelemetry{};
        tel.engine = engine_;
        tel.eps_mirsky = eps_;
        tel.maximal_envelope = env_;
        tel.delta_bound = delta_;
        if (data == nullptr || len == 0U) {
            out.clear();
            last_ = tel;
            return true;
        }
        if (len > kMaxRequestBytes) {
            return false;
        }
        // Canonical mode can emit one header line per folded window: keep 1/8 slack.
        if (!ensure_arena(len + (len / 8U) + kArenaSlackBytes)) {
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        bool ok = false;
#if ERNIE55_STAGE1_KD_AVAILABLE
        if (engine_ == Stage1Engine::kKdCanonical) {
            stage1_kd_canonical::KdCanonicalTelemetry raw{};
            ok = kd_.ingest_buffer(data, len, arena_.get(), arena_cap_,
                                   eps_, env_, raw);
            if (ok) {
                tel.slabs_probed            = raw.slabs_probed;
                tel.kvblk_slab_hits         = raw.kvblk_slab_hits;
                tel.lines_dropped_l0        = raw.lines_dropped_l0;
                tel.snap_newline            = raw.snap_newline;
                tel.snap_utf8               = raw.snap_utf8;
                tel.windows_total           = raw.windows_total;
                tel.windows_verbatim_rank   = raw.windows_verbatim_rank;
                tel.windows_verbatim_maximal= raw.windows_verbatim_maximal;
                tel.windows_skeleton_folded = raw.windows_skeleton_folded;
                tel.anchor_lines_preserved  = raw.anchor_lines_preserved;
                tel.numerical_rank_r        = raw.numerical_rank_r;
                tel.subspace_cond_kappa2    = raw.subspace_cond_kappa2;
                tel.qr_orthogonality_backward_err = raw.qr_orthogonality_backward_err;
                tel.glivenko_mean_abs_innovation  = raw.glivenko_mean_abs_innovation;
                tel.maximal_partial_sum_sup = raw.maximal_partial_sum_sup;
                tel.maximal_envelope_bound  = raw.maximal_envelope_bound;
                tel.max_folded_residual     = raw.max_folded_residual;
                tel.output_bytes            = raw.output_bytes;
                tel.utf8_valid              = raw.utf8_valid;
            }
        } else
#endif
#if ERNIE55_STAGE1_LAM_AVAILABLE
        {
            stage1_ingest::IngestTelemetry raw{};
            raw = lam_.process_buffer_to_sink(data, len, arena_.get(), arena_cap_, delta_);
            ok = true;
            tel.slabs_probed            = raw.slabs_probed;
            tel.kvblk_slab_hits         = raw.kvblk_slab_hits;
            tel.lines_dropped_l0        = raw.lines_dropped_l0;
            tel.snap_newline            = raw.snap_newline;
            tel.snap_utf8               = raw.snap_utf8;
            tel.windows_total           = raw.windows_total;
            tel.windows_retained        = raw.windows_retained;
            tel.windows_ball_dropped    = raw.windows_ball_dropped;
            tel.windows_omp_dropped     = raw.windows_omp_dropped;
            tel.max_realized_delta      = raw.max_realized_delta;
            tel.output_bytes            = raw.output_bytes;
            tel.utf8_valid              = stage1_ingest::utf8_is_valid(arena_.get(), raw.output_bytes);
        }
#else
        {
            ok = false;
        }
#endif
        const auto t1 = std::chrono::steady_clock::now();
        if (!ok) {
            return false;
        }
        tel.input_bytes = len;
        tel.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        tel.scan_mb_s = (tel.elapsed_ms > 0.0)
            ? (double(len) / (1024.0 * 1024.0)) / (tel.elapsed_ms / 1000.0)
            : 0.0;
        tel.prune_pct = 100.0 * (1.0 - double(tel.output_bytes) / double(len));
        out.assign(arena_.get(), tel.output_bytes);
        accumulate(tel);
        last_ = tel;
        return true;
#else
        (void)data; (void)len; (void)out; (void)tel;
        return false;
#endif
    }

    // POSIX mmap file -> compacted buffer (zero-copy source).
    bool process_file(const std::string& path, std::string& out, Stage1IngestTelemetry& tel) {
#if ERNIE55_STAGE1_INGEST_AVAILABLE
        std::string abs;
        std::string err;
        if (!resolve_repo_relative(path, abs, err)) {
            return false;
        }
        struct stat st{};
        if (::stat(abs.c_str(), &st) != 0 || st.st_size <= 0) {
            return false;
        }
        const std::size_t sz = static_cast<std::size_t>(st.st_size);
        if (sz > kMaxRequestBytes) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mtx_);
        tel = Stage1IngestTelemetry{};
        tel.engine = engine_;
        tel.eps_mirsky = eps_;
        tel.maximal_envelope = env_;
        tel.delta_bound = delta_;
        if (!ensure_arena(sz + (sz / 8U) + kArenaSlackBytes)) {
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        bool ok = false;
#if ERNIE55_STAGE1_KD_AVAILABLE
        if (engine_ == Stage1Engine::kKdCanonical) {
            stage1_kd_canonical::KdCanonicalTelemetry raw{};
            ok = kd_.ingest_file_mmap(abs.c_str(), arena_.get(), arena_cap_, eps_, env_, raw);
            if (ok) {
                tel.slabs_probed            = raw.slabs_probed;
                tel.kvblk_slab_hits         = raw.kvblk_slab_hits;
                tel.lines_dropped_l0        = raw.lines_dropped_l0;
                tel.snap_newline            = raw.snap_newline;
                tel.snap_utf8               = raw.snap_utf8;
                tel.windows_total           = raw.windows_total;
                tel.windows_verbatim_rank   = raw.windows_verbatim_rank;
                tel.windows_verbatim_maximal= raw.windows_verbatim_maximal;
                tel.windows_skeleton_folded = raw.windows_skeleton_folded;
                tel.anchor_lines_preserved  = raw.anchor_lines_preserved;
                tel.numerical_rank_r        = raw.numerical_rank_r;
                tel.subspace_cond_kappa2    = raw.subspace_cond_kappa2;
                tel.qr_orthogonality_backward_err = raw.qr_orthogonality_backward_err;
                tel.glivenko_mean_abs_innovation  = raw.glivenko_mean_abs_innovation;
                tel.maximal_partial_sum_sup = raw.maximal_partial_sum_sup;
                tel.maximal_envelope_bound  = raw.maximal_envelope_bound;
                tel.max_folded_residual     = raw.max_folded_residual;
                tel.output_bytes            = raw.output_bytes;
                tel.utf8_valid              = raw.utf8_valid;
            }
        } else
#endif
#if ERNIE55_STAGE1_LAM_AVAILABLE
        {
            stage1_ingest::IngestTelemetry raw{};
            ok = lam_.process_mmap_file(abs.c_str(), arena_.get(), arena_cap_, delta_, raw);
            if (ok) {
                tel.slabs_probed            = raw.slabs_probed;
                tel.kvblk_slab_hits         = raw.kvblk_slab_hits;
                tel.lines_dropped_l0        = raw.lines_dropped_l0;
                tel.snap_newline            = raw.snap_newline;
                tel.snap_utf8               = raw.snap_utf8;
                tel.windows_total           = raw.windows_total;
                tel.windows_retained        = raw.windows_retained;
                tel.windows_ball_dropped    = raw.windows_ball_dropped;
                tel.windows_omp_dropped     = raw.windows_omp_dropped;
                tel.max_realized_delta      = raw.max_realized_delta;
                tel.output_bytes            = raw.output_bytes;
                tel.utf8_valid              = stage1_ingest::utf8_is_valid(arena_.get(), raw.output_bytes);
            }
        }
#else
        {
            ok = false;
        }
#endif
        const auto t1 = std::chrono::steady_clock::now();
        if (!ok) {
            return false;
        }
        tel.input_bytes = sz;
        tel.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        tel.scan_mb_s = (tel.elapsed_ms > 0.0)
            ? (double(sz) / (1024.0 * 1024.0)) / (tel.elapsed_ms / 1000.0)
            : 0.0;
        tel.prune_pct = 100.0 * (1.0 - double(tel.output_bytes) / double(sz));
        out.assign(arena_.get(), tel.output_bytes);
        accumulate(tel);
        last_ = tel;
        return true;
#else
        (void)path; (void)out; (void)tel;
        return false;
#endif
    }

    // Register a warm 16 KiB source slab by its exact byte digest (both engines).
    void register_warm_slab_bytes(const char* p, std::size_t n) {
#if ERNIE55_STAGE1_INGEST_AVAILABLE
        if (p == nullptr || n == 0U) { return; }
        std::lock_guard<std::mutex> lk(mtx_);
#if ERNIE55_STAGE1_KD_AVAILABLE
        // Registers BOTH the raw length and the newline-snapped cylinder length the KD
        // engine actually probes, so one 16 KiB registration serves both engines.
        kd_.register_warm_kvblk_prefix(p, n);
#endif
#if ERNIE55_STAGE1_LAM_AVAILABLE
        lam_.register_warm_kvblk_digest(stage1_ingest::fnv1a_64(p, n));
#endif
#endif
    }

    // Register a warm `.kvblk` block by its `KvBlockKey` triple (LAM namespace).
    void register_warm_kvblk_key(std::uint64_t h_lo, std::uint64_t h_hi, std::int32_t blk_idx) {
#if ERNIE55_STAGE1_LAM_AVAILABLE
        std::lock_guard<std::mutex> lk(mtx_);
        lam_.register_warm_kvblk_digest(kvblk_key_digest(h_lo, h_hi, blk_idx));
#else
        (void)h_lo; (void)h_hi; (void)blk_idx;
#endif
    }

    [[nodiscard]] static std::uint64_t kvblk_key_digest(std::uint64_t h_lo, std::uint64_t h_hi,
                                                        std::int32_t blk_idx) noexcept {
        std::uint64_t x = h_lo ^ (h_hi * 0x9E3779B97F4A7C15ULL) ^
                          (static_cast<std::uint64_t>(static_cast<std::uint32_t>(blk_idx)) *
                           0xBF58476D1CE4E5B9ULL);
        x ^= x >> 30U;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27U;
        return (x == 0ULL) ? 1ULL : x;
    }

    [[nodiscard]] Stage1IngestTelemetry last() const {
#if ERNIE55_STAGE1_INGEST_AVAILABLE
        std::lock_guard<std::mutex> lk(mtx_);
        Stage1IngestTelemetry t = last_;
        t.requests         = last_requests_;
        t.cum_input_bytes  = cum_input_bytes_;
        t.cum_output_bytes = cum_output_bytes_;
        t.cum_slab_hits    = cum_slab_hits_;
        t.cum_lines_dropped = cum_lines_dropped_;
        return t;
#else
        return Stage1IngestTelemetry{};
#endif
    }

    [[nodiscard]] JsonValue telemetry_json() const {
        return telemetry_to_json(last());
    }

    [[nodiscard]] bool available() const noexcept { return ERNIE55_STAGE1_INGEST_AVAILABLE != 0; }

private:
    void accumulate(Stage1IngestTelemetry& t) noexcept {
        ++last_requests_;
        t.requests = last_requests_;
        cum_input_bytes_  += static_cast<std::uint64_t>(t.input_bytes);
        cum_output_bytes_ += static_cast<std::uint64_t>(t.output_bytes);
        cum_slab_hits_    += static_cast<std::uint64_t>(t.kvblk_slab_hits);
        cum_lines_dropped_ += static_cast<std::uint64_t>(t.lines_dropped_l0);
    }

    bool ensure_arena(std::size_t need) {
        if (arena_ != nullptr && arena_cap_ >= need) {
            return true;
        }
        std::size_t cap = (arena_cap_ == 0U) ? (need + kArenaSlackBytes) : arena_cap_;
        while (cap < need) {
            cap += cap / 2U + kArenaSlackBytes;
        }
        char* p = static_cast<char*>(std::realloc(arena_.release(), cap));
        if (p == nullptr) {
            return false;
        }
        arena_.reset(p);
        arena_cap_ = cap;
        return true;
    }

    // Reject absolute paths, `..` traversal and non-regular files; resolve under CWD.
    static bool resolve_repo_relative(const std::string& in, std::string& out_abs,
                                      std::string& err) {
        if (in.empty() || in.find('\0') != std::string::npos) {
            err = "empty_or_embedded_nul_path";
            return false;
        }
        if (in.front() == '/' || in.front() == '~') {
            err = "absolute_path_rejected";
            return false;
        }
        if (in.find("..") != std::string::npos) {
            err = "parent_traversal_rejected";
            return false;
        }
        char root_buf[PATH_MAX];
        if (::getcwd(root_buf, sizeof(root_buf)) == nullptr) {
            err = "getcwd_failed";
            return false;
        }
        char path_buf[PATH_MAX];
        if (::realpath(in.c_str(), path_buf) == nullptr) {
            err = "realpath_failed";
            return false;
        }
        const std::string root(root_buf);
        const std::string abs(path_buf);
        if (abs != root && abs.compare(0, root.size() + 1U, root + "/") != 0) {
            err = "outside_repo_root_rejected";
            return false;
        }
        struct stat st{};
        if (::stat(abs.c_str(), &st) != 0 || (st.st_mode & S_IFREG) == 0) {
            err = "not_a_regular_file";
            return false;
        }
        out_abs = abs;
        return true;
    }

    mutable std::mutex mtx_;
#if ERNIE55_STAGE1_KD_AVAILABLE
    stage1_kd_canonical::CanonicalKolmogorovDumitrescuIngestor kd_{};
#endif
#if ERNIE55_STAGE1_LAM_AVAILABLE
    stage1_ingest::StreamingKolmogorovIngestor lam_{};
#endif
    std::unique_ptr<char[]> arena_;
    std::size_t arena_cap_ = 0U;
    float delta_ = kDefaultDelta;
    double eps_ = kDefaultEpsMirsky;
    double env_ = kDefaultMaximalEnv;
    Stage1Engine engine_ = Stage1Engine::kKdCanonical;
    Stage1IngestTelemetry last_{};
    std::uint64_t last_requests_ = 0U;
    std::uint64_t cum_input_bytes_ = 0U;
    std::uint64_t cum_output_bytes_ = 0U;
    std::uint64_t cum_slab_hits_ = 0U;
    std::uint64_t cum_lines_dropped_ = 0U;
};

// Process-wide singleton (function-local static => thread-safe C++17 init).
[[nodiscard]] inline Stage1Ingest& stage1_ingest_instance() {
    static Stage1Ingest inst;
    return inst;
}

// Opt-in pre-prefill hook for large structured chat payloads: compacts every
// string content (and every {"type":"text","text":...} part) whose byte length
// is >= kMinSegmentIngestBytes, then re-serialises the request body. Returns
// false (and leaves `body` untouched) when nothing was compacted.
inline bool pre_ingest_chat_body(std::string& body, Stage1IngestTelemetry& tel) {
    tel = Stage1IngestTelemetry{};
#if ERNIE55_STAGE1_INGEST_AVAILABLE
    JsonValue root;
    if (!JsonParser::try_parse(body, root) || !root.is_object()) {
        return false;
    }
    JsonValue* msgs = root.find_mut("messages");
    if (msgs == nullptr || !msgs->is_array()) {
        return false;
    }
    stage1_ingest_instance().reset_subspace_keep_warm_slabs();
    bool changed = false;
    Stage1IngestTelemetry acc;
    auto compact_str = [&](JsonValue& node) {
        if (!node.is_string() || node.s_val.size() < kMinSegmentIngestBytes) {
            return;
        }
        std::string compacted;
        Stage1IngestTelemetry t;
        if (stage1_ingest_instance().process(node.s_val.data(), node.s_val.size(), compacted, t)) {
            node.s_val.swap(compacted);
            acc.input_bytes          += t.input_bytes;
            acc.output_bytes         += t.output_bytes;
            acc.slabs_probed         += t.slabs_probed;
            acc.kvblk_slab_hits      += t.kvblk_slab_hits;
            acc.lines_dropped_l0     += t.lines_dropped_l0;
            acc.windows_total        += t.windows_total;
            acc.windows_retained     += t.windows_retained;
            acc.windows_ball_dropped += t.windows_ball_dropped;
            acc.windows_omp_dropped  += t.windows_omp_dropped;
            acc.windows_verbatim_rank    += t.windows_verbatim_rank;
            acc.windows_verbatim_maximal += t.windows_verbatim_maximal;
            acc.windows_skeleton_folded  += t.windows_skeleton_folded;
            acc.anchor_lines_preserved     += t.anchor_lines_preserved;
            if (t.max_realized_delta > acc.max_realized_delta) {
                acc.max_realized_delta = t.max_realized_delta;
            }
            if (t.max_folded_residual > acc.max_folded_residual) {
                acc.max_folded_residual = t.max_folded_residual;
            }
            if (t.maximal_partial_sum_sup > acc.maximal_partial_sum_sup) {
                acc.maximal_partial_sum_sup = t.maximal_partial_sum_sup;
            }
            if (t.numerical_rank_r > acc.numerical_rank_r) {
                acc.numerical_rank_r = t.numerical_rank_r;
            }
            acc.elapsed_ms += t.elapsed_ms;
            changed = true;
        }
    };
    for (auto& m : msgs->arr_val) {
        if (!m.is_object()) {
            continue;
        }
        if (JsonValue* c = m.find_mut("content")) {
            if (c->is_string()) {
                compact_str(*c);
            } else if (c->is_array()) {
                for (auto& part : c->arr_val) {
                    if (!part.is_object()) {
                        continue;
                    }
                    if (JsonValue* tx = part.find_mut("text")) {
                        compact_str(*tx);
                    }
                }
            }
        }
    }
    if (!changed) {
        return false;
    }
    body = root.dumps_compact();
    acc.prune_pct = (acc.input_bytes > 0U)
        ? 100.0 * (1.0 - double(acc.output_bytes) / double(acc.input_bytes))
        : 0.0;
    acc.engine = stage1_ingest_instance().engine();
    acc.eps_mirsky = stage1_ingest_instance().eps_mirsky();
    acc.maximal_envelope = stage1_ingest_instance().maximal_envelope();
    acc.requests = 1U;
    tel = acc;
    return true;
#else
    (void)body;
    return false;
#endif
}

}  // namespace stage1_wrap
}  // namespace ernie55

#endif  // ERNIE55_STAGE1_INGEST_HPP_INCLUDED
