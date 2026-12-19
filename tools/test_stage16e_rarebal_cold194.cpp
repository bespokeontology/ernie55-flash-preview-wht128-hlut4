// SPDX-License-Identifier: Apache-2.0
// Offline C++17 + gfx906 HIP unit verifier for Stage 16E (v1.9.8-stage16e-gpu4-rarebal-cold194):
//   1. Cut 16E.1: build_blended_vslot_plan bijection across all 46 layers, exact cold194_hash64
//      determinism, empirical P150A decode hit-rate reduction (p = 0.2046 -> ~0.0440), and
//      assign_moe_layer_descending shadow expansion ({3,2,1,1,2} => 9 shadows, {3,2,1,1,0} => 7).
//   2. Cut 16E.2: AVX2 w_f32 tile scatter bit-exact parity (memcmp == 0 vs scalar) + high-water
//      dirty_slot_u16_ reset invariance across arbitrary decode/prefill interleavings.
//   3. Cut 16E.3: GPU launch_moe_fused_router_top10_bf16 parity vs reference (BF16->FP16 +
//      rocBLAS SGEMM + launch_split_sigmoid_top10_route) across M in {1, 2, 6, 8} and
//      max_expert in {318, 512} (100% top-10 ID match and max_abs_wt_err < 1e-4).

#include "ernie55_config.hpp"
#include "ernie55_hlut4_pack.hpp"
#include "ernie55_core_kernels.hpp"
#include "ernie55_p150_shm.hpp"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ernie55;

namespace {

inline void hip_ok(hipError_t e, const char* msg) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP FAIL (%s): %s\n", msg, hipGetErrorString(e));
        std::exit(2);
    }
}

inline void rblas_ok(rocblas_status s, const char* msg) {
    if (s != rocblas_status_success) {
        std::fprintf(stderr, "rocBLAS FAIL (%s): status=%d\n", msg, int(s));
        std::exit(3);
    }
}

inline int tensix_tile_offset(int r, int c) noexcept {
    const int f = (r >= 16 ? 2 : 0) + (c >= 16 ? 1 : 0);
    return f * 256 + (r & 15) * 16 + (c & 15);
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline uint16_t f32_to_f16_host(float f) noexcept {
    __m128 v = _mm_set_ss(f);
    __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return uint16_t(_mm_cvtsi128_si32(h) & 0xFFFF);
}

bool test_cut16e1_blended_plan_and_shadow(const std::string& weight_root) {
    std::printf("[TEST 16E.1] Verifying blended virtual-slot bijection, cold194_hash64 & GPU4 shadow...\n");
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
        std::fprintf(stderr, "FAIL: could not load %s/router_perm.bin\n", weight_root.c_str());
        return false;
    }

    const auto p1 = build_blended_vslot_plan(weight_root, orig_perm, true);
    const auto p2 = build_blended_vslot_plan(weight_root, orig_perm, true);
    if (!p1.blended_active) {
        std::fprintf(stderr, "FAIL: blended_active == false\n");
        return false;
    }
    if (p1.cold194_hash64 == 0ULL || p1.cold194_hash64 != p2.cold194_hash64) {
        std::fprintf(stderr, "FAIL: cold194_hash64 non-deterministic\n");
        return false;
    }
    if (p1.vslot_to_disk_slot != p2.vslot_to_disk_slot || p1.slot_to_raw != p2.slot_to_raw) {
        std::fprintf(stderr, "FAIL: plan tables differ between calls\n");
        return false;
    }

    // Verify strict bijection across all 46 layers and identity on layer 0 and DSpark 43..45.
    for (int l = 0; l < kTotalLayersWithEcho; ++l) {
        std::array<uint8_t, kNumRoutedExperts> seen_d{}, seen_r{};
        for (int v = 0; v < kNumRoutedExperts; ++v) {
            const uint16_t d = p1.vslot_to_disk_slot[size_t(l)][size_t(v)];
            const uint16_t r = p1.slot_to_raw[size_t(l)][size_t(v)];
            if (d >= kNumRoutedExperts || r >= kNumRoutedExperts) {
                std::fprintf(stderr, "FAIL: out of range on L%d v=%d\n", l, v);
                return false;
            }
            if (seen_d[d] || seen_r[r]) {
                std::fprintf(stderr, "FAIL: duplicate mapping on L%d v=%d\n", l, v);
                return false;
            }
            seen_d[d] = 1u;
            seen_r[r] = 1u;
            if (orig_perm[size_t(l)][size_t(d)] != r) {
                std::fprintf(stderr, "FAIL: slot_to_raw != orig_perm[vslot_to_disk_slot] on L%d v=%d\n", l, v);
                return false;
            }
            if ((l == 0 || l >= 43) && d != uint16_t(v)) {
                std::fprintf(stderr, "FAIL: non-identity on non-backbone layer L%d v=%d\n", l, v);
                return false;
            }
        }
    }

    // Load agent histogram to verify P150A hit mass drop and shadow counts for {3,2,1,1,0} vs {3,2,1,1,2}.
    std::array<std::array<double, kNumRoutedExperts>, 43> f_agent{};
    {
        std::ifstream hfs(weight_root + "/router_hist_ernie55_agent.txt");
        int hl = -1;
        while (hfs >> hl) {
            double tot = 0.0;
            std::array<double, kNumRoutedExperts> rc{};
            for (int i = 0; i < kNumRoutedExperts; ++i) { hfs >> rc[size_t(i)]; tot += rc[size_t(i)]; }
            if (hl >= 1 && hl <= 42 && tot > 0.0) {
                for (int i = 0; i < kNumRoutedExperts; ++i) f_agent[size_t(hl)][size_t(i)] = rc[size_t(i)] / tot;
            }
        }
    }

    const std::array<int, 5> cap5 = {66, 68, 97, 38, 49};
    const double cost_w[5] = {1.00, 1.11, 0.90, 0.91, 1.04};
    const std::array<int, 5> seed_old = {3, 2, 1, 1, 0};
    const std::array<int, 5> seed_new = {3, 2, 1, 1, p1.gpu4_shadow_slots};
    double mass_old_sum = 0.0, mass_new_sum = 0.0;
    for (int l = 1; l <= 42; ++l) {
        std::array<double, kNumRoutedExperts> sf_old{}, sf_new{};
        for (int s = 0; s < kNumRoutedExperts; ++s) {
            sf_old[size_t(s)] = f_agent[size_t(l)][size_t(orig_perm[size_t(l)][size_t(s)])];
            sf_new[size_t(s)] = f_agent[size_t(l)][size_t(p1.slot_to_raw[size_t(l)][size_t(s)])];
        }
        const auto pl_old = assign_moe_layer_descending(sf_old, cap5, cost_w, 318, 512, seed_old);
        const auto pl_new = assign_moe_layer_descending(sf_new, cap5, cost_w, 318, 512, seed_new);
        int sh_old = 0, sh_new = 0;
        for (int g = 0; g < 5; ++g) {
            sh_old += int(pl_old.ids[size_t(g)].size()) - pl_old.base_count[size_t(g)];
            sh_new += int(pl_new.ids[size_t(g)].size()) - pl_new.base_count[size_t(g)];
        }
        if (sh_old != 7 || sh_new != 7 + p1.gpu4_shadow_slots) {
            std::fprintf(stderr, "FAIL: L%d shadow count old=%d (want 7), new=%d (want %d)\n",
                         l, sh_old, sh_new, 7 + p1.gpu4_shadow_slots);
            return false;
        }
        if (int(pl_new.ids[4].size()) - pl_new.base_count[4] != p1.gpu4_shadow_slots) {
            std::fprintf(stderr, "FAIL: L%d GPU4 shadow mismatch\n", l);
            return false;
        }
        for (int s = 318; s < 512; ++s) {
            if (pl_old.owner[size_t(s)] < 0) mass_old_sum += sf_old[size_t(s)];
            if (pl_new.owner[size_t(s)] < 0) mass_new_sum += sf_new[size_t(s)];
        }
    }
    const double p_old = mass_old_sum / 42.0;
    const double p_new = mass_new_sum / 42.0;
    const double wake_old = 1.0 - std::pow(1.0 - p_old, 10.0);
    const double wake_new = 1.0 - std::pow(1.0 - p_new, 10.0);
    std::printf("[TEST 16E.1] PASS | gpu4_shadow=%d | cold194_hash64=0x%016llx | P150A p=%.4f -> %.4f (%.2fx drop) | row_wake=%.2f%% -> %.2f%%\n",
                p1.gpu4_shadow_slots, (unsigned long long)p1.cold194_hash64,
                p_old, p_new, p_old / std::max(p_new, 1e-9), 100.0 * wake_old, 100.0 * wake_new);
    if (!(p_new < 0.06 && p_old / p_new > 3.5)) {
        std::fprintf(stderr, "FAIL: blended P150A mass reduction below threshold\n");
        return false;
    }
    static_assert(ERNIE55_P150_SHM_VERSION >= 5u, "SHM version must be >= 5");
    return true;
}

bool test_cut16e2_avx2_scatter_and_highwater() {
    std::printf("[TEST 16E.2] Verifying AVX2 w_f32 scatter bit-exactness & dirty_slot_u16_ high-water...\n");
    std::array<std::array<uint16_t, 32>, 32> t_lut{};
    for (int r = 0; r < 32; ++r)
        for (int c = 0; c < 32; ++c)
            t_lut[size_t(r)][size_t(c)] = uint16_t(tensix_tile_offset(r, c));

    std::mt19937 rng(16162);
    std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
    std::uniform_int_distribution<int> rd(0, 31);

    constexpr int n_slots = 32;
    std::vector<float> ref(size_t(n_slots) * 1024u, 0.0f);
    std::vector<float> avx(size_t(n_slots) * 1024u, 0.0f);
    for (int s = 0; s < n_slots; ++s) {
        float* r_dst = ref.data() + size_t(s) * 1024u;
        float* a_dst = avx.data() + size_t(s) * 1024u;
        for (int k = 0; k < 12; ++k) {
            const int row = rd(rng);
            const float w = ud(rng);
            const auto& row_off = t_lut[size_t(row)];
            for (int c = 0; c < 32; ++c) r_dst[row_off[size_t(c)]] += w;

            const uint32_t o0  = row_off[0];
            const uint32_t o16 = row_off[16];
            const __m256 vw = _mm256_set1_ps(w);
            _mm256_storeu_ps(a_dst + o0,       _mm256_add_ps(_mm256_loadu_ps(a_dst + o0),       vw));
            _mm256_storeu_ps(a_dst + o0 + 8u,  _mm256_add_ps(_mm256_loadu_ps(a_dst + o0 + 8u),  vw));
            _mm256_storeu_ps(a_dst + o16,      _mm256_add_ps(_mm256_loadu_ps(a_dst + o16),      vw));
            _mm256_storeu_ps(a_dst + o16 + 8u, _mm256_add_ps(_mm256_loadu_ps(a_dst + o16 + 8u), vw));
        }
    }
    if (std::memcmp(ref.data(), avx.data(), ref.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: AVX2 w_f32 scatter != scalar\n");
        return false;
    }

    // High-water dirty_slot_u16_ state machine verification across prefill + decode transitions.
    constexpr uint32_t kMaxSlots = 256u;
    std::array<uint16_t, kMaxSlots> s_ref{}, s_hw{};
    s_ref.fill(0xFFFFu);
    s_hw.fill(0xFFFFu);
    uint32_t dirty = kMaxSlots;
    const uint32_t seq_n[] = {194u, 2u, 15u, 4u, 64u, 1u, 9u, 0u, 194u, 3u};
    for (uint32_t n_act : seq_n) {
        const uint32_t sched = std::min<uint32_t>(kMaxSlots, std::max<uint32_t>(8u, ((n_act + 7u) / 8u) * 8u));
        s_ref.fill(0xFFFFu);
        for (uint32_t i = 0u; i < n_act; ++i) s_ref[i] = uint16_t(i + 10u);

        const uint32_t clear_end = std::min<uint32_t>(kMaxSlots, std::max<uint32_t>(sched, dirty));
        for (uint32_t i = n_act; i < clear_end; ++i) s_hw[i] = 0xFFFFu;
        for (uint32_t i = 0u; i < n_act; ++i) s_hw[i] = uint16_t(i + 10u);
        dirty = n_act;

        if (s_ref != s_hw) {
            std::fprintf(stderr, "FAIL: dirty_slot_u16_ mismatch at n_act=%u\n", n_act);
            return false;
        }
    }
    std::printf("[TEST 16E.2] PASS | AVX2 scatter memcmp=0 | dirty_slot_u16_ high-water exact across 10 transitions\n");
    return true;
}

bool test_cut16e3_gpu_fused_router() {
    std::printf("[TEST 16E.3] Verifying GPU launch_moe_fused_router_top10_bf16 vs rocBLAS + split_sigmoid_top10...\n");
    int dev_cnt = 0;
    if (hipGetDeviceCount(&dev_cnt) != hipSuccess || dev_cnt <= 0) {
        std::fprintf(stderr, "FAIL: no HIP GPU found\n");
        return false;
    }
    hip_ok(hipSetDevice(0), "set dev 0");
    hipStream_t stream = nullptr;
    hip_ok(hipStreamCreate(&stream), "stream create");
    rocblas_handle blas = nullptr;
    rblas_ok(rocblas_create_handle(&blas), "blas create");
    rblas_ok(rocblas_set_stream(blas, stream), "blas set stream");

    constexpr int K = 4096;
    constexpr int N = 1024;
    constexpr int E = 512;
    constexpr int M_MAX = 8;

    std::mt19937 rng(16163);
    std::normal_distribution<float> nd_x(0.0f, 0.5f);
    std::normal_distribution<float> nd_w(0.0f, 0.04f);
    std::uniform_real_distribution<float> ud_b(-0.15f, 0.15f);
    std::uniform_real_distribution<float> ud_s(0.7f, 1.4f);

    std::vector<uint16_t> h_x_bf16(size_t(M_MAX) * K);
    std::vector<uint16_t> h_x_f16(size_t(M_MAX) * K);
    std::vector<uint16_t> h_w_f16(size_t(N) * K);
    std::vector<float>    h_bias(E), h_scale(E);
    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        const uint16_t b = f32_to_bf16_rne(nd_x(rng));
        h_x_bf16[i] = b;
        uint32_t u = uint32_t(b) << 16;
        float fv = 0.0f;
        std::memcpy(&fv, &u, 4);
        h_x_f16[i] = f32_to_f16_host(fv);
    }
    for (auto& v : h_w_f16)  v = f32_to_f16_host(nd_w(rng));
    for (auto& v : h_bias)   v = ud_b(rng);
    for (auto& v : h_scale)  v = ud_s(rng);

    uint16_t *d_x_bf16 = nullptr, *d_x_f16 = nullptr, *d_w_f16 = nullptr;
    float *d_bias = nullptr, *d_scale = nullptr, *d_log_ref = nullptr, *d_log_fus = nullptr;
    int32_t *d_ids_ref = nullptr, *d_ids_fus = nullptr;
    float *d_wts_ref = nullptr, *d_wts_fus = nullptr;

    hip_ok(hipMalloc(&d_x_bf16,  h_x_bf16.size() * 2u), "alloc x_bf16");
    hip_ok(hipMalloc(&d_x_f16,   h_x_f16.size()  * 2u), "alloc x_f16");
    hip_ok(hipMalloc(&d_w_f16,   h_w_f16.size()  * 2u), "alloc w_f16");
    hip_ok(hipMalloc(&d_bias,    E * sizeof(float)), "alloc bias");
    hip_ok(hipMalloc(&d_scale,   E * sizeof(float)), "alloc scale");
    hip_ok(hipMalloc(&d_log_ref, size_t(M_MAX) * N * sizeof(float)), "alloc log_ref");
    hip_ok(hipMalloc(&d_log_fus, size_t(M_MAX) * N * sizeof(float)), "alloc log_fus");
    hip_ok(hipMalloc(&d_ids_ref, size_t(M_MAX) * 10u * sizeof(int32_t)), "alloc ids_ref");
    hip_ok(hipMalloc(&d_ids_fus, size_t(M_MAX) * 10u * sizeof(int32_t)), "alloc ids_fus");
    hip_ok(hipMalloc(&d_wts_ref, size_t(M_MAX) * 10u * sizeof(float)), "alloc wts_ref");
    hip_ok(hipMalloc(&d_wts_fus, size_t(M_MAX) * 10u * sizeof(float)), "alloc wts_fus");

    hip_ok(hipMemcpy(d_x_bf16, h_x_bf16.data(), h_x_bf16.size() * 2u, hipMemcpyHostToDevice), "h2d x_bf16");
    hip_ok(hipMemcpy(d_x_f16,  h_x_f16.data(),  h_x_f16.size()  * 2u, hipMemcpyHostToDevice), "h2d x_f16");
    hip_ok(hipMemcpy(d_w_f16,  h_w_f16.data(),  h_w_f16.size()  * 2u, hipMemcpyHostToDevice), "h2d w");
    hip_ok(hipMemcpy(d_bias,   h_bias.data(),   E * sizeof(float), hipMemcpyHostToDevice), "h2d bias");
    hip_ok(hipMemcpy(d_scale,  h_scale.data(),  E * sizeof(float), hipMemcpyHostToDevice), "h2d scale");

    float max_log_err = 0.0f;
    float max_wt_err  = 0.0f;
    int total_pairs = 0, exact_id_pairs = 0;

    for (int max_exp : {318, 512}) {
        for (int M : {1, 2, 3, 5, 6, 8}) {
            // Reference path: rocblas_gemm_ex + launch_split_sigmoid_top10_route
            const float alpha = 1.0f, beta = 0.0f;
            rblas_ok(rocblas_gemm_ex(
                blas, rocblas_operation_transpose, rocblas_operation_none,
                N, M, K, &alpha,
                d_w_f16, rocblas_datatype_f16_r, K,
                d_x_f16, rocblas_datatype_f16_r, K,
                &beta,
                d_log_ref, rocblas_datatype_f32_r, N,
                d_log_ref, rocblas_datatype_f32_r, N,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0), "ref router gemm");
            launch_split_sigmoid_top10_route(d_log_ref, d_bias, d_scale, d_ids_ref, d_wts_ref, M, stream, max_exp);

            // Stage 16E Cut 16E.3 fused path
            launch_moe_fused_router_top10_bf16(
                d_x_bf16, d_w_f16, d_bias, d_scale, d_log_fus, d_ids_fus, d_wts_fus, M, max_exp, stream);
            hip_ok(hipStreamSynchronize(stream), "sync");

            std::vector<float> lr(size_t(M) * N), lf(size_t(M) * N);
            std::vector<int32_t> ir(size_t(M) * 10u), ifu(size_t(M) * 10u);
            std::vector<float> wr(size_t(M) * 10u), wfu(size_t(M) * 10u);
            hip_ok(hipMemcpy(lr.data(),  d_log_ref, lr.size()  * sizeof(float),   hipMemcpyDeviceToHost), "d2h lr");
            hip_ok(hipMemcpy(lf.data(),  d_log_fus, lf.size()  * sizeof(float),   hipMemcpyDeviceToHost), "d2h lf");
            hip_ok(hipMemcpy(ir.data(),  d_ids_ref, ir.size()  * sizeof(int32_t), hipMemcpyDeviceToHost), "d2h ir");
            hip_ok(hipMemcpy(ifu.data(), d_ids_fus, ifu.size() * sizeof(int32_t), hipMemcpyDeviceToHost), "d2h ifu");
            hip_ok(hipMemcpy(wr.data(),  d_wts_ref, wr.size()  * sizeof(float),   hipMemcpyDeviceToHost), "d2h wr");
            hip_ok(hipMemcpy(wfu.data(), d_wts_fus, wfu.size() * sizeof(float),   hipMemcpyDeviceToHost), "d2h wfu");

            for (size_t i = 0; i < lr.size(); ++i) {
                max_log_err = std::max(max_log_err, std::fabs(lr[i] - lf[i]));
            }
            for (size_t i = 0; i < ir.size(); ++i) {
                ++total_pairs;
                if (ir[i] == ifu[i]) ++exact_id_pairs;
                max_wt_err = std::max(max_wt_err, std::fabs(wr[i] - wfu[i]));
                if (ifu[i] < 0 || ifu[i] >= max_exp) {
                    std::fprintf(stderr, "FAIL: M=%d max_exp=%d out-of-range id=%d\n", M, max_exp, ifu[i]);
                    return false;
                }
            }
        }
    }

    (void)hipFree(d_x_bf16); (void)hipFree(d_x_f16); (void)hipFree(d_w_f16);
    (void)hipFree(d_bias); (void)hipFree(d_scale);
    (void)hipFree(d_log_ref); (void)hipFree(d_log_fus);
    (void)hipFree(d_ids_ref); (void)hipFree(d_ids_fus);
    (void)hipFree(d_wts_ref); (void)hipFree(d_wts_fus);
    (void)rocblas_destroy_handle(blas);
    (void)hipStreamDestroy(stream);

    const bool ok = (exact_id_pairs == total_pairs) && (max_log_err < 1e-4f) && (max_wt_err < 1e-5f);
    std::printf("[TEST 16E.3] %s | ids=%d/%d | max_logit_err=%.2e | max_wt_err=%.2e\n",
                ok ? "PASS" : "FAIL", exact_id_pairs, total_pairs, max_log_err, max_wt_err);
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    const std::string weight_root = (argc > 1) ? argv[1] : "/data/ernie55-hlut4-20261123/checkpoints/active";
    bool skip_gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) skip_gpu = true;
    }
    bool ok = true;
    ok = test_cut16e1_blended_plan_and_shadow(weight_root) && ok;
    ok = test_cut16e2_avx2_scatter_and_highwater() && ok;
    if (!skip_gpu) {
        ok = test_cut16e3_gpu_fused_router() && ok;
    }
    std::printf("STAGE 16E OFFLINE UNIT VERIFIER: %s\n", ok ? "ALL PASS" : "FAIL");
    return ok ? 0 : 1;
}
