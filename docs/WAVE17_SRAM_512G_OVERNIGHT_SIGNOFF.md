<!-- SPDX-License-Identifier: Apache-2.0 -->

# Wave-17 `v1.9.0-wave17-sram-512g-overnight` Engineering Signoff — Blackhole L1 SRAM Activation Re-Budget, 2048-Slot `v2` `.kvblk` Arena, Zero-Scratch Sparse Flash-MLA, Adaptive `BM=32` Fused MoE & `M=8` 2-Branch Speculative Tree

Workstation `SB-M5-P2-192G` inside `the kitchen` for bespoke ontology. Host `AMD EPYC 7542` ·
`512 GiB` `8ch` `3200 MT/s` ECC DDR4 (`D18F0x110 = 0x0000003B`) · `5x AMD Radeon Instinct MI50`
`128 GiB` HBM2 (`gfx906`) · `2x Tenstorrent Blackhole P150A` `64 GiB` GDDR6 + `306 MiB` `FABRIC_1D`
Tensix L1 SRAM (`4x 800G` QSFP-DD).

All five cuts (`W17.1` through `W17.5`) hold **`355/355`** zero-scratch `gfx906` kernels (`120`
HLUT4 + `235` core, `3,936` `v_dot2_f32_f16` ops), `0` spills, `0` hw trig, `0` `slc`, `0` BAR1
P2P, **`0 B` net new GPU `hipMalloc` on `GPU[0..3]`**, `0` Python files, `AER_TOTAL = 0`,
`EDAC_UE = 0`, **`60/60` Gate-0 unit suites** (verified across back-to-back runs), `100%` Blackhole
`p150_ernie55_worker --self-test`, and mathematically lossless `INV-1b` exact speculative decoding.

## 1. Cut W17.1 — Blackhole P150A Tensix L1 SRAM Activation & Control Re-Budget (`Suite 56`)

- Re-budgeted per-card Tensix L1 SRAM (`kP150Fabric1DBankBytes = 1,459,200 B`, `110` cores/card)
  from `41` static pinned shards (`126.84 MiB/card`) down to **`33` empirical hot shards/card
  (`102.09 MiB/card`, `204.19 MiB` across `2` cards, configurable via `ERNIE55_P150_HOT_SHARDS`)**,
  freeing `24.75 MiB/card` of dedicated on-die activation (`24.00 MiB`) and control (`852,544 B`)
  SRAM (`1,447,328 B / 1,459,200 B` per core with `1,305,920 B` aggregate headroom across `110`
  cores and `27/27` pre-captured decode traces in `2.8 / 512.0 MiB`).
- **Live Silicon Self-Test (`logs/w17_p150_selftest_optA33.log`, `min_cos = 0.99997268`, `row0_bit_exact_vs_M1 = 1` on `M = 6` and `M = 8`):**

| Batch `M` | Wave-16 Baseline (`ms/L`) | Wave-17 Cut W17.1 (`ms/L`) | Cosine vs FP32 Ref | Invariance |
| :--- | :--- | :--- | :--- | :--- |
| `M = 1` | — | **`0.406 ms`** | `0.99997632` | anchor |
| `M = 6` (`DSpark`) | `0.81–1.14 ms` | **`0.430 ms`** (**`-47%` to `-62%`**) | `0.99997614` | `row0_bit_exact = 1` |
| `M = 8` (Tree Verify) | `0.92–1.31 ms` | **`0.503 ms`** (**`-45%` to `-62%`**) | `0.99997590` | `row0_bit_exact = 1` |
| `M = 64` | — | **`1.180 ms`** | `0.99997315` | PASS |
| `M = 256` | — | **`2.251 ms`** | `0.99997311` | PASS |
| `M = 2,048` | `12.48–13.69 ms` | **`11.462 ms`** | `0.99997268` | PASS |

- **Live `:3081` Impact (`logs/ernie55_fe_w17_c1_prod.log`):** Peak live autonomous coding decode
  reached **`55.71 tok/s`** (`1,015` output tokens, `spec = 861/987`) at `243,910` tokens context.

## 2. Cut W17.2 — `2,048`-Slot `v2` `.kvblk` Arena (`4.19M` Warm Tokens), Chunked KFD Boot & EMA Shadow Promo (`Suite 57`)

- Scaled `/dev/shm/ernie55_kvblk_ddr4` from `1,024` slots (`46.16 GiB`, `2.10M` tokens) to
  **`2,048` slots (`100.58 GiB` = `107,995,074,560 B`, `4,194,304` warm tokens)** under CRC32C
  `v2` seal with coalesced `8.25 GiB` DSA + `1,184.00 MiB` HCA mirrors (`128 MiB` chunked KFD
  registration), leaving `~270 GiB` of 8-channel DDR4-3200 free.
- Added opt-in zero-VRAM online EMA hot-expert shadow promotion (`ERNIE55_ONLINE_SHADOW_PROMO=1`,
  `0 B` net new `hipMalloc`, `3`-window hysteresis).
- **Live Silicon Results:**
  - `/dev/shm/ernie55_weights_ddr4` (`111.06 GiB`, `CRC32C = OK`, `NVMe = 0 B`) streamed at
    **`22.78–25.79 GB/s` (`4.62–5.24 s`)** vs Wave-16 `8.14–11.35 GB/s` (`10.5–16.1 s`), driving
    total `300B` daemon `READY` down to **`22.6 s`** even with `2x` `.kvblk` capacity (`8.10 s` to
    re-attach `144/2,048` warm slots with `0` rejected, `disk = 0`).
  - Live Tier-1 `v2` DDR4 `.kvblk` restore hit **`5.401M tok/s` (`54.60 ms` for `144/144` blocks =
    `294,912` tokens, `disk = 0`, `g0=50.1 / g1=54.5 / g2=5.8 / g3=10.2 ms`)**, eliminating the
    Switchbox #1 `g3` tail (`38.6 ms` @ `83` blocks -> `10.2 ms` @ `144` blocks).

## 3. Cut W17.3 — Zero-Scratch Double-Buffered Sparse Flash-MLA, FlashIndexer `v2` & 4-Way Key-Shard `merge4` (`Suite 58`)

- Added zero-scratch `k_dsa_sparse_flash_mla_h16_fdot2` (`32` FP32 `o_acc` VGPRs/thread, double-
  buffered LDS, `v_dot2_f32_f16` + DPP16 reduction, `min_cos = 1.0000000`, `0 B` VRAM),
  `k_dsa_flashindexer_fdot2_lds_tile_v2` (`25,344 B` LDS, `max_err = 0.00e+00`), pinned 8-channel
  DDR4 FP16 `ik_cache` mirror (`6 x 256 MiB = 1.50 GiB`, `0 B` GPU VRAM), and exact 4-way
  key-shard Top-2048 merge (`k_dsa_topk2048_streaming_merge_shard` + `k_dsa_topk2048_merge4_finalize`,
  default Mode B threshold `>= 655,360` tokens, Mode A below `640K`).
- **Silicon Concurrency Hardening:** Back-to-back stress testing of Suite 58 caught and eliminated
  **three LDS WAR (`Write-After-Read`) hazards** in `mi50/ernie55_core_kernels.hip`: missing
  `__syncthreads()` barriers after `s_wgt[0..3]` reduction in both `k_dsa_topk2048_streaming_merge`
  and `k_dsa_topk2048_streaming_merge_shard`, and between reading `eq_bin_cnt = s_hist[s_meta[4]]`
  and zeroing `s_hist[]` for ascending key-index tie-breaking in `k_dsa_topk2048_merge4_finalize`.
  With all three barriers in place, `merge4_set_mism == 0` holds deterministically across heavy
  500-way ties and empty shards (`0` VGPR increase, `0` scratch).
- **Live Silicon Results:** Crushed the Wave-16 `+102 ms` sparse MQA cliff down to **`4–7 ms`** at
  `276K–295K`, delivering **`756.2 tok/s`** `M = 2,048` prefill at `pos0 = 276,480`
  (`logs/ernie55_fe_w17_c2_clean.log`), **`736.1 tok/s`** at `pos0 = 282,624` (`mqa = 4 ms`,
  `logs/ernie55_fe_w17_c3.log`), and `fi = 288 ms` at `pos0 = 294,912`
  (`logs/ernie55_fe_w17_final.log`).

## 4. Cut W17.4 — Custom `gfx906` `BM=32` Fused Gate+Up+`SiTU-GLU`+`WHT128` & Prefetched Down + Decode Launch Fusion (`Suite 59`)

- Authored zero-scratch `k_hlut4_fdot2_grouped_gu_m32_lds` (fusing Gate+Up+`SiTU-GLU(4.0, 25.0)`
  + `WHT128(signs_inter)` inside registers/LDS to eliminate standalone
  `launch_wht128_f16_inplace_prefill_pairs` and `2x` `z_f16` HBM2 bounce, `gu_m32_min_cos =
  0.9999999`), prefetched bank-conflict-free `k_hlut4_fdot2_grouped_down_m32_lds`
  (`__launch_bounds__(256, 3)`, `down_m32_min_cos = 0.9999999`), and fused decode entry kernel
  `k_wht128_bf16_to_f16_and_publish_mapped` (`wht_pub_mism = 0/0` bit-exact across 42 decode
  layers).
- **Empirical Silicon Crossover & Adaptive Dispatch:** Live `:3081` profiling showed `BM=32` fused
  cuts `mi50` MoE time by **`14.5%`** on interactive tool chunks (`186 ms -> 159 ms` at `M = 414`)
  and **`3.6%`** at `M = 679` (`223 ms -> 215 ms`), whereas bulk `M = 2,048` chunks favor `BM=64`
  (`453–479 ms` vs `558 ms`) because hot experts (`cnt >= 33`) read each `528 B` HLUT4 weight tile
  once per `64` rows at `4 WGs/CU`. Adaptive dispatch (`ERNIE55_HLUT4_PREFILL_M32_MAX`, default
  `768`) selects fused `BM=32` for `M <= 768` and `BM=64` for `M > 768`, capturing the strictly
  dominant latency envelope across every chunk size (`M = 1..2,048`).

## 5. Cut W17.5 — Hybrid `2`-Branch `M = 8` Speculative Tree Verification & `--wave17-verify` (`Suite 60`)

- Implemented `src/ernie55_tree_spec.hpp` (`TreeSpecPlan`, `mask_8x8`, `pack_pos_offsets`) with
  exact `8x8` tree causality across HCA (`k_hca_kv_rope_swa_insert`,
  `k_hca_compressor_save_state`, `k_hca_decode_splitk_mfused`, `k_hca_attn_c128_swa_sink_batch`)
  and DSA (`k_dsa_prefill_kv_norm_rope_append`, `k_dsa_indexer_prep_neox_wht128`,
  `k_dsa_prefill_mla_dense_causal_sink`, `k_dsa_select_topk2048_wave6`), plus overlap-safe
  ascending-`j` `compact_tree_branch_kv` across HCA SWA/state, DSA MLA/`ik_cache`, and `DSpark`
  aux rows, zero-extra-layer `DSpark` top-1/top-2 runner-up branching (greedy `v1 - v2 <= 1.8` &
  stochastic `p2 >= 0.12`), moderate-confidence `SA(4) + DSpark(3)` hybrid branching, and
  DSA dense/sparse homogeneity guarding around `kDsaIndexTopK + kSlidingWindow = 2,176`.
- Added `--wave17-verify` in `tools/ernie55_gate3_live.cpp` (`failures = 0`, date-only
  `artifacts/gate3_live_wave17_verify_receipt.json`) and `--wave17-json` in
  `tools/ernie55_chart_gen.cpp` (preserving `--wave16-verify` and `--wave16-json`).
- **Live Silicon Verification (`logs/ernie55_fe_w17_final.log` & `logs/ernie55_fe_w17_prod.log`, Turns 9–10 @ `295K–318.1K` context):**
  - Turn 9 (`logs/ernie55_fe_w17_final.log`): `[ERNIE55-TREE]` logged **`124` tree steps**, **`36` Branch B wins (`29.0%`)**, and **`71` rescued tokens (`+1.97 tok/win`)** with `36.50 tok/s` at `299.7K`.
  - Turn 10 on the final hardened build (`2df074f`, `logs/ernie55_fe_w17_prod.log`, adaptive `BM=32/64` + 3 fixed LDS WAR barriers): **`149/149` blocks (`305,152` tokens) restored in `56.55 ms` (`5.397M tok/s`)**, `M=2,048` `mi50` dropped `558 -> 502 ms` (`711.4 tok/s` at `305.2K`), `[ERNIE55-TREE]` logged **`21/52` Branch B wins (`40.4%`, `+48` rescued tokens)**, and live decode reached **`44.58 tok/s`** (`840` tokens, `82.0%` SA) at `315.5K` and **`44.08 tok/s`** at `317.2K` — bringing combined Turns 9–10 `[ERNIE55-TREE]` totals to **`57/176` Branch B wins (`32.4%`)** and **`119` rescued tokens (`+2.09 tok/win`)**.
  - Suite 60 GPU parity: `hca_tree_min_cos = 1.0000000`, `dsa_tree_min_cos = 1.0000000`,
    `topk_tree = 2176/2176`, `glc_ar = ok`, `wave17_cli = ok`, `vram = 0 B`.

## 6. Continuous `:3081` Co-Engineering Trace & Gate Signoff Ledger

- **Continuous `:3081` Wave-17 Co-Engineering Archive (`session-71cf42a2`, `10` turns):** `84,000`
  JSONL events, `180` steps, `186` tool calls, **`318,109` peak uncompacted live context tokens**,
  `158,438` generated tokens, `0` compactions, `0` parse errors
  (`artifacts/dsh-session-71cf42a2-wave17-sanitized.zip`,
  `SHA-256: 40e6ce674c357477d5f1d8c70654043b9c837f208ab15d51473fe8243bd9d219`;
  `artifacts/dsh-session-71cf42a2-wave17-replay.md`,
  `SHA-256: ca49d443b174a54800b4fe9a7527e16ee8a3092dc24bbe234b55a5b4d5092808`; double-scrubbed
  `10/10` Zero-PII PASS with `0`-byte zip extra field / zero POSIX UID/GID metadata).
- **Mandatory Gates:** `make -j"$(nproc)"` clean (`-Wall -Wextra -Werror`, `-ffile-prefix-map`),
  `make audit-gfx906` (`355/355` zero-scratch, `120` HLUT4 + `235` core, `3,936` `fdot2` ops, `0`
  spills/trig/slc, `0` `.py` files), `./bin/ernie55_verify_unit` (`60/60` PASS across consecutive
  runs), `p150_ernie55_worker --self-test` (`100%` PASS), `./bin/ernie55_gate3_live --wave16-verify`
  & `--wave17-verify` (`failures = 0`), `./bin/ernie55_sanitize_verifier` (`10/10 PASS` in both
  `workspace` and `github` modes), `AER_TOTAL = 0` (`69` PCIe devices), `EDAC_UE = 0`, `0 B` net
  new GPU `hipMalloc`.
