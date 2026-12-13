# Stage 15 Turn 4 — `v1.9.5` Post-Cutover Production Verification Ledger

- **Release tag:** `v1.9.5-stage15-kolmogorov-dumitrescu`
- **Execution policy:** `GUI_ONLY_3081_NO_HEADLESS_BENCH` (all live model telemetry from the visible `:3081` session and `GET /health`; no headless `/v1/completions` loops)
- **Topology:** `SB-M5-P2-192G-ERNIE55-PREVIEW-HLUT4` — `5x AMD MI50` (`gfx906`) + `2x Blackhole P150A` (`TT-Metalium`), `SHM v4`
- **Hygiene:** Zero-Python (`.py` count `0`), classic `#ifndef` header guards, `-Wall -Wextra -Werror` clean, Full RELRO + PIE + NX, zero internal-canon literals, zero PII / host-mount paths. All paths below are repository-relative.


## 1. Task 4A — Production Binary Hardening & Post-Turn-3 Soundness

### 1.1 ELF64 hardening audit (`readelf -h -l -d`)

| binary | class | type | GNU_RELRO | BIND_NOW | GNU_STACK | sha256 |
|---|---|---|---|---|---|---|
| `bin/ernie55_fe` | ELF64 | `DYN (Position-Independent Executable file)` | present | `FLAGS: BIND_NOW`, `FLAGS_1: NOW PIE` | `RW` (non-executable) | `9172a18edca35bef2cfe011090ae0c791b24986bd43e09c22dfc0615860ac908` |
| `bin/p150_ernie55_worker` | ELF64 | `DYN (Position-Independent Executable file)` | present | `FLAGS: BIND_NOW`, `FLAGS_1: NOW PIE` | `RW` (non-executable) | `d5fedd08c0dadb2ce4bc94d60a57851e42fe53b5290fc7979cbe623edf3e3a15` |
| `build/stage15_verify/stage15_turn4_harness` | ELF64 | `DYN (Position-Independent Executable file)` | present | `FLAGS: BIND_NOW`, `FLAGS_1: NOW PIE` | `RW` (non-executable) | `55ec92628004707d45d6b62f2b392c598388eac9148edade2f88ee91178664eb` |

All three: `Machine: Advanced Micro Devices X86-64`, `GNU_STACK` permission column `RW` (no `E`), `GNU_RELRO` segment present, `BIND_NOW` + `FLAGS_1 NOW PIE` set.

### 1.2 Soundness verifier runs (all exit `0`)

| verifier | result |
|---|---|
| `build/stage15_verify/stage15_post_turn3_verifier --verify-repo .` | `{"status":"PASS","passed":18,"total":18,"violation":"none"}` — 18/18 gates (`t3a_flat_pair`, `t3a_dynamic_flat_toggle`, `t3a_pcre2_tl`, `t3a_24thr_seams`, `t3a_slab_cache`, `t3b_fi_rotary_ball`, `t3b_cs_sqrt_qnorm`, `t3b_ball_tight_and_full_mu`, `t3b_exact_kth_tau`, `t3b_radix_shift32_and_k_sub`, `t3b_multibatch_safe`, `t3b_persistent_cta_continue`, `t3b_runtime_fi_gate`, `t3b_dirty_full_pages_only`, `t3c_moe_coalesce`, `t3c_scale_param_safe`, `t3c_decode_only_and_mi50_split`, `t3d_zero_pii_ca09`) |
| `build/stage15_verify/stage15_fix_stage1_chat_prefix --selftest` | `PASS: Stage15 Chat Prefix S_0 Reset Hardener \| idempotency & S_0 replay invariance verified` |
| `build/stage15_verify/stage15_turn4_harness --selftest` | `PASS: Stage15 Turn4 Live Bench & DHF Gate Harness \| http_json=PASS \| cc1_jsonl_audit=PASS (sha512=5e07347d6a0f3a2a) \| pii_reject=PASS \| ca17_zip_eocd=PASS` |
| `build/stage15_verify/stage15_harden_stage3 --selftest` | `PASS: Stage15 Post-Turn-3 Stage3 HIP+Runtime Hardener \| 500/500 radix-select bit-exact \| B_sc=1,4,8 0-FN top-2048 verified \| idempotency=PASS` |

### 1.3 `S_0` subspace-reset prefix-invariance fix

`src/ernie55_stage1_ingest.hpp` now exposes `reset_subspace_keep_warm_slabs()` and calls it at entry to `pre_ingest_chat_body()`. The online subspace `Q_r` (the `S_0` conditioning field) is reset per request while the warm `.kvblk` slab manifest and the L0 line table are preserved, so:

- the L1 covering decision is a function of the *current* payload only (no cross-turn atom carry-over), and
- previously emitted `.kvblk` positions are never recomputed (`O_1..O_t` stays bit-identical).

This is what allows the `v1.9.4`-born `:3081` session to restore all `180/180` `.kvblk` blocks (`368,640` tokens) from `/dev/shm/ernie55_kvblk_ddr4` without retroactive chat compaction. The hardener self-test proves idempotency and `S_0` replay invariance (`PASS`).

### 1.4 Pre-cutover baseline vs live `:8052/health`

| metric | pre-cutover baseline | live Turn 4 | note |
|---|---|---|---|
| `ddr4_expert_spill_bytes` | `0` | `0` | invariant holds |
| `p150_attached` | `true` | `true` | 2x P150A attached |
| `max_kv` | `1048576` | `1048576` | full 1M context |
| `seq_len` | `370926` | `388791` | session advanced |
| `kvblk_ddr4_used` | `180` | `557` | warm slabs restored + session growth (capacity `2048`) |
| `ctx_read_tier` | `VRAM` | `VRAM` | — |
| `ctx_read_tokens` | `368805` | `386853` | 368,640-token warm prefix + tail |
| `ctx_read_tok_s` | `2.55e9` | `1.25e8` | live-dependent |
| `p150_mxint8_prefill_calls` | `5038` | `754` | per-process counter (restart resets) |
| `stage3_moe_coalesce_calls` | `0` | `36162` | Stage 3C active on every draft row |
| `p150_strassen49_l1_kib_m64` | `174.0` | `174.0` | sealed pre-trace |
| `p150_strassen49_l1_kib_m256` | `585.0` | `585.0` | sealed pre-trace |
| `p150_mxint8_ring_bytes` | `4325376` | `4325376` | 2 rings x 4,325,376 B |
| `last_prefill_tok_s` | `349.10` | `329.38` | live |
| `last_decode_tok_s` | `26.05` | `27.76` | live |
| MI50 free VRAM (MiB) | `408 / 508 / 322 / 408 / 1764` | `634 / 726 / 584 / 628 / 1892` | headroom per device |

`compactions == 0` is asserted by the cutover receipt (not exposed by `/health`).


## 2. Task 4B — Quantitative Stage 1–3 Receipts

Source: `build/stage15_verify/stage15_b1_b4_receipt.json` (live CPU-only `POST /v1/ingest/mmap`, `delta = 0.28`).

### 2.1 Stage 1A/1B — `kd_canonical` (default) vs `lam_static` (legacy)

| input | bytes in → out | prune | `numerical_rank_r` | `kappa_2(Q_r)` | `qr_orth_err` | anchors | scan MB/s |
|---|---|---|---|---|---|---|---|
| `src/ernie55_tokenizer.cpp` | `96799 → 67612` | `30.15%` | `46` | `1.000000000000001` | `1.89e-16` | `125` | `18.77` |
| `mi50/ernie55_core_kernels.hip` | `570796 → 265934` | `53.41%` | `48` | `1.000000000000001` | `1.93e-16` | `513` | `16.94` |
| `mi50/ernie55_runtime.cpp` | `752944 → 600355` | `20.27%` | `48` | `1.000000000000001` | `1.93e-16` | `215` | `18.54` |
| `build/stage15_verify/cluster_expr.tsv` | `371256 → 48766` | `86.86%` | `48` | `1.000000000000001` | `1.93e-16` | `1` | `15.25` |
| `lam_static` baseline (`mi50/ernie55_runtime.cpp`) | `752944 → 629499` | `16.39%` | `0` | `1.0` | `0.0` | `0` | `73.33` |

`kd_canonical` dominates on pruning (`+3.9 .. +70.5` points) at the cost of scan throughput; `max_folded_residual <= eps_mirsky = 0.62` and `maximal_partial_sum_sup <= maximal_envelope = 1.35` hold on every input.

### 2.2 Stage 1C — hardened 24-thread cylinder BPE (0-token divergence)

| input | bytes | tokens | divergence | legacy serial | cold parallel | warm (slab cache) | 1-line edit |
|---|---|---|---|---|---|---|---|
| `mi50/ernie55_runtime.cpp` | `750761` | `207592` | `0` | `8212.06 ms` | `19.99 ms` | `0.44 ms` | `4.41 ms` |
| `mi50/ernie55_core_kernels.hip` | `571487` | `202472` | `0` | `9256.36 ms` | `23.85 ms` | `0.22 ms` | `5.51 ms` |
| `build/stage15_verify/cluster_expr.tsv` | `371256` | `229625` | `0` | `17473.62 ms` | `54.82 ms` | `0.18 ms` | `37.53 ms` |

Cold-parallel speedups: `411x`, `388x`, `319x`; warm slab-cache speedups: `18.7K x`, `41.4K x`, `97.1K x`.

### 2.3 Stage 2 — `2x P150A` `CB0..CB6` + `Strassen-49` + `MXINT8`

| metric | value |
|---|---|
| L1 `CB0..CB6` at `M=64` | `174.0 KiB` (of `1536 KiB`, after `262144 B` firmware reserve) |
| L1 `CB0..CB6` at `M=256` | `585.0 KiB` |
| `Strassen-49` MAC ratio (incl. entrywise COO carry) | `0.7722x` |
| classical INT8 bit diff / causal prefix leak | `0 bit` / `0 bit` |
| `MXINT8` ring bytes (2 rings) | `4325376` |
| `MXINT8` payload ratio vs BF16 | `1.9394x` |
| `MXINT8` min round-trip cosine | `0.99998307` |
| decode `M <= 8` lossless BF16 | `true` |
| decode traces pre-captured | `27/27` |

### 2.4 Stage 3 — physical `gfx906` silicon

| metric | value |
|---|---|
| post-Turn-3 source gates | `18/18 PASS` |
| `make audit-gfx906` kernels | `359` |
| kernels with scratch > 0 / spills | `0` / `0` |
| `fdot2` ops | `3936` |
| radix `k`-th select (`k=32`) exact / sentinel | `true` / `-1.0e30` |
| FlashIndexer 180-CTA `B_sc` / `min_hist` | `5` / `16417` |
| pages skipped / total | `216 / 256` |
| false negatives / surviving max diff | `0` / `0.0e+00` |
| MoE `mi50_limit=318` row-0 bit-exact | `true` |
| pruned P150A routes / `max_orig_sum_err` | `19` / `9.267e-08` |


## 3. Task 4C — Continuous Change-Control (`CC-1..CC-3` / `CA-17`)

| gate | result |
|---|---|
| `./bin/california_statutory_verifier --self-test-ca17` | `[CA-17-SELF-TEST] clean_zip=PASS pii_path_rejected=PASS truncated_eocd_rejected=PASS overall=PASS` |
| full 17-gate run with a real sanitized session ZIP | `[CA-STATUTORY-VERIFIER-V3] ab2013_items=12/12 gates=17 dhf_zip=verified sha512_prefix=5bc06d16ac123b9b status=PASS` |
| `CA-01-CMIA` … `CA-17-CONTINUOUS-DHF` | `17/17 PASS` (all `[PASS]` lines) |
| `build/stage15_verify/ca17_turn4_receipt.json` | `gates_passed=17`, `gates_total=17`, `overall_pass=true`, `dhf_zip_status=verified`, `ab2013_section_3111_items_verified=12`, `continuous_change_control_gates=["CC-1","CC-2","CC-3"]` |
| `find . -name '*.py'` | `0` |


## 4. Turn 4 Summary

| area | result |
|---|---|
| Production hardening | `3/3` ELF64 `DYN (PIE)` + `GNU_RELRO` + `BIND_NOW` + `GNU_STACK RW` |
| Post-Turn-3 soundness | `18/18 PASS`, `violation: none` |
| `S_0` prefix-invariance fix | `PASS` (idempotency + replay invariance) |
| Stage 1A/1B ingest | `kd_canonical` default, `20.27–86.86%` pruning, `kappa_2 = 1.0`, `orth_err <= 1.93e-16` |
| Stage 1C tokenizer | `0` divergence, up to `411x` cold / `97.1K x` warm |
| Stage 2 | `174.0 / 585.0 KiB` L1, `0.7722x` MACs, `1.9394x` MXINT8, `0` bit diff |
| Stage 3 silicon | `216/256` pages skipped, `0` FN, `0.0` diff, `9.267e-08` sum error |
| Live `:8052` | `ddr4_expert_spill_bytes=0`, `p150_attached=true`, `max_kv=1048576`, `kvblk_ddr4_used=557/2048` |
| CA-17 / CC-1..CC-3 | `17/17 PASS`, `ab2013 12/12`, `dhf_zip=verified` |
| Zero-Python | `0` `.py` files |
