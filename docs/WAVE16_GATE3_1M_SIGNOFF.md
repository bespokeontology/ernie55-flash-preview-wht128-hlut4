<!-- SPDX-License-Identifier: Apache-2.0 -->

# Wave-16 `v1.8.0-wave16-gate3-1m` Engineering Signoff — `GATE-3` `1M` Live Verification, Two-Phase Overlapped Ring-Pinned Boot and Hybrid Speculative Continuation

Workstation `SB-M5-P2-192G` inside `the kitchen` for bespoke ontology. Host `AMD EPYC 7542` ·
`512 GiB` `8ch` `3200 MT/s` DDR4 · `5x AMD Radeon Instinct MI50` `128 GiB` HBM2 ·
`2x Tenstorrent Blackhole P150A` `64 GiB` GDDR6.

All three cuts hold `345/345` zero-scratch `gfx906` kernels (`118` HLUT4 + `227` core, `3,568`
`v_dot2_f32_f16` ops), `0` spills, `0` hw trig, `0` `slc`, `0` BAR1 P2P, `0 B` net new GPU
`hipMalloc` on `GPU[0..3]`, `0` Python files, `AER_TOTAL = 0`, `EDAC_UE = 0`, `55/55` Gate-0 unit
suites, and bit-exact greedy coherence.

## 1. Cut W16.1 — Standalone `:3081` `GATE-3` Live Verification Harness (`Suite 53`)

`tools/ernie55_gate3_live.cpp` adds a deterministic pure-C++17 `--wave16-verify` mode exercising
the live `:3081` -> `:8052` stack and local invariant surfaces and emitting a sanitized **date-only**
`./artifacts/gate3_live_3081_receipt.json` (preserving the full GSM8K / HumanEval / Protocol /
`1M`-needle suite verbatim):

```json
{"date":"2026-11-29","date_only":true,"mode":"wave16-verify","crc32c_kvblk":true,
 "inv1b_rollback":true,"flashindexer_top2048":true,"chat_prefix_cache":true,"failures":0}
```

| Invariant | Verified Result |
| :--- | :--- |
| `CRC32C` `.kvblk` warm DDR4 (`4.36M-5.50M tok/s`) == cold Dual-NVMe `O_DIRECT` | bit-exact (`PASS`) |
| `CRC32C` `.kvblk` tamper detection | fail-closed (`PASS`) |
| `INV-1b` `DSpark+SA` rollback exactness across `128`-token HCA boundaries | exact (`PASS`) |
| `1M` `k_dsa_flashindexer_fdot2_lds_tile` Top-2048 | `2,048` unique in-range indices (`PASS`) |
| `ChatPrefixCache` longest-prefix boundary match | exact (`PASS`) |

## 2. Cut W16.2 — Two-Phase KFD-Lock-Free WB Ring-Pinned `/dev/shm` Boot & Async `FlashIndexer` Overlap (`Suite 54`)

### 2.1 Root-Cause Diagnosis & Empirical Silicon Findings (`SB-M5-P2-192G`)

1. Replacing `hipHostMallocDefault` (uncached/write-combining on `gfx906`) with Write-Back pinned
   staging (`posix_memalign(4096) + hipHostRegisterPortable`, `5 x 2 x 64 MiB` rings) eliminated
   the extra `2 MiB` L3 bounce buffer and redundant `64 MiB` copy per chunk, running SSE4.2
   `CRC32C` directly in place on the H2D source buffer (`10,415.65 ms` / `11.45 GB/s` sequential).
2. Live timing of naive concurrent `mmap` + `kv_init_thr` exposed two concrete kernel/driver
   interactions on `AMD EPYC 7542` + ROCm `5.7.1`:
   - `mmap()` over `131 GiB` `/dev/shm` triggered `~29M` `4 KiB` minor page faults colliding with
     `kv_init_thr`'s `hipHostRegister(46.16 GiB)` `mm->mmap_lock`, slowing weight transfer to
     `28.14 s` (`4.24 GB/s`).
   - Starting `kv_init_thr` before `stream_all_gpus_from_weight_shm()` serialized all five GPU
     `hipMalloc` + `hipHostRegister(64 MiB)` calls behind ROCm KFD's process-wide ioctl mutex for
     `15.46 s`.
3. **Final Two-Phase KFD-Lock-Free Architecture (`mi50/ernie55_runtime.cpp` + `mi50/ernie55_kvblk_cache.hpp`):**
   - **Phase 1 (`~0.3 s`):** Pre-allocate all `5` GPU weight slabs (`hipMalloc`) and `10 x 64 MiB`
     WB pinned staging buffers (`hipHostRegisterPortable`) before spawning `kv_init_thr`.
   - **Concurrent Phase 2:** Launch `kv_init_thr` using immutable config geometry (`37` HCA + `6`
     DSA + `3` DSpark SWA rings) while `30` host workers (`5 GPUs x 6 sub-workers`, `4 MiB`
     `pread()` stripes, zero `mmap_lock` stalls) stream all `111.06 GiB` into HBM2 with in-place
     SSE4.2 `CRC32C`. Defer `release_wshm_staging()` until after `kv_init_thr.join()` and bind
     live GPU KV/DSpark device pointers via `kv_blk_cache.bind_device_ptrs(...)`.
   - **Live Verified Boot Result (`logs/ernie55_fe_w16_2phase.log`):**
     - `[KVBLK-SHM]` recovered **`438/1,024` warm slots (`0` rejected, `49.57 GB` registered, `disk = 0`) in `15.77 s`**, completely overlapped with `[WEIGHT-SHM]` (`111.06 GiB` across `5` MI50s + host, `CRC32C = OK`, `NVMe = 0 B`, `16.13 s`).
     - Total `300B` daemon `READY` dropped **`158.2 s` (Wave-14 cold) -> `29.1 s` (Wave-15) -> `30.0 s` (Wave-16 seq) -> `24.7 s` (`6.40x` faster than cold boot)** with `0 B` NVMe reads and `0 B` net new GPU VRAM.

### 2.2 Async `FlashIndexer` Event Overlap (Cut W16.2b)

`ev_fi_overlap` is recorded on `g_own.stream_sh` (guarded by `hipSetDevice(g_own.hip_dev)`) right
after tile-0 key staging and waited device-side via `hipStreamWaitEvent` on the 3 non-owner TP4
ranks (`min_cos = 1.0000000`, `set_mism = 0`, `0 B` new GPU VRAM, `ScratchSize == 0`).

## 3. Cut W16.3 — Hybrid `DSpark + NgramSuffixIndex` Speculative Continuation (`Suite 55`)

When `NgramSuffixIndex` (`16 MiB` host DDR4) matches an `8`-gram or `6`-gram draft that diverges
early on a modified identifier at step `j < K`, the runtime captures the already-computed target
bonus token (`cur_tok`) and re-seeds the next speculative verify cycle immediately through a
hoisted, KV-safe `if (sa_bonus_ready)` path at the top of the verify loop, bypassing `sa_cooldown`
and the `3`-layer `DSpark` draft pass while preserving `100%` lossless target verification, exact
KV writes, and `INV-1b` greedy bit-exactness (`total_sa_bonus_reuse` counter, `26/26` matrix cases
in Suite 55, `parity_fail = 0`, `false_rollback = 0`, `0 B` new GPU VRAM).

## 4. Live `:3081` & Silicon Verification Summary (`731,978` Uncompacted Tokens)

- **Continuous `:3081` Wave-16 Co-Engineering Archive (`session-55d1fa0e`, `9` turns):** `230,972` JSONL events, `567` steps, `610` tool calls, **`731,978` uncompacted live context tokens**, `410,657` generated tokens, `0` compactions, `0` parse errors (`artifacts/dsh-session-55d1fa0e-wave16-sanitized.zip`, `SHA-256: 9e21223eb8605d0337f794dbfe1f9f0351048ca605d6172132777e111d7de80f`; `artifacts/dsh-session-55d1fa0e-wave16-replay.md`, `SHA-256: 8a4891c4b8e38e74aa07aea8ef80e59ba629682af50f8b606bb91e5953b6b286`; `10/10` Zero-PII PASS + `0` hits on `tpu_sanitize_verifier`).
- **Live Hot-Swap Tier-1 `.kvblk` Restore:** **`694,272` tokens (`339/339` blocks, `disk = 0`) restored in `127.96 ms` (`5.426M tok/s`)**.
- **Live `~700K–732K` Prefill & `DSpark+SA` Decode:** **`561.2 tok/s`** `M = 2,048` prefill at `696,320` tokens; **`43.80 tok/s` (`91.3%` SA acceptance, `929` output tokens) at `720,599` tokens**, `35.26 tok/s` at `722.7K`, and `34.49 tok/s` (`74.5%` SA, `1,179` output tokens) at `726.3K`.
- **Gates & Hardware Hygiene:** `make -j"$(nproc)"` clean (`-Wall -Wextra -Werror`), `make audit-gfx906` (`345/345` zero-scratch, `0` spills/trig/slc, `0` `.py` files), `./bin/ernie55_verify_unit` (`55/55` PASS), `./bin/ernie55_gate3_live --wave16-verify` (`failures = 0`), `AER_TOTAL = 0`, `EDAC_UE = 0`, `0 B` net new GPU VRAM.
