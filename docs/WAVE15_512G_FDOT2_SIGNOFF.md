<!-- SPDX-License-Identifier: Apache-2.0 -->

# Wave-15 `v1.7.0-wave15-512g-fdot2` Engineering Signoff and Receipt

Release `v1.7.0-wave15-512g-fdot2` · workstation `SB-M5-P2-192G` · inside `the kitchen` for bespoke
ontology · host `AMD EPYC 7542` (`512 GiB` `8`-channel `3200 MT/s` ECC DDR4) · `5x AMD Radeon
Instinct MI50` `128 GiB` HBM2 + `2x Tenstorrent Blackhole P150A` `64 GiB` GDDR6.

This signoff records the Wave-15 progression over `v1.6.0-wave14-512g-8ch`: post-airflow thermal
and DMA baseline, Cut W15.1 (`v_dot2_f32_f16` + LDS-tiled `FlashIndexer`), Cut W15.2 (persistent
`/dev/shm/ernie55_weights_ddr4` CRC32C weight slab cache), Cut W15.3 (zero-host-sync
`hipStreamWaitEvent` `.kvblk` streaming + cooled `cost_w`), the standalone zero-cache C++17
downloader (`tools/ernie55_hf_pull.cpp`), and the unbroken `639,949`-token `:3081` co-engineering
session (`session-55d1fa0e-88e3-4b68-9846-c4476631f24c`, `compactions = 0`).

## 1. Post-airflow baseline

* Idle MI50 junction temperatures dropped `8-9 C` (`card0..card4`: `44 C / 41 C / 45 C / 40 C / 43 C`).
* Concurrent PCIe 4.0 x16 DMA held `67.95 GB/s` ALL-5 H2D and `63.21 GB/s` ALL-5 D2H with `0`
  replays, `AER_TOTAL = 0`, and `EDAC_UE = 0`.

## 2. Cut W15.1 — `v_dot2_f32_f16` + LDS-tiled `FlashIndexer` (`Suite 50`)

* Kernel `k_dsa_flashindexer_fdot2_lds_tile` (`64 x 64` tile, `20,480 B` LDS = `3 CTAs/CU` / `12`
  waves/CU, `68` VGPRs, `ScratchSize == 0`, `0` spills, `0 B` net new GPU VRAM).
* Gate-0 `Suite 50`: `min_cos = 1.0000000`, `set_mism = 0`, `1M` projection cut `1,347.5 ms ->
  454.0 ms` (`2.97x` speedup; `227.0 ms` at `512K`, beating the `360 ms` target).
* Live `:8052` silicon:
  * `pos0 = 407,552` (`m = 2,048`): `fi = 327 ms`, `694.6 tok/s` prefill (`2,948.4 ms`).
  * `pos0 = 509,952` (`m = 2,048`): `fi = 390 ms`, `640.0 tok/s` prefill (`3,200.0 ms`).
  * `pos0 = 624,640` (`m = 1,001`): `fi = 243 ms`, `515.5 tok/s` prefill (`1,941.7 ms`).
  * `pos0 = 639,457` (`m = 492`): `fi = 144 ms`, `389.1 tok/s` prefill (`1,264.6 ms`).

## 3. Cut W15.2 — Persistent `/dev/shm/ernie55_weights_ddr4` CRC32C Slab (`Suite 51`)

* Opt-in `111.06 GiB` CRC32C-verified weight slab (`src/ernie55_weights_shm.hpp`) streaming across
  `5` MI50s + host through `2 MiB` cacheable L3-hot WB stripes into write-only WC DMA staging
  buffers (`20`-thread `pread`).
* Gate-0 `Suite 51`: `[SUITE51] hdr=4096 rec=32 crc32c_16m=BIT_EXACT replay=5gpu+host tamper_rej=1
  fp_rej=1 vram=0 B`.
* Live warm daemon restart dropped **`158.2 s -> 29.1 s` (`5.44x`)**, moving `111.06 GiB` in
  `10,510.48 ms` (`11.35 GB/s`, `CRC32C = OK`, `NVMe = 0 B`), with `0 B` net new GPU VRAM
  (`free_mib = [410.0, 510.0, 322.0, 408.0, 1764.0]`) and **`320 GiB` DDR4 still available**
  alongside the `46.16 GiB` `/dev/shm/ernie55_kvblk_ddr4` arena.

## 4. Cut W15.3 — Zero-Host-Sync `.kvblk` + Post-Airflow `cost_w` (`Suite 52`)

* Replaced host-side stream waits in `mi50/ernie55_kvblk_cache.hpp` with GPU-side
  `hipStreamWaitEvent` (`kvblk_host_syncs = 0`).
* Recalibrated cooled minimax weights to `cost_w = {1.00, 1.11, 0.90, 0.91, 1.04}`: `mi50proxy`
  `469.44 -> 456.71 ms`, worst layer `12.166 -> 11.807 ms`, per-GPU spread `1.080 -> 0.389 ms`.
* Unit verifier `bin/ernie55_kvblk_verify`: `3/3 PASS` at **`9.30 GB/s`** (`1,063.9K tok/s` equiv).
* Live `:8052` restores:
  * Tier-1 DDR4: **`63,488` tokens (`31/31` blocks, `disk = 0`) in `14.56 ms` = `4,361.1K tok/s`**.
  * Tier-2 Dual-NVMe: **`387,072` tokens (`189/189` blocks) in `433.70 ms` = `892.5K tok/s`** (`crc = 0.88 ms`).
* Live `:8052` cold `pos0 = 0` prefill `1,974.8 ms` (`1,037.0 tok/s`, `A=391 B=64 CPP=<filesystem>`),
  live `:3081` decode peaked **`43.62 tok/s`** (`86.9%` SA acceptance) at `543,711` context tokens,
  sustaining **`639,949` uncompacted live tokens** (`compactions = 0`, `9,226` DSpark skips).

## 5. Standalone Pure-C++17 Zero-Cache Hugging Face Downloader

* Added `tools/ernie55_hf_pull.cpp` (`bin/ernie55_hf_pull`, `Apache-2.0`, `0` Python, `0` `-dev`
  libraries): multi-threaded HTTP/2 `206` byte-range downloader streaming the `157.65 GiB` (`103`
  files) checkpoint directly into the target directory with `0 B` `~/.cache/huggingface` duplication,
  automatic resume, tamper recovery, and standalone SHA-256 verification.

## 6. Gate Closure Summary

| Gate | Verified Result |
|---|---|
| `make audit-gfx906` | `345/345` zero-scratch kernels (`118` HLUT4 + `227` core, `3,568` `v_dot2_f32_f16` ops, `0` spills/trig/slc, `0` `.py` files) |
| `bin/ernie55_verify_unit` | `52/52` Gate-0 unit suites PASS (`-Wall -Wextra -Werror`) |
| `bin/ernie55_kvblk_verify` | `3/3` PASS (`9.30 GB/s`, `1,063.9K tok/s` equiv) |
| PCIe AER / ECC | `AER_TOTAL = 0` (`69` devices), `EDAC_UE = 0` |
| Net new GPU VRAM | `0 B` (`free_mib = [410.0, 510.0, 322.0, 408.0, 1764.0]`) |
| Zero-PII & Secret Gate | `10/10 PASS` (`0` hits in `--mode github` and `--mode hf`) |
| Sanitized `:3081` Session | `artifacts/dsh-session-55d1fa0e-wave15-sanitized.zip` (`199,698` events, `7` turns, `469` steps, `511` tools, `639,949` live prompt / `641,291` peak ctx, `359,334` output toks, `0` compactions, `SHA-256: b6075efa44b964a7b474e3b38d7f2c17af6515473f2662e6a46e3b6bc9b6b6be`) |
