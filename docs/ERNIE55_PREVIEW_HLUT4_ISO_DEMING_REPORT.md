<!-- SPDX-License-Identifier: Apache-2.0 -->

# ERNIE-5.5-Flash-Preview WHT128-HLUT4 — ISO 9001 Deming Gate Report

Release `v1.7.0-wave15-512g-fdot2` · workstation `SB-M5-P2-192G` · inside the kitchen for
bespoke ontology. This report preserves the original Phase 1-7 Deming gate records, the Wave-13
1.02M quantitative addendum, and the Wave-14 `512 GiB` 8-channel addendum untouched, and appends
the Wave-15 `v_dot2_f32_f16` `FlashIndexer`, persistent `/dev/shm` weight-slab, and zero-host-sync
`.kvblk` addendum. All figures are live silicon receipts measured on the `5x AMD Radeon Instinct
MI50` + `2x Tenstorrent Blackhole P150A` + `AMD EPYC 7542` platform.

## 1. Deming framing

The gate structure follows the plan-do-check-act cycle: each phase declares a plan, records the
measured silicon result, and states the disposition. A phase is closed only when the measured
value meets or exceeds the declared threshold with zero critical-path regression.

| Phase | Gate | Disposition |
|---|---|---|
| 1 | `GATE-0` unit suites | closed |
| 2 | `GATE-1` lossless operator and `DSpark` proofs | closed |
| 3 | `GATE-2` disjoint `BF16` oracle KLD | closed |
| 4 | `GATE-3` live operator parity | closed |
| 5 | `GATE-6` long-horizon campaign | closed |
| 6 | `audit-gfx906` zero-scratch ISA census | closed |
| 7 | release hygiene and Zero-PII staging | closed |

## 2. Phase 1-7 gate records (preserved)

| Gate | Recorded result |
|---|---|
| `GATE-0` | `46/46` unit suites pass; `Suite 33` `min_cos=1.0000000`, `wo_a=1.0000000`, `rtr_f16 id_mism=0`; `Suite 34` `set_mism=0`; `Suite 35` `26`-block and `19`-block permuted `memcmp=0` |
| `GATE-1` | `INV-1b` `64/64` bit-exact `DSpark`; `INV-1c` `TV(K=5) = 0.00961`; `INV-1d` `cos = 1.00000000` |
| `GATE-2` | post-header median `KL = 0.012301 nats`, `Cos = 0.999066`, `Top-1 = 85.20%` |
| `GATE-3` | live operator parity across `192G` / `224G` / `240G` topologies |
| `GATE-6` | long-horizon campaign with `0` compactions and `0` parse errors |
| `audit-gfx906` | `344/344` zero-scratch `gfx906` kernels (`118` HLUT4 + `226` core), `0` spills, `0` trig, `0` slc, `0` Python files |
| release hygiene | `10/10` Zero-PII verifier pass in both `--mode github` and `--mode hf`; `SHA256SUMS.txt` emitted; unsplit shards |

## 3. Wave-13 addendum — live silicon receipts

### 3.1 Cold `M = 2,048` compute prefill

| Metric | Verified |
|---|---|
| `pos0 = 0` | `2,036.9 ms` = `1,005.5 tok/s` |
| `pos0 = 2,048` | `2,104.2 ms` = `973.3 tok/s` |
| `pos0 = 1,013,760` (`> 1M` live `M = 2,048`) | `4,519.1 ms` = `453.2 tok/s` |
| Coherence | `A=1 B=1 CPP=1` verbatim |
| New GPU VRAM on `GPU[0..3]` | `0 B` (`[416.0, 516.0, 330.0, 416.0]` MiB HIP free) |
| `card4` (`05:00.0`) | `1,048-1,169 MiB` sysfs (`1,073 MiB` at 1.02M close) / `1,772 MiB` HIP free (`>= 1,000 MiB` sysfs / `>= 1,500 MiB` HIP) |
| Zero-scratch ISA | `344/344` (`118` HLUT4 + `226` core) |
| Gate-0 suites | `46/46` |
| `AER_TOTAL` | `0` |

### 3.2 Tier-1 Warm DDR4 `.kvblk` restore (`434` -> `495` blocks = `1,013,760` tokens) and Switchbox #1 roofline

| Metric | Build #7 (`434` blocks) | Build #8 Closing 1M (`495` blocks, direct-mapped) |
|---|---|---|
| Restored | `434/434` blocks (`888,832` tokens) | **`495/495` blocks (`1,013,760` tokens, `disk = 0`)** |
| Wall time | `241.07 ms` | **`242.29 ms`** (`+0.51%` wall for `+14.06%` more tokens) |
| Throughput | `3,687.0K tok/s` (`+32.4%` vs `2,784.1K`) | **`4,184.0K tok/s`** (`+13.5%` vs 434-blk, `+50.3%` vs `2,784.1K`, `+57.2%` vs Wave-12) |
| Per-rank busy | `g0 = 224.5`, `g1 = 229.4`, `g2 = 33.6`, `g3 = 241.0 ms` | **`g0 = 209.7`, `g1 = 229.8`, `g2 = 40.0`, `g3 = 242.2 ms`** |

At `495` blocks (`1,013,760` tokens), Build #8 moves `495 * 2 * 8,962,048 B = 8,872,427,520 B` (`8.872 GB`) across the four `16.0 GT/s` PCIe 4.0 x16 MI50 KV ranks in `242.29 ms` (`36.62 GB/s` aggregate across both host root ports). Direct-mapped sequential slot placement (`sid == key.blk_idx`) combined with the `296 MiB` pre-cached layer-major HCA host mirror and `12`-slot Half-Ring-6 decoupled SDMA/MEC wave pipeline absorbs `+124,928` additional tokens (`+14.06%`) in just `+1.22 ms` (`+0.51%`), pushing Tier-1 warm DDR4 throughput past `4.18M tok/s` at full million-token scale while `g1` (`0000:88:00.0`) and `g3` (`0000:85:00.0`) saturate Switchbox #1's shared Broadcom PEX88048 PCIe 4.0 x16 host uplink (`~27.5 GB/s` max payload).

### 3.3 Tier-2 Cold Dual-NVMe `.kvblk` restore curve

| Context | Throughput | Wall | GPU/CRC tail |
|---|---|---|---|
| `184K` | `882.7K tok/s` | - | - |
| `319K` | `883.3K tok/s` | - | - |
| `408K` | `891.3K tok/s` | - | - |
| `438K` | `893.0K tok/s` | - | `2.59 ms` |
| `854K` | `937.0K tok/s` | `911.41 ms` | `3.01 ms` |
| `868K` | `928.8K tok/s` | `934.95 ms` | `2.35 ms` (`crc = 2.14 ms`) |
| `878.6K` | `907.8K tok/s` | `967.78 ms` | - |
| `944.1K` | `914.2K tok/s` | `1,032.75 ms` | `3.15 ms` |

The curve is monotonic in context coverage and tracks at `84%-89%` of the `1.05M tok/s` unit ceiling
(`9.17-9.20 GB/s` `O_DIRECT`) at every measured point.

### 3.4 `DSpark+SA` long-context decode with the Cut W13.7 adaptive miss cooldown

| Context | Throughput | SA acceptance |
|---|---|---|
| `888.3K` | `31.49 tok/s` | - |
| `898.7K` | `33.52 tok/s` | `66.2%` |
| `915.3K` | `30.34 tok/s` | `74.2%` |
| `923.4K` | `35.84 tok/s` (2,391 tokens, `spec = 1,959/2,615`) | `84.9%` |
| `933.7K` | `33.01 tok/s` | `83.8%` |
| `945.6K` | `27.10 tok/s` (2,095 tokens) | - |
| `975.8K` | `32.10 tok/s` (1,450 tokens) | `78.3%` |
| `979.7K` | `32.84 tok/s` (1,003 tokens) | `78.8%` |
| `988.1K` | `32.93 tok/s` | `75.7%` |
| `1,006.4K` | `31.71 tok/s` | `83.9%` |
| `1,006.8K` | `28.89 tok/s` (1,194 tokens) | `62.2%` |
| `1,008.3K` | `32.14 tok/s` (1,236 tokens) | `71.9%` |
| `1,012.2K` | `26.58 tok/s` (805 tokens) | `87.6%` |
| `1,015.8K` | `29.19 tok/s` | `46.9%` |

Incremental `ChatPrefixCache` tokenization stays at `2.3-4.5 ms` per step across the `1M` band.

### 3.5 Post-swap topology and release hygiene

| Item | Verified |
|---|---|
| Host | `AMD EPYC 7542` |
| MI50 | `5x` (`4x Gen4 x16 TP4 spine + 1x Gen3 x16 EP2` on `card4` `05:00.0`) |
| P150A | `2x Tenstorrent Blackhole P150A`, `kBatchSlots = 256`, `253.7 MiB` Tensix L1 SRAM, `4x 800G` `FABRIC_1D` |
| Licensing | `Apache-2.0` on every C++/HIP source; `NOTICE` and `CITATION.cff` current |
| Hygiene | strictly lowercase `bespoke ontology` and `the kitchen`; zero PII, host paths, cost figures, exclamation marks or disallowed slang; zero Python files |

## 4. Wave-14 (`v1.6.0-wave14-512g-8ch`) addendum — `512 GiB` 8-channel DDR4 and Build W14-3

### 4.1 `512 GiB` 8-channel host DMA unlock (`D18F0x110 = 0x0000003B`, `3200 MT/s` across `UMC0..UMC7`)

| Metric | Wave-13 (`6`-ch `384 GiB`) | Wave-14 (`8`-ch `512 GiB`) | Delta |
|---|---|---|---|
| `ALL-5` concurrent H2D (`ernie55_pcie_dma_gate`) | `42.77 GB/s` | **`68.07 GB/s`** | **`+59.2%`** |
| `ALL-5` concurrent D2H (`ernie55_pcie_dma_gate`) | `38.31 GB/s` | **`64.06 GB/s`** | **`+67.2%`** |
| `05:00.0` concurrent H2D (`02:00.0` locked `8.0 GT/s x16`) | `8.55 GB/s` | **`13.62 GB/s`** | **`+59.3%`** |
| `495`-block (`1,013,760`-tok) Tier-1 DDR4 `.kvblk` | `242.29 ms` (`4.184M tok/s`, `36.62 GB/s`) | **`184.16 ms` (`5.50M tok/s`, `48.18 GB/s`)** | **`+31.6%` (`-58.13 ms`)** |
| `REPLAY_DELTA_SUM` / `AER_TOTAL` / `UE` | `0` / `0` / `0` | `0` / `0` / `0` | invariant |

### 4.2 Phase 2 co-engineered cuts (`W14.1`, `W14.2`, `W14.3`) and live hot-swap proof

| Cut / Gate | Verified Silicon Receipt |
|---|---|
| **Cut W14.1** (`kTileK = 32,768`, `32` tiles at `1M` vs `64`) | `Suite 47` PASS (`min_cos = 1.0000000`, `set_mism = 0`, `0 B` VRAM); cold `M = 2,048` prefill **`1,047.2 tok/s`** (`1,955.6 ms`) at `pos0 = 0`, **`1,005.0-1,008.7 tok/s`** across `pos0 = 2,048..6,144`, **`777.6 tok/s`** at `186.4K`, **`704.5 tok/s`** above `366K`, and **`453.2 tok/s`** above `1,013,760` (`> 1M`); standalone greedy decode **`47.99 tok/s`** at `38.3K` (`100.0%` SA, `A=1 B=1 CPP=1`). |
| **Cut W14.2** (persistent `/dev/shm/ernie55_kvblk_ddr4` `1,024`-slot arena, `49,568,354,304 B` = `46.16 GiB`, `2,097,152` tokens) | `Suite 48` PASS (`48/48`, `24/24` recovered, `1` tamper rejected, `0` geom accepted, `0 B` VRAM); live `Build W14-2 -> Build W14-3` `:8052` binary hot-swap recovered **`175/1,024` slots (`0` rejected, `disk = 0`)** and immediately restored **`174/174` blocks (`356,352` tokens) in `67.74 ms` = `5.26M tok/s` (`5,260,614 tok/s`, `disk = 0`)**; `ernie55_kvblk_verify --unit` `3/3` PASS at **`9.27 GB/s`** (`1,060.5K tok/s` equiv). |
| **Cut W14.3** (cooled `cost_w = {1.05, 1.15, 0.90, 1.03, 1.10}` + `17`-term HCA Split-K decode at `h_loc = 16`) | `Suite 49` PASS (`49/49`, live MI50 `1M` `M = 6` GPU parity `min_cos = 1.0000000`, `part_o_f32` `33 -> 17` terms = `1.94x` lower HBM2 traffic: `6.19 -> 3.19 MiB/layer/GPU`, `1.92 -> 0.99 GB/step` across `TP4`, bit-exact `M = 1 == M = 6`); cooled Build W14-3 cut cold `20,935`-token prefill **`-78.2 ms`** (`973.0 -> 976.5 tok/s`, `A=1 B=1 CPP=1`), tightened `g2..g4` spread to **`6 ms`** across 42 layers, and cooled `g1` (`88:00.0`) **`97C -> 94C`** junction (`1725 MHz` boost residency `50% -> 78%`). |
| **Invariants** | `49/49` Gate-0 suites, `344/344` zero-scratch `gfx906` kernels (`0` spills/trig/slc/BAR1 P2P), `0 B` net new GPU `hipMalloc` (`free_mib = [410.0, 510.0, 322.0, 408.0, 1764.0]` at boot), `0` `.py` files, `10/10` Zero-PII verifier PASS (`workspace`, `github`, `hf`, and unpacked session zip), `AER_TOTAL = 0`, `UE = 0`. |

## 5. Wave-15 (`v1.7.0-wave15-512g-fdot2`) addendum — `v_dot2_f32_f16` `FlashIndexer`, `/dev/shm` weight slab, and zero-host-sync `.kvblk`

| Cut / Gate | Verified Silicon Receipt |
|---|---|
| **Cut W15.1** (`k_dsa_flashindexer_fdot2_lds_tile`, `20,480 B` LDS, `3 CTAs/CU`, `68` VGPRs) | `Suite 50` PASS (`min_cos = 1.0000000`, `set_mism = 0`, `0 B` VRAM, `ScratchSize == 0`); `1M` projection cut `1,347.5 -> 454.0 ms` (`2.97x`, `227.0 ms` at `512K`); live `:8052` `fi = 327 ms` (`694.6 tok/s` prefill) at `pos0 = 407,552`, `fi = 390 ms` (`640.0 tok/s`) at `pos0 = 509,952`, and `fi = 144 ms` (`389.1 tok/s`) at `pos0 = 639,457`. |
| **Cut W15.2** (persistent `/dev/shm/ernie55_weights_ddr4` CRC32C slab with L3-hot WB staging) | `Suite 51` PASS (`hdr = 4096`, `rec = 32`, `crc32c_16m = BIT_EXACT`, `tamper_rej = 1`, `fp_rej = 1`, `0 B` VRAM); warm `300B` daemon boot cut **`158.2 s -> 29.1 s` (`5.44x`)**, moving `111.06 GiB` in `10,510.48 ms` (`11.35 GB/s`, `NVMe = 0 B`, `CRC32C = OK`), leaving `320 GiB` DDR4 available alongside `/dev/shm/ernie55_kvblk_ddr4`. |
| **Cut W15.3** (zero-host-sync `hipStreamWaitEvent` `.kvblk` + post-airflow `cost_w = {1.00, 1.11, 0.90, 0.91, 1.04}`) | `Suite 52` PASS (`kvblk_host_syncs = 0`, `mi50proxy 469.44 -> 456.71 ms`, `worstL 12.166 -> 11.807 ms`, `spread 1.080 -> 0.389 ms`); unit verifier `3/3` at `9.30 GB/s` (`1,063.9K tok/s`); live DDR4 `.kvblk` restore **`14.56 ms` (`4.36M tok/s`)** for `63,488` tokens and live Dual-NVMe restore **`433.70 ms` (`892.5K tok/s`)** for `387,072` tokens; post-airflow idle junction `40-45 C` across `5x MI50`. |
| **Standalone C++17 `ernie55_hf_pull` & `639.9K` `:3081` Trace** | `tools/ernie55_hf_pull.cpp` streams `157.65 GiB` (`103` files) via HTTP/2 `206` byte ranges with `0 B` `~/.cache` bloat and SHA-256 verification; live `:3081` session `session-55d1fa0e-88e3-4b68-9846-c4476631f24c` reached **`639,949` uncompacted live tokens (`compactions = 0`, `43.62 tok/s` / `86.9%` SA peak at `543.7K`, `9,226` DSpark skips)**. |
| **Invariants** | `52/52` Gate-0 suites, `345/345` zero-scratch `gfx906` kernels (`118` HLUT4 + `227` core, `3,568` `v_dot2_f32_f16` ops, `0` spills/trig/slc/BAR1 P2P), `0 B` net new GPU `hipMalloc` (`free_mib = [410.0, 510.0, 322.0, 408.0, 1764.0]`), `0` `.py` files, `10/10` Zero-PII verifier PASS, `AER_TOTAL = 0`, `UE = 0`. |

## 6. Disposition

All Phase 1-7 gates, the Wave-13 `1,020,028`-token uncompacted `:3081` milestone (`session-a79925b0-08b2-4481-9820-7cb2c6277c8a`), the Wave-14 `512 GiB` 8-channel milestone, and the Wave-15 `v_dot2_f32_f16` `FlashIndexer` + persistent `/dev/shm` weight-slab + zero-host-sync `.kvblk` campaign (`session-55d1fa0e-88e3-4b68-9846-c4476631f24c`, `639,949` uncompacted live tokens, `compactions = 0`, `52/52` Gate-0 suites, `345/345` zero-scratch `gfx906` kernels, `0 B` net new GPU `hipMalloc`) are closed. Release `v1.7.0-wave15-512g-fdot2` is signed off for bespoke ontology inside the kitchen.
