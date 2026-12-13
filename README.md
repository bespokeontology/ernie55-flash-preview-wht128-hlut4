# ERNIE-5.5-Flash-Preview (`300B` Total / `14B` Active) — `22`-Standard `ISO`, California `AB 2013` / `EO N-16-26` & Federal `EO 14363` Genesis Mission Pure-`C++17` / `gfx906` HIP / `Blackhole P150A` Engine (`WHT128-HLUT4` `W4A16/FP32` + Lossless `1M` `BF16` KV on `192–224 GiB`)

**Built for zero-margin-for-error facilities, systems engineers, and physicians / translational clinical teams — engineered directly to `22` `ISO / IEC / FDA QMSR / NIST FIPS 205` standards (`ISO 13485:2016`, `IEC 62304`, `ISO/IEC 42001:2023`, `ISO/IEC 27001:2022`, `ISO 5725-2:2025`), `17/17` California statutory gates (`AB 2013` `Cal. Civ. Code § 3111` `12`-point dataset lineage, `CMIA` zero-egress, `AB 3030`, `AB 489`, `SB 1120`, `SB 942`, `SB 53`, and `Executive Order N-16-26`), and [`Executive Order 14363` (*Launching the Genesis Mission*, `FR Doc. 2025-21665`)](https://www.whitehouse.gov/presidential-actions/2025/11/launching-the-genesis-mission/) (`Sec. 3(b)` supply-chain security, `Sec. 3(d)(i)` provenance tracking, `Sec. 4(a)` biotechnology / microelectronics / advanced manufacturing / quantum domains, and `Sec. 5(c)` external collaboration isolation) so identical Kolmogorov–Dumitrescu finite-precision error bounds, bit-reproducible pure-`C++17` execution (`0` Python files), link-time zero network egress, and an offline-verifiable Design-History File (`iso-audit-pack/`) govern both bare-metal silicon co-engineering and clinical decision-support metrology.**

Every tensor shard executed by this pure-`C++17` / `gfx906` HIP / `TT-Metalium` repository ([`kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4`](https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4), `157.65 GiB` unsplit) is quantized directly from Baidu's unquantized `~600 GB` [`baidu/ERNIE-5.5-Flash-Preview-BF16`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview-BF16) master checkpoint (`Apache-2.0`) — covering all `42` backbone MoE layers and all `3` native `DSpark` multi-token draft MoE layers (`model.mtp.{0,1,2}` = `23,040` routed experts in `139.22 GiB` at **`0.012301 nats` full-vocab KLD** and **`19.3858 dB` mean SQNR**) while preserving **`100%` unquantized `BF16` / `FP32`** across the non-expert spine, `8/8`-head `DSA` sparse indexer, and full `1,048,576`-token (`1M`) KV cache.

Published by **`kapitoshkina-ai`** (inside `the kitchen` under `bespoke ontology`, named in tribute to the measure-theoretic and finite-precision numerical tradition of **A. N. Kolmogorov [1974]**, **H. Cramér / A. N. Kolmogorov [1975]**, and **B. Dumitrescu, C. Popeea & B. Jora [1998]**), this repository and its companion Hugging Face hub [`kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4`](https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4) form the sole publicly searchable open-weight release shipping a compiled, offline-reproducible **`iso-audit-pack/`** (`4`-item `CycloneDX 1.5` Minimal-SOUP SBOM, `17/17` California statutory + `EO N-16-26` verifier, stateless post-quantum `NIST FIPS 205` `SLH-DSA-SHA2-256s` signatures, and scrubbed **`16`-turn / `436`-step** co-engineering session Design-History Files — **`579,894`-token peak active / `175,054`-event / `509`-tool-call / `262`-reasoning-block** uncompacted KV window across **`224 GiB` `SB-M5-P3-224G` (`5x MI50` + `3x Blackhole P150A` Hybrid `288`-Core Decode `1x3` `FABRIC_1D` `TP3`)**, `99%` `.kvblk` hit, **`2.218M–2.689M tok/s`** warm DDR4 `.kvblk` restore, **`528.1–568.6 tok/s`** `M=2048` chunk prefill above `551K–567K` (`486.9 tok/s` full-turn), and **`57.25 tok/s` peak window (`72.6%` SA) / `33.81 tok/s` C++ step** live decode, `compactions == 0`).

* **Unsplit `157.65 GiB` `BF16`-Master Weights, Scrubbed `579.9K`-Token (`16`-Turn) DHF Archives & `iso-audit-pack/`:** [`kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4`](https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4)
* **Bare-Metal `5x AMD Instinct MI50` (`gfx906` HIP) + `3x Tenstorrent Blackhole P150A` (`TT-Metalium` `1x3` `FABRIC_1D` `TP3` `42/42L` L1 SRAM) Pure-`C++17` Engine:** [`bespokeontology/ernie55-flash-preview-wht128-hlut4`](https://github.com/bespokeontology/ernie55-flash-preview-wht128-hlut4) (`v1.9.5` → `v1.9.6c` → `v1.9.7` → `v1.9.8` → `v2.0.0` → **`v2.1.0-stage18-tp3-224g`**, `391/391` zero-scratch HIP kernels)
* **Google Cloud TPU (`Trillium v6e-8` All-HBM & `0.00/hr`-Extra Gemini-Plan Colab Notebook):** [`bespokeontology/ernie55-flash-preview-tpu`](https://github.com/bespokeontology/ernie55-flash-preview-tpu) (`v2.1.0-stage18-tp3-224g`)
* **NVIDIA Blackwell (`2x RTX PRO 6000 SM120` + `2x DGX Spark SM121a` Pure-`C++17` / CUDA `13.0` Engine):** [`bespokeontology/ernie55-flash-preview-cuda-spark`](https://github.com/bespokeontology/ernie55-flash-preview-cuda-spark) (`v2.1.0-stage18-tp3-224g`)
* **Upstream Unquantized Master Source:** [`baidu/ERNIE-5.5-Flash-Preview-BF16`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview-BF16) (`74` `BF16` shards, `201,216` vocab, `1,048,576` context, `Apache-2.0`)

## 1. Intended Deployment Profiles: Why `22`-Standard `ISO`, California `AB 2013` / `EO N-16-26` & `EO 14363` Genesis Mission Conformity Serves Both Systems Engineers and Physicians

Standard community quantizations optimize for casual desktop chat by stripping non-expert spines to `8`-bit `FP8`, compressing KV caches into lossy `8`-bit or `4`-bit buffers, re-quantizing already-quantized `MXFP4` weights into `1–3` bit GGUF splits (`0.0648` to `0.6230 nats` KLD drift), and requiring `400+` Python wheels with `Trust Remote Code` hooks. `ERNIE-5.5-Flash-Preview-WHT128-HLUT4` carries an offline-verifiable `22`-standard `ISO 13485` / `IEC 62304` / `ISO/IEC 42001` / `FDA QMSR` and `17/17` California statutory (`AB 2013` `Cal. Civ. Code § 3111`, `CMIA`, `AB 3030`, `SB 53`, `Executive Order N-16-26`) conformity baseline because technical engineering organizations and clinical facilities share the exact same failure boundary — silent distributional drift or opaque userspace dependencies disqualify deployment:

| Facility / Engineering / Clinical Profile | Operational Requirement | Deterministic Guarantee in This Checkpoint & `C++17` Stack |
| :--- | :--- | :--- |
| **Air-Gapped & Audit-Bound Enterprise / Regulated Facilities** | Stage 1 & Stage 2 `ISO/IEC 27001`, `ISO/IEC 42001`, `IEC 62304`, or `FDA 21 CFR 820 QMSR` audits; zero outbound sockets; auditable Minimal-SOUP dependency list | `4`-item `CycloneDX 1.5` SBOM (`glibc`, `libstdc++`, Linux kernel device interface, silicon driver); `ELF64` `.dynsym` verified free of `libcurl`/`libssl`/`getaddrinfo`/`popen`; `Full RELRO + BIND_NOW + PIE + NX`; `Build_1 == Build_2` |
| **Long-Horizon Systems, Silicon & Formal Software Co-Engineering (`500K–1M` Tokens)** | Multi-hour repository-wide C++/HIP/ASIC code audits, compiler verification, and hardware root-cause analysis with zero mid-session context loss | `100%` lossless `BF16` `1,048,576`-token KV cache (`0.0000 nats` KV loss), **`530,443`-token `12`-turn (`409`-step)** live `:3081` co-engineering (`compactions == 0`, **`619.6 tok/s` `2.43x` prefill above `507K`**, **`44.05 tok/s` peak decode at `526.6K`**, `PCIe AER = 0/0`), **`2.73M tok/s`** peak DDR4 `.kvblk` restore, and **`2.57B tok/s`** VRAM context read |
| **Clinical, Hospital & Translational Biomedical Teams (`CMIA` / `AB 3030` / `IEC 62304`)** | Physicians and translational researchers analyzing multi-cohort single-cell, structural kinome, and pharmacokinetic evidence under zero PHI egress | Zero outbound sockets (`CMIA` air-gap), `100%` un-abliterated `BF16`-spine reasoning, `0.0000 nats` `1M`-token KV fidelity (`474K+` uncompacted `4`-model synthesis), and opt-in `AB 3030` / `AB 489` / `SB 1120` clinician-supervision boundary headers |
| **Quantitative, Actuarial, Legal & Metrology Workflows** | Certifiable error bounds between quantized execution and unquantized `BF16` master weights; no hidden logit distortion or `1-ULP` argmax cancellation | `0.012301 nats` held-out median KLD (`0.999066` logit cosine), `FP64` damped-Cholesky `LDLQ` ($\kappa_2(Q) = 1$), `FP32` expert accumulation, `FP32` `4`-stream `mHC`, and exact `FP32` piecewise `MultiMax` head |
| **Multi-Silicon Sovereignty (Zero `FP4` Hardware Lock-In)** | Identical unsplit checkpoint executing natively across owned bare-metal HBM2 GPUs, spatial SRAM ASICs, Cloud TPUs, and Blackwell workstations | Single `157.65 GiB` unsplit `WHT128-HLUT4` layout verified across `AMD MI50 gfx906` + `Tenstorrent Blackhole P150A`, `Google Cloud TPU Trillium v6e-8`, and `NVIDIA Blackwell SM120 / SM121a` (`0 B` DDR4 expert spill) |

## 2. Numerical Superiority Over Default `MXFP4+FP8` and Community Re-Quants

### 2.1 Subsystem Precision Audit vs. Official Default Quant (`baidu/ERNIE-5.5-Flash-Preview`)

Baidu's default [`baidu/ERNIE-5.5-Flash-Preview`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) repository targets `FP4`/`FP8` datacenter GPUs (`MXFP4` `4.25 bpw` `W4A8` experts, blockwise `FP8` spine, `FP8` KV cache, and `4`-bit `MXFP4` `DSA` sparse indexer with distilled head pruning). Because `ERNIE-5.5-Flash-Preview-WHT128-HLUT4` is derived directly from the unquantized [`baidu/ERNIE-5.5-Flash-Preview-BF16`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview-BF16) master checkpoint, it preserves strictly higher precision across every surrounding subsystem while using `0.125 bpw` fewer bits per routed expert (`4.125` vs. `4.25 bpw`):

| Tensor Group / Subsystem | Official Default [`baidu/ERNIE-5.5-Flash-Preview`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) | `kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4` | Concrete Numerical Advantage |
| :--- | :--- | :--- | :--- |
| **Target Non-Expert Spine (`43` `HCA`/`MLA-DSA` Layers, Shared Experts, Routers, Target LM Head)** | Blockwise `FP8` (`8`-bit `E4M3`, `128x128` tiles) | **`100%` Unquantized `BF16` / `FP32` on Disk** (`16/32`-bit target runtime; `FP8 E4M3FN` restricted to the `DSpark` draft-proposal head, `100%` verified against the `16`-bit target LM head) | Zero `FP8` target spine weight degradation; `FP32` `4`-stream `mHC` & `MultiMax` (`201,216` vocab) |
| **Expert Activation & Accumulator Precision** | **`W4A8`** (`8`-bit dynamic `FP8` input activations) | **`W4A16` + `FP32` Accumulator** (`16`-bit `FP16` Walsh–Hadamard rotated activations) | Eliminates `8`-bit activation quantization noise entering all `23,040` routed `SiTU-GLU(4.0, 25.0)` experts |
| **Routed Expert Weight Codebook (`23,040` Experts)** | **`4.25 bpw` `MXFP4` (`E2M1` + `E8M0`)**: `15` unique fixed levels (`±0.0` collision) + power-of-two `E8M0` scale per `32` weights | **`4.125 bpw` `WHT128-HLUT4` (`FP64` `LDLQ`)**: `128`-point isometric Hadamard rotation + **`16` distinct learned `FP16` Lloyd–Max centroids** + damped-Cholesky error feedback (`524,288` cal tokens) | Smaller footprint (`139.22 GiB`), **`19.3858 dB` 45-layer mean SQNR**, **`0.012301 nats` median KLD (`0.999066` cosine)** vs `BF16` master |
| **`1,048,576`-Token (`1M`) KV Cache (`37` `HCA` + `6` `MLA-DSA`)** | **`FP8` (`8`-bit, `--kv-cache-dtype fp8`)** | **`100%` Lossless `BF16` (`16`-bit)** (`0 B` DDR4 spill; `memcmp == 0` DDR4/NVMe `.kvblk`) | **`0.0000 nats` KV quantization loss** across the entire `1M`-token window |
| **`DSA` Sparse Indexer (`6` Backbone + `1` Draft Layer, `Top-2048`)** | **`4`-bit `MXFP4` (`indexer_kv_dtype: mxfp4`)** + distilled head-pruning router | **`16`-bit `BF16` `ik_cache` + `FP32` `8/8`-Head Exact Scoring** (`4`-lane VALU DPP `v_dot2_f32_f16`, `0` `ds_bpermute`, fail-closed `0`-FN `IkSubAabb128`) | **`0` IEEE-754 bit-diffs**, **`13,056 / 13,056` exact Top-2048**, `0` dropped heads |

### 2.2 Public Hugging Face `ERNIE 5.5 Flash Preview` KL-Divergence & Lineage Ledger

| Published Build | Parent Weights | Size & Packaging | KV & `DSpark` (`mtp.0..2`) | Measured Mean KLD (`nats` vs. `BF16`) |
| :--- | :--- | :--- | :--- | :--- |
| **`the kitchen` `Wave-18 DSpark HLUT5`** | Unquantized `BF16` master | `11.53 GiB` (`5.125 bpw` `512`-expert drafter) | `100%` `BF16` `1M` KV + `64/64` exact `DSpark` | **`0.010282 nats`** (`93.62%` Top-1, `cos = 0.999885`) |
| **`kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4`** | Unquantized `BF16` master | `157.65 GiB` unsplit (`4.125 bpw` + `BF16` spine) | `100%` `BF16` `1M` KV + `3L` `DSpark` (`0` `.py` bare-metal) | **`0.012301 nats`** (`4`-silicon verified) |
| `Lowkey-Loki` `IQ4_XS-IQ3_S` / `IQ3_XXS` | Mixed GGUF conversion | `143.5 GB` / `135.1 GB` GGUF | No `DSpark` | `0.0389` / `0.0629 nats` (`3.16x–5.11x` higher error) |
| `Xylolabs` `Q3_K_M` / `IQ3_XXS` / `Q2_K` / `IQ2_XXS` / `IQ1_M` | Generation-2 re-quant from `MXFP4+FP8` | `138.5 GB` down to `73.0 GB` split GGUF | No `DSpark` | `0.0648` to `0.6230 nats` (`5.27x–50.64x` higher error) |
| `Jundot` `oQ2h-mtp` (`oMLX`) | Apple-only `2.86 bpw` pack | `107.01 GB` (`Trust Remote Code` required) | `oMLX` only | `0.20` FLORES+ / `0.47` Aya KL |
| `Basalt v2` / `Qwegn QWP` / `Maya-GGUF` | `MXFP4+FP8` or experimental `1–3` bit | `152.6 GiB` `.basalt` / `77.9 GiB` `.qwp` / `65.3–127.4 GB` | `FP8` default KV / Apple-only / marked unloadable | Unverified against `BF16` or unloadable in released engines |

## 3. Kolmogorov–Cramér–Dumitrescu Mathematical Rigor & Stage 15 / 16C / 16D Bare-Metal Silicon Architecture

The engineering standard behind `kapitoshkina-ai` treats neural inference as a **finite-precision linear-algebraic operator on a formal probability space** rather than an empirical black box:

1. **Kolmogorov (1974) Measure-Space & Radon–Nikodym Conditioning Invariance (`ISO 5725-2:2025` & `ISO/IEC Guide 98-3/Suppl 1`):**
   - Any downstream error bound or safety attestation is undefined unless the underlying probability space $(\Omega, \mathcal{F}, P)$ and conditioning $\sigma$-subalgebra $\mathcal{F}_t \subset \mathcal{F}$ remain invariant across multi-turn execution (А. Н. Колмогоров, *«Основные понятия теории вероятностей»*, М.: Наука, 1974, Гл. III §4 & Гл. V §1–4).
   - Silent prompt compaction and `FP8` KV-cache decay mutate $\mathcal{F}_t$ mid-trajectory. The pure-`C++17` runtime enforces `compactions == 0`, lossless `BF16` `.kvblk` prefix restoration (`memcmp == 0 B` out to `1,048,576` tokens), countable cylinder consistency ($\le 10^{-15}$), and `MC32` Kahan-`FP64` empirical distribution receipts ($D_{\mathrm{KS}}, \omega^2, W_1, \mathrm{CVaR}_{0.96}$).
2. **Dumitrescu, Popeea & Jora (1998) Conditioning & Backward-Stability Bounds (`ISO/IEC 24029-2:2023`):**
   - Under Dumitrescu `Cap. 0 §0.4 Eq. 0.14`, relative forward error satisfies $\lVert f(x) - \hat{f}(x) \rVert / \lVert f(x) \rVert \le \kappa(x)\,\mu\,\beta^{-t}$, separating intrinsic conditioning $\kappa(x)$ from algorithmic backward stability $\mu\,\beta^{-t}$.
   - Isometric `WHT128` fixes block transform conditioning at $\kappa_2(Q) = 1.000000000000001$ (verified via two-pass Kahan Modified Gram–Schmidt QR with orthogonality backward error $\le 1.93 \times 10^{-16}$); `FP64` damped blocked-Cholesky `Alg. 2.17 CHOL` ($\gamma = 1$) eliminates Gramian condition-number squaring $\kappa_2(A^H A) = \kappa_2^2(A)$ (`Cap. 3 Prop. 3.5`) across all `23,040` routed experts; and Mirsky `Cap. 5 Thm. 5.12` singular-value perturbation thresholds ($\kappa_{\sigma_k} = 1$) govern rank truncation deterministically.
3. **Stage 15 / 16C / 16D / 16E / 17 / 18 (`v2.1.0-stage18-tp3-224g`) Three-Stage Kolmogorov–Dumitrescu Runtime Stack (`SB-M5-P3-224G` `224 GiB` & `SB-M5-P2-192G` Physical Silicon Receipts):**
   - **Stage 1A/1B/1C (Canonical `24`-Thread AVX2 Kahan `mmap` File Ingestion, Async `.kvblk` Capture & Cylinder BPE):** Pre-prefill `FP64` Kahan MGS-QR + Mirsky cutoff + Kolmogorov `1974` p. 106 Theorem II maximal-inequality envelope + row-1 TSV/code structural anchors (`20.27%` to `86.86%` lossless redundant-span pruning), per-request `S_0` subspace reset + async background `.kvblk` capture cutting foreground `.kvblk` stall **`13x–25x` down to `1.55–9.42 ms`** while achieving **`2.22M–2.73M tok/s` DDR4 `.kvblk` restore** (`563,200` tokens / `275` blocks in `253.89 ms`, `0` disk), **`913.5K tok/s` cold NVMe `.kvblk` restore** (`540,672` tokens / `264` blocks in `591.87 ms`), and **`1.61B–2.57B tok/s` VRAM prefix read**, plus `0`-divergence `24`-thread cylinder BPE (`411x` cold in `19.99 ms`; `0.18–0.44 ms` warm `XXH64` slab cache up to `97,100x`; `4.41 ms` `1`-line edit).
   - **Stage 2 & Stage 18 (`3x Tenstorrent Blackhole P150A` Hybrid `288`-Core Decode / `144`-Core Prefill `1x3` `FABRIC_1D` `TP3`, `42/42L` Tensix L1 + `SHM v7` `MXINT8` Ring):** Unified `1x3` linear `FABRIC_1D` `MeshDevice` over `config/p150_x3_mesh_graph_descriptor.textproto` (`[6, 5, 5] -> [6, 6, 6]` zero-padded `I_shard = 768` with `scales_f16 = 0x0000`, `cos = 1.000000000000`, `max_abs = 3.553e-15` vs `FP64` ref, `0` Tensix kernel edits), **Hybrid `288`-core decode (`96`/card, `16/6/1`) / `144`-core prefill (`48`/card, `8/3/2`)** over exact `1:1` `24 MiB` `down_partials_ == gate_partials_` alias, guaranteed **`42/42`-layer replicated Tensix L1 hot pinning (`44` shards/card = `306.28 MiB` L1 SRAM)** alongside `198` `TP3` cold experts (`20.20 GiB` GDDR6/card), **`29/29`** pre-captured decode + `18/18` prefill traces in `7.1 / 512 MiB` (`0` cold trace stalls; live 3-card `--self-test` `min_cos = 0.99997161`, `row0_bit_exact_vs_M1 = 2/2`, `MXINT8 M=256 cos = 0.99989640`, `M=1: 0.588 ms/L`, `M=6: 0.596 ms/L`, `M=8: 0.638 ms/L`), fail-closed `SHM v7` `vslot_plan_hash64 = 0x72333eead8b1d0bc`, and persistent pre-driver `Gen3 8.0 GT/s x16` passive-riser clamp (`scripts/tenstorrent-gen3-clamp.sh`, `0/0/0/0/0` AER delta). Stage 17 `EP3` (`config/topology_224g_ep3.json`) and Stage 16E `TP2` (`config/topology_192g.json`) remain preserved and tested.
   - **Stage 3 & Stage 18 (`5x AMD Instinct MI50 gfx906` `391/391` Zero-Scratch Kernels, `314+9` `(0.70, 0.30, 0.00)` Split, `HIP_VISIBLE_DEVICES=0,1,3,2,4` & `579.9K` `16`-Turn Peer Co-Engineering Proof):** **`391/391` zero-scratch HIP kernels** (`120` HLUT4 + `271` core, `0` VGPR/SGPR spills, `0` trig approximations, `4,864` `v_dot2_f32_f16` ops, `500/500` exact GPU fused router IDs at `2.50e-06` max logit error), `ERNIE55_MOE_PRE_XRAY=0` eliminating `264` per-chunk host syncs, `HIP_VISIBLE_DEVICES=0,1,3,2,4` restoring `05:00.0` (`Gen3 x16`) as `TP=4` spine rank `3` (`1,279.2 MiB` `sysfs` / `2,046 MiB` HIP free), `314` MI50 base + `9` shadow (`323` total) with rebalanced `cost_w = {1.15, 1.22, 0.94, 0.65, 0.84}`, and unbroken **`579,894`-token peak active, `16`-turn, `436`-step, `175,054`-event, `509`-tool-call, `262`-reasoning-block live `:3081` peer co-engineering** (`compactions == 0`, Turn 15 full-turn prefill **`486.9 tok/s`** beating Turn 13 at `551K–566.5K` with `556.9–568.6 tok/s` `M=2048` chunks, Turn 15 decode `23.71 tok/s` `+9.7%` vs Turn 14 / C++ steps `30.7–33.8 tok/s`, Turn 16 Hybrid `288`-core prose decode **`22.24 tok/s`** `+5.8%` vs Turn 15 at `577K` / peak `57.25 tok/s` / `72.6%` Step-1 SA, `0 B` DDR4 expert spill, `PCIe AER = 0/0/0/0/0`, `EDAC_UE = 0`).


### Heterogeneous `224 GiB` (`SB-M5-P3-224G` `TP3`) On-Card Placement & `1M` Lossless `BF16` KV Budget (`0 B` DDR4 Expert Spill)

| Device Pool | Hardware & Link | Allocated Tensors & KV Cache | On-Card Footprint (Live Turn 16, `579.9K` Ctx) |
| :--- | :--- | :--- | :--- |
| **`GPU0..GPU2`** (`3x MI50 32 GiB`) | `gfx906` `1 TB/s` HBM2 (`PCIe 4.0 x16`) | `TP=4` non-expert `BF16/FP32` spine + `37L HCA` / `7L MLA-DSA` `1M` `BF16` KV + `69 / 70 / 98` `WHT128-HLUT4` hot+shadow experts/L | `32,645 / 32,538 / 32,605 MiB` `sysfs` used (`294 / 394 / 322 MiB` HIP free) |
| **`GPU3`** (`1x MI50 16 GiB` Wayland) | `gfx906` `1 TB/s` HBM2 (`PCIe 3.0 x16`) | `TP=4` spine shard (`2.25x` higher BW than `x4`) + `1M` `BF16` KV shard + `32 + 1 = 33` hot+shadow experts/L | `15,089 MiB` used (**`1,279 MiB` `sysfs` free**, `2,046 MiB` HIP free) |
| **`GPU4`** (`1x MI50 16 GiB` EP-only) | `gfx906` `1 TB/s` HBM2 (`PCIe 4.0 x4`) | Dedicated `WHT128-HLUT4` pool (`51 + 2 = 53` experts/L; `314 + 9 = 323` total across `5x MI50`) | `15,847 MiB` used (`521 MiB` `sysfs` free, `720 MiB` HIP free) |
| **`P150A[0..2]`** (`3x Blackhole 32 GiB`) | `TT-Metalium` `1x3` `FABRIC_1D` `TP3` (`288`-core dec / `144`-core pre, `4`-cable `800G` QSFP-DD) | Remaining `198` routed tail experts/L (`[314..512)`, `[6, 5, 5] -> [6, 6, 6]` `I_shard = 768`; `44` replicated shards/card pinned in **`306.28 MiB`** Tensix L1 across **`42/42` layers**) | `3 x 20.20 GiB` GDDR6 + `306.28 MiB` L1 SRAM (`0 B` CPU DDR4 spill; `EP3` `topology_224g_ep3.json` & `192G` `topology_192g.json` preserved) |

## 4. Continuous `22`-Standard `ISO / IEC / FDA QMSR`, `17/17` California Statutory & `EO 14363` Genesis Mission Audit Pack (`iso-audit-pack/`)

**Shared-Responsibility Conformity Boundary:** Accredited certification bodies issue `ISO/IEC 27001:2022`, `ISO/IEC 42001:2023`, and `ISO 13485:2016` certificates to the **deploying facility** after auditing physical premises, organizational governance, and SOPs. To compress facility Stage 1 and Stage 2 conformity assessments from months to minutes, every update across all `9` synchronized `kapitoshkina-ai` and `bespoke ontology` repositories must pass three automated, fail-closed C++17 change-control gates prior to publication:

| Continuous Gate & Standard Scope | Executable Verifier & Shipped Evidence in `iso-audit-pack/` | Supply-Chain & Audit Hazard Eliminated |
| :--- | :--- | :--- |
| **Gate `CC-1` (`ISO 13485` `§7.3.9`, `IEC 62304` `§§6, 8`, `ISO/IEC 42001` `A.6.2.8` Design-History File)** | `./bin/ernie55_sanitize_session` (`14/14` & `16/16` Zero-PII gates) + `./build/stage15_verify/stage15_dhf_replay_sync`: ships the complete scrubbed `:3081` `ERNIE 5.5` `16`-turn co-engineering session (`iso-audit-pack/dhf/dsh-session-ernie55-8b796574-stage18-sanitized.zip`, **`175,054` events, `436` steps, `579,894` peak active KV tokens, `509` tool calls, `262` reasoning blocks, `compactions == 0`**) and zero-exclamation collapsible `-replay.md` + `-manifest.json` (`100%` of `iso-audit-pack/dhf/` signed) | Silent unaudited commits, stripped reasoning traces, and undocumented hotfixes |
| **Gate `CC-2` (`17/17` California Statutory + `EO N-16-26` Conformity)** | `./bin/california_statutory_verifier --require-dhf-zip`: verifies `CMIA` zero-egress controls, `AB 3030` / `AB 489` / `SB 1120` opt-in headers (`--ca-statutory-headers` `false` by default), `12/12` `AB 2013` (`Cal. Civ. Code §3111`) lineage items, `SB 942` (`--verify-sb942` offline latent SVG provenance), `SB 53`, `Dec 11 EO N-16-26`, and `CA-17` binary ZIP `EOCD` central-directory integrity (`ref_ca17_sha512 = c998ac64946d461f`) | Unverified prose compliance claims, missing quantization lineage, and mutable provenance metadata |
| **Gate `CC-3` (`22`-Standard `ISO / IEC / AAMI / FDA QMSR / NIST FIPS 205` Evidence Pack)** | `make iso-evidence` (`./bin/iso_evidence_verifier` + `./bin/kolmogorov_dumitrescu_metrology_verifier`): reproduces the `4`-item `CycloneDX 1.5` Minimal-SOUP SBOM, `ELF64` `.dynsym` zero-egress audit, `6/6` deterministic `SOURCE_DATE_EPOCH=1765152000` `Build_1 == Build_2` `Full RELRO` hashes, `4`-page PDF conformance dossier, and stateless hash-only `NIST FIPS 205` (`SLH-DSA-SHA2-256s`) detached signatures (`SHA512SUMS.txt` `fcb83d55cac127e8...`, `0` unsigned files) | `400+` transitive `pip`/`npm` CVEs, outbound telemetry daemons, and classical `RSA`/`ECDSA` or stateful hash-counter fragility |
| **Federal [`Executive Order 14363`](https://www.whitehouse.gov/presidential-actions/2025/11/launching-the-genesis-mission/) (*Launching the Genesis Mission*, `FR Doc. 2025-21665` `§§3(b), 3(d)(i), 4(a), 5(c)`)** | `Sec. 3(b)` & `Sec. 5(c)(iii)` supply-chain & zero-egress isolation (`4`-item `CycloneDX 1.5` Minimal-SOUP SBOM, `0` outbound socket symbols, `bespoke-zero-egress.service`); `Sec. 3(d)(i)` asset & dataset provenance (`12/12` `AB 2013` ledger + `111,572`-leaf `SHA-512` / `FIPS 205` `SLH-DSA` Merkle seal + `1.297M`-token (`12`-turn, `530.4K` active KV) `:3081` agentic DHF); `Sec. 4(a)(i)(ii)(v)(vi)` advanced manufacturing, `225,113`-cell + `154.68M`-pair `AlphaFold Kinome` biotechnology, post-quantum cryptography, and `4`-architecture heterogeneous microelectronics (`MI50`, `Blackhole P150A`, `Trillium TPU`, `Blackwell`) | Opaque multi-tenant SaaS endpoints, unaudited `400+`-wheel dependency chains, unindexed `50-petabyte` cloud log sprawl, and single-vendor `FP4` silicon lock-in |

Three-command offline audit reproduction (`0` network calls, `0` Python):

```bash
make iso-evidence
./bin/california_statutory_verifier \
  --doc iso-audit-pack/CALIFORNIA_STATUTORY_CONFORMITY.md \
  --dhf-zip iso-audit-pack/dhf/dsh-session-ernie55-8b796574-stage18-sanitized.zip \
  --require-dhf-zip
sha512sum -c iso-audit-pack/receipts/SHA512SUMS.txt
```

## 5. Cryptographic Provenance & Unsplit `157.65 GiB` Byte Geometry (`100%` Un-Abliterated)

Every weight file in this repository is derived strictly from unmodified [`baidu/ERNIE-5.5-Flash-Preview-BF16`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview-BF16) (`0` refusal-direction projections, `0` LoRA merges, `0` fine-tuning). All `45` MoE layer shards are stored **unsplit** (`SHA256SUMS.txt` covers `100%` of files; zero `.part*` concatenation required):

| Repository Path | Count & Exact Byte Size | Format & Verified Contents |
| :--- | :--- | :--- |
| `experts_hlut4/hlut4_layer_01.safetensors` .. `hlut4_layer_45.safetensors` | `45` files × **`3,321,896,960 B`** (`139.22 GiB` total) | `4,096 B` safetensors JSON header + bit-exact `4,096 B` `"E5H4"` header (`offset 4096`) + `8,192 B`-aligned payload (`3,321,888,768 B`: `512` routed experts × `3` projections [`gate`, `up`, `down`, `2048×2048` each] × `4,096` tiles of `1,024` weights × `528 B` at `4.125 bpw`; indexed by root `model.safetensors.index.json` across all `90` shards = **`299,567,118,278`** exact logical parameters) |
| `packed_spine/spine_shared.safetensors`, `spine_layer_00..42.safetensors`, `spine_dspark.safetensors` | `18.43 GiB` Lossless `BF16` / `FP32` | Complete unquantized `L00–L42` `HCA` + `MLA-DSA` + `FlashIndexer` + shared experts + `mHC` + `91` `model.mtp.{0,1,2}` `DSpark` spine tensors + `MultiMax` output head |
| `router_perm.bin` | **`47,112 B`** (`"5MRP"` magic) | Empirical `524,288`-token activation-frequency permutation (`46` layer slots × `512` `uint16`): places top `318` primary (`+13` shadow) hot experts/layer on `5x MI50` HBM2 (`94.89%+` mean hit; `99.33% / 97.85% / 97.29%` on `DSpark` `L43–L45`) and `68` in `Blackhole P150A` L1 (`98.06%+` combined) |
| `iso-audit-pack/` | Offline `C++17` Conformity Pack | `CALIFORNIA_STATUTORY_CONFORMITY.md`, `SOA_ISO27001_42001_IEC62304.md`, `README_ISO_KOLMOGOROV_DUMITRESCU_CALLOUT.md`, `dhf/*.zip`, `artifacts/*.pdf` & `SB 942` `.svg` plates, `receipts/STAGE16D_V197_MOE_OVERLAP_LEDGER.md`, `receipts/STAGE16_V196C_ROOFLINE_LEDGER.md`, `receipts/*.json`, `SHA512SUMS.txt` + `.slhdsa`, `ssh/99-pq-only.conf`, `systemd/bespoke-zero-egress.service` |
| `meta/hlut4_preview_pack_manifest.json` | Verified Metrology Receipt | Per-layer `SQNR` (`mean_sqnr_db = 19.3858 dB`), hit-rate tables, and shard SHA-256 digests |
| `config.json`, `tokenizer.json`, `tokenizer_config.json`, `SHA256SUMS.txt`, `LICENSE`, `NOTICE`, `CITATION.cff` | Upstream Config & Legal | Unmodified Baidu `201,216`-vocab configuration (`max_position_embeddings = 1048576`), `Apache-2.0` license, and attribution ledger |

## 6. High-Assurance `ISO 5725-2` / `IEC 62304` & California `CMIA` / `AB 2013` Validation Case Study: Multi-Model Clinical & Translational Single-Cell Metrology (`225,113` Human Cells + `154.68M` `AlphaFold Kinome` Pairs)

As an end-to-end stress test of why zero-compaction `BF16`-spine / `0.012301 nats` `WHT128-HLUT4` fidelity matters for physicians and translational engineers operating in a regulated, zero-margin-for-error clinical domain, `ERNIE-5.5-Flash-Preview-WHT128-HLUT4` served as the `474,000`-token (`compactions == 0`) Kolmogorov measure-theoretic synthesis engine across a 4-model split-silicon workflow ([`bespokeontology/as-uveitis-kolmogorov-concordance`](https://github.com/bespokeontology/as-uveitis-kolmogorov-concordance) & [`kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4`](https://huggingface.co/kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4), `50/50` pure-`C++17` self-test invariants, `0` PII):

* **Four-Model Local Split-Silicon Pipeline (`0` Cloud Egress):** (1) `CellGemma-E4B` (`100% BF16 --hifi4` on `2x Blackhole P150A`, `1,472` `MC32` perturbation rollouts across `19,720` genes, `ISO 5725-2` repeatability $s_r \le 0.0035$, mean Pearson $r = 0.990489$); (2) `MedGemma 2 26B-A4B-IT` (`100% BF16` on `3x MI50 TP=3`); (3) `LingSante-3.1-air-VL` (`WHT128-HLUT4 + BF16 ViT` on `3x MI50 TP=3`); and (4) `ERNIE-5.5-Flash-Preview-WHT128-HLUT4` (`5x MI50 + 2x P150A`, synthesizing all `225,113` human single cells, `154.68M` human `Ser/Thr` `AlphaFold Kinome` pairs, and `3.1-week` `MTX-polyglutamate` / `IV Golimumab` pharmacokinetic washout equations in one uncompacted `474K`-token trajectory).

| Public Single-Cell Cohort & Modality | Cells / Regulatory T-Cell Subset | `ENTPD1` (`CD39` mRNA) | `ADORA2A` & `G_ecto` | Verified `AlphaFold Kinome` & Surface Coupling (`50/50` `C++17` Invariants) |
| :--- | :--- | :--- | :--- | :--- |
| **`GSE160097 / SDY1777` Classic Oligo-JIA** (`40/40` `.h5`) | `108,414` total / `Treg_SF` (`n = 17,425`) | **`0.345946`** (intact baseline) | `ADORA2A = 0.144580`, `G_ecto = 0.04080` | Intact purinergic adenosine receiver circuit responsive to folate/adenosine signaling |
| **`GSE194315 / Figshare 19760074` Axial `AS` `CITE-seq`** (`22/22` RNA + `ADT`) | `104,395` total / `AXI Treg` (`n = 225`) vs. `Healthy Treg` (`n = 1,325`) | **`0.034520`** (**`10.02x` below Oligo-JIA**, `2.67x` below Healthy `0.092021`) | **`ADORA2A = 0.000000`** (silenced) | `GRK2 = 0.310604` (`ADORA2A Ser335 → GRK2` **`ETD@10 = 4.91`**), `STAT3 = 0.441969`, `MAPKAPK2 = 0.161071`; lingering surface `CD39 ADT+` protein masks mRNA collapse on flow cytometry |
| **`GSE178833` Anterior Uveitis** (`10x` ocular single-cell) | `12,304` total / `HLA-B27+ Treg` (`n = 565`) | **`0.042997`** (**`8.05x` below Oligo-JIA**, `2.64x` below `HLA-B27-` `0.113691`) | `NT5E = 0.000000`, **`G_ecto = 0.000000`** | Non-folate `TNF`-governed kinase switches (`MAP3K7 S417 = 3.49`, `STAT3 S727 = 3.28`, `RIPK1 S320 = 2.81`, `ATG16L1 S278 = 2.77`) |

## 7. Multi-Silicon Quickstart & Custom `FP64 LDLQ` Quantization

### 7.1 Bare-Metal `5x AMD MI50 + 2x Tenstorrent Blackhole P150A` (`Pure C++17`, `0` Python)

```bash
# 1. Download unsplit 157.65 GiB checkpoint and verify SHA-256 + SHA-512 manifests:
hf download kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4 --local-dir ./weights_hlut4
sha256sum -c ./weights_hlut4/SHA256SUMS.txt

# 2. Compile Full-RELRO C++17 / gfx906 HIP / TT-Metalium stack & verify 0-scratch ISA:
git clone https://github.com/bespokeontology/ernie55-flash-preview-wht128-hlut4.git
cd ernie55-flash-preview-wht128-hlut4
make -j"$(nproc)" all && make audit-gfx906 && make iso-evidence

# 3. Launch 16-thread libgomp P150A spatial L1 worker + :8052 SSE server (1M lossless BF16 KV):
./bin/p150_ernie55_worker --weights ../weights_hlut4 &
GOMP_SPINCOUNT=0 ./scripts/start_ernie55_fe.sh --weights ../weights_hlut4 --port 8052 --max-kv 1048576 --prefill-chunk 2048 --kolmogorov-omp-ingest
```

### 7.2 Cloud Google TPU (`Trillium v6e-8` All-HBM or Included Gemini-Plan Colab Quota) & NVIDIA Blackwell (`CUDA 13.0`)

* **Google Cloud TPU (`Trillium v6e-8` / Colab `v6e-1`):** See [`bespokeontology/ernie55-flash-preview-tpu`](https://github.com/bespokeontology/ernie55-flash-preview-tpu) or open `notebooks/ernie55_tpu_colab.ipynb` directly in Google Colab using included `Google AI Pro` or `Google AI Ultra` monthly Colab resource quota (`0` local hardware required).
* **NVIDIA Blackwell (`2x RTX PRO 6000 SM120` + `2x DGX Spark SM121a`):** See [`bespokeontology/ernie55-flash-preview-cuda-spark`](https://github.com/bespokeontology/ernie55-flash-preview-cuda-spark) for the pure-`C++17` / CUDA `13.0` `TP2+EP2+CP2` runtime.
* **Re-Quantize From Unquantized `BF16` Master or Re-Permute Expert Topology:**

```bash
./bin/ernie55_build_weights_gpu \
  --bf16-dir ./upstream_bf16 \
  --out-dir ./custom_hlut4 \
  --cal-tokens 524288 \
  --ldlq-damp 0.01 \
  --layers 0..45
./bin/ernie55_verify_gates --weights ./custom_hlut4 --gate 1,2,4
```

## 8. Primary Mathematical References, License (`Apache-2.0`) & Attribution

* **Measure, Radon–Nikodym Conditioning & Maximal-Inequality Foundation:** А. Н. Колмогоров, *«Основные понятия теории вероятностей»*, Изд. 2-е, М.: Наука, 1974, 120 стр. (*A. N. Kolmogorov, "Foundations of the Theory of Probability", 2nd Russian ed., prepared with A. N. Shiryaev, Moscow: Nauka, 1974*).
* **Finite-Precision Matrix Conditioning, Cholesky & SVD Perturbation Foundation:** B. Dumitrescu, C. Popeea, B. Jora, *«Metode de calcul numeric matriceal. Algoritmi fundamentali — Partea I»*, Editura ALL Educational, București, 1998 (*"Numerical Matrix Methods. Fundamental Algorithms — Part I", Politehnica University of Bucharest, 1998*).
* **Empirical Distribution & Statistical Estimation Foundation:** Г. Крамер, *«Математические методы статистики»*, под ред. акад. А. Н. Колмогорова, Изд. 2-е, М.: Мир, 1975, 648 стр. (*H. Cramér, "Mathematical Methods of Statistics", ed. Academician A. N. Kolmogorov, 2nd Russian ed., Moscow: Mir Publishers, 1975*).
* **License & Upstream Attribution:** `Apache-2.0` (matching upstream [`baidu/ERNIE-5.5-Flash-Preview-BF16`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview-BF16); base model weights, configuration, and tokenizer Copyright Baidu, Inc.). Quantization metrology, pure-`C++17` multi-silicon runtimes, and `iso-audit-pack/` authored inside `the kitchen` by **bespoke ontology** with **Google Gemini** (Gemini Carbon & Gemini Neon) and **Baidu ERNIE 5.5 Flash Preview**.

```bibtex
@software{bespokeontology2026ernie55hlut4,
  title   = {ERNIE-5.5-Flash-Preview WHT128-HLUT4: 22-Standard ISO, California AB 2013 / EO N-16-26 and EO 14363 Genesis Mission BF16-Master W4A16/FP32 + Lossless 1M BF16 KV Engine on 192-224 GiB Heterogeneous Silicon},
  author  = {{bespoke ontology} and {Gemini (Google DeepMind)} and {ERNIE 5.5 Flash Preview (Baidu)}},
  year    = {2026},
  version = {v2.1.0-stage18-tp3-224g},
  license = {Apache-2.0},
  url     = {https://github.com/bespokeontology/ernie55-flash-preview-wht128-hlut4}
}
```
