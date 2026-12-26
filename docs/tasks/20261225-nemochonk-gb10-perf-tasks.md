# GB10 (`sm_121a`) `NemoChonk-Nano-95B-A7B` Decode & Prefill Optimization Tasks (2026-12-25)

- **Date:** 2026-12-25
- **Target Architecture:** NVIDIA DGX Spark GB10 (`sm_121a`, CC `12.1`, 48 SMs, 99 KiB / `101,376 B` max dynamic SMEM/SM, 24 MiB L2 cache, 128 GiB unified LPDDR5X UMA, `~244–246 GB/s` sustained DRAM bandwidth, 20-core Grace ARMv9.2 CPU, 1:1 FP32/FP16 HMMA Tensor Core accumulation parity)
- **Primary Model & Artifacts:**
  - Target Trunk: `NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix.infernix` (`53.5 GiB`, 40 blocks over 72 sublayers: 32 GDP `V=64, K=128, H=3` linear-attention blocks + 8 DSA sparse-attention blocks with FP8 indexer; 3 dense clamped-$\text{ReLU}^2$ FFN blocks + 29 512-expert top-10 latent shortcut MXFP4 MoE blocks [`latent=768, inter=4096`] + 8 no-FFN blocks; 3 wide residual streams `H=3072`; 1 MTP MoE+DSA block; 30-layer Pixtral vision tower)
  - Companion Drafter: `NemoChonk-Nano-95B-A7B-DFlash2-Infernix.infernix` (5-layer NVFP4+Q8 DFlash2 companion drafter)
- **Recipes & Launcher Presets:** [`recipes/nemochonk-nano-fastest.toml`](../../recipes/nemochonk-nano-fastest.toml), [`recipes/nemochonk-nano-mtp.toml`](../../recipes/nemochonk-nano-mtp.toml), [`presets/nemochonk-nano-fast.sh`](../../presets/nemochonk-nano-fast.sh)
- **Reference Changelog:** [`docs/gb10/20261220-changelog.md`](../gb10/20261220-changelog.md)

---

## 1. Current Baseline & Hardware Roofline Invariants

### 1.1 Measured Baseline (`nemochonk-nano-fastest.toml`, 2026-12-22 on GB10)

Environment: `presets/nemochonk-nano-fast.sh`, `INFERNIX_PREFILL_NVFP4_A4_TERMS=1`, `INFERNIX_PREFILL_MOE_MASS_CAP=0.20`, `INFERNIX_DECODE_MOE_MASS_CAP=0.20`, `INFERNIX_DRAFT_EXPERT_PRUNE=0.15`, `INFERNIX_DRAFT_LEAD_EXPERTS=4`, `INFERNIX_DRAFT_EXPERT_BUDGET=""`, `INFERNIX_TIERED_LM_HEAD=1`, `prefill-chunk = 20480`, `decode-share = 0.0`, `spec = "dflash2"`, `draft-tokens = "auto"`, `draft-tree-nodes = "auto"`, `ngram-draft-tokens = "auto"`:

| Workload (`llama-benchy`) | `c=1` `tg128` (`pp`) | `c=2` `tg128` (`pp`) | `c=4` `tg128` (`pp`) |
|---|---|---|---|
| `pp2048 tg128 @ d0` | **`93.8 t/s`** (`4,550 t/s`) | **`157.4 t/s`** (`4,133 t/s`) | **`224.1 t/s`** (`4,243 t/s`) |
| `pp2048 tg128 @ d8192` | **`94.8 t/s`** (`5,663 t/s`) | **`140.6 t/s`** (`5,550 t/s`) | **`187.9 t/s`** (`5,566 t/s`) |
| `pp2048 tg128 @ d16384` | **`91.2 t/s`** (`6,237 t/s`) | **`132.1 t/s`** (`6,158 t/s`) | **`183.9 t/s`** (`6,153 t/s`) |
| `pp512 tg128 @ d0` | **`110.5 t/s`** | **`157.3 t/s`** | **`234.0 t/s`** |

- **`tool-eval-bench --short`:** `100/100` Quality (`15/15`), `62–106 ms` prefix-cached Turn-1 TTFT.
- **64K / 82K Prefix & NIAH (`20261220-changelog.md` M10B):** `niah_64k_32` `32/32` (`5,302.5 pp / 122.59 tg t/s`), `81,920`-token cached `FreeCacheResume` TTFT `15,263 ms -> 303.1 ms` (`50.4×`).

### 1.2 Governing `sm_121a` Hardware Constraints (Non-Negotiable)

1. **Decode is LPDDR5X bandwidth-bound (`~244 GB/s`):** At `~10 ms/round`, reducing **bytes read per accepted token** (raising accepted tokens/round without inflating unique routed experts, cutting unique expert reads, shrinking non-MoE fixed reads, and eliminating host/graph/stream launch gaps) is the primary lever. Widening verification (`MtpRows` `c=5..8` or unpruned `W=7` trees) activates `+25–36` unique experts/layer and regresses wall time.
2. **Prefill is 48-SM / FP4 Tensor Core & memory-system bound:** `sm_121a` exposes warp-level block-scaled `mma.sync.aligned.kind::mxf4nvf4` (`OMMA`, NVFP4 `ue4m3` g16 / MXFP4 `ue8m0` g32) and `kind::mxf8f6f4` (`QMMA`). It does **not** have datacenter Blackwell `tcgen05`, TMEM, CTA-pair MMA, or 2-SM DSMEM clusters (verify any cluster launch support via `ckt env` before designing around it).
3. **1:1 FP32 Accumulation Parity:** GB10 has 1:1 FP32/FP16 Tensor Core accumulation throughput; FP16-accumulate shortcuts (`GdnF16Accumulate`) give zero speedup and must not be enabled.
4. **Zero Hand Math (`ckt` Mandatory):** Use `PYTHONPATH=cuda-kernel-toolkit /opt/etc/Infernix/.venv-convert/bin/python3 -m ckt` (`env`, `math`, `static --sass`, `compare`, `shapes`) for all SASS checks, register/occupancy steps, workload byte budgets, L2 residency calculations, and A/B statistics. Never run `ncu` on real model weights (synthetic inputs only); use `nsys` for real model traces.
5. **Fast-Path & Reproducibility Contract (`AGENTS.md`):** Any rounding-altering optimization (FP4 activations, FP8 attention `P`, fused requantization, router/expert pruning, split-K order changes) must live behind `FastPath` (`src/models/nemochonk/program/fast_paths.cpp`), leave `--reproducible` and `--lossless` bit-identical and request-invariant, pass naive FP32/FP64 Op oracles, pass `infernix_cuda_stack_check` (`0` spills), and pass NIAH (`32/32`, `256/256`) + `tool-eval-bench`.

---

## 2. Prioritized Task Matrix (Ordered by Likely Payoff & Dependency)

> **Note on Hypotheses:** Every item below originates from unmeasured architectural hypotheses against `20261220-changelog.md` and `nemochonk-nano-fastest.toml`. **Measure first in Phase 0 (`T01`–`T02`) before committing engineering complexity, and keep/revert strictly on measured A/B evidence.**

| Phase | ID | Priority | Task Title | Primary Subsystem / Files | Primary Lever | Status |
|---|---|---|---|---|---|---|
| **0. Audit & First Checks** | **T01** | **P0** | `ckt static --sass` & `ckt math workload` audit of top decode/prefill kernels (OMMA/QMMA, `cvt.*e2m1x2`, `LDG.128`/`UBLKCP`, scalar loops, spills) | `build-native/apps/infernix-serve`, `src/ops/**` | Establish ground-truth instruction mix & byte budget | `[x]` |
| **0. Audit & First Checks** | **T02** | **P0** | Baseline `nsys` trace (`d0`, `d16k`, `d64k` × `c=1, 4`) for round gaps, CUDA Graph coverage, LM-head/drafter bytes, and short-vs-long prefill attribution | `profiles/nsys/`, `src/models/nemochonk/execution/forward.cpp`, `program.cpp` | Attribute exact ms/round & prefill fixed overhead | `[x]` |
| **1. First-Check Kernel & Graph Wins** | **T03** | **P0** | Programmatic Dependent Launch (PDL: `griddepcontrol.wait` / `launch_dependents`) across consecutive decode graph kernels & segmented DSA/BatchDecode/DFlash2/MTP graphs | `src/core/pdl.cuh`, `src/ops/launcher/{mxfp4_moe,wide_residual,gdp_scan,dsa_attention,sigmoid_router}.cu`, `forward.cpp` | Hide launch & tail latency inside ~10 ms decode rounds | `[x]` |
| **1. First-Check Kernel & Graph Wins** | **T04** | **P0** | L2 residency control (24 MiB L2 persisting access-policy window for router/norms/screen tables/DFlash2 + `L1::no_allocate` / `L2::evict_first` on streamed MXFP4 experts) | `src/core/device.cu`, `src/ops/common/memory.cuh`, `src/ops/kernel/mxfp4_moe.cuh`, `dflash2.cpp`, `tiered_lm_head.cu` | Prevent 53.5 GiB expert streaming from evicting hot state | `[x]` |
| **1. First-Check Kernel & Graph Wins** | **T05** | **P0** | MoE fusion & activation requantization: fuse `up` + clamped-$\text{ReLU}^2$ (or DFlash2/shared SwiGLU) + packed `cvt.rn.satfinite.e2m1x2.f32` / `e4m3x2` epilogue; test OMMA decode crossover | `src/ops/kernel/{mxfp4_moe.cuh,mxfp4_moe_prefill.cuh,clamped_relu2.cuh}`, `src/ops/linear_swiglu/nvfp4/` | Eliminate BF16/FP16 intermediate activation round-trip | `[x]` |
| **2. Decode Bandwidth & Speculation** | **T06** | **P1** | Draft acceptance & drafter matrix sweep (`DFlash2` vs `MTP` vs `SuffixAutomaton n-gram`, `AdaptiveMtp`, DFlash2 tree topology, `INFERNIX_DRAFT_EXPERT_PRUNE`) | `src/models/nemochonk/program/program.cpp`, `execution/dflash2.cpp`, `recipes/nemochonk-nano-*.toml` | Maximize accepted tokens/round without widening verify experts | `[x]` |
| **2. Decode Bandwidth & Speculation** | **T07** | **P1** | Cut unique routed expert reads: sweep `INFERNIX_DECODE_MOE_MASS_CAP < 0.20`, `INFERNIX_DRAFT_LEAD_EXPERTS`, and `INFERNIX_DRAFT_EXPERT_BUDGET` against NIAH & `tool-eval` | `src/ops/kernel/{sigmoid_router.cuh,mxfp4_moe.cuh}`, `src/ops/launcher/mxfp4_moe.cu`, `presets/nemochonk-nano-fast.sh` | Cut LPDDR5X MXFP4 bytes/layer on decode & verify | `[x]` |
| **2. Decode Bandwidth & Speculation** | **T08** | **P1** | Shrink non-MoE fixed decode bytes: evaluate NVFP4 / narrower output head, ` nemochonk_dflash2_nvfp4` full-NVFP4 companion recipe, and MTP weight quantization | `tools/convert/official_recipes.py`, `src/ops/screened_head/tiered_lm_head.cu`, `src/models/nemochonk/execution/dflash2.cpp` | Cut fixed LM-head & drafter DRAM reads per round | `[x]` |
| **2. Decode Bandwidth & Speculation** | **T09** | **P1** | Eliminate CPU/GPU launch & sync gaps and expand CUDA Graph coverage across `BatchDecodeGraph`, `MtpStepGraph`, and `DFlash2` (eliminate mid-round DSA host breaks) | `src/models/nemochonk/execution/{forward.cpp,decode.h,dflash2.cpp}`, `program/program.cpp` | Remove host syncs & 9-segment DSA graph launch overhead | `[x]` |
| **2. Decode Bandwidth & Speculation** | **T10** | **P1** | Multi-lane scheduling (`c=4..8`): sweep `decode-share` (`0.0` vs `0.25, 0.50, 0.75`) and `IdleWidePrefill` step chunk against p50/p99 ITL and TTFT under mixed load | `recipes/nemochonk-nano-*.toml`, `src/models/nemochonk/program/program.cpp`, `tools/bench/run_serve_concurrency.py` | Balance p50/p99 inter-token latency vs prefill TTFT at `c=4..8` | `[x]` |
| **2. Decode Bandwidth & Speculation** | **T11** | **P1** | Long-context KV & DSA indexer traffic (`d8k -> d16k -> d64k+`): profile & tune `BatchSplitAttention` split-K waves, FP8 DSA indexer cost, and `QsaHier64_16` vs `QsaBlk8Pool` | `src/ops/kernel/{dsa_attention.cuh,indexer_scores.cuh}`, `src/ops/launcher/{dsa_attention.cu,indexer_scores.cu}` | Arrest `94.8 -> 91.2 t/s` (`c=1`) & `224 -> 184 t/s` (`c=4`) depth drop | `[x]` |
| **3. Native `sm_121a` ISA & Math Tricks** | **T12** | **P1** | Block-scaled FP4/FP8 MMA (`kind::mxf4nvf4` OMMA / `kind::mxf8f6f4` QMMA) audit & A16→A4 crossover re-sweep (`T <= 64`, current `pair_min_tokens = 52`) via `ckt shapes bench` | `src/ops/linear/nvfp4/{nvfp4_dispatch.cpp,shapes/nemochonk.cu}`, `src/ops/common/mma.cuh` | Ensure optimal A16 vs block-scaled A4 dispatch at every `T` | `[x]` |
| **3. Native `sm_121a` ISA & Math Tricks** | **T13** | **P2** | TMA / `cp.async.bulk` + `mbarrier` 3–4 stage weight-streaming pipeline audit on bandwidth-bound decode & narrow-verify GEMMs | `src/ops/common/mbarrier.cuh`, `src/ops/linear/nvfp4/`, `src/ops/kernel/mxfp4_moe.cuh` | Keep 3–4 stages of 128-bit loads in flight across 48 SMs | `[x]` |
| **3. Native `sm_121a` ISA & Math Tricks** | **T14** | **P1** | Fused warp-register router + top-$k$ + dedup + column-by-expert verify sorting (`E=512, top_k=10, T<=16`) + scale folding (NVFP4 global FP32 scale & `HcI8Residual` scales) | `src/ops/kernel/{sigmoid_router.cuh,mxfp4_moe.cuh,wide_residual.cuh}`, `src/ops/linear/nvfp4/` | Compute expert read list once; maximize register/SMEM weight reuse | `[x]` |
| **3. Native `sm_121a` ISA & Math Tricks** | **T15** | **P2** | Attention, Indexer & Router math: online softmax `exp2` (`log2e` scale fold + `ex2.approx.ftz`), 2-level warp-shuffle split-K merge, and FP8/FP4 block-scaled QK / router MMA probe | `src/ops/kernel/{dsa_attention.cuh,indexer_scores.cuh,sigmoid_router.cuh}` | Reduce SFU/reduction latency and test QMMA/OMMA on QK & router | `[x]` |
| **3. Native `sm_121a` ISA & Math Tricks** | **T16** | **P2** | Sampling fusion: greedy argmax fused into `tiered_lm_head` / `screened_head` and Gumbel-max lossless speculative verification sampling | `src/ops/screened_head/{tiered_lm_head.cu,screened_head.cu}`, `src/ops/kernel/speculative_round.cuh`, `program.cpp` | Avoid full-vocabulary softmax / extra pass on greedy & sampled rounds | `[x]` |
| **4. Prefill Compute, Cache & Overlap** | **T17** | **P1** | Prefill chunk size sweep (`4k, 8k, 16k, 20.48k, 32k`) & MoE prefill OMMA route audit (`ckt shapes bench` at chunk tokens/expert, `MASS_CAP`, `A4_TERMS`) | `recipes/nemochonk-nano-*.toml`, `src/ops/kernel/mxfp4_moe_prefill.cuh`, `src/ops/linear/nvfp4/nvfp4_dispatch.cpp` | Optimize MoE expert reuse vs workspace & 24 MiB L2 pressure | `[x]` |
| **4. Prefill Compute, Cache & Overlap** | **T18** | **P1** | Short-context prefill bottleneck (`4.55k @ d0` -> `6.24k t/s @ d16k`): profile & optimize GDP chunkwise-parallel WY-48 MMA scan/conv, `wide_residual`, and `d0` DSA indexer | `src/ops/kernel/{gdp_scan.cuh,wide_residual.cuh,indexer_scores.cuh}`, `src/models/nemochonk/execution/forward.cpp` | Eliminate fixed per-chunk / launch-bound overhead at short context | `[x]` |
| **4. Prefill Compute, Cache & Overlap** | **T19** | **P2** | Prefix cache hit-rate & block-size (`2048` vs `512/1024/4096`) study + host/GPU side-stream overlap (Tekken tokenization, `--vision` Pixtral encoding, prefix snapshot copies) | `src/models/nemochonk/program/{program.cpp,vmm_kv_pool.cpp}`, `execution/vision_tower.cpp`, `frontend/` | Overlap host/vision/cache copies and maximize agentic TTFT cache hits | `[x]` |
| **5. Final Qualification** | **T20** | **P0** | Gate C full regression, quality & benchmark sign-off (`llama-benchy` `pp2048/pp512 tg128 @ d0, d8k, d16k`, NIAH `32/32` & `256/256`, `tool-eval-bench`, `--reproducible`, `docs/gb10/` changelog) | `bench/`, `tools/niah_gate/`, `recipes/`, `docs/gb10/` | Full `AGENTS.md` honest disclosure of gains, regressions, and gates | `[x]` |

---

## 3. Detailed Task Specifications, Methods & Acceptance Criteria

### Phase 0: Ground-Truth Audit & Baseline Profiling (Do First)

#### `T01` (`P0`): `ckt static --sass` & `ckt math` Audit of Top Decode & Prefill Kernels
- **Hypothesis / Goal:** Confirm whether every hot NemoChonk kernel actually emits native Blackwell block-scaled MMA (`OMMA` / `QMMA`), 128-bit vector loads (`LDG.128` / `LDS.128` / `UBLKCP`), and packed conversion instructions (`cvt.rn.satfinite.e2m1x2.f32`, `e4m3x2`), or whether scalar conversion loops, FP16 SIMT FMA loops, narrow loads, or register rounding steps remain. *(Initial source check already reveals `src/ops/kernel/mxfp4_moe.cuh` decode/verify uses `__hfma2` + `cvt.rn.f16x2.e2m1x2` + `ld.global.cs.v4.u32` rather than `OMMA` or `evict_first`, whereas `mxfp4_moe_prefill.cuh` has an `mma_mxfp4_m16n8k64` OMMA path alongside a BF16 `m16n8k16` path.)*
- **Commands & Inspection Targets:**
  1. Refresh hardware ceilings:
     ```bash
     PYTHONPATH=cuda-kernel-toolkit /opt/etc/Infernix/.venv-convert/bin/python3 -m ckt env
     ```
     *(Explicitly verify `sm_121a` cluster launch / `maxBlocksPerCluster` support, `persistingL2CacheMaxSize`, and `mxfp4`/`nvfp4`/`mxfp8` pipe ceilings.)*
  2. Run `ckt static --sass` on `build-native/apps/infernix-serve` for:
     - `mxfp4_moe_up_dedup_kernel`, `mxfp4_moe_down_dedup_kernel`, `mxfp4_moe_group_small_fast_kernel`, `mxfp4_moe_reduce_rmsnorm_kernel`, and prefill OMMA/BF16 kernels (`src/ops/kernel/mxfp4_moe*.cuh`)
     - NemoChonk NVFP4 A16 `Gemv*`, `Simt*`, `Nvfp4SlicedInstance*`, `Mma*`, and `nvfp4_a4_tma` kernels (`src/ops/linear/nvfp4/shapes/nemochonk.cu`)
     - `tiered_lm_head` & `screened_head_top_fp8` (`src/ops/screened_head/`)
     - `gdp_conv_prepare_batched_lanes`, `gdp_scan_batched_lanes`, `gdp_prefill_fused_conv_native` (`src/ops/kernel/gdp_scan.cuh`)
     - `dsa_attention` (`BatchSplitAttention`), `dsa_append_kvi_fused`, `indexer_scores` (`src/ops/kernel/{dsa_attention,indexer_scores}.cuh`)
     - `sigmoid_router_scores_vec_kernel` & top-$k$ (`src/ops/kernel/sigmoid_router.cuh`)
     - `wide_residual_write_read2` & `_i8` (`src/ops/kernel/wide_residual.cuh`)
  3. Compute exact per-round and per-chunk byte/FLOP budgets via `ckt math {workload,l2,occupancy,waves,roofline}`:
     - Exact bytes per round for: (a) 14 NVFP4 trunk shapes × layer counts, (b) 29 × MXFP4 MoE layers as a function of unique active experts $U \in [10, 120]$ (`latent=768, inter=4096`: $w_1$ `[4096, 768]` + $w_2$ `[768, 4096]` MXFP4 = `3.19 MiB/expert`? Verify exact bytes via `ckt math workload`), (c) FP8 output head `[vocab, 3072]` vs tiered screen table + top-128 refinement, (d) 32 GDP FP16 states (`32 × 128 × 64 × 48 × 2 B`? Verify exact config dims), (e) 8 DSA FP8 KV + indexer reads at `d0, d8k, d16k, d64k`, and (f) 5-layer DFlash2 vs 1-layer MoE MTP drafter.
- **Deliverable / Gate:** Recorded kernel table (`REG`, `STACK`, `SHARED`, `OMMA`/`QMMA`/`HMMA`, `LDG.128`, `UBLKCP`, scalar `cvt` loops, theoretical DRAM floor ms/round) driving exact ROI thresholds for `T03`–`T19`.

#### `T02` (`P0`): Baseline `nsys` End-to-End Trace Attribution (Decode & Prefill)
- **Hypothesis / Goal:** Measure real GPU execution breakdown, inter-kernel/inter-round GPU idle gaps, CUDA Graph capture coverage vs uncaptured host-launched segments, and short (`d0`) vs medium (`d16k`) vs deep (`d64k`) prefill/decode shifts.
- **Method (`AGENTS.md`-compliant `nsys` on real artifact):**
  1. Capture targeted `nsys profile --trace=cuda,nvtx` traces on `infernix-serve` / `infernix_bench` using `NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix.infernix` + `DFlash2` (and one `MTP` comparison trace):
     - Decode `c=1` and `c=4` (`tg128` at `d0` and `d16384`).
     - Cold prefill at `pp2048 @ d0`, `pp2048 @ d16384`, and one multi-chunk `20,480`-token prompt.
  2. Quantify:
     - Total `ms/round`, GPU active `ms/round`, host/launch/sync idle gaps `> 20 us`, `cudaGraphLaunch` host cost, and how many segments `BatchDecodeGraph` (`src/models/nemochonk/execution/forward.cpp`), `MtpStepGraph`, and `DFlash2` split into per round.
     - Exact ms/round spent in: MXFP4 MoE, NVFP4 dense projections, `tiered_lm_head`/`screened_head`, GDP scan+conv, DSA indexer+attention, `wide_residual`, `sigmoid_router`, and DFlash2/MTP drafting.
     - Exact prefill ms/token breakdown at `2048` vs `16384` vs `20480` tokens to explain why prefill climbs from `4,550 t/s` (`d0`) to `6,237 t/s` (`d16k`).
- **Deliverable / Gate:** Baseline SQLite summaries saved under `profiles/nsys/` establishing the uncontested baseline before any code edits.

---

### Phase 1: First-Check Kernel & Graph Wins (Highest Expected Payoff / Lowest Risk)

#### `T03` (`P0`): Programmatic Dependent Launch (PDL) Inside NemoChonk Decode & Drafter Graphs
- **Hypothesis:** At `~10 ms/round` across 40 trunk blocks (hundreds of small consecutive norm → GEMV/sliced-K → mixer → `wide_residual` → router → MoE → reduce kernels) plus 5 DFlash2 layers, SM tail-drain and launch serialization latency accumulate every block. `src/core/pdl.cuh` already implements `cudaLaunchAttributeProgrammaticStreamSerialization` (`pdl::Dependency::Programmatic` and `pdl::trigger_dependents()`), yet `src/ops/launcher/mxfp4_moe.cu` and most NemoChonk launchers currently pass `pdl::Dependency::Serialized`.
- **Files & Symbols:**
  - [`src/core/pdl.cuh`](../../src/core/pdl.cuh)
  - [`src/ops/launcher/mxfp4_moe.cu`](../../src/ops/launcher/mxfp4_moe.cu) (`mxfp4_moe_group_small_fast_kernel` → `up_dedup` → `down_dedup` → `reduce_rmsnorm`)
  - [`src/ops/launcher/wide_residual.cu`](../../src/ops/launcher/wide_residual.cu), [`src/ops/launcher/sigmoid_router.cu`](../../src/ops/launcher/sigmoid_router.cu), [`src/ops/launcher/gdp_scan.cu`](../../src/ops/launcher/gdp_scan.cu), [`src/ops/launcher/dsa_attention.cu`](../../src/ops/launcher/dsa_attention.cu), [`src/ops/launcher/indexer_scores.cu`](../../src/ops/launcher/indexer_scores.cu)
  - [`src/ops/linear/nvfp4/`](../../src/ops/linear/nvfp4/) (decode `Gemv`, `Simt`, `SlicedK` launches)
  - [`src/models/nemochonk/execution/forward.cpp`](../../src/models/nemochonk/execution/forward.cpp) & [`dflash2.cpp`](../../src/models/nemochonk/execution/dflash2.cpp)
- **Implementation Plan:**
  1. Audit memory hazards per [`src/core/pdl.cuh#L98-L108`](../../src/core/pdl.cuh#L98-L108): ensure consumer kernels do **not** mark producer-written activation pointers `const __restrict__` in a way that lets `nvcc` hoist `LDG`/`__ldg` above `griddepcontrol.wait` (`ACQBULK`), while weight/table prologues can overlap prior kernel tail drain.
  2. Place `pdl::trigger_dependents()` (`griddepcontrol.launch_dependents`) once the producer's last global store is issued, and switch eligible consecutive decode/verify/DFlash2 launches inside CUDA Graphs from `Dependency::Serialized` to `Dependency::Programmatic`.
- **Verification & Acceptance:**
  - *Gate A:* All NemoChonk op & real-model CTests pass; `--reproducible` bit-identical; `ckt static --sass` confirms `GRIDDEPCONTROL` emission and `0` spills (`infernix_cuda_stack_check`).
  - *Gate B:* `nsys` compare before/after on `BatchDecodeGraph` + `DFlash2` round latency (`ms/round` reduction measured via `ckt math ab` across repeated runs at `c=1` and `c=4`).

#### `T04` (`P0`): 24 MiB L2 Residency Control (Persisting Hot Window + Streamed Expert `evict_first`)
- **Hypothesis:** GB10 has a `24 MiB` L2 cache, while every decode round streams hundreds of MiB of unique routed MXFP4 expert weights (`53.5 GiB` artifact), thrashing reusable hot state out of L2.
- **Files & Symbols:**
  - [`src/core/device.cu`](../../src/core/device.cu) (`persistingL2CacheMaxSize`, `accessPolicyWindow`)
  - [`src/ops/common/memory.cuh`](../../src/ops/common/memory.cuh) (`l2_evict_first_policy`, `ld_nc_na_evict_first_vec`)
  - [`src/ops/kernel/mxfp4_moe.cuh`](../../src/ops/kernel/mxfp4_moe.cuh) (`ld_global_cs_u4` at line 46) & [`src/ops/kernel/mxfp4_moe_prefill.cuh`](../../src/ops/kernel/mxfp4_moe_prefill.cuh)
  - [`src/models/nemochonk/execution/dflash2.cpp`](../../src/models/nemochonk/execution/dflash2.cpp) (`dflash_draft_shortlist_rows`, DFlash2 weights) & [`src/ops/screened_head/tiered_lm_head.cu`](../../src/ops/screened_head/tiered_lm_head.cu)
- **Implementation Plan:**
  1. Use `ckt math l2` and `ckt env` (`persistingL2CacheMaxSize` on GB10) to budget a realistic persisting L2 window (`4–16 MiB` out of `24 MiB`, leaving headroom for in-flight activations and SMEM/L2 traffic). Rank candidate hot buffers by bytes vs reuse frequency per round:
     - Active ping-pong activation/wide-residual workspace (`streams_a`, `attn_in`, `shortcut`, `ffn_in`, `part`: `< 512 KiB` at `T <= 16`, touched 80+ times/round),
     - Contiguous arena packing of router gates (`29 × [512, 3072]` BF16 = `87 MiB` total — too large as a whole, so test whether router weights should instead be `evict_first`, while norms + wide-residual logits + tiered LM-head hot shortlist / screen table or DFlash2 recurrent tables use the persisting window).
  2. Replace or A/B `ld.global.cs.v4.u32` in [`mxfp4_moe.cuh`](../../src/ops/kernel/mxfp4_moe.cuh#L46) (`w1_codes`, `w2_codes`) and NVFP4 trunk streaming GEMVs with explicit `L1::no_allocate` + `L2::evict_first` (`ld.global.nc.L1::no_allocate.L2::evict_first.v4.u32` / `createpolicy.fractional.L2::evict_first.b64` for `cp.async`).
- **Verification & Acceptance:**
  - *Gate A:* `infernix_mxfp4_moe_test`, `infernix_cuda_stack_check` (`0` spills; verify 64-bit policy register doesn't bump `REG` across a warp-occupancy cliff via `ckt math occupancy` & `ckt compare`).
  - *Gate B:* `ncu` synthetic L2 hit-rate check on `infernix_linear_bench` / MoE synthetic harness + `infernix_bench` `c=1, 4` round-time A/B. Keep only hints/windows that measurably reduce round latency.

#### `T05` (`P0`): MoE Epilogue Fusion, Packed Hardware `cvt.*e2m1x2` / `e4m3x2`, and Narrow-Batch OMMA Audit
- **Hypothesis:** Fusing non-linearity + activation requantization into the producing kernel's epilogue (using packed `cvt.rn.satfinite.e2m1x2.f32` and `e4m3x2`) removes an intermediate BF16/FP16 global memory round-trip.
- **Codebase Reality Check (Must Respect Architecture):**
  - NemoChonk's routed 512-expert latent MoE uses **tanh-clamped squared ReLU** ($\text{clamp\_relu}^2$: `c = s * tanh(bf16(v)/s); max(0, c)^2`, **not** gated SwiGLU — `w1` is `[4096, 768]` single projection and `w2` is `[768, 4096]`), whereas **DFlash2** (`[24576, 3072] -> [3072, 12288]`) uses gated **SwiGLU** (`src/ops/linear_swiglu/nvfp4/`).
  - On **prefill**, [`mxfp4_moe_prefill.cuh#L851-L913`](../../src/ops/kernel/mxfp4_moe_prefill.cuh#L851-L913) (`kIsUp = true`) **already** fuses `up` OMMA + clamped-$\text{ReLU}^2$ + `ue8m0_quant_scale` + `pack_e2m1x2_f32` into MXFP4 (`out_codes` + `out_scales`)! Inspect `pack_e2m1x2_f32` with `ckt static --sass` to confirm it compiles to a single hardware `cvt.rn.satfinite.e2m1x2.f32` instruction with zero scalar fallback loops.
  - On **decode / verify (`T <= 16`)**, [`mxfp4_moe.cuh`](../../src/ops/kernel/mxfp4_moe.cuh) runs `mxfp4_moe_up_dedup_kernel` (writing `FP16` `act [total, 4096]` to global memory: `96 × 4096 × 2 B = 768 KiB/layer` = `22.3 MiB/round` at `T=16`!) followed by `mxfp4_moe_down_dedup_kernel` (reading `FP16` `act` back and multiplying via FP16 SIMT `__hfma2`). And in `20261220-changelog.md`, `ExpertA4OmmaNarrow` (`kTileM=32/64`) regressed `-0.7%..-3.3%` only because `kTileM=32/64` split hot experts and re-read weights — **not** because `m16n8k64` OMMA itself was slow!
- **Implementation Plan:**
  1. **SASS Check & `cvt` Cleanup:** Audit `pack_e2m1x2_f32`, `nvfp4_a4_quantize.cuh`, `dsa_attention.cuh` (`__nv_cvt_float2_to_fp8x2`), and `rmsnorm` → A4 quantize producers; fuse RMSNorm + `cvt.rn.satfinite.e2m1x2.f32` + `e4m3x2` scale packing where separate `quantize_x` passes currently run on prefill or DFlash2 SwiGLU.
  2. **Decode/Verify MoE Intermediate Compression & Deduplicated `m16n8k64` OMMA (`kMaxChunk <= 16`):**
     - *Option A (Lossless / Near-Lossless Bandwidth Cut):* Fuse MXFP4 (`e2m1x2` + `ue8m0` g32) requantization into `mxfp4_moe_up_dedup_kernel` epilogue (`768 KiB -> 204 KiB/layer`, cutting `~33 MiB/round` R+W at `T=16`) and execute `mxfp4_moe_down_dedup_kernel` (and `up_dedup` when `u_count >= 2..4` or via `m16n8k64` with `N`-rows in the `m16` operand and `count <= 8..16` tokens in `n8`!) using native `mma.sync.aligned.kind::mxf4nvf4.block_scale` (`OMMA`) **without** splitting `u_expert` across multiple weight-reading tiles.
     - *Key Math Trick for Narrow OMMA (`count = 1..8`):* Place output rows `N` (`16` rows/MMA, `768` and `4096` are exact multiples of `16`!) on the **`M=16`** axis of `m16n8k64` and the expert's deduplicated tokens (`count <= 8`) on the **`N=8`** axis! That reads each unique expert's weights **strictly once** even at `count = 1..8` while running native `m16n8k64` OMMA instead of SIMT `__hfma2` + software `cvt.rn.f16x2.e2m1x2`!
- **Verification & Acceptance:**
  - *Gate A:* Fast-path gated (`ExpertA4OmmaNarrow` or new qualified flag leaving `--reproducible` intact); naive FP32/FP64 oracle in `test_mxfp4_moe.cpp`; `0` spills in `infernix_cuda_stack_check`; NIAH `32/32` parity.
  - *Gate B:* Synthetic MoE microbench across `T = 1, 2, 4, 8, 12, 16` + `infernix_bench` `c=1, 4` A/B.

---

### Phase 2: Decode Bandwidth & Speculative Acceptance Optimization

#### `T06` (`P1`): Raise Draft Acceptance Across `DFlash2`, `MTP`, and `SuffixAutomaton` N-Gram
- **Hypothesis:** One target verification round reads nearly the same trunk weights for `T=1` vs `T=4..8` (aside from extra unique routed experts on draft tokens), making **accepted tokens per unit DRAM byte** the #1 end-to-end decode multiplier.
- **Files & Symbols:**
  - [`src/models/nemochonk/program/program.cpp`](../../src/models/nemochonk/program/program.cpp) (`AdaptiveMtp`, DFlash2 tree builder, `SuffixAutomaton` n-gram stitcher)
  - [`src/models/nemochonk/execution/dflash2.cpp`](../../src/models/nemochonk/execution/dflash2.cpp) (`INFERNIX_DRAFT_TEMP_CAP`, `INFERNIX_DFLASH_DRAFT_SHORTLIST`)
  - [`recipes/nemochonk-nano-fastest.toml`](../../recipes/nemochonk-nano-fastest.toml), [`recipes/nemochonk-nano-mtp.toml`](../../recipes/nemochonk-nano-mtp.toml)
- **Experimental Matrix:**
  1. Benchmark `DFlash2 + N-gram` vs `MTP + N-gram` vs `DFlash2-only` vs `N-gram-only` across real workloads: `llama-benchy` (`T=1.0, min_p=0.005` and greedy `T=0`), `tool-eval-bench` (agentic JSON/tool calls), code generation (`code_rep`), and reasoning traces (`reasoning-effort = "high"`).
  2. Record `(rounds, proposed_tokens, accepted_tokens, unique_experts_per_layer, ms_per_round, net_tok_per_s)` for each mode.
  3. Tune DFlash2 `draft-tree-nodes` (`auto` vs lean chains/1-fork `W=4..6` vs `c=1..4` batch-aware width cap) and `INFERNIX_DRAFT_EXPERT_PRUNE` (`0.10, 0.15, 0.20, 0.25`) jointly so verification stays lean (`<= +8..12` extra unique experts/layer) while maximizing $\mathbb{E}[\text{accepted}] / t_{\text{round}}$.
- **Acceptance:** Keep configuration changes that improve geometric-mean `tg` across `c=1, 2, 4` and real agentic/code prompts with `0` quality loss (speculative verification remains 100% mathematically lossless).

#### `T07` (`P1`): Cut Unique Routed Expert Reads (`DECODE_MOE_MASS_CAP`, `DRAFT_LEAD_EXPERTS`, `DRAFT_EXPERT_BUDGET`)
- **Hypothesis:** NemoChonk routes `top_k = 10` out of `512` experts per token across 29 MoE layers. Lowering `INFERNIX_DECODE_MOE_MASS_CAP` below `0.20` on tail slots and tightening `INFERNIX_DRAFT_LEAD_EXPERTS` (currently `4`) / `INFERNIX_DRAFT_EXPERT_BUDGET` on unverified draft columns directly cuts unique expert DRAM reads per round.
- **Files & Symbols:**
  - [`src/ops/kernel/sigmoid_router.cuh`](../../src/ops/kernel/sigmoid_router.cuh) (`INFERNIX_DECODE_MOE_MASS_CAP`)
  - [`src/ops/launcher/mxfp4_moe.cu#L15-L38`](../../src/ops/launcher/mxfp4_moe.cu#L15-L38) (`INFERNIX_DRAFT_EXPERT_PRUNE`, `INFERNIX_DRAFT_EXPERT_BUDGET`, `INFERNIX_DRAFT_LEAD_EXPERTS`)
  - [`presets/nemochonk-nano-fast.sh`](../../presets/nemochonk-nano-fast.sh)
- **Experimental Matrix:**
  1. Note the semantic distinction:
     - `DRAFT_EXPERT_PRUNE` / `DRAFT_LEAD_EXPERTS` / `DRAFT_EXPERT_BUDGET` prune experts **only on draft columns** (`base_token_mask` protects the committed root token!), so target verification of the root distribution remains exact and only draft lookahead acceptance can shift slightly.
     - `INFERNIX_DECODE_MOE_MASS_CAP` alters the target distribution itself (lossy fast path) and **must** pass full model-quality gates.
  2. Sweep Stage 1 (Lossless target distribution): `DRAFT_LEAD_EXPERTS in {2, 3, 4, 6}`, `DRAFT_EXPERT_PRUNE in {0.15, 0.20, 0.25, 0.30}`, `DRAFT_EXPERT_BUDGET in {unset, 24, 32, 40}` at `c=1, 2, 4`.
  3. Sweep Stage 2 (Fast-path target pruning): `INFERNIX_DECODE_MOE_MASS_CAP in {0.20, 0.15, 0.12, 0.10}`.
- **Acceptance:** Stage 1 judged purely on net `tok/s` (`c=1..4`). Stage 2 requires passing **both** NIAH `32/32` + `256/256` **and** `tool-eval-bench` (`15/15` = `100/100`) + KL/IQS gate (`docs/maintainer/model-quality.md`).

#### `T08` (`P1`): Shrink Non-MoE Fixed Bytes (Output Head, Full-NVFP4 DFlash2, and MTP Weights)
- **Hypothesis:** Fixed non-MoE reads (the FP8 output head `[vocab, 3072]`, the 5-layer DFlash2 drafter, or the MTP layer) represent a constant DRAM tax every decode round.
- **Codebase Reality Check (Verify First in `T01`/`T02`):**
  - `presets/nemochonk-nano-fast.sh` already sets `INFERNIX_TIERED_LM_HEAD=1` (3-bit Hot + 1.008-bit Cold Hadamard-32 Pass-1 + Top-128 exact FP8 refinement in `tiered_lm_head.cu`), and `dflash2.cpp` scans only the top `65,536` priority-ordered rows (`24 MiB`) during drafting! First measure in `T02` whether full `text/output_head` FP8 (`~384–768 MiB` depending on Tekken vocab `131072`) is ever read in full during sampled/tree verification (`T=1.0, min_p=0.005`), or if `tiered_lm_head` / `screened_head_top_fp8` already screens all paths!
  - In [`tools/convert/official_recipes.py#L1211-L1265`](../../tools/convert/official_recipes.py#L1211-L1265), check which recipe built `NemoChonk-Nano-95B-A7B-DFlash2-Infernix.infernix` (`nemochonk_dflash2_nvfp4_mlp` vs `nemochonk_dflash2_nvfp4`, and whether DFlash2 shared attention QKV `[N, 3072]` is still Q8).
- **Implementation Plan:**
  1. If any sampled/tree verification path falls back to full FP8 `output_head` GEMV/GEMM (`project_into(p.output_head, ...)`), route it through `tiered_lm_head` / `screened_head_top_fp8` or evaluate an `nvfp4_mse` (`RHT-16`) output head refinement table.
  2. Inspect `NemoChonk-Nano-95B-A7B-DFlash2-Infernix.conversion.json`; if built with `nemochonk_dflash2` or `nemochonk_dflash2_nvfp4_mlp`, convert and A/B `nemochonk_dflash2_nvfp4` (plus optional NVFP4 DFlash2 QKV if registered) to halve drafter DRAM bytes per round.
  3. For MTP recipes (`nemochonk-nano-mtp.toml`), verify all 14 MTP dense shapes hit NVFP4 and check MTP routed experts pruning (`DRAFT_EXPERT_PRUNE` during MTP steps).
- **Acceptance:** Verified byte reduction via `ckt math workload` + `nsys`, `>= +2%` `c=1` or `c=4` decode throughput, NIAH `32/32` & `256/256` and `tool-eval-bench` `100/100` intact.

#### `T09` (`P1`): Eliminate Decode Launch/Sync Gaps & Unify Segmented DSA CUDA Graphs
- **Hypothesis:** At `~10 ms/round`, host-device synchronization gaps and segmented `cudaGraphLaunch` calls erode throughput.
- **Codebase Finding (High-Value Discovery from Source Inspection):**
  - Look at [`src/models/nemochonk/execution/forward.cpp#L2380-L2395`](../../src/models/nemochonk/execution/forward.cpp#L2380-L2395) (and `BatchDecodeGraph` / `MtpStepGraph`): **`DecodeGraph` and `BatchDecodeGraph` split the 40-layer trunk into 9 separate CUDA Graph segments per round** (`segments[0..8]`), breaking out to CPU between every one of the 8 DSA layers to launch `dsa_batch_cache_and_attend(...)` eagerly on the host!
  - Furthermore, after round verification, host readback of accepted token counts can stall the CPU before launching the next round's `cudaGraphLaunch`.
- **Implementation Plan:**
  1. Make `dsa_batch_cache_and_attend` **device-pointer / position-driven** (reading `d_positions` / `d_lens` from device memory allocated in `BatchDecodeGraph` / `DecodeGraph` / `MtpStepGraph`, with fixed VMM KV pool base pointers while VMM capacity isn't remapped), collapsing the **9 graph segments + 8 CPU DSA breakouts into a single monolithic (or 2-part head+tail, per Qwen4 T2) CUDA Graph**!
  2. If monolithic graph `cudaGraphLaunch` takes `> 300 us` on Grace CPU after round sync, split into a tiny **Head Graph** (embedding + Blocks `0..2`, `~25 us` CPU launch) + **Tail Graph** (Blocks `3..39` + head) so the GPU starts immediately while Grace submits the tail graph.
  3. Audit `DFlash2` context + propose graph coverage (`program.cpp#L2028,3475,3811`) to confirm zero uncaptured gaps or unnecessary `cudaStreamSynchronize` calls per round.
- **Verification & Acceptance:**
  - *Gate A:* `infernix_nemochonk_decode_real_test`, `infernix_nemochonk_program_real_test`, `infernix_nemochonk_engine_real_test`, `test_vmm_kv` (verify graph invalidation/recapture when `vmm_kv_pool` grows/remaps!).
  - *Gate B:* `nsys` confirms `9` graph segment launches + `8` host DSA launches collapse to `1` (or `2` head+tail) graph launch with inter-round GPU idle gap `< 50 us`.

#### `T10` (`P1`): Multi-Lane `decode-share` & Mixed-Load ITL/TTFT Sweep (`c=4..8`)
- **Hypothesis:** Both [`recipes/nemochonk-nano-fastest.toml`](../../recipes/nemochonk-nano-fastest.toml#L31) and [`nemochonk-nano-mtp.toml`](../../recipes/nemochonk-nano-mtp.toml#L24) set `decode-share = 0.0` (which prioritizes prefill whenever new requests arrive), whereas `20261220-changelog.md` benchmarked with `--decode-share 0.5` alongside `IdleWidePrefill` (`2048`-token busy prefill chunks).
- **Files & Symbols:**
  - [`recipes/nemochonk-nano-fastest.toml`](../../recipes/nemochonk-nano-fastest.toml), [`recipes/nemochonk-nano-mtp.toml`](../../recipes/nemochonk-nano-mtp.toml)
  - [`src/models/nemochonk/program/program.cpp#L2929-L2940`](../../src/models/nemochonk/program/program.cpp#L2929-L2940) (`IdleWidePrefill` busy chunk `2048U` vs `prefill-chunk = 20480`)
  - [`tools/bench/run_serve_concurrency.py`](../../tools/bench/run_serve_concurrency.py)
- **Experimental Matrix:**
  1. Benchmark `decode-share in {0.0, 0.25, 0.50, 0.67}` × busy `IdleWidePrefill` step size `{1024, 2048, 4096}` at `c=4` and `c=8` under:
     - Pure synchronized `llama-benchy` (`c=1, 2, 4`), and
     - Continuous arrival mixed prefill+decode load (`tools/bench/run_serve_concurrency.py`, recording **p50 / p95 / p99 ITL**, **p50 / p99 TTFT**, and aggregate tok/s).
  2. Verify that non-zero `decode-share` eliminates multi-second ITL spikes during concurrent `20k+` prefills without degrading pure `llama-benchy` `c=4`.
- **Acceptance:** Update recipe `decode-share` default if p99 ITL under mixed `c=4..8` load drops significantly while `llama-benchy` stays within `>= -1%` (or document separate low-ITL vs max-TTFT settings).

#### `T11` (`P1`): Long-Context Decode KV & FP8 DSA Indexer Scaling (`d8k -> d16k -> d64k+`)
- **Hypothesis:** Decode drops from `94.8` to `91.2 t/s` (`c=1`, `-3.8%`) and from `224.1` (`d0`) to `187.9` (`d8k`) to `183.9 t/s` (`d16k`, `-17.9%` at `c=4`). Since 32 of 40 blocks are constant-state GDP (`O(1)` per token) and the 8 DSA blocks attend only to `top_k` sparse tokens after indexing, the depth drop comes from **either** (a) the FP8 DSA indexer scanning all `L` cached `ik_cache` `[128, L]` keys + `indexer_topk` over `L` scores across 8 layers × `T` verify tokens, **or** (b) `BatchSplitAttention` split-K / VMM gather overhead and acceptance shifts.
- **Files & Symbols:**
  - [`src/ops/kernel/indexer_scores.cuh`](../../src/ops/kernel/indexer_scores.cuh), [`src/ops/kernel/indexer_topk.cuh`](../../src/ops/kernel/indexer_topk.cuh)
  - [`src/ops/kernel/dsa_attention.cuh`](../../src/ops/kernel/dsa_attention.cuh), [`src/ops/launcher/dsa_attention.cu`](../../src/ops/launcher/dsa_attention.cu) (`BatchSplitAttention`)
- **Implementation Plan:**
  1. Profile `d8k`, `d16k`, `d64k`, and `d128k` decode in `nsys` (`c=1` and `c=4`) to separate `indexer_scores` + `indexer_topk` latency from `dsa_attention` gather/split-K latency.
  2. Check `indexer_scores` at `T = 4..16` (`c=1..4` verify): confirm whether decode/verify uses the **4-query packed FP8/BF16 Tensor Core MMA** kernel across lanes/drafts (sharing the `[128, L]` `ik_cache` read across all `T` query columns in a lane, reading `ik_cache` **1× instead of `W×`** per lane!) — at `c=4, W=4` (`4` queries/lane × `4` lanes), reading `[128, L]` once per lane instead of 4× per lane cuts `ik_cache` DRAM traffic by **4×**!
  3. At `64k+`, compare exact `indexer_scores` vs `QsaHier64_16` hierarchical coarse-64 → fine-16 indexing and check `BatchSplitAttention` CTA wave sizing (`ceil(48 / T)`) for 1-ULP reduction-order stability.
- **Verification & Acceptance:**
  - *Gate A:* `infernix_dsa_fp8_test`, `infernix_dsa_attention_test`, `infernix_cuda_stack_check`, NIAH `32/32` & `256/256` at `64k+`.
  - *Gate B:* Measurable reduction in `d16k` and `d64k` `ms/round` at `c=1` and `c=4`.

---

### Phase 3: Native Blackwell (`sm_121a`) ISA & Mathematical Optimizations

#### `T12` (`P1`): Block-Scaled FP4/FP8 MMA (`OMMA` / `QMMA`) Audit & A16→A4 Crossover Re-Sweep
- **Hypothesis:** `nemochonk.cu` hardcodes `pair_min_tokens = 52` (`65` on `[3072, 768]`) and keeps `T <= 32` on BF16-activation A16 (`Gemv`, `Simt`, `SlicedK`). Meanwhile `INFERNIX_PREFILL_NVFP4_A4_TERMS=1` gates single-term TMA A4 (`launch_nvfp4_a4_tma_linear`) to `x.ne[1] >= 256` in [`nvfp4_dispatch.cpp#L85`](../../src/ops/linear/nvfp4/nvfp4_dispatch.cpp#L85), leaving `T = 52..255` on **2-term** `launch_nvfp4_a4_pair_r64`!
- **Files & Symbols:**
  - [`src/ops/linear/nvfp4/nvfp4_dispatch.cpp#L75-L103`](../../src/ops/linear/nvfp4/nvfp4_dispatch.cpp#L75-L103)
  - [`src/ops/linear/nvfp4/shapes/nemochonk.cu`](../../src/ops/linear/nvfp4/shapes/nemochonk.cu) (all 15 NemoChonk shapes)
- **Implementation Plan:**
  1. Run `ckt shapes bench` / `infernix_nvfp4_route_sweep` with a 32–48 MiB cold L2 flush across all 15 NemoChonk shapes `[N, K]` at `T in {1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 52, 64, 96, 128, 192, 256, 512, 2048, 20480}` comparing:
     - `A16` (`SlicedK` / `Mma`),
     - `1-term TMA A4` (`OMMA` `kind::mxf4nvf4`), and
     - `2-term A4 pair` (`OMMA`).
  2. Notice the `T = 52..255` gap in `nvfp4_dispatch.cpp#L85`! If 1-term TMA A4 beats 2-term `pair_r64` and `A16` down to `T = 48..64` (relevant for `IdleWidePrefill` taps, vision chunks, and medium prompts) while passing quality gates, lower the `256` single-term TMA threshold and tune per-shape `pair_min_tokens`.
  3. Confirm `T <= 32` A16 optimality (or switch any large-`N` shape like `[24576, 3072]` / `[12288, 3072]` at `T = 16..32` if 1-term OMMA wins).
- **Acceptance:** `infernix_linear_nvfp4_a16_test`, `infernix_linear_nvfp4_a4_test`, `0` route-transition cliffs, verified speedup on `ckt shapes bench`.

#### `T13` (`P2`): TMA / `cp.async.bulk` + `mbarrier` Deep-Queue Weight Streaming Audit
- **Hypothesis:** `48` SMs at `244 GB/s` (`~5.1 GB/s/SM`) require `3–4` stages of 128-bit/bulk loads in flight per SM to cover LPDDR5X latency (`~400–600` cycles).
- **Files & Symbols:**
  - [`src/ops/common/mbarrier.cuh`](../../src/ops/common/mbarrier.cuh) (note `fence_reads_before_async_refill()` `fence.proxy.async.shared::cta;` invariant!)
  - [`src/ops/linear/nvfp4/nvfp4_a16_sliced_k_mma.cuh`](../../src/ops/linear/nvfp4/nvfp4_a16_sliced_k_mma.cuh), [`nvfp4_a4_tma.cuh`](../../src/ops/linear/nvfp4/nvfp4_a4_tma.cuh)
  - [`src/ops/kernel/mxfp4_moe.cuh`](../../src/ops/kernel/mxfp4_moe.cuh), [`mxfp4_moe_prefill.cuh`](../../src/ops/kernel/mxfp4_moe_prefill.cuh)
- **Implementation Plan:**
  1. Check `ckt static --sass` and `ncu` synthetic memory-pipe utilization (`dram__bytes.sum.per_second`) on any decode/prefill GEMM below `85%` of `244 GB/s` (`< 207 GB/s`).
  2. For any latency-bound kernel below `85%` sustained bandwidth (e.g. `mxfp4_moe` decode/verify or `SlicedK` with `Stages=1..2`), test a `3–4` stage `cp.async.bulk` + `mbarrier` (or `cp.async.cg.shared.global` 16B) ring buffer, strictly checking `ckt math occupancy` so extra SMEM/registers do not drop active warps below the latency-hiding floor.
- **Acceptance:** `0` spills, `fence.proxy.async.shared::cta` verified on every generic→async SMEM handoff, synthetic `ncu` / microbench bandwidth lift `>= +5%` without `c=1` regression.

#### `T14` (`P1`): Fused Router Top-$k$ + Expert Dedup + Sorted Verify Columns + Global Scale Folding
- **Hypothesis:**
  1. Currently each of the 29 MoE layers runs **3 separate pre-MoE launches**: `sigmoid_router_scores_vec_kernel` (writes `[512, T]` FP32 scores to GMEM) → `sigmoid_router_topk_kernel` (reads `[512, T]`, writes `idx [10, T]` + `wt [10, T]`) → `mxfp4_moe_group_small_fast_kernel` (reads `idx, wt`, prunes, deduplicates, writes `u_expert, u_count, u_slots, u_toks, wt_eff`).
  2. Sorting/grouping verify columns by expert (`u_slots` / `u_toks`) already deduplicates expert reads; sorting `u_expert` descending by `u_count` (or grouping same-count experts) eliminates warp/CTA wave tail imbalance across 48 SMs when a base expert has `count=8` and a tail expert has `count=1`!
  3. Folding NVFP4's per-tensor global FP32 scale and `HcI8Residual` per-128-group scales into the producer/consumer epilogue removes standalone scale-multiply instructions/passes.
- **Files & Symbols:**
  - [`src/ops/kernel/sigmoid_router.cuh`](../../src/ops/kernel/sigmoid_router.cuh), [`src/ops/launcher/sigmoid_router.cu`](../../src/ops/launcher/sigmoid_router.cu)
  - [`src/ops/kernel/mxfp4_moe.cuh`](../../src/ops/kernel/mxfp4_moe.cuh), [`src/ops/launcher/mxfp4_moe.cu`](../../src/ops/launcher/mxfp4_moe.cu)
  - [`src/ops/kernel/wide_residual.cuh`](../../src/ops/kernel/wide_residual.cuh), [`src/ops/linear/nvfp4/`](../../src/ops/linear/nvfp4/)
- **Implementation Plan:**
  1. Fuse `sigmoid_router_topk` (`E=512, top_k=10` warp-register bitonic/radix top-10 + `load_balancing_bias` + sigmoid + `mass_cap` + `norm_topk_prob`) + `mxfp4_moe_group_small_fast` (draft pruning + dedup across `T <= 16` + `u_count`-sorted expert worklist) into **one single-CTA kernel** (`29 × 1` launch saved per round + eliminates `idx/wt` GMEM round-trip).
  2. Check `u_count`-descending worklist ordering in `mxfp4_moe_{up,down}_dedup_kernel` so heavy multi-token experts schedule in Wave 0 on all 48 SMs instead of straggling in the last wave.
  3. Audit NVFP4 global FP32 scale (`weight.global_scale`) and `wide_residual` `HcI8Residual` scale multiplies; fold into existing epilogue scale factors where unfused multiplies exist.
- **Verification & Acceptance:**
  - *Gate A:* Exact match against `infernix_sigmoid_router_test` (including lower-ID tie-breaking!) and `infernix_mxfp4_moe_test`; `infernix_cuda_stack_check` `0` spills.
  - *Gate B:* Microbench + `nsys` confirms `-29` launches/round and lower MoE tail wave time at `c=1..4`.

#### `T15` (`P2`): Attention, Indexer & Router Math (`exp2` Online Softmax, Split-K Shuffle Merge, Block-Scaled FP8/FP4 QK & Router)
- **Hypothesis:**
  1. Folding $\log_2 e$ into `attn_scale` so online softmax uses `ex2.approx.ftz.f32` instead of `expf` cuts SFU pressure in `dsa_attention`, DFlash2 sliding-window/full attention, and Pixtral attention.
  2. Two-level warp-shuffle split-K merge reduces GMEM/SMEM overhead in `BatchSplitAttention`.
  3. QK scoring (`dsa_attention` prefill/verify) and `[512, 3072]` `sigmoid_router` GEMM could use FP8 (`kind::mxf8f6f4` QMMA) or FP4 (`OMMA`) block-scaled MMA instead of BF16 `m16n8k16` HMMA.
- **Files & Symbols:**
  - [`src/ops/kernel/dsa_attention.cuh`](../../src/ops/kernel/dsa_attention.cuh), [`src/ops/kernel/indexer_scores.cuh`](../../src/ops/kernel/indexer_scores.cuh), [`src/ops/kernel/sigmoid_router.cuh`](../../src/ops/kernel/sigmoid_router.cuh)
- **Implementation Plan:**
  1. Inspect `dsa_attention.cuh` SASS for `MUFU.EX2`: apply `scale_log2e = attn_scale * 1.4426950408889634F` + `ex2.approx.ftz.f32` if `expf` multiply sequences remain, and audit the `BatchSplitAttention` reduction kernel (`splits <= 32`) for single-CTA 2-level warp-shuffle reduction.
  2. Prototype block-scaled FP8 (`QMMA` `mxf8f6f4`) on `dsa_attention` QK (where KV is **already** stored as `FP8_E4M3FN` + per-token scale in `PromptPv8`, currently unpacked to BF16 via `unpack_fp8x8_to_bf16x8` at [`dsa_attention.cuh#L16`](../../src/ops/kernel/dsa_attention.cuh#L16)!) — feeding the stored FP8 K directly into FP8 Tensor Core MMA eliminates software FP8→BF16 unpacking!
  3. Test FP8 `QMMA` on `[512, 3072]` router only if `T02` shows `sigmoid_router` exceeds `0.4 ms/round` or `> 2%` of prefill (note router weights are small `3 MiB/layer` BF16 and sensitive to expert boundary flips).
- **Verification & Acceptance:**
  - *Gate A:* Fast-path gated (`--reproducible` untouched); independent FP64 oracle in `test_dsa_fp8.cpp` / `test_sigmoid_router.cpp`; NIAH `32/32` & `256/256` + `tool-eval-bench` `100/100`.
  - *Gate B:* Measurable latency drop on `dsa_attention` / prefill without quality regression.

#### `T16` (`P2`): Sampling Fusion (Fused Greedy Argmax in `tiered_lm_head` & Gumbel-Max Speculative Sampling)
- **Hypothesis:** Fusing greedy argmax directly into the screened/tiered LM-head epilogue avoids writing/reading candidate logits, and Gumbel-max trick (`argmax_i (logit_i / T - log(-log(U_i)))`) or compact-shortlist rejection avoids full-vocabulary `131,072`-element FP32 softmax passes during lossless speculative sampling.
- **Files & Symbols:**
  - [`src/ops/screened_head/tiered_lm_head.cu`](../../src/ops/screened_head/tiered_lm_head.cu), [`src/ops/screened_head/screened_head.cu`](../../src/ops/screened_head/screened_head.cu)
  - [`src/ops/kernel/speculative_round.cuh`](../../src/ops/kernel/speculative_round.cuh), [`src/models/nemochonk/program/program.cpp`](../../src/models/nemochonk/program/program.cpp)
- **Implementation Plan:**
  1. Check `T02` `nsys` time spent in post-LM-head sampling (`sampling`, `top_logprobs`, `speculative_round`) under both greedy (`T=0`) and recipe defaults (`T=1.0, min_p=0.005`).
  2. For greedy rows, fuse final Top-128 exact refinement + `argmax` token ID output into a single kernel tail (zero global logit write).
  3. For lossless speculative verification (`BlockVerification` / `UniverTrees` at `T=1.0, min_p=0.005`), audit whether target verification currently materializes full `[131072, T]` logits + full-vocab softmax (`~68 MiB` R/W at `T=16` = `~0.28 ms` + kernel overhead), and test compact screened/tiered top-$K$ exact residual verification or single-pass online Gumbel/rejection sampling (noting `min_p = 0.005` naturally truncates the support to tokens within `0.005 * p_max`, i.e. $\Delta \text{logit} \le \ln(200) \approx 5.298 \cdot T$!).
- **Exact Math Opportunity (`min_p = 0.005` Exact Shortlist Proof):** Because `nemochonk-nano-fastest.toml` uses `min-p = 0.005` (`temperature = 1.0, top-p = 1.0`), **any** token with $\text{logit}_i < \text{logit}_{\max} - T \ln(1/\text{min\_p})$ has **exact mathematical probability $0$** after `min_p` filtering! Verify whether `tiered_lm_head` error bound guarantees 100% capture of the `min_p` survivor set or when fallback triggers.
- **Verification & Acceptance:**
  - *Gate A:* Seeded determinism (`seeded_sampled_mtp_deterministic`, `sampled_ngram_deterministic`), exact zero-TV distribution oracle test in `test_screened_head.cpp` / `test_program_real.cpp`.
  - *Gate B:* Measurable `ms/round` reduction on sampled (`T=1.0, min_p=0.005`) and greedy `c=1, 4`.

---

### Phase 4: Prefill Throughput, Prefix Cache & Host/GPU Overlap

#### `T17` (`P1`): Prefill Chunk-Size Sweep (`8k / 16k / 20.48k / 32k`) & MoE Prefill OMMA Route Audit
- **Hypothesis:** `prefill-chunk = 20480` trades off MoE expert weight reuse per chunk against workspace footprint and 24 MiB L2 pressure. Note NemoChonk has **`512` routed experts with `top_k = 10`** (not 128 top-6): at `20,480` tokens, average tokens per expert is $20480 \times 10 / 512 = 400$ tokens/expert (`~320` after `MASS_CAP=0.20`), whereas at `8,192` tokens it is `~160` (`~128` after `MASS_CAP`), and at `2,048` tokens (`pp2048`) it is only **`40` tokens/expert** (`< kTileM = 64` in `mxfp4_moe_prefill.cuh`!).
- **High-Impact Discovery (`kTileM = 64` vs `pp2048`):** At `pp2048` (`40` tokens/expert average!), `kTileM = 64` in [`mxfp4_moe_prefill.cuh#L19`](../../src/ops/kernel/mxfp4_moe_prefill.cuh#L19) runs at **~62% M-tile utilization** (and even lower at `pp512`: `10` tokens/expert = **15.6% M-tile utilization**)! That directly explains a huge part of why `pp` climbs from `4,550 t/s` at `d0` (`2048` tokens) to `6,237 t/s`!
- **Files & Symbols:**
  - [`recipes/nemochonk-nano-fastest.toml`](../../recipes/nemochonk-nano-fastest.toml) (`prefill-chunk = 20480`), [`src/models/nemochonk/program/program.cpp#L371`](../../src/models/nemochonk/program/program.cpp#L371) (`workspace_columns`)
  - [`src/ops/kernel/mxfp4_moe_prefill.cuh`](../../src/ops/kernel/mxfp4_moe_prefill.cuh), [`src/ops/launcher/mxfp4_moe.cu`](../../src/ops/launcher/mxfp4_moe.cu)
  - [`src/ops/linear/nvfp4/nvfp4_dispatch.cpp`](../../src/ops/linear/nvfp4/nvfp4_dispatch.cpp) (`INFERNIX_PREFILL_NVFP4_A4_TERMS`)
- **Implementation Plan:**
  1. Sweep `prefill-chunk in {4096, 8192, 12288, 16384, 20480, 32768}` on `16k`, `32k`, and `64k` cold prompts, measuring prefill `tok/s`, peak workspace GiB (ensuring 8-lane `2,097,152`-token VMM KV pool + `8 GiB` prefix cache fits comfortably in 128 GiB UMA), and TTFT.
  2. Benchmark `mxfp4_moe_prefill` OMMA across mean tokens-per-expert `{8, 16, 32, 40, 64, 128, 256, 400, 640}`:
     - Test adding a **`kTileM = 32` (single-warp-M `m16n8k64 × 2` or `m16` tile)** OMMA specialization specifically for **medium prefill batches (`64 <= T <= 4096`, where mean tokens/expert `<= 40`)**, while keeping `kTileM = 64` for `T > 4096` (avoiding the earlier mistake where `kTileM=32` was forced unconditionally onto `64K` / narrow decode and split hot experts!).
  3. Sweep `INFERNIX_PREFILL_MOE_MASS_CAP` (`0.20, 0.15, 0.25, 0.0`) and `INFERNIX_PREFILL_NVFP4_A4_TERMS` (`1` vs `2`) against NIAH `32/32` & `256/256` and prefill `tok/s`.
- **Acceptance:** `infernix_mxfp4_moe_a4_test`, `0` spills, NIAH `32/32` & `256/256` pass, verified prefill `tok/s` gain at `pp512`/`pp2048` and/or `32k–64k`.

#### `T18` (`P1`): Short-Context Prefill Scaling (`4.5k @ d0` → `6.2k t/s @ d16k`): GDP WY-48 Scan, Conv, Wide Residual & Indexer
- **Hypothesis:** Wait—why did `llama-benchy pp2048 @ d0` run at `4,550 t/s` while `pp2048 @ d8192` ran at `5,663 t/s` and `pp2048 @ d16384` ran at `6,237 t/s`?
  - In `llama-benchy --no-cache --pp 2048 --depth D`, the total prompt prefilled on a cold request is **`D + 2048` tokens** (`2,048` tokens at `d0`, `10,240` tokens at `d8192`, `18,432` tokens at `d16384`, all inside one `prefill-chunk = 20480`)!
  - Thus `T = 2048` (`4,550 t/s`) vs `T = 18432` (`6,237 t/s`, **`+37%` faster tok/s**) directly measures **single-chunk scaling from `T=2048` to `T=18432`**! That proves a large per-chunk fixed weight-read cost ( primarily `512` MXFP4 experts + NVFP4 weights read once per chunk regardless of `T`, plus `T17`'s `kTileM=64` underutilization at `T=2048`) and/or launch/GDP-chunk overheads at `T=2048`.
- **Files & Symbols:**
  - [`src/ops/kernel/gdp_scan.cuh`](../../src/ops/kernel/gdp_scan.cuh) (`gdp_prefill_fused_conv_native`, chunkwise-parallel WY-48 representation)
  - [`src/ops/kernel/wide_residual.cuh`](../../src/ops/kernel/wide_residual.cuh) (`use_i8_res` threshold `tokens >= 1024` at [`forward.cpp#L727`](../../src/models/nemochonk/execution/forward.cpp#L727))
  - [`src/ops/kernel/indexer_scores.cuh`](../../src/ops/kernel/indexer_scores.cuh) (`need_indexer = n_total > ix.top_k` at [`forward.cpp#L413`](../../src/models/nemochonk/execution/forward.cpp#L413))
- **Implementation Plan:**
  1. Using `T02`'s `nsys` traces at `T = 512`, `T = 2048`, and `T = 18432`, compare `ns / token` for every subsystem:
     - **MXFP4 MoE (`T=2048` vs `T=18432`)**: handled in `T17` (`kTileM = 16/32` for `T <= 4096`).
     - **GDP Prefill Scan (`gdp_prefill_fused_conv_native`)**: check via `ckt static --sass` whether the chunkwise-parallel WY-48 intra-chunk & inter-chunk recurrence uses **Tensor Core `HMMA` (`m16n8k16` BF16/FP16 → FP32)** for all dense chunk matmuls or falls back to SIMT FMA loops, and check CTA occupancy across 32/48 value heads on 48 SMs.
     - **Wide Residual (`HcI8Residual`)**: check `tokens >= 1024` threshold (test `512` for `pp512`) and bandwidth efficiency.
     - **DSA Attention @ `d0` (`n_total <= top_k`)**: when `need_indexer == false` (`T <= 2048` at `d0`), confirm `dsa_attention` runs flash causal MQA directly on dense KV without gathering/indexing overhead!
- **Verification & Acceptance:**
  - *Gate A:* `infernix_gdp_scan_test`, `infernix_wide_residual_test`, `infernix_dsa_fp8_test`, `infernix_cuda_stack_check` `0` spills.
  - *Gate B:* Lift `pp512` and `pp2048 @ d0` `tok/s` without regressing `d8k` / `d16k` / `64k`.

#### `T19` (`P2`): Prefix Cache Block-Size / Hit-Rate Analysis & Host/Vision/Snapshot Side-Stream Overlap
- **Hypothesis:**
  1. The 2048-token block-paged prefix cache already gave a `50.4×` TTFT speedup (`15.3 s -> 303 ms`) at `81k` cached tokens; agentic workloads with `1.5k–6k` system/tool schemas or multi-turn edits at `< 2048`-token increments may miss partial blocks if `block_size = 2048` is too coarse, whereas smaller blocks (`512` or `1024`) trade off GDP state snapshot overhead (`12 MiB` FP16 GDP state + conv state per tap!).
  2. Overlapping Tekken CPU tokenization, `--vision` Pixtral tower encoding, and prefix-cache snapshot D2D/D2H copies onto an async side stream hides non-trunk TTFT latency.
- **Files & Symbols:**
  - [`src/models/nemochonk/program/program.cpp`](../../src/models/nemochonk/program/program.cpp) (prefix cache block size `2048`, `tap_frontiers`, `encode_chunk_vision_images`)
  - [`src/models/nemochonk/execution/vision_tower.cpp`](../../src/models/nemochonk/execution/vision_tower.cpp)
  - [`src/models/nemochonk/frontend/`](../../src/models/nemochonk/frontend/)
- **Implementation Plan:**
  1. Measure prefix cache hit rates, `reused_tokens`, and snapshot memory cost on `tool-eval-bench` and multi-turn agentic traces (`tools/bench/run_serve_ttft_campaign.py`), comparing `2048`-token KV blocks + structural message-boundary taps (`tap_frontiers`, already active for `>= 128` tokens at [`program.cpp#L2947`](../../src/models/nemochonk/program/program.cpp#L2947)!) vs `1024`-token blocks.
  2. Profile prefix-tap snapshot copy cost and `--vision` Pixtral image encoding under concurrent decode; move snapshot state copies onto a dedicated non-blocking copy stream ordered by `cudaEvent_t` so active decode rounds are not delayed at tap boundaries, and ensure CPU Tekken tokenization runs outside the GPU execution lock.
- **Verification & Acceptance:**
  - *Gate A:* `infernix_nemochonk_program_real_test`, `infernix_nemochonk_vision_real_test`, `infernix_nemochonk_engine_real_test`.
  - *Gate B:* Improved multi-turn / multimodal TTFT and lower decode jitter during prefix snapshot taps.

---

### Phase 5: Final End-to-End Qualification & Honest Reporting (`AGENTS.md` Gate C)

#### `T20` (`P0`): Full Quality, Reproducibility & Benchmark Sign-Off
- **Mandatory Checks Before Claiming Completion:**
  1. **Unified Build & Serial GPU CTest Gate (`-j 1` per `20261220-changelog.md` to prevent GB10 UMA OOM):**
     ```bash
     ninja -C build-native -j "$(nproc)" infernix-serve infernix_bench
     ctest --test-dir build-native -R "infernix_cuda_stack_check|nemochonk|screened_head|gdp_scan|mxfp4_moe|sigmoid_router|wide_residual|dsa_fp8|linear_nvfp4" --output-on-failure -j 1
     ```
     - Verify `infernix_cuda_stack_check` reports **0** new `STACK > 0` or `LOCAL > 0` symbols.
     - Verify `--reproducible` bit-invariance across `c=1` vs `c=4` and consecutive runs.
  2. **Standardized `llama-benchy` A/B Matrix (Exact Same Flags as `nemochonk-nano-fastest.toml` Header):**
     - `pp2048 tg128` at `--depth 0 8192 16384` × `--concurrency 1 2 4` (`--no-cache`, `--runs 3`).
     - `pp512 tg128` at `--depth 0` × `--concurrency 1 2 4` (`--no-cache`, `--runs 3`).
     - Compare every cell (`pp` and `tg`, mean ± std, worst case, and geomean) against the Section 1.1 baseline using `ckt math ab`.
  3. **Model Quality Gates (Mandatory for Any Fast-Path / Rounding / Pruning Change):**
     - **NIAH `32/32` (`64k`)** and **NIAH `256/256`** (`tools/niah_gate/niah_gate.py`): must maintain **100% (`32/32` and `256/256`)** accuracy.
     - **Tool-Calling Quality Gate (`tool-eval-bench`)**: must maintain **`100/100` (`15/15`)** quality.
  4. **Documentation & GB10 Rebase Changelog:**
     - Update [`recipes/nemochonk-nano-fastest.toml`](../../recipes/nemochonk-nano-fastest.toml) / [`nemochonk-nano-mtp.toml`](../../recipes/nemochonk-nano-mtp.toml) measured header comments only with verified final numbers.
     - Record all landed changes, rejected/reverted hypotheses, negative results, SASS/resource deltas, and conflict-resolution rules in `docs/gb10/YYYYMMDD-changelog.md` per `AGENTS.md`.
     - Check `git diff --check` clean.

---

## 4. Per-Task Iteration Protocol (Fast Loop Discipline)

To keep iteration fast and rigorous on the 20-core GB10 host:

1. **Fast Compile & SASS Check (~2–4 s):** Compile the modified `.cu.o` target first, then link only the affected Op test + microbench (`ninja -C build-native -j "$(nproc)" <test> <bench>`) to pay the `~56 s` `-rdc=true` `nvlink` once. Run `ckt static --sass` / `ckt compare` immediately to verify instruction mix, `REG`, and `STACK=0, LOCAL=0`.
2. **Independent Oracle & Stack Ratchet (~3–15 s):** Run the targeted Op oracle test + `infernix_cuda_stack_check` before any timing run.
3. **Microbench & Quick Native Smoke (~20–45 s):** Measure Op-level delta via `ckt shapes bench` or the Op bench (`ckt math ab`), then run a quick `infernix_bench` (`c=1` and `c=4`) smoke run. Do **not** run the full multi-depth `llama-benchy` + `256/256` NIAH matrix after every micro-edit; reserve full matrix sweeps for milestone sign-offs and `T20`.
4. **Preserve Negative Findings:** Record every rejected hypothesis (e.g., if an L2 hint hurts hit rate, if PDL increases register live ranges, or if `MASS_CAP < 0.20` drops NIAH `256/256`) directly in Section 2 / the `docs/gb10/` changelog rather than silently discarding it.
