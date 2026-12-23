# GB10 Changelog — 2026-12-21 (Unified Integration: Muse Glimmer, Review Fixes, DSpine2, Presets & Installer)

---

## Part A: Muse Glimmer 1.5 30B Port + DFlash2 + Async Upload Staging (`feat/muse-glimmer` @ `3608cbde5`)

## 1. Commit range & accounting

- **Branch**: `feat/muse-glimmer`
- **Base commit**: `434e474ae` (`fork/pr/nemochonk-engine`, plus PR #33 `--ban-cjk` compatibility)
- **Upstream reference**: `wallawalla47/infernix` (`upstream/main` @ `47f03175e`)
- **Working-tree diff vs base (`HEAD`)**: `307` tracked files changed (`+55,150 / -2,164`), plus `2` new files (`src/ops/linear/nvfp4/shapes/muse_glimmer.cu`, `src/runtime/engine/muse_glimmer_link_shim.cpp`) and this changelog. `cuda-kernel-toolkit/` is intentionally excluded from file-by-file enumeration.
- **Note**: `src/ops/dynamic_grouped_conv/bf16/bf16_dynamic_grouped_conv_prepare_fused.cu` was removed from the working tree after reverting to the local `HEAD` `dynamic_grouped_conv` API and adding `H = 6656` + NVFP4 `(6656, 4096|19968)` support directly.

## 2. Architectural rationale ("Why")

1. **DGX Spark GB10 (`sm_121a`, 48 SMs, 128 GiB unified LPDDR5X UMA)**:
   - Enabled `compute_capability() == 121` alongside `120` in `src/runtime/engine/muse_glimmer_instance.cpp` and adapted `src/ops/linear/nvfp4/shapes/muse_glimmer.cu` for GB10's NVFP4 A16 `Gemv` / `Nvfp4SlicedInstance` / `Nvfp4A16MmaSchedule` templates.
   - Preserved GB10 persisting-L2 reservation (`9.0 MiB` = 3/8 of 24 MiB L2) and `wait_pinned_word` / `integrated_uma()` helpers in `src/core/device.{h,cu}`.
   - Preserved GB10 `ScreenedHeadCounters` and FP8 screened-head APIs alongside upstream `screened_head_wide`.
2. **Async `cudaErrorIllegalAddress` fix (`UploadStaging` ring + AArch64 release fence)**:
   - Muse Glimmer calls `upload_pinned()` with short-lived stack/`std::vector` host buffers (e.g. `added` in `generation.cpp::map_pages`, `host`/`at`/`penalties` in `generation.cpp::draw`, `&extent` in `dflash2_drafter.cpp`).
   - Our local `upload_pinned()` previously launched `upload_pinned_kernel` directly against the raw caller pointer without staging; under async execution the CPU freed/overwrote those buffers before the GPU kernel read them, triggering `cudaErrorIllegalAddress` (masked under `CUDA_LAUNCH_BLOCKING=1` and `compute-sanitizer`).
   - Restored the upstream `UploadStaging` 32 MiB mapped pinned FIFO ring (`cudaHostAllocPortable | cudaHostAllocMapped`, `cudaHostGetDevicePointer` with fallback, `cudaStreamCaptureModeRelaxed` around `reserve()`), added `__ldcv` loads in `upload_pinned_kernel` for wrap/replay coherence, and invoked `publish_pinned_memory()` (AArch64 `DMB ISHST` release fence) before launching the upload kernel.
3. **Eliminating the `A16ColumnInvariant` per-column GEMV fallback (1.90x faster DFlash2 rounds)**:
   - `nsys` profiling (`profiles/nsys/muse-glimmer-dflash2-baseline.nsys-rep`) showed `nvfp4_a16_gemv_kernel` consuming **2,387.7 ms (77% of decode time)**: `14,976` calls on `[8704, 6656]` (`130.7 us` avg) and `14,977` calls on `[6656, 4096]` (`28.7 us` avg).
   - Root cause: `trunk.cpp` passes `LinearPolicy::A16ColumnInvariant` for `qkvg` and `output`, while `linear_column_invariant_route(QType::NVFP4, ...)` returned `false`, triggering `linear.cpp`'s 1-column-at-a-time fallback loop (re-reading the entire 28.9 MB and 13.9 MB weight matrices up to 16x per DFlash2 round).
   - Wired `nvfp4_linear_column_invariant_route`, `Nvfp4LinearShape::invariant`, and `launch_invariant` (8 K-warps over identical K slices via `Nvfp4SlicedInstance`) for `K % 512 == 0` shapes.
   - Effective LPDDR5X bandwidth in `nsys` post-fix reached **191–202 GB/s** on `nvfp4_a16_sliced_k_mma_kernel`.
4. **DFlash2 `H = 6656` NVFP4 drafter integration**:
   - Enabled `H = 6656` and NVFP4 `(6656, 4096|19968)` in `dynamic_grouped_conv` while preserving GB10 schedule ladders.
   - Added `nvfp4_dflash2_attn_input_launch` for the drafter's `[6144, 6656]` NVFP4 Q/K/V parent (`q=4096, k=1024, v=1024`).
5. **Op/link boundary cleanup**:
   - Moved `linear_swiglu(..., const LoraAddend*)` forwarding and `rounded_mlp_fused_nvfp4` stubs from `src/runtime/engine/muse_glimmer_link_shim.cpp` into `src/ops/wrapper/linear_swiglu.cpp` so standalone op tests (`infernix_ops_linear_test`) link cleanly against `libinfernix_ops.a`.

## 3. Subsystem breakdown

| Subsystem | Action | Key files & mechanisms |
|---|---|---|
| `src/core/` | `M` | `device.{h,cu}` (`UploadStaging` 32 MiB mapped pinned FIFO ring, `__ldcv`, `publish_pinned_memory()` AArch64 fence, `cudaStreamCaptureModeRelaxed`), `paged_kv_cache.h` (`page_number`, `copy_pages`). |
| `src/ops/` & `include/infernix/ops/` | `A`/`M` | `linear/nvfp4/shapes/muse_glimmer.cu` (6 shapes + `launch_invariant`), `linear/nvfp4/nvfp4_dispatch.{h,cpp}` & `linear/linear.cpp` (NVFP4 `A16ColumnInvariant` dispatch), `attn_input_proj/nvfp4/nvfp4_attn_input_{plan.h,a16.cu}` & `wrapper/attn_input_proj.cpp` (`[6144, 6656]` DFlash2 Q/K/V), `dynamic_grouped_conv/**` & `wrapper/dynamic_grouped_conv.cpp` (`H = 6656`, NVFP4 `(6656, 4096|19968)`), `context_kv_materialize/materialize_nvfp4.cu`, `screened_head/screened_head_wide.cu`, `wrapper/linear_swiglu.cpp` (`LoraAddend` + `rounded_mlp_fused_nvfp4` stubs), sampling/readout/lossless/lora/rmsnorm_rope/bf16 `n256_k6656` ops. |
| `src/models/` | `A`/`M` | `muse_glimmer/**` (config, trunk, attention, DFlash2 drafter, frontend, program, vision), `dflash2/backbone.{h,cpp}`, `ablate/**`, `reasoning_loop.{h,cpp}`. |
| `src/runtime/` & `src/serve/` | `A`/`M` | `engine/muse_glimmer_instance.{h,cpp}`, `engine/muse_glimmer_link_shim.cpp`, `engine/instance_common.h`, `engine/engine.cpp`, `prefix_cache/paged_cache.{h,cpp}`, `prefix_cache/periodic_save.h`, `speculative/ngram*`, `expert_offload/prefix_pressure.{h,cpp}`, `serve_options.{h,cpp}`. |
| `src/text/` & `third_party/` | `A`/`M` | `tokenizer.{h,cpp}` (`MuseGlimmer` pipeline, `ignore_merges`), `jinja.{h,cpp}`, `json_input.{h,cpp}`, `script_ban.h`, `llama-jinja`, `xgrammar` (`atem.cc`). |
| `tools/`, `tests/`, `docs/` | `A`/`M` | `tools/cuda_stack/cuda_stack_allowlist.json` (+22 reviewed Muse Glimmer entries matching upstream `846464dbe`, 0 spills in modified NVFP4/device kernels), `tools/muse_glimmer/**`, `docs/muse-glimmer.md`, `docs/maintainer/muse-*`, `model-cards/Muse-Glimmer-1.5-30B-NVFP4-Infernix/**`. |

## 4. Verification & benchmarks on GB10

- **Model**: `Muse-Glimmer-1.5-30B-NVFP4-Infernix.infernix` (14.6 GiB target + 1.74 GiB DFlash2 drafter), `--kv-dtype int8 --greedy --top-k 0`, prompt `"Write a concise Python function to check if a number is prime, then explain its time complexity."`.
- **Short async matrix (no `CUDA_LAUNCH_BLOCKING=1`, `--prompt "Hello" --max-new 4`)**:
  - `int8` plain: PASS (`14.7 tok/s`, prefill `846.9 tok/s`)
  - `bf16` plain: PASS (`14.8 tok/s`, prefill `854.9 tok/s`)
  - `int8 --reproducible` plain: PASS (`14.9 tok/s`, prefill `664.5 tok/s`)

| Configuration | Mode | Prefill | Decode | Round time | Acceptance |
|---|---|---:|---:|---:|---:|
| Plain (`--spec off`, `max-new 128`) | `CUDA_LAUNCH_BLOCKING=1` | 939.3 tok/s | 14.1 tok/s | — | — |
| Plain (`--spec off`, `max-new 128`) | Async | 923.8 tok/s | **15.0 tok/s** | — | — |
| DFlash2 pre-invariant (`max-new 128`) | `CUDA_LAUNCH_BLOCKING=1` | 925.0 tok/s | 41.9 tok/s | 150.0 ms/round | 61.8% (6.25 tok/round) |
| DFlash2 post-invariant (`max-new 128`) | `CUDA_LAUNCH_BLOCKING=1` | 917.7 tok/s | 42.9 tok/s | 78.9 ms/round | 23.5% (3.34 tok/round) |
| DFlash2 post-invariant (`max-new 128`) | Async | 937.9 tok/s | **42.4 tok/s** | **78.9 ms/round** | 22.5% (3.34 tok/round) |
| DFlash2 post-invariant (`max-new 256`) | `CUDA_LAUNCH_BLOCKING=1` | 911.3 tok/s | 55.9 tok/s | 79.3 ms/round | 32.2% (4.40 tok/round) |
| DFlash2 post-invariant (`max-new 256`) | Async | 932.6 tok/s | **55.8 tok/s** | **79.3 ms/round** | 32.7% (4.40 tok/round) |

*(Per-round DFlash2 latency dropped from `150.0 ms` to `78.9–79.3 ms`, a **1.90x** speedup; switching `qkvg`/`output` from `gemv` to `sliced_k_mma` altered the greedy trajectory on this single prompt, reducing acceptance from 6.25 to 3.34 tok/round at 128 tokens and 4.40 tok/round at 256 tokens. Top async `nsys` kernels in `profiles/nsys/muse-glimmer-dflash2-async.nsys-rep`: `nvfp4_a16_sliced_k_mma_kernel` 56% + 27% = 83%, `rg16_linear::tile_kernel<Dense<202048, 6656>>` 4%, prefill `nvfp4_a16_mma_kernel` 1%, `wide_screen_kernel<6656, 2>` 1%, `bf16_a16_sliced_k_mma_kernel` 1%.)*

- **Oracle verification (`infernix_ops_linear_test linear_nvfp4_a16 --shape <N> <K>`)**: PASS for all 6 Muse Glimmer shapes (`8704 6656`, `6656 4096`, `39936 6656`, `6656 19968`, `6656 33280`, `8960 1536`).
- **CUDA stack-spill gate (`ctest -R infernix_cuda_stack_check`)**: **PASS** (`11,348` kernels checked on `infernix-serve`; 22 Muse Glimmer entries added to `tools/cuda_stack/cuda_stack_allowlist.json`, 0 new spills in `device.cu` or NVFP4 linear kernels).

## 5. Rebase conflict resolution policy

- `src/core/device.{h,cu}`: **Keep GB10** persisting-L2 (`9.0 MiB`), `integrated_uma()`, and `wait_pinned_word`, while **retaining** `UploadStaging` + `__ldcv` + `publish_pinned_memory()` AArch64 release fence.
- `src/ops/linear/nvfp4/**`: **Keep GB10** `/shapes/` schedules and `nvfp4_linear_column_invariant_route` + `shape.invariant`.
- `src/ops/dynamic_grouped_conv/**` & `src/ops/attn_input_proj/**`: **Keep GB10** schedule ladders and add Muse Glimmer `H = 6656` / NVFP4 routes.
- `include/infernix/ops/screened_head.h`: **Keep GB10** `ScreenedHeadCounters` and FP8 screened-head APIs alongside `screened_head_wide`.
- `tools/cuda_stack/cuda_stack_allowlist.json`: **Never** blindly overwrite with upstream Windows/RTX 5090 lists; audit and re-run `check_cuda_stack.py check/update` on `sm_121a`.
---

## Part B: Upstream Review Fixes Port (`fix/upstream-review-fixes` @ `a0f7634b1`)

## 1. Commit range & accounting

- **Branch**: `fix/upstream-review-fixes`
- **Base commit**: `4daeedeb5` (`origin/main`)
- **Upstream references**: `wallawalla47/infernix` (`upstream/main`: `3608cbde5` / `UploadStaging`, `e885a946d`, `9ab720921`, `c1ec38d94`, `c95f9d093`, `5e3e74b30`)
- **Scope**: `24` tracked files changed (`+592 / -167`) plus `tests/test_http_thread_pool.cpp` and this changelog (`cuda-kernel-toolkit/` excluded).

## 2. Architectural rationale ("Why")

1. **Async mapped-host upload safety (`src/core/device.{h,cu}`)**:
   - Restored the upstream `UploadStaging` 32 MiB mapped pinned FIFO ring (`cudaHostAllocPortable | cudaHostAllocMapped`, `cudaHostGetDevicePointer` with fallback, `cudaStreamCaptureModeRelaxed` around `reserve()`), `__ldcv` loads in `upload_pinned_kernel`, and `publish_pinned_memory()` (AArch64 `DMB ISHST` release fence). Prevents `cudaErrorIllegalAddress` when callers pass stack/`std::vector` buffers to `upload_pinned()` under async execution while preserving GB10 persisting-L2 (`9.0 MiB`), `integrated_uma()`, and `wait_pinned_word`.
2. **Cluster barrier synchronization (`src/ops/lora/lora_shrink.cu`, `e885a946d`)**:
   - Added `barrier.cluster.arrive.relaxed.aligned` / `barrier.cluster.wait.aligned` strictly in `lora_shrink_split_kernel` before rank-remote shared-memory writes (`*cluster.map_shared_rank(group_sum + ..., 0)`), eliminating the intermittent cluster launch fault when rank 0 has not yet started.
3. **Per-device CUDA launch caches & serialized QSA shared-memory opt-in (`9ab720921`)**:
   - Serialized `reserve_shared()` per device (`ReservedMarks[16]` + `g_reserve_mutex`) in `src/ops/qsa/qsa_select.cu` while checking `bytes + attributes.sharedSizeBytes > 48 KiB` and preserving all three GB10 marks (`g_global_reserved`, `g_wide_reserved`, `g_refine_reserved`).
   - Added per-device `id` caching in `src/ops/ggml/ggml_linear_a8.cuh` (`Device`, `allow_shared`, `resident`).
4. **VQ2 encoder negative-entry parity fix (`c1ec38d94` / DR-501)**:
   - Updated `vq2_codec.cuh`, `vq2_codebook.cu`, `vq2_kernel.cuh`, `inkling2/kv_codec.cuh`, and `tools/kv_codebook/make_vq2_codebook.py` so VQ2 encoders account for each pattern's own negative entries (`odd(p)`, scan-ordered `KVCacheVq2EncoderTables`), fixing suboptimal codeword selection.
   - Reproducible outputs on VQ2/K4V2 KV formats intentionally change (mathematical bug fix).
5. **Artifact, continuation-path, and adapter validation fixes (`c95f9d093`)**:
   - Checked `pinned_reserve` for `later_pinned_bytes` (`RX-1097`), resolved continuation parts strictly as UTF-8 (`RX-1031`), rejected duplicate safetensors header declarations (`RX-942`), retained adapter config text for warm-model keys (`RX-1234`), and used `kBf16P12MaxEscapes` (`RX-1052`).
6. **HTTP `ThreadPool` survival under allocation failure (`5e3e74b30` / RX-1014)**:
   - Patched `third_party/cpp-httplib/httplib.h` (`finished_threads_` switched to `std::list` with `splice`, guarded `jobs_.push_back`, in-place `dynamic_threads_.emplace_back`, and `scope_exit` queue shutdown) and registered `infernix_http_thread_pool_test`.

## 3. Subsystem breakdown

| Subsystem | Action | Key files |
|---|---|---|
| `src/core/` | `M` | `device.{h,cu}`, `weight_view.{h,cpp}` |
| `src/artifact/` & `src/models/` | `M` | `materializer.cpp`, `peft_lora.{h,cpp}`, `reader.cpp`, `safetensors.cpp`, `schema.cpp`, `bf16_packing.cpp` |
| `src/ops/` | `M` | `ggml/ggml_linear_a8.cuh`, `inkling2/kv_codec.cuh`, `kv_cache/{vq2_codec.cuh,vq2_codebook.cu,append/vq2_kernel.cuh}`, `lora/lora_shrink.cu`, `qsa/qsa_select.cu` |
| `third_party/` | `M` | `cpp-httplib/httplib.h` |
| `tests/` & `tools/` | `A`/`M` | `test_http_thread_pool.cpp`, `cmake/ProductTests.cmake`, `ops/{kv_cache_vq_reference.h,test_inkling2_attention.cu,test_kv_cache_vq.cu}`, `tools/kv_codebook/make_vq2_codebook.py` |

## 4. Verification on GB10 (`sm_121a`)

- **Build**: `infernix`, `infernix-serve`, `infernix_artifact_reader_test`, `infernix_artifact_materialization_test`, `infernix_http_thread_pool_test`, `infernix_ops_attention_test`, `infernix_ops_inkling2_test`, `infernix_ops_linear_test`, `infernix_inkling2_lora_binding_test` — all compiled & linked cleanly.
- **CTest (9/9 PASS)**:
  - `infernix_cuda_stack_check`: **PASS** (`1.98s`, zero new stack spills; no allowlist update required).
  - `infernix_artifact_reader_test`: **PASS** (`0.07s`).
  - `infernix_artifact_materialization_test`: **PASS** (`3.34s`).
  - `infernix_http_thread_pool_test`: **PASS** (`1.77s`).
  - `infernix_inkling2_lora_binding_test`: **PASS** (`0.02s`).
  - `infernix_kv_cache_vq_test`: **PASS** (`24.12s`).
  - `infernix_qsa_select_test`: **PASS** (`5.37s`).
  - `infernix_inkling2_lora_test`: **PASS** (`3.22s`).
  - `infernix_inkling2_attention_test`: **PASS** (`71.64s`).
- **Python syntax**: `python3 -m py_compile tools/kv_codebook/make_vq2_codebook.py` — **PASS**.
- **Skipped/not ported from upstream commits**: `hyper_connection_mix_fused.cu` (no pre-`cluster.sync()` remote writes on `origin/main`), `hyper_connection_prefill.cu` / `src/media/decode/png_decode.cpp` (absent on `origin/main`), `third_party/cpp-httplib/LOCAL_CHANGES.md` (absent), and `tests/artifact/test_peft_lora.cpp` (absent on `origin/main`).

## 5. Rebase conflict resolution policy

- `src/core/device.{h,cu}`: preserve GB10 persisting-L2 (`9.0 MiB`), `integrated_uma()`, and `wait_pinned_word`, alongside `UploadStaging` + `__ldcv` + AArch64 release fence.
- `src/ops/qsa/qsa_select.cu` & `src/ops/lora/lora_shrink.cu`: preserve GB10 schedules and wave sizing while retaining per-device `reserve_shared` serialization and `lora_shrink_split_kernel` cluster barriers.
- `src/ops/kv_cache/**` & `src/ops/inkling2/kv_codec.cuh`: retain DR-501 sign-parity logic and GB10 `__vsub4` comment/constraints.
- `third_party/cpp-httplib/httplib.h`: retain RX-1014 `ThreadPool` allocation-failure safety.

---

## Part C: Qwen4-35B-A3B DSpine2 Drafter Port (`feat/dspine2` @ `79820025b`)

## 1. Commit Range & Accounting

- **Base commit (`origin/main`)**: `4daeedeb55e9c0e3d574af92d428add82958336a`
- **Upstream reference**: `wallawalla47/infernix` DSpine2 commit series (`d1289d7e6~1..85e09f3f2`)
- **Branch**: `feat/dspine2`
- **Files changed**: 66 files (65 code/test/tool/doc files, `+8,607 / -131`, plus this changelog)
- **Excluded**: `cuda-kernel-toolkit/` (unchanged integrated toolkit; excluded from file-by-file enumeration)

## 2. Architectural Rationale ("Why")

1. **48-SM wave sizing in `screened_head` (`screen_grid`, `screen_grid_gmem_x`)**: On RTX 5090 (`170` SMs), `per_sm = 1` launches `170` CTAs (`170 * 8 = 1,360` candidate slots across `kListLength = 8`), so a flat top-256 selection averages `1.51` kept rows/CTA. On GB10 (`48` SMs), `sms * per_sm = 48` CTAs averages `5.33` rows/CTA and overflows `kListLength = 8` on flat distributions (`Q8 head rows ranks=64 flat T=16` dropped 2 rows above the cut). Rounding exact SM waves up to at least `170` CTAs capped at `kMaxGrid = 256` launches `192` CTAs (`4` exact waves at `per_sm = 1`, `2` exact waves at `per_sm = 2`) on GB10 while keeping `170` CTAs unchanged on RTX 5090.
2. **Zero-spill `qsa_positions_kernel`**: Replaced the `int mine[8]` local array with direct `(b0, n0)` / `(b1, n1)` register tracking for the two consecutive ascending blocks each thread handles, eliminating the 32 B local stack frame on CUDA 13.0 / `sm_121a`. Only `qsa_prepare_kernel` (32 B stack, matching upstream `85e09f3f2`) required an allowlist entry (`__nv_static__dspine2_kernels_cu...` normalized key).
3. **GB10 `tail/gate_up` (`4096x6144`, `T=1`) schedule**: Upstream used `Simt1` (`Direct` scale loads, `gx=512`), tuned for RTX 5090 (`-10 us` there). On GB10's 48 SMs and unified LPDDR5X UMA, `Simt1` averaged `83.8 us` globally (`91.2 us` inside proposal `cid=49947`). Switching `p.tokens == 1` uniformly to `Gemv` (`StagedRaw`, `gx=256`) lowered `tail/gate_up` to `77.3 us` avg (-7.8%) and median post-warmup proposal wall time from `3.78 ms` to `3.76 ms` (avg `3.79 ms` → `3.81 ms`).
4. **GB10 `qwen4_exp` integration + `UniverTrees`**: Adapted upstream's `models/qwen4` DSpine2 port onto GB10's `src/models/qwen4_exp/` (keeping device-resident MoE on unified memory, prefill CUDA graphs, FP8 HC prefill, pooled/FP8-TC QSA, `--ban-cjk`, 4096 default prefill chunk). Enabled `sampled_dflash_drafts` for `SpeculativeBackend::DSpine` under `BlockVerification` so DSpine2 participates in both sparse rejection sampling (`temperature > 0`) and GB10 `UniverTrees` (LiteTree), plus accurate `SpeculativeBackend::DSpine` telemetry.
5. **NVFP4 & Q8 drafter shape coverage**: Registered all 11 new NVFP4 A16 shapes required by `Qwen4-35B-A3B-DSpine2-NVFP4-Infernix` (including `kNvfp4N2048K6144`, caught during startup capture of `DFlash2 proposal 1x1`) alongside GB10-tuned Q8 bridge shapes (`8192x2048`, `2048x8192`). The remaining 10 smaller Q8 shapes run through `q8_dispatch.cpp`'s generic runtime fallback and totaled < 3.2 ms across 50 profiled rounds (< 0.06 ms/round).
6. **Host/runtime boundary**: Preserved GB10's 4-arg `ops::embedding` and `output_head_q8` naming; adapted `--spec dspine`, `--spec auto --draft-model`, `--draft-tokens auto`, `--spec-min-p`, `--lm-head-draft`, and `dspine2_table_bytes()` VRAM accounting.

## 3. Subsystem Breakdown

- **Core & runtime (`M`)**: `src/core/decode_graph.h`, `src/core/decode_graph_gate.cu` (`GraphGateDraftLength` conditional graph gate); `src/models/load_options.h`; `src/product/speculative_options.h`; `src/runtime/engine/{engine.cpp,model_instance.h,model_instance.cpp,qwen4_exp_instance.cpp}`; `apps/cli/options.cpp`; `src/serve/serve_options.cpp`.
- **Ops & quantization (`A`/`M`)**: `include/infernix/ops/{dspine2.h,sampling.h,screened_head.h}`; `src/ops/CMakeLists.txt`; `src/ops/common/fp_codec.cuh`; `src/ops/dspine2/{dspine2_common.cuh,dspine2_kernels.cu,dspine2_linear.cu,dspine2_readers.cu,sources.cmake}`; `src/ops/linear/nvfp4/{nvfp4_dispatch.cpp,nvfp4_shapes.h,sources.cmake,shapes/dspine2.cu}` (11 shapes incl. `2048x6144`); `src/ops/linear/q8/{q8_dispatch.cpp,q8_shapes.h,sources.cmake,shapes/dspine2_q8.cu}` (`8192x2048`, `2048x8192`); `src/ops/screened_head/screened_head.cu` (48-SM wave rounding in `screen_grid` / `screen_grid_gmem_x`).
- **Model `qwen4_exp` (`A`/`M`)**: `src/models/qwen4_exp/{config.h,config.cpp,weights.h,load.h,load.cpp,program_sources.cmake}`; `src/models/qwen4_exp/execution/{dspine2_operands.h,dspine2.h,dspine2.cpp,parameters.h,parameters.cpp,forward.h,forward.cpp}`; `src/models/qwen4_exp/program/{program_impl.h,dflash2_program.cpp,graph_set.cpp,prefill_walk.cpp,fast_paths.cpp,prefix/prefix_program.cpp}`.
- **Converter, tools, allowlist & docs (`A`/`M`)**: `docs/maintainer/dspine2.md`; `docs/gb10/20261221-changelog.md`; `tools/dspine2/{__init__.py,accept.py,quantize.py,reference.py}`; `tools/convert/{__main__.py,dspine2.py,official_recipes.py,sources/safetensors.py}`; `tools/cuda_stack/cuda_stack_allowlist.json` (+1 entry: `qsa_prepare_kernel`, 32 B stack).
- **Tests (`A`/`M`)**: `tests/ops/{test_dspine2.cpp,test_screened_head.cpp,tests.cmake}`; `tests/ops/linear/{test_dspine2_linear.cpp,tests.cmake}`; `tests/test_decode_graph_gated.cu`; `tests/convert/test_dspine2.py`.

## 4. Verification & GB10 Benchmark Results

- **Hardware / toolchain**: NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 128 GiB unified LPDDR5X), CUDA 13.0, Release (`build-native`).
- **Target & drafter artifacts**:
  - Target: `Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix` (`--ngram-volume Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram`, INT8 KV)
  - DSpine2: `Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix` (`370.8 MiB`)
  - DFlash2 baseline: `Qwen4-35B-A3B-DFlash2-IncoAI-Infernix.infernix` (`524.0 MiB`)
- **Tests**:
  - `infernix_ops_sampling_test screened_head`: PASS (incl. `Q8 head rows ranks=64 flat T=16`, 0 dropped/bad rows)
  - `infernix_ops_sampling_test dspine2`: PASS
  - `infernix_ops_linear_test dspine2_linear`: PASS
  - `infernix_ops_linear_test linear_nvfp4_a16 --shape 2048 6144`: PASS
  - `infernix_decode_graph_gated_test`: PASS (192 length-gated chains, 0 mismatch)
  - `infernix_cli_options_test`, `infernix_serve_options_test`: PASS
  - `infernix_cuda_stack_check`: PASS (10,766 kernels, 0 regressions; `qsa_positions_kernel` at 0 B stack)
  - `tests/convert/test_dspine2.py`: `py_compile` passed; runtime skipped (`torch` not installed in host Python environment)
- **End-to-end determinism (`--reproducible --greedy --seed 42 --max-new 128`)**:
  - `dspine2 --draft-tokens 7` Run 1 == Run 2 (`86.4 tok/s`, `2.74 tok/round`, `25.2%`), byte-for-byte & token-for-token identical.
  - `dspine2 --reproducible` == `dflash2 --reproducible` (`84.6 tok/s`), byte-for-byte & token-for-token identical. Both differ identically from `--spec off --reproducible` (`77.4 tok/s`) at line 5 (target `W=8` vs `W=1` FP tie-break).
- **A/B benchmark (technical prompt, `--max-new 256 --kv-dtype int8 --no-thinking`)**:
  - Greedy (`--greedy --seed 42`):
    - `plain` (`--spec off`): `84.8 tok/s` (`pp 1.12k`)
    - `mtp_auto`: `103.8 tok/s` (`pp 1.15k`, `2.51 tok/round`, `67.3%`)
    - `dflash2_auto` (IncoAI, 46 tree rounds): `124.8 tok/s` (`pp 1.20k`, `2.65 tok/round`, `58.3%`)
    - `dspine2_d7` (fixed 7): `87.3 tok/s` (`pp 1.20k`, `2.40 tok/round`, `20.3%`, 728 drafted — unfavorable fixed-length overhead)
    - `dspine2_auto` (before UniverTrees → with UniverTrees): `113.4 tok/s` → `123.3 tok/s` (`2.99 tok/round`, `54.9%`, 37 tree rounds, 9 side drafts)
    - `dspine2_auto_lmhead` (before UniverTrees/Gemv → after): `122.4 tok/s` → **`132.2 tok/s`** (`pp 1.23k`, `2.83 tok/round`, `55.9%`, 40 tree rounds, 12 side drafts; **+5.9% vs DFlash2-IncoAI, +55.9% vs plain**)
  - Sampled (`--temperature 0.7 --top-p 0.9 --seed 42`):
    - `plain_sampled`: `84.6 tok/s` (`pp 1.14k`)
    - `dflash2_auto_sampled`: `113.1 tok/s` (`pp 1.15k`, `2.40 tok/round`, `47.1%`, 48 tree rounds)
    - `dspine2_auto_lmhead_sampled`: **`116.0 tok/s`** (`pp 1.16k`, `2.47 tok/round`, `45.3%`, 36 tree rounds, 3 side drafts; **+2.6% vs DFlash2-IncoAI, +37.1% vs plain**)
- **Known caveats / unverified**:
  - `nsys` proposal average was `3.81 ms` (`Gemv`) vs `3.79 ms` (`Simt1`) despite lower median (`3.76 ms` vs `3.78 ms`) and lower kernel avg (`77.3 us` vs `83.8 us`); `qwen4-dspine2-opt` had 41 proposals vs 50 baseline.
  - RTX 5090 proposal/tail cost priors (`kResidentDSpine2ProposalCost = 0.37`, `kDSpine2TailStepCost = 0.0145`, `kTailGates = {3, 4}`) were kept unmodified; dedicated GB10 calibration remains open follow-up.
  - `outputs` across non-`--reproducible` fast-path arms differ due to batch/verify-width fast paths.
  - `vq2` / `k4v2` KV dtypes are explicitly rejected for DSpine2, matching upstream.

## 5. Rebase Conflict Resolution Policy

- **`src/ops/screened_head/`**: Preserve GB10 exact full-wave `>= 170` CTA rounding in `screen_grid` / `screen_grid_gmem_x` over upstream's bare `sms * per_sm`.
- **`src/ops/dspine2/`**: Preserve zero-spill `qsa_positions_kernel` register pairs and `Gemv` on `tail/gate_up` `T=1` over upstream `Simt1`.
- **`src/models/qwen4_exp/`**: Keep GB10 `qwen4_exp` directory and unified-memory/device-resident MoE defaults (`device_experts`, `UniverTrees`, prefill CUDA graphs, FP8 HC prefill, pooled/FP8-TC QSA, 4096 default prefill chunk) when adapting upstream `models/qwen4` changes.
- **`src/runtime/engine/`**: Preserve `sampled_dflash_drafts` inclusion for `SpeculativeBackend::DSpine` and `dspine2_table_bytes()` accounting.
- **`tools/cuda_stack/cuda_stack_allowlist.json`**: Preserve `__nv_static__dspine2_kernels_cu` normalized prefix required by the GB10 stack-check script.

---

## Part D: PR #32 Follow-up Integration and NSYS Optimization Plan (`pr32-head @ 2955531ae`)

## 1. Commit range & accounting

- **PR head integrated**: `2955531ae` (`feat(nemochonk): add xgrammar constrained decoding, V15 prompt parity, and Mistral defaults`), whose parent is `7377c8ba` (`fix: align sampling parameters`, already reflected in the new NemoChonk recipe).
- **Local branch**: `gb10-unified` at `b7a70514f` plus the working tree; no merge commit was created. The PR's deleted-path recipe change was mapped to `recipes/nemochonk-nano.toml` (`reasoning-effort = "high"`), and the local `--ban-cjk` refusal and Muse sampling changes were preserved.
- **Files integrated**: `src/models/nemochonk/frontend/{constraints.cpp,constraints.h,frontend.cpp,frontend.h,output_session.cpp,output_session.h,prompt.cpp,prompt.h}`, `src/models/nemochonk/program/program.cpp`, `src/models/nemochonk/sources.cmake`, `include/infernix/types.h` (`PromptOptions::output_constraint`), `src/runtime/engine/nemochonk_instance.cpp` (`grammar_cache_bytes`), `src/serve/translate.cpp` (`output_constraint`), and the matching `tests/models/nemochonk` / `tests/fixtures/nemochonk` updates.

## 2. Verification on GB10

- `ninja -C build-native infernix-serve infernix` succeeds. `infernix_nemochonk_frontend_test`, `infernix_nemochonk_output_session_test` and `infernix_nemochonk_prompt_golden_test` build; they are skipped at runtime because `INFERNIX_TEST_NEMOCHONK_TOKENIZER_DIR` is unset.
- Server smoke on `presets/nemochonk-nano.sh` with a `json_schema` request returned `content = {"x":7}` (reasoning 313 chars, `finish_reason = stop`), confirming the xgrammar constrained path is wired end to end.
- NSYS profiling (Nsight Systems 2025.3.2) produced the evidence behind the new optimization plan:
  - **Muse Glimmer prefill** (`infernix` CLI, chunk 512, 2,370-token prompt): 2.270 s prefill GPU, **87% in five `nvfp4_a16_mma_kernel` instantiations and no `nvfp4_a4` kernel**. The GB10 port intentionally adapted `shapes/muse_glimmer.cu` to A16; the upstream `2b65fa6ea` A4 shape registrations and the fused MLP remain unported. Chunk A/B: 128 → 512 raises prefill from 770/787/791 to 1,043/951/958 tok/s at c1/c2/c4.
  - **DSpine2 decode** (`infernix-serve --no-cuda-graph`, ngram off, greedy): `infernix:dflash.proposal` averages **7.33 ms GPU/round** (median 6.98 ms) vs DFlash2-IncoAI **3.18 ms** (median 3.12 ms); proposal share of decode GPU time 12.8% vs 5.7%. With CUDA graphs the NVTX range fires only at capture, so steady-state attribution needs `--no-cuda-graph` or a range around graph replay.
  - Reports and stats are saved under `profiles/nsys/20261221-*` (gitignored).

## 3. Plan and open items

- The task plan is [`docs/tasks/20261221-dspine-muse-nsys-optimization-tasks.md`](../tasks/20261221-dspine-muse-nsys-optimization-tasks.md): Muse A4 shape port (M1), fused MLP port (M2), GB10 TMA schedule tuning (M3), instrumentation/CLI sampling parity (M4–M5); DSpine2-aware multi-row cost policy (D1), proposal GPU cost reduction (D2), tail-gate GB10 calibration (D3), multi-lane drafter policy (D4).
- Rejected on this host: the upstream resident one-row DSpine cost A/B (0.09 draft / 0.13 DFlash2 proposal vs 0.15/0.10) was reverted — interleaved c1 means were 123.7 vs 137.1 (DSpine2) and 124.1 vs 126.7 (DFlash2). The multi-row DSpine2 cost model remains the structural gap.
- Implemented interim DSpine2 multi-row width policy: `kDSpineMultiRowWidth = INFERNIX_DSPINE_MULTIROW_WIDTH` (default 4) fixes the shared width for `--draft-tokens auto` multi-row DSpine2 rounds (capped by available drafts) and caps `pair_k` to it; 0 restores D-Cut. 3-pair interleaved A/B (T=1, runs 2): c4 221.3 vs 214.5 tg, c8 291.5 vs 266.7 tg, c2 within noise, c1 unaffected. Evidence: fixed-width sweep (K=4 best at c4/c8) and rows-limit A/B showed upstream's `rows <= 3` DSpine2 policy does not transfer to this GB10 FastQ artifact (rows 8 best at c8); NSYS at c4/c8 shows the proposal GPU cost growing from 7.33 ms (c1) to 10.45/12.34 ms (c4/c8), with concurrent-prefill attribution caveats.
- Added the DSpine2 multi-row proposal width cap (`INFERNIX_DSPINE_MULTIROW_PROPOSAL_CAP`, default on): the auto multi-row proposal drafts only `kDSpineMultiRowWidth` (4) instead of all 7, and `dflash2_verify_planes` uses the capped stride, removing tail steps 4..6 and the candidate/q verify copy. Cap-on/off A/B (width 4 both): c4 226.6 vs 216.9 tg (mixed), c8 279.7 vs 271.3 tg (2/3 pairs); two concurrent greedy requests with the full recipe produced identical content.
- Final combined 3-pair interleaved A/B (current default width 4 + proposal cap vs old D-Cut, T=1, runs 2): c4 224.7 vs 209.5 tg (+7.3%), c8 273.3 vs 250.0 tg (+9.3%), winning every pair. Targeted tests `infernix_rows_test`, `infernix_dspine2_test`, `infernix_dspine2_linear_test` pass; `infernix_qwen4_exp_fast_paths_test` does not link on this branch (undefined `dspine2_table_bytes` in `load.cpp`, pre-existing and unrelated to these edits).
- Reproducible check for the DSpine width policy: two concurrent requests in a minimal `--reproducible --greedy` config (bf16 KV, no A4/A8/ban-cjk) gave identical content under width 4 and width 0.
- Verified the official `tencent/Qwen4-35B-A3B-DSpine2-b8` card (mean accepted length 4.02 vs DFlash2-IncoAI 3.14; 5.12 at 64K–128K) against our conversion. On GB10 at the card's sampling (T=0.6, top-p 0.95, top-k 20), full-block DSpine2 (`--draft-tokens 7`, n-gram off) measured 3.93 accepted tokens/step including the bonus (book prompts ~2K, c1, 4 requests), versus ~2.84 with the throughput-tuned auto/gates (fewer drafts verified). Added preset envs `QWEN4_DRAFT_TOKENS` and `QWEN4_NGRAM_DRAFT_TOKENS` for the official-style quality check; at that time DSpine2 was the default, later switched to DFlash2-IncoAI (see the switch entry below).
- Retuned the DSpine2 NVFP4 routes on GB10 with `infernix_nvfp4_route_sweep`: per-shape ladders for `[2048,6144]`, `[8192,2048]`, `[10496,2048]`, `[4224,2048]`, `[2048,2048]` in `shapes/dspine2.cu`, and the fused gate/up `[12288,2048]` ladder in `dspine2_linear.cu` (RowTiles=1 sliced schedules; MMA is unavailable to the paired SwiGlu epilogue). Route sweeps measured 20–57% faster shapes at the DSpine token bands. End-to-end A/B (baseline vs tuned binary, T=1, runs 2): two-pair c2 148.9→162.6 tg (+9.2%, both pairs), c4 +1.9% (mixed), c8 +3.1% (mixed); a dedicated five-pair c1 run 120.1→122.3 tg (+1.9%, mixed, no regression). Shape oracle tests, `infernix_dspine2_test` and `infernix_dspine2_linear_test` pass. Default greedy outputs can differ from the route bits; the reproducible two-concurrent minimal-config output is unchanged, while a single-vs-concurrent reproducible difference was already present in the baseline.
- Official full-block A/B after the route retune (fixed 7 drafts, n-gram off, T=0.6/top-p 0.95/top-k 20, c1, two run pairs): accepted length 3.54 vs 3.53 (baseline vs tuned), tg 97.7→104.9 and 120.9→124.8 (tuned faster in both pairs). The absolute accepted-length sample varies by prompt set (3.5–3.9 across runs).
- Causal block truncation rejected: `dspine2_norm_senders`/the QSP bridge read six proposal senders (steps 0..5) per lane, so the 7-proposal block is not a causal prefix; truncating to the verified width would change the model mathematics, not just the ops.
- Retuned the DSpine2 Q8 bridge shapes with `infernix_q8_route_sweep` (tokens 6..48): `[8192,2048]` core head uses r64_t32 at 17..32 and r96_t96 at 33..48, `[2048,8192]` core embedding uses r16_t32_k128_a1 at 17..48 (production r32_t64 was 5–13% / 15–39% slower there); tokens 1..16 and >48 keep the previous routes. Q8 shape oracle tests pass. NVFP4-only vs +Q8 A/B (2 pairs, runs 2): c1 116.2→124.0 tg, c2 153.8→156.6, c4 222.4→221.7, c8 275.9→273.1.
- Direct DFlash2-IncoAI vs DSpine2 comparison (current binary, all route tuning). Auto T=1, n-gram on, runs 2: DSpine2 c1/c2/c4/c8 119.2/155.4/204.3/269.5 tg vs DFlash2-IncoAI 122.2/163.3/247.1/288.5. Official full-block mode (T=0.6, fixed 7, n-gram off): ~2K DSpine2 c1/c2 124.0/150.0 tg, accepted length 3.67 vs DFlash2 104.3/146.0, 3.05; 32K DSpine2 105.9/143.3, 3.47 vs DFlash2 115.1/139.9, 3.38. The producer's relative accepted-length claim is reproduced; DFlash2 remains faster in the auto-throughput mode at c4/c8.
- Implemented and tested 256 pass-1 candidates: `dspine2_pick` K=256 (`pick_kernel<8>`), dynamic DSpine2 screen policy (`rescored = candidates`), config env `INFERNIX_DSPINE_CANDIDATES` and preset `QWEN4_DSPINE_CANDIDATES`, plus DSpine pick tests at K=256. Official full-block A/B (3 pairs): accepted length 3.54 at 256 vs 3.26 at 128, throughput 118.5 vs 106.5 tg (pair-level mixed); auto T=1 (2 pairs): c1 116.7→131.3, c2 167.7→168.6, c4 235.6→226.3, c8 278.2→276.6. 256 is opt-in for quality; default remains 128.
- QSA split-size test: `kSplit=128` vs 64 gave c1 116.6→124.6, c2 147.8→152.5, c4 214.5→214.9, c8 274.8→268.5 tg; c8 worse both pairs, no consistent win, reverted to 64.
- Tail gate overrides added (`INFERNIX_DSPINE_TAIL_GATES`, `..._TAIL_ONWARD`, `..._TAIL_STEP_COST`) for GB10 A/B. Default `{3,4}` vs disabled at c1 auto (2 pairs) measured 119.4 vs 117.9 tg (mixed); default stays. No GB10 replay corpus was recorded, so full refit remains open.
- Practical prompt check (code, math, JSON extraction, 19 KB README retrieval; T=0.6 and greedy): DFlash2-IncoAI was faster in decode on all four in both modes. Full-block sampled mean accepted length was 6.10 (DFlash2) vs 5.70 (DSpine2 128) / 5.70 (DSpine2 256), with prompt-level wins split (DSpine2 won math and long). Greedy full-block mean was 6.28 vs 5.78 / 5.83. Outputs differ across drafters because default fast-path bits depend on verify width, so this small sample is not a controlled quality test; Tencent's 4.02/5.12 remains a 3,000-prompt aggregate.
- Switched the Qwen4 launcher default to DFlash2-IncoAI: `recipes/qwen4-35b-a3b.toml` now has `spec = "dflash2"` and the DFlash2-IncoAI `draft-model`; the preset defaults `DRAFT` to DFlash2-IncoAI and `QWEN4_SPEC=dspine` selects the DSpine2 artifact automatically. README/installation/preset/recipe docs updated. DSpine2 remains the opt-in accepted-length mode (`QWEN4_SPEC=dspine`, optional `QWEN4_DSPINE_CANDIDATES=256`); the direct auto benchmark and practical prompt tests favor DFlash2-IncoAI for decode throughput.
- Muse Glimmer M1 (partial): ported the calibrated static A4 MLP route. Added `nvfp4_static_a4.h`; `uses_a4=true` for Muse `[39936,6656]` and `[6656,19968]`; reciprocal TMA/MMA routes; K=6656/19968 in the A4 quantizer and TMA launch; A16 refuses calibrated matrices. `linear_nvfp4_a4` oracle tests pass for both shapes and NSYS shows A4 TMA/MMA kernels in prefill. CLI prefill at chunk 512 (2,370-token prompt) went from 1.03–1.04k tok/s with the A16 fallback to 1.99–2.03k tok/s with A4 (~+92–95%). WikiText PPL (63,260 tokens) was 6.27973 A4 vs 6.21386 A16 fallback (+1.06%); the A16 fallback is not the official A4 reference, so the quality gate remains open. The fused MLP op (M2) is still unlinked.
- Muse Glimmer M5: `infernix` CLI accepts `--top-k` up to 64 (Engine still enforces the model limit: Muse 64, others 20); the Muse config now runs with its default top-k=64 without the old `--top-k 20` workaround.
- Muse Glimmer M4 (partial): added and NSYS-verified `infernix:muse.layer` / `infernix:muse.mlp` NVTX ranges. A4 CLI chunk sweep at c1: 256 1.44k, 512 2.02k, 1024 2.12k, 2048 2.19k tok/s; the serving 512-vs-2048 A/B was mixed/noisy, so the recipe keeps `prefill-chunk = 512`. The serve NSYS CUPTI-capture issue remains documented.
- Fixed the local tiled A4 quantizer to honor the route's reciprocal flag (it previously forced non-reciprocal for Tiled128/Tiled256). M1 split-A4 WikiText PPL moved 6.27973 → 6.28103 as a result.
- Muse Glimmer M2 implemented with the local row-major A4 layout: added `nvfp4_rounded_mlp_fused.cu`, `SwiGluA4PlanesEpilogue`/producer-thread support, and removed the wrapper stub. Prompt widths run the fused gate/up epilogue + down TMA. Prefill 2,370-token prompt: M1 split-A4 1.99–2.03k → M2 fused **2.23–2.25k tok/s** (~+11–12%); A4 oracle tests pass. Fused-vs-split-A4 is not bit-signed: WikiText PPL 6.27646 (fused) vs 6.28103 (split); the official A4 quality gate remains open.
- Muse Glimmer M3 evaluated without adopting a change: down Tiled128 128-row/4-stage 2.25k vs 2.24k baseline (noise); down Tiled256 2.22/2.18k; gate/up 4-stage failed the 99 KiB shared-memory limit (118,912 B). Baseline 256-token/3-stage gate/up and 64-row/3-stage Tiled128 down remain.
- Known limitation: NSYS on the Muse `infernix-serve` process captured NVTX but no CUPTI CUDA activity in these runs (also with `--no-cuda-graph`); the CLI trace captured CUDA, and the plan records this as an instrumentation issue.
