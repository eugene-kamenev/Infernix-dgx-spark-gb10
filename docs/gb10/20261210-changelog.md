# GB10 (`sm_121a`) Changelog — 2026-12-10 (Native OCP MXFP6, Qwen4-35B Dense RHT16/Nvfp4A4Pair, and Two-Term OMMA W4A16 Decode)

## 1. Commit Range & Accounting

- **Branch & Commit Range:**
  - Base commit: `89497340a` (`chore: Update run script for Qwen3.8-FN and README.md`).
  - Covered commits (`89497340a..9340aadc3`, 2 commits):
    1. `958d97ab5` (`feat(ops,qwen4_exp,convert): add native OCP MXFP6, Qwen4-35B dense Nvfp4A4Pair/RHT16-All, and launcher variants`)
    2. `9340aadc3` (`HEAD -> main`, `perf(qwen4_exp): add Qwen4-35B two-term OMMA A4R decode and qualify Dense8 A4R`)
- **Diff Accounting (`89497340a..9340aadc3`, excluding `cuda-kernel-toolkit/`):**
  - `73` changed files (`73 files changed, 5,507 insertions(+), 164 deletions(-)`): `11` new files (`A`), `62` modified files (`M`), `0` deleted files (`D`).
- **Verification & Measurement Status (`build-native` on GB10 `sm_121a`, CUDA 13.0):**
  - **CTest suite (verified after final C++/CUDA edits in `9340aadc3`):**
    - `infernix_cuda_stack_check`: Passed (`1.86s`, `0` new stack/local spills; `gate_up_omma_a4r_kernel`: `REG:80 STACK:0 SHARED:12592 LOCAL:0`; `down_omma_a4r_kernel`: `REG:72 STACK:0 SHARED:14896 LOCAL:0`).
    - `infernix_qwen4_exp_fast_paths_test`: Passed (`0.05s`).
    - `infernix_offloaded_moe_layer_test`: Passed (`103.94s`).
    - `infernix_offloaded_moe_wide_test`: Passed (`19.80s`, covers `test_w4a16_a4r_35b` across `T=1,2,4,8,12`, mixed `WideA16::kExact`, `0x0000`/`+Inf` edges, and `staging_slots=16` forked passes).
  - **Perplexity (`infernix-perplexity --corpus eval/corpora/perplexity-1m/manifest.json --quick --kv-dtype bf16`, `261,161` tokens) & Throughput (`infernix_bench --kv-dtype bf16 -p 512,2048 -n 128 -r 5`):** Measured on `958d97ab5` + initial Option 1/Option 2 edits (prior to adding `unstaged_direct` PDL bypass for `kA16` + `kA4Residual` in `moe_layer.cu` and `device_experts` gating in `fast_paths.cpp`):
    - `Dense8` default (Option 1 `expert-a4-residual`): PPL `4.719591` (`1284.0 tok/s`), `pp512` `2608.30 ± 4.22`, `pp2048` `3714.11 ± 26.02`, `tg128` `66.40 ± 0.05`.
    - `Dense8` Q8 fast paths + Option 1: PPL `4.717552` (`1595.2 tok/s`), `pp512` `3312.98 ± 13.24`, `pp2048` `5367.27 ± 21.31`, `tg128` `66.02 ± 0.05`.
    - `Dense8` Option 1 + Option 2 (`expert-a4-residual-decode`): PPL `4.718726` (`1292.4 tok/s`), `pp512` `2994.63 ± 20.12`, `pp2048` `3813.00 ± 20.21`, `tg128` `70.56 ± 0.03`.
    - `Dense8` Q8 fast paths + Option 1 + Option 2: PPL `4.719676` (`1631.2 tok/s`), `pp512` `3936.62 ± 49.55`, `pp2048` `5631.75 ± 10.10`, `tg128` `70.20 ± 0.04`.
    - `RHT16-All` default (Option 2 auto): PPL `4.767168` (`1588.0 tok/s`), `pp512` `3917.42 ± 40.88`, `pp2048` `5471.66 ± 31.87`, `tg128` `85.57 ± 0.13` (`+nvfp4-a4-pair`: PPL `4.770328`, `1697.2 tok/s`, `pp512` `4187.85 ± 37.18`, `pp2048` `6033.15 ± 13.48`, `tg128` `85.58 ± 0.07`).
    - `MXFP6_E2M3` default (Option 2 auto): PPL `4.721331` (`1570.5 tok/s`), `pp512` `3865.28 ± 30.68`, `pp2048` `5369.84 ± 19.16`, `tg128` `71.95 ± 0.06`.

---

## 2. Architectural Rationale ("Why")

1. **Native OCP MXFP6 (`mxfp6_e3m2_g32_e8m0` / `mxfp6_e2m3_g32_e8m0`) for Memory-Bandwidth-Bound GB10 (`958d97ab5`):**
   - GB10 decode is tightly memory-bandwidth-bound on dense weights, while 4-bit `nvfp4` quantization on sensitive Qwen4 dense layers (`gdn/*`, `moe/shared/*`) degraded benchmark quality relative to Q8/BF16 references.
   - Implementing native OCP MXFP6 with block-32 `E8M0` scales cuts dense weight bandwidth by `25%` vs Q8/FP8 (`6 bpw` payload + `g32_scale_rows16_v1` layout), uses hardware F2FP decode GEMV / fused GDN & SwiGLU paths (`DenseKernels::Mxfp6` inheriting `Q8SlicedK`/`GdnConvFused`), and uses native `sm_121a` `mxf8f6f4` TMA Tensor Core W6A8 MMA (`FastPath::Mxfp6A8`, `ops::LinearRoutes::Mxfp6A8`) at `T > 64` prefill alongside W6A16 Ring MMA for exact/small batches.
   - Tightened Q8 `[12288, 2048]` and `[1024, 2048]` column-invariance gating, fixed FP8 `after_wait_restrict` aliasing, and updated lossless MXFP6 alignment checks.
2. **Qwen4-35B Dense `Nvfp4A4Pair`, `a16_rht16_decode`, and `RHT16-All` (`958d97ab5`):**
   - Extended `Nvfp4A4Pair` (`K = 2048, 4096`) and `a16_rht16_decode` to Qwen4-35B dense shapes (`n1024_k2048`, `n2048_k512`, `n2048_k4096`, `n9856_k2048`, `n10240_k2048`, `n12288_k2048`) with GB10 `48`-SM tile/crossover tuning, qualified `ExpertA4OmmaNarrow` for `{Q8, true}`, and added the `qwen4_35b_a3b_rht16_all` converter recipe and `--variant` selector in `tools/run_qwen4_35b.sh`.
3. **Two-Term Narrow OMMA W4A16 Decode (`H=2048, I=512`) & `Dense8` `ExpertA4Residual` Qualification (`9340aadc3`):**
   - Running Qwen4-35B routed experts with single-term W4A4 (`--expert-a4-activations`) added `+0.025–0.028` PPL regression (`4.747` on `Dense8`/`MXFP6_E2M3`, `4.795` on `RHT16-All`), whereas two-term residual A4R preserves W4A16 reproducible perplexity (`Dense8` `4.7176–4.7197` vs `4.7201`; `MXFP6_E2M3` `4.7213` vs `4.7207`).
   - Added `gate_up_omma_a4r_kernel<Qwen4_35BExperts>` and `down_omma_a4r_kernel<Qwen4_35BExperts>` (`mma_nvfp4_e4m3` with `{0,4},{1,5},{2,6},{3,7}` B-operand nibble pairing, SMEM double-buffered staging, `mma` FP32 accumulation, `omma_rcp_nr`, and `omma_swiglu_bf16`) using a single `omma_quantize_a4r_x_chunk` call site so both kernels compile at `STACK:0 / LOCAL:0` without enlarging allowlists.
   - On Qwen4-35B (`256` experts, `top-8`), prefill prompts around `512` tokens route many narrow-M (`<= 12` tokens/expert) experts alongside wide experts, so `ExpertA4ResidualDecode` lifts both `tg128` (`+6.3%` to `+8.5%`, within `0.8–1.3%` of W4A4) and `pp512` (`+14.8%` to `+18.9%`).
   - Qualified `ExpertA4Residual` for `{DenseKernels::Q8, false, *KV}` across all 7 KV cache dtypes, removed the Flash-Next-only block on `ExpertA4ResidualDecode` while gating `select_fast_paths` on Flash-Next `(2560, 640)` or device-resident Qwen4-35B `(2048, 512)` (`load.device_experts`) because the CPU two-term engine only supports Flash-Next geometry, and extended `unstaged_direct` in `moe_experts` to `kA16` + `kA4Residual` 35B calls to eliminate dead `stage_kernel` launches and restore PDL overlap.

---

## 3. Subsystem Breakdown

### `include/` & Core Runtime (`include/`, `src/artifact/`, `src/core/`, `tools/cuda_stack/`)
- `M include/infernix/ops/linear.h`: Added `LinearRoutes::Mxfp6A8` (`4096`), widened `valid_linear_routes` mask (`8191`), and declared `linear_mxfp6_a8_workspace_bytes`.
- `M include/infernix/types.h`: Added `FastPath::Mxfp6A8` (`"mxfp6-a8"`, `kFastPaths` size `43 -> 44`).
- `M src/artifact/formats.cpp`: Registered native `mxfp6_e3m2_g32_e8m0` and `mxfp6_e2m3_g32_e8m0` artifact formats.
- `M src/core/weight.h`, `M src/core/weight_view.cpp`: Added `is_mxfp6` / 6-bit (`3/4` byte/elem) payload accounting and view helpers.
- `M tools/cuda_stack/cuda_stack_allowlist.json`: Added existing-pattern lossless `Mxfp6Format` `lossless_gemm_kernel` and `lossless_fallback_kernel` entries (production `mxfp6` / `omma_a4r` kernels remain at `STACK:0`).

### Ops & Quantization (`src/ops/`)
- `A src/ops/linear/mxfp6/{mxfp6_codec.cuh,mxfp6_dispatch.cpp,mxfp6_dispatch.h,mxfp6_format.cpp,mxfp6_format.h,mxfp6_gemv.cuh,mxfp6_kernels.cu,mxfp6_mma.cuh,sources.cmake}`: Implemented native OCP MXFP6 (`e3m2` & `e2m3`) codecs, W6A16 Ring MMA, W6A8 TMA MMA (`Mxfp6A8`, `T > 64`), and decode GEMV.
- `M src/ops/linear/sources.cmake`, `M src/ops/linear/linear.cpp`: Wired `mxfp6` linear dispatch and workspace sizing.
- `M src/ops/linear/fp8/fp8_a8_pair.cu`: Fixed `after_wait_restrict` pointer aliasing under PDL.
- `M src/ops/linear/nvfp4/{nvfp4_a4.cu,nvfp4_a4_tma.cu,nvfp4_dispatch.cpp,nvfp4_geometry.h,nvfp4_launch.cuh,nvfp4_shapes.h}` and `M src/ops/linear/nvfp4/shapes/{n1024_k2048.cu,n2048_k512.cu,n2048_k4096.cu,n9856_k2048.cu,n10240_k2048.cu,n12288_k2048.cu}`: Extended `Nvfp4A4Pair` (`K = 2048, 4096`), `a16_rht16_decode`, and Q8 `[12288, 2048]` / `[1024, 2048]` column-invariance fixes & GB10 crossovers.
- `M src/ops/gdn_input_proj/q8/{q8_gdn_input_decode.cu,q8_gdn_input_kernels.h}`, `M src/ops/wrapper/gdn_input_proj.cpp`: Added `mxfp6` support to fused GDN input projection decode/wrapper.
- `M src/ops/linear_swiglu/q8/{q8_dflash2_linear_swiglu.cu,q8_linear_swiglu_plan.cpp,q8_linear_swiglu_plan.h,q8_linear_swiglu_stream_pair.cu}`, `M src/ops/wrapper/linear_swiglu.cpp`: Enabled `mxfp6` in `linear_swiglu` planning and stream-pair kernels.
- `M src/ops/lossless/{linear_impl.cuh,lossless_linear.cu}`: Added `Mxfp6Format<E2M3>` / `<E3M2>` lossless exact-oracle paths and alignment validation.
- `M src/ops/offloaded_sparse_moe/cuda/narrow_a4_omma.cuh`: Added `omma_quantize_e2m1x8`, `omma_quantize_e2m1x16`, `omma_quantize_a4r_block`, `omma_quantize_a4r_x_chunk`, `GateUpOmmaA4RShared<G>`, `DownOmmaA4RShared<G>`, `gate_up_omma_a4r_kernel<G>`, `down_omma_a4r_kernel<G>` (`kOmmaA4RMinBlocks = 6`, `STACK:0 / LOCAL:0`), and `launch_expert_pass_a4r_omma(...)`.
- `M src/ops/offloaded_sparse_moe/cuda/moe_layer.cu`: Wired `NarrowA16::kA4Residual` for `moe::kQwen4_35BShape` in `launch_pass` / `moe_experts`, and extended `unstaged_direct` to `kA16` + `kA4Residual` 35B calls for PDL overlap without a dead `stage_kernel`.

### Model, Execution & Fast Paths (`src/models/`)
- `M src/models/qwen3_5/program/planning/{fast_paths.cpp,fast_paths.h}`: Propagated `FastPath::Mxfp6A8` / `Mxfp6` configuration alignment.
- `M src/models/qwen4_exp/execution/{forward.cpp,parameters.cpp}`: Integrated `is_mxfp6` routing in `shared_swiglu`, `Mxfp6A8` prefill routes, and MXFP6 parameter weight byte sizing.
- `M src/models/qwen4_exp/program/program_impl.h`: Reserved `linear_mxfp6_a8_workspace_bytes` workspace for `Mxfp6A8`.
- `M src/models/qwen4_exp/program/{fast_paths.h,fast_paths.cpp}`:
  - Added `DenseKernels::Mxfp6` qualifications (`Mxfp6A8`, `Q8SlicedK`, `GdnConvFused`, `QsaPrepareFused`, `RouterMma`, `ExpertA4Residual`, `ExpertA4ResidualDecode`, serving/speculative paths).
  - Qualified `ExpertA4OmmaNarrow` for `{DenseKernels::Q8, true}` (`kQualified`) and `ExpertA4Residual` for `{DenseKernels::Q8, false, *KV}`.
  - Added `expert_a4_residual_decode_supported(text, load)` and pure `select_fast_paths(configuration, text, load, has_output_head_screen, options)` overload gating `ExpertA4ResidualDecode` to Flash-Next `(2560, 640)` or device-resident Qwen4-35B `(2048, 512 && load.device_experts)`.

### Converter & Tools (`tools/`)
- `A tools/artifact/codecs/mxfp6_g32.py`, `M tools/artifact/{formats.py,layouts.py,tensor_output.py}`: Python MXFP6 `e3m2`/`e2m3` codec (`g32_scale_rows16_v1`) and format/layout metadata.
- `A tools/convert/quantization/mxfp6.py`, `M tools/convert/{methods.py,recipe.py,official_recipes.py}`: Added `mxfp6_absmax` / `mxfp6_mse` quantizers, `qwen4_35b_a3b_rht16_all` recipe, and MXFP6 official recipes.
- `M tools/run_qwen4_35b.sh`: Added `--variant` / `MODEL_VARIANT` selector (`fastq-rht16`, `rht16-all`, `mxfp6-e2m3`, `dense8`), environment-preserving `EXPERT_A4_SET` defaults (`1` for `fastq-rht16`, `0` for others), and variant/option-gated `FAST_PATH_ARGS` (note: post-staging unstaged edits remain in the working tree outside commit `9340aadc3`).

### Tests & Benchmarks (`tests/`, `bench/`)
- `M bench/ops/{linear_bench.cu,quantized_weight.cuh}`: Added MXFP6 benchmark weight generation and CLI support.
- `M tests/artifact/test_codecs.py`, `A tests/convert/quantization/test_mxfp6.py`, `M tests/convert/test_flash_next_recipes.py`: Added Python MXFP6 codec, quantizer, and RHT16/MXFP6 recipe tests.
- `A tests/ops/linear/test_mxfp6.cpp`, `M tests/ops/linear/{linear_test_common.cpp,linear_test_common.h,test_nvfp4_a4.cpp,tests.cmake}`, `M tests/ops/{quantized_weight.h,test_gdn_input_proj.cpp,test_lossless_linear.cpp}`: Added native MXFP6 linear/lossless/GDN oracle tests and extended `Nvfp4A4Pair` coverage.
- `M tests/models/qwen4_exp/test_fast_paths.cpp`: Added `DenseKernels::Mxfp6` / `{Q8, false}` `ExpertA4Residual` checks, updated stale comments, and added `select_fast_paths` geometry + `device_experts` gating tests.
- `M tests/ops/test_offloaded_moe_wide.cu`: Added `test_w4a16_a4r_35b` covering `T=1,2,4,8,12` vs `fp64_a16_col`, mixed `WideA16::kExact`, all-zero/`+Inf` columns, and `staging_slots=16` forked passes (`PassPhase::Resident`/`Staged`).

---

## 4. Rebase Conflict Resolution Policy

- **Native OCP MXFP6 (`include/`, `src/ops/linear/mxfp6/`, `tools/convert/quantization/mxfp6.py`):** Preserve native `mxfp6_e3m2_g32_e8m0` / `mxfp6_e2m3_g32_e8m0` `sm_121a` codecs, TMA W6A8 (`Mxfp6A8`), and GEMV decode paths; accept upstream format additions additively without regressing `Mxfp6` qualification in `fast_paths.cpp`.
- **GB10 Qwen4-35B `Nvfp4A4Pair` & `Mxfp6` Shape Tuning (`src/ops/linear/nvfp4/shapes/`):** Keep GB10 `48`-SM tile schedules and crossovers over upstream RTX 5090 `170`-SM constants.
- **Qwen4-35B Two-Term OMMA W4A16 Decode (`narrow_a4_omma.cuh`, `moe_layer.cu`, `fast_paths.cpp`):** Preserve `kQwen4_35BShape` OMMA A4R kernels (`kOmmaA4RMinBlocks = 6`, single-call-site `omma_quantize_a4r_x_chunk` for `STACK:0`), `unstaged_direct` PDL bypass for `kA16` + `kA4Residual`, `{DenseKernels::Q8, false}` `ExpertA4Residual` qualification, and `device_experts` gating in `select_fast_paths` unless CPU `a4r_expert.cpp` / `CpuExpertTeam` is also parameterized for `2048 / 512`. Keep `run_qwen4_35b.sh` conditional `EXPERT_A4` / `FAST_PATH_ARGS` gating aligned with `fast_path_applies`.
