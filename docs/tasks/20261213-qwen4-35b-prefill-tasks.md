# Qwen4-35B-A3B NVFP4 cold prefill on GB10 (2026-12-13)

Target: `Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix`, `--kv-dtype int8 --expert-a4-activations
--prefill-chunk 4096`, GB10 (`sm_121a`, 48 SMs, 128 GiB UMA, ~235 GB/s DRAM BW), CUDA 13.
Baseline: 5.54–5.78k tok/s (chunk 4096), 5.3k (default 16384).

## Landed (all verified against independent FP64 oracles, `infernix_cuda_stack_check` 0 spills)

| # | Change | Files | Measured |
|---|---|---|---|
| 1 | QSA dense grouped prefix for H=16/KV=2 | `src/ops/qsa/qsa_prompt.cu` | dense prefix 26 -> 10.8 ms/chunk |
| 2 | 2-term NVFP4 A4 TMA pair (fused RHT-16) on K=512/2048/4096 dense shapes | `src/ops/linear/nvfp4/*`, `src/ops/wrapper/gdn_input_proj.cpp` | NVFP4 dense 125 -> 64 ms/chunk |
| 3 | Q8 HC down [260/256, 8192] tile (128x128, K64, A1) for T > 2048 | `src/ops/linear/q8/shapes/n260_k8192.cu`, `q8_dispatch.cpp` | 57 -> 34.4 ms/chunk (T=4096) |
| 4 | Fused BF16x2 weighted scatter-accumulate of MoE down (`fused_combine_bf16`) | `src/ops/offloaded_sparse_moe/cuda/*`, `forward.cpp` | combine_inject 57 -> 41.6 ms/chunk |
| 5 | Exact 2-query packed sparse QSA (`PairSparse`, `Stages=1`) + cooperative 128-thread SMEM list staging | `src/ops/qsa/qsa_prompt.cu` | keeps 16K/32K at ~7.3–7.56k tok/s; coop SMEM merge 33.2 -> 31.1 ms (-2.1 ms/chunk) |
| 6 | `LinearRoutes::Q8A8` (`--a8-activations`, gated `N >= 4096`); hidden-2048 vec8 `inject_norm`/`norm` | `q8_a8.*`, `q8_dispatch.cpp`, `hyper_connection.cu`, `fast_paths.*` | `inject_norm` at ~99% DRAM floor (37.4 ms); `--a8-activations` within noise |
| 7 | `DownAccumEpilogue`: fire-and-forget `red.relaxed.gpu.global.add.noftz.bf16x2` (+ scalar `bf16` narrow), `L2::evict_first` weight bulk-loads (`kColTileInner`), zero-field epilogue tag | `src/ops/offloaded_sparse_moe/cuda/{wide_expert.cuh,wide_expert.cu,narrow_a4_omma.cuh}` | `MoE_Down` 57.5 -> 45.1 ms (-12.4 ms/chunk, -21.6%), `STACK: 0` |
| 8 | Tail-folded double-buffered Q8 MMA `r132_t64_k64_a2` (`gridX=2`, `Bs[2]`, 4 tail rows folded into `tile_m=1`) for `[260/256, 8192]` at `512 < T <= 2048` | `src/ops/linear/q8/shapes/n260_k8192.cu`, `q8_shapes.h`, `q8_dispatch.cpp` | Chunk 1 (`T=1056`) `hc_down` 18.49 -> 14.18 ms (-4.31 ms, -23.3%), `REG:121 STACK:0` |

## Measured End-to-End (after Wins #1–#8)

- **Chunk 0 (`4,096` tok, `nsys`)**: `537.5 ms (7.62k)` -> `~520–523 ms (7.83–7.88k tok/s)`.
- **16K CLI cold prefill (`16,267` tok, `--kv-dtype int8 --expert-a4-activations --prefill-chunk 4096`)**: `7.30k` -> **`7.56k tok/s`** (`2.15 s`).
- **`infernix-serve` cold prefill (`cache=0`, unaligned prompt sizes)**:
  - `4,823` tok: `6.93k tok/s` (`699 ms` TTFT)
  - `8,616` tok: `7.15k tok/s` (`1.2 s` TTFT)
  - `17,542` tok: `7.34k tok/s` (`2.4 s` TTFT)
  - `35,590` tok: `7.37k tok/s` (`4.8 s` TTFT)
- **DSpark16 speculative decode (`--spec dspark16 --draft-tokens auto --draft-tree-nodes 0`, 128 tok)**: **`131.7 tok/s`** (`83/126` accepted).
- **`--reproducible`**: bit-identical across consecutive runs.
- **Verification**: 16/16 affected CTest suites passed (including `infernix_cuda_stack_check` 0 spills, `infernix_qsa_{bf16,int8,fp8,nvfp4,k8v4,select}_test`, `infernix_linear_{q8_a16,nvfp4_a4,nvfp4_a16}_test`, `infernix_hyper_connection_test`, `infernix_offloaded_moe_{cuda,wide,layer}_test`, `infernix_qwen4_exp_fast_paths_test`, `infernix_aldrise_dspark16_test`).

## Rejected Experiments

- HC 512-token L2 strip-mining: -5.5 ms in `hc_up_collapse` but +7 ms wall (8x launches).
- Uncoalesced FP32 down accumulation: `MoE_Down` 41 -> 125 ms.
- 12-query grouped sparse QSA: union explodes at 16K/32K (6.1k / 6.0k tok/s).
- W8A8 on HC down `[260, 8192]` and QSA out `[2048, 4096]`: +21 ms and +1 ms slower than A16 (bandwidth-bound `quantize_x`); gated `N >= 4096`.
- `PairSparse` `Stages=2` on `Int8Group64`: occupancy dropped 3 -> 2 CTAs/SM (+3.71 ms).
- 4-query `qsa_quad_sparse_kernel` (modeled on `qsa_grouped_prefix_kernel`): 52.36 vs 31.44 ms (+20.92 ms slower due to 2x redundant QK MMAs, FP16 SMEM round-trip, loop `__syncthreads()`, 2 CTAs/SM) + 16 B stack spill.
- `WarpTile64` threshold lowered to 96 on Qwen4-35B-A3B (`T=4096`, `mean_job_columns=128`): `MoE_Down` 45.06 -> 48.66 ms (+3.60 ms slower due to tail padding/load imbalance across 48 SMs).
- `[260, 8192]` `T=4096` custom variants vs `r128x64_t128_k64_a1` (34.41 ms):
  - `single_x_r260_t32` (`BN=32`, in-reg dequant): 47.82 ms (+13.41 ms, 4x less dequant reuse).
  - `r96_t128_k64_a2` (direct `__ldg` W without `Cr`/`Sr` `cp.async`): 43.52 ms (+9.11 ms, serialized L2 latency).
  - `r132_t64_k64_a2` at `T=4096` (128 CTAs = 1.33 waves, 2x `dequant_w`): 40.87 ms (+6.46 ms; kept only for `512 < T <= 2048` where it wins by -4.31 ms).
  - `r132_t128_k64_a1` (`grid=(2,32)=64 CTAs`): 35.01 ms (still 2 CTAs/SM on 16 SMs -> same wave bottleneck as 96 CTAs + 24–64 B spill).

## Open / Remaining Ceiling

- Every major Chunk-0 kernel now runs at ~85–100% of GB10's ~235 GB/s sustained DRAM floor (`~520 ms/4096 tok` = ~7.85k tok/s per full chunk).
- Reaching ~10k tok/s on GB10 requires artifact/numeric changes outside kernel tuning: NVFP4 HC/QSA projections (shrinking Q8 weights/activations) and/or block-pooled QSA selection.
- `--a8-activations` remains neutral on this artifact (within noise); candidate for cleanup if not needed for other Q8-dense artifacts.
