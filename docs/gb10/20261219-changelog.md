# GB10 NemoChonk decode performance milestone — 2026-12-19

## Range and accounting

- Rebase base: `origin/main` `c6065921b6b1e824bd0ff71050474a47e7ca78da`.
- HEAD: `68b8d1e77bb55bcc7558080227a8bfa42a85d4f8` (worktree changes are not committed).
- Tracked diff from `origin/main`: 488 paths, +44,167/-3,817; `cuda-kernel-toolkit/` is
  intentionally excluded. This includes the ongoing NemoChonk port and unrelated pre-existing
  branch work.
- At the current HEAD, the tracked worktree delta is 33 files (+1,380/-265); 15 paths are
  untracked (12 source files, this changelog, the Mistral recipe and launcher). No commit was
  created.

## GB10 architectural rationale

NemoChonk execution stays on the single sm_121 GB10 GPU. The relevant hardware constraints remain
48 SMs for launch/wave sizing, 128 GiB unified LPDDR5X UMA with zero-staging/full device-resident
MoE as the intended route, and Grace's 20-core big.LITTLE ARMv9.2 host for orchestration. GB10's
1:1 FP32 accumulation Tensor Core parity, `__vsub4` emulation/FMA-contraction behavior, and
bandwidth-bound decode amortization constrain any math or throughput claim. This milestone changes
MTP token plumbing, DSA indexer selection and chunked prompt execution: exact argmax still selects
the same lowest-index maximum, draft IDs remain in device memory until the draft chain completes,
and top-k output keeps the exact score/tie/mask semantics. The full request-state allocation follows
max context while prefill activation buffers follow the selected chunk size; DSA still reserves a
max-context-by-256 score tile. The measured fixed draft is K=4; K=5 was slower on `pp256+tg128` and
is not selected.

## Subsystem changes and rebase policy

| Subsystem | Action / mechanism | Default conflict resolution |
|---|---|---|
| `src/models/nemochonk/execution/` | M: `mtp_step` consumes an I32 token tensor; stateful `prefill_forward` advances from `state.position` across prompt chunks. | Keep device-resident token input, GDP/DSA state transitions and BF16/FP32 boundaries; accept upstream math/config fixes with GB10 adaptations. |
| `src/models/nemochonk/program/` | M: device-resident MTP draft chain, batched verify argmax, request-budget cap, speculative counters/NVTX; prompt IDs/hidden activations are bounded by `prefill_chunk`, while sequence state and DSA score tile follow max context. | Preserve 48-SM launch sizing, UMA/device-resident MoE and exact verify semantics. Keep the workspace model consistent with the DSA max-context score tile; do not import incompatible Qwen replay folds. |
| `src/ops/kernel/indexer_topk.cuh`, `src/ops/launcher/indexer_topk.cu` | M: for `clen <= 1024`, exact bitonic ordering replaces repeated max selection; for `topk == clen`, compact non-NaN positions in ascending order in O(clen), including causal columns with shorter `lens`. | Preserve score order, lower-position ties, masks, NaN exclusion and output sentinels. Retain repeated-max selection for the general partial-top-k wide-context case. |
| `bench/inference/` | M: make the report's decode-path label architecture-aware; NemoChonk MTP now reports `mtp_eager` rather than claiming CUDA Graph capture. | Keep route labels tied to the actual execution path. |
| `tests/models/nemochonk/` | M: real-artifact Program test exercises MTP K=3 with an 8-token prefill chunk over a 16-token prompt. | Preserve the real request route and token correctness checks; full-window and numerical qualification remain separate gates. |
| `tests/ops/test_indexer_topk.cpp`, `tests/test_infernix_bench_support.cpp` | M: exercise the exact top-k oracle including full-selection/NaN behavior, and NemoChonk eager-route label. | Exact index selection remains bit-for-bit checked. |
| `docs/tasks/`, `docs/gb10/` | M/A: refresh active NemoChonk task status and record this campaign milestone. | Keep one active task authority and dated GB10 rebase record. |
| `recipes/mistral5-nano-1m-1lane.toml`, `presets/mistral5-nano-1m-1lane.sh`, preset/recipe docs | A/M: native 1M window, one lane, 16K prefill chunk, greedy MTP K=4; launcher uses config `model`. | Keep one lane and native 1M explicit; do not claim a full-window speed/quality result from a passing memory plan. |
| Other paths in the range | A/M/D: ongoing branch work predates this focused MTP optimization; grouped as `include/` and core/runtime APIs, ops/quantization, model/MoE, converter/tools, and tests/benchmarks/docs. | Preserve GB10 unified-memory defaults and device-resident MoE over upstream host offload; preserve 1:1 FP32 accumulation over FP16 accumulation; preserve sliced-K/launch bounds over 170-SM constants; accept upstream math/config fixes with GB10 adaptations. |

## Evidence and open work

Nsight Systems 2025.3.2 on GB10 / CUDA 13, with the FP8 trunk artifact and public Engine workload
`pp256+tg128`, showed the MTP target verify, draft, and partial-reject replay as the dominant
GPU-projected ranges. Earlier post-token-chain K=4 measured 49.45 output tok/s and 0.75 draft
acceptance over three repetitions; a final single repetition measured 47.99 tok/s. That change's
end-to-end gain was not established. After the short-context bitonic path, K=4 measured 55.98
output tok/s, 2.288 s decode mean and 0.75 acceptance over three repetitions. Interleaved old/new
binary A/B (three pairs) measured decode medians of 2.599/2.305 s, candidate faster in all pairs,
1.1275x (`MEANINGFUL_GAIN`, 1.99% noise floor). The long-context profile then showed repeated-max
top-k at 3.609 s / 33.7% over 427 launches. The exact full-selection route reduced that kernel to
8.55 ms / 0.1% over 427 launches in the matching MTP `pp1024+tg128` profile. The post-change top
shares are FP8 tiled projection (2.250 s / 31.7%) and MXFP4 linear (2.020 s / 28.5%), followed
by FP8 GEMV, DSA attention and MXFP4 MoE. These are profile shares, not standalone Op speedups.

Final same-build Engine reports use the local FP8 trunk + verbatim MXFP4 expert artifact, BF16 KV,
greedy decoding, max context 2048, one warmup, and three measured repetitions per workload. For
`pp256+tg128` and `pp1024+tg128`, respectively, plain measured 32.08 and 28.23 output tok/s;
MTP K=4 measured 56.80 (0.750 acceptance) and 51.55 (0.789 acceptance). All four reports
computed 128 decode output tokens per repetition and are saved under `profiles/bench/`. The plain
and MTP runs were sequential, not interleaved, so the ratios describe this baseline and are not
presented as a paired A/B. The earlier repeated-max MTP long-context report measured 23.85 tok/s.
The Engine reports label MTP as `mtp_eager`. Nsight CPU sampling/context-switch tracing is
unavailable; CKT could not be invoked because its configured maintainer venv is absent and system
Python has no NumPy.

The 1M preset initially failed its real `--plan`: the one-call workspace was 201.8 GiB. After
chunked prefill and max-context DSA score-tile accounting, the recipe plan fits on the idle GB10:
51.7 GiB weights, 11.3 GiB lane state, 3.19 GiB workspace, 66.2 GiB planned device allocations,
74.2 GiB unified-memory requirement including the 8 GiB OS reserve, and 32.2 GiB remaining at
measurement time. The real Program test passes its multi-chunk prompt and MTP K=3. A full 1M-token
prefill/generation was not run; full-window throughput and quality remain unverified. The preset
smoke-started on port 8123, loaded all weights, became ready, and returned OK from `/health`. A
21-token chat prompt generated four reasoning tokens with MTP accepting 2/2 drafts; the cap ended
before answer text, so this checks startup and route execution, not response quality. The 16K
chunk size and available UMA headroom with co-resident workloads remain operational considerations.

The integrated `infernix_bench` also ran `pp2048+tg128` at one lane, BF16 KV, one warmup and three
repetitions on the same GB10/CUDA 13 artifact. At `max_context=8192`, plain decode measured 2.94
output tok/s (prefill 213.0 tok/s); greedy MTP K=4 measured 5.14 output tok/s (prefill 208.8
tok/s), with 36.5% draft acceptance and 2.46 accepted tokens/round. This is +74.8% for MTP over
the matched plain workload, while absolute decode remains slow and acceptance is low. Machine-local
reports are under `profiles/bench/`. The same Engine benchmark with `max_context=1048576` failed
before measurement with `cudaErrorMemoryAllocation`, despite the serving `--plan` fitting at idle;
this allocation discrepancy is unresolved, so the 8K numbers are not a 1M-context baseline.

MTP prefill-state seeding and a Nemo-specific GDP accepted-prefix fold remain open. Both need
correct state/token alignment and independent numerical oracles before adoption. The new floating-
point Ops also still lack permanent naive FP32/FP64 oracle coverage. No inference bit stability is
promised across engine versions; the reproducible route remains deterministic/request-invariant
per build, artifact, options and GPU, and any future fast path requires its own qualification.

External references: Mistral's [NemoChonk vLLM reference](https://github.com/mistral/Mistral5-NemoChonk-Preview)
targets SM100/103 Blackwell and Hopper-specific kernels; the [community GB10 recipe](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark)
reports fused MTP graph execution and opt-in mixed quantization. Those workloads and quality
conditions are not comparable to this Infernix Engine A/B and are recorded as candidate directions.
