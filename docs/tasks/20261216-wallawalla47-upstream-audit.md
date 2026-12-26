# Wallawalla47/Infernix upstream audit (2026-12-16)

Scope: identify commits from <https://github.com/Wallawalla47/Infernix> that are useful for
Infernix's prefill/decode/quality/load goals. No upstream commit was ported in this audit.

## Comparison

- Local `HEAD`: `16ace1070` (`feat/dspark`, 2026-12-16).
- Upstream `main`: `0a875dc94` (same commit as GitHub's current `main` at audit time).
- Merge base: `68c54356f` (`fix(frontend): preserve cache boundaries through template trimming`).
- Upstream-only non-merge commits: **2,325** (2,472 including merges). Of these, **666 are
  patch-equivalent** to commits already in this tree (`git cherry`); **1,659 are not**. Local
  also has 1,174 commits not in upstream.
- This means the useful work is not one or two missing fixes. It is a large selective divergence,
  with many Qwen4 commits depending on an upstream Qwen4 implementation that has since moved on.

Two structural facts constrain porting:

1. Upstream renamed `src/models/qwen4_exp` to `src/models/qwen4` in `817f4395b` (2026-12-08).
   This tree still uses `src/models/qwen4_exp`; post-rename commits need path/name adaptation and
   may depend on refactors this tree does not have (`880e2f238` split the Qwen4 Program, etc.).
2. Upstream now recommends NVIDIA's Qwen4-35B NVFP4 Dense8 and official FP8 artifacts
   (`567ae3935`, `0a875dc94`). This tree's workflow baseline is FastQ-RHT16 (plus Swift A16). Most
   of the newest prefill/decode work is measured on Dense8 and its 8-bit prompt route, so the
   artifact decision comes before those commits.

## Fixes worth taking before performance work

These are small, observable-behavior fixes whose specific code is absent here. Port them first:

| Commit | Fix | Local evidence | Main test |
|---|---|---|---|
| `c34b357cc` | `gdn-conv-fused` is request-coupling when rows verify beside other lanes; adds `verifying_lanes` to `FastPathSelection` | no `verifying_lanes` in this tree | fast-path status + multi-lane reproducibility; workflow gate |
| `f937845d3` + `a1aca44e0` | Qwen4 explicit KV pool must cover `max_context`; size pages in 64 bits; RAM reserve floor; causal scoring exempt from the pool-vs-context check. The second commit is required with the first | no `validate_fixed_kv_pool` here | `test_engine_plan`, quality tools at default 4K window, generation real tests |
| `2d8047db5` + `8a8d22fea` | Refuse impossible/trailing-nan reference data in perplexity/certify; validate both divergence targets; report overflow explicitly | no `is_valid_logprob` / `perplexity_overflow` here | quality-tool unit tests; workflow quality screen |
| `1edecbb21` | A NaN score must never win greedy selection, on any launch width or NaN sign | no `sampling_greedy_key` here | sampling/argmax/speculative-round tests |

Also worth checking, but lower priority for the Qwen4 objective: `b1178721f` (constraint
observation shapes), `f2d7a4adf` (positive `sampling.json` temperature rounding to zero),
`e61ffb655` / `4757aa2f1` (text encode/NFC fault paths).

## Performance candidates

Measure every one on the GB10 with `bench/qwen4/workflow.py`; upstream numbers are RTX 5090 and
are evidence that a mechanism is worth testing, not a promise for this host.

### Exact prefill levers (no output-bit change claimed)

The upstream prefill series is a bundle, not a single cherry-pick. The main constituents:

| Commit | Mechanism | Why it matters |
|---|---|---|
| `0fa507b35` | `q8-dual-int8` prompt projections and the 35B A8 prompt route | +2.4–4.6% prefill on Dense8 in the upstream measurements; introduces `q8_dual_int8*`, absent here |
| `88fa542f5`, `fc88b7237` | Hyper-connection prefill route, MLP inject+norm fused, int8 route | introduces `hyper_connection_prefill*`, absent here |
| `69781154f` | 8-head QSA prompt kernels (`qsa_prompt_shared`, `qsa_prompt_column8`) | local QSA prompt has no shared/column8 kernels |
| `227b22146` | Warp-local chunked GDN recurrence, prepare fused in, BF16-pair prediction | prefill GDN; this tree has its own chunked recurrence, so compare first |
| `d77afeccb` | Exact prefill levers + tensor-core QSA screen (bounded per-key estimate, threshold-band exact rescoring, exact fallback) | upstream: selection 2.8x at 128K; prefill +2.15% at 8K a4r3, +4.62% a4, +9.11% at 120K; same bits on its routes. **Depends on the preceding files/commits** |
| `f27e4a522` | Prompt calls upload only their own n-gram rows and trailing words | measured 43.3 vs 46.6 ms TTFT at 4K on Dense8; needs comparison with this tree's n-gram upload |
| `71a7fbf75` | Keep prompt combine fusion when DFlash2 taps mixer inputs | local tree lacks `MoeCombinePending`; only after the related fusion work |

`d77afeccb` alone will not apply cleanly: this tree lacks `q8_dual_int8`, `hyper_connection_prefill`,
`qsa_prompt_shared`, `qsa_prompt_column8`, and the upstream QSA-select structure. Port the series
in order or backport the individual levers to this tree's kernels.

### Decode and Qwen4 kernel work

| Commit | Mechanism | Upstream result / local status |
|---|---|---|
| `8ee4a38fd` | In-place expert calls skip stage kernel, GDN control projection on side stream, dedicated BF16 shapes for Qwen4, 4-CTA row-pair kernels | local lacks `src/ops/linear/bf16/shapes/qwen4_35b.cu`; upstream reports lower decode/prompt latency, high priority to test |
| `494cb1486` | Tensor-core Q8 LM head, three-stage Q8 `[2048,4096]` decode, frameless expert records | local lacks `projection_fp32_q8_mma.cu`; upstream measured decode/prompt gains; exact-route precision change in the head, so quality-gate it |
| `4cc6197a7` | Dense8 decode/verification read QSA parents through their 8-bit copies | local lacks `parent_q8`; upstream +4.2–4.4% plain decode, drafted cases mixed (math −2.9%); requires the Dense8/8-bit prompt infrastructure |
| `2da449e8d` | Dense8 prompts take 8-bit activation routes by default | upstream +23–27% prompt throughput with a measurable KL change; product/quality decision; local already exposes `--a8-activations` but lacks the new routes |
| `cffd5875c` | Opt-in 16-bit decode for W4A4 expert banks (`INFERNIX_TMP_A16_DECODE`) | local lacks the switch; useful quality fallback for A4 expert artifacts, not a speed default |
| `1c69bdaad` | Graphed DFlash2 commit runs GDN fold, QSA tails and PLE beside the drafter's context | upstream same-bits, +0.37% mean one-lane decode; requires a comparable graph commit in this tree |
| `963e759a8` | Refitted MTP cumulative cut table (+ mtp-rows upstream) | this tree already has `MtpRows` (`052175fb8`), but its table is old (0.12…0.96, base 0.40) vs upstream (0.258…0.984, base 0.35); port the table only after confirming the mechanism matches, then A/B |

Lower-level commits worth an isolated GB10 A/B after the above:
`0968998b3` (PLE gate kernel; local lacks `gate_h2048`), `552aef608` (GDN Q/K norm sharing),
`6381a6189` (skip masked attention key steps), `f92e16081` (QSA dense counts),
`4fd99c630` (QSA 4-block short-row scoring), `a4023178c` (one-column HC decode kernels),
`6660f7814` (four-stream residual load), `ba7fc8daa` (skip raw-winner argmax for sampled rows).

## Quality and artifact infrastructure

- `d1efae1e7` adds the Qwen4-35B lossless conformance shadow and the `certify.py` plan entry for
  the 35B. This tree has a Qwen4 shadow only for Flash-Next (`tools/quality/shadow/qwen4_exp.py`);
  it has no 35B shadow. The commit is directly relevant to this tree's quality limitation, but it
  is built on upstream's newer quality tools and the renamed Qwen4 model types; port it with its
  prerequisites, not alone. It also works against the NVIDIA Dense8/FP8 artifacts recommended
  upstream, not the FastQ-RHT16 reference used in the current workflow.
- `567ae3935` and `0a875dc94` are documentation/catalog changes for NVIDIA's NVFP4 artifacts and
  the recommendation to use NVIDIA Dense8 and FP8. They are not engine code, but they change
  which artifact the prefill/decode work should target. Decide that before porting
  Dense8-specific commits.
- The current tree can still use its reproducible route as the screen reference (the workflow
  records that mode). A faithful/lossless reference for the current packed Qwen4 artifacts needs
  an artifact conversion; the upstream shadow is the tooling side of that decision.

## Already covered or not worth porting

- The 666 patch-equivalent upstream commits: do not duplicate them.
- `MtpRows`: local `052175fb8`/`44baa9a35` already implement a version; only the refitted table
  and a verified subset of `963e759a8` are candidates.
- Qwen4 LoRA (`a3708d8af`): this working tree already has local LoRA work (`lossless_lora`
  and output-head LoRA in the Qwen4 code, plus the uncommitted preset/README changes); verify
  overlap before treating the upstream commit as new.
- DFlash2 trees / n-gram copies / DSpark routing: this tree has its own tree/verification and
  specialist-pool implementation; do not replace them wholesale with `3aff2b72a`. Only the
  copy-policy timing fix is a plausible isolated candidate.
- Inkling 2, Windows build, Qwen3.5/3.8-only tuning, multi-GPU/TP, and other model-family
  features in the upstream list are not part of this GB10 Qwen4 objective.
- Upstream's RTX 5090 figures are reference evidence only; acceptance remains this tree's own
  A/B through the workflow.

## Suggested order

1. Port the four fix groups (including `a1aca44e0` with `f937845d3` and `8a8d22fea` with
   `2d8047db5`), run the quick/full functionality gate and a quality-screen sanity check.
2. Port and A/B `8ee4a38fd` and `494cb1486` on a branch; use the screen tier for prefill/decode,
   the full tier for any promotion candidate.
3. Port the exact prefill series (`0fa507b35`, `88fa542f5`/`fc88b7237`, `69781154f`, `227b22146`,
   `d77afeccb`, `f27e4a522`) as a bundle; the workflow's prefill and quality screens are the gate.
4. Decide the artifact question (FastQ-RHT16 vs NVIDIA Dense8/FP8). Only then consider
   `2da449e8d`/`4cc6197a7` and the 35B quality shadow (`d1efae1e7`), since those changes are
   Dense8-centric and change the default route's bits.
5. Run the low-level candidates one at a time on the GB10; reject anything that does not beat its
   run-to-run spread on the workflow's paired measurements.

No upstream commit has been committed; the first port batch is in the working tree as recorded
below.

## Port status (later on 2026-12-16)

The first batch is now in the working tree:

- `c34b357cc`: `FastPathSelection::verifying_lanes`, `gdn-conv-fused`'s request-coupling
  classification, and the fast-path unit tests.
- `f937845d3` + `a1aca44e0`: `validate_fixed_kv_pool`, 64-bit KV page counts, the RAM-reserve
  subtraction in `plan_ram_totals`, and the causal-scoring exemption. The preemption real case's
  contexts were reduced to its pools as in the upstream test fix.
- `2d8047db5` (RX-361/362/363) plus the target-log-probability validity part of `8a8d22fea`:
  `is_valid_logprob`, refusal of trailing reference bytes, explicit perplexity overflow, and
  validation of both targets in `position_divergence`. RX-413's row-vs-winner check is not ported
  yet (the local reader lacks the earlier row-validation layer).
- `8ee4a38fd` in part: the six Qwen4-35B BF16 shapes and the GDN control projection on the shared
  expert's side stream. The expert in-place stage-kernel skip and the four-CTA row-pair change
  are not ported.
- `494cb1486` in part: the three-stage Q8 sliced-K pipeline for `[2048, 4096]` decode, with the
  schedule's stage assertion widened, and the K 2,048 tensor-core Q8 vocabulary head
  (`projection_fp32_q8_mma`). The head is column-invariant and passes the FP64-bound oracle test
  at the Qwen4 head shape; frameless expert records are not ported.
- `8ee4a38fd` / `494cb1486` in-place expert call part: a narrow NVFP4 A16 call whose records are
  all readable in place (no staging, CPU, fetch, host table or prefetch) skips the stage kernel;
  the local `pass_record` direct resolver also covers the frameless case. The existing
  offloaded-MoE layer and CUDA tests pass; a new dedicated A16 in-place case checks
  bit-identity against the staged call.
- `963e759a8` MTP cut-rate refit: the greedy cumulative table, base (0.35) and floor (0.25) now
  match the refitted upstream values; the local speculative/MTP test was updated and passes.
- `1c69bdaad`: a graphed DFlash2 commit runs its GDN fold, QSA tails and PLE commit on a side
  stream beside the drafter's context for device-resident experts. Verified with
  `infernix_qwen4_exp_startup_capture_real_test dflash2` on the FastQ target and DFlash2 drafter.
- `0fa507b35` (the two-limb route only): new `q8_dual_int8*` kernels and `ops::LinearRoutes::Q8DualInt8`
  for Qwen4-35B-A3B's wide Q8 dense projections of prefill calls, admitted at K>=2,048 and
  N>=1,024. Local route bits are 16384 (and 32768 reserved for the one-limb Q8Int8, not selected);
  the existing local `Q8A8` route keeps precedence, so `--a8-activations` semantics are unchanged.
  The fast path is qualified for `DenseKernels::Q8` at hidden 2,048 only, and the prefix-cache
  signature now names `prompt_dense=q8dual|q8i8|exact`. The local `GemmCfg` shared-memory bound
  was widened from 48 to 99 KiB as upstream did. The warp-specialized kernel follow-ups
  `b5fe76332` and `b19b3981b` are ported; the non-RDC archive carries the ops source so
  `setmaxnreg` survives, and the projection/GDN tests pass. The TMA follow-up `48f8a9215` is not
  ported. There is no Dense8 artifact in `models/`, so this route has no end-to-end GB10
  measurement yet.

Passed: `infernix_qwen4_exp_fast_paths_test`, `infernix_ops_linear_test linear_bf16_a16`,
`infernix_ops_linear_test linear_q8_a16`, `infernix_ops_linear_test projection_fp32`,
`infernix_perplexity_evaluation_test`, `infernix_qwen4_exp_speculative_test`,
`infernix_ops_offloaded_moe_test`
(`offloaded_moe_layer`, `offloaded_moe_cuda`), `infernix_ops_projection_test q8_dual_int8`,
`infernix_ops_recurrent_test gdn_input_proj`, the DFlash2 startup-capture real test, and
`infernix_cuda_stack_check` (after reverting `6381a6189`).

Quality screen against the pre-port reproducible reference (261,161 positions): mean KL
0.078759 (before 0.078892), top-1 agreement 0.89475 (before 0.89512), mean delta NLL 0.020565
(before 0.020177), overall mean NLL 1.585151 (before 1.584764). The change is small but not a
quality-neutral measurement; the screen is not the full IQS gate.

Open: `infernix_qwen4_exp_preemption_real_test` with FastQ-RHT16 still reports `A equals its solo
run` at the first difference in plain mode after the context adjustment; this is not explained by
the ported changes and needs separate investigation (the upstream context adjustment was checked
on Qwen3.8-Flash-Next, not this Qwen4 branch's FastQ artifact). The current upstream port phase is
closed for this tree; the items below are deferred by dependency, artifact or measured local
divergence, not silently treated as ported. A fresh workflow screen is still needed after any
future artifact/route decision.

## Upstream items left out and why

- The exact-prefill bundle's `d77afeccb` levers depend on upstream intermediates that this tree
  does not have (Q8 encoded producers, Q8 GDN conv-prefill epilogue, upstream QSA selection core
  and `QsaBatch::context_bound`, BF16_P12 packed embeddings). Porting only a fragment would make
  the route depend on missing memory/wiring; the Q8DualInt8 route itself is now present and has
  its own oracle and public-dispatch tests.
- `88fa542f5`/`fc88b7237` (hyper-connection prefill) and `227b22146` (GDN warp-local recurrence)
  replace APIs that this GB10 branch already implements differently (FP8 E4M3 HC route, fused
  norms/replay and BF16/FP16 state). The upstream int8 HC route measured negatively here before;
  these need a new GB10 A/B before they could be justified, not a file replacement.
- `69781154f` (QSA 8-head prompt kernels), `f92e16081`/`4fd99c630` (QSA dense counts/short rows)
  conflict with the local GB10 QSA fast paths and require `QsaBatch::context_bound` and a
  selection-core merge; they remain profiling candidates for long-context prefill.
- `4cc6197a7` and `2da449e8d` depend on the Dense8/8-bit prompt artifact decision; the local
  default remains FastQ-RHT16 and the local `Q8A8` route remains the opt-in one-limb route. No
  artifact/default change is made without its KL and A/B gate.
- `48f8a9215` (TMA feed for the q8-dual-int8 prompt linears) is a further kernel follow-up, not
  ported; `b5fe76332` and `b19b3981b` are.
- `d1efae1e7` (lossless shadow for Qwen4) is blocked by the current FastQ/Swift artifacts not
  supporting the lossless route. `baseline` workflow quality still uses the reproducible reference.
- `6381a6189` was tried and **reverted**: it passed the attention op test but the new runtime
  masked-key skip raised `sliding_window_attention_split_partial_kernel`'s stack to 16 bytes on
  `sm_121a`; `infernix_cuda_stack_check` failed (12 kernels), and the gate passed again after the
  revert. It is deferred pending a spill-free formulation.
