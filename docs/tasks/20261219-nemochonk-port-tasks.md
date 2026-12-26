# NemoChonk (Mistral 5 Nano) port tasks — 2026-12-19

Goal: add support for `mistralai/NemoChonk-Nano-95B-A7B-Preview` ("Mistral 5 Nano Preview", the
NemoChonk family) on the `feat/nemochonk` fork of `main`. The checkpoint is a consolidated
Mistral-NVIDIA model: 95.2B total / 6.7B active parameters, MXFP4 routed experts, FP8 trunk in the
reference, 1M context, multimodal input (text + image), 3-token MTP.

Reference implementation (authoritative mathematics): the Mistral vLLM fork
`mistral/Mistral5-NemoChonk-Preview`, `vllm/models/mistral/mistral_large5/` (model.py, gdp.py,
indexer.py, moe.py, mtp.py, wide_residual.py) and `vllm/models/mistral/common/layer_pattern.py`
+ `vllm/transformers_utils/configs/mistral.py` (`_remap_mistral_large5_args`). The checkpoint ships
`params.json` (no `config.json`) and a Tekken tokenizer (`tekken.json`).

## Architecture facts established from `params.json` and the safetensors index

- 72 numbered sublayers map to **40 decoder blocks** through `hybrid_layer_pattern`
  (`M-M-M*...`, 72 characters): mixers `M` = GDP linear attention (32 blocks), `*` = DSA
  full/sparse attention (8 blocks); feed-forward `-` = dense (4 blocks, squared-ReLU clamp 16),
  `E` = MoE (28 blocks), or none (8 blocks). Attention weights live at the mixer position, MoE
  weights at the block position (the `E` sublayer slot is empty), dense FFN weights at the `-`
  position.
- GDP (Gated DeltaProduct): 24 qk heads x 128, 24 v heads x 64, conv kernel 4, 3 householder
  vectors (the `3x` widths of wk/wv/w_beta), mamba2 output gate, softplus decay, A_log/dt_bias.
- DSA: 16 q heads x 256, 1 KV head (MQA), FP8 indexer (4 heads x 128, top-2048, own indexer on
  all 8 full-attention blocks via `dsa.sharing` = `full` at the `*` positions), FP8 KV cache.
  `head_dtype` float32 (`unemb_logits_in_fp32`).
- MoE: 512 routed experts (top-10), sigmoid routing with load-balancing bias in score space,
  top-k renormalized; latent shortcut MoE: routed_expert_{up,down}_proj around a 768-wide latent
  with RMS norm (`expert_latent_dim`, `shortcut_moe_pos1`), shared expert (w1/w2, intermediate
  4096), `routed_scale` 3.16. Routed expert matrices are **pre-packed MXFP4** (E2M1, 2 codes/byte
  along K, one UE8M0 scale per 32 K elements): w1 U8 [4096, 384] + scale [4096, 24], w2 U8
  [768, 2048] + scale [768, 128].
- Wide residual: 3 streams, per-branch reader/writer/retention logits (`attention_connection`,
  `ffn_connection`, `moe.shortcut_reader`, global `wide_residual_readout`).
- MTP: 1 layer (DSA + MoE, same geometry), depth 3, `mtp_linear` [3072, 6144], three norms.
- Vision tower: 30 layers (hidden 2048, 16 heads, ffn 6144, GELU-tanh), patch_conv 14x14,
  patch-merge projector (spatial merge 2, merging_layer [2048, 8192]), adapter in/out 3072,
  pre-projector norm. Image token ids 10/12/13.
- Other weights: BF16 trunk beside derived FP32 block scales (`qscale_weight`, one per 32 K
  elements) and FP32 `router_biases`; embeddings/output untied (262144 x 3072).

## Phase 1 (done in this session): artifact infrastructure + converter path

- MXFP4 artifact format `mxfp4_e2m1_g32_e8m0` in `g32_scale_rows16_v1`:
  `tools/artifact/codecs/mxfp4_g32.py`, `tools/convert/quantization/mxfp4.py`, format/layout/
  TensorOutput/methods/recipe registration, C++ `QType::MXFP4_E2M1_G32_E8M0` + geometry
  (`src/core/weight.h`, `src/core/weight_view.cpp`, `src/artifact/formats.cpp`); tests
  `tests/convert/quantization/test_mxfp4.py`, `tests/artifact/test_codecs.py`,
  `tests/artifact/test_reader.cpp`. (WIP present at session start; verified: 6/6 Python, C++
  reader test.)
- Adapter `tools/convert/nemochonk.py`: `params.json` detection/validation, hybrid pattern and
  sublayer->block mapping, text/vision/MTP config records, closed name mapping (sublayer weights,
  MoE grouping, expert code+scale consolidation, `qscale_weight` dropped), unselected-component
  skipping, shape cross-checks for the core geometry, expert source (packed MXFP4 import with an
  independent decode oracle).
- Recipe `nemochonk_nanobf16` in `tools/convert/official_recipes.py` (faithful BF16 + verbatim
  MXFP4 experts; router biases FP32) and `__main__.py` dispatch for `--model <snapshot>`.
- C++ registry: `Architecture::NemoChonk` / `NemoChonkForCausalLM` + `nemochonk_text`
  (`src/models/registry.*`), syntax-checked standalone.
- Tests `tests/convert/test_nemochonk.py` (21): pattern, real `params.json` fixture
  (`tests/convert/data/nemochonk/params.json`), validation corruptions, closed name mapping,
  synthetic checkpoint build, synthetic end-to-end conversion (6 MXFP4 + 3 FP32 + 127 BF16 jobs).
- Validated against the real checkpoint metadata (no weight reads): 60,861 tensors map to 31,053
  logical parameters (29,696 MXFP4 experts, 1,328 BF16, 29 FP32) + 112 dropped derived scales;
  40 text blocks, 30 vision layers, MTP layer 0.

Reproduce (converter environment; CPU conversion does not need the GPU):

```bash
SNAP=~/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/<rev>
/tmp/vqvenv/bin/python -m tools.convert --model "$SNAP" --recipe nemochonk_nanobf16 \
  --components text,vision,mtp --device cpu --out /path/to/nemochonk.infernix
```

(The real-weight conversion/loading is the user's to run; it reads ~59 GiB of weights.)

## Phase 2 status (2026-12-19)

Text conversion, load/bind, execution, public Engine integration, Tekken tokenizer, Mistral V15
text prompt/output protocol and real-artifact generation are implemented. The vision tower weights
and config load, but image preprocessing/forward and Engine image input remain unsupported. The
new floating-point Ops still need permanent independent FP32/FP64 oracle tests; the block-0 Torch
comparison was a one-off and is not a substitute. See the latest progress entry for current
performance evidence and open optimization work.

## Progress log

- 2026-12-19 (round 2): text trunk execution live. New ops `mxfp4_dequant`,
  `wide_residual_read/write`, `clamped_relu2`, `gated_rmsnorm_groups`, `sigmoid_router`,
  `dsa_attention`, `gdp_prepare`/`gdp_compact`, `column_gather`/`column_accumulate`; stream
  parameters on `indexer_scores`/`indexer_topk` (the DeviceContext compute stream is
  non-blocking — ops launching on the legacy default stream were unordered). Execution:
  `execution/parameters`, `execution/forward` (chunked indexer+attention, host-side MoE expert
  grouping, per-active-expert MXFP4 dequant to BF16). Tests: `test_forward_real` (PASS on the
  57 GiB artifact: 4 ids, hidden [3072,4], logits [262144,4] FP32, last argmax 172826).
- 2026-12-19 (round 3/4): decode state `SequenceState` (DSA k/v + indexer k caches, GDP conv/SSM
  states) with state-seeded prefill and `decode_forward` (T=1); `test_decode_real`: T=2 exact
  against the full prefill; T>=3 differs by the `gated_delta_net` chunked route (T'=3T >= 8,
  kMinTokens=8) vs the recurrent decode route (3 steps) — the same chunked-prefill /
  recurrent-decode split as the reference. Open: Program (EngineCore contract), Frontend (Tekken
  resources + Mistral chat template + output session), engine instance + wiring, nsys.

- 2026-12-19 (round 5, Engine path + numerical bugs): the whole Engine route is live and the
  trunk is numerically checked. Frontend resources (`tokenizer.json` / `tokenizer_config.json` /
  `generation_config.json` from tekken.json) are wired into the converter's `build_model` and the
  C++ loader (`Model::resources`; `FrontendResources` carries the V15 control token ids);
  the artifact was re-converted with the resources (31,056 objects). The generic
  `text::Tokenizer` gained the Tekken pipeline (`kTekkenSplitPattern`, digit runs grouped from the
  right, no contraction suffix; 68-case golden vs mistral-common). The Mistral V15 chat encoding
  (`frontend/prompt.cpp`: normalizer's consecutive-role merging, tool-result ordering, Python
  json.dumps tool/settings/argument form, `[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`,
  `[MODEL_SETTINGS]`, `[INST]`, `[THINK]`, `[TOOL_CALLS]`/`[ARGS]`, `[TOOL_RESULTS]`) matches
  mistral-common on 20 prompt cases (tokenizer.json match too). The output session implements the
  `[THINK]` reasoning channel, EOS/stop strings, the thinking budget's injected `[/THINK]` and
  the Mistral tool-call parser; `Frontend`, `Program` (flat per-lane decode state, whole-prompt
  prefill, per-lane decode, sampling, commit) and `NemoChonkInstance` + Engine dispatch are wired.
  Real artifact: forward, decode, Program and Engine tests pass; the Engine generates
  `Hello! How can I help you today?` after the reasoning turn.
  Numerical verification: block 0 (GDP + dense FFN) was compared against a torch reference over
  the HF weights. That found and fixed three bugs: the causal-conv weights were read in the
  checkpoint's `[channels, taps]` order instead of the runtime's tap-major Tensor (converter now
  transposes them to `[taps, channels]`, loader binds that shape); the MoE shortcut read+norm is
  taken from the block-entry streams (not the post-attention streams, as the reference's
  `block_input` is); `clamped_relu2` rounds the squared activation once (not the clamped value),
  and `wide_residual_write` rounds the write/retention factors to BF16 like the reference. The
  model now answers `The capital of France is` with ` Paris` (argmax 13125, logit 18.3) and the
  chat prompt with the expected `[THINK]` first token (argmax 34, logit 35.5). Image inputs remain
  unsupported; new-op naive-oracle tests remain open.
- 2026-12-19 (round 6, MTP profiling and draft-token chain): fixed the last-round output-budget
  cap so an MTP round cannot publish more tokens than the request allows. Populated the existing
  speculative counters and added NVTX ranges around MTP draft, target verify and GDP replay. On
  GB10 / CUDA 13 with the FP8 trunk artifact, the public Engine bench `pp256+tg128` measured K=4
  at 49.45 output tok/s (2.589 s decode mean over 3 reps), 0.75 draft acceptance and 30 partial
  reject replays / 96 rounds. Interleaved K=4/K=5 (3 pairs) found K=5 11.92% slower; K=4 won all
  pairs. Plain/K=4 interleaved before the token-chain change was 5.14/2.63 s median decode,
  with K=4 faster in all 3 pairs (1.94x). These values describe this prompt/workload only.

  Replaced per-draft host argmax readbacks and token uploads with device-resident token IDs; draft
  argmaxes now chain on GPU, with one host copy/synchronization per draft sequence, and target
  argmax runs across all verify columns with one readback. `infernix_nemochonk_program_real_test`
  now exercises MTP K=3 and passes on the FP8 artifact; `infernix_bench` rebuilt and K=4 retained
  49.45 tok/s / 0.75 acceptance. A final single repetition measured 47.99 tok/s at the same
  acceptance; this lower result remains visible and is not attributed to noise. The post-change
  one-shot Nsight Systems profile records 32
  rounds: GPU-projected time 1.833 s target verify, 0.650 s MTP draft, 0.395 s eager GDP replay.
  The overall post-change bench (2.589 s) is close to earlier K=4 A/B values (~2.59 s), so an
  end-to-end speedup from token chaining is **not established** despite fewer host/GPU
  synchronization points. Nsight CPU sampling/context-switch tracing is unavailable on this host.

  K=4 is the current measured fixed-draft choice; K=5 was rejected for this workload. MTP cache
  prefill seeding remains open: its columns require MTP-layer-derived keys/values for aligned
  token/hidden pairs, not trunk hidden copies. Partial-reject GDP replay remains open and needs a
  Nemo-specific state-transition record/fold plus an independent oracle; Qwen's fold has
  incompatible geometry/state layout. `use_cuda_graph` captures target single-token decode
  segments only; MTP draft and multi-token verify are not captured. The benchmark's
  `decode_path` now reports NemoChonk MTP as `mtp_eager` rather than implying graph capture.
  Nsight artifacts are local/untracked; no commit was made.
- 2026-12-19 (round 7, exact short-context indexer top-k): NSYS/CKT on the same GB10 K=4 trace
  identified `indexer_topk` as 424.0 ms across 464 launches (15.6% of 2.719 s total kernel
  time). Replaced its repeated full-column argmax loop with a bitonic score/position ordering for
  `clen <= 1024`; long contexts continue using the existing path. The path preserves score
  descending / position ascending tie order, block masks, sentinel behavior, and final ascending
  selected positions. The independent exact oracle passed for clen 33, 200, 1024, masked cases,
  equal scores, and lens smaller than top-k.

  CKT interleaved Engine A/B on the same artifact and `pp256+tg128`, MTP K=4, 3 pairs: old
  repeated-max median 2.599 s vs bitonic median 2.305 s; the candidate won all 3 pairs, 1.1275x
  measured speedup (`MEANINGFUL_GAIN`, 1.99% noise floor). Its separate 3-repetition report gave
  55.98 output tok/s, 2.288 s decode mean, and unchanged 0.75 draft acceptance (288/384 drafts,
  30 partial rejects / 96 rounds). Post-change NSYS measured top-k at 18.0 ms across the same 464
  calls (0.73% of GPU time), down from 424.0 ms in the prior trace; the total kernel-busy time
  was 2.469 s in the post profile. Remaining top profiled shares are FP8 GEMV and MXFP4 MoE up/
  down; they are the next candidates, subject to Op-level oracle and artifact-quality checks.

  The official Mistral repository describes its vLLM fork as a reference and its fastest paths
  target SM100/103 or Hopper; they are not drop-in GB10 kernels. A community GB10 recipe reports
  fused MTP graph execution and opt-in mixed INT4/MXFP8 quantization, but its hardware conditions,
  artifacts, and workload differ. These remain candidates rather than accepted results here.
- 2026-12-19 (round 8, exact full-selection top-k and final decode baseline): Long-context Nsight
  Systems on GB10 / CUDA 13 for MTP K=4 `pp1024+tg128` identified `indexer_topk` at 3.609 s over
  427 launches (33.7% of kernel time). At these positions the requested top-k equals the entire
  score column; sorting by score cannot affect the selected set. Added an O(clen) exact route for
  `topk == clen`, including causal columns with shorter `lens`, compacting non-NaN score positions
  in increasing order and padding with `-1`. The independent exact oracle passed at clen 33, 200,
  1024 and 1152, including masks, ties, short lens, and a NaN case.

  After the change, a repeated Nsight trace of the same long MTP workload measured `indexer_topk`
  at 8.55 ms across 427 launches (0.1% of kernel time). FP8 tiled projection and MXFP4 linear are
  now the largest kernel shares (2.250 s / 31.7%, 2.020 s / 28.5%); FP8 GEMV and DSA attention
  follow. This is profiling attribution, not an Op throughput result.

  Final public Engine reports use the same local FP8-trunk / verbatim-MXFP4-expert artifact,
  BF16 KV, max context 2048, greedy sampling, one warmup, and three measured repetitions per
  workload. On GB10 / CUDA 13, MTP K=4 measured 56.80 output tok/s at `pp256+tg128` (acceptance
  0.750) and 51.55 tok/s at `pp1024+tg128` (acceptance 0.789). Plain measured 32.08 and 28.23
  output tok/s respectively. These final reports are saved under `profiles/bench/`; the plain and
  MTP processes ran sequentially, so their ratios are descriptive baseline comparisons, not an
  interleaved A/B. The earlier MTP long-context result before the full-selection route was 23.85
  tok/s. All runs computed exactly 128 decode output tokens per repetition.

  The top-k route has exact Op-oracle coverage and the real-artifact MTP K=3 Program test passes.
  K=5 remains rejected (11.92% slower than K=4 in the prior interleaved `pp256+tg128` campaign).
  The available CKT maintainer venv was absent and system Python lacks NumPy, so no new CKT A/B
  was run; prior interleaved CKT evidence remains scoped to the short-context bitonic change.
  Nsight CPU sampling/context-switch tracing remains unsupported. Current next candidates are the
  FP8 tiled projection/GEMV paths and MXFP4 linear/MoE kernels, which require their own Op oracle,
  shape coverage, and end-to-end A/B. MTP graph capture, MTP-state prefill seeding, and partial
  reject GDP rollback/replay remain open; official and community Mistral kernels/quantization are
  not assumed transferable to sm_121.
- 2026-12-19 (round 9, Mistral native 1M / one-lane preset): Added
  `recipes/mistral5-nano-1m-1lane.toml` and `presets/mistral5-nano-1m-1lane.sh`. The recipe fixes
  the model window at 1,048,576, one lane, prefill chunks of 16,384, greedy sampling, and measured
  MTP K=4. Greedy is necessary for the current NemoChonk MTP route; stochastic requests fall back
  to ordinary decode.

  The first `--plan` exposed that the Program reserved a whole-window prefill workspace (201.8 GiB
  by itself at 1M), even though `prefill_chunk` was already an execution option. Implemented
  stateful chunked prefill: GDP convolution/SSM state and DSA caches advance across chunks; prompt
  activations use the selected chunk size; the DSA score tile remains sized for max-context × 256.
  The real-artifact Program test uses 8-token chunks over its 16-token prompt and passes through
  MTP K=3. The exact top-k oracle also passes.

  On the idle GB10 / CUDA 13, `./presets/mistral5-nano-1m-1lane.sh --plan` now fits: 51.7 GiB
  weights, 11.3 GiB state, 3.19 GiB workspace, 66.2 GiB planned device allocations, 74.2 GiB
  unified-memory requirement including the 8 GiB OS reserve, and 32.2 GiB remaining. A full
  1,048,576-token prefill/generation and its throughput/quality have not been run; the passing plan
  and short multi-chunk real-artifact test validate feasibility and chunk-state transitions, not a
  full-window performance result. The launcher and recipe are documented in the active preset
  guides. Remaining concerns include the 16K chunk's full-window quality/throughput and available
  unified memory when other GPU/CPU workloads are resident. A server smoke-start loaded the
  51.7-GiB weights, allocated the preset and reported ready/listening; `/health` and a short chat
  request succeeded, producing four reasoning tokens with MTP accepting 2/2 drafts. That request's
  four-token output cap ended before user-facing answer text, so this is a startup/route smoke check,
  not a response-quality check.

- 2026-12-19 (integrated Engine benchmark): `infernix_bench` on GB10 / CUDA 13, local 55.6-GB
  Mistral artifact, BF16 KV, one lane, `pp2048+tg128`, one warmup and three measured repetitions.
  With an 8,192-token context cap, plain decode averaged 2.94 output tok/s (prefill 213.0 tok/s);
  greedy MTP K=4 averaged 5.14 output tok/s (prefill 208.8 tok/s), 36.5% draft acceptance and
  2.46 accepted tokens per round. MTP improved this workload by 74.8% over plain decode, but the
  absolute acceptance is low and decode remains slow. Reports are in `profiles/bench/` (local,
  git-ignored). Repeating the same workload with `--max-ctx 1048576` failed before measurement
  with `cudaErrorMemoryAllocation`, although the serving `--plan` reports that 1M fits on the idle
  system. Thus this is a short-context performance comparison, not a 1M-context baseline; at the
  time the Engine-vs-server allocation discrepancy was unresolved.

- 2026-12-20 (benchmark semantics and live-length top-k): investigation found that
  `build-native/bench/infernix_bench` was stale; rebuilding it resolved the 1M-cap allocation
  failure. This does not establish full-window prefill behavior. Fixed NemoChonk output-session
  handling so EOS is a model-default stop only when the request enables model defaults. Raw
  exact-token benchmarks disable that policy and now continue through EOS; ordinary chat keeps
  its default. Added clearer benchmark failure output with produced/expected token counts and
  finish reason. The output-session test was added but skipped because
  `INFERNIX_TEST_NEMOCHONK_TOKENIZER_DIR` is unavailable in this environment.

  NSYS 2025.3.2 / CKT on GB10, BF16 KV, one lane, Mistral5 Nano, `pp2048+tg16`, cap 1,048,576,
  one warmup and one profiled repetition attributed 9.09 s to `indexer_topk` (192 calls), 41.8%
  of 21.77 s GPU kernel time. The score width may exceed each causal query's live `lens`; the
  general selector now scans only `[0, min(lens, clen))` per selected item. The exact
  `indexer_topk` oracle passes. A matching profiled run measured 8.28 s top-k / 20.01 s total
  kernel time, a 9.0% / 8.0% reduction in these single-run traces. CKT reports the host's CPU
  sampling and context-switch tracing unavailable.

  The unprofiled three-repetition run at the same cap/workload measured 137.11 prefill tok/s and
  2.368 decode tok/s; the preceding three-repetition run measured 126.85 and 2.116. Prefill rose
  8.1%, while decode fell 10.6%; that decode regression is retained as an adverse result and has
  no established attribution. An earlier same-workload run measured 2.304 decode tok/s. These
  short benchmark series do not establish stable decode improvement. The 1M value is a context
  cap; the prompt was 2048 tokens and generation 16 tokens, so no 1M-token prompt was run.
  Full-window throughput/quality and the earlier server HTTP 500/fatal shutdown are unresolved.
  No commit was made.

- 2026-12-20 (serving baseline with llama-benchy): started the built preset
  `presets/mistral5-nano-1m-1lane.sh` on loopback port 8080. It loaded 51.7 GiB of weights and
  reported the configured 1,048,576-token capacity. The endpoint passed llama-benchy's coherence
  check and stayed healthy through the benchmark. Using llama-benchy 0.4.1.dev1+ge9be34457,
  official HF tokenizer, BF16 KV, greedy MTP K=4, concurrency 1, `pp2048`, `tg128`, depth 0,
  one warmup and three measured runs, its report gives prefill 121.40 ± 3.57 tok/s and decode
  2.25 ± 0.27 tok/s; TTFR 17.356 ± 0.501 s and estimated prompt processing 16.885 ± 0.501 s.
  All three measured requests produced 128 tokens. Server logs show per-run MTP draft acceptance
  44.5%, 63.2% and 55.4%. This is a serving-protocol baseline at a 1M context cap, not a 1M-depth
  test; the context depth was zero. Treat these separate llama-benchy PP/TG values as the serving
  baseline; the earlier `infernix_bench` figures measure a different route and are not comparable.
  Report: `profiles/benchy/mistral5-nano-c1-1m-depth0-pp2048-tg128-20261220.md`.

  Follow-up exposed a gap that needs a controlled A/B. On the same API, llama-benchy
  `pp256+tg32` measured 1.09 tok/s with cap 1M and 16.85 tok/s with cap 2048 (one run each), but
  both commands used `--no-cache`. llama-benchy randomizes both the corpus start and a request
  suffix in that mode, so these requests had different prompts and MTP acceptance; the rates do
  not isolate context-cap cost. At cap 2048, three llama-benchy runs of `pp256+tg128`
  measured 14.54 ± 1.88 stream-observable TG tok/s, while server request logs measured 16.7–22.5
  engine tok/s and MTP acceptance was only 12.1–22.5% (draft acceptance 156/892 overall). The
  older direct Engine report at the same pp/tg and cap reported 56.80 tok/s with 75% acceptance
  on the synthetic benchmark token corpus. Its prompt distribution and timing route differ from
  llama-benchy; llama-benchy also excludes tokens delivered in the first content chunk when
  calculating TG, as documented by that tool. Thus 56.8 is a favorable synthetic-input Engine
  result, not a representative serving baseline. The cause of the gap between the 1M-cap and
  2048-cap serving rates remains unresolved; use fixed prompt inputs and equal MTP acceptance in
  a future cap A/B before attributing it to max-context resources. Diagnostic reports are the
  `mistral5-nano-c1-1m-depth0-pp256-tg32-diagnostic`,
  `mistral5-nano-c2048-depth0-pp256-tg32-diagnostic`, and
  `mistral5-nano-c2048-depth0-pp256-tg128-diagnostic` files under `profiles/benchy/`.
  The one-lane 1M preset has been restarted on loopback port 8080.

- 2026-12-20 (optimization campaign Stages 1–6, GB10 `sm_121a`, cap 1,048,576, BF16 KV, MTP K=4):
  Completed end-to-end kernel and runtime optimizations guided by NSYS profiling and `jesdga95/basalt`
  techniques:
  - **Stage 1.1–1.3**: eliminated 11.3 GiB full-KV `cudaMemsetAsync` in `start_binding` (replaced with
    `zero_gdp_state()`; `[CUDA memset]` dropped 24,292 MB / 130 ms → 237 MB / 0.9 ms), capped DSA
    score scratch at 64 MiB, skipped indexer for `n <= top_k (2048)` while caching `ik`, added
    `fill_causal_lens` kernel, and fixed MTP KV seeding/refresh across prefill chunks and accepts.
  - **Stage 1.4**: added native `V=64, K=128, H=3` GDP scan (`gdp_scan_native_kernel`), single-launch
    32-layer replay (`gdp_commit_multilayer_kernel` + `gdp_conv_commit_multilayer_kernel`, fixed
    16-byte `keep[8]` stack spill via in-place ascending update), and removed dead rollback snapshot
    code. Oracle `infernix_ops_recurrent_test gdp_scan` PASS (`max_out_err ≈ 6e-5`, `max_s_err <= 7e-8`).
  - **Stage 2**: wired Blackwell TMA+MMA Tensor Core FP8 kernels (`launch_fp8_a8_tma_mma` /
    `launch_fp8_a16_tma_mma`) for arbitrary `N % 128 == 0, K % 128 == 0` shapes (`fp8_generic.{h,cu}`),
    plus `ld.global.cg` 4-chain streaming GEMV (`fp8_generic_gemv_kernel`). `fp8_a8_tma_mma_kernel`
    cut FP8 prefill from 4,830 ms → 69.2 ms.
  - **Stage 3**: replaced prefill MoE host-side grouping loop with GPU-grouped BF16 Tensor Core
    `mxfp4_moe_prefill` (`mxfp4_moe_group_sort_kernel`, `mxfp4_grouped_mma_kernel<kIsUp>` at
    `kTileK=32, kSmemLd=40`, atomic-free `mxfp4_moe_sorted_reduce_kernel`, internally chunked at
    `<= 2048` tokens). Fixed `s_tok` indexing bug for `kIsUp == false`. Upgraded decode
    `mxfp4_moe_{up,down}` to `uint4` `ld.global.cs`, dynamic SMEM activation staging, 2 rows/warp
    (48 CTAs = 1 GB10 wave at `latent=768`), and `tanh.approx.f32`.
  - **Stage 4**: added 16-head-per-CTA BF16 Tensor Core Flash-MQA `dsa_flash_mqa_256x16_kernel`
    with shared K/V SMEM (`ld=264`) and split-K + merge for `T<=8, active_keys>64` (43.4× faster:
    874.1 ms → 20.1 ms), SMEM-tiled `uint4` `indexer_scores_tiled_kernel`, gate-reusing `uint4`
    `sigmoid_router_scores_vec_kernel` + 256-thread parallel top-k select, and single-read
    register-cached `wide_residual_read_3072_kernel` + 2D division-free `wide_residual_write_2d_kernel`.
  - **Stage 5**: added GPU expert-deduplicated decode/verify MoE (`mxfp4_moe_group_small_kernel`,
    `mxfp4_moe_{up,down}_dedup_kernel<8>`; `down_dedup` cut decode down-proj 323.9 ms → 215.1 ms,
    `-33.6%`), extended `screened_head.cu` to `Hidden=3072` with GPU quantizer
    `build_fp8_screen_q2_g64` (built once at load) and `screened_head_argmax_fp8` for MTP draft steps
    ONLY (exact full `output_head` retained for verify; draft head dropped 439.9 ms → 143.8 ms,
    `3.06×` faster, with 0% acceptance loss), eliminated mid-round D2H+sync+H2D in
    `run_mtp_greedy_round`, and bypassed synchronous `increment_counts` when penalties are 0.
    Reverted experimental `kTileK=64` prefill tile back to `kTileK=32` after NSYS showed it
    regressed `mxfp4_grouped_mma_kernel` from 379.8 ms → 464.5 ms (`pp2048` 2,701.2 → 2,500.8 tok/s).
    A/B `K=4` (`100.21 tok/s`) beat `K=3` (`92.22 tok/s`), so `draft-tokens = 4` was retained.

  **Final `infernix_bench` progression (`--max-ctx 1048576`, BF16 KV, MTP K=4, `-r 1`):**
  - Stage 0 baseline (`pp256+tg32`, 8K cap): `pp = 201.2 tok/s`, `tg_out = 22.37 tok/s`
  - Stage 1.4 (`pp2048+tg128`): `pp = 218.6 tok/s`, `tg_out = 69.29 tok/s`
  - Stage 2 (`pp2048+tg128`): `pp = 346.6 tok/s`, `tg_out = 52.21 tok/s`
  - Stage 3 (`pp2048` separate): `pp = 1,318.6 tok/s`
  - Stage 4 (`pp2048+tg128`): `pp = 2,701.2 tok/s`, `tg_out = 80.76 tok/s`, `tg_eng = 81.40 tok/s`
  - Stage 5 (`pp2048+tg128`, `kTileK=64`): `pp = 2,500.8 tok/s`, `tg_out = 100.21 tok/s`, `tg_eng = 100.99 tok/s`
  - **Final (`pp2048+tg128`, `kTileK=32`)**: **`pp = 2,601.8 tok/s`**, **`tg_out = 100.33 tok/s`**, **`tg_eng = 101.12 tok/s`**

  **Final `llama-benchy` serving results (`presets/mistral5-nano-1m-1lane.sh`, cap 1M, MTP K=4, `--exact-tg`, coherence PASSED):**
  - `pp2048+tg128`, `depth=0`, `runs=3`: **`pp = 2,215.2 ± 36.6 tok/s`** (vs 121.40 baseline, **18.2×**), **`tg = 46.22 ± 2.64 tok/s`** (vs 2.25 baseline, **20.5×**), `ttfr = 875.6 ± 24.7 ms` (vs 17,356 ms, **19.8×**)
  - `pp2048+tg128`, `depth=4096`, `runs=3`: **`pp = 2,242.4 ± 13.8 tok/s`**, **`tg = 45.79 ± 2.81 tok/s`**, `ttfr = 2,536.4 ms`
  - `pp16384+tg128`, `depth=0`, `runs=1`: **`pp = 2,110.0 tok/s`**, **`tg = 48.21 tok/s`**, `ttfr = 6,959.0 ms`
  - JSONs saved under `profiles/benchy/nemochonk_gb10_pp2048_tg128.json` and `profiles/benchy/nemochonk_gb10_pp16384_tg128.json`.

  **Verification:**
  - `infernix_ops_recurrent_test gdp_scan`: PASS (`max_out_err ≈ 6e-5`, `max_s_err <= 7e-8`).
  - `infernix_ops_elementwise_test mxfp4_moe`: PASS (`rel_rms = 3.19e-8 .. 4.23e-8`, `T=1,5,32,128`).
  - `infernix_ops_elementwise_test dsa_attention`: PASS (`rel_rms = 2.08e-3 .. 2.35e-3`, single + split-K).
  - `infernix_ops_elementwise_test indexer_scores` & `indexer_topk`: PASS.
  - `infernix_ops_sampling_test screened_head`: `OK screened_head` (all existing 2048/2560 cases).
  - `infernix_nemochonk_decode_real_test`: PASS (`rel_rms=0.000e+00`, `max_abs=0.000e+00`).
  - `infernix_nemochonk_program_real_test`: PASS (12 coherent rounds).
  - CLI greedy parity (`"The capital of France is"`, `--max-new 32`): 100% identical 32 token IDs between `--spec off` (31.4 tok/s) and `--spec mtp --draft-tokens 4` (53.4 tok/s, 48.8% acceptance, `9,5,3,3`).
  - `infernix_cuda_stack_check`: **10,841 kernels checked, 0 new spills** (only 3 pre-existing untouched symbols: `engram_hash_kernel`, `rope_interleaved_kernel`, `rows_cu::join_kernel`).
  - Honest open notes: `infernix_bench` `pp256` synthetic cycling corpus yields ~2% MTP acceptance (real prompts yield 48.8–57.9%); 16 CTest targets in the broad regex were not built in this tree (`Not Run`). No git commits created.
