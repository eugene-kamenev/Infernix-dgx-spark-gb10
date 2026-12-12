# GB10 (`sm_121a`) Engine Competitive Audit & Optimization Roadmap (2026-11-23)

- **Baseline:** HEAD `ad1f9f94` (`origin/main`), clean tree except an unstaged `tools/run_server.sh`.
- **Target:** NVIDIA DGX Spark / GB10 (`sm_121a`, 48 SMs, 24 MiB L2, ~121.7 GiB unified LPDDR5X,
  ~247.6 GB/s measured sustained read, 20-core Grace ARMv9.2), `.infernix` v3, Qwen3.8-Flash-Next
  `HC4-W4Dense` (`Qwen4ExpForCausalLM`) and the Qwen3.5/3.6/3.8 families.
- **Reference engines:** llama.cpp/ggml, vLLM, SGLang, TensorRT-LLM, DGPP (GB10-specific C++/CUDA),
  TensorFold (Zig/CUDA). DGPP and TensorFold are real public projects; product claims are first-party.
- **Method:** static audit of this tree (file:line evidence), recorded measurements already in the
  repository, and source-verified public documentation. **No GPU run was made for this audit**: the
  session sandbox cannot open `/dev/nvidia*` (`EPERM`) and a long-running `infernix-serve` holds the
  device. Every figure below is quoted from a repo record or labelled as an estimate.

---

## 1. Verdict

This engine is **not** missing the canonical vLLM/llama.cpp/TensorRT-LLM techniques. Paged KV, a
content-addressed prefix cache with host/disk tiers, pre-captured CUDA Graphs for every batch width,
native NVFP4 (W4A16 / A4-residual / W4A4 OMMA), seven KV formats, fused projections, MTP/DFlash2/n-gram
speculative decoding and tree verification are all present and in several dimensions ahead of the
reference engines on this hardware. Measured single-stream decode is already at **93 % of the
memory-bandwidth roofline** (46.4 tok/s plain vs 49.8 tok/s ceiling at 4.98 GB/token, measured in this
session).

The remaining gaps are **architectural, not micro-kernel**:

1. **Scheduling**: no mixed prefill+decode batch, and decode is deliberately dropped while any
   non-final prefill chunk is in flight — the exact failure DGPP's "mixed chunking" fixes.
2. **Multi-node**: zero RDMA/NCCL/tensor-parallel code; the product invariant is one GPU.
3. **Prefix reuse granularity**: 64-token block hashing, no token-level radix LCP.
4. **A few real hot-path seams**: the Qwen4Exp sampler runs outside the graph with a full
   `device.synchronize()` per step; Qwen3.5 column-invariant verification adds per-layer staging kernels.
5. **Serving defaults** were tuned for single-stream latency, not mixed multi-agent traffic.

Kernel-level tuning on the active model is close to exhausted: the 2026-11-22 campaign closed or
rejected every remaining `P0`–`P2` micro-item with measurements (`docs/gb10/20261122-changelog.md`),
and steady-decode host gaps are `< 1 %` of wall time.

---

## 2. Comparative matrix (single GB10; GB10-relevant reading of each engine)

Legend: ✅ present and tuned · ⚠️ present with a limitation · ❌ absent · n/d not documented.

| Dimension | Infernix (this tree) | llama.cpp / ggml | vLLM | SGLang | TensorRT-LLM | DGPP | TensorFold |
|---|---|---|---|---|---|---|---|
| **Memory & KV** | ✅ Paged KV, page = 64 tokens ([`paged_kv_cache.h`](../../src/core/paged_kv_cache.h)); 7 formats incl. NVFP4-G16 8.3 KB/token and VQ2 4.3 KB/token ([`paged_kv_storage.h`](../../src/core/paged_kv_storage.h)); weights/expert banks reside once in UMA (no H2D staging, [`materializer.cpp`](../../src/artifact/materializer.cpp)); ⚠️ 64-token page couples cache granularity to KV layout; ⚠️ no KV swap on preemption (Replay recomputes) | ✅ `-lm/--no-mmap`, mlock, KV `q8_0/q4_0/f8_e4m3`, unified KV pool; MoE `-ncmoe/--cpu-moe` | ✅ PagedAttention block 16; prefix hashing; FP8 KV; ⚠️ NVFP4 KV not on `sm120` (TRT-LLM matrix); b12x targets SM120/SM121 | ✅ Page-based KV + radix cache | ✅ Paged KV, FP8 KV, in-flight batching; ⚠️ NVFP4 KV cache is sm100/103 only, not sm120 | ✅ Exact prefix cache + NVMe cold tier, KV pools to 2M tokens (first-party) | ✅ NVFP4 W4A4 on SM12.x; ⚠️ DRM-carveout KV trick relocates display memory |
| **Compute & kernels** | ✅ NVFP4 A16/A4-2-term/A4-3-term/W4A4 OMMA, MXFP8, FP8 A8/A16, Q4–Q8, IQ3_S; in-register dequant; CMake-time `/shapes/` tables for 103 shapes; PDL at 492 sites; L2 `evict_first`; DFlash2/MTP | ⚠️ no native FP4 MMA on the level of this engine; GB10 path forces FP32 accumulation (`GGML_CUDA_CC_GB10`) | ✅ b12x FP4 kernels for SM120/121 via FlashInfer | ⚠️ FP4 present, SM121 support not primary-documented | ✅ fusion-heavy; FP4 weights on sm120 | ✅ FP8/NVFP4/MXFP4/GPTQ/AutoRound/EXL3 read in place, BF16 rebuilt in registers | ✅ NVFP4 layer fusion bit-exact; ⚠️ family-gated |
| **Scheduling & batching** | ⚠️ compact decode batch (≤8 lanes) + one separate prefill unit per round; **decode dropped while a non-final prefill chunk runs** ([`engine_core.h`](../../src/runtime/engine/engine_core.h)) unless `decode_share` is set — now an Engine option with serve default 0.5 ([`types.h`](../../include/infernix/types.h), `--decode-share`); serve default `--max-concurrency 4` | ✅ continuous batching `-cb`, `-np` slots, unified KV | ✅ chunked prefill default; decode scheduled first | ✅ chunked prefill, overlap scheduler | ✅ in-flight (fused) batching, packed inputs | ✅ **mixed prefill/decode in one execution + latency-adaptive chunking** (1.9–2.4 → 1.01–1.08 ms/token; p90 TTFT 58–60 s → 12–15 s in their 5-agent test) | ⚠️ conventional batching |
| **Caching & latency** | ✅ 64-token content-addressed radix-of-chains + 63-token snapshot tails, GDSF eviction, pinned host slab, persistent file tier; ⚠️ no token-level LCP; graph-captured decode/verify/MTP/draft/DFlash2; 507 kernels/token for Qwen4Exp (steady gaps `< 1 %`); ⚠️ Qwen4Exp sampler eager + full sync per step; ⚠️ prefill never graphed | ✅ prompt cache reuse, slot save/restore, graphs with kill switches; ⚠️ `MUL_MAT_ID` (MoE) capture is the sensitive path | ✅ prefix caching on by default; FULL_AND_PIECEWISE graphs; n-gram/EAGLE/Medusa/draft-model | ✅ RadixAttention; breakable CUDA graph for prefill (claimed 1.70–1.93× prefill over eager on TP4) | ✅ EAGLE-3/MTP/DFlash/Suffix Automaton; fused in-flight batching | ✅ MTP, DSpark, DFlash2 drafters; graph-captured collectives | ✅ CUDA graphs per family; TP via NCCL |
| **Multi-node / TP** | ❌ none (grep: no `nccl`, no `tensor_parallel`, no `allreduce`); single-GPU product invariant | ⚠️ RPC split, not TP; no GB10 multi-node tuning | ✅ TP/PP/DP/EP over NCCL/RDMA | ✅ TP/EP | ✅ TP/EP/wide-EP (MNNVL-oriented) | ✅ **TP over RoCE for 2/4 Sparks**, rank-0 journal + deterministic replay, collectives inside the decode graph | ✅ TP=2/3 via NCCL (family-gated) |

---

## 3. Gap analysis (verified absences and their reference counterpart)

**G1 — No mixed prefill+decode; decode is suppressed for the whole prompt ingestion (highest
practical impact).** Each round is `Control → Decode → one Prefill/Replay unit`, and while any lane
still has prompt tokens to compute the decode batch is suppressed entirely
([`engine_core.h`](../../src/runtime/engine/engine_core.h#L1109-L1142), L2840-2842). One prefill unit is
one model call of at most `prefill_chunk` tokens: the call planner cuts at `chunk`
([`call_plan.cpp`](../../src/models/qwen4_exp/program/prefix/call_plan.cpp#L57)) and
[`advance_prefill`](../../src/models/qwen4_exp/program/program_impl.h#L2415) runs one call. On the GB10
default (`INFERNIX_EXPERTS_ON_GPU=1`, device-resident experts) the layer walk is inactive; the legacy
pinned-host expert path instead groups calls into walk spans and steps them layer by layer. At the
2.6–3.2 K tok/s prefill rate one call is ~3.8 s at the served 12,288-token chunk, ~5.1 s at the
16,384 default, ~1.3 s at 4,096 and ~0.32 s at 1,024. Consequences: (a) with the default
`decode_share = 0`, resident decoders stop for the entire prompt — a 128K prompt is ~40 s of frozen
streams; (b) even with `decode_share > 0` (whole-unit and bit-invariant,
[`scheduler.h`](../../src/runtime/engine/scheduler.h#L19-L31), `INFERNIX_TMP_DECODE_SHARE`) a decoder
gets one batch per prefill call, so aggregate decode *throughput* recovers but worst-case ITL remains
bounded by the call width. Only true mixed batching (CU1) removes both effects; smaller calls (QW3)
reduce the ITL bound at a prefill-throughput cost. DGPP's mixed chunking is the reference (1.9–2.4 →
1.01–1.08 ms/token, p90 TTFT 58–60 s → 12–15 s, first-party). **Measured on this host: §4.2** (default
configuration freezes a resident decoder for 6.13 s while a 22 k-token prompt prefills).

**G2 — No multi-Spark execution.** No RDMA, NCCL, or TP/EP anywhere (verified by grep). DGX Spark
constraints make this a product change, not a patch: no GPUDirect RDMA on this SoC (host-staged
`cudaHostAlloc` + `ibv_reg_mr` path required), ConnectX-7 200 Gb/s Ethernet/RoCE only (no NVLink),
up to 4 nodes. DGPP and TensorFold both implement TP; their approaches are the reference designs.

**G3 — Prefix reuse is block-granular.** 64-token content-addressed blocks
([`block_hash.h`](../../src/runtime/prefix_cache/block_hash.h)) with 63-token snapshot tails; sub-block
reuse only at snapshot/tap positions, no radix LCP. SGLang's RadixAttention and vLLM's 16-token blocks
reuse at finer granularity; the page-size coupling is the reason (documented in `block_hash.h`).

**G4 — Qwen4Exp sampler is outside the graph.** Two pinned uploads + sample kernel + D2H +
`device_.synchronize()` every step ([`program_impl.h`](../../src/models/qwen4_exp/program/program_impl.h#L7015-L7026)); Qwen3.5 already captures sampling
inside its graph. This is a launch/sync seam, not a bandwidth item.

**G5 — Qwen3.5 verify staging and small unfused boundaries.** Column-invariant verification stages
`[D,H,W,B]` column-major with 3+ extra kernels per attention layer
([`causal_softmax_attention.cpp`](../../src/ops/softmax_attention/dense/causal_cache/causal_softmax_attention.cpp#L484-L560)); `moe_combine → residual_add` ([`ffn.cpp`](../../src/models/qwen3_5/execution/ffn.cpp#L77-L78)) re-reads/writes
the whole activation though `sparse_moe` fuses it; `sigmoid_mul → linear_add`
([`text.cpp`](../../src/models/qwen3_5/execution/text.cpp#L1099-L1101)); MLP RMSNorm not fused into gate/up ([`text.cpp`](../../src/models/qwen3_5/execution/text.cpp#L1268-L1270)). These are
boundary removals (activation-KB scale), not weight-traffic wins; the verify staging is also the
mechanism that makes verify bits equal decode bits, so any folding must be bit-exact.

**G6 — Prefill is never graphed.** Decode/verify/MTP/DFlash2 are captured per batch width (14 families,
[`graph_set.cpp`](../../src/models/qwen4_exp/program/graph_set.cpp#L50-L65)); prefill runs eagerly. SGLang's breakable/PCG prefill graphs are the
reference (claimed 1.70–1.93× prefill over eager, TP4; single-GPU value unverified).

**G7 — Serving defaults: the concurrency default was documented wrong.** `ServeOptions` has always
defaulted `--max-concurrency` to 4 ([`serve_options.h`](../../src/serve/serve_options.h)); the serve
help and `docs/serving.md` said 1. That is fixed, and the serve decode-share default (0.5 when
`max_concurrency > 1`) now depends on it.

**G8 — Per-round host work (hypotheses, need measurement).** Queue-hold re-match over every queued
prompt every round, statistics publication up to 3× per round, and per-round vector churn
([`engine_core.h`](../../src/runtime/engine/engine_core.h#L1875-L1898), L2790; [`engine_metrics.inl`](../../src/runtime/engine/engine_metrics.inl#L160-L208)). Recorded steady-decode host gaps
are `< 1 %`, so these matter only under queue-heavy/multi-stream load.

**Not gaps (do not spend effort):** paged KV and prefix caching (present, with more KV formats than any
reference engine on this hardware); CUDA Graphs (pre-captured for every width/tier); native FP4
(present at A16/A4/W4A4); kernel fusion (extensive); speculative decoding (MTP/DFlash2/n-gram/tree);
UMA zero-copy decisions (measured: staging wins for multi-read pages); `tcgen05` and TMA multicast
correctly absent on `sm_121a`; INT4 `s4` MMA correctly avoided.

---

## 4. Where the remaining single-GPU headroom is

### 4.1 Measured on this host (2026-11-23, `ad1f9f94`, real HC4 artifact)

Conditions: `infernix_bench` public-Engine route, greedy, INT8 KV, `--expert-a4-activations`, chunk
12,288, n-gram volume streaming, GB10 48 SMs; c=1 unless noted. Raw reports: `/tmp/gb10_b1.json`,
`/tmp/gb10_b4.json`, `/tmp/gb10_plain_c1.json`, `/tmp/gb10_mtp4_c1.json`.

| Metric | Measured | Notes |
|---|---|---|
| Load / startup | 18.1 s load, 21.1 s to serving; 73.98 GB artifact read | 67.7 GiB of weights resident on the device |
| Prefill pp2048 | **2,660 tok/s** (c1) / 2,626 (c4) | bench `pp2048` |
| Plain decode c1 | **46.4 tok/s**, 21.57 ms/round | 4.98 GB/token ⇒ **231 GB/s = 93 % of the 247.6 GB/s sustained read**; roofline 49.8 tok/s |
| MTP fixed-4 c1 | **82.1 tok/s**, acceptance 0.971, 4.88 tok/round, 57.8 ms/round | 2.74 GB/output-token *if* the round also runs at 231 GB/s |
| MTP auto + n-gram 31, c1 (live profile) | **217 tok/s engine**, 94.7 output incl. TTFT, 18.3 tok/round, 84.5 ms/round, acceptance 0.945 | n-gram drafting dominates this corpus; the round is not simply 1 token of traffic |
| c=4 | **101.2 tok/s** end-to-end output, 77–80 tok/s per-stream decode, batch-4 decode round 193 ms | pp 2,626 tok/s |
| Workspace / reservation | 1.37 GB peak workspace, 1.60 GB reservation (c1); 2.29 GB (c4) | bench `memory`/`workspace_peak_bytes` |
| Prefix cache | identical 22,063-token prompt twice in one server: 12,288 tokens reused (55.7 %), TTFT 6.2 → 2.9 s | server log, same process |

### 4.2 G1 measured: the decode starvation is real and its knobs are the two we identified

Two concurrent streams on one server: A a 68-token prompt generating 2,000 tokens; B a 22,063-token
prompt inserted 2.5 s later. Metric: inter-event gaps of A's SSE stream (all-MTP commits make an event
1–3 tokens, so this is a lower bound on token-level gaps) and B's TTFT.

| Arm | A max gap | A p95 gap | B TTFT | B prefill rate | A decode |
|---|---|---|---|---|---|
| share = 0, chunk = 12,288 (today's default) | **6.13 s** | 54 ms | 6.15 s | 3.62 k tok/s | 83.9 tok/s |
| share = 1, chunk = 12,288 | **3.39 s** | 45 ms | 9.61 s | 3.59 k tok/s | 73.8 tok/s |
| share = 1, chunk = 4,096 | **1.25 s** | 46 ms | 12.75 s | 3.34 k tok/s | 81.3 tok/s |

Findings, matching the code analysis: (a) with `decode_share = 0` a resident decoder is frozen for the
**entire** prefill of another request (A's gap equals B's prefill time); (b) `decode_share > 0` restores
a decode window between prefill calls, so the worst gap becomes **one prefill call** (12,288 tokens /
3.59 k tok/s = 3.42 s, measured 3.39 s); (c) call width then bounds the gap linearly (4,096 → 1.25 s)
and costs ~8 % prefill throughput (3.34 vs 3.62 k tok/s); (d) with share on, a smaller chunk increases
the new request's total delay (9.6 → 12.7 s TTFT) because a smaller last chunk earns less share-free
prefill. Chunk size alone does nothing while share is 0.

**Decision sweep and bit-invariance.** Re-running the setup with A capped at 700 output tokens and
adding `share = 0.5` (the knob QW1 would expose) gives the trade directly:

| share | chunk | A max gap | A p95 gap | A output written during B's prefill | B TTFT | B prefill |
|---|---|---|---|---|---|---|
| 0 | 12,288 | 6.19 s | 53 ms | 604 chars | 6.20 s | 3.59 k tok/s |
| 0.5 | 12,288 | 3.45 s | 62 ms | 785 chars | 7.99 s | 3.60 k tok/s |
| 1 | 12,288 | 3.50 s | 60 ms | 995 chars | 9.59 s | 3.57 k tok/s |
| 0.5 | 4,096 | **1.28 s** | 64 ms | 857 chars | 9.81 s | 3.33 k tok/s |

`share = 0.5` already recovers most of the fairness (the resident stream keeps producing during the
ingestion window) at +1.8 s TTFT; `share = 0.5` with 4 k calls bounds the worst gap to 1.28 s for
+3.6 s TTFT and −7 % prefill throughput. Steady-state p95 gap is unchanged (53–64 ms), so the cost lands
where expected: on the incoming request's TTFT.

**Bit-invariance measured.** The same greedy request A (fixed seed) was run under
`share = 0` / chunk 12,288 and under `share = 1` / chunk 4,096 while B prefilled. Output is identical:
text SHA-256 `e1908159…` (691-char text, 482 reasoning chars, usage 824 completion / 131 reasoning) in
both arms, so scheduling changes timing only. The resident request also completes sooner:
**10.46 s → 7.13 s** (−32 %).

### 4.3 Consequences (revised after measurement)

- **Plain decode has ~7 % kernel headroom**, not 11 %: measured 46.4 tok/s against a 49.8 tok/s
  roofline. MTP multi-column expert re-reads no longer need to explain a gap.
- **MTP is a multiplier but not free, and the cost is now measured per column.** Fixed-width MTP,
  c=1, `-pg 1,128`, two reps (per-repetition rounds):

  | drafts W | ms/round | tokens/round | tok/s | acceptance/draft |
  |---|---|---|---|---|
  | 1 | 28.2 | 1.71 | 59.9 | 0.693 |
  | 2 | 38.1 | 2.03 | 53.3 | 0.516 |
  | 4 | 51.5 | 2.33 | 44.4 | 0.332 |
  | 7 | 73.5 | 2.37 | 32.2 | 0.202 |

  Least squares: `ms/round ≈ 21.9 + 7.40·W`. The intercept equals the measured plain round (21.6 ms),
  and each extra verify column costs **7.4 ms ≈ 1.7 GB at 231 GB/s** — the same order as the 1.33 GB of
  routed-expert records of ~10 freshly-routed experts per layer (48 layers × 2.76 MB), plus activations.
  Throughput falls with W because acceptance (0.69 → 0.20) drops faster than tokens/round rises: the
  independent drafts touch disjoint experts.
- **Draft correlation is the lever, not draft count.** The n-gram auto profile proposes a 31-token
  window and gets 18.3 tokens/round in 84.5 ms. Extrapolating the fixed-width line to that width would
  predict ~170 ms; copies of the same continuation share expert routes, so their columns cost far less
  than 7.4 ms each (~0.7 ms/token implied). Routing-locality-aware drafting, n-gram reuse and
  expert-tail skip are therefore the real MTP levers.
- **Counter measurement was attempted and is unavailable here.** `nsys profile
  --gpu-metrics-devices=0` fails with `Illegal --gpu-metrics-devices argument … Insufficient privilege
  (ERR_NVGPUCTRPERM)`: the sandbox has no `CAP_SYS_ADMIN`, so DRAM-throughput counters can be collected
  only by a privileged run. The fixed-width cost curve above is the substitute measurement, and it is
  consistent with the expert-union model.
- **Mixed-load latency is a scheduling problem, now measured**: 6.13 s of decode starvation with the
  default configuration for a 22 k-token prompt, reducible to 3.39 s (share) or 1.25 s (share + 4 k
  calls) at a measured new-request TTFT cost.


### 4.4 KV format vs context depth (measured 2026-11-23)

`infernix_bench`, HC4 artifact, `--expert-a4-activations`, chunk 12,288, plain decode (no
speculation), c=1, two measured reps at 32K and one at 128K (generated prompt ids):

| 32,768-token context | bf16 | int8 | fp8 | nvfp4 | k8v4 | vq2 |
|---|---|---|---|---|---|---|
| prefill tok/s | 3,436 | 3,477 | 3,579 | 3,655 | 3,516 | 3,238 |
| decode engine tok/s | 45.4 | 45.7 | 45.8 | 45.6 | 46.2 | 45.5 |
| decode ms/round | 22.02 | 21.87 | 21.82 | 21.95 | 21.65 | 21.96 |

| 131,072-token context | bf16 | int8 |
|---|---|---|
| prefill tok/s / seconds | 3,439 / 38.1 | 3,438 / 38.1 |
| decode engine tok/s | 43.5 | 43.8 |
| decode ms/round | 23.0 | 22.81 |

**Conclusion (measured, not assumed):** on this model at 32K and 128K the decode rate is flat across
KV formats (≤1.5 % spread from bf16 to vq2), even though int8 stores 14.6 KB/token against bf16's
27.5 KB. Weight reads dominate the round and the attention KV read is not the limiter at these
depths, so **KV dtype is a capacity/quality decision, not a decode-speed one**: quantized formats buy
resident-token capacity (and can hold longer contexts in the same VRAM) without a measured decode
penalty here. No serving-default speed change is justified by this campaign; any default change stays
subject to the quality gate (different KV changes output bits).


### 4.5 Shared system-prompt prefix reuse (measured 2026-11-23)

Agentic shape: identical system prompt, different user turn, three sequential requests per size
(`infernix-serve`, default prefix cache, INT8 KV, chunk 12,288):

| System+user prompt | cold TTFT | shared-prefix TTFT | reused tokens |
|---|---|---|---|
| 1,140 tokens | 552 ms | **72 ms** | 1,123 (98.5 %) |
| 3,300 tokens | 1.1 s | **76 ms** | 3,283 (99.5 %) |

**Conclusion:** the content-addressed block cache already reuses a shared system prompt at ~token
granularity (the divergence point is the first differing user token), with a 7–15× TTFT win; the
"tap granularity" concern does not materialise on this workload. No token-level/radix work is
justified by this evidence.


### 4.6 Draft-correlation campaign on the serving workload (measured 2026-11-23)

`infernix-serve`, c=1, fast paths, MTP auto, greedy, 300-token prose answer, five identical requests
per arm after warm-up (the earlier two-request run's apparent +16 % for n-gram drafts was a
single-run artifact):

| Arm | decode tok/s mean ± sd (95 % CI) | draft acceptance |
|---|---|---|
| live (`--ngram-draft-tokens 31 --ngram-min-match 8`) | 71.8 ± 4.2 (±5.2) | 76.2 % (869/1140) |
| MTP only (`--ngram-draft-tokens 0`) | 70.5 ± 2.6 (±3.2) | 81.4 % (836/1027) |
| n-gram 15, match 8 | 70.3 ± 4.6 (±5.7) | 76.1 % (846/1112) |

Permutation tests on the five samples: live vs MTP-only +1.3 tok/s (p=0.60), live vs n-gram-15
+1.5 tok/s (p=0.63). `--ngram-draft-tokens 63` is rejected by validation (range 0..31 with minimum
match 4..64). **Decision: no serving-default change is justified** — on prose at c=1 n-gram drafting
is within noise of MTP-only (its higher acceptance is offset by the extra draft work); the large
n-gram win measured on repeated/structured text (217 tok/s) does not generalise to prose. The
defaults stay, and the workload-class dependence is documented rather than tuned blind.


### 4.7 Campaign final status (2026-11-23)

- **(1) CU1b layer-stepped prefill — delivered as an opt-in option, default-on blocked.** The dominant
  cross-lane defect is fixed: the step batch now pins its host GDN slot to its lane, partial units
  report real execution timing so `decode_share` actually yields between steps, and prefix-cache waits
  no longer force a whole-call fallback. Five-run reproducible A/B: resident max gap 4,181–4,222 ms →
  **752–782 ms (−82%)** with the resident output bit-identical (`09d4bd79…`), newcomer TTFT 9.7 → 9.0 s;
  lone-request cost prefill 2.74–2.82 → 2.32–2.38 k tok/s (−14…−16%), TTFT +0.1 s. Shipped as
  `EngineOptions::prefill_layer_steps` / `infernix-serve --prefill-layer-steps N` (opt-in, default 0)
  with serve-option tests, `docs/serving.md`, and the GB10 changelog Addendum 2. A **rare, unexplained
  resident-output divergence** remains (captured debug run: identical step trace, text diverges at char
  504; outliers `66a92a9f…`/`f9f2da3f…`, rate ~1/5 at normal logging) and keeps the default at 0.
- **(2) Skip the intermediate prefill head projection — evaluated, not implemented:** a prefill call
  stages `logit_columns = 1`, so the saving is one head GEMV; not a measurable prefill win.
- **(3) KV depth and draft correlation — measured with documented decisions:** at 32K the decode rate is
  45.4–46.2 tok/s across bf16/int8/fp8/nvfp4/k8v4/vq2 (≤1.5% spread) and at 128K bf16 43.5 vs int8
  43.8 tok/s, so KV dtype is a capacity/quality decision, not a decode-speed one; on prose at c=1 n-gram
  drafts gave 71.8 vs MTP-only 70.5 tok/s (permutation p=0.60), so no serving default changed.
- **(4) Shared system-prompt prefix reuse — measured, no work needed:** 98.5% of a 1,140-token prompt
  and 99.5% of a 3,300-token prompt are reused (TTFT 552→72 ms and 1.1 s→76 ms); the block cache
  already reuses at the first divergent token.
- QW2 (sampler in the graph), QW4 (host work) and persistent kernels were not reintroduced: measured
  out in §7 (≤0.5%, ~0.1%, <1% respectively).

**Remaining work to unblock the CU1b default:** find the first buffer that diverges in the captured
outlier (per-round hashes of the resident lane's KV pages and GDN state between a whole-call and a
stepped run, a repro is ~1/5 of eight-run loops), fix it, then re-run the 5-run A/B and the prefill/TTFT
cost before changing the serve default.


### 4.8 Context recipes (measured 2026-11-23)

`recipes/` ships six `--config` files for the HC4/G4 artifact on GB10 (README there has usage and
caveats); `presets/` holds the launcher scripts that start them directly. The two requested configurations are named after the guarantee they make, and every session
window is the whole request window (`max-context`, prompt + generated tokens shared):

- **`max-context-single-262144.toml`** — one session at the full native 262,144-token context (2^18):
  KV capacity 262,208 tokens (3.28 GiB). Full-window run: a session of exactly 262,144 tokens
  (262,000-token prompt + 144 generated) completes; the prefill takes **80.9 s (3,238 tok/s)**, decode
  42.0 tok/s.
- **`subagents-4x262144.toml`** — four subagent sessions, each at the full native 262,144 tokens at
  the same time (4 × 262,144 = 1,048,576 resident; capacity 1,048,832 = 4 × 262,208; KV 13.13 GiB).
  Full-window run: four concurrent sessions of exactly 262,144 tokens each complete (352 s wall;
  81.8 s prefill each at 3,204 tok/s), decode 31.0 tok/s.
- **`subagents-8x262144-nvfp4.toml`** — the same guarantee for eight lanes (8 × 262,144 = 2,097,152;
  capacity 2,097,664; NVFP4 KV 15.00 GiB because INT8 needs 100,732 MiB and does not fit). Full-window
  run: eight concurrent sessions of exactly 262,144 tokens each complete (661 s wall; 79.2 s prefill
  each at 3,310 tok/s), decode 23.0 tok/s. NVFP4 KV changes output bits, so it needs the quality gate
  for scored work; the KV-depth campaign (§4.4) measured decode throughput flat across formats.
- **`max-context-single-1048576.toml`** — explicitly marked extended, not native: 1,048,576 tokens via
  `--rope-yarn-factor 4` (capacity 1,048,640; KV 13.13 GiB); a 1,048,000-token prompt prefills in
  438.6 s (2,390 tok/s) and decodes at 33.9 tok/s. Quality beyond the native window is not qualified.
- `serving-balanced` (four lanes, 512K shared tokens, capacity 524,544) and `exact-reproducible`
  (BF16 KV, no fast paths/speculation, capacity 262,208) were startup-validated only.

The campaign also found and fixed a documentation error: `docs/serving.md` called the config format
JSON while the reader parses TOML; the recipes and the example are TOML now. Recipes also set
`chat-template = "tools/chat_templates/qwen3_8.jinja"` (relative to the launch directory) so system and
developer messages keep their roles, and the README documents the default listen port: the binary uses
`127.0.0.1:8080` unless `--host`/`--port` is passed (the launcher script passes `--port 8000`).
`/v1/models` on the extended recipe reports `max_model_len = 1048576` with `n_ctx_train = 262144`,
matching the native/extended split.

---

## 5. Prioritized roadmap

### Quick Wins (high impact, low/medium effort, low numerical risk)

| ID | Intervention | Evidence | Impact | Effort | Risk | Acceptance |
|---|---|---|---|---|---|---|
| **QW1** | **Done (2026-11-23).** `EngineOptions::decode_share` (plus min-remaining-tokens) as a first-class policy, wired to `infernix-serve --decode-share`; serve default 0.5 when `max_concurrency > 1`, 0 otherwise; temporary env switches removed | [`types.h`](../../include/infernix/types.h), [`engine_core.h`](../../src/runtime/engine/engine_core.h), [`serve_options.cpp`](../../src/serve/serve_options.cpp); **measured §4.2 and §7** | High for worst-case ITL, resident latency and fairness under ingestion | S–M | Medium: new-request TTFT +2.0 s at the serve default (measured) | Implemented A/B: resident max gap **5.73 → 3.30 s**, resident output during ingestion 541 → 809 chars, output SHA identical (`d2bb7e45…`); plain/MTP benches not slower (49.3 vs 46.4, 236.4 vs 217 tok/s); tests green |
| **QW2** | **Deferred (measured 2026-11-23; ≤0.5 % ceiling).** The sampler's eager calls are enqueued under the running decode graph; only the 111 µs graph launch is host-visible while the GPU is idle, and the sampler does not own it. Capturing a sample family would add graph budget and a graph-stable-config contract for a fraction of a percent. Design kept in §7 | [`program_impl.h`](../../src/models/qwen4_exp/program/program_impl.h#L7015-L7026); Qwen3.5 precedent in [`text.cpp`](../../src/models/qwen3_5/execution/text.cpp#L62-L71); `nsys` API/kernel trace of a measured decode rep | Small (≤0.5 %) | S | Low | Attribution re-check before any work |
| **QW3** | **Measured; (b) done.** (a) prefill call width is the ITL knob and only helps with QW1 on — documented as the mixed-traffic preset (`--prefill-chunk 4096`: max gap 1.28 s at −8 % prefill and +3.6 s TTFT, §4.2); the chunk default is unchanged. (b) the serve `--max-concurrency` default was already 4; the stale help/`docs/serving.md` text saying 1 is corrected | [`call_plan.cpp`](../../src/models/qwen4_exp/program/prefix/call_plan.cpp#L57); [`serve_options.cpp`](../../src/serve/serve_options.cpp); [`model_instance.cpp`](../../src/runtime/engine/model_instance.cpp#L296-L304); [`serving.md`](../../docs/serving.md); **measured §4.2** | High for worst-case ITL under multi-stream (a) | S | Low–medium: −8 % prefill and +3.6 s TTFT at 4 k calls, chosen per deployment | Documented preset; help/table defaults corrected |
| **QW4** | **Measured, not worth it (2026-11-23).** Under 4-stream serving the JSONL host breakdown puts 99.9 % of host-active in `program_submit` (which is the device wait inside the Program call) with `device_wait = 0`; boundary/commit/maintenance are ~0.1 % of the interval. No host bottleneck at c=4 (MTP +25 % over plain there: 116.7 vs 93.6 tok/s aggregate) | Server JSONL throughput records, 4×400-token prose at c=4 | Very low | S | Low | — |

### Core Upgrades (high impact, medium effort)

| ID | Intervention | Evidence | Impact | Effort | Risk | Acceptance |
|---|---|---|---|---|---|---|
| **CU1** | True mixed prefill+decode batching: pack a bounded prefill token slice and the decode rows into one forward/weight pass (DGPP's mechanism), replacing time-sliced interleaving | G1; DGPP `docs/continuous-batching.md` | High (GPU utilization + latency under concurrency; the single largest architectural gap) | L | High (graph families, per-route bit-exactness, KV write rules) | Prefill-lockout ITL; decode t/s during ingestion; `--reproducible` unchanged; oracle tests per changed route |
| **CU2** | Draft routing-locality: measure acceptance and round cost vs draft source (independent MTP vs n-gram copies vs composition) at widths 1–7; prefer **correlated** high-acceptance drafts, expert-tail skip and union-aware verify width over wider independent drafts | §4.3 curve: `ms/round ≈ 21.9 + 7.40·W` (7.4 ms ≈ 1.7 GB per independent column); n-gram auto gets 18.3 tok/round at 84.5 ms | High if cost/token falls; widening independent drafts is **not** free (measured 59.9 → 32.2 tok/s from W=1 to W=7) | M | Medium (numerics of verify width; fast-path qualification) | Per-width `dec_ms`/round, tokens/round, acceptance and tok/s (the §4.3 protocol); bytes/token derived from the round-cost curve |
| **CU3** | Fold Qwen3.5 column-invariant verify staging into the row-attention kernels bit-exactly | G5; [`causal_softmax_attention.cpp`](../../src/ops/softmax_attention/dense/causal_cache/causal_softmax_attention.cpp#L484-L560) | Medium (verify-round kernel count × 13 layers) | M | Medium (must reproduce column-invariant bits) | `infernix_softmax_attention_test` + bit-identical verify logs; `nsys` kernel count |
| **CU4** | Breakable/prefill CUDA graphs (capture the graphable prefill regions, eager islands for attention) | G6; SGLang BCG reference | Medium (TTFT at small/medium prompts; unverified on single GB10) | M | Medium | pp512/pp2048 TTFT + `nsys` gap; no numerical change (graphs are order-preserving) |
| **CU5** | Sub-page prefix reuse (16-token hashes or a token-level LCP layer) for shared system prompts / agents | G3 | Medium (hit rate/restore time on agentic traffic) | L | Medium–high (page coupling, refcounted block tables) | `reused_prompt_tokens`, `prefix_selections`, TTFT on a shared-prefix corpus |

### Deep Architecture (high impact, high effort; product decisions)

| ID | Intervention | Reference | Impact | Effort | Risk |
|---|---|---|---|---|---|
| **DA1** | Multi-Spark TP/EP over RoCE (2–4 nodes): host-staged collectives (no GPUDirect RDMA on this SoC), graph-captured collectives, deterministic rank journal/replay, expert-bank and PLE/ngram sharding | DGPP TP + TensorFold NCCL TP | Very high (capacity/throughput beyond one Spark) | XL (product change: the engine is specified as one GPU, one resident model) | Very high |
| **DA2** | Persistent/megakernel decode (retire the 507 Qwen4Exp kernel boundaries) | own design alternative | Low now: measured steady gaps `< 1 %` after PDL; do not start without new attribution | L | High |
| **DA3** | Trained multi-head drafters (EAGLE/Medusa-style) beyond the model's own MTP head | vLLM/TRT-LLM | Medium, uncertain: MTP acceptance is already 0.92 | XL | High |
| **DA4** | MXFP4 weight/activation route | reference engines | Low on Blackwell (NVFP4 is natively faster and already supported); interop only | M | Low |

### Do not do

`tcgen05`/TMEM and TMA cluster multicast (absent from `sm_121a` hardware), INT4 `s4` MMA (7× slower
than INT8), `cudaMallocManaged`, per-CTA `MEMBAR.SC.SYS` in UMA gathers, GPU-direct RDMA assumptions,
and `createpolicy` inside `screen_kernel` (CUDA 13 `ptxas` miscompile) — all already measured and
recorded in `docs/gb10/20261122-changelog.md` §5 and the 2026-11-22 task roadmap §4.

---

## 6. Measurement plan and session constraints

- The device is **not** accessible to the default sandbox (`open("/dev/nvidiactl")` → `EPERM`;
  `nvidia-smi` fails). The §4.1/§4.2 measurements were taken with per-command elevated sandbox approval
  while the device was idle (the long-running `infernix-serve` that owned the model during the audit has
  since exited). Every GPU command needs that approval; the bench binaries and the real HC4 artifact are
  local, so a GPU-capable session can reproduce the runs directly. The configured `build-native` tree
  shipped with `BUILD_TESTING=OFF` and `INFERNIX_BUILD_BENCHMARKS=ON` (CMakeCache), so `ctest` had no
  tests even though the sources are present. Re-enabling tests is an incremental configure
  (`cmake -B build-native -DBUILD_TESTING=ON`; the built `infernix_ops` objects are reused), and the
  CPU-only tests (`infernix_scheduler_test`, `infernix_*_options_test`) run without the device;
  `infernix_decode_graph*` and the model/runtime integrations need it.
- Cheapest distinguishing set per candidate: `ckt math roofline` on the changed shape (seconds, CPU),
  then one cold-L2 op A/B (`--flush-mib 32/48`, interleaved `ckt ab`), then one paired end-to-end
  (`./bench/run_kv_matrix_bench.sh <dir>`), then one HTTP point for the claimed user-visible metric.
- **Baseline build/verification (2026-11-23, this session):** after `BUILD_TESTING=ON`, the six
  scheduling/options/graph test targets build from the existing objects; `infernix_scheduler_test`
  (`ok`), `infernix_serve_options_test` (`ok`) and `infernix_cli_options_test` (exit 0) pass on CPU,
  `infernix_engine_options_test` exits 0 with `SKIP: no usable CUDA device`, and the
  `infernix_decode_graph*` tests need the device. No source file was modified.
- Gate decode on `dec_ms`/round counts and acceptance, **not** on tok/s alone (acceptance sampling can
  move tok/s by −8.9 %); prefill noise is ±0.6–1.2 %; keep `infernix_cuda_stack_check` at `STACK=0`.

---

## 7. Implementation status and remaining designs (2026-11-23)

**QW1 is implemented and verified** (below). **QW3a**'s measured mixed-traffic preset is documented in
`docs/serving.md`; changing the chunk default stays a product decision, so the default is unchanged.
**QW2** and the Core/Deep items remain designs.

### QW1 — first-class decode-share policy (DONE, bit-invariant)

- **Delivered:** `EngineOptions::decode_share` + `decode_share_min_remaining_tokens`
  ([`types.h`](../../include/infernix/types.h)), validated in `validate_engine_options`
  ([`model_instance.cpp`](../../src/runtime/engine/model_instance.cpp)), wired through
  `decode_share_from_options` ([`engine_core.h`](../../src/runtime/engine/engine_core.h)) and exposed as
  `infernix-serve --decode-share S` (0–1, also a `--config` key; help and `docs/serving.md` updated).
  **Serve default:** 0.5 when `max_concurrency > 1`, 0 otherwise ([`serve_options.cpp`](../../src/serve/serve_options.cpp)).
  The two `INFERNIX_TMP_DECODE_SHARE*` temporary switches are removed; `EngineOptions` (default 0) is
  the only path, so CLI/benchmark behaviour is unchanged.
- **Tests:** `infernix_serve_options_test` covers default 0.5 / single-lane 0 / explicit 0, 1 and 0.25 /
  rejection of 1.5 / `--config` key; `infernix_scheduler_test` and `infernix_cli_options_test` stay
  green; the serve help/`--config` arity test picks the new flag up automatically.
- **A/B on GB10 (22,063-token prompt beside a resident decoder, `max_concurrency 4`, chunk 12,288):**

  | Arm | resident max gap | resident output during ingestion | new-request TTFT | resident output |
  |---|---|---|---|---|
  | new default (`decode_share = 0.5`) | **3.30 s** | 809 chars | 7.71 s | SHA `d2bb7e45…` |
  | `--decode-share 0` (old behaviour) | **5.73 s** | 541 chars | 5.72 s | SHA `d2bb7e45…` |

  Same output bits in both arms. Engine benchmarks with the unchanged `EngineOptions` default
  (`-pg 2048,128`, c1) are not slower: plain 49.3 tok/s (baseline 46.4), MTP auto+ngram 236.4 tok/s
  with acceptance 0.945 (baseline 217, acceptance 0.945).
- **Not done (deliberately):** the `--prefill-chunk 4096` mixed-traffic preset is documented rather
  than made the default (it costs ~8 % prefill throughput); the historical help/`docs/serving.md`
  default `--max-concurrency 1` was stale and is corrected to 4.


### QW2 — Qwen4Exp sampler inside the decode graph

**Status: measured and rejected for now (2026-11-23).** An `nsys` trace of a measured decode repetition
(`-pg 1,128`, c1) shows the per-round host API sum is dominated by the wait, not by the sampler: one
`cudaGraphLaunch` (avg 111 µs) is the only host step the round does while the GPU is idle, while the two
`upload_pinned` launches, the sample kernel and the token D2H are enqueued *while the decode graph is
still running* and are therefore hidden. The sampler's eager calls are not on the critical path of a
round, so capturing them in a graph family would save at most ~0.1–0.5 % end-to-end while adding a
capture family, startup graph budget and a graph-stable-config contract. Deferred until the attribution
changes; the design below is kept for that case.

- **Current:** per step two `upload_pinned` calls, the sample kernel(s), a D2H copy and a full
  `device_.synchronize()` ([`program_impl.h`](../../src/models/qwen4_exp/program/program_impl.h#L7015-L7026)).
  Qwen3.5 already runs `ops::sample` inside the captured decode body and reads a graph D2H egress
  node ([`qwen3_5/program/decode.cpp`](../../src/models/qwen3_5/program/decode.cpp#L56-L66)).
- **Change:** capture a per-width sample graph for the unconstrained path (the sampling configs live
  in a stable pinned buffer and the compact workspace is graph-stable), ending in the token D2H node;
  the host still synchronizes once to read the token, but the ~5 eager calls per step disappear. Keep
  the constrained/grammar path eager, where host-side mask staging is per-round.
- **Risk:** sampling RNG/penalty state must be graph-stable and width-keyed exactly as the decode
  graphs are; numerics unchanged only if the same kernels and arguments are captured. Gate with
  bit-identical greedy output on a fixed replay.

### QW4 — measured and rejected

**Status: measured, not worth it (2026-11-23).** The server's JSONL throughput record splits the
"host active" time; under 4-stream serving (4 × 400-token prose requests, c=4) the 5 s interval shows
`program_submit` = 99.9 % of host-active and `device_wait` = 0, i.e. that phase *is* the device wait
inside the Program call, not CPU work. `engine_boundary`, `engine_commit_output` and
`engine_maintenance` together are ~0.1 % of the interval. Consolidating stats publication or the
queue-hold scan would therefore save a fraction of a fraction of a percent; the single host thread is
not the bottleneck at c=4 (the decode rate there is set by decode bytes, and MTP at c=4 measured
+25 % over plain: 116.7 vs 93.6 tok/s aggregate, 4×300-token prose).


### QW3a — prefill call-width sweep (no source change)

- `--prefill-chunk` already exists (multiple of 128; default 16,384 for Qwen4Exp, 1,024 for Qwen3.5).
  Sweep 1,024 / 2,048 / 4,096 / 12,288 / 16,384 on (i) `pp4096` and (ii) one 12K prompt beside three
  decoders; record pp t/s, TTFT, resident ITL p99/max-gap.
- Acceptance: report both directions (ITL gain and prefill cost) and the chosen serving default;
  output bits are documented identical across chunks for Qwen4Exp
  ([`model_instance.cpp`](../../src/runtime/engine/model_instance.cpp#L296-L304)).


---

## 8. Next campaign — CU1 mixed prefill + decode batching (design, not started)

**Why this is the next substantive item.** After QW1 the worst-case resident gap is one prefill call:
3.30 s at the served 12,288-token chunk (share 0.5 + chunk 4,096 reaches 1.28 s at −8 % prefill, §4.2),
while DGPP reports 1.01–1.08 ms/token with true mixed execution. Every other remaining Quick Win was
measured out (§7): QW2 ≤0.5 %, QW4 ~0.1 %. No kernel-level lever remains on plain decode (93 % of the
bandwidth roofline, §4.1).

**Design space.**

- **A. Heterogeneous row packing (DGPP's mechanism).** One execution unit holds up to D decode rows
  (1 query token each over their KV history) and up to P prefill tokens (chunked causal attention, KV
  append per layer). Trunk GEMMs, MoE routing and the LM head batch over all rows unchanged; attention
  and GDN must branch per row kind. Graphs keyed by (D, P bucket). This is the design that removes both
  the gap bound and the separate weight pass.
- **B. Layer-sliced overlap on two streams.** Keep the current per-kind kernels but run a prefill's
  layers on one stream beside a decode round on another, double-buffering the io image and workspace
  arena and coordinating the expert/L2 phase. Avoids heterogeneous kernels but still needs a second
  copy of the large per-call state, and the two bandwidth-bound streams would contend for the same
  ~247 GB/s.
- **C. Current time-slicing (implemented: QW1).** No new kernels; gap bounded by the call width.

Recommendation: A, staged, with C as the shipped fallback.

**Staged plan (each stage lands only with its own evidence).**

| Stage | Work | Files / owners | Exit criterion |
|---|---|---|---|
| 0 | Spike: one mixed attention layer (QSA decode rows + prefill chunk) and one GDN mixed step, op-level | `src/ops/softmax_attention`, `src/ops/linear_attention`; oracle tests | Mixed kernel within 5 % of the sum of separate kernels at D=1..4, P=512..2048; bit-identical per row on the exact route |
| 1 | Forward plumbing: `ExecutionUnit` mixed kind, per-row kind masks, KV append and GDN state transitions per kind | `src/models/qwen4_exp/program`, `execution`; `docs/maintainer/engine-architecture.md` | model-level oracle: a mixed unit's per-row tokens equal the separate prefill/decode units on the exact route |
| 2 | Scheduler + permits: form a mixed unit when a prefill chunk and a decode batch are both ready; commit split per row kind; preemption paths refuse to split a mixed unit | `src/runtime/engine` (scheduler, engine_core, permits) | A/B: resident max gap ≤250 ms during a 22 k-token prefill at c=4; prefill throughput within 1 % of today |
| 3 | Graph families keyed by (D, P bucket) and startup budget; mixed rounds capture only for qualified kernels | `graph_set.cpp`, program graph profiles | No startup graph-memory failures; first-token latency unchanged |
| 4 | Qualification + E2E: exact route stays unmixed (request-invariant bits preserved bit-for-bit), fast-path configurations only; `run_kv_matrix_bench.sh` A/B | `docs/maintainer/model-quality.md` fast-path registry, benches | Resident ITL p99/max-gap, TTFT of the incoming request, decode aggregate and prefill t/s reported against QW1; acceptance and `--reproducible` parity unchanged |

**Risks.** Heterogeneous attention/GDN kernels are the hard part; graphs multiply by (D, P) and must
stay inside the startup budget; expert-union bytes grow with rows × columns (the §4.3 curve measured
7.4 ms per independent verify column); a mixed unit changes the scheduling unit for preemption, Replay
and prefix-cache taps. Cost estimate: L–XL, a dedicated campaign; not a one-session change.

### Preferred scoped CU1 step — layer-stepped prefill (CU1b), measured feasibility

An `nsys` trace of a measured `pp4096+tg1` repetition (2,377 kernels, 1.3295 s GPU) gives the missing
number: one prefill layer of a 4,096-token call is **27.7 ms** of GPU work (≈ **83 ms** at the served
12,288-token chunk), and the host enqueue of the whole call is ~17 ms (2,377 launches, median 5–9 µs
each), i.e. ~1.2 % of GPU time and overlapped. That makes a cheaper scoped variant of CU1 possible
without heterogeneous kernels:

**Run the prefill as layer steps and let the existing `decode_share` interleave decode rounds between
steps.** With `P` layers per step, the resident worst-case gap becomes `P × 83 ms` plus the share
window instead of a whole prefill call (3.30 s today at chunk 12,288), while the chunk keeps its
12,288-column weight amortization; the measured per-layer cost says the added per-step sync bubble is
1–2 % of prefill, far below the −8 % of shrinking the chunk (§4.2). The knob trades ITL against
prefill completion the same way `decode_share` does, per step instead of per call.

Identified requirements (from the code, not yet implemented):

1. **Persistent residual across Program calls**: `Forward::run` allocates its residual from the
   per-call workspace (`work_.reset()` in `begin_call`), so a stepped call needs a Program-owned
   residual `[W, T]` (≈63 MiB at 12,288 bf16) and a stepped Forward API
   (`begin_chunk_into`, `prepare_step`, `run_layer_range`, `finish_chunk`) that disables the
   cross-layer `pre_norm` pipelining (which owns a workspace buffer across layers).
2. **Private per-chunk io**: decode rounds reuse `io_device_`, so the chunk's staged batch must be
   rebased into a private slot exactly as the expert-walk path does with `walk_host_`/`walk_area`
   (`prefill_walk.cpp: rebase`). The walk path is the template, but it currently starts only with
   `expert_stream_` and residency frames; the stepped device-expert path must not create them.
3. **Engine continuation**: the walk path already returns `processed_prompt_tokens = 0,
   complete = false` per layer step, and the Engine already treats that as a non-committing prefill
   unit with decode share between units; no scheduler change is expected, but pause/cancel mid-chunk
   must be treated as an abort (partial KV is private and Replay recomputes it).
4. **Phase switches**: `reset_l2_persist_for_prefill` per step plus the decode persist window per
   interleaved round; measured switch cost is ~9–11 µs, so ≤1 ms per 12,288 chunk.
5. **Taps/vision/MTP chunk staging** stay at the chunk boundary (one chunk = one full call's staging),
   so prefix taps and MTP cells are unchanged.

Stages: (1) stepped Forward API + Program single-chunk stepped prefill behind a temporary A/B switch,
bit-identical outputs against the current call on the exact route;

**Stage-1 evidence, verified on the HC4 artifact (2026-11-23).** `test_forward_real.cpp` gained a
`TOKENS --layer-steps K` mode that runs the same prefill twice on separate state/KV harnesses, once as
one `Forward::run` and once as K-layer steps with a device synchronize and a workspace reset
(`begin_call`) at every boundary, and compares the logits bit for bit. Results on the GB10 artifact:

| Case | Layers/step | Logits differing | Top-1 | Warm time |
|---|---|---|---|---|
| 64 tokens | 1 | 0 | equal | — |
| 64 tokens | 4 | 0 | equal | — |
| 256 tokens | 8 | 0 | equal | — |
| 512 tokens | 4 | 0 | equal | whole call 422.9 ms vs 430.7 ms stepped (**+1.8 %** at 12 boundaries) |

The Forward composition needs **no new API**: `begin_call` + `embed` into a caller-owned residual +
`layer` per layer + `finish` already reproduce `run()` bit for bit when the cross-layer `pre_norm`
pipelining is skipped (the same composition the streamed-expert path uses). The +1.8 % matches the
predicted 1–2 % step-boundary cost. What remains for the product path is Program-side state only:
persistent residual, the per-chunk private io copy, the continuation across `advance_prefill` calls,
and the option/A-B switch.

**Stage-2 prerequisite (2026-11-23):** `forward_call` was split into `prepare_forward(call, base, ...)`
(fills a `PreparedCall`: batch, PLE gather, screened-compact buffers, logits tensor, consuming
`next_waits_`) and the launch, without behaviour change. A stepped path can therefore prepare once
against a private io copy and keep the batch and its borrowed buffers alive across `advance_prefill`
calls. Remaining: persistent residual + private io allocation, the Program step state machine, and the
`INFERNIX_TMP_LAYER_STEP_PREFILL` A/B switch.

**Stage-2a landed and verified (2026-11-23).** Behind `INFERNIX_TMP_LAYER_STEP_PREFILL=layers` (unset:
unchanged), a supported prefill call now runs through the step plumbing: the staged io is uploaded into
a Program-owned private copy (so an interleaved decode round cannot overwrite it), a shared residual
lives beside it, the Forward batch is assembled against the private copy with `prepare_forward`, the
MTP chunk's device tensors are rebased, and the call runs through
`begin_call → embed → layer → finish`. Verified on the HC4 artifact, same greedy requests, whole call
vs step path: **identical 96-token outputs and usage**, with and without MTP (acceptance 75/80 and
ngram 9/10 identical); TTFT 167 vs 169 ms (plain) and 166 vs 160 ms (MTP). A steps value below the
layer count is explicitly left on the whole call for now. Remaining: the partial-step path (K < layers)
with `advance_prefill` continuation and the ITL/prefill/TTFT A/B.

**Stage-2b implemented, partial path gated off (2026-11-23).** The step state machine now exists
(`step_start` / `step_advance`, private io copy, shared residual, prepared batch held across calls,
`complete_prefill_call` shared with the whole-call path, abandon rewinds the consumed call cursor).
A null dereference at a completed call's next step was found with a gdb backtrace and fixed. Measured
on the 22k-prompt A/B: the resident stream's maximum gap fell from **3.45 s to 0.66 s** (−81 %) with
the new-request TTFT unchanged (7.2–8.4 s across runs). However the partial path is **not enabled**:
one reproducible-route A/B showed the resident stream's greedy output diverge (it emitted a stop token
after 117 of 700 tokens), so a shared-state bug remains. A separate finding from the same session keeps
the picture honest: that A/B also produced **different resident outputs run-to-run on the fast-path
route with identical code** (`d2bb7e45…` vs `3cd3436d…` for the baseline arm), which the fast-path
contract allows but means only the reproducible route can judge correctness. Suspects, in order:
(1) intermediate `Forward::finish` of a stepped call writes Program-shared head/compact buffers while
the resident lane's decode rounds run between steps; (2) mapped-cache PLE pins are unpinned by those
decode rounds between steps, so later prefill layers would gather rows from a repopulated host cache;
(3) workspace-arena reuse across steps versus the resident lane's captured decode graphs. Next
debugging: force the stepped call's PLE rows into its private io (`allow_mapped_cache=false`), then
rerun the reproducible A/B several times; if still divergent, hash KV/GDN state per layer between the
stepped and whole-call runs to localise the write. Partial steps stay off until that passes.

**Debug round 2 (2026-11-23): the PLE hypothesis is refuted, the race is real.** The stepped call now
stages its n-gram rows with `allow_mapped_cache=false` and uploads them into its private io (no
dependency on the mapped-cache pins that decode rounds unpin), yet the reproducible-route A/B still
diverges. New evidence from four arms on that route: the baseline is **deterministic across runs**
(`09d4bd79…` twice) while the stepped arms differ **from the baseline and from each other**
(`0acc06bb…` vs `d1f8679f…`, 419 vs 423 chars), so the failure is a timing-dependent shared-state race,
not a deterministic numerical difference. The resident stream stops early (~420 of 1,109 characters)
during the stepped prefill. Remaining suspects: the intermediate call's `Forward::finish` writing
Program-shared head/compact/MTP buffers that the resident lane's decode reads, and the workspace arena
being reset by each step while the resident lane's captured decode graph still references it. Next:
(1) test the stepped path with the long prompt alone (no resident lane) to separate a self-contained
bug from a cross-lane race; (2) pass `logits = nullptr` for non-final calls so intermediate steps write
no head/compact buffers at all; (3) if still racy, compare per-layer KV/GDN state hashes between stepped
and whole-call runs of the same request. `INFERNIX_TMP_LAYER_STEP_PARTIAL=1` (with
`..._PREFILL=<layers>`) is the debug-only arm; it must not be enabled in a serving configuration.

**Debug round 3 (2026-11-23): self-contained stepping is correct; the race is cross-lane.** With the
stepped path on a *single* request (reproducible route, no resident decoder) the one-chunk and
two-chunk prompts both deliver the identical full message between the whole call and 8-layer steps:
reasoning 245/245 and 238/238 characters, same usage; prefill time −1.5 %/−6.4 % (TTFT 2.3→2.4 s,
4.8→4.9 s). So the step decomposition itself is correct and deterministic. It is the interaction with a
concurrent decoding lane that breaks: after also skipping the head projection on intermediate calls
(`logits = nullptr`; shared-logit writes removed), the four-arm reproducible A/B still gives a
deterministic baseline (`09d4bd79…` twice) against two stepped arms that differ from it and from each
other (`5ed66a36…`, `b871c1b8…`, 429 vs 409 chars). Remaining candidates are cross-lane shared state
that a single-request run cannot exercise: the shared workspace arena and captured decode graphs, the
paged-KV/execution-table writes, and the prefix/state-image copies performed at a call boundary while
the other lane decodes. Next step would be a `compute-sanitizer` memcheck of a short two-lane scenario
(model load cost makes this a dedicated run) before any further code change.

**Debug round 4 (2026-11-23): sanitizer found no illegal access; CUDA graphs are not the cause.**
`compute-sanitizer --tool memcheck` on the short two-lane stepped scenario is blocked with CUDA graphs
enabled: it trips the intentional `trap` in `wait_pinned_word_kernel` (the kernel's 1 s pinned-gate
timeout under instrumented/serialized execution; a tool-timing incompatibility, not the race). With
`--no-cuda-graph` the sanitized load and both requests complete with **0 memcheck errors** (no
out-of-bounds, no uninitialized device reads). The race, however, persists without graphs: reproducible
A/B with eager decode gives a deterministic baseline (`09d4bd79…`) against stepped arms that differ
from it and from each other (`20259cba…` 365 chars vs `db1322f9…` 361 chars). So the defect is a
**logical cross-lane reuse** rather than an illegal access, and the captured decode graphs are
exonerated. Next: review the engine boundary for partial prefill units (KV reclaim/shrink and permit
settlement at the extra boundaries, prefix/state-image copies, shared Program buffers); making the
sanitizer usable with graphs would need `direct_ple` (no pinned gate) or a debug-only gate-timeout
override.

**Debug round 5 (2026-11-23): the prefix cache is exonerated, and the stepped arms are partly
repeatable.** With `--no-prefix-reuse` the reproducible A/B still fails the same way (baseline
`09d4bd79…`; stepped arms differing from it and from each other), so the prefix/state-image copies at
call boundaries are not the culprit. The same arm reproduced its earlier output exactly
(`5ed66a36…` twice), while the other arm varies (`b871c1b8…`/`d1f8679f…`), which is consistent with a
timing-dependent reuse of *shared device buffers* rather than a random memory corruption. Remaining
suspects: the shared Program workspace/`io_host_` staging across the extra engine boundaries, KV
reclaim/shrink and permit settlement at partial units, and the adaptive expert/L2 targets applied at
each chunk end. Next: hash the resident lane's KV pages and GDN state per round between a whole-call
and a stepped run (instrumented temporary switch), which turns the black-box A/B into a first-diverging
buffer.

**Debug round 6 (2026-11-23): the race is fixed and the feature now delivers its measured win.**
Three defects, all in the stepped call's cross-round state:
1. the batch's **host state slot** (`ForwardBatch::host_slots`) pointed at `host_lanes_`, which other
   lanes' staging rewrites between steps; the prefill GDN path reads `host_slots[0]` host-side to pick
   the recurrent slot, so later steps of a stepped call touched another lane's GDN state. The step
   state now pins the batch's host slot/row to its own lane for the call's lifetime (`StepCall::
   host_slot`). This alone turned a pre-fix truncation (resident stream 429 vs 1,109 chars, arms
   differing from each other) into deterministic arms of 1,105 chars;
2. partial units reported **zero execution timing**, so the Engine's decode-share accounting saw no
   prefill time and never yielded between steps; each step now reports its own wall time (`step_started`)
   and the completing call reports only its final step, so the share engages at every step boundary;
3. stepped calls were rejected when `next_waits_` was non-empty (the prefix-cache copy-in events of the
   call after a tap), so a long prompt's last call fell back to the whole call and starved the
   decoding lanes for its full duration (~3.5 s). `prepare_forward` already hands those waits to the
   batch and each layer waits for its own event, so the restriction was removed.

Verified A/B (`--reproducible`, 22,063-token prompt beside a 700-token resident decoder, 4 arms):

| Arm | resident max gap | resident output | SHA |
|---|---|---|---|
| baseline (no switch) x2 | 4,212 / 4,233 ms | 1,109 chars | `09d4bd79…` |
| 8-layer steps x2 | **754 / 744 ms** | 1,109 chars | `09d4bd79…` |

Resident output is **bit-identical to the baseline and deterministic across runs**, the resident max
gap is down **82 %**, and the new-request TTFT is not worse (9.06/8.98 s vs 9.75/9.80 s in these runs).
Separately observed and outside CU1b: the reproducible route's resident output already changes with
`--decode-share` alone (share 0: `bdf14e9f…` 980 chars vs share 0.5: `09d4bd79…` 1,109 chars), i.e. the
route is not request-invariant across that scheduling change in this build; that is a pre-existing
engine defect to investigate separately, not introduced by the stepped path. Promotion of the partial
path (5-run reproducible A/B, prefill/TTFT cost, serving option and temporary-switch removal) remains.

**Promotion round (2026-11-23): opt-in option landed, default stays 0.** The temporary switches are
gone: `EngineOptions::prefill_layer_steps` (ProgramOptions field, `infernix-serve
--prefill-layer-steps N`, default 0) is the only knob, with serve-option tests. Verification:
5-run reproducible mixed A/B → baseline gap 4,181–4,222 ms vs stepped **752–782 ms** (−82 %), same
resident SHA `09d4bd79…` in the first five-run set; new-request TTFT 9.0 s vs 9.7 s. Lone-request cost
(5,452-token prompt, 3 reps each): prefill 2.74–2.82 → 2.32–2.38 k tok/s (**−14…−16 %**), TTFT
+0.1 s. A second five-run set reproduced the stepped SHA 4/5 times (one run matched the pre-fix
`66a92a9f…` pattern when its interleaving pattern differed). That residual is **not yet explained**, and the earlier suspicion that the route is already
scheduling-dependent did not hold up: a dedicated probe (resident 700-token greedy request, same
prompt/seed) gives the **same** resident SHA alone, beside the 22k neighbour, and with
`--decode-share 0`, `0.5` and `1`, and the same streamed text with and without `--prefill-layer-steps 8`.
A rerun of the five-run probe reproduced the anomaly once (`66a92a9f…`, 1,105 chars) in the run whose
newcomer TTFT was 8.51 s instead of the usual 9.0 s, i.e. a different interleaving pattern. The
divergence is therefore real but rare and schedule-correlated, not understood; until it is explained
`--prefill-layer-steps` stays **opt-in (default 0)**, keeping every existing route and cost unchanged.
Next: rerun the probe with `--log-level debug` until it diverges and compare the step/scheduling trace
of the diverging run with a normal one (e.g. did every call take the stepped path, how many yields per
chunk), then capture the resident's full text to locate the first differing token.

**Round-2 investigation (2026-11-23): the residual divergence is captured, still unexplained.** A
diverging stepped run was captured under `--log-level debug` (2nd of 8 attempts at normal settings; the
rate rises under logging). The good and the diverging run have **identical step traces** (6 step
starts, 25 advances, 1 abandon) and comparable gaps (757 vs 789 ms), and the resident text diverges at
**character 504 of the reasoning** with the same prefix and a different continuation, so this is not a
fallback or scheduling-pattern difference. Isolating the prefix-cache publication: skipping it for
stepped calls produced one 8/8-clean set, but the shipped policy then diverged on its first run (and the
restored-publication build diverges again within a 2-run check), so publication is not a sufficient
cause and the experiment was reverted (it would have cost all prefix reuse on stepped prompts). The
outlier trajectories seen are `66a92a9f…` (1,105 chars) and `f9f2da3f…` (1,261). `--prefill-layer-steps`
therefore stays **opt-in with default 0**; next: per-round hashing of the resident lane's KV pages and
GDN state (a repro is now ~1/2–1/5 per eight-run loop) to find the first buffer that diverges.
 (2) expose the step granularity as
an Engine option and a serve flag, with the measured ITL/prefill/TTFT A/B; (3) only if it wins, make it
the default for `max_concurrency > 1`. Cost estimate: **M–L** (one to two focused sessions), much
smaller than full heterogeneous-row CU1 and additive to QW1.
