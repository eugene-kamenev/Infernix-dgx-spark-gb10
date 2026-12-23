# DSpine2 and Muse Glimmer optimization plan (NSYS-driven)

Date: 2026-12-21. Target: NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 128 GiB unified LPDDR5X).
Build used for the traces: `v1.0.0-318-gb7a70514f-dirty`. PR #32 head `2955531ae` integrated in the
working tree (NemoChonk xgrammar/V15 changes; Muse split fallback and `prefill-chunk = 512` kept).

This plan is based on llama-benchy 0.4.0 measurements and NVIDIA Nsight Systems 2025.3.2 traces.
The NSYS reports are under `profiles/nsys/20261221-*` (the profiles tree is gitignored).

## Closure (2026-12-22)

This task list is closed for the port window merged into `main` at `b9a6f80d9`
(`port/muse-tree`, including upstream `0bf675de5` and `f27dca9d4` plus GB10 adaptations).
Status at closure:

- **M1 — closed (implementation); qualification gap remains:** static A4 for the two calibrated
  MLP shapes and the A4 oracle are in; the official A4 quality reference is still absent.
- **M2 — closed (implementation + GB10 A/B); qualification gaps remain:** fused MLP is in and
  measured ~+11–12% prefill; fused-vs-split bit identity is not signed. `--lossless` was re-run
  on 2026-12-22 (text-only Muse, BF16 KV, no speculation, two runs with identical generated
  text) but the official A4 quality reference is still absent.
- **M3 — closed, no change adopted:** the schedule sweep found no ≥5–10% gain.
- **M4 — closed:** NVTX ranges are in; the serve/NSYS CUPTI-capture limitation is documented.
- **M5 — done:** the CLI accepts `--top-k 64` and the Engine applies the model's resolved limit.
- **D1 — deferred:** the interim fixed-width-4 policy is kept; the full upstream multi-row cost
  model was not ported.
- **D2 — deferred:** the partial proposal-width/retune work is kept; the remaining proposal-cost
  experiments are not part of this closure.
- **D3 — deferred:** GB10 tail gates were not recalibrated; the current gates are kept.
- **D4 — done:** DFlash2-IncoAI is the default drafter, DSpine2 remains opt-in.

Residual qualification gaps and the cleanup/regression record are in
`docs/gb10/20261222-changelog.md` §6. No item above is left in an actively running state; the
deferred items remain recorded in this file for the next optimization campaign.
Post-closure evaluation (2026-12-22):
- D1: an adaptive DSpine2 multi-row width prototype based on `rows_cost` (0.31 proposal surcharge,
  no DFlash2 priors, measured cycles) was tested on Qwen4 at c4 and showed no gain (decode 1.0025,
  noise 1.0061); it was reverted and fixed width 4 retained.
- D2: pass-1 candidate count 64 vs 128 was tested on Qwen4 at c4 and showed no gain (decode 0.9991,
  noise 0.9913); 128 remains the default. Remaining proposal-cost work is still open.
  A second screen with the production-like `--lm-head-draft --ngram-draft-tokens 63` flags at c4
  also showed no gain for 64 candidates: decode pooled ratio 1.0059 (noise 1.0055), prefill 1.0043
  (noise 1.0022), 3-block ABBA. The pass-1 candidate reduction is rejected.
- D3: the `INFERNIX_DSPINE_TAIL_GATES` dangling-span bug was fixed (`647a605bb`); gate variants and
  the 0.008 step-cost arm showed no resolved gain over default `{3,4}`, 0.7, 0.0145 in GB10 ABBA
  screens; defaults remain and the replay-corpus refit is still open.
- The remaining upstream ports (`0036b4cbb`, `c265dd58a`, `41315ffd6`, `986a0cd2d`) are blocked in
  this tree by their upstream dependency chain (Qwen3.5/Qwen4/Mistral5/QSA/KV changes absent
  locally); repeated cherry-picks produce >100 conflicts and no safe partial port has been kept.
Muse qualification (2026-12-22):
- Test registration: `tests/models/muse_glimmer/tests.cmake` is now included by
  `tests/CMakeLists.txt` (26 active tests after excluding the unwired encoded-video reference test).
  Without real-artifact environment: 17 passed, 9 skipped, 0 failed. With the real Muse target and
  vision artifacts, `text_forward_real`, `vision_tower_real` and `lossless_real` passed; the
  remaining skips require the pinned separate DFLASH2/release metadata or platform guards.
- Tree-drafting end-to-end A/B (real Muse Glimmer 1.5 NVFP4, INT8 KV, chunk 512, DFlash2 auto,
  2048+64 tokens, 6-block ABBA): c1 tree-auto pooled decode ratio 1.0354 vs tree-off (6/6 pairs,
  p=0.0312 raw, Holm 0.0625), acceptance 12.09% vs 11.84%, acceptance length 3.45 vs 3.32, rounds
  18.33 vs 19.0, prefill 0.9997; c4 decode 1.0045 (noise 1.0073), prefill 0.9966, acceptance 23.92%
  vs 25.20%. Prefill is unchanged; the c1 decode gain is positive but not Holm-significant.
- Official A4 reference: absent. The pinned campaign needs the official NVFP4 checkpoint
  (17,401,429,896 B) and BF16 checkpoint (59,553,432,752 B) plus pinned vLLM/Transformers
  checkouts; none are present, and torch/transformers/vllm are not installed. The local
  `test_text_forward_real` passes against the available BF16 top-16 fixture, but the official
  NVFP4/vLLM A4 reference and campaign proof are unavailable, so the quality gate remains unsigned.
- M4: reproduced the serve NSYS limitation on the real Muse artifact: NVTX events are captured
  (665-681) but no CUPTI CUDA kernels (`cuda_gpu_kern_sum` skipped), even with direct launch and
  graceful shutdown. Accepted formally as a serve/NSYS limitation; CLI NSYS remains the kernel
  attribution tool.
- `0036b4cbb` was not ported: it is downstream of the unported 41315/986a chain and the earlier
  cherry-pick already produced 49 conflicts. Not measured on GB10.

## Evidence summary

### Muse Glimmer prefill — NSYS (`infernix` CLI, chunk 512, 2,370-token prompt)

The server `infernix-serve` process produced NVTX ranges but no CUPTI CUDA activity in our NSYS
runs (also with `--no-cuda-graph`); the CLI process captured CUDA normally. The CLI trace therefore
supplies the kernel breakdown. It runs the same public Engine prefill route.

`infernix:prefill` GPU projection: **2.270 s** over 5 chunks (average 454 ms/chunk; TTFT 2.3 s).
Kernel attribution inside the prefill NVTX ranges (2,254 ms accounted):

| Kernel | Time (ms) | Share |
|---|---:|---:|
| `nvfp4_a16_mma_kernel` — five instantiations (linear projections) | 1,961.8 | **87.0%** |
| `swiglu_kernel` (split MLP path) | 64.8 | 2.9% |
| `post_residual_next` | 51.0 | 2.3% |
| `qkv_rows_kernel` (both specializations) | 63.6 | 2.8% |
| `attention_kernel` (both specializations) | 66.6 | 3.0% |
| remainder (small ops, copies, sampling) | ~47 | 2.1% |

Critical finding: **there is no `nvfp4_a4*` kernel in the whole Muse trace**. On this branch
`src/ops/linear/nvfp4/shapes/muse_glimmer.cu` registers six Muse shapes through
`MuseGlimmerNvfp4Shape`, whose `uses_a4` returns `false` and whose A4 launch pointer is `nullptr`.
The split MLP path calls `ops::linear(..., Policy::AllowA4)` but the dispatcher falls back to
**A16 (BF16 activations)** for every one of those shapes. Upstream commit `2b65fa6ea` instead ships
dedicated shape files (`n39936_k6656.cu`, `n6656_k19968.cu`, `n6656_k33280.cu`, `n8704_k6656.cu`,
`n6656_k4096.cu`, `n8960_k1536.cu`) with A4 launches, and the fused
`rounded_mlp_fused_nvfp4` op uses the calibrated static A4 quantizer
(`nvfp4_static_a4.h`). Consequences:

1. The current split fallback is **not the model's calibrated A4 arithmetic**; it changes the bits
   for prompt-width calls (short calls already took this path before the fallback, but now every
   width does). A model-quality check is required for the A16 route.
2. The largest prefill lever is not chunk/attention tuning: it is porting the upstream A4 Muse
   shapes and the fused MLP op, then tuning the A4 TMA schedules for 48 SMs.

Chunk A/B (llama-benchy, T=1, 2 runs, prefill tok/s at c1 / c2 / c4):

| `prefill-chunk` | c1 | c2 | c4 |
|---:|---:|---:|---:|
| 128 (old cap) | 770 | 787 | 791 |
| **512 (current)** | **1,043** | **951** | **958** |
| 1024 | 937 | 968 | 969 |
| 2048 | 889 | 915 | 927 |

512 is the current default (+21–35% over 128). Re-run this sweep after the A4/fused port.

Incidental finding: the CLI `infernix` with the Muse recipe rejects the model's default
`top_k = 64` (`resolved top_k must be in [0,20]`); `--top-k 20` works. The server path accepts 64
for Muse. The CLI should use the same Muse sampling limit.

### DSpine2 decode — NSYS (`infernix-serve`, no CUDA graphs, ngram off, greedy, 1,977-token prompt)

With CUDA graphs the `infernix:dflash.proposal` NVTX range fires only during graph capture
(8 instances), so it does not attribute steady-state proposal time. The `--no-cuda-graph` trace
gives per-round attribution:

| Metric | DSpine2 | DFlash2-IncoAI |
|---|---:|---:|
| `infernix:dflash.proposal` instances | 82 | 70 |
| Proposal GPU projection total | 601.2 ms | 222.7 ms |
| Proposal GPU per instance (avg / median / max) | **7.33 / 6.98 / 11.67 ms** | **3.18 / 3.12 / 6.60 ms** |
| Proposal CPU range per instance | 1.68 ms | 0.53 ms |
| Decode GPU projection total / instances | 4.705 s / 82 | 3.929 s / 72 |
| Proposal share of decode GPU time | **12.8%** | **5.7%** |

The DSpine2 proposal costs ~2.3x DFlash2's per round on GB10 in this trace and is GPU-bound, not
host-bound. Top kernels inside the DSpine2 proposal NVTX ranges (GPU time, 82 rounds):

| Kernel family | Time (ms) |
|---|---:|
| `q8_a16_mma_kernel` instantiations | ~100 + ~11 + smaller |
| `screen_kernel_gmem_x<2048,...>` | 44.9 |
| `nvfp4_a16_sliced_k_mma_kernel` instantiations | 33.1 + 26.7 + 19.5 + smaller |
| `qsa_split_kernel` | 30.3 |
| `gdn_read_kernel` | 20.7 |
| `row_dots_kernel` / `qsa_combine_kernel` | 12.0 / 11.6 |
| `bridge_embed_partial_kernel` | 9.9 |

The proposal's linear projections (Q8/NVFP4 MMA for the five DSpine layers and bridge) and the
screen/QSA/GDN readers dominate; the tail-only kernels are smaller. In the same no-graph setup the
single request measured DSpine2 104.7 tok/s (87/178 accepted, 15 tree rounds) and DFlash2 96.7 tok/s
(78/151 accepted, 26 tree rounds); this is one request each and not an A/B.

Llama-benchy context (T=1, full preset bundle, 2 runs, 2026-12-21):
DSpine2 c1 6,892 pp / 127.9 tg, c2 7,044 / 158.2, c4 7,002 / 207.5, c8 7,139 / 247.0;
DFlash2-IncoAI c1 6,912 / 120.1, c2 7,007 / 196.1, c4 6,894 / 226.2, c8 7,033 / 272.8.
DSpine2 wins c1; DFlash2-IncoAI wins c2/c4/c8. Acceptance is comparable, so the deficit is round
cost/policy, not draft quality.

DSpine2 multi-row policy evidence (2026-12-21, later runs):

- `INFERNIX_TMP_DFLASH2_ROWS` A/B at c4/c8 (T=1, 2 runs, tg): rows 8 = 193.3 / 253.3; rows 4 =
  210.8 / 213.9; rows 3 = 159.0 / 219.6; rows 2 = 160.8 / 209.2. The upstream DSpine2 `rows <= 3`
  policy did not transfer to this GB10 FastQ artifact: rows 8 was best at c8 (rows 4 at c4).
- Fixed `--draft-tokens` sweep at c4/c8 (T=1, 2 runs, tg): auto 207.6 / 253.6; K=1 167.0 / 218.2;
  K=2 205.8 / 270.7; K=4 216.8 / 274.7; K=7 189.3 / 235.6. **Fixed width 4 was best at both**.
- NSYS (no graphs, ngram off) at concurrency: DSpine2 proposal GPU per instance 7.33 ms (c1),
  **10.45 ms** (median 10.27, 159 instances, 17.4% of decode GPU) at c4 and **12.34 ms** (median
  14.36, 180 instances, 16.2%) at c8. The proposal cost scales with rows. Caveat: at c4/c8 the NVTX
  attribution overlaps concurrent prefills (for example `embed_gather_dense_kernel` outliers also
  occur inside `infernix:prefill`), so the c4/c8 kernel-family split is not clean; use a decode-only
  steady window for exact attribution.
- **Implemented interim policy**: `kDSpineMultiRowWidth = INFERNIX_DSPINE_MULTIROW_WIDTH` (default
  4) fixes the shared multi-row width for DSpine2 with `--draft-tokens auto` (capped by the available
  drafts) and caps `pair_k` to it; `0` restores the D-Cut policy. 3-pair interleaved A/B (T=1, runs
  2, c1/c2/c4/c8, tg): fixed width 4 = **122.4 / 159.3 / 221.3 / 291.5** (pp 7,223 / 7,231 / 7,278 /
  7,309); D-Cut = **114.1 / 163.5 / 214.5 / 266.7** (pp 7,152 / 7,297 / 7,257 / 7,310). That is
  **+3.2% at c4 and +9.3% at c8**, c2 within noise, c1 unaffected by the policy.
- **Implemented proposal width cap**: `kDSpineMultiRowProposalCap = INFERNIX_DSPINE_MULTIROW_PROPOSAL_CAP`
  (default on) caps the multi-row DSpine auto proposal's own drafts to `kDSpineMultiRowWidth` (4) in
  `dflash2_proposal_call`/`dflash2_propose`; `dflash2_verify_planes` uses the capped proposal stride,
  so tail steps 4..6 and the candidate/q verify copy are no longer spent. Cap on vs off (width 4 in
  both, 3-pair interleaved, T=1, runs 2, c2/c4/c8, tg): c2 146.4 vs 147.3 (equal); c4 226.6 vs
  216.9 (mixed pairs, one A outlier); c8 279.7 vs 271.3 (2/3 pairs). Two concurrent greedy requests
  with the full recipe produced identical content with the cap on and off.
- **Final combined A/B**: DSpine2 fixed-width-4 policy (opt-in via `QWEN4_SPEC=dspine`) vs old
  D-Cut, c4/c8, 3-pair interleaved (T=1, runs 2): fixed width = c4 **224.7 tg** (7,019 pp), c8
  **273.3 tg** (6,989 pp); old D-Cut = c4 209.5 tg (7,043 pp), c8 250.0 tg (6,999 pp) — **+7.3%
  at c4 and +9.3% at c8**, fixed width wins every pair.

Official Tencent card and GB10 validation (2026-12-21, later runs):

- The local drafter is converted from
  [`tencent/Qwen4-35B-A3B-DSpine2-b8`](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8)
  (artifact provenance) and carries its `block_size = 8` / `num_proposals = 7` configuration.
  Tencent's card reports **mean accepted length 4.02 overall and 5.12 at 64K–128K**, against
  DFlash2 (incoai) 3.14 and DFlash2 (RadixArk) 3.07 (temperature 0.6, top-p 0.95, top-k 20).
- On GB10 at that sampling (llama-benchy book prompts ~2,048 tokens, c1, tg 128, n-gram off), our
  DSpine2 with the full block (`--draft-tokens 7`) measured **3.93 accepted tokens/step** including
  the bonus token (4 requests, 43.3% draft acceptance), close to the card's 4.02. With the
  throughput-oriented `auto` width and gates the same run measured ~2.84: those verify fewer drafts,
  a speed/acceptance tradeoff, not lower draft quality.
- At the same sampling, `auto` DSpine2 vs DFlash2-IncoAI throughput was c1 122.4 vs 128.0, c2
  152.5 vs 162.1, c4 221.5 vs 243.6 tg; at 32K depth c1 121.0 vs 116.9, c2 134.4 vs 180.3 (one
  two-run bench each, n-gram on). DFlash2 keeps a throughput edge at some concurrency on these
  synthetic book prompts; that does not contradict the card's accepted-length claim.
- Quality mode is available through the preset:
  `QWEN4_DRAFT_TOKENS=7 QWEN4_NGRAM_DRAFT_TOKENS=0 ./presets/qwen4-35b-a3b.sh`. Our route uses the
  NVFP4 drafter and 128 pass-1 candidates (the screened-head ceiling is 256), not the official BF16
  checkpoint's 1,024 candidates; a candidate-count or BF16 comparison remains open.

Kernel route tuning (D2, 2026-12-21):

- `infernix_nvfp4_route_sweep` (32 MiB flush, warmup 2, repeat 5) on the DSpine NVFP4 shapes at the
  columns a proposal uses (7·B, and 10·B for `[10496,2048]`) found the shipped ladders far from the
  best routes. Production → best µs: `[2048,6144]` 36.1→34.2 (T=7), 42.5→37.3 (T=14), 55.8→39.5
  (T=21), 66.0→45.5 (T=28), 80.4→51.7 (T=35), 82.5→49.5 (T=42), 119.3→51.7 (T=49), 120.0→53.6
  (T=56); `[8192,2048]` 63.97→48.22 (T=28) and 115→55.8 (T=49); `[10496,2048]` 72.2→60.0 (T=20),
  121.4→70.5 (T=40), 113.3→84.5 (T=80); `[4224,2048]` 37.6→29.3 (T=28), 62.1→32.6 (T=49);
  `[2048,2048]` 27.0→19.3 (T=28), 45.8→19.7 (T=56).
- Implemented per-shape ladders in `src/ops/linear/nvfp4/shapes/dspine2.cu` for `[2048,6144]`,
  `[8192,2048]`, `[10496,2048]`, `[4224,2048]`, `[2048,2048]`, and the fused gate/up ladder
  `[12288,2048]` in `src/ops/dspine2/dspine2_linear.cu`. The fused SwiGlu epilogue only accepts
  sliced schedules with `RowTiles = 1` (not MMA, not `RowTiles > 1`); the old `<32,2,2>`/`<64,2,2>`
  tail measured 15–27% slower than the new `<48,4,1>`/`<64,2,1>` sliced forms at 35–56 tokens on the
  same shape.
- End-to-end A/B (two binaries from the same tree except these two route files; model + DSpine2,
  pp2048/tg128/d0, T=1, runs 2). Two pairs: baseline → tuned c1 125.1→110.7 (noisy), c2
  148.9→162.6 tg (**+9.2%**, both pairs), c4 228.4→232.7 (+1.9%, mixed), c8 275.0→283.6 (+3.1%,
  mixed). A dedicated five-pair c1 run measured 120.1→122.3 tg (+1.9%, mixed), so the two-pair c1
  drop was noise and there is no c1 regression.
- Verification: shape-targeted `infernix_ops_linear_test linear_nvfp4_a16 --shape <N> <K>` passes
  for all five retuned shapes; `infernix_dspine2_test` and `infernix_dspine2_linear_test` pass. The
  default greedy outputs can differ (fast-path/speculative route bits). Reproducible minimal-config
  output with two concurrent requests is unchanged vs the previous build; a single-vs-concurrent
  difference in that minimal spec-DSpine config exists in the baseline too (pre-existing).
- Official full-block A/B after the retune (fixed 7 drafts, n-gram off, T=0.6/top-p 0.95/top-k 20,
  c1, book prompts, two pairs of runs 2): baseline vs tuned accepted length 3.54 vs 3.53, tg
  97.7→104.9 and 120.9→124.8 (tuned faster in both pairs). The absolute accepted-length sample
  varies by prompt set (3.5–3.9 across runs); the route change did not move it.
- Causal block truncation **rejected after inspection**: `dspine2_norm_senders` and the QSP bridge
  read six proposal senders (steps 0..5) per lane, so the 7-proposal block is not a causal prefix
  (the QSA attention is causal, but the bridge mixes proposal information). Computing only the
  verified width would change the model mathematics; not an op-parameterization-only optimization.
  A future truncation would need a model/artifact change and revalidation.
- Candidate count 256 was implemented and tested: `ops::dspine2_pick` now dispatches K=256 to
  `pick_kernel<8>`, the DSpine2 pass-1 screen policy uses `rescored = candidates` (256 needs a
  screened head), and `INFERNIX_DSPINE_CANDIDATES` / preset `QWEN4_DSPINE_CANDIDATES` select
  64/128/256. The DSpine test now covers pick K=256. Official full-block A/B (3 pairs):
  accepted length **3.54 at 256 vs 3.26 at 128**, throughput 118.5 vs 106.5 tg (pair-level mixed);
  auto T=1 (2 pairs) c1 116.7→131.3, c2 167.7→168.6, c4 235.6→226.3, c8 278.2→276.6 tg. 256
  stays opt-in for quality mode; the default remains 128.
- QSA split size was tested: `kSplit = 128` (16 splits) vs 64 gave c1 116.6→124.6, c2 147.8→152.5,
  c4 214.5→214.9, c8 274.8→268.5 tg (2 pairs); c8 was worse in both pairs and there was no
  consistent win, so the code is back at `kSplit = 64`.
- Q8 bridge shapes were also swept (`infernix_q8_route_sweep`, tokens 6..48): at 17..48 columns
  the production MMA r32_t64 was 5–13% slower on `[8192,2048]` and 15–39% slower on `[2048,8192]`.
  `src/ops/linear/q8/shapes/dspine2_q8.cu` now uses r64_t32 (17..32) and r96_t96 (33..48) for the
  core head, and r16_t32_k128_a1 (17..48) for the core embedding; tokens 1..16 and >48 keep the
  previous routes. Q8 shape oracle tests pass. A/B (NVFP4-only vs +Q8 routes, 2 pairs, runs 2):
  c1 116.2→124.0 tg, c2 153.8→156.6, c4 222.4→221.7, c8 275.9→273.1; the c1/c2 gains are larger
  than the changed bridge bands and mix with the target's own Q8 shapes, so c4/c8 are the meaningful
  neutral result and the shape-level sweep is the direct evidence.

Direct DFlash2-IncoAI vs DSpine2 comparison (current binary, all route tuning, 2026-12-21):

- **Auto mode, T=1, n-gram on, pp2048/tg128/d0, runs 2** (production-like; DSpine2 uses the fixed
  multi-row width 4 and proposal cap; DFlash2 uses its own auto width):

| concurrency | DSpine2 | DFlash2-IncoAI |
|---:|---:|---:|
| c1 | 7,121 pp / 119.2 tg | 6,953 / **122.2** |
| c2 | 6,911 / 155.4 | 6,913 / **163.3** |
| c4 | 7,005 / 204.3 | 6,905 / **247.1** |
| c8 | 7,072 / 269.5 | 6,832 / **288.5** |

  DFlash2-IncoAI is faster in this auto/throughput mode, especially at c4.
- **Official full-block mode, T=0.6, top-p 0.95, top-k 20, fixed 7 drafts, n-gram off, c1/c2,
  runs 2** (the Tencent-card comparison setting):

| context | drafter | c1 tg | c2 tg | accepted length incl. bonus |
|---|---|---:|---:|---:|
| ~2K | DSpine2 | **124.0** | **150.0** | **3.67** (10 requests) |
| ~2K | DFlash2-IncoAI | 104.3 | 146.0 | 3.05 (10 requests) |
| 32K | DSpine2 | 105.9 | **143.3** | **3.47** (10 requests) |
| 32K | DFlash2-IncoAI | **115.1** | 139.9 | 3.38 (10 requests) |

  The producer's relative accepted-length claim is reproduced (DSpine2 > DFlash2-IncoAI at both
  short and 32K contexts), and DSpine2 is faster in the full-block short-context mode. At 32K the
  throughput difference is small and mixed (DFlash2 c1 faster, DSpine2 c2 faster). Absolute
  accepted length is below Tencent's 4.02/5.12 because these are llama-benchy book prompts, the
  Infernix path uses NVFP4 and 128 candidates, and 32K is below the card's 64K–128K band; the
  comparison here is a direct same-host relative check, not a reproduction of their suite.

Practical prompt check (2026-12-21, `--reasoning-effort none`, T=0.6/top-p 0.95/top-k 20, one run
per prompt): code (merge two sorted lists), math (train distance), JSON extraction, and a 19 KB
README retrieval. Prompts 0–1 used max_tokens 256, prompts 2–3 max_tokens 128. The sampled runs
(T=0.6) gave these decode tok/s (DSpine2 128 vs DFlash2-IncoAI): code 180.8 vs 185.0, math 189.8
vs 224.3, JSON 218.9 vs 251.9, long 161.5 vs 172.2; DFlash2 was faster on all four. Full-block
sampled accepted length (DSpine2 128 vs DFlash2): code 5.22 vs 6.10, math 6.21 vs 5.35, JSON 6.80
vs 8.67, long 4.57 vs 4.27 (DFlash2 higher on code/JSON, DSpine2 on math/long; mean 5.70 vs 6.10).
Only the pure line-level metrics are used; some auto lines carried n-gram copies.

A greedy control (T=0) showed the same decode direction (DFlash2 faster on all four) and full-block
mean accepted length 6.28 (DFlash2) vs 5.78 (DSpine2 128) / 5.83 (DSpine2 256). The greedy outputs
still differ between drafters/configurations because the default route's fast-path bits depend on
verification width, so the per-prompt accepted-length difference is not a controlled quality test.
The Tencent card's 4.02/5.12 is an aggregate over 3,000 prompts; this 4-prompt sample does not
reproduce the DSpine2 aggregate advantage and should not be read as a contradiction of that suite.

Cost-policy findings already tested (2026-12-21):

- An upstream resident one-row cost A/B (0.09 draft / 0.13 DFlash2 proposal vs this branch's
  0.15 / 0.10) did **not** show a gain on GB10 and was reverted. Interleaved c1 means: DSpine2 new
  123.7 vs old 137.1 tok/s; DFlash2 new 124.1 vs old 126.7 tok/s (large spread).
- The multi-row path (`dflash2_pair_width`) still prices DSpine2 with DFlash2's priors:
  `kDFlashPairProposalCost = 0.08`, `kDFlashPairDraftCost = 0.12`, `kPairWidthCost = 0.16`,
  `kMultiRowWidthCost = 0.05`; it has no upstream `dspine2_rows_surcharge() = 0.31`,
  no DSpine2-specific `rows_prior` rule and no measured `rows_cycles_` use for DFlash2/DSpine.
  The local `INFERNIX_MULTIROW_MODEL=1` path records rows cycles but only the MTP row policy uses
  `rows_cost`. c4 env sweeps did not beat the default (222.2 tg): pair-proposal 0.31 → 204.3,
  upstream model 1 → 198.3, pair-draft 0.09 → 222.1, multirow-width 0.08 → 219.8.

## Optimization tasks

### Muse Glimmer

**M1 (P0) — Port the upstream Muse A4 shape registration.**
Add the six upstream per-shape files with A4 launches (`n39936_k6656`, `n6656_k19968`,
`n6656_k33280`, `n8704_k6656`, `n6656_k4096`, `n8960_k1536`) or port their A4 entries into
`shapes/muse_glimmer.cu`, including `nvfp4_static_a4.h` and the calibrated-activation refusal path.
Keep the split MLP path but make it run the model's A4 quantizer at every width.
Acceptance: `uses_a4` true for the calibrated Muse shapes; NSYS shows A4 kernels in prefill; the
A4 prefill GPU time beats the current A16 split baseline (target ≥15% on the 2,370-token prompt at
chunk 512); KL/perplexity gate against the intended A4 reference because this changes output bits
relative to the A16 fallback; `tests/ops/linear/test_nvfp4_muse.cpp` and an independent oracle pass.
Status (2026-12-21, partial): implemented static A4 for `[39936,6656]` and `[6656,19968]` via
`nvfp4_static_a4.h`, reciprocal TMA/MMA routes, K=6656/19968 in the A4 quantizer/TMA launch, and
A16 refusal of calibrated matrices. The `linear_nvfp4_a4` oracle passes for both shapes; NSYS
shows A4 TMA/MMA kernels in prefill. CLI prefill at chunk 512 went from 1.03–1.04k tok/s (A16
fallback) to 1.99–2.03k tok/s (A4), ~+92–95%. Quality gate is **not signed**: WikiText PPL was
6.27973 (A4) vs 6.21386 (A16 fallback), A16 is not the official A4 reference, and no official A4
reference was available locally.

**M2 (P0) — Port the fused `rounded_mlp_fused_nvfp4` op.**
Add `nvfp4_rounded_mlp_fused.cu` (upstream `2b65fa6ea`), the `SwiGluA4PlanesEpilogue` /
`SwiGluProducerThreads` additions in `token_major_mma_epilogue.cuh` (81 → 236 lines), reconcile
`nvfp4_a4_tma.cuh` (589 → 604 lines), `nvfp4_a4_tma_launch.h` (local 30 vs upstream 7 lines; keep
the GB10 `narrow`/`residual` launches), `nvfp4_a4_plan.h` (149 vs 96 lines; preserve GB10 changes),
register the `.cu` in `sources.cmake`, and remove the wrapper stub. Make `split_mlp()` return the
threshold-based decision once `rounded_mlp_fused_nvfp4_linked()` is true.
Acceptance: fused vs split-A4 bit identity at every width (upstream test); `--lossless` unaffected;
chunk sweep re-run; prefill GPU time further reduces over M1 (target ≥10%); no Muse decode
regression. Risk: the upstream A4 headers are 5090-tuned and differ from GB10's ops headers — merge
rather than overwrite.
Status (2026-12-21, implemented, verification partial): added `nvfp4_rounded_mlp_fused.cu` and
the `SwiGluA4PlanesEpilogue`/`SwiGluProducerThreads` additions, adapted to the local row-major A4
code layout (no K-tile-major merge). The fused gate/up epilogue quantizes the rounded BF16 product
directly into the down projection's A4 planes; the down projection uses the existing TMA route.
Prompt widths now run the fused op (`rounded_mlp_fused_nvfp4_linked()` true). Prefill A/B on the
2,370-token prompt: M1 split-A4 1.99–2.03k → M2 fused 2.23–2.25k tok/s (~+11–12%); A4 oracle tests
still pass. Bit identity is **not signed**: after fixing the local tiled quantizer to honor the
route's reciprocal flag, WikiText PPL was 6.27646 fused vs 6.28103 split-A4 (0.07% difference);
the official A4 quality gate remains open. `--lossless` was re-run on 2026-12-22 with the real
Muse artifact (text-only, BF16 KV, no speculation, 4 generated tokens; two runs produced the same
generated text); this verifies that the M2 route keeps the lossless contract runnable, not a
reference-quality gate.

**M3 (P1) — GB10 TMA schedule/layout tuning for the Muse linear shapes.**
Re-evaluate `nvfp4_n6656_k19968_tma_layout` (Tiled128 ≤1152 tokens else Tiled256; measured on 5090)
and the `Nvfp4A4TmaMmaSchedule<256, 3, 1, ...>` schedule on 48 SMs. Sweep token tile, stages, and
scale layout with NSYS per-kernel timing + llama-benchy; lock a GB10 schedule per shape.
Acceptance: ≥5–10% prefill improvement over M1/M2 without changing output bits (same arithmetic,
different schedule).
Status (2026-12-21, evaluated; no change adopted): down Tiled128 128-row/4-stage measured
2.25k tok/s vs the 2.24k baseline (within noise); forcing down Tiled256 measured 2.22/2.18k;
gate/up 4-stage fails the 99 KiB shared-memory limit (118,912 B). The 256-token/3-stage gate/up
and 64-row/3-stage Tiled128 down schedules remain; no ≥5–10% schedule gain was found.

**M4 (P2) — Instrumentation and other prefill items.**
Add NVTX ranges around the Muse trunk layer/MLP/prefill (currently only the engine
`infernix:prefill`/`prefill.chunk` ranges exist), so NSYS can attribute per-layer time and the
split/fused MLP separately. Fix or document the NSYS/serve capture issue (NVTX captured, CUPTI
kernels absent; the CLI captures). Lower-priority kernel work: `swiglu_kernel` + the two
`qkv_rows`/`attention_kernel` families are ~9% combined; overlap/fuse only after the A4/fused port.
Status (2026-12-21, partial): `muse.layer`/`muse.mlp` NVTX ranges added and verified in NSYS
(`infernix:muse.layer` and `infernix:muse.mlp`). A4 CLI chunk sweep at c1: 256 1.44k, 512 2.02k,
1024 2.12k, 2048 2.19k tok/s; the serving 512-vs-2048 A/B was mixed/noisy across c1/c2/c4, so the
recipe stays at 512. The NSYS/serve CUPTI-capture issue remains documented.

**M5 (P2) — CLI Muse sampling parity.**
Make `infernix` accept the Muse `top_k = 64` default like `infernix-serve` (currently
`resolved top_k must be in [0,20]`, workaround `--top-k 20`).
Status (2026-12-21, done): the CLI accepts `--top-k` up to 64; the Engine still enforces the
model's resolved limit (Muse 64, others 20). `infernix` with the Muse config and its default
top_k=64 ran successfully.

### DSpine2

**D1 (P0) — DSpine2-aware multi-row cost policy (interim fixed width 4 implemented; full model open).**
Status: the interim `INFERNIX_DSPINE_MULTIROW_WIDTH=4` policy is in
`src/models/qwen4_exp/program/program_impl.h` (with the proposal width cap, D2) and the final
combined 3-pair interleaved A/B measured +7.3% c4 / +9.3% c8 vs old D-Cut (c8 273.3 vs 250.0 tg);
c2 was within noise. Keep it until the full model below is measured.
Reproducible check: two concurrent requests in a minimal `--reproducible --greedy` config
(bf16 KV, no A4/A8/ban-cjk) produced identical content under width 4 and width 0.
D1 addendum (2026-12-22): a first adaptive `rows_cost` width policy for DSpine2 (DSpine2 proposal
surcharge 0.31, DFlash2 priors disabled, measured row-cycle recording, env
`INFERNIX_DSPINE_ROWS_ADAPTIVE`) was implemented and screened on GB10 with real Qwen4-35B-A3B
FastQ-RHT16 + DSpine2, c4, 2048 prompt + 64 generated, 3-block ABBA. Decode ratio 1.0025 (noise
arm 1.0061), prefill 0.9993; no gain, so the code was reverted and the interim fixed width 4 kept.
The full D1 upstream cost-model port remains open.
Remaining: port the upstream cost-model pieces into this branch's `dflash2_pair_width`/multi-row path:
`dspine2_rows_surcharge() = 0.31`, disable DFlash2's `kRowsCostPrior` for DSpine2
(`rows_prior` false), use measured `(rows, width)` cycles (`rows_cycles_`, `record_rows_cycle`) and
the proposal/width gating from upstream `rows_cost`/`rows_propose`/`rows_width`. Keep the changes
as policy only; do not alter the draft/target arithmetic.
Acceptance: llama-benchy interleaved A/B (T=1 and T=0, c2/c4/c8, ≥5 runs); DSpine2 must match or
beat the interim fixed-width-4 policy at c4/c8 without a c2/c1 regression;
`--reproducible` and `--lossless` checks unchanged; update the 2026-12-21 benchmark note.

**D2 (P1) — Cut the DSpine2 proposal GPU cost (7.33 ms/round at c1; 10.45 / 12.34 ms at c4/c8,
16–17% of decode GPU, with the c4/c8 attribution caveat above).**
Partial: the multi-row proposal width cap above removes tail steps 4..6 and the candidate/q verify
copy (identical greedy outputs verified); the NVFP4 shape/fused ladders and the Q8 bridge ladders
are retuned on GB10 (NVFP4 end-to-end c2 +9.2% in the two-pair A/B above; Q8 shape oracle tests
pass). Remaining:
Attack the NSYS top proposal kernels: Q8/NVFP4 linear projections for the five DSpine layers and
bridge, `screen_kernel_gmem_x` (44.9 ms across 82 rounds), `qsa_split`/`qsa_combine`,
`gdn_read_kernel`, `row_dots`, `bridge_embed_partial`. Candidate experiments (each measured in
isolation with `--no-cuda-graph` NSYS attribution): reduce the pass-1 rescore candidate count
(128 → 64 where quality allows) or screen work; skip unused context/tail steps earlier; fuse
reader/projection kernels; improve PDL scheduling; for multi-row rounds share one proposal across
rows (verify upstream already does). Acceptance: median proposal GPU ≤5.5 ms/round (~25% cut),
per-round decode GPU time lower, llama-benchy c1/c4 improved, op/oracle tests and
`--reproducible`/`--lossless` gates unchanged.

**D3 (P1) — Recalibrate tail gates on GB10.**
The `kTailGates = {3,4}`, `kTailOnwardAcceptance = 0.7`, `kDSpine2TailStepCost = 0.0145` and the
one-row proposal/draft costs were fitted on RTX 5090. Replay recorded GB10 rounds (as upstream did
for 3,085 5090 rounds) and refit the tail gates/step cost; keep the current 0.15/0.10 priors unless
the replay shows a clear gain (the 2026-12-21 0.09 A/B was negative).
Status: not recalibrated in this pass; no GB10 replay corpus was recorded, and the current gates
remain.
D3 addendum (2026-12-22): a GB10 ABBA screen of the one-row DSpine2 tail variants
(`INFERNIX_DSPINE_TAIL_GATES=0`, `TAIL_ONWARD=0.8`, `TAIL_STEP_COST=0.008`) was run with the real
Qwen4-35B-A3B FastQ-RHT16 + DSpine2 artifact, c1, 2048+128 tokens. The promising 0.008 step-cost
signal did not hold in a 6-block A/B: decode pooled-mean ratio 1.0024 (noise 0.9949), p=0.562;
prefill 0.9969. No variant was adopted; the default `{3,4}`, 0.7 and 0.0145 remain. No replay
corpus was recorded, so the full D3 refit is still open.
A follow-up gate-list screen exposed a lifetime bug in the D3 override path: `tail_gates` returned
a span into a by-value copy of the override vector, so non-default lists corrupted the captured
proposal step and failed `dspine2_tail_input: the step's inputs and outputs do not match the lanes`.
Fixed in `647a605bb` (const reference to the static override). Re-screened on GB10 with real
Qwen4 FastQ-RHT16 + DSpine2, c1, 2048+128, 3-block ABBA: gates disabled 1.0209 (noise 1.0174),
`1,2,3` 1.0011, `2,3` 1.0174, `3` 0.9908: no resolved gain over default. Default gates remain; the
full D3 replay refit is still open. `INFERNIX_DSPINE_TAIL_GATES`, `INFERNIX_DSPINE_TAIL_ONWARD` and
`INFERNIX_DSPINE_TAIL_STEP_COST` now override the gates for A/B; default vs disabled at c1 auto
(2 pairs) measured 119.4 vs 117.9 tg (mixed, default slightly faster), so `{3,4}` stays. The
quality-mode full-block checks do not exercise the gates.
Acceptance: interleaved c1/c2 A/B; target +1–3% decode; no acceptance/target changes.

**D4 (P2) — Drafter policy (default switched 2026-12-21).**
DFlash2-IncoAI is now the default launcher (`recipes/qwen4-35b-a3b.toml` + preset): it was faster
in the direct auto T=1 comparison (c1/c2/c4/c8 122.2/163.3/247.1/288.5 vs DSpine2's
119.2/155.4/204.3/269.5 tg) and faster in decode on all four practical test prompts. DSpine2 is
the opt-in accepted-length mode via `QWEN4_SPEC=dspine`: Tencent's card reports 4.02 vs 3.14
(5.12 at 64K–128K), our direct full-block GB10 A/B measured 3.67 vs 3.05 at ~2K and 3.47 vs 3.38
at 32K, and DSpine2 won the short-context full-block throughput. The 4-prompt practical check was
mixed on accepted length (full-block mean 5.70 vs DFlash2 6.10), so the Tencent aggregate is not
reproduced by that small sample and remains the reference for the DSpine2 quality claim. Quality
mode: `QWEN4_SPEC=dspine QWEN4_DRAFT_TOKENS=7 QWEN4_NGRAM_DRAFT_TOKENS=0`; optional 256 candidates
via `QWEN4_DSPINE_CANDIDATES=256`.
D2 status addendum (2026-12-22): the pass-1 candidate reduction 128 → 64 was tested on GB10 with
Qwen4-35B-A3B FastQ-RHT16 + DSpine2 (infernix_bench, concurrency 4, 2048 prompt + 64 generated,
interleaved ABBA, 3 blocks): decode pooled-mean ratio 0.9991 (noise arm 0.9913), no resolved
difference; 64 was not adopted and the default stays 128.

## Measurement protocol (repeat for every task)

- llama-benchy 0.4.0, pp2048/tg128/d0, c1/2/4/8, T=1 and T=0, **interleaved ABBA** with ≥5 runs;
  report mean and spread; keep the `gpt2` fallback caveat for local ids.
- NSYS: `--trace=cuda,nvtx --sample=none`; use `--no-cuda-graph` to attribute per-round NVTX ranges
  (DSpine proposal) and graph-node tracing for realistic wall time; Muse prefill via CLI until the
  server capture issue is resolved. Save `.nsys-rep` + `nsys stats` text under `profiles/nsys/`.
- Correctness: `infernix_nemochonk` and op oracle tests; Muse `test_nvfp4_muse`; Qwen4
  `--reproducible` and `--lossless` route checks for any policy change; quality gate for any
  A4/A16/width change.
- Record build hash, command, configuration and hardware in the task result; do not claim a speedup
  from a capacity-constant change without re-deriving the work invariant.

## Reproduction (current evidence)

```bash
# Muse prefill (CLI; needs --top-k 20 until M5):
nsys profile --force-overwrite true --trace=cuda,nvtx --sample=none \
  -o profiles/nsys/20261221-muse-prefill-cli-chunk512 \
  ./build-native/apps/infernix models/Muse-Glimmer-1.5-30B-NVFP4-Infernix/Muse-Glimmer-1.5-30B-NVFP4-Infernix.infernix \
  --config /tmp/muse_cli.toml --prompt "$(cat /tmp/muse_prompt.txt)" --max-new 8 --top-k 20
nsys stats --report nvtx_gpu_proj_sum --report nvtx_pushpop_sum --report cuda_gpu_kern_sum \
  profiles/nsys/20261221-muse-prefill-cli-chunk512.nsys-rep

# DSpine2 proposal attribution (no CUDA graphs):
nsys profile --force-overwrite true --trace=cuda,nvtx --sample=none \
  -o profiles/nsys/20261221-qwen4-dspine2-decode-nograph \
  ./presets/qwen4-35b-a3b.sh --reasoning-effort none --ngram-draft-tokens 0 --no-cuda-graph
nsys stats --report nvtx_gpu_proj_sum --report nvtx_pushpop_sum --report cuda_gpu_kern_sum \
  profiles/nsys/20261221-qwen4-dspine2-decode-nograph.nsys-rep
```

The `/tmp` prompt files above are transient; the CLI recipe is `recipes/muse-glimmer-1.5-30b.toml`
without the serve-only `max-concurrency` / `kv-capacity` keys and with `--top-k 20`.
