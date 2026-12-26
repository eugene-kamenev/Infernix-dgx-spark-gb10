# Qwen4 configuration workflow

This is the measurement front end for Qwen4-35B-A3B changes. It answers, for **each complete
engine configuration**, four questions before any optimization is accepted:

1. How fast is prefill at 8K / 32K / 64K (and 128K in the full tier)?
2. How fast is decode at those context depths, with what acceptance and per-round work?
3. What did the configuration do to the numerical distribution and to greedy decode agreement?
4. Does it still load weights quickly and pass the product's functionality gates?

The workflow does not edit a preset, artifact, kernel or source file. It runs the public Engine
through `infernix_bench` and the existing quality tools, records every command/environment, and
writes a report. A configuration is not "better" until its quality is measured and its
functionality gate has passed.

## Tools and metric boundaries

| Tool | What it measures | Boundary |
|---|---|---|
| `infernix_bench` | prefill and decode phases, speculative acceptance, load/upload bytes and seconds, memory plan | one Engine, one loaded artifact; prefix reuse off; each case is a fresh process |
| `infernix-perplexity` | causal NLL / perplexity and KL against a saved reference | prefill/scoring only; it does not measure decode kernels or speculation |
| `infernix_decode_quality_gen` + `_judge` | greedy continuation of fixed segments through the production decode path, then agreement/regret against the lossless route | greedy output; a sampling-speed workload is not a quality result |
| `infernix-certify` / `tools/quality/certify.py` | the formal IQS numerical-acceptance evidence | heavier; use after the screen for a promotion candidate |
| CTest (`ctest`) | product functionality: Engine/runtime, Qwen4, speculative, fast paths, protocols, serving options | a build-level gate, not a per-case measurement |

The load probe is deliberately separate from throughput. `infernix_bench` reports
`load_seconds`, `upload_seconds`, `artifact_bytes_read`, `host_to_device_bytes` and
`peak_staging_bytes`. The `load` command repeats the Engine load in fresh processes, with a
per-file `POSIX_FADV_DONTNEED` cold variant and a warm variant, so weight-loading changes are
visible before they are averaged into a decode number.

## Configurations: `cases.json`

`bench/qwen4/cases.json` is the single list of configurations. A case is a complete engine route,
not a single flag:

```json
{
  "name": "global_agentic",
  "group": "production",
  "artifact": "...infernix",
  "ngram": "...infernix.ngram",
  "spec": "dflash2",
  "draft_model": "...DFlash2-IncoAI...infernix",
  "draft_tokens": "auto",
  "draft_tree_nodes": 0,
  "ngram_draft_tokens": 31,
  "ngram_min_match": 8,
  "lm_head_draft": true,
  "kv": "fp8",
  "prefill_chunk": 8192,
  "concurrency": 1,
  "a8_activations": true,
  "expert_a4_activations": true,
  "fast_paths": ["screened-lm-head"]
}
```

The manifest's `defaults` supply shared values. A case overrides fields and merges `env`.
`fast_paths` is the list of `--fast-path NAME` candidates the preset passes; the default route
(`--reproducible` false) always also runs the paths qualified for the configuration. A
`reproducible: true` case receives no candidate fast path. `INFERNIX_*` variables from the caller's
shell are deliberately stripped before a case runs; only the case's own env is set.

Current cases cover: the deterministic reference, the four shipped presets, pool on/off,
proposal-temperature cap 0.5, chunk 4096 vs 8192, BF16/NVFP4 KV, target-only decode, and the Swift
A16 artifact. Add a candidate by copying the closest case and changing **one** field or env var.
Do not enumerate the full Cartesian product: a layer of the matrix answers one mechanism question,
then the combined winner is run through the full tier.

## Workload tiers

All tiers use the committed `bench/fixtures/bench_corpus.ids` (64K tokens). The full tier also
needs a 128K prompt; when the fixture is too short the runner writes a deterministic repeated
fixture under the run directory and records the source and length. Repetition is for throughput
measurement only; it is not used as a quality corpus.

| Tier | Context/prompt work | Repetitions | Max context used for comparison |
|---|---|---|---|
| `smoke` | `pp1024`, decode after 1024 (1, 0 warmup) | 1 | 8,192 |
| `screen` (c=1) | prefill 8K / 32K / 64K; prefill+decode 8K/32K/64K with 128 new tokens | 2 (+1 warmup) | 131,072 |
| `screen` (c>1) | prefill 8K / 32K; prefill+decode 8K/32K with 128 new tokens | 2 (+1 warmup) | 65,536 per lane |
| `full` (c=1) | screen plus 128K prefill and 128K+64 decode | 3 (+1 warmup) | 262,144 |
| `full` (c>1) | prefill 8K/32K/64K; prefill+decode 8K/32K/64K | 3 (+1 warmup) | 131,072 per lane |

The comparison cap is the smallest capacity that holds the workload, not the deployment window.
That keeps phase math comparable across presets whose windows are 262K or 1M. The deployment
window is recorded in `cases.json` and in the report's configuration; it is not charged to the
phase benchmark. The load probe uses a fixed small context so `load_seconds` measures weight
loading and staging rather than KV allocation. A deployment-window memory test is a separate
serving check.

The bench measures **phase** rates from the public Engine (`prefill_tok_s`, `decode_output_tok_s`
and the per-round/counter fields). It does not exercise DRY, content guard, tool-loop behavior or
the HTTP front end; those are product/functionality gates, not phase timings.

The existing serving runners (`tools/bench/run_serve_concurrency.py`,
`tools/bench/run_serve_corpus.py`, the Serve TTFT campaign, and external `llama-benchy` runs)
remain the end-to-end serving layer. This workflow decides the Engine route and the load/quality
evidence; a preset that changes the serving path or its sampling still needs that serving run
before promotion.

## Commands

The benchmark targets are enabled in the `dev` build tree (`build/` by default):

```bash
cmake --build build --parallel "$(nproc)" \
  --target infernix_bench infernix_decode_quality_gen infernix_decode_quality_judge \
           infernix-perplexity infernix-certify
```

`run`, `quality` and `load` default to `build/` (benchmarks enabled); `gate` defaults to
`build-native/` (the existing test tree). After a source change, rebuild the tree each command
uses, or pass `--build-dir` explicitly. The two trees must be from the same source revision for a
report to describe one engine build.

Run a smoke first, then a screen. A command's `--out` directory is the run directory; the same
directory is passed to quality, load and report.

```bash
# 1. Phase screen for one complete engine route (add --dry-run to inspect the command).
python3 bench/qwen4/workflow.py run --tier screen --case global_agentic \
  --out profiles/bench/qwen4/candidate-1

# 2. Quality screen for the same route (prefill KL and greedy decode quality).
python3 bench/qwen4/workflow.py quality --tier screen --case global_agentic \
  --out profiles/bench/qwen4/candidate-1

# 3. Weight-load probe: fresh-process cold/warm load samples (3 samples by default).
python3 bench/qwen4/workflow.py load --case global_agentic \
  --out profiles/bench/qwen4/candidate-1

# 4. Functionality gate. Quick excludes `_real` tests; full is the complete CTest suite.
#    The gate sets INFERNIX_QWEN4_ARTIFACT / _NGRAM / _DFLASH2 from the manifest's gate block.
python3 bench/qwen4/workflow.py gate --level quick \
  --out profiles/bench/qwen4/candidate-1

# 5. Aggregate: summary.json, summary.md, summary.csv, and the per-workload leaders.
python3 bench/qwen4/workflow.py report --out profiles/bench/qwen4/candidate-1
```

More examples:

```bash
# The whole production set at screen tier (12 cases; a long GPU run).
python3 bench/qwen4/workflow.py run --tier screen --group production \
  --out profiles/bench/qwen4/production-screen
python3 bench/qwen4/workflow.py quality --tier screen --group production \
  --out profiles/bench/qwen4/production-screen

# All configurations at full tier, except the artifact comparison.
python3 bench/qwen4/workflow.py run --tier full --group production --group candidate \
  --out profiles/bench/qwen4/full
```

`--case NAME` filters one configuration, `--group NAME` filters a group, `--tier` selects the
workload profile. `run --resume` skips a case whose JSON report already exists. `--dry-run` prints
the exact command without loading a model. The quality command accepts `--prefill-only` and
`--decode-only` and `--resume` (same quality profile); the load command accepts `--samples N` and
`--cache cold|warm|both`.

Build and source identity are captured in `run_config.json` (git HEAD, dirty state, resolved
cases, command and environment). Every raw command has a log beside its JSON.

## Quality

The screen uses the same artifacts and options as the performance case:

- **Prefill**: `infernix-perplexity --kl-reference` against a saved reference of the same artifact
  and corpus. The default reference mode for Qwen4 is `reproducible`: the artifact's own exact
  route (`--reproducible --kv-dtype bf16`, no fast path, no A8/A4 activation approximation), saved
  with `--save-top-tokens`. The screen profile is `--quick`, context 4,096 / stride 2,048; the
  full profile is all streams, context 16,384 / stride 8,192. The reference is cached per
  artifact/corpus/context/stride. A configuration's `--fast-path`, KV format, A8/A4 activation
  route and chunk are passed to the candidate run but not to the reference, so the KL is the cost
  of the whole measured route. `reference: "lossless"` or `"design"` can be selected for an
  artifact whose weight formats the lossless route supports.
  The screen reference scores the quick corpus (about 261k tokens for the committed corpus), so
  the first case for an artifact can take minutes; the reference is then cached for the remaining
  cases.
  `screened-lm-head` is a generation route and is refused by causal scoring, so the prefill
  candidate omits it; its effect is measured by the decode-quality generator and by the phase
  benchmark.
- **Decode**: `infernix_decode_quality_gen` writes greedy continuations of fixed segments through
  the production speculative/decode path; `infernix_decode_quality_judge` scores them against the
  reference route. For Qwen4 the default is `--stored-activations`: the judge's reproducible route
  with the activations the artifact records, which isolates what decoding changed from what the
  stored activation precision changed. The corpus is the deterministic concatenation of the four
  domains named in the manifest; the screen is 8 segments of 1,024 prompt + 128 new tokens, the
  full profile 32 segments of 1,536 + 384. The judge loads the reference once per artifact/n-gram
  volume and reports agreement, mean reference log-probability and mean regret.

**Known limitation.** The current FastQ-RHT16 and Swift-A16 Qwen4 artifacts do not implement the
lossless route: `infernix-perplexity --lossless` and `--reference` fail at layer 0 with
`lossless_linear: unsupported weight format` (the lossless Linear has no route for these packed
weight formats). The reproducible route is therefore the screen baseline, not an independent
full-precision oracle. A true lossless or faithful-base comparison needs a separate baseline
artifact conversion that supports those formats; until then the report labels the reference mode
it used and the absolute quantization distance remains a separate qualification question.

The quality outputs are measurements, not an invented pass threshold. A case is
**quality-complete** when it has both a prefill and a decode result. The leaderboards in the
report include only quality-complete cases (and are suppressed when a functionality gate has
failed). The numerical-acceptance decision for a fast path or artifact change remains the one in
`docs/maintainer/model-quality.md` and must be produced with `infernix-certify` /
`tools/quality/certify.py` before promotion. This workflow's job is to make that decision
impossible to make blindly.

The judge's `reference` field is also recorded in its JSON report. Do not mix a result whose
reference was `stored-activations` with a `lossless` result.

## Load time

`load` runs a minimal `infernix_bench -p 128` process for each sample, so the load summary is
produced by the same public Engine path as serving. `cold` drops clean page cache for the
artifact, n-gram volume, draft companion and pool companions with per-file
`POSIX_FADV_DONTNEED` before each sample; `warm` runs without the drop after the preceding loads.
The JSON retains each sample, not only a median, so a single slow disk or a page-cache effect is
visible. Weight-loading changes are compared on `load_seconds`/`upload_seconds` and the byte
counts; a configuration that buys throughput by increasing resident/staging bytes is a tradeoff,
not a free win.

## Functionality gate

The gate is per **build**, not per case. The quick gate runs the non-real Qwen4 host/unit suite,
`infernix_cuda_stack_check` (zero new stack/local symbols), `infernix_screened_head_test`,
the QSA index/select tests and the OpenAI/Anthropic/serve tool-loop
protocol tests. The full gate is the whole configured CTest suite, excluding the two Qwen4
lossless real-artifact tests for the current packed artifacts (the manifest's
`gate.full_exclude_regex` removes them because `lossless_linear` has no route for these formats;
remove the exclusion when a lossless-capable base artifact is used). Real-artifact Qwen4 tests are
enabled by the gate's `INFERNIX_QWEN4_ARTIFACT`, `INFERNIX_QWEN4_NGRAM` and
`INFERNIX_QWEN4_DFLASH2` variables and are included in the full gate. A failed gate excludes its
build from the leaderboards; a skipped real-artifact test is recorded as skipped, not as a pass.

The exact and lossless contracts stay separate: a `reproducible` case must remain deterministic
and request-invariant, and no `lossless` change may alter its bits. Any candidate that changes
arithmetic is a fast path and needs the quality evidence above.

## Reading the result

`report` writes:

- `summary.json`: all case outcomes, per-test phase values, quality values, load samples, gate
  status, and `leaders_all` / `leaders_quality_complete` per phase and workload;
- `summary.md`: the quality-complete prefill/decode leaders, a case table, the load table and per-workload tables;
- `summary.csv`: one flattened row per case/test for spreadsheets and scripts.

The leaders are per workload, not one global number: a route can be the best 32K prefill and lose
at 8K decode, and a single averaged token rate would hide that. For two candidates within the
run-to-run spread, use repeated/interleaved measurements (`tools/bench/abba.py`) and the paired
round evidence before promoting; a best-case or a single run is not a resolved gain.

A configuration moves from candidate to preset only after: prefill and decode are measured on the
same tier, quality is complete and accepted under the applicable policy, the load comparison is
reported, the functionality gate passes, and the preset change is written with its measured
scope. This workflow recommends and records; it does not silently edit `presets/` or recipes.
