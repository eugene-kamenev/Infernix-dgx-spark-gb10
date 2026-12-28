# Recipe configurations

Ready-to-use `infernix-serve --config` recipes for the Qwen3.8-Flash-Next **FastQ-RHT16** artifact and
the Qwen4-35B-A3B **NVFP4 FastQ-RHT16** artifact on DGX Spark GB10 (128 GB unified LPDDR5X). They are
TOML objects whose keys are the long option names without the leading `--`; the artifact path and the
n-gram volume stay on the command line. The launcher scripts in [`presets/`](../presets/README.md) start
the server with one of these recipes and the matching artifact.

```bash
MODEL=models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix
VOLUME=models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram

INFERNIX_DRAFT_EXPERT_PRUNE=0.10 \
./build-native/apps/infernix-serve "$MODEL" \
    --ngram-volume "$VOLUME" \
    --config recipes/qwen3.8-fastq-262k-1lane.toml

# or, with the defaults of the launcher scripts:
./presets/qwen3.8-fastq-262k-1lane.sh
```

The artifact is published as `eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ` on
Hugging Face (its files are the FastQ-RHT16 layout); fetch it into this repository's `models/` with
`./tools/download_models.sh --qwen` (or
  `hf download eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ --local-dir models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix`).
`tools/run_server.sh fastq` resolves its paths from `/opt/etc/models` instead; if you use that layout,
pass `MODEL=`/`NGRAM=` to the launcher (or the binary's `--ngram-volume`).

The binary listens on `127.0.0.1:8080` by default (`tools/run_server.sh` passes `--port 8000`); pass
`--host`/`--port` on the command line (or add them to a copy of a recipe) to choose. Command-line
options override the file; relative paths in the file resolve against the launch directory. A flag set
in the file cannot be turned off from the command line.

Check that it is exposed before sending work:

```bash
curl -s http://127.0.0.1:8080/v1/models           # 200 + max_model_len (e.g. 262144)
curl -s -X POST http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"Qwen4ExpForCausalLM","messages":[{"role":"user","content":"hi"}],"max_tokens":8}'
```

A 404 on `/` is normal: only the API routes (`/v1/...`, `/health`, `/metrics`) are served. If the port
was never printed as `listening on http://127.0.0.1:<port>` the server did not start; if it says
`listening on` but connections are refused, check the `--host`/`--port` you launched with and any
firewall between the client and the host.

## The recipes

| File | Window per lane | Lanes | KV dtype | Experts | Prefill chunk | N-gram cache | KV capacity (`auto`) |
|---|---|---|---|---|---|---|---|
| `qwen3.8-fastq-262k-1lane.toml` | 262,144 (native) | 1 | int8 | A4 | 16,384 | 16 GiB | 262,208 tokens (3.56 GiB) |
| `qwen3.8-fastq-1m-1lane.toml` | 1,048,576 (YaRN ×4, extended) | 1 | int8 | A4 | 16,384 | 8 GiB | 1,048,640 tokens (14.22 GiB) |
| `qwen3.8-fastq-524k-2lane.toml` | 524,288 (YaRN ×2, extended) | 2 | int8 | A4 | 12,288 | 2 GiB | 1,048,704 tokens (14.22 GiB) |
| `qwen3.8-fastq-262k-4lane-524k-pool.toml` | 262,144 | 4 | int8 | A4 | 16,384 | 16 GiB | 524,544 tokens (7.11 GiB) |
| `qwen3.8-fastq-262k-4lane.toml` | 262,144 | 4 | int8 | A4 | 12,288 | 2 GiB | 1,048,832 tokens (14.22 GiB) |
| `qwen3.8-fastq-262k-8lane-nvfp4.toml` | 262,144 | 8 | nvfp4 | A4 | 12,288 | 2 GiB | 2,097,664 tokens (16.26 GiB) |
| `qwen3.8-fastq-exact.toml` | 262,144 | 1 | bf16 | A16 | 16,384 | 16 GiB | 262,208 tokens (6.19 GiB) |

`max-context` is the whole request window, not a prompt-only limit: a session can spend all 262,144
tokens on prompt, answer or any split. `kv-capacity = "auto"` sizes the pool to `max-context ×
max-concurrency` on this artifact (the KV pool still rounds to pages; the per-lane context-cost margin
is 64 tokens). `qwen3.8-fastq-262k-4lane.toml` runs four lanes, each at the full native window;
`qwen3.8-fastq-262k-4lane-524k-pool.toml` also runs four lanes at the native window but shares one
524,544-token pool, so two sessions can hold a full window at once and the rest share what is left.
`qwen3.8-fastq-524k-2lane.toml` is the extended two-session preset: each lane's window is 524,288
tokens (2 × native, `rope-yarn-factor = 2`) and `auto` sizes the same 1,048,704-token pool.

The prefill chunk and the n-gram row cache are the repository's new single-stream defaults (16,384
tokens, 16 GiB) for the one-lane recipes and the balanced 524K-pool preset. The full-window multi-lane
recipes (including the two 524K lanes) keep the previous 12,288-token chunk and 2 GiB cache:
FastQ-RHT16's weights (69.999 GiB payload) are ~3.9 GiB
heavier than HC4-W4Dense's, and four or eight full windows leave too little unified memory for the
larger cache and prefill workspace. The server prints its resolved capacity at startup; check it.

## Qwen4-35B-A3B recipes

The `qwen4-35b-a3b-*.toml` recipes serve
[`eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix`](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix)
(`Qwen4ExpForCausalLM`, 40 layers = 30 linear-attention + 10 full-attention, 256 routed experts, top-8,
native context 1,048,576 tokens). Fetch it with `./tools/download_models.sh --qwen4`; the launcher
presets in `presets/` resolve it under `models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/`.

Only the 10 full-attention layers keep a KV cache (the linear layers keep a fixed-size recurrent
state), so the whole native window fits with INT8 KV and no YaRN. `kv-capacity = "auto"` sizes the pool
to `max-context × max-concurrency`; the server prints the resolved capacity at startup.
The two-lane 1M recipe is the largest plan of the set (84.3 GiB of the 121.7 GiB unified pool in this
build): it starts on an otherwise idle GB10 and refuses while a co-tenant such as ComfyUI holds ~35 GiB
of the pool. `--plan` prints a recipe's requirement before any weights load.

| File | Window per lane | Lanes | Drafter | KV dtype | Experts / Activations | Prefill chunk | KV capacity |
|---|---|---|---|---|---|---|---|
| `qwen4-35b-a3b-262k-1lane.toml` | 262,144 | 1 | `DFlash2-IncoAI` | int8 | A4 + A8 prefill | 4,096 | `auto` |
| `qwen4-35b-a3b-1m-1lane.toml` | 1,048,576 (native) | 1 | `DFlash2-IncoAI` | int8 | A4 + A8 prefill | 4,096 | `auto` |
| `qwen4-35b-a3b-1m-2lane.toml` | 1,048,576 (native) | 2 | `DFlash2-IncoAI` | int8 | A4 + A8 prefill | 4,096 | `auto` |
| `qwen4-35b-a3b-1m-4lane.toml` | 1,048,576 (native) | 4 | `DFlash2-IncoAI` | int8 | A4 + A8 prefill | 4,096 | `auto` |
| `qwen4-35b-a3b-524k-2lane.toml` | 524,288 | 2 | `DFlash2-IncoAI` | int8 | A4 + A8 prefill | 4,096 | `auto` |
| `qwen4-35b-a3b-262k-4lane-524k-pool.toml` | 262,144 | 4 | `DFlash2-IncoAI` | int8 | A4 + A8 prefill | 4,096 | 524,288 |
| `qwen4-35b-a3b-262k-8lane-524k-pool.toml` | 262,144 | 8 | `DFlash2-IncoAI` | int8 | A4 + A8 prefill | 4,096 | 524,288 |
| `qwen4-35b-a3b-exact.toml` | 262,144 | 1 | none (exact) | bf16 | A16 (exact) | 16,384 | `auto` |

### Measured GB10 Performance Comparison & Reproducibility (`Qwen4-35B-A3B`)

All non-exact base presets (`presets/qwen4-35b-a3b-*.sh`) and experimental presets (`presets/experiments/*.sh`) share [`presets/_qwen4_35b_common.sh`](../presets/_qwen4_35b_common.sh), which enables the GB10 decode + prefill optimizations by default (all env-overridable; `qwen4-35b-a3b-exact.sh` keeps all approximate fast paths off):
- `INFERNIX_ADAPTIVE_GAMMA=1` (`0-TV` hysteresis verify-width downshift)
- `INFERNIX_TIERED_LM_HEAD=1` + `--fast-path screened-lm-head` (79 MiB 3-bit hot + 1-bit cold Hadamard-32 + exact Top-64 refine)
- `INFERNIX_PREFILL_MOE_A4_TERMS=1` & `INFERNIX_PREFILL_NVFP4_A4_TERMS=1` (1-term dynamic NVFP4 A4 prefill; set `=2` for 2-term default)

| Workload / Config (GB10 `sm_121a`, `int8` KV, `chunk=4096`) | Baseline | Optimized | Delta |
|---|---:|---:|---:|
| Cold Prefill 8K (`8,859` tok, needle `739184` PASS) | `5.91k tok/s` | `7.67k` (2-term) / **`7.97k tok/s`** (1-term) | **`+29.8%` / `+34.9%`** |
| Cold Prefill 16K (`16,823` tok) | — | `7.84k` (2-term) / **`8.02k tok/s`** (1-term) | **`+32.7%` / `+35.7%`** |
| Decode `DFlash2-IncoAI + --lm-head-draft` — Code (`T=0.0`) | `114.4 tok/s` | **`128.7 tok/s`** (`167.7` w/ `EXPERT_TAIL_SKIP=1`) | **`+12.5%`** (`+46.6%` lossy) |
| Decode `DFlash2-IncoAI + --lm-head-draft` — Prose (`T=0.0`) | `98.3 tok/s` | **`148.4 tok/s`** (`186.7` w/ `EXPERT_TAIL_SKIP=1`) | **`+51.0%`** (`+89.9%` lossy) |
| Decode `DFlash2-IncoAI + --lm-head-draft` — Math `<think>` (`T=0.0`) | `260.8 tok/s` | **`292.6 tok/s`** | **`+12.2%`** |
| Decode `DSpark16-32K` — Prose / C++20 Code (`T=0.0`) | `69.5` / `83.1 tok/s` | **`77.8`** / **`105.2 tok/s`** | **`+11.9%` / `+26.6%`** |
| Multi-lane `llama-benchy` (`DFlash2-IncoAI`, `nvfp4` KV, `c=1 → c=8`) | `134.3 tok/s` (`c=1`) | **`317.6–325.7 tok/s`** (`c=8`, peak `347.0`) | `+18.1%..+20.1%` vs `rows=4` |

See [`docs/gb10/20261214-changelog.md`](../docs/gb10/20261214-changelog.md) for the full kernel attribution, reverted experiments, and copy-paste CLI commands to reproduce every benchmark and oracle test.

## NemoChonk-Nano-95B-A7B recipes

The `nemochonk-nano-*.toml` recipes serve `NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix` with a dynamic shared CUDA VMM physical KV pool sized by `--kv-capacity`:

- Main trunk FP8 DSA KV, optional MTP KV (omitted when DFlash2 is active), and DFlash2 full-attention layer 4 KV all draw from one shared 2 MiB-granularity physical chunk pool.
- Fixed per-lane GDP state, FP8 scales, indexer `cached_idx`, and DFlash2 cyclic sliding-window rings remain statically resident for pointer stability across CUDA Graphs.
- `kv-capacity = 2097152` supports up to 8 concurrent 262K lanes (or e.g. 4 concurrent 1M lanes with `--max-context 1048576 --kv-capacity 4194304`); `kv-capacity = "auto"` fits up to `max-context * max-concurrency` within free memory minus `--ram-free-mib` and headroom.
- The block-deduplicated device prefix cache is bounded separately by `INFERNIX_NEMOCHONK_PREFIX_CACHE_MIB` (default `8192`; `0` disables). Cyclic DFlash2 sliding layers are snapshotted per entry rather than placed in shared prefix blocks.

### Experimental Qwen4-35B-A3B & Swift recipes (`recipes/experiments/`, `presets/experiments/`)

| File | Target artifact | Drafter | Window | KV dtype | Prefill chunk | Notes |
|---|---|---|---|---|---|---|
| `experiments/qwen4-35b-a3b-dflash2-262k-1lane.toml` | `Qwen4-35B-A3B` FastQ-RHT16 (W4A4) | `DFlash2` (`--lm-head-draft`) | 262,144 | int8 | 4,096 | Fastest short-context `DFlash2` baseline (`lm-head-draft = true`, `a8-activations = true`) |
| `experiments/qwen4-35b-a3b-dflash2-incoai-1m.toml` | `Qwen4-35B-A3B` FastQ-RHT16 (W4A4) | `DFlash2-IncoAI` (`--lm-head-draft`) | 1,048,576 | int8 | 4,096 | Best all-around long-context config: `125.4 t/s` code, `288.6 t/s` math `<think>`, `325.7 t/s` @c8, `8.02k t/s` prefill |
| `experiments/swift-qwen4-35b-a3b-dflash2-incoai-1m.toml` | `Swift-Qwen4-35B-A3B` NVFP4A16 (W4A16) | `DFlash2-IncoAI` (`--lm-head-draft`) | 1,048,576 | int8 | 4,096 | Reasoning-efficient Swift finetune (`AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6`) paired with `DFlash2-IncoAI` |

Download the companion artifacts directly from Hugging Face:

```bash
hf download agostino-code/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix \
  --local-dir models/Qwen4-35B-A3B-Dflash2-IncoAI-Infernix
hf download agostino-code/Swift-Qwen4-35B-A3B-NVFP4A16-FastQ-RHT16-Infernix \
  --local-dir models/Swift-Qwen4-35B-A3B-NVFP4A16-FastQ-RHT16-Infernix
```

The non-exact Qwen4 recipes set `default-max-tokens = 65536`, high reasoning effort, A4 experts,
and DRY with multiplier 0.8 and a 64-token window. They configure `draft-tokens = "auto"` with
`lm-head-draft = true` and n-gram proposals, while active DRY uses plain decoding for the shared
batch to recompute the penalty after each token.
Set `dry-multiplier = 0` to allow speculation without DRY. The n-gram table (~19 GiB) stays in RAM
(`ngram-residency = "ram"`), and the chat template is the one bundled in the artifact, so no
`chat-template` key is needed. `qwen4-35b-a3b-exact.toml` is the deterministic reference route: BF16
KV, no speculation or n-gram drafts, `reproducible = true`, 16-bit expert activations, and the launcher
exports `INFERNIX_DRAFT_EXPERT_PRUNE=0` for it.

## Hy4.1 Flash recipe

`hy4.1-flash-128k.toml` serves an artifact you [convert yourself](../docs/hy4_1-flash.md#convert); none is published.

| File | Window | Lanes | Kept conversations | KV dtype | Prefill chunk | Planned memory |
|---|---|---|---|---|---|---|
| `hy4.1-flash-128k.toml` | 131,072 | 1 | 3 (`kv-capacity` 393,216) | bf16 | 4,096 | 98.6 GiB, 99.5 with the drafter; 8 GiB more stay free |

The model runs one lane whatever `max-concurrency` says. `kv-capacity` counts whole conversations of `max-context` tokens.
Thinking is off by default (`reasoning-effort = "none"`), because with it on some tool calls are written as text; a request can
ask for `"reasoning_effort": "high"`. The recipe names no drafter: the server uses `<artifact>.dfly` when that file is there. Measured speed and limits are in the [guide](../docs/hy4_1-flash.md#performance).

## Qwen3.8 common profile

All recipes keep the fast-path MTP + n-gram draft profile (`spec = "mtp"`, `draft-tokens = "auto"`,
`ngram-draft-tokens = 31`, `ngram-min-match = 8`, `lm-head-draft`), a 4 GiB Host prefix-cache tier, the
repository's chat template, `default-max-tokens = 32768`, and `decode-share = 0.5` on multi-lane servers.
They run the routed experts with the repository's FastQ-RHT16 default, NVIDIA-calibrated 4-bit
activations (`expert-a4-activations = true`). A4 changes the output bits: validate with the fast-path
quality gate for scored work. `qwen3.8-fastq-exact.toml` is the exception — it keeps 16-bit activations
(A16), because the exact route takes no approximate fast path.

The recipes set `reasoning-effort = "medium"`, the repository's serving default. The bare Qwen template
defaults to `xhigh`: that mode multiplies thinking tokens (`~8x` in our runs, 3.4 K against 0.4 K for the
same prompt), can spend the whole output budget inside `<think>` and return an empty answer (reproduced:
900/900 tokens, `finish=length`), and its very long chains are where a bilingual model can drift language
and degrade — the fast-path quality gate does not cover that trajectory. Pass `--reasoning-effort xhigh`
only with output headroom, and check the returned `reasoning_content`.

The launchers export `INFERNIX_DRAFT_EXPERT_PRUNE=0.10`, the repository's default for draft-expert
pruning during verification, and `qwen3.8-fastq-exact.sh` pins it to `0` because the prune is a fast path
and the exact route must not take it. `EXPERT_TAIL_SKIP` (default `0`, the repository default) is passed
as `--expert-tail-skip` when set; it is approximate and `--reproducible` refuses it.
`--prefill-layer-steps` is deliberately absent (left at 0): it is opt-in in this build because a rare
resident-output divergence is still unexplained (roadmap §4.7).

## Inkling 2 Mini

Inkling 2 Mini's context is **native 1,048,576 tokens** (`max_position_embeddings`), so no YaRN is
needed. The three recipes trade lanes against window size (INT8 KV, ~16.9 KB/token):

| File | Lanes | Window per lane | KV pool | Use for |
|---|---:|---:|---|---|
| `inkling2-mini-1m-4lane.toml` | 4 | 1,048,576 | 4,194,304 tokens (~66 GiB) | four full native windows at once |
| `inkling2-mini-524k-8lane.toml` | 8 | 524,288 | 4,194,304 tokens (~66 GiB) | eight concurrent half-window sessions |
| `inkling2-mini-1m-single.toml` | 1 | 1,048,576 | 1,048,640 tokens (~16.5 GiB) | one full window while the rest of the unified memory stays free |

All three mirror `tools/run_inkling2_mini.sh`: W4 weights, the DFlash2 drafter (`--draft-model`, passed
by the launcher), `--draft-tokens auto`, vision, n-gram copy drafts 7/4, the reasoning loop off
and thinking preserved. `kv-capacity` is explicit in every recipe: `auto` would take every free byte of
unified memory. The launcher exports `INFERNIX_DRAFT_EXPERT_PRUNE=0.10`.

```bash
./tools/download_models.sh --inkling2
./presets/inkling2-mini-1m-4lane.sh
```

Smoke-tested 2026-11-29: all three start and report their capacity (4,194,304 / 4,194,304 / 1,048,640
tokens); the single-window recipe is the one that leaves the rest of the memory free. The n-gram
drafting is documented as single-request in `tools/run_inkling2_mini.sh`; the lanes themselves start
with the engine's concurrency. No throughput benchmark has been taken yet.

## NemoChonk-Nano-95B-A7B-Preview

| File | Lanes | Window per lane | KV pool | Drafter |
|---|---:|---:|---|---|
| `nemochonk-nano-fastest.toml` | 8 | 262,144 | 2,097,152 tokens (dynamic VMM FP8 KV + indexer) | `DFlash2` (`models/NemoChonk-Nano-95B-A7B-DFlash2-Infernix/...`) + SuffixAutomaton n-gram |
| `nemochonk-nano-mtp.toml` | 8 | 262,144 | 2,097,152 tokens (dynamic VMM FP8 KV + indexer) | Native adaptive `MTP` + SuffixAutomaton n-gram (no companion drafter) |

Both recipes enable `--vision` (Pixtral + Mistral3 `patch_merge`), 20,480-token prefill chunks, FP16
GDP state, and `reasoning-effort = "high"`. [`presets/nemochonk-nano-fast.sh`](../presets/nemochonk-nano-fast.sh)
automatically selects `nemochonk-nano-fastest.toml` when the DFlash2 drafter is present and falls back
to `nemochonk-nano-mtp.toml` when absent; [`presets/nemochonk-nano-mtp.sh`](../presets/nemochonk-nano-mtp.sh)
always launches `nemochonk-nano-mtp.toml` (up to `265 t/s @ c=4` with no companion drafter).

## Measured on FastQ-RHT16 (2026-11-28, A4)

Harness: `infernix_bench` over the public Engine route, artifact and n-gram volume from `models/`, INT8
KV, 16,384-token prefill chunk, MTP `draft-tokens = auto` + n-gram 31/8 + `lm-head-draft`,
`INFERNIX_DRAFT_EXPERT_PRUNE=0.10`, routed experts A4. Prompts are real prose
(`bench/fixtures/real_corpus.ids`; the full-window case is a 262,000-token concatenation of the NIAH
corpora), greedy decode.

| Case | Setting | Prefill | Decode |
|---|---|---|---|
| single stream, short | 2,048-token prompt, 512 generated, 3 runs | 2,694 tok/s | **73.3 ± 1.8 tok/s** |
| single stream, full window | 262,000-token prompt, 128 generated, 2 runs | 2,912 tok/s (90.0 s for the prompt) | **51.1 ± 3.4 tok/s** |
| four lanes, short | 4 × 2,048-token prompts, 128 generated, 3 runs | 2,740 tok/s | **103.3 aggregate / 28.4 per stream** |
| repeated text, full window | tiled 262,000-token prompt | 3,065 tok/s | 237 tok/s (n-gram hits on the repetition) |

The same prose harness without `expert-a4-activations` measured 43.2 tok/s (A16 with speculative
decoding) against 73.3 with A4: that gap is what the old "71.8 tok/s" figure described — it was the A4
arm behind `tools/run_server.sh`, not the A16 profile the recipes used to ship.

### Cross-check with the repository's own harness

The same recipe was also measured with the repository's `llama-benchy` harness
(`tool-eval-bench bench --perf-only`, llama-benchy 0.4.0, `pp2048 tg128 @ d0`, `temperature 1.0`,
3 runs) against the live server:

| Server config | c1 | c2 | c4 |
|---|---:|---:|---:|
| `qwen3.8-fastq-262k-4lane-524k-pool` (4 lanes at 262K, 524K KV, A4) | 74.1 | 69.0 | 76.6 |
| `tools/run_server.sh fastq` (8 lanes, 512K KV, A4) | 83.5 | 78.0 | 81.6 |
| repository README, same harness | 105.5 | 125.5 | 183.1 |

The merged build's low c2/c4 columns are the fork's `--decode-share` policy (serve default `0.5`
when `max-concurrency > 1`), which interleaves decode with a lane's prefill: it protects resident
decoders' latency but lowers aggregate decode throughput on a bursty benchmark. An A/B on the same
machine, same command, same harness isolates it:

| Build | `--decode-share` | Prompt tokenizer | c1 | c2 | c4 |
|---|---|---:|---:|---:|
| `origin/main` `117a1442` (pre-merge; no such option) | — | cache | 77.7 | 97.0 | 142.2 |
| this merge | `0.5` (serve default) | cache | 84.6 | 76.4 | 85.9 |
| this merge | `0` | cache | 79.5 | 97.2 | 138.2 |
| this merge | `0` | official Qwen3.8-Flash-Next | **89.7** | **101.7** | **146.8** |

With `--decode-share 0` the merged build matches the pre-merge build (c4 138.2 vs 142.2), so the
concurrency gap was the decode-share policy, not the sync campaign's ports: interleaving decode into a
lane's prefill protects resident decoders' latency but lowers aggregate throughput on a bursty
benchmark. For a llama-benchy-style aggregate comparison pass `--decode-share 0`; for mixed serving
keep the recipe's `0.5`.

llama-benchy builds its prompts with a tokenizer; the only one in this host's offline cache was a
Qwen3.8-Flash-Next derivative. Passing the official `Qwen/Qwen3.8-Flash-Next` tokenizer raises c1 from
79.5 to 89.7, so part of the single-stream gap was the prompt tokenization, not the engine. Against the
published table (105.5 / 125.5 / 183.1) a residual `~15 %` at c1 and `~20 %` at c4 remains on the
pre-merge build too, with the GPU at 48-54 °C and no throttle flags: the bundled harness version and
this host's state stay the open suspects.

The 1,048,576-token recipe and the four- and eight-lane full-window guarantee runs were **not**
re-measured on FastQ-RHT16; their HC4 numbers are in the historical section below. The new two-lane
524K recipe has not been benchmarked on this artifact at all yet.

## Historical measurements (HC4-W4Dense, 2026-11-23)

These numbers were measured on the previous **HC4-W4Dense** artifact with the previous profile
(12,288-token prefill chunk, 2 GiB n-gram cache, 8,192 default max tokens, no draft-expert prune). They
are kept as the recorded baseline; the single-stream FastQ-RHT16 numbers are above, and the 1M and
multi-lane full-window runs below remain HC4-era and were not re-measured on FastQ-RHT16.

Maximum decode speed (single stream, HC4): decode is bandwidth-bound on the weights (plain greedy
measured 46.4 tok/s = 231 GB/s, 93 % of the GB10 roofline), so the fastest configuration is the one that
lets speculative decoding buy the most tokens per weight pass:

- **one lane** (`max-concurrency = 1`): every extra lane splits the same bandwidth, so the per-request
  rate falls (plain decode at c=4: 116.7 tok/s MTP aggregate = ~29 tok/s per request against 71.8 tok/s
  for one lane);
- **MTP + n-gram drafts, adaptive width**: fixed draft widths measured worse (W1 59.9 → W7 32.2 tok/s
  against 66.3 with `auto`), and n-gram drafting turns repeated or structured text into long accepted
  runs (measured 217 tok/s on repeated text against 46.4 plain);
- **fast paths on** (do not pass `--reproducible`): the qualified fast paths are where the speed is;
- **INT8 KV**: decode rates were flat across KV formats (45.4–46.2 tok/s at 32K, bf16 43.5 vs int8 43.8
  at 128K), so a quantized KV gained no decode speed and INT8 kept the quality;
- **stay at the native window**: with the extended 1M recipe decode measured 33.9 tok/s against 42.0
  tok/s with the native 262,144-token recipe (both with MTP), because a deeper context means more KV per
  token.

That was exactly `qwen3.8-fastq-262k-1lane` on HC4 — no extra decode recipe is needed. Measured with
that profile: **71.8 tok/s** on real prose (5-run mean, MTP + n-gram, single lane), **217 tok/s** on
repeated/structured text, **42.0 tok/s** with a session at the full 262,144-token window. For several
simultaneous users, `qwen3.8-fastq-262k-4lane-524k-pool` or `qwen3.8-fastq-262k-4lane` gave the best aggregate (MTP at c=4:
116.7 tok/s aggregate vs 93.6 plain), each stream slower than the single-lane case.

Full-window guarantee runs (each with `infernix_bench --prompt-ids`, a 262,000-token prompt and 144
generated tokens, i.e. exactly 262,144 tokens per session):

| Configuration | Sessions | Wall | Prefill | Decode | KV |
|---|---|---|---|---|---|
| `qwen3.8-fastq-262k-1lane` (int8) | 1 × 262,144 | 104 s | 80.9 s (3,238 tok/s) | 42.0 tok/s | 3.28 GiB |
| `qwen3.8-fastq-262k-4lane` (int8, four lanes) | 4 × 262,144 (1,048,576) | 352 s | 81.8 s each (3,204 tok/s) | 31.0 tok/s | 13.13 GiB |
| `qwen3.8-fastq-262k-8lane-nvfp4` (nvfp4) | 8 × 262,144 (2,097,152) | 661 s | 79.2 s each (3,310 tok/s) | 23.0 tok/s | 15.00 GiB |

The extended recipe was validated separately on HC4: a 1,048,000-token prompt prefilled in 438.6 s
(2,390 tok/s) and decoded at 33.9 tok/s with a 1,048,640-token capacity (13.13 GiB of KV). All six
recipes started cleanly through `--config` and reported their capacity at startup.

## Caveats

- **The artifact is published, not versioned.** The FastQ-RHT16 files come from
  `eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ` on Hugging Face; this repository
  keeps them in `models/`, and the launchers stop with a clear message when `MODEL`/`NGRAM` are
  missing. Its payload is 69.999 GiB, ~3.9 GiB heavier than HC4-W4Dense, so every free-memory figure in
  the historical tables above shrinks by that much before the n-gram cache is even considered.
- **Eight lanes need a quantized KV.** The same 8 × 262,144 layout with INT8 KV did not fit on HC4
  (100,732 MiB asked against 97,414 MiB allocatable after the Host-side claim); FastQ-RHT16 is heavier,
  so the constraint is stronger. NVFP4 KV changes output bits, so validate with the fast-path quality
  gate before using it for scored work.
- **The 524,288- and 1,048,576-token windows are YaRN-extended** (`rope-yarn-factor = 2` and `4`)
  beyond the model's native 262,144. The engine runs and prefills them, but quality beyond the native
  window is outside the artifact's qualified range; treat them as extensions and validate on your
  workload. The first token of a full 1M window costs ~7 minutes (HC4 measurement); the two-lane 524K
  layout is not measured on FastQ-RHT16 yet.
- **The multi-window recipes reserve their full theoretical capacity.** Four full windows are 14.22 GiB
  of KV plus ~70 GiB of FastQ-RHT16 weights; if you do not need every lane at 262,144 tokens
  simultaneously, prefer `qwen3.8-fastq-262k-4lane-524k-pool` (524K shared tokens) or a smaller
  `--max-context` per lane.
- Prefill at these window sizes is minutes: size client timeouts accordingly.
- The recipes set `chat-template` to the repository's `tools/chat_templates/qwen3_8.jinja` (relative to
  the launch directory). The launcher scripts in `presets/` change to the repository root first, so the
  path resolves; add `--chat-template` explicitly if you launch the binary from another directory.
- Recipes are starting points, not a benchmark harness: `--context-cost-presets`, `--vram-headroom-mib`
  and `--ram-free-mib` still describe your machine, and the launcher script `tools/run_server.sh` keeps
  its own argument set (pass `--config recipes/<file>.toml` to a direct binary invocation instead).
