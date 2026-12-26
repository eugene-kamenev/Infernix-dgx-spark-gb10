# Inkling 2 Mini

Inkling 2 Mini (`Inkling2LoopForCausalLM`, model family `inkling2_loop`) is a 24-physical-layer looped MoE architecture evaluated across 48 visits (with the core loop layers visited three times), native 1,048,576-token relative attention (no RoPE/YaRN), and optional DSpark, DFlash2, and Vision components.

## Pre-flight memory sizing (`--plan`)

Before starting `infernix-serve`, pass `--plan` with the same artifact path and flags to run `Engine::plan` without loading weights, allocating GPU buffers, launching kernels, or binding the HTTP port. It exits `0` when the configuration fits and `1` when it does not:

```bash
./build-native/apps/infernix-serve \
  /opt/etc/models/Inkling-2-Mini-Infernix/Inkling-2-Mini-Infernix.infernix \
  --max-context 1048576 \
  --max-concurrency 2 \
  --kv-capacity 2097152 \
  --kv-dtype int8 \
  --plan
```

## KV sizing knobs: `--max-context` and `--kv-capacity`

Two flags control context and KV-pool sizing:

- `--max-context N` sets the **per-request** logical context ceiling (up to `1,048,576` natively; Inkling 2 has no RoPE and refuses `--rope-yarn-factor`).
- `--kv-capacity N|auto` sets the **shared physical KV pool** in tokens across all `--max-concurrency` active lanes and retained prefix-cache blocks. Every valid configuration requires `--kv-capacity >= --max-context` so a single sequence can always reach its full context.

How `auto` behaves differs by model family:

- On **offloaded-expert models** (`Qwen3.8-Flash-Next`, `Qwen3.5-122B`), omitting `--kv-capacity` or passing `auto` defaults the pool to `--max-context × --max-concurrency`.
- On **resident models** such as Inkling 2 Mini (with prefix caching enabled by default), `--kv-capacity auto` expands the pool to fill **all remaining free device/unified memory** after weights, lane state, workspace, I/O, CUDA graphs, Host tier (`--host-context-mib`), and `--ram-free-mib` / `--vram-headroom-mib` reserve (with `--no-prefix-reuse`, omitting `--kv-capacity` defaults to `--max-context`). On a 128 GiB GB10, leaving `--kv-capacity` at `auto` claims almost the entire unified memory pool (for example, `84.0 GiB` / `5,340,416` tokens on a `262,144`-token DFlash2 launch), so pass an explicit `--kv-capacity` (such as `--max-context × --max-concurrency`) when you want a bounded footprint.

The repository preset (`recipes/inkling2-mini.toml`) uses four lanes at the model's native
1,048,576-token window with the 4,194,304-token INT8 pool; six or eight full 1M lanes do not fit
in UMA.

## Worked example (1M context × 2 concurrency, `int8` KV)

Inkling 2 Mini has 8 full-attention visits (physical layers `5`, `11`, `17`, `23`, with the middle two visited three times) and 8 KV heads of dimension 128. With `--kv-dtype int8` (`Int8Group64`: 128 code bytes + 4 scale bytes per head per K and V):

- **Bytes per token:** `8 visits × 8 KV heads × 2 (K, V) × (128 + 4) = 16,896 B/token` (`1,081,344 B` per 64-token page; adding bundled `--spec dspark` adds one full drafter visit for `9` visits / `19,008 B/token`).
- **KV pool (`--kv-capacity 2097152`):** `32,768` pages + `1` scratch page (`32,769` pages) + execution block tables = `35,434,692,864 B` (`33.0 GiB`).

Running `--plan` on NVIDIA GB10 (`128 GiB` unified memory, default `--host-context-mib` capped at `4.00 GiB` on integrated UMA and `--ram-free-mib 8192`) reports the exact per-component footprint:

```text
plan: fits (Inkling2LoopForCausalLM on NVIDIA GB10, unified memory)
device:
  weights: 17.4 GiB (18658444032 B)
  kv_pool: 33.0 GiB (35434692864 B) [2097152 tokens, 16896 B/token]
  lane_state: 214.3 MiB (224722944 B)
  workspace: 1.47 GiB (1580629760 B)
  io: 3.26 MiB (3418784 B)
  cuda_graphs: 34.0 MiB (35651584 B)
  total_device: 52.1 GiB (55937559968 B)
host:
  host_context: 4.00 GiB (4294967296 B)
  total_host: 4.00 GiB (4294967296 B)
reserve:
  os_reserve: 8.00 GiB (8589934592 B)
unified_memory:
  total: 121.7 GiB (130661044224 B)
  available: 114.9 GiB (123372314624 B) [free 108.4 GiB (116386029568 B) + reclaimable 6.51 GiB (6986285056 B)]
  required: 64.1 GiB (68822461856 B)
  remaining: 50.8 GiB (54549852768 B)
max_context_fit: 1048576 tokens
```

With `--w4-weights`, `weights` drops to `16.1 GiB` (`17,296,941,056 B`) and `total_device` drops to `50.8 GiB` (`54,576,056,992 B`).

## Supported speculative and precision options

- **Speculative decoding:** DFlash2 companion (`--spec dflash2 --draft-model FILE --draft-tokens auto`) or bundled DSpark (`--spec dspark --draft-tokens auto`), plus n-gram copy proposals (`--ngram-draft-tokens 1..15`). Tree verification (`--draft-tree-nodes`) is not supported.
- **Weights and activations:** `--w4-weights` (NVFP4 RowSplit on attention projections and head), `--q8-weights`, `--a8-activations`, `--a16-activations`, `--embedding-host`.
- **Not supported (Qwen3.5/Qwen3.8-Flash-Next only):** `--expert-tail-skip`, `--expert-ram-mib`, `--expert-ram-layout`, `--expert-pin-mib`, `--expert-state`, `--expert-stripe`, `--route-trace`, `--ngram-volume`, `--ngram-residency`, `--rope-yarn-factor`, `--prefill-split-workspace-mib`, `--use-original-int8-prefill-kernel`, `--use-original-nvfp4-prefill-kernel`, `--fast-path`, `--context-cost-presets`, `--media-cache-mib`, `--media-live-mib`, `--media-preprocess-threads`, `--device-snapshot-slots`, `--cache-tool-hold-secs`, `--cache-host-state bf16|fp24`, and `--logits-dtype bf16`.
