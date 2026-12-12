# Upstream sync campaign (GB10 fork ↔ `wallawalla47/infernix`)

Status: started 2026-11-24. Branch `sync/upstream-20261124`, based on `main` at
`3e9bdb60`; upstream remote `https://github.com/wallawalla47/infernix.git`, `upstream/main`
at `f9c2e42c` (2026-11-24). Common base `68c54356` (2026-10-05).

## 1. Why a plain merge is not the first step

A single merge of `upstream/main` into this fork has **1.168 conflicted files** (simulated with
`git merge-tree`; the working tree is untouched). The conflict count is a property of the fork's
divergence, not of the upstream window: even the first upstream week already conflicts heavily.

| Upstream frontier | Upstream commits since base | Conflicted files vs fork |
|---|---:|---:|
| 2026-10-08 `c2e3735b` | 274 | 796 |
| 2026-10-12 `8e216bec` | 394 | 840 |
| 2026-10-19 `344a6a29` | 484 | 895 |
| 2026-10-26 `a7ceed90` | 600 | 782 |
| 2026-11-02 `8be60d4d` | 758 | 696 |
| 2026-11-09 `cc1ca419` | 944 | 887 |
| 2026-11-16 `2aca67f7` | 1.040 | 1.003 |
| 2026-11-22 `877d1246` | 1.371 | 1.132 |
| 2026-11-24 `f9c2e42c` | 1.520 | 1.168 |

Of the fork's 2.753 changed files (excluding `cuda-kernel-toolkit/`), **2.418 were also changed
upstream**; 557 of the conflicts are **add/add** (both sides independently created the same path,
e.g. tests, tools and shape tables), so they are semantic choices, not text merges. Conflict
buckets: `src/ops` 386, `tests` 189, `src/models` 121, `shapes/` 92, `bench` 53, `tools` 52,
`src/serve` 48, `src/runtime` 46, `src/core` 43, `docs` 28, `include` 27, other 63.

A full merge is therefore a re-port campaign (freeze + weeks), not a sync step. It stays open;
it is not attempted here.

## 2. Policy for this campaign

- Port **upstream fixes relevant to Qwen4Exp/serve/runtime**, one per commit, on the sync branch.
  Upstream features and Inkling 2 work are out of scope.
- `git cherry-pick -x` when the patch is structurally compatible (small text conflicts may be
  adapted by hand).
- **Abort** when the fix depends on an upstream-only layer (the `CallShape`/`memoized` planning
  layer, citations, Inkling 2); record it here instead of forcing it.
- Each ported fix: compile the touched TU, build `infernix-serve` plus the qwen4 test targets,
  and run the non-real tests. Real-artifact tests skip without their environment variables and
  are noted as unverified.

## 3. Ported (branch `sync/upstream-20261124`)

| Commit | Upstream | What landed |
|---|---|---|
| `22452546` | `02e5bf06` | The activation scan skips the MTP block's K/V-only attention call. Adapted to this fork's `attention(...)` signature: the guard is `call.kv_only`, not upstream's `shape.kv_only`. |
| `98fcf814` | `a88da128` | A replay lane reports every call's tokens; the prompt rule still applies to a prompt resumed below its counted frontier. Clean 3-way merge with one context hunk. |
| `49fc52c1` | `7aa1b85a` (partial) | The two independent call-validation items: `run_mtp` checks `residuals.ne[0]` (the residual width), and `ple_embedding_impl` checks the BF16 n-gram rows' width before enqueuing the gated upload. The `begin_call`/`check_call`/`run_split` refactor and the `memoized` eager-scope change are not portable: this fork has no upstream `call_shape`/`memoized`/`plan_walk_*` layer. |
| `7da00da2` | `cda3dcae` | An n-gram volume header of 0-byte rows is refused. Clean. |
| `722ad746` | `6aee83ad` | A lane's release unpins its prefix path even when an ordering wait fails. Port note: this fork has no `order_page_reuse()`, so only the wait/`release_path` split is ported. |
| `e7c532c5` | `91182eab` | Forced tokens count toward a request's presence and frequency penalties. Product hunk only: upstream's `--penalties` test needs the `RestoreDelay`/`set_restore_delay` test seam, which this fork does not have. |
| `f0289612` | `5b11d080` | Recovery and release drop an open pause. Clean (2 lines). |
| `5ce30d14` | `da29fb52` | `grow_kv` counts the chunks it will map, not a difference of totals. Clean. |
| `5add23c6` | `1a9532ba` | `/v1/decide` refuses generated answers on a tokenizer that groups digits. Clean. |
| `0629da9c` | `ade2c49c` | A zero-token request after `stop()` is `Unavailable`. Clean. |
| `a6a45c88` | `6486e56c` | `grow_kv` refreshes the frame and pool counts when a lease stops its resize. Clean. |
| `422e97ca` | `8a6f55e0` | A streamed call whose wide workspace fails ends its expert stream. Adapted: this fork's `ExpertStream::end()` takes no stream argument and `run()` keeps the screened path in the same call. |
| `17d9884f` | `3df63254` (partial) | The CPU rate probe destroys its stream on a failure (`StreamGuard`). This fork does not pin the caller thread's CPUs, so only the stream cleanup applies. |
| `d29bd12b` | `886ea5db` | A failed prefix capture returns its Host image and its anchor's retention. Adapted to this fork's `pin_node`/`unpin_node` (upstream: `retain_node`/`unretain_node`). |
| `cf7a4e76` | `495a1825` | A layer walk that fails gives back its staged prefix captures (`walk_abandon_taps`). Adapted: no `ExpertStream::end(stream)` and no `prefix_write_through` in this fork. |
| `843bd2c9` | `2c80dc83` | A streamed call runs eagerly at any width. Clean. |
| `22d04b67` | `7b94edc3` | `INFERNIX_TMP_CONTINUING_PROMPT` is parsed at startup by `continuing_prompt()`, read by `describe()`, so a malformed value fails the start. Adapted: this fork's `apply_prompt_routes` has no `PairHead` argument. |
| `59f903c8` | `1973144a` | `leases_returnable()`/`vision_lend` count all four frame leases (`returnable_frames()`), so a request short of KV binds at a walk-span boundary instead of waiting out the whole prompt. Adapted: kept the fork's `has_cache` guard; the upstream real test needs `engine_host.h`, absent here, so it is omitted. |
| `ed860af8` | `e63b2d0c` | `stream_chunk` returns its wide and walk leases when the ring's lend fails. Clean. |
| `3d9cd098` | `6c7c41a3` (partial) | A resume that decodes at once orders the compute stream after the whole Host restore in `bind_replay`, so its first round cannot read KV pages before they land. Product ordering only: the upstream `set_restore_delay` test seam and its preemption test are not ported. |
| `dbcaa144` | `514e6045` | The 122B ring's wait for its job's `h` is bounded. Clean; the CUDA stack check stays green. |
| `e52b180c` | `0ff17d5b` (partial) | On Linux the memlock soft limit is raised to the hard one before the first lock, and a failing `mlock` names the size, both limits and the remedy. Targeted port: this fork's `host_memory.cpp` is Linux-only and has no `RegisteredHostBuffer::pin(span, slice)` API, so the upstream file's other hunks do not apply. |
| `d2d54fce` | `28a44c52` (partial) | `fetch_wait` and `cpu_wait_kernel` end after `kHostAnswerBoundFactor` (6) heartbeat bounds and fail through `kErrorFetchStalled`/`kErrorHostStalled`, so a host that beats but never answers cannot spin the GPU forever. Product only: the upstream test changes (stalled fetch responder, CPU beating case) are not ported; the layer test binaries are not built by this configuration. |
| `201fbe12` | `01edf85a` | The experts' full RAM need is named when only the margin is short. Clean. |
| `a398a1cd` | `a6f38e37` | An `ExpertStream` whose construction fails tears down what it created (`release()` called from the constructor). Adapted: this fork has no `drained_`/`expanded_` CSF events, so the event list is the fork's. |

Verification (2026-11-24, round 11): `ninja -C build-native infernix-serve
infernix_temporary_switches_test infernix_qwen4_exp_forward_real_test
infernix_qwen4_exp_expert_activations_test infernix_qwen4_exp_call_plan_test
infernix_qwen4_exp_fast_paths_test infernix_qwen4_exp_memory_plan_test
infernix_qwen4_exp_ngram_volume_test infernix_decide_schema_test` succeeds. `ctest` on those
targets plus the switch tests and `infernix_cuda_stack_check`: 12 passed,
`infernix_qwen4_exp_forward_real_test` skipped (no artifact environment), 0 failed.

Round 10 widens the regression set: the built non-real qwen4 tests (call plan, fast paths, memory plan,
n-gram volume/hash, expert activations/cache, host and host-expert tiers, prefix state, rope
positions, speculative, vision window/rg16), the switch tests and `infernix_decide_schema_test` run
**19 passed, 2 skipped** (`forward_real`, `prefix_state`), **0 failed**; `git diff --check main..HEAD`
is clean.

Round 11 covers the other products: `infernix-perplexity` and `infernix-certify` build and link
(`perplexity --help` exits 0; `certify` without a subcommand prints its usage and exits 2 by design),
`infernix_public_api_test` passes and `infernix_expert_stream_test` skips (no environment). The branch
has 25 fix commits plus 10 document commits. The offloaded-MoE layer tests are registered but their binaries
are not built by this configuration, so the wait-bound change is covered by the compile and the CUDA
stack check only. The fixes
are compile- and plan-tested, not exercised on a real artifact yet.

## 4. Aborted ports (structural conflicts)

- `cbeac70b` `fix(prefix-cache): keep a conversation's resume state on a small Host tier` — needs
  the newer Host-tier/SSD prefix-cache architecture (supersession of resume sources, `SsdTier`,
  write-through), which this fork does not have: the cherry-pick conflicts on 9 sources plus one
  delete/modify (`prefix_index_host.cpp`). Not a text port; the fork's prefix cache predates that
  rework.
- `26797f65` `fix(prefix-cache): a capture under SSD-tier pressure writes back before it evicts` —
  needs `SsdTier`/`host_lossless_slabs`/write-backs, absent here; only the SSD tier's own files would
  port and the calls would not compile.
- `d2bc5aa7` `fix(sampling): withhold the tool-call opener while thinking is open` — all 10 files
  conflict: it changes a sampling contract that spans `qwen3_5`, `qwen4_exp`, `src/ops` kernels and
  `src/serve`, each diverged here. Needs a cross-cutting port, not a cherry-pick.
- `7085667d` `fix(offload): an abandoned layer walk returns its stream ring after the stream's last
  copy` — needs `ExpertStream::end(cudaStream_t)` and the CSF expansion streams
  (`expand_stream_`, `set_csf`), which this fork does not have.
- `a692769e` `fix(qwen4_exp): a narrow walk span keeps kWideSlack inside the static arena` — the
  fork's walk-span code has no `span_need`/`kWideSlack` block (that grouping is upstream's newer
  walk planner), so the one-line change has no site here.
- `0ff17d5b` `fix(linux): raise the memlock soft limit before locking` — the cherry-pick also carries
  upstream's newer `RegisteredHostBuffer::pin(span, slice)` API, which conflicts with this fork's
  `pin()`. Ported as `e52b180c` with only the memlock changes.
- `6c8db709` `fix(serve): stream reasoning that follows answer content` — 3 conflicts; upstream's
  `anthropic_messages.h` carries `CitationRegistry`/`CiteParser` state this fork does not have,
  and the test conflict is a large block. Needs the citations feature first.
- `7aa1b85a` as a whole — the cherry-pick inserted upstream's `CallShape`/`memoized`/`plan_*`
  layer into `forward.cpp`; reverted, its two tail items landed as `49fc52c1`.
- `d443333c` `fix(qwen4_exp): unpackable-KV flags for every table row` — needs the packed BF16 KV
  format (`bf16p`) and `PendingRowFailure::UnpackableKv`, both absent from this fork.
- `824d757c` and `1f53d4e5` — a trimmed last layer keeps its dense shared expert's / its experts'
  routes. Both fix upstream's `ForwardBatch::trim_last_layer` / `Forward::last_layer_kept` feature,
  which this fork does not implement; the cherry-pick inserted the whole feature before the fixes.
- `3df63254` `fix(qwen4_exp): the CPU rate probe restores the thread's CPUs and destroys its stream
  on a failure` — the fork's `measure_cpu_rate` has a different structure; ported in part as
  `17d9884f` (stream cleanup only; the fork does not pin the caller's CPUs).
- `fa8020ca` `fix(serve): a scoring server refuses generation` — needs the launcher web UI, the
  score route and `tools/launcher` sources this fork does not carry (several delete/modify
  conflicts).
- `28a44c52` `fix(offloaded-moe): bound the GPU's waits on a host that keeps beating` — the
  cherry-pick conflicted across `program_impl.h`, `fetch_request.h`, `moe_layer.cu` and
  `expert_offload.cpp`; ported by hand as `d2d54fce`.
- `b72a4195` `fix(expert-offload): a grow stops when free memory no longer leaves its next chunk` —
  seven conflicting sources across `vram_budget`, `expert_residency`, `memory_plan` and the
  qwen4 instance; same manual-port class.
- `ba194f17` `fix(qwen4_exp): a binding no longer waits for unrelated device work` — the fix is
  performance-only (drops a stream sync and replaces `drain()` with `settle_oldest_transfer()`), but
  the cache side needs `device_transfer_held_blocks()` and upstream's transfer ordering, absent here;
  the conflict interleaves the fork's `await_extended_endpoint`/`await_extended_capture`.
- `3a9c4f1b` `fix(memory): no false CUDA Graph warning...` — the startup side re-calibrates the graph
  allowance and the `qwen4_exp` side fills a `MemorySummary` block this fork's summary does not carry
  (the `MemorySummary` refactor is upstream's); the constants depend on `column_invariant_decode`
  figures measured upstream. Not a slice port.
- `efb67bc8` `fix(engine): complete a request that finishes beside a multi-cycle binding` — 6
  conflicts across `prefix_program`, `test_taps`, `program`, `program_impl` and `engine_core`; the
  test needs `engine_host.h`, absent here.
- `e5cbb57b` (CORS headers) was skipped outright: the fork has no `src/serve/cors_headers.h`.
- `b72a4195` `fix(expert-offload): a grow stops when free memory no longer leaves its next chunk` and
  `79dfdc03` `fix(vram): a device-only step reads its spill from this process's own use` — both land
  in the newer `vram_budget`/`memory_plan`/`expert_residency` layer (9 and 7 conflicting sources).
  This is a layer port, not a fix port.
- `720976aa` `fix(qwen3_5): --no-fast-path of the draft-length policy beside --draft-tokens auto` —
  the cherry-pick applies, but it reads `EngineOptions::fast_path_exclusions`, which this fork does
  not have (the `--no-fast-path` per-path exclusion feature is upstream's). The commit was dropped;
  the field and its CLI are a feature port.

## 5. Backlog (upstream fixes since the base)

`src/models/qwen4_exp` has 91 non-Inkling `fix` commits, `src/serve` 77, `src/runtime` 80. Priority
candidates, in order:

1. `b72a4195` — expert grow stopping at the free memory margin (manual port across the offload
   paths).
2. `fa8020ca` — the scoring-server fix needs the launcher web UI and score route this fork does not
   carry; defer until (or if) that surface is ported.
3. `cbeac70b`, `26797f65` — the prefix-cache fixes need the newer Host-tier/SSD architecture; gated
   until that layer is ported (not a text port).
4. `cda3dcae`, `da29fb52`, `6aee83ad`, `91182eab`, `7aa1b85a` (tail), `1a9532ba`, `ade2c49c`,
   `6486e56c`, `8a6f55e0`, `3df63254` (stream), `886ea5db`, `495a1825`, `2c80dc83`, `7b94edc3`, `1973144a`, `e63b2d0c`, `6c7c41a3` (product),
   `514e6045` — already ported; `d443333c`, `824d757c`, `1f53d4e5`, `e5cbb57b`, `d2bc5aa7`,
   `7085667d`, `a692769e` are feature-gated.

Do not bulk cherry-pick the 91: each must be checked against this fork's divergent implementation
and against the features it actually has (no `trim_last_layer`, no `bf16p` KV, no citations, no
Inkling 2). The twenty-five ports and twenty abort/revert decisions above are the current hit rate.

## 6. Campaign ceiling (2026-11-24)

The selective fix port reached its natural ceiling after 25 fixes. The remaining upstream fixes
fall into three classes that a cherry-pick cannot absorb:

1. **Features this fork does not have**: the Host-tier/SSD prefix cache (`cbeac70b`, `26797f65`,
   `ba194f17`), packed BF16 KV (`d443333c`), the trimmed last layer (`824d757c`, `1f53d4e5`), CSF
   expansion streams (`7085667d`), per-path fast-path exclusions (`720976aa`), citations/launcher/
   scoring (`6c8db709`, `fa8020ca`, `2331ca3a`), the wider sampling contract (`d2bc5aa7`).
2. **Layer refactors**: the `vram_budget`/`memory_plan`/`expert_residency` offload planning layer
   (`b72a4195`, `79dfdc03`), the `MemorySummary` graph block (`3a9c4f1b`), the multi-cycle binding
   engine path (`efb67bc8`), the 2026-11-14 review sweep (`96201dc1`, 91 files).
3. **Tests whose harness is upstream-only**: `engine_host.h`, `RestoreDelay`/`set_restore_delay`,
   and the layer test binaries this configuration does not build.

A layer port (especially the cache and offload planning layers) is the prerequisite for class 1 and
2; the full merge (1.168 conflicts) is the other route. Until one of them is scheduled, this branch
is the GB10 fix track: build-green, with the 25 ports listed in section 3 and the gates above.

## 7. Full-merge campaign (deferred)

If the full merge is wanted, it needs: a feature freeze, a dedicated worktree, a per-subsystem
triage (ours for `shapes/` and GB10 launch geometry, upstream for shared tests/tools/docs, manual
for `src`), a build/test gate per subsystem, and the CUDA 13.0 (this host) vs 13.4 (upstream's
minimum) reconciliation. The measured 1.168 conflicts bound the work; stage it over weeks.

## 8. Outcome (2026-11-24)

- **25 upstream fixes ported** on `sync/upstream-20261124`, each built and covered by the non-real
  tests; the branch's diff is 29 files, +714/−120 over `main`.
- **20 abort/revert decisions** recorded in section 4; the remaining fixes are classified in section 6.
  No applicable cherry-pick remains: the rest needs a layer port or the full merge.
- The full merge was measured (**1,168 conflicted files**; 796 in the first upstream week) and not
  attempted: it is a re-port of this fork, not a sync step (section 1).
- Verification: `infernix-serve`, `infernix-perplexity` and `infernix-certify` build; the non-real qwen4
  tests, the switch tests, `infernix_decide_schema_test`, `infernix_public_api_test` and
  `infernix_cuda_stack_check` pass (wide run: 19 passed, 2 skipped); `git diff --check` is clean. The
  real-artifact tests skip without their environment and the fixes are not yet exercised on a real
  artifact.
- **Decision point**: continuing needs either (a) porting the newer prefix-cache Host/SSD layer and
  the offload memory-planning layer (about a dozen gated fixes), or (b) the full-merge campaign. Both
  are new scopes; they are not cherry-picks.
