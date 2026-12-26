# GB10 (`sm_121a`) Branch Changelog — 2026-12-23 — Muse quality gates and upstream KV ports

## 1. Port `986a0cd2d` — remove the `vq2` KV format

Commit range: `7deb1ad0a..6c2787e44` (port commit `9a686f409`, merge `6c2787e44`);
92 files changed, 271 insertions, 488 deletions. `cuda-kernel-toolkit/` is excluded from
file-by-file accounting as the integrated toolkit.

What changed:
- Removed the public `vq2` KV format (`--kv-dtype vq2`, `KvCacheStorage::Vq2`) and its
  qualifications/dispatch from CLI, serve, benchmarks, tests and tooling. `k4v2` keeps the VQ2
  value codec and its codebook, as upstream intends.
- Kept the GB10 adaptation in the VQ2 append launcher: the split schedule is derived from the
  device's SM count (`2 * multiprocessors` CTAs) rather than the RTX 5090 row thresholds.
- Removed the upstream-only Mistral 5/Qwen4 files that do not exist in this tree (the local
  Qwen4Exp implementation is the supported Qwen4 route) and adapted the active Qwen3.5, Qwen4Exp,
  Muse, Inkling 2, QSA, CLI/serve and test call sites.
- Kept no exposed VQ2 path; `LosslessKvCodec::Vq2` remains because k4v2 uses that value codec.

Verification:
- `ninja -C build-native -j "$(nproc)"` (all products and tests) succeeded.
- Targeted suite: 34 tests passed, including `kv_cache_vq`, QSA parts, CLI/serve options, request
  log, Qwen3.5/Qwen4Exp fast paths, lossless ops/encode, LoRA and the Muse suite.
- `infernix_cuda_stack_check` passed.
- Initial `kv_cache_vq` failure: the upstream loop exercised unsupported `kv_heads=1`; it was
  corrected to the local GB10 geometry and passed.

## 2. `41315ffd6` — exact recent-key window for NVFP4: blocked, no partial port

Attempted on a dedicated branch from `6c2787e44` with `git cherry-pick -n -X ours 41315ffd6`.
The cherry-pick left 26 modify/delete conflicts, all upstream-only files (Mistral 5/Qwen4 and
external stack records) that this tree does not carry; removing them still left a non-building
tree in the **core** QSA and causal-attention backport.

Evidence of the missing upstream base:
- Needed base changes: 107 files, 7,836 insertions / 6,877 deletions across
  `src/ops/qsa`, `src/ops/softmax_attention/dense/causal_cache` and
  `src/ops/softmax_attention/common` plus supporting headers.
- Build failures after resolving the cherry-pick: missing `KVCacheNvfp4Window` and
  `dispatch_kv_append_geometry` in the NVFP4 append API; missing `kCausalStageKeys`,
  `row_window`, `warp_min_qabs` in causal-attention; missing `WindowRows`, `exact_rows_of`,
  `sequence`, `wide`/`held`/`prepared` in the QSA prompt/attention paths; the local QSA files are
  thousands of lines behind the upstream 41315 parent.
- Porting 41315 alone would therefore require backporting the missing QSA/causal-cache refactor
  (not part of the current supported tree) or dropping core 41315 functionality. No partial or
  unverified port was committed; the branch was removed and `main` stays at `6c2787e44`.

Consequences: `41315ffd6` and its dependent ports (`c265dd58a`, `0036b4cbb`) are not ported or
measured on GB10 yet. A dedicated multi-round backport of the upstream QSA/causal-cache base is
required before they can be evaluated.

## 3. Quality gates still open

- Official A4 Muse reference: still unavailable locally (pinned BF16/NVFP4 checkpoints and pinned
  vLLM/Transformers checkouts absent; see `docs/gb10/20261222-changelog.md` §15). The quality gate
  remains unsigned.
- Real `--lossless`/`--reproducible` tests for the models affected by the port are the next
  verification step; use the available Muse and Qwen4 artifacts and record results before claiming
  the gate.

## 4. Real-model checks after the VQ2 removal (2026-12-23)

- `infernix_muse_glimmer_lossless_real_test` on the real Muse Glimmer 1.5 NVFP4 artifact: **passed**
  in 457.00 s. This is the lossless quality check for the model affected by the KV-format removal.
- `infernix_qwen4_exp_lossless_real_test` on the available Qwen4 target
  (`Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix`) cannot run: it fails before inference with
  `qwen4_exp/layers/0: lossless_linear: unsupported weight format`. This is an artifact-format
  limitation (RHT16 weights are not lossless-route inputs), not a regression from 986a. The
  Qwen4 real test was not marked passed; another Qwen4 artifact with lossless-supported weights is
  needed for that gate.
- The Qwen4 forward real test requires a token list argument and skips without it; the default
  build/test suite and the targeted non-real Qwen4 tests passed.

- Qwen4 `k4v2` real forward check on the same target artifact (`infernix_qwen4_exp_forward_real_test
  "1 2 3 4" --kv k4v2`): **passed** (`forward checks passed`; prefill and batched-decode top-5
  matched, zero row difference). This is the real check for the retained VQ2 value codec inside the
  `k4v2` storage after 986a.

## 5. Real route checks (round 4, 2026-12-23)

- `infernix_muse_glimmer_text_forward_real_test` on the real Muse artifact after 986a: **passed**
  in 85.30 s (BF16 top-16 reference fixture; the official A4 reference itself remains unavailable).
- `infernix_qwen4_exp_startup_capture_real_test plain` on the real Qwen4 artifact: **passed**. The
  `--reproducible` route produced identical ids between first-use capture and startup capture
  (160/160 tokens on both prompts, alone and together); the default route also matched on this
  run. This is the real reproducible-route evidence for the Qwen4 model touched by the KV change.
- Qwen4 `--lossless` remains unavailable with the only local target artifact (FastQ-RHT16), which
  the lossless route refuses as an unsupported weight format. Qwen3.5/3.8 and Inkling 2 real
  artifacts are not present locally, so their real gates were not run.

## 6. Qwen4-35B-A3B NVIDIA NVFP4 Dense8 + DSpine2 smoke (2026-12-23)

- Downloaded `wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix` target artifact:
  24,018,005,248 bytes, SHA-256 `c1f5641750475bbb32c06252b5e31cbbdb871cc2f8e18c13e7aa0844f15c051c`.
- The local tree accepted `DSpine2` on `Qwen4ExpForCausalLM` but not the newer artifact architecture
  `Qwen4MoeForCausalLM`/`qwen4_moe_text` (same geometry). Added the compatibility architecture alias and
  accepted `qwen4_moe_vision` for the vision config; this is a name compatibility change, not a new model route.
- Smoke test with the real Dense8 artifact, the existing Qwen4 n-gram volume and the local DSpine2 drafter
  (`--spec dspine --draft-model ... --draft-tokens auto --kv-dtype int8 --max-context 4096`): generated
  `Hello! How can I help you today?`; DSpine2 round summary: 2 rounds, 10 drafted tokens, 8 accepted
  tokens, 80.0% acceptance, 5.00 tokens/round, decode 146.2 tok/s on the short prompt (the card expects
  DSpine2 to be slower than DFlash2 on short prompts).
- The bundled DFlash2 component in Dense8 is not selected by the local Qwen4Exp route: local `--spec dflash2`
  requires an external `--draft-model` companion. Only the DSpine2 path was requested and verified.

## 7. Qwen4 Dense8 + DSpine2 A/B against the current FastQ-RHT16 + DFlash2 configuration

Baseline: `Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix` + `Qwen4-35B-A3B-Dflash2-IncoAI-Infernix`
with the recipe flags (FP8 KV, A4/A8, `--lm-head-draft`, `--ngram-draft-tokens 63`, chunk 4096,
`--draft-tokens auto`). Candidate: `Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix` + DSpine2 with the
same flags. Fresh-process interleaved ABBA on GB10:

| Workload | Metric | Current | Dense8 + DSpine2 | Ratio |
|---|---|---:|---:|---:|
| 8K prompt + 128 gen, 3 blocks | decode tok/s | 688.2 | 621.7 | 0.903 |
| 8K prompt + 128 gen, 3 blocks | prefill tok/s | 7809 | 6843 | 0.876 |
| 32K prompt + 128 gen, 3 blocks | decode tok/s | 712.3 | 632.8 | 0.888 |
| 32K prompt + 128 gen, 3 blocks | prefill tok/s | 7604 | 6674 | 0.878 |
| 32K prompt + 128 gen, 6 blocks | decode tok/s | 637.3 | 583.8 | 0.916 pooled |
| 32K prompt + 128 gen, 6 blocks | prefill tok/s | 7598 | 6656 | 0.876 pooled |

The 6-block 32K ABBA had Dense8+DSpine2 worse in all 6 pairs on both metrics (p=0.0312 raw,
Holm 0.0625; noise arm no resolved difference). Dense8+DFlash2 was also slower than the current
baseline (32K decode ratio 0.922, prefill 0.872); DSpine2 without `--lm-head-draft` remained
slower (decode 0.890, prefill 0.874). Acceptance was essentially equal (~93.5% vs ~93.3%).
Conclusion: at 8K/32K the current FastQ-RHT16+DFlash2 configuration remains faster; DSpine2's
long-agent claim was not observed on this local GB10 setup at these context lengths.

## 8. DGX Spark-only (`sm_121a`) refactor and dead-code cleanup (2026-12-23)

**Accounting.** Base `origin/main` is `82500f473`; branch HEAD is the merge commit `2b1c1d889`
plus the working-tree changes below. The cleanup changes 149 tracked files by
`+170 / -32,123` lines (`cuda-kernel-toolkit/` excluded from file enumeration), including the
incomplete launcher tree and dead Op/runtime residue.

**Why.** Infernix on this branch targets the DGX Spark / N1X (NVIDIA GB10-family) port only: `sm_121a`
on `aarch64` (Linux, with the repository-pinned aarch64 libjpeg-turbo, or Windows ARM64 with the
host/vcpkg libjpeg-turbo). Supporting `sm_120a`/RTX 5090 builds
also kept a half-rate FP8 fallback, a 5090 cost preset and sm120-named Muse paths in the tree.

What changed:
- `CMakeLists.txt`: accepts only `121a` (normalizing plain `121`/`121-real` to `121a`); rejects
  `120a` and all other architectures before `project()`. After `project()` it admits Linux or
  Windows `aarch64`/ARM64 hosts and rejects x86/non-ARM hosts. `CMakePresets.json` pins `121a`;
  `cmake/Dependencies.cmake` uses the pinned Linux aarch64 libjpeg-turbo archive and falls back to
  the configured host/vcpkg libjpeg-turbo on Windows ARM64; `Dockerfile` is fixed to `121a`.
- Ops/Muse: `mma_fp8_e4m3` no longer carries the sm_120a block-scaled fallback; Muse's private
  MXFP8 Tensor Core path is compiled unconditionally, renamed to `try_packed_vision_mxfp8_tc`,
  and checks for compute capability 12.1 (`INFERNIX_MUSE_VISION_MXFP8_TC` replaces the old
  SM120A option/definition). Related codec/static-assert messages now name `sm_121a`.
- Runtime/docs: removed the compiled RTX 5090 context-cost preset and its 5090 prefill
  bindings, updated context-cost/request-log tests, removed the Windows release packaging, and
  updated README/AGENTS/build-system documentation to state the DGX Spark-only contract.
- Dead-code cleanup: removed dead Ops (`kimi_delta_attention`, `gdp_prepare`,
  `mxfp4_dequant`, the unused direction-cut kernels), unused wrapper entries and headers,
  orphan runtime/model source files, unregistered tests/fixtures, duplicate CMake source
  entries, and the incomplete `src/launcher`/`apps/launcher` product tree with its docs/tests.

Verification:
- `cmake -S . -B /tmp/infernix-120a-check -DCMAKE_CUDA_ARCHITECTURES=120a`: rejected with exit 1
  (`Infernix is a DGX Spark ... supports only CMAKE_CUDA_ARCHITECTURES=121a`).
- `ninja -C build-native -j "$(nproc)"`: all 538 configured targets built successfully after the
  refactor.
- CPU checks: `infernix_context_cost_test` PASS; `infernix_artifact_ablate_sidecar_test`
  95 checks, 0 failures; `infernix_nemochonk_fast_paths_test` PASS.
- `infernix_request_log_test` could not run in this environment because CUDA device
  initialization fails (`cudaErrorOperatingSystem`; no GPU/NVML available). GPU/real-artifact
  tests remain pending on the DGX Spark host.
- Windows ARM64 (N1X-class) is admitted by the CMake platform/input gate and uses the host/vcpkg
  libjpeg-turbo; a Windows ARM64 build could not be run in this Linux environment and remains
  unvalidated here.

## 9. Windows ARM64 (N1X-class) support restored (2026-12-23)

N1X shares the GB10-family `sm_121a` target, so the earlier Linux-only gate and the deletion of
the Windows build surface were too broad. This pass restores the Windows ARM64 build path without
re-introducing `sm_120a`/x86 support.

What changed:
- `CMakeLists.txt`/`cmake/Dependencies.cmake`: admit Linux and Windows `aarch64` hosts while keeping
  `sm_121a` mandatory; restore MSVC `/utf-8` and `/Zc:preprocessor` options and the static CUDA
  runtime on Windows; restore Windows FFmpeg/CURL resolution through the vcpkg tree and the
  `FindFFMPEG.cmake` module.
- Core/runtime: restored the Win32 `ReadOnlyFile` backend, overlapped `DirectReadQueue`, Windows
  host-load/topology/VRAM-budget (DXGI) paths, artifact file I/O, product logging/media acquisition,
  request-log/context-cost `_getpid` paths, serve Windows stop handlers/console routing, HTTP
  keepalive socket options, and the UTF-8 code-page manifest with vcpkg DLL staging helpers.
- Media: restored the native PNG decoder (`png_decode.cpp`, `png_chunks.h`) and Windows zlib link,
  because the vcpkg FFmpeg tree ships without the PNG decoder.
- CPU experts: removed x86-only files/branches (`x86_mad.h`, AVX/AVX2/AVX-512 routes, x86 affinity
  and spin hints, SSE streaming copy) and made the NEON paths compile on MSVC/Windows ARM64
  (baseline ASIMD when GNU target attributes/`getauxval` are unavailable).
- Packaging: restored and adapted `packaging/windows/package_release.ps1` and
  `packaging/windows/THIRD_PARTY_NOTICES.md` for `arm64-windows`, removing launcher and PDFium
  requirements that no longer exist in this tree.

Verification:
- Linux `sm_121a` full configured build: exit 0 after the restore and x86 removal.
- Affected CPU tests: all 8 `infernix_offloaded_moe_*_cpu`/`team` tests plus
  `infernix_context_cost_test` passed; `git diff --check` clean; `sm_120a` configure still rejected.
- Restored PNG decoder syntax-checks against the current media headers on Linux.
- Windows ARM64 compile/run is not validated in this Linux environment (no Windows ARM64
  toolchain/GPU); it needs an N1X-class Windows host before being called supported.

## 10. Post-Windows cleanup: x86 residue, Muse shim, route audit, docs and tests (2026-12-23)

What changed:
- **x86 residue removed**: `CpuIsa` is now `{kScalar, kNeon}`; the x86 enum cases, test/probe ISA
  loops, and stale AVX/SSE comments in the CPU expert code are gone. The CPU expert paths now have
  no x86 implementation, and tests exercise scalar on any host plus NEON on aarch64.
- **Muse link shim resolved**: removed `muse_glimmer_link_shim.cpp` and wired the real
  `instance_common.cpp` plus `prefix_pressure.cpp` into `infernix_runtime_support`. `HostPressure`
  was adapted to the current API: it resizes the prefix cache's Host tier only (the removed
  `HostExpertTier` resize methods are no longer referenced); startup load statistics, prefix
  restore summaries, and ablation diagnostics now have their real implementations rather than
  no-op stubs. Unused declarations/implementations in `instance_common` were pruned.
- **Route/shape audit**: verified every declared shape selector and every FP8/MXFP8/NVFP4 shape
  symbol is referenced by a non-shape production source. Removed one genuinely dead registration,
  `src/ops/linear/bf16/shapes/n256_k6656.cu` (`select_bf16_n256_k6656` had no declaration or
  caller). No other unreferenced shape registrations were found.
- **Active documentation cleaned**: removed the stale `vq2` format from README/CLI/serving/bench
  KV lists, removed removed-launcher/dashboard references from ablate/LoRA docs, marked the RTX
  5090 performance/roadmap material as historical provenance, and updated the GB10 inventory
  (GB10 context-cost preset present, `vq2` removed). Restored the missing `tools/ablate` modules,
  prompt data and `requirements-eval.txt` that active tests/README referenced; packaging includes
  them again.
- **Test/source audit**: the Muse MXFP8 vision Tensor Core device test is now always built and
  registered (it skips without CUDA, and now runs without an opt-in environment variable on
  `sm_121a`). No unregistered C++/CUDA source remains outside intentionally standalone
  `bench/gb10_lab` and CMake-generated test source names.

Verification:
- Linux `sm_121a` full configured build: exit 0.
- CTest selection (11 tests): 10 passed, 1 skipped (the new Muse device test, no CUDA device in
  this environment); standalone `infernix_nemochonk_fast_paths_test` PASS and
  `infernix_artifact_ablate_sidecar_test` 95 checks, 0 failures.
- `python3 -m py_compile` succeeds for the restored `tools/ablate` payload. Its pytest suite could
  not run here because the environment has no numpy/pytest conversion virtualenv.
- Windows ARM64 hardware validation is still pending on an N1X host.
