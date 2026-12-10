# 2026-12-09 — Qwen serving and template output contracts

Base/current HEAD before this contribution: `89497340add53dce3b7a9300bfdbf5a8f3453efb` (`origin/main`). Topic: `fix/qwen-api-framing`.

Accounting: 14 files, 319 insertions, 39 deletions. The integrated `cuda-kernel-toolkit/` is unchanged and excluded from enumeration.

| Subsystem | Action / files | Mechanism |
|---|---|---|
| Serving | M: `generation_service.cpp`, `translate.cpp`, `translate.h` | Pass the loaded architecture into output-option translation; Qwen Automatic lazy grammar must not preserve special tokens. Keep unconstrained Inkling presentation. |
| Qwen frontend | M: `chat_template.{cpp,h}`, `frontend.cpp`, `output_session.{cpp,h}`, `prompt_layout.{cpp,h}` | Backport template-owned reasoning separators and joined-call framing from upstream58d443e6193df1910be822a7578248a4dd95d707, adapted to this branch. Use the same framing in grammar, publication, budget closure and history boundaries. |
| Tests | M: `tests/models/qwen3_5/test_frontend.cpp`, `tests.cmake` | Real serving translation into CPU frontend; exact Qwen4 token-mask walk, joined calls, chunking, history echo, none/plain answer and budget closure. Register framing in the regular frontend suite; targeted CPU selectors retained. |
| Documentation | M: `docs/serving.md`; A: this log | Correct Automatic grammar/custom-stop behavior and document template framing. |

No GB10 numerical or hardware adaptation changes: SM wave sizing, UMA/device-resident MoE, ARM threading, FP32 accumulation, emulation/FMA behavior and speculative scheduling remain outside this patch. No kernels, weights, quantization, launch bounds or GPU execution lane changes are proposed.

Rebase policy: preserve existing GB10 math/execution adaptations; take upstream frontend semantics with explicit adaptation to this branch's interfaces. The framing change is credited to [upstream58d443e61](https://github.com/Wallawalla47/Infernix/commit/58d443e6193df1910be822a7578248a4dd95d707), not claimed as newly authored mathematics.

Verification: isolated ARM64 Linux/GCC13.3 CPU frontend build against the same reviewed serving/frontend implementation; `--api-tools-only`, `--framing-only` and tool-constraint target pass with CUDA devices hidden. Production serving executable was not rebuilt/replaced by that validation. Prior live HTTP regression testing of the same implementation completed182 responses without the original400 failure; unwanted automatic selection remains a separate model/prompt quality problem. Full media/protocol suite is not certified by these targeted CPU runs; a minimal FFmpeg build previously prevented the broad media suite from passing.
