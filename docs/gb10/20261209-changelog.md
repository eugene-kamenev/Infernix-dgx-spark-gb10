# 2026-12-09 — Qwen serving and template output contracts

Base: `89497340add53dce3b7a9300bfdbf5a8f3453efb` (`origin/main`).
Topic: `fix/qwen-api-framing`.

Accounting: 14 files, 341 insertions, 39 deletions. The integrated `cuda-kernel-toolkit/` is unchanged.

| Subsystem | Changed files | Purpose |
|---|---|---|
| Serving | `generation_service.cpp`, `translate.cpp`, `translate.h` | Resolve output presentation from the loaded architecture. Keep Qwen's lazy tool grammar compatible with output options, while preserving unconstrained Inkling behavior. |
| Qwen frontend | `chat_template.{cpp,h}`, `frontend.cpp`, `output_session.{cpp,h}`, `prompt_layout.{cpp,h}` | Use template-owned reasoning separators and joined-call framing consistently in grammar, publication, budget closure and history boundaries. |
| Tests | `tests/models/qwen3_5/test_frontend.cpp`, `tests.cmake` | Exercise serving translation and Qwen4 framing through the CPU frontend; register the framing regression in the regular suite and provide targeted selectors. |
| Documentation | `docs/serving.md`, this changelog | Document automatic-tool constraints, custom-stop behavior and template framing. |

The framing changes adapt [upstream 58d443e61](https://github.com/Wallawalla47/Infernix/commit/58d443e6193df1910be822a7578248a4dd95d707)
to this branch's frontend interfaces. The serving-adapter correction and regression integration
are additional changes.

No kernels, weights, quantization, launch bounds or execution lanes change. Existing GB10 wave
sizing, unified-memory/device-resident MoE behavior, ARM threading, FP32 accumulation and
emulation/FMA adaptations are outside this patch.

For future rebases, preserve those GB10 execution adaptations and accept upstream frontend
semantics with explicit adaptation to the branch interfaces.

Validation used an isolated ARM64 Linux/GCC 13.3 CPU frontend build with CUDA devices hidden:

- `--api-tools-only` passed serving translation, tool, JSON, Thinking and history checks.
- `--framing-only` passed token-mask walks, joined calls, streaming chunks, history echo,
  explicit-none/plain answers, execution boundaries and thinking-budget closure. It uses the
  repository Qwen4 template and the test-fixture tokenizer.
- The tool-constraint test target passed.

The validation did not rebuild or replace the serving executable. Earlier live API regression
testing of the serving correction completed 182 HTTP 200 responses, including the three requests
that previously returned HTTP 400. Unwanted automatic tool selection remains a separate quality
issue; these results do not establish general model accuracy.

The full media/protocol suite is not qualified by these targeted checks. A minimal local FFmpeg
build prevented the broader media suite from passing.
