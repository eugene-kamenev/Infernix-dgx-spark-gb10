// Qwen3.8-Flash-Next fast-path selection (EngineOptions::fast_paths): which numerics-changing routes
// run for a loaded artifact, from the registry of configurations each passed the acceptance gate in
// (docs/maintainer/model-quality.md section 6.7).
#include "models/qwen4_exp/program/fast_paths.h"

#include "artifact/formats.h"
#include "artifact/schema.h"
#include "models/qwen4_exp/config.h"
#include "models/qwen4_exp/execution/parameters.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <variant>

namespace infernix::models::qwen4_exp {
namespace {

struct Qualification {
    FastPath path;
    FastPathConfiguration configuration;
};

// Every configuration a fast path passed the acceptance gate in; the evidence is in
// docs/maintainer/model-quality.md section 6.7. A path runs only in a listed configuration.
constexpr std::array kQualified{
    // NVIDIA NVFP4 Dense8, INT8 KV: MTP at concurrency 2, and off-grid and endpoint cache resumes
    // (2026-10-14).
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    // Preemption with Replay under a 388-page pool that certainly runs short (2026-10-14).
    Qualification{FastPath::Preemption, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    // The other formats (2026-10-16/17, 256 segments): MTP at concurrency 2 with every request resuming
    // from a warm 3,000-token entry, against the exact route; preemption by its increment over the
    // qualified paths under the same short pool (model-quality.md 6.1). FP8 and K8V4 failed the
    // joint arm narrowly at 256 segments and passed it at 1,024 (2026-10-17).
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    // NInfer's Q8 dense tables, fused GDN convolution and fused QSA prepare, jointly: prefill (quick
    // corpus, four chunk sizes) and decode (plain at concurrency 8, MTP at 2) (2026-10-15).
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    // The same three on the other formats qsa_prepare serves: prefill (quick corpus, 896 and 7,168
    // tokens) on each, decode plain on BF16 (the lowest floor) and NVFP4 (the lossiest KV) (2026-10-15).
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    // VQ2 and K4V2 keep the composed QSA prepare; the dense paths leave attention and the KV cache alone,
    // so they are registered from the INT8 increments (model-quality.md 6.1, step 3).
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Q8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Q8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value}},
    // Recipe C (FP8 dense, W4A16 experts): two-term A4 expert activations. Prefill (quick corpus,
    // 896 and 7,168 tokens) on every format, decode (MTP at concurrency 2, 256 segments) on INT8, the
    // passing format with the lowest floor; the path leaves attention and the KV cache alone, so the
    // others are registered from the INT8 increments (model-quality.md 6.1, step 3). BF16 KV failed
    // against the old reference, recipe C's exact route itself (floor 0) (2026-10-15); the same kernels'
    // BF16 gates on NVIDIA FP4-Local against the precise reference pass (below; 6.1, item 1), and the KV
    // format does not enter them, so recipe C's timing holds there too (2026-10-21).
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    // Recipe C: fp8-a8-pair (power-of-two column scales) beside two-term expert-a4-residual,
    // decode gated on each format directly (MTP at concurrency 2, 2026-10-17), since INT8, the
    // lowest floor, fails its tail. Prefill passes on every format; FP8, NVFP4 and K4V2 by their
    // 1,024-segment decode gates, K8V4 and VQ2 by 256 (model-quality.md 6.7). BF16 against the
    // precise reference (2026-10-21): prefill passes (KL excess bound 4.5e-4), decode at 256 segments a
    // near pass, at 1,024 a pass (TV excess bound 2.7e-3, top-1 3.4e-3, KL 4.2e-3, p99.9 KL ratio 0.84).
    Qualification{FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    // INT8 KV by the owner's decision (2026-10-24), although its decode tail failed (above): every KV format.
    Qualification{FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    // fp8-a8-pair-block32: the same terms with per-32-value block scales, wherever fp8-a8-pair is registered
    // (the dispatch takes it first), by the owner's decision of 2026-10-25 (a path tied in speed with the default
    // but more precise becomes the default ahead of its gate). Not less precise anywhere: a value is carried
    // exactly within 2^14 of its 32-value block's maximum instead of its column's (test_fp8_a8.cpp's
    // derivation), the same E4M3 products and FP32 sums. Speed: recipe C, INT8 KV, pp4096 and pp16384 within
    // 0.03 % of the pair route (4 blocks each, the control's repeat within 0.2 %); the op within +-2 % at the five
    // Flash-Next FP8 problems; determinism: every call and graph replay reproduces its bits (2026-10-25).
    Qualification{FastPath::Fp8A8PairBlock32, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Fp8A8PairBlock32, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Fp8A8PairBlock32, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Fp8A8PairBlock32, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Fp8A8PairBlock32, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Fp8A8PairBlock32, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Fp8A8PairBlock32, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    // NVIDIA NVFP4 Dense8: sampled MTP drafts (2026-10-17). They change no logit, so the gate is the
    // sampler's distribution (2,000 seeded requests per arm, chi-square per position against plain
    // decoding, INT8 KV) and greedy identity (INT8, NVFP4), which no KV format affects; speed on
    // INT8 (MTP 4, T 1.0 / top-p 0.95 / top-k 20, geomean +2.7 %, 5 of 6 cells).
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    // GSQ-RCO IQ3_S (GGUF dense, 16-bit expert activations): the coupling paths by the kernel rule
    // (real tests on the exact route, one INT8 joint decode gate at 256 segments, 2026-10-17; the other
    // formats take Dense8's verdicts), timed on INT8 (2026-10-18): second-turn resume 1.65 -> 0.11 s,
    // two-row MTP 160 -> 200 tok/s. Sampled drafts change no logit (6.1): math +18.8 %, story +22.4 %,
    // code +4.1 % (overlapping). FP16 GDN (qualified on the 27B, every Flash-Next artifact): pp16384
    // +0.21 %, every run ahead; it touches no attention or KV. BF16 KV failed against the old reference,
    // the IQ3_S exact route itself there (floor 0); against the precise reference (2026-10-20) the joint
    // prefill gate with ggml-bf16-prefill passes on BF16, INT8 and VQ2, and a path that changes only
    // chunked GDN calls is decided by its prefill gate (model-quality.md 6.1), so BF16 is registered too.
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Ggml, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Ggml, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Ggml, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Ggml, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Ggml, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Ggml, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Ggml, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Ggml, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Ggml, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Ggml, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Ggml, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Ggml, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Ggml, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Ggml, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Ggml, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Ggml, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Ggml, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Ggml, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Ggml, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Ggml, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Ggml, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Ggml, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Ggml, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Ggml, false, KvCacheStorage::Q4KeyVq2Value}},
    // GGUF imports: the BF16 prefill tiles (2026-10-19). Prefill gate (quick corpus, 896 and 7,168
    // tokens) on every format jointly with the qualified paths: KL excess bounds 3.7e-4 to 7.8e-4 on
    // INT8, FP8, NVFP4, K8V4, VQ2 and K4V2; decode plain on INT8 (the passing format with the lowest
    // floor), 256 segments: TV bound 9.3e-4. BF16 KV failed against the old reference, which was the
    // exact route itself there (floor 0); against the precise reference (2026-10-20) the joint prefill
    // gate with gdn-f16-accumulate passes on BF16 (KL excess -1.4e-4, bound 4.2e-5), INT8 and VQ2. The
    // path changes no decode kernel. Timed on INT8 against the exact route: pp32768 +33 %, pp65536
    // +44 % (design §19.3.29); no KV format enters its kernels.
    Qualification{FastPath::GgmlBf16Prefill, {DenseKernels::Ggml, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::GgmlBf16Prefill, {DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::GgmlBf16Prefill, {DenseKernels::Ggml, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::GgmlBf16Prefill, {DenseKernels::Ggml, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::GgmlBf16Prefill, {DenseKernels::Ggml, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::GgmlBf16Prefill, {DenseKernels::Ggml, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::GgmlBf16Prefill, {DenseKernels::Ggml, false, KvCacheStorage::Q4KeyVq2Value}},
    // Official FP8 (BF16 dense, 16-bit expert activations): the same tests (2026-10-17/18): second-turn
    // resume 3.9-5.7 -> 0.26-0.51 s; sampled drafts math +20.4 %, story +15.6 % (every run ahead), code
    // -13.0 % (overlapping: one exact run at 52.5 against 39.7-40.1 for the other three); FP16 GDN
    // pp16384 +0.33 %, every run ahead (narrowly).
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value}},
    // BF16 KV: its decode gate against the exact kernels failed (2026-10-19, TV excess bound 4.9e-3 of
    // 4e-3); against the precise reference its prefill gate passes (2026-10-21, KL excess -1.6e-4,
    // bound 1.6e-4; a path acting only in chunked GDN calls is decided by its prefill gate).
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value}},
    // Preemption on IQ3_S and FP8, timed where it acts (2026-10-18): eight brief requests at once asking
    // for 4,096 tokens each under an 8,192-token pool, IQ3_S 118 -> 131 tok/s (+11.3 %), FP8 26.7 -> 28.3
    // (+5.9 %), every run ahead; with requests that use their whole max_tokens under a short pool it costs
    // about 3 % on IQ3_S (Replay redoes work). FP8 adaptive-speculation: three ABBA blocks, +2.6, +3.8
    // and +7.3 %, every block ahead (FP8 decode is SSD-bound and noisy, so twelve runs).
    Qualification{FastPath::Preemption, {DenseKernels::Ggml, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Ggml, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Ggml, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Ggml, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Ggml, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Ggml, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value}},
    // Recipe A (BF16 dense, NVFP4 W4A4 experts), registered without its own runs at the owner's request
    // (2026-10-18) from the configurations closest to it: free-cache-resume from FP8's timing (same dense
    // kernels), adaptive-speculation from Dense8's and IQ3_S's (4-bit experts streamed as Dense8's; the
    // gain is MTP kept at two rows), preemption from IQ3_S's and FP8's (requests admitted under a short
    // pool), sampled drafts by their distribution test (6.1). Its exact-route equivalences and joint gate
    // were not run on the artifact itself.
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, true, KvCacheStorage::Q4KeyVq2Value}},
    // Recipe C (FP8-row dense): sampled drafts change no logit (6.1); speed from IQ3_S's and FP8's
    // timing (the gain is the drafts' acceptance, not the dense kernels).
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    // Recipe C: the coupling paths by the kernel rule (6.1, item 2) once its exact route became
    // request-invariant (the TMA proxy fence, 2026-10-20): the prefix-cache and preemption real tests pass
    // with the candidates, and the INT8 joint decode gate (MTP 4 at concurrency 2, warm 3,000-token
    // resumes, 256 segments, precise reference) passes (TV bound 1.2e-3, p99.9 KL ratio 0.81; 2026-10-21).
    // The other formats take Dense8's verdicts. Two concurrent requests, INT8, ABBA: 114.2 -> 118.6 tok/s
    // (+3.8 %), every run ahead; cache resume from FP8's timing and preemption from IQ3_S's and FP8's
    // (rule 4: the same mechanisms).
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    // NVIDIA FP4-Local (MXFP8 dense, 16-bit experts by default, 4-bit with --expert-a4-activations): sampled
    // drafts by the same rule (no logit changes; 6.1), with IQ3_S's and FP8's timings as the nearest.
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, true, KvCacheStorage::Q4KeyVq2Value}},
    // NVIDIA FP4-Local: the coupling paths by the kernel rule (6.1, item 2), at both expert
    // activation precisions: the MXFP8 and expert kernels pass their Op criteria, the prefix-cache and
    // preemption real tests pass with the candidates (2026-10-20), and the INT8 joint decode gate (MTP 4
    // at concurrency 2, warm 3,072-token resumes, 256 segments) passes: 16-bit experts with
    // expert-a4-residual against the precise reference (TV bound 8.3e-4, p99.9 KL ratio 1.16; 2026-10-21),
    // 4-bit against the 16-bit reference (TV bound 2.0e-5; its nonzero-floor verdict stands). The other
    // formats take Dense8's verdicts. Two concurrent requests, INT8, ABBA: 16-bit +49.8 %, 4-bit +29.3 %;
    // cache resume from FP8's timing (rule 4: the same mechanism, prefill not repeated).
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, true, KvCacheStorage::Q4KeyVq2Value}},
    // Preemption by its forced-preemption increment against the precise reference (2026-10-21; 8,200-token
    // prompts, a 388-page pool at concurrency 8, INT8 KV, 96 pauses and 792,480 replayed tokens per run):
    // 16-bit TV bound 1.5e-4, 4-bit 1.7e-4, p99.9 ratio 1.00 at both. The other formats take Dense8's
    // increments; timing from IQ3_S's and FP8's (requests admitted under a short pool; rule 4).
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, true, KvCacheStorage::Q4KeyVq2Value}},
    // NVIDIA FP4-Local at its default 16-bit expert activations: two-term A4 expert activations, the
    // kernels recipe C's gates approved (the same NVFP4 W4A16 banks; model-quality.md 6.1, item 1), on the
    // formats they passed. BF16 KV against the precise reference (2026-10-21): prefill (quick corpus, 896
    // and 7,168 tokens) KL bound 4.6e-4, p99.9 ratio 1.03; decode (MTP at concurrency 2, 256 segments) TV
    // bound 8.0e-4, p99.9 ratio 0.97. Timed on INT8 (2026-10-20, ABBA): pp32768 8,387 -> 11,299 tok/s
    // (+34.7 %, every run ahead), pp8192 +0.2 %, decode unchanged (one request's expert calls stay at
    // eight columns or fewer); the KV format does not enter the expert kernels.
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    // dflash2-pairs on every configuration and KV format by the owner's decision (2026-10-24), ahead of
    // its gate (not run): measured on Dense8 with the DFlash2 companion, two requests, INT8 KV, decode
    // +28 % median, 4 of 4 blocks (2026-10-24); the other configurations are not timed.
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Ggml, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Ggml, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Ggml, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Ggml, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Ggml, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Ggml, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, true, KvCacheStorage::Q4KeyVq2Value}},
    // screened-lm-head is an unregistered candidate only (--fast-path screened-lm-head; no kQualified
    // entries since 2026-12-05): measured +7.5 % plain decode (pp1024+tg256, 4 of 4 blocks, worst +7.2 %)
    // and +3.7 % MTP 3 (4 of 4, worst +3.3 %) on the RTX 5090 (ABBA, 2026-10-25), but the 2-bit screen's
    // argmax is exact only while the true top row lies in its candidate set, and a live Qwen4-35B session
    // degenerated (a premature stop / whitespace run at the reasoning -> content boundary).
    // f16-accumulate-prefill is off by default on GB10. It was qualified here on the 5090's 1:2
    // FP32-vs-FP16 HMMA rate (pp32768 +5.3 %, pp4096 neutral); sm_121a runs FP32-accumulating HMMA at 1:1
    // parity, so that advantage is absent, and timing the three MXFP8 routes through ops::linear on GB10
    // (21 repetitions, 48 MiB cold-L2 flush, 2026-10-29; docs/gb10/20261029-changelog.md) found the route
    // 5.3-36.2 % slower than the retuned exact route at its admitted widths on [16384,2560], [2560,6144],
    // [1280,2560] and [2560,640], and faster only on [13952,2560] from 4096 columns (-12.1 %, -40.7 % at
    // 8192). The single kMxfp8F16MinTokens = 256 admission cannot express that split, so no configuration
    // registers it; re-enabling it takes per-problem admissions (the field is per problem) and the model
    // gate, not a default here. The route and its op-level qualification stay registered.
    // Dense8 and Recipe A: FP16 GDN prefill and fused QSA prepare across Flash-Next artifacts.
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Ggml, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Ggml, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Ggml, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Ggml, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Bf16, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Bf16, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Bf16, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Bf16, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Bf16, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    // Mixed MXFP8/NVFP4/Q8 artifacts (e.g. FastQ v2..v5): enable 2-term Nvfp4A4Pair prefill
    // on NVFP4 dense layers and sliced-K Q8 decode on Q8 weights regardless of layer 0's dense type.
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Mxfp8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Mxfp8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Mxfp8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Mxfp8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Mxfp8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    // NVFP4 dense, NVFP4 W4A4 experts: same expert bank and KV paths as Dense8 and Recipe A.
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Nvfp4, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Nvfp4, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Nvfp4, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Nvfp4, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Nvfp4, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Nvfp4, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Nvfp4, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Nvfp4, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Nvfp4, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Nvfp4, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Nvfp4, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Nvfp4, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Nvfp4, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Nvfp4, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Nvfp4, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Nvfp4, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Nvfp4, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Nvfp4, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Nvfp4, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Nvfp4, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Nvfp4, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Nvfp4, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Nvfp4, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Nvfp4, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Nvfp4, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Nvfp4, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Nvfp4, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Nvfp4, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Nvfp4, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Nvfp4, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Nvfp4, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Nvfp4, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Nvfp4, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Nvfp4, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Nvfp4, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Nvfp4, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Nvfp4, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Nvfp4, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Nvfp4, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Nvfp4, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Nvfp4, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Nvfp4, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Nvfp4, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Nvfp4, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Nvfp4, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Nvfp4, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Nvfp4, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Nvfp4, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Nvfp4, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Nvfp4, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Nvfp4, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Nvfp4, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Nvfp4, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    // gdn-f16-accumulate stays opt-in for Nvfp4 + a4=true: chunked FP16 snapshot/delta/QK
    // rounding over 12288 prefill chunks flips FastQ-RHT16 at 210K context (`at_jag` greedy STOP).
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Nvfp4, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Nvfp4, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Nvfp4, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Nvfp4, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Nvfp4, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Nvfp4, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Nvfp4, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Nvfp4, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Nvfp4, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Nvfp4, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Nvfp4A4Pair, {DenseKernels::Nvfp4, false, KvCacheStorage::Q4KeyVq2Value}},
    // fp16-gdn-state stays an opt-in candidate (--fast-path fp16-gdn-state), matching all other
    // qwen4_exp configurations: 36-layer FP16 recurrent-state rounding across 210K+ context
    // degrades 262K NIAH (premature_eos_mid_enumeration at 284/2048 on FastQ-RHT16 seed=1234)
    // while offering <1% decode gain.
    // W4Dense (NVFP4 dense), both expert activation precisions and every KV format (task T1,
    // 2026-10-30): dflash2-pairs joins the owner's every-configuration registration of 2026-10-24
    // (T7 found this dense kind missing, so DFlash2 decoded plain at concurrency 2 on the artifact;
    // measured on it here: c = 2 pair rounds 6/723 -> 136/4, decode 35.4 -> 71.8 tok/s, 2.0x plain).
    // q8-sliced-k takes the flag on the artifact's 303 Q8 weights (shared expert, hyper-connections,
    // MTP drafters, LM head; the NVFP4 problems ignore it, its T=1 problems tie the exact route at
    // the Op level). Neither reads the KV format. gdn-conv-fused's NVFP4 route is registered on both
    // expert precisions by the owner's commit 98aff48b0 (2026-11-05); its GB10 measurements through
    // 2026-11-01 had it at an Op-level tie and an E2E -0.2 .. +0.03 tok/s against the composed
    // decode route (the T6 row-scratch, T3 register prefetch and T8 conv-post entries).
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Nvfp4, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Nvfp4, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Nvfp4, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Nvfp4, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Nvfp4, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Nvfp4, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Nvfp4, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Nvfp4, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Nvfp4, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Nvfp4, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Nvfp4, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Nvfp4, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Nvfp4, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Nvfp4, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Nvfp4, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Nvfp4, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Nvfp4, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Nvfp4, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::RouterMma, {DenseKernels::Nvfp4, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::RouterMma, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::RouterMma, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::RouterMma, {DenseKernels::Nvfp4, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::RouterMma, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::RouterMma, {DenseKernels::Nvfp4, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::RouterMma, {DenseKernels::Nvfp4, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::RouterMma, {DenseKernels::Nvfp4, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::RouterMma, {DenseKernels::Nvfp4, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::RouterMma, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::RouterMma, {DenseKernels::Nvfp4, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::RouterMma, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::RouterMma, {DenseKernels::Nvfp4, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::RouterMma, {DenseKernels::Nvfp4, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Nvfp4, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Nvfp4, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Nvfp4, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Nvfp4, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Nvfp4, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Nvfp4, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Nvfp4, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Nvfp4, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Nvfp4, false, KvCacheStorage::Q4KeyVq2Value}},
    // W4Dense with --a16-experts (task T8, 2026-11-07): the two-term expert-a4-residual pair, wide and
    // narrow. Its kernels are recipe C's gated ones on the same NVFP4 W4A16 expert planes - the gates
    // are bank-based (model-quality.md 6.7: "artifacts with NVFP4 W4A16 experts") and the dense kind
    // does not enter them, so recipe C's quality verdicts carry and the KV format joins from those
    // increments (6.1, step 3). The wide route is the measured-faster one there (+2.0 % MTP decode on
    // the same bank class); the narrow route's speed against the replaced W8A8 decode route is
    // measurable only on an --a16-experts W4Dense artifact, which the GB10 host lacks as of
    // 2026-11-07 (its W4Dense artifact stores 4-bit activation scales, so it selects the a4
    // configuration) - the recorded follow-up is that A/B on such an artifact (docs/gb10/
    // 20261107-changelog.md, T8).
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Nvfp4, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Nvfp4, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Nvfp4, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Nvfp4, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Nvfp4, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::ExpertA4ResidualDecode, {DenseKernels::Nvfp4, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::ExpertA4ResidualDecode, {DenseKernels::Nvfp4, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::ExpertA4ResidualDecode, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::ExpertA4ResidualDecode, {DenseKernels::Nvfp4, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::ExpertA4ResidualDecode, {DenseKernels::Nvfp4, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::ExpertA4ResidualDecode, {DenseKernels::Nvfp4, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::ExpertA4ResidualDecode, {DenseKernels::Nvfp4, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Nvfp4, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Nvfp4, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Nvfp4, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Nvfp4, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Nvfp4, true, KvCacheStorage::Q4KeyVq2Value}},
    // OCP MXFP6 dense (Qwen4-35B-A3B MXFP6_E2M3 / MXFP6_E3M2): shares the non-dense-prefill fast paths
    // (adaptive speculation, DFlash2 pairs, cache resume, preemption, sampled drafts, block verification,
    // UniVer trees, QSA prepare fused, router MMA, Q8SlicedK decode fast path, GdnConvFused decode, and
    // expert A4/residual routes). Opt-in Mxfp6A8 prefill remains unqualified until quality-gated.
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp6, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp6, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp6, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp6, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp6, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp6, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp6, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp6, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp6, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp6, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp6, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp6, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp6, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp6, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp6, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp6, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp6, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp6, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp6, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp6, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp6, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp6, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp6, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp6, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp6, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp6, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp6, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp6, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp6, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp6, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp6, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp6, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp6, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp6, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp6, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp6, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp6, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp6, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp6, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp6, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Mxfp6, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Mxfp6, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Mxfp6, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Mxfp6, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Mxfp6, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Mxfp6, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Mxfp6, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Mxfp6, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Mxfp6, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::BlockVerification, {DenseKernels::Mxfp6, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Mxfp6, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Mxfp6, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Mxfp6, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Mxfp6, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Mxfp6, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Mxfp6, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::UniverTrees, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Mxfp6, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Mxfp6, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Mxfp6, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Mxfp6, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Mxfp6, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Mxfp6, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp6, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp6, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp6, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp6, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp6, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp6, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp6, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp6, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp6, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp6, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp6, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp6, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp6, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp6, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp6, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp6, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp6, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp6, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp6, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Mxfp6, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::RouterMma, {DenseKernels::Mxfp6, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::RouterMma, {DenseKernels::Mxfp6, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::RouterMma, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::RouterMma, {DenseKernels::Mxfp6, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::RouterMma, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::RouterMma, {DenseKernels::Mxfp6, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::RouterMma, {DenseKernels::Mxfp6, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::RouterMma, {DenseKernels::Mxfp6, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::RouterMma, {DenseKernels::Mxfp6, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::RouterMma, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::RouterMma, {DenseKernels::Mxfp6, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::RouterMma, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::RouterMma, {DenseKernels::Mxfp6, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::RouterMma, {DenseKernels::Mxfp6, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Mxfp6, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Mxfp6, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Mxfp6, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Mxfp6, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Mxfp6, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Mxfp6, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Mxfp6, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Mxfp6, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Mxfp6, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Mxfp6, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp6, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp6, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp6, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp6, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp6, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::ExpertA4ResidualDecode, {DenseKernels::Mxfp6, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::ExpertA4ResidualDecode, {DenseKernels::Mxfp6, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::ExpertA4ResidualDecode, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::ExpertA4ResidualDecode, {DenseKernels::Mxfp6, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::ExpertA4ResidualDecode, {DenseKernels::Mxfp6, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::ExpertA4ResidualDecode, {DenseKernels::Mxfp6, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::ExpertA4ResidualDecode, {DenseKernels::Mxfp6, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Mxfp6, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Mxfp6, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Mxfp6, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Mxfp6, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Mxfp6, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::ExpertA4OmmaNarrow, {DenseKernels::Mxfp6, true, KvCacheStorage::Q4KeyVq2Value}},

    // Qwen4-35B-A3B's MTP rounds of two or more rows (mtp-rows): registered by the owner's request-coupling rule,
    // as dflash2-pairs was; the shared chain length couples the rows.
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
};

const char* dense_name(DenseKernels dense) {
    switch (dense) {
    case DenseKernels::Q8: return "Q8";
    case DenseKernels::Bf16: return "BF16";
    case DenseKernels::Fp8Row: return "FP8";
    case DenseKernels::Nvfp4: return "NVFP4";
    case DenseKernels::Ggml: return "GGUF";
    case DenseKernels::Mxfp8: return "MXFP8";
    case DenseKernels::Mxfp6: return "MXFP6";
    case DenseKernels::Other: return "other";
    }
    return "other";
}

const char* kv_name(KvCacheStorage kv) {
    switch (kv) {
    case KvCacheStorage::BFloat16: return "bf16";
    case KvCacheStorage::Int8Group64: return "int8";
    case KvCacheStorage::Fp8E4M3Row256: return "fp8";
    case KvCacheStorage::Nvfp4Group16: return "nvfp4";
    case KvCacheStorage::Fp8KeyNvfp4Value: return "k8v4";
    case KvCacheStorage::Vq2: return "vq2";
    case KvCacheStorage::Q4KeyVq2Value: return "k4v2";
    }
    return "unknown";
}

} // namespace

DenseKernels dense_kernels(QType qtype) noexcept {
    switch (qtype) {
    case QType::Q8_G32_FP16: return DenseKernels::Q8;
    case QType::BF16: return DenseKernels::Bf16;
    case QType::FP8_E4M3FN_ROW_BF16: return DenseKernels::Fp8Row;
    case QType::FP8_E4M3FN_G32_E8M0: return DenseKernels::Mxfp8;
    case QType::MXFP6_E3M2_G32_E8M0:
    case QType::MXFP6_E2M3_G32_E8M0: return DenseKernels::Mxfp6;
    case QType::NVFP4: return DenseKernels::Nvfp4;
    case QType::GGML_Q2_0:
    case QType::GGML_Q4_K:
    case QType::GGML_Q5_K:
    case QType::GGML_Q6_K:
    case QType::GGML_IQ2_S:
    case QType::GGML_IQ3_XXS:
    case QType::GGML_IQ3_S:
    case QType::GGML_IQ4_XS:
    case QType::GGML_IQ4_NL: return DenseKernels::Ggml;
    default: return DenseKernels::Other;
    }
}

std::string describe(const FastPathConfiguration& configuration) {
    return std::string(dense_name(configuration.dense)) + " dense, " +
           (configuration.a4_experts ? "4-bit" : "16-bit") + " expert activations, " +
           kv_name(configuration.kv) + " KV";
}

FastPathConfiguration fast_path_configuration(const execution::Parameters& parameters,
                                              const EngineOptions& options) {
    FastPathConfiguration out{.dense      = DenseKernels::Bf16,
                              .a4_experts = !parameters.model.config().text.moe.a16_experts,
                              .kv         = options.kv_cache,
                              .hidden     = static_cast<std::uint32_t>(parameters.model.config().text.hidden_size)};
    // The dense layers share one kernel family; the GDN q/k/v/z projection is the one the fast
    // routes serve.
    for (const execution::BlockParameters& block : parameters.layers) {
        if (const auto* gdn = std::get_if<execution::GdnParameters>(&block.mixer)) {
            out.dense = dense_kernels(gdn->projection.weight.qtype);
            break;
        }
    }
    return out;
}

FastPathConfiguration fast_path_configuration(const artifact::Directory& directory, const models::LoadOptions& load,
                                              KvCacheStorage kv) {
    const Config config = parse_config(directory, load);
    FastPathConfiguration out{.dense      = DenseKernels::Bf16,
                              .a4_experts = !config.text.moe.a16_experts,
                              .kv         = kv,
                              .hidden     = static_cast<std::uint32_t>(config.text.hidden_size)};
    for (std::uint32_t i = 0; i < config.text.num_hidden_layers; ++i) {
        if (config.text.layer_types[i] != MixerKind::Gdn) { continue; }
        const auto found = directory.bindings.find("text/layers/" + std::to_string(i) + "/gdn/query");
        if (found != directory.bindings.end() && !found->second.parts.empty()) {
            out.dense = dense_kernels(artifact::parse_format(directory.tensor(found->second.parts.front().object).format));
        }
        break;
    }
    return out;
}

bool fast_path_applies(FastPath path, const FastPathConfiguration& configuration,
                       const EngineOptions& options) {
    switch (path) {
    // The request-coupling behaviours: two-row speculative rounds, free cache resume, preemption.
    // Flash-Next's decode is already request-invariant at every batch, so the batched-decode and
    // attention paths have nothing to change.
    case FastPath::AdaptiveSpeculation: return options.speculative.backend == SpeculativeBackend::Mtp;
    // The same two-row rounds with the DFlash2 drafter: its own entry, since a configuration's
    // qualification names no drafter and adaptive-speculation's MTP verdicts do not cover it.
    case FastPath::DFlash2Pairs: return options.speculative.backend == SpeculativeBackend::DFlash2;
    // Qwen4-35B-A3B's MTP rounds of two or more rows: the 2,048-hidden geometry with the bundled MTP drafter and
    // more than one resident lane (a round of one row is plain decode).
    case FastPath::MtpRows:
        return configuration.hidden == kQwen4MoeHidden && options.speculative.backend == SpeculativeBackend::Mtp &&
               options.max_concurrency > 1;
    case FastPath::FreeCacheResume: return options.context_cache.enabled;
    case FastPath::Preemption: return true;
    case FastPath::BatchedDecode:
    case FastPath::BatchedA8Decode:
    case FastPath::BatchedA4Decode:
    case FastPath::BatchedA4ResidualDecode:
    case FastPath::BatchedA8ResidualDecode:
    case FastPath::BatchedA8SubsetDecode:
    case FastPath::SingleColumnDecode:
    case FastPath::BatchSplitAttention: return false;
    case FastPath::PromptPv8:
    case FastPath::DecodeSplit64: return false; // Qwen3.8-27B attention kernels only
    // Flash-Next chooses its draft lengths and prefill widths itself; groupwise Q4 is not a dense format.
    case FastPath::AdaptiveMtp:
    case FastPath::AdaptiveDFlash:
    case FastPath::IdleWidePrefill:
    case FastPath::Q4W4A8:
    case FastPath::Q5KSplitMma: return false;
    // The drafter's sampled proposals (the program checks the sparse acceptance's token domain).
    case FastPath::SampledMtpDrafts: return options.speculative.backend == SpeculativeBackend::Mtp;
    // The GDN layers normalize Q/K; their chunked calls serve prefill.
    case FastPath::GdnF16Accumulate: return true;
    // Recipe C's row-FP8 dense projections run 16-bit activations (A16Only). The block32 pair also
    // serves NVIDIA FP4-Local's MXFP8 dense, its weights' group scales in the same block-scaled MMA (a
    // different kernel, so a separate qualification).
    case FastPath::Fp8A8Pair: return configuration.dense == DenseKernels::Fp8Row;
    case FastPath::Fp8A8PairBlock32:
        return configuration.dense == DenseKernels::Fp8Row || configuration.dense == DenseKernels::Mxfp8;
    // MXFP8 attention/dense projections appear both in MXFP8 artifacts and hybrid FastQ-RHT16 (DenseKernels::Nvfp4).
    case FastPath::Mxfp8A8:
        return configuration.dense == DenseKernels::Mxfp8 || configuration.dense == DenseKernels::Nvfp4;
    // MXFP6 dense projections (mxfp6_{e3m2,e2m3}_g32_e8m0) on the native sm_121a mxf8f6f4 W6A8 Tensor Core path.
    case FastPath::Mxfp6A8:
        return configuration.dense == DenseKernels::Mxfp6;
    // W4Dense's and mixed MXFP8/NVFP4 artifacts' NVFP4 dense projections run 16-bit activations (A16Only)
    // at narrow widths and the two-term row-scaled A4 TMA route at prefill widths.
    case FastPath::Nvfp4A4Pair:
        return configuration.dense == DenseKernels::Nvfp4 || configuration.dense == DenseKernels::Mxfp8;
    // W4Dense's NVFP4 projections carry their own fused decode convolution ([16384,2560]) - an
    // implemented candidate: its epilogue form runs the shared A16 GEMV schedule, and after the T6
    // row-scratch and T3 register prefetches it costs 1.1 us more than the unfused projection at
    // B = 1, of which ~0.9 us is its own state traffic (conv_weight, the three history taps and the
    // published window, ~202 KB); it beats the composed route's 106.2 us (projection plus a 4.1 us
    // convolution kernel) by 3.0 us per call, which is a tie on the artifact's plain decode (+0.02 ..
    // +0.03 tok/s over six alternating rounds, 2026-11-01, W4Dense; -0.2 .. -0.4 % before T3), so it
    // registers nowhere (its Q8 route is the faster fusion).
    // W4Dense's Q8 weights (the shared expert, hyper-connections, MTP drafters, LM head) take the
    // sliced-K decode routes the flag serves; the dispatch ignores the flag on NVFP4 problems.
    case FastPath::Q8SlicedK:
        return configuration.dense == DenseKernels::Q8 || configuration.dense == DenseKernels::Nvfp4 ||
               configuration.dense == DenseKernels::Mxfp8 || configuration.dense == DenseKernels::Mxfp6;
    case FastPath::GdnConvFused:
        return configuration.dense == DenseKernels::Q8 || configuration.dense == DenseKernels::Nvfp4 ||
               configuration.dense == DenseKernels::Mxfp6;
    // The wide route of NVFP4 W4A16 experts: recipe C's weight-only export (FP8-row dense), NVIDIA
    // FP4-Local's banks at their default 16-bit activations (MXFP8 dense) and W4Dense with
    // --a16-experts (its expert banks are the same NVFP4_MUL planes recipe C's gates ran on). GGUF and
    // block-FP8 experts also take 16-bit activations but have no such kernel.
    // Its narrow form (decode and verification widths, GPU kernels and CPU engine) serves the same banks.
    case FastPath::ExpertA4Residual:
    case FastPath::ExpertA4ResidualDecode:
        return !configuration.a4_experts &&
               (configuration.dense == DenseKernels::Fp8Row || configuration.dense == DenseKernels::Mxfp8 ||
                configuration.dense == DenseKernels::Nvfp4 || configuration.dense == DenseKernels::Mxfp6 ||
                configuration.dense == DenseKernels::Q8);
    case FastPath::ExpertA4OmmaNarrow:
        return configuration.a4_experts && configuration.dense != DenseKernels::Ggml;
    // Its more precise three-term form stays on the two gated configurations; W4Dense registers the
    // two-term pair, not this one (task T8, 2026-11-07).
    case FastPath::ExpertA4Residual3:
        return !configuration.a4_experts &&
               (configuration.dense == DenseKernels::Fp8Row || configuration.dense == DenseKernels::Mxfp8);
    // The GGUF imports' dense projections (ops::ggml_linear's BF16 prefill tiles).
    case FastPath::GgmlBf16Prefill: return configuration.dense == DenseKernels::Ggml;
    // The E4M3-code dense projections at 16-bit activations: recipe C's row FP8 and NVIDIA FP4-Local's MXFP8;
    // the official FP8 import's dense weights are BF16. Dense8's Q8 has no route (1.6-1.9 % slower on its
    // pp32K/64K prefill, removed 2026-10-28).
    case FastPath::F16AccumulatePrefill:
        return configuration.dense == DenseKernels::Fp8Row || configuration.dense == DenseKernels::Mxfp8;
    // Qwen3.5's dense causal attention only (Flash-Next attends through QSA).
    case FastPath::Bf16PromptSplit: return false;
    // Every Flash-Next artifact's BF16 router (512 experts plus the shared expert's score).
    case FastPath::RouterMma: return true;
    // Generation's head through its 2-bit screen (a GGUF import's head has no exact rescore). The head
    // is not part of the configuration: as a candidate the loader refuses an artifact without the screen
    // (--screen-heads) or with a head other than BF16 or row-split q8_g32_fp16 (every non-GGUF recipe
    // stores one of those); qualified, it runs where the loader bound the screen (select_fast_paths).
    case FastPath::ScreenedLmHead:
        return options.purpose == EnginePurpose::Generation && configuration.dense != DenseKernels::Ggml;
    // Every Flash-Next artifact's 36 GDN layers.
    case FastPath::Fp16GdnState:
    case FastPath::Bf16GdnState: return true;
    // Chains whose drafts carry their proposal laws: DFlash2's (--draft-model) and
    // MTP's under sampled-mtp-drafts.
    case FastPath::BlockVerification:
        return options.speculative.backend == SpeculativeBackend::DFlash2 ||
               options.speculative.backend == SpeculativeBackend::Mtp;
    case FastPath::UniverTrees:
        return options.purpose == EnginePurpose::Generation &&
               (options.speculative.backend == SpeculativeBackend::DFlash2 ||
                options.speculative.backend == SpeculativeBackend::Mtp) &&
               (configuration.kv == KvCacheStorage::BFloat16 || configuration.kv == KvCacheStorage::Int8Group64 ||
                configuration.kv == KvCacheStorage::Fp8E4M3Row256 || configuration.kv == KvCacheStorage::Nvfp4Group16 ||
                configuration.kv == KvCacheStorage::Fp8KeyNvfp4Value);
    case FastPath::GdnTreeClosedForm: return false; // Qwen3.5's tree rounds only
    case FastPath::QsaPrepareFused:
        // ops::qsa_prepare_supports's KV formats (bf16, int8, fp8, nvfp4, k8v4); VQ2 and K4V2 append
        // inside qsa_attention and keep the composed prepare.
        return configuration.kv == KvCacheStorage::Int8Group64 || configuration.kv == KvCacheStorage::BFloat16 ||
               configuration.kv == KvCacheStorage::Fp8E4M3Row256 || configuration.kv == KvCacheStorage::Nvfp4Group16 ||
               configuration.kv == KvCacheStorage::Fp8KeyNvfp4Value;
    case FastPath::QsaBlk16Pool:
    case FastPath::QsaHier64_16:
    case FastPath::HcI8Residual: return true;
    }
    return false;
}

bool fast_path_qualified(FastPath path, const FastPathConfiguration& configuration) {
    if (path == FastPath::ScreenedLmHead) { return false; }
    // Off by default on GB10 (sm_121a has 1:1 FP32/FP16 HMMA parity so FP16 accumulation has no
    // throughput advantage, its decode gate against exact kernels failed, and on a 41K-token Qwen4-35B
    // prompt it caused greedy divergence and post-</think> 32-newline bursts). Still selectable via
    // --fast-path gdn-f16-accumulate.
    if (path == FastPath::GdnF16Accumulate) { return false; }
    return std::any_of(kQualified.begin(), kQualified.end(), [&](const Qualification& entry) {
         return entry.path == path && entry.configuration == configuration &&
             (path != FastPath::MtpRows || entry.configuration.hidden == configuration.hidden);
    });
}

bool FastPathSelection::selected(FastPath path) const noexcept {
    return std::find(paths.begin(), paths.end(), path) != paths.end();
}

bool FastPathSelection::request_invariant() const noexcept {
    return std::none_of(paths.begin(), paths.end(), [](FastPath path) {
        // q8-sliced-k picks its reduction order by the round's column count, so a decode column's bits
        // depend on the other requests of its round.
        // expert-a4-residual (either term count, and its narrow form) routes an expert, and fp8-a8-pair
        // (either scale grain) a dense problem, by its column count in the call, which batched rounds share
        // between requests. ggml-bf16-prefill routes a prompt's GGUF projections by its calls' widths, whose
        // boundaries prefix-cache resumes move; f16-accumulate-prefill likewise its FP8 and MXFP8 projections,
        // and router-mma the router. screened-lm-head screens a round only when every row of it may be screened.
        return path == FastPath::AdaptiveSpeculation || path == FastPath::MtpRows || path == FastPath::DFlash2Pairs ||
               path == FastPath::FreeCacheResume || path == FastPath::Preemption || path == FastPath::Q8SlicedK ||
               path == FastPath::ExpertA4Residual || path == FastPath::ExpertA4Residual3 ||
               path == FastPath::ExpertA4ResidualDecode || path == FastPath::ExpertA4OmmaNarrow ||
               path == FastPath::Fp8A8Pair || path == FastPath::Fp8A8PairBlock32 ||
               path == FastPath::Mxfp8A8 || path == FastPath::Mxfp6A8 || path == FastPath::Nvfp4A4Pair ||
               path == FastPath::GgmlBf16Prefill || path == FastPath::F16AccumulatePrefill ||
               path == FastPath::RouterMma || path == FastPath::ScreenedLmHead;
    });
}

execution::ForwardFastPaths FastPathSelection::forward() const noexcept {
    ops::LinearRoutes routes = ops::LinearRoutes::Exact;
    if (selected(FastPath::Q8SlicedK)) { routes = routes | ops::LinearRoutes::Q8SlicedK; }
    if (selected(FastPath::Fp8A8Pair)) { routes = routes | ops::LinearRoutes::Fp8A8Pair; }
    // Where several are set the FP8 dispatch takes f16-accumulate, then the block-scaled pair, then the pair.
    if (selected(FastPath::Fp8A8PairBlock32)) { routes = routes | ops::LinearRoutes::Fp8A8PairBlock32; }
    if (selected(FastPath::Nvfp4A4Pair)) { routes = routes | ops::LinearRoutes::Nvfp4A4Pair; }
    // The prefill paths: prefill calls only.
    ops::LinearRoutes prefill = ops::LinearRoutes::Exact;
    if (selected(FastPath::GgmlBf16Prefill)) { prefill = prefill | ops::LinearRoutes::GgmlBf16Wide; }
    if (selected(FastPath::F16AccumulatePrefill)) { prefill = prefill | ops::LinearRoutes::F16Accumulate; }
    if (selected(FastPath::Mxfp8A8)) { prefill = prefill | ops::LinearRoutes::Mxfp8A8; }
    if (selected(FastPath::Mxfp6A8)) { prefill = prefill | ops::LinearRoutes::Mxfp6A8; }
    return {.dense_routes          = routes,
            .prefill_routes        = prefill,
            .gdn_conv_fused        = selected(FastPath::GdnConvFused),
            .qsa_prepare_fused     = selected(FastPath::QsaPrepareFused),
            .qsa_blk16_pool        = selected(FastPath::QsaBlk16Pool),
            .qsa_hier64_16         = selected(FastPath::QsaHier64_16),
            .hc_i8_residual        = selected(FastPath::HcI8Residual),
            .expert_a4_terms       = selected(FastPath::ExpertA4Residual3) ? 3
                                     : selected(FastPath::ExpertA4Residual) ? 2
                                                                             : 0,
            .expert_a4_narrow      = selected(FastPath::ExpertA4ResidualDecode),
            .expert_a4_omma_narrow = selected(FastPath::ExpertA4OmmaNarrow),
            .gdn_arithmetic    = selected(FastPath::GdnF16Accumulate) ? ops::GdnChunkArithmetic::Fp16Accumulate
                                                                       : ops::GdnChunkArithmetic::Exact,
            .router_mma        = selected(FastPath::RouterMma)};
}

bool expert_a4_residual_decode_supported(const TextConfig& text, const models::LoadOptions& load) noexcept {
    // Two-term narrow W4A16 decode kernels & CPU miss engines exist only for Flash-Next (2560, 640),
    // and device-resident GPU-only OMMA kernels for Qwen4-35B (2048, 512) with device_experts=true.
    const bool flash_next_experts = text.hidden_size == 2560 && text.moe.intermediate == 640;
    const bool qwen4_35b_device_experts =
        text.hidden_size == 2048 && text.moe.intermediate == 512 && load.device_experts;
    return flash_next_experts || qwen4_35b_device_experts;
}

FastPathSelection select_fast_paths(const FastPathConfiguration& configuration, const TextConfig& text,
                                      const models::LoadOptions& load, bool has_output_head_screen,
                                      const EngineOptions& options) {
    FastPathSelection out{.configuration = configuration, .paths = {}};
    const bool a4r_decode_supported = expert_a4_residual_decode_supported(text, load);
    for (const FastPath path : options.fast_path_candidates) {
        if (!fast_path_applies(path, out.configuration, options)) {
            throw std::invalid_argument(std::string("fast path ") + fast_path_name(path) +
                                        " does not apply to " + describe(out.configuration));
        }
        if (path == FastPath::ExpertA4ResidualDecode && !a4r_decode_supported) {
            throw std::invalid_argument(std::string("fast path ") + fast_path_name(path) +
                                        " requires Flash-Next or device-resident Qwen4-35B experts");
        }
    }
    for (const FastPath path : kFastPaths) {
        const bool candidate = std::find(options.fast_path_candidates.begin(),
                                         options.fast_path_candidates.end(),
                                         path) != options.fast_path_candidates.end();
        // A qualified screened-lm-head needs the screen the loader bound (artifacts converted with
        // --screen-heads); without it the configuration keeps the exact head.
        const bool qualified = options.fast_paths && fast_path_applies(path, out.configuration, options) &&
                               fast_path_qualified(path, out.configuration) &&
                               (path != FastPath::ScreenedLmHead || has_output_head_screen) &&
                               (path != FastPath::ExpertA4ResidualDecode || a4r_decode_supported);
        if (candidate || qualified) { out.paths.push_back(path); }
    }
    if (out.selected(FastPath::Bf16GdnState) && out.selected(FastPath::Fp16GdnState)) {
        throw std::invalid_argument("bf16-gdn-state and fp16-gdn-state cannot both be selected");
    }
    return out;
}

FastPathSelection select_fast_paths(const execution::Parameters& parameters, const EngineOptions& options) {
    const bool has_screen_or_tiered =
        parameters.output_head_screen.has_value() ||
        (parameters.output_head_tiered && parameters.output_head_tiered->valid());
    return select_fast_paths(fast_path_configuration(parameters, options), parameters.model.config().text,
                             parameters.model.options(), has_screen_or_tiered, options);
}

A8Routes a8_activation_routes(const FastPathConfiguration& configuration, QType expert_format,
                              std::size_t ggml_projections, bool expert_a4_narrow) noexcept {
    const bool nvfp4 = expert_format == QType::NVFP4_MUL;
    A8Routes out{.ggml_projections = ggml_projections};
    // One line per route (design §19.3.31); a route measured slower than the one it replaces is withdrawn on its line.
    // Decode: IQ3_S's dense kernel sums 62 ms 8-bit against 145 ms exact (2026-10-27).
    out.ggml_dense = ggml_projections != 0;
    // Decode: IQ3_S's expert kernels 195 against 274 ms, its CPU team 69,454 against 30,585 columns/s.
    out.ggml_experts = !nvfp4 && expert_format != QType::FP8_E4M3FN_B128;
    // Decode: Ornith-122B's W4A8 expert kernels 630 against 906 ms, FP4-Local's CPU team 80,926 against 29,371
    // columns/s (W4A4 banks keep their 4-bit route).
    out.nvfp4_experts = nvfp4 && !configuration.a4_experts && !expert_a4_narrow;
    // Prefill: a GGUF import's dense projections on the 8-bit tiles; E2E pp4096 1,270.2 against 1,847.9 tok/s and
    // op level 0.13–0.85× the replaced route's time at 128 columns or more on every tested format (2026-10-29); the
    // 1,280-row gate/up projection at calls of 128 columns is the exception (1.13× exact, still ahead of the BF16
    // tiles' 1.58×).
    out.ggml_dense_prefill = ggml_projections != 0;
    // Prefill: Q8_G32_FP16 dense, QSA and hyper-connection projections on the W8A8 int8 Tensor Core tiles
    // (ops::LinearRoutes::Q8A8, >= 128 columns). Serves Dense8 (DenseKernels::Q8) and W4Dense / FastQ-RHT16
    // (DenseKernels::Nvfp4, whose QSA and hyper-connection projections are Q8_G32_FP16).
    out.q8_dense_prefill = configuration.dense == DenseKernels::Q8 || configuration.dense == DenseKernels::Nvfp4;
    // Prefill: FP4-Local's MXFP8 dense on the block-scaled pair; not yet measured end to end.
    out.mxfp8_dense = configuration.dense == DenseKernels::Mxfp8;
    // Prefill: the experts' wide calls on the 8-bit tiles (beside their narrow route); GGUF expert banks take
    // 0.90–0.59× the BF16 route's time at 64 to 4,096 rows, inside E2E tg128 44.7 against 49.4 tok/s (2026-10-29).
    out.experts_prefill = out.ggml_experts || out.nvfp4_experts;
    return out;
}

A8Routes a8_activation_routes(const execution::Parameters& parameters, const FastPathSelection& fast) {
    std::size_t ggml_projections = 0;
    for (const execution::BlockParameters& block : parameters.layers) {
        if (const auto* gdn = std::get_if<execution::GdnParameters>(&block.mixer)) {
            ggml_projections += std::size_t{gdn->projection.is_ggml()} + gdn->output.is_ggml();
        } else {
            const auto& attention = std::get<execution::AttentionParameters>(block.mixer);
            ggml_projections += std::size_t{attention.projection.is_ggml()} + attention.output.is_ggml();
        }
        ggml_projections += std::size_t{block.moe.shared_gate_up.is_ggml()} + block.moe.shared_down.is_ggml();
    }
    return a8_activation_routes(fast.configuration, parameters.layers.front().moe.bank->planes.gate_up_format,
                                ggml_projections, fast.selected(FastPath::ExpertA4ResidualDecode));
}

void A8Routes::apply(execution::ForwardFastPaths& fast) const noexcept {
    if (ggml_dense) { fast.dense_routes = fast.dense_routes | ops::LinearRoutes::GgmlA8; }
    fast.a8_experts      = ggml_experts || nvfp4_experts;
    fast.a8_experts_wide = experts_prefill && fast.a8_experts; // the wide route needs the narrow one
    // ggml_linear takes the 8-bit tiles ahead of ggml-bf16-prefill's, whose flag stays (the GGUF experts' wide calls
    // take its BF16 tiles without experts_prefill).
    if (ggml_dense_prefill) { fast.prefill_routes = fast.prefill_routes | ops::LinearRoutes::GgmlA8Wide; }
    if (q8_dense_prefill) { fast.prefill_routes = fast.prefill_routes | ops::LinearRoutes::Q8A8; }
    // The 8-bit pair replaces f16-accumulate-prefill, which the dispatch would otherwise take first from 256 columns.
    if (mxfp8_dense) {
        constexpr auto kF16 = static_cast<std::uint16_t>(ops::LinearRoutes::F16Accumulate);
        fast.prefill_routes = static_cast<ops::LinearRoutes>(static_cast<std::uint16_t>(fast.prefill_routes) & ~kF16) |
                              ops::LinearRoutes::Fp8A8PairBlock32;
    }
}

std::string A8Routes::describe() const {
    const auto add = [](std::string& list, const std::string& item) {
        list += (list.empty() ? "" : ", ") + item;
    };
    std::string decode, prefill;
    if (ggml_dense) {
        add(decode, std::to_string(ggml_projections) + " GGUF dense projections (calls of up to 31 columns)");
    }
    if (ggml_experts || nvfp4_experts) {
        add(decode, "the routed experts (calls of up to 128 columns) with their CPU-served misses");
    }
    if (ggml_dense_prefill) {
        add(prefill, std::to_string(ggml_projections) + " GGUF dense projections (calls of 128 or more columns)");
    }
    if (q8_dense_prefill) { add(prefill, "the Q8 dense/QSA/HC projections (W8A8 int8 Tensor Cores, >= 128 columns)"); }
    if (mxfp8_dense) { add(prefill, "the MXFP8 dense projections (two E4M3 terms per 32 values, fp8-a8-pair-block32)"); }
    if (experts_prefill) { add(prefill, "the routed experts (calls of more than 128 columns)"); }
    return "decode and verification: " + (decode.empty() ? std::string("none") : decode) +
           "; prefill: " + (prefill.empty() ? std::string("none") : prefill);
}

} // namespace infernix::models::qwen4_exp
