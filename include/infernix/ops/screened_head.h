#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/**
 * The selection rule all three screened-head Ops share: per column, the head rows whose screen score
 * (below) lies within `margin` of the column's best screen score are rescored exactly, at most
 * `rescored` of them, the highest screen scores first (equal scores: the lower row first), and at
 * least `ranks` (the Op's required rows) even when fewer lie within the margin.
 *
 * The candidates are the screen's per-CTA lists: the screen's g CTAs (screened_head_screen_grid)
 * take the head's 16-row items round-robin (item i to CTA i mod g) and each keeps its best 8 rows
 * per column, so a row is a candidate only when fewer than 8 rows of its CTA score above it. A CTA's
 * rows are 16-row runs g * 16 rows apart: more than 8 rows within the margin in one CTA (a run of
 * adjacent near-equal tokens, such as the digits) drops the CTA's lower ones. The candidate set, and
 * with it every output, depends on the device's SM count and shared memory per SM, never on T or
 * other columns.
 */
/**
 * Optional device-resident counters accumulated atomically across screened_head_{top,logits,compact}
 * calls (CUDA-Graph-capturable and replayable, zero host synchronization). For every evaluated
 * column: list_candidates == rescored + margin_dropped + cap_dropped. When
 * ScreenedHeadPolicy::audit_exact_logits is also supplied, audited_columns, candidate_misses
 * (exact head's argmax outside P_t) and top1_mismatches (screened argmax != exact argmax) are
 * accumulated against that FP32 [R, T] oracle buffer.
 */
struct alignas(16) ScreenedHeadCounters {
    unsigned long long columns;
    unsigned long long list_candidates;
    unsigned long long rescored;
    unsigned long long margin_dropped;
    unsigned long long cap_dropped;
    unsigned long long audited_columns;
    unsigned long long candidate_misses;
    unsigned long long top1_mismatches;
};

struct ScreenedHeadPolicy {
    float margin                    = 5.0F;
    std::int32_t rescored           = 64;      // a multiple of 32 in [32, 256]
    ScreenedHeadCounters* counters  = nullptr; // optional device buffer
    const float* audit_exact_logits = nullptr; // optional device FP32 [R, T] when counters != nullptr
};

// Columns a screened head serves in one call (1..64).
inline constexpr std::int32_t kScreenedHeadMaxColumns = 64;
// The ranks screened_head_top returns per column (1..16).
inline constexpr std::int32_t kScreenedHeadMaxRanks = 16;

/**
 * The screen kernel's persistent grid for a call of `columns` columns over a `head_rows`-row
 * screen: the co-resident CTAs per SM the screen kernel's item ring admits (sm_121-class parts run
 * the 1..8-column narrow two-item ring at two CTAs per SM; every other device runs the four-item
 * ring at one), times the SM count, clamped to [1, 256] and then to the head's 16-row item count.
 * The round-robin item-to-CTA assignment the candidate lists come from depends on this value, so so
 * does every output; it is fixed per device and column width. Invalid rows or columns throw.
 */
[[nodiscard]] int screened_head_screen_grid(std::int32_t head_rows, std::int32_t columns,
                                            std::int32_t hidden = 2560);

/**
 * Caller-owned transient capacity of screened_head_top, screened_head_logits, and screened_head_compact
 * for every column count in [1, max_columns] and every head of at most `head_rows` rows, under
 * `policy`. Invalid intervals or policies throw.
 */
[[nodiscard]] std::size_t screened_head_workspace_bytes(std::int32_t head_rows, std::int32_t max_columns,
                                                        const ScreenedHeadPolicy& policy = {});

/**
 * Op: Screened head top rows (proposal / drafter head)
 *
 * Math / indexing:
 *   x is BF16 [K, T]; `head` is the exact proposal head [R, K] and `screen` its 2-bit copy [R, K]. Let
 *     e[r,t] = sum_k w[r,k] * x[k,t]     (the exact head's logit, projection_fp32's arithmetic),
 *     s[r,t] = sum_g S[r,g] * Sx[t,g] * sum_{k in g} c[r,k] * q[k,t]
 *   the screen score, with c and S the copy's signed codes and FP16 group scales, and q[., t] the
 *   column quantized to int8 per 64-group g with FP32 scale Sx[t,g] = max|x[g,t]| / 127. For each
 *   column t let P_t be the rows r < valid_rows the policy selects by s[., t] (with ranks = n).
 *   rows[0..n-1, t] are the n rows of P_t with the largest bf16(e[r,t]), in descending order, equal
 *   values in ascending row order, and
 *     logprobs[j,t] = bf16(e[rows[j,t],t]) - L_t,
 *     L_t = log( sum_{r in P_t} exp(bf16(e[r,t])) + exp(v_t / 2) sum_{r < valid_rows, r not in P_t} exp(s[r,t]) ),
 *   the log-normalizer with the rows outside P_t at their screen scores raised by v_t / 2, the mean of
 *   (bf16(e[r,t]) - s[r,t])^2 over the rows of P_t other than its four largest bf16(e) (ranks order),
 *   capped at 4, or 0 when fewer than 8 such rows remain: the screen's residual e - s is about
 *   independent of s, so E[exp(e) | s] = exp(s + v / 2). When `row_ids` is non-empty,
 *   tokens[t] = row_ids[rows[0,t]].
 *
 * Logical shapes:
 *   x BF16 [K, T] with K in {2048, 2560, 3072} and T in [1, 64]; head and screen [R, K] with R a positive multiple
 *   of 16; 1 <= valid_rows <= R; rows I32 [n, T], logprobs FP32 [n, T], n = ranks in [1, 16]; row_ids
 *   I32 [R] and tokens I32 [T], both empty or both present.
 *
 * Supported domain:
 *   head: row-split q4_g64_fp16 (a proposal head). screen: row-split q2_g64_fp16 of the same rows.
 *   Weight planes and tensors 16-byte aligned.
 *
 * Numeric:
 *   Serves the drafter/proposal head. `P_t` is selected from the 2-bit screen's ranking (per-CTA top-8
 *   lists filtered by `margin` and capped at `policy.rescored`); there is no fallback to a full-head
 *   computation. `e[r,t]` for every row of `P_t` carries exactly `projection_fp32`'s bits for that row
 *   and column (the same summation order at every T). `rows` equal the exact head's top `n` rows
 *   (argmax and top_logprobs over every row of `bf16(e)`) whenever those rows lie in `P_t`; `s[., t]`
 *   and with it `P_t` depend on column `t` alone. `L_t` is an approximation of the exact head's
 *   log-normalizer. Because this Op serves a proposal head, a miss (an exact top row outside `P_t`)
 *   only alters the proposed draft tokens and acceptance rate; exact main-model verification still
 *   decides emitted tokens.
 *
 * Effects:
 *   Writes rows, logprobs and (when present) tokens; preserves every input. Outputs overlap neither
 *   the inputs nor each other.
 *
 * Workspace:
 *   screened_head_workspace_bytes(R, T, policy).
 *
 * Execution:
 *   A fixed launch sequence for each T: capturable in a CUDA Graph and replayable.
 */
void screened_head_top(const Tensor& x, const Weight& head, const Weight& screen, std::int32_t valid_rows,
                       const ScreenedHeadPolicy& policy, Tensor& rows, Tensor& logprobs, const Tensor& row_ids,
                       Tensor& tokens, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Op: Screened head logits (text / LM head)
 *
 * Math / indexing:
 *   With e, s and P_t as for screened_head_top (P_t chosen among the rows r < valid_rows, ranks 1):
 *     logits[r,t] = e[r,t] for r in P_t, s[r,t] otherwise.
 *
 * Logical shapes:
 *   x BF16 [K, T] with K in {2048, 2560} and T in [1, 64]; head [R, K] and screen [R, K] with R a positive
 *   multiple of 16; logits FP32 [R, T]; 1 <= valid_rows <= R.
 *
 * Supported domain:
 *   Serves the text (LM) head. head: BF16 rows (`bf16_head`, row-major [R, K]: a BF16 tensor [K, R]) with
 *   `head` empty, or a row-split q8_g32_fp16 `head` with `bf16_head` empty. screen: row-split q2_g64_fp16
 *   of the same rows.
 *
 * Numeric:
 *   `P_t` is ranked by the 2-bit screen and never falls back to a full exact pass; rows outside `P_t` keep
 *   their screen score `s[r,t]`. For `r` in `P_t`, `logits[r,t]` carries exactly `projection_fp32`'s bits
 *   for that row and column (its route for a T-column call). The argmax over `r < valid_rows` of
 *   `bf16(logits[., t])` equals the exact head's only while the true top row lies in `P_t` and no screen
 *   score outside `P_t` exceeds it; on the LM head, a miss can change the emitted token.
 *
 * Effects:
 *   Writes every element of logits; preserves every input.
 *
 * Workspace:
 *   screened_head_workspace_bytes(R, T, policy).
 *
 * Execution:
 *   A fixed launch sequence for each T: capturable in a CUDA Graph and replayable.
 */
void screened_head_logits(const Tensor& x, const Tensor& bf16_head, const Weight& head, const Weight& screen,
                          std::int32_t valid_rows, const ScreenedHeadPolicy& policy, Tensor& logits,
                          WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Op: Screened head compact logits (text / LM head)
 *
 * Math / indexing:
 *   With e, s and P_t as for screened_head_top (P_t chosen among the rows r < valid_rows with
 *   ranks = min(2, valid_rows), keeping at least two distinct rows whenever possible so
 *   single-forbidden-token fallback stays live):
 *     compact_counts[t]      = |P_t| in [ranks, cap], where cap = policy.rescored
 *     compact_ids[i, t]      = r_i for the i-th row in P_t (0 <= i < compact_counts[t]), in CTA-list
 *                              compaction order (unsorted by score or row ID)
 *     compact_logits[i, t]   = e[r_i, t]
 *   Rows outside P_t are omitted completely (never written with screen scores, no full-head fallback).
 *   Tail slots `compact_counts[t] <= i < cap` are unspecified (may be left uninitialized).
 *
 * Logical shapes:
 *   x BF16 [K, T] with K in {2048, 2560} and T in [1, 64]; head [R, K] and screen [R, K] with R a positive
 *   multiple of 16; compact_ids I32 [cap, T], compact_logits FP32 [cap, T], compact_counts I32 [T];
 *   1 <= valid_rows <= R.
 *
 * Supported domain:
 *   Serves the text (LM) head. head: BF16 rows (`bf16_head`, row-major [R, K]: a BF16 tensor [K, R]) with
 *   `head` empty, or a row-split q8_g32_fp16 `head` with `bf16_head` empty. screen: row-split q2_g64_fp16
 *   of the same rows.
 *
 * Numeric:
 *   `P_t` is ranked by the 2-bit screen. For each `i < compact_counts[t]`, `compact_logits[i, t]` carries
 *   unrounded FP32 `projection_fp32` bits for `(compact_ids[i, t], t)`. Because rows outside `P_t` are
 *   omitted, under FP32 compact sampling (lowest row ID breaking exact FP32 ties) the argmax over
 *   `0 <= i < compact_counts[t]` equals the exact FP32 head's argmax iff that row lies in `P_t`; on the
 *   LM head, a miss can change the emitted token.
 *
 * Effects:
 *   Writes `compact_counts[t]` for every column `t` and the valid `0 <= i < compact_counts[t]` entries of
 *   `compact_ids` and `compact_logits` without writing or reading a full-vocabulary logits plane (tail
 *   slots `compact_counts[t] <= i < cap` may be left uninitialized); preserves every input.
 *
 * Workspace:
 *   screened_head_workspace_bytes(R, T, policy).
 *
 * Execution:
 *   A fixed launch sequence for each T: capturable in a CUDA Graph and replayable.
 */
void screened_head_compact(const Tensor& x, const Tensor& bf16_head, const Weight& head, const Weight& screen,
                           std::int32_t valid_rows, const ScreenedHeadPolicy& policy, Tensor& compact_ids,
                           Tensor& compact_logits, Tensor& compact_counts, WorkspaceArena& workspace,
                           cudaStream_t stream);

/**
 * Quantize a row-scaled FP8 E4M3FN (`FP8_E4M3FN_ROW_BF16`) [R, K] head (K in {2048, 2560, 3072},
 * R % 16 == 0) into a row-split `q2_g64_fp16` 2-bit screen on GPU.
 */
void build_fp8_screen_q2_g64(const Weight& fp8_head, void* qdata_out, void* scales_out,
                             cudaStream_t stream = nullptr);

/**
 * Screened greedy argmax over a row-scaled FP8 E4M3FN head (`x` BF16 [K, T], T in [1, 64],
 * K in {2048, 2560, 3072}): screens all R rows via the 2-bit `q2_g64_fp16` copy, rescores the
 * top `<= policy.rescored` candidate rows with exact FP8 dot products, and writes each column's
 * argmax token ID into `token_out` I32 [T].
 */
void screened_head_argmax_fp8(const Tensor& x, const Weight& fp8_head, const Weight& screen,
                              std::int32_t valid_rows, const ScreenedHeadPolicy& policy,
                              Tensor& token_out, WorkspaceArena& workspace,
                              cudaStream_t stream = nullptr);

/**
 * Screened top-n rows and approximate log-probabilities over a row-scaled FP8 E4M3FN head
 * (`x` BF16 [K, T], T in [1, 64], K in {2048, 2560, 3072}, n in [1, 16]): screens all R rows via
 * the 2-bit `q2_g64_fp16` copy, rescores the top `<= policy.rescored` candidates with exact FP8
 * dot products, and emits the top-n distinct row IDs (`rows_out` I32 [n, T]) and normalized
 * rescored log-probabilities (`logprobs_out` FP32 [n, T]) in descending score order.
 */
void screened_head_top_fp8(const Tensor& x, const Weight& fp8_head, const Weight& screen,
                           std::int32_t valid_rows, const ScreenedHeadPolicy& policy,
                           Tensor& rows_out, Tensor& logprobs_out, WorkspaceArena& workspace,
                           cudaStream_t stream = nullptr);

/**
 * Screened compact candidate logits over a row-scaled FP8 E4M3FN head (`x` BF16 [K, T],
 * T in [1, 64], K in {2048, 2560, 3072}): screens all R rows via the 2-bit `q2_g64_fp16` copy,
 * rescores the top `<= policy.rescored` candidate rows (at least `min(2, valid_rows)`) with exact
 * FP8 dot products, and writes compact candidate IDs (`compact_ids` I32 [cap, T]), exact FP32
 * logits (`compact_logits` FP32 [cap, T]), and per-column counts (`compact_counts` I32 [T])
 * without materializing the full `[R, T]` logits plane.
 */
void screened_head_compact_fp8(const Tensor& x, const Weight& fp8_head, const Weight& screen,
                               std::int32_t valid_rows, const ScreenedHeadPolicy& policy,
                               Tensor& compact_ids, Tensor& compact_logits, Tensor& compact_counts,
                               WorkspaceArena& workspace, cudaStream_t stream = nullptr);

} // namespace infernix::ops
