#pragma once

#include "core/tensor.h"
#include "core/arena.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/speculative_tree.h"

#include <cuda_runtime.h>

namespace infernix::ops {

// Capacity for every K/B pair in the inclusive intervals, K=1..15 and B=1..8.
[[nodiscard]] std::size_t candidate_selector_path_workspace_capacity_bytes(std::int32_t min_steps,
                                                                           std::int32_t max_steps,
                                                                           std::int32_t min_batch,
                                                                           std::int32_t max_batch);

/**
 * Op: candidate_selector_path
 *
 * For K in [1,15] and B in [1,8], the inputs are contiguous candidate_ids I32 [16,K,B],
 * unary_scores FP32 [16,K,B], projected_hidden BF16 [256,K,B], anchors I32 [B],
 * predecessor_codebook and successor_codebook BF16 [256,248320], base_positions I32 [B], and a
 * device-resident SamplingConfig[B]. Candidate rank is the fastest axis. The 16 candidate ids in
 * each row are distinct, and all candidate and anchor token ids lie in [0,248077); the registered
 * vocabulary, artifact binding, and linear_topk producer establish that trusted value contract.
 *
 * Starting with predecessor=anchors[b], each position i in [0,K) computes:
 *
 *   edge[c] = unary_scores[c,i,b]
 *           + sum_r predecessor_codebook[r,predecessor]
 *                   * projected_hidden[r,i,b]
 *                   * successor_codebook[r,candidate_ids[c,i,b]].
 *
 * A row with configs[b].temperature<=0 selects the lowest candidate rank attaining max(edge) and
 * writes its exact one-hot distribution. A positive-temperature row computes softmax(edge/temperature)
 * over the 16 candidates, applies top_k (when in [1,15]), min_p (when > 0, keeping weights >=
 * min_p * max_weight), and top_p (when < 1, keeping the shortest descending-edge prefix reaching
 * top_p of the top_k mass, always keeping rank 0), and renormalizes to proposal_q (full_vocabulary
 * coupled rows skip top_k/min_p/top_p filtering while still writing the unfiltered softmax to
 * proposal_q and using their coupled draw rule), then draws a candidate with counter key
 * (configs[b].seed,base_positions[b]+i,kSamplePurposeDFlash2Proposal,i): the step i keeps a later
 * round's draft at the same position (a smaller step) off this uniform, which block verification's
 * outcome depends on. The selected global id is written to drafts[i,b] and becomes the next
 * predecessor. The Op ignores penalties, masks, and token_counts, and never updates token_counts.
 *
 * drafts is contiguous I32 [K,B] and proposal_q is contiguous FP32 [16,K,B]. Both outputs are
 * completely overwritten. When `confidence` is non-null (contiguous FP32 [K,B]), it receives each
 * draft's FP32 temperature-1 softmax over that position's 16 edges at the selected rank, for greedy
 * and sampled rows alike: the drafter's own probability of draft i given the path before it, a
 * draft-length signal that changes neither drafts nor proposal_q. Inputs, outputs, codebooks, and
 * the config array must be pairwise non-overlapping. The Op has no persistent state or internal
 * allocation. Caller workspace is transient and must not overlap any input or output.
 */
void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                             const Tensor& base_positions, const SamplingConfig* configs,
                             Tensor& drafts, Tensor& proposal_q, Tensor* confidence,
                             WorkspaceArena& workspace, cudaStream_t stream, float edge_softcap = 0.0F,
                             bool couple_draws = false, float draft_temp_cap = 0.0F);

/**
 * Op: candidate_selector_lattice
 *
 * The law of every step of candidate_selector_path after every candidate of the step before, for a caller that takes its own tree of
 * drafts from it. The inputs are candidate_selector_path's (no softcap), K in [1,15] and B in [1,8]. With p the predecessor's rank
 * among step i-1's candidates (i = 0: the anchor alone, p = 0), edge[c] is candidate_selector_path's after that predecessor, bit
 * for bit. The configs' penalties are not read. law FP32 [16, 16, K, B] receives at [c, p, i, b]
 *
 *   softmax over c of edge[c],                                                         a row of temperature T <= 0;
 *   softmax over c in S of edge[c] + T g_c,                                            T > 0,
 *
 * g_c the noise sample() gives that id in a full_vocabulary draw of the token at base_positions[b] + i + 1 (kSamplePurposeDecode),
 * and S the support top_k, top_p and min_p leave of softmax(edge / T) over the sixteen. So the law orders the candidates as that
 * draw does where the edges stand for the target's logits, and is as sure as the edges are. Outside S, and for i = 0 and p > 0, it is
 * 0. A sampler that drafts from it changes no output: the verification keeps the target's own draw.
 */
void candidate_selector_lattice(const Tensor& candidate_ids, const Tensor& unary_scores, const Tensor& projected_hidden,
                                const Tensor& anchors, const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                                const Tensor& base_positions, const SamplingConfig* configs, Tensor& law, cudaStream_t stream);

/**
 * Op: candidate_selector_tree
 *
 * Builds each row's verification tree over the K-position lattice of candidate_selector_path
 * (K in [1,15], B in [1,8], inputs as candidate_selector_path; shape.main_depth == K). W =
 * shape.nodes is the round's verification width. For a node v at depth i-1 the law of its
 * children over the 16 candidates of position i is q_v = softmax(edge(v's rank, .)/temperature),
 * the path walk's conditional law (the anchor row for v = 0).
 *
 * Every row first draws the main chain exactly as candidate_selector_path does (columns 1..K, bit
 * for bit). A row with current_extents[b] == W-1 is a tree row: it then adds side columns K+1..
 * best first until it holds W columns or no node can take another child. The next child of node
 * v has priority score(v) * E[law value of that child], where score(v) is the product of the law
 * values along v's path and the expectation is taken over the child's draw given v's earlier
 * children (the best untaken rank for greedy rows, which score with the temperature-1 law). The
 * winner's next child is drawn without replacement from q_v restricted to its untaken ranks with
 * counter key (seed, base+i-1, kSamplePurposeDFlash2Proposal, ((v+1) << 5) | j) for sibling j;
 * greedy rows take the best untaken rank. A child never exceeds depth K and a row never exceeds
 * shape.paths leaves. Since a child's priority is fixed before it is drawn, the tree's shape never
 * depends on a column's own token, which keeps recursive rejection sampling exact.
 *
 * Outputs: drafts I32 [W-1,B]; column_candidates I32 [16,W-1,B] (the lattice candidates of the
 * column's position); proposal_q FP32 [16,W-1,B] holding the full q of the column's parent (a
 * one-hot of the drawn rank for greedy rows); tree_rows I32 [kSpeculativeTreeRowWords,B] (one
 * SpeculativeTreeRow per row: a chain row's nodes are its extent+1 chain columns); tree_masks I32
 * [W,B] (ancestor masks: bit a of column c is set iff a is c or an ancestor of c; columns past a
 * row's nodes see only themselves); valid_columns I32 [B] is set to each tree row's node count.
 */
void candidate_selector_tree(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                             const Tensor& base_positions, const Tensor& current_extents,
                             const SamplingConfig* configs, SpeculativeTreeShape shape,
                             Tensor& drafts, Tensor& column_candidates, Tensor& proposal_q,
                             Tensor& tree_rows, Tensor& tree_masks, Tensor& valid_columns,
                             WorkspaceArena& workspace, cudaStream_t stream,
                             float draft_temp_cap = 0.0F);

[[nodiscard]] std::size_t candidate_selector_tree_workspace_capacity_bytes(std::int32_t main_depth,
                                                                           std::int32_t min_batch,
                                                                           std::int32_t max_batch);

/**
 * Op: candidate_tree
 *
 * candidate_selector_tree over K independent positions, for a drafter that proposes each position
 * of its block on its own (DFlash): the edge of candidate c at position i is unary_scores[c,i,b]
 * whatever the predecessor, so the law of every child at position i is
 * softmax(unary_scores[.,i,b]/temperature). candidate_ids I32 [16,K,B] (distinct ids per position)
 * and unary_scores FP32 [16,K,B] are the position's top candidates and their scores (linear_topk);
 * base_positions, current_extents, configs, shape, the draws, their counter keys and every output
 * are as candidate_selector_tree's. The main chain is the path walk over these edges: a greedy row
 * takes each position's lowest rank attaining its maximum score, a sampled row draws from the
 * position's law with (seed, base+i, kSamplePurposeDFlash2Proposal, i). No workspace.
 */
void candidate_tree(const Tensor& candidate_ids, const Tensor& unary_scores,
                    const Tensor& base_positions, const Tensor& current_extents,
                    const SamplingConfig* configs, SpeculativeTreeShape shape, Tensor& drafts,
                    Tensor& column_candidates, Tensor& proposal_q, Tensor& tree_rows,
                    Tensor& tree_masks, Tensor& valid_columns, cudaStream_t stream,
                    float draft_temp_cap = 0.0F);

/**
 * Op: candidate_chain_tree
 *
 * Extends a chain proposed before the round (MTP's) to a tree of leaves. For K in [1,15] and B in
 * [1,8], candidate_ids I32 [16,K,B] holds each chain position's 16 distinct candidates, laws FP32
 * [16,K,B] the normalized law each chain draft was drawn from (one-hot for greedy rows), and
 * scores FP32 [n,K,B] (n in [1,16]) the log-probabilities of candidate ranks 0..n-1, which rank a
 * greedy row's alternatives. drafts I32 [W-1,B] (W = shape.nodes, shape.main_depth == K) holds the
 * chain in its leading K columns on entry.
 *
 * A row with current_extents[b] == W-1 is a tree row. Its columns 1..K are the chain as proposed
 * (each draft at its rank among its position's candidates), and side columns K+1.. are added best
 * first until the row holds W columns or shape.paths leaves: every side column is a child of a
 * chain column v (depth v < K) and takes no children. Node v's law over position v+1's candidates
 * is the given law for sampled rows and the temperature-1 softmax of the scores (ranks >= n
 * excluded) for greedy rows; v's next child has priority score(v) * E[law value of that child]
 * with candidate_selector_tree's score, expectation, without-replacement draw and counter key
 * (seed, base_positions[b]+v, kSamplePurposeDFlash2Proposal, ((v+1) << 5) | j) for sibling j
 * (j >= 1); greedy rows take the best untaken rank. A tree row whose chain draft is absent from its
 * candidates takes no side column. Other rows are chain rows of their current_extents[b]+1 columns.
 *
 * Outputs: the side columns' drafts; column_candidates I32 [16,W-1,B] (the candidates of the
 * column's position); proposal_q FP32 [16,W-1,B] (a chain column's given law; a side column's
 * parent law for sampled rows, a one-hot of its rank for greedy rows); tree_rows, tree_masks and
 * valid_columns as candidate_selector_tree. The tree's shape never depends on a column's own
 * token, which keeps recursive rejection sampling exact over the given laws. No workspace.
 */
void candidate_chain_tree(const Tensor& candidate_ids, const Tensor& laws, const Tensor& scores,
                          const Tensor& base_positions, const Tensor& current_extents,
                          const SamplingConfig* configs, SpeculativeTreeShape shape, Tensor& drafts,
                          Tensor& column_candidates, Tensor& proposal_q, Tensor& tree_rows,
                          Tensor& tree_masks, Tensor& valid_columns, cudaStream_t stream);

} // namespace infernix::ops
