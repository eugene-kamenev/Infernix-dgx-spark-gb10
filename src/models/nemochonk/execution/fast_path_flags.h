#pragma once

#include "infernix/ops/linear.h"

namespace infernix::models::nemochonk::execution {

// Fast paths that NemoChonk execution forwards run (selected by
// models/nemochonk/program/fast_paths.h). Every field is Exact / false on --reproducible.
struct ForwardFastPaths {
    // Dense projection routes applied on every call (decode, verify, prefill).
    ops::LinearRoutes dense_routes = ops::LinearRoutes::Exact;
    // Extra dense projection routes applied on prefill-width calls (T >= 16).
    ops::LinearRoutes prefill_routes = ops::LinearRoutes::Exact;
    // router-mma: BF16 Tensor Core router scores on prefill (T >= 16).
    bool router_mma = false;
    // screened-lm-head: 2-bit Q2 screen + exact top-64 FP8 rescore for greedy rows.
    bool screened_lm_head = false;
    // expert-a4-residual: MXFP4 MoE prefill on native FP4 OMMA (W4A4).
    bool expert_a4_prefill = false;
    // expert-a4-omma-narrow: MXFP4 MoE narrow batch (T=4..16) on native FP4 OMMA.
    bool expert_a4_narrow = false;
    // batched-decode: share trunk weights across concurrent decode lanes.
    bool batched_decode = false;
    // batched-a4-decode: lower NVFP4 A4 activation threshold for batched decode/verify.
    bool batched_a4_decode = false;
    // fp16-gdn-state / bf16-gdn-state: 16-bit GDP recurrent SSM state storage.
    bool fp16_gdn_state = false;
    bool bf16_gdn_state = false;
    // Checkpoint-native FP8 KV + indexer caches on DSA layers.
    bool fp8_kv_cache = false;
    bool fp8_indexer  = false;
    // qsa-blk8-pool / qsa-hier64-16: pooled / hierarchical prefill DSA indexing.
    bool qsa_blk8_pool = false;
    bool qsa_hier64_16 = false;
    // gdn-conv-fused / qsa-prepare-fused: fused GDP conv+prepare and DSA prepare kernels.
    bool gdn_conv_fused    = false;
    bool qsa_prepare_fused = false;
    // hc-i8-residual: FP8 E4M3 wide-residual stream buffer during wide prefill.
    bool hc_i8_residual = false;
    // gdn-f16-accumulate: FP16 accumulation in chunked GDP WY-48 prefill.
    bool gdn_f16_accumulate = false;
    // batch-split-attention: batch-adaptive split-K in DSA decode attention.
    bool batch_split_attention = false;
    // idle-wide-prefill: full prefill_chunk when idle, bounded chunk when another lane decodes.
    bool idle_wide_prefill = false;
    // free-cache-resume: arbitrary-boundary block-paged prefix cache reuse up to max_context.
    bool free_cache_resume = false;
    // preemption: pause + replay recovery under resource pressure.
    bool preemption = false;
    // Speculative decoding fast paths: sampled MTP drafts, block verification, adaptive K, c=5..8 MTP,
    // and UniVer optimal-transport DFlash2 trees.
    bool sampled_mtp_drafts = false;
    bool block_verification = false;
    bool adaptive_mtp       = false;
    bool mtp_rows           = false;
    bool univer_trees       = false;
};

} // namespace infernix::models::nemochonk::execution
