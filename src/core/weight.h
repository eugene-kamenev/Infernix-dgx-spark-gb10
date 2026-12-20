#pragma once

#include "core/dtype.h"

#include <cstdint>

namespace infernix {

enum class QType : std::uint16_t {
    Q4_G64_FP16         = 0,
    Q5_G64_FP16         = 1,
    Q6_G64_FP16         = 2,
    Q8_G32_FP16         = 3,
    BF16                = 4,
    FP32                = 5,
    INT32               = 6,
    INT64               = 27,
    NVFP4               = 7,
    FP8_E4M3FN_ROW_BF16 = 8,
    // ModelOpt NVFP4: E2M1 codes, E4M3FN scale per 16, FP32 *multiplier* per matrix.
    NVFP4_MUL = 9,
    // GGUF (ggml) block formats stored verbatim (docs/maintainer/tensor-formats.md §ggml);
    // core/ggml_format.h gives their block geometry.
    GGML_Q2_0    = 10,
    GGML_Q4_K    = 11,
    GGML_Q5_K    = 12,
    GGML_Q6_K    = 13,
    GGML_IQ2_S   = 14,
    GGML_IQ3_XXS = 15,
    GGML_IQ3_S   = 16,
    GGML_IQ4_XS  = 17,
    GGML_IQ4_NL  = 18,
    // Block-scaled FP8 (Qwen's official FP8 experts): E4M3FN codes, one BF16 scale per 128 x 128
    // tile (docs/maintainer/tensor-formats.md; tools/artifact/codecs/fp8_b128.py).
    FP8_E4M3FN_B128 = 19,
    // Two-bit grouped codes {-2, -1, 0, 1}, one FP16 scale per 64 (row-split, four codes per byte):
    // draft-only weights (the Qwen4Exp MTP drafter's experts; tensor-formats.md).
    Q2_G64_FP16 = 20,
    // MXFP8 weights (ModelOpt's, NVIDIA Qwen3.8-Flash-Next-FP4-Local): E4M3FN codes with one UE8M0
    // power-of-two scale per 32 K elements of a row (tensor-formats.md; tools/artifact/codecs/fp8_g32.py).
    FP8_E4M3FN_G32_E8M0 = 21,
    // E4M3FN codes with one FP32 multiplier per row (row_scale_v1): ModelOpt's per-tensor FP32
    // weight_scale kept exactly, written into each row of its matrix (tensor-formats.md).
    FP8_E4M3FN_ROW_F32 = 22,
    // BF16 weights packed losslessly at load into 12 bits a weight (layout P12Rows; never stored in an
    // artifact): every weight decodes to its BF16 bits (include/infernix/ops/bf16_p12.h).
    BF16_P12 = 23,
    // GGUF Q8_0 blocks (an FP16 scale, then 32 int8 codes): the block geometry of Q8_0 PLE n-gram rows
    // (ops::ple_embed_q8_0), never a stored Weight format; Q8_0 matrices are imported as Q8_G32_FP16.
    GGML_Q8_0 = 24,
    // OCP MXFP6 weights in g32_scale_rows16_v1: 6-bit codes packed 4-to-3 bytes along K with one UE8M0
    // power-of-two scale per 32 K elements of a row (tools/artifact/codecs/mxfp6_g32.py).
    MXFP6_E3M2_G32_E8M0 = 25,
    MXFP6_E2M3_G32_E8M0 = 26,
    // OCP MXFP4 weights in g32_scale_rows16_v1: E2M1 codes packed 2 per byte along K with one UE8M0
    // power-of-two scale per 32 K elements of a row (tools/artifact/codecs/mxfp4_g32.py).
    MXFP4_E2M1_G32_E8M0 = 27,
    // DQVL v3 routed-expert VQ blobs imported verbatim (vq_blob_v1: one 4 KiB-aligned record per
    // layer; decoded fused in-kernel by ops::vq_ds41_dequant / ops::moe_experts_vq).
    VQ_DS41             = 28,
};

// Whether `format` is a row-scaled FP8 format (row_scale_v1: BF16 or FP32 row multipliers).
[[nodiscard]] constexpr bool is_fp8_row(QType format) noexcept {
    return format == QType::FP8_E4M3FN_ROW_BF16 || format == QType::FP8_E4M3FN_ROW_F32;
}

// Whether `format` is a packed OCP MXFP6 group-32 format (g32_scale_rows16_v1).
[[nodiscard]] constexpr bool is_mxfp6(QType format) noexcept {
    return format == QType::MXFP6_E3M2_G32_E8M0 || format == QType::MXFP6_E2M3_G32_E8M0;
}

// Whether `format` is an OCP MXFP4 group-32 format (g32_scale_rows16_v1).
[[nodiscard]] constexpr bool is_mxfp4(QType format) noexcept {
    return format == QType::MXFP4_E2M1_G32_E8M0;
}

enum class QuantLayout : std::uint16_t {
    RowSplit            = 0,
    Contiguous          = 1,
    BlockScaleK16M128x4 = 2,
    RowScale            = 3,
    // nvfp4_expert_rg16_v1: [experts, hidden, intermediate] banks of 4 KiB-aligned expert
    // records in 144-byte row-group units, then an [experts, 3] FP32 multiplier plane.
    ExpertRg16 = 4,
    // ggml_rows_v1: [n, k] as n rows of whole ggml blocks, verbatim and contiguous.
    GgmlRows = 5,
    // ggml_expert_{iq4_nl,q2_0}_v1: [experts, hidden, intermediate] banks of 4 KiB-aligned records
    // (gate rows, up rows in the bank's format, then the down rows in the layout's format).
    GgmlExpertIq4Nl = 6,
    GgmlExpertQ2_0  = 7,
    // fp8_expert_b128_v1: [experts, hidden, intermediate] banks of 4 KiB-aligned records (gate rows,
    // up rows, down rows, one E4M3FN byte per weight, then the three matrices' BF16 tile scales).
    Fp8ExpertB128 = 8,
    // ggml_tiles16_v1: [n, k] of whole 256-element ggml blocks in tiles of 16 rows (tile i at
    // 16 i row_bytes; block b of its row r at (16 b + r) * block_bytes; the last tile padded with
    // zero blocks): ggml_rows_v1's bytes, each tile's block b one contiguous run.
    GgmlTiles16 = 9,
    // g32_scale_rows16_v1: [n, k] code plane row-major (E4M3FN k bytes, MXFP6 3k/4, MXFP4 k/2), then
    // (256-byte aligned) the UE8M0 group scales in 16-row tiles: row r, group g at
    // (r / 16) * (k / 32) * 16 + g * 16 + r % 16.
    G32ScaleRows16 = 10,
    // nvfp4_rg16_v1: one dense nvfp4_mul [n, k] matrix in the expert record's matrix layout (16-row
    // groups of 144-byte units, row-group major, block ascending), then (256-byte aligned) its FP32
    // multiplier: the Qwen3.5 NVFP4 output head.
    Rg16 = 11,
    // block_scale_k16_m128x4_rht16_v1: BlockScaleK16M128x4 payload where every 16-element K group
    // of W is transformed by the canonical signed block-16 Hadamard matrix Q = diag(s) * H16 / 4;
    // linear consumers apply the identical transform to activations x before GEMM/quantization.
    BlockScaleK16M128x4Rht16 = 12,
    // bf16_p12 (BF16_P12 only): [n, k] with k a multiple of 8, as four planes (each 256-byte aligned).
    P12Rows = 13,
    // mxfp8_expert_rg16_v1 (FP8_E4M3FN_G32_E8M0 only).
    Mxfp8ExpertRg16 = 14,
    // vq_blob_v1: one DQVL v3 VQ blob per routed-expert layer, a single record aligned to 4 KiB.
    VqBlob = 15,
};

// Whether `layout` stores a matrix in BlockScaleK16M128x4 geometry (standard or RHT-16).
[[nodiscard]] constexpr bool is_nvfp4_block_scale_layout(QuantLayout layout) noexcept {
    return layout == QuantLayout::BlockScaleK16M128x4 ||
           layout == QuantLayout::BlockScaleK16M128x4Rht16;
}

// Whether `layout` stores a matrix of GGUF blocks (ggml_rows_v1 or ggml_tiles16_v1).
[[nodiscard]] constexpr bool is_ggml_matrix_layout(QuantLayout layout) noexcept {
    return layout == QuantLayout::GgmlRows || layout == QuantLayout::GgmlTiles16;
}

// Whether `layout` stores routed-expert banks (one 4 KiB-aligned record per expert).
[[nodiscard]] constexpr bool is_expert_bank_layout(QuantLayout layout) noexcept {
    return layout == QuantLayout::ExpertRg16 || layout == QuantLayout::GgmlExpertIq4Nl ||
           layout == QuantLayout::GgmlExpertQ2_0 || layout == QuantLayout::Fp8ExpertB128 ||
           layout == QuantLayout::Mxfp8ExpertRg16;
}

struct Weight {
    const void* payload            = nullptr;
    std::uint64_t payload_bytes    = 0;
    std::uint64_t high_plane_bytes = 0;
    QType qtype                    = QType::Q4_G64_FP16;
    std::uint32_t group_size       = 0;
    std::int32_t shape[4]          = {1, 1, 1, 1};
    std::int32_t padded_shape[4]   = {1, 1, 1, 1};
    std::uint32_t ndim             = 0;

    const void* qdata          = nullptr;
    const void* qhigh          = nullptr;
    const void* scales         = nullptr;
    std::int32_t n             = 0;
    std::int32_t k             = 0;
    std::int32_t group         = 0;
    QuantLayout layout         = QuantLayout::RowSplit;
    DType scale_dtype          = DType::FP32;
    std::int32_t scale_ne[4]   = {1, 1, 1, 1};
    std::int64_t scale_nb[4]   = {0, 0, 0, 0};
    float weight_scale_divisor = 0.0F;
    float input_scale_divisor  = 0.0F;
    // nvfp4_rg16_v1: the matrix's FP32 multiplier (ModelOpt weight_scale_2), as stored.
    float weight_multiplier = 0.0F;
    // A static FP8 A8 input: its FP32 activation scale s (codes e4m3(x * fl32(1 / s))), as stored;
    // 0 when the input has none.
    float input_scale = 0.0F;
    // bf16_p12: the parent's escape list.
    const void* escapes = nullptr;
    // Optional borrowed pointer to a pre-packed FP8 E4M3 copy for HC Q8 fast-path execution.
    // Ownership lives in Forward::hc_fp8_buffers_ (keyed by &Weight in Forward::hc_fp8_map_);
    // valid only for the lifetime of the owning Forward instance.
    const std::uint8_t* prepacked_fp8 = nullptr;
};

} // namespace infernix
