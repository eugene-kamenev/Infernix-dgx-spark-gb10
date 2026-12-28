#pragma once

// Hy4.1 Flash (HYV4FlashForCausalLM / model type hy4_flash), text component. Layers are 0-based.
// The artifact's config record is checked against the one form this implementation computes: the
// constants below are the kernels' geometry, the rest is read.

#include "artifact/schema.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace infernix::models::hy4_flash {

inline constexpr std::int32_t kHidden        = 3072;
inline constexpr std::int32_t kStreams       = 4;
inline constexpr std::int32_t kQueryLatent   = 1024;
inline constexpr std::int32_t kKeyValueWidth = 576; // 512 latent values, 64 rotary key values
inline constexpr std::int32_t kSparseHeads   = 32;
inline constexpr std::int32_t kSlidingHeads  = 64;
inline constexpr std::int32_t kHeadWidth     = 256;
inline constexpr std::int32_t kExperts       = 512;
inline constexpr std::int32_t kRoutedExperts = 16;
inline constexpr std::int32_t kExpertWidth   = 1536; // the expert latent and intermediate widths
inline constexpr std::int32_t kEngramHeads   = 16;
inline constexpr std::int32_t kEngramWidth   = 96;
inline constexpr std::int32_t kEngramHistory = 2; // earlier token ids an n-gram row depends on

enum class MixerKind : std::uint8_t { Sparse, Sliding };

/// One n-gram table volume as the artifact records it.
struct EngramTableConfig {
    std::string format;
    std::uint64_t rows           = 0;
    std::uint32_t row_bytes      = 0;
    std::uint32_t rows_per_block = 0;
    std::uint32_t block_bytes    = 0;
    std::uint32_t header_bytes   = 0;
    std::uint64_t blocks         = 0;
    std::uint64_t file_bytes     = 0;
    std::array<std::uint8_t, 16> volume_id{};
};

struct EngramLayerConfig {
    std::uint32_t layer    = 0;
    std::uint64_t row_base = 0;
    std::array<std::uint64_t, kEngramHeads> head_sizes{};
    std::array<std::uint64_t, kEngramHeads> head_offsets{};
    std::array<std::uint64_t, 3> multipliers{};
};

struct EngramConfig {
    std::int32_t pad_token_id = 0;
    std::vector<EngramLayerConfig> layers;
    EngramTableConfig table;
};

struct Config {
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    std::uint32_t intermediate_size       = 0; // layer 0's dense MLP
    float rms_norm_eps                    = 0;
    float sparse_rope_theta               = 0;
    float sliding_rope_theta              = 0;
    float routed_scaling_factor           = 0;
    float expert_limit                    = 0;
    float hc_eps                          = 0;
    float hc_magnitude                    = 0;
    std::int32_t bos_token_id             = 0;
    std::int32_t eos_token_id             = 0;
    std::vector<MixerKind> layer_types;
    std::vector<bool> dense_ffn;
    EngramConfig engram;

    [[nodiscard]] bool sparse(std::uint32_t layer) const { return layer_types.at(layer) == MixerKind::Sparse; }
    [[nodiscard]] std::int32_t heads(std::uint32_t layer) const { return sparse(layer) ? kSparseHeads : kSlidingHeads; }
    /// The index of the layer's Engram record, or -1.
    [[nodiscard]] int engram_index(std::uint32_t layer) const noexcept;
};

/// Throws artifact::ArtifactError for any record this implementation does not compute exactly.
[[nodiscard]] Config parse_config(const artifact::Directory& directory);

} // namespace infernix::models::hy4_flash
