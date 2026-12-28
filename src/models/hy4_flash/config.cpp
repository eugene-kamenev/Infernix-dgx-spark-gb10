#include "models/hy4_flash/config.h"

#include <cmath>
#include <limits>

namespace infernix::models::hy4_flash {
namespace {

using artifact::ArtifactError;
using artifact::Json;
using artifact::require_members;
using artifact::require_u64;

std::uint32_t integer(const Json& value, const char* name) {
    const auto n = require_u64(value.at(name), name, true);
    if (n > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw ArtifactError(std::string(name) + " exceeds the int32 range");
    }
    return static_cast<std::uint32_t>(n);
}

void fixed(const Json& value, const char* name, std::uint32_t expected) {
    const auto got = integer(value, name);
    if (got != expected) {
        throw ArtifactError("Hy4.1 Flash " + std::string(name) + " must be " + std::to_string(expected) + ", got " +
                            std::to_string(got));
    }
}

float real(const Json& value, const char* name) {
    const auto& item = value.at(name);
    if (!item.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float out = item.get<float>();
    if (!std::isfinite(out) || out <= 0.0F) { throw ArtifactError(std::string(name) + " must be positive and finite"); }
    return out;
}

std::int32_t token(const Json& value, const char* name, std::uint32_t vocab) {
    const auto id = require_u64(value.at(name), name);
    if (id >= vocab) { throw ArtifactError(std::string(name) + " is outside the vocabulary"); }
    return static_cast<std::int32_t>(id);
}

template <std::size_t N>
std::array<std::uint64_t, N> integers(const Json& value, const char* name) {
    const auto& items = value.at(name);
    if (!items.is_array() || items.size() != N) {
        throw ArtifactError(std::string(name) + " must hold " + std::to_string(N) + " integers");
    }
    std::array<std::uint64_t, N> out{};
    for (std::size_t i = 0; i < N; ++i) { out[i] = require_u64(items[i], name); }
    return out;
}

EngramTableConfig table(const Json& value) {
    require_members(value,
                    {"format", "rows", "row_bytes", "rows_per_block", "block_bytes", "header_bytes", "blocks",
                     "file_bytes", "volume_id"},
                    {}, "Engram table");
    EngramTableConfig out;
    out.format         = value.at("format").get<std::string>();
    out.rows           = require_u64(value.at("rows"), "rows", true);
    out.row_bytes      = integer(value, "row_bytes");
    out.rows_per_block = integer(value, "rows_per_block");
    out.block_bytes    = integer(value, "block_bytes");
    out.header_bytes   = integer(value, "header_bytes");
    out.blocks         = require_u64(value.at("blocks"), "blocks", true);
    out.file_bytes     = require_u64(value.at("file_bytes"), "file_bytes", true);
    if (out.format != "bf16") { throw ArtifactError("the Engram volume must hold BF16 rows, not " + out.format); }
    if (out.row_bytes != 2U * kEngramWidth || std::uint64_t{out.rows_per_block} * out.row_bytes > out.block_bytes ||
        out.blocks != (out.rows + out.rows_per_block - 1) / out.rows_per_block ||
        out.file_bytes != out.header_bytes + out.blocks * out.block_bytes ||
        out.rows > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError("Engram table geometry is inconsistent");
    }
    const auto id = value.at("volume_id").get<std::string>();
    if (id.size() != 32 || id.find_first_not_of("0123456789abcdef") != std::string::npos) {
        throw ArtifactError("an Engram volume_id is 32 lowercase hexadecimal digits");
    }
    for (std::size_t i = 0; i < 16; ++i) {
        out.volume_id[i] = static_cast<std::uint8_t>(std::stoul(id.substr(2 * i, 2), nullptr, 16));
    }
    return out;
}

EngramConfig engram(const Json& value, const Config& text) {
    require_members(value, {"ngram_size", "heads_per_ngram", "head_width", "pad_token_id", "layers", "table"},
                    {"seed", "compressed_vocab_size"}, "Engram config");
    fixed(value, "ngram_size", kEngramHistory + 1);
    fixed(value, "heads_per_ngram", kEngramHeads / 2);
    fixed(value, "head_width", kEngramWidth);
    EngramConfig out;
    out.pad_token_id = token(value, "pad_token_id", text.vocab_size);
    out.table        = table(value.at("table"));
    std::uint64_t rows = 0;
    for (const auto& item : value.at("layers")) {
        require_members(item, {"layer", "row_base", "rows", "head_sizes", "head_offsets", "multipliers"}, {"layer_id"},
                        "Engram layer");
        EngramLayerConfig layer;
        layer.layer        = integer(item, "layer");
        layer.row_base     = require_u64(item.at("row_base"), "row_base");
        layer.head_sizes   = integers<kEngramHeads>(item, "head_sizes");
        layer.head_offsets = integers<kEngramHeads>(item, "head_offsets");
        layer.multipliers  = integers<3>(item, "multipliers");
        std::uint64_t at   = 0;
        for (int h = 0; h < kEngramHeads; ++h) {
            if (layer.head_offsets[h] != at || layer.head_sizes[h] == 0) {
                throw ArtifactError("Engram head tables must be adjacent and not empty");
            }
            at += layer.head_sizes[h];
        }
        for (const auto m : layer.multipliers) {
            if (m % 2 == 0) { throw ArtifactError("an Engram hash multiplier must be odd"); }
        }
        if (layer.layer >= text.num_hidden_layers || layer.row_base != rows ||
            require_u64(item.at("rows"), "rows") != at || (!out.layers.empty() && out.layers.back().layer >= layer.layer)) {
            throw ArtifactError("Engram layer records are inconsistent");
        }
        rows += at;
        out.layers.push_back(layer);
    }
    if (out.layers.empty() || rows != out.table.rows) {
        throw ArtifactError("Engram layers do not cover the table");
    }
    return out;
}

} // namespace

int Config::engram_index(std::uint32_t layer) const noexcept {
    for (std::size_t i = 0; i < engram.layers.size(); ++i) {
        if (engram.layers[i].layer == layer) { return static_cast<int>(i); }
    }
    return -1;
}

Config parse_config(const artifact::Directory& directory) {
    const Json& c = directory.component("text").config;
    require_members(c,
                    {"architectures", "model_type", "hidden_size", "vocab_size", "num_hidden_layers",
                     "max_position_embeddings", "intermediate_size", "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim",
                     "qk_rope_head_dim", "v_head_dim", "sliding_window", "rms_norm_eps", "layer_types", "ffn_layer_types",
                     "sparse_num_attention_heads", "sliding_num_attention_heads", "sparse_rope_theta",
                     "sliding_rope_theta", "mrope_section", "index_num_heads", "index_head_dim", "index_topk",
                     "index_group_size", "num_experts", "num_experts_per_tok", "moe_intermediate_size", "moe_latent_size",
                     "routed_scaling_factor", "expert_gate_max", "expert_up_limit", "hc_streams", "hc_eps",
                     "hc_magnitude", "bos_token_id", "eos_token_id", "pad_token_id", "engram"},
                    {"expert_a4_activations"}, "Hy4.1 Flash text config");
    if (c.at("architectures") != Json::array({"HYV4FlashForCausalLM"}) || c.at("model_type") != "hy4_flash") {
        throw ArtifactError("the text component is not HYV4FlashForCausalLM / hy4_flash");
    }
    fixed(c, "hidden_size", kHidden);
    fixed(c, "q_lora_rank", kQueryLatent);
    fixed(c, "kv_lora_rank", 512);
    fixed(c, "qk_nope_head_dim", 192);
    fixed(c, "qk_rope_head_dim", 64);
    fixed(c, "v_head_dim", kHeadWidth);
    fixed(c, "sliding_window", 512);
    fixed(c, "sparse_num_attention_heads", kSparseHeads);
    fixed(c, "sliding_num_attention_heads", kSlidingHeads);
    fixed(c, "index_num_heads", 16);
    fixed(c, "index_head_dim", 128);
    fixed(c, "index_topk", 2048);
    fixed(c, "index_group_size", 4);
    fixed(c, "num_experts", kExperts);
    fixed(c, "num_experts_per_tok", kRoutedExperts);
    fixed(c, "moe_intermediate_size", kExpertWidth);
    fixed(c, "moe_latent_size", kExpertWidth);
    fixed(c, "hc_streams", kStreams);
    if (c.at("mrope_section") != Json::array({12, 10, 10})) { throw ArtifactError("mrope_section must be [12, 10, 10]"); }

    Config out;
    out.vocab_size              = integer(c, "vocab_size");
    out.num_hidden_layers       = integer(c, "num_hidden_layers");
    out.max_position_embeddings = integer(c, "max_position_embeddings");
    out.intermediate_size       = integer(c, "intermediate_size");
    out.rms_norm_eps            = real(c, "rms_norm_eps");
    out.sparse_rope_theta       = real(c, "sparse_rope_theta");
    out.sliding_rope_theta      = real(c, "sliding_rope_theta");
    out.routed_scaling_factor   = real(c, "routed_scaling_factor");
    out.expert_limit            = real(c, "expert_gate_max");
    out.hc_eps                  = real(c, "hc_eps");
    out.hc_magnitude            = real(c, "hc_magnitude");
    if (real(c, "expert_up_limit") != out.expert_limit) {
        throw ArtifactError("expert_gate_max and expert_up_limit must agree");
    }
    out.bos_token_id  = token(c, "bos_token_id", out.vocab_size);
    out.eos_token_id  = token(c, "eos_token_id", out.vocab_size);
    const auto& mixer = c.at("layer_types");
    const auto& ffn   = c.at("ffn_layer_types");
    if (!mixer.is_array() || !ffn.is_array() || mixer.size() != out.num_hidden_layers ||
        ffn.size() != out.num_hidden_layers) {
        throw ArtifactError("layer_types and ffn_layer_types must describe every layer");
    }
    for (std::uint32_t i = 0; i < out.num_hidden_layers; ++i) {
        if ((mixer[i] != "sparse" && mixer[i] != "sliding") || (ffn[i] != "dense" && ffn[i] != "moe")) {
            throw ArtifactError("unknown layer kind");
        }
        out.layer_types.push_back(mixer[i] == "sparse" ? MixerKind::Sparse : MixerKind::Sliding);
        out.dense_ffn.push_back(ffn[i] == "dense");
    }
    out.engram = engram(c.at("engram"), out);
    return out;
}

} // namespace infernix::models::hy4_flash
