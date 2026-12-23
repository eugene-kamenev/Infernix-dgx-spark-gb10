#include "models/nemochonk/config.h"

#include "artifact/schema.h"
#include "models/registry.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace infernix::models::nemochonk {
namespace {

using artifact::ArtifactError;
using artifact::Json;
using artifact::require_members;
using artifact::require_u64;

std::uint32_t integer(const Json& value, std::string_view label, bool positive = true) {
    const auto n = require_u64(value, label, positive);
    if (n > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw ArtifactError(std::string(label) + ": config dimension exceeds int32 range");
    }
    return static_cast<std::uint32_t>(n);
}

std::uint32_t dimension(const Json& config, const char* name) {
    return integer(config.at(name), name);
}

float positive_float(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || result <= 0) {
        throw ArtifactError(std::string(name) + " must be positive finite FP32");
    }
    return result;
}

bool flag(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_boolean()) { throw ArtifactError(std::string(name) + " must be a boolean"); }
    return value.get<bool>();
}

IndexerConfig indexer(const Json& value, std::uint32_t blocks) {
    require_members(value,
                    {"heads", "head_dim", "top_k", "norm_eps", "fp8_indexer", "fp8_kv_cache"},
                    {"pattern"}, "DSA indexer");
    IndexerConfig out;
    out.heads       = dimension(value, "heads");
    out.head_dim    = dimension(value, "head_dim");
    out.top_k       = dimension(value, "top_k");
    out.norm_eps    = positive_float(value, "norm_eps");
    out.fp8_indexer = flag(value, "fp8_indexer");
    out.fp8_kv_cache = flag(value, "fp8_kv_cache");
    if (out.top_k == 0) { throw ArtifactError("DSA indexer top_k must be positive"); }
    if (value.contains("pattern")) {
        const auto& pattern = value.at("pattern");
        if (!pattern.is_array() || pattern.size() != blocks) {
            throw ArtifactError("DSA indexer pattern must describe every block");
        }
        for (const auto& item : pattern) {
            if (!item.is_string()) { throw ArtifactError("DSA indexer pattern entries must be strings"); }
            const auto mode = item.get<std::string>();
            if (mode == "F") {
                out.has_indexer.push_back(true);
            } else if (mode == "D" || mode == "S") {
                // "D": the block does not run the DSA indexer (a GDP block); "S" would reuse the
                // previous indexer's top-k — the preview checkpoint has no shared-indexer block.
                if (mode == "S") { throw ArtifactError("shared DSA indexer blocks are not supported"); }
                out.has_indexer.push_back(false);
            } else {
                throw ArtifactError("DSA indexer pattern entries must be F, S or D");
            }
        }
    }
    return out;
}

TextConfig text(const Json& value) {
    require_members(value,
                    {"hidden_size", "vocab_size", "num_hidden_layers", "max_position_embeddings",
                     "rms_norm_eps", "rope_theta", "tie_word_embeddings", "activation_tanh_clamp_scale",
                     "num_attention_heads", "num_key_value_heads", "head_dim", "layer_types",
                     "ffn_layer_types", "linear_num_key_heads", "linear_key_head_dim",
                     "linear_num_value_heads", "linear_value_head_dim", "linear_conv_kernel_dim",
                     "linear_num_householder", "linear_decay_lower_bound", "num_residual_streams",
                     "wide_residual_max_forget", "wide_residual_write_init_scale",
                     "wide_residual_retention_init", "num_experts", "num_experts_per_tok",
                     "moe_intermediate_size", "moe_latent_size", "n_shared_experts",
                     "routed_scaling_factor", "norm_topk_prob", "use_load_balancing_bias",
                     "first_k_dense_replace", "index_topk", "index_n_heads", "index_head_dim",
                     "indexer_norm_eps", "dsa_fp8_indexer", "dsa_fp8_kv_cache", "architectures",
                     "model_type", "hidden_act", "linear_decay_activation", "linear_output_gate",
                     "scoring_func", "router_bias_space"},
                    {"index_topk_pattern", "head_dtype", "eos_token_id"},
                    "NemoChonk text config");
    auto fixed_string = [&value](const char* name, const char* expected) {
        if (!value.at(name).is_string() || value.at(name).get<std::string>() != expected) {
            throw ArtifactError(std::string(name) + " must be '" + expected + "'");
        }
    };
    fixed_string("hidden_act", "clamped_relu2");
    fixed_string("linear_decay_activation", "softplus");
    fixed_string("linear_output_gate", "mamba2");
    fixed_string("scoring_func", "sigmoid");
    fixed_string("router_bias_space", "score");
    TextConfig out;
    out.hidden_size             = dimension(value, "hidden_size");
    out.vocab_size              = dimension(value, "vocab_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    out.rope_theta              = positive_float(value, "rope_theta");
    out.activation_tanh_clamp_scale = positive_float(value, "activation_tanh_clamp_scale");
    out.tie_word_embeddings     = flag(value, "tie_word_embeddings");
    if (value.contains("head_dtype")) {
        if (!value.at("head_dtype").is_string()) { throw ArtifactError("head_dtype must be a string"); }
        const auto dtype = value.at("head_dtype").get<std::string>();
        if (dtype == "float32") {
            out.head_fp32 = true;
        } else if (dtype != "bfloat16") {
            throw ArtifactError("head_dtype must be float32 or bfloat16");
        }
    }
    if (value.contains("eos_token_id")) {
        if (!value.at("eos_token_id").is_number_integer()) {
            throw ArtifactError("eos_token_id must be an integer");
        }
        out.eos_token_id = value.at("eos_token_id").get<std::int32_t>();
    }
    if (out.tie_word_embeddings) { throw ArtifactError("NemoChonk embeddings are untied"); }

    out.attention.heads    = dimension(value, "num_attention_heads");
    out.attention.kv_heads = dimension(value, "num_key_value_heads");
    out.attention.head_dim = dimension(value, "head_dim");
    if (out.attention.heads % out.attention.kv_heads) {
        throw ArtifactError("attention heads must be divisible by KV heads");
    }
    out.gdp.key_heads     = dimension(value, "linear_num_key_heads");
    out.gdp.key_head_dim  = dimension(value, "linear_key_head_dim");
    out.gdp.value_heads   = dimension(value, "linear_num_value_heads");
    out.gdp.value_head_dim = dimension(value, "linear_value_head_dim");
    out.gdp.conv_kernel   = dimension(value, "linear_conv_kernel_dim");
    out.gdp.householder   = dimension(value, "linear_num_householder");
    if (out.gdp.key_heads != out.gdp.value_heads) {
        throw ArtifactError("GDP requires equal key and value head counts");
    }
    const auto& lower = value.at("linear_decay_lower_bound");
    if (!lower.is_null()) {
        if (!lower.is_number()) { throw ArtifactError("linear_decay_lower_bound must be null or a real"); }
        out.gdp.decay_lower_bound_set = true;
        out.gdp.decay_lower_bound     = lower.get<float>();
    }

    const auto& layers = value.at("layer_types");
    const auto& ffns   = value.at("ffn_layer_types");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers ||
        !ffns.is_array() || ffns.size() != out.num_hidden_layers) {
        throw ArtifactError("layer_types and ffn_layer_types must describe every block");
    }
    for (const auto& item : layers) {
        if (!item.is_string()) { throw ArtifactError("layer_types entries must be strings"); }
        const auto kind = item.get<std::string>();
        if (kind == "linear_attention") {
            out.layer_types.push_back(MixerKind::Gdp);
        } else if (kind == "full_attention") {
            out.layer_types.push_back(MixerKind::Dsa);
        } else {
            throw ArtifactError("layer_types entries must be linear_attention or full_attention");
        }
    }
    for (const auto& item : ffns) {
        if (!item.is_string()) { throw ArtifactError("ffn_layer_types entries must be strings"); }
        const auto kind = item.get<std::string>();
        if (kind == "none") {
            out.ffn_layer_types.push_back(FfnKind::None);
        } else if (kind == "dense") {
            out.ffn_layer_types.push_back(FfnKind::Dense);
        } else if (kind == "moe") {
            out.ffn_layer_types.push_back(FfnKind::Moe);
        } else {
            throw ArtifactError("ffn_layer_types entries must be none, dense or moe");
        }
    }
    out.first_k_dense_replace = dimension(value, "first_k_dense_replace");
    if (out.first_k_dense_replace > out.num_hidden_layers) {
        throw ArtifactError("first_k_dense_replace exceeds the block count");
    }

    out.residual.streams           = dimension(value, "num_residual_streams");
    out.residual.max_forget        = positive_float(value, "wide_residual_max_forget");
    out.residual.write_init_scale  = value.value("wide_residual_write_init_scale", 0.01F);
    out.residual.retention_init    = value.value("wide_residual_retention_init", 0.999F);
    if (out.residual.streams == 0) { throw ArtifactError("num_residual_streams must be positive"); }

    out.moe.experts     = dimension(value, "num_experts");
    out.moe.top_k       = dimension(value, "num_experts_per_tok");
    out.moe.intermediate = dimension(value, "moe_intermediate_size");
    out.moe.latent      = dimension(value, "moe_latent_size");
    out.moe.shared      = dimension(value, "n_shared_experts");
    out.moe.routed_scale = positive_float(value, "routed_scaling_factor");
    out.moe.norm_topk_prob      = flag(value, "norm_topk_prob");
    out.moe.load_balancing_bias = flag(value, "use_load_balancing_bias");
    if (out.moe.top_k > out.moe.experts) { throw ArtifactError("MoE top_k exceeds the expert count"); }
    if (out.moe.shared != 1) { throw ArtifactError("NemoChonk has one shared expert"); }

    out.indexer.heads       = dimension(value, "index_n_heads");
    out.indexer.head_dim    = dimension(value, "index_head_dim");
    out.indexer.top_k       = dimension(value, "index_topk");
    out.indexer.norm_eps    = positive_float(value, "indexer_norm_eps");
    out.indexer.fp8_indexer = flag(value, "dsa_fp8_indexer");
    out.indexer.fp8_kv_cache = flag(value, "dsa_fp8_kv_cache");
    if (value.contains("index_topk_pattern")) {
        const auto& pattern = value.at("index_topk_pattern");
        if (!pattern.is_array() || pattern.size() != out.num_hidden_layers) {
            throw ArtifactError("index_topk_pattern must describe every block");
        }
        for (const auto& item : pattern) {
            if (!item.is_string()) { throw ArtifactError("index_topk_pattern entries must be strings"); }
            const auto mode = item.get<std::string>();
            if (mode == "F") {
                out.indexer.has_indexer.push_back(true);
            } else if (mode == "D") {
                out.indexer.has_indexer.push_back(false);
            } else if (mode == "S") {
                throw ArtifactError("shared DSA indexer blocks are not supported");
            } else {
                throw ArtifactError("index_topk_pattern entries must be F, S or D");
            }
        }
    }
    if (out.indexer.has_indexer.size() == out.num_hidden_layers) {
        for (std::uint32_t i = 0; i < out.num_hidden_layers; ++i) {
            if (out.layer_types[i] != MixerKind::Dsa && out.indexer.has_indexer[i]) {
                throw ArtifactError("a GDP block cannot own a DSA indexer");
            }
        }
    }
    return out;
}

VisionConfig vision(const Json& value) {
    require_members(value,
                    {"hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size",
                     "patch_size", "image_size", "max_image_size", "spatial_merge_size", "num_channels",
                     "rope_theta", "image_token_id", "image_break_token_id", "image_end_token_id",
                     "gelu_tanh_approximate", "pre_mm_projector_norm", "adapter_bias", "out_hidden_size"},
                    {"projector"}, "NemoChonk vision config");
    VisionConfig out;
    out.hidden_size         = dimension(value, "hidden_size");
    out.num_hidden_layers   = dimension(value, "num_hidden_layers");
    out.num_attention_heads = dimension(value, "num_attention_heads");
    out.intermediate_size   = dimension(value, "intermediate_size");
    out.patch_size          = dimension(value, "patch_size");
    out.image_size          = dimension(value, "image_size");
    out.max_image_size      = dimension(value, "max_image_size");
    out.spatial_merge_size  = dimension(value, "spatial_merge_size");
    out.num_channels        = dimension(value, "num_channels");
    out.rope_theta          = positive_float(value, "rope_theta");
    out.image_token_id      = dimension(value, "image_token_id");
    out.image_break_token_id = dimension(value, "image_break_token_id");
    out.image_end_token_id  = dimension(value, "image_end_token_id");
    out.gelu_tanh_approximate = flag(value, "gelu_tanh_approximate");
    out.pre_mm_projector_norm = flag(value, "pre_mm_projector_norm");
    out.adapter_bias        = flag(value, "adapter_bias");
    out.out_hidden_size     = dimension(value, "out_hidden_size");
    return out;
}

MtpConfig mtp(const Json& value, std::uint32_t blocks) {
    require_members(value, {"n_layers", "depth", "is_moe", "shortcut_moe", "dsa"},
                    {"architectures", "nope", "norm_strategy", "target_activation_layers"},
                    "NemoChonk MTP config");
    MtpConfig out;
    out.layers   = dimension(value, "n_layers");
    out.depth    = dimension(value, "depth");
    out.is_moe   = flag(value, "is_moe");
    out.shortcut_moe = flag(value, "shortcut_moe");
    if (value.contains("norm_strategy") &&
        (!value.at("norm_strategy").is_string() || value.at("norm_strategy").get<std::string>() != "megatron")) {
        throw ArtifactError("MTP norm_strategy must be megatron");
    }
    if (value.contains("target_activation_layers") &&
        (!value.at("target_activation_layers").is_string() ||
         value.at("target_activation_layers").get<std::string>() != "-1")) {
        throw ArtifactError("MTP target_activation_layers must be '-1'");
    }
    const auto& mtp_dsa = value.at("dsa");
    IndexerConfig dsa;
    require_members(mtp_dsa, {"topk", "n_heads", "head_dim", "norm_eps", "fp8_indexer", "fp8_kv_cache"},
                    {"sharing", "rope_head_dim", "match_nope", "ssmax_scaling"}, "MTP DSA indexer");
    dsa.heads = dimension(mtp_dsa, "n_heads");
    dsa.head_dim = dimension(mtp_dsa, "head_dim");
    dsa.top_k = dimension(mtp_dsa, "topk");
    dsa.norm_eps = positive_float(mtp_dsa, "norm_eps");
    dsa.fp8_indexer = flag(mtp_dsa, "fp8_indexer");
    dsa.fp8_kv_cache = flag(mtp_dsa, "fp8_kv_cache");
    out.dsa = dsa;
    return out;
}

} // namespace

Config parse_config(const artifact::Directory& directory, const LoadOptions& options) {
    try {
        if (options.purpose != EnginePurpose::Generation && options.purpose != EnginePurpose::CausalScoring) {
            throw ArtifactError("unknown loading purpose");
        }
        const auto& component = directory.component("text");
        const auto& value     = component.config;
        const auto& architectures = value.at("architectures");
        if (!architectures.is_array() || architectures.empty()) {
            throw ArtifactError("the artifact names no architecture");
        }
        if (resolve_architecture(artifact::require_id(architectures[0], "architecture"),
                                 artifact::require_id(value.at("model_type"), "model_type")) !=
            Architecture::NemoChonk) {
            throw ArtifactError("this build expects NemoChonkForCausalLM / nemochonk_text");
        }
        Config out;
        out.text = text(value);
        out.text.lossless         = options.lossless;
        out.text.design_reference = options.lossless && options.reference;
        if (directory.components.contains("vision")) {
            out.vision = vision(directory.component("vision").config);
        }
        if (directory.components.contains("mtp")) {
            out.mtp = mtp(directory.component("mtp").config, out.text.num_hidden_layers);
        }
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("NemoChonk config: ") + error.what());
    }
}

DFlash2Config parse_dflash2_config(const artifact::Directory& companion, const TextConfig& target) {
    try {
        if (!companion.companion || companion.components.size() != 1 ||
            !companion.components.contains("dflash2")) {
            throw ArtifactError(
                "the draft model must be a DFlash2 companion artifact (one dflash2 component, no text)");
        }
        const Json& value = companion.component("dflash2").config;
        require_members(value,
                        {"architectures", "model_type", "intermediate_size", "num_attention_heads",
                         "num_key_value_heads", "head_dim", "num_hidden_layers",
                         "max_position_embeddings", "rms_norm_eps", "rope_parameters",
                         "layer_types", "dflash_config", "target_config"},
                        {"is_causal", "sliding_window", "no_rope_layers"}, "DFlash2 config");
        const auto& names = value.at("architectures");
        if (!names.is_array() || names.size() != 1 || names[0] != "DFlash2DraftModel" ||
            value.at("model_type") != "qwen3") {
            throw ArtifactError("the draft model is not a DFlash2DraftModel");
        }
        const Json& t = value.at("target_config");
        require_members(t, {"architectures", "hidden_size", "vocab_size", "num_hidden_layers"}, {},
                        "DFlash2 target");
        if (!t.at("architectures").is_array() || t.at("architectures").size() != 1 ||
            t.at("architectures")[0] != "NemoChonkForCausalLM" ||
            dimension(t, "hidden_size") != target.hidden_size ||
            dimension(t, "vocab_size") != target.vocab_size ||
            dimension(t, "num_hidden_layers") != target.num_hidden_layers) {
            throw ArtifactError("the DFlash2 drafter was converted for another target (" +
                                t.dump() + ")");
        }
        DFlash2Config out;
        out.layers             = dimension(value, "num_hidden_layers");
        out.attention.heads    = dimension(value, "num_attention_heads");
        out.attention.kv_heads = dimension(value, "num_key_value_heads");
        out.attention.head_dim = dimension(value, "head_dim");
        out.intermediate       = dimension(value, "intermediate_size");
        out.rms_norm_eps       = positive_float(value, "rms_norm_eps");
        if (value.contains("is_causal")) {
            if (!value.at("is_causal").is_boolean()) {
                throw ArtifactError("is_causal must be boolean");
            }
            out.causal = value.at("is_causal").get<bool>();
        }
        require_members(value.at("rope_parameters"), {"rope_theta"}, {}, "DFlash2 RoPE");
        out.rope_theta = positive_float(value.at("rope_parameters"), "rope_theta");
        const std::uint64_t q_w =
            static_cast<std::uint64_t>(out.attention.heads) * out.attention.head_dim;
        const std::uint64_t kv_w =
            static_cast<std::uint64_t>(out.attention.kv_heads) * out.attention.head_dim;
        const std::uint64_t max_i32 =
            static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
        if (out.attention.heads % out.attention.kv_heads || out.attention.head_dim % 2 ||
            q_w > max_i32 || kv_w > max_i32 || q_w + 2U * kv_w > max_i32 ||
            static_cast<std::uint64_t>(out.intermediate) * 2U > max_i32) {
            throw ArtifactError("invalid DFlash2 attention geometry");
        }
        const auto& layers = value.at("layer_types");
        if (!layers.is_array() || layers.size() != out.layers) {
            throw ArtifactError("DFlash2 layer_types length mismatch");
        }
        bool any_sliding = false;
        out.layer_is_sliding.reserve(out.layers);
        for (const auto& layer : layers) {
            if (layer == "sliding_attention") {
                out.layer_is_sliding.push_back(true);
                any_sliding = true;
            } else if (layer == "full_attention") {
                out.layer_is_sliding.push_back(false);
            } else {
                throw ArtifactError("DFlash2 layer_types entries must be sliding_attention or full_attention");
            }
        }
        if (any_sliding) {
            if (!value.contains("sliding_window")) {
                throw ArtifactError("DFlash2 sliding_attention layers require sliding_window");
            }
            out.window = dimension(value, "sliding_window");
        }
        out.layer_has_rope.assign(out.layers, true);
        if (value.contains("no_rope_layers")) {
            const auto& nr = value.at("no_rope_layers");
            if (!nr.is_array()) { throw ArtifactError("no_rope_layers must be an array"); }
            for (const auto& item : nr) {
                const auto idx = integer(item, "no_rope_layers entry", false);
                if (idx >= out.layers) {
                    throw ArtifactError("no_rope_layers entry exceeds layer count");
                }
                out.layer_has_rope[idx] = false;
            }
        }
        const Json& d = value.at("dflash_config");
        require_members(d,
                        {"target_layer_ids", "mask_token_id", "conv_kernel_size", "conv_group_size",
                         "selector_rank", "selector_top_k"},
                        {"block_size", "tap_mode"}, "DFlash2 dflash_config");
        if (d.contains("tap_mode")) {
            if (!d.at("tap_mode").is_string() ||
                d.at("tap_mode").get<std::string>() != "block_readout") {
                throw ArtifactError("NemoChonk DFlash2 tap_mode must be 'block_readout'");
            }
        }
        if (d.contains("block_size")) {
            out.block_size = dimension(d, "block_size");
            if (out.block_size < 2 || out.block_size > 16) {
                throw ArtifactError("DFlash2 block_size must be in [2, 16]");
            }
        }
        const auto& taps = d.at("target_layer_ids");
        if (!taps.is_array() || taps.empty()) {
            throw ArtifactError("target_layer_ids must be nonempty");
        }
        for (const auto& tap : taps) {
            const auto layer = integer(tap, "target layer", false);
            if (layer >= target.num_hidden_layers ||
                (!out.target_layer_ids.empty() && layer <= out.target_layer_ids.back())) {
                throw ArtifactError("target_layer_ids must be ascending target layers");
            }
            out.target_layer_ids.push_back(layer);
        }
        out.mask_token_id  = integer(d.at("mask_token_id"), "mask token", false);
        out.conv_kernel    = dimension(d, "conv_kernel_size");
        out.conv_group     = dimension(d, "conv_group_size");
        out.selector_rank  = dimension(d, "selector_rank");
        out.selector_top_k = dimension(d, "selector_top_k");
        if (out.selector_top_k < 16U) {
            throw ArtifactError("DFlash2 selector_top_k must be >= 16");
        }
        if (out.mask_token_id >= target.vocab_size) {
            throw ArtifactError("the mask token exceeds the embedding rows");
        }
        if (target.hidden_size % out.conv_group) {
            throw ArtifactError("the DFlash2 conv group does not divide the hidden width");
        }
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("DFlash2 companion config: ") + error.what());
    }
}

bool dflash2_companion_of(const artifact::Directory& companion, const TextConfig& target) noexcept {
    try {
        (void)parse_dflash2_config(companion, target);
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace infernix::models::nemochonk
