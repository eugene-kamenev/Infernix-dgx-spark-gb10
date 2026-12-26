// infernix::models::nemochonk - native execution parameters of a loaded model.

#include "models/nemochonk/execution/parameters.h"

#include "infernix/ops/screened_head.h"
#include "infernix/ops/weight_input.h"
#include "infernix/ops/tiered_lm_head.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::models::nemochonk::execution {
namespace {

Tensor tensor(const Model& model, WeightId id, std::initializer_list<std::int32_t> shape) {
    return weight_tensor(model.weight(id).view, shape);
}

LinearParameters linear(const Model& model, WeightId id, bool allow_a8 = true) {
    const auto& view = model.weight(id).view;
    if (view.shape.size() != 2) {
        throw std::invalid_argument(model.weight(id).name + ": a projection parameter must be a matrix");
    }
    LinearParameters out;
    try {
        out.weight = device_native_weight(view);
        if (out.weight.qtype == QType::NVFP4 && out.weight.input_scale_divisor == 0.0F) {
            out.weight.input_scale_divisor = 1.0F;
        }
    } catch (const std::exception& error) {
        throw std::runtime_error(model.weight(id).name + ": " + error.what());
    }
    if (out.weight.qtype == QType::NVFP4) {
        out.policy = allow_a8 ? ops::LinearPolicy::AllowA4Residual : ops::LinearPolicy::A16Only;
    } else {
        const bool tma_aligned = out.weight.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
                                 out.weight.n >= 512 && out.weight.k >= 768 &&
                                 (out.weight.n % 128 == 0) && (out.weight.k % 128 == 0);
        out.policy = (allow_a8 && tma_aligned) ? ops::LinearPolicy::AllowA8 : ops::LinearPolicy::A16Only;
    }
    return out;
}

LinearParameters linear_2d_view(const Model& model, WeightId id,
                                std::int32_t rows, std::int32_t cols) {
    WeightView view = model.weight(id).view;
    view.shape      = {static_cast<std::uint64_t>(rows), static_cast<std::uint64_t>(cols)};
    LinearParameters out;
    try {
        out.weight = device_native_weight(view);
    } catch (const std::exception& error) {
        throw std::runtime_error(model.weight(id).name + ": " + error.what());
    }
    out.policy = ops::LinearPolicy::A16Only;
    return out;
}

Weight weight(const Model& model, WeightId id) {
    try {
        return device_native_weight(model.weight(id).view);
    } catch (const std::exception& error) {
        throw std::runtime_error(model.weight(id).name + ": " + error.what());
    }
}

ConnectionParameters connection(const Model& model, const ConnectionWeights& w, std::uint32_t streams) {
    ConnectionParameters out;
    out.read = tensor(model, w.read, {static_cast<std::int32_t>(streams)});
    out.write = tensor(model, w.write, {static_cast<std::int32_t>(streams)});
    out.retention = tensor(model, w.retention, {static_cast<std::int32_t>(streams)});
    return out;
}

IndexerParameters indexer(const Model& model, const Config& c, const IndexerWeights& w) {
    const auto& t = c.text;
    const auto& ix = t.indexer;
    IndexerParameters out;
    out.q_input_norm = tensor(model, w.q_input_norm, {static_cast<std::int32_t>(t.hidden_size)});
    out.q_input_norm_bias = tensor(model, w.q_input_norm_bias, {static_cast<std::int32_t>(t.hidden_size)});
    out.wq_b = linear(model, w.wq_b);
    out.wk = linear(model, w.wk);
    out.weights_proj = linear(model, w.weights_proj);
    out.k_norm = tensor(model, w.k_norm, {static_cast<std::int32_t>(ix.head_dim)});
    out.k_norm_bias = tensor(model, w.k_norm_bias, {static_cast<std::int32_t>(ix.head_dim)});
    return out;
}

GdpParameters gdp(const Model& model, const Config& c, const GdpWeights& w) {
    const auto& g = c.text.gdp;
    GdpParameters out;
    out.wq = linear(model, w.wq);
    out.wk = linear(model, w.wk);
    out.wv = linear(model, w.wv);
    out.wo = linear(model, w.wo);
    out.wo_gate = linear(model, w.wo_gate);
    out.w_beta = linear(model, w.w_beta);
    out.w_decay = linear(model, w.w_decay);
    out.a_log = tensor(model, w.a_log, {static_cast<std::int32_t>(g.value_heads)});
    out.dt_bias = tensor(model, w.dt_bias, {static_cast<std::int32_t>(g.value_heads)});
    out.q_conv1d = tensor(model, w.q_conv1d,
                          {static_cast<std::int32_t>(g.key_width()), static_cast<std::int32_t>(g.conv_kernel)});
    out.k_conv1d = tensor(model, w.k_conv1d,
                          {static_cast<std::int32_t>(g.k_width()), static_cast<std::int32_t>(g.conv_kernel)});
    out.v_conv1d = tensor(model, w.v_conv1d,
                          {static_cast<std::int32_t>(g.v_width()), static_cast<std::int32_t>(g.conv_kernel)});
    out.o_norm = tensor(model, w.o_norm, {static_cast<std::int32_t>(g.value_width())});
    return out;
}

MoeParameters moe(const Model& model, const Config& c, const MoeWeights& w, bool wide_reader,
                  std::uint32_t moe_layer_idx, std::vector<void*>& owned) {
    const auto& t = c.text;
    const auto h = static_cast<std::int32_t>(t.hidden_size);
    const auto latent = static_cast<std::int32_t>(t.moe.latent);
    MoeParameters out;
    out.moe_layer_idx = moe_layer_idx;
    // gate: BF16 [experts, hidden] row-major = feature-major [hidden, experts].
    out.gate = tensor(model, w.gate, {h, static_cast<std::int32_t>(t.moe.experts)});
    out.router_biases = tensor(model, w.router_biases, {static_cast<std::int32_t>(t.moe.experts)});
    out.routed_up_proj = linear(model, w.routed_up_proj);
    out.routed_down_proj = linear(model, w.routed_down_proj);
    out.routed_norm = tensor(model, w.routed_norm, {latent});
    out.shared_w1 = linear(model, w.shared_w1);
    out.shared_w2 = linear(model, w.shared_w2);
    out.shortcut_norm = tensor(model, w.shortcut_norm, {h});
    if (wide_reader) {
        out.shortcut_reader = tensor(model, w.shortcut_reader, {static_cast<std::int32_t>(t.residual.streams)});
    }
    const bool offloaded = model.options().offload_experts;
    out.offloaded = offloaded;
    std::vector<std::uint64_t> table(static_cast<std::size_t>(t.moe.experts) * 4, 0ULL);
    if (offloaded) {
        out.host_experts.resize(t.moe.experts);
        for (std::uint32_t e = 0; e < t.moe.experts; ++e) {
            const Weight hw1 = native_weight(model.weight(w.experts[e].w1).view);
            const Weight hw2 = native_weight(model.weight(w.experts[e].w2).view);
            HostExpertView& hv = out.host_experts[e];
            hv.w1_qdata        = hw1.qdata;
            hv.w1_scales       = hw1.scales;
            hv.w2_qdata        = hw2.qdata;
            hv.w2_scales       = hw2.scales;
            const std::size_t w1_elems = static_cast<std::size_t>(hw1.n) * static_cast<std::size_t>(hw1.k);
            const std::size_t w2_elems = static_cast<std::size_t>(hw2.n) * static_cast<std::size_t>(hw2.k);
            hv.w1_qdata_bytes  = w1_elems / 2;
            hv.w1_scales_bytes = w1_elems / 32;
            hv.w2_qdata_bytes  = w2_elems / 2;
            hv.w2_scales_bytes = w2_elems / 32;
        }
    } else {
        out.experts.resize(t.moe.experts);
        for (std::uint32_t e = 0; e < t.moe.experts; ++e) {
            out.experts[e].w1 = weight(model, w.experts[e].w1);
            out.experts[e].w2 = weight(model, w.experts[e].w2);
            const auto& expert = out.experts[e];
            table[static_cast<std::size_t>(e) * 4 + 0] = reinterpret_cast<std::uint64_t>(expert.w1.qdata);
            table[static_cast<std::size_t>(e) * 4 + 1] = reinterpret_cast<std::uint64_t>(expert.w1.scales);
            table[static_cast<std::size_t>(e) * 4 + 2] = reinterpret_cast<std::uint64_t>(expert.w2.qdata);
            table[static_cast<std::size_t>(e) * 4 + 3] = reinterpret_cast<std::uint64_t>(expert.w2.scales);
        }
    }
    void* device_table = nullptr;
    if (cudaMalloc(&device_table, table.size() * sizeof(std::uint64_t)) != cudaSuccess ||
        cudaMemcpy(device_table, table.data(), table.size() * sizeof(std::uint64_t),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        if (device_table != nullptr) { cudaFree(device_table); }
        throw std::runtime_error("nemochonk parameters: the expert pointer table allocation failed");
    }
    owned.push_back(device_table);
    out.expert_table =
        Tensor(device_table, DType::I64, {static_cast<std::int32_t>(table.size())});
    return out;
}

LayerParameters layer(const Model& model, const Config& c, std::uint32_t index, const BlockWeights& w,
                      std::uint32_t& next_moe_layer, std::vector<void*>& owned) {
    const auto& t = c.text;
    LayerParameters out;
    out.is_gdp = w.is_gdp;
    out.attention_norm = tensor(model, w.attention_norm, {static_cast<std::int32_t>(t.hidden_size)});
    out.attention_connection = connection(model, w.attention_connection, t.residual.streams);
    if (w.has_ffn) {
        out.ffn_norm = tensor(model, w.ffn_norm, {static_cast<std::int32_t>(t.hidden_size)});
        out.ffn_connection = connection(model, w.ffn_connection, t.residual.streams);
    }
    if (w.is_gdp) {
        out.gdp = gdp(model, c, w.gdp);
    } else {
        out.dsa.wq = linear(model, w.dsa.wq);
        out.dsa.wk = linear(model, w.dsa.wk);
        out.dsa.wv = linear(model, w.dsa.wv);
        out.dsa.wo = linear(model, w.dsa.wo);
        out.has_indexer = w.has_indexer;
        if (w.has_indexer) { out.indexer = indexer(model, c, w.indexer); }
    }
    out.has_ffn = w.has_ffn;
    out.is_moe = w.is_moe;
    if (w.has_ffn && !w.is_moe) {
        out.dense_w1 = linear(model, w.dense.w1);
        out.dense_w2 = linear(model, w.dense.w2);
    } else if (w.is_moe) {
        out.moe = moe(model, c, w.moe, true, next_moe_layer++, owned);
    }
    return out;
}

} // namespace

Parameters::Parameters(const Model& model) : config_(&model.config()) {
    const auto& c = model.config();
    const auto& t = c.text;
    const auto& w = model.weights();
    token_embedding = weight(model, w.token_embedding);
    output_head = linear(model, w.output_head, /*allow_a8=*/false);
    final_norm = tensor(model, w.final_norm, {static_cast<std::int32_t>(t.hidden_size)});
    const bool env_tiered_target = []() {
        const char* env = std::getenv("INFERNIX_TIERED_LM_HEAD");
        if (env == nullptr || env[0] == '\0') { return true; }
        std::string v(env);
        for (char& ch : v) { ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch))); }
        return v != "0" && v != "false" && v != "off" && v != "no";
    }();
    this->tiered_head_for_target = env_tiered_target;
    const bool will_build_tiered_target =
        env_tiered_target && output_head.weight.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
        output_head.weight.k == 3072 && output_head.weight.n >= ops::kTieredLmHeadTopK;
    if (!will_build_tiered_target && output_head.weight.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
        output_head.weight.k == 3072 && output_head.weight.n > 0 &&
        (output_head.weight.n % 16) == 0) {
        const std::int32_t r = output_head.weight.n;
        const std::int32_t k = output_head.weight.k;
        const std::size_t q_bytes = static_cast<std::size_t>(r) * static_cast<std::size_t>(k / 4);
        const std::size_t s_bytes =
            static_cast<std::size_t>(r) * static_cast<std::size_t>(k / 64) * 2;
        void* d_q = nullptr;
        void* d_s = nullptr;
        if (cudaMalloc(&d_q, q_bytes) != cudaSuccess || cudaMalloc(&d_s, s_bytes) != cudaSuccess) {
            if (d_q != nullptr) cudaFree(d_q);
            if (d_s != nullptr) cudaFree(d_s);
            throw std::runtime_error("nemochonk parameters: failed to allocate output_head screen");
        }
        owned_buffers_.push_back(d_q);
        owned_buffers_.push_back(d_s);
        ops::build_fp8_screen_q2_g64(output_head.weight, d_q, d_s, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            throw std::runtime_error("nemochonk parameters: failed to build output_head screen");
        }
        Weight screen{};
        screen.qtype           = QType::Q2_G64_FP16;
        screen.layout          = QuantLayout::RowSplit;
        screen.n               = r;
        screen.k               = k;
        screen.padded_shape[0] = r;
        screen.padded_shape[1] = k;
        screen.qdata           = d_q;
        screen.scales          = d_s;
        output_head_screen     = screen;
    }
    wide_residual_readout =
        tensor(model, w.wide_residual_readout, {static_cast<std::int32_t>(t.residual.streams)});
    std::uint32_t next_moe_layer = 0;
    layers.resize(t.num_hidden_layers);
    for (std::uint32_t i = 0; i < t.num_hidden_layers; ++i) {
        layers[i] = layer(model, c, i, w.layers[i], next_moe_layer, owned_buffers_);
    }
    if (w.mtp) {
        MtpParameters mtp;
        mtp.layers.resize(w.mtp->layers.size());
        for (std::size_t i = 0; i < w.mtp->layers.size(); ++i) {
            const auto& mw = w.mtp->layers[i];
            auto& out = mtp.layers[i];
            out.attention_norm = tensor(model, mw.attention_norm, {static_cast<std::int32_t>(t.hidden_size)});
            out.ffn_norm = tensor(model, mw.ffn_norm, {static_cast<std::int32_t>(t.hidden_size)});
            out.has_indexer = mw.has_indexer;
            out.attention.wq = linear(model, mw.attention.wq);
            out.attention.wk = linear(model, mw.attention.wk);
            out.attention.wv = linear(model, mw.attention.wv);
            out.attention.wo = linear(model, mw.attention.wo);
            if (mw.has_indexer) { out.indexer = indexer(model, c, mw.indexer); }
            if (mw.moe.experts.size() != 0) {
                out.moe = moe(model, c, mw.moe, false, next_moe_layer++, owned_buffers_);
            }
        }
        mtp.input_projection = linear(model, w.mtp->input_projection);
        mtp.embedding_norm = tensor(model, w.mtp->embedding_norm, {static_cast<std::int32_t>(t.hidden_size)});
        mtp.hidden_norm = tensor(model, w.mtp->hidden_norm, {static_cast<std::int32_t>(t.hidden_size)});
        mtp.final_norm = tensor(model, w.mtp->final_norm, {static_cast<std::int32_t>(t.hidden_size)});
        this->mtp = std::move(mtp);
    }
    moe_layer_count       = next_moe_layer;
    has_offloaded_experts = model.options().offload_experts && (moe_layer_count > 0);
    if (w.vision && c.vision) {
        const auto& v          = *c.vision;
        const auto vh          = static_cast<std::int32_t>(v.hidden_size);
        const auto patch_feats = static_cast<std::int32_t>(v.num_channels * v.patch_size * v.patch_size);
        VisionParameters vision;
        vision.ln_pre     = tensor(model, w.vision->ln_pre, {vh});
        vision.patch_conv = linear_2d_view(model, w.vision->patch_conv, vh, patch_feats);
        vision.layers.resize(v.num_hidden_layers);
        for (std::uint32_t i = 0; i < v.num_hidden_layers; ++i) {
            const auto& lw       = w.vision->layers[i];
            auto& out            = vision.layers[i];
            out.attention_wq     = linear(model, lw.attention_wq, false);
            out.attention_wk     = linear(model, lw.attention_wk, false);
            out.attention_wv     = linear(model, lw.attention_wv, false);
            out.attention_wo     = linear(model, lw.attention_wo, false);
            out.attention_norm   = tensor(model, lw.attention_norm, {vh});
            out.ffn_norm         = tensor(model, lw.ffn_norm, {vh});
            out.feed_forward_w1  = linear(model, lw.feed_forward_w1, false);
            out.feed_forward_w2  = linear(model, lw.feed_forward_w2, false);
            out.feed_forward_w3  = linear(model, lw.feed_forward_w3, false);
        }
        vision.patch_merger          = linear(model, w.vision->patch_merger, false);
        vision.pre_mm_projector_norm = tensor(model, w.vision->pre_mm_projector_norm, {vh});
        vision.adapter_in            = linear(model, w.vision->adapter_in, false);
        vision.adapter_out           = linear(model, w.vision->adapter_out, false);
        this->vision                 = std::move(vision);
    }
    if (w.dflash2 && c.dflash2) {
        const auto& dc = *c.dflash2;
        const auto& dw = *w.dflash2;
        const auto h   = static_cast<std::int32_t>(t.hidden_size);
        const auto d   = static_cast<std::int32_t>(dc.attention.head_dim);
        const auto taps = static_cast<std::int32_t>(dc.conv_kernel);
        const auto rank = static_cast<std::int32_t>(dc.selector_rank);
        const auto v    = static_cast<std::int32_t>(t.vocab_size);
        const auto joined_a16 = [&](std::initializer_list<WeightId> ids) -> LinearParameters {
            std::vector<ops::WeightInput> rows;
            rows.reserve(ids.size());
            for (const WeightId id : ids) {
                rows.push_back(ops::WeightInput{model.weight(id).view, ops::LinearPolicy::A16Only,
                                                std::nullopt});
            }
            const auto single = ops::prepare_linear_weight(std::span<const ops::WeightInput>(rows));
            LinearParameters out;
            out.weight = single.weight;
            if (out.weight.qtype == QType::NVFP4 && out.weight.input_scale_divisor == 0.0F) {
                out.weight.input_scale_divisor = 1.0F;
            }
            out.policy = ops::LinearPolicy::A16Only;
            return out;
        };
        DFlash2Parameters dp;
        dp.feature_projection = joined_a16({dw.feature_projection});
        dp.context_norm       = tensor(model, dw.context_norm, {h});
        dp.final_norm         = tensor(model, dw.final_norm, {h});
        dp.rope               = ops::prepare_rope(d, dc.rope_theta);
        dp.layers.resize(dw.layers.size());
        for (std::size_t i = 0; i < dw.layers.size(); ++i) {
            const auto& lw       = dw.layers[i];
            auto& out            = dp.layers[i];
            out.input_norm          = tensor(model, lw.input_norm, {h});
            out.post_attention_norm = tensor(model, lw.post_attention_norm, {h});
            out.query_key_value     = joined_a16({lw.query, lw.key, lw.value}).weight;
            out.context_key         = joined_a16({lw.context_key});
            out.context_value       = joined_a16({lw.context_value});
            out.query_norm          = tensor(model, lw.query_norm, {d});
            out.key_norm            = tensor(model, lw.key_norm, {d});
            out.output              = joined_a16({lw.output});
            out.gate_up             = joined_a16({lw.gate, lw.up});
            out.down                = joined_a16({lw.down});
            out.attention_base      = tensor(model, lw.attention_base, {h, taps, 2});
            out.attention_projection = joined_a16({lw.attention_projection});
            out.mlp_base            = tensor(model, lw.mlp_base, {h, taps, 2});
            out.mlp_projection      = joined_a16({lw.mlp_projection});
        }
        dp.selector_hidden      = joined_a16({dw.selector_hidden});
        dp.predecessor_codebook = tensor(model, dw.predecessor_codebook, {rank, v});
        dp.successor_codebook   = tensor(model, dw.successor_codebook, {rank, v});
        this->dflash2           = std::move(dp);
    }
    if ((this->dflash2.has_value() || env_tiered_target) &&
        output_head.weight.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
        output_head.weight.k == 3072 && output_head.weight.n >= ops::kTieredLmHeadTopK) {
        // Always build 32K 3-bit hot + 1-bit cold rows so DFlash2 draft proposals retain 3-bit
        // hot-shortlist precision even when INFERNIX_TIERED_LM_HEAD=0 keeps target verification
        // on the exact 2-bit certified screen (`tiered_head_for_target == false`).
        std::int32_t hot_rows = ops::kTieredLmHeadHotRows;
        if (const char* env = std::getenv("INFERNIX_TIERED_HOT_ROWS");
            env != nullptr && env[0] != '\0') {
            char* end         = nullptr;
            const long parsed = std::strtol(env, &end, 10);
            if (end != env && parsed >= 0 && parsed <= static_cast<long>(t.vocab_size)) {
                hot_rows = static_cast<std::int32_t>(parsed);
            }
        }
        // When a DFlash2 drafter is attached, order the tiered head's rows so Tekken special/byte
        // tokens [0..1255] + the highest-codebook-norm trained tokens occupy the leading 65,536
        // rows (24 MiB 1-bit footprint -> fits in GB10 L2). Draft head_candidates scans this
        // 64K shortlist with 0 extra VRAM while target verification still scans all 262K rows.
        std::vector<std::int32_t> custom_order;
        if (this->dflash2.has_value() && this->dflash2->predecessor_codebook.dtype == DType::BF16 &&
            this->dflash2->successor_codebook.dtype == DType::BF16) {
            const auto vocab = static_cast<std::int32_t>(t.vocab_size);
            const auto rank  = this->dflash2->predecessor_codebook.ne[0];
            if (rank > 0 && this->dflash2->predecessor_codebook.ne[1] == vocab &&
                this->dflash2->successor_codebook.ne[1] == vocab) {
                std::vector<float> scores(static_cast<std::size_t>(vocab), 0.0F);
                constexpr std::int32_t kChunk = 4096;
                std::vector<std::uint16_t> h_pred(static_cast<std::size_t>(kChunk) * rank);
                std::vector<std::uint16_t> h_succ(static_cast<std::size_t>(kChunk) * rank);
                const auto* d_pred = static_cast<const std::uint16_t*>(
                    this->dflash2->predecessor_codebook.data);
                const auto* d_succ = static_cast<const std::uint16_t*>(
                    this->dflash2->successor_codebook.data);
                const auto bf16_to_f32 = [](std::uint16_t h) noexcept -> float {
                    const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
                    float f                  = 0.0F;
                    std::memcpy(&f, &bits, sizeof(float));
                    return f;
                };
                for (std::int32_t v0 = 0; v0 < vocab; v0 += kChunk) {
                    const std::int32_t count = std::min(kChunk, vocab - v0);
                    const std::size_t bytes =
                        static_cast<std::size_t>(count) * static_cast<std::size_t>(rank) * 2U;
                    if (cudaMemcpy(h_pred.data(),
                                   d_pred + static_cast<std::size_t>(v0) * rank, bytes,
                                   cudaMemcpyDeviceToHost) != cudaSuccess ||
                        cudaMemcpy(h_succ.data(),
                                   d_succ + static_cast<std::size_t>(v0) * rank, bytes,
                                   cudaMemcpyDeviceToHost) != cudaSuccess) {
                        scores.clear();
                        break;
                    }
                    for (std::int32_t i = 0; i < count; ++i) {
                        float pn2 = 0.0F, sn2 = 0.0F;
                        const std::size_t base = static_cast<std::size_t>(i) * rank;
                        for (std::int32_t r = 0; r < rank; ++r) {
                            const float pv = bf16_to_f32(h_pred[base + r]);
                            const float sv = bf16_to_f32(h_succ[base + r]);
                            pn2 += pv * pv;
                            sn2 += sv * sv;
                        }
                        scores[static_cast<std::size_t>(v0 + i)] =
                            std::sqrt(pn2) + std::sqrt(sn2);
                    }
                }
                if (scores.size() == static_cast<std::size_t>(vocab)) {
                    custom_order.resize(static_cast<std::size_t>(vocab));
                    std::iota(custom_order.begin(), custom_order.end(), 0);
                    const std::int32_t pinned_prefix = std::min<std::int32_t>(1256, vocab);
                    std::stable_sort(
                        custom_order.begin() + pinned_prefix, custom_order.end(),
                        [&](std::int32_t a, std::int32_t b) {
                            return scores[static_cast<std::size_t>(a)] >
                                   scores[static_cast<std::size_t>(b)];
                        });
                }
            }
        }
        output_head_tiered = ops::build_tiered_lm_head(
            Tensor{}, output_head.weight, static_cast<std::int32_t>(t.vocab_size), nullptr,
            hot_rows, custom_order.empty() ? nullptr : custom_order.data());
    }
}

Parameters::~Parameters() {
    for (void* buffer : owned_buffers_) {
        if (buffer != nullptr) { cudaFree(buffer); }
    }
}

} // namespace infernix::models::nemochonk::execution
