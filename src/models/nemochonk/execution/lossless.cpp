#include "models/nemochonk/execution/lossless.h"
#include "models/nemochonk/execution/expert_cache.h"

#include "core/device.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/indexer_topk.h"
#include "infernix/ops/lossless_linear.h"
#include "infernix/ops/lossless_nemochonk.h"
#include "infernix/ops/lossless_ops.h"
#include "infernix/ops/rows.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::models::nemochonk::execution {
namespace {

void require(bool cond, const char* msg) {
    if (!cond) { throw std::invalid_argument(std::string("nemochonk lossless: ") + msg); }
}

Tensor alloc_tensor(DeviceArena& arena, DType dtype, std::initializer_list<std::int32_t> dims) {
    return arena.alloc(dtype, dims);
}

Weight bf16_matrix_weight(const Tensor& t) {
    Weight w;
    w.qtype = QType::BF16;
    w.layout = QuantLayout::Contiguous;
    w.qdata = t.data;
    w.k = t.ne[0];
    w.n = t.ne[1];
    return w;
}

void run_lossless_linear(const Tensor& x, const Weight& w, Tensor& out, DeviceArena& arena, cudaStream_t stream) {
    if (w.qtype == QType::MXFP4_E2M1_G32_E8M0) {
        ops::lossless_mxfp4_linear(x, w, out, stream);
        return;
    }
    auto scope = arena.scope();
    ops::lossless_linear(x, w, 0, out.ne[0], out, 0, arena, stream);
}

void run_lossless_conv_step(const Tensor& x_in, const Tensor& conv_w, Tensor& conv_state,
                            bool stateful, Tensor& out, DeviceArena& arena, cudaStream_t stream) {
    if (!stateful) {
        ops::lossless_causal_conv(x_in, conv_w, out, stream);
        return;
    }
    auto scope = arena.scope();
    Tensor slot_dev = alloc_tensor(arena, DType::I32, {1});
    const std::int32_t zero = 0;
    CUDA_CHECK(cudaMemcpyAsync(slot_dev.data, &zero, sizeof(zero), cudaMemcpyHostToDevice, stream));
    // conv_state is [C, K - 1], view as [C, K - 1, 1]
    Tensor states_3d(conv_state.data, conv_state.dtype, {conv_state.ne[0], conv_state.ne[1], 1});
    ops::lossless_causal_conv_slots(x_in, conv_w, 1, states_3d, slot_dev, slot_dev, out, stream);
}

void copy_columns(const Tensor& src, Tensor& dst, std::int32_t dst_col_offset, cudaStream_t stream) {
    const std::size_t col_bytes = static_cast<std::size_t>(src.ne[0]) * dtype_size(src.dtype);
    const std::size_t total_bytes = col_bytes * static_cast<std::size_t>(src.ne[1]);
    auto* dst_ptr = static_cast<std::uint8_t*>(dst.data) + static_cast<std::size_t>(dst_col_offset) * col_bytes;
    CUDA_CHECK(cudaMemcpyAsync(dst_ptr, src.data, total_bytes, cudaMemcpyDeviceToDevice, stream));
}

} // namespace

std::uint64_t lossless_workspace_bytes(const Config& config, std::uint32_t max_tokens,
                                       std::uint32_t max_context) {
    const std::uint64_t H = config.text.hidden_size;
    const std::uint64_t S = config.text.residual.streams;
    const std::uint64_t T = std::max<std::uint32_t>(1U, max_tokens);
    const std::uint64_t N = std::max<std::uint32_t>(T, max_context);
    // Streams [H, S, T] + norm/update/shortcut + GDP/DSA projections + indexer scores [N, T] + lossless_linear ws.
    const std::uint64_t streams_bytes = H * S * T * 2U;
    const std::uint64_t act_bytes = T * 65536U; // generous per-layer activations
    const std::uint64_t scores_bytes = N * T * 4U + static_cast<std::uint64_t>(config.text.indexer.top_k) * T * 4U;
    const std::uint64_t moe_h1_bytes =
        static_cast<std::uint64_t>(config.text.moe.intermediate) * config.text.moe.top_k * T * 2U +
        static_cast<std::uint64_t>(config.text.moe.latent) * config.text.moe.top_k * T * 2U;
    const std::uint64_t attn_ws = ops::lossless_attention_workspace_bytes(
        static_cast<int>(config.text.attention.heads), 1, static_cast<int>(T));
    const std::uint64_t linear_ws = std::uint64_t{256} << 20;
    return streams_bytes + act_bytes + scores_bytes + moe_h1_bytes + attn_ws + linear_ws;
}

void lossless_trunk_forward(const Parameters& p, const Tensor& token_ids, SequenceState* state,
                            const Tensor& final_hidden, DeviceArena& arena, cudaStream_t stream,
                            bool design_reference, PromptHiddenStatesSink* hidden_sink,
                            std::int32_t sink_column, NemoChonkExpertCache* expert_cache) {
    const auto& c = p.config().text;
    const std::int32_t T = token_ids.ne[0];
    const std::int32_t H = static_cast<std::int32_t>(c.hidden_size);
    const std::int32_t S = static_cast<std::int32_t>(c.residual.streams);
    const float eps = c.rms_norm_eps;
    const float max_forget = c.residual.max_forget;
    const std::int32_t start_pos = state != nullptr ? state->position : 0;
    const std::int32_t n_total = start_pos + T;
    if (T == 0) { return; }

    auto scope = arena.scope();
    Tensor emb = alloc_tensor(arena, DType::BF16, {H, T});
    ops::embedding(token_ids, p.token_embedding, emb, stream);

    Tensor streams = alloc_tensor(arena, DType::BF16, {H, S, T});
    ops::lossless_wide_residual_expand(emb, streams, stream);

    Tensor normed = alloc_tensor(arena, DType::BF16, {H, T});
    Tensor shortcut = alloc_tensor(arena, DType::BF16, {H, T});
    Tensor update = alloc_tensor(arena, DType::BF16, {H, T});
    Tensor relu2_lut = alloc_tensor(arena, DType::BF16, {32768});
    ops::lossless_clamped_relu2_init_lut(relu2_lut, c.activation_tanh_clamp_scale, stream);
    Tensor empty_x;

    if (hidden_sink != nullptr && sink_column >= 0 && sink_column < T) {
        hidden_sink->layers.clear();
        hidden_sink->layers.reserve(p.layers.size());
    }

    std::size_t gdp_idx = 0;
    std::size_t dsa_idx = 0;
    for (std::size_t li = 0; li < p.layers.size(); ++li) {
        const auto& lp = p.layers[li];

        // 1. Attention / GDP sublayer (and pre-attention MoE shortcut read in parallel with attention)
        ops::lossless_wide_residual_read_rmsnorm(streams, lp.attention_connection.read,
                                                 lp.attention_norm, normed, empty_x, eps, stream);
        if (lp.has_ffn && lp.is_moe) {
            ops::lossless_wide_residual_read_rmsnorm(streams, lp.moe.shortcut_reader,
                                                     lp.moe.shortcut_norm, shortcut, empty_x, eps, stream);
        }
        if (lp.is_gdp) {
            auto lscope = arena.scope();
            const auto& g = lp.gdp;
            const std::int32_t heads = static_cast<std::int32_t>(c.gdp.value_heads);
            const std::int32_t hh = static_cast<std::int32_t>(c.gdp.householder);
            const std::int32_t kd = static_cast<std::int32_t>(c.gdp.key_head_dim);
            const std::int32_t vd = static_cast<std::int32_t>(c.gdp.value_head_dim);
            const std::int32_t q_w = heads * kd;
            const std::int32_t k_w = heads * hh * kd;
            const std::int32_t v_w = heads * hh * vd;
            const std::int32_t o_w = heads * vd;

            Tensor q_raw = alloc_tensor(arena, DType::BF16, {q_w, T});
            Tensor k_raw = alloc_tensor(arena, DType::BF16, {k_w, T});
            Tensor v_raw = alloc_tensor(arena, DType::BF16, {v_w, T});
            Tensor o_gate = alloc_tensor(arena, DType::BF16, {o_w, T});
            Tensor a_in = alloc_tensor(arena, DType::BF16, {heads, T});
            Tensor b_in = alloc_tensor(arena, DType::BF16, {heads * hh, T});

            ops::LosslessProjection gdp_projs[6] = {
                {&g.wq.weight, 0, q_w, &q_raw, 0},
                {&g.wk.weight, 0, k_w, &k_raw, 0},
                {&g.wv.weight, 0, v_w, &v_raw, 0},
                {&g.wo_gate.weight, 0, o_w, &o_gate, 0},
                {&g.w_decay.weight, 0, heads, &a_in, 0},
                {&g.w_beta.weight, 0, heads * hh, &b_in, 0},
            };
            {
                auto pscope = arena.scope();
                ops::lossless_linear_shared(normed, gdp_projs, arena, stream);
            }

            Tensor q_c = alloc_tensor(arena, DType::BF16, {q_w, T});
            Tensor k_c = alloc_tensor(arena, DType::BF16, {k_w, T});
            Tensor v_c = alloc_tensor(arena, DType::BF16, {v_w, T});

            if (state != nullptr) {
                auto& gs = state->layers[li];
                run_lossless_conv_step(q_raw, g.q_conv1d, gs.q_conv, true, q_c, arena, stream);
                run_lossless_conv_step(k_raw, g.k_conv1d, gs.k_conv, true, k_c, arena, stream);
                run_lossless_conv_step(v_raw, g.v_conv1d, gs.v_conv, true, v_c, arena, stream);
            } else {
                Tensor dummy;
                run_lossless_conv_step(q_raw, g.q_conv1d, dummy, false, q_c, arena, stream);
                run_lossless_conv_step(k_raw, g.k_conv1d, dummy, false, k_c, arena, stream);
                run_lossless_conv_step(v_raw, g.v_conv1d, dummy, false, v_c, arena, stream);
            }

            Tensor q_3d(q_c.data, DType::BF16, {kd, heads, T});
            Tensor k_3d(k_c.data, DType::BF16, {kd, heads * hh, T});
            Tensor v_3d(v_c.data, DType::BF16, {vd, heads * hh, T});
            Tensor compact = alloc_tensor(arena, DType::BF16, {vd, heads, T});
            const Tensor* ssm_ptr = (state != nullptr) ? &state->layers[li].ssm : nullptr;
            ops::lossless_gdp_scan(q_3d, k_3d, v_3d, a_in, g.dt_bias, g.a_log, b_in, ssm_ptr,
                                   compact, hh, c.gdp.decay_lower_bound_set, c.gdp.decay_lower_bound, stream);

            Tensor compact_2d(compact.data, DType::BF16, {o_w, T});
            Tensor gated = alloc_tensor(arena, DType::BF16, {o_w, T});
            ops::lossless_gated_rmsnorm_groups(compact_2d, o_gate, g.o_norm, gated, heads, eps, stream);
            run_lossless_linear(gated, g.wo.weight, update, arena, stream);
            ++gdp_idx;
        } else {
            auto lscope = arena.scope();
            const std::int32_t hq = static_cast<std::int32_t>(c.attention.heads);
            const std::int32_t hd = static_cast<std::int32_t>(c.attention.head_dim);
            const std::int32_t top_k = static_cast<std::int32_t>(c.indexer.top_k);

            Tensor q_flat = alloc_tensor(arena, DType::BF16, {hq * hd, T});
            Tensor k_new = alloc_tensor(arena, DType::BF16, {hd, T});
            Tensor v_new = alloc_tensor(arena, DType::BF16, {hd, T});
            ops::LosslessProjection dsa_projs[3] = {
                {&lp.dsa.wq.weight, 0, hq * hd, &q_flat, 0},
                {&lp.dsa.wk.weight, 0, hd, &k_new, 0},
                {&lp.dsa.wv.weight, 0, hd, &v_new, 0},
            };
            {
                auto pscope = arena.scope();
                ops::lossless_linear_shared(normed, dsa_projs, arena, stream);
            }

            if (design_reference && c.indexer.fp8_kv_cache) {
                ops::lossless_dsa_fp8_roundtrip(k_new, k_new, stream);
                ops::lossless_dsa_fp8_roundtrip(v_new, v_new, stream);
            }

            Tensor k_all = k_new;
            Tensor v_all = v_new;
            if (state != nullptr) {
                auto& ls = state->layers[li];
                copy_columns(k_new, ls.k_cache, start_pos, stream);
                copy_columns(v_new, ls.v_cache, start_pos, stream);
                k_all = Tensor(ls.k_cache.data, DType::BF16, {hd, n_total});
                v_all = Tensor(ls.v_cache.data, DType::BF16, {hd, n_total});
            }

            Tensor idx_tensor;
            const Tensor* idx_ptr = nullptr;
            if (lp.has_indexer && (state != nullptr || n_total > top_k)) {
                const std::int32_t ih = static_cast<std::int32_t>(c.indexer.heads);
                const std::int32_t id = static_cast<std::int32_t>(c.indexer.head_dim);
                Tensor ik_raw = alloc_tensor(arena, DType::BF16, {id, T});
                Tensor ik_new = alloc_tensor(arena, DType::BF16, {id, T});
                run_lossless_linear(normed, lp.indexer.wk.weight, ik_raw, arena, stream);
                const Tensor* k_bias = lp.indexer.k_norm_bias.data != nullptr ? &lp.indexer.k_norm_bias : nullptr;
                ops::lossless_layernorm(ik_raw, lp.indexer.k_norm, k_bias, ik_new, c.indexer.norm_eps, stream);
                if (design_reference && c.indexer.fp8_indexer) {
                    ops::lossless_dsa_fp8_roundtrip(ik_new, ik_new, stream);
                }

                Tensor ik_all = ik_new;
                if (state != nullptr) {
                    auto& ls = state->layers[li];
                    copy_columns(ik_new, ls.ik_cache, start_pos, stream);
                    ik_all = Tensor(ls.ik_cache.data, DType::BF16, {id, n_total});
                }

                if (n_total > top_k) {
                    Tensor qn = alloc_tensor(arena, DType::BF16, {H, T});
                    const Tensor* q_bias = lp.indexer.q_input_norm_bias.data != nullptr
                                               ? &lp.indexer.q_input_norm_bias
                                               : nullptr;
                    ops::lossless_layernorm(normed, lp.indexer.q_input_norm, q_bias, qn, c.indexer.norm_eps, stream);
                    Tensor iq_flat = alloc_tensor(arena, DType::BF16, {ih * id, T});
                    Tensor iw = alloc_tensor(arena, DType::BF16, {ih, T});
                    run_lossless_linear(qn, lp.indexer.wq_b.weight, iq_flat, arena, stream);
                    run_lossless_linear(normed, lp.indexer.weights_proj.weight, iw, arena, stream);

                    Tensor iq_3d(iq_flat.data, DType::BF16, {id, ih, T});
                    Tensor scores = alloc_tensor(arena, DType::FP32, {n_total, T});
                    ops::lossless_dsa_indexer_scores(iq_3d, ik_all, iw, scores, start_pos, stream);

                    Tensor lens = alloc_tensor(arena, DType::I32, {T});
                    std::vector<std::int32_t> h_lens(static_cast<std::size_t>(T));
                    for (std::int32_t t = 0; t < T; ++t) { h_lens[static_cast<std::size_t>(t)] = start_pos + t + 1; }
                    CUDA_CHECK(cudaMemcpyAsync(lens.data, h_lens.data(),
                                               static_cast<std::size_t>(T) * sizeof(std::int32_t),
                                               cudaMemcpyHostToDevice, stream));
                    idx_tensor = alloc_tensor(arena, DType::I32, {top_k, T});
                    ops::indexer_topk(scores, lens, nullptr, idx_tensor, top_k, 0, stream, &arena);
                    idx_ptr = &idx_tensor;
                }
            }

            Tensor q_3d(q_flat.data, DType::BF16, {hd, hq, T});
            Tensor attn_out = alloc_tensor(arena, DType::BF16, {hd, hq, T});
            if (state == nullptr && idx_ptr == nullptr) {
                Tensor k_3d(k_all.data, DType::BF16, {hd, 1, T});
                Tensor v_3d(v_all.data, DType::BF16, {hd, 1, T});
                const std::size_t ws_b = std::max<std::size_t>(
                    ops::lossless_attention_workspace_bytes(hq, 1, T), 256U);
                Tensor attn_ws = alloc_tensor(arena, DType::U8, {static_cast<std::int32_t>(ws_b)});
                ops::lossless_attention(q_3d, k_3d, v_3d, attn_out, attn_ws.data, stream);
            } else {
                ops::lossless_dsa_sparse_attention(q_3d, k_all, v_all, idx_ptr, attn_out, start_pos, stream);
            }
            Tensor attn_2d(attn_out.data, DType::BF16, {hq * hd, T});
            run_lossless_linear(attn_2d, lp.dsa.wo.weight, update, arena, stream);
            ++dsa_idx;
        }

        ops::lossless_wide_residual_write(streams, update, lp.attention_connection.write,
                                          lp.attention_connection.retention, max_forget, stream);

        // 2. FFN / MoE sublayer
        if (lp.has_ffn) {
            auto lscope = arena.scope();
            ops::lossless_wide_residual_read_rmsnorm(streams, lp.ffn_connection.read,
                                                     lp.ffn_norm, normed, empty_x, eps, stream);
            if (!lp.is_moe) {
                const std::int32_t inter = lp.dense_w1.weight.n;
                Tensor h1 = alloc_tensor(arena, DType::BF16, {inter, T});
                run_lossless_linear(normed, lp.dense_w1.weight, h1, arena, stream);
                ops::lossless_clamped_relu2(h1, h1, c.activation_tanh_clamp_scale, stream, &relu2_lut);
                run_lossless_linear(h1, lp.dense_w2.weight, update, arena, stream);
            } else {
                const auto& m = lp.moe;
                const std::int32_t E = static_cast<std::int32_t>(c.moe.experts);
                const std::int32_t K_top = static_cast<std::int32_t>(c.moe.top_k);
                const std::int32_t latent = static_cast<std::int32_t>(c.moe.latent);
                const std::int32_t inter = static_cast<std::int32_t>(c.moe.intermediate);

                // Router (uses pre-attention shortcut read from streams before attention_connection.write)
                Tensor r_logits = alloc_tensor(arena, DType::FP32, {E, T});
                Weight gate_w = bf16_matrix_weight(m.gate);
                run_lossless_linear(shortcut, gate_w, r_logits, arena, stream);
                Tensor r_idx = alloc_tensor(arena, DType::I32, {K_top, T});
                Tensor r_wt = alloc_tensor(arena, DType::FP32, {K_top, T});
                ops::lossless_sigmoid_router(r_logits, m.router_biases, r_idx, r_wt,
                                             K_top, c.moe.routed_scale, stream);
                if (m.offloaded) {
                    if (expert_cache == nullptr) {
                        throw std::invalid_argument(
                            "nemochonk lossless: offloaded experts require an expert cache");
                    }
                    expert_cache->prepare_layer_experts(m, r_idx, T, stream);
                }

                // Down projection to latent
                Tensor routed_in = alloc_tensor(arena, DType::BF16, {latent, T});
                run_lossless_linear(shortcut, m.routed_down_proj.weight, routed_in, arena, stream);

                // Full-window expert-tiled GPU-dispatched exact lossless MXFP4 MoE (M_TILE=16, 0 atomics, 0 host syncs)
                Tensor part = alloc_tensor(arena, DType::BF16, {latent, K_top * T});
                Tensor ex_h1 = alloc_tensor(arena, DType::BF16, {inter, K_top * T});
                const std::size_t tile_bytes = ops::lossless_mxfp4_moe_tile_scratch_bytes(E, K_top * T, inter);
                Tensor tile_scratch = alloc_tensor(arena, DType::U8, {static_cast<std::int32_t>(tile_bytes)});
                ops::lossless_mxfp4_moe_routed(routed_in, r_idx, m.expert_table, ex_h1, tile_scratch, part,
                                               E, c.activation_tanh_clamp_scale, stream, &relu2_lut);

                Tensor routed_comb = alloc_tensor(arena, DType::BF16, {latent, T});
                ops::lossless_moe_combine_weighted(part, r_wt, routed_comb, K_top, stream);
                Tensor routed_normed = alloc_tensor(arena, DType::BF16, {latent, T});
                ops::lossless_plain_rmsnorm(routed_comb, m.routed_norm, routed_normed, eps, stream);
                Tensor routed_out = alloc_tensor(arena, DType::BF16, {H, T});
                run_lossless_linear(routed_normed, m.routed_up_proj.weight, routed_out, arena, stream);

                // Shared expert
                const std::int32_t s_inter = m.shared_w1.weight.n;
                Tensor sh1 = alloc_tensor(arena, DType::BF16, {s_inter, T});
                run_lossless_linear(normed, m.shared_w1.weight, sh1, arena, stream);
                ops::lossless_clamped_relu2(sh1, sh1, c.activation_tanh_clamp_scale, stream, &relu2_lut);
                Tensor shared_out = alloc_tensor(arena, DType::BF16, {H, T});
                run_lossless_linear(sh1, m.shared_w2.weight, shared_out, arena, stream);

                ops::lossless_add(routed_out, shared_out, update, stream);
            }
            ops::lossless_wide_residual_write(streams, update, lp.ffn_connection.write,
                                              lp.ffn_connection.retention, max_forget, stream);
        }

        if (hidden_sink != nullptr && sink_column >= 0 && sink_column < T) {
            // Capture readout at sink_column
            Tensor tmp = alloc_tensor(arena, DType::BF16, {H, T});
            ops::lossless_wide_residual_read_rmsnorm(streams, p.wide_residual_readout, p.final_norm,
                                                     tmp, empty_x, eps, stream);
            std::vector<std::uint16_t> h_bf16(static_cast<std::size_t>(H));
            CUDA_CHECK(cudaMemcpyAsync(
                h_bf16.data(),
                static_cast<const std::uint8_t*>(tmp.data) + static_cast<std::size_t>(sink_column) * H * 2U,
                static_cast<std::size_t>(H) * 2U, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> h_f32(static_cast<std::size_t>(H));
            for (std::int32_t i = 0; i < H; ++i) {
                std::uint32_t bits = static_cast<std::uint32_t>(h_bf16[static_cast<std::size_t>(i)]) << 16;
                float fv = 0.0F;
                std::memcpy(&fv, &bits, sizeof(fv));
                h_f32[static_cast<std::size_t>(i)] = fv;
            }
            hidden_sink->layers.push_back(std::move(h_f32));
        }
    }

    ops::lossless_wide_residual_read_rmsnorm(streams, p.wide_residual_readout, p.final_norm,
                                             final_hidden, empty_x, eps, stream);
    if (state != nullptr) { state->position = n_total; }
}

void lossless_lm_head(const Parameters& p, const Tensor& hidden, Tensor& logits,
                      DeviceArena& arena, cudaStream_t stream) {
    run_lossless_linear(hidden, p.output_head.weight, logits, arena, stream);
}

} // namespace infernix::models::nemochonk::execution
