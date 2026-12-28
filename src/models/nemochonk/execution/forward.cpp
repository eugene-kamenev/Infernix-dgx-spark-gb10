// infernix::models::nemochonk - prefill, batched multi-lane decode/verify, and MTP forwards:
// wide-residual streams, WY-48/batched GDP & Flash-MQA DSA mixers, dense clamped-ReLU2 FFN,
// dual-stream shortcut MXFP4 MoE, screened FP8 head, and segmented CUDA Graphs.

#include "models/nemochonk/execution/forward.h"
#include "models/nemochonk/execution/expert_cache.h"

#include "models/nemochonk/execution/decode.h"

#include "infernix/ops/causal_conv1d_silu.h"
#include "infernix/ops/cast.h"
#include "infernix/ops/clamped_relu2.h"
#include "infernix/ops/column_gather.h"
#include "infernix/ops/dsa_attention.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/gated_rmsnorm_groups.h"
#include "infernix/ops/gdp_scan.h"
#include "infernix/ops/indexer_scores.h"
#include "infernix/ops/indexer_topk.h"
#include "infernix/ops/layer_norm.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/mxfp4_linear.h"
#include "infernix/ops/mxfp4_moe.h"
#include "infernix/ops/residual_add.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/scatter.h"
#include "infernix/ops/screened_head.h"
#include "infernix/ops/tiered_lm_head.h"
#include "infernix/ops/sigmoid_router.h"
#include "infernix/ops/speculative_round.h"
#include "infernix/ops/wide_residual.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::models::nemochonk::execution {
namespace {

Tensor alloc_bf16(WorkspaceArena& arena, std::int32_t d0, std::int32_t d1) {
    return arena.alloc(DType::BF16, {d0, d1});
}
Tensor alloc_bf16(WorkspaceArena& arena, std::int32_t d0, std::int32_t d1, std::int32_t d2) {
    return arena.alloc(DType::BF16, {d0, d1, d2});
}

void project_into(const LinearParameters& w, const Tensor& x, Tensor& out, WorkspaceArena& arena,
                  cudaStream_t stream, const ForwardFastPaths& fast = {}) {
    ops::LinearRoutes routes = fast.dense_routes;
    if (x.ne[1] >= 16) { routes = routes | fast.prefill_routes; }
    ops::linear(x, w.weight, out, w.policy, arena, stream, routes);
}

Tensor project(const LinearParameters& w, const Tensor& x, std::int32_t tokens, WorkspaceArena& arena,
               cudaStream_t stream, const ForwardFastPaths& fast = {}) {
    Tensor out = alloc_bf16(arena, w.weight.n, tokens);
    project_into(w, x, out, arena, stream, fast);
    return out;
}

void append_dsa_cache(const Tensor& src_bf16, Tensor& cache, Tensor& scales, std::int32_t pos,
                      std::int32_t tokens, cudaStream_t stream, const char* what) {
    if (cache.dtype == DType::FP8_E4M3FN) {
        Tensor dst   = cache.slice(1, pos, tokens);
        Tensor dst_s = scales.slice(0, pos, tokens);
        ops::dsa_quantize_fp8_rows(src_bf16, dst, dst_s, stream);
        return;
    }
    const std::size_t row = static_cast<std::size_t>(cache.ne[0]) * 2;
    if (cudaMemcpyAsync(static_cast<std::uint8_t*>(cache.data) + static_cast<std::size_t>(pos) * row,
                        src_bf16.data, row * static_cast<std::size_t>(tokens),
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        throw std::runtime_error(std::string("nemochonk forward: ") + what + " failed: " +
                                 cudaGetErrorString(cudaGetLastError()));
    }
}

void zero(WorkspaceArena& arena, Tensor& t, cudaStream_t stream) {
    (void)arena;
    if (cudaMemsetAsync(t.data, 0, t.bytes(), stream) != cudaSuccess) {
        throw std::runtime_error("nemochonk forward: zeroing a state buffer failed");
    }
}

void* state_key_of(const SequenceState& st) {
    if (!st.layers.empty()) {
        if (st.layers[0].ssm.data != nullptr) return st.layers[0].ssm.data;
        if (st.layers[0].k_cache.data != nullptr) return st.layers[0].k_cache.data;
    }
    return st.mtp.k_cache.data;
}

// GDP linear attention (single-sequence prefill / legacy verify / legacy decode).
void gdp_attention(const Config& c, const GdpParameters& g, const Tensor& x, Tensor& mixer,
                   WorkspaceArena& arena, DeviceExecutionView execution, LayerDecodeState* state,
                   GdpReplayRecord* replay = nullptr, std::int32_t gdp_idx = 0,
                   const ForwardFastPaths& fast = {}) {
    const cudaStream_t stream = execution.stream;
    const auto& gc = c.text.gdp;
    const std::int32_t tokens = x.ne[1];
    const std::int32_t heads = static_cast<std::int32_t>(gc.key_heads);
    const std::int32_t kd = static_cast<std::int32_t>(gc.key_head_dim);
    const std::int32_t vh = static_cast<std::int32_t>(gc.value_heads);
    const std::int32_t vd = static_cast<std::int32_t>(gc.value_head_dim);
    const std::int32_t h = static_cast<std::int32_t>(gc.householder);
    auto scope = arena.scope();

    const bool recording = (replay != nullptr && state != nullptr && tokens <= replay->window_stride);
    const std::int32_t q_w = heads * kd;
    const std::int32_t k_w = heads * h * kd;
    const std::int32_t v_w = vh * h * vd;

    Tensor q = project(g.wq, x, tokens, arena, stream, fast);
    Tensor k = project(g.wk, x, tokens, arena, stream, fast);
    Tensor v = project(g.wv, x, tokens, arena, stream, fast);
    Tensor gate = project(g.wo_gate, x, tokens, arena, stream, fast);
    Tensor a = project(g.w_decay, x, tokens, arena, stream, fast);
    Tensor beta_logits = project(g.w_beta, x, tokens, arena, stream, fast);

    Tensor q_state, k_state, v_state;
    if (recording) {
        const std::int64_t l_off = static_cast<std::int64_t>(gdp_idx) * replay->window_stride;
        if (cudaMemcpyAsync(replay->q_in_rec + l_off * q_w, q.data, q.bytes(),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(replay->k_in_rec + l_off * k_w, k.data, k.bytes(),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(replay->v_in_rec + l_off * v_w, v.data, v.bytes(),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk gdp: pre-conv record copy failed");
        }
        q_state = alloc_bf16(arena, q_w, 3);
        k_state = alloc_bf16(arena, k_w, 3);
        v_state = alloc_bf16(arena, v_w, 3);
        if (cudaMemcpyAsync(q_state.data, state->q_conv.data, state->q_conv.bytes(),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(k_state.data, state->k_conv.data, state->k_conv.bytes(),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(v_state.data, state->v_conv.data, state->v_conv.bytes(),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk gdp: temp conv state copy failed");
        }
    } else {
        q_state = state != nullptr && state->q_conv.data != nullptr ? state->q_conv
                                                                     : alloc_bf16(arena, q_w, 3);
        k_state = state != nullptr && state->k_conv.data != nullptr ? state->k_conv
                                                                     : alloc_bf16(arena, k_w, 3);
        v_state = state != nullptr && state->v_conv.data != nullptr ? state->v_conv
                                                                     : alloc_bf16(arena, v_w, 3);
        if (state == nullptr || state->q_conv.data == nullptr) {
            zero(arena, q_state, stream);
            zero(arena, k_state, stream);
            zero(arena, v_state, stream);
        }
    }
    if (fast.gdn_conv_fused && !recording && tokens >= 128 && kd == 128 && vd == 64 && h == 3) {
        ops::GdpScanConfig scfg;
        scfg.heads                 = heads;
        scfg.key_dim               = kd;
        scfg.value_dim             = vd;
        scfg.householder           = h;
        scfg.decay_lower_bound     = gc.decay_lower_bound;
        scfg.has_decay_lower_bound = gc.decay_lower_bound_set;
        scfg.q_scale               = 1.0F / std::sqrt(static_cast<float>(kd));

        Tensor ssm_in = state != nullptr && state->ssm.data != nullptr
                            ? state->ssm
                            : arena.alloc(DType::FP32, {kd, vd, vh});
        if (state == nullptr || state->ssm.data == nullptr) { zero(arena, ssm_in, stream); }
        Tensor compact = alloc_bf16(arena, vd, vh, tokens);
        ops::gdp_prefill_fused_conv_native(scfg, q, k, v, g.q_conv1d, g.k_conv1d, g.v_conv1d,
                                           q_state, k_state, v_state, a, beta_logits, g.a_log,
                                           g.dt_bias, ssm_in, ssm_in, compact, arena, stream);
        Tensor flat = compact.view({vd * vh, tokens});
        Tensor y    = alloc_bf16(arena, vd * vh, tokens);
        ops::gated_rmsnorm_groups(flat, g.o_norm, gate, c.text.rms_norm_eps, vd, y, stream);
        project_into(g.wo, y, mixer, arena, stream, fast);
        return;
    }
    Tensor qc = alloc_bf16(arena, q_w, tokens);
    Tensor kc = alloc_bf16(arena, k_w, tokens);
    Tensor vc = recording
                    ? Tensor(replay->v_out_rec +
                                 static_cast<std::int64_t>(gdp_idx) * replay->window_stride * v_w,
                             DType::BF16, {v_w, tokens})
                    : alloc_bf16(arena, v_w, tokens);
    ops::causal_conv1d_silu(q, g.q_conv1d, q_state, qc, stream);
    ops::causal_conv1d_silu(k, g.k_conv1d, k_state, kc, stream);
    ops::causal_conv1d_silu(v, g.v_conv1d, v_state, vc, stream);

    ops::GdpScanConfig scfg;
    scfg.heads                 = heads;
    scfg.key_dim               = kd;
    scfg.value_dim             = vd;
    scfg.householder           = h;
    scfg.decay_lower_bound     = gc.decay_lower_bound;
    scfg.has_decay_lower_bound = gc.decay_lower_bound_set;
    scfg.q_scale               = 1.0F / std::sqrt(static_cast<float>(kd));

    Tensor ssm_in = state != nullptr && state->ssm.data != nullptr ? state->ssm
                                                                   : arena.alloc(DType::FP32, {kd, vd, vh});
    if (state == nullptr || state->ssm.data == nullptr) { zero(arena, ssm_in, stream); }
    Tensor ssm_out = recording ? arena.alloc(DType::FP32, {kd, vd, vh}) : ssm_in;
    Tensor compact = alloc_bf16(arena, vd, vh, tokens);

    if (!recording && tokens >= 128) {
        ops::gdp_prefill_fused_native(scfg, qc.view({kd, heads, tokens}),
                                      kc.view({kd, heads * h, tokens}),
                                      vc.view({vd, vh * h, tokens}), a, beta_logits, g.a_log,
                                      g.dt_bias, ssm_in, ssm_out, compact, arena, stream);
    } else {
        Tensor q_norm = arena.alloc(DType::FP32, {kd, heads, tokens});
        Tensor k_norm =
            recording
                ? Tensor(replay->k_norm_rec +
                             static_cast<std::int64_t>(gdp_idx) * replay->window_stride * heads * h * kd,
                         DType::FP32, {kd, heads * h, tokens})
                : arena.alloc(DType::FP32, {kd, heads * h, tokens});
        Tensor decay =
            recording
                ? Tensor(replay->decay_rec +
                             static_cast<std::int64_t>(gdp_idx) * replay->window_stride * heads,
                         DType::FP32, {heads, tokens})
                : arena.alloc(DType::FP32, {heads, tokens});
        Tensor beta =
            recording
                ? Tensor(replay->beta_rec +
                             static_cast<std::int64_t>(gdp_idx) * replay->window_stride * heads * h,
                         DType::FP32, {heads * h, tokens})
                : arena.alloc(DType::FP32, {heads * h, tokens});
        ops::gdp_prepare_native(scfg, qc.view({kd, heads, tokens}), kc.view({kd, heads * h, tokens}),
                                a, beta_logits, g.a_log, g.dt_bias, q_norm, k_norm, decay, beta,
                                stream);
        ops::gdp_scan_native(scfg, q_norm, k_norm, vc.view({vd, vh * h, tokens}), decay, beta,
                             ssm_in, ssm_out, &compact, stream, &arena);
    }

    Tensor flat = compact.view({vd * vh, tokens});
    Tensor y = alloc_bf16(arena, vd * vh, tokens);
    ops::gated_rmsnorm_groups(flat, g.o_norm, gate, c.text.rms_norm_eps, vd, y, stream);
    project_into(g.wo, y, mixer, arena, stream, fast);
}

// Batched multi-lane GDP linear attention (single-launch conv1d + scan across B lanes, zero temp
// state copies on verify rollback, 100% CUDA-Graph capturable).
void gdp_attention_batched(const Config& c, const GdpParameters& g, const Tensor& x, Tensor& mixer,
                           WorkspaceArena& arena, cudaStream_t stream, std::int32_t lanes,
                           std::int32_t tokens_per_lane, const std::uint64_t* d_gdp_ptrs,
                           std::int32_t gdp_layers, std::int32_t gdp_idx,
                           GdpReplayRecord* const* replays, const ForwardFastPaths& fast = {},
                           const Tensor* tree_rows = nullptr) {
    const auto& gc            = c.text.gdp;
    const std::int32_t tokens = lanes * tokens_per_lane;
    const std::int32_t heads  = static_cast<std::int32_t>(gc.key_heads);
    const std::int32_t kd     = static_cast<std::int32_t>(gc.key_head_dim);
    const std::int32_t vh     = static_cast<std::int32_t>(gc.value_heads);
    const std::int32_t vd     = static_cast<std::int32_t>(gc.value_head_dim);
    const std::int32_t h      = static_cast<std::int32_t>(gc.householder);
    const std::int32_t q_w    = heads * kd;
    const std::int32_t k_w    = heads * h * kd;
    const std::int32_t v_w    = vh * h * vd;
    const bool recording      = (replays != nullptr);
    auto scope                = arena.scope();

    Tensor q           = alloc_bf16(arena, g.wq.weight.n, tokens);
    Tensor k           = alloc_bf16(arena, g.wk.weight.n, tokens);
    Tensor v           = alloc_bf16(arena, g.wv.weight.n, tokens);
    Tensor gate        = alloc_bf16(arena, g.wo_gate.weight.n, tokens);
    const std::array<const Weight*, 4> gdp_ws{&g.wq.weight, &g.wk.weight, &g.wv.weight,
                                              &g.wo_gate.weight};
    const std::array<Tensor*, 4> gdp_os{&q, &k, &v, &gate};
    ops::linear_multi_nvfp4(x, gdp_ws, gdp_os, g.wq.policy, arena, stream,
                            tokens >= 16 ? (fast.dense_routes | fast.prefill_routes)
                                         : fast.dense_routes);
    Tensor a           = alloc_bf16(arena, g.w_decay.weight.n, tokens);
    Tensor beta_logits = alloc_bf16(arena, g.w_beta.weight.n, tokens);
    ops::linear_pair_bf16(x, g.w_decay.weight, a, g.w_beta.weight, beta_logits, stream);

    const std::int64_t stride_slot = static_cast<std::int64_t>(gdp_layers) * BatchDecodeGraph::kMaxLanes;
    const std::int64_t layer_off   = static_cast<std::int64_t>(gdp_idx) * BatchDecodeGraph::kMaxLanes;
    const std::uint64_t* qc_ptrs   = d_gdp_ptrs + 0 * stride_slot + layer_off;
    const std::uint64_t* kc_ptrs   = d_gdp_ptrs + 1 * stride_slot + layer_off;
    const std::uint64_t* vc_ptrs   = d_gdp_ptrs + 2 * stride_slot + layer_off;
    const std::uint64_t* ssm_ptrs  = d_gdp_ptrs + 3 * stride_slot + layer_off;
    const std::uint64_t* qrec_ptrs  = recording ? (d_gdp_ptrs + 4 * stride_slot + layer_off) : nullptr;
    const std::uint64_t* krec_ptrs  = recording ? (d_gdp_ptrs + 5 * stride_slot + layer_off) : nullptr;
    const std::uint64_t* vrec_ptrs  = recording ? (d_gdp_ptrs + 6 * stride_slot + layer_off) : nullptr;
    const std::uint64_t* vout_ptrs  = recording ? (d_gdp_ptrs + 7 * stride_slot + layer_off) : nullptr;
    const std::uint64_t* knorm_ptrs = recording ? (d_gdp_ptrs + 8 * stride_slot + layer_off) : nullptr;
    const std::uint64_t* dec_ptrs   = recording ? (d_gdp_ptrs + 9 * stride_slot + layer_off) : nullptr;
    const std::uint64_t* beta_ptrs  = recording ? (d_gdp_ptrs + 10 * stride_slot + layer_off) : nullptr;

    Tensor vc     = alloc_bf16(arena, v_w, tokens);
    Tensor q_norm = arena.alloc(DType::FP32, {kd, heads, tokens});
    Tensor k_norm = arena.alloc(DType::FP32, {kd, heads * h, tokens});
    Tensor decay  = arena.alloc(DType::FP32, {heads, tokens});
    Tensor beta   = arena.alloc(DType::FP32, {heads * h, tokens});

    ops::GdpScanConfig scfg;
    scfg.heads                 = heads;
    scfg.key_dim               = kd;
    scfg.value_dim             = vd;
    scfg.householder           = h;
    scfg.decay_lower_bound     = gc.decay_lower_bound;
    scfg.has_decay_lower_bound = gc.decay_lower_bound_set;
    scfg.q_scale               = 1.0F / std::sqrt(static_cast<float>(kd));

    const bool is_tree = (tree_rows != nullptr && tree_rows->data != nullptr);
    if ((is_tree || fast.gdn_conv_fused) && kd == 128 && (v_w & 3) == 0) {
        ops::gdp_conv_prepare_batched_lanes(scfg, lanes, tokens_per_lane, q, k, v, g.q_conv1d,
                                            g.k_conv1d, g.v_conv1d, qc_ptrs, kc_ptrs, vc_ptrs,
                                            qrec_ptrs, krec_ptrs, vrec_ptrs, a, beta_logits,
                                            g.a_log, g.dt_bias, q_norm, k_norm, vc, decay, beta,
                                            stream, is_tree ? tree_rows : nullptr,
                                            vout_ptrs, knorm_ptrs, dec_ptrs, beta_ptrs);
    } else {
        Tensor qc = alloc_bf16(arena, q_w, tokens);
        Tensor kc = alloc_bf16(arena, k_w, tokens);
        ops::gdp_conv1d_silu_batched_lanes(lanes, tokens_per_lane, q, g.q_conv1d, qc_ptrs,
                                           qrec_ptrs, qc, stream);
        ops::gdp_conv1d_silu_batched_lanes(lanes, tokens_per_lane, k, g.k_conv1d, kc_ptrs,
                                           krec_ptrs, kc, stream);
        ops::gdp_conv1d_silu_batched_lanes(lanes, tokens_per_lane, v, g.v_conv1d, vc_ptrs,
                                           vrec_ptrs, vc, stream);
        ops::gdp_prepare_native(scfg, qc.view({kd, heads, tokens}),
                                kc.view({kd, heads * h, tokens}), a, beta_logits, g.a_log,
                                g.dt_bias, q_norm, k_norm, decay, beta, stream);
        if (recording) {
            for (std::int32_t b = 0; b < lanes; ++b) {
                const auto& rep          = *replays[b];
                const std::int64_t l_off = static_cast<std::int64_t>(gdp_idx) * rep.window_stride;
                const std::int64_t t_off = static_cast<std::int64_t>(b) * tokens_per_lane;
                const std::size_t v_bytes  = static_cast<std::size_t>(tokens_per_lane) * v_w * 2;
                const std::size_t kn_bytes = static_cast<std::size_t>(tokens_per_lane) * heads * h * kd * 4;
                const std::size_t d_bytes  = static_cast<std::size_t>(tokens_per_lane) * heads * 4;
                const std::size_t bt_bytes = static_cast<std::size_t>(tokens_per_lane) * heads * h * 4;
                if (cudaMemcpyAsync(rep.v_out_rec + l_off * v_w,
                                    static_cast<const std::uint16_t*>(vc.data) + t_off * v_w,
                                    v_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                    cudaMemcpyAsync(rep.k_norm_rec + l_off * heads * h * kd,
                                    static_cast<const float*>(k_norm.data) + t_off * heads * h * kd,
                                    kn_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                    cudaMemcpyAsync(rep.decay_rec + l_off * heads,
                                    static_cast<const float*>(decay.data) + t_off * heads,
                                    d_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                    cudaMemcpyAsync(rep.beta_rec + l_off * heads * h,
                                    static_cast<const float*>(beta.data) + t_off * heads * h,
                                    bt_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    throw std::runtime_error("nemochonk gdp batched: replay scatter copy failed");
                }
            }
        }
    }

    Tensor compact = alloc_bf16(arena, vd, vh, tokens);
    const DType ssm_dtype = fast.fp16_gdn_state
                                ? DType::FP16
                                : (fast.bf16_gdn_state ? DType::BF16 : DType::FP32);
    ops::gdp_scan_batched_lanes(scfg, lanes, tokens_per_lane, q_norm, k_norm,
                                vc.view({vd, vh * h, tokens}), decay, beta, ssm_ptrs,
                                recording ? nullptr : ssm_ptrs, compact, stream, ssm_dtype,
                                is_tree ? tree_rows : nullptr);

    Tensor flat = compact.view({vd * vh, tokens});
    Tensor y = alloc_bf16(arena, vd * vh, tokens);
    ops::gated_rmsnorm_groups(flat, g.o_norm, gate, c.text.rms_norm_eps, vd, y, stream);
    project_into(g.wo, y, mixer, arena, stream, fast);
}

// DSA sparse MQA attention with its own indexer (reference `sparse_mqa.py` + `indexer.py`).
void dsa_attention_params(const Config& c, const DsaParameters& dsa, const IndexerParameters& ix_p,
                          const Tensor& x, Tensor& mixer, WorkspaceArena& arena,
                          DeviceExecutionView execution, LayerDecodeState* state,
                          std::int32_t position, const ForwardFastPaths& fast = {}) {
    const cudaStream_t stream = execution.stream;
    const auto& t = c.text;
    const auto& ac = t.attention;
    const auto& ix = t.indexer;
    const std::int32_t tokens = x.ne[1];
    const std::int32_t hidden = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t qh = static_cast<std::int32_t>(ac.heads);
    const std::int32_t kd = static_cast<std::int32_t>(ac.head_dim);
    const std::int32_t ih = static_cast<std::int32_t>(ix.heads);
    const std::int32_t id = static_cast<std::int32_t>(ix.head_dim);
    if (tokens <= 0) { throw std::invalid_argument("nemochonk forward: empty sequence"); }
    auto scope = arena.scope();

    Tensor q = project(dsa.wq, x, tokens, arena, stream, fast);
    Tensor k = project(dsa.wk, x, tokens, arena, stream, fast);
    Tensor v = project(dsa.wv, x, tokens, arena, stream, fast);

    const std::int32_t n_total = position + tokens;
    const bool need_indexer = n_total > static_cast<std::int32_t>(ix.top_k);
    Tensor iq;
    Tensor iw;
    if (need_indexer) {
        Tensor qn = alloc_bf16(arena, hidden, tokens);
        ops::layer_norm(x, ix_p.q_input_norm, ix_p.q_input_norm_bias, ix.norm_eps, qn, stream);
        iq = project(ix_p.wq_b, qn, tokens, arena, stream, fast);
        iw = project(ix_p.weights_proj, x, tokens, arena, stream, fast);
    }
    Tensor ik_raw = project(ix_p.wk, x, tokens, arena, stream, fast);
    Tensor ik;
    if (state != nullptr && state->k_cache.data != nullptr) {
        const std::int32_t cap = state->k_cache.ne[1];
        if (position + tokens > cap) { throw std::invalid_argument("nemochonk forward: DSA cache overflow"); }
        if (fast.qsa_prepare_fused) {
            Tensor k_dst  = state->k_cache.slice(1, position, tokens);
            Tensor v_dst  = state->v_cache.slice(1, position, tokens);
            Tensor ik_dst = state->ik_cache.slice(1, position, tokens);
            const bool fp8_kv = (state->k_cache.dtype == DType::FP8_E4M3FN);
            const bool fp8_ik = (state->ik_cache.dtype == DType::FP8_E4M3FN);
            Tensor ks_dst  = fp8_kv ? state->k_scales.slice(0, position, tokens) : Tensor{};
            Tensor vs_dst  = fp8_kv ? state->v_scales.slice(0, position, tokens) : Tensor{};
            Tensor iks_dst = fp8_ik ? state->ik_scales.slice(0, position, tokens) : Tensor{};
            ops::dsa_append_kvi_fused(k, v, ik_raw, &ix_p.k_norm, &ix_p.k_norm_bias, ix.norm_eps,
                                      k_dst, v_dst, ik_dst, fp8_kv ? &ks_dst : nullptr,
                                      fp8_kv ? &vs_dst : nullptr, fp8_ik ? &iks_dst : nullptr,
                                      stream);
        } else {
            ik = alloc_bf16(arena, id, tokens);
            ops::layer_norm(ik_raw, ix_p.k_norm, ix_p.k_norm_bias, ix.norm_eps, ik, stream);
            append_dsa_cache(k, state->k_cache, state->k_scales, position, tokens, stream, "DSA k cache");
            append_dsa_cache(v, state->v_cache, state->v_scales, position, tokens, stream, "DSA v cache");
            append_dsa_cache(ik, state->ik_cache, state->ik_scales, position, tokens, stream, "indexer cache");
        }
    } else {
        ik = alloc_bf16(arena, id, tokens);
        ops::layer_norm(ik_raw, ix_p.k_norm, ix_p.k_norm_bias, ix.norm_eps, ik, stream);
    }

    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(kd));
    const float wts_scale = 1.0F / (std::sqrt(static_cast<float>(id)) * std::sqrt(static_cast<float>(ih)));
    Tensor attn = alloc_bf16(arena, qh * kd, tokens);
    constexpr std::int64_t kScoreCapFloats = (64LL << 20) / sizeof(float);
    constexpr std::int32_t kCoarseGroup    = 8;
    constexpr std::int32_t kCoarseTopK     = 1024;
    const bool cached_all                  = (state != nullptr && state->k_cache.data != nullptr);
    const bool fp8_ik_all                  = cached_all && (state->ik_cache.dtype == DType::FP8_E4M3FN);
    constexpr std::int32_t kPrefillHierMinN = 49152;
    constexpr std::int32_t kCoarseWarmMinN  = 32768;
    Tensor ik_coarse;
    if (need_indexer && fast.qsa_blk8_pool && fast.qsa_hier64_16 && n_total >= kCoarseWarmMinN &&
        static_cast<std::int32_t>(ix.top_k) > 16) {
        const std::int32_t n_coarse_all = n_total / kCoarseGroup;
        if (n_coarse_all > kCoarseTopK) {
            if (cached_all && state->ik_coarse.data != nullptr &&
                n_coarse_all <= state->ik_coarse.ne[1]) {
                if (state->ik_coarse_count > position / kCoarseGroup) {
                    state->ik_coarse_count = 0;
                }
                if (state->ik_coarse_count < n_coarse_all) {
                    const std::int32_t delta   = n_coarse_all - state->ik_coarse_count;
                    const std::int32_t src_off = state->ik_coarse_count * kCoarseGroup;
                    Tensor ik_sub              = state->ik_cache.slice(1, src_off, delta * kCoarseGroup);
                    Tensor iks_sub             = fp8_ik_all
                                                     ? state->ik_scales.slice(0, src_off, delta * kCoarseGroup)
                                                     : Tensor{};
                    Tensor dst_sub             = state->ik_coarse.slice(1, state->ik_coarse_count, delta);
                    ops::indexer_pool_k_coarse(ik_sub, dst_sub, kCoarseGroup, stream,
                                               fp8_ik_all ? &iks_sub : nullptr);
                    state->ik_coarse_count = n_coarse_all;
                }
                ik_coarse = state->ik_coarse.slice(1, 0, n_coarse_all);
            } else {
                Tensor ik_all  = cached_all ? state->ik_cache.slice(1, 0, n_total) : ik.slice(1, 0, n_total);
                Tensor iks_all = fp8_ik_all ? state->ik_scales.slice(0, 0, n_total) : Tensor{};
                ik_coarse      = alloc_bf16(arena, id, n_coarse_all);
                ops::indexer_pool_k_coarse(ik_all, ik_coarse, kCoarseGroup, stream,
                                           fp8_ik_all ? &iks_all : nullptr);
            }
        }
    }
    for (std::int32_t begin = 0; begin < tokens; ) {
        const std::int32_t n_est = position + begin + 1;
        const std::int64_t pool_mult = fast.qsa_blk8_pool ? 8LL : 1LL;
        const std::int32_t max_len_for_scores =
            need_indexer
                ? static_cast<std::int32_t>(std::max<std::int64_t>(1, (kScoreCapFloats / n_est) * pool_mult))
                : 256;
        const std::int32_t chunk = std::clamp<std::int32_t>(max_len_for_scores, 1, 256);
        const std::int32_t len = std::min(chunk, tokens - begin);
        const std::int32_t n = position + begin + len;
        auto cscope = arena.scope();
        Tensor q_c = q.slice(1, begin, len);
        Tensor q3 = q_c.view({kd, qh, len});
        Tensor out_c = attn.slice(1, begin, len);
        Tensor out3 = out_c.view({kd, qh, len});
        const bool cached   = cached_all;
        Tensor k_c          = cached ? state->k_cache.slice(1, 0, n) : k.slice(1, 0, n);
        Tensor v_c          = cached ? state->v_cache.slice(1, 0, n) : v.slice(1, 0, n);
        const bool fp8_kv   = cached && (state->k_cache.dtype == DType::FP8_E4M3FN);
        Tensor ks_c         = fp8_kv ? state->k_scales.slice(0, 0, n) : Tensor{};
        Tensor vs_c         = fp8_kv ? state->v_scales.slice(0, 0, n) : Tensor{};
        const Tensor* ks_p  = fp8_kv ? &ks_c : nullptr;
        const Tensor* vs_p  = fp8_kv ? &vs_c : nullptr;
        const std::int32_t top_k = static_cast<std::int32_t>(ix.top_k);
        if (n <= top_k) {
            ops::dsa_attention_maybe_sparse(q3, k_c, v_c, nullptr, position + begin, out3,
                                            attn_scale, stream, &arena, ks_p, vs_p);
        } else {
            Tensor iq_c = iq.slice(1, begin, len);
            Tensor iq3 = iq_c.view({id, ih, len});
            Tensor iw_c = iw.slice(1, begin, len);
            Tensor ik_c = cached ? state->ik_cache.slice(1, 0, n) : ik.slice(1, 0, n);
            const bool fp8_ik = fp8_ik_all;
            Tensor iks_c      = fp8_ik ? state->ik_scales.slice(0, 0, n) : Tensor{};
            const Tensor* iks_p = fp8_ik ? &iks_c : nullptr;
            const std::int32_t k_eff = std::min<std::int32_t>(top_k, n);
            if (fast.qsa_blk8_pool && len >= 16 && top_k > 16) {
                const std::int32_t n_blk  = (len + 7) / 8;
                const std::int32_t k_pool = top_k - 8;
                Tensor iq_blk  = arena.alloc(DType::BF16, {id, ih, n_blk});
                Tensor iw_blk  = arena.alloc(DType::BF16, {ih, n_blk});
                Tensor len_blk = arena.alloc(DType::I32, {n_blk});
                Tensor idx_blk = arena.alloc(DType::I32, {k_pool, n_blk});
                Tensor idx     = arena.alloc(DType::I32, {top_k, len});
                const bool use_hier = fast.qsa_hier64_16 && (ik_coarse.data != nullptr) &&
                                      (n >= kPrefillHierMinN) && ((position + begin) >= kCoarseTopK * kCoarseGroup);
                if (use_hier) {
                    const std::int32_t n_coarse = n / kCoarseGroup;
                    const std::int32_t n_cand   = kCoarseTopK * kCoarseGroup + kCoarseGroup;
                    Tensor coarse_lens = arena.alloc(DType::I32, {n_blk});
                    Tensor fine_lens   = arena.alloc(DType::I32, {n_blk});
                    ops::indexer_pool_q_blk8(iq3, iw_c, iq_blk, iw_blk, len_blk, position + begin,
                                             stream, &coarse_lens, kCoarseGroup, &fine_lens, n_cand);
                    Tensor ik_coarse_c   = ik_coarse.slice(1, 0, n_coarse);
                    Tensor coarse_scores = arena.alloc(DType::FP32, {n_coarse, n_blk});
                    ops::indexer_scores(iq_blk, ik_coarse_c, iw_blk, coarse_scores, ih, id,
                                        wts_scale, stream);
                    Tensor coarse_idx = arena.alloc(DType::I32, {kCoarseTopK, n_blk});
                    ops::indexer_topk(coarse_scores, coarse_lens, nullptr, coarse_idx, kCoarseTopK,
                                      0, stream);
                    Tensor fine_scores = arena.alloc(DType::FP32, {n_cand, n_blk});
                    ops::indexer_scores_gathered(iq_blk, ik_c, iw_blk, coarse_idx, position + begin,
                                                 kCoarseGroup, fine_scores, ih, id, wts_scale,
                                                 stream, iks_p);
                    ops::indexer_topk(fine_scores, fine_lens, nullptr, idx_blk, k_pool, 0, stream);
                    ops::indexer_broadcast_blk8_idx(idx_blk, idx, position + begin, stream,
                                                    &coarse_idx, kCoarseGroup);
                } else {
                    ops::indexer_pool_q_blk8(iq3, iw_c, iq_blk, iw_blk, len_blk, position + begin,
                                             stream);
                    Tensor scores = arena.alloc(DType::FP32, {n, n_blk});
                    ops::indexer_scores(iq_blk, ik_c, iw_blk, scores, ih, id, wts_scale, stream,
                                        iks_p);
                    ops::indexer_topk(scores, len_blk, nullptr, idx_blk, k_pool, 0, stream, &arena);
                    ops::indexer_broadcast_blk8_idx(idx_blk, idx, position + begin, stream);
                }
                ops::dsa_attention_maybe_sparse(q3, k_c, v_c, &idx, position + begin, out3,
                                                attn_scale, stream, &arena, ks_p, vs_p);
            } else {
                Tensor scores = arena.alloc(DType::FP32, {n, len});
                ops::indexer_scores(iq3, ik_c, iw_c, scores, ih, id, wts_scale, stream, iks_p);
                Tensor lens = arena.alloc(DType::I32, {len});
                ops::fill_causal_lens(lens, position + begin + 1, stream);
                Tensor idx = arena.alloc(DType::I32, {k_eff, len});
                ops::indexer_topk(scores, lens, nullptr, idx, k_eff, 0, stream, &arena);
                ops::dsa_attention_maybe_sparse(q3, k_c, v_c, &idx, position + begin, out3,
                                                attn_scale, stream, &arena, ks_p, vs_p);
            }
        }
        begin += len;
    }
    project_into(dsa.wo, attn, mixer, arena, stream, fast);
}

void dsa_attention(const Config& c, const LayerParameters& lp, const Tensor& x, Tensor& mixer,
                   WorkspaceArena& arena, DeviceExecutionView execution, LayerDecodeState* state,
                   std::int32_t position, const ForwardFastPaths& fast = {}) {
    dsa_attention_params(c, lp.dsa, lp.indexer, x, mixer, arena, execution, state, position, fast);
}

// Dense clamped-ReLU2 FFN (reference `mlp.py`).
void dense_ffn(const Config& c, const LayerParameters& lp, const Tensor& x, Tensor& update,
               WorkspaceArena& arena, cudaStream_t stream, const ForwardFastPaths& fast = {}) {
    auto scope = arena.scope();
    Tensor h = project(lp.dense_w1, x, x.ne[1], arena, stream, fast);
    Tensor a = alloc_bf16(arena, h.ne[0], h.ne[1]);
    ops::clamped_relu2(h, a, c.text.activation_tanh_clamp_scale, stream);
    project_into(lp.dense_w2, a, update, arena, stream, fast);
}

// Routed MoE branch only (runs either on main stream or forked onto MoeSideStream).
void moe_routed_into(const Config& c, const MoeParameters& m, const Tensor& shortcut,
                     Tensor& routed_out, WorkspaceArena& arena, cudaStream_t stream,
                     bool allow_draft_prune = false, std::uint64_t base_token_mask = ~0ULL,
                     const ForwardFastPaths& fast = {}, bool causal_decay = true,
                     std::int32_t batch_lanes = 1, std::uint64_t lead_token_mask = 0ULL,
                     std::int32_t out_topk_override = 0, float mass_cap_override = -1.0F,
                     NemoChonkExpertCache* expert_cache = nullptr) {
    if (m.offloaded && expert_cache == nullptr) {
        throw std::invalid_argument("nemochonk forward: offloaded experts require an expert cache");
    }
    const auto& t             = c.text;
    const std::int32_t tokens = shortcut.ne[1];
    const std::int32_t inter  = static_cast<std::int32_t>(t.moe.intermediate);
    const std::int32_t latent = static_cast<std::int32_t>(t.moe.latent);
    const std::int32_t experts = static_cast<std::int32_t>(t.moe.experts);
    const std::int32_t top_k   = static_cast<std::int32_t>(t.moe.top_k);
    const std::int32_t eff_k =
        (out_topk_override > 0 && out_topk_override < top_k) ? out_topk_override : top_k;
    const float clamp = t.activation_tanh_clamp_scale;
    auto scope        = arena.scope();

    Tensor idx = arena.alloc(DType::I32, {eff_k, tokens});
    Tensor wt  = arena.alloc(DType::FP32, {eff_k, tokens});
    ops::sigmoid_router(shortcut, m.gate, m.router_biases, idx, wt, experts, top_k,
                        t.moe.routed_scale, arena, stream, fast.router_mma, mass_cap_override,
                        eff_k);
    if (expert_cache != nullptr && m.offloaded) {
        expert_cache->prepare_layer_experts(m, idx, tokens, stream);
    }
    Tensor routed_in = project(m.routed_down_proj, shortcut, tokens, arena, stream, fast);
    if (routed_in.ne[0] != latent) {
        throw std::invalid_argument("nemochonk forward: routed_down_proj width differs from the latent size");
    }

    Tensor normed = alloc_bf16(arena, latent, tokens);
    if (tokens <= 16 || (tokens <= 32 && experts <= 1024)) {
        Tensor act  = alloc_bf16(arena, inter, eff_k * tokens);
        Tensor part = alloc_bf16(arena, latent, eff_k * tokens);
        Tensor dummy_acc;
        if (latent <= 1024) {
            ops::mxfp4_moe_batch(routed_in, idx, wt, m.expert_table, experts, eff_k, latent, inter,
                                 clamp, act, part, dummy_acc, stream, &arena, allow_draft_prune,
                                 base_token_mask, t.moe.routed_scale, &m.routed_norm,
                                 t.rms_norm_eps, &normed, causal_decay, batch_lanes,
                                 lead_token_mask, fast.expert_a4_narrow);
        } else {
            Tensor acc = arena.alloc(DType::FP32, {latent, tokens});
            ops::mxfp4_moe_batch(routed_in, idx, wt, m.expert_table, experts, eff_k, latent, inter,
                                 clamp, act, part, acc, stream, &arena, allow_draft_prune,
                                 base_token_mask, t.moe.routed_scale, nullptr, 0.0F, nullptr,
                                 causal_decay, batch_lanes, lead_token_mask,
                                 fast.expert_a4_narrow);
            Tensor routed = alloc_bf16(arena, latent, tokens);
            ops::cast_fp32_to_bf16(acc, routed, stream);
            ops::rmsnorm(routed, m.routed_norm, t.rms_norm_eps, false, normed, stream);
        }
    } else {
        Tensor acc = arena.alloc(DType::FP32, {latent, tokens});
        ops::mxfp4_moe_prefill(routed_in, idx, wt, m.expert_table, experts, top_k, latent, inter,
                               clamp, arena, acc, stream, fast.expert_a4_prefill && (tokens > 32),
                               allow_draft_prune, base_token_mask, t.moe.routed_scale,
                               causal_decay, lead_token_mask);
        Tensor routed = alloc_bf16(arena, latent, tokens);
        ops::cast_fp32_to_bf16(acc, routed, stream);
        ops::rmsnorm(routed, m.routed_norm, t.rms_norm_eps, false, normed, stream);
    }
    project_into(m.routed_up_proj, normed, routed_out, arena, stream, fast);
}

void moe_shared_into(const Config& c, const MoeParameters& m, const Tensor& ffn_in, Tensor& update,
                     WorkspaceArena& arena, cudaStream_t stream,
                     const ForwardFastPaths& fast = {}) {
    const std::int32_t tokens = ffn_in.ne[1];
    auto scope                = arena.scope();
    Tensor shared_h           = project(m.shared_w1, ffn_in, tokens, arena, stream, fast);
    Tensor shared_a           = alloc_bf16(arena, shared_h.ne[0], tokens);
    ops::clamped_relu2(shared_h, shared_a, c.text.activation_tanh_clamp_scale, stream);
    project_into(m.shared_w2, shared_a, update, arena, stream, fast);
}

void moe_fork_side(const Config& c, const MoeParameters& m, const Tensor& shortcut,
                   Tensor& routed_out, cudaStream_t main_stream, MoeSideStream& side,
                   bool allow_draft_prune, std::uint64_t base_token_mask,
                   const ForwardFastPaths& fast = {}, bool causal_decay = true,
                   std::int32_t batch_lanes = 1, std::uint64_t lead_token_mask = 0ULL,
                   std::int32_t out_topk_override = 0, float mass_cap_override = -1.0F,
                   NemoChonkExpertCache* expert_cache = nullptr) {
    if (cudaEventRecord(side.ev_shortcut_ready, main_stream) != cudaSuccess ||
        cudaStreamWaitEvent(side.stream, side.ev_shortcut_ready, 0) != cudaSuccess) {
        throw std::runtime_error("nemochonk: MoE side-stream fork failed");
    }
    moe_routed_into(c, m, shortcut, routed_out, *side.arena, side.stream, allow_draft_prune,
                    base_token_mask, fast, causal_decay, batch_lanes, lead_token_mask,
                    out_topk_override, mass_cap_override, expert_cache);
    if (cudaEventRecord(side.ev_moe_done, side.stream) != cudaSuccess) {
        throw std::runtime_error("nemochonk: MoE side-stream done record failed");
    }
}

void moe_join_side(cudaStream_t main_stream, MoeSideStream& side) {
    if (cudaStreamWaitEvent(main_stream, side.ev_moe_done, 0) != cudaSuccess) {
        throw std::runtime_error("nemochonk: MoE side-stream join failed");
    }
}

void moe_ffn_params(const Config& c, const MoeParameters& m, const Tensor& shortcut,
                    const Tensor& ffn_in, Tensor& update, WorkspaceArena& arena,
                    DeviceExecutionView execution, bool allow_draft_prune = false,
                    std::uint64_t base_token_mask = ~0ULL, const ForwardFastPaths& fast = {},
                    NemoChonkExpertCache* expert_cache = nullptr) {
    const cudaStream_t stream = execution.stream;
    const std::int32_t tokens = ffn_in.ne[1];
    const std::int32_t hidden = static_cast<std::int32_t>(c.text.hidden_size);
    auto scope                = arena.scope();
    Tensor routed_out         = alloc_bf16(arena, hidden, tokens);
    moe_routed_into(c, m, shortcut, routed_out, arena, stream, allow_draft_prune, base_token_mask,
                    fast, true, 1, 0ULL, 0, -1.0F, expert_cache);
    moe_shared_into(c, m, ffn_in, update, arena, stream, fast);
    ops::residual_add(routed_out, update, stream);
}

void moe_ffn(const Config& c, const LayerParameters& lp, const Tensor& shortcut, const Tensor& ffn_in,
             Tensor& update, WorkspaceArena& arena, DeviceExecutionView execution,
             const ForwardFastPaths& fast = {}, NemoChonkExpertCache* expert_cache = nullptr) {
    moe_ffn_params(c, lp.moe, shortcut, ffn_in, update, arena, execution, false, 0xFFU, fast,
                   expert_cache);
}

void capture_dflash_tap(const DFlashFeatureSink* sink, std::int32_t layer, const Tensor& src,
                        std::int32_t hidden_size, std::int32_t tokens, cudaStream_t stream) {
    if (sink == nullptr || sink->destination == nullptr || sink->layers.empty()) { return; }
    for (std::size_t k = 0; k < sink->layers.size(); ++k) {
        if (sink->layers[k] == static_cast<std::uint32_t>(layer)) {
            const std::size_t row_bytes = static_cast<std::size_t>(hidden_size) * sizeof(std::uint16_t);
            const std::size_t dst_pitch = sink->layers.size() * row_bytes;
            if (cudaMemcpy2DAsync(sink->destination + k * static_cast<std::size_t>(hidden_size),
                                  dst_pitch, src.data, row_bytes, row_bytes,
                                  static_cast<std::size_t>(tokens), cudaMemcpyDeviceToDevice,
                                  stream) != cudaSuccess) {
                throw std::runtime_error("nemochonk forward: DFlash2 feature tap copy failed");
            }
            return;
        }
    }
}

void run_trunk_forward(const Parameters& p, const Config& c, const Tensor& ids, Tensor& hidden,
                       Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                       SequenceState* state, std::int32_t start_position,
                       GdpReplayRecord* replay = nullptr, MoeSideStream* moe_side = nullptr,
                       const ForwardFastPaths& fast = {}, const VisionOverlay* vision = nullptr,
                       const DFlashFeatureSink* features = nullptr,
                       NemoChonkExpertCache* expert_cache = nullptr) {
    if (p.has_offloaded_experts && expert_cache == nullptr) {
        throw std::invalid_argument("nemochonk forward: offloaded experts require an expert cache");
    }
    const auto& t = c.text;
    const cudaStream_t stream = execution.stream;
    const std::int32_t tokens = ids.ne[0];
    if (state != nullptr && state->layers.size() != t.num_hidden_layers) {
        throw std::invalid_argument("nemochonk forward: the decode state does not match the layer plan");
    }
    const std::int32_t hidden_size = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t streams_count = static_cast<std::int32_t>(t.residual.streams);
    const std::int32_t layers = static_cast<std::int32_t>(t.num_hidden_layers);
    if (tokens <= 0) { throw std::invalid_argument("nemochonk forward: empty sequence"); }
    if (hidden.ne[0] != hidden_size || hidden.ne[1] != tokens || hidden.dtype != DType::BF16 ||
        !hidden.is_contiguous()) {
        throw std::invalid_argument("nemochonk forward: hidden must be contiguous BF16 [H, T]");
    }
    auto scope = arena.scope();

    const bool use_i8_res = fast.hc_i8_residual && tokens >= 512 && hidden_size == 3072 &&
                            streams_count >= 1 && streams_count <= 8;
    Tensor streams_a;
    Tensor streams_i8;
    Tensor streams_scale;
    if (use_i8_res) {
        streams_i8    = arena.alloc(DType::I8, {hidden_size, streams_count, tokens});
        streams_scale = arena.alloc(DType::FP32, {24, streams_count, tokens});
    } else {
        streams_a = alloc_bf16(arena, hidden_size, streams_count, tokens);
    }
    Tensor attn_in  = alloc_bf16(arena, hidden_size, tokens);
    Tensor shortcut = alloc_bf16(arena, hidden_size, tokens);
    Tensor mixer    = alloc_bf16(arena, hidden_size, tokens);
    Tensor ffn_in   = alloc_bf16(arena, hidden_size, tokens);
    Tensor update   = alloc_bf16(arena, hidden_size, tokens);
    {
        auto escope = arena.scope();
        Tensor emb  = alloc_bf16(arena, hidden_size, tokens);
        ops::embedding(ids, p.token_embedding, emb, stream);
        if (vision != nullptr && vision->indices.ne[0] > 0) {
            ops::scatter(vision->embeddings, vision->indices, emb, stream);
        }
        const auto& l0    = p.layers[0];
        const Tensor* rd2 = l0.is_moe ? &l0.moe.shortcut_reader : nullptr;
        const Tensor* w2  = l0.is_moe ? &l0.moe.shortcut_norm : nullptr;
        Tensor* out2      = l0.is_moe ? &shortcut : nullptr;
        if (use_i8_res) {
            ops::wide_residual_expand_read2_i8(
                emb, l0.attention_connection.read, l0.attention_norm, rd2, w2, t.rms_norm_eps,
                streams_count, streams_i8, streams_scale, attn_in, out2, stream);
        } else {
            ops::wide_residual_expand_read2(emb, l0.attention_connection.read, l0.attention_norm, rd2,
                                            w2, t.rms_norm_eps, streams_count, streams_a, attn_in,
                                            out2, stream);
        }
    }

    const bool use_side = (moe_side != nullptr && moe_side->enabled && moe_side->stream != nullptr &&
                           moe_side->arena != nullptr && tokens <= 2048);
    std::int32_t gdp_idx = 0;
    for (std::int32_t layer = 0; layer < layers; ++layer) {
        auto lscope    = arena.scope();
        const auto& lp = p.layers[static_cast<std::size_t>(layer)];
        Tensor routed_out;
        if (lp.is_moe && use_side && lp.has_ffn) {
            routed_out = alloc_bf16(arena, hidden_size, tokens);
            moe_fork_side(c, lp.moe, shortcut, routed_out, stream, *moe_side, false, 0xFFU, fast,
                          true, 1, 0ULL, 0, -1.0F, expert_cache);
        }
        LayerDecodeState* layer_state = state != nullptr ? &state->layers[static_cast<std::size_t>(layer)] : nullptr;
        if (lp.is_gdp) {
            gdp_attention(c, lp.gdp, attn_in, mixer, arena, execution, layer_state, replay, gdp_idx++,
                          fast);
        } else {
            dsa_attention(c, lp, attn_in, mixer, arena, execution, layer_state, start_position, fast);
        }
        if (lp.has_ffn) {
            if (use_i8_res) {
                ops::wide_residual_write_read2_i8(
                    streams_i8, streams_scale, mixer, lp.attention_connection.write,
                    lp.attention_connection.retention, t.residual.max_forget,
                    lp.ffn_connection.read, lp.ffn_norm, nullptr, nullptr, t.rms_norm_eps,
                    streams_count, &streams_i8, &streams_scale, ffn_in, nullptr, stream);
            } else {
                ops::wide_residual_write_read2(
                    streams_a, mixer, lp.attention_connection.write,
                    lp.attention_connection.retention, t.residual.max_forget,
                    lp.ffn_connection.read, lp.ffn_norm, nullptr, nullptr, t.rms_norm_eps,
                    streams_count, &streams_a, ffn_in, nullptr, stream);
            }
            if (lp.is_moe) {
                if (use_side) {
                    moe_shared_into(c, lp.moe, ffn_in, update, arena, stream, fast);
                    moe_join_side(stream, *moe_side);
                    ops::residual_add(routed_out, update, stream);
                } else {
                    moe_ffn(c, lp, shortcut, ffn_in, update, arena, execution, fast, expert_cache);
                }
            } else {
                dense_ffn(c, lp, ffn_in, update, arena, stream, fast);
            }
        }
        const Tensor& final_upd = lp.has_ffn ? update : mixer;
        const auto& final_conn  = lp.has_ffn ? lp.ffn_connection : lp.attention_connection;
        if (layer + 1 < layers) {
            const auto& next_lp = p.layers[static_cast<std::size_t>(layer + 1)];
            const Tensor* rd2   = next_lp.is_moe ? &next_lp.moe.shortcut_reader : nullptr;
            const Tensor* w2    = next_lp.is_moe ? &next_lp.moe.shortcut_norm : nullptr;
            Tensor* out2        = next_lp.is_moe ? &shortcut : nullptr;
            if (use_i8_res) {
                ops::wide_residual_write_read2_i8(
                    streams_i8, streams_scale, final_upd, final_conn.write, final_conn.retention,
                    t.residual.max_forget, next_lp.attention_connection.read,
                    next_lp.attention_norm, rd2, w2, t.rms_norm_eps, streams_count, &streams_i8,
                    &streams_scale, attn_in, out2, stream);
            } else {
                ops::wide_residual_write_read2(
                    streams_a, final_upd, final_conn.write, final_conn.retention,
                    t.residual.max_forget, next_lp.attention_connection.read,
                    next_lp.attention_norm, rd2, w2, t.rms_norm_eps, streams_count, &streams_a,
                    attn_in, out2, stream);
            }
            capture_dflash_tap(features, layer, attn_in, hidden_size, tokens, stream);
        } else {
            if (use_i8_res) {
                ops::wide_residual_write_read2_i8(
                    streams_i8, streams_scale, final_upd, final_conn.write, final_conn.retention,
                    t.residual.max_forget, p.wide_residual_readout, p.final_norm, nullptr, nullptr,
                    t.rms_norm_eps, streams_count, nullptr, nullptr, hidden, nullptr, stream);
            } else {
                ops::wide_residual_write_read2(
                    streams_a, final_upd, final_conn.write, final_conn.retention,
                    t.residual.max_forget, p.wide_residual_readout, p.final_norm, nullptr, nullptr,
                    t.rms_norm_eps, streams_count, nullptr, hidden, nullptr, stream);
            }
            capture_dflash_tap(features, layer, hidden, hidden_size, tokens, stream);
        }
    }

    if (logits != nullptr) {
        project_into(p.output_head, hidden, *logits, arena, stream);
    }
    if (state != nullptr) {
        state->position = start_position + tokens;
        state->invalidate_cached_idx();
    }
}

void begin_segment(cudaStream_t stream) {
    const cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("nemochonk graph: begin capture failed: ") +
                                 cudaGetErrorString(err));
    }
}

cudaGraphExec_t end_segment(cudaStream_t stream) {
    cudaGraph_t raw = nullptr;
    const cudaError_t end_err = cudaStreamEndCapture(stream, &raw);
    if (end_err != cudaSuccess || raw == nullptr) {
        throw std::runtime_error(std::string("nemochonk graph: end capture failed: ") +
                                 cudaGetErrorString(end_err));
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t inst_err = cudaGraphInstantiate(&exec, raw, nullptr, nullptr, 0);
    (void)cudaGraphDestroy(raw);
    if (inst_err != cudaSuccess || exec == nullptr) {
        throw std::runtime_error(std::string("nemochonk graph: instantiate failed: ") +
                                 cudaGetErrorString(inst_err));
    }
    return exec;
}

// Decode DSA indexer reuse window at deep context (d8192+) when fast.qsa_blk8_pool is active.
// Both target-trunk (INFERNIX_DSA_INDEX_REUSE) and MTP-drafter (INFERNIX_MTP_INDEX_REUSE) reuse
// default to 0 (100% exact top-k, accelerated by the direct-atomic indexer_topk_radix_kernel):
// controlled GB10 A/B showed trunk reuse R>=8 drops 64K NIAH from 32/32 to 31/32, trunk R=4
// reduces MTP acceptance (-5% on d16k, -6.8% on 64K NIAH), and MTP reuse R=4 reduces MTP
// acceptance (-4.1% on d16k, -8.0% tok/s on 64K NIAH). Both remain opt-in env knobs (<0..64>).
std::int32_t dsa_decode_index_reuse_window(bool is_mtp) noexcept {
    if (is_mtp) {
        static const std::int32_t mtp_window = []() -> std::int32_t {
            const char* env = std::getenv("INFERNIX_MTP_INDEX_REUSE");
            if (env == nullptr || env[0] == '\0') { return 0; }
            return std::clamp(std::atoi(env), 0, 64);
        }();
        return mtp_window;
    }
    static const std::int32_t trunk_window = []() -> std::int32_t {
        const char* env = std::getenv("INFERNIX_DSA_INDEX_REUSE");
        if (env == nullptr || env[0] == '\0') { return 0; }
        return std::clamp(std::atoi(env), 0, 64);
    }();
    return trunk_window;
}

std::int32_t dsa_decode_hier_min_n() noexcept {
    static const std::int32_t v = []() -> std::int32_t {
        const char* env = std::getenv("INFERNIX_DSA_DECODE_HIER_MIN_N");
        if (env == nullptr || env[0] == '\0') { return 32768; }
        return std::max(4096, std::atoi(env));
    }();
    return v;
}

std::int32_t dsa_decode_hier_topk() noexcept {
    static const std::int32_t v = []() -> std::int32_t {
        const char* env = std::getenv("INFERNIX_DSA_DECODE_HIER_TOPK");
        if (env == nullptr || env[0] == '\0') { return 1024; }
        return std::clamp(std::atoi(env), 256, 4096);
    }();
    return v;
}

// Position-dependent middle of a batched DSA layer (works for lanes=1..8, tokens_per_lane=1..8,
// and always enables split-K Flash-MQA via `dsa_arena`).
template <class DsaRec>
void dsa_batch_cache_and_attend(const Config& c, std::int32_t lanes, std::int32_t tokens_per_lane,
                                LayerDecodeState* const* layer_states,
                                const std::int32_t* positions, const DsaRec& rec,
                                float* d_scores, std::int32_t* d_lens, std::int32_t* d_idx,
                                WorkspaceArena& dsa_arena, cudaStream_t stream,
                                bool qsa_prepare_fused = false,
                                bool batch_split_attention = false,
                                bool amortize_indexer = false,
                                bool is_mtp = false,
                                const Tensor* tree_masks = nullptr,
                                std::int32_t intra_round_reuse_win = 0,
                                bool qsa_hier64_16 = false) {
    const auto& ac = c.text.attention;
    const auto& ix = c.text.indexer;
    const std::int32_t qh = static_cast<std::int32_t>(ac.heads);
    const std::int32_t kd = static_cast<std::int32_t>(ac.head_dim);
    const std::int32_t ih = static_cast<std::int32_t>(ix.heads);
    const std::int32_t id = static_cast<std::int32_t>(ix.head_dim);
    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(kd));
    const float wts_scale  = 1.0F / (std::sqrt(static_cast<float>(id)) * std::sqrt(static_cast<float>(ih)));

    if (qsa_prepare_fused && lanes > 0 && lanes <= ops::DsaBatchCacheTargets::kMaxLanes) {
        ops::DsaBatchCacheTargets targets;
        const bool fp8_kv        = (layer_states[0]->k_cache.dtype == DType::FP8_E4M3FN);
        const bool fp8_ik        = (layer_states[0]->ik_cache.dtype == DType::FP8_E4M3FN);
        const std::size_t kv_row = static_cast<std::size_t>(kd) * (fp8_kv ? 1U : 2U);
        const std::size_t ik_row = static_cast<std::size_t>(id) * (fp8_ik ? 1U : 2U);
        for (std::int32_t b = 0; b < lanes; ++b) {
            LayerDecodeState& ls   = *layer_states[b];
            const std::int32_t pos = positions[b];
            if (pos < 0 || pos + tokens_per_lane > ls.k_cache.ne[1]) {
                throw std::invalid_argument("nemochonk decode: DSA cache overflow");
            }
            targets.k_dst[b]  = static_cast<std::uint8_t*>(ls.k_cache.data) + static_cast<std::size_t>(pos) * kv_row;
            targets.v_dst[b]  = static_cast<std::uint8_t*>(ls.v_cache.data) + static_cast<std::size_t>(pos) * kv_row;
            targets.ik_dst[b] = static_cast<std::uint8_t*>(ls.ik_cache.data) + static_cast<std::size_t>(pos) * ik_row;
            targets.ks_dst[b]  = fp8_kv ? (static_cast<float*>(ls.k_scales.data) + pos) : nullptr;
            targets.vs_dst[b]  = fp8_kv ? (static_cast<float*>(ls.v_scales.data) + pos) : nullptr;
            targets.iks_dst[b] = fp8_ik ? (static_cast<float*>(ls.ik_scales.data) + pos) : nullptr;
        }
        ops::dsa_batch_append_kvi(
            lanes, tokens_per_lane, rec.k, rec.v, rec.ik, targets, fp8_kv, fp8_ik, stream,
            rec.ik_norm_w.data != nullptr ? &rec.ik_norm_w : nullptr,
            rec.ik_norm_b.data != nullptr ? &rec.ik_norm_b : nullptr, rec.ik_norm_eps);
    }

    constexpr std::int32_t kCoarseGroup = 8;
    const std::int32_t kHierMinN        = dsa_decode_hier_min_n();
    const std::int32_t kTrunkCoarseTopK = dsa_decode_hier_topk();
    static const std::int32_t kMtpCoarseTopK = []() -> std::int32_t {
        const char* env = std::getenv("INFERNIX_MTP_HIER_COARSE_TOPK");
        if (env == nullptr || env[0] == '\0') { return 512; }
        return std::clamp(std::atoi(env), 256, 4096);
    }();
    const std::int32_t k_coarse_cfg = is_mtp ? kMtpCoarseTopK : kTrunkCoarseTopK;

    const auto ensure_decode_ik_coarse = [&](LayerDecodeState& ls, std::int32_t pos) {
        const std::int32_t want = pos / kCoarseGroup;
        if (ls.ik_coarse_count > want) { ls.ik_coarse_count = 0; }
        if (ls.ik_coarse_count < want) {
            const std::int32_t delta   = want - ls.ik_coarse_count;
            const std::int32_t src_off = ls.ik_coarse_count * kCoarseGroup;
            const bool fp8_ik          = (ls.ik_cache.dtype == DType::FP8_E4M3FN);
            Tensor ik_sub              = ls.ik_cache.slice(1, src_off, delta * kCoarseGroup);
            Tensor iks_sub             = fp8_ik ? ls.ik_scales.slice(0, src_off, delta * kCoarseGroup) : Tensor{};
            Tensor dst_sub             = ls.ik_coarse.slice(1, ls.ik_coarse_count, delta);
            ops::indexer_pool_k_coarse(ik_sub, dst_sub, kCoarseGroup, stream,
                                       fp8_ik ? &iks_sub : nullptr);
            ls.ik_coarse_count = want;
        }
    };

    std::int32_t max_n = 0;
    for (std::int32_t b = 0; b < lanes; ++b) {
        max_n = std::max(max_n, positions[b] + tokens_per_lane);
    }
    const std::int32_t top_k_cfg = static_cast<std::int32_t>(ix.top_k);
    const std::size_t score_lane_stride =
        static_cast<std::size_t>(max_n) * static_cast<std::size_t>(tokens_per_lane);
    const std::size_t idx_lane_stride =
        static_cast<std::size_t>(top_k_cfg) * static_cast<std::size_t>(tokens_per_lane);

    const std::int32_t reuse_win_all =
        amortize_indexer
            ? std::max(dsa_decode_index_reuse_window(is_mtp), is_mtp ? intra_round_reuse_win : 0)
            : 0;
    const bool batch_geom_ok =
        (lanes > 1) && (lanes <= ops::DsaBatchAttendDesc::kMaxLanes) &&
        (tree_masks == nullptr || tree_masks->data == nullptr) &&
        (kd == 256 && qh == 16 && id == 128 && ih <= 4);

    if (batch_geom_ok) {
        bool all_dense = true;
        for (std::int32_t b = 0; b < lanes; ++b) {
            const std::int32_t pos = positions[b];
            if (pos < 0 || pos + tokens_per_lane > layer_states[b]->k_cache.ne[1]) {
                throw std::invalid_argument("nemochonk decode: DSA cache overflow");
            }
            if (pos + tokens_per_lane > top_k_cfg) { all_dense = false; }
        }
        if (all_dense && tokens_per_lane <= 16) {
            if (!qsa_prepare_fused) {
                for (std::int32_t b = 0; b < lanes; ++b) {
                    LayerDecodeState& ls   = *layer_states[b];
                    const std::int32_t pos = positions[b];
                    const std::int32_t off = b * tokens_per_lane;
                    append_dsa_cache(rec.k.slice(1, off, tokens_per_lane), ls.k_cache, ls.k_scales,
                                     pos, tokens_per_lane, stream, "decode k");
                    append_dsa_cache(rec.v.slice(1, off, tokens_per_lane), ls.v_cache, ls.v_scales,
                                     pos, tokens_per_lane, stream, "decode v");
                    append_dsa_cache(rec.ik.slice(1, off, tokens_per_lane), ls.ik_cache,
                                     ls.ik_scales, pos, tokens_per_lane, stream, "decode ik");
                }
            }
            ops::DsaBatchAttendDesc adesc{};
            const bool fp8_kv = (layer_states[0]->k_cache.dtype == DType::FP8_E4M3FN);
            for (std::int32_t b = 0; b < lanes; ++b) {
                LayerDecodeState& ls = *layer_states[b];
                adesc.k_ptr[b]       = ls.k_cache.data;
                adesc.v_ptr[b]       = ls.v_cache.data;
                adesc.ks_ptr[b]      = fp8_kv ? static_cast<const float*>(ls.k_scales.data) : nullptr;
                adesc.vs_ptr[b]      = fp8_kv ? static_cast<const float*>(ls.v_scales.data) : nullptr;
                adesc.n[b]           = positions[b] + tokens_per_lane;
                adesc.start_pos[b]   = positions[b];
            }
            Tensor q3_all   = rec.q.view({kd, qh, lanes * tokens_per_lane});
            Tensor out3_all = rec.attn.view({kd, qh, lanes * tokens_per_lane});
            ops::dsa_attention_batched(lanes, tokens_per_lane, q3_all, adesc, nullptr, out3_all,
                                       attn_scale, fp8_kv, batch_split_attention, dsa_arena,
                                       stream);
            return;
        }
    }

    // Fast batched multi-lane path for lanes > 1: hierarchical QsaHier64_16 at deep context
    // (n >= kHierMinN) or batched exact blk8-pool / T=1 unpooled at mid context (2048 < n < kHierMinN).
    bool all_need_index = batch_geom_ok && (reuse_win_all == 0);
    bool all_hier       = all_need_index && qsa_hier64_16 && tokens_per_lane <= 8 && top_k_cfg > 16;
    bool all_blk8_pool  = all_need_index && amortize_indexer && tokens_per_lane >= 2 &&
                          tokens_per_lane <= 8 && top_k_cfg > 16;
    bool all_unpooled_1 = all_need_index && (tokens_per_lane == 1);
    if (all_hier || all_blk8_pool || all_unpooled_1) {
        for (std::int32_t b = 0; b < lanes; ++b) {
            const std::int32_t pos = positions[b];
            const std::int32_t n   = pos + tokens_per_lane;
            const std::int32_t cap = layer_states[b]->k_cache.ne[1];
            if (pos < 0 || n > cap) {
                throw std::invalid_argument("nemochonk decode: DSA cache overflow");
            }
            if (n <= top_k_cfg || (all_blk8_pool && pos < (top_k_cfg - 8))) {
                all_hier       = false;
                all_blk8_pool  = false;
                all_unpooled_1 = false;
                break;
            }
            if (all_hier && (n < kHierMinN || pos < k_coarse_cfg * kCoarseGroup ||
                             layer_states[b]->ik_coarse.data == nullptr ||
                             (!amortize_indexer && tokens_per_lane > 1))) {
                all_hier = false;
            }
        }
    }
    if (all_hier || all_blk8_pool || all_unpooled_1) {
        if (!qsa_prepare_fused) {
            for (std::int32_t b = 0; b < lanes; ++b) {
                LayerDecodeState& ls   = *layer_states[b];
                const std::int32_t pos = positions[b];
                const std::int32_t off = b * tokens_per_lane;
                append_dsa_cache(rec.k.slice(1, off, tokens_per_lane), ls.k_cache, ls.k_scales,
                                 pos, tokens_per_lane, stream, "decode k");
                append_dsa_cache(rec.v.slice(1, off, tokens_per_lane), ls.v_cache, ls.v_scales,
                                 pos, tokens_per_lane, stream, "decode v");
                append_dsa_cache(rec.ik.slice(1, off, tokens_per_lane), ls.ik_cache, ls.ik_scales,
                                 pos, tokens_per_lane, stream, "decode ik");
            }
        }
        auto pscope       = dsa_arena.scope();
        const bool fp8_kv = (layer_states[0]->k_cache.dtype == DType::FP8_E4M3FN);
        const bool fp8_ik = (layer_states[0]->ik_cache.dtype == DType::FP8_E4M3FN);
        ops::DsaBatchAttendDesc adesc{};
        for (std::int32_t b = 0; b < lanes; ++b) {
            LayerDecodeState& ls = *layer_states[b];
            adesc.k_ptr[b]       = ls.k_cache.data;
            adesc.v_ptr[b]       = ls.v_cache.data;
            adesc.ks_ptr[b]      = fp8_kv ? static_cast<const float*>(ls.k_scales.data) : nullptr;
            adesc.vs_ptr[b]      = fp8_kv ? static_cast<const float*>(ls.v_scales.data) : nullptr;
            adesc.n[b]           = positions[b] + tokens_per_lane;
            adesc.start_pos[b]   = positions[b];
        }
        Tensor q3_all   = rec.q.view({kd, qh, lanes * tokens_per_lane});
        Tensor out3_all = rec.attn.view({kd, qh, lanes * tokens_per_lane});

        if (all_hier) {
            ops::DsaIndexerBatchDesc cdesc{};
            ops::DsaIndexerBatchDesc fdesc{};
            std::int32_t max_coarse = 0;
            for (std::int32_t b = 0; b < lanes; ++b) {
                LayerDecodeState& ls   = *layer_states[b];
                const std::int32_t pos = positions[b];
                ensure_decode_ik_coarse(ls, pos);
                const std::int32_t nc = pos / kCoarseGroup;
                max_coarse            = std::max(max_coarse, nc);
                cdesc.k_ptr[b]        = ls.ik_coarse.data;
                cdesc.ks_ptr[b]       = nullptr;
                cdesc.n[b]            = nc;
                cdesc.start_pos[b]    = pos;
                fdesc.k_ptr[b]        = ls.ik_cache.data;
                fdesc.ks_ptr[b]       = fp8_ik ? static_cast<const float*>(ls.ik_scales.data) : nullptr;
                fdesc.n[b]            = pos + tokens_per_lane;
                fdesc.start_pos[b]    = pos;
            }
            const std::int32_t k_pool = (tokens_per_lane == 1) ? (top_k_cfg - 1) : (top_k_cfg - 8);
            const std::int32_t n_cand = k_coarse_cfg * kCoarseGroup + kCoarseGroup;
            Tensor iq_blk_all         = dsa_arena.alloc(DType::BF16, {id, ih, lanes});
            Tensor iw_blk_all         = dsa_arena.alloc(DType::BF16, {ih, lanes});
            Tensor len_blk_all(d_lens, DType::I32, {lanes});
            Tensor coarse_lens = dsa_arena.alloc(DType::I32, {lanes});
            Tensor fine_lens   = dsa_arena.alloc(DType::I32, {lanes});
            Tensor iq_all      = rec.iq.view({id, ih, lanes * tokens_per_lane});
            ops::indexer_pool_q_blk8_batch(lanes, tokens_per_lane, iq_all, rec.iw, iq_blk_all,
                                           iw_blk_all, len_blk_all, cdesc, stream, &coarse_lens,
                                           kCoarseGroup, &fine_lens, n_cand);
            Tensor coarse_scores = dsa_arena.alloc(DType::FP32, {max_coarse, lanes});
            ops::indexer_scores_batch(lanes, iq_blk_all, cdesc, iw_blk_all, coarse_scores, ih, id,
                                      wts_scale, /*fp8_k=*/false, max_coarse, stream);
            Tensor coarse_idx = dsa_arena.alloc(DType::I32, {k_coarse_cfg, lanes});
            ops::indexer_topk(coarse_scores, coarse_lens, nullptr, coarse_idx, k_coarse_cfg, 0,
                              stream);
            Tensor fine_scores = dsa_arena.alloc(DType::FP32, {n_cand, lanes});
            ops::indexer_scores_gathered_batch(lanes, iq_blk_all, fdesc, iw_blk_all, coarse_idx,
                                               kCoarseGroup, fine_scores, ih, id, wts_scale, fp8_ik,
                                               stream);
            Tensor idx_blk_all = dsa_arena.alloc(DType::I32, {k_pool, lanes});
            ops::indexer_topk(fine_scores, fine_lens, nullptr, idx_blk_all, k_pool, 0, stream);
            Tensor idx_all(d_idx, DType::I32, {top_k_cfg, lanes * tokens_per_lane});
            ops::indexer_broadcast_blk8_idx_batch(lanes, tokens_per_lane, idx_blk_all, idx_all,
                                                  fdesc, stream, &coarse_idx, kCoarseGroup);
            ops::dsa_attention_batched(lanes, tokens_per_lane, q3_all, adesc, &idx_all, out3_all,
                                       attn_scale, fp8_kv, batch_split_attention, dsa_arena,
                                       stream);
            return;
        }

        const std::int32_t k_sel = all_blk8_pool ? (top_k_cfg - 8) : top_k_cfg;
        Tensor idx_blk_all = all_blk8_pool ? dsa_arena.alloc(DType::I32, {k_sel, lanes})
                                           : Tensor(d_idx, DType::I32, {k_sel, lanes});
        Tensor iq_blk_all  = dsa_arena.alloc(DType::BF16, {id, ih, lanes});
        Tensor iw_blk_all  = dsa_arena.alloc(DType::BF16, {ih, lanes});
        Tensor lens_all(d_lens, DType::I32, {lanes});
        ops::DsaIndexerBatchDesc idesc{};
        for (std::int32_t b = 0; b < lanes; ++b) {
            LayerDecodeState& ls = *layer_states[b];
            idesc.k_ptr[b]       = ls.ik_cache.data;
            idesc.ks_ptr[b]      = fp8_ik ? static_cast<const float*>(ls.ik_scales.data) : nullptr;
            idesc.n[b]           = positions[b] + tokens_per_lane;
            idesc.start_pos[b]   = positions[b];
        }
        Tensor iq_all = rec.iq.view({id, ih, lanes * tokens_per_lane});
        ops::indexer_pool_q_blk8_batch(lanes, tokens_per_lane, iq_all, rec.iw, iq_blk_all,
                                       iw_blk_all, lens_all, idesc, stream);
        Tensor scores_all(d_scores, DType::FP32, {max_n, lanes});
        ops::indexer_scores_batch(lanes, iq_blk_all, idesc, iw_blk_all, scores_all, ih, id,
                                  wts_scale, fp8_ik, max_n, stream);
        ops::indexer_topk(scores_all, lens_all, nullptr, idx_blk_all, k_sel, 0, stream, &dsa_arena);
        if (all_blk8_pool) {
            Tensor idx_all(d_idx, DType::I32, {top_k_cfg, lanes * tokens_per_lane});
            ops::indexer_broadcast_blk8_idx_batch(lanes, tokens_per_lane, idx_blk_all, idx_all,
                                                  idesc, stream);
            ops::dsa_attention_batched(lanes, tokens_per_lane, q3_all, adesc, &idx_all, out3_all,
                                       attn_scale, fp8_kv, batch_split_attention, dsa_arena,
                                       stream);
        } else {
            ops::dsa_attention_batched(lanes, tokens_per_lane, q3_all, adesc, &idx_blk_all,
                                       out3_all, attn_scale, fp8_kv, batch_split_attention,
                                       dsa_arena, stream);
        }
        return;
    }

    for (std::int32_t b = 0; b < lanes; ++b) {
        LayerDecodeState& ls     = *layer_states[b];
        const std::int32_t pos   = positions[b];
        const std::int32_t cap   = ls.k_cache.ne[1];
        if (pos < 0 || pos + tokens_per_lane > cap) {
            throw std::invalid_argument("nemochonk decode: DSA cache overflow");
        }
        float* lane_scores        = d_scores + static_cast<std::size_t>(b) * score_lane_stride;
        std::int32_t* lane_lens   = d_lens + static_cast<std::size_t>(b) * static_cast<std::size_t>(tokens_per_lane);
        std::int32_t* lane_idx    = d_idx + static_cast<std::size_t>(b) * idx_lane_stride;
        const std::int32_t off = b * tokens_per_lane;
        if (!qsa_prepare_fused) {
            Tensor k_b  = rec.k.slice(1, off, tokens_per_lane);
            Tensor v_b  = rec.v.slice(1, off, tokens_per_lane);
            Tensor ik_b = rec.ik.slice(1, off, tokens_per_lane);
            append_dsa_cache(k_b, ls.k_cache, ls.k_scales, pos, tokens_per_lane, stream, "decode k");
            append_dsa_cache(v_b, ls.v_cache, ls.v_scales, pos, tokens_per_lane, stream, "decode v");
            append_dsa_cache(ik_b, ls.ik_cache, ls.ik_scales, pos, tokens_per_lane, stream, "decode ik");
        }

        const std::int32_t n = pos + tokens_per_lane;
        Tensor q3   = rec.q.slice(1, off, tokens_per_lane).view({kd, qh, tokens_per_lane});
        Tensor out3 = rec.attn.slice(1, off, tokens_per_lane).view({kd, qh, tokens_per_lane});
        Tensor k_c  = ls.k_cache.slice(1, 0, n);
        Tensor v_c  = ls.v_cache.slice(1, 0, n);
        const bool fp8_kv  = (ls.k_cache.dtype == DType::FP8_E4M3FN);
        Tensor ks_c        = fp8_kv ? ls.k_scales.slice(0, 0, n) : Tensor{};
        Tensor vs_c        = fp8_kv ? ls.v_scales.slice(0, 0, n) : Tensor{};
        const Tensor* ks_p = fp8_kv ? &ks_c : nullptr;
        const Tensor* vs_p = fp8_kv ? &vs_c : nullptr;
        const std::int32_t top_k = top_k_cfg;
        const std::int32_t* lane_tree_masks =
            (tree_masks != nullptr && tree_masks->data != nullptr)
                ? (static_cast<const std::int32_t*>(tree_masks->data) +
                   static_cast<std::int64_t>(b) * tokens_per_lane)
                : nullptr;
        if (n <= top_k) {
            ops::dsa_attention_maybe_sparse(q3, k_c, v_c, nullptr, pos, out3, attn_scale, stream,
                                            &dsa_arena, ks_p, vs_p, batch_split_attention,
                                            lane_tree_masks);
        } else {
            const std::int32_t reuse_win =
                amortize_indexer
                    ? std::max(dsa_decode_index_reuse_window(is_mtp),
                               is_mtp ? intra_round_reuse_win : 0)
                    : 0;
            constexpr std::int32_t kAmortizeMinDepth = 8192;
            const bool can_reuse =
                lane_tree_masks == nullptr && reuse_win > 0 && n >= kAmortizeMinDepth &&
                ls.cached_idx.data != nullptr && top_k > reuse_win &&
                tokens_per_lane <= reuse_win && pos >= (top_k - reuse_win);
            const bool can_hier =
                lane_tree_masks == nullptr && qsa_hier64_16 && ls.ik_coarse.data != nullptr &&
                n >= kHierMinN && pos >= k_coarse_cfg * kCoarseGroup && tokens_per_lane <= 8 &&
                top_k > 16 && (tokens_per_lane == 1 || amortize_indexer);
            const bool can_blk8_pool =
                lane_tree_masks == nullptr && amortize_indexer &&
                tokens_per_lane >= 2 && tokens_per_lane <= 8 &&
                top_k > 16 && pos >= (top_k - 8);
            if (can_reuse) {
                const bool hit =
                    ls.cached_idx_pos >= 0 && pos >= ls.cached_idx_pos && ls.cached_idx_k > 0 &&
                    (pos + tokens_per_lane - ls.cached_idx_pos) <= (top_k - ls.cached_idx_k);
                if (!hit) {
                    const std::int32_t k_hist = top_k - reuse_win;
                    Tensor lens1(lane_lens, DType::I32, {1});
                    ops::fill_causal_lens(lens1, pos, stream);
                    Tensor iq0  = rec.iq.slice(1, off, 1).view({id, ih, 1});
                    Tensor iw0  = rec.iw.slice(1, off, 1);
                    Tensor ik_h = ls.ik_cache.slice(1, 0, pos);
                    const bool fp8_ik = (ls.ik_cache.dtype == DType::FP8_E4M3FN);
                    Tensor iks_h      = fp8_ik ? ls.ik_scales.slice(0, 0, pos) : Tensor{};
                    Tensor scores1(lane_scores, DType::FP32, {pos, 1});
                    ops::indexer_scores(iq0, ik_h, iw0, scores1, ih, id, wts_scale, stream,
                                        fp8_ik ? &iks_h : nullptr);
                    Tensor dst_cached = ls.cached_idx.slice(0, 0, k_hist).view({k_hist, 1});
                    ops::indexer_topk(scores1, lens1, nullptr, dst_cached, k_hist, 0, stream, &dsa_arena);
                    ls.cached_idx_pos = pos;
                    ls.cached_idx_k   = k_hist;
                }
                Tensor idx(lane_idx, DType::I32, {top_k, tokens_per_lane});
                ops::indexer_expand_cached_idx(ls.cached_idx, idx, ls.cached_idx_k,
                                               ls.cached_idx_pos, pos, stream);
                ops::dsa_attention_maybe_sparse(q3, k_c, v_c, &idx, pos, out3, attn_scale, stream,
                                                &dsa_arena, ks_p, vs_p, batch_split_attention,
                                                lane_tree_masks);
            } else if (can_hier) {
                auto pscope = dsa_arena.scope();
                ensure_decode_ik_coarse(ls, pos);
                const std::int32_t n_coarse = pos / kCoarseGroup;
                const std::int32_t n_cand   = k_coarse_cfg * kCoarseGroup + kCoarseGroup;
                const std::int32_t k_pool   = (tokens_per_lane == 1) ? (top_k - 1) : (top_k - 8);
                Tensor iq3  = rec.iq.slice(1, off, tokens_per_lane).view({id, ih, tokens_per_lane});
                Tensor iw_b = rec.iw.slice(1, off, tokens_per_lane);
                Tensor ik_c = ls.ik_cache.slice(1, 0, n);
                const bool fp8_ik = (ls.ik_cache.dtype == DType::FP8_E4M3FN);
                Tensor iks_c      = fp8_ik ? ls.ik_scales.slice(0, 0, n) : Tensor{};
                Tensor iq_blk     = dsa_arena.alloc(DType::BF16, {id, ih, 1});
                Tensor iw_blk     = dsa_arena.alloc(DType::BF16, {ih, 1});
                Tensor len_blk(lane_lens, DType::I32, {1});
                Tensor coarse_lens = dsa_arena.alloc(DType::I32, {1});
                Tensor fine_lens   = dsa_arena.alloc(DType::I32, {1});
                ops::indexer_pool_q_blk8(iq3, iw_b, iq_blk, iw_blk, len_blk, pos, stream,
                                         &coarse_lens, kCoarseGroup, &fine_lens, n_cand);
                Tensor ik_coarse_c   = ls.ik_coarse.slice(1, 0, n_coarse);
                Tensor coarse_scores = dsa_arena.alloc(DType::FP32, {n_coarse, 1});
                ops::indexer_scores(iq_blk, ik_coarse_c, iw_blk, coarse_scores, ih, id, wts_scale,
                                    stream);
                Tensor coarse_idx = dsa_arena.alloc(DType::I32, {k_coarse_cfg, 1});
                ops::indexer_topk(coarse_scores, coarse_lens, nullptr, coarse_idx, k_coarse_cfg, 0,
                                  stream);
                Tensor fine_scores = dsa_arena.alloc(DType::FP32, {n_cand, 1});
                ops::indexer_scores_gathered(iq_blk, ik_c, iw_blk, coarse_idx, pos, kCoarseGroup,
                                             fine_scores, ih, id, wts_scale, stream,
                                             fp8_ik ? &iks_c : nullptr);
                Tensor idx_blk = dsa_arena.alloc(DType::I32, {k_pool, 1});
                ops::indexer_topk(fine_scores, fine_lens, nullptr, idx_blk, k_pool, 0, stream);
                Tensor idx(lane_idx, DType::I32, {top_k, tokens_per_lane});
                ops::indexer_broadcast_blk8_idx(idx_blk, idx, pos, stream, &coarse_idx,
                                                kCoarseGroup);
                ops::dsa_attention_maybe_sparse(q3, k_c, v_c, &idx, pos, out3, attn_scale, stream,
                                                &dsa_arena, ks_p, vs_p, batch_split_attention,
                                                lane_tree_masks);
            } else if (can_blk8_pool) {
                auto pscope = dsa_arena.scope();
                const std::int32_t k_pool = top_k - 8;
                Tensor iq3  = rec.iq.slice(1, off, tokens_per_lane).view({id, ih, tokens_per_lane});
                Tensor iw_b = rec.iw.slice(1, off, tokens_per_lane);
                Tensor ik_c = ls.ik_cache.slice(1, 0, n);
                const bool fp8_ik = (ls.ik_cache.dtype == DType::FP8_E4M3FN);
                Tensor iks_c      = fp8_ik ? ls.ik_scales.slice(0, 0, n) : Tensor{};
                Tensor iq_blk  = dsa_arena.alloc(DType::BF16, {id, ih, 1});
                Tensor iw_blk  = dsa_arena.alloc(DType::BF16, {ih, 1});
                Tensor len_blk(lane_lens, DType::I32, {1});
                Tensor idx_blk = dsa_arena.alloc(DType::I32, {k_pool, 1});
                ops::indexer_pool_q_blk8(iq3, iw_b, iq_blk, iw_blk, len_blk, pos, stream);
                Tensor scores(lane_scores, DType::FP32, {n, 1});
                ops::indexer_scores(iq_blk, ik_c, iw_blk, scores, ih, id, wts_scale, stream,
                                    fp8_ik ? &iks_c : nullptr);
                ops::indexer_topk(scores, len_blk, nullptr, idx_blk, k_pool, 0, stream, &dsa_arena);
                Tensor idx(lane_idx, DType::I32, {top_k, tokens_per_lane});
                ops::indexer_broadcast_blk8_idx(idx_blk, idx, pos, stream);
                ops::dsa_attention_maybe_sparse(q3, k_c, v_c, &idx, pos, out3, attn_scale, stream,
                                                &dsa_arena, ks_p, vs_p, batch_split_attention,
                                                lane_tree_masks);
            } else {
                Tensor lens(lane_lens, DType::I32, {tokens_per_lane});
                ops::fill_causal_lens(lens, pos + 1, stream);
                Tensor iq3  = rec.iq.slice(1, off, tokens_per_lane).view({id, ih, tokens_per_lane});
                Tensor iw_b = rec.iw.slice(1, off, tokens_per_lane);
                Tensor ik_c = ls.ik_cache.slice(1, 0, n);
                const bool fp8_ik = (ls.ik_cache.dtype == DType::FP8_E4M3FN);
                Tensor iks_c      = fp8_ik ? ls.ik_scales.slice(0, 0, n) : Tensor{};
                Tensor scores(lane_scores, DType::FP32, {n, tokens_per_lane});
                ops::indexer_scores(iq3, ik_c, iw_b, scores, ih, id, wts_scale, stream,
                                    fp8_ik ? &iks_c : nullptr);
                if (lane_tree_masks != nullptr) {
                    ops::dsa_mask_indexer_scores_tree(scores, lane_tree_masks, pos, stream);
                }
                const std::int32_t k_eff = std::min<std::int32_t>(top_k, n);
                Tensor idx(lane_idx, DType::I32, {k_eff, tokens_per_lane});
                ops::indexer_topk(scores, lens, nullptr, idx, k_eff, 0, stream, &dsa_arena);
                ops::dsa_attention_maybe_sparse(q3, k_c, v_c, &idx, pos, out3, attn_scale, stream,
                                                &dsa_arena, ks_p, vs_p, batch_split_attention,
                                                lane_tree_masks);
            }
        }
    }
}

void build_gdp_ptr_table(const Config& c, std::int32_t lanes, SequenceState* const* states,
                         GdpReplayRecord* const* replays, std::int32_t gdp_layers,
                         std::uint64_t* d_gdp_ptrs, cudaStream_t stream,
                         std::uint64_t* h_pinned = nullptr) {
    if (gdp_layers <= 0) return;
    const std::size_t stride_slot =
        static_cast<std::size_t>(gdp_layers) * BatchDecodeGraph::kMaxLanes;
    const std::size_t total_entries = 11 * stride_slot;
    constexpr std::size_t kStackEntries = 11ULL * 64ULL * BatchDecodeGraph::kMaxLanes;
    std::array<std::uint64_t, kStackEntries> stack_ptrs{};
    std::vector<std::uint64_t> heap_ptrs;
    std::uint64_t* h_ptrs = nullptr;
    if (h_pinned != nullptr) {
        h_ptrs = h_pinned;
    } else if (total_entries <= kStackEntries) {
        h_ptrs = stack_ptrs.data();
    } else {
        heap_ptrs.assign(total_entries, 0ULL);
        h_ptrs = heap_ptrs.data();
    }
    const auto& gc        = c.text.gdp;
    const std::int64_t qw = static_cast<std::int64_t>(gc.key_width());
    const std::int64_t kw = static_cast<std::int64_t>(gc.k_width());
    const std::int64_t vw = static_cast<std::int64_t>(gc.v_width());
    const std::int64_t nh = static_cast<std::int64_t>(gc.key_heads);
    const std::int64_t hh = static_cast<std::int64_t>(gc.householder);
    const std::int64_t kd = static_cast<std::int64_t>(gc.key_head_dim);

    std::int32_t g = 0;
    for (std::uint32_t layer = 0; layer < c.text.num_hidden_layers; ++layer) {
        if (c.text.layer_types[layer] != MixerKind::Gdp) continue;
        const std::size_t row_off = static_cast<std::size_t>(g) * BatchDecodeGraph::kMaxLanes;
        for (std::int32_t b = 0; b < lanes; ++b) {
            const auto& ls = states[b]->layers[layer];
            h_ptrs[0 * stride_slot + row_off + b] = reinterpret_cast<std::uint64_t>(ls.q_conv.data);
            h_ptrs[1 * stride_slot + row_off + b] = reinterpret_cast<std::uint64_t>(ls.k_conv.data);
            h_ptrs[2 * stride_slot + row_off + b] = reinterpret_cast<std::uint64_t>(ls.v_conv.data);
            h_ptrs[3 * stride_slot + row_off + b] = reinterpret_cast<std::uint64_t>(ls.ssm.data);
            if (replays != nullptr) {
                const auto& rep          = *replays[b];
                const std::int64_t l_off = static_cast<std::int64_t>(g) * rep.window_stride;
                h_ptrs[4 * stride_slot + row_off + b] =
                    reinterpret_cast<std::uint64_t>(rep.q_in_rec + l_off * qw);
                h_ptrs[5 * stride_slot + row_off + b] =
                    reinterpret_cast<std::uint64_t>(rep.k_in_rec + l_off * kw);
                h_ptrs[6 * stride_slot + row_off + b] =
                    reinterpret_cast<std::uint64_t>(rep.v_in_rec + l_off * vw);
                h_ptrs[7 * stride_slot + row_off + b] =
                    reinterpret_cast<std::uint64_t>(rep.v_out_rec + l_off * vw);
                h_ptrs[8 * stride_slot + row_off + b] =
                    reinterpret_cast<std::uint64_t>(rep.k_norm_rec + l_off * nh * hh * kd);
                h_ptrs[9 * stride_slot + row_off + b] =
                    reinterpret_cast<std::uint64_t>(rep.decay_rec + l_off * nh);
                h_ptrs[10 * stride_slot + row_off + b] =
                    reinterpret_cast<std::uint64_t>(rep.beta_rec + l_off * nh * hh);
            }
        }
        ++g;
    }
    if (cudaMemcpyAsync(d_gdp_ptrs, h_ptrs, total_entries * sizeof(std::uint64_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        throw std::runtime_error("nemochonk batch: GDP pointer table upload failed");
    }
}

void build_dsa_desc_table(const Config& c, std::int32_t lanes, std::int32_t tokens_per_lane,
                          SequenceState* const* states, std::int32_t dsa_layers,
                          ops::DsaGraphLayerDesc* d_descs, cudaStream_t stream,
                          ops::DsaGraphLayerDesc* h_pinned, bool ensure_coarse = false) {
    if (dsa_layers <= 0 || d_descs == nullptr || h_pinned == nullptr) return;
    const auto& t = c.text;
    constexpr std::int32_t kCoarseGroup = 8;
    std::int32_t d_idx = 0;
    for (std::uint32_t layer = 0; layer < t.num_hidden_layers; ++layer) {
        if (t.layer_types[layer] != MixerKind::Dsa) continue;
        ops::DsaGraphLayerDesc& desc = h_pinned[d_idx++];
        desc                         = ops::DsaGraphLayerDesc{};
        for (std::int32_t b = 0; b < lanes; ++b) {
            auto& ls            = states[b]->layers[layer];
            const std::int32_t pos = states[b]->position;
            const bool fp8_kv   = (ls.k_cache.dtype == DType::FP8_E4M3FN);
            const bool fp8_ik   = (ls.ik_cache.dtype == DType::FP8_E4M3FN);
            if (ensure_coarse && ls.ik_coarse.data != nullptr) {
                const std::int32_t want = pos / kCoarseGroup;
                if (ls.ik_coarse_count > want) { ls.ik_coarse_count = 0; }
                if (ls.ik_coarse_count < want) {
                    const std::int32_t delta   = want - ls.ik_coarse_count;
                    const std::int32_t src_off = ls.ik_coarse_count * kCoarseGroup;
                    Tensor ik_sub              = ls.ik_cache.slice(1, src_off, delta * kCoarseGroup);
                    Tensor iks_sub = fp8_ik ? ls.ik_scales.slice(0, src_off, delta * kCoarseGroup)
                                            : Tensor{};
                    Tensor dst_sub = ls.ik_coarse.slice(1, ls.ik_coarse_count, delta);
                    ops::indexer_pool_k_coarse(ik_sub, dst_sub, kCoarseGroup, stream,
                                               fp8_ik ? &iks_sub : nullptr);
                    ls.ik_coarse_count = want;
                }
            }
            desc.k_ptr[b]         = ls.k_cache.data;
            desc.v_ptr[b]         = ls.v_cache.data;
            desc.ik_ptr[b]        = ls.ik_cache.data;
            desc.ik_coarse_ptr[b] = ls.ik_coarse.data;
            desc.ks_ptr[b]        = fp8_kv ? static_cast<float*>(ls.k_scales.data) : nullptr;
            desc.vs_ptr[b]        = fp8_kv ? static_cast<float*>(ls.v_scales.data) : nullptr;
            desc.iks_ptr[b]       = fp8_ik ? static_cast<float*>(ls.ik_scales.data) : nullptr;
            desc.start_pos[b]     = pos;
            desc.n[b]             = pos + tokens_per_lane;
            desc.n_coarse[b]      = pos / kCoarseGroup;
        }
    }
    if (cudaMemcpyAsync(d_descs, h_pinned,
                        static_cast<std::size_t>(dsa_layers) * sizeof(ops::DsaGraphLayerDesc),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        throw std::runtime_error("nemochonk batch: DSA descriptor table upload failed");
    }
}

void ensure_batch_graph_scratch(BatchDecodeGraph& g, const Config& c, std::int32_t capacity,
                                std::int32_t lanes, std::int32_t tokens_per_lane,
                                std::int32_t gdp_layers, std::int32_t dsa_layers) {
    auto& graph_arena   = g.shared != nullptr ? g.shared->graph_arena : g.graph_arena;
    auto& dsa_arena     = g.shared != nullptr ? g.shared->dsa_arena   : g.dsa_arena;
    auto& h_gdp_ptrs    = g.shared != nullptr ? g.shared->h_gdp_ptrs  : g.h_gdp_ptrs;
    auto& d_gdp_ptrs    = g.shared != nullptr ? g.shared->d_gdp_ptrs  : g.d_gdp_ptrs;
    auto& g_gdp_l       = g.shared != nullptr ? g.shared->gdp_layers  : g.gdp_layers;
    auto& h_dsa_descs   = g.shared != nullptr ? g.shared->h_dsa_descs : g.h_dsa_descs;
    auto& d_dsa_descs   = g.shared != nullptr ? g.shared->d_dsa_descs : g.d_dsa_descs;
    auto& g_dsa_l       = g.shared != nullptr ? g.shared->dsa_layers  : g.dsa_layers;
    auto& d_scores      = g.shared != nullptr ? g.shared->d_scores    : g.d_scores;
    auto& scores_cap    = g.shared != nullptr ? g.shared->scores_cap  : g.scores_cap;
    auto& d_lens        = g.shared != nullptr ? g.shared->d_lens      : g.d_lens;
    auto& lens_cap      = g.shared != nullptr ? g.shared->lens_cap    : g.lens_cap;
    auto& d_idx         = g.shared != nullptr ? g.shared->d_idx       : g.d_idx;
    auto& idx_cap       = g.shared != nullptr ? g.shared->idx_cap     : g.idx_cap;
    auto& scratch_epoch = g.shared != nullptr ? g.shared->scratch_epoch : g.scratch_epoch;

    bool reallocated = false;
    if (!graph_arena) { graph_arena = std::make_unique<DeviceArena>(48ULL << 20); }
    if (!dsa_arena) { dsa_arena = std::make_unique<DeviceArena>(8ULL << 20); }
    if (d_gdp_ptrs == nullptr || g_gdp_l < gdp_layers) {
        if (d_gdp_ptrs != nullptr) { cudaFree(d_gdp_ptrs); d_gdp_ptrs = nullptr; }
        if (h_gdp_ptrs != nullptr) { cudaFreeHost(h_gdp_ptrs); h_gdp_ptrs = nullptr; }
        if (gdp_layers > 0) {
            const std::size_t bytes =
                11ULL * static_cast<std::size_t>(gdp_layers) * BatchDecodeGraph::kMaxLanes * 8ULL;
            if (cudaMalloc(&d_gdp_ptrs, bytes) != cudaSuccess ||
                cudaHostAlloc(&h_gdp_ptrs, bytes, cudaHostAllocDefault) != cudaSuccess) {
                throw std::runtime_error("nemochonk batch graph: d_gdp_ptrs alloc failed");
            }
        }
        g_gdp_l     = gdp_layers;
        reallocated = true;
    }
    if (d_dsa_descs == nullptr || g_dsa_l < dsa_layers) {
        if (d_dsa_descs != nullptr) { cudaFree(d_dsa_descs); d_dsa_descs = nullptr; }
        if (h_dsa_descs != nullptr) { cudaFreeHost(h_dsa_descs); h_dsa_descs = nullptr; }
        if (dsa_layers > 0) {
            const std::size_t bytes =
                static_cast<std::size_t>(dsa_layers) * sizeof(ops::DsaGraphLayerDesc);
            if (cudaMalloc(&d_dsa_descs, bytes) != cudaSuccess ||
                cudaHostAlloc(&h_dsa_descs, bytes, cudaHostAllocDefault) != cudaSuccess) {
                throw std::runtime_error("nemochonk batch graph: d_dsa_descs alloc failed");
            }
        }
        g_dsa_l     = dsa_layers;
        reallocated = true;
    }
    const std::int32_t total_toks  = std::max<std::int32_t>(lanes * tokens_per_lane, 1);
    const std::size_t need_scores =
        static_cast<std::size_t>(std::max<std::int32_t>(capacity, 1)) *
        static_cast<std::size_t>(total_toks);
    if (d_scores == nullptr || scores_cap < need_scores) {
        if (d_scores != nullptr) { cudaFree(d_scores); d_scores = nullptr; }
        if (cudaMalloc(&d_scores, need_scores * sizeof(float)) != cudaSuccess) {
            throw std::runtime_error("nemochonk batch graph: d_scores alloc failed");
        }
        scores_cap  = need_scores;
        reallocated = true;
    }
    const std::int32_t need_lens = std::max<std::int32_t>(64, total_toks);
    if (d_lens == nullptr || lens_cap < need_lens) {
        if (d_lens != nullptr) { cudaFree(d_lens); d_lens = nullptr; }
        if (cudaMalloc(&d_lens, static_cast<std::size_t>(need_lens) * sizeof(std::int32_t)) != cudaSuccess) {
            throw std::runtime_error("nemochonk batch graph: d_lens alloc failed");
        }
        lens_cap    = need_lens;
        reallocated = true;
    }
    const std::int32_t need_idx =
        static_cast<std::int32_t>(c.text.indexer.top_k) * std::max<std::int32_t>(64, total_toks);
    if (d_idx == nullptr || idx_cap < need_idx) {
        if (d_idx != nullptr) { cudaFree(d_idx); d_idx = nullptr; }
        if (cudaMalloc(&d_idx, static_cast<std::size_t>(need_idx) * sizeof(std::int32_t)) != cudaSuccess) {
            throw std::runtime_error("nemochonk batch graph: d_idx alloc failed");
        }
        idx_cap     = need_idx;
        reallocated = true;
    }
    if (reallocated) { ++scratch_epoch; }
}

void ensure_mtp_graph_scratch(MtpStepGraph& g, const Config& c, std::int32_t capacity,
                              std::int32_t lanes) {
    if (!g.graph_arena) { g.graph_arena = std::make_unique<DeviceArena>(16ULL << 20); }
    if (!g.dsa_arena) { g.dsa_arena = std::make_unique<DeviceArena>(4ULL << 20); }
    const std::size_t need_scores =
        static_cast<std::size_t>(std::max<std::int32_t>(capacity, 1)) *
        static_cast<std::size_t>(std::max<std::int32_t>(lanes, 1));
    if (g.d_scores == nullptr || g.scores_cap < need_scores) {
        if (g.d_scores != nullptr) { cudaFree(g.d_scores); g.d_scores = nullptr; }
        if (cudaMalloc(&g.d_scores, need_scores * sizeof(float)) != cudaSuccess) {
            throw std::runtime_error("nemochonk mtp graph: d_scores alloc failed");
        }
        g.scores_cap = need_scores;
    }
    if (g.d_lens == nullptr) {
        if (cudaMalloc(&g.d_lens, 8 * sizeof(std::int32_t)) != cudaSuccess) {
            throw std::runtime_error("nemochonk mtp graph: d_lens alloc failed");
        }
    }
    const std::int32_t need_idx =
        static_cast<std::int32_t>(c.text.indexer.top_k) * std::max<std::int32_t>(lanes, 1);
    if (g.d_idx == nullptr || g.idx_cap < need_idx) {
        if (g.d_idx != nullptr) { cudaFree(g.d_idx); g.d_idx = nullptr; }
        if (cudaMalloc(&g.d_idx, static_cast<std::size_t>(need_idx) * sizeof(std::int32_t)) != cudaSuccess) {
            throw std::runtime_error("nemochonk mtp graph: d_idx alloc failed");
        }
        g.idx_cap = need_idx;
    }
}

} // namespace

void prefill_forward(const Parameters& p, const Config& c, const Tensor& ids, Tensor& hidden,
                     Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                     SequenceState* state, MoeSideStream* moe_side, const ForwardFastPaths& fast,
                     const VisionOverlay* vision, const DFlashFeatureSink* features,
                     NemoChonkExpertCache* expert_cache) {
    const std::int32_t start_position = state != nullptr ? state->position : 0;
    if (state != nullptr && (start_position < 0 || start_position + ids.ne[0] > state->capacity)) {
        throw std::invalid_argument("nemochonk prefill: sequence exceeds state capacity");
    }
    run_trunk_forward(p, c, ids, hidden, logits, arena, execution, state, start_position, nullptr,
                      moe_side, fast, vision, features, expert_cache);
}

void verify_forward(const Parameters& p, const Config& c, const Tensor& ids, Tensor& hidden,
                    Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                    SequenceState& state, GdpReplayRecord* replay, const ForwardFastPaths& fast,
                    const DFlashFeatureSink* features, NemoChonkExpertCache* expert_cache) {
    if (state.position < 0 || state.position + ids.ne[0] > state.capacity) {
        throw std::invalid_argument("nemochonk verify: sequence exceeds state capacity");
    }
    run_trunk_forward(p, c, ids, hidden, logits, arena, execution, &state, state.position, replay,
                      nullptr, fast, nullptr, features, expert_cache);
}

BatchDsaGraphPlan plan_batch_dsa_graph_mode(const Config& c, std::int32_t lanes,
                                            std::int32_t tokens_per_lane,
                                            SequenceState* const* states,
                                            const ForwardFastPaths& fast,
                                            bool has_tree_masks) noexcept {
    const auto& t = c.text;
    if (!fast.qsa_prepare_fused || lanes <= 0 || lanes > ops::DsaGraphLayerDesc::kMaxLanes ||
        tokens_per_lane <= 0 || tokens_per_lane > 16 || t.attention.head_dim != 256 ||
        t.attention.heads != 16 || t.indexer.head_dim != 128 || t.indexer.heads > 4 ||
        dsa_decode_index_reuse_window(false) > 0) {
        return {};
    }
    const std::int32_t top_k = static_cast<std::int32_t>(t.indexer.top_k);
    std::int32_t max_n       = 0;
    bool all_dense           = true;
    bool all_sparse          = true;
    for (std::int32_t b = 0; b < lanes; ++b) {
        if (states[b] == nullptr) { return {}; }
        const std::int32_t pos = states[b]->position;
        if (pos < 0) { return {}; }
        const std::int32_t n = pos + tokens_per_lane;
        max_n                = std::max(max_n, n);
        if (n > top_k) {
            all_dense = false;
        } else {
            all_sparse = false;
        }
    }
    if (all_dense) {
        const std::int32_t bucket_n =
            (max_n <= 64) ? 64 : ((max_n <= 128) ? 128 : ((max_n <= 256) ? 256
            : ((max_n <= 512) ? 512 : ((max_n <= 1024) ? 1024 : top_k))));
        const std::int32_t total_tokens = lanes * tokens_per_lane;
        const std::int32_t max_k_splits = std::max<std::int32_t>(1, (bucket_n + 63) / 64);
        const std::int32_t wave_splits  = std::max<std::int32_t>(2, (48 + total_tokens - 1) / total_tokens);
        const std::int32_t cap_splits   = fast.batch_split_attention ? 32 : 24;
        const std::int32_t splits       = std::min<std::int32_t>({cap_splits, max_k_splits, wave_splits});
        return {.mode = 1, .param = splits};
    }
    if (!all_sparse) { return {}; }

    const std::int32_t bucket_n =
        (max_n <= 32768) ? (((max_n + 4095) / 4096) * 4096)
                         : ((max_n <= 49152) ? 49152
                            : ((max_n <= 65536) ? 65536
                               : ((max_n <= 98304) ? 98304
                                  : ((max_n <= 131072) ? 131072
                                     : ((max_n <= 262144) ? 262144
                                        : static_cast<std::int32_t>(
                                              ((static_cast<std::int64_t>(max_n) + 65535) / 65536) *
                                              65536))))));

    // Mode 2: Hierarchical QsaHier64_16
    if (!has_tree_masks && fast.qsa_hier64_16 && tokens_per_lane <= 8 && top_k > 16 &&
        (tokens_per_lane == 1 || fast.qsa_blk8_pool)) {
        constexpr std::int32_t kCoarseGroup = 8;
        const std::int32_t kHierMinN        = dsa_decode_hier_min_n();
        const std::int32_t kCoarseTopK      = dsa_decode_hier_topk();
        std::int32_t first_dsa = -1;
        for (std::uint32_t l = 0; l < t.num_hidden_layers; ++l) {
            if (t.layer_types[l] == MixerKind::Dsa) {
                first_dsa = static_cast<std::int32_t>(l);
                break;
            }
        }
        bool hier_ok = (first_dsa >= 0);
        std::int32_t max_coarse = 0;
        for (std::int32_t b = 0; b < lanes && hier_ok; ++b) {
            const std::int32_t pos = states[b]->position;
            const std::int32_t n   = pos + tokens_per_lane;
            if (n < kHierMinN || pos < kCoarseTopK * kCoarseGroup ||
                states[b]->layers[static_cast<std::size_t>(first_dsa)].ik_coarse.data == nullptr) {
                hier_ok = false;
            } else {
                max_coarse = std::max(max_coarse, pos / kCoarseGroup);
            }
        }
        if (hier_ok) {
            const std::int32_t bucket_coarse =
                std::max<std::int32_t>(kCoarseTopK, ((max_coarse + 511) / 512) * 512);
            return {.mode = 2, .param = bucket_coarse};
        }
    }

    // Mode 3: Pooled QsaBlk8Pool (tokens_per_lane in [2, 8]) or batched unpooled T == 1 (lanes > 1)
    if (!has_tree_masks &&
        ((lanes > 1 && tokens_per_lane == 1) ||
         (fast.qsa_blk8_pool && tokens_per_lane >= 2 && tokens_per_lane <= 8 && top_k > 16))) {
        bool pool_ok = true;
        if (tokens_per_lane >= 2) {
            for (std::int32_t b = 0; b < lanes; ++b) {
                if (states[b]->position < top_k - 8) {
                    pool_ok = false;
                    break;
                }
            }
        }
        if (pool_ok) { return {.mode = 3, .param = bucket_n}; }
    }

    // Mode 4: Unpooled per-token sparse DSA (including Tree-DFlash2 tree_masks != nullptr)
    return {.mode = 4, .param = bucket_n};
}

void batch_trunk_forward(const Parameters& p, const Config& c, std::int32_t lanes,
                         std::int32_t tokens_per_lane, const Tensor& ids, Tensor& hidden,
                         Tensor* logits, Tensor* screened_out, WorkspaceArena& arena,
                         DeviceExecutionView execution, SequenceState* const* states,
                         GdpReplayRecord* const* replays, bool allow_draft_prune,
                         std::uint64_t base_token_mask, MoeSideStream* moe_side,
                         BatchDecodeGraph* graph, const ForwardFastPaths& fast,
                         const DFlashFeatureSink* features, CompactHeadOutput* compact_out,
                         const Tensor* tree_rows, const Tensor* tree_masks,
                         std::uint64_t lead_token_mask, NemoChonkExpertCache* expert_cache) {
    if (p.has_offloaded_experts && expert_cache == nullptr) {
        throw std::invalid_argument("nemochonk batch_trunk_forward: offloaded experts require an expert cache");
    }
    if (p.has_offloaded_experts) { graph = nullptr; }
    const auto& t                    = c.text;
    const cudaStream_t stream        = execution.stream;
    const std::int32_t tokens        = lanes * tokens_per_lane;
    const std::int32_t hidden_size   = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t streams_count = static_cast<std::int32_t>(t.residual.streams);
    const std::int32_t layers        = static_cast<std::int32_t>(t.num_hidden_layers);
    const std::int32_t vocab         = static_cast<std::int32_t>(t.vocab_size);
    if (lanes <= 0 || lanes > BatchDecodeGraph::kMaxLanes || tokens_per_lane <= 0 || tokens > 64) {
        throw std::invalid_argument("nemochonk batch_trunk_forward: invalid batch geometry");
    }
    if (ids.ne[0] != tokens || hidden.ne[0] != hidden_size || hidden.ne[1] != tokens) {
        throw std::invalid_argument("nemochonk batch_trunk_forward: ids/hidden shape mismatch");
    }

    std::int32_t gdp_layers = 0;
    std::int32_t dsa_layers = 0;
    for (std::uint32_t l = 0; l < t.num_hidden_layers; ++l) {
        if (t.layer_types[l] == MixerKind::Gdp) ++gdp_layers;
        else ++dsa_layers;
    }

    std::array<std::int32_t, BatchDecodeGraph::kMaxLanes> positions{};
    std::int32_t max_cap = 0;
    for (std::int32_t b = 0; b < lanes; ++b) {
        positions[b] = states[b]->position;
        max_cap      = std::max(max_cap, states[b]->capacity);
        if (states[b]->position < 0 || states[b]->position + tokens_per_lane > states[b]->capacity) {
            throw std::invalid_argument("nemochonk batch_trunk_forward: position exceeds capacity");
        }
    }

    const bool recording = (replays != nullptr);
    if (recording) {
        for (std::int32_t b = 0; b < lanes; ++b) {
            if (replays[b] == nullptr || tokens_per_lane > replays[b]->window_stride) {
                throw std::invalid_argument(
                    "nemochonk batch_trunk_forward: tokens_per_lane exceeds replay window_stride");
            }
        }
    }
    const bool use_side  = (moe_side != nullptr && moe_side->enabled && moe_side->stream != nullptr &&
                            moe_side->arena != nullptr);
    const auto target_screen     = p.target_head_screen_support();
    const bool use_tiered_target = target_screen.uses_tiered_target();
    const bool do_screen         = (screened_out != nullptr && target_screen.has_target_screen());
    const bool do_compact        = (compact_out != nullptr && target_screen.has_target_screen());
    if (do_compact &&
        (compact_out->ids.data == nullptr || compact_out->logits.data == nullptr ||
         compact_out->counts.data == nullptr || compact_out->ids.dtype != DType::I32 ||
         compact_out->logits.dtype != DType::FP32 || compact_out->counts.dtype != DType::I32 ||
         compact_out->ids.ne[1] != tokens || compact_out->logits.ne[0] != compact_out->ids.ne[0] ||
         compact_out->logits.ne[1] != tokens || compact_out->counts.ne[0] != tokens)) {
        throw std::invalid_argument("nemochonk batch_trunk_forward: invalid compact_out tensors");
    }

    const bool has_tree_masks = (tree_masks != nullptr && tree_masks->data != nullptr);
    const BatchDsaGraphPlan dsa_plan =
        plan_batch_dsa_graph_mode(c, lanes, tokens_per_lane, states, fast, has_tree_masks);
    const std::int32_t scratch_cap =
        (dsa_plan.mode == 3 || dsa_plan.mode == 4) ? std::max(max_cap, dsa_plan.param) : max_cap;

    const auto replay_graph = [&](BatchDecodeGraph& g) {
        ensure_batch_graph_scratch(g, c, scratch_cap, lanes, tokens_per_lane, gdp_layers, dsa_layers);
        auto* h_gdp    = g.shared != nullptr ? g.shared->h_gdp_ptrs : g.h_gdp_ptrs;
        auto* g_gdp    = g.shared != nullptr ? g.shared->d_gdp_ptrs : g.d_gdp_ptrs;
        auto* h_dsa    = g.shared != nullptr ? g.shared->h_dsa_descs : g.h_dsa_descs;
        auto* d_dsa    = g.shared != nullptr ? g.shared->d_dsa_descs : g.d_dsa_descs;
        auto* g_scores = g.shared != nullptr ? g.shared->d_scores   : g.d_scores;
        auto* g_lens   = g.shared != nullptr ? g.shared->d_lens     : g.d_lens;
        auto* g_idx    = g.shared != nullptr ? g.shared->d_idx      : g.d_idx;
        auto& g_dsa    = g.shared != nullptr ? *g.shared->dsa_arena : *g.dsa_arena;
        build_gdp_ptr_table(c, lanes, states, replays, gdp_layers, g_gdp, stream, h_gdp);
        if (g.dsa_graph_mode >= 1) {
            build_dsa_desc_table(c, lanes, tokens_per_lane, states, dsa_layers, d_dsa, stream,
                                 h_dsa, /*ensure_coarse=*/(g.dsa_graph_mode == 2));
            if (cudaGraphLaunch(g.segments[0], stream) != cudaSuccess) {
                throw std::runtime_error("nemochonk batch graph: monolithic launch failed");
            }
            for (std::int32_t b = 0; b < lanes; ++b) { states[b]->position += tokens_per_lane; }
            return;
        }
        const std::size_t dsa_count = g.dsa_records.size();
        for (std::size_t s = 0; s < dsa_count; ++s) {
            if (cudaGraphLaunch(g.segments[s], stream) != cudaSuccess) {
                throw std::runtime_error("nemochonk batch graph: segment launch failed");
            }
            const auto& rec = g.dsa_records[s];
            std::array<LayerDecodeState*, BatchDecodeGraph::kMaxLanes> lstates{};
            for (std::int32_t b = 0; b < lanes; ++b) {
                lstates[b] = &states[b]->layers[static_cast<std::size_t>(rec.layer)];
            }
            dsa_batch_cache_and_attend(c, lanes, tokens_per_lane, lstates.data(), positions.data(),
                                       rec, g_scores, g_lens, g_idx, g_dsa, stream,
                                       fast.qsa_prepare_fused, fast.batch_split_attention,
                                       fast.qsa_blk8_pool, false, tree_masks, 0,
                                       fast.qsa_hier64_16);
        }
        if (cudaGraphLaunch(g.segments[dsa_count], stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk batch graph: final segment launch failed");
        }
        for (std::int32_t b = 0; b < lanes; ++b) { states[b]->position += tokens_per_lane; }
    };

    if (graph != nullptr) {
        ensure_batch_graph_scratch(*graph, c, scratch_cap, lanes, tokens_per_lane, gdp_layers,
                                   dsa_layers);
        const std::uint64_t cur_epoch =
            graph->shared != nullptr ? graph->shared->scratch_epoch : graph->scratch_epoch;
        void* logits_ptr         = logits != nullptr ? logits->data : nullptr;
        void* screened_ptr       = do_screen ? screened_out->data : nullptr;
        void* compact_ids_ptr    = do_compact ? compact_out->ids.data : nullptr;
        void* compact_logits_ptr = do_compact ? compact_out->logits.data : nullptr;
        void* compact_counts_ptr = do_compact ? compact_out->counts.data : nullptr;
        const std::int32_t compact_cap = do_compact ? compact_out->ids.ne[0] : 0;
        void* feature_sink_ptr    = (features != nullptr) ? static_cast<void*>(features->destination) : nullptr;
        const auto feature_layers_match = [&]() {
            if (features == nullptr) { return graph->feature_layers.empty(); }
            return graph->feature_layers.size() == features->layers.size() &&
                   std::equal(graph->feature_layers.begin(), graph->feature_layers.end(),
                              features->layers.begin());
        };
        const void* tr_ptr        = (tree_rows != nullptr) ? tree_rows->data : nullptr;
        const void* tm_ptr        = (tree_masks != nullptr) ? tree_masks->data : nullptr;
        bool match = !graph->segments.empty() && graph->params == &p && graph->lanes == lanes &&
                     graph->tokens_per_lane == tokens_per_lane && graph->recording == recording &&
                     graph->allow_draft_prune == allow_draft_prune &&
                     graph->base_token_mask == base_token_mask &&
                     graph->lead_token_mask == lead_token_mask &&
                     graph->use_moe_side == use_side && graph->ids_ptr == ids.data &&
                     graph->hidden_ptr == hidden.data && graph->logits_ptr == logits_ptr &&
                     graph->screened_ptr == screened_ptr &&
                     graph->compact_ids_ptr == compact_ids_ptr &&
                     graph->compact_logits_ptr == compact_logits_ptr &&
                     graph->compact_counts_ptr == compact_counts_ptr &&
                     graph->compact_cap == compact_cap &&
                     graph->feature_sink_ptr == feature_sink_ptr && feature_layers_match() &&
                     graph->tree_rows_ptr == tr_ptr && graph->tree_masks_ptr == tm_ptr &&
                     graph->dsa_graph_mode == dsa_plan.mode &&
                     graph->dsa_graph_param == dsa_plan.param &&
                     graph->captured_scratch_epoch == cur_epoch;
        if (match) {
            replay_graph(*graph);
            return;
        }

        graph->reset_segments();
        auto* h_gdp    = graph->shared != nullptr ? graph->shared->h_gdp_ptrs : graph->h_gdp_ptrs;
        auto* g_gdp    = graph->shared != nullptr ? graph->shared->d_gdp_ptrs : graph->d_gdp_ptrs;
        auto* h_dsa    = graph->shared != nullptr ? graph->shared->h_dsa_descs : graph->h_dsa_descs;
        auto* d_dsa    = graph->shared != nullptr ? graph->shared->d_dsa_descs : graph->d_dsa_descs;
        auto* g_scores = graph->shared != nullptr ? graph->shared->d_scores   : graph->d_scores;
        auto* g_lens   = graph->shared != nullptr ? graph->shared->d_lens     : graph->d_lens;
        auto* g_idx    = graph->shared != nullptr ? graph->shared->d_idx      : graph->d_idx;
        build_gdp_ptr_table(c, lanes, states, replays, gdp_layers, g_gdp, stream, h_gdp);
        if (dsa_plan.mode >= 1) {
            build_dsa_desc_table(c, lanes, tokens_per_lane, states, dsa_layers, d_dsa, stream,
                                 h_dsa, /*ensure_coarse=*/(dsa_plan.mode == 2));
        }

        graph->params                 = &p;
        graph->lanes                  = lanes;
        graph->tokens_per_lane        = tokens_per_lane;
        graph->recording              = recording;
        graph->allow_draft_prune      = allow_draft_prune;
        graph->base_token_mask        = base_token_mask;
        graph->lead_token_mask        = lead_token_mask;
        graph->use_moe_side           = use_side;
        graph->ids_ptr                = ids.data;
        graph->hidden_ptr             = hidden.data;
        graph->logits_ptr             = logits_ptr;
        graph->screened_ptr           = screened_ptr;
        graph->compact_ids_ptr        = compact_ids_ptr;
        graph->compact_logits_ptr     = compact_logits_ptr;
        graph->compact_counts_ptr     = compact_counts_ptr;
        graph->compact_cap            = compact_cap;
        graph->feature_sink_ptr       = feature_sink_ptr;
        if (features != nullptr) {
            graph->feature_layers.assign(features->layers.begin(), features->layers.end());
        } else {
            graph->feature_layers.clear();
        }
        graph->tree_rows_ptr          = tr_ptr;
        graph->tree_masks_ptr         = tm_ptr;
        graph->dsa_graph_mode         = dsa_plan.mode;
        graph->dsa_graph_param        = dsa_plan.param;
        graph->captured_scratch_epoch = cur_epoch;

        WorkspaceArena& ga = graph->shared != nullptr ? *graph->shared->graph_arena : *graph->graph_arena;
        auto gscope        = ga.scope();
        begin_segment(stream);
        bool capturing = true;
        try {
            Tensor streams_a = alloc_bf16(ga, hidden_size, streams_count, tokens);
            Tensor attn_in   = alloc_bf16(ga, hidden_size, tokens);
            Tensor shortcut  = alloc_bf16(ga, hidden_size, tokens);
            Tensor mixer     = alloc_bf16(ga, hidden_size, tokens);
            Tensor ffn_in    = alloc_bf16(ga, hidden_size, tokens);
            Tensor update    = alloc_bf16(ga, hidden_size, tokens);
            {
                auto escope       = ga.scope();
                Tensor emb        = alloc_bf16(ga, hidden_size, tokens);
                ops::embedding(ids, p.token_embedding, emb, stream);
                const auto& l0    = p.layers[0];
                const Tensor* rd2 = l0.is_moe ? &l0.moe.shortcut_reader : nullptr;
                const Tensor* w2  = l0.is_moe ? &l0.moe.shortcut_norm : nullptr;
                Tensor* out2      = l0.is_moe ? &shortcut : nullptr;
                ops::wide_residual_expand_read2(emb, l0.attention_connection.read,
                                                l0.attention_norm, rd2, w2, t.rms_norm_eps,
                                                streams_count, streams_a, attn_in, out2, stream);
            }
            std::int32_t gdp_idx = 0;
            std::int32_t dsa_idx = 0;

            for (std::int32_t layer = 0; layer < layers; ++layer) {
                auto lscope    = ga.scope();
                const auto& lp = p.layers[static_cast<std::size_t>(layer)];
                Tensor routed_out;
                if (lp.is_moe) { routed_out = alloc_bf16(ga, hidden_size, tokens); }

                bool side_forked = false;
                if (lp.is_gdp) {
                    if (lp.is_moe && lp.has_ffn && use_side) {
                        moe_fork_side(c, lp.moe, shortcut, routed_out, stream, *moe_side,
                                      allow_draft_prune, base_token_mask, fast,
                                      tree_rows == nullptr, lanes, lead_token_mask);
                        side_forked = true;
                    }
                    gdp_attention_batched(c, lp.gdp, attn_in, mixer, ga, stream, lanes,
                                          tokens_per_lane, g_gdp, gdp_layers, gdp_idx++,
                                          replays, fast, tree_rows);
                } else {
                    const auto& ac       = t.attention;
                    const auto& ix       = t.indexer;
                    const std::int32_t qh = static_cast<std::int32_t>(ac.heads);
                    const std::int32_t kd = static_cast<std::int32_t>(ac.head_dim);
                    const std::int32_t id = static_cast<std::int32_t>(ix.head_dim);
                    Tensor q = alloc_bf16(ga, lp.dsa.wq.weight.n, tokens);
                    Tensor k = alloc_bf16(ga, lp.dsa.wk.weight.n, tokens);
                    Tensor v = alloc_bf16(ga, lp.dsa.wv.weight.n, tokens);
                    const std::array<const Weight*, 3> dsa_ws{&lp.dsa.wq.weight, &lp.dsa.wk.weight,
                                                              &lp.dsa.wv.weight};
                    const std::array<Tensor*, 3> dsa_os{&q, &k, &v};
                    ops::linear_multi_nvfp4(attn_in, dsa_ws, dsa_os, lp.dsa.wq.policy, ga, stream,
                                            tokens >= 16 ? (fast.dense_routes | fast.prefill_routes)
                                                         : fast.dense_routes);
                    Tensor qn = alloc_bf16(ga, hidden_size, tokens);
                    ops::layer_norm(attn_in, lp.indexer.q_input_norm, lp.indexer.q_input_norm_bias,
                                    ix.norm_eps, qn, stream);
                    Tensor iq     = project(lp.indexer.wq_b, qn, tokens, ga, stream, fast);
                    Tensor ik_raw = alloc_bf16(ga, lp.indexer.wk.weight.n, tokens);
                    Tensor iw     = alloc_bf16(ga, lp.indexer.weights_proj.weight.n, tokens);
                    ops::linear_pair_bf16(attn_in, lp.indexer.wk.weight, ik_raw,
                                          lp.indexer.weights_proj.weight, iw, stream);
                    Tensor ik;
                    if (fast.qsa_prepare_fused) {
                        ik = ik_raw;
                    } else {
                        ik = alloc_bf16(ga, id, tokens);
                        ops::layer_norm(ik_raw, lp.indexer.k_norm, lp.indexer.k_norm_bias,
                                        ix.norm_eps, ik, stream);
                    }
                    Tensor attn = alloc_bf16(ga, qh * kd, tokens);
                    if (dsa_plan.mode >= 1) {
                        auto dsa_scope    = ga.scope();
                        const auto& ls0   = states[0]->layers[static_cast<std::size_t>(layer)];
                        const bool fp8_kv = (ls0.k_cache.dtype == DType::FP8_E4M3FN);
                        const bool fp8_ik = (ls0.ik_cache.dtype == DType::FP8_E4M3FN);
                        const ops::DsaGraphLayerDesc* d_layer_desc = d_dsa + dsa_idx++;
                        ops::dsa_batch_append_kvi_device(
                            lanes, tokens_per_lane, k, v, ik, d_layer_desc, fp8_kv, fp8_ik, stream,
                            fast.qsa_prepare_fused ? &lp.indexer.k_norm : nullptr,
                            fast.qsa_prepare_fused ? &lp.indexer.k_norm_bias : nullptr,
                            ix.norm_eps);
                        Tensor q3_all   = q.view({kd, qh, tokens});
                        Tensor out3_all = attn.view({kd, qh, tokens});
                        const float attn_scale = 1.0F / std::sqrt(static_cast<float>(kd));
                        const std::int32_t ih = static_cast<std::int32_t>(ix.heads);
                        const float wts_scale =
                            1.0F / (std::sqrt(static_cast<float>(id)) * std::sqrt(static_cast<float>(ih)));
                        const std::int32_t top_k_cfg = static_cast<std::int32_t>(ix.top_k);
                        const std::int32_t* tm_dev =
                            (tree_masks != nullptr && tree_masks->data != nullptr)
                                ? static_cast<const std::int32_t*>(tree_masks->data)
                                : nullptr;
                        if (dsa_plan.mode == 1) {
                            ops::dsa_attention_batched_device(
                                lanes, tokens_per_lane, q3_all, d_layer_desc, nullptr, out3_all,
                                attn_scale, fp8_kv, fast.batch_split_attention, dsa_plan.param, ga,
                                stream, tm_dev);
                        } else {
                            const std::int32_t max_k_splits =
                                std::max<std::int32_t>(1, (top_k_cfg + 63) / 64);
                            const std::int32_t wave_splits =
                                std::max<std::int32_t>(2, (48 + tokens - 1) / tokens);
                            const std::int32_t cap_splits = fast.batch_split_attention ? 32 : 24;
                            const std::int32_t sparse_splits =
                                std::min<std::int32_t>({cap_splits, max_k_splits, wave_splits});
                            Tensor iq_all = iq.view({id, ih, tokens});
                            if (dsa_plan.mode == 2) {
                                constexpr std::int32_t kCoarseGroup = 8;
                                constexpr std::int32_t kCoarseTopK  = 1024;
                                const std::int32_t bucket_coarse    = dsa_plan.param;
                                const std::int32_t k_pool =
                                    (tokens_per_lane == 1) ? (top_k_cfg - 1) : (top_k_cfg - 8);
                                const std::int32_t n_cand =
                                    kCoarseTopK * kCoarseGroup + kCoarseGroup;
                                Tensor iq_blk_all  = ga.alloc(DType::BF16, {id, ih, lanes});
                                Tensor iw_blk_all  = ga.alloc(DType::BF16, {ih, lanes});
                                Tensor len_blk_all(g_lens, DType::I32, {lanes});
                                Tensor coarse_lens = ga.alloc(DType::I32, {lanes});
                                Tensor fine_lens   = ga.alloc(DType::I32, {lanes});
                                ops::indexer_pool_q_blk8_batch_device(
                                    lanes, tokens_per_lane, iq_all, iw, iq_blk_all, iw_blk_all,
                                    len_blk_all, d_layer_desc, stream, &coarse_lens, kCoarseGroup,
                                    &fine_lens, n_cand);
                                Tensor coarse_scores =
                                    ga.alloc(DType::FP32, {bucket_coarse, lanes});
                                ops::indexer_scores_batch_device(
                                    lanes, iq_blk_all, d_layer_desc, /*use_coarse=*/true,
                                    iw_blk_all, coarse_scores, ih, id, wts_scale, /*fp8_k=*/false,
                                    bucket_coarse, stream);
                                Tensor coarse_idx = ga.alloc(DType::I32, {kCoarseTopK, lanes});
                                ops::indexer_topk(coarse_scores, coarse_lens, nullptr, coarse_idx,
                                                  kCoarseTopK, 0, stream, &ga);
                                Tensor fine_scores = ga.alloc(DType::FP32, {n_cand, lanes});
                                ops::indexer_scores_gathered_batch_device(
                                    lanes, iq_blk_all, d_layer_desc, iw_blk_all, coarse_idx,
                                    kCoarseGroup, fine_scores, ih, id, wts_scale, fp8_ik, stream);
                                Tensor idx_blk_all = ga.alloc(DType::I32, {k_pool, lanes});
                                ops::indexer_topk(fine_scores, fine_lens, nullptr, idx_blk_all,
                                                  k_pool, 0, stream, &ga);
                                Tensor idx_all(g_idx, DType::I32, {top_k_cfg, tokens});
                                ops::indexer_broadcast_blk8_idx_batch_device(
                                    lanes, tokens_per_lane, idx_blk_all, idx_all, d_layer_desc,
                                    stream, &coarse_idx, kCoarseGroup);
                                ops::dsa_attention_batched_device(
                                    lanes, tokens_per_lane, q3_all, d_layer_desc, &idx_all,
                                    out3_all, attn_scale, fp8_kv, fast.batch_split_attention,
                                    sparse_splits, ga, stream, tm_dev);
                            } else if (dsa_plan.mode == 3) {
                                const std::int32_t bucket_n = dsa_plan.param;
                                const bool blk8_pool        = (tokens_per_lane >= 2);
                                const std::int32_t k_sel    = blk8_pool ? (top_k_cfg - 8) : top_k_cfg;
                                Tensor iq_blk_all  = ga.alloc(DType::BF16, {id, ih, lanes});
                                Tensor iw_blk_all  = ga.alloc(DType::BF16, {ih, lanes});
                                Tensor lens_all(g_lens, DType::I32, {lanes});
                                ops::indexer_pool_q_blk8_batch_device(
                                    lanes, tokens_per_lane, iq_all, iw, iq_blk_all, iw_blk_all,
                                    lens_all, d_layer_desc, stream);
                                Tensor scores_all(g_scores, DType::FP32, {bucket_n, lanes});
                                ops::indexer_scores_batch_device(
                                    lanes, iq_blk_all, d_layer_desc, /*use_coarse=*/false,
                                    iw_blk_all, scores_all, ih, id, wts_scale, fp8_ik, bucket_n,
                                    stream);
                                Tensor idx_blk_all =
                                    blk8_pool ? ga.alloc(DType::I32, {k_sel, lanes})
                                              : Tensor(g_idx, DType::I32, {k_sel, lanes});
                                ops::indexer_topk(scores_all, lens_all, nullptr, idx_blk_all, k_sel,
                                                  0, stream, &ga);
                                if (blk8_pool) {
                                    Tensor idx_all(g_idx, DType::I32, {top_k_cfg, tokens});
                                    ops::indexer_broadcast_blk8_idx_batch_device(
                                        lanes, tokens_per_lane, idx_blk_all, idx_all, d_layer_desc,
                                        stream);
                                    ops::dsa_attention_batched_device(
                                        lanes, tokens_per_lane, q3_all, d_layer_desc, &idx_all,
                                        out3_all, attn_scale, fp8_kv, fast.batch_split_attention,
                                        sparse_splits, ga, stream, tm_dev);
                                } else {
                                    ops::dsa_attention_batched_device(
                                        lanes, tokens_per_lane, q3_all, d_layer_desc, &idx_blk_all,
                                        out3_all, attn_scale, fp8_kv, fast.batch_split_attention,
                                        sparse_splits, ga, stream, tm_dev);
                                }
                            } else {
                                // Mode 4: Unpooled per-token sparse DSA (incl. Tree-DFlash2)
                                const std::int32_t bucket_n = dsa_plan.param;
                                Tensor scores_all(g_scores, DType::FP32, {bucket_n, tokens});
                                Tensor lens_all(g_lens, DType::I32, {tokens});
                                ops::indexer_scores_unpooled_batch_device(
                                    lanes, tokens_per_lane, iq_all, d_layer_desc, iw, scores_all,
                                    lens_all, ih, id, wts_scale, fp8_ik, bucket_n, tm_dev, stream);
                                Tensor idx_all(g_idx, DType::I32, {top_k_cfg, tokens});
                                ops::indexer_topk(scores_all, lens_all, nullptr, idx_all, top_k_cfg,
                                                  0, stream, &ga);
                                ops::dsa_attention_batched_device(
                                    lanes, tokens_per_lane, q3_all, d_layer_desc, &idx_all,
                                    out3_all, attn_scale, fp8_kv, fast.batch_split_attention,
                                    sparse_splits, ga, stream, tm_dev);
                            }
                        }
                    } else {
                        ++dsa_idx;
                        graph->segments.push_back(end_segment(stream));
                        capturing = false;
                        graph->dsa_records.push_back(BatchDecodeGraph::DsaRecord{
                            layer, q, k, v, iq, ik, iw, attn,
                            fast.qsa_prepare_fused ? lp.indexer.k_norm : Tensor{},
                            fast.qsa_prepare_fused ? lp.indexer.k_norm_bias : Tensor{},
                            ix.norm_eps});
                        begin_segment(stream);
                        capturing = true;
                    }
                    if (lp.is_moe && lp.has_ffn && use_side) {
                        moe_fork_side(c, lp.moe, shortcut, routed_out, stream, *moe_side,
                                      allow_draft_prune, base_token_mask, fast,
                                      tree_rows == nullptr, lanes, lead_token_mask);
                        side_forked = true;
                    }
                    project_into(lp.dsa.wo, attn, mixer, ga, stream, fast);
                }

                if (lp.has_ffn) {
                    ops::wide_residual_write_read2(
                        streams_a, mixer, lp.attention_connection.write,
                        lp.attention_connection.retention, t.residual.max_forget,
                        lp.ffn_connection.read, lp.ffn_norm, nullptr, nullptr, t.rms_norm_eps,
                        streams_count, &streams_a, ffn_in, nullptr, stream);
                    if (lp.is_moe) {
                        if (side_forked) {
                            moe_shared_into(c, lp.moe, ffn_in, update, ga, stream, fast);
                            moe_join_side(stream, *moe_side);
                            ops::residual_add(routed_out, update, stream);
                        } else {
                            moe_routed_into(c, lp.moe, shortcut, routed_out, ga, stream,
                                            allow_draft_prune, base_token_mask, fast,
                                            tree_rows == nullptr, lanes, lead_token_mask);
                            moe_shared_into(c, lp.moe, ffn_in, update, ga, stream, fast);
                            ops::residual_add(routed_out, update, stream);
                        }
                    } else {
                        dense_ffn(c, lp, ffn_in, update, ga, stream, fast);
                    }
                }
                const Tensor& final_upd = lp.has_ffn ? update : mixer;
                const auto& final_conn  = lp.has_ffn ? lp.ffn_connection : lp.attention_connection;
                if (layer + 1 < layers) {
                    const auto& next_lp = p.layers[static_cast<std::size_t>(layer + 1)];
                    const Tensor* rd2   = next_lp.is_moe ? &next_lp.moe.shortcut_reader : nullptr;
                    const Tensor* w2    = next_lp.is_moe ? &next_lp.moe.shortcut_norm : nullptr;
                    Tensor* out2        = next_lp.is_moe ? &shortcut : nullptr;
                    ops::wide_residual_write_read2(
                        streams_a, final_upd, final_conn.write, final_conn.retention,
                        t.residual.max_forget, next_lp.attention_connection.read,
                        next_lp.attention_norm, rd2, w2, t.rms_norm_eps, streams_count, &streams_a,
                        attn_in, out2, stream);
                    capture_dflash_tap(features, layer, attn_in, hidden_size, tokens, stream);
                } else {
                    ops::wide_residual_write_read2(
                        streams_a, final_upd, final_conn.write, final_conn.retention,
                        t.residual.max_forget, p.wide_residual_readout, p.final_norm, nullptr,
                        nullptr, t.rms_norm_eps, streams_count, nullptr, hidden, nullptr, stream);
                    capture_dflash_tap(features, layer, hidden, hidden_size, tokens, stream);
                }
            }

            if (logits != nullptr) { project_into(p.output_head, hidden, *logits, ga, stream); }
            if (do_screen) {
                if (use_tiered_target) {
                    ops::tiered_lm_head_argmax(hidden, Tensor{}, p.output_head.weight,
                                               *p.output_head_tiered, *screened_out, ga, stream);
                } else {
                    ops::screened_head_argmax_fp8(hidden, p.output_head.weight,
                                                  *p.output_head_screen, vocab,
                                                  ops::ScreenedHeadPolicy{}, *screened_out, ga,
                                                  stream);
                }
            }
            if (do_compact) {
                if (use_tiered_target) {
                    ops::tiered_lm_head_compact(
                        hidden, Tensor{}, p.output_head.weight, *p.output_head_tiered,
                        ops::ScreenedHeadPolicy{.margin = 8.0F, .rescored = 64}, compact_out->ids,
                        compact_out->logits, compact_out->counts, ga, stream);
                } else {
                    ops::screened_head_compact_fp8(
                        hidden, p.output_head.weight, *p.output_head_screen, vocab,
                        ops::ScreenedHeadPolicy{.margin = 8.0F, .rescored = 64},
                        compact_out->ids, compact_out->logits, compact_out->counts, ga, stream);
                }
            }
            graph->segments.push_back(end_segment(stream));
            capturing = false;
        } catch (...) {
            if (capturing) {
                cudaGraph_t discarded = nullptr;
                (void)cudaStreamEndCapture(stream, &discarded);
                if (discarded != nullptr) { (void)cudaGraphDestroy(discarded); }
            }
            graph->reset_segments();
            throw;
        }

        replay_graph(*graph);
        return;
    }

    // Eager batched fallback (used when CUDA Graphs are disabled).
    auto scope = arena.scope();
    Tensor gdp_ptrs_t =
        arena.alloc(DType::I64, {std::max<std::int32_t>(1, 11 * gdp_layers * BatchDecodeGraph::kMaxLanes)});
    auto* d_gdp_ptrs = static_cast<std::uint64_t*>(gdp_ptrs_t.data);
    build_gdp_ptr_table(c, lanes, states, replays, gdp_layers, d_gdp_ptrs, stream);
    Tensor d_scores_t = arena.alloc(DType::FP32, {max_cap, tokens});
    Tensor d_lens_t   = arena.alloc(DType::I32, {tokens});
    Tensor d_idx_t    = arena.alloc(DType::I32, {static_cast<std::int32_t>(t.indexer.top_k), tokens});

    Tensor streams_a = alloc_bf16(arena, hidden_size, streams_count, tokens);
    Tensor attn_in   = alloc_bf16(arena, hidden_size, tokens);
    Tensor shortcut  = alloc_bf16(arena, hidden_size, tokens);
    Tensor mixer     = alloc_bf16(arena, hidden_size, tokens);
    Tensor ffn_in    = alloc_bf16(arena, hidden_size, tokens);
    Tensor update    = alloc_bf16(arena, hidden_size, tokens);
    {
        auto escope       = arena.scope();
        Tensor emb        = alloc_bf16(arena, hidden_size, tokens);
        ops::embedding(ids, p.token_embedding, emb, stream);
        const auto& l0    = p.layers[0];
        const Tensor* rd2 = l0.is_moe ? &l0.moe.shortcut_reader : nullptr;
        const Tensor* w2  = l0.is_moe ? &l0.moe.shortcut_norm : nullptr;
        Tensor* out2      = l0.is_moe ? &shortcut : nullptr;
        ops::wide_residual_expand_read2(emb, l0.attention_connection.read, l0.attention_norm, rd2,
                                        w2, t.rms_norm_eps, streams_count, streams_a, attn_in, out2,
                                        stream);
    }
    std::int32_t gdp_idx = 0;

    for (std::int32_t layer = 0; layer < layers; ++layer) {
        auto lscope      = arena.scope();
        const auto& lp   = p.layers[static_cast<std::size_t>(layer)];
        Tensor routed_out;
        bool side_forked = false;
        if (lp.is_moe) {
            routed_out = alloc_bf16(arena, hidden_size, tokens);
            if (lp.has_ffn && use_side) {
                moe_fork_side(c, lp.moe, shortcut, routed_out, stream, *moe_side,
                              allow_draft_prune, base_token_mask, fast, tree_rows == nullptr,
                              lanes, lead_token_mask, 0, -1.0F, expert_cache);
                side_forked = true;
            }
        }
        if (lp.is_gdp) {
            gdp_attention_batched(c, lp.gdp, attn_in, mixer, arena, stream, lanes, tokens_per_lane,
                                  d_gdp_ptrs, gdp_layers, gdp_idx++, replays, fast, tree_rows);
        } else {
            const auto& ac        = t.attention;
            const auto& ix        = t.indexer;
            const std::int32_t qh = static_cast<std::int32_t>(ac.heads);
            const std::int32_t kd = static_cast<std::int32_t>(ac.head_dim);
            const std::int32_t id = static_cast<std::int32_t>(ix.head_dim);
            Tensor q = alloc_bf16(arena, lp.dsa.wq.weight.n, tokens);
            Tensor k = alloc_bf16(arena, lp.dsa.wk.weight.n, tokens);
            Tensor v = alloc_bf16(arena, lp.dsa.wv.weight.n, tokens);
            const std::array<const Weight*, 3> dsa_ws{&lp.dsa.wq.weight, &lp.dsa.wk.weight,
                                                      &lp.dsa.wv.weight};
            const std::array<Tensor*, 3> dsa_os{&q, &k, &v};
            ops::linear_multi_nvfp4(attn_in, dsa_ws, dsa_os, lp.dsa.wq.policy, arena, stream,
                                    tokens >= 16 ? (fast.dense_routes | fast.prefill_routes)
                                                 : fast.dense_routes);
            Tensor qn = alloc_bf16(arena, hidden_size, tokens);
            ops::layer_norm(attn_in, lp.indexer.q_input_norm, lp.indexer.q_input_norm_bias,
                            ix.norm_eps, qn, stream);
            Tensor iq     = project(lp.indexer.wq_b, qn, tokens, arena, stream, fast);
            Tensor ik_raw = alloc_bf16(arena, lp.indexer.wk.weight.n, tokens);
            Tensor iw     = alloc_bf16(arena, lp.indexer.weights_proj.weight.n, tokens);
            ops::linear_pair_bf16(attn_in, lp.indexer.wk.weight, ik_raw,
                                  lp.indexer.weights_proj.weight, iw, stream);
            Tensor ik;
            if (fast.qsa_prepare_fused) {
                ik = ik_raw;
            } else {
                ik = alloc_bf16(arena, id, tokens);
                ops::layer_norm(ik_raw, lp.indexer.k_norm, lp.indexer.k_norm_bias, ix.norm_eps, ik,
                                stream);
            }
            Tensor attn   = alloc_bf16(arena, qh * kd, tokens);
            BatchDecodeGraph::DsaRecord rec{
                layer, q, k, v, iq, ik, iw, attn,
                fast.qsa_prepare_fused ? lp.indexer.k_norm : Tensor{},
                fast.qsa_prepare_fused ? lp.indexer.k_norm_bias : Tensor{}, ix.norm_eps};
            std::array<LayerDecodeState*, BatchDecodeGraph::kMaxLanes> lstates{};
            for (std::int32_t b = 0; b < lanes; ++b) {
                lstates[b] = &states[b]->layers[static_cast<std::size_t>(layer)];
            }
            dsa_batch_cache_and_attend(c, lanes, tokens_per_lane, lstates.data(), positions.data(),
                                       rec, static_cast<float*>(d_scores_t.data),
                                       static_cast<std::int32_t*>(d_lens_t.data),
                                       static_cast<std::int32_t*>(d_idx_t.data), arena, stream,
                                       fast.qsa_prepare_fused, fast.batch_split_attention,
                                       fast.qsa_blk8_pool, false, tree_masks, 0,
                                       fast.qsa_hier64_16);
            project_into(lp.dsa.wo, attn, mixer, arena, stream, fast);
        }
        if (lp.has_ffn) {
            ops::wide_residual_write_read2(
                streams_a, mixer, lp.attention_connection.write, lp.attention_connection.retention,
                t.residual.max_forget, lp.ffn_connection.read, lp.ffn_norm, nullptr, nullptr,
                t.rms_norm_eps, streams_count, &streams_a, ffn_in, nullptr, stream);
            if (lp.is_moe) {
                if (side_forked) {
                    moe_shared_into(c, lp.moe, ffn_in, update, arena, stream, fast);
                    moe_join_side(stream, *moe_side);
                    ops::residual_add(routed_out, update, stream);
                } else {
                    moe_routed_into(c, lp.moe, shortcut, routed_out, arena, stream,
                                    allow_draft_prune, base_token_mask, fast, tree_rows == nullptr,
                                    lanes, lead_token_mask, 0, -1.0F, expert_cache);
                    moe_shared_into(c, lp.moe, ffn_in, update, arena, stream, fast);
                    ops::residual_add(routed_out, update, stream);
                }
            } else {
                dense_ffn(c, lp, ffn_in, update, arena, stream, fast);
            }
        }
        const Tensor& final_upd = lp.has_ffn ? update : mixer;
        const auto& final_conn  = lp.has_ffn ? lp.ffn_connection : lp.attention_connection;
        if (layer + 1 < layers) {
            const auto& next_lp = p.layers[static_cast<std::size_t>(layer + 1)];
            const Tensor* rd2   = next_lp.is_moe ? &next_lp.moe.shortcut_reader : nullptr;
            const Tensor* w2    = next_lp.is_moe ? &next_lp.moe.shortcut_norm : nullptr;
            Tensor* out2        = next_lp.is_moe ? &shortcut : nullptr;
            ops::wide_residual_write_read2(
                streams_a, final_upd, final_conn.write, final_conn.retention, t.residual.max_forget,
                next_lp.attention_connection.read, next_lp.attention_norm, rd2, w2, t.rms_norm_eps,
                streams_count, &streams_a, attn_in, out2, stream);
            capture_dflash_tap(features, layer, attn_in, hidden_size, tokens, stream);
        } else {
            ops::wide_residual_write_read2(
                streams_a, final_upd, final_conn.write, final_conn.retention, t.residual.max_forget,
                p.wide_residual_readout, p.final_norm, nullptr, nullptr, t.rms_norm_eps,
                streams_count, nullptr, hidden, nullptr, stream);
            capture_dflash_tap(features, layer, hidden, hidden_size, tokens, stream);
        }
    }

    if (logits != nullptr) { project_into(p.output_head, hidden, *logits, arena, stream); }
    if (do_screen) {
        if (use_tiered_target) {
            ops::tiered_lm_head_argmax(hidden, Tensor{}, p.output_head.weight,
                                       *p.output_head_tiered, *screened_out, arena, stream);
        } else {
            ops::screened_head_argmax_fp8(hidden, p.output_head.weight, *p.output_head_screen,
                                          vocab, ops::ScreenedHeadPolicy{}, *screened_out, arena,
                                          stream);
        }
    }
    if (do_compact) {
        if (use_tiered_target) {
            ops::tiered_lm_head_compact(hidden, Tensor{}, p.output_head.weight,
                                        *p.output_head_tiered,
                                        ops::ScreenedHeadPolicy{.margin = 8.0F, .rescored = 64},
                                        compact_out->ids, compact_out->logits, compact_out->counts,
                                        arena, stream);
        } else {
            ops::screened_head_compact_fp8(hidden, p.output_head.weight, *p.output_head_screen,
                                           vocab,
                                           ops::ScreenedHeadPolicy{.margin = 8.0F, .rescored = 64},
                                           compact_out->ids, compact_out->logits,
                                           compact_out->counts, arena, stream);
        }
    }
    for (std::int32_t b = 0; b < lanes; ++b) { states[b]->position += tokens_per_lane; }
}

void commit_gdp_replay(const GdpReplayRecord& replay, std::int32_t kept, cudaStream_t stream) {
    if (replay.gdp_layers <= 0 || kept <= 0) { return; }
    ops::gdp_conv_commit_multilayer(replay.gdp_layers, replay.q_width, 4, kept,
                                    replay.window_stride, replay.q_in_rec, replay.d_qc_ptrs,
                                    stream);
    ops::gdp_conv_commit_multilayer(replay.gdp_layers, replay.k_width, 4, kept,
                                    replay.window_stride, replay.k_in_rec, replay.d_kc_ptrs,
                                    stream);
    ops::gdp_conv_commit_multilayer(replay.gdp_layers, replay.v_width, 4, kept,
                                    replay.window_stride, replay.v_in_rec, replay.d_vc_ptrs,
                                    stream);
    ops::GdpScanConfig scfg;
    scfg.heads       = replay.heads;
    scfg.key_dim     = replay.key_dim;
    scfg.value_dim   = replay.value_dim;
    scfg.householder = replay.householder;
    scfg.q_scale     = 1.0F / std::sqrt(static_cast<float>(replay.key_dim));
    ops::gdp_commit_multilayer(scfg, replay.gdp_layers, kept, replay.window_stride,
                               replay.k_norm_rec, replay.v_out_rec, replay.decay_rec,
                               replay.beta_rec, replay.d_ssm_ptrs, stream, replay.ssm_dtype);
}

void commit_gdp_replay_batch(std::int32_t lanes, const GdpReplayRecord* const* replays,
                             const std::int32_t* kepts, cudaStream_t stream) {
    if (lanes <= 0 || replays == nullptr || kepts == nullptr) { return; }
    if (lanes == 1) {
        commit_gdp_replay(*replays[0], kepts[0], stream);
        return;
    }
    const GdpReplayRecord& r0 = *replays[0];
    if (r0.gdp_layers <= 0) { return; }
    bool any_kept = false;
    ops::GdpConvCommitBatchDesc q_desc{}, k_desc{}, v_desc{};
    ops::GdpSsmCommitBatchDesc ssm_desc{};
    for (std::int32_t b = 0; b < lanes; ++b) {
        const GdpReplayRecord& r = *replays[b];
        const std::int32_t k     = kepts[b];
        if (k > 0) { any_kept = true; }
        q_desc.in_rec[b]      = r.q_in_rec;
        q_desc.state_ptrs[b]  = r.d_qc_ptrs;
        q_desc.kept[b]        = k;
        k_desc.in_rec[b]      = r.k_in_rec;
        k_desc.state_ptrs[b]  = r.d_kc_ptrs;
        k_desc.kept[b]        = k;
        v_desc.in_rec[b]      = r.v_in_rec;
        v_desc.state_ptrs[b]  = r.d_vc_ptrs;
        v_desc.kept[b]        = k;
        ssm_desc.k_norm_rec[b] = r.k_norm_rec;
        ssm_desc.v_rec[b]      = r.v_out_rec;
        ssm_desc.decay_rec[b]  = r.decay_rec;
        ssm_desc.beta_rec[b]   = r.beta_rec;
        ssm_desc.ssm_ptrs[b]   = r.d_ssm_ptrs;
        ssm_desc.kept[b]       = k;
    }
    if (!any_kept) { return; }
    ops::gdp_conv_commit_multilayer_batch(r0.gdp_layers, lanes, r0.q_width, 4, r0.window_stride,
                                          q_desc, stream);
    ops::gdp_conv_commit_multilayer_batch(r0.gdp_layers, lanes, r0.k_width, 4, r0.window_stride,
                                          k_desc, stream);
    ops::gdp_conv_commit_multilayer_batch(r0.gdp_layers, lanes, r0.v_width, 4, r0.window_stride,
                                          v_desc, stream);
    ops::GdpScanConfig scfg;
    scfg.heads       = r0.heads;
    scfg.key_dim     = r0.key_dim;
    scfg.value_dim   = r0.value_dim;
    scfg.householder = r0.householder;
    scfg.q_scale     = 1.0F / std::sqrt(static_cast<float>(r0.key_dim));
    ops::gdp_commit_multilayer_batch(scfg, r0.gdp_layers, lanes, r0.window_stride, ssm_desc, stream,
                                     r0.ssm_dtype);
}

void commit_gdp_replay_path(const GdpReplayRecord& replay, const std::int32_t* d_accepted_path,
                            std::int32_t kept, cudaStream_t stream) {
    if (replay.gdp_layers <= 0 || kept <= 0) { return; }
    ops::gdp_conv_commit_multilayer_path(replay.gdp_layers, replay.q_width, 4, kept,
                                         replay.window_stride, d_accepted_path, replay.q_in_rec,
                                         replay.d_qc_ptrs, stream);
    ops::gdp_conv_commit_multilayer_path(replay.gdp_layers, replay.k_width, 4, kept,
                                         replay.window_stride, d_accepted_path, replay.k_in_rec,
                                         replay.d_kc_ptrs, stream);
    ops::gdp_conv_commit_multilayer_path(replay.gdp_layers, replay.v_width, 4, kept,
                                         replay.window_stride, d_accepted_path, replay.v_in_rec,
                                         replay.d_vc_ptrs, stream);
    ops::GdpScanConfig scfg;
    scfg.heads       = replay.heads;
    scfg.key_dim     = replay.key_dim;
    scfg.value_dim   = replay.value_dim;
    scfg.householder = replay.householder;
    scfg.q_scale     = 1.0F / std::sqrt(static_cast<float>(replay.key_dim));
    ops::gdp_commit_multilayer_path(scfg, replay.gdp_layers, kept, replay.window_stride,
                                    d_accepted_path, replay.k_norm_rec, replay.v_out_rec,
                                    replay.decay_rec, replay.beta_rec, replay.d_ssm_ptrs, stream,
                                    replay.ssm_dtype);
}

void compact_dsa_tree_kv(const Config& c, SequenceState& state, std::int32_t start_pos,
                         const std::int32_t* d_accepted_path, std::int32_t kept,
                         cudaStream_t stream) {
    if (kept <= 1) { return; }
    ops::DsaCompactTreeTargets targets{};
    std::int32_t dsa_count = 0;
    bool fp8_kv            = false;
    bool fp8_ik            = false;
    for (std::uint32_t layer = 0; layer < c.text.num_hidden_layers; ++layer) {
        if (c.text.layer_types[layer] != MixerKind::Dsa) continue;
        if (dsa_count >= ops::DsaCompactTreeTargets::kMaxLayers) {
            throw std::invalid_argument("nemochonk compact_dsa_tree_kv: too many DSA layers");
        }
        auto& ls               = state.layers[layer];
        fp8_kv                 = (ls.k_cache.dtype == DType::FP8_E4M3FN);
        fp8_ik                 = (ls.ik_cache.dtype == DType::FP8_E4M3FN);
        targets.k_base[dsa_count]   = ls.k_cache.data;
        targets.v_base[dsa_count]   = ls.v_cache.data;
        targets.ik_base[dsa_count]  = ls.ik_cache.data;
        targets.ks_base[dsa_count]  = fp8_kv ? static_cast<float*>(ls.k_scales.data) : nullptr;
        targets.vs_base[dsa_count]  = fp8_kv ? static_cast<float*>(ls.v_scales.data) : nullptr;
        targets.iks_base[dsa_count] = fp8_ik ? static_cast<float*>(ls.ik_scales.data) : nullptr;
        ++dsa_count;
    }
    if (dsa_count == 0) { return; }
    ops::dsa_compact_tree_kv(dsa_count, targets, start_pos,
                             static_cast<std::int32_t>(c.text.attention.head_dim),
                             static_cast<std::int32_t>(c.text.indexer.head_dim), fp8_kv, fp8_ik,
                             d_accepted_path, kept, stream);
}

void mtp_step_batch(const Parameters& p, const Config& c, std::int32_t lanes, const Tensor& tokens,
                    const Tensor& prev_hiddens, Tensor& out_hiddens, Tensor* logits,
                    Tensor* screened_out, WorkspaceArena& arena, DeviceExecutionView execution,
                    SequenceState* const* states, MoeSideStream* moe_side, MtpStepGraph* graph,
                    const ForwardFastPaths& fast, Tensor* screened_top_rows,
                    Tensor* screened_top_logprobs, Tensor* screened_conf,
                    std::int32_t intra_round_reuse_win, MtpSampledDraftArgs* sampled_draft,
                    NemoChonkExpertCache* expert_cache) {
    if (p.has_offloaded_experts && expert_cache == nullptr) {
        throw std::invalid_argument("nemochonk mtp: offloaded experts require an expert cache");
    }
    if (p.has_offloaded_experts) { graph = nullptr; }
    if (!p.mtp.has_value() || p.mtp->layers.empty()) {
        throw std::invalid_argument("nemochonk mtp: MTP parameters are not loaded");
    }
    const auto& t             = c.text;
    const auto& mtp           = *p.mtp;
    const auto& ml            = mtp.layers[0];
    const auto& ac            = t.attention;
    const auto& ix            = t.indexer;
    const cudaStream_t stream = execution.stream;
    const std::int32_t h      = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t qh     = static_cast<std::int32_t>(ac.heads);
    const std::int32_t kd     = static_cast<std::int32_t>(ac.head_dim);
    const std::int32_t id     = static_cast<std::int32_t>(ix.head_dim);
    const std::int32_t vocab  = static_cast<std::int32_t>(t.vocab_size);
    if (lanes <= 0 || lanes > MtpStepGraph::kMaxLanes) {
        throw std::invalid_argument("nemochonk mtp_step_batch: invalid lanes");
    }
    std::array<std::int32_t, MtpStepGraph::kMaxLanes> positions{};
    std::array<LayerDecodeState*, MtpStepGraph::kMaxLanes> mtp_states{};
    std::int32_t max_cap = 0;
    for (std::int32_t b = 0; b < lanes; ++b) {
        positions[b]  = states[b]->mtp_position;
        mtp_states[b] = &states[b]->mtp;
        max_cap       = std::max(max_cap, states[b]->capacity);
        if (positions[b] < 0 || positions[b] >= states[b]->capacity) {
            throw std::invalid_argument("nemochonk mtp_step_batch: position outside capacity");
        }
    }
    const bool use_side  = (moe_side != nullptr && moe_side->enabled && moe_side->stream != nullptr &&
                            moe_side->arena != nullptr);
    const bool use_tiered_mtp = p.output_head_tiered.has_value() && p.output_head_tiered->valid();
    const bool do_screen =
        (screened_out != nullptr && (p.output_head_screen.has_value() || use_tiered_mtp));
    const bool do_screen_top = (screened_top_rows != nullptr && screened_top_logprobs != nullptr &&
                                (p.output_head_screen.has_value() || use_tiered_mtp));
    // MTP-T01: Lossless MTP drafter MoE pruning (gated off under --reproducible).
    static const std::int32_t s_mtp_moe_topk = []() -> std::int32_t {
        const char* s = std::getenv("INFERNIX_MTP_MOE_TOPK");
        if (s == nullptr || s[0] == '\0') { return 6; }
        const int v = std::atoi(s);
        return (v >= 1 && v <= 10) ? v : 6;
    }();
    static const float s_mtp_moe_mass_cap = []() -> float {
        const char* s = std::getenv("INFERNIX_MTP_MOE_MASS_CAP");
        if (s == nullptr || s[0] == '\0') { return 0.28F; }
        const float v = std::strtof(s, nullptr);
        return (v >= 0.0F && v < 0.85F) ? v : 0.28F;
    }();
    // MTP-T05: Priority-ordered shortlist LM head for MTP draft steps (lossless on target).
    static const std::int32_t s_mtp_shortlist_rows = []() -> std::int32_t {
        const char* s = std::getenv("INFERNIX_MTP_DRAFT_SHORTLIST");
        if (s == nullptr || s[0] == '\0') { return 65536; }
        const int v = std::atoi(s);
        return (v >= 0 && v <= 1048576) ? v : 65536;
    }();
    const std::int32_t mtp_eff_topk = fast.screened_lm_head ? s_mtp_moe_topk : 0;
    const float mtp_eff_mass_cap    = fast.screened_lm_head ? s_mtp_moe_mass_cap : -1.0F;
    const std::int32_t mtp_scan_rows =
        (fast.screened_lm_head && use_tiered_mtp) ? s_mtp_shortlist_rows : 0;

    const auto replay_mtp = [&](MtpStepGraph& g) {
        if (cudaGraphLaunch(g.seg_pre, stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk mtp graph: pre segment launch failed");
        }
        dsa_batch_cache_and_attend(c, lanes, 1, mtp_states.data(), positions.data(), g.dsa_record,
                                   g.d_scores, g.d_lens, g.d_idx, *g.dsa_arena, stream,
                                   fast.qsa_prepare_fused, fast.batch_split_attention,
                                   fast.qsa_blk8_pool, /*is_mtp=*/true, nullptr,
                                   intra_round_reuse_win, fast.qsa_hier64_16);
        if (cudaGraphLaunch(g.seg_post, stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk mtp graph: post segment launch failed");
        }
        for (std::int32_t b = 0; b < lanes; ++b) { states[b]->mtp_position += 1; }
    };

    if (graph != nullptr) {
        void* logits_ptr      = logits != nullptr ? logits->data : nullptr;
        void* screened_ptr    = do_screen ? screened_out->data : nullptr;
        void* conf_ptr        = (do_screen && use_tiered_mtp && screened_conf != nullptr)
                                    ? screened_conf->data
                                    : nullptr;
        void* top_rows_ptr        = do_screen_top ? screened_top_rows->data : nullptr;
        void* top_lps_ptr         = do_screen_top ? screened_top_logprobs->data : nullptr;
        const void* s_cfgs_ptr    = sampled_draft != nullptr ? sampled_draft->configs : nullptr;
        void* s_pos_ptr           = sampled_draft != nullptr ? sampled_draft->pos.data : nullptr;
        void* s_tok_ptr           = sampled_draft != nullptr ? sampled_draft->tok_out.data : nullptr;
        void* s_cand_ptr          = sampled_draft != nullptr ? sampled_draft->cand_out.data : nullptr;
        void* s_q_ptr             = sampled_draft != nullptr ? sampled_draft->q_out.data : nullptr;
        void* s_conf_ptr          = sampled_draft != nullptr ? sampled_draft->conf_out.data : nullptr;
        void* s_prior_ptr         = sampled_draft != nullptr ? sampled_draft->prior_drafts.data : nullptr;
        const std::uint32_t s_drw = sampled_draft != nullptr ? sampled_draft->draw : 0U;
        bool match = graph->seg_pre != nullptr && graph->seg_post != nullptr &&
                     graph->params == &p && graph->lanes == lanes &&
                     graph->use_moe_side == use_side && graph->tokens_ptr == tokens.data &&
                     graph->prev_h_ptr == prev_hiddens.data &&
                     graph->out_h_ptr == out_hiddens.data && graph->logits_ptr == logits_ptr &&
                     graph->screened_ptr == screened_ptr &&
                     graph->screened_conf_ptr == conf_ptr &&
                     graph->screened_top_rows == top_rows_ptr &&
                     graph->screened_top_lps == top_lps_ptr &&
                     graph->sampled_cfgs == s_cfgs_ptr && graph->sampled_pos == s_pos_ptr &&
                     graph->sampled_tok_out == s_tok_ptr && graph->sampled_cand == s_cand_ptr &&
                     graph->sampled_q == s_q_ptr && graph->sampled_conf == s_conf_ptr &&
                     graph->sampled_prior == s_prior_ptr && graph->sampled_draw == s_drw;
        if (match) {
            replay_mtp(*graph);
            return;
        }

        graph->reset_segments();
        ensure_mtp_graph_scratch(*graph, c, max_cap, lanes);
        graph->params            = &p;
        graph->lanes             = lanes;
        graph->use_moe_side      = use_side;
        graph->tokens_ptr        = tokens.data;
        graph->prev_h_ptr        = prev_hiddens.data;
        graph->out_h_ptr         = out_hiddens.data;
        graph->logits_ptr        = logits_ptr;
        graph->screened_ptr      = screened_ptr;
        graph->screened_conf_ptr = conf_ptr;
        graph->screened_top_rows = top_rows_ptr;
        graph->screened_top_lps  = top_lps_ptr;
        graph->sampled_cfgs      = s_cfgs_ptr;
        graph->sampled_pos       = s_pos_ptr;
        graph->sampled_tok_out   = s_tok_ptr;
        graph->sampled_cand      = s_cand_ptr;
        graph->sampled_q         = s_q_ptr;
        graph->sampled_conf      = s_conf_ptr;
        graph->sampled_prior     = s_prior_ptr;
        graph->sampled_draw      = s_drw;

        WorkspaceArena& ga = *graph->graph_arena;
        auto gscope        = ga.scope();
        begin_segment(stream);
        bool capturing = true;
        try {
            Tensor cat_in = alloc_bf16(ga, 2 * h, lanes);
            if (p.token_embedding.qtype == QType::BF16 && (h & 7) == 0 && h <= 4096) {
                Tensor emb_table(const_cast<void*>(p.token_embedding.qdata), DType::BF16,
                                 {h, vocab});
                ops::mtp_embed_dual_rmsnorm_concat(tokens, emb_table, prev_hiddens,
                                                   mtp.embedding_norm, mtp.hidden_norm,
                                                   t.rms_norm_eps, cat_in, stream);
            } else {
                Tensor emb = alloc_bf16(ga, h, lanes);
                ops::embedding(tokens, p.token_embedding, emb, stream);
                if (lanes == 1) {
                    Tensor emb_norm(cat_in.data, DType::BF16, {h, 1});
                    Tensor hid_norm(static_cast<std::uint8_t*>(cat_in.data) +
                                        static_cast<std::size_t>(h) * 2,
                                    DType::BF16, {h, 1});
                    ops::rmsnorm(emb, mtp.embedding_norm, t.rms_norm_eps, false, emb_norm, stream);
                    ops::rmsnorm(prev_hiddens, mtp.hidden_norm, t.rms_norm_eps, false, hid_norm,
                                 stream);
                } else {
                    Tensor emb_norm = alloc_bf16(ga, h, lanes);
                    Tensor hid_norm = alloc_bf16(ga, h, lanes);
                    ops::rmsnorm(emb, mtp.embedding_norm, t.rms_norm_eps, false, emb_norm, stream);
                    ops::rmsnorm(prev_hiddens, mtp.hidden_norm, t.rms_norm_eps, false, hid_norm,
                                 stream);
                    const std::size_t row_bytes = static_cast<std::size_t>(h) * 2;
                    const std::size_t pitch     = row_bytes * 2;
                    if (cudaMemcpy2DAsync(cat_in.data, pitch, emb_norm.data, row_bytes, row_bytes,
                                          static_cast<std::size_t>(lanes), cudaMemcpyDeviceToDevice,
                                          stream) != cudaSuccess ||
                        cudaMemcpy2DAsync(static_cast<std::uint8_t*>(cat_in.data) + row_bytes,
                                          pitch, hid_norm.data, row_bytes, row_bytes,
                                          static_cast<std::size_t>(lanes), cudaMemcpyDeviceToDevice,
                                          stream) != cudaSuccess) {
                        throw std::runtime_error("nemochonk mtp graph: concat copy failed");
                    }
                }
            }
            Tensor x        = alloc_bf16(ga, h, lanes);
            project_into(mtp.input_projection, cat_in, x, ga, stream, fast);
            Tensor attn_in  = alloc_bf16(ga, h, lanes);
            Tensor shortcut = alloc_bf16(ga, h, lanes);
            ops::rmsnorm_dual(x, ml.attention_norm, ml.moe.shortcut_norm, t.rms_norm_eps, attn_in,
                              shortcut, stream);

            Tensor q = alloc_bf16(ga, ml.attention.wq.weight.n, lanes);
            Tensor k = alloc_bf16(ga, ml.attention.wk.weight.n, lanes);
            Tensor v = alloc_bf16(ga, ml.attention.wv.weight.n, lanes);
            const std::array<const Weight*, 3> dsa_ws{&ml.attention.wq.weight,
                                                      &ml.attention.wk.weight,
                                                      &ml.attention.wv.weight};
            const std::array<Tensor*, 3> dsa_os{&q, &k, &v};
            ops::linear_multi_nvfp4(attn_in, dsa_ws, dsa_os, ml.attention.wq.policy, ga, stream,
                                    lanes >= 16 ? (fast.dense_routes | fast.prefill_routes)
                                                : fast.dense_routes);
            Tensor qn = alloc_bf16(ga, h, lanes);
            ops::layer_norm(attn_in, ml.indexer.q_input_norm, ml.indexer.q_input_norm_bias,
                            ix.norm_eps, qn, stream);
            Tensor iq     = project(ml.indexer.wq_b, qn, lanes, ga, stream, fast);
            Tensor ik_raw = alloc_bf16(ga, ml.indexer.wk.weight.n, lanes);
            Tensor iw     = alloc_bf16(ga, ml.indexer.weights_proj.weight.n, lanes);
            ops::linear_pair_bf16(attn_in, ml.indexer.wk.weight, ik_raw,
                                  ml.indexer.weights_proj.weight, iw, stream);
            Tensor ik;
            if (fast.qsa_prepare_fused) {
                ik = ik_raw;
            } else {
                ik = alloc_bf16(ga, id, lanes);
                ops::layer_norm(ik_raw, ml.indexer.k_norm, ml.indexer.k_norm_bias, ix.norm_eps, ik,
                                stream);
            }
            Tensor attn   = alloc_bf16(ga, qh * kd, lanes);

            graph->seg_pre    = end_segment(stream);
            capturing         = false;
            graph->dsa_record = DecodeGraph::DsaRecord{
                0, q, k, v, iq, ik, iw, attn,
                fast.qsa_prepare_fused ? ml.indexer.k_norm : Tensor{},
                fast.qsa_prepare_fused ? ml.indexer.k_norm_bias : Tensor{}, ix.norm_eps};

            begin_segment(stream);
            capturing         = true;
            Tensor routed_out = alloc_bf16(ga, h, lanes);
            if (use_side) {
                moe_fork_side(c, ml.moe, shortcut, routed_out, stream, *moe_side, false, 0xFFU,
                              fast, true, lanes, 0ULL, mtp_eff_topk, mtp_eff_mass_cap);
            }
            Tensor attn_out = alloc_bf16(ga, h, lanes);
            project_into(ml.attention.wo, attn, attn_out, ga, stream, fast);
            ops::residual_add(x, attn_out, stream);
            Tensor ffn_in  = alloc_bf16(ga, h, lanes);
            ops::rmsnorm(attn_out, ml.ffn_norm, t.rms_norm_eps, false, ffn_in, stream);
            Tensor ffn_out = alloc_bf16(ga, h, lanes);
            if (use_side) {
                moe_shared_into(c, ml.moe, ffn_in, ffn_out, ga, stream, fast);
                moe_join_side(stream, *moe_side);
                ops::residual_add(routed_out, ffn_out, stream);
            } else {
                moe_routed_into(c, ml.moe, shortcut, routed_out, ga, stream, false, 0xFFU, fast,
                                true, lanes, 0ULL, mtp_eff_topk, mtp_eff_mass_cap);
                moe_shared_into(c, ml.moe, ffn_in, ffn_out, ga, stream, fast);
                ops::residual_add(routed_out, ffn_out, stream);
            }
            ops::residual_add(attn_out, ffn_out, stream);
            ops::rmsnorm(ffn_out, mtp.final_norm, t.rms_norm_eps, false, out_hiddens, stream);
            if (logits != nullptr) { project_into(p.output_head, out_hiddens, *logits, ga, stream); }
            if (do_screen) {
                if (use_tiered_mtp) {
                    ops::tiered_lm_head_argmax(out_hiddens, Tensor{}, p.output_head.weight,
                                               *p.output_head_tiered, *screened_out, ga, stream,
                                               screened_conf, mtp_scan_rows);
                } else {
                    ops::screened_head_argmax_fp8(out_hiddens, p.output_head.weight,
                                                  *p.output_head_screen, vocab,
                                                  ops::ScreenedHeadPolicy{}, *screened_out, ga,
                                                  stream);
                }
            }
            if (do_screen_top) {
                if (use_tiered_mtp) {
                    ops::tiered_lm_head_top_logprobs(out_hiddens, Tensor{}, p.output_head.weight,
                                                     *p.output_head_tiered, *screened_top_rows,
                                                     *screened_top_logprobs, ga, stream,
                                                     mtp_scan_rows);
                } else {
                    ops::screened_head_top_fp8(out_hiddens, p.output_head.weight,
                                               *p.output_head_screen, vocab,
                                               ops::ScreenedHeadPolicy{}, *screened_top_rows,
                                               *screened_top_logprobs, ga, stream);
                }
                if (sampled_draft != nullptr) {
                    ops::speculative_sample_sparse_drafts(
                        *screened_top_rows, *screened_top_logprobs, nullptr, sampled_draft->configs,
                        sampled_draft->pos, sampled_draft->draw, sampled_draft->tok_out,
                        sampled_draft->cand_out, sampled_draft->q_out, sampled_draft->conf_out,
                        stream, sampled_draft->prior_drafts);
                }
            }
            graph->seg_post = end_segment(stream);
            capturing       = false;
        } catch (...) {
            if (capturing) {
                cudaGraph_t discarded = nullptr;
                (void)cudaStreamEndCapture(stream, &discarded);
                if (discarded != nullptr) { (void)cudaGraphDestroy(discarded); }
            }
            graph->reset_segments();
            throw;
        }
        replay_mtp(*graph);
        return;
    }

    // Eager fallback.
    auto scope    = arena.scope();
    Tensor cat_in = alloc_bf16(arena, 2 * h, lanes);
    if (p.token_embedding.qtype == QType::BF16 && (h & 7) == 0 && h <= 4096) {
        Tensor emb_table(const_cast<void*>(p.token_embedding.qdata), DType::BF16, {h, vocab});
        ops::mtp_embed_dual_rmsnorm_concat(tokens, emb_table, prev_hiddens, mtp.embedding_norm,
                                           mtp.hidden_norm, t.rms_norm_eps, cat_in, stream);
    } else {
        Tensor emb = alloc_bf16(arena, h, lanes);
        ops::embedding(tokens, p.token_embedding, emb, stream);
        if (lanes == 1) {
            Tensor emb_norm(cat_in.data, DType::BF16, {h, 1});
            Tensor hid_norm(static_cast<std::uint8_t*>(cat_in.data) +
                                static_cast<std::size_t>(h) * 2,
                            DType::BF16, {h, 1});
            ops::rmsnorm(emb, mtp.embedding_norm, t.rms_norm_eps, false, emb_norm, stream);
            ops::rmsnorm(prev_hiddens, mtp.hidden_norm, t.rms_norm_eps, false, hid_norm, stream);
        } else {
            Tensor emb_norm = alloc_bf16(arena, h, lanes);
            Tensor hid_norm = alloc_bf16(arena, h, lanes);
            ops::rmsnorm(emb, mtp.embedding_norm, t.rms_norm_eps, false, emb_norm, stream);
            ops::rmsnorm(prev_hiddens, mtp.hidden_norm, t.rms_norm_eps, false, hid_norm, stream);
            const std::size_t row_bytes = static_cast<std::size_t>(h) * 2;
            const std::size_t pitch     = row_bytes * 2;
            if (cudaMemcpy2DAsync(cat_in.data, pitch, emb_norm.data, row_bytes, row_bytes,
                                  static_cast<std::size_t>(lanes), cudaMemcpyDeviceToDevice,
                                  stream) != cudaSuccess ||
                cudaMemcpy2DAsync(static_cast<std::uint8_t*>(cat_in.data) + row_bytes, pitch,
                                  hid_norm.data, row_bytes, row_bytes,
                                  static_cast<std::size_t>(lanes), cudaMemcpyDeviceToDevice,
                                  stream) != cudaSuccess) {
                throw std::runtime_error("nemochonk mtp_step_batch: concat copy failed");
            }
        }
    }
    Tensor x          = alloc_bf16(arena, h, lanes);
    project_into(mtp.input_projection, cat_in, x, arena, stream, fast);
    Tensor attn_in    = alloc_bf16(arena, h, lanes);
    Tensor shortcut   = alloc_bf16(arena, h, lanes);
    ops::rmsnorm_dual(x, ml.attention_norm, ml.moe.shortcut_norm, t.rms_norm_eps, attn_in, shortcut,
                      stream);
    Tensor routed_out = alloc_bf16(arena, h, lanes);
    if (use_side) {
        moe_fork_side(c, ml.moe, shortcut, routed_out, stream, *moe_side, false, 0xFFU, fast, true,
                      lanes, 0ULL, mtp_eff_topk, mtp_eff_mass_cap, expert_cache);
    }

    Tensor q = alloc_bf16(arena, ml.attention.wq.weight.n, lanes);
    Tensor k = alloc_bf16(arena, ml.attention.wk.weight.n, lanes);
    Tensor v = alloc_bf16(arena, ml.attention.wv.weight.n, lanes);
    const std::array<const Weight*, 3> dsa_ws{&ml.attention.wq.weight, &ml.attention.wk.weight,
                                              &ml.attention.wv.weight};
    const std::array<Tensor*, 3> dsa_os{&q, &k, &v};
    ops::linear_multi_nvfp4(attn_in, dsa_ws, dsa_os, ml.attention.wq.policy, arena, stream,
                            lanes >= 16 ? (fast.dense_routes | fast.prefill_routes)
                                        : fast.dense_routes);
    Tensor qn = alloc_bf16(arena, h, lanes);
    ops::layer_norm(attn_in, ml.indexer.q_input_norm, ml.indexer.q_input_norm_bias, ix.norm_eps, qn, stream);
    Tensor iq     = project(ml.indexer.wq_b, qn, lanes, arena, stream, fast);
    Tensor ik_raw = alloc_bf16(arena, ml.indexer.wk.weight.n, lanes);
    Tensor iw     = alloc_bf16(arena, ml.indexer.weights_proj.weight.n, lanes);
    ops::linear_pair_bf16(attn_in, ml.indexer.wk.weight, ik_raw, ml.indexer.weights_proj.weight,
                          iw, stream);
    Tensor ik;
    if (fast.qsa_prepare_fused) {
        ik = ik_raw;
    } else {
        ik = alloc_bf16(arena, id, lanes);
        ops::layer_norm(ik_raw, ml.indexer.k_norm, ml.indexer.k_norm_bias, ix.norm_eps, ik, stream);
    }
    Tensor attn   = alloc_bf16(arena, qh * kd, lanes);
    Tensor d_sc   = arena.alloc(DType::FP32, {max_cap, lanes});
    Tensor d_ln   = arena.alloc(DType::I32, {lanes});
    Tensor d_ix   = arena.alloc(DType::I32, {static_cast<std::int32_t>(ix.top_k), lanes});
    DecodeGraph::DsaRecord rec{
        0, q, k, v, iq, ik, iw, attn,
        fast.qsa_prepare_fused ? ml.indexer.k_norm : Tensor{},
        fast.qsa_prepare_fused ? ml.indexer.k_norm_bias : Tensor{}, ix.norm_eps};
    dsa_batch_cache_and_attend(c, lanes, 1, mtp_states.data(), positions.data(), rec,
                               static_cast<float*>(d_sc.data),
                               static_cast<std::int32_t*>(d_ln.data),
                               static_cast<std::int32_t*>(d_ix.data), arena, stream,
                               fast.qsa_prepare_fused, fast.batch_split_attention,
                               fast.qsa_blk8_pool, /*is_mtp=*/true, nullptr, intra_round_reuse_win,
                               fast.qsa_hier64_16);
    Tensor attn_out = alloc_bf16(arena, h, lanes);
    project_into(ml.attention.wo, attn, attn_out, arena, stream, fast);
    ops::residual_add(x, attn_out, stream);
    Tensor ffn_in  = alloc_bf16(arena, h, lanes);
    ops::rmsnorm(attn_out, ml.ffn_norm, t.rms_norm_eps, false, ffn_in, stream);
    Tensor ffn_out = alloc_bf16(arena, h, lanes);
    if (use_side) {
        moe_shared_into(c, ml.moe, ffn_in, ffn_out, arena, stream, fast);
        moe_join_side(stream, *moe_side);
        ops::residual_add(routed_out, ffn_out, stream);
    } else {
        moe_routed_into(c, ml.moe, shortcut, routed_out, arena, stream, false, 0xFFU, fast, true,
                        lanes, 0ULL, mtp_eff_topk, mtp_eff_mass_cap, expert_cache);
        moe_shared_into(c, ml.moe, ffn_in, ffn_out, arena, stream, fast);
        ops::residual_add(routed_out, ffn_out, stream);
    }
    ops::residual_add(attn_out, ffn_out, stream);
    ops::rmsnorm(ffn_out, mtp.final_norm, t.rms_norm_eps, false, out_hiddens, stream);
    if (logits != nullptr) { project_into(p.output_head, out_hiddens, *logits, arena, stream); }
    if (do_screen) {
        if (use_tiered_mtp) {
            ops::tiered_lm_head_argmax(out_hiddens, Tensor{}, p.output_head.weight,
                                       *p.output_head_tiered, *screened_out, arena, stream,
                                       screened_conf, mtp_scan_rows);
        } else {
            ops::screened_head_argmax_fp8(out_hiddens, p.output_head.weight, *p.output_head_screen,
                                          vocab, ops::ScreenedHeadPolicy{}, *screened_out, arena,
                                          stream);
        }
    }
    if (do_screen_top) {
        if (use_tiered_mtp) {
            ops::tiered_lm_head_top_logprobs(out_hiddens, Tensor{}, p.output_head.weight,
                                             *p.output_head_tiered, *screened_top_rows,
                                             *screened_top_logprobs, arena, stream, mtp_scan_rows);
        } else {
            ops::screened_head_top_fp8(out_hiddens, p.output_head.weight, *p.output_head_screen,
                                       vocab, ops::ScreenedHeadPolicy{}, *screened_top_rows,
                                       *screened_top_logprobs, arena, stream);
        }
        if (sampled_draft != nullptr) {
            ops::speculative_sample_sparse_drafts(
                *screened_top_rows, *screened_top_logprobs, nullptr, sampled_draft->configs,
                sampled_draft->pos, sampled_draft->draw, sampled_draft->tok_out,
                sampled_draft->cand_out, sampled_draft->q_out, sampled_draft->conf_out, stream,
                sampled_draft->prior_drafts);
        }
    }
    for (std::int32_t b = 0; b < lanes; ++b) { states[b]->mtp_position += 1; }
}

void mtp_step(const Parameters& p, const Config& c, const Tensor& token, const Tensor& prev_hidden,
              Tensor& out_hidden, Tensor* logits, WorkspaceArena& arena,
              DeviceExecutionView execution, SequenceState& state, const ForwardFastPaths& fast,
              NemoChonkExpertCache* expert_cache) {
    SequenceState* st_ptr = &state;
    mtp_step_batch(p, c, 1, token, prev_hidden, out_hidden, logits, nullptr, arena, execution,
                   &st_ptr, nullptr, nullptr, fast, nullptr, nullptr, nullptr, 0, nullptr,
                   expert_cache);
}

void mtp_append_history(const Parameters& p, const Config& c, const Tensor& next_tokens,
                        const Tensor& prev_hiddens, WorkspaceArena& arena,
                        DeviceExecutionView execution, SequenceState& state,
                        std::int32_t start_pos, const ForwardFastPaths& fast,
                        const VisionOverlay* vision) {
    if (!p.mtp.has_value() || p.mtp->layers.empty()) { return; }
    const std::int32_t tokens = next_tokens.ne[0];
    if (tokens <= 0) { return; }
    const auto& t             = c.text;
    const auto& mtp           = *p.mtp;
    const auto& ml            = mtp.layers[0];
    const auto& ix            = t.indexer;
    const cudaStream_t stream = execution.stream;
    const std::int32_t h      = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t id     = static_cast<std::int32_t>(ix.head_dim);
    const std::int32_t cap    = state.mtp.k_cache.ne[1];
    if (start_pos < 0 || start_pos + tokens > cap) {
        throw std::invalid_argument("nemochonk mtp_append_history: position outside state capacity");
    }
    if (next_tokens.dtype != DType::I32 || prev_hiddens.dtype != DType::BF16 ||
        prev_hiddens.ne[0] != h || prev_hiddens.ne[1] != tokens) {
        throw std::invalid_argument("nemochonk mtp_append_history: invalid tensor shapes or dtypes");
    }
    auto scope    = arena.scope();
    Tensor cat_in = alloc_bf16(arena, 2 * h, tokens);
    const bool has_vision = (vision != nullptr && vision->indices.ne[0] > 0);
    if (!has_vision && p.token_embedding.qtype == QType::BF16 && (h & 7) == 0 && h <= 4096) {
        Tensor emb_table(const_cast<void*>(p.token_embedding.qdata), DType::BF16,
                         {h, static_cast<std::int32_t>(t.vocab_size)});
        ops::mtp_embed_dual_rmsnorm_concat(next_tokens, emb_table, prev_hiddens, mtp.embedding_norm,
                                           mtp.hidden_norm, t.rms_norm_eps, cat_in, stream);
    } else {
        Tensor emb = alloc_bf16(arena, h, tokens);
        ops::embedding(next_tokens, p.token_embedding, emb, stream);
        if (has_vision) { ops::scatter(vision->embeddings, vision->indices, emb, stream); }

        Tensor emb_norm = alloc_bf16(arena, h, tokens);
        Tensor hid_norm = alloc_bf16(arena, h, tokens);
        ops::rmsnorm(emb, mtp.embedding_norm, t.rms_norm_eps, false, emb_norm, stream);
        ops::rmsnorm(prev_hiddens, mtp.hidden_norm, t.rms_norm_eps, false, hid_norm, stream);

        const std::size_t row_bytes = static_cast<std::size_t>(h) * 2;
        const std::size_t pitch     = row_bytes * 2;
        if (cudaMemcpy2DAsync(cat_in.data, pitch, emb_norm.data, row_bytes, row_bytes,
                              static_cast<std::size_t>(tokens), cudaMemcpyDeviceToDevice,
                              stream) != cudaSuccess ||
            cudaMemcpy2DAsync(static_cast<std::uint8_t*>(cat_in.data) + row_bytes, pitch,
                              hid_norm.data, row_bytes, row_bytes,
                              static_cast<std::size_t>(tokens), cudaMemcpyDeviceToDevice,
                              stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk mtp_append_history: concat copy failed");
        }
    }

    Tensor x = alloc_bf16(arena, h, tokens);
    project_into(mtp.input_projection, cat_in, x, arena, stream, fast);
    Tensor attn_in = alloc_bf16(arena, h, tokens);
    ops::rmsnorm(x, ml.attention_norm, t.rms_norm_eps, false, attn_in, stream);

    Tensor k = project(ml.attention.wk, attn_in, tokens, arena, stream, fast);
    Tensor v = project(ml.attention.wv, attn_in, tokens, arena, stream, fast);
    Tensor ik_raw = project(ml.indexer.wk, attn_in, tokens, arena, stream, fast);
    if (fast.qsa_prepare_fused) {
        Tensor k_dst  = state.mtp.k_cache.slice(1, start_pos, tokens);
        Tensor v_dst  = state.mtp.v_cache.slice(1, start_pos, tokens);
        Tensor ik_dst = state.mtp.ik_cache.slice(1, start_pos, tokens);
        const bool fp8_kv = (state.mtp.k_cache.dtype == DType::FP8_E4M3FN);
        const bool fp8_ik = (state.mtp.ik_cache.dtype == DType::FP8_E4M3FN);
        Tensor ks_dst  = fp8_kv ? state.mtp.k_scales.slice(0, start_pos, tokens) : Tensor{};
        Tensor vs_dst  = fp8_kv ? state.mtp.v_scales.slice(0, start_pos, tokens) : Tensor{};
        Tensor iks_dst = fp8_ik ? state.mtp.ik_scales.slice(0, start_pos, tokens) : Tensor{};
        ops::dsa_append_kvi_fused(k, v, ik_raw, &ml.indexer.k_norm, &ml.indexer.k_norm_bias,
                                  ix.norm_eps, k_dst, v_dst, ik_dst, fp8_kv ? &ks_dst : nullptr,
                                  fp8_kv ? &vs_dst : nullptr, fp8_ik ? &iks_dst : nullptr, stream);
    } else {
        Tensor ik = alloc_bf16(arena, id, tokens);
        ops::layer_norm(ik_raw, ml.indexer.k_norm, ml.indexer.k_norm_bias, ix.norm_eps, ik, stream);
        append_dsa_cache(k, state.mtp.k_cache, state.mtp.k_scales, start_pos, tokens, stream,
                         "mtp k cache");
        append_dsa_cache(v, state.mtp.v_cache, state.mtp.v_scales, start_pos, tokens, stream,
                         "mtp v cache");
        append_dsa_cache(ik, state.mtp.ik_cache, state.mtp.ik_scales, start_pos, tokens, stream,
                         "mtp ik cache");
    }
}

void mtp_append_history_batch(const Parameters& p, const Config& c, std::int32_t lanes,
                              const Tensor& next_tokens, const Tensor& prev_hiddens,
                              WorkspaceArena& arena, DeviceExecutionView execution,
                              SequenceState* const* states, const std::int32_t* start_positions,
                              const std::int32_t* counts, const ForwardFastPaths& fast) {
    if (!p.mtp.has_value() || p.mtp->layers.empty() || lanes <= 0) { return; }
    const std::int32_t tokens = next_tokens.ne[0];
    if (tokens <= 0) { return; }
    if (lanes == 1) {
        mtp_append_history(p, c, next_tokens, prev_hiddens, arena, execution, *states[0],
                           start_positions[0], fast);
        return;
    }
    const auto& t             = c.text;
    const auto& mtp           = *p.mtp;
    const auto& ml            = mtp.layers[0];
    const auto& ix            = t.indexer;
    const cudaStream_t stream = execution.stream;
    const std::int32_t h      = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t id     = static_cast<std::int32_t>(ix.head_dim);
    if (next_tokens.dtype != DType::I32 || prev_hiddens.dtype != DType::BF16 ||
        prev_hiddens.ne[0] != h || prev_hiddens.ne[1] != tokens) {
        throw std::invalid_argument("nemochonk mtp_append_history_batch: invalid shapes or dtypes");
    }
    auto scope    = arena.scope();
    Tensor cat_in = alloc_bf16(arena, 2 * h, tokens);
    if (p.token_embedding.qtype == QType::BF16 && (h & 7) == 0 && h <= 4096) {
        Tensor emb_table(const_cast<void*>(p.token_embedding.qdata), DType::BF16,
                         {h, static_cast<std::int32_t>(t.vocab_size)});
        ops::mtp_embed_dual_rmsnorm_concat(next_tokens, emb_table, prev_hiddens, mtp.embedding_norm,
                                           mtp.hidden_norm, t.rms_norm_eps, cat_in, stream);
    } else {
        Tensor emb      = alloc_bf16(arena, h, tokens);
        Tensor emb_norm = alloc_bf16(arena, h, tokens);
        Tensor hid_norm = alloc_bf16(arena, h, tokens);
        ops::embedding(next_tokens, p.token_embedding, emb, stream);
        ops::rmsnorm(emb, mtp.embedding_norm, t.rms_norm_eps, false, emb_norm, stream);
        ops::rmsnorm(prev_hiddens, mtp.hidden_norm, t.rms_norm_eps, false, hid_norm, stream);
        const std::size_t row_bytes = static_cast<std::size_t>(h) * 2;
        const std::size_t pitch     = row_bytes * 2;
        if (cudaMemcpy2DAsync(cat_in.data, pitch, emb_norm.data, row_bytes, row_bytes,
                              static_cast<std::size_t>(tokens), cudaMemcpyDeviceToDevice,
                              stream) != cudaSuccess ||
            cudaMemcpy2DAsync(static_cast<std::uint8_t*>(cat_in.data) + row_bytes, pitch,
                              hid_norm.data, row_bytes, row_bytes,
                              static_cast<std::size_t>(tokens), cudaMemcpyDeviceToDevice,
                              stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk mtp_append_history_batch: concat copy failed");
        }
    }

    Tensor x       = alloc_bf16(arena, h, tokens);
    project_into(mtp.input_projection, cat_in, x, arena, stream, fast);
    Tensor attn_in = alloc_bf16(arena, h, tokens);
    ops::rmsnorm(x, ml.attention_norm, t.rms_norm_eps, false, attn_in, stream);

    Tensor k      = project(ml.attention.wk, attn_in, tokens, arena, stream, fast);
    Tensor v      = project(ml.attention.wv, attn_in, tokens, arena, stream, fast);
    Tensor ik_raw = project(ml.indexer.wk, attn_in, tokens, arena, stream, fast);

    std::int32_t col_off = 0;
    for (std::int32_t b = 0; b < lanes; ++b) {
        const std::int32_t cnt = counts[b];
        if (cnt <= 0) { continue; }
        SequenceState& st         = *states[b];
        const std::int32_t pos    = start_positions[b];
        const std::int32_t cap    = st.mtp.k_cache.ne[1];
        if (pos < 0 || pos + cnt > cap) {
            throw std::invalid_argument("nemochonk mtp_append_history_batch: cache overflow");
        }
        Tensor k_s  = k.slice(1, col_off, cnt);
        Tensor v_s  = v.slice(1, col_off, cnt);
        Tensor ik_s = ik_raw.slice(1, col_off, cnt);
        if (fast.qsa_prepare_fused) {
            Tensor k_dst      = st.mtp.k_cache.slice(1, pos, cnt);
            Tensor v_dst      = st.mtp.v_cache.slice(1, pos, cnt);
            Tensor ik_dst     = st.mtp.ik_cache.slice(1, pos, cnt);
            const bool fp8_kv = (st.mtp.k_cache.dtype == DType::FP8_E4M3FN);
            const bool fp8_ik = (st.mtp.ik_cache.dtype == DType::FP8_E4M3FN);
            Tensor ks_dst     = fp8_kv ? st.mtp.k_scales.slice(0, pos, cnt) : Tensor{};
            Tensor vs_dst     = fp8_kv ? st.mtp.v_scales.slice(0, pos, cnt) : Tensor{};
            Tensor iks_dst    = fp8_ik ? st.mtp.ik_scales.slice(0, pos, cnt) : Tensor{};
            ops::dsa_append_kvi_fused(k_s, v_s, ik_s, &ml.indexer.k_norm, &ml.indexer.k_norm_bias,
                                      ix.norm_eps, k_dst, v_dst, ik_dst,
                                      fp8_kv ? &ks_dst : nullptr, fp8_kv ? &vs_dst : nullptr,
                                      fp8_ik ? &iks_dst : nullptr, stream);
        } else {
            Tensor ik = alloc_bf16(arena, id, cnt);
            ops::layer_norm(ik_s, ml.indexer.k_norm, ml.indexer.k_norm_bias, ix.norm_eps, ik,
                            stream);
            append_dsa_cache(k_s, st.mtp.k_cache, st.mtp.k_scales, pos, cnt, stream, "mtp k cache");
            append_dsa_cache(v_s, st.mtp.v_cache, st.mtp.v_scales, pos, cnt, stream, "mtp v cache");
            append_dsa_cache(ik, st.mtp.ik_cache, st.mtp.ik_scales, pos, cnt, stream,
                             "mtp ik cache");
        }
        col_off += cnt;
    }
}

void decode_forward(const Parameters& p, const Config& c, std::int32_t token, Tensor& hidden,
                    Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                    SequenceState& state, DecodeGraph* graph, NemoChonkExpertCache* expert_cache) {
    const auto& t                    = c.text;
    const cudaStream_t stream        = execution.stream;
    const std::int32_t hidden_size   = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t streams_count = static_cast<std::int32_t>(t.residual.streams);
    const std::int32_t layers        = static_cast<std::int32_t>(t.num_hidden_layers);
    if (state.position < 0 || state.position >= state.capacity) {
        throw std::invalid_argument("nemochonk decode: position outside the state capacity");
    }
    if (state.layers.size() != t.num_hidden_layers) {
        throw std::invalid_argument("nemochonk decode: the decode state does not match the layer plan");
    }
    if (hidden.ne[0] != hidden_size || hidden.ne[1] != 1 || hidden.dtype != DType::BF16 ||
        !hidden.is_contiguous()) {
        throw std::invalid_argument("nemochonk decode: hidden must be contiguous BF16 [H, 1]");
    }
    if (p.has_offloaded_experts) { graph = nullptr; }
    if (graph != nullptr) {
        void* state_key  = state_key_of(state);
        void* logits_ptr = logits != nullptr ? logits->data : nullptr;
        const bool match = !graph->segments.empty() && graph->params == &p &&
                           graph->state_base == state_key && graph->hidden == hidden.data &&
                           graph->logits == logits_ptr;
        if (match) {
            const std::int32_t host_token = token;
            if (cudaMemcpyAsync(graph->d_token, &host_token, sizeof(std::int32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                throw std::runtime_error("nemochonk decode graph: token upload failed");
            }
            const std::size_t dsa_count = graph->dsa_records.size();
            for (std::size_t s = 0; s < dsa_count; ++s) {
                if (cudaGraphLaunch(graph->segments[s], stream) != cudaSuccess) {
                    throw std::runtime_error("nemochonk decode graph: segment launch failed");
                }
                const auto& rec        = graph->dsa_records[s];
                LayerDecodeState* lptr = &state.layers[static_cast<std::size_t>(rec.layer)];
                const std::int32_t pos = state.position;
                dsa_batch_cache_and_attend(c, 1, 1, &lptr, &pos, rec, graph->d_scores,
                                           graph->d_lens, graph->d_idx, *graph->dsa_arena, stream);
            }
            if (cudaGraphLaunch(graph->segments[dsa_count], stream) != cudaSuccess) {
                throw std::runtime_error("nemochonk decode graph: final segment launch failed");
            }
            state.position += 1;
            return;
        }
        for (cudaGraphExec_t exec : graph->segments) {
            if (exec != nullptr) { (void)cudaGraphExecDestroy(exec); }
        }
        graph->segments.clear();
        graph->dsa_records.clear();
        if (!graph->dsa_arena) { graph->dsa_arena = std::make_unique<DeviceArena>(4ULL << 20); }
        if (graph->d_token == nullptr) {
            if (cudaMalloc(&graph->d_token, sizeof(std::int32_t)) != cudaSuccess ||
                cudaMalloc(&graph->d_scores,
                           static_cast<std::size_t>(state.capacity) * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&graph->d_lens, sizeof(std::int32_t)) != cudaSuccess ||
                cudaMalloc(&graph->d_idx,
                           static_cast<std::size_t>(t.indexer.top_k) * sizeof(std::int32_t)) !=
                    cudaSuccess) {
                throw std::runtime_error("nemochonk decode graph: scratch allocation failed");
            }
        }
        graph->params     = &p;
        graph->state_base = state_key;
        graph->hidden     = hidden.data;
        graph->logits     = logits_ptr;

        const std::int32_t host_token = token;
        if (cudaMemcpyAsync(graph->d_token, &host_token, sizeof(std::int32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk decode graph: token upload failed");
        }
        auto scope = arena.scope();
        Tensor ids(graph->d_token, DType::I32, {1});
        begin_segment(stream);
        bool capturing = true;
        try {
            Tensor streams_a = alloc_bf16(arena, hidden_size, streams_count, 1);
            Tensor attn_in   = alloc_bf16(arena, hidden_size, 1);
            Tensor shortcut  = alloc_bf16(arena, hidden_size, 1);
            Tensor mixer     = alloc_bf16(arena, hidden_size, 1);
            Tensor ffn_in    = alloc_bf16(arena, hidden_size, 1);
            Tensor update    = alloc_bf16(arena, hidden_size, 1);
            {
                auto escope       = arena.scope();
                Tensor emb        = alloc_bf16(arena, hidden_size, 1);
                ops::embedding(ids, p.token_embedding, emb, stream);
                const auto& l0    = p.layers[0];
                const Tensor* rd2 = l0.is_moe ? &l0.moe.shortcut_reader : nullptr;
                const Tensor* w2  = l0.is_moe ? &l0.moe.shortcut_norm : nullptr;
                Tensor* out2      = l0.is_moe ? &shortcut : nullptr;
                ops::wide_residual_expand_read2(emb, l0.attention_connection.read,
                                                l0.attention_norm, rd2, w2, t.rms_norm_eps,
                                                streams_count, streams_a, attn_in, out2, stream);
            }
            for (std::int32_t layer = 0; layer < layers; ++layer) {
                auto lscope       = arena.scope();
                const auto& lp    = p.layers[static_cast<std::size_t>(layer)];
                auto* layer_state = &state.layers[static_cast<std::size_t>(layer)];
                if (lp.is_gdp) {
                    gdp_attention(c, lp.gdp, attn_in, mixer, arena, execution, layer_state);
                } else {
                    const auto& ac        = t.attention;
                    const auto& ix        = t.indexer;
                    const std::int32_t qh = static_cast<std::int32_t>(ac.heads);
                    const std::int32_t kd = static_cast<std::int32_t>(ac.head_dim);
                    const std::int32_t id = static_cast<std::int32_t>(ix.head_dim);
                    Tensor q              = project(lp.dsa.wq, attn_in, 1, arena, stream);
                    Tensor k              = project(lp.dsa.wk, attn_in, 1, arena, stream);
                    Tensor v              = project(lp.dsa.wv, attn_in, 1, arena, stream);
                    Tensor qn             = alloc_bf16(arena, hidden_size, 1);
                    ops::layer_norm(attn_in, lp.indexer.q_input_norm, lp.indexer.q_input_norm_bias,
                                    ix.norm_eps, qn, stream);
                    Tensor iq     = project(lp.indexer.wq_b, qn, 1, arena, stream);
                    Tensor ik_raw = project(lp.indexer.wk, attn_in, 1, arena, stream);
                    Tensor iw     = project(lp.indexer.weights_proj, attn_in, 1, arena, stream);
                    Tensor ik     = alloc_bf16(arena, id, 1);
                    ops::layer_norm(ik_raw, lp.indexer.k_norm, lp.indexer.k_norm_bias, ix.norm_eps,
                                    ik, stream);
                    Tensor attn = alloc_bf16(arena, qh * kd, 1);
                    graph->segments.push_back(end_segment(stream));
                    capturing = false;
                    graph->dsa_records.push_back(DecodeGraph::DsaRecord{layer, q, k, v, iq, ik, iw, attn});
                    begin_segment(stream);
                    capturing = true;
                    project_into(lp.dsa.wo, attn, mixer, arena, stream);
                }
                if (lp.has_ffn) {
                    ops::wide_residual_write_read2(
                        streams_a, mixer, lp.attention_connection.write,
                        lp.attention_connection.retention, t.residual.max_forget,
                        lp.ffn_connection.read, lp.ffn_norm, nullptr, nullptr, t.rms_norm_eps,
                        streams_count, &streams_a, ffn_in, nullptr, stream);
                    if (lp.is_moe) {
                        moe_ffn(c, lp, shortcut, ffn_in, update, arena, execution);
                    } else {
                        dense_ffn(c, lp, ffn_in, update, arena, stream);
                    }
                }
                const Tensor& final_upd = lp.has_ffn ? update : mixer;
                const auto& final_conn  = lp.has_ffn ? lp.ffn_connection : lp.attention_connection;
                if (layer + 1 < layers) {
                    const auto& next_lp = p.layers[static_cast<std::size_t>(layer + 1)];
                    const Tensor* rd2   = next_lp.is_moe ? &next_lp.moe.shortcut_reader : nullptr;
                    const Tensor* w2    = next_lp.is_moe ? &next_lp.moe.shortcut_norm : nullptr;
                    Tensor* out2        = next_lp.is_moe ? &shortcut : nullptr;
                    ops::wide_residual_write_read2(
                        streams_a, final_upd, final_conn.write, final_conn.retention,
                        t.residual.max_forget, next_lp.attention_connection.read,
                        next_lp.attention_norm, rd2, w2, t.rms_norm_eps, streams_count, &streams_a,
                        attn_in, out2, stream);
                } else {
                    ops::wide_residual_write_read2(
                        streams_a, final_upd, final_conn.write, final_conn.retention,
                        t.residual.max_forget, p.wide_residual_readout, p.final_norm, nullptr,
                        nullptr, t.rms_norm_eps, streams_count, nullptr, hidden, nullptr, stream);
                }
            }
            if (logits != nullptr) { project_into(p.output_head, hidden, *logits, arena, stream); }
            graph->segments.push_back(end_segment(stream));
            capturing = false;
        } catch (...) {
            if (capturing) {
                cudaGraph_t discarded = nullptr;
                (void)cudaStreamEndCapture(stream, &discarded);
                if (discarded != nullptr) { (void)cudaGraphDestroy(discarded); }
            }
            for (cudaGraphExec_t exec : graph->segments) {
                if (exec != nullptr) { (void)cudaGraphExecDestroy(exec); }
            }
            graph->segments.clear();
            graph->dsa_records.clear();
            throw;
        }
        const std::size_t dsa_count = graph->dsa_records.size();
        for (std::size_t s = 0; s < dsa_count; ++s) {
            if (cudaGraphLaunch(graph->segments[s], stream) != cudaSuccess) {
                throw std::runtime_error("nemochonk decode graph: initial segment launch failed");
            }
            const auto& rec        = graph->dsa_records[s];
            LayerDecodeState* lptr = &state.layers[static_cast<std::size_t>(rec.layer)];
            const std::int32_t pos = state.position;
            dsa_batch_cache_and_attend(c, 1, 1, &lptr, &pos, rec, graph->d_scores, graph->d_lens,
                                       graph->d_idx, *graph->dsa_arena, stream);
        }
        if (cudaGraphLaunch(graph->segments[dsa_count], stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk decode graph: initial final segment launch failed");
        }
        state.position += 1;
        return;
    }
    auto scope              = arena.scope();
    std::int32_t host_token = token;
    Tensor ids              = arena.alloc(DType::I32, {1});
    if (cudaMemcpyAsync(ids.data, &host_token, 4, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        throw std::runtime_error("nemochonk decode: the token upload failed");
    }
    run_trunk_forward(p, c, ids, hidden, logits, arena, execution, &state, state.position, nullptr,
                      nullptr, ForwardFastPaths{}, nullptr, nullptr, expert_cache);
}

} // namespace infernix::models::nemochonk::execution
