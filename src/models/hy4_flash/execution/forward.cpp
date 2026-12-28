#include "models/hy4_flash/execution/forward.h"

#include "core/device.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/hyper_connection.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/silu_mul.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::models::hy4_flash::execution {
namespace {

// torch.nn.RMSNorm's default: the reference builds the Engram's norms without the model's eps.
constexpr float kEngramEps = std::numeric_limits<float>::epsilon();

constexpr std::uint64_t padded(std::uint64_t bytes) { return (bytes + 255) / 256 * 256; }
constexpr std::uint64_t bf16_bytes(std::int64_t rows, std::int64_t columns) {
    return padded(static_cast<std::uint64_t>(rows * columns) * 2);
}
constexpr std::uint64_t word_bytes(std::int64_t rows, std::int64_t columns) {
    return padded(static_cast<std::uint64_t>(rows * columns) * 4);
}

std::uint64_t output_bytes(const Config& c, std::int32_t columns) {
    return bf16_bytes(kHidden, columns) + word_bytes(c.vocab_size, kMaxVerifyRows) +
           kDraftedRowLayers.size() * (word_bytes(ops::kGroupListEntries, kMaxVerifyRows) + word_bytes(kMaxVerifyRows, 1)) + 256;
}

// Scratch of any pass of at most T columns: what a sublayer holds, with the larger of its two kinds and the
// largest op scratch, above the tensors that live through the pass. Dense scratch for the 16-bit routes is
// queried over every admitted format, so the plan does not need the weights.
std::uint64_t scratch_bytes(const Config& c, std::int32_t t, std::uint32_t max_context) {
    const std::int32_t positions = static_cast<std::int32_t>(max_context) + kReservedTokens;
    constexpr std::int64_t gate  = kSlidingHeads * kHeadWidth;
    const std::uint64_t pass = 3 * word_bytes(t, 1) + bf16_bytes(kStreams * kHidden, t) + 2 * bf16_bytes(kHidden, t) +
                               2 * word_bytes(kStreams, t) + 2 * bf16_bytes(kHidden, t);
    const std::uint64_t engram = 2 * bf16_bytes(kEngramHeads * kEngramWidth, t) + bf16_bytes(5 * kHidden, t);
    const std::uint64_t attention =
        2 * bf16_bytes(kQueryLatent, t) + 2 * bf16_bytes(kKeyValueWidth, t) + 3 * bf16_bytes(gate, t) +
        word_bytes(ops::kGroupKeyWidth, t) + word_bytes(2048, t) + word_bytes(16, t) + word_bytes(512, t) + word_bytes(t, 1) +
        std::max<std::uint64_t>({ops::latent_attention_workspace_bytes(kSparseHeads, t),
                                 ops::latent_attention_workspace_bytes(kSlidingHeads, t),
                                 ops::group_index_select_workspace_bytes(t, positions)});
    const std::uint64_t dense = bf16_bytes(2 * std::int64_t{c.intermediate_size}, t) + bf16_bytes(c.intermediate_size, t);
    const std::uint64_t moe   = 2 * word_bytes(kRoutedExperts, t) + 2 * bf16_bytes(kExpertWidth, t) +
                              bf16_bytes(2 * kExpertWidth, t) + bf16_bytes(kExpertWidth, t) +
                              std::max<std::uint64_t>(ops::latent_experts_workspace_bytes(kExperts, kRoutedExperts, t),
                                                      word_bytes(kExperts, t) * 2);
    return pass + std::max({engram, attention, dense, moe}) + ops::ihc_workspace_capacity_bytes(t) + (std::uint64_t{1} << 20);
}

} // namespace

struct Forward::Pass {
    std::int32_t columns = 0;
    std::int32_t start   = 0;
    const State& state;
    cudaStream_t stream;
    ops::GroupIndexBatch index_batch;
    ops::LatentBatch latent_batch;
    ForwardResult result;
};

std::uint64_t Forward::device_bytes(const Config& config, std::int32_t max_columns, std::uint32_t max_context) {
    return output_bytes(config, max_columns) + scratch_bytes(config, max_columns, max_context);
}

Forward::Forward(const Parameters& parameters, std::int32_t max_columns, std::uint32_t max_context)
    : parameters_(parameters), max_columns_(max_columns),
      max_positions_(static_cast<std::int32_t>(max_context) + kReservedTokens),
      outputs_(output_bytes(parameters.config(), max_columns)),
      workspace_(scratch_bytes(parameters.config(), max_columns, max_context)),
      inputs_(3 * static_cast<std::size_t>(max_columns) * sizeof(std::int32_t)) {
    if (max_columns < kMaxVerifyRows) { throw std::invalid_argument("hy4_flash: a pass must hold at least 8 columns"); }
    hidden_ = outputs_.alloc(DType::BF16, {kHidden, max_columns});
    logits_ = outputs_.alloc(DType::FP32, {static_cast<std::int32_t>(parameters.config().vocab_size), kMaxVerifyRows});
    for (auto& g : groups_) {
        g.groups = outputs_.alloc(DType::I32, {ops::kGroupListEntries, kMaxVerifyRows});
        g.counts = outputs_.alloc(DType::I32, {kMaxVerifyRows});
    }
}

void Forward::project(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream, bool selective) {
    // 16-bit activations everywhere in this version. `selective`: a result that chooses token groups takes the
    // route whose bits do not depend on the pass's width, where the format has one.
    const auto policy = selective && ops::linear_column_invariant_route(weight.qtype, weight.n, weight.k)
                            ? ops::LinearPolicy::A16ColumnInvariant
                            : ops::LinearPolicy::A16Only;
    ops::linear(x, weight, out, policy, workspace_, stream);
}

Tensor Forward::attention(Pass& pass, std::uint32_t layer, const Tensor& x) {
    const auto& l  = parameters_.layers[layer];
    const auto& a  = l.attention;
    const auto& st = pass.state.layer(layer);
    const std::int32_t t = pass.columns, width = a.heads * kHeadWidth;
    const float eps      = parameters_.config().rms_norm_eps;
    const bool sparse    = l.indexer.has_value();
    const auto& rope     = sparse ? parameters_.sparse_rope : parameters_.sliding_rope;
    cudaStream_t stream  = pass.stream;

    Tensor out = workspace_.alloc(DType::BF16, {width, t});
    {
        auto scope    = workspace_.scope();
        Tensor raw_qa = workspace_.alloc(DType::BF16, {kQueryLatent, t});
        Tensor qa     = workspace_.alloc(DType::BF16, {kQueryLatent, t});
        project(x, a.q_a, raw_qa, stream, sparse);
        ops::rmsnorm(raw_qa, a.q_a_norm, eps, false, qa, stream);
        Tensor query = workspace_.alloc(DType::BF16, {width, t});
        project(qa, a.q_b, query, stream);
        Tensor kv = workspace_.alloc(DType::BF16, {kKeyValueWidth, t});
        project(x, a.kv_a, kv, stream);
        Tensor gate = workspace_.alloc(DType::BF16, {width, t});
        project(x, a.output_gate, gate, stream);

        ops::LatentGroups groups;
        ops::LatentAttentionInputs in;
        Tensor rows;
        if (sparse) {
            ops::latent_rows(kv, a.kv_a_norm, eps, rope, pass.latent_batch, nullptr, &st.latents, stream);
            const auto& ix        = *l.indexer;
            Tensor token_keys     = workspace_.alloc(DType::FP32, {ops::kGroupKeyWidth, t});
            Tensor index_queries  = workspace_.alloc(DType::FP32, {ops::kGroupQueryHeads * ops::kGroupKeyWidth, t});
            Tensor head_weights   = workspace_.alloc(DType::FP32, {ops::kGroupQueryHeads, t});
            const auto projection = [&](const Tensor& input, const Tensor& weight, Tensor& result) {
                const Tensor* one[] = {&weight};
                ops::projection_fp32(input, one, result, stream);
            };
            projection(x, ix.token_key, token_keys);
            projection(qa, ix.query, index_queries);
            projection(x, ix.head_weights, head_weights);
            const auto kept = std::find(kDraftedRowLayers.begin(), kDraftedRowLayers.end(), layer);
            if (t <= kMaxVerifyRows && kept != kDraftedRowLayers.end()) {
                const auto slot = static_cast<std::size_t>(kept - kDraftedRowLayers.begin());
                groups          = {groups_[slot].groups.slice(1, 0, t), groups_[slot].counts.slice(0, 0, t)};
                pass.result.groups[slot] = groups;
            } else {
                groups = {workspace_.alloc(DType::I32, {ops::kGroupListEntries, t}), workspace_.alloc(DType::I32, {t})};
            }
            ops::group_index_update(token_keys, ix.weights, st.index, pass.index_batch, stream);
            auto select              = workspace_.scope();
            const std::size_t bytes  = ops::group_index_select_workspace_bytes(t, max_positions_);
            const DeviceSpan scratch = workspace_.alloc_bytes(bytes);
            ops::group_index_select(index_queries, head_weights, ix.weights.rope_theta, st.index, pass.index_batch, max_positions_,
                                    {static_cast<std::byte*>(scratch.data), bytes}, groups.groups, groups.counts, stream);
            in.groups = &groups;
        } else if (t > kMaxProvisionalRows) {
            // A wide pass would overwrite rows its own first queries still read: it carries its rows beside the ring.
            rows = workspace_.alloc(DType::BF16, {ops::kLatentRowWidth, t});
            ops::latent_rows(kv, a.kv_a_norm, eps, rope, pass.latent_batch, &rows, nullptr, stream);
            in.rows = &rows;
        } else {
            ops::latent_rows(kv, a.kv_a_norm, eps, rope, pass.latent_batch, nullptr, &st.latents, stream);
        }
        const Tensor gate_cube = gate.view({kHeadWidth, a.heads, t});
        Tensor out_cube        = out.view({kHeadWidth, a.heads, t});
        in.rope                = &rope;
        in.key_b               = a.key_b;
        in.value_b             = a.value_b;
        in.sink                = a.sink;
        in.cache               = st.latents;
        const Tensor query_cube = query.view({kHeadWidth, a.heads, t});
        in.query                = query_cube;
        in.gate                 = &gate_cube;
        const std::size_t bytes  = ops::latent_attention_workspace_bytes(a.heads, t);
        const DeviceSpan scratch = workspace_.alloc_bytes(std::max<std::size_t>(bytes, 16));
        ops::latent_attention(in, pass.latent_batch, scratch.data, scratch.bytes, out_cube, stream);
        if (in.rows != nullptr) { ops::latent_rows_store(rows, pass.latent_batch, st.latents, stream); }
    }
    return out;
}

void Forward::moe(Pass& pass, std::uint32_t layer, const Tensor& x, Tensor& shared, Tensor& routed) {
    const auto& c = parameters_.config();
    const auto& m = *parameters_.layers[layer].moe;
    const std::int32_t t = pass.columns;
    const float limit    = c.expert_limit;
    auto scope    = workspace_.scope();
    Tensor ids    = workspace_.alloc(DType::I32, {kRoutedExperts, t});
    Tensor weight = workspace_.alloc(DType::FP32, {kRoutedExperts, t});
    Tensor z      = workspace_.alloc(DType::BF16, {kExpertWidth, t});
    Tensor r      = workspace_.alloc(DType::BF16, {kExpertWidth, t});
    ops::latent_router(x, m.router, m.router_bias, ids, weight, c.routed_scaling_factor, workspace_, pass.stream);
    project(x, m.latent_down, z, pass.stream);
    {
        auto inner               = workspace_.scope();
        const std::size_t bytes  = ops::latent_experts_workspace_bytes(kExperts, kRoutedExperts, t);
        const DeviceSpan scratch = workspace_.alloc_bytes(bytes);
        ops::latent_experts(z, ids, weight, m.experts, limit, scratch.data, bytes, r, pass.stream);
    }
    project(r, m.latent_up, routed, pass.stream);
    Tensor gate_up = workspace_.alloc(DType::BF16, {2 * kExpertWidth, t});
    Tensor h       = workspace_.alloc(DType::BF16, {kExpertWidth, t});
    project(x, m.shared_gate_up, gate_up, pass.stream);
    ops::silu_mul(gate_up.slice(0, 0, kExpertWidth), gate_up.slice(0, kExpertWidth, kExpertWidth), h, pass.stream);
    project(h, m.shared_down, shared, pass.stream);
}

ForwardResult Forward::run(std::span<const std::int32_t> tokens, State& state, const EngramStage& engram,
                           const EngramStage::Ticket& rows, cudaStream_t stream) {
    const Config& c = parameters_.config();
    if (tokens.empty() || tokens.size() > static_cast<std::size_t>(max_columns_)) {
        throw std::invalid_argument("hy4_flash: a pass holds 1.." + std::to_string(max_columns_) + " tokens");
    }
    const auto t = static_cast<std::int32_t>(tokens.size());
    // The staging words are rewritten in place, so an earlier pass must have read them.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto* staged = static_cast<std::int32_t*>(inputs_.data());
    for (std::int32_t i = 0; i < t; ++i) {
        const std::int32_t id = tokens[static_cast<std::size_t>(i)];
        if (id < 0 || static_cast<std::uint32_t>(id) >= c.vocab_size) {
            throw std::invalid_argument("hy4_flash: token id " + std::to_string(id) + " is outside the vocabulary");
        }
        staged[i]         = id;
        staged[t + i]     = state.length() + i;
        staged[2 * t + i] = id != c.engram.pad_token_id ? 1 : 0;
    }
    state.append(t);
    workspace_.reset();
    Pass pass{.columns = t, .start = state.length(), .state = state, .stream = stream};
    Tensor ids       = workspace_.alloc(DType::I32, {t});
    Tensor positions = workspace_.alloc(DType::I32, {t});
    Tensor live      = workspace_.alloc(DType::I32, {t});
    for (int i = 0; i < 3; ++i) {
        const Tensor& to = i == 0 ? ids : i == 1 ? positions : live;
        CUDA_CHECK(cudaMemcpyAsync(to.data, staged + i * t, to.bytes(), cudaMemcpyHostToDevice, stream));
    }
    pass.index_batch  = {1, t, positions, state.table_rows(), state.block_tables(), {}};
    pass.latent_batch = {positions, state.table_rows(), state.block_tables(), {}, 1, t};

    Tensor residual = workspace_.alloc(DType::BF16, {kStreams * kHidden, t});
    Tensor x        = workspace_.alloc(DType::BF16, {kHidden, t});
    // A sublayer's output waits in y (and routed) for the next turn; the two sublayers' gains alternate.
    Tensor y      = workspace_.alloc(DType::BF16, {kHidden, t});
    Tensor routed = workspace_.alloc(DType::BF16, {kHidden, t});
    Tensor gains[2] = {workspace_.alloc(DType::FP32, {kStreams, t}), workspace_.alloc(DType::FP32, {kStreams, t})};
    ops::embedding(ids, parameters_.token_embedding, x, stream);
    ops::hyper_connection_expand(x, kStreams, residual, stream);

    ops::IhcUpdate pending;
    bool waiting     = false;
    const auto flush = [&] {
        if (waiting) { ops::ihc_write(residual, pending, parameters_.ihc, workspace_, stream); }
        waiting = false;
    };
    const auto turn = [&](const ops::IhcMixer& mixer, const Tensor& norm, Tensor& next_gains) {
        ops::ihc_read(residual, waiting ? &pending : nullptr, mixer, norm, parameters_.ihc, x, next_gains, workspace_, stream);
        waiting = false;
    };
    const auto finish = [&](const Tensor* addend, const Tensor& post_norm,
                            const Tensor& own_gains) {
        pending = {&y, addend, &post_norm, &own_gains};
        waiting = true;
    };

    for (std::uint32_t i = 0; i < parameters_.layers.size(); ++i) {
        const auto& l = parameters_.layers[i];
        if (l.engram) {
            flush();
            auto scope       = workspace_.scope();
            Tensor lookup    = workspace_.alloc(DType::BF16, {kEngramHeads * kEngramWidth, t});
            Tensor projected = workspace_.alloc(DType::BF16, {(kStreams + 1) * kHidden, t});
            ops::engram_lookup_norm(engram.rows(rows, l.engram->index), l.engram->head_norm, kEngramEps, lookup, stream);
            project(lookup, l.engram->projection, projected, stream);
            ops::engram_gate(projected, l.engram->gate, &live, kEngramEps, residual, stream);
        }
        turn(l.attention_mix, l.attention_norm, gains[0]);
        {
            auto scope       = workspace_.scope();
            const Tensor out = attention(pass, i, x);
            project(out, l.attention.output, y, stream);
        }
        finish(nullptr, l.attention_post_norm, gains[0]);

        turn(l.ffn_mix, l.ffn_norm, gains[1]);
        if (l.moe) {
            moe(pass, i, x, y, routed);
        } else {
            auto scope     = workspace_.scope();
            const auto mid = static_cast<std::int32_t>(c.intermediate_size);
            Tensor gate_up = workspace_.alloc(DType::BF16, {2 * mid, t});
            Tensor h       = workspace_.alloc(DType::BF16, {mid, t});
            project(x, l.dense.gate_up, gate_up, stream);
            ops::silu_mul(gate_up.slice(0, 0, mid), gate_up.slice(0, mid, mid), h, stream);
            project(h, l.dense.down, y, stream);
        }
        finish(l.moe ? &routed : nullptr, l.ffn_post_norm, gains[1]);
    }
    pass.result.hidden = hidden_.slice(1, 0, t);
    ops::ihc_collapse(residual, waiting ? &pending : nullptr, parameters_.final_mix, parameters_.final_norm, parameters_.ihc,
                      pass.result.hidden, workspace_, stream);
    return pass.result;
}

Tensor Forward::logits(const Tensor& hidden, std::int32_t first, std::int32_t columns, cudaStream_t stream) {
    if (columns < 1 || columns > kMaxVerifyRows || first < 0 || first + columns > hidden.ne[1]) {
        throw std::invalid_argument("hy4_flash: logits of 1..8 rows of the pass");
    }
    Tensor out = logits_.slice(1, 0, columns);
    project(hidden.slice(1, first, columns), parameters_.output_head, out, stream);
    return out;
}

} // namespace infernix::models::hy4_flash::execution
