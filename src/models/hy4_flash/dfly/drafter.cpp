#include "models/hy4_flash/dfly/drafter.h"

#include "core/device.h"
#include "infernix/ops/drafted_block.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/residual_add.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/silu_mul.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace infernix::models::hy4_flash::dfly {
namespace {

// A full target list and the groups a block of seven can add; the attention takes strides of 512 to 576.
constexpr std::int32_t kListEntries = ops::kGroupListEntries + 4;
constexpr std::int32_t kGateWidth   = kSparseHeads * kHeadWidth;

constexpr std::uint64_t padded(std::uint64_t bytes) { return (bytes + 255) / 256 * 256; }
constexpr std::uint64_t space(std::int64_t rows, std::int64_t columns, int width) {
    return padded(static_cast<std::uint64_t>(rows * columns * width));
}
std::uint64_t output_bytes() { return space(kMaxDrafts, 1, 4) * 2; }
std::uint64_t scratch_bytes(const Config& c) {
    constexpr std::int64_t t  = kMaxDrafts;
    const std::uint64_t block = 2 * space(t + 2, 1, 4) + 4 * space(kHidden, t, 2) + space(2 * kHidden, 1, 2);
    const std::uint64_t layer = 2 * space(kQueryLatent, t, 2) + 3 * space(kGateWidth, t, 2) + 2 * space(kKeyValueWidth, t, 2) +
                                space(kListEntries, t, 4) + space(t, 1, 4) +
                                ops::latent_attention_workspace_bytes(kSparseHeads, static_cast<std::int32_t>(t));
    const std::uint64_t mlp   = space(2 * kMlpWidth, t, 2) + space(kMlpWidth, t, 2);
    const std::uint64_t slots = space(c.vocab_size, t, 4) + space(2 * kHidden, t, 4) + space(2 * kHidden, 1, 4) +
                                4 * space(kHidden, t, 2) + space(kRank, 1, 2) +
                                padded(ops::sampling_workspace_capacity_bytes(static_cast<std::int32_t>(c.vocab_size), 1, 1));
    return block + std::max({layer, mlp, slots}) + (std::uint64_t{1} << 20);
}
Tensor column(const Tensor& t, std::int32_t c) { return t.slice(1, c, 1).view({t.ne[0]}); }

} // namespace

DraftSource draft_source(const execution::State& state, const execution::ForwardResult& pass, std::int32_t kept) {
    if (kept < 1 || kept > pass.hidden.ne[1] || pass.groups[0].groups.data == nullptr || state.provisional() != 0) {
        throw std::invalid_argument("dfly: a block follows a committed pass of 1..8 rows");
    }
    DraftSource out;
    for (std::size_t i = 0; i < out.latents.size(); ++i) { out.latents[i] = state.layer(execution::kDraftedRowLayers[i]).latents; }
    out.table_rows   = state.table_rows();
    out.block_tables = state.block_tables();
    out.groups       = pass.groups;
    out.row          = kept - 1;
    out.hidden       = column(pass.hidden, kept - 1);
    out.position     = state.length();
    return out;
}

std::uint64_t Drafter::device_bytes(const Config& target) { return output_bytes() + scratch_bytes(target); }

Drafter::Drafter(const execution::Parameters& target, const Companion& weights)
    : target_(target), weights_(weights), outputs_(output_bytes()), workspace_(scratch_bytes(target.config())),
      inputs_((2 * kMaxDrafts + 1) * sizeof(std::int32_t)), results_(2 * kMaxDrafts * sizeof(std::int32_t)) {
    drafts_     = outputs_.alloc(DType::I32, {kMaxDrafts});
    confidence_ = outputs_.alloc(DType::FP32, {kMaxDrafts});
}

void Drafter::project(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    ops::linear(x, weight, out, ops::LinearPolicy::A16Only, workspace_, stream);
}

// The block's normed hidden rows, BF16 [H, count], in workspace_.
Tensor Drafter::trunk(std::int32_t count, const DraftSource& source, cudaStream_t stream) {
    const float eps = weights_.eps;
    // Tokens [last, mask, ...] and positions, from pinned memory: draft() waits before it returns, so they are free.
    Tensor ids = workspace_.alloc(DType::I32, {count}), positions = workspace_.alloc(DType::I32, {count + 1});
    const auto* host = static_cast<const std::int32_t*>(inputs_.data());
    CUDA_CHECK(cudaMemcpyAsync(ids.data, host, ids.bytes(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(positions.data, host + kMaxDrafts, positions.bytes(), cudaMemcpyHostToDevice, stream));

    Tensor hidden = workspace_.alloc(DType::BF16, {kHidden, count});
    Tensor x      = workspace_.alloc(DType::BF16, {kHidden, count});
    ops::embedding(ids, target_.token_embedding, x, stream);
    {
        auto scope   = workspace_.scope();
        Tensor both  = workspace_.alloc(DType::BF16, {2 * kHidden}), fused = workspace_.alloc(DType::BF16, {kHidden});
        Tensor left  = both.slice(0, 0, kHidden), right = both.slice(0, kHidden, kHidden);
        ops::rmsnorm(column(x, 0), weights_.fusion_embedding_norm, eps, false, left, stream);
        ops::rmsnorm(source.hidden, weights_.fusion_hidden_norm, eps, false, right, stream);
        Tensor out = fused.view({kHidden, 1});
        project(both.view({2 * kHidden, 1}), weights_.fusion, out, stream);
        ops::drafted_block_fuse(fused, weights_.fusion_gates, x, stream);
    }

    ops::LatentBatch batch;
    batch.positions    = positions.slice(0, 0, count);
    batch.table_rows   = source.table_rows;
    batch.block_tables = source.block_tables;
    batch.width        = count;
    Tensor n = workspace_.alloc(DType::BF16, {kHidden, count}), y = workspace_.alloc(DType::BF16, {kHidden, count});
    for (int i = 0; i < kLayers; ++i) {
        const auto at  = static_cast<std::size_t>(i);
        const auto& l  = weights_.layers[at];
        const auto& a  = l.attention;
        ops::rmsnorm(x, l.attention_norm, eps, false, n, stream);
        {
            auto scope   = workspace_.scope();
            Tensor raw   = workspace_.alloc(DType::BF16, {kQueryLatent, count}), qa = workspace_.alloc(DType::BF16, {kQueryLatent, count});
            Tensor query = workspace_.alloc(DType::BF16, {kGateWidth, count}), gate = workspace_.alloc(DType::BF16, {kGateWidth, count});
            Tensor kv    = workspace_.alloc(DType::BF16, {kKeyValueWidth, count}), rows = workspace_.alloc(DType::BF16, {kKeyValueWidth, count});
            Tensor heads = workspace_.alloc(DType::BF16, {kGateWidth, count});
            ops::LatentGroups groups{workspace_.alloc(DType::I32, {kListEntries, count}), workspace_.alloc(DType::I32, {count})};
            project(n, a.q_a, raw, stream);
            ops::rmsnorm(raw, a.q_a_norm, eps, false, qa, stream);
            project(qa, a.q_b, query, stream);
            project(n, a.kv_a, kv, stream);
            project(n, a.output_gate, gate, stream);
            ops::latent_rows(kv, a.kv_a_norm, eps, target_.sparse_rope, batch, &rows, nullptr, stream);
            ops::drafted_block_groups(source.groups[at].groups, source.groups[at].counts, source.row, source.position, groups.groups,
                                      groups.counts, stream);
            const Tensor gates = gate.view({kHeadWidth, kSparseHeads, count});
            ops::LatentAttentionInputs in;
            in.query   = query.view({kHeadWidth, kSparseHeads, count});
            in.rope    = &target_.sparse_rope;
            in.key_b   = a.key_b;
            in.value_b = a.value_b;
            in.sink    = a.sink;
            in.cache   = source.latents[at];
            in.rows    = &rows; // the block's own rows never enter the target's cache
            in.groups  = &groups;
            in.gate    = &gates;
            Tensor cube              = heads.view({kHeadWidth, kSparseHeads, count});
            const DeviceSpan scratch = workspace_.alloc_bytes(ops::latent_attention_workspace_bytes(kSparseHeads, count));
            ops::latent_attention(in, batch, scratch.data, scratch.bytes, cube, stream);
            project(heads, a.output, y, stream);
        }
        ops::rmsnorm(y, l.attention_post_norm, eps, false, n, stream);
        ops::residual_add(n, x, stream);
        ops::rmsnorm(x, l.ffn_norm, eps, false, n, stream);
        {
            auto scope     = workspace_.scope();
            Tensor gate_up = workspace_.alloc(DType::BF16, {2 * kMlpWidth, count}), h = workspace_.alloc(DType::BF16, {kMlpWidth, count});
            project(n, l.gate_up, gate_up, stream);
            ops::silu_mul(gate_up.slice(0, 0, kMlpWidth), gate_up.slice(0, kMlpWidth, kMlpWidth), h, stream);
            project(h, l.down, y, stream);
        }
        ops::residual_add(y, x, stream);
    }
    ops::rmsnorm(x, weights_.final_norm, eps, false, hidden, stream);
    return hidden;
}

DraftBlock Drafter::draft(std::int32_t last, const DraftSource& source, std::int32_t count, const ops::SamplingConfig* config,
                          bool full_vocabulary, cudaStream_t stream) {
    const auto vocab = static_cast<std::int32_t>(target_.config().vocab_size);
    if (count < 1 || count > kMaxDrafts || last < 0 || last >= vocab || source.position < 1 || config == nullptr) {
        throw std::invalid_argument("dfly: a block drafts 1..7 tokens after at least one committed token");
    }
    const float eps = weights_.eps;
    auto* host      = static_cast<std::int32_t*>(inputs_.data());
    std::fill_n(host, kMaxDrafts, weights_.mask_token);
    host[0] = last;
    for (std::int32_t j = 0; j <= count; ++j) { host[kMaxDrafts + j] = source.position + j; }

    auto pass     = workspace_.scope();
    Tensor hidden = trunk(count, source, stream);
    Tensor base   = workspace_.alloc(DType::FP32, {vocab, count});
    project(hidden, target_.output_head, base, stream);

    // The correction's first matrix reads [hidden; embedding]. Its hidden half runs once for the whole block.
    Tensor normed    = workspace_.alloc(DType::BF16, {kHidden, count});
    Tensor by_hidden = workspace_.alloc(DType::FP32, {2 * kHidden, count});
    ops::rmsnorm(hidden, weights_.correction_hidden_norm, eps, false, normed, stream);
    project(normed, weights_.correction_hidden, by_hidden, stream);
    Tensor previous = workspace_.alloc(DType::BF16, {kHidden, 1}), previous_normed = workspace_.alloc(DType::BF16, {kHidden, 1});
    Tensor by_embedding = workspace_.alloc(DType::FP32, {2 * kHidden, 1}), product = workspace_.alloc(DType::BF16, {kHidden, 1});
    Tensor low = workspace_.alloc(DType::BF16, {kRank, 1});
    Tensor token(inputs_.device_data(), DType::I32, {1}); // `last`, then the slot before
    const Tensor anchor(static_cast<std::int32_t*>(inputs_.device_data()) + kMaxDrafts, DType::I32, {kMaxDrafts + 1});
    for (std::int32_t c = 0; c < count; ++c) {
        ops::embedding(token, target_.token_embedding, previous, stream);
        ops::rmsnorm(previous, weights_.correction_embedding_norm, eps, false, previous_normed, stream);
        project(previous_normed, weights_.correction_embedding, by_embedding, stream);
        ops::gated_sum(by_hidden.slice(1, c, 1), by_embedding, product, stream);
        project(product, weights_.correction_down, low, stream);
        Tensor logits = base.slice(1, c, 1), confidence = confidence_.slice(0, c, 1);
        ops::drafted_logits(logits, weights_.correction_output, low, weights_.slot_scale, c, column(hidden, c),
                            weights_.confidence_weight, weights_.confidence_bias, logits, confidence, stream);
        Tensor drawn = drafts_.slice(0, c, 1);
        ops::sample(logits, drawn, vocab, config, anchor.slice(0, c, 1), ops::kSamplePurposeDecode, workspace_, stream, full_vocabulary);
        token = drawn;
    }
    auto* out        = static_cast<std::byte*>(results_.data());
    const auto bytes = static_cast<std::size_t>(count) * sizeof(std::int32_t);
    CUDA_CHECK(cudaMemcpyAsync(out, drafts_.data, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(out + kMaxDrafts * sizeof(std::int32_t), confidence_.data, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    DraftBlock block;
    block.tokens.resize(static_cast<std::size_t>(count));
    block.confidence.resize(static_cast<std::size_t>(count));
    std::memcpy(block.tokens.data(), out, bytes);
    std::memcpy(block.confidence.data(), out + kMaxDrafts * sizeof(std::int32_t), bytes);
    return block;
}

} // namespace infernix::models::hy4_flash::dfly
