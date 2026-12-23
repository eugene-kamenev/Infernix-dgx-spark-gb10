// The DFlash2 drafter in Qwen4Exp's Program (docs/maintainer/dflash.md, Qwen3.8-Flash-Next): every
// lane keeps a context ring of the drafter's K/V for its last `window` positions, projected from the
// target's features (the stream mean of the tapped layers' completed residuals). A speculating round
// proposes once (execution::DFlash2::propose, one graph per batch size); its drafts and their laws
// are verified by sparse rejection sampling; the commit then writes the committed columns' context
// into the ring (one graph per batch size and width). Prefill calls, forced tokens and layer walks
// write their last window's context eagerly. The ring rides in prefix snapshots (the state image's
// drafter group); its contents only steer drafts, which verification accepts or rejects, so a stale
// ring costs acceptance, never output.

#include "models/qwen4_exp/program/program_impl.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::models::qwen4_exp::detail {

namespace {

// A/B calibration override for the one-row DSpine2 tail gates; unset/invalid keeps {3,4}.
const std::optional<std::vector<std::int32_t>>& dspine_tail_gates_override() {
    static const std::optional<std::vector<std::int32_t>> gates = [] {
        const char* raw = std::getenv("INFERNIX_DSPINE_TAIL_GATES");
        if (raw == nullptr) { return std::optional<std::vector<std::int32_t>>{}; }
        const std::string text(raw);
        if (text.empty() || text == "0" || text == "none") {
            return std::optional<std::vector<std::int32_t>>{std::vector<std::int32_t>{}};
        }
        std::vector<std::int32_t> out;
        std::size_t start = 0;
        try {
            while (start < text.size()) {
                const std::size_t comma = text.find(',', start);
                const std::string item =
                    text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                const int value = std::stoi(item);
                if (value < 1 || value >= ops::kDSpine2Rows || (!out.empty() && value <= out.back())) {
                    return std::optional<std::vector<std::int32_t>>{};
                }
                out.push_back(value);
                if (comma == std::string::npos) { break; }
                start = comma + 1;
            }
        } catch (...) {
            return std::optional<std::vector<std::int32_t>>{};
        }
        return std::optional<std::vector<std::int32_t>>{out};
    }();
    return gates;
}

} // namespace

void ProgramImpl::allocate_dflash2(std::int32_t lanes, std::uint64_t& allocated) {
    dflash_io_ = plan_.dflash_io;
    allocate(dflash_features_, plan_.dflash_features, allocated);
    // A zero ring: every slot a proposal may read before its context lands holds finite values.
    allocate(dflash_ring_backing_, plan_.dflash_ring, allocated);
    dflash_ring_backing_.fill(0);
    dflash_ring_ = std::make_unique<CyclicKVCache>(DeviceSpan{dflash_ring_backing_.p, dflash_ring_backing_.bytes},
                                                   plan_.dflash_ring_layout);
    allocate(dflash_device_, 4ULL * dflash_io_.words, allocated);
    dflash_device_.fill(0);
    dflash_host_ = PinnedHostBuffer(4ULL * dflash_io_.words);
    for (auto& drafts : dflash_drafts_) { drafts.assign(static_cast<std::size_t>(dflash_k_), 0); }
    dflash_propose_graphs_.resize(static_cast<std::size_t>(lanes));
    dflash_context_graphs_.resize(static_cast<std::size_t>(lanes) * max_width_);
}

void ProgramImpl::create_dflash2_drafter() {
    std::vector<CyclicKVCacheLayerView> ring;
    for (std::uint32_t l = 0; l < dflash_ring_->layer_count(); ++l) { ring.push_back(dflash_ring_->layer_view(l)); }
    drafter_ = std::make_unique<RoundDrafter>();
    if (plan_.dspine2) {
        execution::DSpine2SideStream side;
        if (overlap_.shared_stream != nullptr) {
            for (auto& event : overlap_.dspine2_events) {
                if (event == nullptr) { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
            }
            side = {overlap_.shared_stream, overlap_.dspine2_events};
        }
        drafter_->dspine2 = std::make_unique<execution::DSpine2>(parameters_, *parameters_.model.config().dspine2,
                                                                 device_, *work_, ring.front(), dspine2_kv_, *gdn_,
                                                                 options_.max_context, side);
        return;
    }
    // --lm-head-draft binds the proposal head; the drafts then read it instead of the text head.
    const ProposalHead head = parameters_.draft_head.rows ? ProposalHead::Optimized : ProposalHead::Full;
    drafter_->dflash2 = std::make_unique<execution::DFlash2>(
        parameters_, *parameters_.model.config().dflash2, head, device_, *work_, std::move(ring),
        options_.max_context, static_cast<ops::ScreenedHeadCounters*>(screened_counters_.p),
        static_cast<float*>(screened_audit_logits_.p));
}

execution::DFlash2ProposalCall ProgramImpl::dflash2_proposal_call(std::int32_t batch) {
    const std::int32_t K = dspine2_propose_k(batch), W = K + 1;
    constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
    return {.anchors       = Tensor(dflash_device(dflash_io_.anchors), DType::I32, {batch}),
            .frontiers     = Tensor(dflash_device(dflash_io_.frontiers), DType::I32, {batch}),
            .valid_columns = Tensor(dflash_device(dflash_io_.valid), DType::I32, {batch}),
            .slots         = Tensor(dflash_device(dflash_io_.slots), DType::I32, {batch}),
            .configs       = static_cast<const ops::SamplingConfig*>(configs_.p),
            .batch         = batch,
            .width         = W,
            .ids           = Tensor(dflash_device(dflash_io_.ids), DType::I32, {W, batch}),
            .positions     = Tensor(dflash_device(dflash_io_.positions), DType::I32, {W, batch}),
            .drafts        = Tensor(dflash_device(dflash_io_.drafts), DType::I32, {K, batch}),
            .candidates    = Tensor(dflash_device(dflash_io_.candidates), DType::I32, {C, K, batch}),
            .proposal_q    = Tensor(dflash_device(dflash_io_.q), DType::FP32, {C, K, batch}),
            .confidence    = Tensor(dflash_device(dflash_io_.confidence), DType::FP32, {K, batch})};
}

std::span<const std::int32_t> ProgramImpl::tail_gates(std::int32_t batch) const {
    if (!plan_.dspine2 || batch != 1 || !options_.auto_draft_length) { return {}; }
    if (const auto& gates = dspine_tail_gates_override(); gates.has_value()) { return *gates; }
    return kTailGates;
}

void ProgramImpl::run_proposal(std::int32_t batch) {
    const execution::DFlash2ProposalCall call = dflash2_proposal_call(batch);
    DecodeGraph& graph                        = dflash_propose_graphs_[static_cast<std::size_t>(batch - 1)];
    const std::span<const std::int32_t> gates = tail_gates(batch);
    if (gates.empty()) {
        replay(graph, [&] { drafter_->propose(call); });
        return;
    }
    const std::int32_t K = call.width - 1, pieces = static_cast<std::int32_t>(gates.size()) + 1;
    const auto begin = [&](std::int32_t j) { return j == 0 ? 0 : gates[static_cast<std::size_t>(j - 1)]; };
    const auto end   = [&](std::int32_t j) { return j + 1 == pieces ? K : gates[static_cast<std::size_t>(j)]; };
    auto* confidence = reinterpret_cast<float*>(dflash_device(dflash_io_.confidence));
    const auto* gate = reinterpret_cast<const GraphGateDraftLength*>(dflash_device(dflash_io_.gate));
    replay_gated(
        graph, pieces,
        [&](std::int32_t j) {
            if (j == 0) { drafter_->dspine2->propose_block(call); }
            for (std::int32_t step = begin(j); step < end(j); ++step) { drafter_->dspine2->propose_tail(step); }
        },
        [&](std::int32_t j, cudaGraphConditionalHandle next) {
            launch_graph_gate_draft_length(confidence, end(j), K, gate, next, device_.stream);
        });
}

void ProgramImpl::dflash2_propose(std::span<const std::uint32_t> lanes, const std::function<void()>& while_drafting) {
    const cudaStream_t s = device_.stream;
    const auto batch     = static_cast<std::int32_t>(lanes.size());
    const std::int32_t K = dspine2_propose_k(batch), W = K + 1;
    // Each row's block starts at its unprocessed anchor; the ring holds every earlier position. The
    // selector draws a sampled row's drafts with its seed (verify uploads the configs again, with
    // grammar masks, after this round's synchronize).
    auto* configs = static_cast<ops::SamplingConfig*>(host_configs_.data());
    for (std::int32_t b = 0; b < batch; ++b) {
        const Lane& lane                     = lanes_[lanes[b]];
        dflash_host(dflash_io_.anchors)[b]   = lane.history.back();
        dflash_host(dflash_io_.frontiers)[b] = static_cast<std::int32_t>(lane.state_tokens);
        dflash_host(dflash_io_.valid)[b]     = W;
        dflash_host(dflash_io_.slots)[b]     = static_cast<std::int32_t>(lanes[b]);
        configs[b]                           = lane.sampling;
        if (!sampled_dflash_drafts_) {
            configs[b].temperature = 0.0F;
        }
        configs[b].mask                      = {};
        configs[b].nonfinite                 = nullptr; // a draft's selection never fails the request
    }
    const bool gated = !tail_gates(batch).empty();
    if (gated) {
        GraphGateDraftLength gate{};
        const auto& accept = lanes_[lanes[0]].dflash_calibration.accept;
        for (std::size_t i = 0; i < accept.size(); ++i) { gate.accept[i] = static_cast<float>(accept[i]); }
        gate.onward = kTailOnwardAcceptance;
        gate.round  = static_cast<float>(1.0 + dflash_proposal_cost() - kDSpine2TailStepCost * K);
        gate.step   = static_cast<float>(kDSpine2TailStepCost);
        gate.column = static_cast<float>(kDFlashDraftCost);
        static_assert(sizeof(gate.accept) / sizeof(float) == runtime::speculative::DraftCalibration::kBins);
        std::memcpy(dflash_host(dflash_io_.gate), &gate, sizeof(gate));
    }
    upload_pinned(dflash_device_.p, dflash_host_.data(), 4ULL * dflash_io_.ids, s);
    upload_pinned(configs_.p, configs, sizeof(ops::SamplingConfig) * batch, s);
    run_proposal(batch);
    // The drafts and their probabilities (adjacent regions) in one copy, plus candidates & q when
    // sampled root-fork trees are enabled.
    CUDA_CHECK(cudaMemcpyAsync(dflash_host(dflash_io_.drafts), dflash_device(dflash_io_.drafts),
                               4ULL * (dflash_io_.confidence - dflash_io_.drafts + static_cast<std::size_t>(K) * batch),
                               cudaMemcpyDeviceToHost, s));
    if (sampled_dflash_drafts_ && options_.univer_trees) {
        constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
        const std::size_t law_bytes = 4ULL * C * static_cast<std::size_t>(K) * static_cast<std::size_t>(batch);
        CUDA_CHECK(cudaMemcpyAsync(dflash_host(dflash_io_.candidates), dflash_device(dflash_io_.candidates), law_bytes,
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(dflash_host(dflash_io_.q), dflash_device(dflash_io_.q), law_bytes,
                                   cudaMemcpyDeviceToHost, s));
    }
    if (while_drafting) {
        device_.flush();
        while_drafting();
    }
    device_.synchronize();
    const auto* confidence = reinterpret_cast<const float*>(dflash_host(dflash_io_.confidence));
    for (std::int32_t b = 0; b < batch; ++b) {
        // A gated tail left NaN after the drafts it made; the words past it are an earlier round's.
        std::int32_t made = K;
        if (gated) {
            made = 0;
            while (made < K && !std::isnan(confidence[made])) { ++made; }
        }
        if (b == 0) { dflash_made_ = made; }
        dflash_confident_[b] = made;
        for (std::int32_t j = 0; j < made; ++j) {
            dflash_drafts_[b][static_cast<std::size_t>(j)] = dflash_host(dflash_io_.drafts)[b * K + j];
            dflash_confidence_[b][static_cast<std::size_t>(j)] = confidence[b * K + j];
            if (dflash_confident_[b] == made && static_cast<double>(confidence[b * K + j]) < options_.draft_min_p) {
                dflash_confident_[b] = j;
            }
        }
    }
}

std::pair<std::size_t, std::size_t> ProgramImpl::dflash2_verify_planes(std::int32_t batch, std::int32_t K,
                                                                        bool tree_round) {
    const cudaStream_t s     = device_.stream;
    constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
    const std::int32_t proposal_k = dspine2_propose_k(batch);
    bool copies              = false;
    bool stitched            = false;
    for (std::int32_t b = 0; b < batch; ++b) {
        copies   = copies || (from_ngram_[b] && !drafts_[b].empty());
        stitched = stitched || (!from_ngram_[b] && stitched_ngram_[b] && !drafts_[b].empty());
    }
    // Row b's plane j stands at (b * K + j) * C in both layouts when batch == 1 or K is the proposal's.
    if (!tree_round && !copies && !stitched && (batch == 1 || K == proposal_k)) {
        return {dflash_io_.candidates, dflash_io_.q};
    }
    if (!tree_round && !copies && !stitched) {
        for (const auto [from, to] : {std::pair{dflash_io_.candidates, dflash_io_.verify_candidates},
                                      std::pair{dflash_io_.q, dflash_io_.verify_q}}) {
            CUDA_CHECK(cudaMemcpy2DAsync(dflash_device(to), 4ULL * C * K, dflash_device(from), 4ULL * C * proposal_k,
                                         4ULL * C * K, static_cast<std::size_t>(batch), cudaMemcpyDeviceToDevice, s));
        }
        return {dflash_io_.verify_candidates, dflash_io_.verify_q};
    }
    std::int32_t* host_candidates = dflash_host(dflash_io_.verify_candidates);
    auto* host_q                  = reinterpret_cast<float*>(dflash_host(dflash_io_.verify_q));
    for (std::int32_t b = 0; b < batch; ++b) {
        const auto n       = static_cast<std::int32_t>(drafts_[b].size());
        const auto side_n  = (tree_round && row_is_tree_[b] && row_is_dual_chain_[b]) ? tree_side_count_[b] : 0;
        const auto total_n = n + side_n;
        if (total_n == 0) { continue; }
        const std::size_t row = static_cast<std::size_t>(b) * K * C;
        const std::int32_t neural_n =
            from_ngram_[b] ? 0 : (stitched_ngram_[b] ? neural_draft_count_[b] : n);
        if (neural_n > 0) {
            const std::size_t from = static_cast<std::size_t>(b) * proposal_k * C;
            CUDA_CHECK(cudaMemcpyAsync(dflash_device(dflash_io_.verify_candidates + row),
                                       dflash_device(dflash_io_.candidates + from), 4ULL * C * neural_n,
                                       cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(dflash_device(dflash_io_.verify_q + row),
                                       dflash_device(dflash_io_.q + from), 4ULL * C * neural_n,
                                       cudaMemcpyDeviceToDevice, s));
            if (tree_round && row_is_tree_[b] && !row_is_dual_chain_[b] && n < K) {
                const std::int32_t sides = std::min(tree_side_count_[b], K - n);
                for (std::int32_t s_i = 0; s_i < sides; ++s_i) {
                    const std::int32_t parent =
                        std::clamp<std::int32_t>(tree_side_parents_[b][static_cast<std::size_t>(s_i)], 0,
                                                 std::max<std::int32_t>(0, neural_n - 1));
                    CUDA_CHECK(cudaMemcpyAsync(
                        dflash_device(dflash_io_.verify_candidates + row + static_cast<std::size_t>(n + s_i) * C),
                        dflash_device(dflash_io_.candidates + from + static_cast<std::size_t>(parent) * C), 4ULL * C,
                        cudaMemcpyDeviceToDevice, s));
                    CUDA_CHECK(cudaMemcpyAsync(
                        dflash_device(dflash_io_.verify_q + row + static_cast<std::size_t>(n + s_i) * C),
                        dflash_device(dflash_io_.q + from + static_cast<std::size_t>(parent) * C), 4ULL * C,
                        cudaMemcpyDeviceToDevice, s));
                }
            }
        }
        if (neural_n < total_n) {
            for (std::int32_t j = neural_n; j < total_n; ++j) {
                const std::int32_t token = j < n ? drafts_[b][static_cast<std::size_t>(j)]
                                                 : tree_side_tokens_[b][static_cast<std::size_t>(j - n)];
                if (j == 0 && tree_round && row_is_tree_[b] && from_ngram_[b] && tree_side_tokens_[b][0] != token) {
                    const float q0           = ngram_alt_q0_[b];
                    host_candidates[row + 0] = token;
                    host_q[row + 0]          = q0;
                    host_candidates[row + 1] = tree_side_tokens_[b][0];
                    host_q[row + 1]          = 1.0F - q0;
                    std::int32_t filler      = (token + 1) % token_domain_;
                    for (std::int32_t c = 2; c < C; ++c) {
                        while (filler == token || filler == tree_side_tokens_[b][0]) {
                            filler = (filler + 1) % token_domain_;
                        }
                        host_candidates[row + c] = filler;
                        host_q[row + c]          = 0.0F;
                        filler                   = (filler + 1) % token_domain_;
                    }
                    continue;
                }
                for (std::int32_t c = 0; c < C; ++c) {
                    host_candidates[row + j * C + c] = (token + c) % token_domain_;
                    host_q[row + j * C + c]          = c == 0 ? 1.0F : 0.0F;
                }
            }
            const std::size_t offset = row + static_cast<std::size_t>(neural_n) * C;
            const std::size_t bytes  = 4ULL * C * static_cast<std::size_t>(total_n - neural_n);
            upload_pinned(dflash_device(dflash_io_.verify_candidates + offset), host_candidates + offset, bytes, s);
            upload_pinned(dflash_device(dflash_io_.verify_q + offset), host_q + offset, bytes, s);
        }
    }
    return {dflash_io_.verify_candidates, dflash_io_.verify_q};
}

execution::DFlash2ContextCall ProgramImpl::dflash2_context_call(std::int32_t batch, std::int32_t W) {
    auto* io = static_cast<std::byte*>(io_device_.p);
    // The round's features [F, W, batch] (column b * W + j), its positions [W, batch] and lanes, and
    // each row's committed column count; the launch covers every count 0..W.
    return {.features  = dflash_feature_columns(0, W * batch).view({dflash_feature_rows(), W, batch}),
            .positions = Tensor(io + io_layout_.positions, DType::I32, {W, batch}),
            .counts    = Tensor(spec_device(spec_layout_.commit), DType::I32, {batch}),
            .slots     = Tensor(io + io_layout_.slots, DType::I32, {batch}),
            .min_count = 0,
            .max_count = static_cast<std::uint32_t>(W)};
}

void ProgramImpl::dflash2_settle_frontiers(std::span<const SequenceHandle> rows, const std::int32_t* commit) {
    for (std::size_t b = 0; b < rows.size(); ++b) {
        Lane& lane = lanes_[ContractAccess::lane(rows[b])];
        if (commit[b] > 0) { context_advanced(lane, static_cast<std::uint32_t>(commit[b])); }
    }
}

void ProgramImpl::dflash2_catch_up(std::span<const SequenceHandle> rows, std::int32_t W, const std::int32_t* commit) {
    const auto batch                          = static_cast<std::int32_t>(rows.size());
    const execution::DFlash2ContextCall call = dflash2_context_call(batch, W);
    replay(dflash_context_graphs_[static_cast<std::size_t>(batch - 1) * max_width_ + (W - 1)],
           [&] { drafter_->materialize(call); });
    dflash2_settle_frontiers(rows, commit);
}

void ProgramImpl::dflash2_wait_copies(const Lane& lane) {
    // The drafter group's events are the last of a restore's and a copy-out's (layer order).
    for (const std::span<const cudaEvent_t> events : prefix_waits(lane)) {
        if (!events.empty()) { CUDA_CHECK(cudaStreamWaitEvent(device_.stream, events.back(), 0)); }
    }
}

void ProgramImpl::dflash2_context(std::int32_t column, std::int32_t n, std::int32_t first, std::int32_t slot) {
    if (n <= 0) { return; }
    const cudaStream_t s    = device_.stream;
    std::int32_t* positions = dflash_host(dflash_io_.context_positions);
    for (std::int32_t i = 0; i < n; ++i) { positions[i] = first + i; }
    *dflash_host(dflash_io_.context_count) = n;
    *dflash_host(dflash_io_.context_slot)  = slot;
    upload_pinned(dflash_device(dflash_io_.context_positions), positions,
                  4ULL * (dflash_io_.context_slot + 1 - dflash_io_.context_positions), s);
    const execution::DFlash2ContextCall call{
        .features  = dflash_feature_columns(column, n).view({dflash_feature_rows(), n, 1}),
        .positions = Tensor(dflash_device(dflash_io_.context_positions), DType::I32, {n, 1}),
        .counts    = Tensor(dflash_device(dflash_io_.context_count), DType::I32, {1}),
        .slots     = Tensor(dflash_device(dflash_io_.context_slot), DType::I32, {1}),
        .min_count = static_cast<std::uint32_t>(n),
        .max_count = static_cast<std::uint32_t>(n)};
    drafter_->materialize(call);
}

void ProgramImpl::dflash2_call_context(std::int32_t batch, std::int32_t width) {
    if (batch != 1) { throw std::logic_error("Qwen4Exp DFlash2: a prefill call or forced tokens of several rows"); }
    // The call's staged positions (sequential) and lane, as forward_call left its features.
    const auto* positions  = reinterpret_cast<const std::int32_t*>(host_io() + io_layout_.positions);
    const auto* slots      = reinterpret_cast<const std::int32_t*>(host_io() + io_layout_.slots);
    const auto [column, n] = dflash_call_region(width);
    if (n <= 0) { return; }
    // A restore into the lane's ring or a copy-out of it (a tap after its previous call) lands first.
    dflash2_wait_copies(lanes_.at(static_cast<std::size_t>(slots[0])));
    dflash2_context(column, n, positions[width - n], slots[0]);
}

void ProgramImpl::dflash2_walk_features(std::size_t first, std::size_t end, std::uint32_t layer, const Tensor& residual) {
    // The span's last window [from, T) lands in the call region; this group holds columns [lo, hi).
    const std::int32_t T    = walk_.offsets.back() + walk_.widths.back();
    const std::int32_t from = T - std::min(T, dim(plan_.dflash2_config->window));
    const std::int32_t lo = walk_.offsets[first], hi = walk_.offsets[end - 1] + walk_.widths[end - 1];
    const std::int32_t a = std::max(lo, from);
    if (a >= hi) { return; }
    forward_->capture_draft_features(layer, residual.slice(1, a - lo, hi - a),
                                     dflash_feature_columns(plan_.dflash_round_columns + (a - from), hi - a));
}

void ProgramImpl::dflash2_walk_context(Lane& lane, std::uint32_t index) {
    const std::int32_t T = walk_.offsets.back() + walk_.widths.back();
    const std::int32_t n = std::min(T, dim(plan_.dflash2_config->window));
    // Copies of the ring land first: a restore or copy-out still in flight, and the span's inner taps
    // (each copied the ring during the span).
    dflash2_wait_copies(lane);
    for (const LayerWalk::Tap& tap : walk_.taps) {
        if (tap.staged == 0) { continue; }
        if (const auto events = prefix_->staged_events(tap.staged); !events.empty()) {
            CUDA_CHECK(cudaStreamWaitEvent(device_.stream, events.back(), 0));
        }
    }
    dflash2_context(plan_.dflash_round_columns, n, walk_.begins.front() + T - n, static_cast<std::int32_t>(index));
    context_advanced(lane, static_cast<std::uint32_t>(n));
}

} // namespace infernix::models::qwen4_exp::detail
