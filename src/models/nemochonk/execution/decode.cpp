// NemoChonk decode: the one-token and batched decode forwards live in forward.cpp; this
// translation unit owns the per-sequence state layout, side stream, and graph destructors.

#include "models/nemochonk/execution/decode.h"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace infernix::models::nemochonk::execution {

MoeSideStream::~MoeSideStream() noexcept {
    arena.reset();
    if (ev_moe_done != nullptr) { (void)cudaEventDestroy(ev_moe_done); }
    if (ev_shortcut_ready != nullptr) { (void)cudaEventDestroy(ev_shortcut_ready); }
    if (stream != nullptr) { (void)cudaStreamDestroy(stream); }
}

void MoeSideStream::init(std::size_t arena_bytes) {
    // On GB10's shared 246 GB/s LPDDR5X bus, single-stream decode is ~8.5% faster (avoids L2
    // thrashing and 112 CUDA Graph fork/join event barriers per round). Keep side stream opt-in
    // via INFERNIX_MOE_SIDE_STREAM=1.
    const char* env = std::getenv("INFERNIX_MOE_SIDE_STREAM");
    if (env == nullptr || env[0] != '1') {
        enabled = false;
        return;
    }
    if (stream != nullptr) {
        enabled = true;
        return;
    }
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_shortcut_ready, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_moe_done, cudaEventDisableTiming) != cudaSuccess) {
        if (ev_moe_done != nullptr) { (void)cudaEventDestroy(ev_moe_done); ev_moe_done = nullptr; }
        if (ev_shortcut_ready != nullptr) { (void)cudaEventDestroy(ev_shortcut_ready); ev_shortcut_ready = nullptr; }
        if (stream != nullptr) { (void)cudaStreamDestroy(stream); stream = nullptr; }
        throw std::runtime_error("nemochonk: failed to initialize MoE side stream");
    }
    arena   = std::make_unique<DeviceArena>(arena_bytes);
    enabled = true;
}

DecodeGraph::~DecodeGraph() noexcept {
    for (cudaGraphExec_t exec : segments) {
        if (exec != nullptr) { (void)cudaGraphExecDestroy(exec); }
    }
    dsa_arena.reset();
    if (d_idx != nullptr) { (void)cudaFree(d_idx); }
    if (d_lens != nullptr) { (void)cudaFree(d_lens); }
    if (d_scores != nullptr) { (void)cudaFree(d_scores); }
    if (d_token != nullptr) { (void)cudaFree(d_token); }
}

BatchGraphSharedScratch::~BatchGraphSharedScratch() noexcept {
    dsa_arena.reset();
    graph_arena.reset();
    if (d_idx != nullptr) { (void)cudaFree(d_idx); }
    if (d_lens != nullptr) { (void)cudaFree(d_lens); }
    if (d_scores != nullptr) { (void)cudaFree(d_scores); }
    if (d_dsa_descs != nullptr) { (void)cudaFree(d_dsa_descs); }
    if (h_dsa_descs != nullptr) { (void)cudaFreeHost(h_dsa_descs); }
    if (d_gdp_ptrs != nullptr) { (void)cudaFree(d_gdp_ptrs); }
    if (h_gdp_ptrs != nullptr) { (void)cudaFreeHost(h_gdp_ptrs); }
}

void BatchDecodeGraph::reset_segments() noexcept {
    for (cudaGraphExec_t exec : segments) {
        if (exec != nullptr) { (void)cudaGraphExecDestroy(exec); }
    }
    segments.clear();
    dsa_records.clear();
}

BatchDecodeGraph::~BatchDecodeGraph() noexcept {
    reset_segments();
    dsa_arena.reset();
    graph_arena.reset();
    if (d_idx != nullptr) { (void)cudaFree(d_idx); }
    if (d_lens != nullptr) { (void)cudaFree(d_lens); }
    if (d_scores != nullptr) { (void)cudaFree(d_scores); }
    if (d_dsa_descs != nullptr) { (void)cudaFree(d_dsa_descs); }
    if (h_dsa_descs != nullptr) { (void)cudaFreeHost(h_dsa_descs); }
    if (d_gdp_ptrs != nullptr) { (void)cudaFree(d_gdp_ptrs); }
    if (h_gdp_ptrs != nullptr) { (void)cudaFreeHost(h_gdp_ptrs); }
}

void MtpStepGraph::reset_segments() noexcept {
    if (seg_pre != nullptr) { (void)cudaGraphExecDestroy(seg_pre); seg_pre = nullptr; }
    if (seg_post != nullptr) { (void)cudaGraphExecDestroy(seg_post); seg_post = nullptr; }
}

MtpStepGraph::~MtpStepGraph() noexcept {
    reset_segments();
    dsa_arena.reset();
    graph_arena.reset();
    if (d_idx != nullptr) { (void)cudaFree(d_idx); }
    if (d_lens != nullptr) { (void)cudaFree(d_lens); }
    if (d_scores != nullptr) { (void)cudaFree(d_scores); }
}

namespace {

constexpr std::size_t kAlignment = 256;

std::size_t aligned(std::size_t bytes) { return (bytes + kAlignment - 1) & ~(kAlignment - 1); }

} // namespace

std::size_t sequence_state_bytes(const TextConfig& t, std::int32_t capacity, DType ssm_dtype,
                                 bool fp8_kv, bool fp8_indexer, bool allocate_kv,
                                 bool allocate_mtp) {
    if (capacity <= 0) {
        throw std::invalid_argument("nemochonk state: the capacity must be positive");
    }
    const std::size_t ssm_elem_bytes = (ssm_dtype == DType::FP16 || ssm_dtype == DType::BF16) ? 2U : 4U;
    const std::size_t kv_elem_bytes  = fp8_kv ? 1U : 2U;
    const std::size_t ik_elem_bytes  = fp8_indexer ? 1U : 2U;
    const std::size_t cap = static_cast<std::size_t>(capacity);
    std::size_t bytes     = 0;
    for (std::uint32_t layer = 0; layer < t.num_hidden_layers; ++layer) {
        if (t.layer_types[layer] == MixerKind::Gdp) {
            const auto& g = t.gdp;
            bytes += aligned(std::size_t{g.key_width()} * 3 * 2);  // q_conv (the last 3 inputs)
            bytes += aligned(std::size_t{g.k_width()} * 3 * 2);    // k_conv
            bytes += aligned(std::size_t{g.v_width()} * 3 * 2);    // v_conv
            bytes += aligned(std::size_t{128} * g.value_head_dim * g.value_heads * ssm_elem_bytes); // ssm
        } else {
            if (allocate_kv) {
                bytes += aligned(std::size_t{t.attention.key_width()} * cap * kv_elem_bytes); // k_cache
                bytes += aligned(std::size_t{t.attention.key_width()} * cap * kv_elem_bytes); // v_cache
            }
            if (fp8_kv) {
                bytes += aligned(cap * 4); // k_scales
                bytes += aligned(cap * 4); // v_scales
            }
            if (allocate_kv) {
                bytes += aligned(std::size_t{t.indexer.head_dim} * cap * ik_elem_bytes); // ik_cache
            }
            if (fp8_indexer) { bytes += aligned(cap * 4); }                           // ik_scales
            const std::size_t coarse_cap = std::max<std::size_t>(1U, cap / 8U);
            bytes += aligned(std::size_t{t.indexer.head_dim} * coarse_cap * 2U);      // ik_coarse
            bytes += aligned(std::size_t{t.indexer.top_k} * 4);                       // cached_idx
        }
    }
    if (allocate_mtp) {
        // MTP layer DSA caches (K/V stays BF16 per checkpoint mtp.dsa.fp8_kv_cache=false; indexer follows fp8_indexer).
        if (allocate_kv) {
            bytes += aligned(std::size_t{t.attention.key_width()} * cap * 2);
            bytes += aligned(std::size_t{t.attention.key_width()} * cap * 2);
            bytes += aligned(std::size_t{t.indexer.head_dim} * cap * ik_elem_bytes);
        }
        if (fp8_indexer) { bytes += aligned(cap * 4); }
        const std::size_t coarse_cap = std::max<std::size_t>(1U, cap / 8U);
        bytes += aligned(std::size_t{t.indexer.head_dim} * coarse_cap * 2U); // mtp ik_coarse
        bytes += aligned(std::size_t{t.indexer.top_k} * 4); // mtp cached_idx
    }
    return aligned(bytes);
}

SequenceState sequence_state_view(const TextConfig& t, std::int32_t capacity, std::uint8_t* base,
                                  DType ssm_dtype, bool fp8_kv, bool fp8_indexer, bool allocate_kv,
                                  bool allocate_mtp) {
    if (base == nullptr) { throw std::invalid_argument("nemochonk state: null backing buffer"); }
    if (capacity <= 0) {
        throw std::invalid_argument("nemochonk state: the capacity must be positive");
    }
    const DType kv_dtype = fp8_kv ? DType::FP8_E4M3FN : DType::BF16;
    const DType ik_dtype = fp8_indexer ? DType::FP8_E4M3FN : DType::BF16;
    SequenceState state;
    state.capacity = capacity;
    state.layers.resize(t.num_hidden_layers);
    std::size_t offset = 0;
    const auto next = [&](DType dtype, std::initializer_list<std::int32_t> shape) {
        offset = aligned(offset);
        Tensor tensor(base + offset, dtype, shape);
        offset += tensor.bytes();
        return tensor;
    };
    for (std::uint32_t layer = 0; layer < t.num_hidden_layers; ++layer) {
        LayerDecodeState& state_layer = state.layers[layer];
        if (t.layer_types[layer] == MixerKind::Gdp) {
            const auto& g = t.gdp;
            state_layer.q_conv = next(DType::BF16, {static_cast<std::int32_t>(g.key_width()), 3});
            state_layer.k_conv = next(DType::BF16, {static_cast<std::int32_t>(g.k_width()), 3});
            state_layer.v_conv = next(DType::BF16, {static_cast<std::int32_t>(g.v_width()), 3});
            state_layer.ssm = next(ssm_dtype, {128, static_cast<std::int32_t>(g.value_head_dim),
                                               static_cast<std::int32_t>(g.value_heads)});
        } else {
            if (allocate_kv) {
                state_layer.k_cache = next(kv_dtype, {static_cast<std::int32_t>(t.attention.key_width()),
                                                      capacity});
                state_layer.v_cache = next(kv_dtype, {static_cast<std::int32_t>(t.attention.key_width()),
                                                      capacity});
            }
            if (fp8_kv) {
                state_layer.k_scales = next(DType::FP32, {capacity});
                state_layer.v_scales = next(DType::FP32, {capacity});
            }
            if (allocate_kv) {
                state_layer.ik_cache = next(ik_dtype, {static_cast<std::int32_t>(t.indexer.head_dim),
                                                       capacity});
            }
            if (fp8_indexer) { state_layer.ik_scales = next(DType::FP32, {capacity}); }
            const std::int32_t coarse_cap = std::max<std::int32_t>(1, capacity / 8);
            state_layer.ik_coarse =
                next(DType::BF16, {static_cast<std::int32_t>(t.indexer.head_dim), coarse_cap});
            state_layer.cached_idx =
                next(DType::I32, {static_cast<std::int32_t>(t.indexer.top_k)});
        }
    }
    if (allocate_mtp) {
        if (allocate_kv) {
            state.mtp.k_cache  = next(DType::BF16, {static_cast<std::int32_t>(t.attention.key_width()), capacity});
            state.mtp.v_cache  = next(DType::BF16, {static_cast<std::int32_t>(t.attention.key_width()), capacity});
            state.mtp.ik_cache = next(ik_dtype, {static_cast<std::int32_t>(t.indexer.head_dim), capacity});
        }
        if (fp8_indexer) { state.mtp.ik_scales = next(DType::FP32, {capacity}); }
        const std::int32_t coarse_cap = std::max<std::int32_t>(1, capacity / 8);
        state.mtp.ik_coarse =
            next(DType::BF16, {static_cast<std::int32_t>(t.indexer.head_dim), coarse_cap});
        state.mtp.cached_idx = next(DType::I32, {static_cast<std::int32_t>(t.indexer.top_k)});
    }
    return state;
}

} // namespace infernix::models::nemochonk::execution
