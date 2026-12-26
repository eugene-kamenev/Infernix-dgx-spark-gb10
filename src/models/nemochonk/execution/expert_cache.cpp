#include "models/nemochonk/execution/expert_cache.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::models::nemochonk::execution {
namespace {

constexpr std::uint32_t kNoFrame = std::numeric_limits<std::uint32_t>::max();

constexpr std::size_t align_up(std::size_t n, std::size_t align) noexcept {
    return (n + align - 1U) & ~(align - 1U);
}

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("nemochonk expert_cache: ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

} // namespace

std::uint64_t NemoChonkExpertCache::frame_bytes_for(const Config& config) noexcept {
    const std::size_t elems  = static_cast<std::size_t>(config.text.moe.intermediate) *
                               static_cast<std::size_t>(config.text.moe.latent);
    const std::size_t qbytes = align_up(elems / 2U, 256U);
    const std::size_t sbytes = align_up(elems / 32U, 256U);
    return static_cast<std::uint64_t>(2U * (qbytes + sbytes));
}

NemoChonkExpertCache::NemoChonkExpertCache(const Parameters& parameters, const Config& config,
                                           std::uint32_t num_frames)
    : moe_layers_(parameters.moe_layer_count),
      experts_per_layer_(config.text.moe.experts),
      top_k_(config.text.moe.top_k),
      num_frames_(num_frames),
      policy_(moe_layers_ * experts_per_layer_, num_frames_, /*halving_period=*/2048U) {
    if (moe_layers_ == 0 || experts_per_layer_ == 0) {
        throw std::invalid_argument("nemochonk expert_cache: model has no MoE layers");
    }
    if (num_frames_ < experts_per_layer_) {
        throw std::runtime_error(
            "nemochonk expert_cache: VRAM expert cache needs at least " +
            std::to_string(experts_per_layer_) + " frames (" +
            std::to_string((static_cast<std::uint64_t>(experts_per_layer_) *
                            frame_bytes_for(config)) >>
                           20) +
            " MiB), got " + std::to_string(num_frames_));
    }

    const std::size_t elems  = static_cast<std::size_t>(config.text.moe.intermediate) *
                               static_cast<std::size_t>(config.text.moe.latent);
    const std::size_t qbytes = align_up(elems / 2U, 256U);
    const std::size_t sbytes = align_up(elems / 32U, 256U);
    w1_qdata_off_            = 0;
    w1_scales_off_           = w1_qdata_off_ + qbytes;
    w2_qdata_off_            = w1_scales_off_ + sbytes;
    w2_scales_off_           = w2_qdata_off_ + qbytes;
    frame_bytes_             = w2_scales_off_ + sbytes;

    const std::size_t total_keys = static_cast<std::size_t>(moe_layers_) * experts_per_layer_;
    key_to_frame_.assign(total_keys, kNoFrame);
    free_frames_.resize(num_frames_);
    for (std::uint32_t f = 0; f < num_frames_; ++f) {
        free_frames_[f] = num_frames_ - 1U - f;
    }
    host_tables_.assign(total_keys * 4U, 0ULL);
    seen_.assign(experts_per_layer_, 0U);
    unique_keys_.reserve(experts_per_layer_);

    try {
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_slab_),
                              static_cast<std::size_t>(num_frames_) * frame_bytes_),
                   "cudaMalloc(slab)");
        check_cuda(cudaMallocHost(reinterpret_cast<void**>(&h_table_stage_),
                                  static_cast<std::size_t>(experts_per_layer_) * 4U *
                                      sizeof(std::uint64_t)),
                   "cudaMallocHost(table_stage)");
        ensure_idx_buffer(static_cast<std::size_t>(top_k_) * 4096U);
        check_cuda(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking),
                   "cudaStreamCreateWithFlags");
        check_cuda(cudaEventCreateWithFlags(&router_done_, cudaEventDisableTiming),
                   "cudaEventCreateWithFlags(router_done)");
        check_cuda(cudaEventCreateWithFlags(&copy_done_, cudaEventDisableTiming),
                   "cudaEventCreateWithFlags(copy_done)");
    } catch (...) {
        if (copy_done_ != nullptr) { cudaEventDestroy(copy_done_); }
        if (router_done_ != nullptr) { cudaEventDestroy(router_done_); }
        if (copy_stream_ != nullptr) { cudaStreamDestroy(copy_stream_); }
        if (h_idx_ != nullptr) { cudaFreeHost(h_idx_); }
        if (h_table_stage_ != nullptr) { cudaFreeHost(h_table_stage_); }
        if (d_slab_ != nullptr) { cudaFree(d_slab_); }
        throw;
    }
}

NemoChonkExpertCache::~NemoChonkExpertCache() noexcept {
    if (copy_stream_ != nullptr) { cudaStreamSynchronize(copy_stream_); }
    if (copy_done_ != nullptr) { cudaEventDestroy(copy_done_); }
    if (router_done_ != nullptr) { cudaEventDestroy(router_done_); }
    if (copy_stream_ != nullptr) { cudaStreamDestroy(copy_stream_); }
    if (h_idx_ != nullptr) { cudaFreeHost(h_idx_); }
    if (h_table_stage_ != nullptr) { cudaFreeHost(h_table_stage_); }
    if (d_slab_ != nullptr) { cudaFree(d_slab_); }
}

void NemoChonkExpertCache::ensure_idx_buffer(std::size_t count) {
    if (count <= h_idx_capacity_) { return; }
    if (h_idx_ != nullptr) {
        cudaFreeHost(h_idx_);
        h_idx_          = nullptr;
        h_idx_capacity_ = 0;
    }
    check_cuda(cudaMallocHost(reinterpret_cast<void**>(&h_idx_), count * sizeof(std::int32_t)),
               "cudaMallocHost(idx)");
    h_idx_capacity_ = count;
}

void NemoChonkExpertCache::prepare_layer_experts(const MoeParameters& m, const Tensor& d_idx,
                                                 std::int32_t tokens,
                                                 cudaStream_t compute_stream) {
    if (!m.offloaded || tokens <= 0) { return; }
    const std::size_t k =
        d_idx.ne[0] > 0 ? static_cast<std::size_t>(d_idx.ne[0]) : static_cast<std::size_t>(top_k_);
    const std::size_t count = k * static_cast<std::size_t>(tokens);
    ensure_idx_buffer(count);

    // Copy routed expert IDs back to host and wait for the router kernel to complete.
    check_cuda(cudaMemcpyAsync(h_idx_, d_idx.data, count * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, compute_stream),
               "cudaMemcpyAsync(idx D2H)");
    check_cuda(cudaEventRecord(router_done_, compute_stream), "cudaEventRecord(router_done)");
    check_cuda(cudaEventSynchronize(router_done_), "cudaEventSynchronize(router_done)");

    // Deduplicate expert IDs for this layer.
    const std::uint32_t key_base = m.moe_layer_idx * experts_per_layer_;
    unique_keys_.clear();
    for (std::size_t i = 0; i < count; ++i) {
        const std::int32_t e = h_idx_[i];
        if (e < 0 || static_cast<std::uint32_t>(e) >= experts_per_layer_) { continue; }
        const auto ue = static_cast<std::uint32_t>(e);
        if (seen_[ue] == 0U) {
            seen_[ue] = 1U;
            unique_keys_.push_back(key_base + ue);
        }
    }
    for (const std::uint32_t key : unique_keys_) {
        seen_[key - key_base] = 0U;
    }
    if (unique_keys_.empty()) { return; }

    policy_.step(unique_keys_, step_);
    routed_     += unique_keys_.size();
    hits_       += step_.hits.size();
    promotions_ += step_.admitted.size();

    if (step_.admitted.empty()) { return; }

    // Ensure any previous compute on evicted frames has finished before overwriting them.
    check_cuda(cudaStreamWaitEvent(copy_stream_, router_done_, 0),
               "cudaStreamWaitEvent(copy_stream, router_done)");

    for (const std::uint32_t victim : step_.victims) {
        const std::uint32_t f = key_to_frame_[victim];
        if (f != kNoFrame) {
            key_to_frame_[victim] = kNoFrame;
            free_frames_.push_back(f);
        }
    }

    for (const std::uint32_t key : step_.admitted) {
        if (free_frames_.empty()) {
            throw std::runtime_error("nemochonk expert_cache: frame pool exhausted");
        }
        const std::uint32_t f = free_frames_.back();
        free_frames_.pop_back();
        key_to_frame_[key] = f;

        const std::uint32_t e = key - key_base;
        const HostExpertView& hv = m.host_experts[e];
        std::byte* frame_base = d_slab_ + static_cast<std::size_t>(f) * frame_bytes_;
        std::byte* d_w1_q     = frame_base + w1_qdata_off_;
        std::byte* d_w1_s     = frame_base + w1_scales_off_;
        std::byte* d_w2_q     = frame_base + w2_qdata_off_;
        std::byte* d_w2_s     = frame_base + w2_scales_off_;

        check_cuda(cudaMemcpyAsync(d_w1_q, hv.w1_qdata, hv.w1_qdata_bytes,
                                   cudaMemcpyHostToDevice, copy_stream_),
                   "cudaMemcpyAsync(w1_qdata)");
        check_cuda(cudaMemcpyAsync(d_w1_s, hv.w1_scales, hv.w1_scales_bytes,
                                   cudaMemcpyHostToDevice, copy_stream_),
                   "cudaMemcpyAsync(w1_scales)");
        check_cuda(cudaMemcpyAsync(d_w2_q, hv.w2_qdata, hv.w2_qdata_bytes,
                                   cudaMemcpyHostToDevice, copy_stream_),
                   "cudaMemcpyAsync(w2_qdata)");
        check_cuda(cudaMemcpyAsync(d_w2_s, hv.w2_scales, hv.w2_scales_bytes,
                                   cudaMemcpyHostToDevice, copy_stream_),
                   "cudaMemcpyAsync(w2_scales)");

        const std::size_t t_off = static_cast<std::size_t>(key) * 4U;
        host_tables_[t_off + 0U] = reinterpret_cast<std::uint64_t>(d_w1_q);
        host_tables_[t_off + 1U] = reinterpret_cast<std::uint64_t>(d_w1_s);
        host_tables_[t_off + 2U] = reinterpret_cast<std::uint64_t>(d_w2_q);
        host_tables_[t_off + 3U] = reinterpret_cast<std::uint64_t>(d_w2_s);
    }

    const std::size_t layer_table_words = static_cast<std::size_t>(experts_per_layer_) * 4U;
    const std::size_t layer_table_bytes = layer_table_words * sizeof(std::uint64_t);
    std::memcpy(h_table_stage_, host_tables_.data() + static_cast<std::size_t>(key_base) * 4U,
                layer_table_bytes);
    check_cuda(cudaMemcpyAsync(m.expert_table.data, h_table_stage_, layer_table_bytes,
                               cudaMemcpyHostToDevice, copy_stream_),
               "cudaMemcpyAsync(expert_table)");
    check_cuda(cudaEventRecord(copy_done_, copy_stream_), "cudaEventRecord(copy_done)");
    check_cuda(cudaStreamWaitEvent(compute_stream, copy_done_, 0),
               "cudaStreamWaitEvent(compute_stream, copy_done)");
}

ExpertCacheTotals NemoChonkExpertCache::totals() const noexcept {
    ExpertCacheTotals out;
    out.frames     = num_frames_;
    out.routed     = routed_;
    out.hits       = hits_;
    out.promotions = promotions_;
    out.landed     = 0;
    out.cpu_served = 0;
    return out;
}

} // namespace infernix::models::nemochonk::execution
