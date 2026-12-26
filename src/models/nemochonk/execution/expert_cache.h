#pragma once

// VRAM LFRU expert cache for host-pinned NemoChonk MXFP4 routed experts.
//
// Each MoE layer (trunk + MTP) has `experts_per_layer` (512) routed MXFP4 experts stored in
// pinned host memory (`MoeParameters::host_experts`). The cache owns a contiguous VRAM slab of
// `num_frames` expert frames and patches each layer's `expert_table` device pointer table before
// `mxfp4_moe_batch` / `mxfp4_moe_prefill` launches.

#include "core/tensor.h"
#include "infernix/types.h"
#include "models/nemochonk/config.h"
#include "models/nemochonk/execution/parameters.h"
#include "runtime/expert_offload/expert_cache.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace infernix::models::nemochonk::execution {

class NemoChonkExpertCache {
public:
    // Exact byte size of one aligned expert frame in VRAM for this model's MoE geometry.
    [[nodiscard]] static std::uint64_t frame_bytes_for(const Config& config) noexcept;

    NemoChonkExpertCache(const Parameters& parameters, const Config& config, std::uint32_t num_frames);
    ~NemoChonkExpertCache() noexcept;

    NemoChonkExpertCache(const NemoChonkExpertCache&)            = delete;
    NemoChonkExpertCache& operator=(const NemoChonkExpertCache&) = delete;

    // Ensure every routed expert in `d_idx` ([top_k, tokens] on `compute_stream`) is resident in
    // VRAM and recorded in `m.expert_table` before `compute_stream` runs the MoE kernel.
    void prepare_layer_experts(const MoeParameters& m, const Tensor& d_idx, std::int32_t tokens,
                               cudaStream_t compute_stream);

    [[nodiscard]] std::uint32_t frame_count() const noexcept { return num_frames_; }
    [[nodiscard]] std::uint64_t vram_bytes() const noexcept {
        return static_cast<std::uint64_t>(num_frames_) * frame_bytes_;
    }
    [[nodiscard]] ExpertCacheTotals totals() const noexcept;

private:
    void ensure_idx_buffer(std::size_t count);

    std::uint32_t moe_layers_        = 0;
    std::uint32_t experts_per_layer_ = 0;
    std::uint32_t top_k_             = 0;
    std::uint32_t num_frames_        = 0;

    std::size_t w1_qdata_off_  = 0;
    std::size_t w1_scales_off_ = 0;
    std::size_t w2_qdata_off_  = 0;
    std::size_t w2_scales_off_ = 0;
    std::size_t frame_bytes_   = 0;

    std::byte* d_slab_            = nullptr;
    std::int32_t* h_idx_          = nullptr;
    std::size_t h_idx_capacity_   = 0;
    std::uint64_t* h_table_stage_ = nullptr;

    cudaStream_t copy_stream_  = nullptr;
    cudaEvent_t router_done_   = nullptr;
    cudaEvent_t copy_done_     = nullptr;

    runtime::expert_offload::expert_cache::LfruPolicy policy_;
    runtime::expert_offload::expert_cache::LfruPolicy::Step step_;
    std::vector<std::uint32_t> key_to_frame_;
    std::vector<std::uint32_t> free_frames_;
    std::vector<std::uint64_t> host_tables_;
    std::vector<std::uint8_t> seen_;
    std::vector<std::uint32_t> unique_keys_;

    std::uint64_t routed_     = 0;
    std::uint64_t hits_       = 0;
    std::uint64_t promotions_ = 0;
};

} // namespace infernix::models::nemochonk::execution
