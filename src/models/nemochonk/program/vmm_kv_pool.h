#pragma once

// Dynamic shared CUDA VMM physical KV pool for NemoChonk:
// - Reserves per-lane virtual address ranges up front for every pageable KV tensor (main trunk
//   DSA k_cache / v_cache / ik_cache, optional MTP k_cache / v_cache / ik_cache, and optional
//   DFlash2 full-attention K/V planes) so every device pointer remains stable for CUDA Graphs.
// - Preallocates one shared pool of physical 2 MiB-granularity CUmemGenericAllocationHandle chunks
//   sized to the configured `--kv-capacity` token budget.
// - Maps chunks onto active lanes on demand as sequences grow and recycles them back to the
//   shared freelist immediately when lanes finish, abort, cancel, or pause.
// - Provides a pure, CPU-testable `water_fill_kv_budgets()` helper for fair per-lane allocation.

#include "core/cyclic_kv_cache.h"
#include "models/nemochonk/config.h"
#include "models/nemochonk/execution/decode.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace infernix::models::nemochonk {

struct KvLaneDemand {
    std::uint32_t floor_tokens   = 0;
    std::uint32_t desired_tokens = 0;
    std::uint32_t mapped_tokens  = 0;
    bool active                  = false;
};

struct KvBudgetResult {
    bool feasible = false;
    std::vector<std::uint32_t> targets;
    std::uint32_t shortage_tokens = 0;
};

// Fair water-filling across active lanes inside `pool_chunks` physical chunks.
// `cost_fn(tokens)` must return the monotone non-decreasing physical chunk count needed by one
// lane for `tokens` tokens, with `cost_fn(0) == 0`.
[[nodiscard]] KvBudgetResult water_fill_kv_budgets(
    std::span<const KvLaneDemand> demands,
    std::uint32_t pool_chunks,
    std::uint32_t quantum_tokens,
    std::uint32_t max_context,
    const std::function<std::uint32_t(std::uint32_t)>& cost_fn);

struct VmmKvGeometry {
    std::uint64_t paged_bytes_per_token = 0;
    std::uint64_t pool_bytes            = 0;
    std::uint32_t pool_tokens           = 0;
    std::uint32_t pool_chunks           = 0;
    std::uint32_t min_quantum_tokens    = 0;
    std::size_t chunk_bytes             = 0;
};

// Computes exact paged KV bytes per token (main DSA + optional MTP + optional DFlash2 full layers).
[[nodiscard]] std::uint64_t nemochonk_paged_kv_bytes_per_token(
    const TextConfig& text,
    const std::optional<DFlash2Config>& dflash2,
    bool fp8_kv,
    bool fp8_indexer,
    bool include_mtp,
    bool include_dflash2_full) noexcept;

// Computes pool geometry for a requested token budget and device allocation granularity.
// Guarantees at least one full `max_context` sequence fits in the pool.
[[nodiscard]] VmmKvGeometry plan_nemochonk_vmm_kv(
    const TextConfig& text,
    const std::optional<DFlash2Config>& dflash2,
    std::uint32_t max_context,
    std::uint32_t requested_pool_tokens,
    std::size_t chunk_bytes,
    bool fp8_kv,
    bool fp8_indexer,
    bool include_mtp,
    bool include_dflash2_full);

class VmmKvPool {
public:
    VmmKvPool(int device,
              const TextConfig& text,
              const std::optional<DFlash2Config>& dflash2,
              std::uint32_t concurrency,
              std::uint32_t max_context,
              std::uint32_t requested_pool_tokens,
              bool fp8_kv,
              bool fp8_indexer,
              bool include_mtp,
              bool include_dflash2_full);
    ~VmmKvPool() noexcept;
    VmmKvPool(const VmmKvPool&)            = delete;
    VmmKvPool& operator=(const VmmKvPool&) = delete;

    // Attaches virtual address tensors for main DSA (+ optional MTP) onto `states`.
    void attach_sequence_states(std::span<execution::SequenceState> states) const;

    // Returns the CyclicKVCacheLayerView for a full-attention DFlash2 layer (null if sliding).
    [[nodiscard]] CyclicKVCacheLayerView dflash2_full_layer_view(std::size_t layer_index) const;

    // Returns the number of physical chunks required to hold `tokens` tokens on one lane.
    [[nodiscard]] std::uint32_t chunks_for_tokens(std::uint32_t tokens) const noexcept;

    // Returns the extra physical chunks needed to raise `lane` from its current mapping to `tokens`.
    [[nodiscard]] std::uint32_t additional_chunks_needed(std::uint32_t lane,
                                                         std::uint32_t tokens) const noexcept;

    // Maps enough physical chunks for `lane` to cover `target_tokens` (clamped to max_context).
    // Atomic: returns false without mutating mappings if the shared freelist lacks enough chunks.
    [[nodiscard]] bool ensure_lane_mapped(std::uint32_t lane, std::uint32_t target_tokens);

    // Synchronizes `stream` (only when `lane` has mapped chunks), unmaps all chunks of `lane`,
    // and returns their physical handles to the shared freelist.
    void release_lane(std::uint32_t lane, cudaStream_t stream) noexcept;

    // Releases every lane after synchronizing `stream`.
    void release_all(cudaStream_t stream) noexcept;

    [[nodiscard]] std::uint32_t max_context() const noexcept { return max_context_; }
    [[nodiscard]] std::uint32_t concurrency() const noexcept { return concurrency_; }
    [[nodiscard]] std::uint32_t pool_tokens() const noexcept { return geometry_.pool_tokens; }
    [[nodiscard]] std::uint64_t pool_bytes() const noexcept { return geometry_.pool_bytes; }
    [[nodiscard]] std::uint64_t paged_bytes_per_token() const noexcept {
        return geometry_.paged_bytes_per_token;
    }
    [[nodiscard]] std::size_t chunk_bytes() const noexcept { return chunk_bytes_; }
    [[nodiscard]] std::uint32_t total_chunks() const noexcept { return geometry_.pool_chunks; }
    [[nodiscard]] std::uint32_t free_chunks() const noexcept {
        return static_cast<std::uint32_t>(free_handles_.size());
    }
    [[nodiscard]] std::uint32_t mapped_chunks() const noexcept { return mapped_chunks_; }
    [[nodiscard]] std::uint32_t lane_mapped_chunks(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::uint32_t lane_mapped_tokens(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::uint32_t dflash2_full_padded_cap() const noexcept {
        return dflash2_full_padded_cap_;
    }

private:
    struct ReservedRange {
        CUdeviceptr base = 0;
        std::size_t size = 0;
    };

    struct TensorSpec {
        // Each lane holds `head_count` contiguous slices of `head_va_bytes` each (1 for DSA/MTP;
        // `kv_heads` for DFlash2 full-attention K or V planes).
        CUdeviceptr range_base    = 0;
        std::size_t row_bytes     = 0;
        std::uint32_t head_count  = 1;
        std::size_t head_va_bytes = 0;
        std::size_t lane_va_bytes = 0;
        std::uint32_t chunks_per_head = 0;
        DType dtype               = DType::FP8_E4M3FN;
        std::int32_t ne0          = 0;
        std::int32_t layer_index  = -1; // >=0 for trunk DSA layers, -1 for MTP, -2 for DFlash2
        enum class Kind : std::uint8_t { K, V, Ik, DFlashK, DFlashV } kind = Kind::K;
    };

    struct LaneBinding {
        std::vector<std::uint32_t> mapped_chunks_per_head;
        // Parallel to specs_: for each spec, flat vector [head * chunks_per_head + c] (0 = unmapped).
        std::vector<std::vector<CUmemGenericAllocationHandle>> handles;
        std::uint32_t mapped_tokens = 0;
        std::uint32_t total_chunks  = 0;
    };

    void release_lane_locked(std::uint32_t lane) noexcept;
    void cleanup_all() noexcept;
    [[nodiscard]] std::uint32_t spec_chunks_for_tokens(const TensorSpec& s,
                                                       std::uint32_t tokens) const noexcept;

    int device_                            = 0;
    TextConfig text_{};
    std::optional<DFlash2Config> dflash2_;
    std::uint32_t concurrency_             = 1;
    std::uint32_t max_context_             = 0;
    std::size_t chunk_bytes_               = 0;
    bool fp8_kv_                           = false;
    bool fp8_ik_                           = false;
    bool include_mtp_                      = false;
    bool include_dflash2_full_             = false;
    std::uint32_t dflash2_full_padded_cap_ = 0;
    VmmKvGeometry geometry_{};
    std::uint32_t mapped_chunks_           = 0;

    std::vector<ReservedRange> reserved_ranges_;
    std::vector<TensorSpec> specs_;
    std::vector<std::pair<std::size_t, std::size_t>> dflash2_full_spec_indices_; // layer -> (k, v)
    std::vector<LaneBinding> lanes_;
    std::vector<CUmemGenericAllocationHandle> free_handles_;
};

} // namespace infernix::models::nemochonk
