#include "models/nemochonk/program/vmm_kv_pool.h"

#include "core/cuda_vmm.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::models::nemochonk {
namespace {

std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    if (alignment == 0) { return value; }
    return (value + alignment - 1U) / alignment * alignment;
}

std::uint32_t ceil_div_u64_to_u32(std::uint64_t num, std::uint64_t den) {
    if (den == 0) { throw std::invalid_argument("nemochonk vmm kv: zero denominator"); }
    const std::uint64_t q = (num + den - 1ULL) / den;
    if (q > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("nemochonk vmm kv: value exceeds uint32");
    }
    return static_cast<std::uint32_t>(q);
}

std::uint32_t round_up_quantum(std::uint32_t tokens, std::uint32_t quantum,
                               std::uint32_t max_context) noexcept {
    if (tokens == 0) { return 0; }
    const std::uint32_t clamped = std::min(tokens, max_context);
    if (quantum <= 1U) { return clamped; }
    const std::uint64_t rounded =
        (static_cast<std::uint64_t>(clamped) + quantum - 1ULL) / quantum * quantum;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(rounded, max_context));
}

std::uint64_t single_lane_exact_chunks(const TextConfig& text,
                                       const std::optional<DFlash2Config>& dflash2,
                                       std::uint32_t tokens,
                                       std::size_t chunk_bytes,
                                       bool fp8_kv,
                                       bool fp8_indexer,
                                       bool include_mtp,
                                       bool include_dflash2_full) {
    if (tokens == 0) { return 0; }
    const std::uint64_t kv_row = static_cast<std::uint64_t>(text.attention.key_width()) * (fp8_kv ? 1ULL : 2ULL);
    const std::uint64_t ik_row = static_cast<std::uint64_t>(text.indexer.head_dim) * (fp8_indexer ? 1ULL : 2ULL);
    const std::uint64_t kv_c   = (static_cast<std::uint64_t>(tokens) * kv_row + chunk_bytes - 1ULL) / chunk_bytes;
    const std::uint64_t ik_c   = (static_cast<std::uint64_t>(tokens) * ik_row + chunk_bytes - 1ULL) / chunk_bytes;
    std::uint64_t total        = 0;
    for (std::uint32_t l = 0; l < text.num_hidden_layers; ++l) {
        if (text.layer_types[l] == MixerKind::Gdp) { continue; }
        total += 2ULL * kv_c + ik_c;
    }
    if (include_mtp) {
        const std::uint64_t mkv_row = static_cast<std::uint64_t>(text.attention.key_width()) * 2ULL;
        const std::uint64_t mkv_c   = (static_cast<std::uint64_t>(tokens) * mkv_row + chunk_bytes - 1ULL) / chunk_bytes;
        total += 2ULL * mkv_c + ik_c;
    }
    if (include_dflash2_full && dflash2.has_value()) {
        const auto& dc          = *dflash2;
        const std::uint64_t row = static_cast<std::uint64_t>(dc.attention.head_dim) * 2ULL;
        const std::uint64_t c   = (static_cast<std::uint64_t>(tokens) * row + chunk_bytes - 1ULL) / chunk_bytes;
        for (std::size_t l = 0; l < dc.layers; ++l) {
            if (!dc.layer_is_sliding[l]) {
                total += 2ULL * static_cast<std::uint64_t>(dc.attention.kv_heads) * c;
            }
        }
    }
    return total;
}

std::uint32_t compute_dflash2_padded_cap(const DFlash2Config& dc, std::uint32_t max_context,
                                         std::size_t chunk_bytes) {
    const std::size_t row_bytes = static_cast<std::size_t>(dc.attention.head_dim) * 2U;
    std::size_t quantum_toks    = std::max<std::size_t>(32U, chunk_bytes / row_bytes);
    if (chunk_bytes % row_bytes != 0) {
        throw std::invalid_argument("nemochonk vmm kv: DFlash2 row bytes do not divide VMM granularity");
    }
    const std::size_t padded = align_up(std::max<std::size_t>(max_context, 32U), quantum_toks);
    if (padded > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("nemochonk vmm kv: DFlash2 padded capacity exceeds int32");
    }
    return static_cast<std::uint32_t>(padded);
}

} // namespace

KvBudgetResult water_fill_kv_budgets(
    std::span<const KvLaneDemand> demands,
    std::uint32_t pool_chunks,
    std::uint32_t quantum_tokens,
    std::uint32_t max_context,
    const std::function<std::uint32_t(std::uint32_t)>& cost_fn) {
    KvBudgetResult out;
    out.targets.assign(demands.size(), 0U);
    if (demands.empty()) {
        out.feasible = true;
        return out;
    }

    const std::uint32_t q = std::max<std::uint32_t>(1U, quantum_tokens);
    std::vector<std::uint32_t> desired(demands.size(), 0U);
    std::uint64_t used_chunks = 0;
    for (std::size_t i = 0; i < demands.size(); ++i) {
        if (!demands[i].active) { continue; }
        const std::uint32_t fl = round_up_quantum(demands[i].floor_tokens, q, max_context);
        const std::uint32_t ds = round_up_quantum(
            std::max(demands[i].desired_tokens, fl), q, max_context);
        out.targets[i] = fl;
        desired[i]     = ds;
        used_chunks += cost_fn(fl);
    }

    if (used_chunks > pool_chunks) {
        out.feasible = false;
        const std::uint64_t deficit_chunks = used_chunks - pool_chunks;
        const std::uint32_t one_q = std::max<std::uint32_t>(1U, cost_fn(q));
        const std::uint64_t est_toks = (deficit_chunks + one_q - 1ULL) / one_q * q;
        out.shortage_tokens = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(std::max<std::uint64_t>(est_toks, 1ULL),
                                    std::numeric_limits<std::uint32_t>::max()));
        return out;
    }

    out.feasible = true;
    // Water-fill one quantum at a time to the active lane with the smallest current target
    // (tie-breaking by lane index) until no hungry lane can take another quantum.
    while (true) {
        std::size_t best_lane    = demands.size();
        std::uint32_t best_toks  = std::numeric_limits<std::uint32_t>::max();
        std::uint32_t best_delta = 0;
        for (std::size_t i = 0; i < demands.size(); ++i) {
            if (!demands[i].active || out.targets[i] >= desired[i]) { continue; }
            const std::uint32_t next_toks = std::min(desired[i], out.targets[i] + q);
            const std::uint32_t cur_cost  = cost_fn(out.targets[i]);
            const std::uint32_t nxt_cost  = cost_fn(next_toks);
            const std::uint32_t delta     = nxt_cost > cur_cost ? nxt_cost - cur_cost : 0U;
            if (used_chunks + delta > pool_chunks) { continue; }
            if (out.targets[i] < best_toks) {
                best_toks  = out.targets[i];
                best_lane  = i;
                best_delta = delta;
            }
        }
        if (best_lane == demands.size()) { break; }
        out.targets[best_lane] = std::min(desired[best_lane], out.targets[best_lane] + q);
        used_chunks += best_delta;
    }
    return out;
}

std::uint64_t nemochonk_paged_kv_bytes_per_token(
    const TextConfig& text,
    const std::optional<DFlash2Config>& dflash2,
    bool fp8_kv,
    bool fp8_indexer,
    bool include_mtp,
    bool include_dflash2_full) noexcept {
    const std::uint64_t kv_row = static_cast<std::uint64_t>(text.attention.key_width()) * (fp8_kv ? 1ULL : 2ULL);
    const std::uint64_t ik_row = static_cast<std::uint64_t>(text.indexer.head_dim) * (fp8_indexer ? 1ULL : 2ULL);
    std::uint64_t bpt          = 0;
    for (std::uint32_t l = 0; l < text.num_hidden_layers; ++l) {
        if (text.layer_types[l] == MixerKind::Gdp) { continue; }
        bpt += 2ULL * kv_row + ik_row;
    }
    if (include_mtp) {
        const std::uint64_t mkv_row = static_cast<std::uint64_t>(text.attention.key_width()) * 2ULL;
        bpt += 2ULL * mkv_row + ik_row;
    }
    if (include_dflash2_full && dflash2.has_value()) {
        const auto& dc = *dflash2;
        for (std::size_t l = 0; l < dc.layers; ++l) {
            if (!dc.layer_is_sliding[l]) {
                bpt += static_cast<std::uint64_t>(dc.attention.kv_heads) *
                       static_cast<std::uint64_t>(dc.attention.head_dim) * 4ULL;
            }
        }
    }
    return bpt;
}

VmmKvGeometry plan_nemochonk_vmm_kv(
    const TextConfig& text,
    const std::optional<DFlash2Config>& dflash2,
    std::uint32_t max_context,
    std::uint32_t requested_pool_tokens,
    std::size_t chunk_bytes,
    bool fp8_kv,
    bool fp8_indexer,
    bool include_mtp,
    bool include_dflash2_full) {
    if (max_context == 0 || chunk_bytes == 0) {
        throw std::invalid_argument("nemochonk vmm kv: invalid max_context or chunk_bytes");
    }
    VmmKvGeometry g;
    g.chunk_bytes           = chunk_bytes;
    g.paged_bytes_per_token = nemochonk_paged_kv_bytes_per_token(
        text, dflash2, fp8_kv, fp8_indexer, include_mtp, include_dflash2_full);
    const std::uint64_t kv_row = static_cast<std::uint64_t>(text.attention.key_width()) * (fp8_kv ? 1ULL : 2ULL);
    g.min_quantum_tokens       = kv_row > 0 ? ceil_div_u64_to_u32(chunk_bytes, kv_row) : 1U;
    const std::uint32_t target_tokens =
        requested_pool_tokens > 0 ? std::max(requested_pool_tokens, max_context) : max_context;
    const std::uint64_t by_tokens =
        (static_cast<std::uint64_t>(target_tokens) * g.paged_bytes_per_token + chunk_bytes - 1ULL) /
        chunk_bytes;
    const std::uint64_t one_lane_min = single_lane_exact_chunks(
        text, dflash2, max_context, chunk_bytes, fp8_kv, fp8_indexer, include_mtp, include_dflash2_full);
    // Guarantee that every full `max_context` sequence implied by `target_tokens` fits even when
    // `max_context` is smaller than one 2 MiB VMM page per tensor (e.g. 128-token unit tests).
    const std::uint64_t full_lanes_implied =
        std::max<std::uint64_t>(1ULL, static_cast<std::uint64_t>(target_tokens) / max_context);
    const std::uint64_t chunks = std::max(by_tokens, full_lanes_implied * one_lane_min);
    if (chunks > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("nemochonk vmm kv: chunk count exceeds uint32");
    }
    g.pool_chunks = static_cast<std::uint32_t>(chunks);
    g.pool_bytes  = chunks * static_cast<std::uint64_t>(chunk_bytes);
    g.pool_tokens = target_tokens;
    return g;
}

VmmKvPool::VmmKvPool(int device,
                     const TextConfig& text,
                     const std::optional<DFlash2Config>& dflash2,
                     std::uint32_t concurrency,
                     std::uint32_t max_context,
                     std::uint32_t requested_pool_tokens,
                     bool fp8_kv,
                     bool fp8_indexer,
                     bool include_mtp,
                     bool include_dflash2_full)
    : device_(device),
      text_(text),
      dflash2_(dflash2),
      concurrency_(std::max<std::uint32_t>(1U, concurrency)),
      max_context_(max_context),
      fp8_kv_(fp8_kv),
      fp8_ik_(fp8_indexer),
      include_mtp_(include_mtp),
      include_dflash2_full_(include_dflash2_full && dflash2.has_value()) {
    if (!vmm::supported(device_)) {
        throw std::runtime_error("nemochonk vmm kv: device lacks CUDA virtual memory management support");
    }
    chunk_bytes_ = vmm::granularity(device_);
    if (chunk_bytes_ == 0) {
        throw std::runtime_error("nemochonk vmm kv: device returned zero VMM allocation granularity");
    }
    geometry_ = plan_nemochonk_vmm_kv(text_, dflash2_, max_context_, requested_pool_tokens,
                                      chunk_bytes_, fp8_kv_, fp8_ik_, include_mtp_,
                                      include_dflash2_full_);

    const auto add_dsa_specs = [&](std::int32_t layer_index, bool is_mtp) {
        const bool kv_is_fp8      = is_mtp ? false : fp8_kv_;
        const DType kv_dtype      = kv_is_fp8 ? DType::FP8_E4M3FN : DType::BF16;
        const DType ik_dtype      = fp8_ik_ ? DType::FP8_E4M3FN : DType::BF16;
        const std::size_t kv_row  = static_cast<std::size_t>(text_.attention.key_width()) * (kv_is_fp8 ? 1U : 2U);
        const std::size_t ik_row  = static_cast<std::size_t>(text_.indexer.head_dim) * (fp8_ik_ ? 1U : 2U);
        const auto add_one = [&](TensorSpec::Kind kind, DType dtype, std::int32_t ne0, std::size_t row) {
            const std::size_t head_va = align_up(static_cast<std::size_t>(max_context_) * row, chunk_bytes_);
            const std::size_t lane_va = head_va;
            const std::size_t total_va = lane_va * concurrency_;
            CUdeviceptr base = 0;
            vmm::check(cuMemAddressReserve(&base, total_va, chunk_bytes_, 0, 0),
                       "nemochonk vmm kv: cuMemAddressReserve");
            reserved_ranges_.push_back(ReservedRange{base, total_va});
            TensorSpec s;
            s.range_base      = base;
            s.row_bytes       = row;
            s.head_count      = 1U;
            s.head_va_bytes   = head_va;
            s.lane_va_bytes   = lane_va;
            s.chunks_per_head = static_cast<std::uint32_t>(head_va / chunk_bytes_);
            s.dtype           = dtype;
            s.ne0             = ne0;
            s.layer_index     = layer_index;
            s.kind            = kind;
            specs_.push_back(s);
        };
        add_one(TensorSpec::Kind::K, kv_dtype, static_cast<std::int32_t>(text_.attention.key_width()), kv_row);
        add_one(TensorSpec::Kind::V, kv_dtype, static_cast<std::int32_t>(text_.attention.key_width()), kv_row);
        add_one(TensorSpec::Kind::Ik, ik_dtype, static_cast<std::int32_t>(text_.indexer.head_dim), ik_row);
    };

    try {
        for (std::uint32_t l = 0; l < text_.num_hidden_layers; ++l) {
            if (text_.layer_types[l] == MixerKind::Gdp) { continue; }
            add_dsa_specs(static_cast<std::int32_t>(l), false);
        }
        if (include_mtp_) { add_dsa_specs(-1, true); }
        if (include_dflash2_full_ && dflash2_.has_value()) {
            const auto& dc = *dflash2_;
            dflash2_full_spec_indices_.assign(dc.layers, {std::numeric_limits<std::size_t>::max(),
                                                          std::numeric_limits<std::size_t>::max()});
            bool any_full = false;
            for (std::size_t l = 0; l < dc.layers; ++l) {
                if (!dc.layer_is_sliding[l]) {
                    any_full = true;
                    break;
                }
            }
            if (any_full) {
                dflash2_full_padded_cap_ = compute_dflash2_padded_cap(dc, max_context_, chunk_bytes_);
                const std::size_t row    = static_cast<std::size_t>(dc.attention.head_dim) * 2U;
                const std::size_t head_va = static_cast<std::size_t>(dflash2_full_padded_cap_) * row;
                const std::size_t lane_va = head_va * dc.attention.kv_heads;
                const std::size_t total_va = lane_va * concurrency_;
                for (std::size_t l = 0; l < dc.layers; ++l) {
                    if (dc.layer_is_sliding[l]) { continue; }
                    const auto add_plane = [&](TensorSpec::Kind kind, DType dtype) -> std::size_t {
                        CUdeviceptr base = 0;
                        vmm::check(cuMemAddressReserve(&base, total_va, chunk_bytes_, 0, 0),
                                   "nemochonk vmm kv: cuMemAddressReserve(dflash2)");
                        reserved_ranges_.push_back(ReservedRange{base, total_va});
                        TensorSpec s;
                        s.range_base      = base;
                        s.row_bytes       = row;
                        s.head_count      = dc.attention.kv_heads;
                        s.head_va_bytes   = head_va;
                        s.lane_va_bytes   = lane_va;
                        s.chunks_per_head = static_cast<std::uint32_t>(head_va / chunk_bytes_);
                        s.dtype           = dtype;
                        s.ne0             = static_cast<std::int32_t>(dc.attention.head_dim);
                        s.layer_index     = static_cast<std::int32_t>(l);
                        s.kind            = kind;
                        const std::size_t idx = specs_.size();
                        specs_.push_back(s);
                        return idx;
                    };
                    const std::size_t ki = add_plane(TensorSpec::Kind::DFlashK, DType::BF16);
                    const std::size_t vi = add_plane(TensorSpec::Kind::DFlashV, DType::FP16);
                    dflash2_full_spec_indices_[l] = {ki, vi};
                }
            }
        }

        lanes_.resize(concurrency_);
        for (auto& lane : lanes_) {
            lane.mapped_chunks_per_head.assign(specs_.size(), 0U);
            lane.handles.resize(specs_.size());
            for (std::size_t s = 0; s < specs_.size(); ++s) {
                lane.handles[s].assign(
                    static_cast<std::size_t>(specs_[s].head_count) * specs_[s].chunks_per_head, 0);
            }
        }

        const CUmemAllocationProp prop = vmm::device_prop(device_);
        free_handles_.reserve(geometry_.pool_chunks);
        for (std::uint32_t i = 0; i < geometry_.pool_chunks; ++i) {
            CUmemGenericAllocationHandle handle{};
            const CUresult rc = cuMemCreate(&handle, chunk_bytes_, &prop, 0);
            if (rc != CUDA_SUCCESS) {
                const char* name = nullptr;
                (void)cuGetErrorName(rc, &name);
                throw std::runtime_error(
                    std::string("nemochonk vmm kv: cuMemCreate failed at chunk ") +
                    std::to_string(i) + "/" + std::to_string(geometry_.pool_chunks) + " (" +
                    std::to_string(geometry_.pool_bytes >> 20) + " MiB pool): " +
                    (name != nullptr ? name : "unknown CUresult"));
            }
            free_handles_.push_back(handle);
        }
    } catch (...) {
        cleanup_all();
        throw;
    }
}

VmmKvPool::~VmmKvPool() noexcept { cleanup_all(); }

void VmmKvPool::cleanup_all() noexcept {
    for (std::uint32_t lane = 0; lane < lanes_.size(); ++lane) { release_lane_locked(lane); }
    for (CUmemGenericAllocationHandle h : free_handles_) {
        if (h != 0) { (void)cuMemRelease(h); }
    }
    free_handles_.clear();
    for (const auto& r : reserved_ranges_) {
        if (r.base != 0) { (void)cuMemAddressFree(r.base, r.size); }
    }
    reserved_ranges_.clear();
}

void VmmKvPool::attach_sequence_states(std::span<execution::SequenceState> states) const {
    if (states.size() != concurrency_) {
        throw std::invalid_argument("nemochonk vmm kv: state count does not match concurrency");
    }
    const std::int32_t cap = static_cast<std::int32_t>(max_context_);
    for (std::uint32_t lane = 0; lane < concurrency_; ++lane) {
        auto& st = states[lane];
        for (const auto& s : specs_) {
            if (s.kind == TensorSpec::Kind::DFlashK || s.kind == TensorSpec::Kind::DFlashV) {
                continue;
            }
            void* ptr = reinterpret_cast<void*>(s.range_base + s.lane_va_bytes * lane);
            Tensor t(ptr, s.dtype, {s.ne0, cap});
            execution::LayerDecodeState& dst =
                s.layer_index >= 0 ? st.layers[static_cast<std::size_t>(s.layer_index)] : st.mtp;
            switch (s.kind) {
            case TensorSpec::Kind::K: dst.k_cache = t; break;
            case TensorSpec::Kind::V: dst.v_cache = t; break;
            case TensorSpec::Kind::Ik: dst.ik_cache = t; break;
            default: break;
            }
        }
    }
}

CyclicKVCacheLayerView VmmKvPool::dflash2_full_layer_view(std::size_t layer_index) const {
    CyclicKVCacheLayerView view{};
    if (layer_index >= dflash2_full_spec_indices_.size() || !dflash2_.has_value()) { return view; }
    const auto [ki, vi] = dflash2_full_spec_indices_[layer_index];
    if (ki == std::numeric_limits<std::size_t>::max()) { return view; }
    const auto& dc        = *dflash2_;
    const std::int32_t d  = static_cast<std::int32_t>(dc.attention.head_dim);
    const std::int32_t hk = static_cast<std::int32_t>(dc.attention.kv_heads);
    const std::int32_t p  = static_cast<std::int32_t>(dflash2_full_padded_cap_);
    const std::int32_t l  = static_cast<std::int32_t>(concurrency_);
    view.k = Tensor(reinterpret_cast<void*>(specs_[ki].range_base), DType::BF16, {d, p, hk, l});
    view.v = Tensor(reinterpret_cast<void*>(specs_[vi].range_base), DType::FP16, {d, p, hk, l});
    view.capacity        = max_context_;
    view.padded_capacity = dflash2_full_padded_cap_;
    view.num_kv_heads    = dc.attention.kv_heads;
    view.head_dim        = dc.attention.head_dim;
    view.lane_capacity   = l;
    return view;
}

std::uint32_t VmmKvPool::spec_chunks_for_tokens(const TensorSpec& s,
                                                std::uint32_t tokens) const noexcept {
    if (tokens == 0) { return 0U; }
    const std::uint32_t clamped = std::min(tokens, max_context_);
    const std::uint64_t bytes   = static_cast<std::uint64_t>(clamped) * s.row_bytes;
    const std::uint64_t need    = (bytes + chunk_bytes_ - 1ULL) / chunk_bytes_;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(need, s.chunks_per_head));
}

std::uint32_t VmmKvPool::chunks_for_tokens(std::uint32_t tokens) const noexcept {
    std::uint32_t total = 0U;
    for (const auto& s : specs_) {
        total += spec_chunks_for_tokens(s, tokens) * s.head_count;
    }
    return total;
}

std::uint32_t VmmKvPool::additional_chunks_needed(std::uint32_t lane,
                                                  std::uint32_t tokens) const noexcept {
    if (lane >= lanes_.size()) { return 0U; }
    const auto& lb     = lanes_[lane];
    std::uint32_t need = 0U;
    for (std::size_t si = 0; si < specs_.size(); ++si) {
        const auto& s        = specs_[si];
        const std::uint32_t want = spec_chunks_for_tokens(s, tokens);
        const std::uint32_t have = lb.mapped_chunks_per_head[si];
        if (want > have) { need += (want - have) * s.head_count; }
    }
    return need;
}

bool VmmKvPool::ensure_lane_mapped(std::uint32_t lane, std::uint32_t target_tokens) {
    if (lane >= lanes_.size()) {
        throw std::out_of_range("nemochonk vmm kv: lane index out of range");
    }
    const std::uint32_t clamped = std::min(target_tokens, max_context_);
    if (clamped == 0U) { return true; }
    const std::uint32_t need = additional_chunks_needed(lane, clamped);
    if (need == 0U) {
        lanes_[lane].mapped_tokens = std::max(lanes_[lane].mapped_tokens, clamped);
        return true;
    }
    if (need > free_handles_.size()) { return false; }

    auto& lb = lanes_[lane];
    struct MappedRecord {
        std::size_t spec_idx;
        std::uint32_t head;
        std::uint32_t chunk;
        CUdeviceptr va;
        CUmemGenericAllocationHandle handle;
    };
    std::vector<MappedRecord> added;
    added.reserve(need);

    try {
        for (std::size_t si = 0; si < specs_.size(); ++si) {
            const auto& s            = specs_[si];
            const std::uint32_t want = spec_chunks_for_tokens(s, clamped);
            const std::uint32_t have = lb.mapped_chunks_per_head[si];
            if (want <= have) { continue; }
            for (std::uint32_t h = 0; h < s.head_count; ++h) {
                const CUdeviceptr hbase =
                    s.range_base + s.lane_va_bytes * lane + s.head_va_bytes * h;
                for (std::uint32_t c = have; c < want; ++c) {
                    const CUmemGenericAllocationHandle handle = free_handles_.back();
                    free_handles_.pop_back();
                    const CUdeviceptr va = hbase + static_cast<std::size_t>(c) * chunk_bytes_;
                    const CUresult mrc   = cuMemMap(va, chunk_bytes_, 0, handle, 0);
                    if (mrc != CUDA_SUCCESS) {
                        free_handles_.push_back(handle);
                        vmm::check(mrc, "nemochonk vmm kv: cuMemMap");
                    }
                    try {
                        vmm::set_access(va, chunk_bytes_, device_);
                    } catch (...) {
                        (void)cuMemUnmap(va, chunk_bytes_);
                        free_handles_.push_back(handle);
                        throw;
                    }
                    added.push_back(MappedRecord{si, h, c, va, handle});
                }
            }
        }
    } catch (...) {
        for (auto it = added.rbegin(); it != added.rend(); ++it) {
            (void)cuMemUnmap(it->va, chunk_bytes_);
            free_handles_.push_back(it->handle);
        }
        throw;
    }

    for (const auto& rec : added) {
        const auto& s = specs_[rec.spec_idx];
        lb.handles[rec.spec_idx][static_cast<std::size_t>(rec.head) * s.chunks_per_head + rec.chunk] =
            rec.handle;
    }
    for (std::size_t si = 0; si < specs_.size(); ++si) {
        const std::uint32_t want = spec_chunks_for_tokens(specs_[si], clamped);
        lb.mapped_chunks_per_head[si] = std::max(lb.mapped_chunks_per_head[si], want);
    }
    lb.total_chunks += need;
    mapped_chunks_ += need;
    lb.mapped_tokens = std::max(lb.mapped_tokens, clamped);
    return true;
}

void VmmKvPool::release_lane_locked(std::uint32_t lane) noexcept {
    if (lane >= lanes_.size()) { return; }
    auto& lb = lanes_[lane];
    if (lb.total_chunks == 0U) {
        lb.mapped_tokens = 0U;
        return;
    }
    for (std::size_t si = 0; si < specs_.size(); ++si) {
        const auto& s            = specs_[si];
        const std::uint32_t have = lb.mapped_chunks_per_head[si];
        for (std::uint32_t h = 0; h < s.head_count; ++h) {
            const CUdeviceptr hbase =
                s.range_base + s.lane_va_bytes * lane + s.head_va_bytes * h;
            for (std::uint32_t c = 0; c < have; ++c) {
                auto& slot = lb.handles[si][static_cast<std::size_t>(h) * s.chunks_per_head + c];
                if (slot == 0) { continue; }
                const CUdeviceptr va = hbase + static_cast<std::size_t>(c) * chunk_bytes_;
                (void)cuMemUnmap(va, chunk_bytes_);
                free_handles_.push_back(slot);
                slot = 0;
            }
        }
        lb.mapped_chunks_per_head[si] = 0U;
    }
    mapped_chunks_ = mapped_chunks_ >= lb.total_chunks ? mapped_chunks_ - lb.total_chunks : 0U;
    lb.total_chunks  = 0U;
    lb.mapped_tokens = 0U;
}

void VmmKvPool::release_lane(std::uint32_t lane, cudaStream_t stream) noexcept {
    if (lane >= lanes_.size() || lanes_[lane].total_chunks == 0U) { return; }
    if (stream != nullptr) { (void)cudaStreamSynchronize(stream); }
    release_lane_locked(lane);
}

void VmmKvPool::release_all(cudaStream_t stream) noexcept {
    if (mapped_chunks_ == 0U) { return; }
    if (stream != nullptr) { (void)cudaStreamSynchronize(stream); }
    for (std::uint32_t lane = 0; lane < lanes_.size(); ++lane) { release_lane_locked(lane); }
}

std::uint32_t VmmKvPool::lane_mapped_chunks(std::uint32_t lane) const noexcept {
    return lane < lanes_.size() ? lanes_[lane].total_chunks : 0U;
}

std::uint32_t VmmKvPool::lane_mapped_tokens(std::uint32_t lane) const noexcept {
    return lane < lanes_.size() ? lanes_[lane].mapped_tokens : 0U;
}

} // namespace infernix::models::nemochonk
