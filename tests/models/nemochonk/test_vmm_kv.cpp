#include "models/nemochonk/program/vmm_kv_pool.h"

#include "core/cuda_vmm.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

using namespace infernix::models::nemochonk;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++g_failures;
    }
}

TextConfig make_nemochonk_text() {
    TextConfig t;
    t.num_hidden_layers = 40;
    t.layer_types.assign(40, MixerKind::Gdp);
    for (std::uint32_t l : {3U, 7U, 12U, 17U, 22U, 27U, 32U, 36U}) { t.layer_types[l] = MixerKind::Dsa; }
    t.attention.heads    = 16;
    t.attention.kv_heads = 1;
    t.attention.head_dim = 256;
    t.indexer.heads      = 64;
    t.indexer.head_dim   = 128;
    t.indexer.top_k      = 2048;
    return t;
}

DFlash2Config make_dflash2_cfg() {
    DFlash2Config dc;
    dc.layers             = 5;
    dc.attention.heads    = 24;
    dc.attention.kv_heads = 8;
    dc.attention.head_dim = 128;
    dc.window             = 4096;
    dc.layer_is_sliding   = {true, true, true, true, false};
    dc.layer_has_rope     = {true, true, true, true, false};
    return dc;
}

std::uint32_t cost_2mib_fp8_dflash(std::uint32_t tokens) {
    if (tokens == 0) { return 0U; }
    constexpr std::uint64_t kChunk = 2ULL << 20;
    const std::uint64_t kv_c       = (std::uint64_t{tokens} * 256ULL + kChunk - 1ULL) / kChunk;
    const std::uint64_t ik_c       = (std::uint64_t{tokens} * 128ULL + kChunk - 1ULL) / kChunk;
    // 8 DSA layers (K+V + Ik) + DFlash2 layer 4 (8 heads * (K+V)).
    return static_cast<std::uint32_t>(8ULL * (2ULL * kv_c + ik_c) + 16ULL * kv_c);
}

void test_gpu_vmm_lifecycle(const TextConfig& text, const DFlash2Config& dc) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::cout << "infernix_nemochonk_vmm_kv_test: GPU lifecycle skipped (no CUDA device)\n";
        return;
    }
    if (cudaSetDevice(0) != cudaSuccess || !infernix::vmm::supported(0)) {
        std::cout << "infernix_nemochonk_vmm_kv_test: GPU lifecycle skipped (no VMM support)\n";
        return;
    }

    // Non-multiple sub-page pool: max_context=128, requested_pool=129, concurrency=3.
    // Must fit 1 full lane (128 tok) + 1 partial lane (1 tok), and atomically reject lane 2.
    VmmKvPool pool(0, text, dc, /*concurrency=*/3U, /*max_context=*/128U,
                   /*requested_pool_tokens=*/129U, /*fp8_kv=*/true, /*fp8_indexer=*/true,
                   /*include_mtp=*/false, /*include_dflash2_full=*/true);
    const std::uint32_t total = pool.total_chunks();
    check(total == 80U, "GPU VmmKvPool 129-token DFlash2 pool has 80 chunks (2 * 40)");
    check(pool.free_chunks() == total && pool.mapped_chunks() == 0U, "initial freelist full");

    std::vector<execution::SequenceState> states(3);
    for (auto& st : states) { st.layers.resize(text.num_hidden_layers); }
    pool.attach_sequence_states(states);
    const auto df_view = pool.dflash2_full_layer_view(4);
    check(df_view.k.data != nullptr && df_view.v.data != nullptr, "DFlash2 layer 4 VA attached");

    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream) == cudaSuccess, "create CUDA stream");

    // Map lane 0 (128 tokens) and lane 1 (1 token); lane 2 must fail atomically without mutating state.
    check(pool.ensure_lane_mapped(0U, 128U, stream), "map lane 0 (128 tokens)");
    check(pool.ensure_lane_mapped(1U, 1U, stream), "map lane 1 (1 token in non-multiple pool)");
    check(pool.free_chunks() == 0U && pool.mapped_chunks() == total, "pool fully mapped across 2 lanes");
    check(!pool.ensure_lane_mapped(2U, 1U, stream), "lane 2 rejected atomically when pool exhausted");
    check(pool.lane_mapped_chunks(2U) == 0U && pool.free_chunks() == 0U, "failed map mutated nothing");

    // Write non-zero sentinel into lane 0's DSA K cache and DFlash2 layer 4 K plane.
    constexpr std::size_t kProbeBytes = 4096U;
    check(cudaMemsetAsync(states[0].layers[3].k_cache.data, 0x5A, kProbeBytes, stream) == cudaSuccess,
          "write sentinel to lane 0 DSA K");
    check(cudaMemsetAsync(df_view.k.data, 0xA5, kProbeBytes, stream) == cudaSuccess,
          "write sentinel to lane 0 DFlash2 K");
    check(cudaStreamSynchronize(stream) == cudaSuccess, "sync after sentinel writes");

    // Release both lanes and verify every physical handle returns to the freelist.
    pool.release_lane(0U, stream);
    pool.release_lane(1U, stream);
    check(pool.free_chunks() == total && pool.mapped_chunks() == 0U, "all chunks returned to freelist");

    // Remap lane 0 and verify newly mapped/reused chunks are zeroed.
    check(pool.ensure_lane_mapped(0U, 128U, stream), "remap lane 0");
    std::vector<std::uint8_t> host_dsa(kProbeBytes, 0xFFU);
    std::vector<std::uint8_t> host_df(kProbeBytes, 0xFFU);
    check(cudaMemcpyAsync(host_dsa.data(), states[0].layers[3].k_cache.data, kProbeBytes,
                          cudaMemcpyDeviceToHost, stream) == cudaSuccess,
          "readback remapped DSA K");
    check(cudaMemcpyAsync(host_df.data(), df_view.k.data, kProbeBytes,
                          cudaMemcpyDeviceToHost, stream) == cudaSuccess,
          "readback remapped DFlash2 K");
    check(cudaStreamSynchronize(stream) == cudaSuccess, "sync readback");
    check(std::all_of(host_dsa.begin(), host_dsa.end(), [](std::uint8_t b) { return b == 0U; }),
          "remapped DSA K chunk is zeroed");
    check(std::all_of(host_df.begin(), host_df.end(), [](std::uint8_t b) { return b == 0U; }),
          "remapped DFlash2 full-attention K chunk is zeroed");

    pool.release_all(stream);
    check(pool.free_chunks() == total && pool.mapped_chunks() == 0U, "release_all empties pool");

    // Default-stream (nullptr) lifecycle: map, write sentinel, release(nullptr), remap(nullptr), verify zeroed.
    check(pool.ensure_lane_mapped(0U, 128U, nullptr), "map lane 0 on default stream");
    check(cudaMemsetAsync(states[0].layers[3].k_cache.data, 0x3C, kProbeBytes, nullptr) == cudaSuccess,
          "write sentinel on default stream");
    pool.release_lane(0U, nullptr);
    check(pool.free_chunks() == total && pool.mapped_chunks() == 0U, "release_lane(nullptr) syncs and frees");
    check(pool.ensure_lane_mapped(0U, 128U, nullptr), "remap lane 0 on default stream");
    std::fill(host_dsa.begin(), host_dsa.end(), 0xFFU);
    check(cudaMemcpy(host_dsa.data(), states[0].layers[3].k_cache.data, kProbeBytes,
                     cudaMemcpyDeviceToHost) == cudaSuccess,
          "readback default-stream remapped DSA K");
    check(std::all_of(host_dsa.begin(), host_dsa.end(), [](std::uint8_t b) { return b == 0U; }),
          "default-stream remapped DSA K chunk is zeroed");
    pool.release_all(nullptr);
    check(pool.free_chunks() == total && pool.mapped_chunks() == 0U, "release_all(nullptr) empties pool");

    (void)cudaStreamDestroy(stream);
}

} // namespace

int main() {
    const TextConfig text     = make_nemochonk_text();
    const DFlash2Config dc    = make_dflash2_cfg();
    constexpr std::size_t k2M = 2ULL << 20;

    // 1. Exact bytes-per-token geometry checks.
    {
        const std::uint64_t mtp_bpt =
            nemochonk_paged_kv_bytes_per_token(text, std::nullopt, true, true, true, false);
        check(mtp_bpt == 6272ULL, "MTP-only FP8 paged bytes/token == 6272");

        const std::uint64_t df_bpt =
            nemochonk_paged_kv_bytes_per_token(text, dc, true, true, false, true);
        check(df_bpt == 9216ULL, "DFlash2-only FP8 paged bytes/token == 9216 (MTP omitted)");

        const std::uint64_t both_bpt =
            nemochonk_paged_kv_bytes_per_token(text, dc, true, true, true, true);
        check(both_bpt == 10368ULL, "DFlash2+MTP FP8 paged bytes/token == 10368");

        const auto g4m = plan_nemochonk_vmm_kv(text, dc, 1048576U, 4194304U, k2M, true, true, false, true);
        check(g4m.pool_chunks == 18432U, "4M DFlash2 pool == 18432 * 2 MiB chunks");
        check(g4m.pool_bytes == (36ULL << 30), "4M DFlash2 pool == 36.0 GiB");
        check(g4m.pool_tokens == 4194304U, "4M DFlash2 pool_tokens == 4194304");

        // Pool smaller than max_context is raised so one full sequence always fits.
        const auto gmin = plan_nemochonk_vmm_kv(text, dc, 262144U, 1024U, k2M, true, true, false, true);
        check(gmin.pool_tokens == 262144U, "pool_tokens clamped up to max_context");
        check(gmin.pool_chunks >= cost_2mib_fp8_dflash(262144U), "pool covers one full lane");

        // Sub-page max_context with 2 full lanes implied (e.g. 128-token test, pool=256) fits 2 lanes.
        const auto gsmall = plan_nemochonk_vmm_kv(text, std::nullopt, 128U, 256U, k2M, true, true, true, false);
        check(gsmall.pool_chunks == 54U, "sub-page 2x128 MTP pool allocates 2 * 27 chunks");
        const auto gsmall_df = plan_nemochonk_vmm_kv(text, dc, 128U, 256U, k2M, true, true, false, true);
        check(gsmall_df.pool_chunks == 80U, "sub-page 2x128 DFlash2 pool allocates 2 * 40 chunks");

        // Non-multiple sub-page pool (max_context=128, pool=129) must fit 1 full lane + partial 2nd lane.
        const auto gnonmult = plan_nemochonk_vmm_kv(text, std::nullopt, 128U, 129U, k2M, true, true, true, false);
        check(gnonmult.pool_chunks == 54U, "non-multiple 129-token MTP pool covers 1 full + 1 partial lane");
        const auto gnonmult_df = plan_nemochonk_vmm_kv(text, dc, 128U, 129U, k2M, true, true, false, true);
        check(gnonmult_df.pool_chunks == 80U, "non-multiple 129-token DFlash2 pool covers 1 full + 1 partial lane");
    }

    // 2. Live GPU VMM pool lifecycle: map, non-multiple partial lane, atomic exhaustion, release, zero-on-remap.
    test_gpu_vmm_lifecycle(text, dc);

    if (g_failures > 0) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "infernix_nemochonk_vmm_kv_test: OK\n";
    return 0;
}
