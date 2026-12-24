#include "models/nemochonk/program/vmm_kv_pool.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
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
    }

    // 2. 50,000 randomized property-based tests of water_fill_kv_budgets().
    {
        std::mt19937 rng(20261224U);
        std::uniform_int_distribution<int> lanes_dist(1, 8);
        std::uniform_int_distribution<int> active_dist(0, 1);
        std::uniform_int_distribution<std::uint32_t> floor_dist(0, 524288U);
        std::uniform_int_distribution<std::uint32_t> extra_dist(0, 1048576U);
        std::uniform_int_distribution<std::uint32_t> pool_dist(128U, 20000U);
        constexpr std::uint32_t kQuantum = 8192U;
        constexpr std::uint32_t kMaxCtx  = 1048576U;

        for (int trial = 0; trial < 50000; ++trial) {
            const int n                 = lanes_dist(rng);
            const std::uint32_t pool_c  = pool_dist(rng);
            std::vector<KvLaneDemand> d(n);
            std::uint64_t floor_chunks = 0;
            for (int i = 0; i < n; ++i) {
                d[i].active         = active_dist(rng) != 0;
                d[i].floor_tokens   = floor_dist(rng);
                d[i].desired_tokens = std::min<std::uint32_t>(kMaxCtx, d[i].floor_tokens + extra_dist(rng));
                if (d[i].active && d[i].floor_tokens > 0) {
                    const std::uint32_t rf =
                        static_cast<std::uint32_t>(std::min<std::uint64_t>(
                            kMaxCtx, (std::uint64_t{d[i].floor_tokens} + kQuantum - 1ULL) / kQuantum * kQuantum));
                    floor_chunks += cost_2mib_fp8_dflash(rf);
                }
            }
            const auto res = water_fill_kv_budgets(d, pool_c, kQuantum, kMaxCtx, cost_2mib_fp8_dflash);
            check(res.targets.size() == d.size(), "targets size matches demands");
            if (floor_chunks > pool_c) {
                check(!res.feasible && res.shortage_tokens > 0U, "infeasible when floors exceed pool");
                continue;
            }
            check(res.feasible, "feasible when floors fit");
            std::uint64_t used = 0;
            for (std::size_t i = 0; i < d.size(); ++i) {
                if (!d[i].active) {
                    check(res.targets[i] == 0U, "inactive lane receives 0");
                    continue;
                }
                const std::uint32_t rf =
                    d[i].floor_tokens == 0
                        ? 0U
                        : static_cast<std::uint32_t>(std::min<std::uint64_t>(
                              kMaxCtx, (std::uint64_t{d[i].floor_tokens} + kQuantum - 1ULL) / kQuantum * kQuantum));
                const std::uint32_t rd =
                    d[i].desired_tokens == 0
                        ? rf
                        : static_cast<std::uint32_t>(std::min<std::uint64_t>(
                              kMaxCtx, std::max<std::uint64_t>(
                                           rf, (std::uint64_t{d[i].desired_tokens} + kQuantum - 1ULL) / kQuantum * kQuantum)));
                check(res.targets[i] >= rf, "target meets floor");
                check(res.targets[i] <= rd, "target stays within desired");
                check(res.targets[i] <= kMaxCtx, "target stays within max_context");
                used += cost_2mib_fp8_dflash(res.targets[i]);
            }
            check(used <= pool_c, "total chunks never exceed pool");
        }
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "infernix_nemochonk_vmm_kv_test: OK (50000 fuzz trials)\n";
    return 0;
}
