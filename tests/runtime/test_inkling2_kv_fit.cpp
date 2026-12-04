// Inkling 2's KV fit reading (runtime::inkling2_kv_fit_bytes): a start checks its pool, the Program's other buffers
// and the headroom against what the pool was sized in. With an OS budget below free device memory (an RTX 5090 with a
// display: 24.10 GiB free, 21.88 GiB of the budget left) an automatic pool takes the budget less its margin, and the
// display headroom comes off free device memory: the value is above free_device_bytes, against which every such
// automatic start refused its own pool. Host only: nothing reads an artifact or a device.
#include "runtime/engine/engine_plan.h"
#include "runtime/engine/inkling2_instance.h"

#include <cstdint>
#include <iostream>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    using namespace infernix;
    constexpr std::uint64_t gib = 1ULL << 30U, mib = 1ULL << 20U;
    VramSnapshot vram;
    vram.device_free  = static_cast<std::size_t>(24.10 * static_cast<double>(gib));
    vram.device_total = 32 * gib;
    vram.has_budget   = true;
    vram.local_budget = static_cast<std::uint64_t>(21.88 * static_cast<double>(gib)) + 2 * gib;
    vram.local_usage  = 2 * gib;
    const std::uint64_t headroom = gib, adapters = 64 * mib;
    const std::uint64_t automatic = runtime::inkling2_kv_fit_bytes(vram, true, headroom, 0, adapters);
    const std::uint64_t budget_left = vram.local_budget - vram.local_usage;
    int failures = 0;
    failures += check(automatic == budget_left - 64 * mib + headroom - adapters,
                      "an automatic pool's fit is not the budget less its margin, with the headroom off free memory");
    failures += check(automatic > runtime::free_device_bytes(vram) - adapters,
                      "the budget-bound reading does not show why a free-memory check refused the automatic pool");
    // An explicit capacity fits free device memory, as before.
    failures +=
        check(runtime::inkling2_kv_fit_bytes(vram, false, headroom, 0, adapters) ==
                  runtime::free_device_bytes(vram) - adapters,
              "an explicit capacity's fit is not free device memory less the adapters");
    // Without a budget (Linux) the two readings are one.
    VramSnapshot linux_vram = vram;
    linux_vram.has_budget   = false;
    failures += check(runtime::inkling2_kv_fit_bytes(linux_vram, true, headroom, 0, 0) == linux_vram.device_free,
                      "without a budget the automatic fit is not free device memory");
    // A unified-memory GPU (GB10): the allocatable pool is free device memory plus the OS's reclaimable file cache.
    // After loading the weights only a few GiB of MemFree may be left while tens of GiB of file cache sit in the
    // LPDDR5X; an allocation there succeeds by evicting it, so the fit counts it.
    VramSnapshot uma;
    uma.integrated  = true;
    uma.device_free = static_cast<std::size_t>(4 * gib);
    uma.reclaimable = 40 * gib;
    failures += check(runtime::inkling2_kv_fit_bytes(uma, false, headroom, 0, 0) == 44 * gib,
                      "an integrated GPU's explicit fit does not count the reclaimable cache");
    failures += check(runtime::inkling2_kv_fit_bytes(uma, true, headroom, 0, 0) == 44 * gib,
                      "an integrated GPU's automatic fit does not count the reclaimable cache");
    // Engine::plan sizing_after on unified memory (where MemFree < weights while MemFree + reclaimable > weights):
    // sizing via inkling2_kv_fit_bytes retains the reclaimable pool, matching actual startup.
    const std::uint64_t uma_weights = 20 * gib;
    failures += check(runtime::planned_free_after_weights(
                          runtime::inkling2_kv_fit_bytes(uma, true, headroom, 0, 0), uma_weights, adapters) ==
                          44 * gib - uma_weights - adapters,
                      "Engine::plan sizing_after on integrated GPU did not count the reclaimable cache");
    // The reclaimable term is a unified-memory fact: a discrete device's fit is free device memory.
    VramSnapshot discrete = vram;
    discrete.integrated   = false;
    discrete.reclaimable  = 40 * gib;
    failures += check(runtime::inkling2_kv_fit_bytes(discrete, false, headroom, 0, 0) ==
                          runtime::free_device_bytes(discrete),
                      "a discrete GPU's fit counted a reclaimable pool that is not device memory");
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
