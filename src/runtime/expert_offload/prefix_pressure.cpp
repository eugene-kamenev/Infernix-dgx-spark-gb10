#include "runtime/expert_offload/prefix_pressure.h"
#include "runtime/prefix_cache/paged_cache.h"

#include <algorithm>
#include <cstdio>
#include <mutex>

namespace infernix::runtime::paged_prefix {
namespace {
std::mutex ram_mutex;
std::function<std::uint64_t()> ram_reader;

std::function<std::uint64_t()> available_reader() {
    const std::lock_guard lock(ram_mutex);
    return ram_reader;
}
} // namespace

void testing::set_ram_available(std::function<std::uint64_t()> reader) {
    const std::lock_guard lock(ram_mutex);
    ram_reader = std::move(reader);
}

HostPressure::HostPressure(PrefixCache* cache, int device, std::uint64_t reserve, bool trim,
                           DiagnosticObserver observer)
    : cache_(cache), observer_(std::move(observer)), ram_reserve_(reserve), ram_trim_(trim && cache),
      monitor_(reserve, device, available_reader()) {
    monitor_.set_room(shrinkable(), growable());
    monitor_.set_busy(ram_trim_);
}

std::uint64_t HostPressure::shrinkable() const {
    return cache_ ? cache_->host_tier_shrinkable_bytes() : 0;
}

std::uint64_t HostPressure::growable() const {
    return cache_ ? cache_->host_tier_growable_bytes() : 0;
}

bool HostPressure::resizing() const {
    return cache_ && cache_->host_resizing();
}

void HostPressure::report(const char* text) const noexcept {
    if (!observer_.callback) { return; }
    try {
        observer_.callback(Diagnostic{.level = DiagnosticLevel::Info, .message = text});
    } catch (...) {}
}

// Once, at the first maintenance after the start (the Engine is ready): an automatic Host tier was sized from the
// start's plan, and the process holds more than the plan counts once it runs (its CUDA context, the driver's copy
// of its code, runtime buffers), so it gives back what keeps less than --ram-free-mib available, whole chunks, to
// leave the reserve free as auto promises. Whether a release started.
bool HostPressure::trim_host_tier(HostMemoryWorker& worker) {
    ram_trim_                     = false;
    const std::uint64_t available = monitor_.measure();
    if (!cache_ || available >= ram_reserve_) { return false; }
    if (cache_->begin_host_release(ram_reserve_ - available, worker) == 0) { return false; }
    ram_resize_ = RamResize{.release = true, .trim = true, .asked_at = available};
    monitor_.set_busy(true);
    return true;
}

void HostPressure::report_trim(std::uint64_t available, std::uint64_t prefix) const {
    if (prefix == 0) { return; }
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    char text[256];
    std::snprintf(text, sizeof(text),
                  "RAM after the start: %.1f GiB available, under --ram-free-mib %.1f GiB: the automatic prefix "
                  "cache gave back %.2f GiB",
                  static_cast<double>(available) / kGiB, static_cast<double>(ram_reserve_) / kGiB,
                  static_cast<double>(prefix) / kGiB);
    report(text);
}

void HostPressure::maintain(bool idle) {
    HostMemoryWorker& worker = monitor_.worker();
    if (cache_ && cache_->host_resizing()) {
        const runtime::prefix_cache::HostSlabStore::Progress step = cache_->step_host_resize(worker);
        if (ram_resize_) { ram_resize_->prefix += step.released + step.grown; }
        // Landed moves wait only for the restores in flight, which this round finishes: the next step before the
        // next round.
        if (step.waiting && !idle) { monitor_.poke(); }
    }
    // A release lasts until the worker has given the memory back, so the next reading counts it.
    const bool busy = resizing();
    monitor_.set_busy(busy);
    if (busy) { return; }
    if (ram_resize_) {
        const RamResize done = *std::exchange(ram_resize_, std::nullopt);
        const bool more      = monitor_.resized(done.release || done.prefix == 0, shrinkable(), growable());
        if (done.trim) {
            report_trim(done.asked_at, done.prefix);
        } else if (done.release) {
            report_ram(true, done.asked_at, done.prefix);
        } else {
            report_ram(false, monitor_.available(), done.prefix);
        }
        return; // the next step, if due, at the wake resized() asked for
    }
    if (ram_trim_ && trim_host_tier(worker)) { return; }
    if (!idle && !monitor_.due()) { return; }
    const runtime::expert_offload::RamDecision decision = monitor_.decide(shrinkable(), growable());
    if (decision.release == 0 && decision.grow == 0) { return; }
    // The monitor hears back (resized) after every decision, one the tiers could not start included.
    RamResize resize{.release = decision.release != 0, .asked_at = monitor_.available()};
    if (decision.release != 0) {
        resize.prefix = cache_ ? cache_->begin_host_release(decision.release, worker) : 0;
    } else {
        resize.prefix = cache_ ? cache_->begin_host_growth(decision.grow, worker) : 0;
    }
    ram_resize_ = resize;
    monitor_.set_busy(true);
}

void HostPressure::report_ram(bool release, std::uint64_t available, std::uint64_t prefix) const {
    if (prefix == 0) { return; }
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    char text[256];
    if (release) {
        std::snprintf(text, sizeof(text), "RAM pressure: %.1f GiB available; the prefix cache gave back %.1f GiB",
                      static_cast<double>(available) / kGiB, static_cast<double>(prefix) / kGiB);
    } else {
        std::snprintf(text, sizeof(text),
                      "RAM freed: the prefix cache took back %.1f GiB (%.1f GiB in RAM now); %.1f GiB available",
                      static_cast<double>(prefix) / kGiB, static_cast<double>(cache_->pinned_bytes()) / kGiB,
                      static_cast<double>(available) / kGiB);
    }
    report(text);
}

} // namespace infernix::runtime::paged_prefix
