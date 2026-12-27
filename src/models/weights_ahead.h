#pragma once

// Weights brought into the L2 cache before the kernels that read them (ops::l2_prefetch), on a
// stream of their own that no kernel of the chain waits for. Hints alone: no output depends on them.

#include "core/device.h"
#include "infernix/ops/l2_prefetch.h"

#include <array>
#include <span>
#include <utility>

namespace infernix::models {

class WeightsAhead {
public:
    WeightsAhead() {
        int least = 0, most = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &most));
        CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, least));
        for (auto& event : events_) { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
    }
    ~WeightsAhead() {
        for (auto event : events_) {
            if (event != nullptr) { (void)cudaEventDestroy(event); }
        }
        if (stream_ != nullptr) { (void)cudaStreamDestroy(stream_); }
    }
    WeightsAhead(const WeightsAhead&)            = delete;
    WeightsAhead& operator=(const WeightsAhead&) = delete;

    // Marks the point on `compute` after which a later ask_from_mark() may begin prefetching.
    void mark(cudaStream_t compute) {
        CUDA_CHECK(cudaEventRecord(events_[0], compute));
        marked_ = true;
    }

    // Asks for `spans` once what `compute` has been given so far has run (or from the earlier
    // mark() if called after mark()).
    void ask(std::span<const ops::L2Span> spans, cudaStream_t compute, int blocks = -1) {
        if (spans.empty()) { return; }
        if (!std::exchange(marked_, false)) { CUDA_CHECK(cudaEventRecord(events_[0], compute)); }
        CUDA_CHECK(cudaStreamWaitEvent(stream_, events_[0], 0));
        ops::l2_prefetch(spans, stream_, blocks);
        open_ = true;
    }

    // The end of a call that asked: a captured one's streams must end joined.
    void join(cudaStream_t compute) {
        marked_ = false;
        if (!std::exchange(open_, false)) { return; }
        CUDA_CHECK(cudaEventRecord(events_[1], stream_));
        CUDA_CHECK(cudaStreamWaitEvent(compute, events_[1], 0));
    }

private:
    cudaStream_t stream_ = nullptr;
    std::array<cudaEvent_t, 2> events_{};
    bool open_   = false;
    bool marked_ = false;
};

} // namespace infernix::models
