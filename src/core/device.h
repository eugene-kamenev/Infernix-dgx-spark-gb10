#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace infernix {

void cuda_check(cudaError_t err, const char* expr, const char* file, int line);
// Reports a non-fatal CUDA cleanup failure (destructors cannot throw).
void report_cuda_cleanup_failure(const char* op, cudaError_t err) noexcept;

#define CUDA_CHECK(expr) ::infernix::cuda_check((expr), #expr, __FILE__, __LINE__)

// Non-owning execution facts passed to Ops whose launch policy depends on physical device
// capacity. DeviceContext remains the owner and authoritative source of both values.
struct DeviceExecutionView {
    cudaStream_t stream               = nullptr;
    std::int32_t multiprocessor_count = 0;

    [[nodiscard]] constexpr DeviceExecutionView
    on_stream(cudaStream_t target_stream) const noexcept {
        return {target_stream, multiprocessor_count};
    }
};

struct DeviceContext {
    int device                   = 0;
    cudaStream_t stream          = nullptr;
    cudaStream_t transfer_stream = nullptr;
    cudaDeviceProp props{};
    std::size_t persisting_l2_bytes = 0;
    mutable std::size_t active_persisting_l2_bytes = 0;

    explicit DeviceContext(int device_id = 0);
    ~DeviceContext();

    DeviceContext(const DeviceContext&)            = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;
    DeviceContext(DeviceContext&& other) noexcept;
    DeviceContext& operator=(DeviceContext&& other) noexcept;

    void bind_to_current_thread() const;
    void bind_to_current_thread_noexcept() const noexcept;
    int compute_capability() const noexcept;
    int multiprocessor_count() const noexcept;
    [[nodiscard]] bool integrated_uma() const noexcept;
    DeviceExecutionView execution_view() const noexcept;
    [[nodiscard]] std::size_t persisting_l2_cache_bytes() const noexcept;
    [[nodiscard]] std::size_t persisting_l2_cache_max_bytes() const noexcept;
    [[nodiscard]] std::size_t access_policy_max_window_bytes() const noexcept;
    std::size_t total_vram() const noexcept;
    // Device memory currently free on this device (cudaMemGetInfo).
    std::size_t free_bytes() const;
    const char* sync_mode() const;
    // Waits for the compute stream only. Work on transfer_stream is ordered separately: callers
    // that read what a transfer writes wait on its event or synchronize that stream themselves.
    void synchronize() const;
    // Submits queued work without waiting for it. On a batched driver model (WDDM) a launch can
    // otherwise sit in the command buffer until the next blocking call or launch.
    void flush() const;
};

// Temporarily configures a stream's L2 access-policy window and restores the prior window on scope
// exit. Stream attributes captured under cudaStreamBeginCapture attach directly to every captured
// kernel node, so callers must enter this scope before starting graph capture.
class ScopedL2AccessPolicyWindow {
public:
    ScopedL2AccessPolicyWindow() noexcept = default;
    ScopedL2AccessPolicyWindow(cudaStream_t stream, const void* base_ptr, std::size_t num_bytes,
                               std::size_t max_window_bytes, float hit_ratio = 1.0F,
                               cudaAccessProperty hit_prop  = cudaAccessPropertyPersisting,
                               cudaAccessProperty miss_prop = cudaAccessPropertyNormal);
    ~ScopedL2AccessPolicyWindow() noexcept;

    ScopedL2AccessPolicyWindow(const ScopedL2AccessPolicyWindow&)            = delete;
    ScopedL2AccessPolicyWindow& operator=(const ScopedL2AccessPolicyWindow&) = delete;
    ScopedL2AccessPolicyWindow(ScopedL2AccessPolicyWindow&& other) noexcept;
    ScopedL2AccessPolicyWindow& operator=(ScopedL2AccessPolicyWindow&& other) noexcept;

    [[nodiscard]] bool active() const noexcept { return active_; }

private:
    void restore() noexcept;

    cudaStream_t stream_ = nullptr;
    cudaStreamAttrValue previous_{};
    bool active_ = false;
};

void reset_persisting_l2_cache(const DeviceContext& ctx) noexcept;
void enable_persisting_l2_cache(const DeviceContext& ctx) noexcept;
void disable_persisting_l2_cache(const DeviceContext& ctx) noexcept;

// Copies `bytes` from host memory to device memory in stream order, read by the SMs through a
// pinned staging ring (allocated by the first DeviceContext) rather than by a copy engine, so
// callers may destroy or rewrite `pinned_src` as soon as this returns. A stream being captured
// records a node that reads `pinned_src` itself at each replay: the caller keeps it valid and
// current for every replay.
void upload_pinned(void* device_dst, const void* pinned_src, std::size_t bytes, cudaStream_t stream);
// The process's pinned staging ring of upload_pinned (one per process, allocated by the first DeviceContext).
inline constexpr std::size_t kUploadStagingRingBytes = 32ULL << 20;

// upload_pinned behind a host gate: the copy waits in stream order until the pinned word
// `pinned_ready` equals the device word `device_expected` (staged earlier in stream order), so the
// host may write `pinned_src` after the launch and then release it with publish_pinned_word. The
// host's values must strictly increase, so a word left from an earlier round never matches.
// `bytes` and both buffers are 16-byte multiples/aligned. When `wait_stats` (device U64) is set,
// a wait that found the word unpublished adds its nanoseconds and 1 to the two words at
// `wait_stats + 2 * *wait_row` (row 0 when `wait_row` is null). A wait longer than
// kPinnedGateTimeoutNs traps (the context is lost): it bounds a producer bug, not a slow read.
inline constexpr std::uint64_t kPinnedGateTimeoutNs = 120ULL * 1000 * 1000 * 1000;
void upload_pinned_when(void* device_dst, const void* pinned_src, std::size_t bytes,
                        const std::uint32_t* pinned_ready, const std::uint32_t* device_expected,
                        std::uint64_t* wait_stats, const std::int32_t* wait_row, cudaStream_t stream);
void wait_pinned_word(const std::uint32_t* pinned_ready, const std::uint32_t* device_expected,
                      std::uint64_t* wait_stats, const std::int32_t* wait_row, cudaStream_t stream);

// Releases the gates waiting for `value`: orders every earlier store to pinned memory (including
// non-temporal ones) before the word's store.
void publish_pinned_word(std::uint32_t* pinned_ready, std::uint32_t value) noexcept;

// Orders preceding host stores to mapped pinned memory before the next CUDA launch or graph replay.
inline void publish_pinned_memory() noexcept {
    std::atomic_thread_fence(std::memory_order_release);
}

class CudaEventTimer {
public:
    explicit CudaEventTimer(const DeviceContext& ctx);
    CudaEventTimer(const DeviceContext& ctx, cudaStream_t stream);
    explicit CudaEventTimer(cudaStream_t stream); // the calling thread is bound to the stream's device
    ~CudaEventTimer();

    CudaEventTimer(const CudaEventTimer&)            = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;
    CudaEventTimer(CudaEventTimer&& other) noexcept;
    CudaEventTimer& operator=(CudaEventTimer&& other) noexcept;

    void start();
    void record_stop();
    [[nodiscard]] float elapsed_ms() const;
    // Empty while the recorded stop has not completed on the device (never waits).
    [[nodiscard]] std::optional<float> try_elapsed_ms() const;
    float stop_ms();

private:
    cudaStream_t stream_ = nullptr;
    cudaEvent_t start_   = nullptr;
    cudaEvent_t stop_    = nullptr;
};

// Reusable non-timing event for worker-driven asynchronous control transactions. The owning
// component records it after enqueueing one transfer batch and polls it from later boundaries.
class CudaCompletionEvent {
public:
    explicit CudaCompletionEvent(const DeviceContext& ctx);
    ~CudaCompletionEvent();

    CudaCompletionEvent(const CudaCompletionEvent&)            = delete;
    CudaCompletionEvent& operator=(const CudaCompletionEvent&) = delete;
    CudaCompletionEvent(CudaCompletionEvent&& other) noexcept;
    CudaCompletionEvent& operator=(CudaCompletionEvent&& other) noexcept;

    void record(cudaStream_t stream);
    // Capture a record node observable by the host while later graph nodes are still running.
    // Only call during stream capture; this event must outlive every graph referencing it.
    void record_external(cudaStream_t stream);
    void wait(cudaStream_t stream) const;
    [[nodiscard]] bool ready() const;
    void synchronize() const;

private:
    int device_        = 0;
    cudaEvent_t event_ = nullptr;
};

} // namespace infernix
