#include "models/hy4_flash/execution/engram.h"

#include "models/qwen4_exp/program/ngram_volume.h"
#include "runtime/contract/execution.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace infernix::models::hy4_flash::execution {
namespace {

constexpr std::size_t kRowBytes = 2 * kEngramWidth;
// The pauses before a failed read is tried again; after the last one the request fails.
constexpr std::array kRetryAfter{std::chrono::milliseconds(20), std::chrono::milliseconds(100)};

qwen4_exp::NgramTableConfig volume_table(const EngramTableConfig& t) {
    if (t.format != "bf16") { throw std::invalid_argument("hy4_flash: only the BF16 Engram volume is implemented"); }
    qwen4_exp::NgramTableConfig out;
    out.format         = qwen4_exp::NgramRowFormat::Bf16;
    out.rows           = t.rows;
    out.row_bytes      = t.row_bytes;
    out.rows_per_block = t.rows_per_block;
    out.block_bytes    = t.block_bytes;
    out.header_bytes   = t.header_bytes;
    out.blocks         = t.blocks;
    out.file_bytes     = t.file_bytes;
    out.volume_id      = t.volume_id;
    return out;
}

std::size_t resident_records(const Config& config, std::uint32_t layers) {
    return static_cast<std::size_t>(std::count_if(config.engram.layers.begin(), config.engram.layers.end(),
                                                  [&](const auto& l) { return l.layer < layers; }));
}

} // namespace

void engram_rows(const EngramConfig& config, const EngramLayerConfig& layer, std::span<const std::int32_t> token_map,
                 std::span<const std::int32_t> history, std::span<const std::int32_t> tokens,
                 std::span<std::uint32_t> rows) {
    if (history.size() > kEngramHistory || rows.size() != tokens.size() * kEngramHeads) {
        throw std::invalid_argument("engram_rows: history or row extents are wrong");
    }
    const auto before = static_cast<std::ptrdiff_t>(history.size());
    const auto mapped = [&](std::ptrdiff_t t) -> std::uint64_t {
        const std::int32_t id = t >= 0          ? tokens[static_cast<std::size_t>(t)]
                                : t >= -before ? history[static_cast<std::size_t>(before + t)]
                                               : config.pad_token_id;
        if (id < 0 || static_cast<std::size_t>(id) >= token_map.size()) {
            throw std::invalid_argument("engram_rows: a token id is outside the vocabulary");
        }
        return static_cast<std::uint64_t>(token_map[static_cast<std::size_t>(id)]);
    };
    const auto& m = layer.multipliers;
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        const auto p              = static_cast<std::ptrdiff_t>(t);
        const std::uint64_t two   = mapped(p) * m[0] ^ mapped(p - 1) * m[1];
        const std::uint64_t three = two ^ mapped(p - 2) * m[2];
        for (std::size_t j = 0; j < kEngramHeads; ++j) {
            rows[t * kEngramHeads + j] = static_cast<std::uint32_t>(
                layer.row_base + layer.head_offsets[j] + (j < kEngramHeads / 2 ? two : three) % layer.head_sizes[j]);
        }
    }
}

struct EngramStage::Request {
    Impl* owner = nullptr;
    int buffer  = -1;
    std::int32_t tokens = 0;
    std::vector<std::uint32_t> rows; // [record][token][head]
    bool started = false, abandoned = false, ready = false; // under the owner's mutex
    std::exception_ptr error;
    ~Request();
};

struct EngramStage::Impl {
    EngramConfig config;
    std::vector<std::int32_t> token_map;
    std::size_t records;
    std::int32_t max_tokens;
    std::optional<qwen4_exp::NgramVolume> volume; // absent when no loaded layer reads it
    std::vector<PinnedHostBuffer> buffers;
    mutable std::mutex mutex;
    mutable std::condition_variable changed;
    std::vector<int> free;
    std::deque<Request*> queue; // a queued or running request keeps its buffer: ~Request waits for it
    bool stop = false;
    Counters totals;
    std::thread worker;

    Impl(const Config& c, std::span<const std::int32_t> map, const std::filesystem::path& path, std::uint32_t layers,
         std::int32_t tokens)
        : config(c.engram), token_map(map.begin(), map.end()), records(resident_records(c, layers)), max_tokens(tokens) {
        if (records > 0) { volume.emplace(path, volume_table(c.engram.table)); }
        for (int i = 0; i < kBuffers && records > 0; ++i) {
            buffers.emplace_back(records * static_cast<std::size_t>(max_tokens) * kEngramHeads * kRowBytes);
            free.push_back(i);
        }
        worker = std::thread([this] { run(); });
    }
    ~Impl() {
        {
            const std::lock_guard lock(mutex);
            stop = true;
        }
        changed.notify_all();
        worker.join();
    }

    // One try. A failed read becomes the error that costs the running request and not the Engine; a row id
    // outside the table is a defect of ours and stays fatal.
    std::exception_ptr read(const Request& request) {
        try {
            auto* out = static_cast<std::byte*>(buffers[static_cast<std::size_t>(request.buffer)].data());
            volume->read_rows(request.rows, {out, request.rows.size() * kRowBytes});
            return nullptr;
        } catch (const std::logic_error&) { return std::current_exception(); } catch (const std::exception& error) {
            return std::make_exception_ptr(runtime::RecoverableExecutionError(
                std::string("Hy4.1 Flash: the Engram volume could not be read (") + error.what() +
                "); this request fails, and the next one tries the volume again"));
        }
    }

    void run() {
        std::unique_lock lock(mutex);
        for (;;) {
            changed.wait(lock, [&] { return stop || !queue.empty(); });
            if (stop) { return; }
            Request* request = queue.front();
            request->started = true;
            lock.unlock();
            std::exception_ptr error;
            // Every try reads the whole request again. The volume waits for all its reads before it throws and
            // caches only rows that arrived, so a failed try leaves nothing behind that a later one could use.
            for (std::size_t attempt = 0;; ++attempt) {
                error = read(*request);
                lock.lock();
                if (error == nullptr || attempt == kRetryAfter.size() ||
                    changed.wait_for(lock, kRetryAfter[attempt], [&] { return stop || request->abandoned; })) {
                    break;
                }
                ++totals.retries;
                lock.unlock();
            }
            const auto& v  = volume->counters();
            totals.rows    = v.rows;
            totals.hits    = v.hits;
            totals.reads   = v.reads;
            totals.read_seconds = static_cast<double>(v.read_ns) * 1e-9;
            queue.pop_front();
            request->error = error;
            request->ready = true;
            changed.notify_all();
        }
    }
};

EngramStage::Request::~Request() {
    if (buffer < 0) { return; }
    std::unique_lock lock(owner->mutex);
    if (!started) {
        std::erase(owner->queue, this);
    } else { // the running try still writes into the buffer, so it is waited for; another one is not begun
        abandoned = true;
        owner->changed.notify_all();
        owner->changed.wait(lock, [&] { return ready; });
    }
    owner->free.push_back(buffer);
    owner->changed.notify_all();
}

EngramStage::EngramStage(const Config& config, std::span<const std::int32_t> token_map,
                         const std::filesystem::path& path, std::uint32_t layers, std::int32_t max_tokens)
    : impl_(std::make_unique<Impl>(config, token_map, path, layers, max_tokens)) {}
EngramStage::~EngramStage() = default;

void EngramStage::check_volume(const Config& config, const std::filesystem::path& path) {
    (void)qwen4_exp::NgramVolume(path, volume_table(config.engram.table));
}

std::uint64_t EngramStage::host_bytes(const Config& config, std::uint32_t layers, std::int32_t max_tokens) {
    if (resident_records(config, layers) == 0) { return 0; }
    return kBuffers * resident_records(config, layers) * static_cast<std::uint64_t>(max_tokens) * kEngramHeads * kRowBytes +
           qwen4_exp::NgramVolume::cache_bytes(volume_table(config.engram.table));
}

EngramStage::Ticket EngramStage::request(std::span<const std::int32_t> history, std::span<const std::int32_t> tokens) {
    if (tokens.empty() || tokens.size() > static_cast<std::size_t>(impl_->max_tokens)) {
        throw std::invalid_argument("hy4_flash Engram: a request holds 1.." + std::to_string(impl_->max_tokens) + " tokens");
    }
    auto out    = std::make_shared<Request>();
    out->owner  = impl_.get();
    out->tokens = static_cast<std::int32_t>(tokens.size());
    if (impl_->records == 0) {
        out->ready = true;
        return out;
    }
    const std::size_t each = tokens.size() * kEngramHeads;
    out->rows.resize(impl_->records * each);
    for (std::size_t r = 0; r < impl_->records; ++r) {
        engram_rows(impl_->config, impl_->config.layers[r], impl_->token_map, history, tokens,
                    std::span(out->rows).subspan(r * each, each));
    }
    std::unique_lock lock(impl_->mutex);
    impl_->changed.wait(lock, [&] { return !impl_->free.empty(); });
    out->buffer = impl_->free.back();
    impl_->free.pop_back();
    impl_->queue.push_back(out.get());
    impl_->changed.notify_all();
    return out;
}

Tensor EngramStage::rows(const Ticket& ticket, int index) const {
    if (!ticket || index < 0 || static_cast<std::size_t>(index) >= impl_->records) {
        throw std::invalid_argument("hy4_flash Engram: no such rows");
    }
    {
        std::unique_lock lock(impl_->mutex);
        if (!ticket->ready) {
            const auto start = std::chrono::steady_clock::now();
            impl_->changed.wait(lock, [&] { return ticket->ready; });
            impl_->totals.wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }
        if (ticket->error) { std::rethrow_exception(ticket->error); }
    }
    const std::size_t each = static_cast<std::size_t>(ticket->tokens) * kEngramHeads * kRowBytes;
    auto* base = static_cast<std::byte*>(impl_->buffers[static_cast<std::size_t>(ticket->buffer)].device_data());
    return Tensor(base + static_cast<std::size_t>(index) * each, DType::BF16, {kEngramWidth, kEngramHeads, ticket->tokens});
}

EngramStage::Counters EngramStage::counters() const {
    const std::lock_guard lock(impl_->mutex);
    return impl_->totals;
}

} // namespace infernix::models::hy4_flash::execution
