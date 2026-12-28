#include "models/hy4_flash/program/program.h"

#include "infernix/ops/kernel_images.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace infernix::models::hy4_flash {

// What the kernels promise: the same bits for a row of a pass of 1..8 rows, and for a row of any pass above 32
// (ops/linear/fp8/fp8_hy4_flash.cuh; attention changes its route above kLatentNarrowColumns).
static_assert(execution::kMaxVerifyRows <= ops::kLatentNarrowColumns && kLeastPass > 32);

namespace {

std::string gib(std::uint64_t bytes) {
    char text[32];
    std::snprintf(text, sizeof text, "%.2f GiB", static_cast<double>(bytes) / 1073741824.0);
    return text;
}

std::uint64_t checkpoint_bytes(const Config& c, std::uint32_t layers, const ProgramOptions& o) {
    return std::uint64_t{o.conversations} * o.checkpoints * execution::State::ring_bytes(c, layers);
}

} // namespace

ProgramOptions checked(ProgramOptions o, const Config& c) {
    if (o.max_context == 0 || std::uint64_t{o.max_context} + execution::kReservedTokens > c.max_position_embeddings) {
        throw std::invalid_argument("hy4_flash: max_context " + std::to_string(o.max_context) + " is outside the model's range, 1.." +
                                    std::to_string(c.max_position_embeddings - execution::kReservedTokens));
    }
    if (o.prefill_chunk < static_cast<std::uint32_t>(execution::kMaxVerifyRows) || o.prefill_chunk > 16384) {
        throw std::invalid_argument("hy4_flash: prefill_chunk must be 8..16384");
    }
    if (o.conversations == 0 || o.conversations > 64 || o.checkpoints > 1024) {
        throw std::invalid_argument("hy4_flash: 1..64 conversations of at most 1024 checkpoints");
    }
    // Such passes may end a prompt with a few rows, which the narrow kernels compute: kept, they would differ from a fresh read's.
    if (o.checkpoints != 0 && o.prefill_chunk < static_cast<std::uint32_t>(2 * kLeastPass)) {
        throw std::invalid_argument("hy4_flash: keeping conversations takes a prefill_chunk of at least " + std::to_string(2 * kLeastPass));
    }
    if (o.engram_volume.empty()) { throw std::invalid_argument("hy4_flash: the Engram volume is required"); }
    return o;
}

std::string MemoryPlan::describe() const {
    return "weights " + gib(weights) + " (experts " + gib(experts) + "), state " + gib(state) + ", execution " +
           gib(execution) + ", host " + gib(host) + ", driver " + gib(driver) + ", GPU kernels " + gib(kernels) +
           (drafter_weights != 0 ? ", drafter weights " + gib(drafter_weights) + ", drafter workspace " + gib(drafter_workspace) : std::string()) + ", total " + gib(total());
}

void MemoryPlan::require_fits(std::uint64_t available, std::uint64_t reserve) const {
    if (available < reserve || total() > available - reserve) {
        throw std::runtime_error("Hy4.1 Flash does not fit: it needs " + describe() + ", and " + gib(available) +
                                 " are available of which " + gib(reserve) + " stay free");
    }
}

EnginePlanVram planned_vram(const MemoryPlan& plan) {
    EnginePlanVram out;
    out.weights_bytes             = plan.all_weights();
    out.kv_bytes                  = plan.state;
    out.workspace_bytes           = plan.all_workspace();
    out.minimum_reservation_bytes = plan.reservation();
    out.planned_bytes             = plan.all_weights() + plan.reservation();
    return out;
}

MemoryUsage::Device device_usage(const MemoryPlan& plan) {
    MemoryUsage::Device out;
    out.weights   = plan.all_weights() - plan.experts;
    out.experts   = plan.experts;
    out.state     = plan.state;
    out.workspace = plan.all_workspace();
    return out;
}

void report(const MemoryPlan& plan, MemorySummary& to) {
    to.weights.capacity_bytes   = to.weights.used_bytes   = plan.all_weights();
    to.sequence.capacity_bytes  = to.sequence.used_bytes  = plan.state;
    to.workspace.capacity_bytes = to.workspace.used_bytes = plan.all_workspace();
}

MemoryPlan plan_memory(const LoadPlan& load, const ProgramOptions& requested) {
    const Config& c = load.config();
    const auto o    = checked(requested, c);
    MemoryPlan out;
    out.weights   = load.device_bytes();
    out.experts   = load.expert_bytes();
    out.state     = o.conversations * execution::State::device_bytes(c, load.layers(), o.max_context) +
                checkpoint_bytes(c, load.layers(), o);
    out.execution = execution::Forward::device_bytes(c, static_cast<std::int32_t>(o.prefill_chunk), o.max_context);
    out.host      = execution::EngramStage::host_bytes(c, load.layers(), static_cast<std::int32_t>(o.prefill_chunk));
    // Loads of 5 to 42 layers on a GB10 took 0.41 to 1.54 GiB more than they allocated: about 0.4 GiB at any size,
    // the rest growing with the weights and varying by run.
    out.driver = (std::uint64_t{1} << 29) + out.weights / 64;
    // Our first pass loads them; nothing else in this process has when a server plans. The driver keeps a private copy: 4.35 GiB
    // measured on a GB10 with -lineinfo, as this build compiles, where kernel_images_pending_bytes() counts a build without it.
    constexpr std::uint64_t kWithLineInfo = 4600ULL << 20;
    out.kernels = ops::kernel_images_pending_bytes();
    if (out.kernels != 0) { out.kernels = std::max(out.kernels, kWithLineInfo); }
    return out;
}

Program::Program(const execution::Parameters& parameters, ProgramOptions options, const DeviceContext& device)
    : parameters_(parameters), options_(checked(std::move(options), parameters.config())), stream_(device.stream),
      rings_(checkpoint_bytes(parameters.config(), parameters.model().layers(), options_)),
      conversations_(options_.conversations, options_.checkpoints),
      forward_(parameters, static_cast<std::int32_t>(options_.prefill_chunk), options_.max_context),
      engram_(parameters.config(), parameters.model().token_map(), options_.engram_volume, parameters.model().layers(),
              static_cast<std::int32_t>(options_.prefill_chunk)) {
    const std::uint32_t layers = parameters.model().layers();
    for (std::uint32_t i = 0; i < options_.conversations; ++i) {
        states_.push_back(std::make_unique<execution::State>(parameters.config(), layers, options_.max_context));
    }
    const std::size_t one = execution::State::ring_bytes(parameters.config(), layers);
    for (std::size_t i = 0; i < std::size_t{options_.conversations} * options_.checkpoints; ++i) {
        checkpoints_.emplace_back(DeviceSpan{static_cast<std::byte*>(rings_.p) + i * one, one});
    }
}

// The device may still be reading the last pass's Engram rows.
Program::~Program() { (void)cudaStreamSynchronize(stream_); }

// The ids an n-gram at `length` reaches back to. Rejected rows are cut from tokens_ before they could count.
std::span<const std::int32_t> Program::history(std::size_t length) const {
    const std::size_t n = std::min<std::size_t>(length, kEngramHistory);
    return std::span(tokens_).subspan(length - n, n);
}

execution::ForwardResult Program::run(std::span<const std::int32_t> tokens, execution::EngramStage::Ticket rows) {
    running_    = std::move(rows);
    auto result = forward_.run(tokens, active(), engram_, running_, stream_);
    rows_       = std::move(running_); // run() waited for the pass that read the previous ones
    return result;
}

void Program::drop_failed_pass() {
    if (!running_) { return; }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    running_.reset();
    ahead_.reset(); // with it and the last pass's, every buffer could be held
}

execution::EngramStage::Ticket Program::request_rows(std::int32_t at, std::int32_t tokens) {
    return engram_.request(history(static_cast<std::size_t>(at)),
                           std::span<const std::int32_t>(tokens_).subspan(static_cast<std::size_t>(at), static_cast<std::size_t>(tokens)));
}

// tokens_ holds the prompt up to prompt_end_, of which the state has read length().
execution::ForwardResult Program::next_prompt_pass() {
    const std::int32_t at = length(), chunk = static_cast<std::int32_t>(options_.prefill_chunk);
    if (at >= prompt_end_) { throw std::logic_error("hy4_flash: the prompt was already read"); }
    const std::int32_t n = next_pass(at, prompt_end_, chunk, boundary_), end = at + n;
    drop_failed_pass();
    auto rows = ahead_ ? std::exchange(ahead_, nullptr) : request_rows(at, n);
    if (end < prompt_end_) { ahead_ = request_rows(end, next_pass(end, prompt_end_, chunk, boundary_)); }
    const auto now    = std::span<const std::int32_t>(tokens_).subspan(static_cast<std::size_t>(at), static_cast<std::size_t>(n));
    const auto result = run(now, std::move(rows));
    active().commit(n);
    return result;
}

void Program::save_checkpoint(bool boundary) {
    const std::int32_t index = conversations_.add(active_, active().high(), boundary);
    if (index >= 0) { active().save(checkpoint(active_, static_cast<std::uint32_t>(index)), stream_); }
}

std::int32_t Program::begin_prompt(std::span<const std::int32_t> prompt, std::int32_t boundary, bool reuse) {
    if (prompt.empty() || prompt.size() > options_.max_context) {
        throw std::invalid_argument("hy4_flash: the prompt is empty or does not fit max_context");
    }
    drop_failed_pass();
    ahead_            = nullptr;
    const auto choice = conversations_.choose(prompt, reuse);
    const bool copied = choice.length != 0 && choice.source != choice.slot;
    active_           = choice.slot;
    if (choice.length == 0) {
        active().reset();
    } else if (copied) {
        active().copy_prefix(*states_[choice.source], checkpoint(choice.source, choice.index), choice.length, stream_);
    } else {
        active().resume(checkpoint(choice.slot, choice.index), choice.length, stream_);
    }
    conversations_.begin(choice, prompt);
    if (copied) { active().save(checkpoint(active_, 0), stream_); }
    tokens_.assign(prompt.begin(), prompt.end());
    prompt_end_ = static_cast<std::int32_t>(prompt.size());
    boundary_   = boundary;
    return choice.length;
}

execution::ForwardResult Program::read_pass() {
    const std::int32_t at = length();
    const auto result     = next_prompt_pass();
    conversations_.extend(active_, std::span<const std::int32_t>(tokens_).subspan(static_cast<std::size_t>(at), static_cast<std::size_t>(length() - at)));
    // Before a generated row overwrites the rings' oldest.
    if (length() == prompt_end_ || length() == boundary_ || conversations_.due(active_)) { save_checkpoint(length() == boundary_); }
    return result;
}

void Program::end_sequence() noexcept {
    ahead_ = nullptr;
    if (unread() > 0 && active().provisional() == 0 && static_cast<std::int32_t>(conversations_.held(active_).size()) == length()) {
        try {
            save_checkpoint(false);
        } catch (...) { conversations_.forget(active_); } // the copy may not have happened
    }
    prompt_end_ = length();
}

bool Program::recover() noexcept {
    // The pass stopped between two layers: what it queued still runs and still reads the staging words.
    if (cudaStreamSynchronize(stream_) != cudaSuccess) { return false; }
    ahead_      = nullptr;
    rows_       = nullptr;
    running_    = nullptr;
    prompt_end_ = length(); // its rows stay provisional; the next prompt resumes from a checkpoint or starts empty
    return true;
}

void Program::forget() {
    conversations_.forget(active_);
    active().reset();
    ahead_      = nullptr;
    prompt_end_ = 0;
    tokens_.clear();
}

void Program::forget_all() {
    forget();
    for (std::uint32_t i = 0; i < conversations_.size(); ++i) {
        conversations_.forget(i);
        states_[i]->reset();
    }
}

execution::ForwardResult Program::decode(std::span<const std::int32_t> tokens) {
    if (tokens.empty() || tokens.size() > static_cast<std::size_t>(execution::kMaxVerifyRows)) {
        throw std::invalid_argument("hy4_flash: a decode pass holds 1..8 tokens");
    }
    drop_failed_pass();
    const auto length = static_cast<std::size_t>(state().length());
    ahead_            = nullptr;
    tokens_.resize(length);
    prompt_end_ = state().length();
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    return run(tokens, engram_.request(history(length), tokens));
}

void Program::commit(std::int32_t rows) {
    active().commit(rows);
    prompt_end_ = length();
    tokens_.resize(static_cast<std::size_t>(length()));
}

Tensor Program::logits(const Tensor& hidden, std::int32_t first, std::int32_t columns) {
    return forward_.logits(hidden, first, columns, stream_);
}

} // namespace infernix::models::hy4_flash
