// The Program's promise that a row's bits do not depend on how it was read, on the first layers of the converted model
// (INFERNIX_HY4_ARTIFACT, its Engram volume beside it). Six layers hold every kind there is: full and sliding attention,
// dense and expert MLP, Engram. INFERNIX_HY4_LAYERS runs more of them. Every comparison is bit for bit:
//   prompts   read in passes of other widths, against one pass;
//   drafts    passes of 2..8 rows, all kept or some rejected, against single steps; logits of several rows, against one;
//   reuse     a prompt that takes over a kept conversation, against a Program that keeps nothing.

#include "artifact/reader.h"
#include "core/device.h"
#include "hy4_flash_fixtures.h"
#include "models/hy4_flash/execution/parameters.h"
#include "models/hy4_flash/execution/state.h"
#include "models/hy4_flash/load.h"
#include "models/hy4_flash/program/program.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <random>
#include <span>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::models::hy4_flash;

namespace {

using Tokens = std::vector<std::int32_t>;
using Rows   = std::vector<std::vector<std::uint16_t>>; // final hidden rows

int failures = 0;
void check(bool ok, const std::string& what) {
    failures += !ok;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
}

// `got` are the rows of `want` from `first` on.
void same(const Rows& got, const Rows& want, std::size_t first, const std::string& what) {
    std::size_t bad = first + got.size() > want.size() ? 1 : 0;
    for (std::size_t i = 0; bad == 0 && i < got.size(); ++i) { bad += got[i] != want[first + i]; }
    check(bad == 0 && !got.empty(), what + ": " + std::to_string(got.size()) + " rows");
}

Tokens random_text(std::size_t n, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    Tokens out(n);
    for (auto& id : out) { id = static_cast<std::int32_t>(1000 + rng() % 99000); }
    return out;
}
Tokens joined(std::initializer_list<std::span<const std::int32_t>> parts) {
    Tokens out;
    for (const auto& part : parts) { out.insert(out.end(), part.begin(), part.end()); }
    return out;
}

template <class T>
std::vector<T> download(const Tensor& t, cudaStream_t stream) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<T> out(static_cast<std::size_t>(t.ne[0]) * static_cast<std::size_t>(t.ne[1]));
    CUDA_CHECK(cudaMemcpy(out.data(), t.data, out.size() * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}

struct Runner {
    const execution::Parameters& parameters;
    std::string volume;
    DeviceContext& device;

    Program program(std::uint32_t chunk, std::uint32_t conversations = 1, std::uint32_t checkpoints = 0) const {
        return Program(parameters, {.max_context = 8192, .prefill_chunk = chunk, .engram_volume = volume, .conversations = conversations, .checkpoints = checkpoints},
                       device);
    }
    void append(Rows& rows, const Tensor& hidden, std::int32_t keep) const {
        const auto all = download<std::uint16_t>(hidden, device.stream);
        const auto h   = static_cast<std::ptrdiff_t>(hidden.ne[0]);
        for (std::int32_t i = 0; i < keep; ++i) { rows.emplace_back(all.begin() + i * h, all.begin() + (i + 1) * h); }
    }
    // Every row a prompt still had to read; `reused`: the tokens taken over.
    Rows read(Program& p, const Tokens& prompt, std::int32_t boundary = 0, std::int32_t* reused = nullptr) const {
        const std::int32_t had = p.begin_prompt(prompt, boundary, reused != nullptr);
        if (reused != nullptr) { *reused = had; }
        Rows rows;
        while (p.unread() > 0) {
            const auto pass = p.read_pass();
            append(rows, pass.hidden, pass.hidden.ne[1]);
        }
        return rows;
    }
    Rows fresh(const Tokens& prompt, std::int32_t boundary = 0) const {
        Program p = program(4096);
        return read(p, prompt, boundary);
    }
    // One decode pass over `tokens`, of which the first `keep` stay.
    void step(Program& p, std::span<const std::int32_t> tokens, std::int32_t keep, Rows* rows = nullptr) const {
        const auto pass = p.decode(tokens);
        if (rows != nullptr) { append(*rows, pass.hidden, keep); }
        p.commit(keep);
    }
};

void prompts(const Runner& run, const Tokens& prompt, const Rows& whole) {
    for (const std::uint32_t chunk : {128U, 200U, 512U, 1024U, 1436U}) { // 1436 leaves the least last pass, 64
        Program p = run.program(chunk);
        same(run.read(p, prompt), whole, 0, "a prompt in passes of " + std::to_string(chunk) + " against one pass");
    }
}

void drafts(const Runner& run, const Tokens& prompt, const Tokens& reply) {
    constexpr std::size_t kRows = 80;
    const std::span<const std::int32_t> text(reply);
    Rows single;
    {
        Program p = run.program(4096);
        (void)run.read(p, prompt);
        for (std::size_t i = 0; i < kRows; ++i) { run.step(p, text.subspan(i, 1), 1, &single); }
    }
    for (const std::size_t width : {2U, 3U, 5U, 7U, 8U}) {
        Program p = run.program(4096);
        (void)run.read(p, prompt);
        Rows got;
        for (std::size_t i = 0; i + width <= kRows; i += width) { run.step(p, text.subspan(i, width), static_cast<std::int32_t>(width), &got); }
        same(got, single, 0, "passes of " + std::to_string(width) + " rows, all kept, against single steps");
    }
    {
        Program p        = run.program(4096);
        (void)run.read(p, prompt);
        const auto wrong = random_text(8, 99);
        Rows got;
        for (std::size_t at = 0, round = 0; at + 8 <= kRows; ++round) {
            const std::size_t keep = 1 + round * 3 % 8;
            run.step(p, joined({text.subspan(at, keep), std::span(wrong).subspan(keep)}), static_cast<std::int32_t>(keep), &got);
            at += keep;
        }
        same(got, single, 0, "passes of 8 rows of which 1..8 are kept, against single steps");
    }
    Program p = run.program(4096);
    (void)run.read(p, prompt);
    const auto pass = p.decode(text.subspan(0, 8));
    std::vector<std::uint32_t> alone;
    for (std::int32_t i = 0; i < 8; ++i) {
        const auto one = download<std::uint32_t>(p.logits(pass.hidden, i, 1), run.device.stream);
        alone.insert(alone.end(), one.begin(), one.end());
    }
    for (std::int32_t width = 2; width <= 8; ++width) {
        const auto together = download<std::uint32_t>(p.logits(pass.hidden, 0, width), run.device.stream);
        check(std::equal(together.begin(), together.end(), alone.begin()), "logits of " + std::to_string(width) + " rows in one call against one call each");
    }
    p.commit(0);
}

void reuse(const Runner& run, const Tokens& first, const Tokens& reply) {
    constexpr std::int32_t kBoundary = 600; // the system block's end
    const std::span<const std::int32_t> text(reply);
    Program kept        = run.program(4096, 3, 16);
    std::int32_t reused = 0;
    const auto turn     = [&](const Tokens& prompt, std::int32_t least, const std::string& what) {
        const Rows got = run.read(kept, prompt, kBoundary, &reused);
        same(got, run.fresh(prompt, kBoundary), static_cast<std::size_t>(reused), what + ", " + std::to_string(reused) + " tokens taken over");
        check(reused >= least, what + ": at least " + std::to_string(least) + " taken over");
    };
    turn(first, 0, "the first prompt");
    for (std::size_t i = 0; i < 300; i += 5) { run.step(kept, text.subspan(i, 8), 5); } // more than the rings can take back
    kept.end_sequence();
    const auto second = joined({first, text.subspan(0, 300), random_text(300, 3)});
    turn(second, 1400, "the next turn, after a drafted reply");
    kept.end_sequence();
    turn(second, 1400, "the same prompt again");
    for (std::size_t i = 0; i < 40; ++i) { run.step(kept, text.subspan(i, 1), 1); }
    kept.end_sequence();
    turn(joined({std::span(first).subspan(0, 1000), random_text(900, 4)}), kBoundary, "an edit in the middle");
    kept.end_sequence();
    turn(joined({second, random_text(200, 5)}), 1400, "back to the first conversation");

    // A read given up part way, then resumed; and single steps after a prompt that took over most of its text.
    Program small      = run.program(512, 3, 16);
    const auto longer  = random_text(3000, 6);
    const auto against = [&](const Tokens& prompt) {
        Program p = run.program(512);
        return run.read(p, prompt);
    };
    (void)small.begin_prompt(longer, 0, true);
    (void)small.read_pass();
    (void)small.read_pass();
    small.end_sequence();
    const Rows resumed = run.read(small, longer, 0, &reused);
    same(resumed, against(longer), static_cast<std::size_t>(reused), "a prompt given up after two passes, sent again");
    check(reused > 0, "the passes it had read are taken over");
    for (std::size_t i = 0; i < 150; ++i) { run.step(small, text.subspan(i, 1), 1); }
    small.end_sequence();
    const auto next = joined({longer, text.subspan(0, 150), random_text(300, 3)});
    const Rows got  = run.read(small, next, 0, &reused);
    Program plain   = run.program(512);
    same(got, run.read(plain, next), static_cast<std::size_t>(reused), "its next turn");
    Rows a, b;
    for (std::size_t i = 200; i < 216; ++i) {
        run.step(small, text.subspan(i, 1), 1, &a);
        run.step(plain, text.subspan(i, 1), 1, &b);
    }
    same(a, b, 0, "single steps after it");
}

// Which lengths a State can go back to: the ring of token keys must still hold the open group's earlier tokens.
void rollback(const Config& config) {
    execution::State state(config, 1, 1024);
    const auto can = [&](std::int32_t length) { return state.can_return_to(length); };
    state.append(100);
    check(can(100) && can(96) && can(39) && can(36) && !can(35) && can(32) && !can(101), "the lengths a State of 100 rows returns to");
    state.commit(50);
    state.append(2);
    state.commit(2);
    check(state.length() == 52 && can(37) && !can(35), "the rings stay rewritten after rows were taken back");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { return test::hy4_flash::skip_without_device(); }
    const char* artifact = std::getenv("INFERNIX_HY4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') { return test::hy4_flash::skip("INFERNIX_HY4_ARTIFACT is not set"); }
    const char* asked = std::getenv("INFERNIX_HY4_LAYERS");
    try {
        DeviceContext device;
        const artifact::Reader reader(artifact);
        const auto model = materialize_model(plan_load(reader, {.layers = asked == nullptr ? 6U : static_cast<std::uint32_t>(std::stoul(asked))}), device);
        const execution::Parameters parameters(*model);
        const Runner run{parameters, std::string(artifact) + ".ngram", device};
        const auto prompt = random_text(1500, 1), reply = random_text(400, 2);
        rollback(parameters.config());
        prompts(run, prompt, run.fresh(prompt));
        drafts(run, prompt, reply);
        reuse(run, prompt, reply);
    } catch (const std::exception& error) { check(false, error.what()); }
    std::printf("hy4_flash program bits: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
