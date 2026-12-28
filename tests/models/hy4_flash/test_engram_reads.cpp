// EngramStage over a volume whose reads really fail: the file is cut short and grown back while the stage
// holds it open. Row bytes are a closed form of the row id, which is the oracle.
//   - a failure that ends within the retries is not seen by the caller;
//   - a lasting one throws runtime::RecoverableExecutionError and gives out no row, also when only some of the
//     request's blocks are missing;
//   - after it, the same request and others return exactly the volume's rows (nothing wrong was cached);
//   - check_volume refuses a missing, a short and a foreign file.
//   - a request nobody holds any more is not tried again, and its buffer serves the next one.
// Exit 77 without a device (page-locked buffers).

#include "hy4_flash_fixtures.h"
#include "models/hy4_flash/execution/engram.h"
#include "runtime/contract/execution.h"

#include <cuda_runtime.h>

#include <unistd.h>

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <thread>

using namespace infernix;
using namespace infernix::models::hy4_flash;
using execution::EngramStage;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

constexpr std::uint32_t kRow = 2 * kEngramWidth, kBlock = 4096, kPerBlock = kBlock / kRow;
constexpr std::int32_t kVocab = 50000;

std::uint8_t expected(std::uint64_t row, std::size_t k) {
    return static_cast<std::uint8_t>((row * 2654435761ULL >> (8 * (k % 4))) + k * 13);
}

Config make_volume(const std::filesystem::path& path) {
    Config c;
    c.vocab_size          = kVocab;
    c.engram.pad_token_id = 0;
    EngramTableConfig& t  = c.engram.table;
    for (std::uint32_t r = 0; r < 2; ++r) {
        EngramLayerConfig layer;
        layer.layer       = r;
        layer.row_base    = t.rows;
        layer.multipliers = {0x9E3779B97F4A7C15ULL + r, 0xC2B2AE3D27D4EB4FULL, 0x165667B19E3779F9ULL};
        std::uint64_t at  = 0;
        for (std::size_t h = 0; h < kEngramHeads; ++h) {
            layer.head_sizes[h]   = 2003 + 2 * h;
            layer.head_offsets[h] = at;
            at += layer.head_sizes[h];
        }
        t.rows += at;
        c.engram.layers.push_back(layer);
    }
    t.format         = "bf16";
    t.row_bytes      = kRow;
    t.rows_per_block = kPerBlock;
    t.block_bytes    = kBlock;
    t.header_bytes   = kBlock;
    t.blocks         = (t.rows + kPerBlock - 1) / kPerBlock;
    t.file_bytes     = kBlock + t.blocks * kBlock;
    std::iota(t.volume_id.begin(), t.volume_id.end(), std::uint8_t{3});
    std::vector<std::uint8_t> page(kBlock);
    const auto put = [&](std::size_t at, auto value) { std::memcpy(page.data() + at, &value, sizeof value); };
    std::memcpy(page.data(), "NINFERNG", 8);
    put(8, std::uint32_t{1});
    put(12, t.header_bytes);
    put(16, t.rows);
    put(24, t.row_bytes);
    put(28, t.rows_per_block);
    put(32, t.block_bytes);
    put(36, t.blocks);
    std::memcpy(page.data() + 44, t.volume_id.data(), 16);
    std::ofstream out(path, std::ios::binary);
    const auto write = [&] { out.write(reinterpret_cast<const char*>(page.data()), kBlock); };
    write();
    for (std::uint64_t b = 0; b < t.blocks; ++b) {
        std::fill(page.begin(), page.end(), std::uint8_t{0xEE});
        for (std::uint32_t r = 0; r < kPerBlock; ++r) {
            for (std::size_t k = 0; k < kRow; ++k) { page[r * kRow + k] = expected(b * kPerBlock + r, k); }
        }
        write();
    }
    return c;
}

enum class Outcome { Rows, Failed, Wrong };

struct Fixture {
    std::filesystem::path path;
    Config config;
    std::vector<std::int32_t> map;
    std::mt19937 random{11};

    void resize(std::uint64_t bytes) const { std::filesystem::resize_file(path, bytes); }
    // Growing back leaves holes, so the data is put back from the copy.
    void restore() const {
        std::ifstream in(path.string() + ".whole", std::ios::binary);
        std::fstream out(path, std::ios::binary | std::ios::in | std::ios::out);
        out << in.rdbuf();
    }
    std::vector<std::int32_t> tokens(std::size_t n) {
        std::vector<std::int32_t> out(n);
        for (auto& id : out) { id = static_cast<std::int32_t>(random() % kVocab); }
        return out;
    }
    Outcome read(EngramStage& stage, const std::vector<std::int32_t>& ids) const {
        const auto ticket = stage.request({}, ids);
        for (int record = 0; record < 2; ++record) {
            std::vector<std::uint8_t> got;
            try {
                const Tensor rows = stage.rows(ticket, record);
                got.resize(rows.bytes());
                if (cudaMemcpy(got.data(), rows.data, got.size(), cudaMemcpyDefault) != cudaSuccess) { return Outcome::Wrong; }
            } catch (const runtime::RecoverableExecutionError&) {
                // The other record of a failed request must be refused as well.
                try {
                    (void)stage.rows(ticket, 1 - record);
                } catch (const runtime::RecoverableExecutionError&) { return record == 0 ? Outcome::Failed : Outcome::Wrong; }
                return Outcome::Wrong;
            }
            std::vector<std::uint32_t> want(ids.size() * kEngramHeads);
            engram_rows_of(record, ids, want);
            for (std::size_t i = 0; i < want.size(); ++i) {
                for (std::size_t k = 0; k < kRow; ++k) {
                    if (got[i * kRow + k] != expected(want[i], k)) { return Outcome::Wrong; }
                }
            }
        }
        return Outcome::Rows;
    }
    void engram_rows_of(int record, const std::vector<std::int32_t>& ids, std::vector<std::uint32_t>& out) const {
        execution::engram_rows(config.engram, config.engram.layers[static_cast<std::size_t>(record)], map, {}, ids, out);
    }
};

bool refused(const Config& c, const std::filesystem::path& path) {
    try {
        EngramStage::check_volume(c, path);
    } catch (const std::exception& error) {
        std::cout << "refused: " << error.what() << '\n';
        return true;
    }
    return false;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { return infernix::test::hy4_flash::skip_without_device(); }
    Fixture f;
    f.path   = std::filesystem::temp_directory_path() / ("hy4_engram_reads_" + std::to_string(::getpid()) + ".ngram");
    f.config = make_volume(f.path);
    std::filesystem::copy_file(f.path, f.path.string() + ".whole");
    f.map.resize(kVocab);
    std::iota(f.map.begin(), f.map.end(), 1);
    const std::uint64_t whole = f.config.engram.table.file_bytes;
    try {
        EngramStage::check_volume(f.config, f.path);
        EngramStage stage(f.config, f.map, f.path, 2, 2048);
        // One token (a decode step) and a prompt pass, which the volume reads on several threads.
        for (const std::size_t n : {std::size_t{1}, std::size_t{700}}) {
            const std::string name = std::to_string(n) + " tokens: ";
            check(f.read(stage, f.tokens(n)) == Outcome::Rows, name + "a good read");
            for (const std::uint64_t cut : {std::uint64_t{kBlock}, whole / 2 / kBlock * kBlock}) {
                const auto ids = f.tokens(n);
                f.resize(cut);
                const auto before  = stage.counters().retries;
                const Outcome seen = f.read(stage, ids);
                // Half a file may still hold every block one token asks for.
                check(seen == Outcome::Failed || (n == 1 && cut != kBlock && seen == Outcome::Rows), name + "a cut volume fails");
                check(seen != Outcome::Failed || stage.counters().retries == before + 2, name + "after two retries");
                f.restore();
                check(f.read(stage, ids) == Outcome::Rows, name + "the same rows after the volume is back");
                check(f.read(stage, f.tokens(n)) == Outcome::Rows, name + "other rows after the volume is back");
            }
            // Back within the pauses (20 ms, then 100 ms).
            const auto ids = f.tokens(n);
            f.resize(kBlock);
            const auto before = stage.counters().retries;
            std::thread mend([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                f.restore();
            });
            const Outcome seen = f.read(stage, ids);
            mend.join();
            check(seen == Outcome::Rows && stage.counters().retries > before, name + "a short failure is retried");
        }
        { // A failed request, two behind it, and the stage closed while one retries.
            f.resize(kBlock);
            const auto a = stage.request({}, f.tokens(8)), b = stage.request({}, f.tokens(8));
            EngramStage closing(f.config, f.map, f.path.string() + ".whole", 2, 16);
            f.restore();
        }
        check(f.read(stage, f.tokens(5)) == Outcome::Rows, "after dropped tickets");
        { // Nobody waits for a dropped request's retries, nor for one the worker has not begun.
            f.resize(kBlock);
            const auto before = stage.counters().retries;
            auto running = stage.request({}, f.tokens(700)), waiting = stage.request({}, f.tokens(700));
            while (stage.counters().retries == before) { std::this_thread::yield(); } // the second retry is 100 ms away
            waiting.reset();
            running.reset();
            check(stage.counters().retries == before + 1, "a dropped request is not tried again");
            f.restore();
            check(f.read(stage, f.tokens(700)) == Outcome::Rows, "both buffers are free again");
            check(f.read(stage, f.tokens(700)) == Outcome::Rows, "and hold the rows of later requests");
        }
        check(refused(f.config, f.path.string() + ".none"), "a missing volume");
        Config other = f.config;
        other.engram.table.volume_id[0] ^= 1U;
        check(refused(other, f.path), "a foreign volume");
        f.resize(whole - kBlock);
        check(refused(f.config, f.path), "a short volume");
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        ++failures;
    }
    std::filesystem::remove(f.path);
    std::filesystem::remove(f.path.string() + ".whole");
    std::cout << (failures == 0 ? "ok\n" : "failed\n");
    return failures == 0 ? 0 : 1;
}
