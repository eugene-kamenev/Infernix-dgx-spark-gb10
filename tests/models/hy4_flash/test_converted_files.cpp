// The converter's files, loaded by the engine. tests/convert/test_hy4_flash.py writes the fixtures: the directory and the resources
// of what the official command makes from a two-layer checkpoint of the model's widths, for every recipe. The weights read as zeros, so
// this says that every operand is found, in a shape and format the program computes with, and nothing about its values.

#include "artifact/framing.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "models/hy4_flash/dfly/checkpoint.h"
#include "models/hy4_flash/dfly/companion.h"
#include "models/hy4_flash/dfly/costs.h"
#include "models/hy4_flash/execution/engram.h"
#include "models/hy4_flash/execution/parameters.h"
#include "models/hy4_flash/frontend/frontend.h"
#include "models/hy4_flash/load.h"
#include "test_temp_path.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::models::hy4_flash;
using artifact::Json;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

/// The refusal's text, or "" when nothing was refused.
std::string refusal(const std::function<void()>& f) {
    try { f(); } catch (const std::exception& error) { return error.what(); }
    return {};
}

Json converted(const std::string& name) {
    std::ifstream in(std::string(INFERNIX_SOURCE_DIR) + "/tests/fixtures/hy4_flash/converted/" + name + ".json");
    if (!in) { throw std::runtime_error("no fixture " + name); }
    return Json::parse(in);
}

/// An artifact with the fixture's directory and resources, whose weights are holes; removed at the end.
class File {
public:
    File(const std::string& name, const Json& fixture) : path_(test::unique_temp_path(name + ".infernix")) {
        const Json& directory = fixture.at("directory");
        const std::string json = directory.dump();
        const std::uint64_t payload = (artifact::kHeaderBytes + json.size() + artifact::kPayloadAlignment - 1) / artifact::kPayloadAlignment * artifact::kPayloadAlignment;
        std::ofstream out(path_, std::ios::binary);
        std::array<char, artifact::kHeaderBytes> header{};
        for (std::size_t i = 0; i < 8; ++i) {
            header[i]     = static_cast<char>(artifact::kEntryMagic[i]);
            header[8 + i] = static_cast<char>(std::uint64_t{json.size()} >> (8 * i));
        }
        out.write(header.data(), header.size());
        out.write(json.data(), static_cast<std::streamsize>(json.size()));
        for (const auto& object : directory.at("objects")) {
            if (object.at("kind") != "resource") { continue; }
            const Json& stored = fixture.at("resources").at(object.at("id").get<std::string>());
            std::string bytes;
            if (stored.is_string()) {
                bytes = stored.get<std::string>();
            } else {
                const auto values = stored.get<std::vector<std::int32_t>>();
                bytes.assign(reinterpret_cast<const char*>(values.data()), values.size() * 4);
            }
            out.seekp(static_cast<std::streamoff>(payload + object.at("offset").get<std::uint64_t>()));
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        out.close();
        if (!out) { throw std::runtime_error("cannot write " + path_.string()); }
        std::filesystem::resize_file(path_, payload + directory.at("files").at(0).at("payload_bytes").get<std::uint64_t>());
    }
    ~File() {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }
    File(const File&)            = delete;
    File& operator=(const File&) = delete;
    [[nodiscard]] const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

void rename_binding(Json& fixture, const std::string& from, const std::string& to) {
    Json& bindings = fixture.at("directory").at("bindings");
    bindings[to]   = bindings.at(from);
    bindings.erase(from);
}

// Tensors that an earlier converter left for the program to join or split are refused, with the way out.
void test_earlier_layouts() {
    Json model = converted("text-fp8"), drafter = converted("dfly-fp8");
    const File good("earlier-target", model);
    const Config config = plan_load(artifact::Reader(good.path())).config();
    rename_binding(model, "text/layers/1/engram/bias", "text/layers/1/engram/key_bias");
    rename_binding(drafter, "dfly/correction/hidden_gate_up", "dfly/correction/gate");
    const File old_model("earlier-model", model), old_drafter("earlier-drafter", drafter);
    const auto refused = [](const std::string& why, const char* command) {
        check(why.find("onvert it again (python3 -m tools.convert --recipe " + std::string(command) + ")") != std::string::npos, std::string(command) + ", an earlier layout: " + why);
    };
    refused(refusal([&] { (void)plan_load(artifact::Reader(old_model.path())); }), "hy4_1_flash_nvfp4");
    refused(refusal([&] { (void)dfly::plan_companion(artifact::Reader(old_drafter.path()), config); }), "hy4_1_flash_dfly --components dfly");
}

// The volume written with text-fp8 also belongs to text-bf16, which was converted with --ngram-reuse; another volume does not.
void test_volume() {
    const auto header = converted("volume").at("header").get<std::string>();
    const std::filesystem::path path = test::unique_temp_path("rows.ngram");
    for (const char* preset : {"text-fp8", "text-bf16"}) {
        const File file(preset, converted(preset));
        const Config config = plan_load(artifact::Reader(file.path())).config();
        const auto why      = [&](std::string hex) {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            for (std::size_t i = 0; i < hex.size(); i += 2) { out.put(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16))); }
            out.close();
            std::filesystem::resize_file(path, config.engram.table.file_bytes);
            return refusal([&] { execution::EngramStage::check_volume(config, path); });
        };
        check(why(header).empty(), std::string(preset) + ": its own volume was refused: " + why(header));
        std::string other = header;
        other[2 * 44]     = other[2 * 44] == '0' ? '1' : '0'; // the volume's id
        check(why(other).find("does not belong to this artifact") != std::string::npos, std::string(preset) + ", another volume: " + why(other));
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

void load(const std::string& preset, DeviceContext& device) {
    const File file(preset, converted(preset));
    const artifact::Reader reader(file.path());
    check(is_hy4_flash(reader), preset + ": not recognized");
    auto plan           = plan_load(reader);
    const auto matrices = plan.matrices();
    const auto model    = materialize_model(std::move(plan), device);
    const execution::Parameters parameters(*model);
    check(parameters.layers.size() == 2 && parameters.layers[0].indexer && !parameters.layers[0].moe && parameters.layers[1].moe && parameters.layers[1].engram,
          preset + ": the fixture lacks a kind of layer");

    FrontendResources resources;
    resources.tokenizer_json         = model->resource("tokenizer.json");
    resources.tokenizer_config_json  = model->resource("tokenizer_config.json");
    resources.generation_config_json = model->resource("generation_config.json");
    parse_resources(resources, static_cast<std::uint32_t>(model->config().vocab_size));
    const Frontend frontend(resources, {});
    check(frontend.detokenize(frontend.tokenize_text("abc")) == "abc", preset + ": the tokenizer does not give a text back");

    for (const std::string drafter : {"dfly-fp8", "dfly-bf16"}) {
        const File beside(drafter, converted(drafter));
        const artifact::Reader companion(beside.path());
        dfly::require_same_checkpoint(reader.directory(), companion.directory(), drafter);
        const auto planned    = dfly::plan_companion(companion, model->config());
        const std::string why = refusal([&] { (void)dfly::round_costs(matrices, planned.matrices); });
        check(preset == "text-fp8" ? why.empty() : why.find("--spec off") != std::string::npos, preset + " with " + drafter + ": " + (why.empty() ? "accepted" : why));
        if (preset == "text-fp8") { (void)dfly::load_companion(companion, model->config(), device); }
    }
    std::printf("%s: every operand bound\n", preset.c_str());
}

} // namespace

int main() {
    try {
        test_earlier_layouts();
        test_volume();
        DeviceContext device;
        for (const char* preset : {"text-fp8", "text-bf16"}) { load(preset, device); }
    } catch (const std::exception& error) { check(false, error.what()); }
    std::printf("converted files: %s, %d failures\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
