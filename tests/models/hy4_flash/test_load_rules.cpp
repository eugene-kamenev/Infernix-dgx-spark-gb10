// What a start refuses from an artifact's directory alone, before any weight is read. Host only, no model files.

#include "models/hy4_flash/config.h"
#include "models/hy4_flash/dfly/checkpoint.h"
#include "models/hy4_flash/dfly/companion.h"
#include "models/hy4_flash/dfly/costs.h"
#include "models/hy4_flash/matrices.h"

#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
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

Json table(const char* format, std::uint32_t row_bytes) {
    const std::uint64_t rows = 16, per_block = 4096 / row_bytes, blocks = (rows + per_block - 1) / per_block;
    return {{"format", format}, {"rows", rows}, {"row_bytes", row_bytes}, {"rows_per_block", per_block}, {"block_bytes", 4096},
            {"header_bytes", 4096}, {"blocks", blocks}, {"file_bytes", 4096 + blocks * 4096}, {"volume_id", std::string(32, '0')}};
}

// A sparse layer with a dense MLP, and a sliding layer with experts and the Engram: together every kind of matrix.
artifact::Directory directory() {
    Json ones = Json::array(), offsets = Json::array();
    for (int i = 0; i < kEngramHeads; ++i) { ones.push_back(1), offsets.push_back(i); }
    const Json engram = {{"ngram_size", 3}, {"heads_per_ngram", 8}, {"head_width", 96}, {"pad_token_id", 0}, {"table", table("bf16", 192)},
                         {"layers", Json::array({{{"layer", 1}, {"row_base", 0}, {"rows", 16}, {"head_sizes", ones}, {"head_offsets", offsets},
                                                  {"multipliers", {1, 3, 5}}}})}};
    artifact::Directory out;
    out.components["text"].config = {
        {"architectures", Json::array({"HYV4FlashForCausalLM"})}, {"model_type", "hy4_flash"}, {"hidden_size", 3072}, {"vocab_size", 120832},
        {"num_hidden_layers", 2}, {"max_position_embeddings", 262144}, {"intermediate_size", 13824}, {"q_lora_rank", 1024}, {"kv_lora_rank", 512},
        {"qk_nope_head_dim", 192}, {"qk_rope_head_dim", 64}, {"v_head_dim", 256}, {"sliding_window", 512}, {"rms_norm_eps", 1e-5},
        {"layer_types", {"sparse", "sliding"}}, {"ffn_layer_types", {"dense", "moe"}}, {"sparse_num_attention_heads", 32},
        {"sliding_num_attention_heads", 64}, {"sparse_rope_theta", 1e4}, {"sliding_rope_theta", 1e4}, {"mrope_section", {12, 10, 10}},
        {"index_num_heads", 16}, {"index_head_dim", 128}, {"index_topk", 2048}, {"index_group_size", 4}, {"num_experts", 512},
        {"num_experts_per_tok", 16}, {"moe_intermediate_size", 1536}, {"moe_latent_size", 1536}, {"routed_scaling_factor", 3.998},
        {"expert_gate_max", 10.0}, {"expert_up_limit", 10.0}, {"hc_streams", 4}, {"hc_eps", 1e-6}, {"hc_magnitude", 2.0}, {"bos_token_id", 1},
        {"eos_token_id", 2}, {"pad_token_id", 0}, {"engram", engram}};
    return out;
}

// The volume holds BF16 rows.
void test_engram_rows() {
    auto d = directory();
    check(refusal([&] { (void)parse_config(d); }).empty(), "a well-formed config was refused");
    d.components["text"].config["engram"]["table"] = table("fp8_e4m3fn_row_bf16", 98);
    check(refusal([&] { (void)parse_config(d); }).find("BF16 rows") != std::string::npos, "a volume of FP8 rows was accepted or refused without a reason");
}

/// What a matrix may be stored in, by name without its layer and by shape.
using Rules = std::map<std::tuple<std::string, std::uint64_t, std::uint64_t>, std::set<QType>>;

const std::map<std::string, QType> kNames{{"bf16", QType::BF16}, {"fp8", QType::FP8_E4M3FN_ROW_BF16}};

Rules listed(const std::string& component) {
    std::ifstream in(std::string(INFERNIX_SOURCE_DIR) + "/tests/fixtures/hy4_flash/matrix_formats.txt");
    Rules out;
    for (std::string line; std::getline(in, line);) {
        std::istringstream words(line);
        std::string name, format;
        std::uint64_t rows = 0, columns = 0;
        if (line.starts_with('#') || !(words >> name >> rows >> columns) || !name.starts_with(component)) { continue; }
        while (words >> format) { out[{name, rows, columns}].insert(kNames.at(format)); }
    }
    return out;
}

/// The loader's own rules, over every format there is.
Rules decided(const std::vector<MatrixDemand>& matrices) {
    Rules out;
    for (const auto& m : matrices) {
        auto& formats = out[{std::regex_replace(m.name(), std::regex("layers/[0-9]+/"), ""), m.rows(), m.columns}];
        for (int i = 0; i < 256; ++i) {
            if (takes(m, static_cast<QType>(i))) { formats.insert(static_cast<QType>(i)); }
        }
    }
    return out;
}

void test_text_formats() {
    const Config config = parse_config(directory());
    const auto have = decided(text_matrices(config, config.num_hidden_layers)), want = listed("text/");
    for (const auto& [key, formats] : have) {
        const auto found = want.find(key);
        check(found != want.end() && found->second == formats, std::get<0>(key) + ": the loader's formats are not the listed ones");
    }
    for (const auto& [key, formats] : want) { check(have.contains(key), std::get<0>(key) + ": listed, but no matrix of the loader's"); }
    check(!want.empty(), "the list of formats is empty");
}

std::vector<StoredMatrix> stored(const std::vector<MatrixDemand>& matrices, QType format) {
    std::vector<StoredMatrix> out;
    for (const auto& m : matrices) { out.push_back({m.name(), m.use, m.use == MatrixUse::Selective ? QType::BF16 : format}); }
    return out;
}

// Costs are measured for two pairs of files: an FP8 target with an FP8 or a BF16 drafter. Every other pair is refused from the
// directories, with the matrix's name, a readable format and the way out.
void test_round_costs() {
    constexpr QType fp8  = QType::FP8_E4M3FN_ROW_BF16;
    const Config config  = parse_config(directory());
    const auto demands   = text_matrices(config, config.num_hidden_layers);
    auto drafter_demands = dfly::companion_matrices();
    const auto listed_dfly = listed("dfly/");
    for (const auto& m : drafter_demands) {
        const auto found = listed_dfly.find({std::regex_replace(m.name(), std::regex("layers/[0-9]+/"), ""), m.rows(), m.columns});
        check(found != listed_dfly.end() && found->second == std::set<QType>{QType::BF16, fp8}, m.name() + ": not as listed");
        check(takes(m, QType::BF16) && takes(m, fp8), m.name() + ": the drafter cannot compute it as listed");
    }
    check(listed_dfly.size() * static_cast<std::size_t>(dfly::kLayers) == drafter_demands.size(), "the drafter's list has another length");

    auto target = stored(demands, fp8);
    for (const QType drafter : {QType::BF16, fp8}) {
        check(refusal([&] { (void)dfly::round_costs(target, stored(drafter_demands, drafter)); }).empty(), "a measured pair was refused");
    }
    const auto refused = [&](const std::vector<StoredMatrix>& t, const std::vector<StoredMatrix>& d, const std::string& name, const char* format) {
        const std::string why = refusal([&] { (void)dfly::round_costs(t, d); });
        check(why.find(name) != std::string::npos && why.find(format) != std::string::npos && why.find("--spec off") != std::string::npos,
              name + " in " + format + ": accepted, or refused with a poor reason: " + why);
    };
    refused(stored(demands, QType::BF16), stored(drafter_demands, fp8), "target", "bf16");
    refused(target, stored(drafter_demands, QType::NVFP4), "drafter", "nvfp4");
    // One matrix in another format, wherever it is.
    for (auto& m : target) {
        if (m.use == MatrixUse::Selective || m.use == MatrixUse::Rows) { continue; }
        m.format = QType::BF16;
        refused(target, stored(drafter_demands, fp8), m.name, "bf16");
        m.format = fp8;
    }
    auto drafter = stored(drafter_demands, fp8);
    for (std::size_t i = 1; i < drafter.size(); ++i) {
        drafter[i].format = QType::BF16;
        refused(target, drafter, drafter[i].name, "bf16");
        drafter[i].format = fp8;
    }
}

void test_same_checkpoint() {
    artifact::Directory model, drafter;
    const auto why = [&] { return refusal([&] { dfly::require_same_checkpoint(model, drafter, "file.dfly"); }); };
    const Json earlier = {{"source_manifest", {{"repo", "a/b"}, {"revision", "c"}}}}; // what the converter wrote before
    const Json now = {{"source_fingerprint", "1f"}}, other = {{"source_fingerprint", "2f"}};
    model.provenance = now, drafter.provenance = now;
    check(why().empty(), "a drafter of the model's checkpoint was refused");
    drafter.provenance = other;
    check(why().find("file.dfly was made from another checkpoint") != std::string::npos, "another checkpoint's drafter: " + why());
    drafter.provenance = earlier;
    check(why().find("drafter file.dfly does not say") != std::string::npos && why().find("--recipe hy4_1_flash_dfly --components dfly") != std::string::npos, "a drafter converted earlier: " + why());
    model.provenance = earlier;
    check(why().find("the model does not say") != std::string::npos && why().find("--recipe hy4_1_flash_nvfp4") != std::string::npos, "a pair converted earlier: " + why());
}

} // namespace

int main() {
    test_same_checkpoint();
    test_engram_rows();
    test_text_formats();
    test_round_costs();
    std::printf("load rules: %s, %d failures\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
