// Qwen3.8-Flash-Next fast-path selection (models/qwen4_exp/program/fast_paths.h): where each fast
// path's kernels run, which configurations the registry qualifies it for, how a configuration is
// described, and the routes --a8-activations gives it. The selection itself (select_fast_paths) needs loaded parameters; the startup log and
// the quality gate's runs cover it.

#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "artifact/reader.h"
#include "models/load_options.h"
#include "models/qwen4_exp/config.h"
#include "models/qwen4_exp/load.h"
#include "models/qwen4_exp/program/fast_paths.h"

#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using infernix::FastPath;
using infernix::KvCacheStorage;
using infernix::QType;
using infernix::models::qwen4_exp::DenseKernels;
using infernix::models::qwen4_exp::FastPathConfiguration;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

struct Qwen4ScreenFixture {
    enum class HeadKind { Bf16, Fp8Row, SplitBf16 };

    infernix::test::artifact_fixture::Fixture file;

    static infernix::test::artifact_fixture::Json added_token(int id, const std::string& content) {
        return {{"id", id},        {"content", content}, {"special", true},    {"single_word", false},
                {"lstrip", false}, {"rstrip", false},    {"normalized", false}};
    }

    void tensor(const std::string& id, std::vector<std::uint64_t> shape, infernix::QType format = infernix::QType::BF16,
                infernix::QuantLayout layout = infernix::QuantLayout::Contiguous) {
        const auto g         = infernix::weight_geometry(format, layout, shape);
        const std::size_t align = std::max<std::size_t>(256, g.alignment);
        const std::size_t off   = (file.payload.size() + align - 1) / align * align;
        file.payload.resize(off + g.bytes);
        if (format == infernix::QType::NVFP4_MUL && layout == infernix::QuantLayout::ExpertRg16) {
            for (std::uint64_t e = 0; e < shape[0]; ++e) {
                for (int m = 0; m < 3; ++m) {
                    infernix::test::artifact_fixture::put_word(
                        file.payload, off + g.scale_offset + e * 12 + static_cast<std::size_t>(m) * 4, 0x3f800000U, 4);
                }
            }
        }
        file.root["objects"].push_back({{"id", id},
                                        {"kind", "tensor"},
                                        {"shape", shape},
                                        {"format", infernix::artifact::format_name(format)},
                                        {"layout", infernix::artifact::layout_name(layout)},
                                        {"offset", off},
                                        {"bytes", g.bytes}});
    }

    void resource(const std::string& role, const std::string& bytes) {
        const auto off = file.payload.size();
        for (const char c : bytes) { file.payload.push_back(std::byte(c)); }
        file.root["objects"].push_back({{"id", role},
                                        {"kind", "resource"},
                                        {"encoding", "raw_bytes_v1"},
                                        {"offset", off},
                                        {"bytes", bytes.size()}});
        file.root["components"]["text"]["resources"][role] = role;
    }

    void use(const std::string& name, const std::string& input) {
        file.root["uses"].push_back({{"parameter", name}, {"input", input}, {"activation_policy", "A16Only"}});
    }

    void parameter(const std::string& name, std::vector<std::uint64_t> shape, const std::string& input = {},
                   infernix::QType format = infernix::QType::BF16,
                   infernix::QuantLayout layout = infernix::QuantLayout::Contiguous) {
        tensor(name, std::move(shape), format, layout);
        file.root["bindings"][name] = {{"object", name}};
        if (!input.empty()) { use(name, input); }
    }

    Qwen4ScreenFixture(std::uint32_t h, HeadKind head_kind, bool include_screen,
                       std::uint32_t vocab_size = 272, std::uint32_t screen_rows = 0) {
        using infernix::QType;
        using infernix::QuantLayout;
        using infernix::test::artifact_fixture::Json;

        const std::uint32_t kVocab = vocab_size;
        const infernix::models::qwen4_exp::NgramConfig ngram{
            .vocab_size = kVocab, .eos_token_id = 0, .ngram_size = 3, .heads_per_ngram = 2,
            .ngram_vocab_size_base = 1000, .make_ngram_vocab_size_divisible_by = 16, .seed = 1234};
        const std::uint64_t rows = infernix::models::qwen4_exp::NgramHash(ngram, 0).table_rows();
        const std::uint64_t row_bytes = 16, per_block = 4096 / row_bytes;
        const std::uint64_t blocks = (rows + per_block - 1) / per_block;

        file.payload.clear();
        file.root = {
            {"components",
             {{"text",
               {{"config",
                 {{"architectures", {"Qwen4ExpForCausalLM"}},
                  {"model_type", "qwen4_exp_text"},
                  {"hidden_size", h},
                  {"vocab_size", kVocab},
                  {"num_hidden_layers", 2},
                  {"max_position_embeddings", 4096},
                  {"tie_word_embeddings", false},
                  {"rms_norm_eps", 1e-6},
                  {"layer_types", {"linear_attention", "full_attention"}},
                  {"num_attention_heads", 4},
                  {"num_key_value_heads", 1},
                  {"head_dim", 64},
                  {"rope_parameters", {{"rope_theta", 10000000.0}, {"partial_rotary_factor", 0.25}, {"mrope_section", {3, 3, 2}}}},
                  {"linear_num_key_heads", 2},
                  {"linear_key_head_dim", 16},
                  {"linear_num_value_heads", 4},
                  {"linear_value_head_dim", 16},
                  {"linear_conv_kernel_dim", 4},
                  {"output_gate_type", "sigmoid"},
                  {"num_experts", 8},
                  {"num_experts_per_tok", 2},
                  {"moe_intermediate_size", 32},
                  {"shared_expert_intermediate_size", 32},
                  {"norm_topk_prob", true},
                  {"hc_count", 4},
                  {"hc_lowrank", 8},
                  {"indexer_n_heads", 2},
                  {"indexer_kv_heads", 1},
                  {"indexer_head_dim", 32},
                  {"indexer_budget", 64},
                  {"indexer_compress_ratio", 4},
                  {"ple_layer_ids", {1}},
                  {"ple_embed_dim", 64},
                  {"ple_conv_kernel_size", 4},
                  {"ngram_size", 3},
                  {"heads_per_ngram", 2},
                  {"ngram_vocab_size_base", 1000},
                  {"make_ngram_vocab_size_divisible_by", 16},
                  {"seed", 1234},
                  {"split_ngram_parts", 1},
                  {"eos_token_id", 0},
                  {"ngram_table",
                   {{"format", "fp8_e4m3fn"},
                    {"rows", rows},
                    {"row_bytes", row_bytes},
                    {"rows_per_block", per_block},
                    {"block_bytes", 4096},
                    {"header_bytes", 4096},
                    {"blocks", blocks},
                    {"file_bytes", 4096 + blocks * 4096},
                    {"volume_id", "000102030405060708090a0b0c0d0e0f"}}}}}}}}},
            {"objects", Json::array()},
            {"bindings", Json::object()},
            {"uses", Json::array()},
            {"metadata", {{"name", "qwen4-screen-test"}}},
        };

        const std::uint64_t width = 4ULL * h;
        parameter("text/token_embedding", {kVocab, h});
        if (head_kind == HeadKind::SplitBf16) {
            tensor("output-head-storage", {kVocab, h}, QType::BF16, QuantLayout::Contiguous);
            const std::uint64_t mid = (kVocab / 2) * h;
            file.root["bindings"]["text/output_head"] = {
                {"parts", Json::array({{{"object", "output-head-storage"}, {"range", {0, mid}}},
                                       {{"object", "output-head-storage"}, {"range", {mid, std::uint64_t(kVocab) * h}}}})}};
            use("text/output_head", "text/final_hidden");
        } else if (head_kind == HeadKind::Fp8Row) {
            parameter("text/output_head", {kVocab, h}, "text/final_hidden", QType::FP8_E4M3FN_ROW_BF16,
                      QuantLayout::RowScale);
        } else {
            parameter("text/output_head", {kVocab, h}, "text/final_hidden");
        }

        const auto add_hc = [&](const std::string& prefix, bool combine) {
            parameter(prefix + "norm", {width});
            parameter(prefix + "down", {8, width}, prefix + "input");
            parameter(prefix + "up", {width, 8}, prefix + "mix_activation");
            if (combine) { parameter(prefix + "inject", {4, width}, prefix + "input"); }
        };
        add_hc("text/final_mixer/", false);

        for (int layer = 0; layer < 2; ++layer) {
            const std::string lp = "text/layers/" + std::to_string(layer) + "/";
            if (layer == 0) {
                const std::string pp = lp + "ple/", pi = lp + "ple/embeddings";
                parameter(pp + "key_projection", {width, 64}, pi);
                parameter(pp + "value_projection", {h, 64}, pi);
                parameter(pp + "key_norm", {width});
                parameter(pp + "query_norm", {width});
                parameter(pp + "conv_norm", {width});
                parameter(pp + "convolution", {4, width});
                parameter(pp + "ngram_scale", {1});
            }
            add_hc(lp + "attn_hc/", true);
            if (layer == 0) {
                const std::string gp = lp + "gdn/", gi = lp + "mixer_input";
                parameter(gp + "query", {32, h}, gi);
                parameter(gp + "key", {32, h}, gi);
                parameter(gp + "value", {64, h}, gi);
                parameter(gp + "z", {64, h}, gi);
                parameter(gp + "a_projection", {4, h}, gi);
                parameter(gp + "b_projection", {4, h}, gi);
                parameter(gp + "a_log", {4}, {}, QType::FP32);
                parameter(gp + "dt_bias", {4}, {}, QType::FP32);
                parameter(gp + "convolution", {4, 128});
                parameter(gp + "norm", {16});
                parameter(gp + "output", {h, 64}, gp + "gated_output");
            } else {
                const std::string ap = lp + "attention/", ai = lp + "mixer_input";
                parameter(ap + "query", {256, h}, ai);
                parameter(ap + "gate", {256, h}, ai);
                parameter(ap + "key", {64, h}, ai);
                parameter(ap + "value", {64, h}, ai);
                parameter(ap + "index_query", {64, h}, ai);
                parameter(ap + "index_key", {32, h}, ai);
                parameter(ap + "query_norm", {64});
                parameter(ap + "key_norm", {64});
                parameter(ap + "index_query_norm", {32});
                parameter(ap + "index_key_norm", {32});
                parameter(ap + "output", {h, 256}, ap + "gated_output");
            }
            add_hc(lp + "mlp_hc/", true);
            const std::string mp = lp + "moe/", mi = lp + "ffn_input";
            parameter(mp + "router", {8, h}, mi);
            parameter(mp + "shared_score", {1, h}, mi);
            parameter(mp + "shared/gate", {32, h}, mi);
            parameter(mp + "shared/up", {32, h}, mi);
            parameter(mp + "shared/down", {h, 32}, mp + "shared/product");
            parameter(mp + "experts", {8, h, 32}, mi, QType::NVFP4_MUL, QuantLayout::ExpertRg16);
        }
        if (include_screen) {
            const std::uint32_t rows_s = screen_rows != 0 ? screen_rows : kVocab;
            parameter("screen/output_head", {rows_s, h}, {}, QType::Q2_G64_FP16, QuantLayout::RowSplit);
        }

        Json vocab    = Json::object();
        unsigned next = 256;
        for (unsigned byte = 0; byte < 256; ++byte) {
            const bool visible =
                (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
            const unsigned cp = visible ? byte : next++;
            std::string token;
            if (cp < 128) {
                token.push_back(static_cast<char>(cp));
            } else {
                token.push_back(static_cast<char>(0xc0 | (cp >> 6)));
                token.push_back(static_cast<char>(0x80 | (cp & 63)));
            }
            vocab[token] = byte;
        }
        Json added                = Json::array();
        Json decoder              = Json::object();
        const std::array specials = {"<|endoftext|>",  "<|im_start|>",  "<|im_end|>",
                                     "<think>",        "</think>",      "<|vision_start|>",
                                     "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"};
        for (std::size_t i = 0; i < specials.size(); ++i) {
            const auto token = added_token(static_cast<int>(256 + i), specials[i]);
            if (i < 8) { added.push_back(token); }
            decoder[std::to_string(256 + i)] = token;
        }
        resource("tokenizer.json",
                 Json{{"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}},
                      {"added_tokens", added}}
                     .dump());
        resource("tokenizer_config.json", Json{{"added_tokens_decoder", decoder}}.dump());
        resource("generation_config.json", Json{{"eos_token_id", {256, 258}}}.dump());
        resource("chat_template.jinja", "template");
        file.root["files"] = Json::array({{{"path", nullptr}, {"payload_bytes", file.payload.size()}}});
        file.write();
    }
};

template <class Error>
bool refuses_with(const std::function<void()>& fn, const std::string& needle) {
    try {
        fn();
    } catch (const Error& error) {
        return std::string(error.what()).find(needle) != std::string::npos;
    }
    return false;
}

} // namespace

int main() {
    namespace q = infernix::models::qwen4_exp;
    int failures = 0;

    const infernix::EngineOptions options;
    const FastPathConfiguration dense8{DenseKernels::Q8, true, KvCacheStorage::Int8Group64};
    failures += check(q::fast_path_applies(FastPath::Q8SlicedK, dense8, options), "q8-sliced-k runs on Q8 dense weights");
    for (const DenseKernels dense : {DenseKernels::Bf16, DenseKernels::Fp8Row, DenseKernels::Ggml}) {
        failures += check(!q::fast_path_applies(FastPath::Q8SlicedK, {dense, true, KvCacheStorage::Int8Group64}, options),
                          "q8-sliced-k has no kernels for other dense formats");
    }
    // The Qwen3.8-27B attention paths have no Flash-Next kernels.
    failures += check(!q::fast_path_applies(FastPath::PromptPv8, dense8, options), "prompt-pv8 does not apply");
    failures += check(!q::fast_path_applies(FastPath::DecodeSplit64, dense8, options), "decode-split64 does not apply");

    failures += check(q::describe(dense8) == "Q8 dense, 4-bit expert activations, int8 KV",
                      "configuration description changed");
    failures += check(q::describe({DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}) ==
                          "FP8 dense, 16-bit expert activations, bf16 KV",
                      "configuration description changed");
    // Every GGUF block format is one dense kernel family, so every GGUF import shares a configuration.
    for (const QType qtype : {QType::GGML_Q4_K, QType::GGML_Q6_K, QType::GGML_IQ3_S, QType::GGML_IQ4_XS}) {
        failures += check(q::dense_kernels(qtype) == DenseKernels::Ggml, "a GGUF block format is not the GGUF family");
    }
    failures += check(q::dense_kernels(QType::Q8_G32_FP16) == DenseKernels::Q8 &&
                          q::dense_kernels(QType::FP8_E4M3FN_ROW_BF16) == DenseKernels::Fp8Row &&
                          q::dense_kernels(QType::BF16) == DenseKernels::Bf16,
                      "a dense format maps to the wrong kernel family");
    failures += check(q::describe({DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}) ==
                          "GGUF dense, 16-bit expert activations, int8 KV",
                      "GGUF configuration description changed");

    failures += check(q::fast_path_applies(FastPath::GdnConvFused, dense8, options), "gdn-conv-fused runs on Q8 dense weights");
    failures += check(!q::fast_path_applies(FastPath::GdnConvFused, {DenseKernels::Bf16, true, KvCacheStorage::Int8Group64}, options),
                      "gdn-conv-fused has no kernels for BF16 dense weights");
    failures += check(q::fast_path_applies(FastPath::QsaPrepareFused, dense8, options), "qsa-prepare-fused runs on INT8 KV");
    failures += check(!q::fast_path_applies(FastPath::QsaPrepareFused, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}, options),
                      "qsa-prepare-fused has no K4V2 kernel");

    // The kernel paths are qualified with Q8 dense weights and 4-bit experts on every KV format their
    // kernels serve: qsa-prepare-fused has none for K4V2.
    for (const KvCacheStorage kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                                    KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                                    KvCacheStorage::Q4KeyVq2Value}) {
        const FastPathConfiguration config{DenseKernels::Q8, true, kv};
        failures += check(q::fast_path_qualified(FastPath::Q8SlicedK, config) &&
                              q::fast_path_qualified(FastPath::GdnConvFused, config),
                          "the dense kernel paths are qualified on every KV format");
        failures += check(q::fast_path_qualified(FastPath::QsaPrepareFused, config) ==
                              q::fast_path_applies(FastPath::QsaPrepareFused, config, options),
                          "qsa-prepare-fused is qualified exactly where its kernel runs");
    }
    for (const FastPath path : {FastPath::Q8SlicedK, FastPath::GdnConvFused, FastPath::QsaPrepareFused}) {
        failures += check(!q::fast_path_qualified(path, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64}),
                          "a kernel path stays unqualified with 16-bit expert activations");
    }
    failures += check(q::fast_path_qualified(FastPath::ExpertA4OmmaNarrow, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}) &&
                          !q::fast_path_qualified(FastPath::ExpertA4OmmaNarrow, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64}),
                      "expert-a4-omma-narrow is qualified for DenseKernels::Q8 with 4-bit expert activations only");
    // fp8-a8-pair runs on recipe C (FP8 dense, 16-bit expert activations) where its own decode gate
    // passed; INT8, which fails its tail, by the owner's decision (2026-10-24).
    for (const KvCacheStorage kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                                    KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                                    KvCacheStorage::Q4KeyVq2Value})
        failures += check(q::fast_path_qualified(FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, false, kv}),
                          "fp8-a8-pair is registered on recipe C with every KV format");
    failures += check(!q::fast_path_qualified(FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, true, KvCacheStorage::Int8Group64}),
                      "fp8-a8-pair is not qualified with 4-bit expert activations");

    // The request-coupling paths are qualified with Q8 dense weights and 4-bit experts on every KV
    // format: speculation and cache resume by their joint arm, preemption by its increment arm.
    for (const KvCacheStorage kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                                    KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                                    KvCacheStorage::Q4KeyVq2Value}) {
        const FastPathConfiguration config{DenseKernels::Q8, true, kv};
        for (const FastPath path : {FastPath::AdaptiveSpeculation, FastPath::FreeCacheResume, FastPath::Preemption}) {
            failures += check(q::fast_path_qualified(path, config),
                              "the request-coupling paths are qualified on every KV format");
        }
    }

    q::FastPathSelection selection{.configuration = dense8, .paths = {}};
    const auto exact = selection.forward();
    failures += check(exact.dense_routes == infernix::ops::LinearRoutes::Exact && !exact.gdn_conv_fused &&
                          !exact.qsa_prepare_fused,
                      "the exact route without a selected path");
    selection.paths = {FastPath::Q8SlicedK, FastPath::GdnConvFused, FastPath::QsaPrepareFused};
    const auto fast = selection.forward();
    failures += check(fast.dense_routes == infernix::ops::LinearRoutes::Q8SlicedK && fast.gdn_conv_fused &&
                          fast.qsa_prepare_fused,
                      "each selected path sets its Forward flag");
    // q8-sliced-k's reduction order depends on the round's width; the fused kernels are per column.
    failures += check(!selection.request_invariant(), "q8-sliced-k couples a request to its round");
    selection.paths = {FastPath::GdnConvFused, FastPath::QsaPrepareFused};
    failures += check(selection.request_invariant(), "the fused kernels keep a request invariant");
    // gdn-conv-fused gives plain decode other bits than verification: where rows verify beside
    // other lanes, a row verifies in its own rounds and decodes plain beside others.
    selection.verifying_lanes = true;
    failures += check(!selection.request_invariant(), "gdn-conv-fused couples a verifying lane to the others");
    selection.paths = {FastPath::QsaPrepareFused};
    failures += check(selection.request_invariant(), "qsa-prepare-fused keeps a verifying lane invariant");
    selection.verifying_lanes = false;
    {
        const q::FastPathConfiguration q35_q8{DenseKernels::Q8, false,
                                              KvCacheStorage::Int8Group64, q::kQwen4MoeHidden};
        const q::FastPathConfiguration q35_bf16{DenseKernels::Bf16, false,
                                                KvCacheStorage::Int8Group64, q::kQwen4MoeHidden};
        failures += check(q::fast_path_applies(FastPath::Q8DualInt8, q35_q8, options) &&
                              !q::fast_path_applies(FastPath::Q8DualInt8, q35_bf16, options) &&
                              !q::fast_path_applies(FastPath::Q8DualInt8,
                                                    {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}, options),
                          "q8-dual-int8 applies to Qwen4-35B-A3B's Q8 dense only");
        q::FastPathSelection dual{.configuration = q35_q8, .paths = {FastPath::Q8DualInt8}};
        const auto flags = dual.forward();
        failures += check(infernix::ops::has_route(flags.prefill_routes, infernix::ops::LinearRoutes::Q8DualInt8) &&
                              flags.dense_routes == infernix::ops::LinearRoutes::Exact,
                          "q8-dual-int8 is a prefill route only");
    }

    // expert-a4-residual acts only on W4A16 experts (recipe C, NVIDIA FP4-Local and W4Dense with
    // --a16-experts), and routes an expert by its column count in the call, which batched rounds share
    // between requests.
    const FastPathConfiguration recipe_c{DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64};
    failures += check(q::fast_path_applies(FastPath::ExpertA4Residual, recipe_c, options),
                      "expert-a4-residual runs on W4A16 experts");
    failures += check(q::fast_path_applies(FastPath::ExpertA4Residual,
                                           {DenseKernels::Nvfp4, false, KvCacheStorage::Int8Group64}, options),
                      "expert-a4-residual runs on W4Dense's W4A16 experts (task T8, 2026-11-07)");
    failures += check(!q::fast_path_applies(FastPath::ExpertA4Residual, dense8, options),
                      "expert-a4-residual does not apply to W4A4 experts");
    for (const DenseKernels dense : {DenseKernels::Ggml, DenseKernels::Bf16}) {
        failures += check(!q::fast_path_applies(FastPath::ExpertA4Residual, {dense, false, KvCacheStorage::Int8Group64}, options),
                          "expert-a4-residual has no kernel for GGUF or block-FP8 experts");
    }
    failures += check(exact.expert_a4_terms == 0, "the exact route keeps W4A16 experts exact");
    selection.paths = {FastPath::ExpertA4Residual};
    failures += check(selection.forward().expert_a4_terms == 2, "expert-a4-residual takes two terms");
    failures += check(!selection.request_invariant(), "expert-a4-residual couples a request to its round");
    // expert-a4-residual-3, its more precise form, applies where it does and takes precedence.
    for (const auto& configuration : {recipe_c, dense8, FastPathConfiguration{DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64},
                                      FastPathConfiguration{DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}}) {
        failures += check(q::fast_path_applies(FastPath::ExpertA4Residual3, configuration, options) ==
                              q::fast_path_applies(FastPath::ExpertA4Residual, configuration, options),
                          "expert-a4-residual-3 applies exactly where expert-a4-residual does");
    }
    // W4Dense registers the two-term pair, not the three-term form (task T8, 2026-11-07).
    failures += check(!q::fast_path_applies(FastPath::ExpertA4Residual3,
                                            {DenseKernels::Nvfp4, false, KvCacheStorage::Int8Group64}, options),
                      "expert-a4-residual-3 stays off W4Dense");
    selection.paths = {FastPath::ExpertA4Residual, FastPath::ExpertA4Residual3};
    failures += check(selection.forward().expert_a4_terms == 3, "expert-a4-residual-3 takes three terms, first");
    failures += check(!selection.request_invariant(), "expert-a4-residual-3 couples a request to its round");
    // fp8-a8-pair admits a dense call by its width, which batched rounds share.
    selection.paths = {FastPath::Fp8A8Pair};
    failures += check(!selection.request_invariant(), "fp8-a8-pair couples a request to its round");
    // fp8-a8-pair-block32 runs where fp8-a8-pair does and also on FP4-Local's MXFP8 dense (whose group
    // scales feed the same block-scaled MMA), is qualified wherever fp8-a8-pair is (row FP8 only; the owner's
    // decision of 2026-10-25: tied in speed and more precise), couples requests the same way, and sets its own
    // route flag (the linear dispatch gives it precedence when both are selected).
    const FastPathConfiguration mxfp8{DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64};
    for (const auto& configuration : {recipe_c, dense8, FastPathConfiguration{DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}}) {
        failures += check(q::fast_path_applies(FastPath::Fp8A8PairBlock32, configuration, options) ==
                              q::fast_path_applies(FastPath::Fp8A8Pair, configuration, options),
                          "fp8-a8-pair-block32 applies exactly where fp8-a8-pair does");
    }
    failures += check(q::fast_path_applies(FastPath::Fp8A8PairBlock32, mxfp8, options) &&
                          !q::fast_path_applies(FastPath::Fp8A8Pair, mxfp8, options),
                      "fp8-a8-pair-block32 does not serve MXFP8 dense weights");
    for (const KvCacheStorage kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                                    KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                                    KvCacheStorage::Q4KeyVq2Value}) {
        for (const DenseKernels dense : {DenseKernels::Fp8Row, DenseKernels::Mxfp8}) {
            failures += check(q::fast_path_qualified(FastPath::Fp8A8PairBlock32, {dense, false, kv}) ==
                                  q::fast_path_qualified(FastPath::Fp8A8Pair, {dense, false, kv}),
                              "fp8-a8-pair-block32 is qualified exactly where fp8-a8-pair is");
        }
    }
    selection.paths = {FastPath::Fp8A8PairBlock32};
    failures += check(!selection.request_invariant(), "fp8-a8-pair-block32 couples a request to its round");
    failures += check(selection.forward().dense_routes == infernix::ops::LinearRoutes::Fp8A8PairBlock32,
                      "fp8-a8-pair-block32 sets its own dense route flag");
    selection.paths = {FastPath::Fp8A8Pair, FastPath::Fp8A8PairBlock32};
    failures += check(selection.forward().dense_routes ==
                          (infernix::ops::LinearRoutes::Fp8A8Pair | infernix::ops::LinearRoutes::Fp8A8PairBlock32),
                      "both pair paths set both flags");
    selection.paths = {FastPath::ExpertA4Residual};
    // Every KV format, BF16 by its precise-reference gates on FP4-Local (the same expert kernels as recipe C).
    for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                          KvCacheStorage::Q4KeyVq2Value}) {
        failures += check(q::fast_path_qualified(FastPath::ExpertA4Residual, {DenseKernels::Fp8Row, false, kv}),
                          "expert-a4-residual is qualified on recipe C with every KV format");
        failures += check(q::fast_path_qualified(FastPath::ExpertA4Residual, {DenseKernels::Mxfp8, false, kv}),
                          "expert-a4-residual is qualified on NVIDIA FP4-Local (16-bit experts) with every KV format");
        failures += check(q::fast_path_qualified(FastPath::ExpertA4Residual, {DenseKernels::Nvfp4, false, kv}),
                          "expert-a4-residual is qualified on W4Dense (--a16-experts) with every KV format");
        failures += check(q::fast_path_qualified(FastPath::ExpertA4ResidualDecode, {DenseKernels::Nvfp4, false, kv}),
                          "expert-a4-residual-decode is qualified on W4Dense (--a16-experts) with every KV format");
        failures += check(q::fast_path_qualified(FastPath::ExpertA4Residual, {DenseKernels::Q8, false, kv}),
                          "expert-a4-residual is qualified on Dense8 (16-bit experts) with every KV format");
    }
    failures += check(!q::fast_path_applies(FastPath::ExpertA4Residual,
                                            {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}, options),
                      "expert-a4-residual does not apply to FP4-Local's 4-bit expert activations");
    failures += check(!q::fast_path_qualified(FastPath::ExpertA4ResidualDecode,
                                              {DenseKernels::Q8, false, KvCacheStorage::Int8Group64}),
                      "expert-a4-residual-decode stays candidate-only on Dense8 (16-bit experts)");
    // expert-a4-residual-decode, the narrow form (GPU narrow kernels and the CPU engine), serves the same
    // banks, sets its own flag and couples a request to its round (an expert's route follows its column
    // count). It stays a candidate except on W4Dense and Mxfp6, which register it (its W4Dense/Mxfp6 checks
    // are above).
    for (const auto& configuration : {recipe_c, dense8, FastPathConfiguration{DenseKernels::Mxfp6, false, KvCacheStorage::Int8Group64},
                                      FastPathConfiguration{DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64},
                                      FastPathConfiguration{DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64},
                                      FastPathConfiguration{DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}}) {
        failures += check(q::fast_path_applies(FastPath::ExpertA4ResidualDecode, configuration, options) ==
                              q::fast_path_applies(FastPath::ExpertA4Residual, configuration, options),
                          "expert-a4-residual-decode applies exactly where expert-a4-residual does");
    }
    failures += check(!exact.expert_a4_narrow, "the exact route keeps W4A16 experts' narrow calls exact");
    selection.paths = {FastPath::ExpertA4ResidualDecode};
    failures += check(selection.forward().expert_a4_narrow && selection.forward().expert_a4_terms == 0,
                      "expert-a4-residual-decode sets the narrow flag alone");
    failures += check(!selection.request_invariant(), "expert-a4-residual-decode couples a request to its round");
    selection.paths = {FastPath::ExpertA4Residual, FastPath::ExpertA4ResidualDecode};
    failures += check(selection.forward().expert_a4_narrow && selection.forward().expert_a4_terms == 2,
                      "expert-a4-residual-decode combines with expert-a4-residual");
    for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                          KvCacheStorage::Q4KeyVq2Value}) {
        for (const DenseKernels dense : {DenseKernels::Fp8Row, DenseKernels::Mxfp8}) {
            failures += check(!q::fast_path_qualified(FastPath::ExpertA4ResidualDecode, {dense, false, kv}),
                              "expert-a4-residual-decode is an unqualified candidate (--fast-path only)");
        }
    }

    // sampled-mtp-drafts acts on the MTP drafter only; gdn-f16-accumulate on every artifact's GDN
    // prefill, per call, so it keeps a request invariant.
    infernix::EngineOptions mtp = options;
    mtp.speculative.backend     = infernix::SpeculativeBackend::Mtp;
    failures += check(q::fast_path_applies(FastPath::SampledMtpDrafts, dense8, mtp) &&
                          !q::fast_path_applies(FastPath::SampledMtpDrafts, dense8, options),
                      "sampled-mtp-drafts applies with the MTP drafter only");
    for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                          KvCacheStorage::Q4KeyVq2Value}) {
        failures += check(q::fast_path_qualified(FastPath::SampledMtpDrafts, {DenseKernels::Q8, true, kv}),
                          "sampled-mtp-drafts is qualified on Dense8 with every KV format");
    }
    // The other Flash-Next configurations: IQ3_S (GGUF dense, 16-bit experts), the official FP8 (BF16
    // dense, 16-bit experts), recipe A (BF16 dense, 4-bit experts) and recipe C (FP8 dense).
    const DenseKernels kGgml = DenseKernels::Ggml;
    const DenseKernels kBf16 = DenseKernels::Bf16;
    for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                          KvCacheStorage::Q4KeyVq2Value}) {
        const FastPathConfiguration iq3s{kGgml, false, kv};
        const FastPathConfiguration fp8{kBf16, false, kv};
        const FastPathConfiguration recipe_a{kBf16, true, kv};
        const FastPathConfiguration nvfp4{DenseKernels::Nvfp4, true, kv};
        // Sampled drafts change no logit: every configuration whose drafter they were timed on or by.
        for (const FastPathConfiguration& config :
             {iq3s, fp8, recipe_a, nvfp4, FastPathConfiguration{DenseKernels::Fp8Row, false, kv}}) {
            failures += check(q::fast_path_qualified(FastPath::SampledMtpDrafts, config),
                              "sampled-mtp-drafts is qualified on every Flash-Next configuration");
        }
        for (const FastPathConfiguration& config : {iq3s, fp8, recipe_a, nvfp4, FastPathConfiguration{DenseKernels::Fp8Row, false, kv}}) {
            for (const FastPath path : {FastPath::AdaptiveSpeculation, FastPath::FreeCacheResume, FastPath::Preemption}) {
                failures += check(q::fast_path_qualified(path, config),
                                  "the coupling paths are qualified on IQ3_S, FP8, recipe A, NVFP4 and recipe C");
            }
            failures += check(q::fast_path_qualified(FastPath::QsaPrepareFused, config) ==
                                  q::fast_path_applies(FastPath::QsaPrepareFused, config, options),
                              "qsa-prepare-fused is qualified where its kernel runs");
        }
        failures += check(q::fast_path_qualified(FastPath::FreeCacheResume, {DenseKernels::Nvfp4, false, kv}),
                          "free-cache-resume is qualified on NVFP4 dense with 16-bit expert activations");
        // NVIDIA FP4-Local, both expert activation precisions: speculation and cache resume by its joint
        // gate, preemption by its increment.
        for (const bool a4 : {false, true}) {
            for (const FastPath path : {FastPath::AdaptiveSpeculation, FastPath::FreeCacheResume, FastPath::Preemption}) {
                failures += check(q::fast_path_qualified(path, {DenseKernels::Mxfp8, a4, kv}),
                                  "the coupling paths are qualified on NVIDIA FP4-Local");
            }
            const FastPathConfiguration mxfp8{DenseKernels::Mxfp8, a4, kv};
            for (const FastPath path : {FastPath::Nvfp4A4Pair, FastPath::Q8SlicedK}) {
                failures += check(q::fast_path_applies(path, mxfp8, options) &&
                                      q::fast_path_qualified(path, mxfp8),
                                  "mixed MXFP8/NVFP4/Q8 paths apply and are qualified on NVIDIA FP4-Local");
            }
        }
        failures += check(q::fast_path_applies(FastPath::Nvfp4A4Pair, nvfp4, options) &&
                              q::fast_path_qualified(FastPath::Nvfp4A4Pair, nvfp4),
                          "nvfp4-a4-pair applies and is qualified on NVFP4 dense");
        failures += check(!q::fast_path_qualified(FastPath::GdnF16Accumulate, iq3s) &&
                              !q::fast_path_qualified(FastPath::GdnF16Accumulate, fp8) &&
                              !q::fast_path_qualified(FastPath::GdnF16Accumulate, recipe_a) &&
                              !q::fast_path_qualified(FastPath::GdnF16Accumulate, nvfp4) &&
                              !q::fast_path_qualified(FastPath::GdnF16Accumulate, {DenseKernels::Q8, true, kv}),
                          "gdn-f16-accumulate is disabled by default across Flash-Next configurations");
    }
    failures += check(exact.gdn_arithmetic == infernix::ops::GdnChunkArithmetic::Exact,
                      "the exact route keeps the GDN prefill exact");
    selection.paths = {FastPath::GdnF16Accumulate};
    failures += check(q::fast_path_applies(FastPath::GdnF16Accumulate, recipe_c, options) &&
                          selection.forward().gdn_arithmetic == infernix::ops::GdnChunkArithmetic::Fp16Accumulate,
                      "gdn-f16-accumulate applies to every artifact and sets its Forward flag");
    failures += check(selection.request_invariant(), "gdn-f16-accumulate keeps a request invariant");

    // ggml-bf16-prefill acts on GGUF dense projections only, sets the BF16 route flag, and couples a
    // prompt's arithmetic to where its calls start.
    failures += check(q::fast_path_applies(FastPath::GgmlBf16Prefill, {kGgml, false, KvCacheStorage::Int8Group64}, options),
                      "ggml-bf16-prefill runs on GGUF dense weights");
    for (const DenseKernels dense : {DenseKernels::Q8, DenseKernels::Bf16, DenseKernels::Fp8Row}) {
        failures += check(!q::fast_path_applies(FastPath::GgmlBf16Prefill, {dense, false, KvCacheStorage::Int8Group64}, options),
                          "ggml-bf16-prefill has no route for non-GGUF dense weights");
    }
    failures += check(!infernix::ops::has_route(exact.prefill_routes, infernix::ops::LinearRoutes::GgmlBf16Wide),
                      "the exact route keeps GGUF projections exact");
    selection.paths = {FastPath::GgmlBf16Prefill};
    failures += check(selection.forward().prefill_routes == infernix::ops::LinearRoutes::GgmlBf16Wide &&
                          selection.forward().dense_routes == infernix::ops::LinearRoutes::Exact,
                      "ggml-bf16-prefill sets its route flag for prefill calls only");
    failures += check(!selection.request_invariant(), "ggml-bf16-prefill couples a prompt to its call boundaries");
    for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                          KvCacheStorage::Q4KeyVq2Value}) {
        failures += check(q::fast_path_qualified(FastPath::GgmlBf16Prefill, {kGgml, false, kv}),
                          "ggml-bf16-prefill is qualified on GGUF imports with every KV format");
    }

    // Two-row rounds are adaptive-speculation's with the MTP drafter and dflash2-pairs' with DFlash2,
    // each only with its drafter, so MTP's qualifications never select DFlash2 pairs. dflash2-pairs is
    // registered on every configuration, and it couples the rows of its rounds.
    infernix::EngineOptions dflash2 = options;
    dflash2.speculative.backend     = infernix::SpeculativeBackend::DFlash2;
    failures += check(q::fast_path_applies(FastPath::DFlash2Pairs, dense8, dflash2) &&
                          !q::fast_path_applies(FastPath::DFlash2Pairs, dense8, mtp) &&
                          !q::fast_path_applies(FastPath::DFlash2Pairs, dense8, options),
                      "dflash2-pairs applies with the DFlash2 drafter only");
    failures += check(!q::fast_path_applies(FastPath::AdaptiveSpeculation, dense8, dflash2),
                      "adaptive-speculation (MTP pairs) does not apply with the DFlash2 drafter");
    for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                          KvCacheStorage::Q4KeyVq2Value}) {
        for (const DenseKernels dense : {DenseKernels::Q8, DenseKernels::Bf16, DenseKernels::Fp8Row, DenseKernels::Ggml,
                                         DenseKernels::Mxfp8, DenseKernels::Nvfp4}) {
            // Every Flash-Next artifact's configuration (the owner's decision, 2026-10-24; W4Dense's
            // NVFP4 dense kind joins it on 2026-10-30): Q8 with 4-bit experts (Dense8), GGUF and FP8
            // with 16-bit (IQ3_S, recipe C), BF16, MXFP8 and NVFP4 with both.
            for (const bool a4 : {false, true}) {
                if (dense == DenseKernels::Fp8Row && a4) { continue; }
                if (dense == DenseKernels::Q8 && !a4) { continue; }
                if (dense == DenseKernels::Ggml && a4) { continue; }
                failures += check(q::fast_path_qualified(FastPath::DFlash2Pairs, {dense, a4, kv}),
                                  "dflash2-pairs is registered on " + q::describe({dense, a4, kv}));
            }
        }
    }
    selection.paths = {FastPath::DFlash2Pairs};
    failures += check(!selection.request_invariant(), "dflash2-pairs couples the rows of a two-row round");
    failures += check(infernix::parse_fast_path("dflash2-pairs") == FastPath::DFlash2Pairs, "dflash2-pairs parses");

    // W4Dense (NVFP4 dense, both expert activation precisions, every KV format): q8-sliced-k routes
    // the artifact's Q8 weights (its NVFP4 problems ignore the flag) and dflash2-pairs joins the
    // owner's every-configuration registration; both are registered. gdn-conv-fused's [16384,2560]
    // NVFP4 route is registered on both expert precisions by the owner's commit 98aff48b0
    // (2026-11-05); its GB10 measurements through 2026-11-01 had it at an Op-level tie and an E2E
    // -0.2 .. +0.03 tok/s against the composed decode route.
    // The fused
    // convolution is per column and keeps a request invariant;
    // q8-sliced-k and dflash2-pairs couple a request to its round, which the reproducible route
    // therefore excludes.
    for (const bool a4 : {false, true}) {
        for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                              KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                              KvCacheStorage::Q4KeyVq2Value}) {
            const FastPathConfiguration w4dense{DenseKernels::Nvfp4, a4, kv};
            failures += check(q::fast_path_applies(FastPath::GdnConvFused, w4dense, options) &&
                                  q::fast_path_qualified(FastPath::GdnConvFused, w4dense),
                              "gdn-conv-fused's NVFP4 route is registered by the owner (98aff48b0)");
            failures += check(q::fast_path_applies(FastPath::Q8SlicedK, w4dense, options) &&
                                  q::fast_path_qualified(FastPath::Q8SlicedK, w4dense),
                              "q8-sliced-k applies and is registered on W4Dense (its Q8 weights)");
            failures += check(q::fast_path_applies(FastPath::RouterMma, w4dense, options) &&
                                  q::fast_path_qualified(FastPath::RouterMma, w4dense),
                              "router-mma applies and is registered on W4Dense");
            if (a4) {
                failures += check(q::fast_path_applies(FastPath::ExpertA4OmmaNarrow, w4dense, options) &&
                                      q::fast_path_qualified(FastPath::ExpertA4OmmaNarrow, w4dense) &&
                                      infernix::parse_fast_path("expert-a4-omma-narrow") ==
                                          FastPath::ExpertA4OmmaNarrow,
                                  "expert-a4-omma-narrow applies and is registered on W4Dense (A4 only)");
                const q::FastPathSelection omma_sel{
                    .configuration = w4dense, .paths = {FastPath::ExpertA4OmmaNarrow}};
                failures += check(omma_sel.forward().expert_a4_omma_narrow && !omma_sel.request_invariant(),
                                  "expert-a4-omma-narrow sets forward flag and stays outside reproducible");
            } else {
                failures += check(!q::fast_path_applies(FastPath::ExpertA4OmmaNarrow, w4dense, options) &&
                                      !q::fast_path_qualified(FastPath::ExpertA4OmmaNarrow, w4dense),
                                  "expert-a4-omma-narrow stays off W4Dense with A16 experts");
            }
        }
    }
    {
        const FastPathConfiguration w4dense_fp8{DenseKernels::Nvfp4, true, KvCacheStorage::Fp8E4M3Row256};
        failures += check(q::fast_path_applies(FastPath::DFlash2Pairs, w4dense_fp8, dflash2) &&
                              q::fast_path_qualified(FastPath::DFlash2Pairs, w4dense_fp8),
                          "dflash2-pairs applies and is registered on W4Dense with the DFlash2 drafter");
        q::FastPathSelection w4{.configuration = w4dense_fp8, .paths = {FastPath::GdnConvFused}};
        failures += check(w4.forward().gdn_conv_fused &&
                              w4.forward().dense_routes == infernix::ops::LinearRoutes::Exact &&
                              w4.request_invariant(),
                          "the fused convolution alone (as a candidate) sets its own flag and stays reproducible");
        w4.paths = {FastPath::GdnConvFused, FastPath::Q8SlicedK, FastPath::DFlash2Pairs};
        failures += check(w4.forward().gdn_conv_fused &&
                              w4.forward().dense_routes == infernix::ops::LinearRoutes::Q8SlicedK &&
                              !w4.request_invariant(),
                          "q8-sliced-k sets the dense route flag and leaves the reproducible route");
    }
    // f16-accumulate-prefill acts on the 8-bit-code dense projections (recipe C's row FP8, FP4-Local's
    // MXFP8, Dense8's Q8) only, sets its route flag, couples a prompt to its call boundaries, and is
    // qualified only where it measured faster (FP4-Local, INT8 KV; the owner's decision, 2026-10-25).
    for (const DenseKernels dense : {DenseKernels::Fp8Row, DenseKernels::Mxfp8}) {
        failures += check(q::fast_path_applies(FastPath::F16AccumulatePrefill, {dense, false, KvCacheStorage::Int8Group64},
                                               options),
                          "f16-accumulate-prefill runs on FP8 and MXFP8 dense weights");
    }
    for (const DenseKernels dense : {DenseKernels::Bf16, DenseKernels::Ggml, DenseKernels::Nvfp4, DenseKernels::Q8}) {
        failures += check(!q::fast_path_applies(FastPath::F16AccumulatePrefill, {dense, false, KvCacheStorage::Int8Group64},
                                                options),
                          "f16-accumulate-prefill has no route for 16-bit, GGUF or Q8 dense weights");
    }
    failures += check(!infernix::ops::has_route(exact.prefill_routes, infernix::ops::LinearRoutes::F16Accumulate),
                      "the exact route keeps FP8 and MXFP8 projections exact");
    selection.paths = {FastPath::F16AccumulatePrefill};
    failures += check(selection.forward().prefill_routes == infernix::ops::LinearRoutes::F16Accumulate &&
                          selection.forward().dense_routes == infernix::ops::LinearRoutes::Exact,
                      "f16-accumulate-prefill sets its route flag for prefill calls only");
    failures += check(!selection.request_invariant(), "f16-accumulate-prefill couples a prompt to its call boundaries");
    for (const DenseKernels dense : {DenseKernels::Fp8Row, DenseKernels::Mxfp8}) {
        for (const bool a4 : {false, true}) {
            for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                                  KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                                  KvCacheStorage::Q4KeyVq2Value}) {
                // No configuration registers it on GB10: measured against the retuned exact route it is
                // 5.3-36.2 % slower at its 256-column admission on four of the five MXFP8 problems, and
                // faster only on [13952,2560] from 4096 columns (docs/gb10/20261029-changelog.md).
                failures += check(!q::fast_path_qualified(FastPath::F16AccumulatePrefill, {dense, a4, kv}),
                                  "f16-accumulate-prefill registers no configuration on GB10");
            }
        }
    }

    // mxfp8-a8 serves prefill on MXFP8 dense weights and hybrid NVFP4 dense + MXFP8 attention artifacts
    // (FastQ-RHT16), sets its prefill route flag only, couples requests, and stays candidate-only until gated.
    for (const DenseKernels dense : {DenseKernels::Mxfp8, DenseKernels::Nvfp4}) {
        failures += check(q::fast_path_applies(FastPath::Mxfp8A8, {dense, false, KvCacheStorage::Int8Group64}, options),
                          "mxfp8-a8 applies to MXFP8 and hybrid NVFP4 configurations");
    }
    for (const DenseKernels dense : {DenseKernels::Bf16, DenseKernels::Ggml, DenseKernels::Fp8Row, DenseKernels::Q8}) {
        failures += check(!q::fast_path_applies(FastPath::Mxfp8A8, {dense, false, KvCacheStorage::Int8Group64}, options),
                          "mxfp8-a8 does not apply to non-MXFP8/non-NVFP4 dense configurations");
    }
    failures += check(!infernix::ops::has_route(exact.prefill_routes, infernix::ops::LinearRoutes::Mxfp8A8),
                      "the exact route keeps mxfp8-a8 disabled");
    selection.paths = {FastPath::Mxfp8A8};
    failures += check(selection.forward().prefill_routes == infernix::ops::LinearRoutes::Mxfp8A8 &&
                          selection.forward().dense_routes == infernix::ops::LinearRoutes::Exact,
                      "mxfp8-a8 sets its route flag for prefill calls only");
    failures += check(!selection.request_invariant(), "mxfp8-a8 couples a prompt to its call boundaries");
    for (const DenseKernels dense : {DenseKernels::Mxfp8, DenseKernels::Nvfp4}) {
        failures += check(!q::fast_path_qualified(FastPath::Mxfp8A8, {dense, false, KvCacheStorage::Int8Group64}),
                          "mxfp8-a8 stays opt-in until quality-gated");
    }

    // mxfp6-a8 serves prefill on MXFP6 dense weights only, sets LinearRoutes::Mxfp6A8 on prefill_routes
    // only, couples requests across call boundaries, and stays candidate-only until quality-gated.
    failures += check(q::fast_path_applies(FastPath::Mxfp6A8, {DenseKernels::Mxfp6, true, KvCacheStorage::Int8Group64}, options),
                      "mxfp6-a8 applies to MXFP6 dense configurations");
    for (const DenseKernels dense :
         {DenseKernels::Bf16, DenseKernels::Ggml, DenseKernels::Fp8Row, DenseKernels::Q8, DenseKernels::Mxfp8, DenseKernels::Nvfp4}) {
        failures += check(!q::fast_path_applies(FastPath::Mxfp6A8, {dense, false, KvCacheStorage::Int8Group64}, options),
                          "mxfp6-a8 does not apply to non-MXFP6 dense configurations");
    }
    failures += check(!q::fast_path_applies(FastPath::Mxfp8A8, {DenseKernels::Mxfp6, true, KvCacheStorage::Int8Group64}, options),
                      "mxfp8-a8 does not piggyback MXFP6 dense configurations");
    failures += check(!infernix::ops::has_route(exact.prefill_routes, infernix::ops::LinearRoutes::Mxfp6A8),
                      "the exact route keeps mxfp6-a8 disabled");
    selection.paths = {FastPath::Mxfp6A8};
    failures += check(selection.forward().prefill_routes == infernix::ops::LinearRoutes::Mxfp6A8 &&
                          selection.forward().dense_routes == infernix::ops::LinearRoutes::Exact,
                      "mxfp6-a8 sets its route flag for prefill calls only");
    failures += check(!selection.request_invariant(), "mxfp6-a8 couples a prompt to its call boundaries");
    failures += check(!q::fast_path_qualified(FastPath::Mxfp6A8, {DenseKernels::Mxfp6, true, KvCacheStorage::Int8Group64}),
                      "mxfp6-a8 stays opt-in until quality-gated");
    for (const bool a4 : {false, true}) {
        const FastPathConfiguration mxfp6_cfg{DenseKernels::Mxfp6, a4, KvCacheStorage::Int8Group64};
        failures += check(q::fast_path_qualified(FastPath::Q8SlicedK, mxfp6_cfg) &&
                              q::fast_path_qualified(FastPath::GdnConvFused, mxfp6_cfg) &&
                              q::fast_path_qualified(FastPath::RouterMma, mxfp6_cfg) &&
                              q::fast_path_qualified(FastPath::ExpertA4OmmaNarrow, mxfp6_cfg) == a4 &&
                              q::fast_path_qualified(FastPath::ExpertA4Residual, mxfp6_cfg) == !a4,
                          "DenseKernels::Mxfp6 inherits standard non-prefill qualifications");
    }

    // screened-lm-head screens generation's BF16 and 8-bit heads (a GGUF head has no exact rescore), is
    // qualified only where it measured faster (FP4-Local, INT8 KV; the owner's decision, 2026-10-25), couples
    // a request to the rows of its rounds, and changes no Forward flag (the Program decides it per round).
    for (const DenseKernels dense : {DenseKernels::Q8, DenseKernels::Bf16, DenseKernels::Fp8Row, DenseKernels::Mxfp8}) {
        failures += check(q::fast_path_applies(FastPath::ScreenedLmHead, {dense, false, KvCacheStorage::Int8Group64}, options),
                          "screened-lm-head applies to generation with a non-GGUF head");
    }
    failures += check(!q::fast_path_applies(FastPath::ScreenedLmHead, {kGgml, false, KvCacheStorage::Int8Group64}, options),
                      "screened-lm-head has no exact rescore for a GGUF head");
    {
        infernix::EngineOptions scoring;
        scoring.purpose = infernix::EnginePurpose::CausalScoring;
        failures += check(!q::fast_path_applies(FastPath::ScreenedLmHead, dense8, scoring),
                          "screened-lm-head does not apply to causal scoring");
    }
    for (const DenseKernels dense : {DenseKernels::Q8, DenseKernels::Bf16, DenseKernels::Fp8Row, DenseKernels::Mxfp8,
                                     DenseKernels::Nvfp4}) {
        for (const bool a4 : {false, true}) {
            for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                                  KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                                  KvCacheStorage::Q4KeyVq2Value}) {
                failures += check(!q::fast_path_qualified(FastPath::ScreenedLmHead, {dense, a4, kv}),
                                  "screened-lm-head is disabled by default across Flash-Next configurations");
            }
        }
    }
    selection.paths = {FastPath::ScreenedLmHead};
    failures += check(!selection.request_invariant(), "screened-lm-head couples a request to its rounds' rows");
    failures += check(selection.forward().dense_routes == infernix::ops::LinearRoutes::Exact,
                      "screened-lm-head sets no dense route");
    failures += check(infernix::parse_fast_path("screened-lm-head") == FastPath::ScreenedLmHead,
                      "screened-lm-head parses");
    {
        const auto def_load = infernix::models::load_options(options, infernix::models::Architecture::Qwen4Exp);
        failures += check(!def_load.lm_head_screen && !def_load.screened_lm_head,
                          "default Generation options do not bind screen/output_head");
        failures += check(!def_load.proposal_head_screen,
                          "proposal_head_screen is false without speculative backend");

        infernix::EngineOptions candidate = options;
        candidate.fast_path_candidates    = {FastPath::ScreenedLmHead};
        const auto cand_load = infernix::models::load_options(candidate, infernix::models::Architecture::Qwen4Exp);
        failures += check(cand_load.screened_lm_head && !cand_load.lm_head_screen,
                          "--fast-path screened-lm-head binds screen/output_head on Qwen4Exp Generation");

        infernix::EngineOptions scoring = candidate;
        scoring.purpose                 = infernix::EnginePurpose::CausalScoring;
        const auto scoring_load = infernix::models::load_options(scoring, infernix::models::Architecture::Qwen4Exp);
        failures += check(scoring_load.screened_lm_head && !scoring_load.lm_head_screen,
                          "load_options preserves screened_lm_head on CausalScoring so plan_load refuses early");

        infernix::EngineOptions lossless = candidate;
        lossless.fast_paths              = false;
        lossless.lossless                = true;
        failures += check(!infernix::models::load_options(lossless, infernix::models::Architecture::Qwen4Exp).screened_lm_head,
                          "screened_lm_head is false on lossless route");

        failures += check(!infernix::models::load_options(candidate, infernix::models::Architecture::Qwen3_5).screened_lm_head,
                          "screened_lm_head is false for non-Qwen4Exp architectures");

        infernix::EngineOptions mtp_opt = options;
        mtp_opt.speculative.backend       = infernix::SpeculativeBackend::Mtp;
        mtp_opt.speculative.proposal_head = infernix::ProposalHead::Optimized;
        failures += check(infernix::models::load_options(mtp_opt, infernix::models::Architecture::Qwen4Exp).proposal_head_screen,
                          "proposal_head_screen is true for Qwen4Exp Generation MTP Optimized");

        infernix::EngineOptions mtp_full = mtp_opt;
        mtp_full.speculative.proposal_head = infernix::ProposalHead::Full;
        failures += check(!infernix::models::load_options(mtp_full, infernix::models::Architecture::Qwen4Exp).proposal_head_screen,
                          "proposal_head_screen is false for ProposalHead::Full");

        infernix::EngineOptions df_opt = mtp_opt;
        df_opt.speculative.backend     = infernix::SpeculativeBackend::DFlash2;
        failures += check(!infernix::models::load_options(df_opt, infernix::models::Architecture::Qwen4Exp).proposal_head_screen,
                          "proposal_head_screen is false for DFlash2");

        infernix::EngineOptions mtp_score = mtp_opt;
        mtp_score.purpose                 = infernix::EnginePurpose::CausalScoring;
        failures += check(!infernix::models::load_options(mtp_score, infernix::models::Architecture::Qwen4Exp).proposal_head_screen,
                          "proposal_head_screen is false for CausalScoring");

        // Direct plan_load() verification: default vs optional lm_head_screen vs mandatory screened_lm_head.
        using HeadKind = Qwen4ScreenFixture::HeadKind;
        {
            Qwen4ScreenFixture bf16_screened(2048, HeadKind::Bf16, true);
            const infernix::artifact::Reader reader(bf16_screened.file.entry);
            const auto fp_cfg = q::fast_path_configuration(reader.directory(), def_load, KvCacheStorage::Int8Group64);
            failures += check(fp_cfg == (FastPathConfiguration{DenseKernels::Bf16, false, KvCacheStorage::Int8Group64}) &&
                                  !q::fast_path_qualified(FastPath::ScreenedLmHead, fp_cfg),
                              "cold fast_path_configuration resolves artifact dense kernels and qualification per config");
            failures += check(!q::plan_load(reader, def_load).has_output_head_screen(),
                              "default Generation plan_load leaves screen/output_head unbound");
            infernix::models::LoadOptions opt_screen = def_load;
            opt_screen.lm_head_screen                = true;
            failures += check(q::plan_load(reader, opt_screen).has_output_head_screen(),
                              "lm_head_screen binds screen/output_head when compatible");
            failures += check(q::plan_load(reader, cand_load).has_output_head_screen(),
                              "screened_lm_head binds screen/output_head when compatible");
            failures += check(refuses_with<std::invalid_argument>(
                                  [&] { (void)q::plan_load(reader, scoring_load); }, "causal scoring"),
                              "plan_load refuses CausalScoring + screened_lm_head immediately");
        }
        {
            Qwen4ScreenFixture no_screen(2048, HeadKind::Bf16, false);
            const infernix::artifact::Reader reader(no_screen.file.entry);
            infernix::models::LoadOptions opt_screen = def_load;
            opt_screen.lm_head_screen                = true;
            failures += check(!q::plan_load(reader, opt_screen).has_output_head_screen(),
                              "lm_head_screen ignores missing screen/output_head");
            failures += check(refuses_with<infernix::artifact::ArtifactError>(
                                  [&] { (void)q::plan_load(reader, cand_load); }, "needs the LM head's 2-bit screen"),
                              "screened_lm_head refuses missing screen/output_head");
        }
        {
            Qwen4ScreenFixture bad_hidden(64, HeadKind::Bf16, true);
            const infernix::artifact::Reader reader(bad_hidden.file.entry);
            infernix::models::LoadOptions opt_screen = def_load;
            opt_screen.lm_head_screen                = true;
            failures += check(!q::plan_load(reader, opt_screen).has_output_head_screen(),
                              "lm_head_screen ignores unsupported hidden_size");
            failures += check(refuses_with<infernix::artifact::ArtifactError>(
                                  [&] { (void)q::plan_load(reader, cand_load); }, "hidden_size 2048 or 2560"),
                              "screened_lm_head refuses unsupported hidden_size");
        }
        {
            Qwen4ScreenFixture fp8_head(2048, HeadKind::Fp8Row, true);
            const infernix::artifact::Reader reader(fp8_head.file.entry);
            infernix::models::LoadOptions opt_screen = def_load;
            opt_screen.lm_head_screen                = true;
            failures += check(!q::plan_load(reader, opt_screen).has_output_head_screen(),
                              "lm_head_screen ignores unsupported LM head format");
            failures += check(refuses_with<infernix::artifact::ArtifactError>(
                                  [&] { (void)q::plan_load(reader, cand_load); },
                                  "rescores a BF16 or row-split q8_g32_fp16 LM head"),
                              "screened_lm_head refuses unsupported LM head format");
        }
        {
            Qwen4ScreenFixture bad_vocab(2048, HeadKind::Bf16, true, 312);
            const infernix::artifact::Reader reader(bad_vocab.file.entry);
            infernix::models::LoadOptions opt_screen = def_load;
            opt_screen.lm_head_screen                = true;
            failures += check(!q::plan_load(reader, opt_screen).has_output_head_screen(),
                              "lm_head_screen ignores vocab_size not divisible by 16");
            failures += check(refuses_with<infernix::artifact::ArtifactError>(
                                  [&] { (void)q::plan_load(reader, cand_load); }, "multiple of 16"),
                              "screened_lm_head refuses vocab_size not divisible by 16");
        }
        {
            Qwen4ScreenFixture mismatched_screen(2048, HeadKind::Bf16, true, 272, 256);
            const infernix::artifact::Reader reader(mismatched_screen.file.entry);
            infernix::models::LoadOptions opt_screen = def_load;
            opt_screen.lm_head_screen                = true;
            failures += check(!q::plan_load(reader, opt_screen).has_output_head_screen(),
                              "lm_head_screen ignores mismatched screen/output_head shape");
            failures += check(refuses_with<infernix::artifact::ArtifactError>(
                                  [&] { (void)q::plan_load(reader, cand_load); },
                                  "row-split q2_g64_fp16 screen/output_head"),
                              "screened_lm_head refuses mismatched screen/output_head shape");
        }
        {
            Qwen4ScreenFixture split_head(2048, HeadKind::SplitBf16, true);
            const infernix::artifact::Reader reader(split_head.file.entry);
            infernix::models::LoadOptions opt_screen = def_load;
            opt_screen.lm_head_screen                = true;
            failures += check(!q::plan_load(reader, opt_screen).has_output_head_screen(),
                              "lm_head_screen ignores split multi-part LM head");
            failures += check(refuses_with<infernix::artifact::ArtifactError>(
                                  [&] { (void)q::plan_load(reader, cand_load); }, "single-object LM head"),
                              "screened_lm_head refuses split multi-part LM head");
        }
    }

    // fp16-gdn-state applies to every artifact (36 GDN layers each), stays an unqualified opt-in
    // candidate on qwen4_exp configurations (including Nvfp4, a4=true), keeps a request invariant
    // (its roundings follow the request's own calls), and sets no Forward flag (the Program's state
    // pool carries it).
    for (const DenseKernels dense : {DenseKernels::Q8, DenseKernels::Bf16, DenseKernels::Fp8Row, DenseKernels::Mxfp8,
                                     DenseKernels::Ggml, DenseKernels::Nvfp4}) {
        failures += check(q::fast_path_applies(FastPath::Fp16GdnState, {dense, false, KvCacheStorage::Int8Group64}, options) &&
                              !q::fast_path_qualified(FastPath::Fp16GdnState, {dense, false, KvCacheStorage::Int8Group64}),
                          "fp16-gdn-state is an unqualified candidate on a4=false artifacts");
    }
    failures += check(q::fast_path_applies(FastPath::Fp16GdnState, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}, options) &&
                          !q::fast_path_qualified(FastPath::Fp16GdnState, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}),
                      "fp16-gdn-state is an unqualified candidate on W4Dense (a4=true)");
    selection.paths = {FastPath::Fp16GdnState};
    failures += check(selection.request_invariant(), "fp16-gdn-state coupled requests");
    failures += check(selection.forward().dense_routes == infernix::ops::LinearRoutes::Exact,
                      "fp16-gdn-state sets a dense route");
    failures += check(infernix::parse_fast_path("fp16-gdn-state") == FastPath::Fp16GdnState, "fp16-gdn-state parses");
    failures += check(q::fast_path_applies(FastPath::Bf16GdnState, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}, options) &&
                          !q::fast_path_qualified(FastPath::Bf16GdnState, {DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64}),
                      "bf16-gdn-state stays an unqualified candidate on W4Dense (a4=true)");
    failures += check(infernix::parse_fast_path("bf16-gdn-state") == FastPath::Bf16GdnState, "bf16-gdn-state parses");

    // block-verification: DFlash2 and MTP chains (the program accepts them through the sparse rule),
    // qualified on W4Dense (Nvfp4, a4=true), and a row's acceptance reads only that row.
    {
        infernix::EngineOptions dflash2  = options;
        dflash2.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
        infernix::EngineOptions mtp      = options;
        mtp.speculative.backend          = infernix::SpeculativeBackend::Mtp;
        infernix::EngineOptions none     = options;
        none.speculative.backend         = infernix::SpeculativeBackend::None;
        const FastPathConfiguration dense{DenseKernels::Q8, false, KvCacheStorage::Int8Group64};
        const FastPathConfiguration w4dense{DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64};
        failures += check(q::fast_path_applies(FastPath::BlockVerification, dense, dflash2) &&
                              q::fast_path_applies(FastPath::BlockVerification, dense, mtp) &&
                              !q::fast_path_applies(FastPath::BlockVerification, dense, none) &&
                              !q::fast_path_qualified(FastPath::BlockVerification, dense) &&
                              q::fast_path_qualified(FastPath::BlockVerification, w4dense),
                          "block-verification is qualified on W4Dense and an unqualified candidate on a4=false drafted chains");
        selection.paths = {FastPath::BlockVerification};
        failures += check(selection.request_invariant(), "block-verification coupled requests");
    }

    // --a8-activations' routes (A8Routes): decode routes on a GGUF import's dense projections and on GGUF and
    // NVFP4 W4A16 experts (not W4A4 or block-FP8 ones, nor beside expert-a4-residual-decode's two A4 terms),
    // prefill routes on GGUF and MXFP8 dense projections and on the same experts (whose wide route needs the
    // narrow one); an artifact with none of them refuses the flag.
    {
        using infernix::ops::LinearRoutes;
        const auto routes = [](DenseKernels dense, bool a4, QType experts, std::size_t ggml_projections,
                               bool a4_narrow = false) {
            return q::a8_activation_routes({dense, a4, KvCacheStorage::Int8Group64}, experts, ggml_projections,
                                           a4_narrow);
        };
        const q::A8Routes iq3s = routes(kGgml, false, QType::GGML_IQ3_S, 120);
        failures += check(iq3s.ggml_projections == 120 && iq3s.ggml_dense && iq3s.ggml_experts &&
                              iq3s.ggml_dense_prefill && iq3s.experts_prefill && !iq3s.nvfp4_experts &&
                              !iq3s.mxfp8_dense,
                          "a GGUF import takes its dense projections' and experts' decode and prefill routes");
        const q::A8Routes fp4_local = routes(DenseKernels::Mxfp8, false, QType::NVFP4_MUL, 0);
        failures += check(fp4_local.nvfp4_experts && fp4_local.experts_prefill && fp4_local.mxfp8_dense &&
                              !fp4_local.ggml_experts && !fp4_local.ggml_dense && !fp4_local.ggml_dense_prefill,
                          "FP4-Local takes its W4A16 experts' decode and prefill routes and its MXFP8 dense prefill route");
        const q::A8Routes fp4_local_a4 = routes(DenseKernels::Mxfp8, true, QType::NVFP4_MUL, 0);
        failures += check(fp4_local_a4.any() && !fp4_local_a4.nvfp4_experts && !fp4_local_a4.experts_prefill &&
                              fp4_local_a4.mxfp8_dense,
                          "FP4-Local with 4-bit expert activations takes the MXFP8 prefill route only");
        const q::A8Routes recipe_c_a8 = routes(DenseKernels::Fp8Row, false, QType::NVFP4_MUL, 0);
        failures += check(recipe_c_a8.nvfp4_experts && recipe_c_a8.experts_prefill && !recipe_c_a8.mxfp8_dense,
                          "recipe C takes its W4A16 experts' routes (its FP8 dense prefill is fp8-a8-pair's)");
        failures += check(!routes(DenseKernels::Fp8Row, false, QType::NVFP4_MUL, 0, true).any(),
                          "expert-a4-residual-decode's two A4 terms keep the W4A16 experts' narrow calls, and so "
                          "their wide calls off the 8-bit route");
        const q::A8Routes dense8_a8 = routes(DenseKernels::Q8, true, QType::NVFP4_MUL, 0);
        failures += check(dense8_a8.any() && dense8_a8.q8_dense_prefill && !dense8_a8.ggml_dense &&
                              !dense8_a8.nvfp4_experts && !dense8_a8.mxfp8_dense,
                          "Dense8 takes its Q8 dense/QSA/HC prefill W8A8 route");
        const q::A8Routes w4dense_a8 = routes(DenseKernels::Nvfp4, true, QType::NVFP4_MUL, 0);
        failures += check(w4dense_a8.any() && w4dense_a8.q8_dense_prefill && !w4dense_a8.nvfp4_experts,
                          "W4Dense / FastQ-RHT16 takes its Q8 QSA/HC prefill W8A8 route");
        struct Refused {
            DenseKernels dense;
            bool a4;
            QType experts;
        };
        for (const Refused& refused : {Refused{kBf16, false, QType::FP8_E4M3FN_B128},
                                       Refused{kBf16, true, QType::NVFP4_MUL}}) {
            failures += check(!routes(refused.dense, refused.a4, refused.experts, 0).any(),
                              "the official FP8 import and recipe A have no 8-bit activation route");
        }
        // The decode flags; the MXFP8 pair replaces f16-accumulate-prefill, in prefill calls only.
        auto fp4_local_fast =
            q::FastPathSelection{.configuration = {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64},
                                 .paths         = {FastPath::F16AccumulatePrefill}}
                .forward();
        fp4_local.apply(fp4_local_fast);
        failures += check(fp4_local_fast.prefill_routes == LinearRoutes::Fp8A8PairBlock32 &&
                              fp4_local_fast.dense_routes == LinearRoutes::Exact && fp4_local_fast.a8_experts &&
                              fp4_local_fast.a8_experts_wide,
                          "--a8-activations on FP4-Local: the block32 pair in place of the FP16 prefill route");
        auto iq3s_fast = q::FastPathSelection{.configuration = {kGgml, false, KvCacheStorage::Int8Group64},
                                              .paths         = {FastPath::GgmlBf16Prefill}}
                             .forward();
        iq3s.apply(iq3s_fast);
        failures += check(iq3s_fast.dense_routes == LinearRoutes::GgmlA8 &&
                              iq3s_fast.prefill_routes == (LinearRoutes::GgmlBf16Wide | LinearRoutes::GgmlA8Wide) &&
                              iq3s_fast.a8_experts && iq3s_fast.a8_experts_wide,
                          "--a8-activations on a GGUF import: GgmlA8 on every call, GgmlA8Wide (ahead of the BF16 "
                          "tiles) on prefill calls, the experts' 8-bit routes");
        failures += check(fp4_local_a4.describe().find("decode and verification: none") != std::string::npos &&
                              recipe_c_a8.describe().find("prefill: the routed experts") != std::string::npos,
                          "the startup line names what takes 8-bit activations in decode and in prefill");
    }

    // univer-trees: applies to generation with MTP or DFlash2 and scalar KV storage (excluding VQ
    // storages and None), qualified on W4Dense (Nvfp4, a4=true, scalar KV), request-invariant.
    {
        infernix::EngineOptions mtp_opt = options;
        mtp_opt.speculative.backend     = infernix::SpeculativeBackend::Mtp;
        infernix::EngineOptions df_opt  = options;
        df_opt.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
        infernix::EngineOptions none_opt = options;
        none_opt.speculative.backend     = infernix::SpeculativeBackend::None;
        infernix::EngineOptions score_opt = mtp_opt;
        score_opt.purpose                 = infernix::EnginePurpose::CausalScoring;

        const FastPathConfiguration w4_int8{DenseKernels::Nvfp4, true, KvCacheStorage::Int8Group64};
        const FastPathConfiguration w4_k8v4{DenseKernels::Nvfp4, true, KvCacheStorage::Fp8KeyNvfp4Value};
        const FastPathConfiguration w4_k4v2{DenseKernels::Nvfp4, true, KvCacheStorage::Q4KeyVq2Value};
        const FastPathConfiguration a4_false{DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64};

        failures += check(q::fast_path_applies(FastPath::UniverTrees, w4_int8, mtp_opt) &&
                              q::fast_path_applies(FastPath::UniverTrees, w4_k8v4, df_opt) &&
                              !q::fast_path_applies(FastPath::UniverTrees, w4_int8, none_opt) &&
                              !q::fast_path_applies(FastPath::UniverTrees, w4_int8, score_opt) &&
                              !q::fast_path_applies(FastPath::UniverTrees, w4_k4v2, df_opt),
                          "univer-trees applies only to scalar-KV generation with MTP or DFlash2");
        failures += check(q::fast_path_qualified(FastPath::UniverTrees, w4_int8) &&
                              q::fast_path_qualified(FastPath::UniverTrees, w4_k8v4) &&
                              !q::fast_path_qualified(FastPath::UniverTrees, a4_false),
                          "univer-trees is qualified on W4Dense with scalar KV formats only");
        selection.configuration = w4_int8;
        selection.paths         = {FastPath::UniverTrees};
        failures += check(selection.request_invariant(), "univer-trees stays request-invariant");
        failures += check(infernix::parse_fast_path("univer-trees") == FastPath::UniverTrees, "univer-trees parses");
    }

    // Geometry and device-residency gating for expert-a4-residual-decode in select_fast_paths():
    // Flash-Next (2560, 640) supports both CPU-offloaded and device-resident execution; Qwen4-35B (2048, 512)
    // requires device_experts=true (no 35B CPU A4R engine); arbitrary/synthetic geometries support neither.
    {
        infernix::models::qwen4_exp::TextConfig flash_next{};
        flash_next.hidden_size      = 2560;
        flash_next.moe.intermediate = 640;
        infernix::models::qwen4_exp::TextConfig qwen4_35b{};
        qwen4_35b.hidden_size      = 2048;
        qwen4_35b.moe.intermediate = 512;
        infernix::models::qwen4_exp::TextConfig synthetic{};
        synthetic.hidden_size      = 1024;
        synthetic.moe.intermediate = 256;

        infernix::models::LoadOptions offloaded{};
        offloaded.device_experts = false;
        infernix::models::LoadOptions resident{};
        resident.device_experts = true;

        const FastPathConfiguration mxfp6{DenseKernels::Mxfp6, false, KvCacheStorage::BFloat16};
        const FastPathConfiguration nvfp4{DenseKernels::Nvfp4, false, KvCacheStorage::BFloat16};
        const FastPathConfiguration q8_cfg{DenseKernels::Q8, false, KvCacheStorage::BFloat16};

        infernix::EngineOptions auto_opts = options;
        auto_opts.fast_paths              = true;
        auto_opts.fast_path_candidates.clear();
        infernix::EngineOptions cand_opts = options;
        cand_opts.fast_paths              = false;
        cand_opts.fast_path_candidates    = {FastPath::ExpertA4ResidualDecode};

        failures += check(q::select_fast_paths(mxfp6, flash_next, offloaded, false, auto_opts)
                              .selected(FastPath::ExpertA4ResidualDecode),
                          "expert-a4-residual-decode auto-selects for offloaded Flash-Next on Mxfp6");
        failures += check(q::select_fast_paths(nvfp4, flash_next, offloaded, false, auto_opts)
                              .selected(FastPath::ExpertA4ResidualDecode),
                          "expert-a4-residual-decode auto-selects for offloaded Flash-Next on Nvfp4 a16");
        failures += check(!q::select_fast_paths(mxfp6, qwen4_35b, offloaded, false, auto_opts)
                               .selected(FastPath::ExpertA4ResidualDecode),
                          "expert-a4-residual-decode is gated off for offloaded Qwen4-35B (!device_experts)");
        failures += check(q::select_fast_paths(mxfp6, qwen4_35b, resident, false, auto_opts)
                              .selected(FastPath::ExpertA4ResidualDecode),
                          "expert-a4-residual-decode auto-selects for device-resident Qwen4-35B on Mxfp6");
        failures += check(q::select_fast_paths(nvfp4, qwen4_35b, resident, false, auto_opts)
                              .selected(FastPath::ExpertA4ResidualDecode),
                          "expert-a4-residual-decode auto-selects for device-resident Qwen4-35B on Nvfp4 a16");
        failures += check(q::select_fast_paths(q8_cfg, qwen4_35b, resident, false, cand_opts)
                              .selected(FastPath::ExpertA4ResidualDecode),
                          "expert-a4-residual-decode candidate succeeds for device-resident Qwen4-35B on Dense8");
        failures += check(!q::select_fast_paths(mxfp6, synthetic, resident, false, auto_opts)
                               .selected(FastPath::ExpertA4ResidualDecode),
                          "expert-a4-residual-decode does not auto-select for unsupported geometry");
        failures += check(refuses_with<std::invalid_argument>(
                              [&] { (void)q::select_fast_paths(q8_cfg, qwen4_35b, offloaded, false, cand_opts); },
                              "device-resident Qwen4-35B"),
                          "expert-a4-residual-decode candidate rejects offloaded Qwen4-35B");
        failures += check(refuses_with<std::invalid_argument>(
                              [&] { (void)q::select_fast_paths(mxfp6, synthetic, resident, false, cand_opts); },
                              "Flash-Next or device-resident Qwen4-35B"),
                          "expert-a4-residual-decode candidate rejects unsupported geometry");
        {
            infernix::EngineOptions lanes = auto_opts;
            lanes.max_concurrency         = 4;
            infernix::EngineOptions drafter = lanes, copies = lanes, one = auto_opts;
            drafter.speculative.backend           = infernix::SpeculativeBackend::DFlash2;
            copies.speculative.ngram_draft_tokens = 4;
            one.max_concurrency                   = 1;
            one.speculative.backend               = infernix::SpeculativeBackend::Mtp;
            failures += check(!q::select_fast_paths(nvfp4, qwen4_35b, resident, false, lanes).verifying_lanes &&
                                  q::select_fast_paths(nvfp4, qwen4_35b, resident, false, drafter).verifying_lanes &&
                                  q::select_fast_paths(nvfp4, qwen4_35b, resident, false, copies).verifying_lanes &&
                                  !q::select_fast_paths(nvfp4, qwen4_35b, resident, false, one).verifying_lanes,
                              "lanes verify beside others with a drafter or n-gram copies and two or more lanes");
        }
    }

    // mtp-rows: the Qwen4-35B-A3B's MTP rounds of two or more rows (the 2,048-hidden geometry, the MTP drafter,
    // more than one resident lane).
    {
        const FastPathConfiguration qwen4_35b{DenseKernels::Q8, false, KvCacheStorage::Int8Group64, q::kQwen4MoeHidden};
        infernix::EngineOptions mtp;
        mtp.speculative.backend = infernix::SpeculativeBackend::Mtp;
        mtp.max_concurrency     = 2;
        failures += check(q::fast_path_applies(FastPath::MtpRows, qwen4_35b, mtp),
                          "mtp-rows applies on the 2,048-hidden geometry with MTP and two lanes");
        failures += check(!q::fast_path_applies(FastPath::MtpRows, qwen4_35b, options),
                          "mtp-rows needs the MTP drafter");
        mtp.max_concurrency = 1;
        failures += check(!q::fast_path_applies(FastPath::MtpRows, qwen4_35b, mtp),
                          "mtp-rows is plain decode on one lane");
        mtp.max_concurrency = 2;
        failures += check(!q::fast_path_applies(FastPath::MtpRows, dense8, mtp),
                          "mtp-rows is the 2,048-hidden geometry's, not the 2,560 one's");
        failures += check(q::fast_path_qualified(FastPath::MtpRows, qwen4_35b),
                          "mtp-rows is qualified for the Qwen4-35B's Q8/A16/INT8 configuration");
        failures += check(!q::fast_path_qualified(FastPath::MtpRows,
                              {DenseKernels::Q8, false, KvCacheStorage::Int8Group64, q::kFlashNextHidden}),
                          "mtp-rows qualification must not extend to Flash-Next");
        selection.paths = {FastPath::MtpRows};
        failures += check(!selection.request_invariant(), "shared MTP draft lengths couple requests");
        failures += check(!q::fast_path_qualified(FastPath::MtpRows, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}),
                          "mtp-rows has no FP8 dense route");
        failures += check(infernix::parse_fast_path("mtp-rows") == FastPath::MtpRows, "mtp-rows parses");
    }

    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Qwen3.8-Flash-Next fast-path selection\n";
    return failures == 0 ? 0 : 1;
}
