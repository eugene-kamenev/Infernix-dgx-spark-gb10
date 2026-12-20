// The NemoChonk chat encoding against mistral-common's InstructTokenizerV15 ids
// (generate_prompt_golden.py -> tests/fixtures/nemochonk/prompt_golden.json): the reference
// normalizer and the V15 framing, rebuilt here as PromptInput over the real Tekken resources.
//
//   INFERNIX_TEST_NEMOCHONK_TOKENIZER_DIR  a directory holding tokenizer.json,
//                                          tokenizer_config.json and generation_config.json
//
// Skips (77) without the directory.

#include "models/nemochonk/frontend/frontend.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

using namespace infernix;
using namespace infernix::models::nemochonk;

namespace {

using Json = nlohmann::ordered_json;

std::string read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path.string());
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

ChatRole role_of(const std::string& role) {
    if (role == "system" || role == "developer") return ChatRole::System;
    if (role == "user") return ChatRole::User;
    if (role == "assistant") return ChatRole::Assistant;
    if (role == "tool") return ChatRole::Tool;
    throw std::invalid_argument("unknown role " + role);
}

ReasoningEffort effort_of(const std::string& name) {
    if (name == "none") return ReasoningEffort::None;
    if (name == "minimal") return ReasoningEffort::Minimal;
    if (name == "low") return ReasoningEffort::Low;
    if (name == "medium") return ReasoningEffort::Medium;
    if (name == "high") return ReasoningEffort::High;
    if (name == "xhigh") return ReasoningEffort::XHigh;
    if (name == "max") return ReasoningEffort::Max;
    throw std::invalid_argument("unknown reasoning effort " + name);
}

PromptInput build_input(const Json& item) {
    PromptInput input;
    for (const Json& source : item.at("messages")) {
        ChatMessage message;
        message.role = role_of(source.at("role").get<std::string>());
        if (source.contains("content") && !source.at("content").is_null()) {
            const Json& content = source.at("content");
            if (content.is_string()) {
                MessagePart part;
                part.kind   = MessagePartKind::Text;
                part.text   = content.get<std::string>();
                message.parts.push_back(std::move(part));
            } else {
                for (const Json& block : content) {
                    const std::string type = block.at("type").get<std::string>();
                    if (type == "text") {
                        MessagePart part;
                        part.kind = MessagePartKind::Text;
                        part.text = block.at("text").get<std::string>();
                        message.parts.push_back(std::move(part));
                    } else if (type == "thinking") {
                        message.reasoning_content = block.at("thinking").get<std::string>();
                    } else {
                        throw std::invalid_argument("unsupported content block " + type);
                    }
                }
            }
        }
        if (source.contains("reasoning_content")) {
            message.reasoning_content = source.at("reasoning_content").get<std::string>();
        }
        if (source.contains("tool_calls")) {
            for (const Json& call : source.at("tool_calls")) {
                ToolCall parsed;
                parsed.id             = call.value("id", std::string());
                parsed.name           = call.at("function").at("name").get<std::string>();
                parsed.arguments_json = call.at("function").at("arguments").get<std::string>();
                message.tool_calls.push_back(std::move(parsed));
            }
        }
        if (source.contains("tool_call_id")) {
            message.tool_call_id = source.at("tool_call_id").get<std::string>();
        }
        input.messages.push_back(std::move(message));
    }
    if (item.contains("tools")) {
        for (const Json& tool : item.at("tools")) { input.options.tool_jsons.push_back(tool.dump()); }
    }
    if (item.contains("reasoning_effort") && !item.at("reasoning_effort").is_null()) {
        input.options.reasoning_effort = effort_of(item.at("reasoning_effort").get<std::string>());
    }
    return input;
}

} // namespace

int main() {
    const char* directory = std::getenv("INFERNIX_TEST_NEMOCHONK_TOKENIZER_DIR");
    if (directory == nullptr || *directory == '\0') {
        std::cout << "skip: INFERNIX_TEST_NEMOCHONK_TOKENIZER_DIR is not set\n";
        return 77;
    }
    try {
        const std::filesystem::path root(directory);
        const std::string tokenizer_json   = read_file(root / "tokenizer.json");
        const std::string tokenizer_config = read_file(root / "tokenizer_config.json");
        const std::string generation       = read_file(root / "generation_config.json");
        FrontendResources resources;
        resources.tokenizer_json         = tokenizer_json;
        resources.tokenizer_config_json  = tokenizer_config;
        resources.generation_config_json = generation;
        Config config;
        config.text.vocab_size = 262144;
        parse_resources(resources, config);
        const Frontend frontend(resources, FrontendOptions{.max_context = 8192});
        const Json golden = Json::parse(read_file(
            std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests" / "fixtures" / "nemochonk" /
            "prompt_golden.json"));
        int failures = 0;
        std::size_t compared = 0;
        for (const Json& item : golden.at("cases")) {
            const PromptInput input = build_input(item);
            const PreparedPrompt prompt = frontend.prepare(input);
            const std::vector<TokenId> expected = item.at("ids").get<std::vector<TokenId>>();
            const std::vector<TokenId> actual(prompt.token_ids().begin(), prompt.token_ids().end());
            ++compared;
            if (actual == expected) { continue; }
            if (++failures <= 10) {
                std::cerr << "FAIL: " << item.at("name").get<std::string>() << "\n  expected "
                          << Json(expected).dump() << "\n  actual   " << Json(actual).dump() << "\n  text "
                          << Json(frontend.detokenize(actual)).dump() << '\n';
            }
        }
        std::cout << compared << " prompts compared, " << failures << " differ\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
