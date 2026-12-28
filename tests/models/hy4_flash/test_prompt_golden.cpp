// The Hy4.1 Flash prompt renderer against the official chat template (generate_prompt_golden.py):
// byte-identical text and the ids of an oracle in which only the template can write control tokens.
//
// Needs INFERNIX_HY4_FIXTURES (hy4_flash_fixtures.h): its tokenizer/ is the generators' --out directory.

#include "models/hy4_flash/frontend/frontend.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

using namespace infernix;
using namespace infernix::models::hy4_flash;
using Json = nlohmann::ordered_json;

namespace {

ChatRole role_of(const std::string& name) {
    if (name == "system") { return ChatRole::System; }
    if (name == "developer") { return ChatRole::Developer; }
    if (name == "user") { return ChatRole::User; }
    if (name == "assistant") { return ChatRole::Assistant; }
    if (name == "tool") { return ChatRole::Tool; }
    throw std::runtime_error("unknown role " + name);
}

PromptInput input_of(const Json& row) {
    PromptInput input;
    for (const Json& m : row.at("messages")) {
        ChatMessage message;
        message.role = role_of(m.at("role"));
        for (const Json& p : m.at("parts")) {
            MessagePart part;
            if (p.contains("text")) {
                part.text = p["text"].get<std::string>();
            } else {
                part.kind       = MessagePartKind::LoadedTools;
                part.tool_jsons = p["tools"].get<std::vector<std::string>>();
            }
            message.parts.push_back(std::move(part));
        }
        message.reasoning_content = m.value("reasoning", "");
        message.tool_call_id      = m.value("tool_call_id", "");
        if (m.contains("tool_calls")) {
            for (const Json& c : m["tool_calls"]) {
                message.tool_calls.push_back({.id             = c.at("id").get<std::string>(),
                                              .name           = c.at("name").get<std::string>(),
                                              .arguments_json = c.at("arguments").get<std::string>()});
            }
        }
        input.messages.push_back(std::move(message));
    }
    input.options.tool_jsons = row.at("tools").get<std::vector<std::string>>();
    if (row.contains("deferred")) { input.options.deferred_tool_jsons = row["deferred"].get<std::vector<std::string>>(); }
    const std::string mode = row.at("mode");
    if (mode == "continue") { input.options.continuation = PromptContinuationMode::ContinueFinalAssistant; }
    if (mode == "history") { input.options.continuation = PromptContinuationMode::NextTurnHistory; }
    input.options.enable_thinking = row.at("template_effort") == "high";
    if (!row.at("template_preserve").is_null()) { input.options.preserve_thinking = row["template_preserve"].get<bool>(); }
    return input;
}

frontend::PromptSettings settings(const PromptOptions& options) { return frontend::resolve_settings(options); }

void check_efforts(testing::Checks& check) {
    using frontend::Effort;
    PromptOptions options;
    check(settings(options).effort == Effort::High, "default effort");
    for (const ReasoningEffort effort : {ReasoningEffort::Minimal, ReasoningEffort::Low, ReasoningEffort::Medium,
                                         ReasoningEffort::High, ReasoningEffort::XHigh, ReasoningEffort::Max}) {
        options.reasoning_effort = effort;
        check(settings(options).effort == Effort::High, "effort " + std::string(reasoning_effort_name(effort)));
    }
    options.reasoning_effort = ReasoningEffort::None;
    check(settings(options).effort == Effort::NoThink, "effort none");
    options                 = {};
    options.enable_thinking = false;
    check(settings(options).effort == Effort::NoThink, "enable_thinking false");
    const auto kwargs = [&](const char* json) {
        PromptOptions o;
        o.chat_template_kwargs_json = json;
        return settings(o);
    };
    check(kwargs(R"({"reasoning_effort":"no_think"})").effort == Effort::NoThink, "kwargs no_think");
    check(kwargs(R"({"reasoning_effort":"low"})").effort == Effort::High, "kwargs low");
    check(kwargs(R"({"enable_thinking":false,"unknown":1})").effort == Effort::NoThink, "kwargs enable_thinking");
    check(kwargs(R"({"preserved_thinking":true})").preserve_thinking, "kwargs preserved_thinking");
    for (const char* bad : {R"({"reasoning_effort":"extreme"})", R"({"reasoning_effort":3})", "[]", "{",
                            R"({"reasoning_effort":"high","enable_thinking":false})",
                            R"({"preserve_thinking":true,"preserved_thinking":false})"}) {
        try {
            (void)kwargs(bad);
            check(false, std::string("accepted kwargs ") + bad);
        } catch (const std::invalid_argument&) { check(true, ""); }
    }
}

void check_refusals(testing::Checks& check, const FrontendResources& resources) {
    const auto refused = [&](PromptInput input, const std::string& what) {
        try {
            (void)frontend::encode_prompt(input, resources, settings(input.options));
            check(false, what + " was accepted");
        } catch (const std::invalid_argument&) { check(true, ""); }
    };
    const auto user = [](std::string text) {
        ChatMessage m;
        m.parts.push_back({.text = std::move(text)});
        return m;
    };
    PromptInput input;
    input.messages = {user("a\xff")};
    refused(input, "malformed UTF-8");
    input.messages = {user("a")};
    input.messages[0].parts.push_back({.kind = MessagePartKind::Media});
    refused(input, "media");
    for (const char* arguments : {"[1]", "{\"a\":", "\"x\"", "{\"a\":1} x"}) {
        ChatMessage reply;
        reply.role       = ChatRole::Assistant;
        reply.tool_calls = {{.id = "1", .name = "f", .arguments_json = arguments}};
        input.messages   = {user("a"), reply};
        refused(input, std::string("arguments ") + arguments);
    }
    input.messages             = {user("a")};
    input.options.continuation = PromptContinuationMode::ContinueFinalAssistant;
    refused(input, "continuation of a user turn");
    input.options            = {};
    input.options.tool_jsons = {"{"};
    refused(input, "malformed tool");
}

} // namespace

int main() {
    try {
        testing::Resources resources;
        if (!resources.load()) { return infernix::test::hy4_flash::skip_without_fixtures(); }
        testing::Checks check;
        const text::Tokenizer& tokenizer = *resources.value.tokenizer;
        const Frontend frontend(resources.value, {.max_context = 1U << 20});
        std::ifstream file(resources.root / "prompts.jsonl");
        if (!file) { throw std::runtime_error("cannot open prompts.jsonl"); }
        std::size_t number = 0, forged = 0;
        const std::size_t stride = testing::stride();
        for (std::string line; std::getline(file, line); ++number) {
            if (number % stride != 0) {
                forged += line.find("\"forged\"") != std::string::npos ? 1 : 0;
                continue;
            }
            const Json row         = Json::parse(line);
            const PromptInput input = input_of(row);
            const std::string name  = "prompt " + std::to_string(number);
            const auto prompt =
                frontend::encode_prompt(input, resources.value, settings(input.options), /*keep_text=*/true);
            check(prompt.text == row.at("text").get<std::string>(), name + " text");
            check(prompt.ids == row.at("ids").get<std::vector<TokenId>>(), name + " ids");
            check(prompt.generated.size() == prompt.ids.size(), name + " generated flags");
            check(tokenizer.decode(prompt.ids) == prompt.text, name + " decodes to its text");
            const PreparedPrompt prepared = frontend.prepare(input);
            check(std::ranges::equal(prepared.token_ids(), prompt.ids), name + " prepare");
            check(prepared.summary().opens_reasoning ==
                      (!prompt.ids.empty() && prompt.ids.back() == resources.value.controls.begin_think)
                  || row.at("mode") == "continue", name + " opens reasoning");
            forged += row.contains("forged") ? 1 : 0;
        }
        check(forged == 832, "every added token was tried in every field");
        check_efforts(check);
        check_refusals(check, resources.value);
        std::cout << number << " prompts, " << forged << " with forged markers; ";
        return check.report();
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
