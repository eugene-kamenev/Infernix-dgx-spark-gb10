// The Hy4.1 Flash output session: channels, tool calls, the model's own markers inside arguments,
// stops and limits. Every sequence is run at once, token by token, at every split (exhaustively up
// to 2^12 ways) and must give the same result each time.
//
// Needs INFERNIX_HY4_FIXTURES (hy4_flash_fixtures.h): its tokenizer/ is the generators' --out directory.

#include "models/hy4_flash/frontend/frontend.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <functional>
#include <random>
#include <tuple>

using namespace infernix;
using namespace infernix::models::hy4_flash;
using Json   = nlohmann::ordered_json;
using Reason = ToolCallParseFallbackReason;

namespace {

struct Result {
    std::string reasoning, content;
    std::vector<std::pair<std::string, std::string>> calls;    // name, arguments
    std::vector<std::pair<std::string, std::string>> streamed; // the same from the deltas
    std::vector<bool> complete;
    ToolCallParseDiagnostics diagnostics;
    FinishReason finish = FinishReason::None;
    std::size_t accepted = 0;
    bool operator==(const Result&) const = default;
};

class Harness {
public:
    testing::Checks check;
    std::shared_ptr<const Frontend> frontend;
    const text::Tokenizer* tokenizer = nullptr;
    ControlTokens c;
    std::string suffix;

    // Text whose bare protocol tags (<tool_call>, </arg_key>, ...) are control tokens.
    std::vector<TokenId> tokens(std::string text) const {
        for (const char* tag : {"think", "tool_calls", "tool_call", "arg_key", "arg_value", "tool_response"}) {
            for (const std::string open : {"<", "</"}) {
                const std::string from = open + tag + ">", to = open + tag + suffix + ">";
                for (std::size_t at = 0; (at = text.find(from, at)) != std::string::npos; at += to.size()) {
                    text.replace(at, from.size(), to);
                }
            }
        }
        return tokenizer->encode(text);
    }
    std::string spelled(const std::string& text) const { return tokenizer->decode(tokens(text)); }

    struct Setup {
        std::vector<std::string> tools;
        bool thinking = false;
        StopPolicy stop;
        OutputOptions output;
        ToolChoice choice{.constraints = ToolConstraintMode::Automatic};
        std::optional<std::uint32_t> limit;
        bool open_names = false;
    };

    OutputSession session(const Setup& setup) const {
        PromptInput input;
        input.messages.emplace_back().parts.push_back({.text = "x"});
        input.options.tool_jsons      = setup.tools;
        input.options.enable_thinking = setup.thinking;
        input.options.open_tool_names = setup.open_names;
        return frontend->make_output_session(frontend->prepare(input), setup.stop, setup.output, {}, {}, setup.choice);
    }

    Result run(const Setup& setup, std::span<const TokenId> all, const std::function<bool(std::size_t)>& cut) const {
        OutputSession s = session(setup);
        Result out;
        const auto take = [&](const PublishedOutput& published) {
            for (const OutputDelta& delta : published) {
                (delta.channel == OutputChannel::Reasoning ? out.reasoning : out.content) += delta.text;
            }
            for (const ToolCallDelta& delta : published.tool_calls()) {
                if (delta.index == out.streamed.size()) {
                    if (delta.name.empty()) { throw std::runtime_error("a call opened without a name"); }
                    out.streamed.emplace_back(delta.name, "");
                    out.complete.push_back(false);
                } else if (delta.index + 1 != out.streamed.size() || !delta.name.empty() || out.complete.back()) {
                    throw std::runtime_error("tool-call deltas are out of order");
                }
                out.streamed.back().second += delta.arguments;
                if (delta.complete) { out.complete.back() = true; }
            }
        };
        const std::size_t budget = setup.limit.value_or(1000000);
        for (std::size_t begin = 0; begin < all.size() && out.finish == FinishReason::None;) {
            std::size_t end = begin + 1;
            while (end < all.size() && end < budget && !cut(end)) { ++end; }
            const auto round = all.subspan(begin, end - begin);
            // A discarded preview leaves no trace.
            (void)s.preview_model(round, static_cast<std::uint32_t>(budget - begin), FinishReason::OutputLimit);
            s.discard_preview();
            const auto decision =
                s.preview_model(round, static_cast<std::uint32_t>(budget - begin), FinishReason::OutputLimit);
            take(s.commit_preview());
            out.finish = decision.finish_reason;
            out.accepted += decision.accepted_tokens;
            begin = end;
        }
        if (out.finish == FinishReason::None) {
            (void)s.preview_terminal(FinishReason::Cancelled);
            take(s.commit_preview());
            out.finish = FinishReason::Cancelled;
        }
        out.diagnostics = s.tool_call_parse_diagnostics();
        for (GeneratedToolCall& call : s.take_tool_calls()) {
            out.calls.emplace_back(std::move(call.name), std::move(call.arguments_json));
        }
        return out;
    }

    // The result, after checking that no chunking changes it and that the stream adds up.
    Result all_ways(const std::string& name, const Setup& setup, std::span<const TokenId> tokens, bool thorough = true) {
        const Result whole = run(setup, tokens, [](std::size_t) { return false; });
        const auto same    = [&](const std::string& how, const std::function<bool(std::size_t)>& cut) {
            check(run(setup, tokens, cut) == whole, name + ": differs " + how);
        };
        same("token by token", [](std::size_t) { return true; });
        if (thorough && tokens.size() <= 13) {
            for (std::size_t mask = 0; mask < std::size_t{1} << (tokens.size() - 1); ++mask) {
                same("at split mask " + std::to_string(mask), [&](std::size_t at) { return ((mask >> (at - 1)) & 1U) != 0; });
            }
        } else {
            for (std::size_t at = 1; thorough && at < tokens.size(); ++at) {
                same("split at " + std::to_string(at), [&](std::size_t end) { return end == at; });
            }
            std::mt19937 random(7);
            for (int round = 0; round < (thorough ? 50 : 4); ++round) {
                std::vector<bool> cuts(tokens.size() + 1);
                for (std::size_t i = 0; i < cuts.size(); ++i) { cuts[i] = random() % 3 == 0; }
                same("at random splits", [&](std::size_t at) { return cuts[at]; });
            }
        }
        check(whole.streamed.size() - whole.calls.size() <= 1, name + ": more than one unfinished call");
        for (std::size_t i = 0; i < whole.streamed.size(); ++i) {
            const bool published = i < whole.calls.size();
            check(whole.complete[i] == published, name + ": completeness");
            if (published) {
                check(whole.streamed[i] == whole.calls[i], name + ": streamed call differs from the final one");
                check(Json::accept(whole.calls[i].second), name + ": arguments are not JSON: " + whole.calls[i].second);
            }
        }
        check(whole.diagnostics.structured_call_count == whole.calls.size(), name + ": call count");
        return whole;
    }
};

const std::string kBash = R"({"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}},"required":["command"]}})";
const std::string kRun  = R"({"type":"function","function":{"name":"run","parameters":{"type":"object","$defs":{"L":{"type":"array"}},
 "properties":{"code":{"type":"string"},"n":{"type":"number"},"i":{"type":"integer"},"b":{"type":"boolean"},"o":{"type":"object"},
 "l":{"$ref":"#/$defs/L"},"s":{"type":["string","null"]},"u":{"anyOf":[{"type":"integer"},{"type":"string"}]},"e":{"enum":["a","b"]},"free":{}}}}})";

std::string arg(const std::string& key, const std::string& value) {
    return "<arg_key>" + key + "</arg_key><arg_value>" + value + "</arg_value>";
}
std::string one(const std::string& name, const std::string& arguments) {
    return "<tool_calls><tool_call>" + name + arguments + "</tool_call></tool_calls>";
}

void scenarios(Harness& h) {
    const std::string end  = h.tokenizer->decode(std::vector<TokenId>{h.c.end});
    using Calls            = std::vector<std::pair<std::string, std::string>>;
    struct Want {
        std::string reasoning, content;
        Calls calls;
        Reason reason          = Reason::None;
        std::uint32_t markers  = 0;
        std::uint32_t mismatch = 0;
        FinishReason finish    = FinishReason::StopToken;
    };
    const auto expect = [&](const std::string& name, const Harness::Setup& setup, const std::string& text, const Want& want) {
        const std::vector<TokenId> tokens = h.tokens(text);
        const Result got                  = h.all_ways(name, setup, tokens);
        h.check(got.reasoning == h.spelled(want.reasoning), name + ": reasoning is " + got.reasoning);
        h.check(got.content == h.spelled(want.content), name + ": content is " + got.content);
        Calls calls = want.calls;
        for (auto& [_, arguments] : calls) { arguments = h.spelled(arguments); }
        h.check(got.calls == calls, name + ": calls" + (got.calls.empty() ? "" : " " + got.calls[0].second));
        h.check(got.diagnostics.fallback_reason == want.reason,
                name + ": reason " + tool_call_parse_fallback_reason_name(got.diagnostics.fallback_reason));
        h.check(got.diagnostics.native_markers_in_arguments == want.markers,
                name + ": markers " + std::to_string(got.diagnostics.native_markers_in_arguments));
        h.check(got.diagnostics.schema_mismatch_arguments == want.mismatch, name + ": mismatches");
        h.check(got.finish == want.finish, name + ": finish");
    };
    const Harness::Setup tools{.tools = {kBash, kRun}};
    const Harness::Setup thinking{.tools = {kBash, kRun}, .thinking = true};

    // Channels.
    expect("plain", {}, "Hello 世界 😀" + end, {.content = "Hello 世界 😀"});
    expect("reasoning", {.thinking = true}, "why</think>because" + end, {.reasoning = "why", .content = "because"});
    expect("reasoning only", {.thinking = true}, "why" + end, {.reasoning = "why"});
    expect("doubled markers", {.thinking = true}, "<think>why</think></think>ok" + end, {.reasoning = "why", .content = "ok"});
    expect("call in reasoning", thinking, "I plan " + one("bash", arg("command", "ls")) + "</think>no" + end,
           {.reasoning = "I plan " + one("bash", arg("command", "ls")), .content = "no"});
    expect("think in content", {}, "a<think>b" + end, {.content = "a<think>b"});

    // Calls.
    expect("one call", thinking, "t</think>" + one("bash", arg("command", "ls -la\n") + arg("timeout", "5")) + end,
           {.reasoning = "t", .calls = {{"bash", R"({"command":"ls -la\n","timeout":5})"}}});
    expect("text, then parallel calls", tools,
           "Look:\n<tool_calls><tool_call>bash" + arg("command", "a") + "</tool_call><tool_call>bash" +
               arg("command", "b \"q\" \\ 😀") + "</tool_call><tool_call>run</tool_call></tool_calls>" + end,
           {.content = "Look:\n", .calls = {{"bash", R"({"command":"a"})"}, {"bash", R"({"command":"b \"q\" \\ 😀"})"}, {"run", "{}"}}});
    expect("whitespace between markers", tools,
           "<tool_calls>\n<tool_call>bash\n<arg_key>command</arg_key>\n<arg_value>x</arg_value>\n</tool_call>\n</tool_calls>\n" + end,
           {.calls = {{"bash", R"({"command":"x"})"}}});
    expect("no wrapper", tools, "<tool_call>bash" + arg("command", "x") + "</tool_call>" + end,
           {.calls = {{"bash", R"({"command":"x"})"}}});
    expect("JSON types", tools,
           one("run", arg("n", "1.50") + arg("i", "123456789012345678901234567890") + arg("b", "True") +
                          arg("o", " {\"a\": [1, 2.0]} ") + arg("l", "[]") + arg("s", "null") + arg("u", "7") +
                          arg("e", "a") + arg("free", "12") + arg("extra", "true")) + end,
           {.calls = {{"run", R"({"n":1.50,"i":123456789012345678901234567890,"b":true,"o":{"a": [1, 2.0]},"l":[],"s":null,"u":7,"e":"a","free":"12","extra":"true"})"}}});
    // The first is a list of edits, as the model writes it.
    for (const std::string edits :
         {R"j([{"old": "port := 8080", "new": "port := cfg.Port"}, {"old": "log.Println(\"start\")", "new": "slog.Info(\"start\", \"port\", port)"}])j",
          "[\n  {\"old\" : \"if a {\\n\\treturn \\\"x\\\"\\n}\\n\", \"new\":\"\\u4e2d\\/\\\\n 😀\"}\n]"}) {
        expect("list of edits", tools, one("run", arg("l", edits) + arg("i", "1")) + end,
               {.calls = {{"run", "{\"l\":" + edits + ",\"i\":1}"}}});
    }
    expect("strings that look like JSON", tools, one("run", arg("code", "{\"a\":1}") + arg("s", "\"q\"") + arg("u", "7x")) + end,
           {.calls = {{"run", R"({"code":"{\"a\":1}","s":"\"q\"","u":"7x"})"}}});
    expect("wrong types", tools, one("run", arg("i", "soon") + arg("l", "{\"a\":1}") + arg("n", "")) + end,
           {.calls = {{"run", R"({"i":"soon","l":{"a":1},"n":""})"}}, .mismatch = 3});

    // The model's own markers inside a code argument (discussion 11), kept as written and counted.
    const std::string trap = "await tools.bash({command</arg_key><arg_value>: \"ls\"})";
    expect("markers in code", tools, one("run", arg("code", trap)) + end,
           {.calls = {{"run", "{\"code\":\"await tools.bash({command</arg_key><arg_value>: \\\"ls\\\"})\"}"}}, .markers = 2});
    expect("doubled markers in code", tools,
           one("run", arg("code", "f({command</arg_key></arg_key><arg_value><arg_value>: 1})") + arg("i", "3")) + end,
           {.calls = {{"run", "{\"code\":\"f({command</arg_key></arg_key><arg_value><arg_value>: 1})\",\"i\":3}"}}, .markers = 4});
    expect("closing markers in code", tools, one("run", arg("code", "a</arg_value> b </tool_call> c</arg_value>")) + end,
           {.calls = {{"run", "{\"code\":\"a</arg_value> b </tool_call> c</arg_value>\"}"}}, .markers = 3});
    expect("marker in a JSON value", tools, one("run", arg("o", "{\"a\":\"x<arg_value>y\"}")) + end,
           {.calls = {{"run", "{\"o\":{\"a\":\"x<arg_value>y\"}}"}}, .markers = 1});

    // Calls that cannot be read are returned as written, never published.
    const std::string open = "<tool_calls><tool_call>run" + arg("code", "x");
    const auto text_after  = [](const std::string& markup) { return markup.substr(std::string("<tool_calls>").size()); };
    expect("undeclared tool", tools,
           "<tool_calls><tool_call>rm" + arg("p", "/") + "</tool_call><tool_call>bash" + arg("command", "x") + "</tool_call></tool_calls>" + end,
           {.content = "<tool_call>rm" + arg("p", "/") + "</tool_call>", .calls = {{"bash", R"({"command":"x"})"}}, .reason = Reason::UndeclaredTool});
    expect("turn ends inside a call", tools, open + end, {.content = text_after(open), .reason = Reason::MalformedStructure});
    const std::string unclosed = "<tool_calls><tool_call>bash<arg_key>command</arg_key><arg_value>rm a</tool_call><tool_call>bash" + arg("command", "ls") + "</tool_call></tool_calls>";
    expect("a value that never closes does not swallow the next call", tools, unclosed + end,
           {.content = text_after(unclosed), .reason = Reason::MalformedStructure});
    const std::string repeated = open + arg("code", "y") + "</tool_call></tool_calls>";
    expect("repeated key", tools, repeated + end, {.content = text_after(repeated), .reason = Reason::DuplicateParameter});
    const std::string junk = open + "junk</tool_call></tool_calls>";
    expect("text between arguments", tools, junk + end, {.content = text_after(junk), .reason = Reason::MalformedStructure});
    expect("text after the calls", tools, one("run", "") + "\nDone." + end,
           {.content = "\nDone.", .calls = {{"run", "{}"}}, .reason = Reason::TrailingContent});
    expect("no tools declared", {}, one("run", arg("code", "x")) + end, {.content = one("run", arg("code", "x"))});
    expect("open names", {.tools = {kBash}, .open_names = true}, one("other", arg("a", "1")) + end, {.calls = {{"other", R"({"a":"1"})"}}});

    // Limits.
    expect("cancelled inside a call", tools, open, {.content = text_after(open), .reason = Reason::TruncatedTail, .finish = FinishReason::Cancelled});
    expect("cancelled after a call", tools, one("run", "") + "<tool_call>bash<arg_key>comm",
           {.calls = {{"run", "{}"}}, .reason = Reason::TruncatedTail, .finish = FinishReason::Cancelled});
    Harness::Setup limited = tools;
    limited.limit          = 3;
    expect("limit", limited, "a b c d e f", {.content = "a b c", .finish = FinishReason::OutputLimit});

    // Stop strings end the channel they name, wherever the tokens fall.
    Harness::Setup stop{.thinking = true};
    stop.stop.strings = {{.text = "END now", .channel = OutputChannel::Content}};
    expect("stop string", stop, "END now</think>text E END nowhere", {.reasoning = "END now", .content = "text E ", .finish = FinishReason::StopString});
    expect("stop string prefix", stop, "x</think>text END no" + end, {.reasoning = "x", .content = "text END no"});

    // Markers spelled in ordinary tokens are text for the parser too.
    const std::vector<TokenId> literal = h.tokenizer->encode(h.spelled(one("bash", arg("command", "ls"))), {.parse_added_tokens = false});
    const Result plain                 = h.all_ways("spelled markers", tools, literal);
    h.check(plain.calls.empty() && plain.content == h.tokenizer->decode(literal), "spelled markers stay content");

    // A character cut by the end of the turn.
    std::vector<TokenId> emoji = h.tokenizer->encode("🫥");
    h.check(emoji.size() > 1, "the test character spans tokens");
    emoji.pop_back();
    emoji.push_back(h.c.end);
    h.check(h.all_ways("cut character", {}, emoji).content == "\xef\xbf\xbd", "a cut character becomes U+FFFD");
}

// The calls of the reference prompts, as the template writes them, read back.
void round_trips(Harness& h, const testing::Resources& resources) {
    std::ifstream file(resources.root / "prompts.jsonl");
    if (!file) { throw std::runtime_error("cannot open prompts.jsonl"); }
    std::size_t calls = 0;
    std::size_t number = 0;
    for (std::string line; std::getline(file, line);) {
        if (number++ % testing::stride() != 0) { continue; }
        const Json row = Json::parse(line);
        for (const Json& message : row.at("messages")) {
            if (!message.contains("tool_calls") || message["tool_calls"].empty()) { continue; }
            ChatMessage reply;
            reply.role = ChatRole::Assistant;
            Harness::Setup setup;
            std::vector<Json> want;
            for (const Json& call : message["tool_calls"]) {
                const std::string name      = "f" + std::to_string(want.size()) + call["name"].get<std::string>() + ".";
                const std::string arguments = call["arguments"].get<std::string>();
                want.push_back(arguments.empty() ? Json::object() : Json::parse(arguments));
                Json properties = Json::object();
                bool usable     = true;
                for (const auto& [key, value] : want.back().items()) {
                    usable &= !key.empty();
                    properties[key]["type"] = value.is_string()   ? "string"
                                              : value.is_number() ? "number"
                                              : value.is_object() ? "object"
                                              : value.is_array()  ? "array"
                                              : value.is_null()   ? "null"
                                                                  : "boolean";
                }
                if (!usable) { // an empty key is refused by design
                    want.back()      = Json::object();
                    properties       = Json::object();
                }
                setup.tools.push_back(Json{{"name", name}, {"parameters", {{"type", "object"}, {"properties", properties}}}}.dump());
                reply.tool_calls.push_back({.id = "1", .name = name, .arguments_json = usable ? arguments : "{}"});
            }
            PromptInput input;
            input.messages.emplace_back().parts.push_back({.text = "x"});
            input.messages.push_back(reply);
            input.options.continuation = PromptContinuationMode::NextTurnHistory;
            const ChatTokens chat      = h.frontend->tokenize_chat(input);
            std::vector<TokenId> written;
            for (std::size_t i = 0; i < chat.ids.size(); ++i) {
                if (chat.generated[i] != 0) { written.push_back(chat.ids[i]); }
            }
            const Result got = h.all_ways("round trip", setup, written, /*thorough=*/false);
            h.check(got.finish == FinishReason::StopToken && got.content.empty() && got.calls.size() == want.size(), "round trip: calls of " + line.substr(0, 200));
            h.check(got.diagnostics.schema_mismatch_arguments == 0 && got.diagnostics.native_markers_in_arguments == 0, "round trip: diagnostics");
            for (std::size_t i = 0; i < std::min(want.size(), got.calls.size()); ++i, ++calls) {
                h.check(got.calls[i].first == reply.tool_calls[i].name, "round trip: name");
                h.check(Json::parse(got.calls[i].second) == want[i], "round trip: " + got.calls[i].second);
            }
        }
    }
    std::cout << calls << " calls read back; ";
}

// Any token sequence: no crash, no chunking effect, only well-formed calls.
void fuzz(Harness& h) {
    std::mt19937 random(11);
    std::vector<TokenId> pool{h.c.begin_calls, h.c.end_calls, h.c.begin_call, h.c.end_call, h.c.begin_key, h.c.end_key, h.c.begin_value,
                              h.c.end_value, h.c.begin_think, h.c.end_think, h.c.start, h.c.begin_tool_response, h.c.end};
    const std::vector<std::vector<TokenId>> phrases{
        h.tokens("run"), h.tokens("bash"), h.tokens("<tool_call>run<arg_key>code</arg_key><arg_value>"),
        h.tokens("<tool_calls><tool_call>bash<arg_key>command</arg_key><arg_value>"), h.tokens("</arg_value></tool_call>"),
        h.tokens("</arg_value><arg_key>i</arg_key><arg_value>4"), h.tokens("\n"), h.tokens(" x"), h.tokens("🫥")};
    for (int round = 0; round < 20000 / static_cast<int>(testing::stride()); ++round) {
        std::vector<TokenId> tokens;
        for (std::size_t length = 1 + random() % 14; length > 0; --length) {
            if (random() % 5 < 2) {
                const std::size_t pick = random() % 40;
                tokens.push_back(pick < pool.size() ? pool[pick] : pool[pick % 8]);
            } else {
                const auto& phrase = phrases[random() % phrases.size()];
                tokens.insert(tokens.end(), phrase.begin(), phrase.end());
            }
        }
        (void)h.all_ways("fuzz " + std::to_string(round), {.tools = {kBash, kRun}, .thinking = random() % 2 == 0}, tokens, false);
    }
}

void thinking_budget(Harness& h) {
    PromptInput input;
    input.messages.emplace_back().parts.push_back({.text = "x"});
    const PreparedPrompt prompt = h.frontend->prepare(input);
    OutputSession s             = h.frontend->make_output_session(prompt, {}, {}, {.budget = 3});
    const auto thought          = h.tokens("one two three");
    h.check(s.model_token_budget_remaining(100) == 3, "budget caps the round");
    const auto decision = s.preview_model(std::span(thought).first(3), 100, FinishReason::OutputLimit);
    h.check(decision.continuation == runtime::ContinuationAction::ApplyTargetControl, "budget asks for the close");
    (void)s.commit_preview();
    const std::vector<TokenId> control(s.pending_control_tokens().begin(), s.pending_control_tokens().end());
    h.check(control.size() > 1 && control.back() == h.c.end_think, "the close is the message and </think>");
    (void)s.preview_control(control, 97);
    (void)s.commit_preview();
    const auto answer = h.tokens("ok");
    (void)s.preview_model(answer, 90, FinishReason::OutputLimit);
    const PublishedOutput output = s.commit_preview();
    h.check(output.size() == 1 && output.begin()->channel == OutputChannel::Content && output.begin()->text == "ok", "content follows the close");
    h.check(s.thinking_stats().applied && s.reasoning_tokens() == 3, "budget statistics");
}

// The guards ask at round ends once per 256 tokens, so these runs are one token to a round.
void loop_guards(Harness& h) {
    using Action = ReasoningLoopAction;
    struct Run {
        std::size_t taken = 0; // tokens until the guard acted; 0: it did not
        runtime::OutputDecision decision;
        ThinkingBudgetStats stats;
        std::vector<TokenId> control;
    };
    const auto run = [&](const std::string& text, bool thinking, ThinkingControlOptions options, std::uint32_t budget,
                         std::size_t round = 1, std::optional<OutputConstraint> constraint = {}) {
        PromptInput input;
        input.messages.emplace_back().parts.push_back({.text = "x"});
        input.options.enable_thinking = thinking;
        OutputSession s = h.frontend->make_output_session(h.frontend->prepare(input), {}, {}, options, constraint);
        const auto all  = h.tokens(text);
        Run out;
        for (std::size_t at = 0; at < all.size(); at += round) {
            const auto part = std::span(all).subspan(at, std::min(round, all.size() - at));
            // A preview thrown away first: it must leave nothing behind in the history.
            (void)s.preview_model(part, budget, FinishReason::OutputLimit);
            s.discard_preview();
            out.decision = s.preview_model(part, budget, FinishReason::OutputLimit);
            (void)s.commit_preview();
            budget -= out.decision.accepted_tokens;
            if (out.decision.finish_reason != FinishReason::None ||
                out.decision.continuation != runtime::ContinuationAction::Decode) {
                out.taken = at + out.decision.accepted_tokens;
                break;
            }
        }
        out.stats = s.thinking_stats();
        const auto control = s.pending_control_tokens();
        out.control.assign(control.begin(), control.end());
        return out;
    };
    // The word measure needs 300 repeated words (kLoopCoverage of kLoopWindowWords); a period of at most 64 characters
    // needs 2,048 characters. The run without a space is one endless word, so only the period can catch it.
    std::string passage, chant, spaceless, varied, dashes(60000, '-');
    for (int i = 0; i < 1000; ++i) { chant += "Wait, check again. "; }
    for (int i = 0; i < 6000; ++i) { spaceless += "abcdefg"; }
    for (int i = 0; i < 200; ++i) { passage += "First I check the invoice total against the ledger, then the tax line, and then I look again. "; }
    std::mt19937 random(7);
    for (int i = 0; i < 2500; ++i) {
        varied += static_cast<char>('a' + random() % 26);
        varied += static_cast<char>('a' + random() % 26);
        varied += std::to_string(random() % 997) + ' ';
    }
    for (const std::size_t round : {1, 3, 8}) {
        const Run closed = run(passage, true, {.loop = Action::Conclude}, 100000, round);
        const auto taken = h.tokens(passage);
        const std::string read = h.tokenizer->decode(std::span(taken).first(closed.taken));
        const auto words       = std::count(read.begin(), read.end(), ' ');
        h.check(closed.taken != 0 && words >= 250 && words <= 600,
                "a repeated passage is caught at the first check after 300 repeated words, not " + std::to_string(words));
        const Run chanted = run(chant, true, {.loop = Action::Conclude}, 100000, round);
        h.check(chanted.taken >= 256 && chanted.taken < 1024 && chanted.stats.loop_coverage >= 0.15F,
                "a short passage is caught after " + std::to_string(chanted.taken) + " tokens");
        const Run endless = run(spaceless, true, {.loop = Action::Conclude}, 100000, round);
        h.check(endless.taken != 0 && endless.stats.loop_coverage == 1.0F,
                "a short period without words is caught after " + std::to_string(endless.taken) + " tokens");
        h.check(closed.decision.continuation == runtime::ContinuationAction::ApplyTargetControl &&
                    !closed.control.empty() && closed.control.back() == h.c.end_think, "conclude asks for the close");
        h.check(closed.stats.loop_detected && closed.stats.loop_thinking_tokens == closed.taken &&
                    closed.stats.loop_coverage >= 0.15F, "loop statistics");
    }
    // Drafted rounds end where single tokens do, wherever in the round that is.
    for (const auto& [text, thinking, options] : {std::tuple{&passage, true, ThinkingControlOptions{.loop = Action::Conclude}},
                                                  std::tuple{&passage, true, ThinkingControlOptions{.loop = Action::Stop}},
                                                  std::tuple{&chant, true, ThinkingControlOptions{.loop = Action::Conclude}},
                                                  std::tuple{&dashes, false, ThinkingControlOptions{.content_guard = Action::Stop}}}) {
        const Run single = run(*text, thinking, options, 100000);
        for (const std::size_t round : {2, 3, 5, 7, 8}) {
            const Run block = run(*text, thinking, options, 100000, round);
            h.check(single.taken != 0 && block.taken == single.taken && block.decision.finish_reason == single.decision.finish_reason &&
                        block.decision.continuation == single.decision.continuation && block.control == single.control &&
                        block.stats.loop_coverage == single.stats.loop_coverage,
                    "a guard acts after " + std::to_string(single.taken) + " tokens, in rounds of " + std::to_string(round) + " after " +
                        std::to_string(block.taken));
        }
    }
    // 13 times is 273 words and marks here, fewer than the 300 that count as a loop.
    h.check(run(passage.substr(0, passage.size() / 200 * 13), true, {.loop = Action::Conclude}, 100000).taken == 0,
            "fewer than 300 repeated words run on");
    const Run stopped = run(passage, true, {.loop = Action::Stop}, 100000);
    h.check(stopped.decision.finish_reason == FinishReason::OutputLimit && stopped.stats.loop_detected &&
                stopped.control.empty(), "stop ends the request");
    const Run full = run(passage, true, {.loop = Action::Conclude}, static_cast<std::uint32_t>(stopped.taken) + 2);
    h.check(full.taken == stopped.taken && full.decision.finish_reason == FinishReason::OutputLimit,
            "conclude without room for the close stops");
    h.check(run(passage, true, {}, 100000).taken == 0, "off: the same passage runs on");
    h.check(run(varied, true, {.loop = Action::Conclude}, 100000).taken == 0, "varied reasoning runs on");
    h.check(run(passage, false, {.loop = Action::Conclude}, 100000).taken == 0, "the reasoning guard leaves the answer alone");
    h.check(run(dashes, false, {.content_guard = Action::Stop}, 100000).decision.finish_reason == FinishReason::OutputLimit,
            "an answer of dashes is stopped");
    h.check(run(varied, false, {.content_guard = Action::Stop}, 100000).taken == 0, "a varied answer runs on");
    h.check(run(dashes, false, {}, 100000).taken == 0, "content guard off");
    h.check(run("\"" + dashes + "\"", false, {.content_guard = Action::Stop}, 100000, 1,
                OutputConstraint::json_schema(R"({"type":"string"})")).taken == 0, "a constrained answer is not guarded");
    PromptInput input;
    input.messages.emplace_back().parts.push_back({.text = "x"});
    bool refused = false;
    try {
        (void)h.frontend->make_output_session(h.frontend->prepare(input), {}, {.raw = true}, {.loop = Action::Conclude});
    } catch (const std::invalid_argument&) { refused = true; }
    h.check(refused, "raw output refuses the guard");
}

} // namespace

int main() {
    try {
        testing::Resources resources;
        if (!resources.load()) { return infernix::test::hy4_flash::skip_without_fixtures(); }
        Harness h;
        h.frontend  = std::make_shared<const Frontend>(resources.value, FrontendOptions{.thinking_budget_message = "\nTime to answer.\n"});
        h.tokenizer = resources.value.tokenizer.get();
        h.c         = resources.value.controls;
        h.suffix    = resources.value.control_suffix;
        const auto& stops = h.frontend->default_stop_policy().token_ids;
        h.check(stops == std::vector<TokenId>{120025, 120008}, "the stops are hy_end and hy_EOT");
        { // max_context: the longest prompt that fits, and the refusal of one token more
            PromptInput input;
            input.messages.emplace_back().parts.push_back({.text = "one two three four five"});
            const auto n = h.frontend->count_tokens(input);
            const Frontend fits(resources.value, FrontendOptions{.max_context = n}), tight(resources.value, FrontendOptions{.max_context = n - 1});
            h.check(fits.prepare(input).token_ids().size() == n, "a prompt of max_context tokens is accepted");
            h.check(tight.count_tokens(input) == n, "a longer prompt is still counted");
            std::optional<ContextLengthDetails> details;
            try {
                (void)tight.prepare(input);
            } catch (const RequestError& error) { details = error.context_length(); }
            h.check(details && details->prompt_tokens == n && details->max_context == n - 1, "a longer prompt is refused with both counts");
        }
        scenarios(h);
        thinking_budget(h);
        loop_guards(h);
        round_trips(h, resources);
        fuzz(h);
        return h.check.report();
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
