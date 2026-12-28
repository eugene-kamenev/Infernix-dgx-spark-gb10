// The frontend's rules that need none of the model's files, on a made-up tokenizer: what a turn's reasoning, answer and
// calls come to, the thinking budget, the guards against a reply that repeats itself, and the prompt's switches.
// test_output_session.cpp runs far more sequences on the real vocabulary.

#include "models/hy4_flash/frontend/frontend.h"
#include "models/output_text.h"
#include "synthetic_tokenizer.h"
#include "test_support.h"

using namespace infernix;
using namespace infernix::models::hy4_flash;
using infernix::models::kUtf8Replacement;

namespace {

struct Turn {
    std::string reasoning, content;
    std::vector<GeneratedToolCall> calls;
    std::size_t taken = 0;
    runtime::OutputDecision decision;
    ThinkingBudgetStats stats;
};

class Suite {
public:
    testing::Checks check;

    void channels() {
        const Turn plain = run(true, "why</think>so");
        check(plain.reasoning == "why" && plain.content == "so", "a turn's reasoning and answer");
        const Turn call = run(false, "Look: <tool_calls><tool_call>run<arg_key>code</arg_key><arg_value>a < b</arg_value>"
                                     "</tool_call></tool_calls>",
                              {}, {kRun});
        check(call.content == "Look: " && call.calls.size() == 1 && call.calls[0].name == "run" &&
                  call.calls[0].arguments_json == R"({"code":"a < b"})",
              "a turn's call");
        std::vector<TokenId> tokens = source_.tokens("a");
        tokens.insert(tokens.end(), {source_.unused(), 'b', source_.value.controls.end});
        OutputSession session = open(false, {}, {});
        const auto decision   = session.preview_model(tokens, 100, FinishReason::OutputLimit);
        const auto published  = session.commit_preview();
        check(decision.finish_reason == FinishReason::StopToken && decision.accepted_tokens == 4, "the end token ends the turn");
        std::string text;
        for (const OutputDelta& delta : published) { text += delta.text; }
        check(text == "ab", "a special token is not shown");
    }

    // Once the budget has closed the reasoning, the model may not open it again. <think> is an ordinary added token of
    // this vocabulary, so a second one would be printed, and the thought after it with it.
    void closed_reasoning_stays_closed() {
        const auto& c = source_.value.controls;
        for (const bool drafted : {false, true}) {
            OutputSession session = open(true, {.budget = 3}, {});
            check(!session.reasoning_ban().active(), "nothing is withheld from open reasoning");
            const std::vector<TokenId> thought = source_.tokens("abc");
            const auto decision                = session.preview_model(thought, 100, FinishReason::OutputLimit);
            (void)session.commit_preview();
            check(decision.continuation == runtime::ContinuationAction::ApplyTargetControl, "the budget closes the reasoning");
            const std::vector<TokenId> control(session.pending_control_tokens().begin(), session.pending_control_tokens().end());
            (void)session.preview_control(control, 97);
            (void)session.commit_preview();
            if (drafted) {
                (void)session.preview_model(source_.tokens("so"), 90, FinishReason::OutputLimit);
                (void)session.commit_preview();
            }
            const runtime::ReasoningBan ban = session.reasoning_ban();
            check(ban.active() && (ban.ends[0] == c.begin_think || ban.ends[1] == c.begin_think),
                  "<think> is withheld after a forced close");
            check(ban.ends[0] != c.end && ban.ends[1] != c.end && ban.withheld < 0, "nothing else is");
        }
        // A close of the model's own is no reason to steer it.
        OutputSession own = open(true, {.budget = 30}, {});
        (void)own.preview_model(source_.tokens("a</think>b"), 100, FinishReason::OutputLimit);
        (void)own.commit_preview();
        check(!own.reasoning_ban().active(), "nothing is withheld after the model's own close");
    }

    // Tokens the reply does not show still count: without that, one repeated to the end of the output is never caught.
    void unseen_tokens_repeat() {
        const std::vector<TokenId> unseen(6000, source_.unused());
        const std::vector<TokenId> opens(6000, source_.value.controls.begin_think);
        const std::vector<TokenId> closes(6000, source_.value.controls.end_think);
        for (const auto& [tokens, name] : {std::pair{&unseen, "a special token"}, std::pair{&opens, "<think>"}}) {
            const Turn turn = run(true, *tokens, {.loop = ReasoningLoopAction::Conclude});
            check(turn.stats.loop_detected && turn.taken < 2000 && turn.reasoning.empty(),
                  std::string("reasoning that repeats ") + name + " is closed");
        }
        for (const auto& [tokens, name] : {std::pair{&unseen, "a special token"}, std::pair{&closes, "</think>"}}) {
            const Turn turn = run(false, *tokens, {.content_guard = ReasoningLoopAction::Stop});
            check(turn.decision.finish_reason == FinishReason::OutputLimit && turn.taken < 2000 && turn.content.empty(),
                  std::string("an answer that repeats ") + name + " is stopped");
        }
        const Turn off = run(true, unseen, {});
        check(off.taken == 0, "without the guards nothing is stopped");
    }

    void prompt_switches() {
        const auto preserves = [&](std::optional<bool> option, const std::string& kwargs) {
            PromptOptions options;
            options.preserve_thinking         = option;
            options.chat_template_kwargs_json = kwargs;
            return frontend::resolve_settings(options).preserve_thinking;
        };
        check(preserves({}, R"({"preserved_thinking":true})") && !preserves({}, R"({"preserved_thinking":false})"),
              "the template's own name for preserve_thinking");
        bool refused = false;
        try {
            (void)preserves({}, R"({"preserve_thinking":false,"preserved_thinking":true})");
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "a request that contradicts itself is refused");
    }

    // The budget's close ends the reasoning as the model's own </think> does: a stop string completed there ends the reply.
    void stop_string_at_the_close() {
        StopPolicy stops;
        stops.strings = {{std::string(kUtf8Replacement), OutputChannel::Reasoning}};
        for (const bool forced : {false, true}) {
            PromptInput input;
            input.messages.emplace_back().parts.push_back({.text = "x"});
            input.options.enable_thinking = true;
            ThinkingControlOptions control;
            if (forced) { control.budget = 2; }
            OutputSession session = frontend_.make_output_session(frontend_.prepare(input), stops, {}, control, {}, {});
            std::vector<TokenId> tokens{'a', 0xe2}; // a character cut short, which the close turns into U+FFFD
            if (!forced) { tokens.push_back(source_.value.controls.end_think); }
            const auto decision = session.preview_model(tokens, 100, FinishReason::OutputLimit);
            std::string text;
            for (const OutputDelta& delta : session.commit_preview()) { text += delta.text; }
            const std::string name = forced ? "the budget's close: " : "the model's close: ";
            check(decision.finish_reason == FinishReason::StopString && decision.accepted_tokens == tokens.size(), name + "the stop string ends the reply");
            check(session.matched_stop_string() == std::string(kUtf8Replacement) && text == "a", name + "it is named and not shown");
            check(session.pending_control_tokens().empty(), name + "nothing is forced after it");
        }
    }

    // Undeclared names may be calls too, but the declared tools' rules and the limit on calls still hold.
    void open_tool_names() {
        const std::string strict = R"({"name":"find","strict":true,"parameters":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}})";
        const auto call = [](const std::string& body) { return "<tool_call>" + body + "</tool_call>"; };
        const std::string n = "<arg_key>n</arg_key><arg_value>", end = "</arg_value>";
        for (const bool parallel : {false, true}) {
            const auto admits = [&](const std::string& calls) {
                PromptInput input;
                input.messages.emplace_back().parts.push_back({.text = "x"});
                input.options.enable_thinking = false;
                input.options.open_tool_names = true;
                input.options.tool_jsons      = {strict, kRun};
                OutputSession session = frontend_.make_output_session(frontend_.prepare(input), {}, {}, {}, {},
                                                                      {.parallel = parallel, .constraints = ToolConstraintMode::Automatic});
                std::vector<TokenId> tokens = source_.tokens("<tool_calls>" + calls + "</tool_calls>");
                tokens.push_back(source_.value.controls.end);
                std::vector<std::uint32_t> mask((source_.value.public_token_count + 31) / 32);
                for (const TokenId& token : tokens) {
                    const auto id = static_cast<std::size_t>(token);
                    if (session.grammar_masks({}, mask) != 0 || (mask[id / 32] >> (id % 32) & 1U) == 0) { return false; }
                    (void)session.preview_model({&token, 1}, 1000, FinishReason::OutputLimit);
                    (void)session.commit_preview();
                }
                return !session.take_tool_calls().empty();
            };
            check(admits(call("find" + n + "5" + end)), "open names: the strict tool");
            check(!admits(call("find")), "open names: the strict tool without its argument");
            check(!admits(call("find" + n + "x" + end)), "open names: the strict tool with a bad argument");
            check(admits(call("run")) && admits(call("run" + n + "x" + end)), "open names: a declared tool that is not strict");
            for (const char* name : {"fin", "finder", "f", "r", "mcp__x.y", "suche_é"}) {
                check(admits(call(name)) && admits(call(name + n + "x" + end)), std::string("open names: ") + name);
            }
            check(!admits(call("")) && !admits(call(" find")) && !admits(call("find ")) && !admits(call("a b")), "open names: no name with blanks");
            check(admits(call("run") + call("other")) == parallel, "open names: several calls only when allowed");
        }
    }

    // White space around a key is the model's, as around a name, unless the schema has it.
    void argument_keys() {
        const std::string tool = R"({"name":"run","parameters":{"type":"object","properties":{"n":{"type":"integer"}," m":{"type":"integer"}}}})";
        const auto arguments = [&](const std::vector<std::string>& keys) {
            std::string call = "<tool_calls><tool_call>run";
            for (const std::string& key : keys) { call += "<arg_key>" + key + "</arg_key><arg_value>5</arg_value>"; }
            const Turn turn = run(false, call + "</tool_call></tool_calls>", {}, {tool});
            return turn.calls.size() == 1 ? turn.calls[0].arguments_json : "no call";
        };
        check(arguments({"\nn "}) == R"({"n":5})", "a key with white space around it: " + arguments({"\nn "}));
        check(arguments({" x\n"}) == R"({"x":"5"})", "an undeclared key with white space around it");
        check(arguments({" m"}) == R"({" m":5})", "a declared key that begins with a space");
        check(arguments({"n", " n"}) == "no call" && arguments({" \n"}) == "no call", "a key given twice, or with nothing in it");
    }

    // Tools that are not strict: the types and required names are found behind references and allOf too.
    void declared_parameters() {
        const std::string list = R"({"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":{"type":"boolean"}})";
        for (const std::string& schema : {list, R"({"$ref":"#/$defs/P","$defs":{"P":)" + list + "}}", R"({"allOf":[)" + list + "]}"}) {
            const Turn turn = run(false, "<tool_calls><tool_call>f<arg_key>n</arg_key><arg_value>5</arg_value><arg_key>b</arg_key><arg_value>true</arg_value>"
                                         "</tool_call></tool_calls>", {}, {R"({"name":"f","parameters":)" + schema + "}"});
            check(turn.calls.size() == 1 && turn.calls[0].arguments_json == R"({"n":5,"b":true})", "typed arguments of " + schema);
            PromptOptions options;
            options.tool_jsons = {R"({"name":"f","parameters":)" + schema + "}"};
            check(parse_declared_tools(options)->tools[0].required == std::vector<std::string>{"n"}, "required names of " + schema);
        }
        // A property in two branches of an allOf has the types both admit, in either order.
        const auto twice = [&](const std::string& one, const std::string& two) {
            const Turn turn = run(false, "<tool_calls><tool_call>f<arg_key>v</arg_key><arg_value>123</arg_value></tool_call></tool_calls>", {},
                                  {R"({"name":"f","parameters":{"allOf":[{"properties":{"v":)" + one + R"(}},{"properties":{"v":)" + two + "}}]}}"});
            return turn.calls.size() == 1 ? turn.calls[0].arguments_json : "no call";
        };
        const std::string either = R"({"type":["string","integer"]})", text = R"({"type":"string"})", number = R"({"type":"number"})";
        check(twice(either, text) == R"({"v":"123"})" && twice(text, either) == R"({"v":"123"})", "a string in both branches: " + twice(either, text));
        check(twice(either, number) == R"({"v":123})" && twice(number, either) == R"({"v":123})", "a number in both branches: " + twice(either, number));
        check(twice("{}", number) == R"({"v":123})" && twice(number, "{}") == R"({"v":123})", "a type in one branch: " + twice("{}", number));
        PromptOptions options;
        options.tool_jsons = {R"({"name":"f","parameters":{"$ref":"#/$defs/A","$defs":{"A":{"$ref":"#/$defs/A"}}}})"};
        check(parse_declared_tools(options)->tools[0].types.empty(), "a reference to itself says nothing");
    }

    // Results follow their calls when every id names one call and one result; two calls with one id name neither.
    void tool_results() {
        const auto prompt = [&](const char* first, const char* second, const char* one, const char* two) {
            PromptInput input;
            input.messages = {{.role = ChatRole::Assistant, .tool_calls = {{first, "run", "{}"}, {second, "run", "{}"}}},
                              {.role = ChatRole::Tool, .parts = {{.text = "FIRST"}}, .tool_call_id = one},
                              {.role = ChatRole::Tool, .parts = {{.text = "SECOND"}}, .tool_call_id = two}};
            const std::string text = frontend_.detokenize(frontend_.prepare(input).data().token_ids);
            const std::size_t a = text.find("FIRST"), b = text.find("SECOND");
            const bool once = a != std::string::npos && b != std::string::npos && text.find("FIRST", a + 1) == std::string::npos;
            return !once ? 0 : a < b ? 1 : 2; // the result that comes first
        };
        check(prompt("x", "y", "x", "y") == 1, "results in the order of their calls stay");
        check(prompt("x", "y", "y", "x") == 2, "results in another order follow their calls");
        check(prompt("x", "x", "x", "y") == 1, "calls that share an id: no result is dropped or repeated");
        check(prompt("x", "x", "x", "x") == 1, "calls and results that share an id keep their order");
    }

    void raw_tokens() {
        const auto refuses = [&](std::vector<TokenId> tokens) {
            try {
                (void)frontend_.prepare_tokens(std::move(tokens));
                return false;
            } catch (const std::exception&) { return true; }
        };
        const auto count = static_cast<TokenId>(source_.value.public_token_count);
        check(!refuses({'a', count - 1}), "raw tokens of the vocabulary");
        check(refuses({}), "a raw prompt without tokens is refused");
        check(refuses({'a', -1}) && refuses({count}), "raw tokens outside the vocabulary are refused");
        check(refuses(std::vector<TokenId>(FrontendOptions{}.max_context + 1, 'a')), "raw tokens past the context are refused");
        check(!frontend_.prepare_tokens({'a'}, false).data().reusable && frontend_.prepare_tokens({'a'}).data().reusable, "the opt-out from prefix reuse");
    }

    // A model with more rows than tokens could draw an id without a token, and one with fewer could not read them all.
    void vocabulary() {
        for (const int more : {-1, 0, 1, 64}) {
            FrontendResources resources;
            resources.tokenizer_json         = source_.tokenizer;
            resources.tokenizer_config_json  = source_.config;
            resources.generation_config_json = source_.generation;
            bool refused = false;
            try {
                parse_resources(resources, static_cast<std::uint32_t>(static_cast<int>(source_.value.public_token_count) + more));
            } catch (const std::invalid_argument&) { refused = true; }
            check(refused == (more != 0), "embedding rows, tokens and " + std::to_string(more));
        }
    }

private:
    static constexpr const char* kRun =
        R"({"name":"run","parameters":{"type":"object","properties":{"code":{"type":"string"}}}})";
    testing::SyntheticTokenizer source_;
    Frontend frontend_{source_.value, FrontendOptions{.thinking_budget_message = "Stop."}};

    OutputSession open(bool thinking, const ThinkingControlOptions& control, const std::vector<std::string>& tools) const {
        PromptInput input;
        input.messages.emplace_back().parts.push_back({.text = "x"});
        input.options.enable_thinking = thinking;
        input.options.tool_jsons      = tools;
        return frontend_.make_output_session(frontend_.prepare(input), {}, {}, control, {},
                                             {.constraints = ToolConstraintMode::Automatic});
    }

    // One token to a round, until a guard acts (`taken` tokens) or none are left (`taken` 0).
    Turn run(bool thinking, const std::vector<TokenId>& tokens, const ThinkingControlOptions& control = {},
             const std::vector<std::string>& tools = {}) const {
        OutputSession session = open(thinking, control, tools);
        Turn turn;
        const auto take = [&] {
            for (const OutputDelta& delta : session.commit_preview()) {
                (delta.channel == OutputChannel::Reasoning ? turn.reasoning : turn.content) += delta.text;
            }
        };
        for (std::size_t at = 0; at < tokens.size() && turn.taken == 0; ++at) {
            turn.decision = session.preview_model(std::span(tokens).subspan(at, 1), 100000, FinishReason::OutputLimit);
            take();
            if (turn.decision.finish_reason != FinishReason::None ||
                turn.decision.continuation != runtime::ContinuationAction::Decode) {
                turn.taken = at + 1;
            }
        }
        if (turn.taken == 0) {
            (void)session.preview_terminal(FinishReason::Cancelled);
            take();
        }
        turn.stats = session.thinking_stats();
        turn.calls = session.take_tool_calls();
        return turn;
    }
    Turn run(bool thinking, const std::string& text, const ThinkingControlOptions& control = {},
             const std::vector<std::string>& tools = {}) const {
        return run(thinking, source_.tokens(text), control, tools);
    }
};

} // namespace

int main() {
    try {
        Suite suite;
        suite.channels();
        suite.closed_reasoning_stays_closed();
        suite.unseen_tokens_repeat();
        suite.prompt_switches();
        suite.stop_string_at_the_close();
        suite.open_tool_names();
        suite.argument_keys();
        suite.declared_parameters();
        suite.tool_results();
        suite.raw_tokens();
        suite.vocabulary();
        return suite.check.report();
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
