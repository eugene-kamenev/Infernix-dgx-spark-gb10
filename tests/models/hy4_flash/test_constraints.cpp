// The Hy4.1 Flash turn grammars: what they admit and refuse, token by token, with the output
// session reading the same tokens.
//
// Needs INFERNIX_HY4_FIXTURES (hy4_flash_fixtures.h): its tokenizer/ is the generators' --out directory.

#include "models/hy4_flash/frontend/constraints.h"
#include "models/hy4_flash/frontend/frontend.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <functional>
#include <random>

using namespace infernix;
using namespace infernix::models::hy4_flash;

namespace {

const std::string kLoose  = R"({"name":"run","parameters":{"type":"object","properties":{"code":{"type":"string"}}}})";
const std::string kStrict = R"({"name":"set","strict":true,"parameters":{"type":"object","additionalProperties":false,"$defs":{"P":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}},
 "properties":{"mode":{"type":"string","enum":["on","off"]},"count":{"type":"integer"},"point":{"$ref":"#/$defs/P"},"note":{"type":"string"}},"required":["mode","count","point"]}})";

// A list of objects, the shape Hy4.1 writes with a space after each ':' and ','.
std::string edits_tool(bool strict) {
    return std::string(R"({"name":"apply_edits",)") + (strict ? R"("strict":true,)" : "") +
           R"("parameters":{"type":"object","properties":{"path":{"type":"string"},"edits":{"type":"array","items":{"type":"object","properties":{"old":{"type":"string"},"new":{"type":"string"}},"required":["old","new"],"additionalProperties":false}}},"required":["path","edits"],"additionalProperties":false}})";
}

using Json = nlohmann::ordered_json;

// `value` as Python's json.dumps(ensure_ascii=False) writes it, or compact, or over several lines.
enum class Form { Python, Compact, Lines };
std::string dumped(const Json& value, Form form) {
    if (form == Form::Compact) { return value.dump(); }
    if (form == Form::Lines) { return value.dump(2); }
    std::string out;
    const bool object = value.is_object();
    if (!object && !value.is_array()) { return value.dump(); }
    out += object ? "{" : "[";
    for (const auto& [key, item] : value.items()) {
        if (out.size() > 1) { out += ", "; }
        if (object) { out += Json(key).dump() + ": "; }
        out += dumped(item, form);
    }
    return out + (object ? "}" : "]");
}

} // namespace

int main() {
    try {
        testing::Resources resources;
        if (!resources.load()) { return infernix::test::hy4_flash::skip_without_fixtures(); }
        testing::Checks check;
        const Frontend frontend(resources.value, {});
        const text::Tokenizer& tokenizer = *resources.value.tokenizer;
        const ControlTokens& c           = resources.value.controls;
        const auto tokens                = [&](std::string text) {
            for (const char* tag : {"think", "tool_calls", "tool_call", "arg_key", "arg_value"}) {
                for (const std::string open : {"<", "</"}) {
                    const std::string from = open + tag + ">", to = open + tag + resources.value.control_suffix + ">";
                    for (std::size_t at = 0; (at = text.find(from, at)) != std::string::npos; at += to.size()) {
                        text.replace(at, from.size(), to);
                    }
                }
            }
            return tokenizer.encode(text);
        };
        struct Setup {
            std::vector<std::string> tools;
            ToolChoice choice;
            bool thinking = false;
            std::optional<OutputConstraint> constraint;
        };
        const auto session = [&](const Setup& setup) {
            PromptInput input;
            input.messages.emplace_back().parts.push_back({.text = "x"});
            input.options.tool_jsons      = setup.tools;
            input.options.enable_thinking = setup.thinking;
            return frontend.make_output_session(frontend.prepare(input), {}, {}, {}, setup.constraint, setup.choice);
        };
        // How many of the tokens the grammar admits in a row, each checked against its mask; the
        // turn's end is the last one.
        const auto admitted = [&](const Setup& setup, const std::string& text) {
            std::vector<TokenId> all = tokens(text);
            all.push_back(c.end);
            OutputSession s = session(setup);
            if (!s.constrained()) { throw std::runtime_error("the turn is not constrained"); }
            std::vector<std::uint32_t> mask((tokenizer.vocab_size() + 31) / 32);
            for (std::size_t i = 0; i < all.size(); ++i) {
                if (s.grammar_masks({}, mask) != 0) { return i; }
                if (((mask[static_cast<std::size_t>(all[i]) / 32] >> (all[i] % 32)) & 1U) == 0) { return i; }
                (void)s.preview_model(std::span(all).subspan(i, 1), 10000, FinishReason::OutputLimit);
                (void)s.commit_preview();
            }
            return all.size();
        };
        const auto accepts = [&](const Setup& setup, const std::string& text) {
            check(admitted(setup, text) == tokens(text).size() + 1, "refused: " + text);
        };
        const auto refuses = [&](const Setup& setup, const std::string& text) {
            check(admitted(setup, text) <= tokens(text).size(), "admitted: " + text);
        };
        const auto call = [](const std::string& body) { return "<tool_calls><tool_call>" + body + "</tool_call></tool_calls>"; };
        const std::string code = "<arg_key>code</arg_key><arg_value>";

        const Setup basic{.tools = {kLoose}};
        accepts(basic, "Just text, <b>any</b> 文字.");
        accepts(basic, "Look: " + call("run" + code + "f({command: \"ls\"})</arg_value>"));
        accepts(basic, "<tool_calls><tool_call>run</tool_call><tool_call>run" + code + "x</arg_value></tool_call></tool_calls>");
        accepts(basic, call("run" + code + "a</arg_value> b</arg_value>")); // a stray close does not cut the value
        refuses(basic, call("run" + code + "tools.bash({command</arg_key><arg_value>: 1})</arg_value>")); // discussion 11
        refuses(basic, call("walk"));
        refuses(basic, "<tool_call>run</tool_call>");
        refuses(basic, "a</think>b");
        Setup thinking    = basic;
        thinking.thinking = true;
        accepts(thinking, "hm</think>" + call("run"));
        refuses(thinking, "hm" + call("run"));
        // A thought may quote the format the prompt shows, whole or in pieces, and is not cut or steered by it.
        accepts(thinking, "First print <tool_calls>, then " + call("walk") + " and </tool_calls></think>" + call("run"));
        refuses(thinking, "like " + call("run") + "</think><tool_call>run</tool_call>");

        Setup single           = basic;
        single.choice.parallel = false;
        accepts(single, call("run"));
        refuses(single, "<tool_calls><tool_call>run</tool_call><tool_call>run</tool_call></tool_calls>");
        Setup required       = basic;
        required.choice.mode = ToolChoiceMode::Required;
        accepts(required, call("run"));
        refuses(required, "no");
        Setup none       = basic;
        none.choice.mode = ToolChoiceMode::None;
        accepts(none, "text");
        refuses(none, call("run"));

        const Setup strict{.tools = {kStrict, kLoose}};
        const std::string set = "set<arg_key>mode</arg_key><arg_value>on</arg_value><arg_key>count</arg_key><arg_value>3</arg_value><arg_key>point</arg_key><arg_value>{\"x\": 1}</arg_value>";
        accepts(strict, call(set));
        accepts(strict, call(set + "<arg_key>note</arg_key><arg_value>any \"text\"</arg_value>"));
        accepts(strict, call("run" + code + "x</arg_value>"));
        refuses(strict, call("set<arg_key>mode</arg_key><arg_value>maybe</arg_value>"));
        refuses(strict, call("set<arg_key>mode</arg_key><arg_value>on</arg_value>"));
        refuses(strict, call("set<arg_key>mode</arg_key><arg_value>on</arg_value><arg_key>count</arg_key><arg_value>three</arg_value>"));
        refuses(strict, call("set<arg_key>mode</arg_key><arg_value>on</arg_value><arg_key>count</arg_key><arg_value>3</arg_value><arg_key>point</arg_key><arg_value>{\"y\": 1}</arg_value>"));

        Setup json{.constraint = OutputConstraint::json_schema(R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false})")};
        accepts(json, "{\"a\": 1}");
        refuses(json, "{\"b\": 1}");
        json.thinking = true;
        accepts(json, "free { thought</think>{\"a\": 1}");
        refuses(json, "thought</think>no");
        json.tools = {kLoose};
        accepts(json, "t</think>" + call("run"));
        accepts(json, "t</think>{\"a\": 1}");
        accepts(json, "not <tool_calls> here</think>{\"a\": 1}");

        // Lists of objects holding code: each form must pass the grammar in the model's own tokens and
        // come back byte for byte. A value that is not strict admits every ordinary token throughout,
        // so the grammar cannot favour one JSON spelling over another.
        const std::vector<TokenId> markers = grammar_markers(c);
        std::vector<TokenId> ordinary;
        for (std::size_t id = 0; id < tokenizer.vocab_size(); ++id) {
            const auto token = static_cast<TokenId>(id);
            if (!tokenizer.is_valid_token(token)) { continue; }
            const auto decoded = tokenizer.decoded_token(token);
            if (!decoded.special && !decoded.bytes.empty() && std::ranges::find(markers, token) == markers.end()) {
                ordinary.push_back(token);
            }
        }
        check(ordinary.size() > 119000, "ordinary tokens: " + std::to_string(ordinary.size()));
        const auto edits_pass = [&](bool strict, const std::string& value, bool every_token, const std::string& what) {
            const std::vector<TokenId> all = [&] {
                std::vector<TokenId> ids = tokens("<tool_calls><tool_call>apply_edits<arg_key>path</arg_key><arg_value>cmd/api/main.go</arg_value><arg_key>edits</arg_key><arg_value>");
                const std::vector<TokenId> body = tokenizer.encode(value, {.parse_added_tokens = false});
                ids.insert(ids.end(), body.begin(), body.end());
                const std::vector<TokenId> tail = tokens("</arg_value></tool_call></tool_calls>");
                ids.insert(ids.end(), tail.begin(), tail.end());
                ids.push_back(c.end);
                return ids;
            }();
            OutputSession s = session({.tools = {edits_tool(strict), kLoose}});
            std::vector<std::uint32_t> mask((tokenizer.vocab_size() + 31) / 32);
            const auto open = [&](TokenId id) { return ((mask[static_cast<std::size_t>(id) / 32] >> (id % 32)) & 1U) != 0; };
            bool in_value = false;
            for (std::size_t i = 0; i < all.size(); ++i) {
                if (s.grammar_masks({}, mask) != 0 || !open(all[i])) {
                    check(false, what + ": refused at token " + std::to_string(i) + " of " + value);
                    return;
                }
                if (every_token && in_value) {
                    const auto withheld = std::ranges::count_if(ordinary, [&](TokenId id) { return !open(id); });
                    check(withheld == 0, what + ": " + std::to_string(withheld) + " ordinary tokens withheld in a value");
                }
                in_value = all[i] == c.begin_value || (in_value && all[i] != c.end_value);
                (void)s.preview_model(std::span(all).subspan(i, 1), 10000, FinishReason::OutputLimit);
                (void)s.commit_preview();
            }
            const auto calls = s.take_tool_calls();
            check(calls.size() == 1 && calls[0].arguments_json == "{\"path\":\"cmd/api/main.go\",\"edits\":" + value + "}",
                  what + ": the call changed: " + (calls.empty() ? "no call" : calls[0].arguments_json));
        };
        // A list of edits, as the model writes it.
        const std::string recorded = R"j([{"old": "port := 8080", "new": "port := cfg.Port"}, {"old": "log.Println(\"start\")", "new": "slog.Info(\"start\", \"port\", port)"}])j";
        const std::string escapes  = R"j([ {"old" : "\u4e2d\/\t\\n", "new": "\r\n\"\ud83d\ude00"} ,\n\t{"old":"","new":"中文 😀 </arg_value> <tool_call>"}])j";
        std::string spaced = escapes;
        for (std::size_t at; (at = spaced.find(",\\n\\t{")) != std::string::npos;) { spaced.replace(at, 5, ",\n\t"); }
        for (const bool strict : {false, true}) {
            const std::string kind = strict ? "strict edits" : "edits";
            edits_pass(strict, recorded, !strict, kind + ", recorded");
            edits_pass(strict, spaced, !strict, kind + ", escapes");
            edits_pass(strict, "[]", !strict, kind + ", empty");
        }
        // Only a strict tool holds nested keys to their declared order.
        const std::string swapped = "apply_edits<arg_key>path</arg_key><arg_value>p</arg_value><arg_key>edits</arg_key><arg_value>[{\"new\": \"b\", \"old\": \"a\"}]</arg_value>";
        accepts({.tools = {edits_tool(false)}}, call(swapped));
        refuses({.tools = {edits_tool(true)}}, call(swapped));
        const std::vector<std::string> pieces{"\n", "\n\n", "\t", "    ", "\"", "\\", "\\n", "'", "`", "{", "}", "[", "]", ", ", ": ", "\"}, {\"", "\"}]", "func f(", ") error {",
            "return fmt.Errorf(\"x: %w\", err)", "// 注释", "🙂", "</arg_value>", "<arg_key>", "\r\n", "if a < b && c > d", "\x01", "é", "$1", "0"};
        std::mt19937 random(11);
        for (std::size_t round = 0; round < 600; round += testing::stride()) {
            Json list = Json::array();
            for (std::size_t n = 1 + random() % 4; n > 0; --n) {
                Json item;
                for (const char* key : {"old", "new"}) {
                    std::string code;
                    for (std::size_t k = random() % 25; k > 0; --k) { code += pieces[random() % pieces.size()]; }
                    item[key] = code;
                }
                list.push_back(item);
            }
            const auto form = static_cast<Form>(round % 3);
            for (const bool strict : {false, true}) {
                edits_pass(strict, dumped(list, form), !strict && round % 60 == 0, "random edits " + std::to_string(round));
            }
        }

        const auto refused = [&](const Setup& setup, RequestErrorKind kind, const std::string& what) {
            try {
                (void)session(setup);
                check(false, what + " was accepted");
            } catch (const RequestError& error) { check(error.kind() == kind, what + ": " + error.what()); }
        };
        Setup bad                = basic;
        bad.choice.allowed_names = std::vector<std::string>{"nothing"};
        refused(bad, RequestErrorKind::InvalidToolConstraint, "an undeclared choice");
        refused({.tools = {}, .choice = {.mode = ToolChoiceMode::Required}}, RequestErrorKind::InvalidToolConstraint, "required without tools");
        return check.report();
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
