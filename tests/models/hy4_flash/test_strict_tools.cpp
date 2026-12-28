// Strict tools on a made-up tokenizer: what the grammar admits, what the parser then makes of it, and which schemas are
// refused because the tagged format cannot hold them.

#include "models/hy4_flash/frontend/frontend.h"
#include "synthetic_tokenizer.h"
#include "test_support.h"

#include <chrono>

using namespace infernix;
using namespace infernix::models::hy4_flash;

namespace {

using Arguments = std::vector<std::pair<std::string, std::string>>;

// An object schema with one required property `v`; `more` adds to the document.
std::string with(const std::string& v, const std::string& more = "") {
    return R"({"type":"object","properties":{"v":)" + v + R"(},"required":["v"],"additionalProperties":false)" + more + "}";
}

class Suite {
public:
    testing::Checks check;

    void expect(const std::string& what, const std::string& parameters, const Arguments& arguments, bool want) {
        try {
            const bool got = admits(parameters, arguments);
            check(got == want, what + (got ? ": admitted" : ": refused"));
        } catch (const std::exception& error) { check(false, what + ": " + error.what()); }
    }

    // Each text of parameter `v` that must be admitted, with the JSON it must become, and those that must not be.
    void values(const std::string& what, const std::string& schema, const Arguments& good, const std::vector<std::string>& bad) {
        const std::string parameters = with(schema);
        for (const auto& [text, json] : good) {
            expect(what + ", " + text, parameters, {{"v", text}}, true);
            check(written_ == R"({"v":)" + json + "}", what + ", " + text + " became " + written_);
        }
        for (const std::string& text : bad) { expect(what + ", " + text, parameters, {{"v", text}}, false); }
    }

    // Refused before generation, with an error that names the tool, the place and what is wrong.
    void refused(const std::string& what, const std::string& parameters, RequestErrorKind kind, const std::string& says) {
        try {
            (void)session(parameters);
            check(false, what + ": accepted");
        } catch (const RequestError& error) {
            const std::string message = error.what();
            check(error.kind() == kind && error.source() == RequestErrorSource::Tools && error.pointer().starts_with("/0/parameters") &&
                      message.starts_with("tool 'f': ") && message.find(says) != std::string::npos,
                  what + ": " + message + " at " + error.pointer());
        } catch (const std::exception& error) { check(false, what + ", another error: " + error.what()); }
    }

    [[nodiscard]] OutputSession session(const std::string& parameters, ToolChoice choice = {.mode = ToolChoiceMode::Required,
                                                                                           .constraints = ToolConstraintMode::Automatic}) const {
        PromptInput input;
        input.messages.emplace_back().parts.push_back({.text = "x"});
        input.options.enable_thinking = false;
        input.options.tool_jsons      = {R"({"name":"f","strict":true,"parameters":)" + parameters + "}", R"({"name":"other"})"};
        return frontend_.make_output_session(frontend_.prepare(input), {}, {}, {}, {}, choice);
    }

    // Whether the turn's masks admit a call with `arguments`, through to the end token. The call's JSON is in written_.
    [[nodiscard]] bool admits(const std::string& parameters, const Arguments& arguments) {
        written_.clear();
        OutputSession session = this->session(parameters);
        std::string call = "<tool_calls><tool_call>f";
        for (const auto& [name, value] : arguments) {
            call += "<arg_key>" + name + "</arg_key><arg_value>" + value + "</arg_value>";
        }
        std::vector<TokenId> tokens = source_.tokens(call + "</tool_call></tool_calls>");
        tokens.push_back(source_.value.controls.end);
        std::vector<std::uint32_t> mask((source_.value.public_token_count + 31) / 32);
        for (const TokenId& token : tokens) {
            const auto id = static_cast<std::size_t>(token);
            if (session.grammar_masks({}, mask) != 0 || (mask[id / 32] >> (id % 32) & 1U) == 0) { return false; }
            (void)session.preview_model({&token, 1}, 10000, FinishReason::OutputLimit);
            (void)session.commit_preview();
        }
        const std::vector<GeneratedToolCall> calls = session.take_tool_calls();
        if (calls.size() == 1) { written_ = calls[0].arguments_json; }
        return true;
    }

    [[nodiscard]] const std::string& written() const { return written_; }

private:
    std::string written_;
    testing::SyntheticTokenizer source_;
    Frontend frontend_{source_.value, FrontendOptions{.max_context = 1U << 18}}; // a token for each byte
};

} // namespace

int main() {
    try {
        Suite s;
        // Numeric bounds are normalized to allOf, which hides `properties` and `required` behind a reference.
        s.expect("integer", with(R"({"type":"integer"})"), {{"v", "5"}}, true);
        s.expect("a required argument left out", with(R"({"type":"integer"})"), {}, false);
        s.expect("minimum, met", with(R"({"type":"integer","minimum":0})"), {{"v", "5"}}, true);
        s.expect("minimum, broken", with(R"({"type":"integer","minimum":0})"), {{"v", "-5"}}, false);
        s.expect("minimum, a required argument left out", with(R"({"type":"integer","minimum":0})"), {}, false);

        const std::string mode = R"(,"$defs":{"M":{"type":"string","enum":["on","off"]}})";
        s.expect("enum behind a reference, met", with(R"({"$ref":"#/$defs/M"})", mode), {{"v", "on"}}, true);
        s.expect("enum behind a reference, broken", with(R"({"$ref":"#/$defs/M"})", mode), {{"v", "maybe"}}, false);

        // References below a property mean places in the whole document, not in the property.
        const std::string list = R"({"type":"array","items":{"$ref":"#/$defs/M"}})";
        s.expect("items by reference, met", with(list, mode), {{"v", R"(["on","off"])"}}, true);
        s.expect("items by reference, broken", with(list, mode), {{"v", R"(["maybe"])"}}, false);
        const std::string siblings = R"({"type":"object","properties":{"n":{"type":"integer"},"v":{"type":"array","items":)"
                                     R"({"$ref":"#/properties/n"}}},"required":["n","v"],"additionalProperties":false})";
        s.expect("items like another property, met", siblings, {{"n", "1"}, {"v", "[2,3]"}}, true);
        s.expect("items like another property, broken", siblings, {{"n", "1"}, {"v", R"(["2"])"}}, false);
        const std::string tree = R"({"type":"object","properties":{"n":{"type":"integer"},"kids":{"type":"array","items":)"
                                 R"({"$ref":"#"}}},"required":["n"],"additionalProperties":false})";
        s.expect("a tree, met", tree, {{"n", "1"}, {"kids", R"([{"n":2,"kids":[{"n":3}]}])"}}, true);
        s.expect("a tree, broken below", tree, {{"n", "1"}, {"kids", R"([{"n":2,"kids":[{"m":3}]}])"}}, false);
        const std::string inner = R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"array","items":)"
                                  R"({"$ref":"#/properties/v/properties/a"}}},"required":["a","b"],"additionalProperties":false})";
        s.expect("a reference into the same property, met", with(inner), {{"v", R"({"a":1,"b":[2]})"}}, true);
        s.expect("a reference into the same property, broken", with(inner), {{"v", R"({"a":1,"b":["x"]})"}}, false);
        // The word $ref as data or as a name is not a reference.
        s.expect("$ref in a constant", with(R"({"type":"object","const":{"$ref":"#/x"}})"), {{"v", R"({"$ref":"#/x"})"}}, true);
        s.expect("$ref in a constant beside a reference",
                 with(R"({"type":"object","properties":{"c":{"const":{"$ref":"#/x"}},"enum":{"$ref":"#/$defs/M"}},)"
                      R"("required":["c","enum"],"additionalProperties":false})", mode),
                 {{"v", R"({"c":{"$ref":"#/x"},"enum":"on"})"}}, true);

        // The whole parameter list behind a reference: the parser must read the types there too.
        const std::string behind = R"({"$ref":"#/$defs/P","$defs":{"P":{"type":"object","properties":{"n":{"type":"integer"}},)"
                                   R"("required":["n"],"additionalProperties":false}}})";
        s.expect("a list by reference, the required argument left out", behind, {}, false);
        s.expect("a list by reference, broken", behind, {{"n", "oops"}}, false);
        s.expect("a list by reference, met", behind, {{"n", "123"}}, true);
        s.check(s.written() == R"({"n":123})", "a list by reference: " + s.written());

        // Strings are raw text, whose closing marker is a token: all of a string's rules hold.
        s.values("minLength", R"({"type":"string","minLength":3})", {{"abc", R"("abc")"}, {"añb!", R"("añb!")"}}, {"", "ab", "ñ!"});
        s.values("maxLength", R"({"type":"string","maxLength":3})", {{"", R"("")"}, {"abc", R"("abc")"}}, {"abcd"});
        s.values("pattern", R"({"type":"string","pattern":"^[a-z]+-[0-9]$"})", {{"ab-1", R"("ab-1")"}}, {"ab", "ab-12", "x ab-1"});
        s.values("a pattern anywhere", R"({"type":"string","pattern":"[0-9]"})", {{"a1b", R"("a1b")"}}, {"ab"});
        s.values("a pattern and a length", R"({"type":"string","pattern":"^a*$","minLength":2,"maxLength":3})", {{"aa", R"("aa")"}}, {"a", "aaaa", "ab"});
        s.values("two patterns", R"({"allOf":[{"type":"string","pattern":"^a"},{"type":"string","pattern":"z$"}]})", {{"abz", R"("abz")"}}, {"ab", "bz"});
        s.values("an enum with the empty string", R"({"type":"string","enum":["","yes"]})", {{"", R"("")"}, {"yes", R"("yes")"}}, {"no"});
        s.values("a string whatever it spells", R"({"type":"string","description":"free"})", {{"5", R"("5")"}, {"null", R"("null")"}, {" \"x\" ", R"(" \"x\" ")"}}, {});
        // Without any rule a value has no type that would tell text from JSON: it is a string, which is always valid.
        s.values("anything", R"({"description":"any"})", {{"5", R"("5")"}, {"x", R"("x")"}}, {});

        // What clients write for an optional field, and other mixtures that the text itself tells apart.
        s.values("a nullable string", R"({"type":["string","null"]})", {{"null", "null"}, {"nul", R"("nul")"}}, {});
        s.values("a nullable string by anyOf", R"({"anyOf":[{"type":"string","pattern":"^x"},{"type":"null"}]})", {{"null", "null"}, {"xy", R"("xy")"}}, {"y"});
        s.values("a nullable enum", R"({"type":["string","null"],"enum":["on","off",null]})", {{"null", "null"}, {"on", R"("on")"}}, {"maybe"});
        s.values("a nullable integer", R"({"type":["integer","null"]})", {{"null", "null"}, {"7", "7"}}, {"x", "7.5"});
        s.values("a mixed enum", R"({"enum":["foo",1,true]})", {{"foo", R"("foo")"}, {"1", "1"}, {"true", "true"}}, {"bar", "2", "false"});
        s.values("a string or a number", R"({"type":["string","number"]})", {{"abc", R"("abc")"}, {"1.5", "1.5"}, {"[1]", R"("[1]")"}}, {});
        s.values("a long string or an integer", R"({"anyOf":[{"type":"string","minLength":5},{"type":"integer"}]})", {{"abcde", R"("abcde")"}, {"12", "12"}}, {"abc", "1.5"});
        s.values("a word or a list", R"({"anyOf":[{"enum":["all"]},{"type":"array","items":{"type":"integer"}}]})", {{"all", R"("all")"}, {"[1,2]", "[1,2]"}}, {"none", R"(["x"])"});

        s.values("a byte order mark before a number", R"({"type":["string","integer"]})", {{"\xEF\xBB\xBF" "123", "\"\xEF\xBB\xBF" "123\""}}, {});
        s.values("a NUL after a number", R"({"type":["string","integer"]})", {{std::string("12\0zz", 5), R"("12\u0000zz")"}}, {});

        // Numbers a double does not hold are JSON, but no reader of the call could take them.
        s.values("a number", R"({"type":"number"})", {{"1.5", "1.5"}, {"-0.25", "-0.25"}, {"20", "20"}, {"1e5", "1e5"}}, {"1e999", "x", "01"});
        s.values("a number in a list", R"({"type":"array","items":{"type":"number"}})", {{"[1.5, 2]", "[1.5, 2]"}}, {"[1e999]"});
        s.values("an integer", R"({"type":"integer"})", {{"9223372036854775807", "9223372036854775807"}, {"-5", "-5"}}, {"9223372036854775808", "1.5"});
        s.values("a bounded number", R"({"type":"number","minimum":0})", {{"0.5", "0.5"}}, {"-1", "1e999"});

        s.values("a nullable number", R"({"type":["number","null"]})", {{"1.5", "1.5"}, {"null", "null"}}, {"1e999", "x"});
        s.values("a nullable integer of 64 bits", R"({"type":["integer","null"]})", {{"-9223372036854775808", "-9223372036854775808"}}, {"9223372036854775808"});
        s.values("an integer or a number", R"({"type":["integer","number"]})", {{"7", "7"}, {"7.5", "7.5"}}, {"1e999", "null"});
        s.values("a number or a list of strings", R"({"type":["number","integer","array"],"items":{"type":"string"}})", {{"7.5", "7.5"}, {R"(["a"])", R"(["a"])"}}, {"1e999", "[1]"});
        s.values("a nullable number in an object", R"({"type":"object","properties":{"n":{"type":["number","null"]}},"required":["n"],"additionalProperties":false})",
                 {{R"({"n":2.5})", R"({"n":2.5})"}, {R"({"n":null})", R"({"n":null})"}}, {R"({"n":1e999})"});
        // What a reference names stays in its place.
        s.values("a reference into a list of types", R"({"type":["object","number"],"properties":{"a":{"type":["integer","null"]},"b":{"$ref":"#/properties/v/properties/a"}}})",
                 {{R"({"a":1,"b":null})", R"({"a":1,"b":null})"}, {"2.5", "2.5"}}, {R"({"a":1,"b":9223372036854775808})", R"({"b":"x"})", "1e999"});
        s.values("oneOf", R"({"oneOf":[{"type":"integer"},{"type":"null"},{"type":"array"}]})", {{"5", "5"}, {"null", "null"}, {"[1]", "[1]"}}, {"9223372036854775808", "1.5"});
        s.values("a reference into oneOf", R"({"type":"array","prefixItems":[{"oneOf":[{"type":"integer"},{"type":"string"}]},{"$ref":"#/properties/v/prefixItems/0/oneOf/0"}],"items":false})",
                 {{R"(["a",5])", R"(["a",5])"}}, {R"(["a","b"])", "[1.5,5]", "[5,9223372036854775808]"});

        const std::string never = R"({"type":"object","properties":{"n":{"type":"integer"},"v":false},"required":["n"]})";
        s.expect("an optional parameter without a value, left out", never, {{"n", "1"}}, true);
        s.expect("an optional parameter without a value, given", never, {{"n", "1"}, {"v", "a"}}, false);

        const auto tool = RequestErrorKind::InvalidToolConstraint;
        s.refused("a required parameter without a value", with("false"), RequestErrorKind::UnsatisfiableJsonSchema, "'v'");
        s.refused("lengths that exclude each other", with(R"({"type":"string","minLength":3,"maxLength":2})"), RequestErrorKind::UnsatisfiableJsonSchema, "'v'");
        for (const char* none : {"false", "true", "null", "[]", "\"x\""}) { s.refused(std::string("parameters that are ") + none, none, tool, "must be a JSON object"); }
        s.refused("alternatives at the root", R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"anyOf":[{"required":["a"]},{"required":["b"]}]})",
                  tool, "one declared parameter list");
        s.refused("a constant at the root", R"({"type":"object","properties":{"a":{"type":"integer"}},"const":{"a":1}})", tool, "one declared parameter list");
        s.refused("the string null beside null", with(R"({"enum":["null",null]})"), tool, "cannot be told");
        s.refused("a string that spells a number beside numbers", with(R"({"anyOf":[{"enum":["5"]},{"type":"integer"}]})"), tool, "cannot be told");
        s.refused("a free string beside a restricted list", with(R"({"anyOf":[{"type":"string"},{"type":"array","items":{"type":"string"}}]})"), tool, "cannot tell them apart");
        s.refused("a oneOf of overlapping strings", with(R"({"oneOf":[{"type":"string","minLength":2},{"type":"string","maxLength":4}]})"), tool, "use anyOf");
        s.refused("a oneOf of overlapping numbers", with(R"({"type":"array","items":{"oneOf":[{"type":"integer"},{"type":"number"}]}})"), RequestErrorKind::UnsupportedJsonSchema, "oneOf");
        // As for Qwen (docs/serving.md): an assertion the schema reader does not know is named, not dropped.
        s.refused("a format", with(R"({"type":"string","format":"date"})"), RequestErrorKind::UnsupportedJsonSchema, "format");
        s.refused("a bound no double holds", with(R"({"type":"integer","maximum":123456789012345678901})"), RequestErrorKind::UnsupportedJsonSchema, "numeric schema value");
        // Compiling a long list takes seconds, during which the request waits.
        const auto words = [](int count) {
            std::string out;
            for (int i = 0; i < count; ++i) { out += (i == 0 ? "\"w" : ",\"w") + std::to_string(i) + "\""; }
            return R"({"type":"string","enum":[)" + out + "]}";
        };
        s.values("4096 words", words(4096), {{"w4095", R"("w4095")"}}, {"w4096"});
        s.refused("4097 words", with(words(4097)), tool, "4097 enum values");
        s.refused("4097 words in a list", with(R"({"type":"array","items":)" + words(4097) + "}"), tool, "4097 enum values");
        std::string either = R"({"type":"integer"})";
        for (int depth = 0; depth < 12; ++depth) { either = R"({"anyOf":[)" + either + "," + either + "]}"; }
        s.refused("8190 alternatives", with(either), tool, "8190 enum values and alternatives");
        s.values("a property called enum", R"({"type":"object","properties":{"enum":{"type":"integer"}},"required":["enum"],"additionalProperties":false})",
                 {{R"({"enum":1})", R"({"enum":1})"}}, {R"({"enum":"a"})"});
        // The range of a number is compiled once, however many parameters and alternatives have it.
        const auto began = std::chrono::steady_clock::now();
        either = R"({"type":"integer"})";
        for (int depth = 0; depth < 11; ++depth) { either = R"({"anyOf":[)" + either + "," + either + "]}"; }
        s.values("2048 times an integer", either, {{"5", "5"}}, {"x", "9223372036854775808"});
        std::string many = R"({"type":"object","properties":{"v":{"type":"integer"})";
        for (int i = 0; i < 2000; ++i) { many += R"(,"p)" + std::to_string(i) + R"(":{"type":"integer"})"; }
        s.expect("2001 integers", many + R"(},"required":["v"]})", {{"v", "5"}, {"p1999", "6"}}, true);
        s.check(std::chrono::steady_clock::now() - began < std::chrono::seconds(4), "many integers are compiled quickly");
        many = R"({"type":"object","properties":{"v":{"type":"integer"})";
        for (int i = 0; i < 2000; ++i) {
            const char* types[] = {R"(["integer","null"])", R"(["number","null"])", R"(["array","number"])", R"(["object","integer"])"};
            many += R"(,"p)" + std::to_string(i) + R"(":{"type":)" + types[i % 4] + R"(,"description":"no. )" + std::to_string(i) + R"("})";
        }
        const std::string nested = many + R"(},"required":["v"]})";
        const auto list_start   = std::chrono::steady_clock::now();
        s.expect("2000 lists of types", nested, {{"v", "5"}, {"p1998", "1.5"}, {"p1999", "{}"}}, true);
        s.expect("2000 lists of types in an object", with(nested), {{"v", R"({"v":5,"p1998":1.5})"}}, true);
        s.check(std::chrono::steady_clock::now() - list_start < std::chrono::seconds(4), "many lists of types are compiled quickly");
        // A tool the model may not call is not asked to be enforceable.
        (void)s.session(with(R"({"enum":["null",null]})"), {.mode = ToolChoiceMode::Required, .allowed_names = std::vector<std::string>{"other"}});
        (void)s.session(with(R"({"enum":["null",null]})"), {.mode = ToolChoiceMode::None});

        // A schema that refers to itself three times: each definition is read once, not once per path to it.
        PromptOptions options;
        options.tool_jsons = {R"({"name":"f","parameters":{"type":"object","properties":{"v":{"$ref":"#/$defs/T"}},)"
                              R"("$defs":{"T":{"anyOf":[{"$ref":"#/$defs/T"},{"$ref":"#/$defs/T"},{"$ref":"#/$defs/T"}]}}}})"};
        const auto start = std::chrono::steady_clock::now();
        (void)parse_declared_tools(options);
        s.check(std::chrono::steady_clock::now() - start < std::chrono::seconds(1), "a recursive schema is read quickly");
        return s.check.report();
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
