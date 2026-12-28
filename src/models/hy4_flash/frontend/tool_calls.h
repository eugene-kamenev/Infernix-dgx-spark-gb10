#pragma once

// Hy4.1's tool calls as the model writes them:
//
//   <tool_calls><tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>...</tool_calls>
//
// Every marker is a token of its own, so the parser works on token ids; text that merely spells a
// marker is text. String values are raw text, other values JSON.
//
// The model sometimes writes its own markers inside a code argument (tencent/Hy4.1-flash discussion
// 11: `</arg_key><arg_value>` in the middle of JavaScript). Rules for a value that is open:
//   </arg_value>  ends it only when <arg_key> or </tool_call> follows (whitespace aside);
//   </tool_call>  followed by <tool_call>, </tool_calls> or the end of the turn breaks the call
//                 (its value never closed); the call is not published;
//   any other marker, and those two when something else follows, stays in the value verbatim.
// A marker kept in a value is counted (ToolCallParseDiagnostics::native_markers_in_arguments) and
// left exactly as written: nothing is removed or repaired, so the caller can see and refuse it.
//
// A call that cannot be read is never published. Its whole text goes to the content instead, with
// the reason in the diagnostics.

#include "infernix/types.h"
#include "models/hy4_flash/frontend/resources.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace infernix::models::hy4_flash {

// The JSON types a parameter's schema admits; empty when the schema does not say.
struct ParameterType {
    enum Bit : std::uint8_t {
        Null    = 1U << 0U,
        Boolean = 1U << 1U,
        Integer = 1U << 2U,
        Number  = 1U << 3U,
        String  = 1U << 4U,
        Object  = 1U << 5U,
        Array   = 1U << 6U,
        Any     = 0x7f,
    };
    std::uint8_t bits = 0;

    // Raw text: a plain string, or a parameter without a declared type.
    [[nodiscard]] bool text_only() const noexcept { return bits == 0 || bits == String; }
};

struct StrictParameters; // strict_tools.h

struct DeclaredTool {
    std::string name;
    std::string parameters = "{}"; // the parameter schema's JSON text
    bool strict            = false;
    std::size_t declaration_index = 0; // among listed declarations, then deferred ones
    std::unordered_map<std::string, ParameterType> types;
    ParameterType other;               // parameters the schema does not name
    std::vector<std::string> required;
    std::shared_ptr<const StrictParameters> strict_parameters; // set by prepare_strict_tools(), as are the two above then
};

struct DeclaredTools {
    std::vector<DeclaredTool> tools;
    bool open = false; // undeclared names are calls too

    [[nodiscard]] const DeclaredTool* find(std::string_view name) const noexcept;
};

// Null when the request declares no tools. Throws std::invalid_argument on a malformed declaration.
[[nodiscard]] std::shared_ptr<const DeclaredTools> parse_declared_tools(const PromptOptions& options);

// One argument's JSON text from the text the model wrote. JSON values keep their spelling, so
// numbers lose no digits. `mismatch` is set when the value has none of the declared types; it is
// then passed on as the JSON it is, or as a string.
[[nodiscard]] std::string argument_json(std::string_view raw, ParameterType type, bool& mismatch);

// The turn's tool-call region, fed one token at a time. Copyable: the session previews on a copy.
class ToolCallParser {
public:
    struct Output {
        std::string content; // markup returned as text
        std::vector<ToolCallDelta> deltas;
    };

    // True while the parser owns the tokens; false: the turn is in its content.
    [[nodiscard]] bool active() const noexcept { return state_ != State::Content; }
    // Inside a call, whose text includes every marker as written.
    [[nodiscard]] bool in_call() const noexcept { return state_ != State::Content && state_ != State::Region; }
    // Whether `token` opens calls from the content.
    [[nodiscard]] static bool opens(const ControlTokens& c, TokenId token) noexcept {
        return token == c.begin_calls || token == c.begin_call;
    }

    // `marker`: the token is one of the vocabulary's added tokens. `bytes`: its spelling.
    void feed(const ControlTokens& c, const DeclaredTools& tools, TokenId token, bool marker,
              std::string_view bytes, Output& out);
    // The turn ended. `truncated`: by a limit or a cancel, not by the model.
    void finish(bool truncated, Output& out);

    [[nodiscard]] const std::vector<GeneratedToolCall>& calls() const noexcept { return calls_; }
    [[nodiscard]] std::vector<GeneratedToolCall> take_calls() noexcept { return std::move(calls_); }
    [[nodiscard]] const ToolCallParseDiagnostics& diagnostics() const noexcept { return diagnostics_; }

private:
    enum class State : std::uint8_t {
        Content,    // outside
        Region,     // between calls
        Name,       // after <tool_call>
        Arguments,  // after the name or a closed value
        Key,        // after <arg_key>
        AwaitValue, // after </arg_key>
        Value,      // after <arg_value>
        Refused,    // inside a call that is returned as text
        Broken,     // a streamed call broke: no further call can be published
    };
    // The marker met in an open value whose meaning the next token decides.
    enum class Held : std::uint8_t { None, ValueEnd, CallEnd };

    State state_ = State::Content;
    Held held_   = Held::None;
    bool explicit_region_ = false; // opened by <tool_calls>
    bool named_           = false; // the open call's first delta is out
    std::string space_;            // whitespace whose place (structure or content) is not known yet
    std::string held_text_;        // the held marker and the whitespace after it
    std::string raw_;              // the open call as written
    std::string text_;             // the open name, key or buffered value
    std::string pending_utf8_;     // a streamed value's incomplete character
    std::string name_;
    std::string key_;
    std::string arguments_;
    ParameterType type_;
    const DeclaredTool* tool_ = nullptr; // owned by the session's DeclaredTools
    std::unordered_set<std::string> keys_;
    std::uint32_t markers_    = 0; // of the open call; counted when it is published
    std::uint32_t mismatches_ = 0;
    std::vector<GeneratedToolCall> calls_;
    ToolCallParseDiagnostics diagnostics_;

    void open_call(std::string_view bytes);
    void arguments(std::string text, Output& out);
    void begin_value(Output& out);
    void value_text(std::string_view bytes, Output& out);
    void end_value(Output& out);
    void end_call(Output& out);
    [[nodiscard]] bool take_name(const DeclaredTools& tools, Output& out);
    void refuse(ToolCallParseFallbackReason reason, Output& out);
    void outside_text(std::string_view bytes, Output& out);
};

} // namespace infernix::models::hy4_flash
