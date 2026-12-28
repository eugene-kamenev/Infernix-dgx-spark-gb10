#pragma once

// JSON as the official chat template prints it: Python's `json.dumps(json.loads(text),
// ensure_ascii=False)`. Numbers keep Python's value: integers of any size exactly, floats as
// `repr` spells them; a repeated key keeps its first position and last value, as a dict does.

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::models::hy4_flash::frontend {

struct PythonJson {
    enum class Kind { Null, Boolean, Integer, Float, String, Array, Object };
    Kind kind = Kind::Null;
    bool boolean = false;
    std::string text; // a string's value, or a number as Python prints it
    std::vector<PythonJson> items;
    std::vector<std::pair<std::string, PythonJson>> members;

    [[nodiscard]] bool is_object() const noexcept { return kind == Kind::Object; }
    [[nodiscard]] bool is_string() const noexcept { return kind == Kind::String; }
    // The member's value, or null when absent (or not an object).
    [[nodiscard]] const PythonJson* find(std::string_view key) const noexcept;
    // Python truthiness.
    [[nodiscard]] bool truthy() const noexcept;
    void dump(std::string& out) const;
};

// Throws std::invalid_argument on malformed text or nesting deeper than 512.
[[nodiscard]] PythonJson parse_python_json(std::string_view text);

} // namespace infernix::models::hy4_flash::frontend
