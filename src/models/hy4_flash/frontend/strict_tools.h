#pragma once

// What a strict tool's parameters admit, read once from its normalized schema (text/json_schema.h): the grammar
// (constraints.h) and the parser (tool_calls.h) both take it from here, so what one admits the other reads the same way.
//
// A parameter's value is the text between <arg_value> and </arg_value>: a string as it is, anything else as JSON. The
// closing marker is a token of its own, so a pattern or a length is checked against the whole text. What such text
// cannot tell apart is refused: a string that would be read as another value the schema admits, or free strings
// beside JSON the schema restricts, whose bad values would be read as strings or the other way round.

#include "infernix/types.h"
#include "models/hy4_flash/frontend/tool_calls.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace infernix::models::hy4_flash {

struct StrictStrings {
    std::vector<std::string> patterns; // all of them hold
    std::int32_t least = 0;            // characters
    std::int32_t most  = -1;           // -1: no limit

    [[nodiscard]] bool any() const noexcept { return patterns.empty() && least == 0 && most < 0; }
};

// The value's text is one of `literals`, or meets one of `strings`, or is JSON of one of `schemas`.
struct StrictParameter {
    std::string name;
    bool required = false;
    std::vector<std::string> literals;
    std::vector<StrictStrings> strings;
    std::vector<std::string> schemas; // each a complete JSON Schema document
};

struct StrictParameters {
    std::vector<StrictParameter> list; // in declaration order, without those no value satisfies
};

// `declared` with the strict tools `choice` lets the model call prepared: their `strict_parameters` set, and their
// `types` and `required` taken from the same reading. Throws RequestError (source Tools) naming the tool and the
// place in its schema when the format cannot hold the schema.
[[nodiscard]] std::shared_ptr<const DeclaredTools> prepare_strict_tools(std::shared_ptr<const DeclaredTools> declared,
                                                                        const ToolChoice& choice);

} // namespace infernix::models::hy4_flash
