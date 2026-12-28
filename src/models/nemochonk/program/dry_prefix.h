#pragma once

// Extracts recent prior assistant reasoning and prose tokens from a Mistral V15 prompt
// (excluding system, tools, model settings, user, [TOOL_RESULTS], and [TOOL_CALLS] spans) so
// DRY penalizes verbatim cross-turn copying of previous assistant reasoning/commentary without
// penalizing legitimate code quotes from tool outputs or repeated file paths in tool arguments.

#include "infernix/types.h"
#include "models/nemochonk/frontend/resources.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::nemochonk {

[[nodiscard]] inline std::vector<TokenId> extract_assistant_dry_prefix(
    std::span<const TokenId> prompt, const ControlTokens& ctl, std::size_t max_tokens) {
    if (max_tokens == 0U || prompt.empty() || ctl.end_inst < 0 || ctl.eos < 0) { return {}; }
    enum class Span : std::uint8_t {
        None,
        System,
        Tools,
        Settings,
        User,
        ToolResult,
        Assistant,
        AssistantToolCall,
    };
    std::vector<TokenId> out;
    out.reserve(std::min<std::size_t>(prompt.size(), max_tokens));
    Span span             = Span::None;
    bool turn_has_tokens  = false;
    const TokenId breaker = ctl.eos;
    const auto close_turn = [&]() {
        if (turn_has_tokens && !out.empty() && out.back() != breaker) { out.push_back(breaker); }
        turn_has_tokens = false;
    };
    const auto is_ctl = [](TokenId tok, TokenId control) noexcept {
        return control >= 0 && tok == control;
    };
    for (const TokenId tok : prompt) {
        if (is_ctl(tok, ctl.begin_system)) {
            close_turn();
            span = Span::System;
            continue;
        }
        if (is_ctl(tok, ctl.end_system) && span == Span::System) {
            span = Span::None;
            continue;
        }
        if (is_ctl(tok, ctl.begin_tools)) {
            close_turn();
            span = Span::Tools;
            continue;
        }
        if (is_ctl(tok, ctl.end_tools) && span == Span::Tools) {
            span = Span::None;
            continue;
        }
        if (is_ctl(tok, ctl.begin_model_settings)) {
            close_turn();
            span = Span::Settings;
            continue;
        }
        if (is_ctl(tok, ctl.end_model_settings) && span == Span::Settings) {
            span = Span::None;
            continue;
        }
        if (is_ctl(tok, ctl.begin_inst)) {
            close_turn();
            span = Span::User;
            continue;
        }
        if (is_ctl(tok, ctl.end_inst) && span == Span::User) {
            span            = Span::Assistant;
            turn_has_tokens = false;
            continue;
        }
        if (is_ctl(tok, ctl.begin_tool_results)) {
            close_turn();
            span = Span::ToolResult;
            continue;
        }
        if (is_ctl(tok, ctl.end_tool_results) && span == Span::ToolResult) {
            span            = Span::Assistant;
            turn_has_tokens = false;
            continue;
        }
        if (span == Span::Assistant) {
            if (is_ctl(tok, ctl.tool_calls)) {
                close_turn();
                span = Span::AssistantToolCall;
            } else if (is_ctl(tok, ctl.eos)) {
                close_turn();
                span = Span::None;
            } else {
                out.push_back(tok);
                turn_has_tokens = true;
            }
        } else if (span == Span::AssistantToolCall) {
            if (is_ctl(tok, ctl.eos)) { span = Span::None; }
        }
    }
    const bool open_assistant = (span == Span::Assistant && turn_has_tokens);
    if (!out.empty() && !open_assistant && out.back() != breaker) { out.push_back(breaker); }
    if (out.size() > max_tokens) {
        out.erase(out.begin(), out.end() - static_cast<std::ptrdiff_t>(max_tokens));
    }
    return out;
}

} // namespace infernix::models::nemochonk
