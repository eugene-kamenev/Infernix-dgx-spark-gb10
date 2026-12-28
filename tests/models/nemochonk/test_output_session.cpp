// NemoChonk output session: the reasoning/content channels ([THINK]...[/THINK]), the EOS and
// stop-string finishes, the thinking budget's injected [/THINK] control, and the Mistral
// tool-call extraction ([TOOL_CALLS]name[ARGS]{json}) over the real Tekken resources.
//
//   INFERNIX_TEST_NEMOCHONK_TOKENIZER_DIR  a directory holding tokenizer.json,
//                                          tokenizer_config.json and generation_config.json
//
// Skips (77) without the directory.

#include "models/nemochonk/frontend/output_session.h"
#include "text/unicode.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::models::nemochonk;

namespace {

std::string read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path.string());
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

std::vector<TokenId> encode_text(const text::Tokenizer& tokenizer, std::string_view value) {
    return tokenizer.encode(value, {.parse_added_tokens = false});
}

void append(std::vector<TokenId>& target, const std::vector<TokenId>& source) {
    target.insert(target.end(), source.begin(), source.end());
}

std::string channel_text(const PublishedOutput& output, OutputChannel channel) {
    std::string out;
    for (const OutputDelta& delta : output) {
        if (delta.channel == channel) out += delta.text;
    }
    return out;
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
        FrontendResources resources;
        const std::string tokenizer_json   = read_file(root / "tokenizer.json");
        const std::string tokenizer_config = read_file(root / "tokenizer_config.json");
        const std::string generation       = read_file(root / "generation_config.json");
        resources.tokenizer_json         = tokenizer_json;
        resources.tokenizer_config_json  = tokenizer_config;
        resources.generation_config_json = generation;
        Config config;
        config.text.vocab_size = 262144;
        parse_resources(resources, config);
        const ControlTokens& ids = resources.controls;
        const text::Tokenizer& tokenizer = *resources.tokenizer;

        const auto settings_for = [&]() {
            OutputSession::Settings settings;
            settings.tokenizer = resources.tokenizer;
            settings.controls  = ids;
            settings.policy.include_model_defaults = true;
            settings.policy.token_ids = {ids.eos};
            settings.thinking_control =
                std::make_shared<std::vector<TokenId>>(std::vector<TokenId>{ids.end_think});
            settings.opens_reasoning = false;
            return settings;
        };
        int failures = 0;
        const auto check = [&](bool ok, const char* what) {
            if (!ok) {
                std::fprintf(stderr, "FAIL: %s\n", what);
                ++failures;
            }
        };

        // Content, then [THINK] ... [/THINK] reasoning, then content, then EOS.
        {
            OutputSession session(settings_for());
            std::vector<TokenId> tokens = encode_text(tokenizer, "Hello");
            tokens.push_back(ids.begin_think);
            append(tokens, encode_text(tokenizer, " think "));
            tokens.push_back(ids.end_think);
            append(tokens, encode_text(tokenizer, "answer"));
            tokens.push_back(ids.eos);
            const runtime::OutputDecision decision =
                session.preview_model(tokens, 1000, FinishReason::OutputLimit);
            check(decision.finish_reason == FinishReason::StopToken &&
                      decision.accepted_tokens == tokens.size(),
                  "the EOS does not finish the turn");
            const PublishedOutput output = session.commit_preview();
            check(channel_text(output, OutputChannel::Content) == "Helloanswer",
                  "the content deltas differ");
            check(channel_text(output, OutputChannel::Reasoning) == " think ",
                  "the reasoning deltas differ");
            check(session.reasoning_tokens() > 0, "the reasoning tokens are not counted");
        }
        // Raw exact-token requests can disable the model's default stops, including EOS. Explicit
        // stop IDs still stop because stop_token() is checked independently of this flag.
        {
            auto settings = settings_for();
            settings.policy.include_model_defaults = false;
            settings.policy.token_ids.clear();
            settings.output.raw                     = true;
            settings.output.preserve_special_tokens = true;
            OutputSession session(std::move(settings));
            std::vector<TokenId> tokens{ids.eos};
            append(tokens, encode_text(tokenizer, "after"));
            const runtime::OutputDecision decision = session.preview_model(
                tokens, static_cast<std::uint32_t>(tokens.size()), FinishReason::OutputLimit);
            check(decision.finish_reason == FinishReason::OutputLimit &&
                      decision.accepted_tokens == tokens.size(),
                  "EOS bypassed the caller's disabled model-default stop policy");
        }
        // No EOS: the output budget ends the turn and flushes the held text.
        {
            OutputSession session(settings_for());
            const std::vector<TokenId> tokens = encode_text(tokenizer, "abc");
            const runtime::OutputDecision decision =
                session.preview_model(tokens, static_cast<std::uint32_t>(tokens.size()), FinishReason::OutputLimit);
            check(decision.finish_reason == FinishReason::OutputLimit, "the budget does not finish the turn");
            const PublishedOutput output = session.commit_preview();
            check(channel_text(output, OutputChannel::Content) == "abc", "the flushed content differs");
        }
        // A stop string ends the content at the match, before the rest of the token stream.
        {
            OutputSession::Settings settings = settings_for();
            settings.policy.strings.push_back(StopString{.text = "END", .channel = OutputChannel::Content});
            OutputSession session(std::move(settings));
            std::vector<TokenId> tokens = encode_text(tokenizer, "abc");
            append(tokens, encode_text(tokenizer, "END"));
            append(tokens, encode_text(tokenizer, "def"));
            const runtime::OutputDecision decision = session.preview_model(tokens, 1000, FinishReason::OutputLimit);
            check(decision.finish_reason == FinishReason::StopString, "the stop string does not finish the turn");
            check(session.matched_stop_string().has_value() && *session.matched_stop_string() == "END",
                  "the matched stop string differs");
            const PublishedOutput output = session.commit_preview();
            check(channel_text(output, OutputChannel::Content) == "abc", "the content before the stop differs");
        }
        // The thinking budget stops the model-origin reasoning at two tokens and injects [/THINK].
        {
            OutputSession::Settings settings = settings_for();
            settings.thinking.budget = 2;
            OutputSession session(std::move(settings));
            std::vector<TokenId> reasoning;
            reasoning.push_back(ids.begin_think);
            append(reasoning, encode_text(tokenizer, "a b"));
            const std::uint32_t reasoning_count = static_cast<std::uint32_t>(reasoning.size());
            const runtime::OutputDecision decision =
                session.preview_model(reasoning, 1000, FinishReason::OutputLimit);
            check(decision.continuation == runtime::ContinuationAction::ApplyTargetControl,
                  "the budget does not request the thinking control");
            const PublishedOutput output = session.commit_preview();
            check(channel_text(output, OutputChannel::Reasoning) == "a b", "the reasoning deltas differ");
            const std::span<const TokenId> control = session.pending_control_tokens();
            check(control.size() == 1 && control.front() == ids.end_think, "the pending control differs");
            const runtime::OutputDecision applied = session.preview_control(control, 1000 - reasoning_count);
            check(applied.accepted_tokens == 1, "the control preview differs");
            (void)session.commit_preview();
            const std::vector<TokenId> answer = encode_text(tokenizer, "answer");
            const runtime::OutputDecision next = session.preview_model(answer, 1000, FinishReason::OutputLimit);
            check(next.finish_reason == FinishReason::None, "the answer after the budget does not continue");
            const PublishedOutput answer_output = session.commit_preview();
            check(channel_text(answer_output, OutputChannel::Content) == "answer",
                  "the answer after the budget differs");
            check(channel_text(answer_output, OutputChannel::Reasoning).empty(), "reasoning leaked into the answer");
        }
        // Two parallel Mistral tool calls after content.
        {
            OutputSession session(settings_for());
            std::vector<TokenId> tokens = encode_text(tokenizer, "Do ");
            tokens.push_back(ids.tool_calls);
            append(tokens, encode_text(tokenizer, "f"));
            tokens.push_back(ids.args);
            append(tokens, encode_text(tokenizer, "{\"x\": 1}"));
            tokens.push_back(ids.tool_calls);
            append(tokens, encode_text(tokenizer, "g"));
            tokens.push_back(ids.args);
            append(tokens, encode_text(tokenizer, "{\"s\": \"a}b\"}"));
            tokens.push_back(ids.eos);
            const runtime::OutputDecision decision = session.preview_model(tokens, 1000, FinishReason::OutputLimit);
            check(decision.finish_reason == FinishReason::StopToken, "the tool-call turn does not finish");
            const PublishedOutput output = session.commit_preview();
            check(channel_text(output, OutputChannel::Content) == "Do ", "the content before the calls differs");
            const std::vector<GeneratedToolCall> calls = session.take_tool_calls();
            check(calls.size() == 2, "the tool-call count differs");
            if (calls.size() == 2) {
                check(calls[0].name == "f" && calls[0].arguments_json == "{\"x\": 1}", "the first call differs");
                check(calls[1].name == "g" && calls[1].arguments_json == "{\"s\": \"a}b\"}",
                      "the second call (with a brace in a string) differs");
            }
            check(session.has_tool_calls() == false, "take_tool_calls did not empty the calls");
            const ToolCallParseDiagnostics diagnostics = session.tool_call_parse_diagnostics();
            check(diagnostics.marker_seen && diagnostics.fallback_reason == ToolCallParseFallbackReason::None &&
                      diagnostics.structured_call_count == 2,
                  "the tool-call diagnostics differ");
        }
        // [TOOL_CALLS] straight out of reasoning ends the reasoning implicitly.
        {
            OutputSession session(settings_for());
            std::vector<TokenId> tokens;
            tokens.push_back(ids.begin_think);
            append(tokens, encode_text(tokenizer, "t"));
            tokens.push_back(ids.tool_calls);
            append(tokens, encode_text(tokenizer, "f"));
            tokens.push_back(ids.args);
            append(tokens, encode_text(tokenizer, "{}"));
            tokens.push_back(ids.eos);
            const runtime::OutputDecision decision = session.preview_model(tokens, 1000, FinishReason::OutputLimit);
            check(decision.finish_reason == FinishReason::StopToken, "the reasoning tool-call turn does not finish");
            const PublishedOutput output = session.commit_preview();
            check(channel_text(output, OutputChannel::Reasoning) == "t", "the reasoning before the call differs");
            const std::vector<GeneratedToolCall> calls = session.take_tool_calls();
            check(calls.size() == 1 && calls[0].name == "f" && calls[0].arguments_json == "{}",
                  "the reasoning tool call differs");
        }
        // A malformed tool-call block is reported, not silently accepted.
        {
            OutputSession session(settings_for());
            std::vector<TokenId> tokens;
            tokens.push_back(ids.tool_calls);
            append(tokens, encode_text(tokenizer, "f"));
            tokens.push_back(ids.args);
            append(tokens, encode_text(tokenizer, "{bad"));
            tokens.push_back(ids.eos);
            const runtime::OutputDecision decision = session.preview_model(tokens, 1000, FinishReason::OutputLimit);
            check(decision.finish_reason == FinishReason::StopToken, "the malformed tool-call turn does not finish");
            (void)session.commit_preview();
            check(session.take_tool_calls().empty(), "a malformed tool call was accepted");
            check(session.tool_call_parse_diagnostics().fallback_reason ==
                      ToolCallParseFallbackReason::MalformedStructure,
                  "the malformed block is not reported");
        }
        // Multi-token UTF-8 characters (e.g. superscripts like ᵉ and 4-byte emoji) streamed one
        // token at a time with no stop strings must never publish partial UTF-8 sequences.
        {
            OutputSession session(settings_for());
            const std::string target = "a\xE1\xB5\x89\xF0\x9F\x98\x80z";  // "aᵉ😀z"
            const std::vector<TokenId> tokens = encode_text(tokenizer, target);
            check(tokens.size() > 1, "expected multi-token encoding for UTF-8 streaming test");
            std::string streamed;
            bool all_deltas_valid_utf8 = true;
            std::size_t held_back_steps = 0;
            for (const TokenId token : tokens) {
                const TokenId one[1] = {token};
                const runtime::OutputDecision decision =
                    session.preview_model(one, 1000, FinishReason::OutputLimit);
                check(decision.finish_reason == FinishReason::None,
                      "unexpected finish while streaming multi-token UTF-8");
                const PublishedOutput output = session.commit_preview();
                const std::string delta = channel_text(output, OutputChannel::Content);
                if (delta.empty()) {
                    ++held_back_steps;
                } else {
                    try {
                        (void)text::unicode_internal::utf8_codepoints(delta, "streamed delta");
                    } catch (const std::exception&) {
                        all_deltas_valid_utf8 = false;
                    }
                    streamed += delta;
                }
            }
            check(held_back_steps > 0, "test input did not exercise a split UTF-8 code point");
            check(all_deltas_valid_utf8, "a streamed delta contained invalid UTF-8");
            check(streamed == target, "streamed multi-token UTF-8 content differs");
        }
        // Malformed model-emitted UTF-8 bytes and truncated sequences across phase switches or
        // terminalization must emit U+FFFD rather than invalid UTF-8.
        {
            const auto find_byte_token = [&](unsigned char byte) -> TokenId {
                const std::string want(1, static_cast<char>(byte));
                for (TokenId id = 0; id < static_cast<TokenId>(config.text.vocab_size); ++id) {
                    if (tokenizer.decode_token_bytes(static_cast<int>(id), false) == want) {
                        return id;
                    }
                }
                return -1;
            };
            const auto valid_utf8 = [](std::string_view text) {
                try {
                    (void)text::unicode_internal::utf8_codepoints(text, "delta");
                    return true;
                } catch (const std::exception&) {
                    return false;
                }
            };
            const std::string kReplacement = "\xEF\xBF\xBD";
            const TokenId tok_a  = find_byte_token(0x61);
            const TokenId tok_e1 = find_byte_token(0xE1);
            const TokenId tok_80 = find_byte_token(0x80);
            const TokenId tok_ff = find_byte_token(0xFF);
            check(tok_a >= 0 && tok_e1 >= 0 && tok_80 >= 0 && tok_ff >= 0,
                  "failed to locate single-byte Tekken tokens");
            if (tok_a >= 0 && tok_e1 >= 0 && tok_80 >= 0 && tok_ff >= 0) {
                // 1a: incomplete 3-byte lead (0xE1) followed by ASCII 'a'.
                {
                    OutputSession session(settings_for());
                    const TokenId t1[1] = {tok_e1};
                    (void)session.preview_model(t1, 1000, FinishReason::OutputLimit);
                    const std::string d1 = channel_text(session.commit_preview(), OutputChannel::Content);
                    const TokenId t2[1] = {tok_a};
                    (void)session.preview_model(t2, 999, FinishReason::OutputLimit);
                    const std::string d2 = channel_text(session.commit_preview(), OutputChannel::Content);
                    check(d1.empty() && valid_utf8(d2) && d2 == kReplacement + "a",
                          "incomplete lead followed by ASCII emitted invalid UTF-8");
                }
                // 1b: invalid UTF-8 byte (0xFF).
                {
                    OutputSession session(settings_for());
                    const TokenId t1[1] = {tok_ff};
                    (void)session.preview_model(t1, 1000, FinishReason::OutputLimit);
                    const std::string d1 = channel_text(session.commit_preview(), OutputChannel::Content);
                    check(valid_utf8(d1) && d1 == kReplacement,
                          "invalid byte 0xFF emitted invalid UTF-8");
                }
                // 1c: orphan continuation byte (0x80) followed by ASCII 'a'.
                {
                    OutputSession session(settings_for());
                    const TokenId t1[1] = {tok_80};
                    (void)session.preview_model(t1, 1000, FinishReason::OutputLimit);
                    const std::string d1 = channel_text(session.commit_preview(), OutputChannel::Content);
                    const TokenId t2[1] = {tok_a};
                    (void)session.preview_model(t2, 999, FinishReason::OutputLimit);
                    const std::string d2 = channel_text(session.commit_preview(), OutputChannel::Content);
                    check(valid_utf8(d1) && valid_utf8(d2) && (d1 + d2) == kReplacement + "a",
                          "orphan continuation byte emitted invalid UTF-8");
                }
                // 2: partial UTF-8 in Content, then [THINK], then preview_terminal().
                {
                    OutputSession session(settings_for());
                    const TokenId t1[1] = {tok_e1};
                    (void)session.preview_model(t1, 1000, FinishReason::OutputLimit);
                    const std::string d1 = channel_text(session.commit_preview(), OutputChannel::Content);
                    const TokenId t2[1] = {ids.begin_think};
                    (void)session.preview_model(t2, 999, FinishReason::OutputLimit);
                    const std::string d2 = channel_text(session.commit_preview(), OutputChannel::Content);
                    (void)session.preview_terminal(FinishReason::OutputLimit);
                    const std::string d3 = channel_text(session.commit_preview(), OutputChannel::Content);
                    check(valid_utf8(d1) && valid_utf8(d2) && valid_utf8(d3) &&
                              (d1 + d2 + d3) == kReplacement,
                          "phase switch + preview_terminal emitted invalid UTF-8");
                }
                // 3: truncated UTF-8 at OutputLimit and at EOS.
                {
                    OutputSession session(settings_for());
                    const TokenId t1[1] = {tok_e1};
                    const runtime::OutputDecision dec =
                        session.preview_model(t1, 1, FinishReason::OutputLimit);
                    const std::string d1 = channel_text(session.commit_preview(), OutputChannel::Content);
                    check(dec.finish_reason == FinishReason::OutputLimit && valid_utf8(d1) &&
                              d1 == kReplacement,
                          "truncated UTF-8 at OutputLimit emitted invalid UTF-8");
                }
                {
                    OutputSession session(settings_for());
                    const TokenId toks[2] = {tok_e1, ids.eos};
                    const runtime::OutputDecision dec =
                        session.preview_model(toks, 1000, FinishReason::OutputLimit);
                    const std::string d1 = channel_text(session.commit_preview(), OutputChannel::Content);
                    check(dec.finish_reason == FinishReason::StopToken && valid_utf8(d1) &&
                              d1 == kReplacement,
                          "truncated UTF-8 before EOS emitted invalid UTF-8");
                }
            }
        }
        // Unhandled Tekken special tokens (e.g. [INST], <SPECIAL_...>) are dropped in normal
        // output but preserved when preserve_special_tokens is true.
        {
            OutputSession session(settings_for());
            std::vector<TokenId> tokens = encode_text(tokenizer, "ok");
            tokens.push_back(ids.begin_inst);
            append(tokens, encode_text(tokenizer, "!"));
            tokens.push_back(ids.eos);
            const runtime::OutputDecision dec =
                session.preview_model(tokens, 1000, FinishReason::OutputLimit);
            check(dec.finish_reason == FinishReason::StopToken,
                  "special token filter test did not finish");
            const PublishedOutput out = session.commit_preview();
            check(channel_text(out, OutputChannel::Content) == "ok!",
                  "unhandled special token leaked into content");
        }
        {
            auto settings = settings_for();
            settings.output.preserve_special_tokens = true;
            OutputSession session(std::move(settings));
            std::vector<TokenId> tokens = encode_text(tokenizer, "ok");
            tokens.push_back(ids.begin_inst);
            tokens.push_back(ids.eos);
            (void)session.preview_model(tokens, 1000, FinishReason::OutputLimit);
            const PublishedOutput out = session.commit_preview();
            check(channel_text(out, OutputChannel::Content) == "ok[INST]",
                  "preserve_special_tokens dropped [INST]");
        }
        // Reasoning-loop guard: Conclude injects [/THINK] on periodic tail; Stop terminates.
        {
            const std::vector<TokenId> rep = encode_text(tokenizer, "looping-forever ");
            auto make_loop_tokens = [&]() {
                std::vector<TokenId> out{ids.begin_think};
                while (out.size() < 900) { append(out, rep); }
                return out;
            };
            {
                auto settings = settings_for();
                settings.thinking.loop = ReasoningLoopAction::Conclude;
                OutputSession session(std::move(settings));
                const std::vector<TokenId> toks = make_loop_tokens();
                const runtime::OutputDecision dec =
                    session.preview_model(toks, 10000, FinishReason::OutputLimit);
                check(dec.continuation == runtime::ContinuationAction::ApplyTargetControl &&
                          dec.finish_reason == FinishReason::None,
                      "reasoning-loop Conclude did not request thinking control");
                (void)session.commit_preview();
                check(session.thinking_stats().loop_detected,
                      "reasoning-loop Conclude did not record loop_detected");
                const std::span<const TokenId> ctrl = session.pending_control_tokens();
                check(ctrl.size() == 1 && ctrl.front() == ids.end_think,
                      "reasoning-loop Conclude pending control is not [/THINK]");
                (void)session.preview_control(ctrl, 9000);
                (void)session.commit_preview();
                check(session.reasoning_ban().active(),
                      "reasoning-loop Conclude did not ban reopening [THINK]");
            }
            {
                auto settings = settings_for();
                settings.thinking.loop = ReasoningLoopAction::Stop;
                OutputSession session(std::move(settings));
                const std::vector<TokenId> toks = make_loop_tokens();
                const runtime::OutputDecision dec =
                    session.preview_model(toks, 10000, FinishReason::OutputLimit);
                check(dec.finish_reason == FinishReason::OutputLimit,
                      "reasoning-loop Stop did not finish the turn");
                (void)session.commit_preview();
                check(session.thinking_stats().loop_detected,
                      "reasoning-loop Stop did not record loop_detected");
            }
            // Off does not fire on looping tokens; tight remaining budget falls back to Stop.
            {
                auto settings = settings_for();
                settings.thinking.loop = ReasoningLoopAction::Off;
                OutputSession session(std::move(settings));
                const std::vector<TokenId> toks = make_loop_tokens();
                const runtime::OutputDecision dec =
                    session.preview_model(toks, 10000, FinishReason::OutputLimit);
                check(dec.finish_reason == FinishReason::None &&
                          dec.continuation == runtime::ContinuationAction::Decode,
                      "reasoning-loop Off fired on looping tokens");
                (void)session.commit_preview();
                check(!session.thinking_stats().loop_detected,
                      "reasoning-loop Off recorded loop_detected");
            }
            {
                auto settings = settings_for();
                settings.thinking.loop = ReasoningLoopAction::Conclude;
                OutputSession session(std::move(settings));
                const std::vector<TokenId> toks = make_loop_tokens();
                const runtime::OutputDecision dec = session.preview_model(
                    toks, static_cast<std::uint32_t>(toks.size() + 1U), FinishReason::OutputLimit);
                check(dec.finish_reason == FinishReason::OutputLimit &&
                          dec.continuation == runtime::ContinuationAction::Decode,
                      "reasoning-loop Conclude without room for control+1 did not stop");
                (void)session.commit_preview();
                check(session.thinking_stats().loop_detected && !session.thinking_stats().applied,
                      "reasoning-loop tight-budget Conclude stats mismatch");
            }
            // discard_preview rolls back loop detection and pending control cleanly.
            {
                auto settings = settings_for();
                settings.thinking.loop = ReasoningLoopAction::Conclude;
                OutputSession session(std::move(settings));
                const std::vector<TokenId> toks = make_loop_tokens();
                const runtime::OutputDecision dec =
                    session.preview_model(toks, 10000, FinishReason::OutputLimit);
                check(dec.continuation == runtime::ContinuationAction::ApplyTargetControl,
                      "discard_preview setup did not trigger ApplyTargetControl");
                session.discard_preview();
                check(!session.thinking_stats().loop_detected &&
                          session.pending_control_tokens().empty(),
                      "discard_preview left loop state or pending control behind");
                std::vector<TokenId> ok{ids.begin_think};
                append(ok, encode_text(tokenizer, "fresh normal reasoning "));
                const runtime::OutputDecision dec2 =
                    session.preview_model(ok, 10000, FinishReason::OutputLimit);
                check(dec2.finish_reason == FinishReason::None &&
                          dec2.continuation == runtime::ContinuationAction::Decode,
                      "session did not recover after discard_preview");
                (void)session.commit_preview();
            }
            // Varied non-repeating reasoning fed across many rounds must not trigger loop guard.
            {
                auto settings = settings_for();
                settings.thinking.loop = ReasoningLoopAction::Conclude;
                OutputSession session(std::move(settings));
                std::string varied;
                varied.reserve(30000);
                unsigned rng = 17U;
                for (int i = 0; i < 420; ++i) {
                    rng = rng * 1103515245U + 12345U;
                    varied += "step" + std::to_string(i) + " val" +
                              std::to_string((rng >> 8) % 9973U) + " lim" +
                              std::to_string((rng >> 4) % 811U) + " chk" +
                              std::to_string((rng >> 12) % 4093U) + " end" +
                              std::to_string((rng >> 16) % 2053U) + " ";
                }
                std::vector<TokenId> toks{ids.begin_think};
                append(toks, encode_text(tokenizer, varied));
                std::uint32_t budget = 50000U;
                bool fired           = false;
                for (std::size_t at = 0; at < toks.size(); at += 64U) {
                    const std::size_t n = std::min<std::size_t>(64U, toks.size() - at);
                    const auto dec = session.preview_model(
                        std::span<const TokenId>(toks.data() + at, n), budget,
                        FinishReason::OutputLimit);
                    (void)session.commit_preview();
                    budget -= dec.accepted_tokens;
                    if (dec.finish_reason != FinishReason::None ||
                        dec.continuation == runtime::ContinuationAction::ApplyTargetControl) {
                        fired = true;
                        break;
                    }
                }
                check(!fired && !session.thinking_stats().loop_detected,
                      "reasoning-loop guard falsely fired on varied multi-round reasoning");
            }
        }
        // Finding #1: unhandled Tekken special tokens inside [THINK] must still count toward
        // reasoning_tokens, model_thinking_tokens, thinking.budget, and loop detection while
        // remaining hidden from visible output.
        {
            auto settings = settings_for();
            settings.thinking.budget = 2;
            OutputSession session(std::move(settings));
            const std::vector<TokenId> toks{ids.begin_think, ids.begin_inst, ids.end_inst};
            const runtime::OutputDecision dec =
                session.preview_model(toks, 100, FinishReason::OutputLimit);
            check(dec.continuation == runtime::ContinuationAction::ApplyTargetControl &&
                      dec.finish_reason == FinishReason::None,
                  "special tokens inside [THINK] bypassed thinking.budget control");
            const PublishedOutput out = session.commit_preview();
            check(channel_text(out, OutputChannel::Reasoning).empty(),
                  "special tokens inside [THINK] leaked into visible reasoning");
            check(session.reasoning_tokens() == 3U &&
                      session.thinking_stats().model_thinking_tokens == 2U,
                  "special tokens inside [THINK] were not counted in reasoning/model thinking tokens");
        }
        {
            auto settings = settings_for();
            settings.thinking.budget = 2;
            OutputSession session(std::move(settings));
            const std::vector<TokenId> toks{ids.begin_think, ids.begin_inst, ids.end_inst,
                                            ids.begin_inst};
            bool threw = false;
            try {
                (void)session.preview_model(toks, 100, FinishReason::OutputLimit);
            } catch (const std::logic_error&) { threw = true; }
            check(threw, "special tokens inside [THINK] exceeded thinking.budget without throwing");
        }
        {
            auto settings = settings_for();
            settings.thinking.loop = ReasoningLoopAction::Stop;
            OutputSession session(std::move(settings));
            std::vector<TokenId> toks{ids.begin_think};
            toks.insert(toks.end(), 350U, ids.begin_inst);
            const runtime::OutputDecision dec =
                session.preview_model(toks, 10000, FinishReason::OutputLimit);
            check(dec.finish_reason == FinishReason::OutputLimit,
                  "repeated special tokens inside [THINK] bypassed reasoning-loop guard");
            const PublishedOutput out = session.commit_preview();
            check(session.thinking_stats().loop_detected &&
                      channel_text(out, OutputChannel::Reasoning).empty(),
                  "special-token loop did not record loop_detected or leaked visible bytes");
        }
        // Finding #5: null or empty thinking_control must fall back to OutputLimit rather than
        // requesting ApplyTargetControl with an empty pending control span.
        for (const bool empty_vec : {false, true}) {
            const auto ctrl = empty_vec ? std::make_shared<std::vector<TokenId>>()
                                        : std::shared_ptr<std::vector<TokenId>>{};
            {
                auto settings = settings_for();
                settings.thinking.budget  = 2;
                settings.thinking_control = ctrl;
                OutputSession session(std::move(settings));
                std::vector<TokenId> toks{ids.begin_think};
                append(toks, encode_text(tokenizer, "a b"));
                const runtime::OutputDecision dec =
                    session.preview_model(toks, 100, FinishReason::OutputLimit);
                check(dec.finish_reason == FinishReason::OutputLimit &&
                          dec.continuation == runtime::ContinuationAction::Decode,
                      "budget_hit with null/empty thinking_control did not fall back to OutputLimit");
                (void)session.commit_preview();
                check(session.pending_control_tokens().empty(),
                      "budget_hit with null/empty thinking_control left pending control");
            }
            {
                auto settings = settings_for();
                settings.thinking.loop    = ReasoningLoopAction::Conclude;
                settings.thinking_control = ctrl;
                OutputSession session(std::move(settings));
                const std::vector<TokenId> rep = encode_text(tokenizer, "looping-forever ");
                std::vector<TokenId> toks{ids.begin_think};
                while (toks.size() < 900) { append(toks, rep); }
                const runtime::OutputDecision dec =
                    session.preview_model(toks, 10000, FinishReason::OutputLimit);
                check(dec.finish_reason == FinishReason::OutputLimit &&
                          dec.continuation == runtime::ContinuationAction::Decode,
                      "loop Conclude with null/empty thinking_control did not fall back to OutputLimit");
                (void)session.commit_preview();
                check(session.thinking_stats().loop_detected &&
                          !session.thinking_stats().applied &&
                          session.pending_control_tokens().empty(),
                      "loop Conclude with null/empty thinking_control stats mismatch");
            }
        }
        // Finding #7 + #8: multi-round repeated_passage_coverage across multiple [THINK]...[/THINK]
        // blocks where each block ends on a word with no trailing space. Without flushing
        // loop_partial on [/THINK], the trailing boundary word merges into the first word of the
        // next block's 8-word passage, dropping coverage from 18% to 0%.
        {
            auto settings = settings_for();
            settings.thinking.loop = ReasoningLoopAction::Conclude;
            OutputSession session(std::move(settings));
            auto passage = [](int k) {
                std::string s;
                for (int w = 0; w < 8; ++w) {
                    if (w > 0) { s.push_back(' '); }
                    s += "p" + std::to_string(k) + "w" + std::to_string(w);
                }
                return s;
            };
            std::vector<TokenId> stream;
            stream.push_back(ids.begin_think);
            std::string block0;
            for (int copy = 0; copy < 2; ++copy) {
                for (int k = 0; k < 45; ++k) { block0 += passage(k) + " "; }
            }
            for (int f = 0; f < 1550; ++f) { block0 += "fill" + std::to_string(f) + " "; }
            block0 += "edge0"; // no trailing space before [/THINK]
            append(stream, encode_text(tokenizer, block0));
            stream.push_back(ids.end_think);
            for (int k = 0; k < 45; ++k) {
                append(stream, encode_text(tokenizer, "c"));
                stream.push_back(ids.begin_think);
                std::string blk = passage(k) + " edge" + std::to_string(k + 1);
                if (k == 44) {
                    blk += " ";
                    for (int t = 0; t < 160; ++t) { blk += "tail" + std::to_string(t) + " "; }
                }
                append(stream, encode_text(tokenizer, blk));
                if (k < 44) { stream.push_back(ids.end_think); }
            }
            std::uint32_t budget = 100000U;
            runtime::OutputDecision last{};
            for (std::size_t at = 0; at < stream.size(); at += 64U) {
                const std::size_t n = std::min<std::size_t>(64U, stream.size() - at);
                last = session.preview_model(std::span<const TokenId>(stream.data() + at, n),
                                             budget, FinishReason::OutputLimit);
                (void)session.commit_preview();
                budget -= last.accepted_tokens;
                if (last.finish_reason != FinishReason::None ||
                    last.continuation == runtime::ContinuationAction::ApplyTargetControl) {
                    break;
                }
            }
            const ThinkingBudgetStats stats = session.thinking_stats();
            check(last.continuation == runtime::ContinuationAction::ApplyTargetControl &&
                      stats.loop_detected && stats.loop_coverage >= 0.15F &&
                      stats.loop_coverage < 1.0F,
                  "multi-block repeated_passage_coverage failed (unflushed loop_partial across [/THINK])");
        }
        // Control injection with non-control --thinking-budget-message tokens publishes them into
        // OutputChannel::Reasoning and counts them in reasoning_tokens() before closing [/THINK].
        {
            auto settings = settings_for();
            settings.thinking.budget = 2;
            std::vector<TokenId> ctrl = encode_text(tokenizer, "\nBudget reached.");
            ctrl.push_back(ids.end_think);
            settings.thinking_control = std::make_shared<std::vector<TokenId>>(ctrl);
            OutputSession session(std::move(settings));
            std::vector<TokenId> reasoning{ids.begin_think};
            append(reasoning, encode_text(tokenizer, "a b"));
            const runtime::OutputDecision dec =
                session.preview_model(reasoning, 1000, FinishReason::OutputLimit);
            check(dec.continuation == runtime::ContinuationAction::ApplyTargetControl,
                  "budget-message test did not trigger ApplyTargetControl");
            (void)session.commit_preview();
            const std::uint32_t before_tokens = session.reasoning_tokens();
            const std::span<const TokenId> pending = session.pending_control_tokens();
            check(pending.size() == ctrl.size(), "budget-message pending control length mismatch");
            const runtime::OutputDecision applied = session.preview_control(pending, 900);
            check(applied.accepted_tokens == pending.size(), "budget-message preview_control mismatch");
            const PublishedOutput ctrl_out = session.commit_preview();
            check(channel_text(ctrl_out, OutputChannel::Reasoning) == "\nBudget reached.",
                  "preview_control did not publish --thinking-budget-message into reasoning channel");
            check(session.reasoning_tokens() == before_tokens + (ctrl.size() - 1U),
                  "preview_control did not count --thinking-budget-message tokens");
            const std::vector<TokenId> ans = encode_text(tokenizer, "done");
            (void)session.preview_model(ans, 800, FinishReason::OutputLimit);
            const PublishedOutput ans_out = session.commit_preview();
            check(channel_text(ans_out, OutputChannel::Content) == "done" &&
                      channel_text(ans_out, OutputChannel::Reasoning).empty(),
                  "post-control answer leaked or lost after budget message");
        }
        // Early verbatim multi-paragraph reasoning loop fires well before 2,000 words under the
        // fixed-denominator coverage measure.
        {
            auto settings = settings_for();
            settings.thinking.loop = ReasoningLoopAction::Conclude;
            OutputSession session(std::move(settings));
            const std::string cycle =
                "Let me inspect the current router configuration and check all active paths.\n\n"
                "First, verify the endpoint handlers and confirm the fallback branch matches.\n\n"
                "Wait, let me also double-check the previous terminal command output carefully.\n\n"
                "Okay, everything looks consistent, let me run the exact check command next.\n\n";
            std::vector<TokenId> toks{ids.begin_think};
            for (int i = 0; i < 12; ++i) { append(toks, encode_text(tokenizer, cycle)); }
            std::uint32_t budget = 10000U;
            std::uint32_t seen   = 0U;
            runtime::OutputDecision last{};
            for (std::size_t at = 0; at < toks.size(); at += 32U) {
                const std::size_t n = std::min<std::size_t>(32U, toks.size() - at);
                last = session.preview_model(std::span<const TokenId>(toks.data() + at, n),
                                             budget, FinishReason::OutputLimit);
                (void)session.commit_preview();
                seen   += last.accepted_tokens;
                budget -= last.accepted_tokens;
                if (last.finish_reason != FinishReason::None ||
                    last.continuation == runtime::ContinuationAction::ApplyTargetControl) {
                    break;
                }
            }
            const ThinkingBudgetStats stats = session.thinking_stats();
            check(last.continuation == runtime::ContinuationAction::ApplyTargetControl &&
                      stats.loop_detected && seen < 1200U,
                  "early verbatim multi-paragraph loop did not conclude before 1200 tokens");
        }
        std::cout << (failures == 0 ? "nemochonk output session: ok\n" : "nemochonk output session: FAIL\n");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
