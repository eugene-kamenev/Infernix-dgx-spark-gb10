// NemoChonk frontend: the PromptInput -> Mistral V15 prompt -> token ids path over the real
// Tekken resources (INFERNIX_TEST_NEMOCHONK_TOKENIZER_DIR). The encoding itself is qualified
// byte-exact against mistral-common by test_prompt_golden; this test checks the PromptInput
// conversion, the reasoning sentinel, the stop policy, the sampling defaults and the error paths.
//
// Skips (77) without INFERNIX_TEST_NEMOCHONK_TOKENIZER_DIR.

#include "media/decode/decode.h"
#include "models/nemochonk/frontend/frontend.h"
#include "models/nemochonk/program/dry_prefix.h"
#include "runtime/contract/execution.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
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

ChatMessage text_message(ChatRole role, std::string text) {
    ChatMessage m;
    m.role = role;
    MessagePart part;
    part.kind = MessagePartKind::Text;
    part.text = std::move(text);
    m.parts.push_back(std::move(part));
    return m;
}

PromptInput single_user(std::string text = "Hi") {
    PromptInput input;
    input.messages.push_back(text_message(ChatRole::User, std::move(text)));
    return input;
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
        const Frontend frontend(resources, FrontendOptions{.max_context = 8192});
        int failures = 0;
        const auto check = [&](bool ok, const char* what) {
            if (!ok) {
                std::fprintf(stderr, "FAIL: %s\n", what);
                ++failures;
            }
        };

        // The default prompt: BOS, the model settings (effort high), [INST] ... [/INST].
        {
            const PreparedPrompt prompt = frontend.prepare(single_user());
            const std::string text = frontend.detokenize(prompt.token_ids());
            check(text == "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]",
                  "default prompt differs");
            check(prompt.token_ids().front() == resources.controls.bos, "the prompt does not start with BOS");
            check(prompt.summary().prompt_tokens == prompt.token_ids().size(), "summary size");
            check(!prompt.summary().starts_in_reasoning && !prompt.summary().opens_reasoning,
                  "the Mistral prompt never starts in reasoning");
            check(prompt.summary().allows_reasoning,
                  "default NemoChonk prompt allows reasoning during generation");
            check(frontend.count_tokens(single_user()) == prompt.token_ids().size(), "count_tokens differs");
            check(prompt.data().reusable, "a chat prompt is reusable");
            check(prompt.token_ids().size() > 0 && prompt.token_ids().back() == resources.controls.end_inst,
                  "the prompt does not end with [/INST]");

            // NemoChonk has no non-reasoning mode: even disable-thinking kwargs map to "low" effort
            // and keep allows_reasoning=true (so thinking budgets remain active) while opens_reasoning stays false.
            {
                PromptInput input = single_user();
                input.options.chat_template_kwargs_json = R"({"enable_thinking": false})";
                const PreparedPrompt p = frontend.prepare(std::move(input));
                check(!p.summary().opens_reasoning && p.summary().allows_reasoning,
                      "kwargs enable_thinking=false keeps allows_reasoning=true on Mistral");
            }
            {
                PromptInput input = single_user();
                input.options.chat_template_kwargs_json = R"({"reasoning_effort": "none"})";
                const PreparedPrompt p = frontend.prepare(std::move(input));
                check(!p.summary().opens_reasoning && p.summary().allows_reasoning,
                      "kwargs reasoning_effort=none keeps allows_reasoning=true on Mistral");
            }
            // ContinueFinalAssistant still allows reasoning (OutputSession enters Reasoning on [THINK]).
            {
                PromptInput input = single_user();
                input.messages.push_back(ChatMessage{
                    .role  = ChatRole::Assistant,
                    .parts = {MessagePart{.kind = MessagePartKind::Text, .text = "Partial"}},
                });
                input.options.continuation = PromptContinuationMode::ContinueFinalAssistant;
                const PreparedPrompt p = frontend.prepare(std::move(input));
                check(!p.summary().opens_reasoning && p.summary().allows_reasoning,
                      "ContinueFinalAssistant preserves allows_reasoning");
            }
            // Raw token prompts also allow reasoning on NemoChonk.
            {
                const PreparedPrompt p = frontend.prepare_tokens({resources.controls.bos, 42}, false);
                check(!p.summary().opens_reasoning && p.summary().allows_reasoning,
                      "prepare_tokens preserves allows_reasoning");
            }
        }
        // Effort mapping: NemoChonk accepts low/high/max with thinking always enabled.
        // Standard values map to the nearest accepted effort (ties rounding up), and
        // disable-thinking requests (effort=none or enable_thinking=false) map to "low".
        {
            const auto rendered_effort = [&](PromptInput input) {
                return frontend.detokenize(frontend.prepare(std::move(input)).token_ids());
            };
            const std::pair<ReasoningEffort, std::string> expected_map[] = {
                {ReasoningEffort::None, "\"reasoning_effort\": \"low\""},
                {ReasoningEffort::Minimal, "\"reasoning_effort\": \"low\""},
                {ReasoningEffort::Low, "\"reasoning_effort\": \"low\""},
                {ReasoningEffort::Medium, "\"reasoning_effort\": \"high\""},
                {ReasoningEffort::High, "\"reasoning_effort\": \"high\""},
                {ReasoningEffort::XHigh, "\"reasoning_effort\": \"max\""},
                {ReasoningEffort::Max, "\"reasoning_effort\": \"max\""},
            };
            for (const auto& [effort, needle] : expected_map) {
                PromptInput input = single_user();
                input.options.reasoning_effort = effort;
                check(rendered_effort(std::move(input)).find(needle) != std::string::npos,
                      "reasoning_effort mapping differs");
            }
            {
                PromptInput disabled = single_user();
                disabled.options.enable_thinking = false;
                check(rendered_effort(std::move(disabled)).find("\"reasoning_effort\": \"low\"") !=
                          std::string::npos,
                      "enable_thinking=false did not map to low effort");
            }
            {
                PromptInput kwargs_disabled = single_user();
                kwargs_disabled.options.chat_template_kwargs_json = "{\"enable_thinking\": false}";
                check(rendered_effort(std::move(kwargs_disabled)).find("\"reasoning_effort\": \"low\"") !=
                          std::string::npos,
                      "chat_template_kwargs enable_thinking=false did not map to low effort");
            }
            {
                bool threw = false;
                try {
                    PromptInput conflict = single_user();
                    conflict.options.enable_thinking  = false;
                    conflict.options.reasoning_effort = ReasoningEffort::High;
                    (void)frontend.prepare(conflict);
                } catch (const std::invalid_argument&) { threw = true; }
                check(threw, "conflicting enable_thinking and reasoning_effort was accepted");
            }
        }
        // Tools at the first user message; the function member ordering and defaults follow the
        // reference; unknown members are dropped.
        {
            PromptInput input = single_user("weather?");
            input.options.tool_jsons.push_back(
                "{\"type\":\"function\",\"function\":{\"description\":\"w\",\"name\":\"get\",\"strict\":true,"
                "\"extra\":1,\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}");
            const std::string text = frontend.detokenize(frontend.prepare(input).token_ids());
            check(text.find("[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get\", "
                            "\"description\": \"w\", \"parameters\": {\"type\": \"object\", \"properties\": "
                            "{\"city\": {\"type\": \"string\"}}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]") !=
                      std::string::npos,
                  "the tool block differs");
        }
        // Reasoning history is never stripped on NemoChonk (always kept as a closed [THINK] chunk,
        // regardless of preserve_thinking).
        {
            PromptInput input;
            input.messages.push_back(text_message(ChatRole::User, "Q1"));
            ChatMessage assistant = text_message(ChatRole::Assistant, "A1");
            assistant.reasoning_content = "a thought";
            input.messages.push_back(assistant);
            input.messages.push_back(text_message(ChatRole::User, "Q2"));
            const std::string unset = frontend.detokenize(frontend.prepare(input).token_ids());
            check(unset.find("[/INST][THINK]a thought[/THINK]A1</s>") != std::string::npos,
                  "assistant reasoning was stripped when preserve_thinking was unset");
            input.options.preserve_thinking = false;
            const std::string with_false = frontend.detokenize(frontend.prepare(input).token_ids());
            check(with_false.find("[/INST][THINK]a thought[/THINK]A1</s>") != std::string::npos,
                  "assistant reasoning was stripped when preserve_thinking was false");
            input.options.preserve_thinking = true;
            const std::string with_true = frontend.detokenize(frontend.prepare(input).token_ids());
            check(with_true == unset, "preserve_thinking altered NemoChonk prompt");
        }
        // Trailing assistant continuation (ContinueFinalAssistant) omits the closing </s> while
        // preserving any assistant reasoning and marking the prefix in the generated mask.
        {
            PromptInput input;
            input.messages.push_back(text_message(ChatRole::User, "Write JSON."));
            ChatMessage prefill = text_message(ChatRole::Assistant, "{\"answer\":");
            prefill.reasoning_content = "plan";
            input.messages.push_back(std::move(prefill));
            input.options.continuation = PromptContinuationMode::ContinueFinalAssistant;
            const ChatTokens chat = frontend.tokenize_chat(input);
            const std::string text = frontend.detokenize_bytes(chat.ids);
            check(text ==
                      "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
                      "[INST]Write JSON.[/INST][THINK]plan[/THINK]{\"answer\":",
                  "assistant continuation prompt differs");
            check(!chat.ids.empty() && chat.ids.back() != resources.controls.eos,
                  "assistant continuation closed with EOS");
            check(!chat.generated.empty() && chat.generated.back() == 1U,
                  "assistant continuation prefix not marked as generated");

            // NextTurnHistory closes the finished assistant reply with </s>.
            input.options.continuation = PromptContinuationMode::NextTurnHistory;
            const std::string hist = frontend.detokenize_bytes(frontend.prepare(input).token_ids());
            check(hist ==
                      "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
                      "[INST]Write JSON.[/INST][THINK]plan[/THINK]{\"answer\":</s>",
                  "next-turn history did not close with EOS");

            // Continuation with a non-assistant final message fails loudly.
            bool bad_cont_threw = false;
            try {
                PromptInput bad = single_user("Hi");
                bad.options.continuation = PromptContinuationMode::ContinueFinalAssistant;
                (void)frontend.prepare(bad);
            } catch (const std::invalid_argument&) { bad_cont_threw = true; }
            check(bad_cont_threw, "continuation without trailing assistant was accepted");
        }
        // tokenize_chat marks the assistant content and its EOS as generated, the template not.
        {
            PromptInput input = single_user("Hi");
            input.messages.push_back(text_message(ChatRole::Assistant, "Hello"));
            input.messages.push_back(text_message(ChatRole::User, "Bye"));
            const ChatTokens chat = frontend.tokenize_chat(input);
            check(chat.ids.size() == chat.generated.size(), "the generated mask length differs");
            std::size_t generated = 0;
            for (const std::uint8_t bit : chat.generated) generated += bit;
            // "Hello" is one token, "</s>" one: exactly two generated tokens in this prompt.
            check(generated == 2, "the generated mask does not mark the assistant turn");
            const std::string text = frontend.detokenize(chat.ids);
            check(text.find("[/INST]Hello</s>[INST]Bye[/INST]") != std::string::npos, "chat ids differ");
        }
        // The default stop policy and the model card's sampling defaults.
        {
            const StopPolicy& stop = frontend.default_stop_policy();
            check(stop.include_model_defaults, "the model defaults are not in the stop policy");
            check(stop.token_ids.size() == 1 && stop.token_ids.front() == resources.controls.eos,
                  "the default stop token is not EOS");
            const ModelSamplingDefaults& sampling = frontend.sampling_defaults();
            check(sampling.thinking.temperature == 1.0F && sampling.thinking.top_p == 1.0F &&
                      sampling.thinking.min_p == 0.005F &&
                      sampling.thinking.dry_multiplier == 0.5F &&
                      sampling.thinking.dry_base == 1.75F &&
                      sampling.thinking.dry_allowed_length == 8 &&
                      sampling.thinking.dry_penalty_last_n == 2048,
                  "the thinking sampling defaults differ");
            check(sampling.non_thinking.temperature == sampling.thinking.temperature &&
                      sampling.non_thinking.dry_multiplier == sampling.thinking.dry_multiplier,
                  "the non-thinking sampling defaults differ");
        }
        // Text round-trip through the tokenizer and forced token ids.
        {
            const std::string text = "Caff\u00e8 \u2615";
            check(frontend.detokenize(frontend.tokenize_text(text)) == text, "tokenize_text round-trip");
            const PreparedPrompt prepared = frontend.prepare_tokens({1, 2, 3}, false);
            check(prepared.token_ids().size() == 3 && !prepared.data().reusable, "prepare_tokens differs");
        }
        // Inputs the format does not accept fail loudly.
        {
            bool image_threw = false;
            try {
                PromptInput input = single_user();
                MessagePart media;
                media.kind = MessagePartKind::Media;
                input.messages.front().parts.push_back(media);
                (void)frontend.prepare(input);
            } catch (const std::invalid_argument&) { image_threw = true; }
            check(image_threw, "an image part is accepted");
            bool empty_assistant_threw = false;
            try {
                PromptInput input;
                input.messages.push_back(text_message(ChatRole::User, "Hi"));
                ChatMessage assistant;
                assistant.role = ChatRole::Assistant;
                input.messages.push_back(assistant);
                (void)frontend.prepare(input);
            } catch (const std::invalid_argument&) { empty_assistant_threw = true; }
            check(empty_assistant_threw, "an empty assistant message is accepted");
        }
        // Detail #2 (mistral_common V15): pure-text assistant turns strip trailing ASCII spaces,
        // while thinking turns and ContinueFinalAssistant prefills keep them intact.
        {
            PromptInput pure;
            pure.messages.push_back(text_message(ChatRole::User, "Q"));
            pure.messages.push_back(text_message(ChatRole::Assistant, "Hello   "));
            pure.messages.push_back(text_message(ChatRole::User, "Q2"));
            const std::string pure_text = frontend.detokenize_bytes(frontend.prepare(pure).token_ids());
            check(pure_text.find("[/INST]Hello</s>[INST]Q2[/INST]") != std::string::npos,
                  "pure-text assistant did not strip trailing ASCII spaces");

            PromptInput ws;
            ws.messages.push_back(text_message(ChatRole::User, "Q"));
            ws.messages.push_back(text_message(ChatRole::Assistant, "Line\n  "));
            ws.messages.push_back(text_message(ChatRole::User, "Q2"));
            const std::string ws_text = frontend.detokenize_bytes(frontend.prepare(ws).token_ids());
            check(ws_text.find("[/INST]Line\n</s>[INST]Q2[/INST]") != std::string::npos,
                  "pure-text assistant stripped non-space whitespace");

            PromptInput with_think;
            with_think.messages.push_back(text_message(ChatRole::User, "Q"));
            ChatMessage a = text_message(ChatRole::Assistant, "Hello   ");
            a.reasoning_content = "thought";
            with_think.messages.push_back(std::move(a));
            with_think.messages.push_back(text_message(ChatRole::User, "Q2"));
            const std::string think_text =
                frontend.detokenize_bytes(frontend.prepare(with_think).token_ids());
            check(think_text.find("[THINK]thought[/THINK]Hello   </s>") != std::string::npos,
                  "assistant with thinking stripped trailing spaces");

            PromptInput cont;
            cont.messages.push_back(text_message(ChatRole::User, "Q"));
            cont.messages.push_back(text_message(ChatRole::Assistant, "Answer: "));
            cont.options.continuation = PromptContinuationMode::ContinueFinalAssistant;
            const std::string cont_text = frontend.detokenize_bytes(frontend.prepare(cont).token_ids());
            check(cont_text.ends_with("[/INST]Answer: "),
                  "ContinueFinalAssistant stripped trailing space");
        }
        // Detail #3 (mistral_common V15): json_schema / json_object in [MODEL_SETTINGS] ahead of
        // reasoning_effort.
        {
            PromptInput schema_in = single_user("Give JSON");
            schema_in.options.output_constraint = OutputConstraint::json_schema(
                R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})");
            const std::string schema_text =
                frontend.detokenize_bytes(frontend.prepare(schema_in).token_ids());
            check(schema_text.find(
                      "[MODEL_SETTINGS]{\"json_schema\": {\"type\": \"object\", \"properties\": "
                      "{\"a\": {\"type\": \"integer\"}}, \"required\": [\"a\"]}, "
                      "\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]") != std::string::npos,
                  "json_schema missing or misordered in [MODEL_SETTINGS]");

            PromptInput obj_in = single_user("Give JSON");
            obj_in.options.output_constraint = OutputConstraint::json_object();
            const std::string obj_text =
                frontend.detokenize_bytes(frontend.prepare(obj_in).token_ids());
            check(obj_text.find("[MODEL_SETTINGS]{\"json_schema\": {\"type\": \"object\"}, "
                                "\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]") !=
                      std::string::npos,
                  "json_object missing in [MODEL_SETTINGS]");
        }
        // Detail #1 (mistral_common V15 img_first): single trailing image in a user turn moves to
        // the front ([INST][IMG]...[IMG_END]<text>[/INST]); multi-image preserves input order.
        {
            VisionConfig vc;
            vc.patch_size           = 14;
            vc.spatial_merge_size   = 2;
            vc.max_image_size       = 1540;
            vc.image_token_id       = static_cast<std::uint32_t>(resources.controls.image);
            vc.image_break_token_id = static_cast<std::uint32_t>(resources.controls.image_break);
            vc.image_end_token_id   = static_cast<std::uint32_t>(resources.controls.image_end);
            const Frontend vfrontend(resources, FrontendOptions{.max_context = 8192, .vision = vc});
            const std::vector<std::uint8_t> rgb(28 * 28 * 3, 128);
            const std::vector<std::uint8_t> img_bytes = media::decode::encode_raw_rgb(28, 28, rgb);

            auto make_img_part = [&]() {
                MessagePart p;
                p.kind        = MessagePartKind::Media;
                p.media.kind  = MediaKind::Image;
                p.media.bytes = img_bytes;
                return p;
            };
            auto make_txt_part = [](std::string s) {
                MessagePart p;
                p.kind = MessagePartKind::Text;
                p.text = std::move(s);
                return p;
            };

            // [Text, Image] -> single trailing image moves before text.
            PromptInput trailing;
            ChatMessage u1;
            u1.role = ChatRole::User;
            u1.parts.push_back(make_txt_part("Describe this."));
            u1.parts.push_back(make_img_part());
            trailing.messages.push_back(std::move(u1));
            const std::string trailing_text =
                vfrontend.detokenize_bytes(vfrontend.prepare(trailing).token_ids());
            check(trailing_text.find("[INST][IMG][IMG_END]Describe this.[/INST]") !=
                      std::string::npos,
                  "single trailing image was not moved to front of user turn");

            // [Text1, Image1, Text2, Image2] -> multi-image preserves order.
            PromptInput multi;
            ChatMessage u2;
            u2.role = ChatRole::User;
            u2.parts.push_back(make_txt_part("First:"));
            u2.parts.push_back(make_img_part());
            u2.parts.push_back(make_txt_part("Second:"));
            u2.parts.push_back(make_img_part());
            multi.messages.push_back(std::move(u2));
            const std::string multi_text =
                vfrontend.detokenize_bytes(vfrontend.prepare(multi).token_ids());
            check(multi_text.find("[INST]First:[IMG][IMG_END]Second:[IMG][IMG_END][/INST]") !=
                      std::string::npos,
                  "multi-image user turn altered image order");
        }
        // Constrained decoding & tool_choice enforcement over real Tekken vocabulary.
        {
            const ControlTokens& ctl = resources.controls;
            const std::size_t words  = (resources.tokenizer->vocab_size() + 31U) / 32U;
            const auto allowed = [](const std::vector<std::uint32_t>& mask, TokenId id) {
                return (mask[static_cast<std::size_t>(id) / 32U] >>
                        (static_cast<std::size_t>(id) % 32U) &
                        1U) != 0U;
            };
            const auto encode_text = [&](std::string_view s) {
                return resources.tokenizer->encode(s, {.parse_added_tokens = false});
            };
            const auto feed_tokens = [&](OutputSession& session, const std::vector<TokenId>& toks) {
                for (const TokenId t : toks) {
                    std::vector<std::uint32_t> mask(words);
                    const std::uint64_t dead = session.grammar_masks({}, mask);
                    if (dead != 0 || !allowed(mask, t)) { return false; }
                    (void)session.preview_model({&t, 1}, 1000, FinishReason::OutputLimit);
                    (void)session.commit_preview();
                }
                return true;
            };

            const std::string weather_tool =
                R"({"type":"function","function":{"name":"get_weather","description":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})";
            const std::string calc_tool =
                R"({"type":"function","function":{"name":"calc","description":"math","parameters":{"type":"object","properties":{"expr":{"type":"string"}},"required":["expr"]}}})";
            const std::string strict_ticket =
                R"({"type":"function","function":{"name":"create_ticket","description":"ticket","strict":true,"parameters":{"type":"object","properties":{"title":{"type":"string"}},"required":["title"],"additionalProperties":false}}})";

            PromptInput tools_prompt = single_user("Check Paris weather");
            tools_prompt.options.tool_jsons = {weather_tool, calc_tool};
            const PreparedPrompt prepared_tools = frontend.prepare(tools_prompt);
            const StopPolicy default_stop       = StopPolicy{.include_model_defaults = true};
            const TokenId hello_tok             = encode_text("Hello").front();

            // 1. Auto + Automatic over non-strict parallel tools stays unconstrained; default Basic
            //    tool constraint mode constrains declared tool names & JSON object arguments.
            {
                ToolChoice auto_free;
                auto_free.mode        = ToolChoiceMode::Auto;
                auto_free.constraints = ToolConstraintMode::Automatic;
                OutputSession s_free = frontend.make_output_session(prepared_tools, default_stop, {}, {},
                                                                    std::nullopt, auto_free);
                check(!s_free.constrained(), "auto+Automatic tool_choice should remain unconstrained");

                OutputSession s_basic = frontend.make_output_session(prepared_tools, default_stop, {}, {},
                                                                     std::nullopt, ToolChoice{});
                check(s_basic.constrained(), "default auto+Basic tool_choice should be constrained");
                std::vector<std::uint32_t> mask(words);
                check(s_basic.grammar_masks({}, mask) == 0, "basic auto initial mask dead");
                check(allowed(mask, ctl.begin_think), "basic auto must allow [THINK]");
                check(allowed(mask, hello_tok), "basic auto must allow plain text");
                check(allowed(mask, ctl.tool_calls), "basic auto must allow [TOOL_CALLS]");
                check(allowed(mask, ctl.eos), "basic auto must allow EOS");
            }
            // 2. tool_choice=required forces [THINK] or [TOOL_CALLS], forbids plain text / EOS /
            //    non-marker specials, and accepts [THINK]...[/THINK][TOOL_CALLS]name[ARGS]{...}</s>.
            {
                ToolChoice req;
                req.mode = ToolChoiceMode::Required;
                OutputSession s = frontend.make_output_session(prepared_tools, default_stop, {}, {},
                                                               std::nullopt, req);
                check(s.constrained(), "tool_choice=required is not constrained");
                std::vector<std::uint32_t> mask(words);
                check(s.grammar_masks({}, mask) == 0, "required initial mask dead");
                check(allowed(mask, ctl.begin_think), "required must allow [THINK]");
                check(allowed(mask, ctl.tool_calls), "required must allow [TOOL_CALLS]");
                check(!allowed(mask, hello_tok), "required must forbid plain text before call");
                check(!allowed(mask, ctl.eos), "required must forbid immediate EOS");
                check(!allowed(mask, ctl.begin_inst), "required must forbid [INST]");
                check(!allowed(mask, 500), "required must forbid <SPECIAL_500>");

                // Illegal token throws RequestOutputError and discard_preview preserves state.
                bool refused = false;
                try {
                    (void)s.preview_model({&hello_tok, 1}, 100, FinishReason::OutputLimit);
                } catch (const runtime::RequestOutputError&) { refused = true; }
                check(refused, "constrained session did not refuse illegal token");
                s.discard_preview();

                std::vector<TokenId> think_seq{ctl.begin_think};
                auto plan = encode_text("Need weather");
                think_seq.insert(think_seq.end(), plan.begin(), plan.end());
                think_seq.push_back(ctl.end_think);
                check(feed_tokens(s, think_seq), "required refused thinking block");

                check(s.grammar_masks({}, mask) == 0, "post-think mask dead");
                check(allowed(mask, ctl.tool_calls), "post-think must allow [TOOL_CALLS]");
                check(!allowed(mask, hello_tok), "post-think required must still forbid plain text");
                check(!allowed(mask, ctl.eos), "post-think required must still forbid EOS");

                std::vector<TokenId> call_seq{ctl.tool_calls};
                auto fn = encode_text("get_weather");
                call_seq.insert(call_seq.end(), fn.begin(), fn.end());
                call_seq.push_back(ctl.args);
                auto args = encode_text(R"({"city": "Paris"})");
                call_seq.insert(call_seq.end(), args.begin(), args.end());
                check(feed_tokens(s, call_seq), "required refused valid tool call");

                check(s.grammar_masks({}, mask) == 0, "post-call mask dead");
                check(allowed(mask, ctl.eos), "post-call must allow EOS");
                check(allowed(mask, ctl.tool_calls), "parallel required must allow second call");

                const auto fin = s.preview_model({&ctl.eos, 1}, 100, FinishReason::OutputLimit);
                check(fin.finish_reason == FinishReason::StopToken, "required did not finish on EOS");
                (void)s.commit_preview();
                const auto calls = s.take_tool_calls();
                check(calls.size() == 1 && calls[0].name == "get_weather" &&
                          calls[0].arguments_json == R"({"city": "Paris"})",
                      "required parsed tool call mismatch");
            }
            // 3. Named tool choice allows only the named tool after [TOOL_CALLS].
            {
                ToolChoice named;
                named.mode          = ToolChoiceMode::Required;
                named.allowed_names = std::vector<std::string>{"calc"};
                OutputSession s = frontend.make_output_session(prepared_tools, default_stop, {}, {},
                                                               std::nullopt, named);
                check(s.constrained(), "named tool_choice is not constrained");
                check(feed_tokens(s, {ctl.tool_calls}), "named refused [TOOL_CALLS]");
                std::vector<std::uint32_t> mask(words);
                check(s.grammar_masks({}, mask) == 0, "named post-[TOOL_CALLS] mask dead");
                const TokenId calc_tok    = encode_text("calc").front();
                const TokenId weather_tok = encode_text("get_weather").front();
                check(allowed(mask, calc_tok), "named must allow chosen tool name");
                check(!allowed(mask, weather_tok), "named must forbid other declared tool");
            }
            // 4. tool_choice=none forbids [TOOL_CALLS] and [ARGS] while allowing thinking + text + EOS.
            {
                ToolChoice none;
                none.mode = ToolChoiceMode::None;
                OutputSession s = frontend.make_output_session(prepared_tools, default_stop, {}, {},
                                                               std::nullopt, none);
                check(s.constrained(), "tool_choice=none with declared tools is not constrained");
                std::vector<std::uint32_t> mask(words);
                check(s.grammar_masks({}, mask) == 0, "none initial mask dead");
                check(allowed(mask, ctl.begin_think), "none must allow [THINK]");
                check(allowed(mask, hello_tok), "none must allow plain text");
                check(allowed(mask, ctl.eos), "none must allow EOS");
                check(!allowed(mask, ctl.tool_calls), "none must forbid [TOOL_CALLS]");
                check(!allowed(mask, ctl.args), "none must forbid [ARGS]");
            }
            // 5. parallel=false forbids a second [TOOL_CALLS] after one complete call.
            {
                ToolChoice single;
                single.mode     = ToolChoiceMode::Auto;
                single.parallel = false;
                OutputSession s = frontend.make_output_session(prepared_tools, default_stop, {}, {},
                                                               std::nullopt, single);
                check(s.constrained(), "parallel=false is not constrained");
                std::vector<TokenId> seq{ctl.tool_calls};
                auto fn = encode_text("calc");
                seq.insert(seq.end(), fn.begin(), fn.end());
                seq.push_back(ctl.args);
                auto args = encode_text(R"({"expr": "1+1"})");
                seq.insert(seq.end(), args.begin(), args.end());
                check(feed_tokens(s, seq), "parallel=false refused first call");
                std::vector<std::uint32_t> mask(words);
                check(s.grammar_masks({}, mask) == 0, "parallel=false post-call mask dead");
                check(allowed(mask, ctl.eos), "parallel=false must allow EOS after first call");
                check(!allowed(mask, ctl.tool_calls),
                      "parallel=false must forbid second [TOOL_CALLS]");
            }
            // 6. strict:true tool with additionalProperties:false forbids extra keys.
            {
                PromptInput strict_prompt = single_user("File a bug");
                strict_prompt.options.tool_jsons = {strict_ticket};
                const PreparedPrompt prepared_strict = frontend.prepare(strict_prompt);
                OutputSession s = frontend.make_output_session(prepared_strict, default_stop, {}, {},
                                                               std::nullopt, ToolChoice{});
                check(s.constrained(), "strict tool is not constrained");
                std::vector<TokenId> seq{ctl.tool_calls};
                auto fn = encode_text("create_ticket");
                seq.insert(seq.end(), fn.begin(), fn.end());
                seq.push_back(ctl.args);
                auto prefix = encode_text(R"({"title": "bug")");
                seq.insert(seq.end(), prefix.begin(), prefix.end());
                check(feed_tokens(s, seq), "strict tool refused valid argument prefix");
                std::vector<std::uint32_t> mask(words);
                check(s.grammar_masks({}, mask) == 0, "strict post-title mask dead");
                const TokenId close_brace = encode_text("}").front();
                const TokenId comma_tok   = encode_text(",").front();
                check(allowed(mask, close_brace), "strict tool must allow closing '}'");
                check(!allowed(mask, comma_tok),
                      "strict additionalProperties:false must forbid ',' for extra property");
            }
            // 7. OutputConstraint::json_schema + thinking budget control token advance.
            {
                const OutputConstraint oc = OutputConstraint::json_schema(
                    R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})");
                PromptInput p = single_user("Return JSON");
                p.options.output_constraint = oc;
                const PreparedPrompt prep = frontend.prepare(p);
                ThinkingControlOptions think_opts;
                think_opts.budget = 2;
                OutputSession s = frontend.make_output_session(prep, default_stop, {}, think_opts,
                                                               oc, ToolChoice{});
                check(s.constrained(), "json_schema session is not constrained");
                std::vector<std::uint32_t> mask(words);
                check(s.grammar_masks({}, mask) == 0, "json_schema initial mask dead");
                check(allowed(mask, ctl.begin_think), "json_schema must allow [THINK]");
                check(allowed(mask, encode_text("{").front()), "json_schema must allow '{'");
                check(!allowed(mask, hello_tok), "json_schema must forbid plain text");
                check(!allowed(mask, ctl.tool_calls), "json_schema without tools must forbid [TOOL_CALLS]");

                // Trigger thinking budget after 2 thinking tokens, then apply control ([/THINK]).
                std::vector<TokenId> r{ctl.begin_think};
                auto two = encode_text("a b");
                check(two.size() == 2, "expected 2 tokens for 'a b'");
                r.insert(r.end(), two.begin(), two.end());
                const auto dec = s.preview_model(r, 100, FinishReason::OutputLimit);
                check(dec.continuation == runtime::ContinuationAction::ApplyTargetControl,
                      "constrained thinking budget did not request control");
                (void)s.commit_preview();
                const std::vector<TokenId> ctrl(s.pending_control_tokens().begin(),
                                                s.pending_control_tokens().end());
                check(ctrl.size() > 1U && ctrl.back() == ctl.end_think,
                      "default NemoChonk thinking control should include guidance text before [/THINK]");
                (void)s.preview_control(ctrl, 90);
                (void)s.commit_preview();
                check(s.reasoning_ban().active(), "reasoning_ban not active after thinking budget");
                check(feed_tokens(s, encode_text(R"({"ok": true})")),
                      "json_schema refused valid JSON after thinking control");
                check(s.grammar_masks({}, mask) == 0 && allowed(mask, ctl.eos),
                      "json_schema did not allow EOS after valid JSON");

                // Custom thinking_budget_message with trailing [/THINK] strips the marker once
                // instead of duplicating end_think (including preceding LF or CRLF).
                for (const char* custom_msg :
                     {"Stop now.[/THINK]", "Stop now.\n[/THINK]", "Stop now.\r\n[/THINK]\r\n"}) {
                    const Frontend custom_frontend(
                        resources,
                        FrontendOptions{.max_context             = 8192,
                                        .thinking_budget_message = custom_msg});
                    OutputSession cs = custom_frontend.make_output_session(
                        prep, default_stop, {}, think_opts, oc, ToolChoice{});
                    (void)cs.preview_model(r, 100, FinishReason::OutputLimit);
                    (void)cs.commit_preview();
                    const auto cctrl     = cs.pending_control_tokens();
                    const auto stop_toks = encode_text("Stop now.");
                    check(cctrl.size() == stop_toks.size() + 1U && cctrl.back() == ctl.end_think &&
                              std::equal(stop_toks.begin(), stop_toks.end(), cctrl.begin()),
                          "custom thinking_budget_message did not strip trailing [/THINK] cleanly");
                }
            }
            // 7b. extract_assistant_dry_prefix over real Mistral V15 Tekken prompt tokens keeps
            //     prior assistant thinking/prose and excludes system, user, tool calls, and results.
            {
                PromptInput multi;
                multi.options.tool_jsons = {weather_tool};
                multi.messages.push_back(text_message(ChatRole::System, "SYSTEM_SENTINEL_XYZ"));
                multi.messages.push_back(text_message(ChatRole::User, "USER_SENTINEL_ABC"));
                ChatMessage asst;
                asst.role              = ChatRole::Assistant;
                asst.reasoning_content = "ASSISTANT_REASON_SENTINEL";
                asst.tool_calls.push_back(ToolCall{
                    .id = "call12345", .name = "get_weather", .arguments_json = R"({"city":"TOOLARG_SENTINEL"})"});
                multi.messages.push_back(std::move(asst));
                ChatMessage tr = text_message(ChatRole::Tool, "TOOLRESULT_SENTINEL");
                tr.tool_call_id = "call12345";
                multi.messages.push_back(std::move(tr));
                const PreparedPrompt prep_multi = frontend.prepare(multi);
                const auto prefix =
                    extract_assistant_dry_prefix(prep_multi.token_ids(), ctl, 2048);
                std::string decoded_prefix;
                for (const TokenId tok : prefix) {
                    decoded_prefix += resources.tokenizer->decoded_token(tok).bytes;
                }
                check(decoded_prefix.find("ASSISTANT_REASON_SENTINEL") != std::string::npos,
                      "real Tekken DRY prefix dropped prior assistant reasoning");
                check(decoded_prefix.find("SYSTEM_SENTINEL_XYZ") == std::string::npos &&
                          decoded_prefix.find("USER_SENTINEL_ABC") == std::string::npos &&
                          decoded_prefix.find("TOOLARG_SENTINEL") == std::string::npos &&
                          decoded_prefix.find("TOOLRESULT_SENTINEL") == std::string::npos,
                      "real Tekken DRY prefix leaked non-assistant prompt spans");
                check(!prefix.empty() && prefix.back() == ctl.eos,
                      "real Tekken DRY prefix missing trailing eos breaker");
            }
            // 8. Seeded random walk on strict tool_choice=required confirms mask soundness.
            {
                PromptInput p = single_user("Create a ticket");
                p.options.tool_jsons = {strict_ticket};
                const PreparedPrompt prep = frontend.prepare(p);
                ToolChoice req;
                req.mode     = ToolChoiceMode::Required;
                req.parallel = false;
                OutputSession s = frontend.make_output_session(prep, default_stop, {}, {},
                                                               std::nullopt, req);
                std::mt19937 rng(42);
                std::vector<std::uint32_t> mask(words);
                bool ended = false;
                for (int step = 0; step < 256; ++step) {
                    const std::uint64_t dead = s.grammar_masks({}, mask);
                    check(dead == 0, "random walk hit dead end");
                    if (dead != 0) break;
                    std::vector<TokenId> legal, preferred;
                    for (std::size_t w = 0; w < words; ++w) {
                        for (std::uint32_t bits = mask[w]; bits != 0; bits &= bits - 1) {
                            const TokenId t = static_cast<TokenId>(w * 32U + std::countr_zero(bits));
                            legal.push_back(t);
                            if (t == ctl.eos || t == ctl.tool_calls || t == ctl.args ||
                                t == ctl.end_think ||
                                (!resources.tokenizer->decoded_token(t).special &&
                                 resources.tokenizer->decoded_token(t).bytes.size() == 1)) {
                                preferred.push_back(t);
                            }
                        }
                    }
                    const auto& pool = (!preferred.empty() && (step % 4 != 0)) ? preferred : legal;
                    const TokenId tok =
                        pool[std::uniform_int_distribution<std::size_t>(0, pool.size() - 1)(rng)];
                    const auto d = s.preview_model({&tok, 1}, 512 - step, FinishReason::OutputLimit);
                    (void)s.commit_preview();
                    if (d.finish_reason == FinishReason::StopToken) {
                        ended = true;
                        break;
                    }
                }
                check(ended, "seeded random walk on strict required tool did not finish");
                if (ended) {
                    const auto calls = s.take_tool_calls();
                    check(calls.size() == 1 && calls[0].name == "create_ticket",
                          "random walk strict tool call name/count mismatch");
                    if (calls.size() == 1) {
                        const auto parsed = nlohmann::json::parse(calls[0].arguments_json);
                        check(parsed.is_object() && parsed.size() == 1 &&
                                  parsed.contains("title") && parsed["title"].is_string(),
                              "random walk strict tool arguments violated schema");
                    }
                }
            }
            // 9. Refusals: undeclared named tool and required with no tools.
            {
                bool bad_name_threw = false;
                try {
                    ToolChoice bad;
                    bad.mode          = ToolChoiceMode::Required;
                    bad.allowed_names = std::vector<std::string>{"no_such_tool"};
                    (void)frontend.make_output_session(prepared_tools, default_stop, {}, {},
                                                       std::nullopt, bad);
                } catch (const RequestError& e) {
                    bad_name_threw = (e.kind() == RequestErrorKind::InvalidToolConstraint);
                }
                check(bad_name_threw, "undeclared tool_choice name was not refused");

                bool no_tools_req_threw = false;
                try {
                    const PreparedPrompt no_tools = frontend.prepare(single_user("Hi"));
                    ToolChoice req;
                    req.mode = ToolChoiceMode::Required;
                    (void)frontend.make_output_session(no_tools, default_stop, {}, {},
                                                       std::nullopt, req);
                } catch (const RequestError& e) {
                    no_tools_req_threw = (e.kind() == RequestErrorKind::InvalidToolConstraint);
                }
                check(no_tools_req_threw, "required tool_choice without tools was not refused");
            }
        }
        std::cout << (failures == 0 ? "nemochonk frontend: ok\n" : "nemochonk frontend: FAIL\n");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
