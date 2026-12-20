// NemoChonk through the public Engine on the real artifact: the Engine construction (the
// NemoChonk instance and Program behind the common EngineCore), the frontend's Mistral prompt, a
// buffered generation and the result. The CLI's same route (apps/cli).
//
//   INFERNIX_NEMOCHONK_ARTIFACT=out.infernix   the converted artifact (required)
//
// Skips (77) without the artifact.

#include "infernix/engine.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace infernix;

int main() {
    const char* artifact = std::getenv("INFERNIX_NEMOCHONK_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: set INFERNIX_NEMOCHONK_ARTIFACT\n");
        return 77;
    }
    try {
        const char* prompt_text = std::getenv("INFERNIX_NEMOCHONK_PROMPT");
        if (prompt_text == nullptr || *prompt_text == '\0') prompt_text = "Hello";
        std::uint32_t output_tokens = 64;
        if (const char* tokens = std::getenv("INFERNIX_NEMOCHONK_TOKENS"); tokens != nullptr && *tokens != '\0') {
            output_tokens = static_cast<std::uint32_t>(std::strtoul(tokens, nullptr, 10));
        }
        EngineOptions options;
        options.artifact_path = artifact;
        options.max_context = 256;
        options.prefill_chunk = 64;
        options.context_cache.enabled = false;
        Engine engine(std::move(options));
        PromptInput input;
        ChatMessage message;
        message.role = ChatRole::User;
        MessagePart part;
        part.kind = MessagePartKind::Text;
        part.text = prompt_text;
        message.parts.push_back(std::move(part));
        input.messages.push_back(std::move(message));
        PreparedPrompt prompt = engine.prepare(std::move(input));
        if (prompt.token_ids().empty()) {
            std::fprintf(stderr, "FAIL: the prepared prompt is empty\n");
            return 1;
        }
        RequestOptions request;
        request.execution.requested_output_tokens = output_tokens;
        request.execution.sampling.temperature = 0.0F;  // greedy unless overridden
        if (const char* temperature = std::getenv("INFERNIX_NEMOCHONK_TEMPERATURE");
            temperature != nullptr && *temperature != '\0') {
            request.execution.sampling.temperature = std::strtof(temperature, nullptr);
            request.execution.sampling.min_p = 0.005F;
            request.execution.sampling.seed = 7;
        }
        request.execution.allow_prefix_reuse = false;
        request.stop.include_model_defaults = true;
        GenerationHandle handle = engine.submit(std::move(prompt), std::move(request), OutputConsumerMode::Aggregate);
        GenerationResult result = handle.wait(nullptr);
        std::printf("nemochonk engine: %zu generated tokens, finish %d, reasoning: %s, content: %s\n",
                    result.generated_token_ids.size(), static_cast<int>(result.finish_reason),
                    result.reasoning.c_str(), result.content.c_str());
        std::printf("nemochonk engine: ids:");
        for (const TokenId id : result.generated_token_ids) std::printf(" %d", id);
        std::printf("\n");
        if (result.content.empty() && result.reasoning.empty()) {
            std::fprintf(stderr, "FAIL: the generation published neither reasoning nor content\n");
            return 1;
        }
        if (result.finish_reason != FinishReason::StopToken && result.finish_reason != FinishReason::OutputLimit) {
            std::fprintf(stderr, "FAIL: unexpected finish reason\n");
            return 1;
        }
        std::printf("nemochonk engine: PASS\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
