#include "models/registry.h"

#include <stdexcept>
#include <string>

namespace infernix::models {

Architecture resolve_architecture(std::string_view architecture, std::string_view model_type) {
    if (architecture == "Qwen3_5ForCausalLM" && model_type == "qwen3_5_text") {
        return Architecture::Qwen3_5;
    }
    if (architecture == "Qwen3_5MoeForCausalLM" && model_type == "qwen3_5_moe_text") {
        return Architecture::Qwen3_5Moe;
    }
    if ((architecture == "Qwen4ExpForCausalLM" && model_type == "qwen4_exp_text") ||
        (architecture == "Qwen4MoeForCausalLM" && model_type == "qwen4_moe_text")) {
        return Architecture::Qwen4Exp;
    }
    if (architecture == "Inkling2LoopForCausalLM" && model_type == "inkling2_loop_text") {
        return Architecture::Inkling2Loop;
    }
    if (architecture == "NemoChonkForCausalLM" && model_type == "nemochonk_text") {
        return Architecture::NemoChonk;
    }
    if (architecture == "MuseGlimmerForConditionalGeneration" && model_type == "muse_glimmer_text") {
        return Architecture::MuseGlimmer;
    }
    throw std::invalid_argument("unsupported architecture/config pair " +
                                std::string(architecture) + "/" + std::string(model_type));
}

std::string_view architecture_name(Architecture architecture) noexcept {
    switch (architecture) {
    case Architecture::Qwen3_5:
        return "Qwen3_5ForCausalLM";
    case Architecture::Qwen3_5Moe:
        return "Qwen3_5MoeForCausalLM";
    case Architecture::Qwen4Exp:
        return "Qwen4ExpForCausalLM";
    case Architecture::Inkling2Loop:
        return "Inkling2LoopForCausalLM";
    case Architecture::NemoChonk:
        return "NemoChonkForCausalLM";
    case Architecture::MuseGlimmer:
        return "MuseGlimmerForConditionalGeneration";
    }
    return {};
}

} // namespace infernix::models
