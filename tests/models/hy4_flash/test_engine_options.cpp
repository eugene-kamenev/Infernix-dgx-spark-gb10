// What the engine makes of its common options for Hy4.1 Flash: which defaults change, and what it refuses because the model
// does not have it. No model file is read.

#include "runtime/engine/hy4_flash_instance.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace infernix;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) { std::cerr << "FAIL " << what << '\n', ++failures; }
}

EngineOptions options() {
    EngineOptions out;
    out.artifact_path = "model.infernix";
    return out;
}

void refused(const char* what, void (*change)(EngineOptions&)) {
    auto asked = options();
    change(asked);
    try {
        (void)runtime::normalize_hy4_flash_options(asked);
        check(false, std::string("not refused: ") + what);
    } catch (const std::invalid_argument&) {}
}

void score(EngineOptions& o) { o.purpose = EnginePurpose::CausalScoring; }

// Scoring: one window, no drafter and no kept conversations, whether or not a drafter lies beside the model.
void scoring() {
    const auto directory = std::filesystem::temp_directory_path() / "infernix_hy4_flash_engine_options_test";
    std::filesystem::create_directories(directory);
    auto asked          = options();
    asked.artifact_path = directory / "model.infernix";
    std::ofstream(directory / "model.infernix.dfly") << "a drafter";
    check(runtime::normalize_hy4_flash_options(asked).speculative.backend == SpeculativeBackend::DFlash2, "replies use the drafter beside the model");
    asked.purpose     = EnginePurpose::CausalScoring;
    asked.max_context = 4096;
    const auto once = runtime::normalize_hy4_flash_options(asked), twice = runtime::normalize_hy4_flash_options(once); // as the Engine does
    std::filesystem::remove_all(directory);
    for (const auto& o : {once, twice}) {
        check(o.speculative.backend == SpeculativeBackend::None && o.speculative.draft_model.empty(), "scoring loads no drafter");
        check(!o.context_cache.enabled && o.context_cache.hybrid.device_snapshot_slots == 0U, "scoring keeps no checkpoints");
        check(o.kv_capacity.explicit_tokens == 4096 && o.max_concurrency == 1 && o.prefill_chunk == 4096, "scoring holds one window");
    }
    refused("a drafter for scoring", [](EngineOptions& o) { score(o), o.speculative.backend = SpeculativeBackend::DFlash2; });
    refused("--spec auto for scoring", [](EngineOptions& o) { score(o), o.speculative.backend_auto = true; });
    refused("an automatic draft length for scoring", [](EngineOptions& o) { score(o), o.speculative.draft_tokens_auto = true; });
    refused("a draft threshold for scoring", [](EngineOptions& o) { score(o), o.speculative.draft_min_p = 0.5F; });
    refused("a draft tree for scoring", [](EngineOptions& o) { score(o), o.speculative.draft_tree_nodes[0] = 4; });
    refused("n-gram drafts for scoring", [](EngineOptions& o) { score(o), o.speculative.ngram_draft_tokens = 4; });
    refused("kept conversations for scoring", [](EngineOptions& o) { score(o), o.kv_capacity = KvCapacityPolicy::explicit_capacity(2 * o.max_context); });
    refused("checkpoints for scoring", [](EngineOptions& o) { score(o), o.context_cache.hybrid.device_snapshot_slots = 4; });
    refused("lossless scoring", [](EngineOptions& o) { score(o), o.lossless = true; });
    refused("reference scoring", [](EngineOptions& o) { score(o), o.reference = true; });
    refused("an FP8 cache for scoring", [](EngineOptions& o) { score(o), o.kv_cache = KvCacheStorage::Fp8E4M3Row256; });
}

} // namespace

int main() {
    const auto plain = runtime::normalize_hy4_flash_options(options());
    check(plain.pending_timeout_ms == 600000, "a waiting request may wait for whole replies");
    check(plain.max_concurrency == 1, "one request at a time");
    auto asked                     = options();
    asked.pending_timeout_explicit = true; // for the common default's own value
    check(runtime::normalize_hy4_flash_options(asked).pending_timeout_ms == asked.pending_timeout_ms, "a time limit that was asked for stays");

    // The capacity is conversations times context, in 32 bits: a product that wraps would plan for less than was asked.
    refused("a context of no tokens", [](EngineOptions& o) {
        o.max_context = 0;
        o.kv_capacity = KvCapacityPolicy::automatic();
    });
    refused("a context of no tokens beside a capacity", [](EngineOptions& o) {
        o.max_context = 0;
        o.kv_capacity = KvCapacityPolicy::explicit_capacity(4096);
    });
    refused("three conversations whose tokens wrap", [](EngineOptions& o) {
        o.max_context = 0x55555556U;
        o.kv_capacity = KvCapacityPolicy::automatic();
    });
    asked             = options();
    asked.max_context = 131008;
    asked.kv_capacity = KvCapacityPolicy::automatic();
    const auto wide   = runtime::normalize_hy4_flash_options(asked);
    check(wide.kv_capacity.explicit_tokens == 3 * 131008 && runtime::normalize_hy4_flash_options(wide).kv_capacity.explicit_tokens == 3 * 131008,
          "three conversations of the longest context, also when normalized twice");

    refused("a LoRA adapter", [](EngineOptions& o) { o.lora_path = "a.safetensors"; });
    refused("a chat template", [](EngineOptions& o) { o.chat_template_path = "chat.jinja"; });
    refused("YaRN", [](EngineOptions& o) { o.rope_yarn_factor = 2; });
    refused("a script ban", [](EngineOptions& o) { o.ban_cjk = true; });
    refused("a cache in another format", [](EngineOptions& o) { o.kv_cache = KvCacheStorage::Int8Group64; });
    refused("BF16 logits", [](EngineOptions& o) { o.logits_dtype = LogitsDtype::BF16; });
    refused("another INT8 prompt kernel", [](EngineOptions& o) { o.original_int8_prefill_kernel = true; });
    refused("another NVFP4 prompt kernel", [](EngineOptions& o) { o.original_nvfp4_prefill_kernel = true; });
    refused("W4 weights", [](EngineOptions& o) { o.w4_weights = true; });
    refused("another model's drafter", [](EngineOptions& o) { o.speculative.backend = SpeculativeBackend::Mtp; });
    refused("a drafter that is not there", [](EngineOptions& o) { o.speculative.backend = SpeculativeBackend::DFlash2; });
    refused("a drafter's file alone", [](EngineOptions& o) { o.speculative.draft_model = "model.dfly"; });
    refused("n-gram drafts", [](EngineOptions& o) { o.speculative.ngram_draft_tokens = 4; });
    refused("vision", [](EngineOptions& o) { o.enable_vision = true; });
    refused("the lossless route", [](EngineOptions& o) { o.lossless = true; });
    scoring();
    std::cout << (failures == 0 ? "OK" : "FAIL") << " Hy4.1 Flash engine options\n";
    return failures == 0 ? 0 : 1;
}
