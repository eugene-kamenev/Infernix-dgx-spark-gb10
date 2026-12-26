#pragma once

// Pixtral / Mistral3 image decoding, resizing, CLIP normalization, and CHW patch extraction.

#include "infernix/types.h"
#include "models/nemochonk/config.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace infernix::models::nemochonk {

struct PreparedVisionImage {
    std::int32_t patch_height  = 0; // H_p (positive multiple of spatial_merge_size)
    std::int32_t patch_width   = 0; // W_p (positive multiple of spatial_merge_size)
    std::int32_t merge_size    = 2;
    std::int32_t source_width  = 0;
    std::int32_t source_height = 0;
    std::uint32_t first_token  = 0; // index of first [IMG] token in prompt token_ids
    std::uint32_t token_count  = 0; // H_m * (W_m + 1) total tokens ([IMG], [IMG_BREAK], [IMG_END])
    std::uint64_t content_hash = 0; // 64-bit hash over grid + all normalized BF16 patch words
    // Contiguous host BF16 patches [C * patch_size * patch_size, H_p * W_p], CHW order per patch.
    std::shared_ptr<const std::vector<std::uint16_t>> patches;

    [[nodiscard]] std::int32_t merged_height() const noexcept { return patch_height / merge_size; }
    [[nodiscard]] std::int32_t merged_width() const noexcept { return patch_width / merge_size; }
    [[nodiscard]] std::int32_t merged_tokens() const noexcept { return merged_height() * merged_width(); }
};

namespace frontend {

// Decode, resize (bicubic, aspect-preserving, snapped to patch_size * spatial_merge_size),
// CLIP-normalize, and patchify one image into CHW BF16 patches.
[[nodiscard]] PreparedVisionImage
process_pixtral_image(const OwnedMedia& media, const VisionConfig& config,
                      std::uint32_t max_merged_tokens, const std::function<void()>& checkpoint = {});

// Fast geometry inspection (no pixel conversion) for count_tokens.
struct PixtralImageGrid {
    std::int32_t patch_height = 0;
    std::int32_t patch_width  = 0;
    std::int32_t merge_size   = 2;

    [[nodiscard]] std::uint32_t prompt_tokens() const noexcept {
        const auto hm = static_cast<std::uint32_t>(patch_height / merge_size);
        const auto wm = static_cast<std::uint32_t>(patch_width / merge_size);
        return hm * (wm + 1U);
    }
};

[[nodiscard]] PixtralImageGrid
inspect_pixtral_image_grid(const OwnedMedia& media, const VisionConfig& config,
                           std::uint32_t max_merged_tokens,
                           const std::function<void()>& checkpoint = {});

// Thread-safe content-addressed LRU cache of preprocessed Pixtral BF16 patch payloads so
// multi-turn multimodal histories avoid re-decoding and re-resizing unchanged images on every turn.
class PixtralMediaCache {
public:
    explicit PixtralMediaCache(std::size_t capacity_bytes, std::uint32_t preprocess_threads = 0);
    ~PixtralMediaCache();
    PixtralMediaCache(const PixtralMediaCache&)            = delete;
    PixtralMediaCache& operator=(const PixtralMediaCache&) = delete;

    [[nodiscard]] PreparedVisionImage
    process_or_get(const OwnedMedia& media, const VisionConfig& config,
                   std::uint32_t max_merged_tokens, const std::function<void()>& checkpoint = {},
                   bool* cache_hit = nullptr);

    [[nodiscard]] PixtralImageGrid
    inspect_or_get_grid(const OwnedMedia& media, const VisionConfig& config,
                        std::uint32_t max_merged_tokens,
                        const std::function<void()>& checkpoint = {});

    [[nodiscard]] MediaCacheSummary summary() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace frontend
} // namespace infernix::models::nemochonk
