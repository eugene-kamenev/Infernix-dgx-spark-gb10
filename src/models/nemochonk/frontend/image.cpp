// Pixtral / Mistral3 image decoding, resizing, CLIP normalization, and CHW patch extraction.

#include "models/nemochonk/frontend/image.h"

#include "media/decode/decode.h"
#include "media/decode/resize.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace infernix::models::nemochonk::frontend {
namespace {

std::uint16_t to_bf16(float value) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7FFFU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

constexpr std::uint64_t mix64(std::uint64_t state, std::uint64_t value) noexcept {
    state ^= value + 0x9e3779b97f4a7c15ULL + (state << 6U) + (state >> 2U);
    state *= 0xbf58476d1ce4e5b9ULL;
    return state ^ (state >> 31U);
}

// CLIP normalization LUT: ((v / 255.0) - mean[c]) / std[c] in FP32 -> BF16.
// Matches PixtralImageProcessor defaults:
//   mean = [0.48145466, 0.4578275, 0.40821073]
//   std  = [0.26862954, 0.26130258, 0.27577711]
const std::array<std::array<std::uint16_t, 256>, 3>& clip_lut() {
    static const std::array<std::array<std::uint16_t, 256>, 3> lut = [] {
        constexpr double kMean[3] = {0.48145466, 0.4578275, 0.40821073};
        constexpr double kStd[3]  = {0.26862954, 0.26130258, 0.27577711};
        std::array<std::array<std::uint16_t, 256>, 3> out{};
        for (int c = 0; c < 3; ++c) {
            for (int v = 0; v < 256; ++v) {
                const double norm = (static_cast<double>(v) / 255.0 - kMean[c]) / kStd[c];
                out[c][v]         = to_bf16(static_cast<float>(norm));
            }
        }
        return out;
    }();
    return lut;
}

media::decode::Policy decode_policy(const std::function<void()>& checkpoint) {
    media::decode::Policy policy;
    policy.keep_alpha = false; // matches PIL Image.convert("RGB")
    policy.checkpoint = checkpoint;
    return policy;
}

[[noreturn]] void refuse_decode(const media::decode::Error& error) {
    throw RequestError(error.kind() == media::decode::ErrorKind::BudgetExceeded
                           ? RequestErrorKind::MediaBudgetExceeded
                           : RequestErrorKind::InvalidMedia,
                       std::string("nemochonk image: ") + error.what());
}

struct TargetGrid {
    std::int32_t out_height   = 0;
    std::int32_t out_width    = 0;
    std::int32_t patch_height = 0;
    std::int32_t patch_width  = 0;
    bool over_budget          = false;
};

TargetGrid compute_pixtral_grid(std::int32_t width, std::int32_t height, const VisionConfig& config,
                                std::uint32_t max_merged_tokens, std::uint32_t max_long_side) {
    if (width <= 0 || height <= 0) {
        throw RequestError(RequestErrorKind::InvalidMedia, "nemochonk image: empty image");
    }
    const std::int32_t p    = static_cast<std::int32_t>(config.patch_size);
    const std::int32_t m    = static_cast<std::int32_t>(config.spatial_merge_size);
    const std::int32_t cell = p * m;
    std::int32_t max_edge   = static_cast<std::int32_t>(config.max_image_size);
    if (max_long_side != 0 && static_cast<std::int32_t>(max_long_side) < max_edge) {
        max_edge = std::max(cell, static_cast<std::int32_t>(max_long_side));
    }
    // PixtralImageProcessor.get_resize_output_image_size with merge-aligned cell = p * m:
    double h          = static_cast<double>(height);
    double w          = static_cast<double>(width);
    const double ratio = std::max(h / max_edge, w / max_edge);
    if (ratio > 1.0) {
        h = std::max(1.0, std::floor(h / ratio));
        w = std::max(1.0, std::floor(w / ratio));
    }
    const std::int32_t max_cells_edge = std::max<std::int32_t>(1, max_edge / cell);
    std::int32_t hm = std::min(max_cells_edge, std::max<std::int32_t>(1, (static_cast<std::int32_t>(h) - 1) / cell + 1));
    std::int32_t wm = std::min(max_cells_edge, std::max<std::int32_t>(1, (static_cast<std::int32_t>(w) - 1) / cell + 1));

    bool over_budget = false;
    if (max_merged_tokens > 0 &&
        static_cast<std::uint64_t>(hm) * static_cast<std::uint64_t>(wm) > max_merged_tokens) {
        over_budget       = true;
        const double beta = std::sqrt((static_cast<double>(hm) * static_cast<double>(wm)) /
                                      static_cast<double>(max_merged_tokens));
        hm = std::max<std::int32_t>(1, static_cast<std::int32_t>(std::floor(hm / beta)));
        wm = std::max<std::int32_t>(1, static_cast<std::int32_t>(std::floor(wm / beta)));
        while (static_cast<std::uint64_t>(hm) * static_cast<std::uint64_t>(wm) > max_merged_tokens) {
            if (hm >= wm && hm > 1) { --hm; } else if (wm > 1) { --wm; } else { break; }
        }
    }
    return TargetGrid{
        .out_height   = hm * cell,
        .out_width    = wm * cell,
        .patch_height = hm * m,
        .patch_width  = wm * m,
        .over_budget  = over_budget,
    };
}

std::uint64_t hash_patches(std::int32_t hp, std::int32_t wp, const std::vector<std::uint16_t>& words) {
    std::uint64_t h = 0x6e656d6f63686e6bULL; // "nemochnk"
    h               = mix64(h, static_cast<std::uint64_t>(hp));
    h               = mix64(h, static_cast<std::uint64_t>(wp));
    std::size_t i   = 0;
    for (; i + 4 <= words.size(); i += 4) {
        const std::uint64_t w = std::uint64_t{words[i]} | (std::uint64_t{words[i + 1]} << 16U) |
                                (std::uint64_t{words[i + 2]} << 32U) | (std::uint64_t{words[i + 3]} << 48U);
        h = mix64(h, w);
    }
    for (; i < words.size(); ++i) { h = mix64(h, words[i]); }
    return mix64(h, words.size());
}

} // namespace

PixtralImageGrid inspect_pixtral_image_grid(const OwnedMedia& media, const VisionConfig& config,
                                            std::uint32_t max_merged_tokens,
                                            const std::function<void()>& checkpoint) {
    if (media.kind != MediaKind::Image) {
        throw RequestError(RequestErrorKind::InvalidMedia, "nemochonk: only image inputs are supported");
    }
    media::decode::ImageInfo info;
    try {
        info = media::decode::inspect_image(media.bytes, decode_policy(checkpoint));
    } catch (const media::decode::Error& error) {
        refuse_decode(error);
    }
    const TargetGrid g =
        compute_pixtral_grid(info.width, info.height, config, max_merged_tokens, media.image_max_long_side);
    return PixtralImageGrid{
        .patch_height = g.patch_height,
        .patch_width  = g.patch_width,
        .merge_size   = static_cast<std::int32_t>(config.spatial_merge_size),
    };
}

PreparedVisionImage process_pixtral_image(const OwnedMedia& media, const VisionConfig& config,
                                          std::uint32_t max_merged_tokens,
                                          const std::function<void()>& checkpoint) {
    if (media.kind != MediaKind::Image) {
        throw RequestError(RequestErrorKind::InvalidMedia, "nemochonk: only image inputs are supported");
    }
    media::decode::Image image;
    try {
        image = media::decode::decode_image(media.bytes, decode_policy(checkpoint));
    } catch (const media::decode::Error& error) {
        refuse_decode(error);
    }
    const std::int32_t src_w = image.width;
    const std::int32_t src_h = image.height;
    const TargetGrid g =
        compute_pixtral_grid(src_w, src_h, config, max_merged_tokens, media.image_max_long_side);
    if (g.over_budget && media.image_resize_policy == ImageResizePolicy::RejectOversized) {
        throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                           "nemochonk image: " + std::to_string(src_w) + " x " + std::to_string(src_h) +
                               " exceeds --vision-max-merged (" + std::to_string(max_merged_tokens) +
                               ") and downsizing was refused");
    }
    if (image.width != g.out_width || image.height != g.out_height) {
        image = media::decode::resize_bicubic(image, g.out_width, g.out_height, checkpoint);
    }

    const std::int32_t p    = static_cast<std::int32_t>(config.patch_size);
    const std::int32_t pp   = p * p;
    const std::int32_t feat = 3 * pp;
    const std::int32_t np   = g.patch_height * g.patch_width;
    auto patches            = std::make_shared<std::vector<std::uint16_t>>(
        static_cast<std::size_t>(feat) * static_cast<std::size_t>(np));
    const auto& lut         = clip_lut();
    std::uint16_t* dst      = patches->data();

    // Extract patches in CHW order [3, patch_size, patch_size] matching Conv2d weight [H_v, 3, 14, 14].
    for (std::int32_t pr = 0; pr < g.patch_height; ++pr) {
        if (checkpoint) { checkpoint(); }
        const std::int32_t y0 = pr * p;
        for (std::int32_t pc = 0; pc < g.patch_width; ++pc) {
            const std::int32_t x0 = pc * p;
            for (std::int32_t c = 0; c < 3; ++c) {
                const auto& clut = lut[c];
                for (std::int32_t ky = 0; ky < p; ++ky) {
                    const std::uint8_t* row =
                        image.rgb.data() +
                        (static_cast<std::size_t>(y0 + ky) * static_cast<std::size_t>(g.out_width) +
                         static_cast<std::size_t>(x0)) *
                            3U;
                    for (std::int32_t kx = 0; kx < p; ++kx) {
                        *dst++ = clut[row[static_cast<std::size_t>(kx) * 3U + static_cast<std::size_t>(c)]];
                    }
                }
            }
        }
    }

    PreparedVisionImage out;
    out.patch_height  = g.patch_height;
    out.patch_width   = g.patch_width;
    out.merge_size    = static_cast<std::int32_t>(config.spatial_merge_size);
    out.source_width  = src_w;
    out.source_height = src_h;
    out.content_hash  = hash_patches(g.patch_height, g.patch_width, *patches);
    out.patches       = std::move(patches);
    return out;
}

namespace {

struct MediaCacheKey {
    std::uint64_t hash_a             = 0;
    std::uint64_t hash_b             = 0;
    std::size_t byte_len             = 0;
    std::uint32_t max_merged_tokens  = 0;
    std::uint32_t max_long_side      = 0;
    std::uint32_t patch_size         = 0;
    std::uint32_t merge_size         = 0;
    std::uint32_t max_image_size     = 0;
    std::uint8_t resize_policy       = 0;

    bool operator==(const MediaCacheKey&) const noexcept = default;
};

struct MediaCacheKeyHash {
    std::size_t operator()(const MediaCacheKey& k) const noexcept {
        std::uint64_t h = k.hash_a ^ (k.hash_b * 0x9e3779b97f4a7c15ULL);
        h               = mix64(h, k.byte_len);
        h               = mix64(h, (std::uint64_t{k.max_merged_tokens} << 32U) | k.max_long_side);
        h               = mix64(h, (std::uint64_t{k.patch_size} << 32U) | (std::uint64_t{k.merge_size} << 16U) |
                                       k.resize_policy);
        return static_cast<std::size_t>(mix64(h, k.max_image_size));
    }
};

MediaCacheKey make_media_cache_key(const OwnedMedia& media, const VisionConfig& config,
                                   std::uint32_t max_merged_tokens) noexcept {
    std::uint64_t ha     = 0x6e656d6f63686e6bULL;
    std::uint64_t hb     = 0xcbf29ce484222325ULL;
    const auto* data     = media.bytes.data();
    const std::size_t n  = media.bytes.size();
    std::size_t i        = 0;
    for (; i + 8U <= n; i += 8U) {
        std::uint64_t w = 0;
        std::memcpy(&w, data + i, sizeof(w));
        ha = mix64(ha, w);
        hb ^= w;
        hb *= 0x100000001b3ULL;
        hb = std::rotl(hb, 27);
    }
    if (i < n) {
        std::uint64_t tail = 0;
        std::memcpy(&tail, data + i, n - i);
        ha = mix64(ha, tail ^ (std::uint64_t{n - i} << 56U));
        hb ^= tail;
        hb *= 0x100000001b3ULL;
    }
    ha = mix64(ha, n);
    hb = mix64(hb, n ^ 0x517cc1b727220a95ULL);
    return MediaCacheKey{
        .hash_a            = ha,
        .hash_b            = hb,
        .byte_len          = n,
        .max_merged_tokens = max_merged_tokens,
        .max_long_side     = media.image_max_long_side,
        .patch_size        = config.patch_size,
        .merge_size        = config.spatial_merge_size,
        .max_image_size    = config.max_image_size,
        .resize_policy     = static_cast<std::uint8_t>(media.image_resize_policy),
    };
}

} // namespace

struct PixtralMediaCache::Impl {
    struct Entry {
        MediaCacheKey key;
        PreparedVisionImage image;
        std::size_t bytes = 0;
    };

    explicit Impl(std::size_t cap_bytes, std::uint32_t threads)
        : capacity_bytes(cap_bytes), preprocess_threads(threads) {}

    mutable std::mutex mutex;
    std::size_t capacity_bytes       = 0;
    std::size_t retained_bytes       = 0;
    std::uint32_t preprocess_threads = 0;
    std::uint64_t hits               = 0;
    std::uint64_t misses             = 0;
    std::uint64_t evictions          = 0;
    std::uint64_t oversize_bypasses  = 0;
    std::list<Entry> lru;
    std::unordered_map<MediaCacheKey, std::list<Entry>::iterator, MediaCacheKeyHash> index;
};

PixtralMediaCache::PixtralMediaCache(std::size_t capacity_bytes, std::uint32_t preprocess_threads)
    : impl_(std::make_unique<Impl>(capacity_bytes, preprocess_threads)) {}

PixtralMediaCache::~PixtralMediaCache() = default;

PreparedVisionImage PixtralMediaCache::process_or_get(const OwnedMedia& media,
                                                      const VisionConfig& config,
                                                      std::uint32_t max_merged_tokens,
                                                      const std::function<void()>& checkpoint,
                                                      bool* cache_hit) {
    if (cache_hit != nullptr) { *cache_hit = false; }
    if (media.kind != MediaKind::Image || impl_->capacity_bytes == 0U) {
        return process_pixtral_image(media, config, max_merged_tokens, checkpoint);
    }
    const MediaCacheKey key = make_media_cache_key(media, config, max_merged_tokens);
    {
        std::lock_guard lock(impl_->mutex);
        const auto it = impl_->index.find(key);
        if (it != impl_->index.end()) {
            impl_->lru.splice(impl_->lru.begin(), impl_->lru, it->second);
            ++impl_->hits;
            if (cache_hit != nullptr) { *cache_hit = true; }
            return it->second->image;
        }
        ++impl_->misses;
    }

    PreparedVisionImage built = process_pixtral_image(media, config, max_merged_tokens, checkpoint);
    const std::size_t payload_bytes =
        built.patches ? built.patches->size() * sizeof(std::uint16_t) : 0U;
    PreparedVisionImage stored = built;
    stored.first_token         = 0U;
    stored.token_count         = 0U;

    {
        std::lock_guard lock(impl_->mutex);
        if (payload_bytes > impl_->capacity_bytes) {
            ++impl_->oversize_bypasses;
            return built;
        }
        const auto existing = impl_->index.find(key);
        if (existing != impl_->index.end()) {
            impl_->lru.splice(impl_->lru.begin(), impl_->lru, existing->second);
            return existing->second->image;
        }
        while (!impl_->lru.empty() &&
               impl_->retained_bytes + payload_bytes > impl_->capacity_bytes) {
            const auto& victim = impl_->lru.back();
            impl_->retained_bytes =
                impl_->retained_bytes >= victim.bytes ? impl_->retained_bytes - victim.bytes : 0U;
            impl_->index.erase(victim.key);
            impl_->lru.pop_back();
            ++impl_->evictions;
        }
        impl_->lru.push_front(Impl::Entry{key, std::move(stored), payload_bytes});
        impl_->index.emplace(key, impl_->lru.begin());
        impl_->retained_bytes += payload_bytes;
    }
    return built;
}

PixtralImageGrid PixtralMediaCache::inspect_or_get_grid(const OwnedMedia& media,
                                                        const VisionConfig& config,
                                                        std::uint32_t max_merged_tokens,
                                                        const std::function<void()>& checkpoint) {
    if (media.kind == MediaKind::Image && impl_->capacity_bytes > 0U) {
        const MediaCacheKey key = make_media_cache_key(media, config, max_merged_tokens);
        std::lock_guard lock(impl_->mutex);
        const auto it = impl_->index.find(key);
        if (it != impl_->index.end()) {
            impl_->lru.splice(impl_->lru.begin(), impl_->lru, it->second);
            return PixtralImageGrid{
                .patch_height = it->second->image.patch_height,
                .patch_width  = it->second->image.patch_width,
                .merge_size   = it->second->image.merge_size,
            };
        }
    }
    return inspect_pixtral_image_grid(media, config, max_merged_tokens, checkpoint);
}

MediaCacheSummary PixtralMediaCache::summary() const noexcept {
    std::lock_guard lock(impl_->mutex);
    return MediaCacheSummary{
        .capacity_bytes      = impl_->capacity_bytes,
        .live_capacity_bytes = 0U,
        .retained_bytes      = impl_->retained_bytes,
        .live_bytes          = 0U,
        .entries             = impl_->lru.size(),
        .preprocess_threads  = impl_->preprocess_threads,
        .hits                = impl_->hits,
        .misses              = impl_->misses,
        .evictions           = impl_->evictions,
        .oversize_bypasses   = impl_->oversize_bypasses,
    };
}

} // namespace infernix::models::nemochonk::frontend
