#include "models/muse_glimmer/vision/video_codec.h"

#include <stdexcept>

namespace infernix::models::muse_glimmer::vision {

PreparedMedia prepare_encoded_video(std::span<const std::uint8_t>, media::decode::Policy,
                                   CpuMediaLimits) {
    throw std::runtime_error("Muse Glimmer video decoding is not wired to decode_selected_video on this branch");
}
} // namespace infernix::models::muse_glimmer::vision
