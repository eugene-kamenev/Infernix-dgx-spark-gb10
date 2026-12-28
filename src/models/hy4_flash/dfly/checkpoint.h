#pragma once

#include "artifact/schema.h"

#include <string>

namespace infernix::models::hy4_flash::dfly {

/// The converter writes a fingerprint of the checkpoint into both files: a hash of its config, tensor list and samples of every
/// tensor. A drafter is trained for one model, and one of another would only guess badly, which nobody would notice. Throws
/// artifact::ArtifactError unless both files carry the same one. `file` names the drafter.
void require_same_checkpoint(const artifact::Directory& model, const artifact::Directory& drafter, const std::string& file);

} // namespace infernix::models::hy4_flash::dfly
