#include "models/hy4_flash/dfly/checkpoint.h"

namespace infernix::models::hy4_flash::dfly {
namespace {

std::string fingerprint(const artifact::Directory& directory, const std::string& which, const std::string& recipe) {
    const auto found = directory.provenance.find("source_fingerprint");
    if (found == directory.provenance.end() || !found->is_string()) {
        throw artifact::ArtifactError(which + " does not say which checkpoint it was made from: another version of the converter wrote it. Convert it "
                                      "again (python3 -m tools.convert --recipe " + recipe + "), or serve without drafts (--spec off)");
    }
    return found->get<std::string>();
}

} // namespace

void require_same_checkpoint(const artifact::Directory& model, const artifact::Directory& drafter, const std::string& file) {
    const std::string which = "the drafter " + file;
    if (fingerprint(model, "Hy4.1 Flash: the model", "hy4_1_flash_nvfp4") != fingerprint(drafter, "Hy4.1 Flash: " + which, "hy4_1_flash_dfly --components dfly")) {
        throw artifact::ArtifactError("Hy4.1 Flash: " + which + " was made from another checkpoint than the model. Convert it from the model's (python3 -m "
                                      "tools.convert --recipe hy4_1_flash_dfly --components dfly), name another (--spec dflash2 --draft-tokens auto --draft-model FILE), or serve "
                                      "without drafts (--spec off)");
    }
}

} // namespace infernix::models::hy4_flash::dfly
