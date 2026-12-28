#pragma once

// The matrices the program computes with, and the formats it can compute them in. Loading refuses any other format before it
// reads a weight. The converter offers exactly these: tests/fixtures/hy4_flash/matrix_formats.txt holds both sides to one list.

#include "core/weight.h"
#include "models/hy4_flash/config.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace infernix::artifact {
class Reader;
}

namespace infernix::models::hy4_flash {

enum class MatrixUse : std::uint8_t {
    Rows,      ///< the token embedding: single rows are read
    Head,      ///< the output head: FP32 results
    Linear,    ///< ops::linear, BF16 results
    Latent,    ///< widened inside the attention kernel, which reads BF16 and row-scaled FP8
    Selective, ///< its products choose experts or token groups, so it stays as in the checkpoint: BF16
};

struct MatrixPart {
    std::string name; ///< of the stored parameter
    std::uint64_t rows = 0;
};

/// One matrix of a kernel. Its parts are stored parameters whose rows follow one another in one object.
struct MatrixDemand {
    std::vector<MatrixPart> parts;
    std::uint64_t columns = 0;
    MatrixUse use         = MatrixUse::Linear;

    [[nodiscard]] const std::string& name() const { return parts.front().name; }
    [[nodiscard]] std::uint64_t rows() const;
};

struct StoredMatrix {
    std::string name;
    MatrixUse use = MatrixUse::Linear;
    QType format  = QType::BF16;
};

[[nodiscard]] std::vector<MatrixDemand> text_matrices(const Config& config, std::uint32_t layers);
/// Whether the program can compute `matrix` in `format`. For Linear and Head the registered kernels decide.
[[nodiscard]] bool takes(const MatrixDemand& matrix, QType format);
/// The format each matrix is stored in. Throws artifact::ArtifactError, naming the matrix, for one the program cannot take.
[[nodiscard]] std::vector<StoredMatrix> stored_matrices(const artifact::Reader& reader, std::span<const MatrixDemand> matrices);

} // namespace infernix::models::hy4_flash
