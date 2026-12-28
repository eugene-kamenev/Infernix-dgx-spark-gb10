#include "models/hy4_flash/matrices.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "infernix/ops/linear.h"

#include <optional>
#include <stdexcept>
#include <utility>

namespace infernix::models::hy4_flash {
namespace {

bool has_kernel(QType format, std::uint64_t rows, std::uint64_t columns) {
    try {
        (void)ops::linear_workspace_capacity_bytes(format, static_cast<std::int32_t>(rows), static_cast<std::int32_t>(columns),
                                                   ops::LinearPolicy::A16Only, 1, 1);
        return true;
    } catch (const std::invalid_argument&) { return false; }
}

} // namespace

std::uint64_t MatrixDemand::rows() const {
    std::uint64_t out = 0;
    for (const auto& part : parts) { out += part.rows; }
    return out;
}

std::vector<MatrixDemand> text_matrices(const Config& c, std::uint32_t layers) {
    constexpr std::uint64_t h = kHidden, w = kExpertWidth;
    std::vector<MatrixDemand> out;
    const auto add = [&](MatrixUse use, std::vector<MatrixPart> parts, std::uint64_t columns) {
        out.push_back({std::move(parts), columns, use});
    };
    using enum MatrixUse;
    add(Rows, {{"text/token_embedding", c.vocab_size}}, h);
    add(Head, {{"text/output_head", c.vocab_size}}, h);
    for (std::uint32_t i = 0; i < layers; ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/", a = p + "attention/";
        const std::uint64_t heads = static_cast<std::uint64_t>(c.heads(i)), values = heads * kHeadWidth;
        add(Linear, {{a + "q_a", kQueryLatent}}, h);
        add(Linear, {{a + "q_b", values}}, kQueryLatent);
        add(Linear, {{a + "kv_a", kKeyValueWidth}}, h);
        add(Latent, {{a + "key_b", heads * 192}}, 512);
        add(Latent, {{a + "value_b", values}}, 512);
        add(Linear, {{a + "output_gate", values}}, h);
        add(Linear, {{a + "output", h}}, values);
        if (c.sparse(i)) {
            add(Selective, {{p + "indexer/query", 2048}}, kQueryLatent);
            add(Selective, {{p + "indexer/head_weights", 16}}, h);
            add(Selective, {{p + "indexer/token_key", 128}}, h);
        }
        if (c.dense_ffn[i]) {
            add(Linear, {{p + "mlp/gate", c.intermediate_size}, {p + "mlp/up", c.intermediate_size}}, h);
            add(Linear, {{p + "mlp/down", h}}, c.intermediate_size);
        } else {
            const std::string m = p + "moe/";
            add(Selective, {{m + "router", kExperts}}, h);
            add(Linear, {{m + "latent_down", w}}, h);
            add(Linear, {{m + "latent_up", h}}, w);
            add(Linear, {{m + "shared/gate", w}, {m + "shared/up", w}}, h);
            add(Linear, {{m + "shared/down", h}}, w);
        }
        if (c.engram_index(i) >= 0) {
            add(Linear, {{p + "engram/key", kStreams * h}, {p + "engram/value", h}}, kEngramHeads * kEngramWidth);
        }
    }
    return out;
}

bool takes(const MatrixDemand& matrix, QType format) {
    if (format != QType::BF16 && format != QType::FP8_E4M3FN_ROW_BF16) { return false; }
    switch (matrix.use) {
    case MatrixUse::Selective: return format == QType::BF16;
    case MatrixUse::Rows:
    case MatrixUse::Latent: return true;
    case MatrixUse::Head: return ops::linear_fp32_output(format) && has_kernel(format, matrix.rows(), matrix.columns);
    case MatrixUse::Linear: return has_kernel(format, matrix.rows(), matrix.columns);
    }
    return false;
}

std::vector<StoredMatrix> stored_matrices(const artifact::Reader& reader, std::span<const MatrixDemand> matrices) {
    std::vector<StoredMatrix> out;
    const auto& bindings = reader.directory().bindings;
    for (const auto& matrix : matrices) {
        std::optional<QType> format;
        for (const auto& part : matrix.parts) {
            const auto found = bindings.find(part.name);
            if (found == bindings.end()) { throw artifact::ArtifactError("missing logical parameter " + part.name); }
            for (const auto& piece : found->second.parts) {
                const QType stored = reader.geometry(piece.object).format;
                if (!takes(matrix, stored)) {
                    throw artifact::ArtifactError(part.name + ": the program cannot compute this matrix in " +
                                                  std::string(artifact::format_name(stored)));
                }
                if (format.value_or(stored) != stored) {
                    throw artifact::ArtifactError(part.name + ": stored in another format than " + matrix.name() + ", with which it is one matrix");
                }
                format = stored;
            }
        }
        if (!format) { throw artifact::ArtifactError(matrix.name() + ": empty"); }
        out.push_back({matrix.name(), matrix.use, *format});
    }
    return out;
}

} // namespace infernix::models::hy4_flash
