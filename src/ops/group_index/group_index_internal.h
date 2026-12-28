#pragma once

// Stages of group_index_select (include/infernix/ops/group_index.h).

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops::detail {

inline constexpr int kPriorGroups = 511; // scored groups a query keeps; its own group comes on top

inline void group_index_require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("group index: ") + message); }
}

/// Where group_index_select leaves the scores of its last pass, for tests: relative column c's group g at
/// workspace + offset + 4 (c * stride + g). A call of at most 128 columns is one pass.
struct GroupScorePlace {
    std::size_t offset;
    int stride;
};
[[nodiscard]] GroupScorePlace group_index_score_place(std::int32_t columns, std::int32_t max_context);

/// Bytes of group_topk's scratch for `columns` columns.
[[nodiscard]] std::size_t group_topk_state_bytes(int columns);

/// Selection for `rows` x `columns` scored columns: relative column r * columns + c is absolute column
/// (first_row + r) * width + first_column + c, its scores at scores[relative * stride + g] for g < n =
/// positions[absolute] / 4 (untouched and unread when n <= 511). Writes the absolute column's 512 list
/// entries and its count.
void group_topk(const std::int32_t* positions, int width, int first_row, int rows, int first_column,
                int columns, const float* scores, int stride, int max_groups, void* state,
                std::int32_t* groups, std::int32_t* counts, cudaStream_t stream);

} // namespace infernix::ops::detail
