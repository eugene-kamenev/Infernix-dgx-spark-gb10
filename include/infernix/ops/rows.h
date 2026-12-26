#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace infernix::ops {

/// Splits the rows of a contiguous BF16 [R, T] tensor into contiguous BF16 [r_i, T] tensors in
/// order: output i receives rows [sum_{j<i} r_j, sum_{j<=i} r_j). Exact copy; at most 8 outputs.
void split_rows(const Tensor& in, std::span<Tensor* const> outs, cudaStream_t stream);

/// The inverse of split_rows: the contiguous BF16 [sum r_i, T] output receives rows
/// [sum_{j<i} r_j, sum_{j<=i} r_j) from inputs[i] ([r_i, T] contiguous). Exact copy; at most 8
/// inputs. (DeepSeek-V4.1's grouped output projection: the 8 [1024, T] group outputs are joined
/// into the [8192, T] input of output_b.)
void join_rows(std::span<const Tensor* const> ins, Tensor& out, cudaStream_t stream);

/// out[:, i] = in[:, columns[i]] for contiguous BF16 [R, T] in and [R, N] out; columns is I32 [N].
void gather_columns(const Tensor& in, const Tensor& columns, Tensor& out, cudaStream_t stream);

} // namespace infernix::ops
