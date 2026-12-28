#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/**
 * Op: independent hyper-connection (iHC) residual streams, S = 4.
 *
 * A residual R holds S streams of H features per column, stream-major: R[s*H + d, t] is feature d of
 * stream s (the layout of hyper_connection_expand, which builds the first residual). One sub-block
 * (attention or MLP) of a column is
 *
 *   k       = (mean over all S*H values of R^2 + mixer_eps)^-1/2          one norm for the four streams
 *   m[i]    = k * sum_j fn[j, i] R[j]                                      i < 2S
 *   a[s]    = sigmoid(m[s] scale[0] + base[s]) + gate_eps                  one scalar per stream
 *   g[s]    = magnitude * sigmoid(m[S+s] scale[1] + base[S+s]) + gate_eps
 *   u[d]    = sum_s a[s] R[s*H + d]
 *   x[d]    = u[d] (mean u^2 + norm_eps)^-1/2 norm[d]                      -> ihc_read
 *   y       = Block(x)                                                     (the caller)
 *   yn[d]   = y[d] (mean y^2 + norm_eps)^-1/2 post_norm[d]                 the sandwich norm
 *   R'[j]   = bf16(R[s*H + d] + g[s] yn[d])                                -> ihc_write
 *
 * and the last residual collapses into one stream with a mixer of S rows (base [S], scale [1]):
 *
 *   x[d]    = u[d] (mean u^2 + norm_eps)^-1/2 norm[d], u from a[s] = sigmoid(m[s] scale[0] + base[s]) + gate_eps
 *
 * This is not hyper_connection_mix (per-stream norms, per-feature gates through a low-rank pair).
 *
 * Numeric: the mixer is FP32 and every intermediate is evaluated in FP32; u, yn and k are private and
 * never rounded to BF16 (the model's own code rounds u before its norm). mean u^2 comes from the FP32 inner
 * products of the streams: streams that nearly cancel in u cost it accuracy, about one BF16 step of x where u
 * is 1/40 of them. The rounded R' is state: a call that writes and then reads computes a, g and x
 * from the stored R'. The oracle is the formula in FP64. A column's bits do not depend on T, on the
 * other columns, or on whether the write and read run as one call or two.
 *
 * Supported domain: S = 4, H = 3072, every positive T; contiguous 16-byte-aligned tensors.
 */
struct IhcMixer {
    Tensor fn;    ///< FP32 [S*H, 2S] (row i of the checkpoint's hc_fn contiguous); [S*H, S] to collapse
    Tensor base;  ///< FP32 [2S]; [S] to collapse
    Tensor scale; ///< FP32 [2]; [1] to collapse
};

struct IhcParams {
    float mixer_eps = 1e-5F; ///< inside the shared norm (the model's rms_norm_eps)
    float norm_eps  = 1e-5F; ///< inside the input and sandwich RMSNorms
    float gate_eps  = 1e-6F; ///< hc_eps
    float magnitude = 2.0F;  ///< hc_magnitude
};

/// A sub-block's pending output: y = output (+ addend), BF16 [H, T] each. `addend` (nullable) lets a
/// two-branch block (routed plus shared experts) skip a separate addition; the sum is formed in FP32.
struct IhcUpdate {
    const Tensor* output    = nullptr;
    const Tensor* addend    = nullptr;
    const Tensor* post_norm = nullptr; ///< BF16 [H]
    const Tensor* gains     = nullptr; ///< FP32 [S, T], from this sub-block's read
};

/// Caller-owned scratch for every T in [1, max_tokens], for every call below.
[[nodiscard]] std::size_t ihc_workspace_capacity_bytes(std::int32_t max_tokens);

/// x (BF16 [H, T], normalized: the block's input) and gains (FP32 [S, T]) from the residual.
/// `update`, when not null, is applied first: the residual is updated in place, then read, in one pass
/// over it. gains may be update->gains, and x may be update->output or addend: they are read first.
void ihc_read(Tensor& residual, const IhcUpdate* update, const IhcMixer& mixer, const Tensor& norm,
              const IhcParams& params, Tensor& x, Tensor& gains, WorkspaceArena& workspace,
              cudaStream_t stream);

/// The update alone, for a residual that something else reads next (an Engram layer).
void ihc_write(Tensor& residual, const IhcUpdate& update, const IhcParams& params,
               WorkspaceArena& workspace, cudaStream_t stream);

/// The final collapse and the model's output norm: out BF16 [H, T]. `update` as in ihc_read (the
/// residual is updated in place).
void ihc_collapse(Tensor& residual, const IhcUpdate* update, const IhcMixer& head, const Tensor& norm,
                  const IhcParams& params, Tensor& out, WorkspaceArena& workspace, cudaStream_t stream);

} // namespace infernix::ops
