// mHC (multi-head hyper-connection) mixing against an FP64 oracle
// (docs/maintainer/deepseek_v4_1-flash-design.md; DeepInfer v4_modules/mhc_ops.py + mhc_modeling.py,
// TileKernels mhc/). The oracle evaluates the closed formula in FP64 from the represented BF16
// residual/f and the FP32 parameters:
//
//   xf[t, w]      = R[w, t]                                  // decoded BF16, FP64
//   rms[t]        = rsqrt(mean_w(xf[t, w]^2) + norm_eps)
//   mixes[i, t]   = (sum_w fn[i, w] * xf[t, w]) * rms[t]     // [24, T], i < 24 = 2*S + S*S
//   pre[s, t]     = sigmoid(mixes[s, t] * scale[0] + base[s]) + pre_eps
//   post[s, t]    = sigmoid(mixes[S + s, t] * scale[1] + base[S + s]) * post_mult
//   comb[j, k, t] = mixes[2*S + j*S + k, t] * scale[2] + base[2*S + j*S + k]
//   P             = sinkhorn_single_pass(comb, sinkhorn_iters, sinkhorn_eps)
//   hc_pre:   out[d, t]       = sum_s pre[s, t] * R[s*H + d, t]
//   hc_post:  out[k*H + d, t] = post[k, t] * f[d, t] + sum_j P[j, k, t] * R[j*H + d, t]
//
// Layouts are the engine convention (ne[0] fastest): residual [S*H, T] at t*width + w; fn [C, S*H]
// at i*width + w; pre/post [S, T] at s + S*t; comb [S*S, T] at (j*S + k) + S*S*t; f/out [H, T] at
// d + H*t; out [S*H, T] at t*width + k*H + d.
//
// The Sinkhorn pass is the TileKernels mhc_sinkhorn_fwd one: softmax over k then + eps; divide by
// the column sum (over j) + eps; then (sinkhorn_iters - 1) times: divide by the row sum (over k)
// + eps, then by the column sum (over j) + eps.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace infernix::ops::test {

// Decode a represented BF16 value to FP64 (the storage rounding belongs to the Op's criterion).
inline double mhc_bf16_to_double(std::uint16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return static_cast<double>(f);
}

// The Sinkhorn pass over each token's S x S comb matrix. `comb` holds (j*S + k) + S*S*t.
inline std::vector<double> mhc_sinkhorn_oracle(std::vector<double> w, std::size_t streams,
                                               std::size_t cols, std::uint32_t iters, double eps) {
    const std::size_t S = streams;
    for (std::size_t t = 0; t < cols; ++t) {
        double* m = w.data() + S * S * t;
        // Softmax over k, then + eps.
        for (std::size_t j = 0; j < S; ++j) {
            double mx = m[j * S];
            for (std::size_t k = 1; k < S; ++k) mx = std::fmax(mx, m[j * S + k]);
            double sum = 0.0;
            for (std::size_t k = 0; k < S; ++k) {
                m[j * S + k] = std::exp(m[j * S + k] - mx);
                sum += m[j * S + k];
            }
            for (std::size_t k = 0; k < S; ++k) m[j * S + k] = m[j * S + k] / sum + eps;
        }
        // Column normalise over j (+ eps).
        for (std::size_t k = 0; k < S; ++k) {
            double sum = eps;
            for (std::size_t j = 0; j < S; ++j) sum += m[j * S + k];
            for (std::size_t j = 0; j < S; ++j) m[j * S + k] /= sum;
        }
        for (std::uint32_t it = 1; it < iters; ++it) {
            // Row normalise over k (+ eps), then column normalise over j (+ eps).
            for (std::size_t j = 0; j < S; ++j) {
                double sum = eps;
                for (std::size_t k = 0; k < S; ++k) sum += m[j * S + k];
                for (std::size_t k = 0; k < S; ++k) m[j * S + k] /= sum;
            }
            for (std::size_t k = 0; k < S; ++k) {
                double sum = eps;
                for (std::size_t j = 0; j < S; ++j) sum += m[j * S + k];
                for (std::size_t j = 0; j < S; ++j) m[j * S + k] /= sum;
            }
        }
    }
    return w;
}

struct MhcMixesOracle {
    std::vector<double> pre;   // [S, T]: s + S*t
    std::vector<double> post;  // [S, T]: s + S*t
    std::vector<double> comb;  // [S*S, T]: (j*S + k) + S*S*t, Sinkhorn-normalised
};

inline MhcMixesOracle mhc_mixes_oracle(const std::vector<std::uint16_t>& residual_bf16,
                                       const std::vector<float>& fn, const std::vector<float>& scale,
                                       const std::vector<float>& base, std::size_t streams,
                                       std::size_t hidden, std::size_t cols, double norm_eps,
                                       double pre_eps, double post_mult, std::uint32_t iters,
                                       double sinkhorn_eps) {
    const std::size_t width = streams * hidden;
    const std::size_t coefficients = 2 * streams + streams * streams;
    MhcMixesOracle out;
    out.pre.assign(streams * cols, 0.0);
    out.post.assign(streams * cols, 0.0);
    out.comb.assign(streams * streams * cols, 0.0);
    const auto sigmoid = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    std::vector<double> x(width);
    for (std::size_t t = 0; t < cols; ++t) {
        double sq = 0.0;
        for (std::size_t w = 0; w < width; ++w) {
            x[w] = mhc_bf16_to_double(residual_bf16[t * width + w]);
            sq += x[w] * x[w];
        }
        const double inv = 1.0 / std::sqrt(sq / static_cast<double>(width) + norm_eps);
        std::vector<double> mixes(coefficients, 0.0);
        for (std::size_t i = 0; i < coefficients; ++i) {
            double acc = 0.0;
            for (std::size_t w = 0; w < width; ++w)
                acc += static_cast<double>(fn[i * width + w]) * x[w];
            mixes[i] = acc * inv;
        }
        for (std::size_t s = 0; s < streams; ++s) {
            out.pre[s + streams * t] = sigmoid(mixes[s] * scale[0] + base[s]) + pre_eps;
            out.post[s + streams * t] =
                sigmoid(mixes[streams + s] * scale[1] + base[streams + s]) * post_mult;
        }
        for (std::size_t j = 0; j < streams; ++j)
            for (std::size_t k = 0; k < streams; ++k)
                out.comb[j * streams + k + streams * streams * t] =
                    mixes[2 * streams + j * streams + k] * scale[2] +
                    base[2 * streams + j * streams + k];
    }
    out.comb = mhc_sinkhorn_oracle(std::move(out.comb), streams, cols, iters, sinkhorn_eps);
    return out;
}

// hc_pre: out[d, t] = sum_s pre[s, t] * R[s*H + d, t]. `pre` is the FP32 op input.
inline std::vector<double> mhc_pre_apply_oracle(const std::vector<std::uint16_t>& residual_bf16,
                                                const std::vector<float>& pre, std::size_t streams,
                                                std::size_t hidden, std::size_t cols) {
    const std::size_t width = streams * hidden;
    std::vector<double> out(hidden * cols, 0.0);
    for (std::size_t t = 0; t < cols; ++t)
        for (std::size_t d = 0; d < hidden; ++d) {
            double acc = 0.0;
            for (std::size_t s = 0; s < streams; ++s)
                acc += static_cast<double>(pre[s + streams * t]) *
                       mhc_bf16_to_double(residual_bf16[t * width + s * hidden + d]);
            out[d + hidden * t] = acc;
        }
    return out;
}

// hc_post: out[k*H + d, t] = post[k, t] * f[d, t] + sum_j P[j, k, t] * R[j*H + d, t]. `post` and
// `comb` are the FP32 op inputs.
inline std::vector<double> mhc_post_oracle(const std::vector<std::uint16_t>& f_bf16,
                                           const std::vector<std::uint16_t>& residual_bf16,
                                           const std::vector<float>& post,
                                           const std::vector<float>& comb, std::size_t streams,
                                           std::size_t hidden, std::size_t cols) {
    const std::size_t width = streams * hidden;
    std::vector<double> out(width * cols, 0.0);
    for (std::size_t t = 0; t < cols; ++t)
        for (std::size_t k = 0; k < streams; ++k)
            for (std::size_t d = 0; d < hidden; ++d) {
                double acc = static_cast<double>(post[k + streams * t]) *
                             mhc_bf16_to_double(f_bf16[t * hidden + d]);
                for (std::size_t j = 0; j < streams; ++j)
                    acc += static_cast<double>(comb[(j * streams + k) + streams * streams * t]) *
                           mhc_bf16_to_double(residual_bf16[t * width + j * hidden + d]);
                out[t * width + k * hidden + d] = acc;
            }
    return out;
}

}  // namespace infernix::ops::test
