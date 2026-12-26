#include "core/decode_graph.h"

#include "core/device.h"

namespace infernix {
namespace {

__global__ void graph_gate_kernel(const float* __restrict__ value, double threshold, cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle, static_cast<double>(*value) < threshold ? 0U : 1U);
}

__global__ void graph_gate_limit_kernel(const float* __restrict__ value, double threshold,
                                        const std::int32_t* __restrict__ limit, std::int32_t step,
                                        cudaGraphConditionalHandle handle) {
    const bool confident = !(static_cast<double>(*value) < threshold);
    cudaGraphSetConditional(handle, confident && step + 1 < *limit ? 1U : 0U);
}

__global__ void graph_gate_product_kernel(const float* __restrict__ values, std::int32_t stride, std::int32_t step,
                                          GraphGateBins bins, const float* __restrict__ threshold,
                                          cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle, graph_gate_product(values, stride, step, bins) < *threshold ? 0U : 1U);
}

__global__ void graph_gate_batch_product_kernel(const float* __restrict__ values, std::int32_t batch, std::int32_t step,
                                                GraphGateBins bins, const float* __restrict__ thresholds,
                                                cudaGraphConditionalHandle handle) {
    unsigned keep = 0U;
    for (std::int32_t b = 0; b < batch; ++b) {
        if (!(graph_gate_product(values + b, batch, step, bins) < thresholds[b])) {
            keep = 1U;
            break;
        }
    }
    cudaGraphSetConditional(handle, keep);
}

__global__ void graph_gate_draft_length_kernel(float* __restrict__ confidence, std::int32_t done,
                                               std::int32_t most,
                                               const GraphGateDraftLength* __restrict__ gate,
                                               cudaGraphConditionalHandle handle) {
    const bool keep = graph_gate_draft_length(confidence, done, most, *gate);
    if (!keep && done < most) { confidence[done] = __int_as_float(0x7fc00000); }
    cudaGraphSetConditional(handle, keep ? 1U : 0U);
}

} // namespace

void launch_graph_gate_draft_length(float* confidence, std::int32_t done, std::int32_t most,
                                    const GraphGateDraftLength* gate,
                                    cudaGraphConditionalHandle handle, cudaStream_t stream) {
    graph_gate_draft_length_kernel<<<1, 1, 0, stream>>>(confidence, done, most, gate, handle);
    CUDA_CHECK(cudaGetLastError());
}

void launch_graph_gate_product(const float* values, std::int32_t stride, std::int32_t step, const GraphGateBins& bins,
                               const float* threshold, cudaGraphConditionalHandle handle, cudaStream_t stream) {
    graph_gate_product_kernel<<<1, 1, 0, stream>>>(values, stride, step, bins, threshold, handle);
    CUDA_CHECK(cudaGetLastError());
}

void launch_graph_gate_batch_product(const float* values, std::int32_t batch, std::int32_t step,
                                     const GraphGateBins& bins, const float* thresholds,
                                     cudaGraphConditionalHandle handle, cudaStream_t stream) {
    graph_gate_batch_product_kernel<<<1, 1, 0, stream>>>(values, batch, step, bins, thresholds, handle);
    CUDA_CHECK(cudaGetLastError());
}

void launch_graph_gate(const float* value, double threshold, cudaGraphConditionalHandle handle, cudaStream_t stream) {
    // An ordinary launch: the value is read only after the kernel before it has completed.
    graph_gate_kernel<<<1, 1, 0, stream>>>(value, threshold, handle);
    CUDA_CHECK(cudaGetLastError());
}

void launch_graph_gate(const float* value, double threshold, const std::int32_t* limit, std::int32_t step,
                       cudaGraphConditionalHandle handle, cudaStream_t stream) {
    graph_gate_limit_kernel<<<1, 1, 0, stream>>>(value, threshold, limit, step, handle);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void graph_gate_draft_length_kernel(float* __restrict__ confidence, std::int32_t done,
                                               std::int32_t most,
                                               const GraphGateDraftLength* __restrict__ gate,
                                               cudaGraphConditionalHandle handle) {
    const bool keep = graph_gate_draft_length(confidence, done, most, *gate);
    if (!keep && done < most) { confidence[done] = __int_as_float(0x7fc00000); }
    cudaGraphSetConditional(handle, keep ? 1U : 0U);
}

} // namespace infernix
