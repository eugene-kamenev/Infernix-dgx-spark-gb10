// NemoChonk prefill forward on the real artifact: the smoke test of the composed model route
// (materialize the ~57 GiB artifact, run prefill_forward, the outputs are finite and the last
// column's argmax is reported).
//
//   INFERNIX_NEMOCHONK_ARTIFACT=out.infernix   the converted artifact (required)
//   INFERNIX_NEMOCHONK_IDS=1000,1001,...       the token ids (regular Tekken ids are >= 1000)
//
// Skips (77) without the artifact.

#include "core/arena.h"
#include "core/device.h"
#include "models/nemochonk/execution/forward.h"
#include "models/nemochonk/execution/parameters.h"
#include "models/nemochonk/load.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::models::nemochonk;

namespace {

float bf16_to_float(std::uint16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

std::vector<std::int32_t> parse_ids(const char* text) {
    std::vector<std::int32_t> ids;
    const char* p = text;
    while (*p != '\0') {
        while (*p == ',' || *p == ' ') ++p;
        if (*p == '\0') break;
        char* end = nullptr;
        ids.push_back(static_cast<std::int32_t>(std::strtol(p, &end, 10)));
        p = end;
    }
    return ids;
}

} // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_NEMOCHONK_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: set INFERNIX_NEMOCHONK_ARTIFACT\n");
        return 77;
    }
    const char* ids_env = std::getenv("INFERNIX_NEMOCHONK_IDS");
    const std::vector<std::int32_t> ids = parse_ids(ids_env != nullptr && *ids_env != '\0' ? ids_env : "1000,1001,1002,1003");
    try {
        DeviceContext device(0);
        auto model = load_model(artifact, models::LoadOptions{}, device);
        const Config& c = model->config();
        const std::int32_t T = static_cast<std::int32_t>(ids.size());
        const std::int32_t H = static_cast<std::int32_t>(c.text.hidden_size);
        const std::int32_t V = static_cast<std::int32_t>(c.text.vocab_size);
        const bool logits_fp32 = c.text.head_fp32;
        execution::Parameters parameters(*model);

        void* d_ids = nullptr;
        void* d_hidden = nullptr;
        void* d_logits = nullptr;
        const std::size_t logit_bytes = static_cast<std::size_t>(T) * V * (logits_fp32 ? 4 : 2);
        if (cudaMalloc(&d_ids, ids.size() * 4) != cudaSuccess ||
            cudaMalloc(&d_hidden, static_cast<std::size_t>(T) * H * 2) != cudaSuccess ||
            cudaMalloc(&d_logits, logit_bytes) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaMalloc\n");
            return 1;
        }
        if (cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaMemcpy ids\n");
            return 1;
        }
        const Tensor id_tensor(d_ids, DType::I32, {T});
        Tensor hidden_tensor(d_hidden, DType::BF16, {H, T});
        Tensor logits_tensor(d_logits, logits_fp32 ? DType::FP32 : DType::BF16, {V, T});
        WorkspaceArena arena(static_cast<std::size_t>(1024) << 20);
        execution::prefill_forward(parameters, c, id_tensor, hidden_tensor, &logits_tensor, arena,
                                   device.execution_view(), nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaDeviceSynchronize: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::vector<std::uint16_t> got_hidden(static_cast<std::size_t>(T) * H);
        if (cudaMemcpy(got_hidden.data(), d_hidden, got_hidden.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaMemcpy hidden\n");
            return 1;
        }
        bool finite = true;
        for (std::uint16_t v : got_hidden) finite = finite && (v & 0x7F80) != 0x7F80;

        // The logits' last column (the next-token distribution after the prompt).
        std::int32_t argmax = -1;
        float best = -3.402823e38F;
        if (logits_fp32) {
            std::vector<float> col(static_cast<std::size_t>(V));
            if (cudaMemcpy(col.data(), static_cast<const float*>(d_logits) + static_cast<std::size_t>(T - 1) * V,
                           col.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                std::fprintf(stderr, "FAIL: cudaMemcpy logits\n");
                return 1;
            }
            for (std::int32_t i = 0; i < V; ++i) {
                finite = finite && std::isfinite(col[static_cast<std::size_t>(i)]);
                if (col[static_cast<std::size_t>(i)] > best) {
                    best = col[static_cast<std::size_t>(i)];
                    argmax = i;
                }
            }
        } else {
            std::vector<std::uint16_t> col(static_cast<std::size_t>(V));
            if (cudaMemcpy(col.data(), static_cast<const std::uint16_t*>(d_logits) + static_cast<std::size_t>(T - 1) * V,
                           col.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
                std::fprintf(stderr, "FAIL: cudaMemcpy logits\n");
                return 1;
            }
            for (std::int32_t i = 0; i < V; ++i) {
                finite = finite && (col[static_cast<std::size_t>(i)] & 0x7F80) != 0x7F80;
                const float v = bf16_to_float(col[static_cast<std::size_t>(i)]);
                if (v > best) {
                    best = v;
                    argmax = i;
                }
            }
        }
        if (!finite) {
            std::fprintf(stderr, "FAIL: the forward produced non-finite values\n");
            return 1;
        }
        std::printf("nemochonk forward: %zu ids, hidden [%d, %d], logits [%d, %d] %s, last argmax %d (%.4f)\n",
                    ids.size(), H, T, V, T, logits_fp32 ? "FP32" : "BF16", argmax, best);
        std::printf("nemochonk forward: PASS (T=%d)\n", T);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
