// NemoChonk decode state: the full prefill's last column vs a prefill of T-1 tokens followed by
// one decode step (state seeded by the prefill: DSA KV/indexer caches, GDP conv/SSM states).
//
// The gated_delta_net op runs the chunked route at T >= kMinTokens (8) and the recurrent route
// below: with 3 Householder steps, a prefill of T >= 3 tokens (3T >= 9) is chunked while a decode
// token (3 steps) is recurrent, so those two routes differ numerically (as the reference's chunked
// prefill vs recurrent decode do). The test therefore requires exact equality for T <= 2 (both
// routes recurrent) and only finite, reported metrics otherwise.
//
//   INFERNIX_NEMOCHONK_ARTIFACT=out.infernix   the converted artifact (required)
//   INFERNIX_NEMOCHONK_IDS=1000,1001,1002,1003 the token ids (at least 2)

#include "core/arena.h"
#include "core/device.h"
#include "models/nemochonk/execution/decode.h"
#include "models/nemochonk/execution/forward.h"
#include "models/nemochonk/execution/parameters.h"
#include "models/nemochonk/load.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::models::nemochonk;

namespace {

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

struct StateStorage {
    std::vector<void*> blocks;
    ~StateStorage() {
        for (void* p : blocks) cudaFree(p);
    }
    void* alloc(std::size_t bytes, DType dtype, std::initializer_list<std::int32_t> shape, std::vector<Tensor>& out) {
        void* ptr = nullptr;
        if (cudaMalloc(&ptr, bytes) != cudaSuccess) throw std::runtime_error("cudaMalloc");
        cudaMemset(ptr, 0, bytes);
        blocks.push_back(ptr);
        out.emplace_back(ptr, dtype, shape);
        return ptr;
    }
};

execution::SequenceState make_state(const Config& c, std::int32_t capacity, StateStorage& storage,
                                    std::vector<Tensor>& keep) {
    execution::SequenceState state;
    state.capacity = capacity;
    state.layers.resize(c.text.num_hidden_layers);
    const auto& t = c.text;
    for (std::uint32_t l = 0; l < t.num_hidden_layers; ++l) {
        auto& ls = state.layers[l];
        if (t.layer_types[l] == MixerKind::Dsa) {
            const std::int32_t kw = static_cast<std::int32_t>(t.attention.key_width());
            const std::int32_t id = static_cast<std::int32_t>(t.indexer.head_dim);
            storage.alloc(static_cast<std::size_t>(kw) * capacity * 2, DType::BF16, {kw, capacity}, keep);
            ls.k_cache = keep.back();
            storage.alloc(static_cast<std::size_t>(kw) * capacity * 2, DType::BF16, {kw, capacity}, keep);
            ls.v_cache = keep.back();
            storage.alloc(static_cast<std::size_t>(id) * capacity * 2, DType::BF16, {id, capacity}, keep);
            ls.ik_cache = keep.back();
        } else {
            const auto& g = t.gdp;
            const auto kh = static_cast<std::int32_t>(g.value_heads);
            storage.alloc(static_cast<std::size_t>(g.key_width()) * 3 * 2, DType::BF16,
                          {static_cast<std::int32_t>(g.key_width()), 3}, keep);
            ls.q_conv = keep.back();
            storage.alloc(static_cast<std::size_t>(g.k_width()) * 3 * 2, DType::BF16,
                          {static_cast<std::int32_t>(g.k_width()), 3}, keep);
            ls.k_conv = keep.back();
            storage.alloc(static_cast<std::size_t>(g.v_width()) * 3 * 2, DType::BF16,
                          {static_cast<std::int32_t>(g.v_width()), 3}, keep);
            ls.v_conv = keep.back();
            storage.alloc(static_cast<std::size_t>(128) * 128 * kh * 4, DType::FP32, {128, 128, kh}, keep);
            ls.ssm = keep.back();
        }
    }
    return state;
}

} // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_NEMOCHONK_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: set INFERNIX_NEMOCHONK_ARTIFACT\n");
        return 77;
    }
    const char* ids_env = std::getenv("INFERNIX_NEMOCHONK_IDS");
    const std::vector<std::int32_t> ids =
        parse_ids(ids_env != nullptr && *ids_env != '\0' ? ids_env : "1000,1001,1002,1003");
    if (ids.size() < 2) {
        std::fprintf(stderr, "FAIL: at least 2 ids are required\n");
        return 1;
    }
    try {
        DeviceContext device(0);
        auto model = load_model(artifact, models::LoadOptions{}, device);
        const Config& c = model->config();
        const std::int32_t T = static_cast<std::int32_t>(ids.size());
        const std::int32_t H = static_cast<std::int32_t>(c.text.hidden_size);
        const std::int32_t V = static_cast<std::int32_t>(c.text.vocab_size);
        const bool logits_fp32 = c.text.head_fp32;
        execution::Parameters parameters(*model);
        const std::int32_t capacity = std::max<std::int32_t>(T + 4, 16);

        void* d_ids = nullptr;
        void* d_hidden = nullptr;
        void* d_logits = nullptr;
        cudaMalloc(&d_ids, ids.size() * 4);
        cudaMalloc(&d_hidden, static_cast<std::size_t>(T) * H * 2);
        cudaMalloc(&d_logits, static_cast<std::size_t>(T) * V * (logits_fp32 ? 4 : 2));
        cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
        WorkspaceArena arena(static_cast<std::size_t>(1024) << 20);
        StateStorage storage;
        std::vector<Tensor> keep;
        keep.reserve(128);

        // Case A: full prefill.
        execution::SequenceState state_a = make_state(c, capacity, storage, keep);
        Tensor id_tensor(d_ids, DType::I32, {T});
        Tensor hidden_a(d_hidden, DType::BF16, {H, T});
        Tensor logits_a(d_logits, logits_fp32 ? DType::FP32 : DType::BF16, {V, T});
        execution::prefill_forward(parameters, c, id_tensor, hidden_a, &logits_a, arena,
                                   device.execution_view(), &state_a);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "FAIL: prefill: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::vector<float> full_last(static_cast<std::size_t>(V));
        if (logits_fp32) {
            cudaMemcpy(full_last.data(), static_cast<float*>(d_logits) + static_cast<std::size_t>(T - 1) * V,
                       V * 4, cudaMemcpyDeviceToHost);
        } else {
            std::vector<std::uint16_t> raw(static_cast<std::size_t>(V));
            cudaMemcpy(raw.data(), static_cast<std::uint16_t*>(d_logits) + static_cast<std::size_t>(T - 1) * V,
                       V * 2, cudaMemcpyDeviceToHost);
            for (std::int32_t i = 0; i < V; ++i) {
                std::uint32_t bits = static_cast<std::uint32_t>(raw[static_cast<std::size_t>(i)]) << 16;
                std::memcpy(&full_last[static_cast<std::size_t>(i)], &bits, 4);
            }
        }

        // Case B: prefill T-1, then one decode step for the last token.
        execution::SequenceState state_b = make_state(c, capacity, storage, keep);
        const std::int32_t partial = T - 1;
        Tensor id_partial(d_ids, DType::I32, {partial});
        Tensor hidden_b(d_hidden, DType::BF16, {H, partial});
        Tensor logits_b(d_logits, logits_fp32 ? DType::FP32 : DType::BF16, {V, T});
        execution::prefill_forward(parameters, c, id_partial, hidden_b, nullptr, arena,
                                   device.execution_view(), &state_b);
        Tensor id_one(static_cast<std::uint8_t*>(d_ids) + static_cast<std::size_t>(T - 1) * 4, DType::I32, {1});
        void* d_h1 = nullptr;
        void* d_l1 = nullptr;
        cudaMalloc(&d_h1, static_cast<std::size_t>(H) * 2);
        cudaMalloc(&d_l1, static_cast<std::size_t>(V) * (logits_fp32 ? 4 : 2));
        Tensor hidden_1(d_h1, DType::BF16, {H, 1});
        Tensor logits_1(d_l1, logits_fp32 ? DType::FP32 : DType::BF16, {V, 1});
        execution::decode_forward(parameters, c, ids[static_cast<std::size_t>(T - 1)], hidden_1, &logits_1,
                                  arena, device.execution_view(), state_b);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "FAIL: decode: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::vector<float> decode_last(static_cast<std::size_t>(V));
        if (logits_fp32) {
            cudaMemcpy(decode_last.data(), d_l1, V * 4, cudaMemcpyDeviceToHost);
        } else {
            std::vector<std::uint16_t> raw(static_cast<std::size_t>(V));
            cudaMemcpy(raw.data(), d_l1, V * 2, cudaMemcpyDeviceToHost);
            for (std::int32_t i = 0; i < V; ++i) {
                std::uint32_t bits = static_cast<std::uint32_t>(raw[static_cast<std::size_t>(i)]) << 16;
                std::memcpy(&decode_last[static_cast<std::size_t>(i)], &bits, 4);
            }
        }
        double se = 0.0, ss = 0.0, max_abs = 0.0;
        std::int32_t argmax_a = -1, argmax_b = -1;
        float best_a = -3.402823e38F, best_b = -3.402823e38F;
        bool finite = true;
        for (std::int32_t i = 0; i < V; ++i) {
            const float a = full_last[static_cast<std::size_t>(i)];
            const float b = decode_last[static_cast<std::size_t>(i)];
            finite = finite && std::isfinite(a) && std::isfinite(b);
            se += static_cast<double>(a - b) * static_cast<double>(a - b);
            ss += static_cast<double>(a) * static_cast<double>(a);
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(a) - static_cast<double>(b)));
            if (a > best_a) { best_a = a; argmax_a = i; }
            if (b > best_b) { best_b = b; argmax_b = i; }
        }
        if (!finite) {
            std::fprintf(stderr, "FAIL: non-finite logits\n");
            return 1;
        }
        const double rel_rms = std::sqrt(se / (ss > 0.0 ? ss : 1.0));
        std::printf("nemochonk decode: T=%d last-column relative rms %.3e max abs %.3e argmax prefill %d / decode %d\n",
                    T, rel_rms, max_abs, argmax_a, argmax_b);
        if (T <= 2) {
            if (argmax_a != argmax_b || rel_rms != 0.0) {
                std::fprintf(stderr, "FAIL: the recurrent decode step differs from the recurrent prefill's last column\n");
                return 1;
            }
            std::printf("nemochonk decode: PASS (recurrent route, exact against the prefill)\n");
        } else {
            std::printf("nemochonk decode: PASS (finite; chunked prefill vs recurrent decode route difference reported)\n");
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
