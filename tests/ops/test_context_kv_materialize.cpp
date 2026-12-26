#include "ops/op_family.h"
#include "core/weight.h"
#include "infernix/ops/context_kv_materialize.h"

#include "ops/host_parallel.h"
#include "ops/op_tester.h"
#include "core/decode_graph.h"
#include "ops/quantized_weight.h"
#include "ops/ring_footprint.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr int kMaxLayers          = static_cast<int>(ops::kContextKVMaterializeMaxLayers);
// The drafter geometry under test (run_geometry): its layers, context width H and the rotation's
// theta.
int g_layers                      = 0;
int g_hidden                      = 0;
int g_heads                       = 8;
int g_rows                        = 1024;
constexpr int kHeadDim            = 128;
constexpr int kCapacity           = 2048;
constexpr int kLaneCapacity       = 8;
constexpr int kPaddedCapacity     = 2056;
constexpr std::uint16_t kSentinel = 0xa5a5U;
constexpr double kEpsilon         = 1.0e-6;
double g_theta                    = 0.0;

constexpr ReductionCriterion kKeyCriterion{
    3.0e-3,
    1.0e-2,
    6.0e-3,
};

constexpr ReductionCriterion kValueCriterion{
    2.9e-3,
    4.0e-3,
    3.8e-3,
};

std::size_t cache_elements() {
    return static_cast<std::size_t>(kHeadDim) * kPaddedCapacity * g_heads * kLaneCapacity;
}

std::size_t cache_index(int lane, int head, int slot, int dim) {
    return static_cast<std::size_t>(dim) +
           static_cast<std::size_t>(kHeadDim) *
               (static_cast<std::size_t>(slot) +
                static_cast<std::size_t>(kPaddedCapacity) *
                    (static_cast<std::size_t>(head) + static_cast<std::size_t>(g_heads) * lane));
}

std::vector<float> make_context(int columns, std::uint32_t seed) {
    std::vector<float> result(static_cast<std::size_t>(g_hidden) * columns);
    for (int column = 0; column < columns; ++column) {
        for (int row = 0; row < g_hidden; ++row) {
            const std::uint32_t coordinate = static_cast<std::uint32_t>(row) * 29U +
                                             static_cast<std::uint32_t>(column) * 47U + seed * 13U;
            const int centered = static_cast<int>(coordinate % 257U) - 128;
            result[static_cast<std::size_t>(column) * g_hidden + row] =
                bf16_to_f32(f32_to_bf16(static_cast<float>(centered) * (1.0F / 192.0F)));
        }
    }
    return result;
}

std::vector<float> make_norm(int layer) {
    std::vector<float> result(kHeadDim);
    for (int dim = 0; dim < kHeadDim; ++dim) {
        const float value = 0.75F + static_cast<float>(layer) * 0.03125F +
                            static_cast<float>((dim * 7 + layer) % 19) * (1.0F / 128.0F);
        result[static_cast<std::size_t>(dim)] = bf16_to_f32(f32_to_bf16(value));
    }
    return result;
}

// A projection's stored codes decoded once to FP64 by the independent fixture decoder, row-major
// [g_rows, g_hidden], so every oracle dot reads the same logical weights without decoding them again.
std::vector<double> logical_weights(const quantized_weight::PackedWeight& weight) {
    std::vector<double> logical(static_cast<std::size_t>(g_rows) * g_hidden);
    parallel_ranges(g_rows, host_thread_count(), [&](std::int64_t begin, std::int64_t end) {
        for (auto row = static_cast<int>(begin); row < end; ++row)
            for (int column = 0; column < g_hidden; ++column)
                logical[static_cast<std::size_t>(row) * g_hidden + column] =
                    quantized_weight::logical_weight_fp64(weight, row, column);
    });
    return logical;
}

// quantized_weight::dot_fp64 over the decoded weights, in the same column order.
double logical_dot(const std::vector<double>& logical, int row, const float* input) {
    const double* weights = logical.data() + static_cast<std::size_t>(row) * g_hidden;
    double acc            = 0.0;
    for (int column = 0; column < g_hidden; ++column)
        acc += weights[column] * static_cast<double>(input[column]);
    return acc;
}

struct LayerStorage {
    quantized_weight::PackedWeight key_host;
    quantized_weight::PackedWeight value_host;
    std::vector<double> key_logical;
    std::vector<double> value_logical;
    DeviceBuffer parent_device;
    std::vector<std::uint8_t> parent_host;
    std::vector<float> norm_host;
    DeviceBuffer norm_device;
    GuardedDeviceBuffer cache_k{cache_elements() * sizeof(std::uint16_t)};
    GuardedDeviceBuffer cache_v{cache_elements() * sizeof(std::uint16_t)};
};

struct Fixture {
    std::array<LayerStorage, kMaxLayers> storage;
    std::array<std::size_t, 17> observed_peak{};
    std::array<ops::ContextKVMaterializeLayerView, kMaxLayers> views;

    Fixture() {
        const quantized_weight::PatternedWeightOptions weight_options{
            quantized_weight::RowSplitScalePattern::Tiny};
        for (int layer = 0; layer < g_layers; ++layer) {
            LayerStorage& target = storage[static_cast<std::size_t>(layer)];
            target.key_host      = quantized_weight::make_patterned_weight(
                QType::Q8_G32_FP16, g_rows, g_hidden, 0x310U + 2U * layer, weight_options);
            target.value_host = quantized_weight::make_patterned_weight(
                QType::Q8_G32_FP16, g_rows, g_hidden, 0x311U + 2U * layer, weight_options);
            target.key_logical                 = logical_weights(target.key_host);
            target.value_logical               = logical_weights(target.value_host);
            const std::size_t parent_codes = 6144ULL * g_hidden;
            target.parent_host.resize(parent_codes + 6144ULL * (g_hidden / 32) * 2, 0x63);
            const auto put = [&](const quantized_weight::PackedWeight& weight, int row) {
                std::copy_n(weight.payload.data(), weight.code_plane_bytes,
                            target.parent_host.data() + row * g_hidden);
                std::copy_n(weight.payload.data() + weight.scale_plane_offset,
                            weight.scale_plane_bytes,
                            target.parent_host.data() + parent_codes + row * (g_hidden / 32) * 2);
            };
            put(target.key_host, 4096);
            put(target.value_host, 5120);
            target.parent_device = to_device(target.parent_host);
            const auto row_view  = [&](const quantized_weight::PackedWeight& weight, int row) {
                auto result = weight.device_weight(target.parent_device.p);
                result.qdata =
                    static_cast<const std::uint8_t*>(target.parent_device.p) + row * g_hidden;
                result.scales = static_cast<const std::uint8_t*>(target.parent_device.p) +
                                parent_codes + row * (g_hidden / 32) * 2;
                result.payload_bytes = target.parent_host.size();
                return result;
            };
            target.norm_host   = make_norm(layer);
            target.norm_device = to_device_bf16(target.norm_host);
            target.cache_k.fill(0xa5);
            target.cache_v.fill(0xa5);

            views[static_cast<std::size_t>(layer)] = {
                row_view(target.key_host, 4096),
                row_view(target.value_host, 5120),
                Tensor(target.norm_device.p, DType::BF16, {kHeadDim}),
                CyclicKVCacheLayerView{
                    .k               = Tensor(target.cache_k.data(), DType::BF16,
                                              {kHeadDim, kPaddedCapacity, g_heads, kLaneCapacity}),
                    .v               = Tensor(target.cache_v.data(), DType::FP16,
                                              {kHeadDim, kPaddedCapacity, g_heads, kLaneCapacity}),
                    .capacity        = kCapacity,
                    .padded_capacity = kPaddedCapacity,
                    .num_kv_heads    = g_heads,
                    .head_dim        = kHeadDim,
                    .lane_capacity   = kLaneCapacity,
                },
            };
        }
    }

    void reset_cache() {
        for (LayerStorage& layer : storage) {
            layer.cache_k.fill(0xa5);
            layer.cache_v.fill(0xa5);
        }
    }
};

float represented_projection(const std::vector<double>& logical, int row, const float* input) {
    const double dot = logical_dot(logical, row, input);
    // Round the FP64 mathematical dot directly to the semantic BF16 V boundary.
    // BF16 has eight significand bits and a minimum subnormal quantum of 2^-133.
    int exponent = 0;
    (void)std::frexp(dot, &exponent);
    const double quantum = std::ldexp(1.0, std::max(-133, exponent - 8));
    return static_cast<float>(std::nearbyint(dot / quantum) * quantum);
}

void append_key_oracle(const LayerStorage& layer, const float* input, int head, int position,
                       std::vector<double>& expected) {
    std::array<double, kHeadDim> raw{};
    double square_sum = 0.0;
    for (int dim = 0; dim < kHeadDim; ++dim) {
        const int row = head * kHeadDim + dim;
        raw[static_cast<std::size_t>(dim)] = logical_dot(layer.key_logical, row, input);
        square_sum += raw[static_cast<std::size_t>(dim)] * raw[static_cast<std::size_t>(dim)];
    }
    const double inverse = 1.0 / std::sqrt(square_sum / kHeadDim + kEpsilon);
    for (int pair = 0; pair < kHeadDim / 2; ++pair) {
        const double first = raw[static_cast<std::size_t>(pair)] * inverse *
                             layer.norm_host[static_cast<std::size_t>(pair)];
        const double second = raw[static_cast<std::size_t>(pair + kHeadDim / 2)] * inverse *
                              layer.norm_host[static_cast<std::size_t>(pair + kHeadDim / 2)];
        const double angle = static_cast<double>(position) *
                             std::pow(g_theta, -2.0 * static_cast<double>(pair) / kHeadDim);
        const double cosine = std::cos(angle);
        const double sine   = std::sin(angle);
        expected.push_back(first * cosine - second * sine);
        expected.push_back(second * cosine + first * sine);
    }
}

// The rings' slot rows (a lane's head's slot: kHeadDim elements), classified on the device once per
// launch: which of each row's K and V elements left the sentinel. Only these flags and the rows a
// verifier samples come back to the host.
struct CacheSnapshot {
    std::array<const void*, kMaxLayers> k{};
    std::array<const void*, kMaxLayers> v{};
    std::array<std::vector<std::uint8_t>, kMaxLayers> flags;
};

std::int64_t ring_slot_rows() {
    return static_cast<std::int64_t>(kPaddedCapacity) * g_heads * kLaneCapacity;
}

std::int64_t slot_row(int lane, int head, int slot) {
    return static_cast<std::int64_t>(cache_index(lane, head, slot, 0) / kHeadDim);
}

CacheSnapshot read_caches(const Fixture& fixture) {
    CacheSnapshot snapshot;
    for (int layer = 0; layer < g_layers; ++layer) {
        const LayerStorage& source = fixture.storage[static_cast<std::size_t>(layer)];
        const auto at              = static_cast<std::size_t>(layer);
        snapshot.k[at]             = source.cache_k.data();
        snapshot.v[at]             = source.cache_v.data();
        snapshot.flags[at] = ring_row_flags(source.cache_k.data(), source.cache_v.data(), kHeadDim, ring_slot_rows(), kSentinel);
    }
    return snapshot;
}

int verify_state_effect(const std::string& label, const CacheSnapshot& snapshot,
                        const std::vector<int>& positions, const std::vector<int>& counts,
                        const std::vector<int>& state_slots, int width) {
    std::vector<std::set<int>> written_slots(kLaneCapacity);
    for (std::size_t batch = 0; batch < counts.size(); ++batch) {
        for (int index = 0; index < counts[batch]; ++index) {
            written_slots[static_cast<std::size_t>(state_slots[batch])].insert(
                positions[batch * static_cast<std::size_t>(width) + index] & (kCapacity - 1));
        }
    }

    // A slot row is right when every K and V element left the sentinel (written) or none did. The
    // first wrong row per layer, scanning (lane, head) rings and their slots in order, holds the first
    // wrong element one ascending element scan would report; that row alone is read to name it.
    int failures = 0;
    for (int layer = 0; layer < g_layers; ++layer) {
        const auto& flags = snapshot.flags[static_cast<std::size_t>(layer)];
        int first_bad     = -1;
        for (int ring = 0; ring < kLaneCapacity * g_heads && first_bad < 0; ++ring) {
            const int lane = ring / g_heads;
            const int head = ring % g_heads;
            for (int slot = 0; slot < kPaddedCapacity; ++slot) {
                const bool written = written_slots[static_cast<std::size_t>(lane)].contains(slot);
                const std::int64_t row = slot_row(lane, head, slot);
                const std::uint8_t f   = flags[static_cast<std::size_t>(row)];
                const bool right = written ? (f & kRingKeyAll) && (f & kRingValueAll)
                                           : !(f & kRingKeySome) && !(f & kRingValueSome);
                if (right) continue;
                const auto keys   = ring_rows(snapshot.k[static_cast<std::size_t>(layer)], kHeadDim, {row});
                const auto values = ring_rows(snapshot.v[static_cast<std::size_t>(layer)], kHeadDim, {row});
                for (int dim = 0; dim < kHeadDim && first_bad < 0; ++dim) {
                    const bool k_changed = keys[static_cast<std::size_t>(dim)] != kSentinel;
                    const bool v_changed = values[static_cast<std::size_t>(dim)] != kSentinel;
                    if (k_changed != written || v_changed != written) {
                        first_bad = static_cast<int>(cache_index(lane, head, slot, dim));
                    }
                }
                break;
            }
        }
        if (first_bad >= 0) {
            std::cerr << label << " layer=" << layer
                      << ": invalid state-effect footprint at element " << first_bad << '\n';
            ++failures;
        }
    }
    return failures;
}

int verify_numeric_samples(const std::string& label, const Fixture& fixture,
                           const CacheSnapshot& snapshot, const std::vector<float>& context,
                           const std::vector<int>& positions, const std::vector<int>& counts,
                           const std::vector<int>& state_slots, int width) {
    std::vector<std::pair<int, int>> samples;
    for (int batch = 0; batch < static_cast<int>(counts.size()); ++batch) {
        if (counts[static_cast<std::size_t>(batch)] == 0) continue;
        samples.emplace_back(batch, 0);
        if (counts[static_cast<std::size_t>(batch)] > 1) {
            samples.emplace_back(batch, counts[static_cast<std::size_t>(batch)] - 1);
        }
    }

    if (samples.empty()) return 0;
    const std::vector<int> heads =
        g_heads == 2 ? ((width == 1 || width == 8 || width >= 16) ? std::vector<int>{0, 1}
                                                                 : std::vector<int>{width % 2})
                     : ((width == 1 || width == 8 || width >= 16) ? std::vector<int>{0, 3, 7}
                                                                 : std::vector<int>{width % 8});
    const std::array<int, 4> value_rows =
        g_heads == 2 ? std::array<int, 4>{0, 127, 128, 255}
                     : std::array<int, 4>{0, 127, 511, 1023};
    // Every (layer, sample, head) key oracle is independent: evaluate them all at once, then
    // compare in the original layer, sample and head order.
    const std::int64_t key_oracle_count =
        static_cast<std::int64_t>(g_layers * samples.size() * heads.size());
    std::vector<std::vector<double>> key_oracles(static_cast<std::size_t>(key_oracle_count));
    const auto key_oracle_index = [&](int layer, std::size_t sample, std::size_t head_index) {
        return (static_cast<std::size_t>(layer) * samples.size() + sample) * heads.size() +
               head_index;
    };
    parallel_ranges(
        key_oracle_count, host_thread_count(), [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t item = begin; item < end; ++item) {
                const auto head_index = static_cast<std::size_t>(item) % heads.size();
                const auto sample = static_cast<std::size_t>(item) / heads.size() % samples.size();
                const auto layer  = static_cast<std::size_t>(item) / heads.size() / samples.size();
                const auto [batch, local] = samples[sample];
                const int column          = batch * width + local;
                append_key_oracle(fixture.storage[layer],
                                  context.data() + static_cast<std::size_t>(column) * g_hidden,
                                  heads[head_index], positions[static_cast<std::size_t>(column)],
                                  key_oracles[static_cast<std::size_t>(item)]);
            }
        });

    // The sampled slot rows: every sampled head's K row, and the V rows holding value_rows.
    const auto sample_slot_row = [&](std::size_t sample, int head) {
        const auto [batch, local] = samples[sample];
        const int position        = positions[static_cast<std::size_t>(batch * width + local)];
        return slot_row(state_slots[static_cast<std::size_t>(batch)], head, position & (kCapacity - 1));
    };
    std::vector<std::int64_t> key_rows, value_slot_rows;
    for (std::size_t sample = 0; sample < samples.size(); ++sample) {
        for (const int head : heads) key_rows.push_back(sample_slot_row(sample, head));
        for (const int row : value_rows) value_slot_rows.push_back(sample_slot_row(sample, row / kHeadDim));
    }

    int failures = 0;
    for (int layer = 0; layer < g_layers; ++layer) {
        const LayerStorage& source = fixture.storage[static_cast<std::size_t>(layer)];
        const auto key_bits   = ring_rows(snapshot.k[static_cast<std::size_t>(layer)], kHeadDim, key_rows);
        const auto value_bits = ring_rows(snapshot.v[static_cast<std::size_t>(layer)], kHeadDim, value_slot_rows);
        std::vector<double> key_got;
        std::vector<double> key_expected;
        std::vector<double> value_got;
        std::vector<double> value_expected;
        for (std::size_t sample = 0; sample < samples.size(); ++sample) {
            const auto [batch, local] = samples[sample];
            const int column          = batch * width + local;
            const float* input = context.data() + static_cast<std::size_t>(column) * g_hidden;
            for (std::size_t head_index = 0; head_index < heads.size(); ++head_index) {
                const std::vector<double>& head_expected =
                    key_oracles[key_oracle_index(layer, sample, head_index)];
                const std::uint16_t* key_row =
                    key_bits.data() + (sample * heads.size() + head_index) * static_cast<std::size_t>(kHeadDim);
                for (int pair = 0; pair < kHeadDim / 2; ++pair) {
                    const int first_dim  = pair;
                    const int second_dim = pair + kHeadDim / 2;
                    key_got.push_back(bf16_to_f32(key_row[first_dim]));
                    key_expected.push_back(head_expected[static_cast<std::size_t>(2 * pair)]);
                    key_got.push_back(bf16_to_f32(key_row[second_dim]));
                    key_expected.push_back(head_expected[static_cast<std::size_t>(2 * pair + 1)]);
                }
            }
            for (std::size_t value_index = 0; value_index < value_rows.size(); ++value_index) {
                const int row           = value_rows[value_index];
                const int dim           = row % kHeadDim;
                const float represented = represented_projection(source.value_logical, row, input);
                const std::uint16_t expected_bits =
                    quantized_weight::detail::f32_to_f16(represented);
                value_expected.push_back(quantized_weight::detail::f16_to_f32(expected_bits));
                value_got.push_back(quantized_weight::detail::f16_to_f32(
                    value_bits[(sample * value_rows.size() + value_index) * kHeadDim + static_cast<std::size_t>(dim)]));
            }
        }
        failures += verify_reduction(label + " K layer=" + std::to_string(layer), key_got,
                                     key_expected, kKeyCriterion);
        failures += verify_reduction(label + " V layer=" + std::to_string(layer), value_got,
                                     value_expected, kValueCriterion);
    }
    return failures;
}

int run_case(Fixture& fixture, const std::string& label, int width, int batch,
             const std::vector<int>& counts, const std::vector<int>& state_slots,
             std::vector<int> positions, std::uint32_t input_seed, bool narrow = false,
             bool zero_input = false) {
    const int columns          = width * batch;
    std::vector<float> context = make_context(columns, input_seed);
    if (zero_input) std::fill(context.begin(), context.end(), 0.0f);
    DeviceBuffer context_device   = to_device_bf16(context);
    DeviceBuffer positions_device = to_device_i32(positions);
    DeviceBuffer counts_device    = to_device_i32(counts);
    DeviceBuffer slots_device     = to_device_i32(state_slots);
    const std::size_t workspace_bytes =
        ops::context_kv_materialize_workspace_capacity_bytes(g_layers, batch, width, width);
    GuardedDeviceBuffer scratch(std::max<std::size_t>(workspace_bytes, 1));
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    Tensor context_tensor(context_device.p, DType::BF16, {g_hidden, width, batch});
    Tensor positions_tensor(positions_device.p, DType::I32, {width, batch});
    Tensor counts_tensor(counts_device.p, DType::I32, {batch});
    Tensor slots_tensor(slots_device.p, DType::I32, {batch});
    const ops::ContextKVMaterializeExecutionEnvelope envelope{
        narrow ? static_cast<std::uint32_t>(*std::min_element(counts.begin(), counts.end())) : 0U,
        narrow ? static_cast<std::uint32_t>(*std::max_element(counts.begin(), counts.end()))
               : static_cast<std::uint32_t>(width)};
    const auto launch = [&](cudaStream_t stream) {
        ops::context_kv_materialize(context_tensor, positions_tensor, counts_tensor, slots_tensor,
                                    std::span(fixture.views.data(), static_cast<std::size_t>(g_layers)),
                                    static_cast<float>(g_theta), envelope, workspace,
                                    stream);
    };
    launch(nullptr);
    cuda_synchronize();
    const CacheSnapshot snapshot = read_caches(fixture);
    int failures = verify_state_effect(label, snapshot, positions, counts, state_slots, width);
    failures += verify_exact("counts readonly", from_device<int>(counts_device, batch), counts);
    failures +=
        verify_exact("positions readonly", from_device<int>(positions_device, columns), positions);
    failures += verify_exact("slots readonly", from_device<int>(slots_device, batch), state_slots);
    failures += verify_numeric_samples(label, fixture, snapshot, context, positions, counts,
                                       state_slots, width);
    failures += scratch.verify_guards(label + " workspace");
    if (workspace.used() != 0 || workspace.peak_used() > workspace_bytes) ++failures;
    fixture.observed_peak[batch] = std::max(fixture.observed_peak[batch], workspace.peak_used());
    if (!narrow && (batch == 8 || (batch == 1 && (width == 1 || width == 8 || width >= 16)))) {
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "graph stream");
        {
            DecodeGraphDefinition definition;
            DecodeGraphExecutable executable;
            definition.capture(stream, [&] { launch(stream); });
            executable.instantiate(definition);
            for (int replay = 0; replay < 3; ++replay) {
                std::vector<int> next_counts(batch), next_slots(batch), next_positions(columns, -1);
                for (int b = 0; b < batch; ++b) {
                    next_counts[b] = replay == 0   ? width
                                     : replay == 1 ? (b + width / 2) % (width + 1)
                                                   : 0;
                    next_slots[b]  = next_counts[b] ? (b * 3 + 1) % 8 : -1;
                    for (int i = 0; i < next_counts[b]; ++i)
                        next_positions[b * width + i] = 262140 + b * 4096 + i;
                }
                fixture.reset_cache();
                cuda_synchronize();
                counts_device.copy_from_host(next_counts.data(), batch * 4);
                slots_device.copy_from_host(next_slots.data(), batch * 4);
                positions_device.copy_from_host(next_positions.data(), columns * 4);
                executable.launch(stream);
                cuda_synchronize(stream);
                const CacheSnapshot replayed = read_caches(fixture);
                failures +=
                    verify_state_effect(label + " replay " + std::to_string(replay), replayed,
                                        next_positions, next_counts, next_slots, width);
                if (replay != 2)
                    failures +=
                        verify_numeric_samples(label + " replay", fixture, replayed, context,
                                               next_positions, next_counts, next_slots, width);
                failures += scratch.verify_guards(label + " replay scratch");
                failures += verify_exact("replay counts readonly",
                                         from_device<int>(counts_device, batch), next_counts);
                failures +=
                    verify_exact("replay positions readonly",
                                 from_device<int>(positions_device, columns), next_positions);
                failures += verify_exact("replay slots readonly",
                                         from_device<int>(slots_device, batch), next_slots);
            }
        }
        cuda_check(cudaStreamDestroy(stream), "destroy graph stream");
    }
    failures += verify_exact("context readonly", from_device_bf16(context_device, context.size()),
                             std::vector<double>(context.begin(), context.end()));
    for (int index = 0; index < g_layers; ++index) {
        const LayerStorage& layer = fixture.storage[static_cast<std::size_t>(index)];
        failures += layer.cache_k.verify_guards(label + " K ring");
        failures += layer.cache_v.verify_guards(label + " V ring");
    }

    return failures;
}

int run_geometry(int layers, int hidden, double theta, int heads = 8) {
    g_layers = layers;
    g_hidden = hidden;
    g_heads  = heads;
    g_rows   = heads * kHeadDim;
    g_theta  = theta;
    Fixture fixture;
    int failures = 0;
    const std::vector<int> widths{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    // Batched ngram copy rounds append up to 64 columns per request; with the per-request
    // count pattern below they reach every route's largest scratch for each batch size.
    std::vector<int> batched_widths = widths;
    batched_widths.insert(batched_widths.end(), {17, 21, 24, 32, 48, 64});
    for (int width : batched_widths)
        for (int batch = 1; batch <= 8; ++batch) {
            std::vector<int> counts(batch), slots(batch), positions(width * batch, -12345);
            for (int b = 0; b < batch; ++b) {
                counts[b] = b == batch - 1 || b % 3 == 2 ? width
                            : b % 3 == 1                 ? std::max(1, width / 2)
                                                         : 0;
                slots[b]  = counts[b] ? (b * 3 + 2) % 8 : -1;
                for (int i = 0; i < counts[b]; ++i)
                    positions[b * width + i] = 2046 + b * 4096 + i;
            }
            fixture.reset_cache();
            failures +=
                run_case(fixture, "W=" + std::to_string(width) + " B=" + std::to_string(batch),
                         width, batch, counts, slots, positions, 0x701U + width);
        }
    for (int width : widths)
        for (int count : {0, 1, std::max(1, width / 2)}) {
            fixture.reset_cache();
            std::vector<int> positions(width * 8, -1), counts(8, count), slots(8, -1);
            for (int b = 0; b < 8; ++b) {
                if (count) slots[b] = 7 - b;
                for (int i = 0; i < count; ++i)
                    positions[b * width + i] = 262140 + b * 4096 + i;
            }
            failures += run_case(fixture,
                                 "narrow W=" + std::to_string(width) +
                                     " count=" + std::to_string(count),
                                 width, 8, counts, slots, positions, 0x704U, true);
        }
    for (int width : {17, 81, 85, 86, 97, 128, 129, 256, 257, 2048}) {
        fixture.reset_cache();
        std::vector<int> positions(width);
        for (int i = 0; i < width; ++i) positions[i] = 262140 + i;
        failures += run_case(fixture, "prefill W=" + std::to_string(width), width, 1, {width},
                             {7}, positions, 0x702U);
    }
    for (int count : {0, 1, 96, 128, 257}) {
        fixture.reset_cache();
        std::vector<int> positions(2048, -1);
        for (int i = 0; i < count; ++i) positions[i] = 262140 + i;
        failures += run_case(fixture, "wide narrow count=" + std::to_string(count), 2048, 1,
                             {count}, {count ? 3 : -1}, positions, 0x705U, true);
    }
    fixture.reset_cache();
    failures += run_case(fixture, "zero projection", 3, 3, {0, 1, 3}, {-1, 7, 2},
                         {-1, -1, -1, 2047, -1, -1, 262142, 262143, 262144}, 0, true, true);
    for (int batch = 1; batch <= 8; ++batch) {
        const auto capacity = ops::context_kv_materialize_workspace_capacity_bytes(
            g_layers, batch, 1, batch == 1 ? 2048 : 64);
        const std::size_t expected_peak =
            g_heads == 8 ? fixture.observed_peak[batch] : fixture.observed_peak[batch] * 4U;
        if (capacity != expected_peak) {
            std::cerr << "workspace interval peak mismatch B=" << batch << "\n";
            ++failures;
        }
    }
    for (int index = 0; index < g_layers; ++index) {
        const LayerStorage& layer = fixture.storage[static_cast<std::size_t>(index)];
        failures += verify_exact(
            "QKV parent readonly",
            from_device<std::uint8_t>(layer.parent_device, layer.parent_host.size()),
            layer.parent_host);
        failures +=
            verify_exact("norm readonly", from_device_bf16(layer.norm_device, kHeadDim),
                         std::vector<double>(layer.norm_host.begin(), layer.norm_host.end()));
    }
    return failures;
}

int run_nemochonk_hybrid() {
    // NemoChonk DFlash2: 5 layers, H=3072, 8 KV heads, theta=1e4.
    // Layers 0..3: cyclic sliding-window cache (cap=4096, padded=4104), apply_rope=true.
    // Layer 4: linear full-attention cache (cap=5000, padded=5008), apply_rope=false, cyclic=false.
    g_layers = 5;
    g_hidden = 3072;
    g_heads  = 8;
    g_rows   = g_heads * kHeadDim;
    g_theta  = 1.0e4;

    constexpr std::array<int, 5> kLayerCap{4096, 4096, 4096, 4096, 5000};
    constexpr std::array<int, 5> kLayerPad{4104, 4104, 4104, 4104, 5008};
    constexpr std::array<bool, 5> kLayerRope{true, true, true, true, false};
    constexpr std::array<bool, 5> kLayerCyclic{true, true, true, true, false};

    struct HybridLayer {
        quantized_weight::PackedWeight key_host;
        quantized_weight::PackedWeight value_host;
        std::vector<double> key_logical;
        std::vector<double> value_logical;
        DeviceBuffer key_dev;
        DeviceBuffer value_dev;
        std::vector<float> norm_host;
        DeviceBuffer norm_dev;
        GuardedDeviceBuffer cache_k;
        GuardedDeviceBuffer cache_v;
        HybridLayer(int pad)
            : cache_k(static_cast<std::size_t>(kHeadDim) * pad * g_heads * kLaneCapacity * 2U),
              cache_v(static_cast<std::size_t>(kHeadDim) * pad * g_heads * kLaneCapacity * 2U) {}
    };

    const quantized_weight::PatternedWeightOptions opts{quantized_weight::RowSplitScalePattern::Tiny};
    std::vector<HybridLayer> storage;
    storage.reserve(5);
    std::array<ops::ContextKVMaterializeLayerView, 5> views{};
    for (int l = 0; l < 5; ++l) {
        storage.emplace_back(kLayerPad[l]);
        HybridLayer& s = storage.back();
        s.key_host = quantized_weight::make_patterned_weight(QType::Q8_G32_FP16, g_rows, g_hidden,
                                                             0x910U + 2U * l, opts);
        s.value_host = quantized_weight::make_patterned_weight(QType::Q8_G32_FP16, g_rows, g_hidden,
                                                               0x911U + 2U * l, opts);
        s.key_logical   = logical_weights(s.key_host);
        s.value_logical = logical_weights(s.value_host);
        s.key_dev       = to_device(s.key_host.payload);
        s.value_dev     = to_device(s.value_host.payload);
        s.norm_host     = make_norm(l);
        s.norm_dev      = to_device_bf16(s.norm_host);
        views[l]        = {
            s.key_host.device_weight(s.key_dev.p),
            s.value_host.device_weight(s.value_dev.p),
            Tensor(s.norm_dev.p, DType::BF16, {kHeadDim}),
            CyclicKVCacheLayerView{
                .k               = Tensor(s.cache_k.data(), DType::BF16,
                                          {kHeadDim, kLayerPad[l], g_heads, kLaneCapacity}),
                .v               = Tensor(s.cache_v.data(), DType::FP16,
                                          {kHeadDim, kLayerPad[l], g_heads, kLaneCapacity}),
                .capacity        = static_cast<std::uint32_t>(kLayerCap[l]),
                .padded_capacity = static_cast<std::uint32_t>(kLayerPad[l]),
                .num_kv_heads    = g_heads,
                .head_dim        = kHeadDim,
                .lane_capacity   = kLaneCapacity,
            },
            kLayerRope[l],
            kLayerCyclic[l],
        };
    }

    auto verify_run = [&](const std::string& label, int width, int batch,
                          const std::vector<int>& counts, const std::vector<int>& slots,
                          const std::vector<int>& positions, const std::vector<float>& context) {
        int failures = 0;
        for (int l = 0; l < 5; ++l) {
            const HybridLayer& s = storage[l];
            const int cap        = kLayerCap[l];
            const int pad        = kLayerPad[l];
            const bool cyclic    = kLayerCyclic[l];
            const bool rope      = kLayerRope[l];
            const std::int64_t total_rows = static_cast<std::int64_t>(pad) * g_heads * kLaneCapacity;
            const auto flags = ring_row_flags(s.cache_k.data(), s.cache_v.data(), kHeadDim,
                                              total_rows, kSentinel);
            std::vector<std::set<int>> written(kLaneCapacity);
            for (int b = 0; b < batch; ++b)
                for (int i = 0; i < counts[b]; ++i) {
                    const int pos  = positions[b * width + i];
                    const int slot = cyclic ? (pos & (cap - 1)) : pos;
                    written[slots[b]].insert(slot);
                }
            for (int lane = 0; lane < kLaneCapacity; ++lane) {
                for (int head = 0; head < g_heads; ++head) {
                    for (int slot = 0; slot < pad; ++slot) {
                        const bool exp_w = written[lane].contains(slot);
                        const std::int64_t row =
                            (static_cast<std::int64_t>(lane) * g_heads + head) * pad + slot;
                        const std::uint8_t f = flags[static_cast<std::size_t>(row)];
                        const bool ok = exp_w ? ((f & kRingKeyAll) && (f & kRingValueAll))
                                              : (!(f & kRingKeySome) && !(f & kRingValueSome));
                        if (!ok) {
                            std::cerr << label << " hybrid layer=" << l << " lane=" << lane
                                      << " head=" << head << " slot=" << slot
                                      << ": footprint mismatch (expected written=" << exp_w << ")\n";
                            ++failures;
                            lane = kLaneCapacity;
                            break;
                        }
                    }
                    if (lane >= kLaneCapacity) break;
                }
            }
            std::vector<double> k_got, k_exp, v_got, v_exp;
            for (int b = 0; b < batch; ++b) {
                if (counts[b] == 0) continue;
                for (int local : {0, counts[b] - 1}) {
                    const int col  = b * width + local;
                    const int pos  = positions[col];
                    const int slot = cyclic ? (pos & (cap - 1)) : pos;
                    const float* x = context.data() + static_cast<std::size_t>(col) * g_hidden;
                    for (int head : {0, 3, 7}) {
                        const std::int64_t row =
                            (static_cast<std::int64_t>(slots[b]) * g_heads + head) * pad + slot;
                        const auto kb = ring_rows(s.cache_k.data(), kHeadDim, {row});
                        const auto vb = ring_rows(s.cache_v.data(), kHeadDim, {row});
                        std::array<double, kHeadDim> raw{};
                        double sq = 0.0;
                        for (int d = 0; d < kHeadDim; ++d) {
                            raw[d] = logical_dot(s.key_logical, head * kHeadDim + d, x);
                            sq += raw[d] * raw[d];
                        }
                        const double inv = 1.0 / std::sqrt(sq / kHeadDim + kEpsilon);
                        if (rope) {
                            for (int pair = 0; pair < kHeadDim / 2; ++pair) {
                                const double f0 = raw[pair] * inv * s.norm_host[pair];
                                const double f1 = raw[pair + kHeadDim / 2] * inv *
                                                  s.norm_host[pair + kHeadDim / 2];
                                const double ang = static_cast<double>(pos) *
                                                   std::pow(g_theta, -2.0 * pair / kHeadDim);
                                const double c = std::cos(ang), sn = std::sin(ang);
                                k_exp.push_back(f0 * c - f1 * sn);
                                k_got.push_back(bf16_to_f32(kb[pair]));
                                k_exp.push_back(f1 * c + f0 * sn);
                                k_got.push_back(bf16_to_f32(kb[pair + kHeadDim / 2]));
                            }
                        } else {
                            for (int d = 0; d < kHeadDim; ++d) {
                                k_exp.push_back(raw[d] * inv * s.norm_host[d]);
                                k_got.push_back(bf16_to_f32(kb[d]));
                            }
                        }
                        for (int d : {0, 63, 127}) {
                            const float rep = represented_projection(s.value_logical, head * kHeadDim + d, x);
                            v_exp.push_back(quantized_weight::detail::f16_to_f32(
                                quantized_weight::detail::f32_to_f16(rep)));
                            v_got.push_back(quantized_weight::detail::f16_to_f32(vb[d]));
                        }
                    }
                }
            }
            failures += verify_reduction(label + " K layer=" + std::to_string(l), k_got, k_exp, kKeyCriterion);
            failures += verify_reduction(label + " V layer=" + std::to_string(l), v_got, v_exp, kValueCriterion);
            failures += s.cache_k.verify_guards(label + " K guard") +
                        s.cache_v.verify_guards(label + " V guard");
        }
        return failures;
    };

    int failures = 0;
    // Case 1: Batched decode crossing cyclic 4096 wraparound + linear >4096 on layer 4, eager + graph replay.
    {
        const int width = 16, batch = 4;
        std::vector<int> counts{16, 7, 0, 12};
        std::vector<int> slots{2, 5, -1, 0};
        std::vector<int> positions(width * batch, -1);
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < counts[b]; ++i) positions[b * width + i] = 4090 + b * 17 + i;
        const auto context = make_context(width * batch, 0x951U);
        auto d_ctx = to_device_bf16(context), d_pos = to_device_i32(positions),
             d_cnt = to_device_i32(counts), d_sl = to_device_i32(slots);
        const auto ws_bytes = ops::context_kv_materialize_workspace_capacity_bytes(5, batch, width, width);
        GuardedDeviceBuffer scratch(std::max<std::size_t>(ws_bytes, 1));
        WorkspaceArena ws(DeviceSpan{scratch.data(), scratch.bytes()});
        Tensor t_ctx(d_ctx.p, DType::BF16, {g_hidden, width, batch}),
            t_pos(d_pos.p, DType::I32, {width, batch}), t_cnt(d_cnt.p, DType::I32, {batch}),
            t_sl(d_sl.p, DType::I32, {batch});
        const ops::ContextKVMaterializeExecutionEnvelope env{0U, static_cast<std::uint32_t>(width)};
        auto reset_all = [&] {
            for (auto& s : storage) {
                s.cache_k.fill(0xa5);
                s.cache_v.fill(0xa5);
            }
            cuda_synchronize();
        };
        auto launch = [&](cudaStream_t stream) {
            ops::context_kv_materialize(t_ctx, t_pos, t_cnt, t_sl, views, static_cast<float>(g_theta),
                                        env, ws, stream);
        };
        reset_all();
        launch(nullptr);
        cuda_synchronize();
        failures += verify_run("nemochonk hybrid decode eager", width, batch, counts, slots, positions, context);
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "hybrid stream");
        {
            DecodeGraphDefinition def;
            DecodeGraphExecutable exec;
            def.capture(stream, [&] { launch(stream); });
            exec.instantiate(def);
            std::vector<int> next_counts{9, 16, 3, 0}, next_slots{7, 1, 4, -1},
                next_pos(width * batch, -1);
            for (int b = 0; b < batch; ++b)
                for (int i = 0; i < next_counts[b]; ++i) next_pos[b * width + i] = 4970 + b * 5 + i;
            reset_all();
            d_cnt.copy_from_host(next_counts.data(), batch * 4);
            d_sl.copy_from_host(next_slots.data(), batch * 4);
            d_pos.copy_from_host(next_pos.data(), width * batch * 4);
            exec.launch(stream);
            cuda_synchronize(stream);
            failures += verify_run("nemochonk hybrid decode graph", width, batch, next_counts,
                                   next_slots, next_pos, context);
        }
        cuda_check(cudaStreamDestroy(stream), "destroy hybrid stream");
    }
    // Case 2: Prefill W=128, B=1 crossing 4096 (linear 4050..4177 on layer 4).
    {
        const int width = 128, batch = 1;
        std::vector<int> counts{width}, slots{3}, positions(width);
        for (int i = 0; i < width; ++i) positions[i] = 4050 + i;
        const auto context = make_context(width, 0x952U);
        auto d_ctx = to_device_bf16(context), d_pos = to_device_i32(positions),
             d_cnt = to_device_i32(counts), d_sl = to_device_i32(slots);
        const auto ws_bytes = ops::context_kv_materialize_workspace_capacity_bytes(5, 1, width, width);
        GuardedDeviceBuffer scratch(std::max<std::size_t>(ws_bytes, 1));
        WorkspaceArena ws(DeviceSpan{scratch.data(), scratch.bytes()});
        Tensor t_ctx(d_ctx.p, DType::BF16, {g_hidden, width, 1}),
            t_pos(d_pos.p, DType::I32, {width, 1}), t_cnt(d_cnt.p, DType::I32, {1}),
            t_sl(d_sl.p, DType::I32, {1});
        for (auto& s : storage) {
            s.cache_k.fill(0xa5);
            s.cache_v.fill(0xa5);
        }
        cuda_synchronize();
        ops::context_kv_materialize(t_ctx, t_pos, t_cnt, t_sl, views, static_cast<float>(g_theta),
                                    {0U, static_cast<std::uint32_t>(width)}, ws, nullptr);
        cuda_synchronize();
        failures += verify_run("nemochonk hybrid prefill", width, 1, counts, slots, positions, context);
    }
    return failures;
}

} // namespace

INFERNIX_OP_TEST(context_kv_materialize) {
    try {
        if (cuda_unavailable()) {
            std::cout << "context_kv_materialize: SKIP (CUDA unavailable)\n";
            return 77;
        }
        // Qwen3.8-27B's drafter (5 layers, H 5120, theta 1e7), Qwen3.8-Flash-Next's (5, H 2560,
        // theta 1e4), Qwen3.5-122B-A10B's (6, H 3072, theta 1e7), Qwen4-35B-A3B's (5, H 2048,
        // theta 1e7, 2 KV heads), and NemoChonk Nano's hybrid cyclic+RoPE / linear+NoPE drafter.
        const int failures = run_geometry(5, 5120, 1.0e7) + run_geometry(5, 2560, 1.0e4) +
                             run_geometry(6, 3072, 1.0e7) + run_geometry(5, 2048, 1.0e7, 2) +
                             run_nemochonk_hybrid();
        if (failures != 0) {
            std::cerr << "context_kv_materialize failures=" << failures << '\n';
            return 1;
        }
        std::cout << "context_kv_materialize: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "context_kv_materialize: " << error.what() << '\n';
        return 1;
    }
}
