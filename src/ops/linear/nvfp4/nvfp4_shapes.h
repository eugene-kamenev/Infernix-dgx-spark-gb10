#pragma once
#include "infernix/ops/linear.h"
#include "ops/linear/nvfp4/nvfp4_launch.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"

namespace infernix::ops::detail {
struct Nvfp4LinearShape {
    std::int32_t n, k;
    Nvfp4Launch a16;
    void (*a4)(const Tensor&, const Weight&, Tensor&, Nvfp4A4Workspace, cudaStream_t);
    bool (*uses_a4)(std::int32_t min_tokens, std::int32_t max_tokens);
    void (*pair)(const Tensor&, const Weight&, Tensor&, Nvfp4A4Workspace, cudaStream_t) = nullptr;
    std::int32_t pair_min_tokens = 0;
    Nvfp4Launch a16_rht16_decode = nullptr;
    Nvfp4Launch invariant        = nullptr;
    bool fp32_output             = false;
    void (*residual)(const Tensor&, const Weight&, Tensor&, WorkspaceArena&, cudaStream_t) = nullptr;
    std::size_t (*residual_bytes)(std::int32_t max_tokens)                                 = nullptr;
};

extern const Nvfp4LinearShape kNvfp4N14336K5120;
extern const Nvfp4LinearShape kNvfp4N16384K5120;
extern const Nvfp4LinearShape kNvfp4N34816K5120;
extern const Nvfp4LinearShape kNvfp4N5120K6144;
extern const Nvfp4LinearShape kNvfp4N5120K17408;
// Qwen3.8-Flash-Next dense Tier-1 shapes (A16-only).
extern const Nvfp4LinearShape kNvfp4N16384K2560;
extern const Nvfp4LinearShape kNvfp4N13952K2560;
extern const Nvfp4LinearShape kNvfp4N12800K2560;
extern const Nvfp4LinearShape kNvfp4N2560K6144;
// The [16384,2560] GDN projection on the same routes, rows [0,10240) written to qkv [10240,T] and
// rows [10240,16384) to z [6144,T] (gdn_input_proj).
void launch_nvfp4_n16384_k2560_split(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                     cudaStream_t stream,
                                     LinearPolicy policy = LinearPolicy::A16Only,
                                     LinearRoutes routes = LinearRoutes::Exact,
                                     WorkspaceArena* workspace = nullptr);
// The [13952,2560] QSA projection on the same routes, writing q [6144,T], gate [6144,T], k [512,T],
// v [512,T], iq [512,T], and ik [128,T] directly (attn_input_proj).
void launch_nvfp4_n13952_k2560_split(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                                     Tensor& k, Tensor& v, Tensor& iq, Tensor& ik,
                                     cudaStream_t stream,
                                     LinearPolicy policy = LinearPolicy::A16Only,
                                     LinearRoutes routes = LinearRoutes::Exact,
                                     WorkspaceArena* workspace = nullptr);
// The same projection over x [2560,B] (B = 1..8 sequences of one position each) with the GDN causal
// convolution in its epilogue (gdn_input_proj_conv_snapshot's routes form).
void launch_nvfp4_n16384_k2560_conv_snapshot(const Tensor& x, const Weight& weight,
                                             const Tensor& conv_weight, Tensor& conv_states,
                                             const Tensor& initial_state_slots,
                                             const Tensor& snapshot_base_slots, Tensor& query,
                                             Tensor& key, Tensor& value, Tensor& z,
                                             cudaStream_t stream,
                                             WorkspaceArena* workspace = nullptr);
// Qwen3.8-Flash-Next W4-dense tier (recipe `qwen3_8_flash_next_nvfp4_w4dense`).
extern const Nvfp4LinearShape kNvfp4N2048K2560;
extern const Nvfp4LinearShape kNvfp4N6144K2560;
extern const Nvfp4LinearShape kNvfp4N512K2560;
extern const Nvfp4LinearShape kNvfp4N128K2560;
extern const Nvfp4LinearShape kNvfp4N10240K2560;
extern const Nvfp4LinearShape kNvfp4N2560K2560;
extern const Nvfp4LinearShape kNvfp4N1280K2560;
extern const Nvfp4LinearShape kNvfp4N2560K640;
// Inkling 2 Mini DFlash2 drafter (block_scale_k16_m128x4_v1, A16Only).
extern const Nvfp4LinearShape kNvfp4N13824K2304;
extern const Nvfp4LinearShape kNvfp4N2304K6912;
// Qwen4-35B-A3B dense W4 shapes (A16Only).
extern const Nvfp4LinearShape kNvfp4N12288K2048;
extern const Nvfp4LinearShape kNvfp4N2048K4096;
extern const Nvfp4LinearShape kNvfp4N9856K2048;
extern const Nvfp4LinearShape kNvfp4N1024K2048;
extern const Nvfp4LinearShape kNvfp4N2048K512;
extern const Nvfp4LinearShape kNvfp4N10240K2048;
// Qwen4 companion NVFP4 shapes (A16Only).
// NemoChonk (Mistral 5 Nano) trunk shapes (A16Only).
extern const Nvfp4LinearShape kNvfp4N3072K3072;
extern const Nvfp4LinearShape kNvfp4N9216K3072;
extern const Nvfp4LinearShape kNvfp4N4608K3072;
extern const Nvfp4LinearShape kNvfp4N3072K1536;
extern const Nvfp4LinearShape kNvfp4N1536K3072;
extern const Nvfp4LinearShape kNvfp4N4096K3072;
extern const Nvfp4LinearShape kNvfp4N3072K4096;
extern const Nvfp4LinearShape kNvfp4N256K3072;
extern const Nvfp4LinearShape kNvfp4N512K3072;
extern const Nvfp4LinearShape kNvfp4N768K3072;
extern const Nvfp4LinearShape kNvfp4N3072K768;
extern const Nvfp4LinearShape kNvfp4N12288K3072;
extern const Nvfp4LinearShape kNvfp4N24576K3072;
extern const Nvfp4LinearShape kNvfp4N5120K3072;
extern const Nvfp4LinearShape kNvfp4N3072K12288;
extern const Nvfp4LinearShape kNvfp4N3072K15360;
extern const Nvfp4LinearShape kNvfp4N3072K6144;
// Qwen4-35B-A3B DSpine2 drafter shapes (A16Only; kNvfp4N3072K4096 is defined in nemochonk.cu).
extern const Nvfp4LinearShape kNvfp4N10496K2048;
extern const Nvfp4LinearShape kNvfp4N1536K2048;
extern const Nvfp4LinearShape kNvfp4N2048K12288;
extern const Nvfp4LinearShape kNvfp4N2048K2048;
extern const Nvfp4LinearShape kNvfp4N2048K6144;
extern const Nvfp4LinearShape kNvfp4N2560K2048;
extern const Nvfp4LinearShape kNvfp4N4096K6144;
extern const Nvfp4LinearShape kNvfp4N4224K2048;
extern const Nvfp4LinearShape kNvfp4N6144K2048;
extern const Nvfp4LinearShape kNvfp4N8192K2048;
// Qwen4-35B-A3B [12288,2048] GDN projection: split rows [0,8192) -> qkv [8192,T], [8192,12288) -> z [4096,T].
void launch_nvfp4_n12288_k2048_split(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                     cudaStream_t stream,
                                     LinearPolicy policy = LinearPolicy::A16Only,
                                     LinearRoutes routes = LinearRoutes::Exact,
                                     WorkspaceArena* workspace = nullptr);
// Qwen4-35B-A3B [12288,2048] GDN projection with causal conv snapshot in its epilogue.
void launch_nvfp4_n12288_k2048_conv_snapshot(const Tensor& x, const Weight& weight,
                                             const Tensor& conv_weight, Tensor& conv_states,
                                             const Tensor& initial_state_slots,
                                             const Tensor& snapshot_base_slots, Tensor& query,
                                             Tensor& key, Tensor& value, Tensor& z,
                                             cudaStream_t stream,
                                             WorkspaceArena* workspace = nullptr);
// Qwen4-35B-A3B [9856,2048] QSA input + indexer projection: split rows
// [0,4096) q, [4096,8192) gate, [8192,8704) k, [8704,9216) v, [9216,9728) iq, [9728,9856) ik.
void launch_nvfp4_n9856_k2048_split(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                                    Tensor& k, Tensor& v, Tensor& iq, Tensor& ik,
                                    cudaStream_t stream,
                                    LinearPolicy policy = LinearPolicy::A16Only,
                                    LinearRoutes routes = LinearRoutes::Exact,
                                    WorkspaceArena* workspace = nullptr);
extern const Nvfp4LinearShape kNvfp4N8704K6656;
extern const Nvfp4LinearShape kNvfp4N6656K4096;
extern const Nvfp4LinearShape kNvfp4N39936K6656;
extern const Nvfp4LinearShape kNvfp4N6656K19968;
extern const Nvfp4LinearShape kNvfp4N6656K33280;
extern const Nvfp4LinearShape kNvfp4N8960K1536;

} // namespace infernix::ops::detail
