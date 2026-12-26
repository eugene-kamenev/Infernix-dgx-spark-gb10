# GB10 (`sm_121a`) `NemoChonk-Nano-95B-A7B` Wave 2 Optimization Tasks (2026-12-25)

- **Date:** 2026-12-25
- **Target Architecture:** NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 24 MiB L2, 128 GiB LPDDR5X UMA at `249.9 GB/s` read / `227.1 GB/s` R+W, 20-core Grace ARMv9.2 CPU, 1:1 FP32/FP16 HMMA parity, `494.5 TFLOP/s` MXFP4 / `498.3 TFLOP/s` NVFP4 OMMA)
- **Prerequisite Wave 1 Baseline:** [`docs/tasks/20261225-nemochonk-gb10-perf-tasks.md`](20261225-nemochonk-gb10-perf-tasks.md), [`docs/gb10/20261225-changelog.md`](../gb10/20261225-changelog.md)

---

## 1. Wave 1 Measured Baseline to Beat (2026-12-25 on GB10)

| Workload (`llama-benchy`, `--no-cache --runs 3`) | `c=1` `tg128` (`pp`) | `c=2` `tg128` (`pp`) | `c=4` `tg128` (`pp`) |
|---|---|---|---|
| `pp2048 tg128 @ d0` | **`121.26 t/s`** (`4,239 pp`) | **`164.72 t/s`** (`4,360 pp`) | **`224.11 t/s`** (`4,388 pp`) |
| `pp2048 tg128 @ d8192` | **`110.48 t/s`** (`6,342 pp`) | **`142.48 t/s`** (`6,413 pp`) | **`201.85 t/s`** (`6,397 pp`) |
| `pp2048 tg128 @ d16384` | **`100.73 t/s`** (`6,716 pp`) | **`147.18 t/s`** (`6,771 pp`) | **`188.80 t/s`** (`6,751 pp`) |
| `pp512 tg128 @ d0` | **`108.36 t/s`** | **`176.85 t/s`** | **`240.79 t/s`** |

- **`infernix_bench` (`pp2048+tg128`, `dflash2 + auto tree + ngram 15`):**
  - `c=1`: `51.88 ± 0.05 out`, `102.55 ± 0.09 eng`, `44.62 ± 0.02 batch t/s` (`spec acc 0.002688172043`, `378/378` rounds)
  - `c=4` (`--rows distinct`): `57.45 ± 20.22 out`, `83.95 ± 8.87 eng`, `102.18 ± 0.08 batch t/s` (`spec acc 0.1723329426`, `1089/915` rounds)
- **Quality Gates (Non-Negotiable):** NIAH 64k **`32/32` PASS** & **`256/256` PASS**, `tool-eval-bench --short` **`100/100` (`15/15`)**, `infernix_cuda_stack_check` **`0` spills**, `--reproducible` bit-invariant.

---

## 2. Wave 2 Task Matrix

| ID | Priority | Task | Primary Files | Target Bottleneck | Status |
|---|---|---|---|---|---|
| **W2-T06** | **P0** | Sibling Input-Sharing GEMV Fusion: Fused Dual BF16 `[w_decay; w_beta]` (`96` rows, alignment-safe `load_bf16x8_any_align`, `T <= 64`) **reverted** after `5,688` SASS insns / `372` LDGs regressed `c=1` (`-2.6%` `infernix_bench`, `-5%..-13.7%` `llama-benchy`); Multi-4 NVFP4 deferred | `src/ops/linear/bf16/`, `include/infernix/ops/linear.h`, `forward.cpp` | Skinny BF16 launch & unaligned fallback overhead | `[x]` |
| **W2-T01** | **P0** | Tree-Shared Prefix Indexer Pooling (`DFlash2` trees at `d8k / d16k / d64k`): tested both `QsaBlk8Pool`+`can_reuse` and root-only `can_tree_root_pool`; **reverted** after NIAH 256/256 dropped to `254/256` (`wrong_numbers(2)`) | `src/models/nemochonk/execution/forward.cpp` | `5×–8×` depth tree indexer work (blocked by 256-needle recall) | `[x]` |
| **W2-T04** | **P1** | Collapse 9-Segment `BatchDecodeGraph` into 1 Monolithic CUDA Graph via device `DsaGraphLayerDesc` (`dsa_batch_append_kvi_device`, `dsa_attention_batched_device`, `lanes >= 1` + `tree_masks`) for dense `n <= top_k` + skip redundant `214 MiB` `q2_g64_fp16` `output_head_screen` when `output_head_tiered` active: **kept** (`DFlash2 pp512 @ d0` `c=1`: `109.10 -> 133.43` `+22.3%`, `c=2`: `167.77 -> 188.11` `+12.1%`, `c=4`: `246.43 -> 254.95`; `MTP pp512 @ d0` `c=1`: `118.32 -> 125.90` `+6.4%`, `c=2`: `185.56 -> 197.57` `+6.5%`) | `src/models/nemochonk/execution/{decode.{h,cpp},forward.{h,cpp},parameters.cpp}`, `program/{fast_paths.cpp,program.cpp}`, `src/ops/*/dsa_attention.*` | 9 graph segments + eager host DSA launches + redundant 214 MiB screen head | `[x]` |
| **W2-T02** | **P1** | Transposed `m16n8k64` `OMMA` Decode/Verify MoE (`mxfp4_moe_dedup_omma_kernel`, `tc=7 (fp4=7)`, `0` spills) + fused clamped-$\text{ReLU}^2$ + `e2m1x2` epilogue: **evaluated & kept opt-in/unqualified** (`INFERNIX_NARROW_MOE_A4=1`) after regressing MTP `pp512 @ d0` `-20%..-28%` (`100.86 / 151.08 / 198.87 t/s`) due to uncoalesced 4B weight loads + A4 quant overhead and causing NIAH 256/256 reasoning loop (`0/256`) | `src/ops/kernel/mxfp4_moe.cuh`, `src/ops/launcher/mxfp4_moe.cu` | `22–32%` MXFP4 MoE SIMT unpack + `FP16 act` DRAM round-trip | `[x]` |
| **W2-T03** | **P1** | Zero-Marginal-Byte Root-Coalesced Draft Budgeting (`eff_lead_experts`: `4 -> 3 -> 2` for `c=1, 2, 3+` while keeping 100% of `s_has_base[e]==1` free) [kept] + opt-in `INFERNIX_DFLASH_BATCH_TREES=1` | `src/ops/launcher/mxfp4_moe.cu`, `src/models/nemochonk/program/program.cpp` | Marginal draft-only experts at `c=2..4` | `[x]` |
| **W2-T05** | **P1** | Hybrid N-Gram Grafted into `DFlash2` Draft Proposals (`5..11`-token `SuffixAutomaton` continuation hints via `ops::dflash2_apply_ngram_hints`, default-on `INFERNIX_DFLASH_NGRAM_HINTS=1`): **kept** (`pp512 d0 c=1` `110.35 -> 128.54` `+16.5%`, `c=4` `255.11 -> 270.43` `+6.0%`, `pp2048 d8192 c=4` `216.52 -> 223.71` `+3.3%`, zero regressions) | `src/models/nemochonk/program/program.cpp`, `src/models/nemochonk/execution/dflash2.{h,cpp}`, `src/ops/*/dsa_attention.*` | Free extra acceptance on medium n-gram matches (`T=1.0` & `T=0.0`) | `[x]` |
| **W2-T07** | **P0** | Final Gate C Sign-Off + Future Levers 1–3 (`CausalScoring` + `--lossless`/`--reference` Tier A & B KL certification, Modes 2–4 sparse/hierarchical `d >= 2049` monolithic `BatchDecodeGraph` + `pdl::Dependency::Serialized` fix, `W2-T05`, `MTP-T04`): serial CTest (`0` failures, `0` spills), `--reproducible` bit-invariant (`c=1` & `c=4 @ d>2048`), full 12-point `llama-benchy` on DFlash2 & MTP, NIAH `32/32` & `256/256` PASS, `tool-eval-bench --short` `100/100` (`15/15`) | `recipes/nemochonk-nano-{fastest,mtp}.toml`, `docs/gb10/20261225-changelog.md`, `docs/perplexity.md`, `docs/maintainer/lossless-route.md` | Full `AGENTS.md` honest disclosure & quality verification | `[x]` |
