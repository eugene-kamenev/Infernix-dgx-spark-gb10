# GB10 (`sm_121a`) `NemoChonk-Nano-95B-A7B` MTP Decoding Optimization Tasks (2026-12-25)

- **Date:** 2026-12-25
- **Target Architecture:** NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 24 MiB L2, 128 GiB LPDDR5X UMA at `249.9 GB/s` read / `227.1 GB/s` R+W, 20-core Grace ARMv9.2 CPU, 1:1 FP32/FP16 HMMA parity, `494.5 TFLOP/s` MXFP4 / `498.3 TFLOP/s` NVFP4 OMMA)
- **Prerequisite Campaigns:** [`docs/tasks/20261225-nemochonk-gb10-perf-tasks.md`](20261225-nemochonk-gb10-perf-tasks.md), [`docs/tasks/20261225-nemochonk-gb10-wave2-tasks.md`](20261225-nemochonk-gb10-wave2-tasks.md), [`docs/gb10/20261225-changelog.md`](../gb10/20261225-changelog.md)
- **Recipe & Launcher:** [`recipes/nemochonk-nano-mtp.toml`](../../recipes/nemochonk-nano-mtp.toml), [`presets/nemochonk-nano-mtp.sh`](../../presets/nemochonk-nano-mtp.sh)

---

## 1. Acceptance Criteria & Zero-Regression Gates

1. **`llama-benchy` MTP (`./presets/nemochonk-nano-mtp.sh`, `--no-cache --runs 3`)**: Net speedup and zero systematic regressions across `pp2048 tg128 @ d0, d8192, d16384` and `pp512 tg128 @ d0` at `c = 1, 2, 4`.
2. **`llama-benchy` DFlash2 (`./presets/nemochonk-nano-fast.sh`, `--no-cache --runs 3`)**: Zero regression whenever shared Ops or `batch_trunk_forward` change.
3. **Zero Spills:** `ctest --test-dir build-native -R infernix_cuda_stack_check --output-on-failure` PASS (`0` new `STACK>0` or `LOCAL>0` symbols).
4. **Correctness & Reproducibility:** Affected serial CTests (`-j 1`) PASS; `--reproducible` bit-invariant (all approximate MTP drafter optimizations gated off under `--reproducible`).
5. **Quality Gates (`presets/nemochonk-nano-mtp.sh`):** 64k NIAH **`32/32` PASS** & **`256/256` PASS** (`0` dup, `0` wrong); `tool-eval-bench --short` **`100/100` (`15/15`)**.

---

## 2. Clean MTP Baseline (Before MTP Campaign)

### 2.1 Live-Server `llama-benchy` (`./presets/nemochonk-nano-mtp.sh`, `--no-cache --runs 3`)

| Workload | `c=1` `tg128` (`pp`) | `c=2` `tg128` (`pp`) | `c=4` `tg128` (`pp`) |
|---|---|---|---|
| `pp2048 tg128 @ d0` | `110.56 ± 6.09 t/s` (`4,688 pp`) | `181.76 ± 11.24 t/s` (`4,348 pp`) | `263.86 ± 1.73 t/s` (`4,396 pp`) |
| `pp2048 tg128 @ d8192` | `107.11 ± 9.54 t/s` (`6,631 pp`) | `181.49 ± 8.67 t/s` (`6,483 pp`) | `254.59 ± 6.81 t/s` (`6,475 pp`) |
| `pp2048 tg128 @ d16384` | `94.45 ± 18.90 t/s` (`6,874 pp`) | `180.24 ± 6.46 t/s` (`6,803 pp`) | `251.09 ± 4.34 t/s` (`6,804 pp`) |
| `pp512 tg128 @ d0` | `115.04 ± 5.55 t/s` (`2,277 pp`) | `186.72 ± 8.50 t/s` (`2,036 pp`) | `265.00 ± 3.88 t/s` (`2,017 pp`) |

### 2.2 Deterministic `infernix_bench` (`--spec mtp --draft-tokens auto --ngram-draft-tokens 15`, `-r 3 --warmup 1`)

| Workload | `decode out t/s` | `batch out t/s` | `spec acc` | `spec round/fb` |
|---|---:|---:|---:|---:|
| `T=1.0 c=1 pp2048+tg128` | `85.89 ± 21.47` | `66.95 ± 12.82` | `0.5644` | `146/64` |
| `T=1.0 c=4 pp2048+tg128` | `48.06 ± 6.16` | `114.16 ± 1.79` | `0.3279` | `305/205` |
| `T=1.0 c=1 pp8192+tg128` | `75.17 ± 2.24` | `43.36 ± 0.73` | `0.4521` | `133/75` |
| `T=1.0 c=2 pp8192+tg128` | `58.68 ± 1.06` | `54.55 ± 0.53` | `0.1275` | `54/47` |
| `Greedy c=1 pp2048+tg128` | `125.48 ± 0.38` | `89.44 ± 0.25` | `0.8961` | `111/24` |
| `Greedy c=4 pp2048+tg128` | `65.83 ± 11.75` | `121.39 ± 0.20` | `0.5014` | `924/453` |

---

## 3. Task Matrix (`MTP-T01` .. `MTP-T10`)

| ID | Priority | Wave | Task | Primary Files | Status |
|---|---|---|---|---|---|
| **MTP-T02** | P0 | A | Eliminate Per-Step Host `cudaStreamSynchronize` in `MtpCumGate` (greedy `c=1`; kept for sampled `c=1` after A/B) + Pin All MTP Round Host I/O | `src/models/nemochonk/program/program.cpp` | `[x]` |
| **MTP-T03** | P0 | A | Batch `mtp_append_history` Across All `B` Lanes + Fuse `embed + dual_rmsnorm_concat` | `src/ops/{kernel,launcher,wrapper}/rmsnorm.*`, `forward.{h,cpp}`, `program.cpp` | `[x]` |
| **MTP-T09** | P2 | A/C | Single-Kernel Verify Pack/Transpose (`B >= 1`) [kept] & Re-Sweep `K = 2` at `c = 3..4` [tested, regressed `-7.6%..-8.4%`, kept `K_cap = 1` default] | `src/ops/launcher/dsa_attention.cu`, `src/models/nemochonk/program/program.cpp` | `[x]` |
| **MTP-T01** | P0 | B | Prune MTP Drafter's 512-Expert Top-10 MoE (`top-6` / `mass_cap=0.28`, compacted `out_topk`) | `src/ops/{kernel,launcher,wrapper}/sigmoid_router.*`, `forward.cpp` | `[x]` |
| **MTP-T05** | P1 | B | Priority-Ordered Shortlist LM Head on MTP Draft Steps (`max_scan_rows=65536`; `32768` regressed acceptance) | `src/models/nemochonk/execution/forward.cpp` | `[x]` |
| **MTP-T06** | P1 | B | Intra-Round (`d=0 -> d=1..K-1`) MTP DSA Historical Indexer Reuse at `d >= 8192` | `src/models/nemochonk/execution/forward.cpp`, `program.cpp` | `[x]` |
| **MTP-T08** | P1 | A/C | `ops::rmsnorm_dual` [kept] + `T=1` MoE PDL [kept]; zero-repack 3-way NVFP4 & dual-BF16 deferred | `src/ops/{kernel,launcher,wrapper}/rmsnorm.*`, `mxfp4_moe.{cuh,cu}`, `forward.cpp` | `[x]` |
| **MTP-T07** | P1 | C | Capture Sampled Tail (`speculative_sample_sparse_drafts`) Inside `MtpStepGraph::seg_post` + 24-slot graph cache | `src/models/nemochonk/execution/{decode.h,forward.h,forward.cpp}`, `program.cpp` | `[x]` |
| **MTP-T04** | P0 | D | Zero-Extra-Step Root-Fork Mini-Tree (`W_tree = K + 2`, `B == 1`, `ops::mtp_pack_root_fork_verify_inputs`, `INFERNIX_MTP_ROOT_FORK=0` default-off after A/B: `+4.6%..+6.5%` at `pp512 d0 c=1` vs `-1.0%` at `pp2048 d8192 c=1` because `tree_masks` disables `QsaBlk8Pool`) | `src/models/nemochonk/program/program.cpp`, `src/ops/*/dsa_attention.*` | `[x]` |
| **MTP-T10** | P2 | D | Transposed `m16n8k64` `OMMA` + Fused `e2m1x2` Epilogue Prototype on Narrow MoE (`u_count >= 2`) *(deferred)* | `src/ops/kernel/mxfp4_moe.cuh`, `src/ops/launcher/mxfp4_moe.cu` | `[ ]` |

---

## 4. Experiment & A/B Log

- **Wave A (`MTP-T02`, `MTP-T03`, `MTP-T08a`, `MTP-T09a`):**
  - Greedy `c=1` (`pp2048+tg128`): `125.48 -> 137.00 out t/s` (`+9.18%`), Greedy `c=4`: `121.39 -> 123.38 batch t/s` (`+1.64%`).
  - Sampled `T=1.0 c=1`: `85.89 -> 93.77 out t/s` (`+9.17%`) with `MtpCumGate` kept enabled for `!greedy_path`; disabling `MtpCumGate` on `T=1.0` regressed to `72.59 t/s` (`-15.5%`), so `MtpCumGate` is kept for sampled `c=1` and disabled for greedy `c=1`.
- **Wave B (`MTP-T01`, `MTP-T05`, `MTP-T06`):**
  - Greedy `c=1`: `137.00 -> 138.22 out t/s` (`+10.15%` vs baseline), Greedy `c=4`: `123.38 -> 126.03 batch t/s` (`+3.82%` vs baseline).
  - Deep context `pp8192+tg128` (`MTP-T06` intra-round indexer reuse): `T=1.0 c=1` `75.17 -> 91.54 out t/s` (`+21.78%`), `T=1.0 c=2` `58.68 -> 68.88 out t/s` (`+17.38%`).
  - Negative finding: `INFERNIX_MTP_DRAFT_SHORTLIST=32768` dropped `T=1.0 c=1` to `74.48 t/s` (`spec acc 0.40`); `65536` kept full acceptance.
- **Wave C (`MTP-T07`, `MTP-T08d`, `MTP-T09b`):**
  - Greedy `c=1`: `138.44 ± 0.23 out t/s` (`+10.33%` vs baseline); `T=1.0 c=4`: `50.76 out` (`+5.62%`).
  - Negative finding (`MTP-T09b`): `INFERNIX_MTP_C4_KCAP=2` regressed both `T=1.0 c=4` (`50.76 -> 46.49 out`, `-8.4%`) and `Greedy c=4` (`125.93 -> 116.38 batch`, `-7.6%`); kept `K_cap = 1` default for `rows >= 3`.
- **Final Live-Server `llama-benchy` (`./presets/nemochonk-nano-mtp.sh`, `--no-cache --runs 3`):**
  - `pp2048 tg128 @ d0`: `c=1` `110.56 -> 112.27` (`+1.55%`), `c=2` `181.76 -> 182.84` (`+0.59%`), `c=4` `263.86 -> 259.91` (`-1.50%` within `±3.29`).
  - `pp2048 tg128 @ d8192`: `c=1` `107.11 -> 104.19` (within `±8.58`), `c=2` `181.49 -> 185.47` (`+2.19%`), `c=4` `254.59 -> 265.22` (`+4.18%`).
  - `pp2048 tg128 @ d16384`: `c=1` `94.45 -> 107.15` (`+13.45%`), `c=2` `180.24 -> 175.62` (`-2.56%`), `c=4` `251.09 -> 256.09` (`+1.99%`).
  - `pp512 tg128 @ d0`: `c=1` `115.04 -> 114.44` (flat, `pp` `+4.1%`), `c=2` `186.72 -> 194.92` (`+4.39%`), `c=4` `265.00 -> 265.53` (`+0.20%`).
- **Post-Lever-2/3 Final Live-Server `llama-benchy` (`./presets/nemochonk-nano-mtp.sh`, Modes 1–4 monolithic `BatchDecodeGraph`, `--no-cache --runs 3`):**
  - `pp2048 tg128 @ d0`: `c=1` `116.54 ± 3.04` (`4,118 pp`), `c=2` `186.26 ± 4.67` (`4,228 pp`), `c=4` `270.97 ± 2.30` (peak `279.33`, `4,210 pp`).
  - `pp2048 tg128 @ d8192`: `c=1` `112.26 ± 11.57` (`6,248 pp`), `c=2` `186.48 ± 5.45` (`6,289 pp`), `c=4` `270.55 ± 7.30` (peak `281.67`, `6,314 pp`).
  - `pp2048 tg128 @ d16384`: `c=1` `113.92 ± 8.61` (`6,670 pp`), `c=2` `173.86 ± 9.30` (`6,707 pp`), `c=4` `258.66 ± 4.13` (peak `267.67`, `6,725 pp`).
  - `pp512 tg128 @ d0`: `c=1` `115.83 ± 2.31` (`1,845 pp`), `c=2` `184.85 ± 9.82` (`1,940 pp`), `c=4` `271.93 ± 2.64` (peak `282.67`, `1,971 pp`).
- **Verification:** Serial CTests (`infernix_cuda_stack_check` `0` spills, `infernix_dsa_attention_test`, `infernix_mxfp4_moe_test`, `infernix_mxfp4_moe_budget_test`, `infernix_nemochonk_program_real_test`) 100% PASS; `--reproducible` bit-invariant (`c=1` & `c=4 @ d>2048`); 64K NIAH `32/32` PASS (`out=1260, reas=943`) & `256/256` PASS (`0` dup, `0` wrong, `out=9563, reas=7001, finish=stop` with `--default-thinking-budget 7000`); `tool-eval-bench --short` **`100/100` (`15/15`)**.
