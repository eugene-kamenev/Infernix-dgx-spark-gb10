---
library_name: infernix
pipeline_tag: text-generation
inference: false
license: other
license_name: tencent-hy-license
license_link: https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE
base_model:
  - RadixArk/Hy4.1-flash-NVFP4
base_model_relation: quantized
tags:
  - infernix
  - hy4.1
  - hy_v4_flash
  - nvfp4
  - fp8
  - moe
  - speculative-decoding
  - blackwell
  - dgx-spark
  - conversational
  - cuda
---

# Hy4.1 Flash NVFP4 + FP8 for Infernix

> **AI disclaimer:** the conversion, the engine code that runs it and most of this card were made with AI
> (Claude). It is hobby work and is likely to be neither complete nor entirely accurate.

> **No download.** The converted weights are not published. This card describes the artifact that the
> [Hy4.1 Flash guide](../../docs/hy4_1-flash.md#convert) tells you how to make.

Tencent's [Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash), 42 layers with 512 routed experts of which 16 run for each
token, for one **DGX Spark**. Text only. The source is RadixArk's NVFP4 export,
[RadixArk/Hy4.1-flash-NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4), revision
`1e84bce5843fd80cb48d9bc0c8cfe9bc1b543be9`.

The routed experts are the checkpoint's own 4-bit words, unchanged. The dense matrices are stored in FP8, so this is not a bit-exact
copy of the checkpoint.

## Files

| File | Bytes | What it is |
|---|---:|---|
| `Hy4.1-Flash-NVFP4-FP8-Infernix.infernix` | 32,000,000,000 | the artifact, first part: the path to give the server |
| `….infernix.part-0001`, `….infernix.part-0002` | 32,000,000,000 and 27,079,878,144 | its other parts; keep them beside the first |
| `….infernix.ngram` | 128,732,684,288 | the Engram volume in BF16, read from NVMe while the model runs |
| `….infernix.dfly` | 925,279,234 | optional: the checkpoint's DFly2.1 drafter, large matrices in FP8, the rest in BF16 |

## Quantization

| Tensors | Format |
|---|---|
| Routed experts | NVFP4 with the checkpoint's activation scales, unchanged |
| Attention, shared experts, dense layer, Engram projections, output head | FP8 (E4M3), one BF16 scale per row |
| Token embedding, router, attention index, norms, mixers | the checkpoint's BF16 or FP32, unchanged |
| Engram rows | BF16, unchanged, in the volume |
| Vision tower | left out |

## Run

```bash
./presets/hy4.1-flash-128k.sh
```

The preset serves one request at a time at a context of 131,072 tokens, with thinking off unless a request asks for it. It plans about
100 GiB of memory with the drafter. The [guide](../../docs/hy4_1-flash.md) has the settings.

> **Warning.** The model obeys orders hidden in files. An order dressed up as a new user message was obeyed 18 of 20 times. Let a
> person confirm every tool call that deletes, sends or runs something.

## Quality

Compared with an FP32 reference that uses the same weights, the engine picks the same top token at 99.5% of 2,573 positions of source
code, 98.6% of 3,000 positions of documentation and 94.2% of 3,000 positions of unseen text. The last one misses our own limit of 95%.
On 8,192 tokens of public documentation it is 98.2%.

The dense FP8 weights raise the perplexity by 0.7% and 0.9% over the checkpoint on two texts of about 2,600 and 3,000 tokens. On the
8,192-token text the loss is 0.013 nats lower, the top token is the checkpoint's at 96.2% of positions, and the mean KL divergence is 0.022, about
three times that of BF16 rounding. The checkpoint is RadixArk's, with NVFP4 experts. Nothing was compared with Tencent's full-precision weights. [Details and limits](../../docs/hy4_1-flash.md#quality).

## Performance

One DGX Spark, one request at a time: 21 tokens a second for prose, code and thinking, and about 20.5 seconds to read a prompt of 31,995
tokens. With the drafter: 23 for prose, 36 for thinking, 43 for code and 72 for returning an edited file. [Conditions and limits](../../docs/hy4_1-flash.md#performance).

## License

Hy4.1 Flash is under the **Tencent Hy License, Version 1.0** ([LICENSE](LICENSE)). It is derived from the Apache License 2.0 but is not
that license. In short, and without replacing the text:

- **Passing it on (Section 4).** A converted artifact is a Derivative Work. Give recipients a copy of the license, state prominently
  what was changed ([NOTICE](NOTICE)), and keep the existing notices. Section 10 keeps applying to every recipient.
- **Large services (Section 10.2).** A business that gives third parties remote access to model inference or fine-tuning ("MaaS")
  needs a separate written license from Tencent if its worldwide gross revenue exceeds US$50 million in any consecutive 12 months, or before
  using the model in a product or service with more than 100 million monthly active users in any calendar month.
- **Internal use (Section 10.3).** Section 10.2 does not apply to purely internal use, if neither the model nor its outputs are made
  available to third parties.
- **Trademarks (Section 6).** The license gives no right to Tencent's names and marks.
