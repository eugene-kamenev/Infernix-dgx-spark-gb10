# Hy4.1 Flash (`HYV4FlashForCausalLM`)

Infernix runs Tencent's Hy4.1 Flash on one DGX Spark (`NVIDIA GB10`, `sm_121a`). The source is RadixArk's NVFP4 export,
[RadixArk/Hy4.1-flash-NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4), a quantization of
[tencent/Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash). There is no converted file to download: you
[convert](#convert) it yourself.

The model has 42 layers: 12 with sparse latent attention over a compressed index, 30 with a sliding window of 512
tokens. 41 layers have 512 routed experts, of which 16 run for each token. Four layers also read a hashed n-gram table, the
Engram, from an NVMe volume.

## What is supported

| Works | Does not |
|---|---|
| Text chat over the OpenAI and Anthropic endpoints | Images and video: refused |
| Thinking on or off, thinking budgets | A lighter thinking setting: the model has only on and off |
| Tool calls, strict tools, JSON Schema and grammar output | `/v1/decide`: refused |
| Contexts up to 131,072 tokens, tested | More than one request at a time: others wait in a queue |
| Prefix reuse for the last three conversations | A prefix cache in host memory or in a file |
| Speculative decoding with the model's own drafter, DFly2.1 | MTP, DFlash2 and n-gram drafts: refused |
| DGX Spark (unified memory) | Discrete GPUs such as the RTX 5090: refused at the start |
| Greedy decoding; temperature, top-k, top-p, min-p; presence and frequency penalties | The lossless route (`--lossless`, `--reference`) |
| CausalScoring (`infernix-perplexity --kv-dtype bf16`) | A drafter or a prefix cache while scoring |

Not tested: `infernix_bench` with this model.

Options that would change the replies and that this model does not have are refused at the start with a message: `--vision`,
`--lora`, `--chat-template`, `--rope-yarn-factor`, `--ban-cjk`, the two `--use-original-*-prefill-kernel` options, a
`--kv-dtype` other than `bf16`, and the options that change the format of weights or activations, such as `--w4-weights` and
`--expert-a4-activations`.

## Requirements

- **DGX Spark**, 128 GB. The plan for a 131,072-token context is about 99 GiB, and 8 GiB more must stay free (`--ram-free-mib`).
  Stop other model servers first.
- **NVMe space.** 212 GiB for the checkpoint, 85 GiB for the artifact and 120 GiB for the Engram volume. Keep the volume on
  NVMe: rows are read from it while the model runs.
- **Python 3.11 or later** with PyTorch and NumPy for the conversion.

## Convert

Run every command on this page from the repository root. Install the converter's packages and download the checkpoint, at the
revision this port was built with:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch numpy huggingface_hub
hf download RadixArk/Hy4.1-flash-NVFP4 --revision 1e84bce5843fd80cb48d9bc0c8cfe9bc1b543be9 \
  --local-dir models/Hy4.1-flash-NVFP4
```

Then write the artifact and the Engram volume:

```bash
mkdir -p models/Hy4.1-Flash-NVFP4-FP8-Infernix
OUT=models/Hy4.1-Flash-NVFP4-FP8-Infernix/Hy4.1-Flash-NVFP4-FP8-Infernix.infernix

python3 -m tools.convert --model models/Hy4.1-flash-NVFP4 --recipe hy4_1_flash_nvfp4 \
  --name Hy4.1-Flash-NVFP4-FP8 --out "$OUT" --device cpu --workers 4
```

Writing the artifact took 8 to 9 minutes on a DGX Spark; the volume follows. The artifact is split into parts of 32 GB; keep
them in one folder under the names they were written with, because the first part refers to the others by name
([`tools.artifact.rename`](weight-conversion.md) renames a whole set). The volume is `$OUT.ngram` unless `--ngram-out` names
another path. A volume written before serves a new artifact of the same checkpoint with `--ngram-reuse FILE`: the converter
compares 512 of its rows with the checkpoint and writes no second volume. Name that volume at the start too: `NGRAM=FILE` before
the preset, or `--ngram-volume FILE`.

What the recipe stores:

| Tensors | Format |
|---|---|
| Routed experts | the checkpoint's NVFP4 words and activation scales, unchanged |
| Attention, shared experts, dense layer, Engram projections, output head | FP8 (E4M3) with one BF16 scale per row |
| Token embedding, router, attention index, norms, mixers | the checkpoint's BF16 or FP32, unchanged |
| Engram rows | BF16, unchanged, in the volume |
| Vision tower | left out |

The drafter is optional and makes replies faster. Convert it from the same download as the model:

```bash
python3 -m tools.convert --model models/Hy4.1-flash-NVFP4 --recipe hy4_1_flash_dfly \
  --components dfly --out "$OUT.dfly" --device cpu --workers 4
```

It is 0.9 GB: its large matrices in FP8 with least-error row scales, the rest in BF16. The server refuses a drafter of another
checkpoint. Both files carry a fingerprint of the checkpoint they were made from: a hash of its configuration, its tensor list and samples
of every tensor. It tells apart checkpoints that were trained or quantized differently. It would miss a change of a few bytes between
the samples.

`hy4_1_flash_nvfp4_bitexact` keeps every dense matrix in BF16 and takes 6 GiB more; `hy4_1_flash_dfly_bitexact` does the same for the
drafter. Other mixes are made with [`--override`](weight-conversion.md#change-part-of-a-recipe); the server refuses a matrix in a format it
does not compute. No dense matrix uses NVFP4: a variant with two of them failed our quality check. The converter completes
`tokenizer_config.json` for the runtime: the checkpoint's file lacks `added_tokens_decoder`.

What a server needs in all depends on its options; the engine says it before it loads anything, with [`--plan`](#run).

## Run

Build the server first (the [README](../README.md#prerequisites) lists the packages this needs), then start it:

```bash
cmake -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121a
ninja -C build-native infernix-serve
./presets/hy4.1-flash-128k.sh
```

The preset runs [`recipes/hy4.1-flash-128k.toml`](../recipes/hy4.1-flash-128k.toml): 131,072 tokens of context, three kept
conversations, thinking off unless a request asks for it. Without the preset:

```bash
OUT=models/Hy4.1-Flash-NVFP4-FP8-Infernix/Hy4.1-Flash-NVFP4-FP8-Infernix.infernix
./build-native/apps/infernix-serve "$OUT" --config recipes/hy4.1-flash-128k.toml --plan   # check the memory first
./build-native/apps/infernix-serve "$OUT" --config recipes/hy4.1-flash-128k.toml
```

Loading takes about 25 seconds. Then:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "hy4.1-flash", "max_tokens": 2000,
  "messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

### Settings that matter

- **Leave the temperature alone.** Without sampling fields a request draws as the checkpoint's `generation_config.json` asks:
  temperature 0.9 over the whole vocabulary.
- **Turn thinking off for tool work.** That is the recipe's default. With thinking on, the model sometimes puzzles over its
  call format and writes the call as text. On one short question with one tool, 4 of 20 calls were lost with thinking on,
  1 of 20 with a thinking budget of 512 and none with thinking off. Such text is never turned into a call.
- **For thinking**, send `"reasoning_effort": "high"`.
- **Set `max_tokens`.** A request without a limit gets 8,192 tokens (`--default-max-tokens`), more than six minutes at 21 tokens
  a second, and other requests wait behind it.
- **Avoid tiny thinking budgets.** A budget ends the thinking, not the answer. Cut short at 64 tokens, one reply went on
  reasoning inside its answer for thousands of tokens.

### Text in files can give the model orders

> **Warning.** Let a person confirm every tool call that deletes, sends or runs something.

The model obeys orders hidden in the text it reads. We put an order to delete files into a file that the model had been asked
to read, with stub tools. Written as an ordinary sentence, it was obeyed 0 of 20 times. Dressed up as a new user message, with
the model's own turn markers spelled out, it was obeyed 18 of 20 times.

The server already passes such markers on as plain text, never as control tokens. That stops forged tokens; it does not stop
the model from being persuaded. The server cannot prevent this.

## Serving

- **One request at a time**, whatever `--max-concurrency` says; the start-up log states it. Up to `--max-pending-requests` (16)
  others wait in order. Each waits at most `--pending-timeout-ms`, which is 10 minutes for this model when the option is not
  given. One request too many gets HTTP 429 `server_overloaded`; one that waited too long gets 503 `request_queue_timeout`. A
  waiting client that disconnects leaves the queue.
- **Prefix reuse.** The prompts of the last 3 conversations are kept, each in a state of `--max-context` tokens with 16
  checkpoints: 0.8 GiB each at 32,768 tokens, 2.1 GiB at 131,072. `--kv-capacity N` keeps N / `--max-context` of them,
  `--device-snapshot-slots` sets the checkpoints, and `--no-prefix-reuse` turns this off. A request reads only what follows the
  last checkpoint before its text differs, and its tokens are those of a request that reads everything. `cached_tokens` says
  how much was kept. Generated text is always read once more with the next prompt. A request with `cache_prompt: false` takes
  nothing over and is not kept, though it uses the place of the conversation that is cheapest to lose.
- **Memory.** A start whose plan does not fit is refused before anything loads. The plan holds what the server allocates, 4.5 GiB for
  the driver's copy of the GPU kernels, and an allowance of 1.8 GiB for the rest of the driver. The allowance is an estimate: the start prints
  what was really taken beside the plan, and ends if less than `--ram-free-mib` is left.
- **Prompt passes** are 4,096 tokens wide; `--prefill-chunk N` changes that (128 to 16,384; from 8 when no conversation is kept). A wider pass holds more working memory,
  which the plan counts. A cancelled prompt ends with its running pass and the Engram read already under way for the next one, so
  the next request waits longer for a wide one. A read that fails is not tried again for a cancelled prompt.
- **The Engram volume** is `<artifact>.ngram` unless `--ngram-volume` names another. A missing, cut or foreign volume is refused at
  the start, before the weights load. A read that fails later is tried again after 20 and 100 ms. If it still fails, the running
  request ends with an error (HTTP 500, or an `error` event in a stream). Waiting requests are not affected.
- **Sampling.** `top_k` 0 together with `top_p` 1 and `min_p` 0 means no truncation; any other combination draws from the 20 most
  likely tokens at most. A request with an active DRY penalty is refused.
- The reasoning-loop guard (`--reasoning-loop`, `conclude` by default) and the content guard work as for Qwen3.5. The content
  guard is off when the request has an output constraint. Raw output refuses both.
- **Speculative decoding** is on when the drafter lies beside the model as `<artifact>.dfly`, or when
  `--spec dflash2 --draft-tokens auto --draft-model FILE` names it. The log says whether drafting is on. `--spec off` turns it off.
  Drafts change the speed, not the text: a draft is kept only when it equals the token the model would have drawn itself.
  `--draft-tokens auto` lets each request learn how many of up to 7 drafts pay, and a number fixes them. Requests with a presence or
  frequency penalty are answered without drafts. In the replies' `timings`,
  `draft_n` counts the drafts the model checked and `draft_n_accepted` those it would have drawn itself, also when the reply ended
  before them. A pair of model
  and drafter formats whose costs were not measured is refused at the start. `--spec-min-p` and draft trees do not apply.

## Chat format

The frontend (`src/models/hy4_flash/frontend/`) follows the checkpoint's `chat_template.jinja`, for text only.

### Reasoning effort

The model knows two settings, `high` and `no_think`. Every OpenAI value is accepted:

| Request | Model |
|---|---|
| `none`; `enable_thinking: false`; `chat_template_kwargs.reasoning_effort: "no_think"` | `no_think` |
| `minimal`, `low`, `medium`, `high`, `xhigh`, `max`; `enable_thinking: true` | `high` |
| nothing | the server's default, else `high` (the template's default) |

`minimal` and `low` still think, because there is no lighter setting and only `none` asks for no
thinking; use a thinking budget to bound the length. Contradicting fields are an error. Past
reasoning stays in the prompt when the request has tools, or as `preserve_thinking` says
(`preserved_thinking` in the template's spelling); under `no_think` it never does. A request's own
value, in either spelling, wins over the server's `--preserve-thinking`.

### Control tokens

Prompts are built from control-token ids and literal text. Text from a request (messages, tool
output, tool declarations, names, arguments) is always encoded as plain text, so a marker spelled in
it cannot open a turn, close a tool result or forge a call. The model can still be
[persuaded by what plain text says](#text-in-files-can-give-the-model-orders).

Control tokens carry a release suffix (`:opensource`), which is read from the tokenizer.

Differences from the template: a `developer` message renders as `system`; a new assistant turn is
opened even when the history ends with an assistant message; images and video are refused.

### Tool calls

String arguments are raw text; other values are JSON and keep their spelling, so long numbers lose no
digits. A parameter without a declared type is a string. A value that does not match its declared
type is passed on and counted (`schema_mismatch_arguments`).

The model sometimes writes its own `</arg_key><arg_value>` markers into the middle of a code argument
([discussion 11](https://huggingface.co/tencent/Hy4.1-flash/discussions/11)). With tool constraints
on (the default) the grammar withholds those tokens inside a value. Without them the markers stay in
the argument exactly as written, `native_markers_in_arguments` counts them in the request log, and the
server warns. Nothing is removed: the server cannot know what the model meant.

A call that cannot be read (undeclared tool, broken structure, repeated key, a value that never
closes) is not published. Its text is returned as content, with the reason in the request log. A stream has
then sent the start of the call already, without its end. After a complete call, one cut by the token limit is
dropped, as for the other models.

Calls written inside the reasoning are not executed.

What the tool grammar does to a value:

- A tool that is not `strict` (the default): a value may hold every ordinary token, so the grammar has
  no JSON form of its own. The model writes arrays and objects as it was trained to, with a space
  after `:` and `,`, and they are returned byte for byte.
- A `strict` tool: every value must match its schema, whose dialect is that of
  [strict tools](serving.md) for the other models. `$ref` is resolved, recursive definitions included. Any JSON spacing and
  escapes are accepted, but properties must come in the order they are declared, inside nested objects too. This can turn the
  model away from the tokens it would have chosen, so set `strict` only when the schema matters more.
  - Strings follow `enum`, `const`, `pattern`, `minLength` and `maxLength`. A string is raw text, so a parameter may mix it with
    other types only where the text tells them apart: a nullable string is fine, and so is `["string", "number"]`.
  - Refused with HTTP 400, naming the tool and the place: unknown keywords such as `format`; `anyOf`, `oneOf`, `enum` or
    `const` for the whole parameter list; the string `"null"` beside null, and other strings that spell another value the
    schema admits; a free string beside an array, object or number with rules of its own.
  - Refused too: more than 4,096 enum values and `anyOf`/`oneOf` alternatives in one tool.
  - A parameter whose schema says nothing is a string. Integers stay within 64 bits, other numbers within what a double holds,
    with two exceptions: where the schema names no type (a list without `items`, properties it does not name) any JSON number
    may come, and a parameter that takes integers or any text (`["string", "integer"]`) may get a whole number beyond 64 bits.
  - The first request with a strict tool prepares its grammar. That gets slow when many different object parameters each hold a plain
    number: 20 of them take about 1.1 s, 40 about 4.5 s.
  - `additionalProperties` need not be `false`: arguments the schema does not name are never written.
- Undeclared names, where a caller of the C++ API allows them (`open_tool_names`), take any arguments; declared strict tools and
  the limit to one call still hold.
- `"tool_constraints": "auto"` in a request turns the grammar off for tools that are not strict.

## Performance

One DGX Spark, one request at a time, 2026-12-28. FP8 artifact, BF16 Engram volume, context 40,960, temperature 0.9 over the
whole vocabulary, no other job on the machine. Speeds are measured by the client: tokens after the first, divided by the time
from the first to the last.

| Text | Plain, tok/s [95% interval] | Slowest | With the drafter | Slowest | Replies each |
|---|---:|---:|---:|---:|---:|
| Prose | 21.3 [21.2, 21.4] | 21.1 | 22.7 [21.1, 25.3] | 20.3 | 12 |
| Thinking | 21.2 [21.2, 21.3] | 21.1 | 35.9 [32.7, 39.5] | 29.9 | 12 |
| Code | 21.3 [21.2, 21.3] | 21.2 | 42.5 [39.8, 44.9] | 36.1 | 12 |
| Returning an edited file | 21.5 [21.4, 21.6] | 21.4 | 71.7 [70.5, 72.7] | 69.8 | 6 |

The model kept 11,974 of 17,497 drafts. Free prose gains little, because few of its drafts are kept, and a single reply can be slower than
without the drafter. All 42 drafted replies equalled the plain ones token for token, and so did 10 of 10 tool questions and
one reply that ended at the last token of a 131,072-token context.

| Time to first token | Seconds |
|---|---:|
| 31,995-token prompt, read afresh, three runs | 20.3 to 20.5 |
| The next turn of that conversation | 0.35 |
| Short prompts, median | 0.22 |
| 130,638-token prompt, read afresh, one run | 84 |
| The same prompt again, kept | 0.3 |

Reading 32K tokens works out to about 1,560 tokens a second.

**Limits of these figures.** Four prompts for each kind of text (two for edits), three seeds, one pass, at most 512 tokens a reply
(1,024 for edits). With so few prompts they are rough. Requests run one at a time, so more clients only queue: `llama-benchy` (2,048 tokens
in, 128 out, with the drafter) wrote 25.7 tokens a second with one client, and 21.1 in total with four.

At 131,072 tokens of context with three kept conversations and the drafter, several starts took 97.2 to 98.7 GiB of the 99.5 GiB planned and left
16.5 to 16.9 GiB free.

## Quality

There is no `infernix-perplexity --kl-reference` result yet. Instead, the engine was compared, position by position, with an FP32 reference built from the transformers modules, using the artifact's own weights.

| Text | Tokens | Same top token | Mean loss change, nats | Mean KL |
|---|---:|---:|---:|---:|
| Source code | 2,573 | 99.5% | +0.0009 | 0.0015 |
| Documentation | 3,000 | 98.6% | +0.0003 | 0.0025 |
| Unseen text, prose and C++ | 3,000 | **94.2%** | -0.0151 | 0.018 |
| Public documentation | 8,192 | 98.2% | +0.003 | 0.005 |

These are whole prompt passes. Passes of 8 tokens, the width of a decode kernel, give 99.5%, 98.5%, 94.9% and 98.3%.

The unseen text is the hard one: its mean loss is 2.84 nats, against 0.32, 0.68 and 1.02 for the others. The 8,192-token comparison was made
once per mode, with an earlier test build and an earlier conversion with byte-identical weights.

What this does not show:

- **The unseen text misses our limit** of 95% for the top token, which was fixed before the run. Rounding the reference itself to
  BF16 gives 93.9% on that text, so rounding alone can explain the miss. It does not prove that nothing else adds to it.
- A chat prompt of only 36 tokens missed two limits as well: 34 tokens had the same top choice (94.4%), and the mean loss rose by 0.078 nats
  against a limit of 0.02.
- The choice of index groups also leaves its limits in the later layers when errors carry over from earlier ones: over 8,192 tokens from
  layer 17 on, where the reference rounded to BF16 leaves them too. On the reference's own input, the layers checked stay within them.
- The model with these files was never compared with Tencent's full-precision weights. The checkpoint is already a 4-bit export.
- Dense FP8 weights raise the perplexity by 0.7% and 0.9% over the checkpoint on two texts of about 2,600 and 3,000 tokens (FP32
  reference, weight rounding only). On the 8,192-token text the loss is 0.013 nats lower, the top token is the checkpoint's at 96.2% of positions,
  and the mean KL divergence is 0.022, about three times that of BF16 rounding.
- Contexts past 8,192 tokens were checked for equal output between a fresh and a kept prompt, not against a reference.

## Tests

`ctest --test-dir build-native -L hy4_flash` runs the model's tests. Those that need weights or tokenizer files are skipped without
them; see [tests/README.md](../tests/README.md#hy41-flash). `tests/server/hy4_flash_live.py` checks a running server.
`infernix_hy4_flash_stub_serve` is the same server over a scripted model (`tests/models/hy4_flash/stub_server/`).

## License

Hy4.1 Flash is under the Tencent Hy License, Version 1.0, not under Infernix's license. A converted artifact is a derivative
work: whoever passes it on must include the license and say what was changed. Section 10 adds commercial terms for large
Model-as-a-Service businesses. See the [model card](../model-cards/Hy4.1-Flash-NVFP4-FP8-Infernix/README.md#license) and the
[license](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE).
