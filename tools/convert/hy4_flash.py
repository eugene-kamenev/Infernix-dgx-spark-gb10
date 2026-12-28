"""Hy4.1 Flash (``HYV4FlashForConditionalGeneration``) architecture adapter: config, source tensors, packing groups and the
DFly2.1 drafter as a companion. The source is an experts-only ModelOpt NVFP4 export (RadixArk/Hy4.1-flash-NVFP4): every other
weight is BF16 or FP32. Recipes live in official_recipes, the Engram hash and table in hy4_flash_engram.

Every checkpoint tensor is consumed or belongs to a part that is left out (vision, the drafter); an unknown one is an error.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from math import prod
import os
from pathlib import Path
from typing import Mapping

import torch

from tools.artifact.file_io import O_BINARY
from .expert_banks import ExpertBankSource
from .hy4_flash_engram import EngramTable, checkpoint_spec, engram_config
from .hy4_flash_tokenizer import tokenizer_resources
from .model import Model, Parameter
from .qwen3_5 import _f32, _positive
from .qwen4_exp import _expert_input_scales, ngram_geometry
from .resources import token_domain
from .sources.logical import LogicalSource, select_rows
from .sources.safetensors import SafetensorsSource, tensor_source

SOURCE_ARCHITECTURE = "HYV4FlashForConditionalGeneration"
ARCHITECTURE = "HYV4FlashForCausalLM"
MODEL_TYPE = "hy4_flash"
RESOURCES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json")
TOKEN_MAP_ROLE = "engram_token_map.i32"
LEFT_OUT = ("vit.", "model.dfly_layers.")  # the vision tower, and the drafter of build_dfly_companion
_LAYER_KINDS = {"deepseek_sparse_attention": "sparse", "sparse_attention": "sparse", "sliding_attention": "sliding"}


def is_hy4_flash(config: Mapping) -> bool:
    return config.get("architectures") == [SOURCE_ARCHITECTURE]


def _require(config: dict, values: dict, label: str) -> None:
    for key, value in values.items():
        if key not in config or config[key] != value or type(config[key]) is not type(value):
            raise ValueError(f"{label}.{key}: this implementation needs {value!r}, got {config.get(key)!r}")


def text_config(source: dict) -> dict:
    """The text component's config record; every switch of the reference that changes the
    mathematics is checked against the one form this port implements."""

    if not is_hy4_flash(source):
        raise ValueError(f"not a Hy4.1 Flash checkpoint: {source.get('architectures')!r}")
    c = source["text_config"]
    _require(c, {
        "attention_bias": False, "use_mla": True, "gated_mla": True, "gating_type": "elementwise", "gate_groups": 1,
        "gate_lora_op": "none", "o_groups": 1, "o_lora_op": "none", "learnable_sink": True, "qk_norm": True,
        "full_nope": False, "sandwich_norm": True, "dsa_skip_attn_post_norm": False, "use_dsa": True,
        "use_compressed_indexer": True, "compressed_indexer_key_pooling": "gated",
        "compressed_indexer_reuse_fine_indexer": False, "compressed_indexer_skip_fine_select": True,
        "enable_ihc": True, "hidden_act": "silu", "moe_router_use_sigmoid": True,
        "moe_router_enable_expert_bias": True, "norm_topk_prob": True, "n_group": 1, "topk_group": 1,
        "n_shared_experts": 1, "tie_word_embeddings": False, "num_nextn_predict_layers": 0,
        "engram_isolate_fffd_namespace": False,
    }, "text_config")
    size = {key: _positive(c.get(key), f"text_config.{key}") for key in (
        "hidden_size", "vocab_size", "num_hidden_layers", "max_position_embeddings", "intermediate_size",
        "moe_intermediate_size", "routed_expert_hidden_size", "n_routed_experts", "num_experts_per_tok",
        "num_attention_heads", "swa_num_attention_heads", "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim",
        "qk_rope_head_dim", "v_head_dim", "sliding_window", "index_topk", "hc_mult", "first_k_dense_replace",
        "compressed_indexer_head_dim", "compressed_indexer_num_attention_heads", "compressed_indexer_compress_ratio",
        "compressed_indexer_group_topk", "compressed_indexer_candidate_topk")}
    for key in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"):
        if c.get("swa_" + key) != size[key]:
            raise ValueError(f"text_config.swa_{key}: both attention forms must share one head geometry")
    ratio = size["compressed_indexer_compress_ratio"]
    if not size["compressed_indexer_group_topk"] * ratio == size["compressed_indexer_candidate_topk"] == size["index_topk"]:
        raise ValueError("text_config: the indexer's group budget disagrees with index_topk")
    layers = size["num_hidden_layers"]
    kinds = [_LAYER_KINDS[kind] for kind in c["layer_types"]]
    ffn = [{"dense": "dense", "sparse": "moe"}[kind] for kind in c["mlp_layer_types"]]
    if len(kinds) != layers or [int(k == "sliding") for k in kinds] != c["swa_pattern"]:
        raise ValueError("text_config.layer_types disagrees with swa_pattern")
    if ffn != ["dense"] * size["first_k_dense_replace"] + ["moe"] * (layers - size["first_k_dense_replace"]):
        raise ValueError("text_config.mlp_layer_types disagrees with first_k_dense_replace")
    rope = {_LAYER_KINDS[key]: value for key, value in c["rope_parameters"].items()}
    for kind, value in rope.items():
        _require(value, {"rope_type": "default", "mrope_interleaved": True}, f"rope_parameters.{kind}")
        if 2 * sum(value["mrope_section"]) != size["qk_rope_head_dim"]:
            raise ValueError("rope_parameters: mrope_section must cover the rotary width")
    return {
        "architectures": [ARCHITECTURE],
        "model_type": MODEL_TYPE,
        **{key: size[key] for key in (
            "hidden_size", "vocab_size", "num_hidden_layers", "max_position_embeddings", "intermediate_size",
            "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "sliding_window")},
        "rms_norm_eps": _f32(c["rms_norm_eps"], "text_config.rms_norm_eps"),
        "layer_types": kinds,
        "ffn_layer_types": ffn,
        "sparse_num_attention_heads": size["num_attention_heads"],
        "sliding_num_attention_heads": size["swa_num_attention_heads"],
        "sparse_rope_theta": float(rope["sparse"]["rope_theta"]),
        "sliding_rope_theta": float(rope["sliding"]["rope_theta"]),
        "mrope_section": rope["sparse"]["mrope_section"],
        "index_num_heads": size["compressed_indexer_num_attention_heads"],
        "index_head_dim": size["compressed_indexer_head_dim"],
        "index_topk": size["index_topk"],
        "index_group_size": ratio,
        "num_experts": size["n_routed_experts"],
        "num_experts_per_tok": size["num_experts_per_tok"],
        "moe_intermediate_size": size["moe_intermediate_size"],
        "moe_latent_size": size["routed_expert_hidden_size"],
        "routed_scaling_factor": _f32(c["routed_scaling_factor"], "text_config.routed_scaling_factor"),
        "expert_gate_max": _f32(c["swiglu_limit"], "text_config.swiglu_limit"),
        "expert_up_limit": _f32(c["swiglu_limit"], "text_config.swiglu_limit"),
        "hc_streams": size["hc_mult"],
        "hc_eps": _f32(c["hc_eps"], "text_config.hc_eps"),
        "hc_magnitude": _f32(c["hc_magnitude"], "text_config.hc_magnitude"),
        "expert_a4_activations": "optional",
        "bos_token_id": c["bos_token_id"],
        "eos_token_id": c["eos_token_id"],
        "pad_token_id": c["pad_token_id"],
    }


def _finite(source: LogicalSource, name: str) -> LogicalSource:
    """``source``, refusing a NaN or an infinity, which a stored tensor would carry into every reply."""

    def read(begin: int, end: int) -> torch.Tensor:
        values = source.values(begin, end)
        if not bool(torch.isfinite(values).all()):
            raise ValueError(f"{name}: the checkpoint holds a non-finite value")
        return values

    return LogicalSource(source.shape, source.label, read)


class _Builder:
    """Adds parameters by source name, checking shape and dtype, and records what it consumed."""

    def __init__(self, model: Model, store: SafetensorsSource):
        self.model, self.store, self.consumed = model, store, set()

    def _source(self, name: str, shape: tuple[int, ...]) -> tuple[LogicalSource, str]:
        info = self.store.describe(name)
        if tuple(info.shape) != shape or info.dtype not in ("BF16", "F32"):
            raise ValueError(f"{name}: expected BF16 or F32 {shape}, got {info.dtype} {tuple(info.shape)}")
        self.consumed.add(name)
        return _finite(tensor_source(self.store, name, shape), name), "fp32" if info.dtype == "F32" else "bf16"

    def add(self, logical: str, name: str, shape: tuple[int, ...], *, dtype: str = "bf16", widen: bool = False,
            input: str | None = None, rows=None) -> None:
        """One tensor, or with ``rows`` the selected row ranges of a matrix (``shape`` is the whole). ``widen``: the
        checkpoint stores BF16, the artifact the same values in FP32."""
        source, stored = self._source(name, shape)
        if widen and (stored, dtype) == ("bf16", "fp32"):
            stored = dtype
        if rows is not None:
            source = select_rows(source, rows)
        self._put(logical, source, stored, dtype, input)

    def stack(self, logical: str, names: list[str], shape: tuple[int, ...], *, input: str | None = None) -> None:
        """Equal tensors stacked along rows: vectors become a matrix, matrices one taller matrix."""
        parts = [self._source(name, shape) for name in names]
        size = prod(shape)

        def read(begin: int, end: int) -> torch.Tensor:
            pieces = [part.values(max(begin, i * size) - i * size, min(end, (i + 1) * size) - i * size)
                      for i, (part, _) in enumerate(parts) if max(begin, i * size) < min(end, (i + 1) * size)]
            return torch.cat(pieces) if pieces else torch.empty(0, dtype=torch.bfloat16)

        whole = (len(names), *shape) if len(shape) == 1 else (len(names) * shape[0], shape[1])
        dtypes = {stored for _, stored in parts}
        if len(dtypes) != 1:
            raise ValueError(f"{logical}: the stacked tensors mix dtypes")
        self._put(logical, LogicalSource(whole, " + ".join(names), read), dtypes.pop(), "bf16", input)

    def half(self, logical: str, names: list[str], shape: tuple[int, int], side: int, *, input: str) -> None:
        """One half (``side`` 0 or 1) of the columns of equal BF16 matrices ``names``, whose rows follow one another."""
        parts = [self._source(name, shape) for name in names]
        rows, width = shape[0], shape[1] // 2

        def read(begin: int, end: int) -> torch.Tensor:
            pieces = []
            while begin < end:
                row, column = divmod(begin, width)
                last = min(rows * (row // rows + 1), -(-end // width))  # whole rows of one matrix
                low = row % rows
                whole = parts[row // rows][0].values(low * 2 * width, (low + last - row) * 2 * width)
                piece = whole.reshape(-1, 2 * width)[:, side * width : (side + 1) * width].reshape(-1)
                stop = min(end, last * width)
                pieces.append(piece[column : stop - row * width])
                begin = stop
            return torch.cat(pieces) if pieces else torch.empty(0, dtype=torch.bfloat16)

        if {stored for _, stored in parts} != {"bf16"}:
            raise ValueError(f"{logical}: the checkpoint must store BF16")
        source = LogicalSource((len(names) * rows, width), f"{' + '.join(names)} [columns, half {side}]", read)
        self._put(logical, source, "bf16", "bf16", input)

    def _put(self, logical, source, stored, dtype, input):
        if stored != dtype:
            raise ValueError(f"{logical}: the checkpoint stores {stored}, expected {dtype}")
        self.model.add(Parameter(logical, source.shape, source, None, () if input is None else (input,), dtype,
                                 residency=logical.split("/", 1)[0]))

    def attention(self, p: str, s: str, c: dict, heads: int, *, widen_sink: bool = False) -> None:
        h, nope, rope, v = c["hidden_size"], c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
        qr, kr, x = c["q_lora_rank"], c["kv_lora_rank"], p + "mixer_input"
        a, s = p + "attention/", s + "self_attn."
        self.add(a + "q_a", s + "q_a_proj.weight", (qr, h), input=x)
        self.add(a + "q_a_norm", s + "q_a_layernorm.weight", (qr,))
        self.add(a + "q_b", s + "q_b_proj.weight", (heads * (nope + rope), qr), input=a + "q_latent")
        self.add(a + "kv_a", s + "kv_a_proj_with_mqa.weight", (kr + rope, h), input=x)
        self.add(a + "kv_a_norm", s + "kv_a_layernorm.weight", (kr,))
        # Each head's kv_b rows are its unrotated key, then its value: stored as two matrices, because
        # attention over the latent uses them at different points.
        width = nope + v
        for role, low, high in (("key_b", 0, nope), ("value_b", nope, width)):
            self.add(a + role, s + "kv_b_proj.weight", (heads * width, kr), input=a + "kv_latent",
                     rows=tuple((i * width + low, i * width + high) for i in range(heads)))
        self.add(a + "output_gate", s + "linear_gate.weight", (heads * v, h), input=x)
        self.add(a + "output", s + "o_proj.weight", (h, heads * v), input=a + "gated_output")
        self.add(a + "sink", s + "learnable_sink_param", (heads,), dtype="fp32", widen=widen_sink)

    def indexer(self, p: str, s: str, c: dict) -> None:
        h, d, heads, x = c["hidden_size"], c["index_head_dim"], c["index_num_heads"], p + "mixer_input"
        i, s = p + "indexer/", s + "self_attn.compressed_indexer."
        self.add(i + "query", s + "query_projection.weight", (heads * d, c["q_lora_rank"]), input=p + "attention/q_latent")
        self.add(i + "head_weights", s + "head_weight_projection.weight", (heads, h), input=x)
        self.add(i + "token_key", s + "token_key_projection.weight", (d, h), input=x)
        self.add(i + "token_key_norm", s + "token_key_norm.weight", (d,))
        self.add(i + "pool_value", s + "key_value_projection.weight", (d, d), dtype="fp32")
        self.add(i + "pool_gate", s + "key_gate_projection.weight", (d, d), dtype="fp32")
        self.add(i + "pool_position_bias", s + "intra_group_ape", (c["index_group_size"], d), dtype="fp32")
        self.add(i + "group_key_norm", s + "key_norm.weight", (d,), dtype="fp32")

    def mlp(self, p: str, s: str, x: str, hidden: int, width: int) -> None:
        for role in ("gate", "up"):
            self.add(p + role, s + role + "_proj.weight", (width, hidden), input=x)
        self.add(p + "down", s + "down_proj.weight", (hidden, width), input=p + "product")
        self.model.packing_groups.append((p + "gate", p + "up"))

    def moe(self, p: str, s: str, c: dict) -> None:
        h, e, d, i = c["hidden_size"], c["num_experts"], c["moe_latent_size"], c["moe_intermediate_size"]
        x, m, s = p + "ffn_input", p + "moe/", s + "mlp."
        self.add(m + "router", s + "gate.weight", (e, h), input=x)
        self.add(m + "router_bias", s + "gate.e_score_correction_bias", (e,), dtype="fp32")
        self.add(m + "latent_down", s + "routed_expert_down_proj.weight", (d, h), input=x)
        self.add(m + "latent_up", s + "routed_expert_up_proj.weight", (h, d), input=m + "routed_output")
        self.mlp(m + "shared/", s + "shared_experts.", x, h, i)
        prefix = s + "experts."
        bank = ExpertBankSource((e, d, i), f"{self.store.path}:{prefix}*", self.store, prefix)
        self.model.add(Parameter(m + "experts", (e, d, i), bank, None, (m + "latent_input",), "nvfp4_mul"))
        self.model.add(Parameter(m + "expert_input_scales", (e, 3), _expert_input_scales(self.store, prefix, e), None, (),
                                 "fp32"))
        self.consumed.update(f"{prefix}{x}.{role}_proj.{leaf}" for x in range(e) for role in ("gate", "up", "down")
                             for leaf in ("weight", "weight_scale", "weight_scale_2", "input_scale"))

    def hyper(self, p: str, s: str, c: dict) -> None:
        n = c["hc_streams"]
        self.add(p + "weight", s + "hc_fn", (2 * n, n * c["hidden_size"]), dtype="fp32")
        self.add(p + "bias", s + "hc_base", (2 * n,), dtype="fp32")
        self.add(p + "scale", s + "hc_scale", (2,), dtype="fp32")

    def engram(self, p: str, s: str, c: dict) -> None:
        h, n, e = c["hidden_size"], c["hc_streams"], c["engram"]
        heads, d = (e["ngram_size"] - 1) * e["heads_per_ngram"], e["head_width"]
        g, x = p + "engram/", p + "engram/embedding"
        streams = range(n)
        # key [streams * hidden, width]: row stream * hidden + i. Key and value read one input.
        self.stack(g + "key", [f"{s}key_projs.{k}.weight" for k in streams], (h, heads * d), input=x)
        self.add(g + "value", s + "value_proj.weight", (h, heads * d), input=x)
        self.model.packing_groups.append((g + "key", g + "value"))
        # [streams + 1, hidden]: the gate adds the rows' biases in the order of key's and value's rows.
        self.stack(g + "bias", [*(f"{s}key_projs.{k}.bias" for k in streams), s + "value_proj.bias"], (h,))
        self.stack(g + "key_norm", [f"{s}norm_key.{k}.weight" for k in streams], (h,))
        self.stack(g + "query_norm", [f"{s}norm_query.{k}.weight" for k in streams], (h,))
        self.stack(g + "stream_scale", [f"{s}unified_per_hc_scales.{k}" for k in streams], (h,))
        self.stack(g + "head_norm", [f"{s}lookup_per_head_norms.{k}.weight" for k in range(heads)], (d,))
        self.add(g + "gamma", s + "unified_pre_gamma", (h,))
        self.consumed.update((s + "lookup_table", s + "multi_head_embedding.embedding.weight"))  # map and volume


def _check_consumed(store: SafetensorsSource, consumed: set[str]) -> None:
    unknown = [name for name in store.weight_map if name not in consumed and not name.startswith(LEFT_OUT)]
    absent = sorted(consumed - store.weight_map.keys())
    if unknown or absent:
        raise ValueError(f"unaccounted source tensors {unknown[:8]} ({len(unknown)}); absent {absent[:8]}")


def _tokenizer(root: Path, vocab: int):
    """The text resources: the checkpoint's own files, with tokenizer_config.json completed for the runtime."""

    data = {name: (root / name).read_bytes() for name in RESOURCES} | tokenizer_resources(root)
    count, special = token_domain(json.loads(data["tokenizer.json"]), json.loads(data["tokenizer_config.json"]), vocab)
    return data, count, special


def build_model(base: SafetensorsSource, *, components: tuple[str, ...] = ("text",)) -> Model:
    """The text model. Its Engram rows go to a volume of their own: ``hy4_flash_engram.engram_table``."""

    if components != ("text",):
        raise ValueError("a Hy4.1 Flash artifact holds the text component; --components dfly alone writes the drafter")
    c = text_config(base.config)
    spec = checkpoint_spec(base)
    table = EngramTable(base, spec)
    c["engram"] = engram_config(spec) | {"table": {"format": "bf16", **ngram_geometry(table.rows, table.row_bytes)}}
    data, count, special = _tokenizer(base.root, c["vocab_size"])
    data[TOKEN_MAP_ROLE] = spec.token_map.astype("<i4").tobytes()
    refs = {name: f"resource/text/{name}" for name in data}
    model = Model({"text": {"config": c, "resources": refs}}, resources={refs[name]: value for name, value in data.items()},
                  token_count=count, special_token_ids=special)
    b, h, vocab = _Builder(model, base), c["hidden_size"], c["vocab_size"]
    b.add("text/token_embedding", "model.embed_tokens.weight", (vocab, h))
    b.add("text/output_head", "lm_head.weight", (vocab, h), input="text/final_hidden")
    b.add("text/final_norm", "model.norm.weight", (h,))
    n = c["hc_streams"]
    for role, field, shape in (("weight", "fn", (n, n * h)), ("bias", "base", (n,)), ("scale", "scale", (1,))):
        b.add("text/final_mix/" + role, "model.hc_head.hc_head_" + field, shape, dtype="fp32")
    engram = {layer.layer: layer for layer in spec.layers}
    for i, (kind, ffn) in enumerate(zip(c["layer_types"], c["ffn_layer_types"])):
        p, s = f"text/layers/{i}/", f"model.layers.{i}."
        if i in engram:
            b.engram(p, s + "engram_layer.", c)
        b.hyper(p + "attention_mix/", s + "hc_attn_layer.hc_pre.", c)
        b.add(p + "attention_norm", s + "input_layernorm.weight", (h,))
        b.attention(p, s, c, c[f"{kind}_num_attention_heads"])
        if kind == "sparse":
            b.indexer(p, s, c)
        b.add(p + "attention_post_norm", s + "self_attn.post_proj_norm.weight", (h,))
        b.hyper(p + "ffn_mix/", s + "hc_mlp_layer.hc_pre.", c)
        b.add(p + "ffn_norm", s + "post_attention_layernorm.weight", (h,))
        if ffn == "dense":
            b.mlp(p + "mlp/", s + "mlp.", p + "ffn_input", h, c["intermediate_size"])
            b.add(p + "ffn_post_norm", s + "mlp.post_fc2_norm.weight", (h,))
        else:
            b.moe(p, s, c)
            b.add(p + "ffn_post_norm", s + "mlp.combine_output_norm.weight", (h,))
    _check_consumed(base, b.consumed)
    return model


DFLY_TARGET_FIELDS = ("architectures", "hidden_size", "vocab_size", "num_hidden_layers")
_DFLY_FIELDS = (
    "dfly_attn_causal", "dfly_attn_post_proj_norm", "dfly_block_size", "dfly_confidence_head_with_lc",
    "dfly_context_local_window", "dfly_enable_confidence_head", "dfly_enable_hidden_correction", "dfly_enable_ihc",
    "dfly_enable_logit_correction", "dfly_has_own_lm_head", "dfly_intermediate_size",
    "dfly_logit_correction_intermediate_size", "dfly_logit_correction_num_slots", "dfly_logit_correction_rank",
    "dfly_mask_token_id", "dfly_mlp_type", "dfly_mtp_fusion", "dfly_num_hidden_layers", "dfly_rms_norm_eps",
    "dfly_sample_from_anchor", "dfly_target_index_layer", "dfly_target_index_topk", "dfly_target_kv_layers")


def build_dfly_companion(base: SafetensorsSource) -> Model:
    """A companion artifact holding only the DFly2.1 drafter, loaded beside the model (``--draft-model``). The checkpoint of the
    model holds it too, so there is no second source. The drafter reuses the target's token embedding and output head; its config
    records the target identity the loader checks (``target_config``)."""

    target, raw = text_config(base.config), base.config
    config = {key.removeprefix("dfly_"): raw[key] for key in _DFLY_FIELDS}
    if config["enable_ihc"] or config["enable_hidden_correction"] or config["has_own_lm_head"] or \
            config["mlp_type"] != "dense" or config["mtp_fusion"] != "fuse012":
        raise ValueError("unsupported DFly form")
    config["target_config"] = {key: target[key] for key in DFLY_TARGET_FIELDS}
    _, count, special = _tokenizer(base.root, target["vocab_size"])
    model = Model({"dfly": {"config": config, "target": "text"}}, token_count=count, special_token_ids=special,
                  target=target, external_uses=(("text/output_head", "dfly/final_hidden"),))
    b, h, vocab, root = _Builder(model, base), target["hidden_size"], target["vocab_size"], "model.dfly_layers."
    for i in range(config["num_hidden_layers"]):
        p, s = f"dfly/layers/{i}/", f"{root}{i}."
        b.add(p + "attention_norm", s + "input_layernorm.weight", (h,))
        b.attention(p, s, target, target["sparse_num_attention_heads"], widen_sink=True)
        b.add(p + "attention_post_norm", s + "self_attn.post_proj_norm.weight", (h,))
        b.add(p + "ffn_norm", s + "post_attention_layernorm.weight", (h,))
        b.mlp(p + "mlp/", s + "mlp.", p + "ffn_input", h, config["intermediate_size"])
    b.add("dfly/final_norm", root + "final_norm.weight", (h,))
    f, s = "dfly/fusion/", root + "mtp_fusion."
    b.add(f + "projection", s + "eh_proj.weight", (h, 2 * h), input=f + "input")
    for role, field in (("embedding_norm", "enorm.weight"), ("hidden_norm", "hnorm.weight"), ("gate", "gate"),
                        ("gate1", "gate1"), ("gate2", "gate2")):
        b.add(f + role, s + field, (h,))
    f, s = "dfly/correction/", root + "logit_correction."
    rank, width = config["logit_correction_rank"], config["logit_correction_intermediate_size"]
    # The engine runs the hidden half of the gate and up rows once for a whole block and the embedding half once a draft.
    for side, name in enumerate(("hidden", "embedding")):
        b.half(f"{f}{name}_gate_up", [s + "gate_proj.weight", s + "up_proj.weight"], (width, 2 * h), side, input=f"{f}{name}_input")
    b.add(f + "down", s + "down_proj.weight", (rank, width), input=f + "product")
    b.add(f + "output", s + "out_proj.weight", (vocab, rank), input=f + "hidden")
    b.add(f + "embedding_norm", s + "embed_norm.weight", (h,))
    b.add(f + "hidden_norm", s + "hidden_norm.weight", (h,))
    b.add(f + "slot_scale", s + "slot_scale", (config["logit_correction_num_slots"],))
    b.add("dfly/confidence/weight", root + "confidence_head.proj.weight", (1, h + rank))
    b.add("dfly/confidence/bias", root + "confidence_head.proj.bias", (1,))
    unread = {name for name in base.weight_map if name.startswith(root)} - b.consumed
    if unread:
        raise ValueError(f"unaccounted DFly tensors: {sorted(unread)[:8]}")
    return model


SAMPLES, SAMPLE_BYTES = 4, 1024


def checkpoint_fingerprint(store: SafetensorsSource, workers: int = 16) -> str:
    """SHA-256 over the config, every tensor's name, dtype and shape, and samples of every tensor's bytes: all of a tensor up
    to 4 KiB, else four pieces of 1 KiB spread from its first byte to its last. The model and its drafter both carry it, so
    that the engine can refuse a drafter of another checkpoint. It depends on neither the shards' cut nor files beside them.

    It tells checkpoints of different training or quantization apart, as those differ throughout. It is no proof of equality:
    a change confined to bytes between the samples goes unseen."""

    names = sorted(store.weight_map)
    infos = [store.describe(name) for name in names]
    files = {path: os.open(path, os.O_RDONLY | O_BINARY) for path in {info.file for info in infos}}

    def sample(info) -> bytes:
        size = min(info.bytes, SAMPLE_BYTES)
        whole = info.bytes <= SAMPLES * SAMPLE_BYTES
        starts = (0,) if whole else [(info.bytes - size) * i // (SAMPLES - 1) for i in range(SAMPLES)]
        size = info.bytes if whole else size
        data = b"".join(os.pread(files[info.file], size, info.offset + start) for start in starts)
        if len(data) != size * len(starts):
            raise ValueError(f"{info.file}: short source read")
        return data

    digest = hashlib.sha256(json.dumps([store.config, [(n, i.dtype, i.shape) for n, i in zip(names, infos)]], sort_keys=True).encode())
    try:
        with ThreadPoolExecutor(workers) as pool:
            for data in pool.map(sample, infos, chunksize=256):
                digest.update(data)
    finally:
        for fd in files.values():
            os.close(fd)
    return digest.hexdigest()
