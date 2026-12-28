"""Hy4.1 Flash converter: tensor accounting, exact experts, recipes, the Engram volume and the drafter.

A synthetic checkpoint with the real names and a small geometry goes through the official command.
Expected values come from the source tensors and from decoders written here from the layout text, not
from the converter's own codecs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import struct

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tools.artifact.framing import HEADER
from tools.artifact.reader import Artifact
from tools.artifact.writer import ArtifactWriter
from tools.convert import __main__ as command, hy4_flash, hy4_flash_engram as engram, pipeline
from tools.convert.hy4_flash_tokenizer import CONTROL_TOKENS, END_OF_TEXT, SPLIT_PATTERNS
from tools.convert.official_recipes import RECIPES
from tools.convert.quantization.fp8_row import quantize_bf16_rows
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource

H, VOCAB, MAP, PAD = 64, 128, 120, 100
E, D, I = 4, 32, 48                      # experts, latent, intermediate (distinct, so a swap shows)
NOPE, ROPE, V, QR, KR = 12, 4, 16, 16, 32
HEADS = {"sparse": 2, "sliding": 4}
KINDS = ["sparse", "sparse", "sliding", "sparse"]
PRIMES = {"2": [[101, 103], [107, 109]], "4": [[113, 127], [131, 137]]}
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

CONFIG = {
    "architectures": ["HYV4FlashForConditionalGeneration"],
    "text_config": {
        "attention_bias": False, "use_mla": True, "gated_mla": True, "gating_type": "elementwise", "gate_groups": 1,
        "gate_lora_op": "none", "o_groups": 1, "o_lora_op": "none", "learnable_sink": True, "qk_norm": True,
        "full_nope": False, "sandwich_norm": True, "dsa_skip_attn_post_norm": False, "use_dsa": True,
        "use_compressed_indexer": True, "compressed_indexer_key_pooling": "gated",
        "compressed_indexer_reuse_fine_indexer": False, "compressed_indexer_skip_fine_select": True,
        "enable_ihc": True, "hidden_act": "silu", "moe_router_use_sigmoid": True,
        "moe_router_enable_expert_bias": True, "norm_topk_prob": True, "n_group": 1, "topk_group": 1,
        "n_shared_experts": 1, "tie_word_embeddings": False, "num_nextn_predict_layers": 0,
        "engram_isolate_fffd_namespace": False,
        "hidden_size": H, "vocab_size": VOCAB, "num_hidden_layers": 4, "max_position_embeddings": 4096,
        "intermediate_size": 96, "moe_intermediate_size": I, "routed_expert_hidden_size": D, "n_routed_experts": E,
        "num_experts_per_tok": 2, "num_attention_heads": 2, "swa_num_attention_heads": 4, "q_lora_rank": QR,
        "kv_lora_rank": KR, "qk_nope_head_dim": NOPE, "qk_rope_head_dim": ROPE, "v_head_dim": V,
        "swa_qk_nope_head_dim": NOPE, "swa_qk_rope_head_dim": ROPE, "swa_v_head_dim": V, "sliding_window": 8,
        "index_topk": 32, "hc_mult": 4, "first_k_dense_replace": 1, "compressed_indexer_head_dim": 8,
        "compressed_indexer_num_attention_heads": 2, "compressed_indexer_compress_ratio": 4,
        "compressed_indexer_group_topk": 8, "compressed_indexer_candidate_topk": 32,
        "layer_types": ["deepseek_sparse_attention" if k == "sparse" else "sliding_attention" for k in KINDS],
        "swa_pattern": [0, 0, 1, 0], "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
        "rope_parameters": {
            "deepseek_sparse_attention": {"mrope_interleaved": True, "mrope_section": [2, 0, 0], "rope_theta": 10000000,
                                          "rope_type": "default"},
            "sliding_attention": {"mrope_interleaved": True, "mrope_section": [2, 0, 0], "rope_theta": 10000,
                                  "rope_type": "default"}},
        "rms_norm_eps": 1e-05, "routed_scaling_factor": 3.998, "swiglu_limit": 10.0, "hc_eps": 1e-06, "hc_magnitude": 2.0,
        "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": PAD,
        "engram_fp8_embedding": False, "engram_layer_ids": [2, 4], "engram_max_ngram_size": 3, "engram_n_head_per_ngram": 2,
        "engram_n_embed_per_ngram": 16, "engram_pad_id": PAD, "engram_seed": 0, "engram_layer_head_vocab_sizes": PRIMES,
    },
    "dfly_attn_causal": True, "dfly_attn_post_proj_norm": True, "dfly_block_size": 8, "dfly_confidence_head_with_lc": True,
    "dfly_context_local_window": None, "dfly_enable_confidence_head": True, "dfly_enable_hidden_correction": False,
    "dfly_enable_ihc": False, "dfly_enable_logit_correction": True, "dfly_has_own_lm_head": False,
    "dfly_intermediate_size": 48, "dfly_logit_correction_intermediate_size": 64, "dfly_logit_correction_num_slots": 7,
    "dfly_logit_correction_rank": 8, "dfly_mask_token_id": 9, "dfly_mlp_type": "dense", "dfly_mtp_fusion": "fuse012",
    "dfly_num_hidden_layers": 1, "dfly_rms_norm_eps": 1e-05, "dfly_sample_from_anchor": True,
    "dfly_target_index_layer": [3], "dfly_target_index_topk": 32, "dfly_target_kv_layers": [3],
}


def _token_map() -> torch.Tensor:
    return (torch.arange(MAP) * 7 % 90).to(torch.int32)


def _shapes(config: dict) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    """The names, dtypes and shapes of a checkpoint with this config, and two tensors of the vision tower."""
    c, bf16, fp32 = config["text_config"], torch.bfloat16, torch.float32
    h, vocab, qr, kr = c["hidden_size"], c["vocab_size"], c["q_lora_rank"], c["kv_lora_rank"]
    nope, rope, v, streams = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"], c["hc_mult"]
    e, d, i = c["n_routed_experts"], c["routed_expert_hidden_size"], c["moe_intermediate_size"]
    out: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {}

    def put(name, *shape, dtype=bf16):
        out[name] = (dtype, shape)

    def attention(s, heads, sink):
        put(s + "q_a_proj.weight", qr, h), put(s + "q_a_layernorm.weight", qr)
        put(s + "q_b_proj.weight", heads * (nope + rope), qr), put(s + "kv_a_proj_with_mqa.weight", kr + rope, h)
        put(s + "kv_a_layernorm.weight", kr), put(s + "kv_b_proj.weight", heads * (nope + v), kr)
        put(s + "linear_gate.weight", heads * v, h), put(s + "o_proj.weight", h, heads * v)
        put(s + "learnable_sink_param", heads, dtype=sink), put(s + "post_proj_norm.weight", h)

    def mlp(s, width):
        put(s + "gate_proj.weight", width, h), put(s + "up_proj.weight", width, h), put(s + "down_proj.weight", h, width)

    put("model.embed_tokens.weight", vocab, h), put("lm_head.weight", vocab, h), put("model.norm.weight", h)
    put("model.hc_head.hc_head_fn", streams, streams * h, dtype=fp32), put("model.hc_head.hc_head_base", streams, dtype=fp32)
    put("model.hc_head.hc_head_scale", 1, dtype=fp32)
    for layer, (kind, ffn) in enumerate(zip(c["layer_types"], c["mlp_layer_types"])):
        s, sliding = f"model.layers.{layer}.", kind == "sliding_attention"
        attention(s + "self_attn.", c["swa_num_attention_heads" if sliding else "num_attention_heads"], fp32)
        put(s + "input_layernorm.weight", h), put(s + "post_attention_layernorm.weight", h)
        for part in ("attn", "mlp"):
            hc = f"{s}hc_{part}_layer.hc_pre."
            put(hc + "hc_fn", 2 * streams, streams * h, dtype=fp32), put(hc + "hc_base", 2 * streams, dtype=fp32)
            put(hc + "hc_scale", 2, dtype=fp32)
        if not sliding:
            x, k, heads = s + "self_attn.compressed_indexer.", c["compressed_indexer_head_dim"], c["compressed_indexer_num_attention_heads"]
            put(x + "query_projection.weight", heads * k, qr), put(x + "head_weight_projection.weight", heads, h)
            put(x + "token_key_projection.weight", k, h), put(x + "token_key_norm.weight", k)
            put(x + "key_value_projection.weight", k, k, dtype=fp32), put(x + "key_gate_projection.weight", k, k, dtype=fp32)
            put(x + "intra_group_ape", c["compressed_indexer_compress_ratio"], k, dtype=fp32), put(x + "key_norm.weight", k, dtype=fp32)
        m = s + "mlp."
        if ffn == "dense":
            mlp(m, c["intermediate_size"]), put(m + "post_fc2_norm.weight", h)
        else:
            put(m + "gate.weight", e, h), put(m + "gate.e_score_correction_bias", e, dtype=fp32)
            put(m + "routed_expert_down_proj.weight", d, h), put(m + "routed_expert_up_proj.weight", h, d)
            mlp(m + "shared_experts.", i), put(m + "combine_output_norm.weight", h)
            for expert in range(e):
                for role, (n, k) in (("gate", (i, d)), ("up", (i, d)), ("down", (d, i))):
                    p = f"{m}experts.{expert}.{role}_proj."
                    put(p + "weight", n, k // 2, dtype=torch.uint8), put(p + "weight_scale", n, k // 16, dtype=torch.float8_e4m3fn)
                    put(p + "weight_scale_2", dtype=fp32), put(p + "input_scale", dtype=fp32)
    heads, width = c["engram_n_head_per_ngram"], c["engram_n_embed_per_ngram"] // c["engram_n_head_per_ngram"]
    for layer_id in c["engram_layer_ids"]:  # one-based ids; the tensors sit one layer lower
        s, groups = f"model.layers.{layer_id - 1}.engram_layer.", c["engram_layer_head_vocab_sizes"][str(layer_id)]
        both = len(groups) * heads
        put(s + "multi_head_embedding.embedding.weight", sum(map(sum, groups)), width), put(s + "lookup_table", MAP, dtype=torch.int32)
        for k in range(streams):
            put(f"{s}key_projs.{k}.weight", h, both * width), put(f"{s}key_projs.{k}.bias", h), put(f"{s}norm_key.{k}.weight", h)
            put(f"{s}norm_query.{k}.weight", h), put(f"{s}unified_per_hc_scales.{k}", h)
        for k in range(both):
            put(f"{s}lookup_per_head_norms.{k}.weight", width)
        put(s + "value_proj.weight", h, both * width), put(s + "value_proj.bias", h), put(s + "unified_pre_gamma", h)
    s, rank, wide = "model.dfly_layers.", config["dfly_logit_correction_rank"], config["dfly_logit_correction_intermediate_size"]
    for layer in range(config["dfly_num_hidden_layers"]):
        attention(f"{s}{layer}.self_attn.", c["num_attention_heads"], bf16), mlp(f"{s}{layer}.mlp.", config["dfly_intermediate_size"])
        put(f"{s}{layer}.input_layernorm.weight", h), put(f"{s}{layer}.post_attention_layernorm.weight", h)
    put(s + "final_norm.weight", h), put(s + "mtp_fusion.eh_proj.weight", h, 2 * h)
    for name in ("enorm.weight", "hnorm.weight", "gate", "gate1", "gate2"):
        put(s + "mtp_fusion." + name, h)
    x = s + "logit_correction."
    put(x + "gate_proj.weight", wide, 2 * h), put(x + "up_proj.weight", wide, 2 * h), put(x + "down_proj.weight", rank, wide)
    put(x + "out_proj.weight", vocab, rank), put(x + "embed_norm.weight", h), put(x + "hidden_norm.weight", h)
    put(x + "slot_scale", config["dfly_logit_correction_num_slots"])
    put(s + "confidence_head.proj.weight", 1, h + rank), put(s + "confidence_head.proj.bias", 1)
    put("vit.layers.0.mlp.weight", 4, 4), put("vit.perceive.image_newline", h)
    return out


def _tensors() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(4)
    out = {}
    for name, (dtype, shape) in _shapes(CONFIG).items():
        if name.endswith("lookup_table"):
            out[name] = _token_map()
        elif dtype == torch.uint8:
            out[name] = torch.randint(0, 256, shape, dtype=dtype, generator=g)
        elif dtype == torch.float8_e4m3fn:
            out[name] = torch.randint(0, 0x7F, shape, dtype=torch.uint8, generator=g).view(dtype)
        elif not shape:
            out[name] = torch.rand((), generator=g) + 0.001
        else:
            out[name] = (torch.randn(shape, generator=g) * 0.05).to(dtype)
    return out


def _side_files(root, config) -> None:
    """config.json and a tokenizer both sides can read: one letter a token, then the control tokens."""
    (root / "config.json").write_text(json.dumps(config))
    contents = ["<pad>", END_OF_TEXT.format(s=""), *(c.format(s=":opensource") for c in CONTROL_TOKENS)]
    contents += [f"<spare{i}>" for i in range(VOCAB - PAD - len(contents))]  # the engine wants a token for every embedding row
    names = {PAD + i: name for i, name in enumerate(contents)}
    end = next(i for i, name in names.items() if "hy_end" in name)
    stages = [{"type": "Split", "pattern": {"Regex": p}, "behavior": "Isolated", "invert": False} for p in SPLIT_PATTERNS]
    (root / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "BPE", "vocab": {chr(ord("!") + i) if i < 94 else chr(0xA1 + i - 94): i for i in range(PAD)}, "merges": []},
        "added_tokens": [{"id": i, "content": name, "special": "hy_" in name or i == PAD, "single_word": False, "lstrip": False,
                          "rstrip": False, "normalized": False} for i, name in names.items()],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            *stages, {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False}]}}))
    (root / "tokenizer_config.json").write_text("{}")
    (root / "chat_template.jinja").write_text("x")
    (root / "generation_config.json").write_text(json.dumps({"eos_token_id": end}))


def _checkpoint(root, tensors, config=CONFIG) -> SafetensorsSource:
    root.mkdir()
    save_file(tensors, root / "model.safetensors")
    _side_files(root, config)
    return SafetensorsSource(root)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    tensors = _tensors()
    return tensors, _checkpoint(tmp_path_factory.mktemp("hy4") / "source", tensors)


def _convert(store, out, recipe="hy4_1_flash_nvfp4", *options):
    command.main(["--model", str(store.root), "--recipe", recipe, "--out", str(out), "--device", "cpu", *map(str, options)])
    return Artifact(out)


def _configured(store, name):
    model = (hy4_flash.build_dfly_companion if "dfly" in name else hy4_flash.build_model)(store)
    recipe = Recipe(model)
    RECIPES[name](model, recipe, {"base": store})
    return model, recipe


def _parameter(artifact, name):
    """A logical parameter's values, decoded here: direct words, or FP8 codes times BF16 row scales."""
    binding = artifact.directory.bindings[name]
    (part,) = binding.get("parts", [binding])
    obj = artifact.object(part["object"])
    raw = torch.frombuffer(bytearray(artifact.read_object(obj.id)), dtype=torch.uint8)
    if obj.format == "fp8_e4m3fn_row_bf16":
        n, k = obj.shape
        codes = raw[: n * k].view(torch.float8_e4m3fn).to(torch.float64).reshape(n, k)
        scales = raw[-(-n * k // 256) * 256 :].view(torch.bfloat16)[:n].to(torch.float64) if len(raw) != n * k + 2 * n \
            else raw[n * k :].view(torch.bfloat16).to(torch.float64)
        values = (codes * scales[:, None]).reshape(-1)
    else:
        values = raw.view({"bf16": torch.bfloat16, "fp32": torch.float32}[obj.format])
    begin, end = part.get("range", (0, values.numel()))
    return values.reshape(-1)[begin:end], obj


@pytest.mark.parametrize("build,extra,missing", [
    (hy4_flash.build_model, "model.layers.1.mlp.surprise.weight", "model.layers.2.hc_mlp_layer.hc_pre.hc_scale"),
    (hy4_flash.build_dfly_companion, "model.dfly_layers.surprise.weight", "model.dfly_layers.final_norm.weight")])
def test_unknown_or_missing_tensors_are_refused(tmp_path, build, extra, missing):
    tensors = _tensors()
    build(_checkpoint(tmp_path / "whole", tensors))
    with pytest.raises(ValueError, match="surprise"):
        build(_checkpoint(tmp_path / "extra", tensors | {extra: torch.zeros(4)}))
    del tensors[missing]
    with pytest.raises(ValueError, match="missing source tensor"):
        build(_checkpoint(tmp_path / "missing", tensors))


@pytest.mark.parametrize("recipe,component,name", [
    ("hy4_1_flash_nvfp4_bitexact", "text", "model.layers.2.input_layernorm.weight"),
    ("hy4_1_flash_nvfp4_bitexact", "text", "model.layers.0.mlp.up_proj.weight"),
    ("hy4_1_flash_nvfp4", "text", "model.layers.0.mlp.up_proj.weight"),
    ("hy4_1_flash_nvfp4", "text", "model.layers.1.hc_attn_layer.hc_pre.hc_fn"),
    ("hy4_1_flash_nvfp4", "text", "model.layers.1.mlp.experts.0.up_proj.input_scale"),
    ("hy4_1_flash_nvfp4", "text", "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"),
    ("hy4_1_flash_dfly", "dfly", "model.dfly_layers.0.self_attn.kv_b_proj.weight")])
def test_a_non_finite_value_is_refused(source, tmp_path, recipe, component, name):
    for i, value in enumerate((float("nan"), float("inf"))):
        broken = source[0][name].clone()
        broken.reshape(-1)[-1] = value
        checkpoint = _checkpoint(tmp_path / f"s{i}", source[0] | {name: broken})
        with pytest.raises(ValueError, match="non-finite value|must be finite"):
            _convert(checkpoint, tmp_path / f"{i}.infernix", recipe, "--components", component)


@pytest.mark.parametrize("key,value", [("sandwich_norm", False), ("tie_word_embeddings", True), ("swa_v_head_dim", 8)])
def test_other_mathematics_is_refused(key, value):
    config = json.loads(json.dumps(CONFIG))
    config["text_config"][key] = value
    with pytest.raises(ValueError, match=key):
        hy4_flash.text_config(config)


def test_expert_banks_hold_the_source_words(source, tmp_path):
    tensors, store = source
    artifact = _convert(store, tmp_path / "model.infernix")
    units = lambda n, k: n // 16 * (k // 16) * 144
    stride = -(-(units(2 * I, D) + units(D, I)) // 4096) * 4096
    for layer in (1, 2, 3):
        name = artifact.directory.bindings[f"text/layers/{layer}/moe/experts"]["object"]
        raw = np.frombuffer(artifact.read_object(name), np.uint8)
        assert artifact.object(name).shape == (E, D, I)

        def word(expert, matrix, row, k):
            """(code, scale byte) at one element, from the layout's text: 16-row groups of 144-byte units."""
            base, width = expert * stride, D
            if matrix == "down":
                base, width = base + units(2 * I, D), I
            else:
                row = 2 * row + (matrix == "up")
            unit = base + (row // 16 * (width // 16) + k // 16) * 144
            r, kk = row % 16, k % 16
            byte = raw[unit + 32 * (kk // 4) + 4 * (r % 8) + kk % 4]
            return (byte >> 4 if r >= 8 else byte & 15), raw[unit + 128 + r]

        multipliers = raw[E * stride :].view("<f4").reshape(E, 3)
        for expert in range(E):
            for column, (matrix, (n, k)) in enumerate((("gate", (I, D)), ("up", (I, D)), ("down", (D, I)))):
                p = f"model.layers.{layer}.mlp.experts.{expert}.{matrix}_proj."
                codes, scales = tensors[p + "weight"].numpy(), tensors[p + "weight_scale"].view(torch.uint8).numpy()
                got = np.array([[word(expert, matrix, r, c) for c in range(k)] for r in range(n)])
                expect = np.stack((codes & 15, codes >> 4), axis=-1).reshape(n, k)
                assert np.array_equal(got[..., 0], expect)
                assert np.array_equal(got[:, ::16, 1], scales)
                assert multipliers[expert, column] == tensors[p + "weight_scale_2"].item()
        inputs, _ = _parameter(artifact, f"text/layers/{layer}/moe/expert_input_scales")
        assert inputs.tolist() == [tensors[f"model.layers.{layer}.mlp.experts.{e}.{m}_proj.input_scale"].item()
                                   for e in range(E) for m in ("gate", "up", "down")]


def test_stored_precision_and_exact_values(source, tmp_path):
    tensors, store = source
    artifact = _convert(store, tmp_path / "model.infernix", "hy4_1_flash_nvfp4_bitexact")
    s = "model.layers.1."
    for logical, name, fmt in (
        ("attention/sink", "self_attn.learnable_sink_param", "fp32"),
        ("indexer/pool_value", "self_attn.compressed_indexer.key_value_projection.weight", "fp32"),
        ("indexer/pool_gate", "self_attn.compressed_indexer.key_gate_projection.weight", "fp32"),
        ("indexer/pool_position_bias", "self_attn.compressed_indexer.intra_group_ape", "fp32"),
        ("indexer/group_key_norm", "self_attn.compressed_indexer.key_norm.weight", "fp32"),
        ("indexer/token_key_norm", "self_attn.compressed_indexer.token_key_norm.weight", "bf16"),
        ("attention_mix/weight", "hc_attn_layer.hc_pre.hc_fn", "fp32"),
        ("ffn_mix/weight", "hc_mlp_layer.hc_pre.hc_fn", "fp32"),
        ("moe/router_bias", "mlp.gate.e_score_correction_bias", "fp32"),
        ("moe/router", "mlp.gate.weight", "bf16"),
        ("moe/latent_down", "mlp.routed_expert_down_proj.weight", "bf16"),
        ("attention_norm", "input_layernorm.weight", "bf16"),
        ("attention_post_norm", "self_attn.post_proj_norm.weight", "bf16"),
        ("ffn_norm", "post_attention_layernorm.weight", "bf16"),
        ("ffn_post_norm", "mlp.combine_output_norm.weight", "bf16"),
        ("moe/shared/up", "mlp.shared_experts.up_proj.weight", "bf16"),
    ):
        values, obj = _parameter(artifact, "text/layers/1/" + logical)
        assert obj.format == fmt and torch.equal(values, tensors[s + name].reshape(-1)), logical
    # kv_b's rows per head are 12 key rows then 16 value rows.
    for layer in (1, 2):
        whole = tensors[f"model.layers.{layer}.self_attn.kv_b_proj.weight"].reshape(HEADS[KINDS[layer]], NOPE + V, KR)
        key, _ = _parameter(artifact, f"text/layers/{layer}/attention/key_b")
        value, _ = _parameter(artifact, f"text/layers/{layer}/attention/value_b")
        assert torch.equal(key, whole[:, :NOPE].reshape(-1)) and torch.equal(value, whole[:, NOPE:].reshape(-1))
    e = s + "engram_layer."
    for logical, names in (
        ("key", [f"key_projs.{k}.weight" for k in range(4)]), ("bias", [*(f"key_projs.{k}.bias" for k in range(4)), "value_proj.bias"]),
        ("key_norm", [f"norm_key.{k}.weight" for k in range(4)]), ("query_norm", [f"norm_query.{k}.weight" for k in range(4)]),
        ("stream_scale", [f"unified_per_hc_scales.{k}" for k in range(4)]), ("value", ["value_proj.weight"]),
        ("head_norm", [f"lookup_per_head_norms.{k}.weight" for k in range(4)]), ("gamma", ["unified_pre_gamma"]),
    ):
        values, _ = _parameter(artifact, "text/layers/1/engram/" + logical)
        assert torch.equal(values, torch.cat([tensors[e + n].reshape(-1) for n in names])), logical


def test_the_default_recipe_stores_projections_in_fp8_within_its_rounding(source, tmp_path):
    tensors, store = source
    artifact = _convert(store, tmp_path / "model.infernix")
    formats = {n: artifact.object(b.get("parts", [b])[0]["object"]).format for n, b in artifact.directory.bindings.items()}
    assert formats["text/token_embedding"] == "bf16"
    for name, parameter in hy4_flash.build_model(store).parameters.items():
        if parameter.inputs and not name.endswith("/moe/experts"):
            assert formats[name] == ("bf16" if "/indexer/" in name or name.endswith("/moe/router") else "fp8_e4m3fn_row_bf16"), name
    for logical, name in (("text/output_head", "lm_head.weight"),
                          ("text/layers/2/attention/output", "model.layers.2.self_attn.o_proj.weight"),
                          ("text/layers/0/mlp/up", "model.layers.0.mlp.up_proj.weight")):
        assert formats[logical] == "fp8_e4m3fn_row_bf16"
        got, _ = _parameter(artifact, logical)
        want = tensors[name].to(torch.float64)
        # E4M3: half a unit of 3 fraction bits, or half the subnormal step 2^-9, in units of the row
        # scale amax / 448; 1% covers the BF16 scale's own rounding.
        bound = torch.maximum(want.abs() / 16, want.abs().amax(1, keepdim=True) / 448 * 2**-10) * 1.01
        assert bool(((got.reshape(want.shape) - want).abs() <= bound).all()), logical


def _engine_formats():
    """Per matrix (logical name without its layer), the formats the engine takes; several shapes must agree on all."""
    out = {}
    for line in (Path(__file__).parents[1] / "fixtures/hy4_flash/matrix_formats.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, _, _, *formats = line.split()
            out[name] = out.get(name, set(formats)) & set(formats)
    return out


SECOND_HALF = ("mlp/up", "moe/shared/up", "engram/value")  # listed with the first half, with which they are one matrix


@pytest.mark.parametrize("name", [n for n in RECIPES if n.startswith("hy4_1_flash")])
def test_the_recipes_store_every_matrix_in_a_format_the_engine_takes(source, name):
    engine, prefix = _engine_formats(), "dfly/layers/" if "dfly" in name else "text/"
    model, recipe = _configured(source[1], name)
    stored = {}
    for parameter in model.parameters.values():
        logical = re.sub(r"layers/\d+/", "", parameter.name)
        if parameter.name.startswith(prefix) and (parameter.inputs or logical == "text/token_embedding") and \
                not logical.endswith(("/moe/experts", *SECOND_HALF)):
            chosen = {s.format for s in recipe.selections.get(parameter.name, ())} or {"bf16"}
            stored.setdefault(logical, set()).update({"fp8_e4m3fn_row_bf16": "fp8"}.get(f, f) for f in chosen)
    assert stored.keys() == {n for n in engine if n.startswith(prefix[:5])}
    assert not {n: f for n, f in stored.items() if not f <= engine[n]}
    if "dfly" in name:  # a mix has no measured costs
        assert len(set.union(*stored.values())) == 1


@pytest.mark.parametrize("name,component", [("hy4_1_flash_nvfp4", "dfly"), ("hy4_1_flash_dfly", "text"), ("hy4_1_flash_nvfp4", "text,vision"),
                                            ("hy4_1_flash_nvfp4", "dflash2"), ("hy4_1_flash_nvfp4", "text,dfly")])
def test_a_recipe_takes_its_own_component_only(source, tmp_path, name, component):
    with pytest.raises(ValueError, match="--components dfly|--components text"):
        _convert(source[1], tmp_path / "never", name, "--components", component)
    assert not list(tmp_path.iterdir())


def test_least_error_fp8_scales_never_clip_and_never_do_worse():
    rows = (torch.randn(64, 512, generator=torch.Generator().manual_seed(3)) * 0.02).to(torch.bfloat16)
    rows[5] = 0
    rows[6, 7] = 3.0  # an outlier
    want, error = rows.double(), {}
    for mse in (False, True):
        words = quantize_bf16_rows(rows, mse=mse)
        codes = words.codes.view(torch.float8_e4m3fn).double()
        assert bool(codes.isfinite().all())
        error[mse] = (codes * words.scales.double()[:, None] - want).square().sum(1)
        if mse:  # no scale is below the covering one by more than BF16's own rounding (half of 2^-7)
            assert bool((words.scales.double() * 448 * (1 + 2**-8) >= want.abs().amax(1)).all())
    # The search divides by the scale and the encoder multiplies by its FP32 reciprocal, so a value on a
    # rounding boundary may go the other way: that costs no more than its own rounding error.
    assert bool((error[True] <= error[False] * (1 + 1e-5)).all()) and error[True].sum() < 0.98 * error[False].sum()


@pytest.mark.parametrize("name", ["hy4_1_flash_nvfp4", "hy4_1_flash_nvfp4_bitexact"])
def test_fused_matrices_are_one_object_in_every_dense_encoding(source, tmp_path, name):
    """The engine refuses to load a fused pair stored as two objects."""
    pairs = {"engram": ("text/layers/1/engram", ("key", "value")), "dense_mlp": ("text/layers/0/mlp", ("gate", "up")),
             "shared_expert": ("text/layers/2/moe/shared", ("gate", "up"))}
    artifact = _convert(source[1], tmp_path / "model.infernix", name)
    for prefix, names in pairs.values():
        parts = [part for n in names for b in [artifact.directory.bindings[f"{prefix}/{n}"]] for part in b.get("parts", [b])]
        assert len(parts) == 2 and len({part["object"] for part in parts}) == 1, prefix
        assert parts[0]["range"][0] == 0 and parts[0]["range"][1] == parts[1]["range"][0], prefix


def test_the_fingerprint_covers_every_tensor_and_nothing_beside_them(source, tmp_path):
    tensors, store = source
    first = hy4_flash.checkpoint_fingerprint(store)
    (store.root / "MANIFEST.json").write_text('{"repo": "a/b", "revision": "c", "files": []}')
    assert hy4_flash.checkpoint_fingerprint(store) == first and hy4_flash.checkpoint_fingerprint(store, workers=1) == first
    (store.root / "MANIFEST.json").unlink()

    def of(label, changed, config=CONFIG):
        with _checkpoint(tmp_path / label, changed, config) as other:
            return hy4_flash.checkpoint_fingerprint(other)

    assert of("same", tensors) == first
    seen = {first}
    for i, name in enumerate((
            "model.layers.2.mlp.experts.3.down_proj.weight", "model.layers.2.mlp.experts.3.down_proj.weight_scale",
            "model.layers.2.mlp.experts.3.down_proj.weight_scale_2", "model.layers.2.mlp.experts.3.down_proj.input_scale",
            "model.layers.1.self_attn.o_proj.weight", "lm_head.weight", "model.layers.1.engram_layer.multi_head_embedding.embedding.weight",
            "model.dfly_layers.0.mlp.down_proj.weight", "model.dfly_layers.logit_correction.up_proj.weight")):
        seen.add(of(f"t{i}", tensors | {name: tensors[name].flip(0) if tensors[name].numel() > 1 else tensors[name] + 1}))
    renamed = {("vit.layers.1.mlp.weight" if n == "vit.layers.0.mlp.weight" else n): t for n, t in tensors.items()}
    seen |= {of("renamed", renamed), of("config", tensors, CONFIG | {"dfly_rms_norm_eps": 1e-06})}
    assert len(seen) == 12  # the first, nine changed tensors, one renamed, one config


def test_a_large_tensor_is_sampled_from_end_to_end(tmp_path):
    size = 1 << 20
    prints = set()
    for i, at in enumerate((None, 0, size // 3, 2 * size // 3, size - 1)):
        data = torch.zeros(size, dtype=torch.uint8)
        if at is not None:
            data[at] = 1
        (tmp_path / str(i)).mkdir()
        save_file({"x": data}, tmp_path / str(i) / "model.safetensors")
        with SafetensorsSource(tmp_path / str(i)) as store:
            prints.add(hy4_flash.checkpoint_fingerprint(store))
    assert len(prints) == 5


def test_a_model_and_its_drafter_carry_the_same_fingerprint(source, tmp_path):
    want = hy4_flash.checkpoint_fingerprint(source[1])
    for recipe, component in (("hy4_1_flash_nvfp4", "text"), ("hy4_1_flash_dfly", "dfly")):
        artifact = _convert(source[1], tmp_path / f"{component}.infernix", recipe, "--components", component)
        assert artifact.directory.provenance["source_fingerprint"] == want


def test_the_command_writes_a_tokenizer_the_runtime_can_load(source, tmp_path):
    """From the checkpoint alone: src/text/tokenizer.cpp refuses a tokenizer_config.json without added_tokens_decoder."""
    artifact = _convert(source[1], tmp_path / "model.infernix")
    stored = {name: json.loads(artifact.read_object(f"resource/text/{name}")) for name in ("tokenizer.json", "tokenizer_config.json")}
    decoder = stored["tokenizer_config.json"]["added_tokens_decoder"]
    assert {int(i): token["content"] for i, token in decoder.items()} == {t["id"]: t["content"] for t in stored["tokenizer.json"]["added_tokens"]}


def test_dfly_companion(source, tmp_path):
    tensors, store = source
    artifact = _convert(store, tmp_path / "d.infernix", "hy4_1_flash_dfly_bitexact", "--components", "dfly")
    assert not (tmp_path / "d.infernix.ngram").exists()
    assert set(artifact.directory.components) == {"dfly"}
    # The attention kernel reads FP32 sinks; the checkpoint stores the drafter's in BF16.
    values, obj = _parameter(artifact, "dfly/layers/0/attention/sink")
    assert obj.format == "fp32" and torch.equal(values, tensors["model.dfly_layers.0.self_attn.learnable_sink_param"].float())
    # The correction's gate rows, then its up rows, by input half: the engine binds them as they are.
    both = torch.cat([tensors[f"model.dfly_layers.logit_correction.{role}_proj.weight"] for role in ("gate", "up")])
    for side, name in ((both[:, :H], "hidden"), (both[:, H:], "embedding")):
        values, obj = _parameter(artifact, f"dfly/correction/{name}_gate_up")
        assert obj.format == "bf16" and obj.shape == (128, H) and torch.equal(values, side.reshape(-1))


@pytest.mark.parametrize("side", [0, 1])
def test_a_half_reads_the_same_values_in_any_pieces(source, side):
    tensors, store = source
    names = [f"model.dfly_layers.logit_correction.{role}_proj.weight" for role in ("gate", "up")]
    model = hy4_flash.build_dfly_companion(store)
    half = model.parameters["dfly/correction/" + ("hidden", "embedding")[side] + "_gate_up"].source
    want = torch.cat([tensors[n] for n in names])[:, side * H : (side + 1) * H].reshape(-1)
    cuts = [0, 1, H - 1, H, 5 * H + 3, 64 * H - 1, 64 * H + 1, 127 * H, 128 * H]
    for a in cuts:
        for b in cuts:
            if a <= b:
                assert torch.equal(half.values(a, b), want[a:b]), (a, b)


# ---------------------------------------------------------------------------- Engram


def _naive_rows(layer_id, tokens, token_map, pad, seed=0):
    """The hash in Python integers, from the published definition; rows are local to the layer."""
    bound = (2**63 - 1) // (max(token_map) + 1) // 2
    mult = [int(m) * 2 + 1 for m in np.random.default_rng(seed + 10007 * layer_id).integers(0, bound, 3, dtype=np.int64)]
    sizes = PRIMES[str(layer_id)]
    out = []
    for p in range(len(tokens)):
        ctx = [tokens[p - k] if p >= k else pad for k in range(3)]
        c = [token_map[t] if t < len(token_map) else token_map[pad] for t in ctx]
        assert all(0 <= x * m < 2**63 for x, m in zip(c, mult))
        two = (c[0] * mult[0]) ^ (c[1] * mult[1])
        row, offset = [], 0
        for mixed, group in ((two, sizes[0]), (two ^ (c[2] * mult[2]), sizes[1])):
            for size in group:
                row.append(mixed % size + offset)
                offset += size
        out.append(row)
    return out


def _spec(source):
    return engram.checkpoint_spec(source[1])


def test_layer_ids_are_one_based_and_tensors_zero_based(source):
    spec = _spec(source)
    assert [(r.layer_id, r.layer) for r in spec.layers] == [(2, 1), (4, 3)]
    assert engram.tensor_prefix(2) == "model.layers.1.engram_layer."
    assert [name for name, _ in engram.engram_table(source[1]).shards] == [
        "model.layers.1.engram_layer.multi_head_embedding.embedding.weight",
        "model.layers.3.engram_layer.multi_head_embedding.embedding.weight"]
    record = spec.layers[0]
    assert record.multipliers == engram.draw_multipliers(0, 2, spec.compressed_vocab, 3)
    assert record.multipliers != engram.draw_multipliers(0, 1, spec.compressed_vocab, 3)
    config = hy4_flash.build_model(source[1]).config["engram"]
    assert [(r["layer_id"], r["layer"]) for r in config["layers"]] == [(2, 1), (4, 3)]
    # The published ids name tensors one layer lower: reading them as zero-based finds no table.
    with pytest.raises(ValueError, match="missing source tensor"):
        source[1].describe("model.layers.2.engram_layer.lookup_table")


def test_rows_match_the_definition(source):
    spec, table = _spec(source), _token_map().tolist()
    tokens = np.random.default_rng(1).integers(0, VOCAB, 200).tolist()
    tokens[50:53], tokens[80], tokens[81] = [PAD] * 3, 2, VOCAB - 1  # pads and end-of-text inside the text
    for layer in spec.layers:
        rows = engram.row_ids(spec, layer, tokens)
        assert (rows - layer.row_base).tolist() == _naive_rows(layer.layer_id, tokens, table, PAD)
        assert rows.min() >= layer.row_base and rows.max() < layer.row_base + layer.rows
        one_by_one = [engram.row_ids(spec, layer, tokens[p : p + 1], tokens[:p])[0].tolist() for p in range(len(tokens))]
        assert one_by_one == rows.tolist()


def _reference():
    if os.environ.get("INFERNIX_HY4_STRICT", "0") in ("", "0"):  # strict: a missing reference is an error, not a skip
        pytest.importorskip("transformers.models.hy_v4_flash", reason="needs transformers with hy_v4_flash")
    from transformers.models.hy_v4_flash import modeling_hy_v4_flash

    return modeling_hy_v4_flash


def test_rows_match_transformers(source):
    m, spec = _reference(), _spec(source)
    tokens = torch.randint(0, VOCAB, (1, 300), generator=torch.Generator().manual_seed(2))
    tokens[0, 40:44] = PAD
    for record in spec.layers:
        layer = m.HYV4FlashEngramLayer.__new__(m.HYV4FlashEngramLayer)
        torch.nn.Module.__init__(layer)
        layer.seed, layer.layer_id, layer.ngram_size, layer.heads_per_ngram, layer.pad_id = 0, record.layer_id, 3, 2, PAD
        layer.lookup_table = _token_map()
        layer.head_vocab_sizes = torch.tensor(record.sizes)
        layer.hash_multipliers = layer.draw_hash_multipliers(int(layer.lookup_table.max()) + 1)
        assert tuple(layer.hash_multipliers.tolist()) == record.multipliers
        config = type("C", (), {"ple_pad_id": PAD, "ngram_size": 3})()
        ngrams = m.HYV4FlashTextModel.build_ngram_tokens(type("T", (), {"config": config})(), tokens, None)
        want = layer.hash_ngrams(ngrams)[0].numpy() + np.array(record.offsets) + record.row_base
        assert np.array_equal(engram.row_ids(spec, record, tokens[0].numpy()), want)


def test_the_volume_holds_the_tables_and_belongs_to_its_artifact(source, tmp_path):
    tensors, store = source
    row_bytes = 16
    artifact = _convert(store, tmp_path / "a.infernix")
    raw = (tmp_path / "a.infernix.ngram").read_bytes()
    rows, per_block = sum(sum(map(sum, groups)) for groups in PRIMES.values()), 4096 // row_bytes
    # The fields at the offsets src/models/qwen4_exp/program/ngram_volume.cpp reads.
    assert raw[:8] == b"NINFERNG" and struct.unpack_from("<IIQIIIQ", raw, 8) == (
        1, 4096, rows, row_bytes, per_block, 4096, -(-rows // per_block))
    table = artifact.directory.components["text"]["config"]["engram"]["table"]
    assert raw[44:60].hex() == table["volume_id"] and table["format"] == "bf16"
    both = torch.cat([tensors[f"model.layers.{i}.engram_layer.multi_head_embedding.embedding.weight"] for i in (1, 3)])
    want = both.view(torch.uint8)
    for row in range(rows):  # the second table starts inside a block
        at = 4096 * (1 + row // per_block) + row % per_block * row_bytes
        assert raw[at : at + row_bytes] == want[row].numpy().tobytes()


def test_a_second_artifact_reuses_the_volume_and_a_foreign_one_is_refused(source, tmp_path):
    tensors, store = source
    first = _convert(store, tmp_path / "a.infernix", "hy4_1_flash_nvfp4", "--ngram-out", tmp_path / "rows.ngram")
    record = lambda artifact: artifact.directory.components["text"]["config"]["engram"]["table"]
    # Volumes written before the shared writer carry a row-format tag after the fixed fields.
    tagged = bytearray((tmp_path / "rows.ngram").read_bytes())
    tagged[60:64] = struct.pack("<HH", 0, 3)
    (tmp_path / "tagged.ngram").write_bytes(tagged)
    for volume in ("rows", "tagged"):
        second = _convert(store, tmp_path / f"{volume}.infernix", "hy4_1_flash_nvfp4_bitexact", "--ngram-reuse", tmp_path / f"{volume}.ngram")
        assert record(second) == record(first) and not (tmp_path / f"{volume}.infernix.ngram").exists()

    name = "model.layers.3.engram_layer.multi_head_embedding.embedding.weight"
    other = _checkpoint(tmp_path / "other", tensors | {name: tensors[name].flip(0)})
    with pytest.raises(ValueError, match="rows.ngram: row .* differs from this checkpoint's n-gram table"):
        _convert(other, tmp_path / "b.infernix", "hy4_1_flash_nvfp4", "--ngram-reuse", tmp_path / "rows.ngram")
    (tmp_path / "short.ngram").write_bytes(tagged[:-4096])
    with pytest.raises(ValueError, match="short.ngram: not an n-gram volume of this checkpoint's table"):
        _convert(store, tmp_path / "b.infernix", "hy4_1_flash_nvfp4", "--ngram-reuse", tmp_path / "short.ngram")
    with pytest.raises(FileExistsError, match="rows.ngram"):
        _convert(store, tmp_path / "b.infernix", "hy4_1_flash_nvfp4", "--ngram-out", tmp_path / "rows.ngram")
    assert not (tmp_path / "b.infernix").exists()


def test_a_checkpoint_that_asks_for_rounded_rows_is_refused(source, tmp_path):
    for i, change in enumerate(({}, {"engram_fp8_embedding": True})):  # not said, or asked for
        text = {k: v for k, v in CONFIG["text_config"].items() if k != "engram_fp8_embedding"} | change
        with pytest.raises(ValueError, match="engram_fp8_embedding"):
            hy4_flash.build_model(_checkpoint(tmp_path / str(i), source[0], CONFIG | {"text_config": text}))


def test_a_token_map_outside_int32_is_refused(source, tmp_path):
    for i, table in enumerate((torch.full((MAP,), 2**31, dtype=torch.int64), torch.full((MAP,), -1, dtype=torch.int64), torch.ones(MAP))):
        maps = {name: table.clone() for name in source[0] if name.endswith("lookup_table")}
        with pytest.raises(ValueError, match="token map must hold nonnegative int32 ids"):
            hy4_flash.build_model(_checkpoint(tmp_path / str(i), source[0] | maps))


def test_token_map_resource_extends_with_the_pads_entry(source):
    model = hy4_flash.build_model(source[1])
    stored = np.frombuffer(model.resources["resource/text/engram_token_map.i32"], "<i4")
    assert stored[:MAP].tolist() == _token_map().tolist() and set(stored[MAP:].tolist()) == {int(_token_map()[PAD])}


# ------------------------------------------------------------------- What the engine loads
def _engine_config() -> dict:
    """The model's real widths, which the engine has compiled in, with two layers that hold every kind of tensor between them:
    block-sparse attention with a dense MLP, and sliding attention with experts and the Engram. The vocabulary stays small."""
    config = json.loads(json.dumps(CONFIG))
    rope = {"mrope_interleaved": True, "mrope_section": [12, 10, 10], "rope_theta": 10000, "rope_type": "default"}
    config["text_config"] |= {
        "hidden_size": 3072, "num_hidden_layers": 2, "intermediate_size": 13824, "moe_intermediate_size": 1536,
        "routed_expert_hidden_size": 1536, "n_routed_experts": 512, "num_experts_per_tok": 16, "num_attention_heads": 32,
        "swa_num_attention_heads": 64, "q_lora_rank": 1024, "kv_lora_rank": 512, "qk_nope_head_dim": 192, "qk_rope_head_dim": 64,
        "v_head_dim": 256, "swa_qk_nope_head_dim": 192, "swa_qk_rope_head_dim": 64, "swa_v_head_dim": 256, "sliding_window": 512,
        "index_topk": 2048, "compressed_indexer_head_dim": 128, "compressed_indexer_num_attention_heads": 16,
        "compressed_indexer_group_topk": 512, "compressed_indexer_candidate_topk": 2048,
        "layer_types": ["deepseek_sparse_attention", "sliding_attention"], "swa_pattern": [0, 1], "mlp_layer_types": ["dense", "sparse"],
        "rope_parameters": {"deepseek_sparse_attention": rope, "sliding_attention": rope},
        "engram_layer_ids": [2], "engram_n_head_per_ngram": 8, "engram_n_embed_per_ngram": 768,
        "engram_layer_head_vocab_sizes": {"2": [[101, 103, 107, 109, 113, 127, 131, 137], [139, 149, 151, 157, 163, 167, 173, 179]]},
    }
    at = [25, 29, 33, 37, 41]
    return config | {"dfly_intermediate_size": 9216, "dfly_logit_correction_intermediate_size": 3072, "dfly_logit_correction_rank": 128,
                     "dfly_num_hidden_layers": 5, "dfly_target_index_layer": at, "dfly_target_index_topk": 2048, "dfly_target_kv_layers": at}


def _hollow_checkpoint(root) -> None:
    """A checkpoint of that size without its bytes: the header, the token map, and holes that read as zeros."""
    names = {torch.bfloat16: "BF16", torch.float32: "F32", torch.uint8: "U8", torch.float8_e4m3fn: "F8_E4M3", torch.int32: "I32"}
    config, header, at, maps = _engine_config(), {}, 0, []
    for name, (dtype, shape) in _shapes(config).items():
        size = dtype.itemsize * int(np.prod(shape, dtype=np.int64))
        header[name] = {"dtype": names[dtype], "shape": list(shape), "data_offsets": [at, at + size]}
        maps += [at] if name.endswith("lookup_table") else []
        at += size
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    root.mkdir()
    with open(root / "model.safetensors", "wb") as file:
        file.write(struct.pack("<Q", len(raw)) + raw)
        for offset in maps:
            file.seek(8 + len(raw) + offset)
            file.write(_token_map().numpy().tobytes())
        file.truncate(8 + len(raw) + at)
    _side_files(root, config)


class _HollowWriter(ArtifactWriter):
    """Writes the directory and the resources, and leaves the weights as holes."""

    def write_object(self, object_id, chunks):
        if object_id.startswith("resource/"):
            super().write_object(object_id, chunks)
        else:
            self._coverage[object_id].add(0, self.by_id[object_id].bytes, object_id)


LOADS = Path(__file__).parents[1] / "fixtures/hy4_flash/converted"
CONVERTED = {
    "text-fp8": ["--recipe", "hy4_1_flash_nvfp4", "--ngram-out", "rows.ngram"],
    "text-bf16": ["--recipe", "hy4_1_flash_nvfp4_bitexact", "--ngram-reuse", "rows.ngram"],
    "dfly-fp8": ["--recipe", "hy4_1_flash_dfly", "--components", "dfly"],
    "dfly-bf16": ["--recipe", "hy4_1_flash_dfly_bitexact", "--components", "dfly"],
}


def test_the_engine_test_loads_what_the_command_writes(tmp_path_factory, monkeypatch):
    """tests/models/hy4_flash/test_converted_files.cpp binds every operand of these files. They are the command's own output at the
    model's widths, without the weights' bytes, which the tests above check on a small model. After a change of the
    format: INFERNIX_WRITE_FIXTURES=1, and run the C++ test."""
    root = tmp_path_factory.mktemp("hollow")
    _hollow_checkpoint(root / "source")
    monkeypatch.setattr(pipeline, "ArtifactWriter", _HollowWriter)
    monkeypatch.setattr(pipeline, "_produce_buffered", lambda job, obj: b"")
    monkeypatch.setattr(command.os, "urandom", lambda size: bytes(range(size)))  # the volume's id
    monkeypatch.chdir(root)
    want = {}
    for name, options in CONVERTED.items():
        out = Path(f"{name}.infernix")
        command.main(["--model", "source", "--out", str(out), "--device", "cpu", "--workers", "2", *options])
        with open(out, "rb") as file, Artifact(out) as artifact:
            _, size, _ = HEADER.unpack(file.read(HEADER.size))
            resources = {o.id: artifact.read_object(o.id) for o in artifact.objects if o.id.startswith("resource/")}
            want[name] = {"directory": json.loads(file.read(size)), "resources": {
                i: np.frombuffer(data, "<i4").tolist() if i.endswith(".i32") else data.decode() for i, data in resources.items()}}
    want["volume"] = {"header": Path("rows.ngram").read_bytes()[:64].hex()}
    if os.environ.get("INFERNIX_WRITE_FIXTURES"):
        LOADS.mkdir(exist_ok=True)
        for name, value in want.items():
            (LOADS / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    assert {path.stem for path in LOADS.glob("*.json")} == want.keys()
    for name, value in want.items():
        assert json.loads((LOADS / f"{name}.json").read_text(encoding="utf-8")) == value, name
