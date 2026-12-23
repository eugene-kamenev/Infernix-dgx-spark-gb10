"""NemoChonk (Mistral 5 Nano) adapter tests: hybrid pattern parsing, params.json validation, the
config records, the checkpoint name mapping, a synthetic build and a synthetic end-to-end
conversion (no real weights are loaded)."""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tools.convert import nemochonk
from tools.convert.official_recipes import RECIPES
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource

DATA = Path(__file__).resolve().parent / "data"
REAL_PARAMS = json.loads((DATA / "nemochonk" / "params.json").read_text())


def _mini_params() -> dict:
    return {
        "dim": 64,
        "n_layers": 7,
        "head_dim": 16,
        "hidden_dim": 128,
        "n_heads": 4,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 32,
        "tied_embeddings": False,
        "max_position_embeddings": 1024,
        "hybrid_layer_pattern": "M-MEM*E",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "nope": "nope",
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 16,
            "v_head_dim": 8,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 3,
        },
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "expert_hidden_dim": 32,
            "expert_latent_dim": 32,
            "num_shared_experts": 1,
            "routed_scale": 3.16,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "dsa": {
            "topk": 8,
            "n_heads": 2,
            "head_dim": 16,
            "norm_eps": 1e-6,
            "sharing": "off,off,off,off,off,full,off",
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": 2,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            },
        },
        "mtp": {
            "n_layers": 1,
            "depth": 2,
            "target_activation_layers": "-1",
            "norm_strategy": "megatron",
            "is_moe": True,
            "nope": "nope",
            "shortcut_moe": True,
            "dsa": {
                "topk": 8,
                "n_heads": 2,
                "head_dim": 16,
                "match_nope": True,
                "norm_eps": 1e-6,
                "sharing": None,
                "fp8_indexer": True,
                "fp8_kv_cache": False,
            },
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2,
            "hidden_size": 32,
            "num_channels": 3,
            "image_size": 32,
            "max_image_size": 32,
            "patch_size": 4,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }


GDP_ATTENTION = [
    "attention_norm",
    "attention/wq",
    "attention/wk",
    "attention/wv",
    "attention/wo",
    "attention/q_conv1d",
    "attention/k_conv1d",
    "attention/v_conv1d",
    "attention/w_beta",
    "attention/w_decay",
    "attention/wo_gate",
    "attention/o_norm",
    "attention/decay/A_log",
    "attention/decay/dt_bias",
    "attention_connection/reader",
    "attention_connection/writer",
    "attention_connection/retention",
]
DSA_ATTENTION = [
    "attention_norm",
    "attention/wq",
    "attention/wk",
    "attention/wv",
    "attention/wo",
    "attention/indexer/wq_b",
    "attention/indexer/wk",
    "attention/indexer/weights_proj",
    "attention/indexer/k_norm",
    "attention/indexer/k_norm/bias",
    "attention/indexer/q_input_norm",
    "attention/indexer/q_input_norm/bias",
    "attention_connection/reader",
    "attention_connection/writer",
    "attention_connection/retention",
]
DENSE_FFN = [
    "ffn_norm",
    "mlp/w1",
    "mlp/w2",
    "ffn_connection/reader",
    "ffn_connection/writer",
    "ffn_connection/retention",
]
MOE_FFN = [
    "ffn_norm",
    "moe/gate",
    "moe/router_biases",
    "moe/experts/0/w1",
    "moe/experts/0/w2",
    "moe/shared/w1",
    "moe/shared/w2",
    "moe/routed_up_proj",
    "moe/routed_down_proj",
    "moe/routed_norm",
    "moe/shortcut_norm",
    "moe/shortcut_reader",
    "ffn_connection/reader",
    "ffn_connection/writer",
    "ffn_connection/retention",
]
MTP_LAYER = [
    "attention_norm",
    "attention/wq",
    "attention/indexer/wq_b",
    "moe/gate",
    "moe/router_biases",
    "moe/experts/0/w1",
    "moe/experts/0/w2",
    "moe/shared/w1",
    "moe/routed_up_proj",
    "moe/shortcut_norm",
    "ffn_norm",
]
VISION_LAYER = [
    "attention/wq",
    "attention/wk",
    "attention/wv",
    "attention/wo",
    "attention_norm",
    "ffn_norm",
    "feed_forward/w1",
    "feed_forward/w2",
    "feed_forward/w3",
]


def _expected_names() -> set[str]:
    names: set[str] = set()
    for logical in ("text/token_embedding", "text/final_norm", "text/output_head", "text/wide_residual_readout"):
        names.add(logical)
    names |= {f"text/layers/0/{n}" for n in GDP_ATTENTION + DENSE_FFN}
    names |= {f"text/layers/1/{n}" for n in GDP_ATTENTION + MOE_FFN}
    names |= {f"text/layers/2/{n}" for n in GDP_ATTENTION}
    names |= {f"text/layers/3/{n}" for n in DSA_ATTENTION + MOE_FFN}
    names |= {
        "mtp/input_projection",
        "mtp/final_norm",
        "mtp/embedding_norm",
        "mtp/hidden_norm",
    }
    names |= {f"mtp/layers/0/{n}" for n in MTP_LAYER}
    names |= {
        "vision/ln_pre",
        "vision/patch_conv",
        "vision/patch_merger",
        "vision/pre_mm_projector_norm",
        "vision/adapter_in",
        "vision/adapter_out",
    }
    names |= {f"vision/transformer/layers/0/{n}" for n in VISION_LAYER}
    return names


def _bf16(shape) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.bfloat16)


def _mini_tensors() -> dict[str, torch.Tensor]:
    p = _mini_params()
    hidden, streams, vocab = p["dim"], p["residual"]["wide_residual"]["num_residuals"], p["vocab_size"]
    qk, qk_dim = p["gdp"]["n_qk_heads"], p["gdp"]["qk_head_dim"]
    v, v_dim = p["gdp"]["n_v_heads"], p["gdp"]["v_head_dim"]
    heads, kv, head_dim = p["n_heads"], p["n_kv_heads"], p["head_dim"]
    vh = p["vision_encoder"]["hidden_size"]
    ffn = p["hidden_dim"]
    expert_hidden = p["moe"]["expert_hidden_dim"]
    latent = p["moe"]["expert_latent_dim"]
    t: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": _bf16((vocab, hidden)),
        "norm.weight": _bf16((hidden,)),
        "output.weight": _bf16((vocab, hidden)),
        "wide_residual_readout.read_logit": _bf16((streams,)),
    }

    def attention_connection(prefix: str) -> None:
        t[f"{prefix}attention_connection.reader.read_logit"] = _bf16((streams,))
        t[f"{prefix}attention_connection.writer.write_logit"] = _bf16((streams,))
        t[f"{prefix}attention_connection.writer.discount.retention_logit"] = _bf16((streams,))

    def ffn_connection(prefix: str) -> None:
        t[f"{prefix}ffn_connection.reader.read_logit"] = _bf16((streams,))
        t[f"{prefix}ffn_connection.writer.write_logit"] = _bf16((streams,))
        t[f"{prefix}ffn_connection.writer.discount.retention_logit"] = _bf16((streams,))

    def gdp_attention(index: int) -> None:
        prefix = f"layers.{index}."
        t[prefix + "attention_norm.weight"] = _bf16((hidden,))
        t[prefix + "attention.wq.weight"] = _bf16((qk * qk_dim, hidden))
        t[prefix + "attention.wk.weight"] = _bf16((3 * qk * qk_dim, hidden))
        t[prefix + "attention.wv.weight"] = _bf16((3 * v * v_dim, hidden))
        t[prefix + "attention.wo.weight"] = _bf16((hidden, v * v_dim))
        t[prefix + "attention.q_conv1d.weight"] = _bf16((qk * qk_dim, p["gdp"]["conv_kernel_size"]))
        t[prefix + "attention.k_conv1d.weight"] = _bf16((3 * qk * qk_dim, p["gdp"]["conv_kernel_size"]))
        t[prefix + "attention.v_conv1d.weight"] = _bf16((3 * v * v_dim, p["gdp"]["conv_kernel_size"]))
        t[prefix + "attention.w_beta.weight"] = _bf16((3 * qk, hidden))
        t[prefix + "attention.w_decay.weight"] = _bf16((qk, hidden))
        t[prefix + "attention.wo_gate.weight"] = _bf16((v * v_dim,))
        t[prefix + "attention.o_norm.weight"] = _bf16((v * v_dim,))
        t[prefix + "attention.decay.A_log"] = _bf16((qk,))
        t[prefix + "attention.decay.dt_bias"] = _bf16((qk,))
        attention_connection(prefix)

    def moe(index: int, experts=(0,)) -> None:
        prefix = f"layers.{index}."
        t[prefix + "gate.weight"] = _bf16((p["moe"]["num_experts"], hidden))
        t[prefix + "router_biases"] = torch.zeros(p["moe"]["num_experts"], dtype=torch.float32)
        for e in experts:
            t[prefix + f"experts.{e}.w1.weight"] = torch.randint(0, 256, (expert_hidden, latent // 2), dtype=torch.uint8)
            t[prefix + f"experts.{e}.w1.weight_scale"] = torch.full((expert_hidden, latent // 32), 127, dtype=torch.uint8)
            t[prefix + f"experts.{e}.w2.weight"] = torch.randint(0, 256, (latent, expert_hidden // 2), dtype=torch.uint8)
            t[prefix + f"experts.{e}.w2.weight_scale"] = torch.full((latent, expert_hidden // 32), 127, dtype=torch.uint8)
        t[prefix + "shared_experts.w1.weight"] = _bf16((expert_hidden, hidden))
        t[prefix + "shared_experts.w2.weight"] = _bf16((hidden, expert_hidden))
        t[prefix + "shared_experts.w1.qscale_weight"] = torch.zeros((expert_hidden, hidden // 32), dtype=torch.float32)
        t[prefix + "routed_expert_up_proj.weight"] = _bf16((hidden, latent))
        t[prefix + "routed_expert_down_proj.weight"] = _bf16((latent, hidden))
        t[prefix + "routed_expert_norm.weight"] = _bf16((latent,))
        t[prefix + "shortcut_moe_pre_norm.weight"] = _bf16((hidden,))
        t[prefix + "shortcut_moe_reader.read_logit"] = _bf16((streams,))

    # block 0: GDP + dense FFN (dense at sublayer position 1)
    gdp_attention(0)
    ffn_connection("layers.1.")
    t["layers.1.ffn_norm.weight"] = _bf16((hidden,))
    t["layers.1.ffn.ffn.w1.weight"] = _bf16((ffn, hidden))
    t["layers.1.ffn.ffn.w2.weight"] = _bf16((hidden, ffn))
    t["layers.1.ffn.ffn.w1.qscale_weight"] = torch.zeros((ffn, hidden // 32), dtype=torch.float32)
    t["layers.1.ffn.ffn.w2.qscale_weight"] = torch.zeros((hidden, ffn // 32), dtype=torch.float32)

    # block 1: GDP + MoE (MoE at the block's mixer position 2; the E position 3 is empty)
    gdp_attention(2)
    ffn_connection("layers.2.")
    t["layers.2.ffn_norm.weight"] = _bf16((hidden,))
    moe(2)

    # block 2: GDP + no FFN
    gdp_attention(4)

    # block 3: DSA + MoE at position 5
    prefix = "layers.5."
    t[prefix + "attention_norm.weight"] = _bf16((hidden,))
    t[prefix + "attention.wq.weight"] = _bf16((heads * head_dim, hidden))
    t[prefix + "attention.wk.weight"] = _bf16((kv * head_dim, hidden))
    t[prefix + "attention.wv.weight"] = _bf16((kv * head_dim, hidden))
    t[prefix + "attention.wo.weight"] = _bf16((hidden, heads * head_dim))
    t[prefix + "attention.wq.qscale_weight"] = torch.zeros((heads * head_dim, hidden // 32), dtype=torch.float32)
    t[prefix + "attention.wk.qscale_weight"] = torch.zeros((kv * head_dim, hidden // 32), dtype=torch.float32)
    t[prefix + "attention.wv.qscale_weight"] = torch.zeros((kv * head_dim, hidden // 32), dtype=torch.float32)
    t[prefix + "attention.wo.qscale_weight"] = torch.zeros((hidden, (heads * head_dim) // 32), dtype=torch.float32)
    indexer = p["dsa"]["n_heads"] * p["dsa"]["head_dim"]
    t[prefix + "attention.indexer.wq_b.weight"] = _bf16((indexer, hidden))
    t[prefix + "attention.indexer.wq_b.qscale_weight"] = torch.zeros((indexer, hidden // 32), dtype=torch.float32)
    t[prefix + "attention.indexer.wk.weight"] = _bf16((p["dsa"]["head_dim"], hidden))
    t[prefix + "attention.indexer.weights_proj.weight"] = _bf16((p["dsa"]["n_heads"], hidden))
    t[prefix + "attention.indexer.k_norm.weight"] = _bf16((p["dsa"]["head_dim"],))
    t[prefix + "attention.indexer.k_norm.bias"] = _bf16((p["dsa"]["head_dim"],))
    t[prefix + "attention.indexer.q_input_norm.weight"] = _bf16((p["dsa"]["head_dim"],))
    t[prefix + "attention.indexer.q_input_norm.bias"] = _bf16((p["dsa"]["head_dim"],))
    attention_connection("layers.5.")
    ffn_connection("layers.5.")
    t["layers.5.ffn_norm.weight"] = _bf16((hidden,))
    moe(5)

    # MTP (its layer is DSA-style + MoE)
    t["mtp_linear.weight"] = _bf16((hidden, 2 * hidden))
    t["mtp_linear.qscale_weight"] = torch.zeros((hidden, (2 * hidden) // 32), dtype=torch.float32)
    t["mtp_norm.weight"] = _bf16((hidden,))
    t["mtp_norm_e.weight"] = _bf16((hidden,))
    t["mtp_norm_h.weight"] = _bf16((hidden,))
    m = "mtp_layers.0."
    t[m + "attention_norm.weight"] = _bf16((hidden,))
    t[m + "attention.wq.weight"] = _bf16((heads * head_dim, hidden))
    t[m + "attention.indexer.wq_b.weight"] = _bf16((indexer, hidden))
    t[m + "ffn_norm.weight"] = _bf16((hidden,))
    t[m + "gate.weight"] = _bf16((p["moe"]["num_experts"], hidden))
    t[m + "router_biases"] = torch.zeros(p["moe"]["num_experts"], dtype=torch.float32)
    t[m + "experts.0.w1.weight"] = torch.randint(0, 256, (expert_hidden, latent // 2), dtype=torch.uint8)
    t[m + "experts.0.w1.weight_scale"] = torch.full((expert_hidden, latent // 32), 127, dtype=torch.uint8)
    t[m + "experts.0.w2.weight"] = torch.randint(0, 256, (latent, expert_hidden // 2), dtype=torch.uint8)
    t[m + "experts.0.w2.weight_scale"] = torch.full((latent, expert_hidden // 32), 127, dtype=torch.uint8)
    t[m + "shared_experts.w1.weight"] = _bf16((expert_hidden, hidden))
    t[m + "routed_expert_up_proj.weight"] = _bf16((hidden, latent))
    t[m + "shortcut_moe_pre_norm.weight"] = _bf16((hidden,))

    # vision tower
    vp = "vision_encoder."
    t[vp + "ln_pre.weight"] = _bf16((vh,))
    t[vp + "patch_conv.weight"] = _bf16((vh, 3, 4, 4))
    t[vp + "transformer.layers.0.attention.wq.weight"] = _bf16((vh, vh))
    t[vp + "transformer.layers.0.attention.wk.weight"] = _bf16((vh, vh))
    t[vp + "transformer.layers.0.attention.wv.weight"] = _bf16((vh, vh))
    t[vp + "transformer.layers.0.attention.wo.weight"] = _bf16((vh, vh))
    t[vp + "transformer.layers.0.attention_norm.weight"] = _bf16((vh,))
    t[vp + "transformer.layers.0.ffn_norm.weight"] = _bf16((vh,))
    t[vp + "transformer.layers.0.feed_forward.w1.weight"] = _bf16((64, vh))
    t[vp + "transformer.layers.0.feed_forward.w2.weight"] = _bf16((vh, 64))
    t[vp + "transformer.layers.0.feed_forward.w3.weight"] = _bf16((64, vh))
    t["patch_merger.merging_layer.weight"] = _bf16((vh, vh * 4))
    t["pre_mm_projector_norm.weight"] = _bf16((vh,))
    t["vision_language_adapter.w_in.weight"] = _bf16((hidden, vh))
    t["vision_language_adapter.w_out.weight"] = _bf16((hidden, hidden))
    return t


def _mini_tekken() -> str:
    # A mini Tekken file: the runtime's generic tokenizer validates the n4-v6 pattern, and the
    # resource builder needs merges (a regular token splits into two lower-ranked ones).
    from tools.convert.nemochonk_tokenizer import TEKKEN_SPLIT_PATTERN

    special = [{"rank": 0, "token_str": "<unk>", "is_control": True},
               {"rank": 1, "token_str": "<s>", "is_control": True},
               {"rank": 2, "token_str": "</s>", "is_control": True},
               {"rank": 3, "token_str": "[INST]", "is_control": True}]
    vocab = [{"token_bytes": base64.b64encode(b"a").decode(), "rank": 0},
             {"token_bytes": base64.b64encode(b"b").decode(), "rank": 1},
             {"token_bytes": base64.b64encode(b"ab").decode(), "rank": 2}]
    return json.dumps({
        "config": {"pattern": TEKKEN_SPLIT_PATTERN,
                   "num_vocab_tokens": 3, "default_num_special_tokens": 4},
        "vocab": vocab, "special_tokens": special,
    })


def _write_mini_checkpoint(path: Path) -> None:
    (path / "params.json").write_text(json.dumps(_mini_params()))
    (path / "tekken.json").write_text(_mini_tekken())
    save_file(_mini_tensors(), str(path / "mini.safetensors"))


def test_pattern_parsing_and_blocks_of_sublayers() -> None:
    mixers, ffns = nemochonk.parse_hybrid_layer_pattern(REAL_PARAMS["hybrid_layer_pattern"])
    assert len(mixers) == 40
    assert mixers.count("linear_attention") == 32
    assert mixers.count("full_attention") == 8
    assert ffns.count("moe") == 28
    assert ffns.count("dense") == 4
    assert ffns.count("none") == 8

    blocks = nemochonk.blocks_of_sublayers(REAL_PARAMS["hybrid_layer_pattern"])
    assert len(blocks) == 72 and min(blocks) == 0 and max(blocks) == 39
    pattern = REAL_PARAMS["hybrid_layer_pattern"]
    # attention is stored at the mixer position; MoE at the block position; dense FFN at the '-'
    # character position; the 'E' character position is empty.
    assert [i for i, ch in enumerate(pattern) if ch in "M*"] == [
        i for i, b in enumerate(blocks) if i == 0 or blocks[i] != blocks[i - 1]
    ]
    for i, ch in enumerate(pattern):
        if ch == "-":
            assert blocks[i] == blocks[i - 1]
    with pytest.raises(ValueError, match="Unexpected"):
        nemochonk.parse_hybrid_layer_pattern("E")
    with pytest.raises(ValueError, match="Unexpected"):
        nemochonk.parse_hybrid_layer_pattern("M-E")


def test_real_params_validation_and_config_records() -> None:
    nemochonk._validate_params(REAL_PARAMS)
    config = nemochonk.text_config(REAL_PARAMS)
    assert config["architectures"] == ["NemoChonkForCausalLM"]
    assert config["model_type"] == "nemochonk_text"
    assert config["hidden_size"] == 3072 and config["vocab_size"] == 262144
    assert config["num_hidden_layers"] == 40
    assert config["num_attention_heads"] == 16 and config["num_key_value_heads"] == 1
    assert config["head_dim"] == 256
    assert config["linear_num_key_heads"] == 24 and config["linear_num_value_heads"] == 24
    assert config["linear_key_head_dim"] == 128 and config["linear_value_head_dim"] == 64
    assert config["linear_conv_kernel_dim"] == 4 and config["linear_num_householder"] == 3
    assert config["linear_decay_activation"] == "softplus" and config["linear_output_gate"] == "mamba2"
    assert config["num_residual_streams"] == 3
    assert config["num_experts"] == 512 and config["num_experts_per_tok"] == 10
    assert config["moe_intermediate_size"] == 4096 and config["moe_latent_size"] == 768
    assert config["scoring_func"] == "sigmoid" and config["norm_topk_prob"] is True
    assert config["use_load_balancing_bias"] is True and config["router_bias_space"] == "score"
    assert config["first_k_dense_replace"] == 3
    assert config["index_topk"] == 2048 and config["index_n_heads"] == 4 and config["index_head_dim"] == 128
    assert config["index_topk_pattern"].count("F") == 8
    assert config["dsa_fp8_indexer"] is True and config["dsa_fp8_kv_cache"] is True
    assert config["head_dtype"] == "float32"
    assert config["tie_word_embeddings"] is False
    assert config["activation_tanh_clamp_scale"] == 16.0
    assert config["layer_types"].count("full_attention") == 8
    assert config["ffn_layer_types"].count("moe") == 28

    vision = nemochonk.vision_config(REAL_PARAMS, config)
    assert vision["hidden_size"] == 2048 and vision["num_hidden_layers"] == 30
    assert vision["num_attention_heads"] == 16 and vision["intermediate_size"] == 6144
    assert vision["patch_size"] == 14 and vision["spatial_merge_size"] == 2
    assert vision["image_token_id"] == 10 and vision["image_break_token_id"] == 12
    assert vision["image_end_token_id"] == 13 and vision["out_hidden_size"] == 3072
    assert vision["pre_mm_projector_norm"] is True and vision["gelu_tanh_approximate"] is True

    mtp = nemochonk.mtp_config(REAL_PARAMS)
    assert mtp["architectures"] == ["NemoChonkMTP"] and mtp["n_layers"] == 1 and mtp["depth"] == 3
    assert mtp["is_moe"] is True and mtp["dsa"]["topk"] == 2048


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda p: p.update({"ffn_type": "silu"}), "ffn_type"),
        (lambda p: p.update({"layer_naming_convention": "hf"}), "layer_naming_convention"),
        (lambda p: p.update({"hybrid_layer_pattern": p["hybrid_layer_pattern"][:-1]}), "describe all"),
        (lambda p: p["gdp"].update({"n_qk_heads": 12}), "n_qk_heads == n_v_heads"),
        (lambda p: p["gdp"]["decay"].update({"activation": "sigmoid"}), "softplus"),
        (lambda p: p["moe"].update({"shortcut_moe_pos1": False}), "shortcut_moe_pos1"),
        (lambda p: p["moe"].update({"expert_latent_rms_norm": False}), "expert_latent_rms_norm"),
        (lambda p: p["moe"].update({"renorm_strategy": "WEIGHTS"}), "NORMALIZED_SIGMOID"),
        (lambda p: p["dsa"].update({"sharing": "off,off"}), "sharing"),
        (lambda p: p["dsa"].update({"sharing": "off," * 71 + "bogus"}), "sharing"),
        (lambda p: p["mtp"].update({"is_moe": False}), "is_moe"),
        (lambda p: p["mtp"].update({"target_activation_layers": "3"}), "target_activation_layers"),
        (lambda p: p["converted"].update({"PackMxfp4RoutedExperts": False}), "PackMxfp4RoutedExperts"),
        (lambda p: p.update({"tied_embeddings": True}), "tied_embeddings"),
        (lambda p: p["vision_encoder"].update({"mm_projector_id": "mlp"}), "mm_projector_id"),
    ],
)
def test_validation_rejects_corruptions(mutate, message) -> None:
    params = copy.deepcopy(REAL_PARAMS)
    mutate(params)
    with pytest.raises((ValueError, NotImplementedError), match=message):
        nemochonk._validate_params(params)


def test_name_mapping_closed_set() -> None:
    # A direct probe of the mapping rules through the closed template set keys.
    assert nemochonk._map_sublayer_rest("attention.wq.weight") == "attention/wq"
    assert nemochonk._map_sublayer_rest("attention.decay.A_log") == "attention/decay/A_log"
    assert nemochonk._map_sublayer_rest("attention.indexer.k_norm.bias") == "attention/indexer/k_norm/bias"
    assert nemochonk._map_sublayer_rest("attention_connection.reader.read_logit") == "attention_connection/reader"
    assert nemochonk._map_sublayer_rest("attention_connection.writer.write_logit") == "attention_connection/writer"
    assert (
        nemochonk._map_sublayer_rest("attention_connection.writer.discount.retention_logit")
        == "attention_connection/retention"
    )
    assert nemochonk._map_sublayer_rest("ffn_connection.writer.discount.retention_logit") == "ffn_connection/retention"
    assert nemochonk._map_sublayer_rest("ffn.ffn.w1.weight") == "mlp/w1"
    assert nemochonk._map_sublayer_rest("gate.weight") == "moe/gate"
    assert nemochonk._map_sublayer_rest("router_biases") == "moe/router_biases"
    assert nemochonk._map_sublayer_rest("shared_experts.w2.weight") == "moe/shared/w2"
    assert nemochonk._map_sublayer_rest("routed_expert_up_proj.weight") == "moe/routed_up_proj"
    assert nemochonk._map_sublayer_rest("routed_expert_down_proj.weight") == "moe/routed_down_proj"
    assert nemochonk._map_sublayer_rest("routed_expert_norm.weight") == "moe/routed_norm"
    assert nemochonk._map_sublayer_rest("shortcut_moe_pre_norm.weight") == "moe/shortcut_norm"
    assert nemochonk._map_sublayer_rest("shortcut_moe_reader.read_logit") == "moe/shortcut_reader"
    assert nemochonk._map_sublayer_rest("experts.3.w1.weight") == ("expert", "moe/experts/3/w1")
    assert nemochonk._map_sublayer_rest("experts.3.w2.weight_scale") == ("expert_scale",)
    assert nemochonk._map_sublayer_rest("attention.wq.qscale_weight") is None
    assert nemochonk._map_sublayer_rest("shared_experts.w1.qscale_weight") is None
    for unknown in ("attention.unknown.weight", "gate", "experts.1.w3.weight", "mystery.weight"):
        with pytest.raises(ValueError, match="unsupported NemoChonk"):
            nemochonk._map_sublayer_rest(unknown)
    assert nemochonk._map_vision_rest("attention.wk.weight") == "attention/wk"
    assert nemochonk._map_vision_rest("feed_forward.w3.weight") == "feed_forward/w3"
    assert nemochonk._map_vision_rest("attention_norm.weight") == "attention_norm"
    with pytest.raises(ValueError, match="unsupported NemoChonk vision"):
        nemochonk._map_vision_rest("mystery.weight")
    with pytest.raises(ValueError, match="unsupported NemoChonk vision"):
        nemochonk._map_vision_rest("attention.wq.bias")


def test_detection_with_real_params_fixture(tmp_path: Path) -> None:
    assert nemochonk.is_nemochonk({}, DATA / "nemochonk") is True
    assert nemochonk.is_nemochonk({"hybrid_layer_pattern": "M"}) is True
    empty = tmp_path / "empty"
    empty.mkdir()
    assert nemochonk.is_nemochonk({}, empty) is False
    other = tmp_path / "other.json"
    other.write_text("{}")
    assert nemochonk.is_nemochonk({}, tmp_path / "other.json") is False


def test_build_model_synthetic(tmp_path: Path) -> None:
    _write_mini_checkpoint(tmp_path)
    base = SafetensorsSource(tmp_path)
    model = nemochonk.build_model(base, components=("text", "vision", "mtp"))

    assert model.config["architectures"] == ["NemoChonkForCausalLM"]
    assert set(model.components) == {"text", "vision", "mtp"}
    assert model.components["vision"]["target"] == "text"
    assert model.components["mtp"]["target"] == "text"
    text = model.config
    assert text["num_hidden_layers"] == 4
    assert text["layer_types"] == ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    assert text["ffn_layer_types"] == ["dense", "moe", "none", "moe"]
    assert text["first_k_dense_replace"] == 1
    assert text["index_topk_pattern"] == ["D", "D", "D", "F"]

    expected = _expected_names()
    assert set(model.parameters) == expected, sorted(set(model.parameters) ^ expected)

    # Residency tracks the component prefix; router biases keep FP32; every other scalar is BF16.
    for name, parameter in model.parameters.items():
        assert parameter.residency == name.split("/", 1)[0]
        assert parameter.direct_format == ("fp32" if name.endswith("/moe/router_biases") else "bf16")
    assert model.parameters["text/layers/1/moe/router_biases"].shape == (4,)
    assert model.parameters["text/layers/3/moe/router_biases"].direct_format == "fp32"
    assert model.parameters["text/token_embedding"].shape == (32, 64)
    assert model.parameters["text/output_head"].shape == (32, 64)
    assert model.parameters["text/layers/0/mlp/w1"].shape == (128, 64)
    assert model.parameters["text/layers/1/moe/experts/0/w1"].shape == (32, 32)
    assert model.parameters["text/layers/1/moe/experts/0/w2"].shape == (32, 32)
    # The causal-conv weights are stored tap-major ([taps, channels]): the runtime Tensor
    # {channels, taps} indexes them tap-major in memory.
    assert model.parameters["text/layers/0/attention/q_conv1d"].shape == (4, 32)
    assert model.parameters["text/layers/0/attention/k_conv1d"].shape == (4, 96)
    assert model.parameters["text/layers/0/attention/v_conv1d"].shape == (4, 48)
    assert model.parameters["mtp/input_projection"].shape == (64, 128)
    assert model.parameters["vision/patch_conv"].shape == (32, 3, 4, 4)
    assert model.parameters["vision/patch_merger"].shape == (32, 128)

    # The dropped derived FP8 block scales never become parameters.
    assert not any("qscale" in name for name in model.parameters)

    # The pre-packed expert source: independent decode oracle for codes 0x10 (0.0, 0.5) and a
    # UE8M0 scale of 127 (2^0): values [0.0, 0.5] repeated.
    source = model.parameters["text/layers/1/moe/experts/0/w1"].source
    encoded = source.read_encoded(0, 2)
    assert encoded.format == "mxfp4_e2m1_g32_e8m0"
    assert tuple(encoded.codes.shape) == (2, 16) and encoded.codes.dtype == torch.uint8
    assert tuple(encoded.scales.shape) == (2, 1) and encoded.scales.dtype == torch.uint8
    values = source.read_values(0, 64)
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    low = encoded.codes.to(torch.long) & 0x0F
    high = encoded.codes.to(torch.long) >> 4
    expected_codes = torch.stack((lut[low], lut[high]), dim=-1).reshape(64)
    assert torch.equal(values, expected_codes)

    # A selected component must be complete: dropping the vision tensors from the plan fails only if
    # the component was requested; with text only the same checkpoint builds.
    text_only = nemochonk.build_model(SafetensorsSource(tmp_path), components=("text",))
    assert set(text_only.parameters) == {n for n in expected if n.startswith("text/")}
    assert "vision" not in text_only.components and "mtp" not in text_only.components


def test_convert_end_to_end(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _write_mini_checkpoint(source_dir)
    base = SafetensorsSource(source_dir)
    model = nemochonk.build_model(base, components=("text", "vision", "mtp"))
    recipe = Recipe(model)
    RECIPES["nemochonk_nanobf16"](model, recipe, None)
    out = tmp_path / "mini.infernix"
    report = convert(model, recipe, out, device="cpu", rows_per_chunk=16)

    assert out.exists()
    assert set(report["components"]) == {"text", "vision", "mtp"}
    assert report["components"]["text"]["config"]["architectures"] == ["NemoChonkForCausalLM"]
    formats = report["formats"]
    assert formats["mxfp4_e2m1_g32_e8m0"] == 6
    assert formats["fp32"] == 3
    assert formats["bf16"] == len(_expected_names()) - 6 - 3


def _write_mini_dflash2(directory: Path, *, hidden: int = 128) -> None:
    config = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_act": "silu",
        "attention_bias": False,
        "is_causal": False,
        "hidden_size": hidden,
        "vocab_size": 32,
        "draft_vocab_size": 32,
        "intermediate_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "num_hidden_layers": 2,
        "num_target_layers": 4,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 128,
        "no_rope_layers": [1],
        "dflash_config": {
            "target_layer_ids": [0, 3],
            "mask_token_id": 1,
            "block_size": 16,
            "conv_kernel_size": 4,
            "conv_group_size": 16,
            "selector_rank": 16,
            "selector_top_k": 4,
            "tap_mode": "block_readout",
        },
    }
    (directory / "config.json").write_text(json.dumps(config))
    h, inter, q, kv, d, taps, groups, rank, vocab = hidden, 256, 128, 64, 32, 4, hidden // 16, 16, 32
    tensors = {
        "fc.weight": torch.zeros((h, 2 * h), dtype=torch.bfloat16),
        "hidden_norm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "norm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "candidate_selector.hidden_projection.weight": torch.zeros((rank, h), dtype=torch.bfloat16),
        "candidate_selector.predecessor_codebook": torch.zeros((vocab, rank), dtype=torch.bfloat16),
        "candidate_selector.successor_codebook": torch.zeros((vocab, rank), dtype=torch.bfloat16),
    }
    for i in range(2):
        p = f"layers.{i}."
        tensors.update(
            {
                p + "input_layernorm.weight": torch.ones((h,), dtype=torch.bfloat16),
                p + "post_attention_layernorm.weight": torch.ones((h,), dtype=torch.bfloat16),
                p + "self_attn.q_proj.weight": torch.zeros((q, h), dtype=torch.bfloat16),
                p + "self_attn.k_proj.weight": torch.zeros((kv, h), dtype=torch.bfloat16),
                p + "self_attn.v_proj.weight": torch.zeros((kv, h), dtype=torch.bfloat16),
                p + "self_attn.o_proj.weight": torch.zeros((h, q), dtype=torch.bfloat16),
                p + "self_attn.q_norm.weight": torch.ones((d,), dtype=torch.bfloat16),
                p + "self_attn.k_norm.weight": torch.ones((d,), dtype=torch.bfloat16),
                p + "mlp.gate_proj.weight": torch.zeros((inter, h), dtype=torch.bfloat16),
                p + "mlp.up_proj.weight": torch.zeros((inter, h), dtype=torch.bfloat16),
                p + "mlp.down_proj.weight": torch.zeros((h, inter), dtype=torch.bfloat16),
                p + "attention_conv.base_kernel": torch.zeros((2, taps, h), dtype=torch.bfloat16),
                p + "attention_conv.kernel_projection.weight": torch.zeros((2 * taps * groups, h), dtype=torch.bfloat16),
                p + "mlp_conv.base_kernel": torch.zeros((2, taps, h), dtype=torch.bfloat16),
                p + "mlp_conv.kernel_projection.weight": torch.zeros((2 * taps * groups, h), dtype=torch.bfloat16),
            }
        )
    save_file(tensors, str(directory / "model.safetensors"))


def test_convert_dflash2_companion(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    draft_dir = tmp_path / "draft"
    base_dir.mkdir()
    draft_dir.mkdir()
    _write_mini_checkpoint(base_dir)
    params = _mini_params()
    params["dim"] = 128
    (base_dir / "params.json").write_text(json.dumps(params))
    _write_mini_dflash2(draft_dir, hidden=128)
    base = SafetensorsSource(base_dir)
    draft = SafetensorsSource(draft_dir)

    for recipe_name in ("nemochonk_dflash2", "nemochonk_dflash2_nvfp4_mlp"):
        model = nemochonk.build_dflash2_companion(base, draft)
        recipe = Recipe(model)
        RECIPES[recipe_name](model, recipe, None)
        out = tmp_path / f"{recipe_name}.infernix"
        report = convert(model, recipe, out, device="cpu", rows_per_chunk=128)
        assert out.exists()
        assert set(report["components"]) == {"dflash2"}
        cfg = report["components"]["dflash2"]["config"]
        assert cfg["no_rope_layers"] == [1]
        assert cfg["layer_types"] == ["sliding_attention", "full_attention"]
        assert cfg["dflash_config"]["conv_kernel_size"] == 4
        assert cfg["dflash_config"]["tap_mode"] == "block_readout"
        assert cfg["dflash_config"]["block_size"] == 16
        assert cfg["target_config"]["architectures"] == ["NemoChonkForCausalLM"]
        # Synthetic hidden=128/intermediate=256 is outside the registered runtime NVFP4 shapes, so
        # nemochonk_dflash2_nvfp4_mlp safely retains Q8 instead of emitting an unloadable artifact.
        assert "nvfp4" not in report["formats"]
        assert report["formats"]["q8_g32_fp16"] == 9
