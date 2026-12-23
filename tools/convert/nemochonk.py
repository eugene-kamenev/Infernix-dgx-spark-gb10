"""NemoChonk (Mistral 5 Nano, ``mistralai/NemoChonk-Nano-95B-A7B-Preview``) architecture adapter:
the mathematical config from the consolidated checkpoint's ``params.json``, the hybrid sublayer
pattern, the checkpoint's name mapping and the parameter plan.

The mathematics is the reference Mistral Large 5 implementation the checkpoint ships with: 40
decoder blocks over 72 numbered sublayers, each block a GDP (Gated DeltaProduct) linear-attention
mixer or a DSA full-attention mixer with an FP8 indexer, plus at most one feed-forward (dense
squared-ReLU, 512-expert latent MoE with a shared expert and shortcut MoE, or none); three wide
residual streams with per-branch reader/writer logits; one MTP layer (depth 3, MoE, DSA); and a
30-layer vision tower with a patch-merge projector. The consolidated checkpoint stores the routed
experts pre-packed as OCP MXFP4 (E2M1 codes, one UE8M0 scale per 32 K elements) and every other
weight as BF16 beside derived FP32 block scales (``qscale_weight``) and FP32 router biases.

Recipes and quantization assignments live in official_recipes; the faithful conversion keeps the
BF16 weights, imports the packed experts verbatim as ``mxfp4_e2m1_g32_e8m0`` and drops the derived
block scales (the BF16 weights are exact and the scales are recomputable).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Mapping

import torch

from tools.artifact.codecs.mxfp4_g32 import (
    FORMAT as MXFP4_FORMAT,
    mxfp4_group_values,
)

from .model import Model, Parameter
from .qwen3_5 import _f32, _fixed, _positive
from .sources.logical import EncodedRows, LogicalSource, transpose_source
from .sources.safetensors import SafetensorsSource, tensor_source

ARCHITECTURES = (
    "NemoChonkForCausalLM",
    "NemoChonkForConditionalGeneration",
)

_MIXER_SYMBOLS = {"M": "linear_attention", "*": "full_attention"}
_FFN_SYMBOLS = {"-": "dense", "E": "moe"}

# Top-level checkpoint tensors that are not decoder sublayers. A None value drops the tensor.
_TOP_LEVEL = {
    "tok_embeddings.weight": ("text", "text/token_embedding"),
    "norm.weight": ("text", "text/final_norm"),
    "output.weight": ("text", "text/output_head"),
    "wide_residual_readout.read_logit": ("text", "text/wide_residual_readout"),
    "mtp_linear.weight": ("mtp", "mtp/input_projection"),
    "mtp_linear.qscale_weight": None,  # derived FP8 block scale of the MTP projection
    "mtp_norm.weight": ("mtp", "mtp/final_norm"),
    "mtp_norm_e.weight": ("mtp", "mtp/embedding_norm"),
    "mtp_norm_h.weight": ("mtp", "mtp/hidden_norm"),
    "patch_merger.merging_layer.weight": ("vision", "vision/patch_merger"),
    "pre_mm_projector_norm.weight": ("vision", "vision/pre_mm_projector_norm"),
    "vision_language_adapter.w_in.weight": ("vision", "vision/adapter_in"),
    "vision_language_adapter.w_out.weight": ("vision", "vision/adapter_out"),
    "vision_encoder.ln_pre.weight": ("vision", "vision/ln_pre"),
    "vision_encoder.patch_conv.weight": ("vision", "vision/patch_conv"),
}

_SUBLAYER = re.compile(r"^layers\.(\d+)\.(.+)$")
_MTP_LAYER = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")
_VISION_LAYER = re.compile(r"^vision_encoder\.transformer\.layers\.(\d+)\.(.+)$")
_EXPERT_WEIGHT = re.compile(r"^experts\.(\d+)\.(w[12])\.weight$")
_EXPERT_SCALE = re.compile(r"^experts\.(\d+)\.(w[12])\.weight_scale$")
# The closed attention/MLP leaf sets of the checkpoint's templates: anything else is rejected.
_ATTENTION_LEAVES = frozenset(
    {
        "wq", "wk", "wv", "wo", "q_conv1d", "k_conv1d", "v_conv1d", "w_beta", "w_decay",
        "wo_gate", "o_norm", "decay/A_log", "decay/dt_bias",
        "indexer/wq_b", "indexer/wk", "indexer/weights_proj", "indexer/k_norm",
        "indexer/k_norm/bias", "indexer/q_input_norm", "indexer/q_input_norm/bias",
    }
)
_MLP_LEAVES = frozenset({"w1", "w2"})
_VISION_ATTENTION_LEAVES = frozenset({"wq", "wk", "wv", "wo"})
_VISION_FFN_LEAVES = frozenset({"w1", "w2", "w3"})

_ROUTED = {
    "routed_expert_up_proj.weight": "moe/routed_up_proj",
    "routed_expert_down_proj.weight": "moe/routed_down_proj",
    "routed_expert_norm.weight": "moe/routed_norm",
}
_SHORTCUT = {
    "shortcut_moe_pre_norm.weight": "moe/shortcut_norm",
    "shortcut_moe_reader.read_logit": "moe/shortcut_reader",
}


def is_nemochonk(config: Mapping, root: Path | str | None = None) -> bool:
    """Whether this source is a NemoChonk consolidated checkpoint.

    The checkpoint carries no ``config.json``: its identity is the ``params.json`` beside the
    weights (the Megatron-style export of the reference Mistral Large 5 implementation).
    """
    if config.get("hybrid_layer_pattern"):
        return True
    if root is None:
        return False
    params_path = Path(root) / "params.json"
    if not params_path.is_file():
        return False
    try:
        params = json.loads(params_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return (
        isinstance(params, dict)
        and isinstance(params.get("hybrid_layer_pattern"), str)
        and params.get("layer_naming_convention") == "megatron"
        and isinstance(params.get("gdp"), dict)
        and isinstance(params.get("moe"), dict)
        and params["moe"].get("shortcut_moe_pos1") is True
    )


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    """Split a hybrid layer pattern into blocks of one mixer and at most one FFN.

    Each character is a sublayer. Mixers are ``M`` (Gated DeltaProduct) and ``*`` (full/sparse
    attention). A feed-forward, ``-`` (dense) or ``E`` (MoE), belongs to the mixer immediately
    before it; a mixer followed by another mixer has ``"none"`` for its FFN.
    """
    mixers: list[str] = []
    ffns: list[str] = []
    for index, symbol in enumerate(pattern):
        if symbol in _MIXER_SYMBOLS:
            mixers.append(_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern "
                f"{pattern!r}: blocks are a mixer (M or *) and at most one "
                "feed-forward (- or E)."
            )
    return mixers, ffns


def blocks_of_sublayers(pattern: str) -> list[int]:
    """Map each sublayer index in ``pattern`` to its decoder block index."""
    blocks: list[int] = []
    block = -1
    for symbol in pattern:
        if symbol in _MIXER_SYMBOLS:
            block += 1
        blocks.append(block)
    return blocks


def load_params(root: Path | str) -> dict:
    """Read and strictly validate the consolidated checkpoint's ``params.json``."""
    path = Path(root) / "params.json"
    if not path.is_file():
        raise ValueError(f"{root}: a NemoChonk source needs its params.json")
    try:
        params = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: invalid params.json") from error
    if not isinstance(params, dict):
        raise ValueError(f"{path}: params.json must be an object")
    _validate_params(params)
    return params


def _validate_params(params: dict) -> None:
    for key in ("dim", "n_layers", "head_dim", "hidden_dim", "n_heads", "n_kv_heads", "vocab_size"):
        _positive(params.get(key), f"params.{key}")
    _fixed(params, "layer_naming_convention", "megatron", "params")
    _fixed(params, "ffn_type", "squared_relu", "params")
    _fixed(params, "nope", "nope", "params")
    _fixed(params, "tied_embeddings", False, "params")
    if params["n_heads"] % params["n_kv_heads"]:
        raise ValueError("params.n_heads must be divisible by params.n_kv_heads")
    _positive(params.get("max_position_embeddings"), "params.max_position_embeddings")
    _f32(params.get("rope_theta"), "params.rope_theta")
    _f32(params.get("norm_eps"), "params.norm_eps")
    _f32(params.get("squared_relu_tanh_clamp_scale"), "params.squared_relu_tanh_clamp_scale")

    pattern = params.get("hybrid_layer_pattern")
    if not isinstance(pattern, str) or len(pattern) != params["n_layers"]:
        raise ValueError(
            f"params.hybrid_layer_pattern must describe all {params['n_layers']} sublayers"
        )
    mixers, ffns = parse_hybrid_layer_pattern(pattern)
    if not mixers:
        raise ValueError("params.hybrid_layer_pattern has no mixer sublayers")
    blocks = blocks_of_sublayers(pattern)
    if min(blocks) < 0:
        raise ValueError("params.hybrid_layer_pattern must start with a mixer sublayer")
    if not any(ffn == "moe" for ffn in ffns):
        raise ValueError("params.hybrid_layer_pattern has no MoE sublayer")

    gdp = params.get("gdp")
    if not isinstance(gdp, dict):
        raise ValueError("params.gdp must be an object")
    for key in ("n_qk_heads", "n_v_heads", "qk_head_dim", "v_head_dim", "conv_kernel_size", "num_householder"):
        _positive(gdp.get(key), f"params.gdp.{key}")
    if gdp["n_qk_heads"] != gdp["n_v_heads"]:
        raise ValueError("params.gdp requires n_qk_heads == n_v_heads")
    _fixed(gdp, "output_gate", "mamba2", "params.gdp")
    decay = gdp.get("decay")
    if not isinstance(decay, dict) or decay.get("activation") != "softplus":
        raise ValueError("params.gdp.decay must use the softplus activation")

    moe = params.get("moe")
    if not isinstance(moe, dict):
        raise ValueError("params.moe must be an object")
    for key in ("num_experts", "num_experts_per_tok", "expert_hidden_dim", "expert_latent_dim"):
        _positive(moe.get(key), f"params.moe.{key}")
    if moe["num_experts_per_tok"] > moe["num_experts"]:
        raise ValueError("params.moe.num_experts_per_tok exceeds params.moe.num_experts")
    _fixed(moe, "shortcut_moe_pos1", True, "params.moe")
    _fixed(moe, "expert_latent_rms_norm", True, "params.moe")
    if moe.get("renorm_strategy", "NORMALIZED_SIGMOID") != "NORMALIZED_SIGMOID":
        raise ValueError("params.moe requires the NORMALIZED_SIGMOID renorm strategy")

    dsa = params.get("dsa")
    if not isinstance(dsa, dict):
        raise ValueError("params.dsa must be an object")
    for key in ("topk", "n_heads", "head_dim"):
        _positive(dsa.get(key), f"params.dsa.{key}")
    sharing = dsa.get("sharing")
    if sharing is not None:
        modes = str(sharing).split(",")
        if len(modes) != params["n_layers"] or any(m not in ("off", "full", "shared") for m in modes):
            raise ValueError("params.dsa.sharing must give one off/full/shared mode per sublayer")

    residual = params.get("residual")
    wide = residual.get("wide_residual") if isinstance(residual, dict) else None
    if not isinstance(wide, dict):
        raise ValueError("params.residual.wide_residual must be an object")
    _positive(wide.get("num_residuals"), "params.residual.wide_residual.num_residuals")
    retention = wide.get("retention")
    if not isinstance(retention, dict):
        raise ValueError("params.residual.wide_residual.retention must be an object")
    _f32(retention.get("init"), "params.residual.wide_residual.retention.init")
    _f32(retention.get("max_forget"), "params.residual.wide_residual.retention.max_forget")
    _f32(wide.get("write_init_scale"), "params.residual.wide_residual.write_init_scale")

    mtp = params.get("mtp")
    if not isinstance(mtp, dict):
        raise ValueError("params.mtp must be an object")
    _positive(mtp.get("n_layers"), "params.mtp.n_layers")
    _positive(mtp.get("depth"), "params.mtp.depth")
    _fixed(mtp, "is_moe", True, "params.mtp")
    _fixed(mtp, "shortcut_moe", True, "params.mtp")
    _fixed(mtp, "norm_strategy", "megatron", "params.mtp")
    _fixed(mtp, "nope", "nope", "params.mtp")
    if mtp.get("target_activation_layers") != "-1":
        raise ValueError("params.mtp.target_activation_layers must be '-1'")
    if mtp.get("index_share_for_mtp_iteration", False):
        raise NotImplementedError("NemoChonk MTP does not support index_share_for_mtp_iteration")
    mtp_dsa = mtp.get("dsa")
    if not isinstance(mtp_dsa, dict):
        raise ValueError("params.mtp.dsa must be an object")
    for key in ("topk", "n_heads", "head_dim"):
        _positive(mtp_dsa.get(key), f"params.mtp.dsa.{key}")

    vision = params.get("vision_encoder")
    if not isinstance(vision, dict):
        raise ValueError("params.vision_encoder must be an object")
    for key in ("intermediate_size", "num_hidden_layers", "num_attention_heads", "hidden_size", "num_channels"):
        _positive(vision.get(key), f"params.vision_encoder.{key}")
    for key in ("patch_size", "image_size", "max_image_size", "spatial_merge_size"):
        _positive(vision.get(key), f"params.vision_encoder.{key}")
    for key in ("image_token_id", "image_break_token_id", "image_end_token_id"):
        _positive(vision.get(key), f"params.vision_encoder.{key}")
    _f32(vision.get("rope_theta"), "params.vision_encoder.rope_theta")
    _fixed(vision, "mm_projector_id", "patch_merge", "params.vision_encoder")

    converted = params.get("converted")
    if not isinstance(converted, dict) or converted.get("PackMxfp4RoutedExperts") is not True:
        raise ValueError(
            "params.converted.PackMxfp4RoutedExperts must be true: the routed experts must "
            "arrive pre-packed as MXFP4 for the faithful import"
        )


def text_config(params: dict) -> dict:
    """The text component's config record: dimensions, the block plan and the MoE/GDP/DSA/wide-residual
    geometry the engine binds (the mathematics is fixed by this implementation)."""
    pattern = params["hybrid_layer_pattern"]
    mixers, ffns = parse_hybrid_layer_pattern(pattern)
    result = {
        "architectures": ["NemoChonkForCausalLM"],
        "model_type": "nemochonk_text",
        "hidden_size": params["dim"],
        "vocab_size": params["vocab_size"],
        "num_hidden_layers": len(mixers),
        "max_position_embeddings": params["max_position_embeddings"],
        "rms_norm_eps": params["norm_eps"],
        "rope_theta": params["rope_theta"],
        "tie_word_embeddings": False,
        "layer_types": mixers,
        "ffn_layer_types": ffns,
        "hidden_act": "clamped_relu2",
        "activation_tanh_clamp_scale": float(params["squared_relu_tanh_clamp_scale"]),
        "num_attention_heads": params["n_heads"],
        "num_key_value_heads": params["n_kv_heads"],
        "head_dim": params["head_dim"],
    }
    gdp = params["gdp"]
    result.update(
        {
            "linear_num_key_heads": gdp["n_qk_heads"],
            "linear_key_head_dim": gdp["qk_head_dim"],
            "linear_num_value_heads": gdp["n_v_heads"],
            "linear_value_head_dim": gdp["v_head_dim"],
            "linear_conv_kernel_dim": gdp["conv_kernel_size"],
            "linear_num_householder": gdp["num_householder"],
            "linear_decay_activation": gdp["decay"]["activation"],
            "linear_decay_lower_bound": gdp["decay"].get("lower_bound"),
            "linear_output_gate": gdp["output_gate"],
        }
    )
    wide = params["residual"]["wide_residual"]
    result.update(
        {
            "num_residual_streams": wide["num_residuals"],
            "wide_residual_write_init_scale": float(wide["write_init_scale"]),
            "wide_residual_retention_init": float(wide["retention"]["init"]),
            "wide_residual_max_forget": float(wide["retention"]["max_forget"]),
        }
    )
    moe = params["moe"]
    result.update(
        {
            "num_experts": moe["num_experts"],
            "num_experts_per_tok": moe["num_experts_per_tok"],
            "moe_intermediate_size": moe["expert_hidden_dim"],
            "moe_latent_size": moe["expert_latent_dim"],
            "n_shared_experts": moe.get("num_shared_experts", 1),
            "routed_scaling_factor": float(moe.get("routed_scale", 1.0)),
            "scoring_func": "sigmoid",
            "norm_topk_prob": True,
            "use_load_balancing_bias": bool(moe.get("use_load_balancing_bias", True)),
            "router_bias_space": moe.get("router_bias_space", "score"),
            "first_k_dense_replace": next(
                (i for i, ffn in enumerate(ffns) if ffn == "moe"), len(ffns)
            ),
        }
    )
    dsa = params["dsa"]
    result.update(
        {
            "index_topk": int(dsa["topk"]),
            "index_n_heads": int(dsa["n_heads"]),
            "index_head_dim": int(dsa["head_dim"]),
            "indexer_norm_eps": float(dsa.get("norm_eps", 1e-6)),
            "dsa_fp8_indexer": bool(dsa.get("fp8_indexer", True)),
            "dsa_fp8_kv_cache": bool(dsa.get("fp8_kv_cache", False)),
        }
    )
    sharing = dsa.get("sharing")
    if sharing is not None:
        modes = str(sharing).split(",")
        result["index_topk_pattern"] = [
            {"full": "F", "shared": "S", "off": "D"}[mode]
            for mode, ch in zip(modes, pattern)
            if ch in _MIXER_SYMBOLS
        ]
    else:
        result["index_topk_pattern"] = [
            "F" if kind == "full_attention" else "D" for kind in mixers
        ]
    if params.get("unemb_logits_in_fp32", False):
        result["head_dtype"] = "float32"
    return result


def vision_config(params: dict, text: dict) -> dict:
    """The vision component's config record (the tower binds to the text hidden width)."""
    vision = params["vision_encoder"]
    return {
        "hidden_size": vision["hidden_size"],
        "num_hidden_layers": vision["num_hidden_layers"],
        "num_attention_heads": vision["num_attention_heads"],
        "intermediate_size": vision["intermediate_size"],
        "patch_size": vision["patch_size"],
        "image_size": vision["image_size"],
        "max_image_size": vision["max_image_size"],
        "spatial_merge_size": vision["spatial_merge_size"],
        "num_channels": vision["num_channels"],
        "rope_theta": vision["rope_theta"],
        "image_token_id": vision["image_token_id"],
        "image_break_token_id": vision["image_break_token_id"],
        "image_end_token_id": vision["image_end_token_id"],
        "projector": vision["mm_projector_id"],
        "gelu_tanh_approximate": bool(vision.get("projector_gelu_tanh_approximate", False)),
        "pre_mm_projector_norm": bool(vision.get("add_pre_mm_projector_layer_norm", False)),
        "adapter_bias": bool(vision.get("adapter_bias", False)),
        "out_hidden_size": text["hidden_size"],
    }


def mtp_config(params: dict) -> dict:
    """The MTP component's config record: it binds to the text component."""
    mtp = params["mtp"]
    return {
        "architectures": ["NemoChonkMTP"],
        "n_layers": mtp["n_layers"],
        "depth": mtp["depth"],
        "is_moe": True,
        "shortcut_moe": True,
        "norm_strategy": mtp["norm_strategy"],
        "target_activation_layers": mtp["target_activation_layers"],
        "nope": mtp["nope"],
        "dsa": {
            "topk": int(mtp["dsa"]["topk"]),
            "n_heads": int(mtp["dsa"]["n_heads"]),
            "head_dim": int(mtp["dsa"]["head_dim"]),
            "norm_eps": float(mtp["dsa"].get("norm_eps", 1e-6)),
            "fp8_indexer": bool(mtp["dsa"].get("fp8_indexer", True)),
            "fp8_kv_cache": bool(mtp["dsa"].get("fp8_kv_cache", False)),
        },
    }


def _strip_weight(leaf: str) -> str:
    return leaf[: -len(".weight")] if leaf.endswith(".weight") else leaf


def _map_sublayer_rest(rest: str):
    """Map one ``layers.{i}.`` / ``mtp_layers.{i}.`` remainder to its logical remainder.

    Returns ``None`` to drop the tensor (the derived FP8 block scales), ``("expert", logical)`` for
    a pre-packed routed-expert matrix, ``("expert_scale",)`` for a scale consumed by its matrix, or
    the logical remainder string.
    """
    if rest.endswith(".qscale_weight"):
        return None  # derived FP8 block scale: the BF16 weight is exact, the scale recomputable
    if rest == "router_biases":
        return "moe/router_biases"
    if rest.startswith("gate."):
        return "moe/" + _strip_weight(rest)
    expert = _EXPERT_WEIGHT.match(rest)
    if expert is not None:
        return ("expert", f"moe/experts/{expert.group(1)}/{expert.group(2)}")
    if _EXPERT_SCALE.match(rest) is not None:
        return ("expert_scale",)
    if rest.startswith("shared_experts."):
        leaf = _strip_weight(rest[len("shared_experts.") :])
        if leaf not in _MLP_LEAVES:
            raise ValueError(f"unsupported NemoChonk shared-expert tensor {rest!r}")
        return "moe/shared/" + leaf
    if rest in _ROUTED:
        return _ROUTED[rest]
    if rest in _SHORTCUT:
        return _SHORTCUT[rest]
    if rest.startswith("ffn.ffn."):
        leaf = _strip_weight(rest[len("ffn.ffn.") :])
        if leaf not in _MLP_LEAVES:
            raise ValueError(f"unsupported NemoChonk MLP tensor {rest!r}")
        return "mlp/" + leaf
    if rest.startswith("attention."):
        leaf = _strip_weight(rest[len("attention.") :]).replace(".", "/")
        if leaf not in _ATTENTION_LEAVES:
            raise ValueError(f"unsupported NemoChonk attention tensor {rest!r}")
        return "attention/" + leaf
    if rest == "attention_norm.weight":
        return "attention_norm"
    if rest == "ffn_norm.weight":
        return "ffn_norm"
    for branch in ("attention", "ffn"):
        prefix = f"{branch}_connection."
        if rest.startswith(prefix):
            tail = rest[len(prefix) :]
            if tail == "reader.read_logit":
                return f"{branch}_connection/reader"
            if tail == "writer.write_logit":
                return f"{branch}_connection/writer"
            if tail == "writer.discount.retention_logit":
                return f"{branch}_connection/retention"
    raise ValueError(f"unsupported NemoChonk sublayer tensor {rest!r}")


def _map_vision_rest(rest: str) -> str:
    if rest.startswith("attention."):
        leaf = _strip_weight(rest[len("attention.") :]).replace(".", "/")
        if leaf not in _VISION_ATTENTION_LEAVES:
            raise ValueError(f"unsupported NemoChonk vision attention tensor {rest!r}")
        return "attention/" + leaf
    if rest.startswith("feed_forward."):
        leaf = _strip_weight(rest[len("feed_forward.") :])
        if leaf not in _VISION_FFN_LEAVES:
            raise ValueError(f"unsupported NemoChonk vision feed-forward tensor {rest!r}")
        return "feed_forward/" + leaf
    if rest == "attention_norm.weight":
        return "attention_norm"
    if rest == "ffn_norm.weight":
        return "ffn_norm"
    raise ValueError(f"unsupported NemoChonk vision tensor {rest!r}")


@dataclass(frozen=True, slots=True)
class _Planned:
    component: str
    logical: str
    kind: str  # "direct" or "expert"
    names: tuple[str, ...]
    direct_format: str = "bf16"


def plan_parameters(base: SafetensorsSource, params: dict, *, components: tuple[str, ...]) -> dict[str, _Planned]:
    """Plan every checkpoint tensor to one logical parameter (or an explicit drop).

    Raises on a tensor outside the closed template set or on a duplicate logical name; tensors of
    an unselected component are skipped.
    """
    selected = set(components)
    pattern = params["hybrid_layer_pattern"]
    blocks = blocks_of_sublayers(pattern)
    planned: dict[str, _Planned] = {}

    def add(component: str, logical: str, kind: str, names: tuple[str, ...], direct_format: str = "bf16"):
        if component not in selected:
            return
        if logical in planned:
            raise ValueError(f"{base.path}: duplicate logical parameter {logical!r}")
        planned[logical] = _Planned(component, logical, kind, names, direct_format)

    for name in base.weight_map:
        top = _TOP_LEVEL.get(name)
        if name in _TOP_LEVEL:
            if top is not None:
                add(top[0], top[1], "direct", (name,))
            continue
        sublayer = _SUBLAYER.match(name)
        if sublayer is not None:
            index, rest = int(sublayer.group(1)), sublayer.group(2)
            if index >= len(blocks):
                raise ValueError(f"{name}: sublayer index exceeds the hybrid pattern")
            mapped = _map_sublayer_rest(rest)
            if mapped is None:
                continue
            if isinstance(mapped, tuple) and mapped[0] == "expert":
                add("text", f"text/layers/{blocks[index]}/{mapped[1]}", "expert", (name, name + "_scale"))
                continue
            if isinstance(mapped, tuple):  # expert scale: consumed by its matrix
                continue
            add("text", f"text/layers/{blocks[index]}/{mapped}", "direct", (name,))
            continue
        mtp_layer = _MTP_LAYER.match(name)
        if mtp_layer is not None:
            index, rest = int(mtp_layer.group(1)), mtp_layer.group(2)
            mapped = _map_sublayer_rest(rest)
            if mapped is None:
                continue
            if isinstance(mapped, tuple) and mapped[0] == "expert":
                add("mtp", f"mtp/layers/{index}/{mapped[1]}", "expert", (name, name + "_scale"))
                continue
            if isinstance(mapped, tuple):
                continue
            add("mtp", f"mtp/layers/{index}/{mapped}", "direct", (name,))
            continue
        vision_layer = _VISION_LAYER.match(name)
        if vision_layer is not None:
            index, rest = int(vision_layer.group(1)), vision_layer.group(2)
            add("vision", f"vision/transformer/layers/{index}/{_map_vision_rest(rest)}", "direct", (name,))
            continue
        raise ValueError(f"{base.path}: unsupported NemoChonk source tensor {name!r}")
    return planned


def _expert_source(base: SafetensorsSource, names: tuple[str, ...], shape: tuple[int, int]) -> LogicalSource:
    """A pre-packed MXFP4 matrix: ``names`` are the checkpoint's code and UE8M0 scale tensors."""
    weight_name, scale_name = names
    rows, k = shape
    code_row = base.describe(weight_name).shape
    if len(code_row) != 2 or code_row[0] != rows or code_row[1] * 2 != k:
        raise ValueError(f"{weight_name}: expected [{rows}, {k // 2}] packed codes, got {code_row}")
    scale_row = base.describe(scale_name).shape
    if scale_row != (rows, k // 32):
        raise ValueError(f"{scale_name}: expected [{rows}, {k // 32}] UE8M0 scales, got {scale_row}")
    code_row_bytes, scale_row_bytes = k // 2, k // 32

    def read(begin: int, end: int) -> torch.Tensor:
        if not 0 <= begin <= end <= rows * k:
            raise ValueError(f"{weight_name}: element range [{begin},{end}) exceeds [{rows}, {k}]")
        first, last = begin // k, -(-end // k)
        codes = base.read_flat(weight_name, first * code_row_bytes, last * code_row_bytes).reshape(last - first, code_row_bytes)
        scales = base.read_flat(scale_name, first * scale_row_bytes, last * scale_row_bytes).reshape(last - first, scale_row_bytes)
        return mxfp4_group_values(codes, scales).reshape(-1)[begin - first * k : end - first * k].to(torch.float32)

    def read_encoded(begin: int, end: int) -> EncodedRows:
        if not 0 <= begin <= end <= rows:
            raise ValueError(f"{weight_name}: row range [{begin},{end}) exceeds {rows}")
        codes = base.read_flat(weight_name, begin * code_row_bytes, end * code_row_bytes).reshape(end - begin, code_row_bytes)
        scales = base.read_flat(scale_name, begin * scale_row_bytes, end * scale_row_bytes).reshape(end - begin, scale_row_bytes)
        return EncodedRows(MXFP4_FORMAT, codes, scales)

    return LogicalSource(shape, f"{base.path}:{weight_name}+{scale_name}", read, read_encoded)


def build_model(
    base: SafetensorsSource,
    *,
    components: tuple[str, ...] = ("text",),
) -> Model:
    """Build the NemoChonk model: the config records and the parameter plan of the consolidated
    checkpoint. Shapes come from the checkpoint itself; the core geometry is cross-checked against
    the validated ``params.json``."""
    selected = tuple(components)
    if "text" not in selected or set(selected) - {"text", "vision", "mtp"}:
        raise ValueError("select text and supported optional components")
    params = load_params(base.root)
    config = text_config(params)
    # The text frontend resources: the Tekken tokenizer rendered from the checkpoint's tekken.json
    # (tokenizer.json, tokenizer_config.json, generation_config.json). The runtime validates the
    # tokenizer's public domain against the embedding rows.
    from .nemochonk_tokenizer import tokenizer_resources
    from .resources import token_domain

    tokenizer_files = tokenizer_resources(base.root)
    tokenizer_refs = {name: f"resource/text/{name}" for name in tokenizer_files}
    resources = {object_id: tokenizer_files[name] for name, object_id in tokenizer_refs.items()}
    token_count, special_token_ids = token_domain(
        json.loads(tokenizer_files["tokenizer.json"]),
        json.loads(tokenizer_files["tokenizer_config.json"]),
        int(config["vocab_size"]),
    )
    records: dict = {"text": {"config": config, "resources": tokenizer_refs}}
    if "vision" in selected:
        records["vision"] = {"config": vision_config(params, config), "target": "text"}
    if "mtp" in selected:
        records["mtp"] = {"config": mtp_config(params), "target": "text"}
    model = Model(records, resources=resources, token_count=token_count, special_token_ids=special_token_ids)

    planned = plan_parameters(base, params, components=selected)
    hidden = config["hidden_size"]
    vocab = config["vocab_size"]
    streams = config["num_residual_streams"]
    experts = config["num_experts"]
    expert_hidden = config["moe_intermediate_size"]
    latent = config["moe_latent_size"]
    ffn = params["hidden_dim"]
    heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
    head_dim = config["head_dim"]
    qk_heads, qk_dim = config["linear_num_key_heads"], config["linear_key_head_dim"]
    v_heads, v_dim = config["linear_num_value_heads"], config["linear_value_head_dim"]
    expected: dict[str, tuple] = {
        "text/token_embedding": (vocab, hidden),
        "text/output_head": (vocab, hidden),
        "text/final_norm": (hidden,),
        "text/wide_residual_readout": (streams,),
        "mtp/input_projection": (hidden, 2 * hidden),
        "mtp/final_norm": (hidden,),
        "mtp/embedding_norm": (hidden,),
        "mtp/hidden_norm": (hidden,),
    }
    for index, kind in enumerate(config["layer_types"]):
        prefix = f"text/layers/{index}/"
        expected[prefix + "attention_norm"] = (hidden,)
        expected[prefix + "ffn_norm"] = (hidden,)
        for branch in ("attention", "ffn"):
            for role in ("reader", "writer", "retention"):
                expected[f"{prefix}{branch}_connection/{role}"] = (streams,)
        if kind == "full_attention":
            expected[prefix + "attention/wq"] = (heads * head_dim, hidden)
            expected[prefix + "attention/wk"] = (kv_heads * head_dim, hidden)
            expected[prefix + "attention/wv"] = (kv_heads * head_dim, hidden)
            expected[prefix + "attention/wo"] = (hidden, heads * head_dim)
            expected[prefix + "attention/indexer/wq_b"] = (
                config["index_n_heads"] * config["index_head_dim"],
                hidden,
            )
        else:
            expected[prefix + "attention/wq"] = (qk_heads * qk_dim, hidden)
            expected[prefix + "attention/wo"] = (hidden, v_heads * v_dim)
        ffn_kind = config["ffn_layer_types"][index]
        if ffn_kind == "dense":
            expected[prefix + "mlp/w1"] = (ffn, hidden)
            expected[prefix + "mlp/w2"] = (hidden, ffn)
        elif ffn_kind == "moe":
            expected[prefix + "moe/gate"] = (experts, hidden)
            expected[prefix + "moe/router_biases"] = (experts,)
            expected[prefix + "moe/routed_up_proj"] = (hidden, latent)
            expected[prefix + "moe/routed_down_proj"] = (latent, hidden)
            expected[prefix + "moe/routed_norm"] = (latent,)
            expected[prefix + "moe/shared/w1"] = (expert_hidden, hidden)
            expected[prefix + "moe/shared/w2"] = (hidden, expert_hidden)
            expected[prefix + "moe/shortcut_norm"] = (hidden,)
            expected[prefix + "moe/shortcut_reader"] = (streams,)
    if "mtp" in selected:
        expected["mtp/layers/0/attention/wq"] = (heads * head_dim, hidden)
    if "vision" in selected:
        vision = records["vision"]["config"]
        vh = vision["hidden_size"]
        expected.update(
            {
                "vision/ln_pre": (vh,),
                "vision/patch_conv": (vh, vision["num_channels"], vision["patch_size"], vision["patch_size"]),
                "vision/patch_merger": (vh, vh * vision["spatial_merge_size"] ** 2),
                "vision/pre_mm_projector_norm": (vh,),
                "vision/adapter_in": (hidden, vh),
                "vision/adapter_out": (hidden, hidden),
            }
        )
        for i in range(vision["num_hidden_layers"]):
            prefix = f"vision/transformer/layers/{i}/"
            expected[prefix + "attention/wq"] = (vh, vh)
            expected[prefix + "attention/wk"] = (vh, vh)
            expected[prefix + "attention/wv"] = (vh, vh)
            expected[prefix + "attention/wo"] = (vh, vh)
            expected[prefix + "attention_norm"] = (vh,)
            expected[prefix + "ffn_norm"] = (vh,)
            expected[prefix + "feed_forward/w1"] = (vision["intermediate_size"], vh)
            expected[prefix + "feed_forward/w2"] = (vh, vision["intermediate_size"])
            expected[prefix + "feed_forward/w3"] = (vision["intermediate_size"], vh)

    for logical, item in planned.items():
        if item.kind == "expert":
            weight_name = item.names[0]
            info = base.describe(weight_name)
            if info.dtype != "U8":
                raise ValueError(f"{weight_name}: routed experts must arrive pre-packed as U8 MXFP4")
            rows, packed = info.shape
            shape = (rows, packed * 2)
            want = (expert_hidden, latent) if logical.endswith("/w1") else (latent, expert_hidden)
            if shape != want:
                raise ValueError(f"{logical}: expected shape {want}, got {shape}")
            model.add(
                Parameter(
                    logical,
                    shape,
                    _expert_source(base, item.names, shape),
                    residency=logical.split("/", 1)[0],
                )
            )
            continue
        source_name = item.names[0]
        info = base.describe(source_name)
        if info.dtype not in ("BF16", "F32"):
            raise ValueError(f"{source_name}: expected a BF16 or FP32 tensor, got {info.dtype}")
        if logical.rsplit("/", 1)[-1] in ("q_conv1d", "k_conv1d", "v_conv1d"):
            # The checkpoint stores the causal-conv weight as [channels, taps]; the runtime's
            # Tensor {channels, taps} is tap-major in memory, so the converter transposes the
            # payload to [taps, channels] (the Qwen3.5 convolution plan does the same).
            kernel = int(config["linear_conv_kernel_dim"])
            if len(info.shape) != 2 or info.shape[1] != kernel:
                raise ValueError(f"{source_name}: expected [channels, {kernel}] conv weight, got {info.shape}")
            channels = int(info.shape[0])
            shape = (kernel, channels)
            source = transpose_source(tensor_source(base, source_name, info.shape), (1, 0), shape)
            model.add(
                Parameter(
                    logical,
                    shape,
                    source,
                    direct_format="bf16",
                    residency=logical.split("/", 1)[0],
                )
            )
            continue
        shape = tuple(info.shape)
        want = expected.get(logical)
        if want is not None and want != shape:
            raise ValueError(f"{logical}: expected shape {want}, got {shape}")
        direct = "fp32" if info.dtype == "F32" else "bf16"
        model.add(
            Parameter(
                logical,
                shape,
                tensor_source(base, source_name, shape),
                direct_format=direct,
                residency=logical.split("/", 1)[0],
            )
        )
    return model


DFLASH2_TARGET_FIELDS = ("architectures", "hidden_size", "vocab_size", "num_hidden_layers")


def build_dflash2_companion(base: SafetensorsSource, draft: SafetensorsSource) -> Model:
    """A companion artifact holding only a DFlash2 drafter of a NemoChonk model, loaded beside
    any artifact of that model (``--draft-model``). ``base`` supplies the target's ``params.json``
    and Tekken tokenizer (no weights are read from it); the drafter reuses the target's token
    embedding and output head, so the companion declares its Use of ``text/output_head`` and
    records the target identity the loader checks (``target_config``)."""
    from .nemochonk_tokenizer import tokenizer_resources
    from .qwen3_5 import _Builder, draft_config
    from .resources import token_domain

    params = load_params(base.root)
    target = text_config(params)
    config = draft_config(draft.config, target, "dflash2")
    dflash_cfg = config["dflash_config"]
    if "block_size" in dflash_cfg and dflash_cfg["block_size"] < 2:
        raise ValueError("NemoChonk DFlash2 block_size must be in [2, 16]")
    taps = dflash_cfg["target_layer_ids"]
    if any(taps[i] >= taps[i + 1] for i in range(len(taps) - 1)):
        raise ValueError("NemoChonk DFlash2 target_layer_ids must be strictly ascending")
    config["target_config"] = {key: target[key] for key in DFLASH2_TARGET_FIELDS}
    tokenizer_files = tokenizer_resources(base.root)
    token_count, special_token_ids = token_domain(
        json.loads(tokenizer_files["tokenizer.json"]),
        json.loads(tokenizer_files["tokenizer_config.json"]),
        int(target["vocab_size"]),
    )
    if config["dflash_config"]["selector_top_k"] > token_count:
        raise ValueError("DFlash2 selector_top_k exceeds public token domain")
    model = Model(
        {"dflash2": {"config": config, "target": "text"}},
        token_count=token_count,
        special_token_ids=special_token_ids,
        target=target,
        external_uses=(("text/output_head", "dflash2/final_hidden"),),
    )

    class _NemoChonkDraftBuilder(_Builder):
        def validate_source(self, selected, original, name):
            if selected is not original:
                raise ValueError(f"{name}: NemoChonk DFlash2 converts from its single draft source")

    _NemoChonkDraftBuilder(model).draft(draft, config, target, "dflash2")
    return model
