"""The 2-bit screens of a Qwen3.8-Flash-Next (Qwen4Exp) artifact's heads (``--screen-heads``).

A screened head (include/infernix/ops/screened_head.h, hidden dims 2048 and 2560) scores every row
of a head from its 2-bit copy and computes only the near-best rows with the head itself. Two copies,
both ``q2_g64_fp16`` in ``row_split_k128_v1`` (2.25 bits a weight) with ``grouped_mse_norm``'s
scales, fitted from the LM head's own source values (the checkpoint's ``lm_head``):

- ``screen/output_head`` [vocab, hidden]: every row of ``text/output_head`` in token order, emitted
  only when ``text/output_head`` is BF16 (``contiguous_le_v1``) or row-split ``q8_g32_fp16``
  (``row_split_k128_v1``) — the formats ``screened-lm-head`` rescores;
- ``screen/proposal_head`` [rows, hidden]: the rows of ``proposal/head`` in its order (the frequency
  shortlist of ``--proposal``), emitted only when ``proposal/head`` is row-split ``q4_g64_fp16``
  (``row_split_k128_v1``). Each row is quantized alone, so these are the same bytes as those rows of
  the LM head's copy; a copy of their own keeps the draft screen one contiguous read of only the rows
  it drafts from.

They are extra parameters outside the logical model, added after every other parameter: the existing
tensors keep their bytes and their order, and an engine binds a copy only for the path that reads it.
"""

from __future__ import annotations

from dataclasses import replace
from math import prod
from typing import Sequence

from .methods import grouped_mse_norm, import_encoded
from .model import Parameter
from .recipe import Recipe, _slice_source, default_layout

FORMAT = "q2_g64_fp16"
OUTPUT_HEAD = "screen/output_head"
PROPOSAL_HEAD = "screen/proposal_head"
SUPPORTED_HIDDEN = (2048, 2560)
ROW_ALIGNMENT = 16


def _effective_layout(selection) -> str:
    return selection.layout if selection.layout is not None else default_layout(selection.format)


def _resolved_selections(recipe: Recipe, name: str):
    target = name
    visited = set()
    while target in recipe.aliases:
        if target in visited:
            return None
        visited.add(target)
        target = recipe.aliases[target]
    return recipe.selections.get(target)


def _single_full_selection(recipe: Recipe, name: str):
    parameter = recipe.model.parameters.get(name)
    if parameter is None:
        return None
    selections = _resolved_selections(recipe, name)
    if not selections or len(selections) != 1:
        return None
    sel = selections[0]
    if sel.begin != 0 or sel.end != prod(parameter.shape):
        return None
    return sel


def _valid_screen_shape(shape: tuple[int, ...]) -> bool:
    return (
        len(shape) == 2
        and shape[0] > 0
        and shape[0] % ROW_ALIGNMENT == 0
        and shape[1] in SUPPORTED_HIDDEN
    )


def _output_head_screenable(recipe: Recipe) -> bool:
    param = recipe.model.parameters.get("text/output_head")
    if param is None or not _valid_screen_shape(param.shape):
        return False
    sel = _single_full_selection(recipe, "text/output_head")
    if sel is None:
        return False
    layout = _effective_layout(sel)
    return (sel.format == "bf16" and layout == "contiguous_le_v1") or (
        sel.format == "q8_g32_fp16" and layout == "row_split_k128_v1"
    )


def _proposal_head_screenable(recipe: Recipe) -> bool:
    param = recipe.model.parameters.get("proposal/head")
    if param is None or not _valid_screen_shape(param.shape):
        return False
    sel = _single_full_selection(recipe, "proposal/head")
    if sel is None:
        return False
    return sel.format == "q4_g64_fp16" and _effective_layout(sel) == "row_split_k128_v1"


def _output_head_source(recipe: Recipe):
    head = recipe.model.parameters["text/output_head"]
    sel = _single_full_selection(recipe, "text/output_head")
    if sel is not None and sel.method is not import_encoded:
        return _slice_source(sel.source, sel.begin, sel.end)
    return head.source


def _proposal_head_source(recipe: Recipe):
    prop_param = recipe.model.parameters["proposal/head"]
    prop_sel = _single_full_selection(recipe, "proposal/head")
    if prop_sel is not None and prop_sel.method is not import_encoded:
        return _slice_source(prop_sel.source, prop_sel.begin, prop_sel.end)
    return prop_param.source


def _validate_screen_target(recipe: Recipe) -> Parameter:
    model = recipe.model
    if model.config.get("architectures") != ["Qwen4ExpForCausalLM"]:
        raise ValueError("--screen-heads screens a Qwen3.8-Flash-Next (Qwen4Exp) artifact's heads")
    head = model.parameters.get("text/output_head")
    if head is None or len(head.shape) != 2:
        raise ValueError("--screen-heads needs the text component's output head")
    return head


def _add_screen_parameter(recipe: Recipe, name: str, shape: tuple[int, ...], source) -> None:
    recipe.model.add(Parameter(name, shape, source, residency="screen"))
    recipe.add_parameter(name)
    recipe.assign(name, format=FORMAT, method=grouped_mse_norm)


def _remove_parameter(recipe: Recipe, name: str) -> None:
    recipe.model.parameters.pop(name, None)
    recipe.selections.pop(name, None)
    recipe.aliases.pop(name, None)
    for alias, target in list(recipe.aliases.items()):
        if target == name:
            recipe.aliases.pop(alias, None)
    recipe.separate_parameters.discard(name)
    for key in [k for k in recipe.policies if k[0] == name]:
        recipe.policies.pop(key, None)
    for key in [k for k in recipe.auxiliary_overrides if k[0] == name]:
        recipe.auxiliary_overrides.pop(key, None)
    updated_groups = []
    for names, shape in recipe.explicit_groups:
        kept = tuple(n for n in names if n != name)
        if kept:
            updated_groups.append((kept, shape if len(kept) == len(names) else None))
    recipe.explicit_groups[:] = updated_groups


def _move_to_end(recipe: Recipe, name: str) -> None:
    if name in recipe.model.parameters:
        param = recipe.model.parameters.pop(name)
        recipe.model.parameters[name] = param
    if name in recipe.selections:
        sels = recipe.selections.pop(name)
        recipe.selections[name] = sels


def add_screen_heads(recipe: Recipe, *, allow_empty: bool = False) -> tuple[str, ...]:
    """Adds the 2-bit screens for any screenable LM head and (when ``--proposal`` is present)
    screenable proposal head. Returns the parameter names added."""

    head = _validate_screen_target(recipe)
    model = recipe.model
    if OUTPUT_HEAD in model.parameters or PROPOSAL_HEAD in model.parameters:
        raise ValueError("the head screens are already configured")

    added: list[str] = []
    if _output_head_screenable(recipe):
        _add_screen_parameter(recipe, OUTPUT_HEAD, head.shape, _output_head_source(recipe))
        added.append(OUTPUT_HEAD)
    if "proposal/head" in model.parameters and _proposal_head_screenable(recipe):
        rows = model.parameters["proposal/head"].shape[0]
        _add_screen_parameter(recipe, PROPOSAL_HEAD, (rows, head.shape[1]), _proposal_head_source(recipe))
        added.append(PROPOSAL_HEAD)
    if not added and not allow_empty:
        raise ValueError(
            "--screen-heads: neither text/output_head nor proposal/head uses a screenable shape and format "
            "(hidden_size in {2048, 2560}, rows a multiple of 16; BF16 or row-split q8_g32_fp16 LM head; "
            "row-split q4_g64_fp16 proposal head)"
        )
    return tuple(added)


def reconcile_screen_heads(recipe: Recipe) -> tuple[str, ...]:
    """Reconciles ``screen/output_head`` and ``screen/proposal_head`` after an ``--override`` hook
    runs, updating sources, dropping screens for unscreenable heads, adding newly screenable ones,
    preserving explicit overrides on ``screen/*``, and keeping screens last."""

    head = _validate_screen_target(recipe)
    model = recipe.model

    specs = (
        (OUTPUT_HEAD, _output_head_screenable(recipe), lambda: head.shape, lambda: _output_head_source(recipe)),
        (
            PROPOSAL_HEAD,
            "proposal/head" in model.parameters and _proposal_head_screenable(recipe),
            lambda: (model.parameters["proposal/head"].shape[0], head.shape[1]),
            lambda: _proposal_head_source(recipe),
        ),
    )
    for screen_name, want, shape_fn, source_fn in specs:
        if not want:
            if screen_name in model.parameters:
                _remove_parameter(recipe, screen_name)
            continue
        desired_shape = shape_fn()
        desired_source = source_fn()
        if screen_name not in model.parameters:
            _add_screen_parameter(recipe, screen_name, desired_shape, desired_source)
            continue
        param = model.parameters[screen_name]
        sels = recipe.selections.get(screen_name, [])
        if param.shape != desired_shape:
            if screen_name not in recipe.aliases and len(sels) == 1:
                new_source = (
                    desired_source
                    if (sels[0].source is param.source or sels[0].source.shape != desired_shape)
                    else sels[0].source
                )
                model.parameters[screen_name] = replace(param, shape=desired_shape, source=new_source)
                recipe.selections[screen_name] = [
                    replace(sels[0], begin=0, end=prod(desired_shape), source=new_source)
                ]
                _move_to_end(recipe, screen_name)
            else:
                _remove_parameter(recipe, screen_name)
                _add_screen_parameter(recipe, screen_name, desired_shape, desired_source)
            continue
        if (
            screen_name not in recipe.aliases
            and len(sels) == 1
            and sels[0].source is param.source
            and desired_source is not param.source
        ):
            model.parameters[screen_name] = replace(param, source=desired_source)
            recipe.selections[screen_name] = [replace(sels[0], source=desired_source)]
        _move_to_end(recipe, screen_name)

    kept = tuple(name for name in (OUTPUT_HEAD, PROPOSAL_HEAD) if name in model.parameters)
    if not kept:
        raise ValueError(
            "--screen-heads: neither text/output_head nor proposal/head uses a screenable shape and format "
            "(hidden_size in {2048, 2560}, rows a multiple of 16; BF16 or row-split q8_g32_fp16 LM head; "
            "row-split q4_g64_fp16 proposal head)"
        )
    return kept


def describe_screen_heads(recipe: Recipe, heads: Sequence[str]) -> dict:
    """Builds conversion provenance metadata from the resolved selections of ``screen/*``."""

    per_head: dict[str, dict[str, str]] = {}
    formats: set[str] = set()
    methods: set[str] = set()
    for name in heads:
        sels = _resolved_selections(recipe, name) or ()
        sel_formats = {sel.format for sel in sels}
        sel_methods = {
            sel.method if isinstance(sel.method, str) else getattr(sel.method, "__name__", type(sel.method).__name__)
            for sel in sels
        }
        fmt = next(iter(sel_formats)) if len(sel_formats) == 1 else "mixed"
        mth = next(iter(sel_methods)) if len(sel_methods) == 1 else "mixed"
        formats.add(fmt)
        methods.add(mth)
        per_head[name] = {"format": fmt, "method": mth}
    summary: dict = {
        "format": next(iter(formats)) if len(formats) == 1 else "mixed",
        "method": next(iter(methods)) if len(methods) == 1 else "mixed",
        "heads": list(heads),
    }
    if summary["format"] == "mixed" or summary["method"] == "mixed":
        summary["per_head"] = per_head
    return summary
