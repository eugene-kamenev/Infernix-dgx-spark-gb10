"""The heads' 2-bit screens (tools/convert/screen.py, --screen-heads): two extra q2_g64_fp16 parameters,
the LM head's rows and the proposal head's, fitted by grouped_mse_norm from the LM head's source values
and emitted after every other object, so the recipe's own objects keep their ids, order and bytes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tools.convert.methods import fp8_row_maxabs, grouped_mse, grouped_mse_norm, import_encoded
from tools.convert.model import Model, Parameter
from tools.convert.proposal import add_proposal
from tools.convert.recipe import Recipe
from tools.convert.resources import token_domain
from tools.convert.screen import (
    OUTPUT_HEAD,
    PROPOSAL_HEAD,
    add_screen_heads,
    describe_screen_heads,
    reconcile_screen_heads,
)
from tools.convert.sources.logical import array_source

VOCAB, HIDDEN, PROPOSAL_ROWS = 32, 2048, 16


def _model(tmp_path, *, proposal: bool) -> tuple[Model, Recipe, torch.Tensor]:
    rng = np.random.default_rng(3)
    head = torch.from_numpy((rng.standard_normal((VOCAB, HIDDEN)) * 0.02).astype(np.float32)).to(torch.bfloat16)
    count, special = token_domain(
        {"model": {"vocab": {str(i): i for i in range(VOCAB)}}, "added_tokens": []},
        {"added_tokens_decoder": {}},
        vocab_size=VOCAB,
    )
    model = Model(
        {
            "text": {"config": {"architectures": ["Qwen4ExpForCausalLM"], "vocab_size": VOCAB}},
            "mtp": {"config": {}, "target": "text"},
        },
        token_count=count,
        special_token_ids=special,
    )
    model.add(Parameter("text/output_head", (VOCAB, HIDDEN), array_source(head, "head"), inputs=("text/final_hidden",)))
    norm = torch.ones(HIDDEN, dtype=torch.bfloat16)
    model.add(Parameter("text/final_norm", (HIDDEN,), array_source(norm, "norm")))
    recipe = Recipe(model)
    recipe.assign("text/output_head", format="q8_g32_fp16", method="grouped_absmax")
    if proposal:
        ranking = tmp_path / "ranking.i64"
        np.arange(VOCAB - 1, -1, -1, dtype="<i8").reshape(1, VOCAB).tofile(ranking)
        add_proposal(recipe, ranking=ranking, rows=PROPOSAL_ROWS)
    return model, recipe, head


def test_screens_follow_every_other_parameter_and_leave_its_objects(tmp_path) -> None:
    model, recipe, head = _model(tmp_path, proposal=True)
    before = recipe.prepare(device="cpu")
    added = add_screen_heads(recipe)
    assert added == (OUTPUT_HEAD, PROPOSAL_HEAD)
    after = recipe.prepare(device="cpu")
    # The recipe's own objects: the same ids, shapes, formats, layouts and bindings, in the same order.
    assert [job.spec for job in after.weights[: len(before.weights)]] == [job.spec for job in before.weights]
    assert {k: v for k, v in after.bindings.items() if not k.startswith("screen/")} == before.bindings
    screens = after.weights[len(before.weights):]
    assert [job.parameters for job in screens] == [(OUTPUT_HEAD,), (PROPOSAL_HEAD,)]
    for job in screens:
        assert job.spec.format == "q2_g64_fp16" and job.spec.layout == "row_split_k128_v1"
        assert job.method_name == grouped_mse_norm.__name__
    assert screens[0].spec.shape == (VOCAB, HIDDEN) and screens[1].spec.shape == (PROPOSAL_ROWS, HIDDEN)
    # No Use: a screen is read by the screened heads, not computed as a projection.
    assert all(use["parameter"] not in (OUTPUT_HEAD, PROPOSAL_HEAD) for use in after.uses)
    # The proposal screen holds the proposal's rows, in its order, from the LM head's source values.
    ids = model.parameters["proposal/token_ids"].source.values().tolist()
    rows = model.parameters[PROPOSAL_HEAD].source.values().reshape(PROPOSAL_ROWS, HIDDEN)
    assert torch.equal(rows, head[ids])
    assert torch.equal(model.parameters[OUTPUT_HEAD].source.values().reshape(VOCAB, HIDDEN), head)
    assert describe_screen_heads(recipe, added) == {
        "format": "q2_g64_fp16",
        "method": "grouped_mse_norm",
        "heads": [OUTPUT_HEAD, PROPOSAL_HEAD],
    }


def test_screens_without_a_proposal_screen_the_lm_head_only(tmp_path) -> None:
    model, recipe, _ = _model(tmp_path, proposal=False)
    added = add_screen_heads(recipe)
    assert added == (OUTPUT_HEAD,)
    assert OUTPUT_HEAD in model.parameters and PROPOSAL_HEAD not in model.parameters
    with pytest.raises(ValueError, match="already configured"):
        add_screen_heads(recipe)


def test_screens_need_a_qwen4exp_model(tmp_path) -> None:
    model, recipe, _ = _model(tmp_path, proposal=False)
    model.components["text"]["config"]["architectures"] = ["Qwen3_5ForCausalLM"]
    with pytest.raises(ValueError, match="Qwen4Exp"):
        add_screen_heads(recipe)


def test_screens_bf16_output_head_and_q4_proposal_head(tmp_path) -> None:
    model, recipe, _ = _model(tmp_path, proposal=True)
    recipe.assign("text/output_head", format="bf16", method="cast_direct")
    added = add_screen_heads(recipe)
    assert added == (OUTPUT_HEAD, PROPOSAL_HEAD)
    assert OUTPUT_HEAD in model.parameters and PROPOSAL_HEAD in model.parameters
    prepared = recipe.prepare(device="cpu")
    assert [job.parameters for job in prepared.weights[-2:]] == [(OUTPUT_HEAD,), (PROPOSAL_HEAD,)]


def test_screens_skip_non_screenable_fp8_output_head_and_keep_proposal(tmp_path) -> None:
    model, recipe, head = _model(tmp_path, proposal=True)
    recipe.assign("text/output_head", format="fp8_e4m3fn_row_bf16", method=fp8_row_maxabs)
    added = add_screen_heads(recipe)
    assert added == (PROPOSAL_HEAD,)
    assert OUTPUT_HEAD not in model.parameters and PROPOSAL_HEAD in model.parameters
    prepared = recipe.prepare(device="cpu")
    assert [job.parameters for job in prepared.weights[-1:]] == [(PROPOSAL_HEAD,)]
    ids = model.parameters["proposal/token_ids"].source.values().tolist()
    assert torch.equal(model.parameters[PROPOSAL_HEAD].source.values().reshape(PROPOSAL_ROWS, HIDDEN), head[ids])
    with pytest.raises(ValueError, match="already configured"):
        add_screen_heads(recipe)


def test_screens_skip_nvfp4_rg16_output_head_and_keep_proposal(tmp_path) -> None:
    model, recipe, _ = _model(tmp_path, proposal=True)
    recipe.assign(
        "text/output_head",
        format="nvfp4_mul",
        layout="nvfp4_rg16_v1",
        method=import_encoded,
    )
    added = add_screen_heads(recipe)
    assert added == (PROPOSAL_HEAD,)
    assert OUTPUT_HEAD not in model.parameters and PROPOSAL_HEAD in model.parameters


def test_screens_reject_when_no_head_is_screenable(tmp_path) -> None:
    _, recipe, _ = _model(tmp_path, proposal=False)
    recipe.assign("text/output_head", format="fp8_e4m3fn_row_bf16", method=fp8_row_maxabs)
    with pytest.raises(ValueError, match="screenable"):
        add_screen_heads(recipe)


def test_screens_skip_non_q4_proposal_head_and_keep_output_head(tmp_path) -> None:
    model, recipe, _ = _model(tmp_path, proposal=True)
    recipe.assign("proposal/head", format="q8_g32_fp16", method="grouped_absmax")
    added = add_screen_heads(recipe)
    assert added == (OUTPUT_HEAD,)
    assert OUTPUT_HEAD in model.parameters and PROPOSAL_HEAD not in model.parameters
    prepared = recipe.prepare(device="cpu")
    assert [job.parameters for job in prepared.weights[-1:]] == [(OUTPUT_HEAD,)]


def test_screens_follow_own_head_sources_without_cross_head_drift(tmp_path) -> None:
    model, recipe, head = _model(tmp_path, proposal=True)
    alt = torch.full((VOCAB, HIDDEN), 0.25, dtype=torch.bfloat16)
    recipe.assign("text/output_head", source=array_source(alt, "alt_head"))
    added = add_screen_heads(recipe)
    assert added == (OUTPUT_HEAD, PROPOSAL_HEAD)
    assert torch.equal(model.parameters[OUTPUT_HEAD].source.values().reshape(VOCAB, HIDDEN), alt)
    # proposal/head keeps its original weights when only text/output_head's source is overridden.
    ids = model.parameters["proposal/token_ids"].source.values().tolist()
    assert torch.equal(model.parameters[PROPOSAL_HEAD].source.values().reshape(PROPOSAL_ROWS, HIDDEN), head[ids])


def test_reconcile_preserves_screen_override_and_keeps_screens_last(tmp_path) -> None:
    model, recipe, _ = _model(tmp_path, proposal=True)
    assert add_screen_heads(recipe, allow_empty=True) == (OUTPUT_HEAD, PROPOSAL_HEAD)
    recipe.assign("screen/*", method=grouped_mse)
    extra = torch.ones(HIDDEN, dtype=torch.bfloat16)
    model.add(Parameter("text/extra_norm", (HIDDEN,), array_source(extra, "extra")))
    recipe.add_parameter("text/extra_norm")
    kept = reconcile_screen_heads(recipe)
    assert kept == (OUTPUT_HEAD, PROPOSAL_HEAD)
    prepared = recipe.prepare(device="cpu")
    assert [job.parameters for job in prepared.weights[-2:]] == [(OUTPUT_HEAD,), (PROPOSAL_HEAD,)]
    assert [job.method_name for job in prepared.weights[-2:]] == ["grouped_mse", "grouped_mse"]
    assert describe_screen_heads(recipe, kept) == {
        "format": "q2_g64_fp16",
        "method": "grouped_mse",
        "heads": [OUTPUT_HEAD, PROPOSAL_HEAD],
    }


def test_reconcile_drops_unscreenable_output_head_and_updates_source(tmp_path) -> None:
    model, recipe, _ = _model(tmp_path, proposal=True)
    assert add_screen_heads(recipe, allow_empty=True) == (OUTPUT_HEAD, PROPOSAL_HEAD)
    alt = torch.full((VOCAB, HIDDEN), -0.5, dtype=torch.bfloat16)
    alt_prop = torch.full((PROPOSAL_ROWS, HIDDEN), 0.75, dtype=torch.bfloat16)
    recipe.assign("text/output_head", format="fp8_e4m3fn_row_bf16", method=fp8_row_maxabs, source=array_source(alt, "alt"))
    recipe.assign("proposal/head", source=array_source(alt_prop, "alt_prop"))
    kept = reconcile_screen_heads(recipe)
    assert kept == (PROPOSAL_HEAD,)
    assert OUTPUT_HEAD not in model.parameters and OUTPUT_HEAD not in recipe.selections
    prepared = recipe.prepare(device="cpu")
    assert [job.parameters for job in prepared.weights[-1:]] == [(PROPOSAL_HEAD,)]
    assert torch.equal(model.parameters[PROPOSAL_HEAD].source.values().reshape(PROPOSAL_ROWS, HIDDEN), alt_prop)

    _, recipe_no_prop, _ = _model(tmp_path, proposal=False)
    add_screen_heads(recipe_no_prop, allow_empty=True)
    recipe_no_prop.assign("text/output_head", format="fp8_e4m3fn_row_bf16", method=fp8_row_maxabs)
    with pytest.raises(ValueError, match="screenable"):
        reconcile_screen_heads(recipe_no_prop)


def test_screens_resolve_shared_alias_format(tmp_path) -> None:
    model, recipe, head = _model(tmp_path, proposal=True)
    model.add(Parameter("text/shared_head", (VOCAB, HIDDEN), array_source(head, "shared"), inputs=("text/final_hidden",)))
    recipe.add_parameter("text/shared_head")
    recipe.share("text/output_head", "text/shared_head")
    recipe.assign("text/shared_head", format="fp8_e4m3fn_row_bf16", method=fp8_row_maxabs)
    added = add_screen_heads(recipe)
    assert added == (PROPOSAL_HEAD,)
    assert OUTPUT_HEAD not in model.parameters

    model_bf16, recipe_bf16, head_bf16 = _model(tmp_path, proposal=False)
    model_bf16.add(
        Parameter("text/shared_head", (VOCAB, HIDDEN), array_source(head_bf16, "shared"), inputs=("text/final_hidden",))
    )
    recipe_bf16.add_parameter("text/shared_head")
    recipe_bf16.share("text/output_head", "text/shared_head")
    assert add_screen_heads(recipe_bf16) == (OUTPUT_HEAD,)


def test_screens_reject_multi_part_split_output_head(tmp_path) -> None:
    model, recipe, _ = _model(tmp_path, proposal=True)
    recipe.assign("text/output_head", rows=(0, 16), format="bf16", method="cast_direct")
    added = add_screen_heads(recipe)
    assert added == (PROPOSAL_HEAD,)
    assert OUTPUT_HEAD not in model.parameters


def test_screens_enforce_hidden_dim_and_row_alignment(tmp_path) -> None:
    # Proposal rows not divisible by 16 is skipped while aligned LM head keeps its screen.
    model, recipe, _ = _model(tmp_path, proposal=False)
    ranking = tmp_path / "ranking_unaligned.i64"
    np.arange(VOCAB - 1, -1, -1, dtype="<i8").reshape(1, VOCAB).tofile(ranking)
    add_proposal(recipe, ranking=ranking, rows=12)
    assert add_screen_heads(recipe) == (OUTPUT_HEAD,)
    assert PROPOSAL_HEAD not in model.parameters

    # Unsupported hidden dimension rejects --screen-heads when neither head qualifies.
    small_head = torch.ones((VOCAB, 128), dtype=torch.bfloat16)
    small_model = Model(
        {"text": {"config": {"architectures": ["Qwen4ExpForCausalLM"], "vocab_size": VOCAB}}},
        token_count=VOCAB,
        special_token_ids=(),
    )
    small_model.add(Parameter("text/output_head", (VOCAB, 128), array_source(small_head, "small")))
    with pytest.raises(ValueError, match="screenable"):
        add_screen_heads(Recipe(small_model))

    # Non-multiple-of-16 vocab_size is also rejected.
    unaligned_head = torch.ones((24, HIDDEN), dtype=torch.bfloat16)
    unaligned_model = Model(
        {"text": {"config": {"architectures": ["Qwen4ExpForCausalLM"], "vocab_size": 24}}},
        token_count=24,
        special_token_ids=(),
    )
    unaligned_model.add(Parameter("text/output_head", (24, HIDDEN), array_source(unaligned_head, "unaligned")))
    with pytest.raises(ValueError, match="screenable"):
        add_screen_heads(Recipe(unaligned_model))


def test_reconcile_handles_resized_proposal_head(tmp_path) -> None:
    model, recipe, head = _model(tmp_path, proposal=True)
    assert add_screen_heads(recipe, allow_empty=True) == (OUTPUT_HEAD, PROPOSAL_HEAD)
    recipe.assign("screen/*", method=grouped_mse)
    for name in ("proposal/head", "proposal/token_ids"):
        model.parameters.pop(name, None)
        recipe.selections.pop(name, None)
    ranking_32 = tmp_path / "ranking32.i64"
    np.arange(VOCAB, dtype="<i8").reshape(1, VOCAB).tofile(ranking_32)
    add_proposal(recipe, ranking=ranking_32, rows=32)

    kept = reconcile_screen_heads(recipe)
    assert kept == (OUTPUT_HEAD, PROPOSAL_HEAD)
    assert model.parameters[PROPOSAL_HEAD].shape == (32, HIDDEN)
    prepared = recipe.prepare(device="cpu")
    screens = prepared.weights[-2:]
    assert [job.parameters for job in screens] == [(OUTPUT_HEAD,), (PROPOSAL_HEAD,)]
    assert screens[1].spec.shape == (32, HIDDEN)
    assert screens[1].method_name == "grouped_mse"
    new_ids = model.parameters["proposal/token_ids"].source.values().tolist()
    assert torch.equal(model.parameters[PROPOSAL_HEAD].source.values().reshape(32, HIDDEN), head[new_ids])
