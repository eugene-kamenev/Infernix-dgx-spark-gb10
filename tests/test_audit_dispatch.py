"""The artifact audit must read NVFP4 dispatch coverage from the build, never
from a copy of it. A hand-maintained shape list drifted to 15 known shapes
against 42 registered and reported compiled kernels as `NO DISPATCH`.

Deliberately stdlib-only: plain asserts, no pytest import, so these run under
pytest in CI and under a bare interpreter on a box whose venv lacks it."""

from __future__ import annotations

from pathlib import Path

from tools.flash_next import audit_artifact

REPO = Path(__file__).resolve().parents[1]
DISPATCH_CPP = REPO / "src" / "ops" / "linear" / "nvfp4" / "nvfp4_dispatch.cpp"
SHAPES_H = REPO / "src" / "ops" / "linear" / "nvfp4" / "nvfp4_shapes.h"

# Shapes the shipped Qwen3.8-Flash-Next FastQ-RHT16 artifact needs a kernel for:
# the shared-expert projection and the expert down projection.
SHIPPED_ARTIFACT_SHAPES = [(1280, 2560), (2560, 640)]


def test_dispatch_table_is_readable_at_all():
    """Silence here means the tool lost sight of the build it audits."""
    assert DISPATCH_CPP.exists(), f"missing {DISPATCH_CPP}"
    shapes = audit_artifact._nvfp4_dispatch_shapes()
    assert shapes, "parsed zero dispatch shapes: the regex and the table disagree"


def test_shipped_artifact_shapes_have_dispatch():
    """The flags this audit used to raise were false; keep them false."""
    shapes = audit_artifact._nvfp4_dispatch_shapes()
    assert shapes is not None
    missing = [s for s in SHIPPED_ARTIFACT_SHAPES if s not in shapes]
    assert not missing, f"no NVFP4 dispatch kernel registered for {missing}"


def test_every_parsed_shape_is_a_registered_descriptor():
    """A dispatch entry naming no shape descriptor would parse fine and route
    nowhere, which is exactly the class of drift this audit exists to catch."""
    shapes = audit_artifact._nvfp4_dispatch_shapes()
    assert shapes is not None
    header = SHAPES_H.read_text()
    unregistered = [
        f"kNvfp4N{n}K{k}" for n, k in shapes if f"kNvfp4N{n}K{k}" not in header
    ]
    assert not unregistered, f"dispatched but not declared: {unregistered}"


def test_unreadable_dispatch_table_is_unknown_not_empty(monkeypatch, tmp_path):
    """The regression this file exists for.

    Returning an empty set here is not a benign fallback: `uncovered` becomes
    every nvfp4 shape in the artifact, and the audit starts reporting a defect
    in every artifact it is pointed at. Unknown has to stay unknown.
    """
    monkeypatch.setattr(
        audit_artifact, "_NVFP4_DISPATCH_CPP", tmp_path / "absent_dispatch.cpp")
    assert audit_artifact._nvfp4_dispatch_shapes() is None, (
        "an unreadable dispatch table must be unknown, not an empty set: empty "
        "would flag every nvfp4 shape in every artifact audited")


def test_unparsable_dispatch_table_is_unknown_not_empty(monkeypatch, tmp_path):
    """A table we can read but cannot parse is also unknown, not zero shapes."""
    stub = tmp_path / "nvfp4_dispatch.cpp"
    stub.write_text("static const Shape* kTable[] = {nullptr};\n")
    monkeypatch.setattr(audit_artifact, "_NVFP4_DISPATCH_CPP", stub)
    assert audit_artifact._nvfp4_dispatch_shapes() is None, (
        "a table that parses to zero shapes is unknown, not a build with no "
        "registered kernels")


def test_module_level_set_matches_the_function():
    """The audit consults the module-level set; if it were captured from a
    different code path than the function tests, the tests would be decorative."""
    assert audit_artifact._NVFP4_DISPATCH == audit_artifact._nvfp4_dispatch_shapes()
