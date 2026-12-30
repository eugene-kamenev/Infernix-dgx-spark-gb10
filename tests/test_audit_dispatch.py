"""The artifact audit must derive NVFP4 dispatch coverage live from the runtime
dispatch source (`src/ops/linear/nvfp4/nvfp4_dispatch.cpp`), never from a
hand-maintained copy.

Genuinely stdlib-only (`unittest`, `unittest.mock`, `tempfile`) so it runs both
via `python -m pytest` (registered in `pytest.ini`) and directly under a bare
Python interpreter without `pytest`.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.artifact.layouts import block_scale_geometry  # noqa: E402
from tools.artifact.schema import TensorSpec  # noqa: E402
from tools.artifact.writer import ArtifactWriter  # noqa: E402
from tools.flash_next import audit_artifact  # noqa: E402

DISPATCH_CPP = REPO / "src" / "ops" / "linear" / "nvfp4" / "nvfp4_dispatch.cpp"
SHAPES_H = REPO / "src" / "ops" / "linear" / "nvfp4" / "nvfp4_shapes.h"

# Shared-expert projections of the shipped Qwen3.8-Flash-Next FastQ-RHT16
# artifact: packed shared gate+up (1280x2560) and shared down (2560x640).
SHIPPED_SHARED_EXPERT_SHAPES = [(1280, 2560), (2560, 640)]


def _write_nvfp4_artifact(path: Path, shapes: dict[str, tuple[int, int]]) -> Path:
    """Create a minimal valid v3 artifact containing zero-filled NVFP4 weights."""
    specs: list[TensorSpec] = []
    bindings: dict[str, dict[str, str]] = {}
    geometries: dict[str, int] = {}
    for idx, (binding_name, shape) in enumerate(shapes.items()):
        oid = f"weight/{idx:06d}"
        geom = block_scale_geometry("nvfp4", shape)
        specs.append(TensorSpec(oid, shape, "nvfp4", "block_scale_k16_m128x4_v1"))
        bindings[binding_name] = {"object": oid}
        geometries[oid] = geom.payload_bytes
    with ArtifactWriter(
        path,
        specs,
        components={"text": {"config": {}, "resources": {}}},
        bindings=bindings,
    ) as writer:
        for oid, nbytes in geometries.items():
            writer.write_zeros(oid, 0, nbytes)
    return path


class TestNvfp4DispatchParser(unittest.TestCase):
    def test_dispatch_table_matches_shapes_header_bidirectionally(self) -> None:
        self.assertTrue(DISPATCH_CPP.exists(), f"missing {DISPATCH_CPP}")
        self.assertTrue(SHAPES_H.exists(), f"missing {SHAPES_H}")
        dispatched = audit_artifact._nvfp4_dispatch_shapes()
        self.assertIsNotNone(dispatched)
        assert dispatched is not None
        self.assertTrue(dispatched)

        header = audit_artifact._strip_cpp_comments(
            SHAPES_H.read_text(encoding="utf-8")
        )
        declared = {
            (int(n), int(k))
            for n, k in re.findall(
                r"\bextern\s+const\s+Nvfp4LinearShape\s+kNvfp4N(\d+)K(\d+)\s*;",
                header,
            )
        }
        self.assertEqual(
            dispatched,
            declared,
            f"dispatch/header drift: only in dispatch={sorted(dispatched - declared)}, "
            f"only in header={sorted(declared - dispatched)}",
        )

    def test_shipped_shared_expert_shapes_have_dispatch(self) -> None:
        shapes = audit_artifact._nvfp4_dispatch_shapes()
        self.assertIsNotNone(shapes)
        assert shapes is not None
        missing = [s for s in SHIPPED_SHARED_EXPERT_SHAPES if s not in shapes]
        self.assertEqual(missing, [], f"no NVFP4 dispatch kernel registered for {missing}")

    def test_parser_ignores_comments_and_other_references(self) -> None:
        source = """
        // Mentioned in comment: &kNvfp4N9999K2560
        /* Block comment: &kNvfp4N8888K2560 */
        const std::array kShapes{
            &kNvfp4N1280K2560,
            // &kNvfp4N7777K2560,
            /* &kNvfp4N6666K2560, */
            &kNvfp4N2560K640,
        };
        const auto* other = &kNvfp4N5555K2560;
        """
        parsed = audit_artifact._parse_nvfp4_dispatch_shapes(source)
        self.assertEqual(parsed, {(1280, 2560), (2560, 640)})

    def test_unreadable_dispatch_table_is_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            absent = Path(tmp) / "absent_dispatch.cpp"
            with mock.patch.object(audit_artifact, "_NVFP4_DISPATCH_CPP", absent):
                self.assertIsNone(audit_artifact._nvfp4_dispatch_shapes())

    def test_unparsable_or_ambiguous_dispatch_table_raises(self) -> None:
        bad_sources = [
            "static const Shape* kTable[] = {nullptr};\n",
            "const std::array kShapes{};\n",
            "const std::array kShapes{&kNvfp4N1280K2560, nullptr};\n",
            "const std::array kShapes{&kNvfp4N1280K2560, CUSTOM_SHAPE};\n",
            "const std::array kShapes{\n#ifdef ENABLE_EXTRA\n&kNvfp4N1280K2560,\n#endif\n};\n",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "nvfp4_dispatch.cpp"
            for src in bad_sources:
                stub.write_text(src, encoding="utf-8")
                with mock.patch.object(audit_artifact, "_NVFP4_DISPATCH_CPP", stub):
                    with self.assertRaises(ValueError, msg=f"accepted malformed table: {src!r}"):
                        audit_artifact._nvfp4_dispatch_shapes()


class TestAuditDispatchEndToEnd(unittest.TestCase):
    def _run_main(self, argv: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = audit_artifact.main(argv)
        return rc, buf.getvalue()

    def test_covered_artifact_passes_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifact = _write_nvfp4_artifact(
                Path(tmp) / "covered.infernix",
                {"text/layers/0/gdn/a": (128, 2560)},
            )
            report = audit_artifact.audit(artifact, None, None)
            self.assertEqual(report["nvfp4_dispatch_check"], "passed")
            self.assertEqual(report["nvfp4_shapes_without_dispatch"], [])
            self.assertEqual(report["problems"], [])
            self.assertEqual(report["notes"], [])

            rc, out = self._run_main(["--artifact", str(artifact)])
            self.assertEqual(rc, 0)
            self.assertIn("128x2560       dispatch OK", out)
            self.assertIn("OK: structure, formats and dispatch coverage consistent", out)

    def test_uncovered_artifact_fails_with_failed_status_and_no_vacuous_show_classes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifact = _write_nvfp4_artifact(
                Path(tmp) / "uncovered.infernix",
                {"text/layers/0/gdn/custom": (128, 128)},
            )
            report = audit_artifact.audit(artifact, None, None)
            self.assertEqual(report["nvfp4_dispatch_check"], "failed")
            self.assertEqual(report["nvfp4_shapes_without_dispatch"], ["128x128"])
            self.assertEqual(len(report["problems"]), 1)
            self.assertIn("128x128", report["problems"][0])

            rc, out = self._run_main(["--artifact", str(artifact), "--show-classes"])
            self.assertEqual(rc, 1)
            self.assertIn("128x128        ** NO DISPATCH **", out)
            self.assertIn("PROBLEMS:", out)
            # Without --recipe/--model, dense_class_shapes is empty; --show-classes
            # must not vacuously report `dispatch OK`.
            self.assertNotIn("dispatch OK", out)
            self.assertIn("shape unknown", out)

    def test_unreadable_dispatch_source_reports_unavailable_and_prints_notes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            artifact = _write_nvfp4_artifact(
                tmp_path / "model.infernix",
                {"text/layers/0/gdn/a": (128, 2560)},
            )
            absent = tmp_path / "missing_nvfp4_dispatch.cpp"
            with mock.patch.object(audit_artifact, "_NVFP4_DISPATCH_CPP", absent):
                report = audit_artifact.audit(artifact, None, None)
                self.assertEqual(report["nvfp4_dispatch_check"], "unavailable")
                self.assertIsNone(report["nvfp4_shapes_without_dispatch"])
                self.assertEqual(report["problems"], [])
                self.assertEqual(len(report["notes"]), 1)
                self.assertIn("could not read", report["notes"][0])

                rc, out = self._run_main(["--artifact", str(artifact), "--show-classes"])
                self.assertEqual(rc, 0)
                self.assertIn("128x2560       dispatch unknown", out)
                self.assertIn("NOTES:", out)
                self.assertIn("could not read", out)
                self.assertIn("NVFP4 dispatch coverage not checked", out)
                self.assertNotIn("dispatch coverage consistent", out)

    def test_unparsable_dispatch_source_fails_loudly_not_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            artifact = _write_nvfp4_artifact(
                tmp_path / "model.infernix",
                {"text/layers/0/gdn/a": (128, 2560)},
            )
            broken = tmp_path / "nvfp4_dispatch.cpp"
            broken.write_text("static const Shape* kTable[] = {nullptr};\n", encoding="utf-8")
            with mock.patch.object(audit_artifact, "_NVFP4_DISPATCH_CPP", broken):
                report = audit_artifact.audit(artifact, None, None)
                self.assertEqual(report["nvfp4_dispatch_check"], "error")
                self.assertIsNone(report["nvfp4_shapes_without_dispatch"])
                self.assertEqual(len(report["problems"]), 1)
                self.assertIn("parse error", report["problems"][0])
                self.assertEqual(report["notes"], [])

                rc, out = self._run_main(["--artifact", str(artifact)])
                self.assertEqual(rc, 1)
                self.assertIn("128x2560       dispatch unknown", out)
                self.assertIn("PROBLEMS:", out)
                self.assertIn("parse error", out)


if __name__ == "__main__":
    unittest.main()
