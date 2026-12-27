"""Tests for automatic UV unwrapping modes and SVG preview."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cad2glb.geometry import compute_crease_normals
from cad2glb.models import MeshPart
from cad2glb.uvs import export_uv_svg, unwrap_uvs

from fixtures import make_box_tris, make_solid_cylinder_tris


def _make_part(tris: np.ndarray) -> MeshPart:
    v = tris.reshape(-1, 3).astype(np.float32)
    idx = np.arange(v.shape[0], dtype=np.uint32).reshape(-1, 3)
    return compute_crease_normals(MeshPart(name="mesh", vertices=v, indices=idx))


@pytest.mark.parametrize("mode", ["box", "planar", "cylindrical"])
def test_uv_modes_valid_range_and_finite(mode: str) -> None:
    part = _make_part(make_solid_cylinder_tris(0.5, 0.0, 1.0, segments=24))
    out = unwrap_uvs(part, mode=mode)
    assert out.uvs is not None
    assert out.uvs.shape == (out.vertex_count, 2)
    assert np.isfinite(out.uvs).all()
    assert float(out.uvs.min()) >= 0.0
    assert float(out.uvs.max()) <= 1.0


def test_box_uv_atlas_svg_export(tmp_path: Path) -> None:
    part = unwrap_uvs(_make_part(make_box_tris(0, 0, 0, 1, 2, 1)), mode="box")
    svg_path = tmp_path / "uv.svg"
    export_uv_svg([part], svg_path)
    text = svg_path.read_text(encoding="utf-8")
    assert text.startswith("<svg")
    assert "<path " in text
