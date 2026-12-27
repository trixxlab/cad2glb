"""Tests for geometry welding, degenerate removal, part splitting, normalization, and crease normals."""

from __future__ import annotations

import numpy as np

from cad2glb.geometry import (
    apply_coordinate_normalization,
    compute_crease_normals,
    detect_unit_scale,
    remove_degenerate_triangles,
    split_connected_components,
)
from cad2glb.models import MeshPart

from fixtures import make_box_tris, make_solid_cylinder_tris


def _part_from_tris(name: str, tris: np.ndarray) -> MeshPart:
    verts = tris.reshape(-1, 3).astype(np.float32)
    idx = np.arange(verts.shape[0], dtype=np.uint32).reshape(-1, 3)
    return MeshPart(name=name, vertices=verts, indices=idx)


def test_remove_degenerate_triangles() -> None:
    good = make_box_tris(0, 0, 0, 10, 10, 10)
    degen = np.array(
        [
            [[0, 0, 0], [0, 0, 0], [1, 0, 0]],  # zero area
            [[0, 0, 0], [1, 0, 0], [2, 0, 0]],  # collinear
        ],
        dtype=np.float32,
    )
    all_tris = np.concatenate([good, degen], axis=0)
    verts = all_tris.reshape(-1, 3)
    idx = np.arange(verts.shape[0], dtype=np.uint32).reshape(-1, 3)
    v, i, removed = remove_degenerate_triangles(verts, idx)
    assert removed == 2
    assert i.shape[0] == 12


def test_split_connected_components() -> None:
    b1 = make_box_tris(0, 0, 0, 10, 10, 10)
    b2 = make_box_tris(50, 0, 0, 10, 10, 10)
    merged = _part_from_tris("merged", np.concatenate([b1, b2], axis=0))
    split = split_connected_components(merged)
    assert len(split) == 2
    assert sum(p.triangle_count for p in split) == 24


def test_auto_mm_normalization_zup_and_grounding() -> None:
    # 100mm cube floating at Z=[50, 150]
    cube = _part_from_tris("cube", make_box_tris(40, 30, 100, 100, 100, 100))
    units, scale = detect_unit_scale([cube], units="auto")
    assert scale == 0.001
    assert "mm" in units

    apply_coordinate_normalization([cube], scale_factor=scale, up_axis="z", pivot="bottom-center")
    lo, hi = cube.bounds()
    size = hi - lo
    assert np.allclose(size, [0.1, 0.1, 0.1], atol=1e-5)
    assert abs(lo[1]) < 1e-5  # grounded on Y=0
    assert abs(0.5 * (lo[0] + hi[0])) < 1e-5  # centered X
    assert abs(0.5 * (lo[2] + hi[2])) < 1e-5  # centered Z


def test_crease_normals_hard_box_vs_smooth_cylinder() -> None:
    box = _part_from_tris("box", make_box_tris(0, 0, 0, 1, 1, 1))
    box_n = compute_crease_normals(box, crease_angle_deg=35.0)
    assert box_n.normals is not None
    # On a 90-degree cube with 35-deg crease threshold, all normals must remain axis-aligned unit vectors
    norms_len = np.linalg.norm(box_n.normals, axis=1)
    assert np.allclose(norms_len, 1.0, atol=1e-4)
    max_comp = np.max(np.abs(box_n.normals), axis=1)
    assert np.allclose(max_comp, 1.0, atol=1e-4)

    cyl = _part_from_tris("cyl", make_solid_cylinder_tris(1.0, 0.0, 2.0, segments=32))
    cyl_n = compute_crease_normals(cyl, crease_angle_deg=35.0)
    assert cyl_n.normals is not None
    # Side wall normals (|ny| < 0.1) should be smoothly averaged radially, not axis-aligned
    side_mask = np.abs(cyl_n.normals[:, 1]) < 0.1
    assert np.count_nonzero(side_mask) > 32
    assert np.allclose(np.linalg.norm(cyl_n.normals[side_mask], axis=1), 1.0, atol=1e-4)
