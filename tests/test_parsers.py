"""Tests for STL (binary, ASCII, solid-header binary) and 3MF parsers."""

from __future__ import annotations

from pathlib import Path

import pytest

from cad2glb.parsers import load_cad_file, load_stl

from fixtures import (
    generate_modular_crate_3mf,
    make_box_tris,
    write_binary_stl,
)


def test_binary_stl_with_solid_prefix_header(tmp_path: Path) -> None:
    """Binary STLs starting with 'solid ' must still be detected as binary."""
    p = tmp_path / "tricky.stl"
    tris = make_box_tris(0, 0, 0, 100, 100, 100)
    write_binary_stl(p, tris, header_text="solid binary_mesh_trap")
    parts = load_stl(p)
    assert len(parts) == 1
    assert parts[0].triangle_count == 12
    assert parts[0].vertex_count == 36


def test_ascii_stl_multi_solid(tmp_path: Path) -> None:
    ascii_stl = """solid part_a
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 10 0 0
      vertex 0 10 0
    endloop
  endfacet
endsolid part_a
solid part_b
  facet normal 0 0 1
    outer loop
      vertex 20 0 0
      vertex 30 0 0
      vertex 20 10 0
    endloop
  endfacet
endsolid part_b
"""
    p = tmp_path / "multi.stl"
    p.write_text(ascii_stl, encoding="utf-8")
    parts = load_stl(p)
    assert len(parts) == 2
    assert [pt.name for pt in parts] == ["part_a", "part_b"]
    assert all(pt.triangle_count == 1 for pt in parts)


def test_3mf_multi_object_and_colors(tmp_path: Path) -> None:
    p = tmp_path / "crate.3mf"
    generate_modular_crate_3mf(p)
    fmt, parts = load_cad_file(p)
    assert fmt == "3mf"
    assert len(parts) == 3
    names = [pt.name for pt in parts]
    assert names == ["crate_body", "crate_lid", "crate_latch"]
    # Verify distinct colors parsed from <basematerials>
    colors = {pt.material.base_color for pt in parts}
    assert len(colors) == 3


def test_unsupported_format_raises(tmp_path: Path) -> None:
    p = tmp_path / "mesh.obj"
    p.write_text("v 0 0 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported CAD format"):
        load_cad_file(p)
