"""Full end-to-end STL/3MF -> GLB write -> GLB binary re-import verification tests."""

from __future__ import annotations

from pathlib import Path

from cad2glb import ConversionOptions, EngineTarget, Severity, check_glb, convert_file

from fixtures import (
    generate_mechanical_bracket_stl,
    generate_modular_crate_3mf,
    generate_pen_cup_stl,
)


def test_pen_cup_stl_splits_parts_and_passes_godot_preflight(tmp_path: Path) -> None:
    src = tmp_path / "pen_cup.stl"
    dst = tmp_path / "pen_cup.glb"
    generate_pen_cup_stl(src)

    report = convert_file(src, dst, ConversionOptions(target=EngineTarget.GODOT))
    assert dst.exists()
    assert len(report.parts) == 2  # outer body + separate collar ring!
    assert report.scale_factor == 0.001
    assert report.reimport_check is not None
    assert report.reimport_check.status == Severity.PASS
    assert report.reimport_check.has_uvs is True
    assert report.reimport_check.has_normals is True
    assert abs(report.reimport_check.bbox_min[1]) < 1e-4  # grounded on Y=0


def test_mechanical_bracket_passes_threejs_preflight(tmp_path: Path) -> None:
    src = tmp_path / "bracket.stl"
    dst = tmp_path / "bracket.glb"
    generate_mechanical_bracket_stl(src)

    report = convert_file(src, dst, ConversionOptions(target=EngineTarget.THREEJS))
    assert report.reimport_check is not None
    assert report.reimport_check.status == Severity.PASS
    # Verify standalone check matches
    standalone = check_glb(dst, target=EngineTarget.THREEJS)
    assert standalone.status == Severity.PASS
    assert standalone.triangle_count == report.output_triangles


def test_modular_crate_3mf_preserves_three_colors_and_passes_unity(tmp_path: Path) -> None:
    src = tmp_path / "crate.3mf"
    dst = tmp_path / "crate.glb"
    generate_modular_crate_3mf(src)

    report = convert_file(src, dst, ConversionOptions(target=EngineTarget.UNITY))
    assert len(report.parts) == 3
    hexes = {p.base_color_hex for p in report.parts}
    assert hexes == {"#2F4858", "#F26419", "#33B5E5"}
    assert report.reimport_check is not None
    assert report.reimport_check.status == Severity.PASS
