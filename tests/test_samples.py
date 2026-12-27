"""Regression tests for bundled samples and conversion edge cases."""

from __future__ import annotations

import warnings
import zipfile
from pathlib import Path

import numpy as np
import pytest

from cad2glb import ConversionOptions, EngineTarget, Severity, batch_convert, convert_file
from cad2glb.geometry import remove_degenerate_triangles
from cad2glb.parsers import load_3mf

from fixtures import generate_all, generate_modular_crate_3mf, generate_pen_cup_stl


def _write_3mf(path: Path, unit: str, size: float, component: bool = False) -> None:
    transform = "1 0 0 0 1 0 0 0 1 2 0 0"
    s = size
    extra = ""
    build = f'<item objectid="1" transform="{transform}"/>'
    if component:
        extra = (
            '<object id="2" name="assembly"><components>'
            f'<component objectid="1" transform="{transform}"/>'
            "</components></object>"
        )
        build = '<item objectid="2"/>'
    xml = (
        f'<model unit="{unit}" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        '<resources><object id="1" name="tetra"><mesh><vertices>'
        f'<vertex x="0" y="0" z="0"/><vertex x="{s}" y="0" z="0"/>'
        f'<vertex x="0" y="{s}" z="0"/><vertex x="0" y="0" z="{s}"/>'
        '</vertices><triangles><triangle v1="0" v2="2" v3="1"/>'
        '<triangle v1="0" v2="1" v3="3"/><triangle v1="0" v2="3" v3="2"/>'
        '<triangle v1="1" v2="2" v3="3"/></triangles></mesh></object>'
        f"{extra}</resources><build>{build}</build></model>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("3D/3dmodel.model", xml)


@pytest.mark.parametrize(
    ("unit", "meters"),
    [
        ("micron", 0.000001),
        ("millimeter", 0.001),
        ("centimeter", 0.01),
        ("inch", 0.0254),
        ("foot", 0.3048),
        ("meter", 1.0),
    ],
)
@pytest.mark.parametrize("component", [False, True])
def test_3mf_declared_units_and_transforms(
    tmp_path: Path, unit: str, meters: float, component: bool
) -> None:
    src = tmp_path / "small.3mf"
    size = 0.01 / meters
    _write_3mf(src, unit, size, component)
    report = convert_file(src, tmp_path / "small.glb", ConversionOptions(pivot="origin"))
    assert report.detected_units == "mm (3mf)"
    assert report.reimport_check is not None
    assert np.allclose(report.size_m, [0.01, 0.01, 0.01], atol=1e-5)
    assert report.reimport_check.bbox_min[0] == pytest.approx(2 * meters, abs=1e-5)


def test_3mf_unknown_unit_rejected(tmp_path: Path) -> None:
    src = tmp_path / "bad.3mf"
    _write_3mf(src, "furlong", 10)
    with pytest.raises(ValueError, match="Unsupported 3MF unit"):
        load_3mf(src)


def test_generated_samples_are_deterministic_and_match_bundle(tmp_path: Path) -> None:
    first = generate_all(tmp_path / "first")
    second = generate_all(tmp_path / "second")
    bundle = Path(__file__).resolve().parents[1] / "samples" / "out"
    for a, b in zip(first, second, strict=True):
        assert a.read_bytes() == b.read_bytes()
        assert a.read_bytes() == (bundle / a.name).read_bytes()


@pytest.mark.parametrize("target", [EngineTarget.GODOT, EngineTarget.THREEJS, EngineTarget.WEBGPU])
def test_all_samples_pass_target_preflight(tmp_path: Path, target: EngineTarget) -> None:
    bundle = Path(__file__).resolve().parents[1] / "samples" / "out"
    reports = batch_convert(bundle, tmp_path, ConversionOptions(target=target))
    assert len(reports) == 4
    for report in reports:
        assert report.input_triangles == report.output_triangles
        assert report.reimport_check is not None
        assert report.reimport_check.status == Severity.PASS


def test_batch_collision_does_not_overwrite(tmp_path: Path) -> None:
    source = tmp_path / "in"
    generate_pen_cup_stl(source / "part.stl")
    generate_modular_crate_3mf(source / "part.3mf")
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="Batch output collision"):
        batch_convert(source, output)
    assert not output.exists()


def test_conversion_rejects_non_glb_output(tmp_path: Path) -> None:
    src = tmp_path / "cup.stl"
    generate_pen_cup_stl(src)
    original = src.read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        convert_file(src, src)
    with pytest.raises(ValueError, match=".glb"):
        convert_file(src, tmp_path / "other.obj")
    assert src.read_bytes() == original


def test_nonfinite_triangles_removed_without_warnings() -> None:
    vertices = np.array(
        [[0, 0, 0], [10, 0, 0], [0, 10, 0], [np.nan, 0, 0], [np.inf, 1, 0]],
        dtype=np.float32,
    )
    indices = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]], dtype=np.uint32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, kept, removed = remove_degenerate_triangles(vertices, indices)
    assert removed == 2
    assert len(kept) == 1
