"""Tests for GLB re-import preflight catching broken exports (scale, negative scale, missing UVs, pivot)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from cad2glb import EngineTarget, Severity, check_glb
from cad2glb.glb_checker import parse_glb
from cad2glb.glb_writer import write_glb
from cad2glb.models import MeshPart

from fixtures import make_box_tris


def _write_custom_glb(path: Path, doc: dict, bin_bytes: bytes) -> None:
    j = bytearray(json.dumps(doc, separators=(",", ":")).encode("utf-8"))
    while len(j) % 4:
        j.append(0x20)
    b = bytearray(bin_bytes)
    while len(b) % 4:
        b.append(0x00)
    total = 12 + 8 + len(j) + 8 + len(b)
    with path.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(j), 0x4E4F534A))
        f.write(j)
        f.write(struct.pack("<II", len(b), 0x004E4942))
        f.write(b)


def test_checker_catches_missing_uvs_and_normals_and_mm_scale(tmp_path: Path) -> None:
    # Unscaled 100mm cube (arrives as 100m!) with NO normals and NO UVs
    tris = make_box_tris(0, 0, 0, 100, 100, 100)
    verts = tris.reshape(-1, 3).astype(np.float32)
    idx = np.arange(verts.shape[0], dtype=np.uint32).reshape(-1, 3)
    part = MeshPart(name="raw_cad", vertices=verts, indices=idx, normals=None, uvs=None)

    p = tmp_path / "broken.glb"
    write_glb([part], p)

    report = check_glb(p, target=EngineTarget.GODOT)
    codes = {f.code for f in report.findings}
    assert report.status == Severity.FAIL
    assert "MISSING_NORMALS" in codes
    assert "MISSING_UVS" in codes
    assert "SCALE_TOO_LARGE_MM_TRAP" in codes
    assert "PIVOT_UNGROUNDED" in codes


def test_checker_catches_negative_and_non_unit_node_scale(tmp_path: Path) -> None:
    tris = make_box_tris(0, 0.5, 0, 1, 1, 1)
    verts = tris.reshape(-1, 3).astype(np.float32)
    idx = np.arange(verts.shape[0], dtype=np.uint32).reshape(-1, 3)
    norms = np.tile(np.array([0, 1, 0], dtype=np.float32), (verts.shape[0], 1))
    uvs = np.zeros((verts.shape[0], 2), dtype=np.float32)
    part = MeshPart(name="scaled", vertices=verts, indices=idx, normals=norms, uvs=uvs)

    p = tmp_path / "base.glb"
    write_glb([part], p)
    doc, bin_bytes = parse_glb(p)
    doc["nodes"][0]["scale"] = [-2.0, 2.0, 2.0]  # negative + non-unit scale!

    bad_p = tmp_path / "neg_scale.glb"
    _write_custom_glb(bad_p, doc, bin_bytes)

    report = check_glb(bad_p, target=EngineTarget.UNITY)
    codes = {f.code for f in report.findings}
    assert report.status == Severity.FAIL
    assert "NON_UNIT_SCALE" in codes
    assert "NEGATIVE_SCALE" in codes


def test_checker_handles_corrupt_file(tmp_path: Path) -> None:
    p = tmp_path / "corrupt.glb"
    p.write_bytes(b"NOT_A_GLB_FILE")
    report = check_glb(p)
    assert report.status == Severity.FAIL
    assert report.findings[0].code == "GLB_INVALID_BINARY"
