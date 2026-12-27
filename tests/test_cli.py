"""End-to-end CLI tests for convert, batch, check, --json, and exit codes."""

from __future__ import annotations

import json
from pathlib import Path

from cad2glb.cli import main

from fixtures import generate_modular_crate_3mf, generate_pen_cup_stl


def test_cli_convert_and_check_json(tmp_path: Path, capsys) -> None:
    src = tmp_path / "pen_cup.stl"
    dst = tmp_path / "pen_cup.glb"
    uv_svg = tmp_path / "uv.svg"
    generate_pen_cup_stl(src)

    rc = main(
        [
            "convert",
            str(src),
            "-o",
            str(dst),
            "--target",
            "godot",
            "--uv-preview",
            str(uv_svg),
            "--json",
        ]
    )
    assert rc == 0
    assert dst.exists()
    assert uv_svg.exists()
    data = json.loads(capsys.readouterr().out)
    assert data["source_format"] == "stl"
    assert len(data["parts"]) == 2
    assert data["reimport_check"]["status"] == "PASS"

    rc_chk = main(["check", str(dst), "--target", "threejs", "--strict", "--json"])
    assert rc_chk == 0
    chk_data = json.loads(capsys.readouterr().out)
    assert chk_data["status"] == "PASS"
    assert chk_data["has_uvs"] is True


def test_cli_batch_convert(tmp_path: Path, capsys) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    generate_pen_cup_stl(in_dir / "cup.stl")
    generate_modular_crate_3mf(in_dir / "crate.3mf")

    rc = main(["batch", str(in_dir), "-o", str(out_dir), "--target", "webgpu", "--json"])
    assert rc == 0
    reports = json.loads(capsys.readouterr().out)
    assert len(reports) == 2
    assert (out_dir / "cup.glb").exists()
    assert (out_dir / "crate.glb").exists()
