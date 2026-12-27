"""Run reproducible end-to-end CLI benchmarks on the bundled CAD samples.

Usage: python benchmarks/run_benchmarks.py --runs 5
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from cad2glb import __version__
from cad2glb.glb_checker import _read_accessor, parse_glb
from cad2glb.parsers import load_cad_file

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("godot", "threejs", "webgpu")


def cli_executable() -> str:
    candidate = Path(sys.executable).parent / ("cad2glb.exe" if os.name == "nt" else "cad2glb")
    if candidate.exists():
        return str(candidate)
    found = shutil.which("cad2glb")
    if found:
        return found
    raise RuntimeError("cad2glb CLI not found; install the package first.")


def run(args: list[str]) -> tuple[dict | list, float]:
    start = time.perf_counter()
    proc = subprocess.run(
        [cli_executable(), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = (time.perf_counter() - start) * 1000
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): cad2glb {' '.join(args)}\n"
            f"{proc.stdout}\n{proc.stderr}"
        )
    if proc.stderr.strip():
        raise RuntimeError(f"Unexpected stderr: {proc.stderr}")
    return json.loads(proc.stdout), elapsed


def rasterize_uv(triangles: np.ndarray, resolution: int) -> np.ndarray:
    """Rasterize UV triangles at pixel centers; return the covered pixels."""
    mask = np.zeros((resolution, resolution), dtype=bool)
    for tri in triangles.astype(np.float64) * resolution:
        lo = np.maximum(np.floor(tri.min(axis=0) - 0.5).astype(int), 0)
        hi = np.minimum(np.ceil(tri.max(axis=0) - 0.5).astype(int), resolution - 1)
        if np.any(hi < lo):
            continue
        a, b, c = tri
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(area) < 1e-12:
            continue
        xs = np.arange(lo[0], hi[0] + 1) + 0.5
        ys = np.arange(lo[1], hi[1] + 1) + 0.5
        x, y = np.meshgrid(xs, ys)

        def edge(p: np.ndarray, q: np.ndarray, x=x, y=y) -> np.ndarray:
            return (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])

        e0, e1, e2 = edge(a, b), edge(b, c), edge(c, a)
        if area > 0:
            inside = (e0 >= 0) & (e1 >= 0) & (e2 >= 0)
        else:
            inside = (e0 <= 0) & (e1 <= 0) & (e2 <= 0)
        mask[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1] |= inside
    return mask


def analyze_glb(path: Path, resolution: int) -> dict:
    doc, binary = parse_glb(path)
    welded = 0
    exported = 0
    triangles = 0
    coverages = []
    uv_areas = []
    for mesh in doc["meshes"]:
        positions = []
        uv_triangles = []
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            pos = _read_accessor(doc, binary, attrs["POSITION"])
            uv = _read_accessor(doc, binary, attrs["TEXCOORD_0"])
            idx = _read_accessor(doc, binary, prim["indices"]).reshape(-1, 3)
            positions.append(pos)
            exported += len(pos)
            triangles += len(idx)
            uv_triangles.append(uv[idx])
        welded += len(np.unique(np.concatenate(positions), axis=0))
        uv_tri = np.concatenate(uv_triangles).astype(np.float64)
        if not np.isfinite(uv_tri).all() or uv_tri.min() < 0 or uv_tri.max() > 1:
            raise RuntimeError(f"Invalid UVs in {path}")
        coverages.append(float(rasterize_uv(uv_tri, resolution).mean()))
        ab = uv_tri[:, 1] - uv_tri[:, 0]
        ac = uv_tri[:, 2] - uv_tri[:, 0]
        uv_areas.append(float(np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]).sum() / 2))
    return {
        "welded_position_vertices": welded,
        "glb_vertices": exported,
        "glb_triangles": triangles,
        "uv_coverage_per_part": coverages,
        "uv_coverage_mean": float(np.mean(coverages)),
        "uv_triangle_area_mean": float(np.mean(uv_areas)),
    }


def cpu_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "results.json")
    parser.add_argument(
        "--keep-dir", type=Path, default=None, help="Keep converted GLBs in this directory"
    )
    args = parser.parse_args()
    if args.runs < 1 or args.resolution < 16:
        parser.error("--runs must be >= 1 and --resolution must be >= 16")

    samples = sorted(
        p for p in (ROOT / "samples" / "out").iterdir() if p.suffix.lower() in (".stl", ".3mf")
    )
    if not samples:
        raise RuntimeError("No samples found; run python samples/generate_samples.py")

    with tempfile.TemporaryDirectory(prefix="cad2glb-bench-") as temp:
        out = args.keep_dir.resolve() if args.keep_dir else Path(temp)
        out.mkdir(parents=True, exist_ok=True)
        results = []
        for src in samples:
            dst = out / f"{src.stem}.glb"
            command = [
                "convert",
                str(src.relative_to(ROOT)),
                "-o",
                str(dst),
                "--target",
                "godot",
                "--strict",
                "--json",
            ]
            run(command)  # One untimed warm-up per asset.
            internal, wall = [], []
            for _ in range(args.runs):
                report, elapsed = run(command)
                internal.append(report["elapsed_ms"])
                wall.append(elapsed)
            checks = {}
            for target in TARGETS:
                check, _ = run(["check", str(dst), "--target", target, "--strict", "--json"])
                checks[target] = {
                    "status": check["status"],
                    "findings": check["findings"],
                }

            _, parsed = load_cad_file(src)
            source_vertices = sum(p.vertex_count for p in parsed)
            row = {
                "sample": src.name,
                "input_bytes": src.stat().st_size,
                "input_triangles": report["input_triangles"],
                "output_triangles": report["output_triangles"],
                "input_vertices": source_vertices,
                "parts": len(report["parts"]),
                "conversion_ms_median": statistics.median(internal),
                "conversion_ms_min": min(internal),
                "conversion_ms_max": max(internal),
                "conversion_ms_runs": internal,
                "process_ms_median": statistics.median(wall),
                "process_ms_runs": wall,
                "glb_bytes": dst.stat().st_size,
                "size_m": report["size_m"],
                "checks": checks,
                **analyze_glb(dst, args.resolution),
            }
            results.append(row)
            print(
                f"{src.name}: {row['conversion_ms_median']:.2f} ms, "
                f"{row['output_triangles']} tris, {row['glb_bytes']} bytes",
                flush=True,
            )

        batch_dir = out / "batch"
        batch_internal, batch_wall = [], []
        for _ in range(args.runs):
            batch, elapsed = run(
                [
                    "batch",
                    "samples/out",
                    "--output-dir",
                    str(batch_dir),
                    "--target",
                    "webgpu",
                    "--strict",
                    "--json",
                ]
            )
            batch_internal.append(sum(r["elapsed_ms"] for r in batch))
            batch_wall.append(elapsed)
        batch_checks = []
        for src in samples:
            dst = batch_dir / f"{src.stem}.glb"
            check, _ = run(["check", str(dst), "--target", "webgpu", "--strict", "--json"])
            batch_checks.append({"sample": src.name, "status": check["status"]})

        data = {
            "cad2glb_version": __version__,
            "measured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "environment": {
                "platform": platform.platform(),
                "cpu": cpu_name(),
                "python": platform.python_version(),
                "numpy": np.__version__,
            },
            "method": {
                "runs": args.runs,
                "warmup_runs_per_asset": 1,
                "target": "godot",
                "uv_mode": "box",
                "uv_raster_resolution": args.resolution,
                "conversion_time": "Internal conversion time, including post-export verification",
                "process_time": "Wall time of the complete CLI subprocess, including startup",
                "welded_vertices": "Sum per mesh of unique output vertex positions",
                "uv_coverage": "Unweighted mean across parts of unique UV pixels covered",
            },
            "assets": results,
            "batch": {
                "files": len(batch),
                "target": "webgpu",
                "conversion_ms_median": statistics.median(batch_internal),
                "process_ms_median": statistics.median(batch_wall),
                "conversion_ms_runs": batch_internal,
                "process_ms_runs": batch_wall,
                "checks": batch_checks,
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"Batch: {data['batch']['process_ms_median']:.2f} ms process median")


if __name__ == "__main__":
    main()
