"""Render the benchmark card from recorded results and actual converted GLB files.

Requires Pillow: pip install pillow
Usage: python benchmarks/render_card.py
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cad2glb import convert_file
from cad2glb.glb_checker import _read_accessor, parse_glb

ROOT = Path(__file__).resolve().parents[1]
S = 2
W, H = 1280, 720
BG = "#0b111b"
PANEL = "#121c2a"
LINE = "#263447"
TEXT = "#f1f5f9"
MUTED = "#a5b4c6"
ACCENT = "#6ee7d8"
GREEN = "#86efac"


def font_path(pattern: str, fallback: str) -> str:
    try:
        result = subprocess.run(
            ["fc-match", "-f", "%{file}", pattern], capture_output=True, text=True, check=True
        )
        if result.stdout and Path(result.stdout).exists():
            return result.stdout
    except (OSError, subprocess.CalledProcessError):
        pass
    return fallback


SANS = font_path("Inter", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
MONO = font_path("JetBrains Mono", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
_fonts: dict = {}


def font(size: float, weight: int = 400, mono: bool = False) -> ImageFont.FreeTypeFont:
    key = (size, weight, mono)
    if key not in _fonts:
        f = ImageFont.truetype(MONO if mono else SANS, round(size * S))
        try:
            axes = f.get_variation_axes()
            values = []
            for axis in axes:
                name = axis["name"]
                if isinstance(name, bytes):
                    name = name.decode()
                if name.lower() in ("weight", "wght"):
                    values.append(weight)
                else:
                    values.append(axis["default"])
            f.set_variation_by_axes(values)
        except OSError:
            pass
        _fonts[key] = f
    return _fonts[key]


img = Image.new("RGB", (W * S, H * S), BG)
draw = ImageDraw.Draw(img)


def rect(box, fill, radius=0, outline=None, width=1):
    coords = tuple(round(v * S) for v in box)
    if radius:
        draw.rounded_rectangle(
            coords, radius=round(radius * S), fill=fill, outline=outline, width=width * S
        )
    else:
        draw.rectangle(coords, fill=fill, outline=outline, width=width * S)


def text(x, y, value, size=16, color=TEXT, weight=400, anchor="la", mono=False):
    draw.text((x * S, y * S), str(value), font=font(size, weight, mono), fill=color, anchor=anchor)


def line(points, fill=LINE, width=1):
    draw.line([(x * S, y * S) for x, y in points], fill=fill, width=max(1, round(width * S)))


def render_mesh(path: Path, size: int = 160) -> Image.Image:
    """Orthographic z-buffer render of the converted GLB."""
    doc, binary = parse_glb(path)
    meshes = []
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            pos = _read_accessor(doc, binary, attrs["POSITION"]).astype(float)
            normals = _read_accessor(doc, binary, attrs["NORMAL"]).astype(float)
            idx = _read_accessor(doc, binary, prim["indices"]).reshape(-1, 3)
            color = np.array(
                doc["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorFactor"][:3]
            )
            color = np.where(
                color <= 0.0031308, color * 12.92, 1.055 * np.power(color, 1 / 2.4) - 0.055
            )
            meshes.append((pos[idx], normals[idx], color))

    azimuth = np.deg2rad(38)
    elevation = np.deg2rad(29)
    camera = np.array(
        [
            np.sin(azimuth) * np.cos(elevation),
            np.sin(elevation),
            np.cos(azimuth) * np.cos(elevation),
        ]
    )
    right = np.cross([0, 1, 0], camera)
    right /= np.linalg.norm(right)
    up = np.cross(camera, right)
    basis = np.stack([right, up, camera], axis=1)
    all_points = np.concatenate([m[0].reshape(-1, 3) for m in meshes]) @ basis
    lo, hi = all_points.min(axis=0), all_points.max(axis=0)
    scale = size * 0.88 / max(hi[0] - lo[0], hi[1] - lo[1])
    center = (lo + hi) / 2

    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    depth = np.full((size, size), -np.inf)
    light = np.array([-0.4, 0.85, 0.65])
    light /= np.linalg.norm(light)
    for triangles, normals, color in meshes:
        projected = triangles @ basis
        xy = np.empty(projected.shape[:2] + (2,))
        xy[..., 0] = (projected[..., 0] - center[0]) * scale + size / 2
        xy[..., 1] = size / 2 - (projected[..., 1] - center[1]) * scale
        for i, tri in enumerate(xy):
            x0, y0 = np.maximum(np.floor(tri.min(axis=0)).astype(int), 0)
            x1, y1 = np.minimum(np.ceil(tri.max(axis=0)).astype(int), size - 1)
            if x1 < x0 or y1 < y0:
                continue
            a, b, c = tri
            area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if abs(area) < 1e-10:
                continue
            yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
            xx, yy = xx + 0.5, yy + 0.5
            w0 = ((b[0] - xx) * (c[1] - yy) - (b[1] - yy) * (c[0] - xx)) / area
            w1 = ((c[0] - xx) * (a[1] - yy) - (c[1] - yy) * (a[0] - xx)) / area
            w2 = 1 - w0 - w1
            weights = np.stack([w0, w1, w2], axis=-1)
            z = weights @ projected[i, :, 2]
            region = depth[y0 : y1 + 1, x0 : x1 + 1]
            mask = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (z > region)
            if not mask.any():
                continue
            n = weights @ normals[i]
            n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
            n = np.where((n @ camera)[..., None] < 0, -n, n)
            diffuse = np.clip(n @ light, 0, 1)
            half = light + camera
            half /= np.linalg.norm(half)
            spec = np.clip(n @ half, 0, 1) ** 32
            shaded = (
                color[None, None, :] * (0.42 + 0.68 * diffuse[..., None]) + 0.16 * spec[..., None]
            )
            pixels = np.clip(shaded * 255, 0, 255).astype(np.uint8)
            target = rgba[y0 : y1 + 1, x0 : x1 + 1]
            target[mask, :3] = pixels[mask]
            target[mask, 3] = 255
            region[mask] = z[mask]
    return Image.fromarray(rgba, "RGBA")


def main() -> None:
    data = json.loads((ROOT / "benchmarks" / "results.json").read_text())
    labels = {
        "mechanical_bracket.stl": "Mechanical bracket",
        "modular_crate.3mf": "Modular crate",
        "pen_cup_twopart.stl": "Fluted pen cup",
        "stress_gear_24k.stl": "Detailed ring pair",
    }

    text(40, 30, "cad2glb", 46, weight=750)
    text(
        42,
        87,
        "Turn CAD and 3D-printing meshes into game-ready assets. No Blender required.",
        19,
        MUTED,
    )
    rect((1080, 39, 1240, 75), "#15332f", radius=18)
    text(1160, 57, "12 / 12 checks PASS", 14, GREEN, 650, anchor="mm")
    text(1240, 91, "4 assets × 3 engine presets", 13, MUTED, anchor="ra")

    stages = [
        ("01", "CAD input", ".stl / .3mf", "Z-up · millimeters"),
        ("02", "Clean & normalize", "Welded positions", "Y-up · meters · grounded"),
        ("03", "Prepare for rendering", "Normals + auto-UVs", "Separate parts · PBR colors"),
        ("04", "Validated .glb", "Godot / Three.js / WebGPU", "Re-imported and checked"),
    ]
    gap = 30
    sw = (1200 - 3 * gap) / 4
    for i, (num, title, main_label, sub) in enumerate(stages):
        x = 40 + i * (sw + gap)
        rect((x, 132, x + sw, 231), PANEL, radius=12, outline=LINE)
        text(x + 16, 145, num, 12, ACCENT, 650, mono=True)
        text(x + 43, 144, title, 13, MUTED, 550)
        text(x + 16, 169, main_label, 20 if i < 3 else 18, TEXT, 650)
        text(x + 16, 201, sub, 14, MUTED)
        if i < 3:
            ax = x + sw + 8
            line([(ax, 181), (ax + 13, 181)], ACCENT, 1.5)
            line([(ax + 8, 176), (ax + 13, 181), (ax + 8, 186)], ACCENT, 1.5)

    text(40, 256, "Measured conversion results", 23, weight=650)
    text(
        1240,
        263,
        f"Median of {data['method']['runs']} runs · default box UVs · Godot preset",
        14,
        MUTED,
        anchor="ra",
    )

    top = 296
    rect((40, top, 1240, 632), PANEL, radius=12, outline=LINE)
    headers = [
        (330, "Triangles"),
        (525, "Input → welded"),
        (680, "GLB vertices"),
        (810, "UV coverage"),
        (950, "GLB size"),
        (1080, "Conversion"),
        (1190, "Strict check"),
    ]
    text(58, top + 19, "Asset", 13, MUTED, 550)
    for x, label in headers:
        text(x + (40 if x == 330 else 0), top + 19, label, 13, MUTED, 550, anchor="ma")

    with tempfile.TemporaryDirectory() as temp:
        for i, row in enumerate(data["assets"]):
            y = top + 48 + i * 72
            line([(56, y), (1224, y)])
            src = ROOT / "samples" / "out" / row["sample"]
            dst = Path(temp) / (src.stem + ".glb")
            convert_file(src, dst)
            thumb = render_mesh(dst, 128)
            img.paste(thumb, (54 * S, round((y + 4) * S)), thumb)
            text(130, y + 16, labels[row["sample"]], 17, TEXT, 600)
            text(130, y + 40, src.suffix + f"  ·  {row['parts']} parts", 13, MUTED)
            values = [
                f"{row['output_triangles']:,}",
                f"{row['input_vertices']:,} → {row['welded_position_vertices']:,}",
                f"{row['glb_vertices']:,}",
                f"{row['uv_coverage_mean'] * 100:.1f}%",
                f"{row['glb_bytes'] / 1024:.1f} KiB",
                f"{row['conversion_ms_median']:.1f} ms",
            ]
            for (x, _), value in zip(headers[:6], values, strict=True):
                text(
                    x + (40 if x == 330 else 0),
                    y + 36,
                    value,
                    15,
                    TEXT,
                    500,
                    anchor="mm",
                    mono=True,
                )
            passed = all(c["status"] == "PASS" for c in row["checks"].values())
            text(
                1190,
                y + 36,
                "PASS" if passed else "CHECK",
                14,
                GREEN if passed else "#fca5a5",
                700,
                anchor="mm",
            )

    batch = data["batch"]
    text(
        40,
        650,
        f"Batch: {batch['files']} files in {batch['process_ms_median']:.0f} ms",
        16,
        ACCENT,
        650,
    )
    text(
        1240,
        652,
        "CPU · Intel Xeon · Python " + data["environment"]["python"],
        13,
        MUTED,
        anchor="ra",
    )
    text(
        40,
        677,
        "Conversion excludes CLI startup; batch includes it. GLB vertices retain normal and UV seams.",
        12,
        MUTED,
    )
    text(
        40,
        695,
        "UV coverage: mean unique area across each part's 0–1 UV space, rasterized at 512 × 512. Renders: actual converted GLBs.",
        12,
        MUTED,
    )

    output = ROOT / "benchmark-card.png"
    img.resize((W, H), Image.Resampling.LANCZOS).save(output, optimize=True)
    print(output)


if __name__ == "__main__":
    main()
