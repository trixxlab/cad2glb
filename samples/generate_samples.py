"""Generate deterministic mm-scale, Z-up CAD samples for demos, tests, and benchmarks.

Usage: python samples/generate_samples.py [--out-dir samples/out]
"""

from __future__ import annotations

import argparse
import math
import struct
import zipfile
from pathlib import Path

import numpy as np


def write_binary_stl(
    path: Path, triangles: np.ndarray, header_text: str = "cad2glb sample"
) -> None:
    """Write (N, 3, 3) float32 triangles as a binary STL."""
    tris = np.asarray(triangles, dtype=np.float32)
    n = tris.shape[0]
    header = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    normals = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(lens > 1e-12, lens, 1.0)

    dtype = np.dtype(
        [
            ("n", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("a", "<u2"),
        ]
    )
    buf = np.zeros(n, dtype=dtype)
    buf["n"] = normals
    buf["v0"] = v0
    buf["v1"] = v1
    buf["v2"] = v2
    buf["a"] = 0

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(header)
        f.write(struct.pack("<I", n))
        f.write(buf.tobytes())


def make_box_tris(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> np.ndarray:
    """Return (12, 3, 3) outward-wound triangles for an axis-aligned box."""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    v = np.array(
        [
            [cx - hx, cy - hy, cz - hz],  # 0
            [cx + hx, cy - hy, cz - hz],  # 1
            [cx + hx, cy + hy, cz - hz],  # 2
            [cx - hx, cy + hy, cz - hz],  # 3
            [cx - hx, cy - hy, cz + hz],  # 4
            [cx + hx, cy - hy, cz + hz],  # 5
            [cx + hx, cy + hy, cz + hz],  # 6
            [cx - hx, cy + hy, cz + hz],  # 7
        ],
        dtype=np.float32,
    )
    faces = [
        (0, 2, 1),
        (0, 3, 2),  # -Z
        (4, 5, 6),
        (4, 6, 7),  # +Z
        (0, 1, 5),
        (0, 5, 4),  # -Y
        (2, 3, 7),
        (2, 7, 6),  # +Y
        (0, 4, 7),
        (0, 7, 3),  # -X
        (1, 2, 6),
        (1, 6, 5),  # +X
    ]
    return np.array([[v[a], v[b], v[c]] for a, b, c in faces], dtype=np.float32)


def make_hollow_cylinder_tris(
    r_outer: float,
    r_inner: float,
    z0: float,
    z1: float,
    segments: int = 48,
    flute_amp: float = 0.0,
    flute_count: int = 16,
    cx: float = 0.0,
    cy: float = 0.0,
) -> np.ndarray:
    """Create a watertight hollow cylinder (Z-up, mm) with optional vertical fluting."""
    tris: list[list[list[float]]] = []

    def pt(r: float, ang: float, z: float, flute: bool = False) -> list[float]:
        rr = r + (flute_amp * math.cos(flute_count * ang) if flute else 0.0)
        return [cx + rr * math.cos(ang), cy + rr * math.sin(ang), z]

    for i in range(segments):
        a0 = 2.0 * math.pi * i / segments
        a1 = 2.0 * math.pi * ((i + 1) % segments) / segments

        o00 = pt(r_outer, a0, z0, flute=True)
        o10 = pt(r_outer, a1, z0, flute=True)
        o01 = pt(r_outer, a0, z1, flute=True)
        o11 = pt(r_outer, a1, z1, flute=True)

        i00 = pt(r_inner, a0, z0)
        i10 = pt(r_inner, a1, z0)
        i01 = pt(r_inner, a0, z1)
        i11 = pt(r_inner, a1, z1)

        # Outer wall (outward)
        tris.append([o00, o10, o11])
        tris.append([o00, o11, o01])
        # Inner wall (inward toward axis)
        tris.append([i00, i11, i10])
        tris.append([i00, i01, i11])
        # Top rim (+Z)
        tris.append([o01, o11, i11])
        tris.append([o01, i11, i01])
        # Bottom rim (-Z)
        tris.append([o00, i10, o10])
        tris.append([o00, i00, i10])

    return np.asarray(tris, dtype=np.float32)


def make_solid_cylinder_tris(
    radius: float, z0: float, z1: float, segments: int = 36, cx: float = 0.0, cy: float = 0.0
) -> np.ndarray:
    tris: list[list[list[float]]] = []
    c_bot = [cx, cy, z0]
    c_top = [cx, cy, z1]
    for i in range(segments):
        a0 = 2.0 * math.pi * i / segments
        a1 = 2.0 * math.pi * ((i + 1) % segments) / segments
        p00 = [cx + radius * math.cos(a0), cy + radius * math.sin(a0), z0]
        p10 = [cx + radius * math.cos(a1), cy + radius * math.sin(a1), z0]
        p01 = [cx + radius * math.cos(a0), cy + radius * math.sin(a0), z1]
        p11 = [cx + radius * math.cos(a1), cy + radius * math.sin(a1), z1]
        tris.append([p00, p10, p11])
        tris.append([p00, p11, p01])
        tris.append([c_top, p01, p11])
        tris.append([c_bot, p10, p00])
    return np.asarray(tris, dtype=np.float32)


def generate_pen_cup_stl(path: Path) -> None:
    """Two-part mm-scale Z-up desk pen cup (outer fluted body + separate floating collar ring)."""
    body_wall = make_hollow_cylinder_tris(
        r_outer=42.0, r_inner=37.0, z0=10.0, z1=110.0, segments=64, flute_amp=1.8, flute_count=16
    )
    body_base = make_solid_cylinder_tris(radius=42.0, z0=4.0, z1=10.0, segments=64)
    # Intentionally separate shell (disconnected collar ring above cup rim, offset in Z)
    collar_ring = make_hollow_cylinder_tris(
        r_outer=45.0, r_inner=38.5, z0=114.0, z1=126.0, segments=64
    )
    all_tris = np.concatenate([body_wall, body_base, collar_ring], axis=0)
    write_binary_stl(path, all_tris, header_text="Two-part mm Z-up pen cup")


def generate_mechanical_bracket_stl(path: Path) -> None:
    """L-bracket + smooth cylindrical mounting boss (mm-scale, Z-up, off-origin)."""
    base_plate = make_box_tris(50.0, 20.0, 14.0, 120.0, 60.0, 8.0)
    upright_wall = make_box_tris(-6.0, 20.0, 54.0, 8.0, 60.0, 80.0)
    boss = make_solid_cylinder_tris(radius=18.0, z0=18.0, z1=48.0, segments=48, cx=68.0, cy=20.0)
    all_tris = np.concatenate([base_plate, upright_wall, boss], axis=0)
    write_binary_stl(path, all_tris, header_text="Mechanical L-bracket mm Z-up")


def generate_stress_gear_stl(path: Path) -> None:
    """High-detail ~24k-triangle fluted turbine ring for real performance benchmarking."""
    outer = make_hollow_cylinder_tris(
        r_outer=120.0, r_inner=85.0, z0=0.0, z1=45.0, segments=1500, flute_amp=6.0, flute_count=32
    )
    inner = make_hollow_cylinder_tris(
        r_outer=72.0, r_inner=40.0, z0=5.0, z1=40.0, segments=1500, flute_amp=2.5, flute_count=16
    )
    all_tris = np.concatenate([outer, inner], axis=0)
    write_binary_stl(path, all_tris, header_text="Stress benchmark 24k tris")


def _tris_to_indexed(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = tris.reshape(-1, 3)
    q = np.round(flat * 1e4).astype(np.int64)
    _, uidx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return flat[uidx], inv.reshape(-1, 3)


def generate_modular_crate_3mf(path: Path) -> None:
    """Create a real multi-object, multi-color .3mf archive (mm-scale, Z-up)."""
    shell_tris = make_box_tris(0.0, 0.0, 90.0, 220.0, 160.0, 180.0)
    lid_tris = make_box_tris(0.0, 0.0, 192.0, 232.0, 172.0, 24.0)
    latch_tris = make_box_tris(0.0, -88.0, 168.0, 56.0, 16.0, 34.0)

    def _mesh_xml(oid: int, name: str, pid: int, pindex: int, tris: np.ndarray) -> str:
        verts, faces = _tris_to_indexed(tris)
        v_xml = "\n".join(
            f'          <vertex x="{v[0]:.4f}" y="{v[1]:.4f}" z="{v[2]:.4f}"/>' for v in verts
        )
        t_xml = "\n".join(
            f'          <triangle v1="{f[0]}" v2="{f[1]}" v3="{f[2]}"/>' for f in faces
        )
        return (
            f'    <object id="{oid}" name="{name}" type="model" pid="{pid}" pindex="{pindex}">\n'
            f"      <mesh>\n"
            f"        <vertices>\n{v_xml}\n        </vertices>\n"
            f"        <triangles>\n{t_xml}\n        </triangles>\n"
            f"      </mesh>\n"
            f"    </object>"
        )

    model_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <basematerials id="1">
      <base name="ArmorSlate" displaycolor="#2F4858"/>
      <base name="SafetyOrange" displaycolor="#F26419"/>
      <base name="CyanCore" displaycolor="#33B5E5"/>
    </basematerials>
{_mesh_xml(2, "crate_body", 1, 0, shell_tris)}
{_mesh_xml(3, "crate_lid", 1, 1, lid_tris)}
{_mesh_xml(4, "crate_latch", 1, 2, latch_tris)}
  </resources>
  <build>
    <item objectid="2"/>
    <item objectid="3"/>
    <item objectid="4"/>
  </build>
</model>
"""
    rels_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""
    content_types_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in (
            ("[Content_Types].xml", content_types_xml),
            ("_rels/.rels", rels_xml),
            ("3D/3dmodel.model", model_xml),
        ):
            # Fixed timestamps keep regenerated archives byte-identical.
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, content.encode("utf-8"))


def generate_all(out_dir: Path) -> list[Path]:
    """Write all four samples and return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generators = (
        ("pen_cup_twopart.stl", generate_pen_cup_stl),
        ("mechanical_bracket.stl", generate_mechanical_bracket_stl),
        ("modular_crate.3mf", generate_modular_crate_3mf),
        ("stress_gear_24k.stl", generate_stress_gear_stl),
    )
    paths = []
    for filename, generator in generators:
        path = out_dir / filename
        generator(path)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic CAD sample meshes.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "out",
        help="Output directory (default: samples/out)",
    )
    args = parser.parse_args()
    for path in generate_all(args.out_dir):
        print(f"{path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
