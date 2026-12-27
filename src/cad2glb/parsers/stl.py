"""Fast binary & ASCII STL parser with vectorized numpy decoding."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from ..models import MeshPart, PBRMaterial

_BINARY_STL_DTYPE = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ]
)


def _is_binary_stl(data: bytes) -> bool:
    """Detect binary STL reliably even when header starts with 'solid'."""
    if len(data) < 84:
        return False
    tri_count = struct.unpack_from("<I", data, 80)[0]
    expected_size = 84 + tri_count * 50
    if expected_size == len(data):
        return True
    # Some exporters append trailing padding; check if first 80 bytes are non-ASCII
    # and the file is at least expected_size without ASCII facet keywords.
    if len(data) > expected_size and b"facet normal" not in data[:1024]:
        return True
    return False


def _parse_binary_stl(data: bytes, default_name: str) -> list[MeshPart]:
    tri_count = struct.unpack_from("<I", data, 80)[0]
    if tri_count == 0:
        raise ValueError("Binary STL contains 0 triangles.")
    payload = data[84 : 84 + tri_count * 50]
    records = np.frombuffer(payload, dtype=_BINARY_STL_DTYPE, count=tri_count)
    verts = np.empty((tri_count * 3, 3), dtype=np.float32)
    verts[0::3] = records["v0"]
    verts[1::3] = records["v1"]
    verts[2::3] = records["v2"]
    indices = np.arange(tri_count * 3, dtype=np.uint32).reshape(tri_count, 3)
    return [
        MeshPart(
            name=default_name,
            vertices=verts,
            indices=indices,
            material=PBRMaterial(name=f"{default_name}_mat"),
        )
    ]


def _parse_ascii_stl(data: bytes, default_name: str) -> list[MeshPart]:
    text = data.decode("utf-8", errors="replace")
    parts: list[MeshPart] = []
    current_name = default_name
    current_verts: list[tuple[float, float, float]] = []

    def _flush() -> None:
        if not current_verts:
            return
        n_tris = len(current_verts) // 3
        if n_tris == 0:
            return
        verts = np.asarray(current_verts[: n_tris * 3], dtype=np.float32)
        indices = np.arange(n_tris * 3, dtype=np.uint32).reshape(n_tris, 3)
        part_name = current_name or f"{default_name}_{len(parts)}"
        parts.append(
            MeshPart(
                name=part_name,
                vertices=verts,
                indices=indices,
                material=PBRMaterial(name=f"{part_name}_mat"),
            )
        )

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("solid"):
            _flush()
            current_verts = []
            rest = line[5:].strip()
            current_name = rest if rest else default_name
        elif low.startswith("vertex "):
            toks = line.split()
            if len(toks) >= 4:
                current_verts.append((float(toks[1]), float(toks[2]), float(toks[3])))
        elif low.startswith("endsolid"):
            _flush()
            current_verts = []

    _flush()
    if not parts:
        raise ValueError("ASCII STL contains no valid triangles.")
    return parts


def load_stl(path: str | Path) -> list[MeshPart]:
    """Load a binary or ASCII STL file into MeshPart(s)."""
    p = Path(path)
    data = p.read_bytes()
    if not data:
        raise ValueError(f"STL file is empty: {p}")
    stem = p.stem or "mesh"
    if _is_binary_stl(data):
        return _parse_binary_stl(data, stem)
    return _parse_ascii_stl(data, stem)
