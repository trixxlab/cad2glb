"""Game-ready automatic UV unwrapping (6-axis box atlas, planar, cylindrical) and SVG UV preview."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .geometry import deduplicate_vertex_attributes
from .models import MeshPart


def _box_project_uvs(part: MeshPart, padding: float = 0.015) -> MeshPart:
    """6-axis box projection with uniform world texel density packed cleanly into [0, 1]^2."""
    tris = part.indices
    n_tris = tris.shape[0]
    if n_tris == 0:
        part.uvs = np.zeros((part.vertex_count, 2), dtype=np.float32)
        return part

    # Expand to per-corner arrays so UV seams along chart boundaries never tear
    corner_idx = tris.reshape(-1)
    c_verts = part.vertices[corner_idx].astype(np.float32)
    c_norms = part.normals[corner_idx].astype(np.float32) if part.normals is not None else None

    v0 = c_verts[0::3].astype(np.float64)
    v1 = c_verts[1::3].astype(np.float64)
    v2 = c_verts[2::3].astype(np.float64)
    fn = np.cross(v1 - v0, v2 - v0)
    abs_fn = np.abs(fn)
    dom_axis = np.argmax(abs_fn, axis=1)  # 0=X, 1=Y, 2=Z
    dom_sign = np.take_along_axis(fn, dom_axis[:, None], axis=1)[:, 0] >= 0.0

    # Chart IDs 0..5: +X, -X, +Y, -Y, +Z, -Z
    chart_ids = dom_axis * 2 + np.where(dom_sign, 0, 1)

    # Project each triangle's 3 vertices into 2D chart coordinates (preserving world meters)
    raw_uvs = np.zeros((n_tris, 3, 2), dtype=np.float64)
    tri_verts = c_verts.reshape(n_tris, 3, 3).astype(np.float64)

    # +X (chart 0): u = -z, v = y
    m = chart_ids == 0
    if np.any(m):
        raw_uvs[m, :, 0] = -tri_verts[m, :, 2]
        raw_uvs[m, :, 1] = tri_verts[m, :, 1]
    # -X (chart 1): u = z, v = y
    m = chart_ids == 1
    if np.any(m):
        raw_uvs[m, :, 0] = tri_verts[m, :, 2]
        raw_uvs[m, :, 1] = tri_verts[m, :, 1]
    # +Y (chart 2): u = x, v = -z
    m = chart_ids == 2
    if np.any(m):
        raw_uvs[m, :, 0] = tri_verts[m, :, 0]
        raw_uvs[m, :, 1] = -tri_verts[m, :, 2]
    # -Y (chart 3): u = x, v = z
    m = chart_ids == 3
    if np.any(m):
        raw_uvs[m, :, 0] = tri_verts[m, :, 0]
        raw_uvs[m, :, 1] = tri_verts[m, :, 2]
    # +Z (chart 4): u = x, v = y
    m = chart_ids == 4
    if np.any(m):
        raw_uvs[m, :, 0] = tri_verts[m, :, 0]
        raw_uvs[m, :, 1] = tri_verts[m, :, 1]
    # -Z (chart 5): u = -x, v = y
    m = chart_ids == 5
    if np.any(m):
        raw_uvs[m, :, 0] = -tri_verts[m, :, 0]
        raw_uvs[m, :, 1] = tri_verts[m, :, 1]

    active_charts = [cid for cid in range(6) if np.any(chart_ids == cid)]
    n_active = len(active_charts)
    if n_active == 1:
        cols, rows = 1, 1
    elif n_active == 2:
        cols, rows = 2, 1
    elif n_active <= 4:
        cols, rows = 2, 2
    else:
        cols, rows = 3, 2

    pad = float(np.clip(padding, 0.0, 0.08))
    cell_w = (1.0 - pad * (cols + 1)) / cols
    cell_h = (1.0 - pad * (rows + 1)) / rows

    # Compute per-chart bounds and choose a SINGLE uniform scale factor so texel density matches
    chart_bounds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    max_ratio = 1e-9
    for cid in active_charts:
        pts = raw_uvs[chart_ids == cid].reshape(-1, 2)
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        span = np.maximum(hi - lo, 1e-9)
        chart_bounds[cid] = (lo, span)
        max_ratio = max(max_ratio, float(span[0] / cell_w), float(span[1] / cell_h))

    uniform_scale = 1.0 / max_ratio

    packed_uvs = np.zeros((n_tris, 3, 2), dtype=np.float32)
    for slot, cid in enumerate(active_charts):
        col = slot % cols
        row = slot // cols
        origin_u = pad + col * (cell_w + pad)
        origin_v = pad + row * (cell_h + pad)
        lo, span = chart_bounds[cid]
        # Center chart inside its atlas cell
        scaled_w = float(span[0]) * uniform_scale
        scaled_h = float(span[1]) * uniform_scale
        offset_u = origin_u + 0.5 * (cell_w - scaled_w)
        offset_v = origin_v + 0.5 * (cell_h - scaled_h)

        m = chart_ids == cid
        uv_local = (raw_uvs[m] - lo[None, None, :]) * uniform_scale
        uv_local[:, :, 0] += offset_u
        uv_local[:, :, 1] += offset_v
        packed_uvs[m] = np.clip(uv_local, 0.0, 1.0).astype(np.float32)

    out_tris = np.arange(n_tris * 3, dtype=np.uint32).reshape(n_tris, 3)
    unwrapped = MeshPart(
        name=part.name,
        vertices=c_verts,
        indices=out_tris,
        normals=c_norms,
        uvs=packed_uvs.reshape(-1, 2),
        material=part.material,
    )
    return deduplicate_vertex_attributes(unwrapped)


def _planar_project_uvs(part: MeshPart, padding: float = 0.015) -> MeshPart:
    """Project vertices onto the two axes of greatest bounding-box extent."""
    if part.vertex_count == 0:
        part.uvs = np.zeros((0, 2), dtype=np.float32)
        return part
    lo, hi = part.bounds()
    ext = hi - lo
    axes = np.argsort(-ext)[:2]
    ax_u, ax_v = int(axes[0]), int(axes[1])
    span = float(max(ext[ax_u], ext[ax_v], 1e-9))
    pad = float(np.clip(padding, 0.0, 0.1))
    usable = 1.0 - 2.0 * pad
    u = pad + ((part.vertices[:, ax_u] - lo[ax_u]) / span) * usable
    v = pad + ((part.vertices[:, ax_v] - lo[ax_v]) / span) * usable
    uvs = np.stack([u, v], axis=1).astype(np.float32)
    return MeshPart(
        name=part.name,
        vertices=part.vertices,
        indices=part.indices,
        normals=part.normals,
        uvs=np.clip(uvs, 0.0, 1.0),
        material=part.material,
    )


def _cylindrical_project_uvs(part: MeshPart, padding: float = 0.015) -> MeshPart:
    """Cylindrical UV projection around the Y axis with seam-crossing fix."""
    n_tris = part.triangle_count
    if n_tris == 0:
        part.uvs = np.zeros((part.vertex_count, 2), dtype=np.float32)
        return part

    corner_idx = part.indices.reshape(-1)
    c_verts = part.vertices[corner_idx].astype(np.float32)
    c_norms = part.normals[corner_idx].astype(np.float32) if part.normals is not None else None

    lo, hi = part.bounds()
    cx = 0.5 * (lo[0] + hi[0])
    cz = 0.5 * (lo[2] + hi[2])
    height = max(float(hi[1] - lo[1]), 1e-9)

    dx = c_verts[:, 0] - cx
    dz = c_verts[:, 2] - cz
    u = (np.arctan2(dz, dx) / (2.0 * math.pi) + 0.5).reshape(n_tris, 3)
    v = ((c_verts[:, 1] - lo[1]) / height).reshape(n_tris, 3)

    # Fix seam-wrapping triangles where max(u) - min(u) > 0.5
    seam = (u.max(axis=1) - u.min(axis=1)) > 0.5
    if np.any(seam):
        u_seam = u[seam]
        u_seam = np.where(u_seam < 0.5, u_seam + 1.0, u_seam)
        u[seam] = u_seam

    pad = float(np.clip(padding, 0.0, 0.08))
    usable = 1.0 - 2.0 * pad
    u_norm = pad + (u / max(float(u.max()), 1.0)) * usable
    v_norm = pad + np.clip(v, 0.0, 1.0) * usable

    uvs = np.stack([u_norm.reshape(-1), v_norm.reshape(-1)], axis=1).astype(np.float32)
    out_tris = np.arange(n_tris * 3, dtype=np.uint32).reshape(n_tris, 3)
    out = MeshPart(
        name=part.name,
        vertices=c_verts,
        indices=out_tris,
        normals=c_norms,
        uvs=np.clip(uvs, 0.0, 1.0),
        material=part.material,
    )
    return deduplicate_vertex_attributes(out)


def unwrap_uvs(part: MeshPart, mode: str = "box", padding: float = 0.015) -> MeshPart:
    """Generate clean [0, 1]^2 UVs for a MeshPart."""
    m = mode.lower().strip()
    if m == "none":
        return part
    if m == "box":
        return _box_project_uvs(part, padding=padding)
    if m == "planar":
        return _planar_project_uvs(part, padding=padding)
    if m == "cylindrical":
        return _cylindrical_project_uvs(part, padding=padding)
    raise ValueError(f"Unsupported UV mode '{mode}'. Expected: box, planar, cylindrical, none.")


def export_uv_svg(parts: list[MeshPart], output_path: str | Path, size: int = 1024) -> Path:
    """Render a clean, watermark-free SVG UV wireframe sheet for visual inspection."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    stroke_colors = ["#38bdf8", "#f97316", "#34d399", "#fbbf24", "#a78bfa", "#e2e8f0"]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">',
        f'  <rect width="{size}" height="{size}" fill="#0f172a"/>',
    ]
    # Subtle 10x10 grid
    step = size / 10.0
    for i in range(1, 10):
        pos = round(i * step, 2)
        lines.append(
            f'  <line x1="{pos}" y1="0" x2="{pos}" y2="{size}" stroke="#1e293b" stroke-width="1"/>'
        )
        lines.append(
            f'  <line x1="0" y1="{pos}" x2="{size}" y2="{pos}" stroke="#1e293b" stroke-width="1"/>'
        )

    for idx, p in enumerate(parts):
        if p.uvs is None or p.triangle_count == 0:
            continue
        color = stroke_colors[idx % len(stroke_colors)]
        uvs = p.uvs
        # Cap SVG paths if extremely dense while still showing representative structure
        tris = p.indices
        if tris.shape[0] > 8000:
            stride = max(1, tris.shape[0] // 8000)
            tris = tris[::stride]
        path_cmds: list[str] = []
        for a, b, c in tris.tolist():
            x0, y0 = uvs[a, 0] * size, (1.0 - uvs[a, 1]) * size
            x1, y1 = uvs[b, 0] * size, (1.0 - uvs[b, 1]) * size
            x2, y2 = uvs[c, 0] * size, (1.0 - uvs[c, 1]) * size
            path_cmds.append(f"M{x0:.1f},{y0:.1f}L{x1:.1f},{y1:.1f}L{x2:.1f},{y2:.1f}Z")
        d = "".join(path_cmds)
        lines.append(
            f'  <path d="{d}" fill="{color}" fill-opacity="0.10" stroke="{color}" stroke-width="0.65" stroke-opacity="0.72"/>'
        )

    lines.append("</svg>")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
