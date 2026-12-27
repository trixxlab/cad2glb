"""Geometry processing: welding, degenerate cleanup, connected-component splitting,
CAD-to-game-engine normalization (units, Z-up->Y-up, pivot grounding), and crease normals.
"""

from __future__ import annotations

import math

import numpy as np

from .models import MeshPart, PBRMaterial

_UNIT_SCALES = {
    "mm": 0.001,
    "cm": 0.01,
    "in": 0.0254,
    "m": 1.0,
}

# Clean studio material palette for multi-part auto-coloring (linear RGB)
AUTO_PALETTE: list[tuple[float, float, float, float]] = [
    (0.18, 0.42, 0.78, 1.0),  # Cobalt steel
    (0.84, 0.34, 0.14, 1.0),  # Signal terracotta
    (0.14, 0.62, 0.48, 1.0),  # Jade alloy
    (0.76, 0.58, 0.16, 1.0),  # Brushed brass
    (0.46, 0.32, 0.74, 1.0),  # Anodized violet
    (0.68, 0.72, 0.76, 1.0),  # Matte aluminum
]


def remove_degenerate_triangles(
    vertices: np.ndarray,
    indices: np.ndarray,
    area_eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Remove non-finite, collapsed, or zero-area triangles and compact vertices."""
    if indices.size == 0 or vertices.size == 0:
        return vertices.astype(np.float32), indices.astype(np.uint32), 0

    verts = np.asarray(vertices, dtype=np.float32)
    tris = np.asarray(indices, dtype=np.uint32).reshape(-1, 3)

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]

    finite_mask = (
        np.isfinite(v0).all(axis=1) & np.isfinite(v1).all(axis=1) & np.isfinite(v2).all(axis=1)
    )
    distinct_mask = (
        (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
    )

    # Keep invalid coordinates out of arithmetic; finite_mask removes those triangles below.
    safe_v0 = np.where(finite_mask[:, None], v0, 0.0)
    safe_v1 = np.where(finite_mask[:, None], v1, 0.0)
    safe_v2 = np.where(finite_mask[:, None], v2, 0.0)
    cross = np.cross(safe_v1 - safe_v0, safe_v2 - safe_v0)
    double_area = np.linalg.norm(cross, axis=1)
    area_mask = double_area > (2.0 * area_eps)

    valid = finite_mask & distinct_mask & area_mask
    removed = int(tris.shape[0] - np.count_nonzero(valid))
    if removed == 0:
        return verts, tris, 0

    kept_tris = tris[valid]
    if kept_tris.size == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32), removed

    used = np.unique(kept_tris)
    remap = np.empty(verts.shape[0], dtype=np.uint32)
    remap[used] = np.arange(used.shape[0], dtype=np.uint32)
    return verts[used], remap[kept_tris], removed


def weld_vertices(
    vertices: np.ndarray,
    indices: np.ndarray,
    epsilon: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Weld coincident vertices within spatial quantization epsilon."""
    if vertices.size == 0 or indices.size == 0:
        return vertices.astype(np.float32), indices.astype(np.uint32)

    eps = max(float(epsilon), 1e-9)
    quantized = np.round(vertices.astype(np.float64) / eps).astype(np.int64)
    _, unique_idx, inverse = np.unique(quantized, axis=0, return_index=True, return_inverse=True)
    welded_verts = vertices[unique_idx].astype(np.float32)
    welded_tris = inverse[indices].astype(np.uint32).reshape(-1, 3)
    return welded_verts, welded_tris


def split_connected_components(part: MeshPart, epsilon: float = 1e-5) -> list[MeshPart]:
    """Split a MeshPart into disconnected manifold/shell components via union-find."""
    if part.triangle_count == 0:
        return []

    verts, tris = weld_vertices(part.vertices, part.indices, epsilon=epsilon)
    n_verts = verts.shape[0]
    parent = np.arange(n_verts, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for t0, t1, t2 in tris.tolist():
        union(t0, t1)
        union(t1, t2)

    # Flatten parents
    roots = np.empty(n_verts, dtype=np.int32)
    for i in range(n_verts):
        roots[i] = find(i)

    tri_roots = roots[tris[:, 0]]
    unique_roots, counts = np.unique(tri_roots, return_counts=True)
    if unique_roots.shape[0] <= 1:
        return [
            MeshPart(
                name=part.name,
                vertices=verts,
                indices=tris,
                material=part.material,
            )
        ]

    # Sort largest component first for deterministic naming
    order = np.argsort(-counts)
    out: list[MeshPart] = []
    for idx, root_id in enumerate(unique_roots[order]):
        mask = tri_roots == root_id
        sub_tris = tris[mask]
        used = np.unique(sub_tris)
        remap = np.empty(n_verts, dtype=np.uint32)
        remap[used] = np.arange(used.shape[0], dtype=np.uint32)
        sub_name = f"{part.name}_part{idx + 1:02d}"
        out.append(
            MeshPart(
                name=sub_name,
                vertices=verts[used],
                indices=remap[sub_tris],
                material=PBRMaterial(
                    name=f"{sub_name}_mat",
                    base_color=part.material.base_color,
                    metallic=part.material.metallic,
                    roughness=part.material.roughness,
                ),
            )
        )
    return out


def global_bounds(parts: list[MeshPart]) -> tuple[np.ndarray, np.ndarray]:
    """Compute world bounding box across all MeshParts."""
    mins = []
    maxs = []
    for p in parts:
        if p.vertices.size > 0:
            lo, hi = p.bounds()
            mins.append(lo)
            maxs.append(hi)
    if not mins:
        z = np.zeros(3, dtype=np.float32)
        return z, z
    return np.min(np.vstack(mins), axis=0), np.max(np.vstack(maxs), axis=0)


def detect_unit_scale(parts: list[MeshPart], units: str = "auto") -> tuple[str, float]:
    """Determine scale factor to convert CAD coordinates to meters."""
    u = units.lower().strip()
    if u in _UNIT_SCALES:
        return u, _UNIT_SCALES[u]
    if u != "auto":
        raise ValueError(f"Unsupported units '{units}'. Expected: auto, mm, cm, in, m.")

    lo, hi = global_bounds(parts)
    max_extent = float(np.max(hi - lo))
    if max_extent > 15.0:
        # Typical CAD/3D-print exports (Claude 3D Builds, Fusion, OpenSCAD) are in millimeters
        return "mm (auto)", 0.001
    return "m (auto)", 1.0


def apply_coordinate_normalization(
    parts: list[MeshPart],
    scale_factor: float,
    up_axis: str = "z",
    pivot: str = "bottom-center",
) -> None:
    """Apply unit scaling, Z-up->Y-up rotation (right-handed, det=+1), and pivot grounding in-place."""
    up = up_axis.lower().strip()
    if up not in ("z", "y"):
        raise ValueError(f"Unsupported up_axis '{up_axis}'. Expected: z or y.")

    for p in parts:
        if p.vertices.size == 0:
            continue
        v = p.vertices.astype(np.float64) * float(scale_factor)
        if up == "z":
            # Rotate -90 deg around +X: (x, y, z) -> (x, z, -y), det = +1 (preserves CCW winding)
            rotated = np.empty_like(v)
            rotated[:, 0] = v[:, 0]
            rotated[:, 1] = v[:, 2]
            rotated[:, 2] = -v[:, 1]
            v = rotated
        p.vertices = v.astype(np.float32)

    piv = pivot.lower().strip()
    if piv in ("none", "origin"):
        return

    lo, hi = global_bounds(parts)
    center = 0.5 * (lo + hi)
    if piv == "bottom-center":
        shift = np.array([center[0], lo[1], center[2]], dtype=np.float32)
    elif piv == "center":
        shift = center.astype(np.float32)
    else:
        raise ValueError(
            f"Unsupported pivot '{pivot}'. Expected: bottom-center, center, origin, none."
        )

    for p in parts:
        if p.vertices.size > 0:
            p.vertices = (p.vertices - shift).astype(np.float32)


def compute_crease_normals(
    part: MeshPart,
    crease_angle_deg: float = 35.0,
    weld_epsilon: float = 1e-5,
) -> MeshPart:
    """Compute area-weighted smooth vertex normals split across edges sharper than crease_angle_deg.

    Returns a new MeshPart with per-corner split vertices ready for UV unwrapping or indexing.
    """
    if part.triangle_count == 0:
        return MeshPart(
            name=part.name,
            vertices=np.zeros((0, 3), dtype=np.float32),
            indices=np.zeros((0, 3), dtype=np.uint32),
            normals=np.zeros((0, 3), dtype=np.float32),
            material=part.material,
        )

    verts, tris = weld_vertices(part.vertices, part.indices, epsilon=weld_epsilon)
    n_tris = tris.shape[0]

    v0 = verts[tris[:, 0]].astype(np.float64)
    v1 = verts[tris[:, 1]].astype(np.float64)
    v2 = verts[tris[:, 2]].astype(np.float64)

    cross = np.cross(v1 - v0, v2 - v0)
    lengths = np.linalg.norm(cross, axis=1)
    safe_lengths = np.where(lengths > 1e-12, lengths, 1.0)
    face_normals = cross / safe_lengths[:, None]
    face_areas = 0.5 * lengths

    angle = float(crease_angle_deg)
    if angle <= 0.0:
        # Pure flat shading: unshared corners with face normals
        out_verts = verts[tris.reshape(-1)].astype(np.float32)
        out_normals = np.repeat(face_normals, 3, axis=0).astype(np.float32)
        out_indices = np.arange(n_tris * 3, dtype=np.uint32).reshape(n_tris, 3)
        return MeshPart(
            name=part.name,
            vertices=out_verts,
            indices=out_indices,
            normals=out_normals,
            material=part.material,
        )

    if angle >= 180.0:
        # Pure smooth shading across welded vertices
        accum = np.zeros((verts.shape[0], 3), dtype=np.float64)
        weighted = face_normals * face_areas[:, None]
        for k in range(3):
            np.add.at(accum, tris[:, k], weighted)
        norms = np.linalg.norm(accum, axis=1)
        safe = np.where(norms > 1e-12, norms, 1.0)
        smooth_n = (accum / safe[:, None]).astype(np.float32)
        return MeshPart(
            name=part.name,
            vertices=verts.astype(np.float32),
            indices=tris.astype(np.uint32),
            normals=smooth_n,
            material=part.material,
        )

    cos_thresh = math.cos(math.radians(angle))
    # Build compressed adjacency, preserving the original face order around each vertex.
    flat = tris.reshape(-1)
    order = np.argsort(flat, kind="stable")
    counts = np.bincount(flat, minlength=len(verts))
    offsets = np.zeros(len(verts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    adjacent_faces = order // 3

    corner_verts = verts[flat].astype(np.float32)
    corner_normals = np.repeat(face_normals, 3, axis=0).astype(np.float32)
    degrees = counts[flat]
    weighted_fn = face_normals * face_areas[:, None]

    # Group corners by valence and bound temporary memory for high-valence fan centers.
    for degree in np.unique(degrees):
        if degree <= 1:
            continue
        group = np.flatnonzero(degrees == degree)
        chunk_size = max(1, 100_000 // int(degree))
        slots = np.arange(degree, dtype=np.int64)
        for start in range(0, len(group), chunk_size):
            corners = group[start : start + chunk_size]
            faces = corners // 3
            neighbors = adjacent_faces[offsets[flat[corners], None] + slots[None, :]]
            dots = np.einsum("cdk,ck->cd", face_normals[neighbors], face_normals[faces])
            keep = dots >= cos_thresh
            acc = (weighted_fn[neighbors] * keep[:, :, None]).sum(axis=1)
            mag = np.linalg.norm(acc, axis=1)
            valid = mag > 1e-12
            corner_normals[corners[valid]] = (acc[valid] / mag[valid, None]).astype(np.float32)

    out_indices = np.arange(n_tris * 3, dtype=np.uint32).reshape(n_tris, 3)
    return MeshPart(
        name=part.name,
        vertices=corner_verts,
        indices=out_indices,
        normals=corner_normals,
        material=part.material,
    )


def deduplicate_vertex_attributes(part: MeshPart) -> MeshPart:
    """Compact vertices by deduplicating identical (position, normal, uv) tuples."""
    if part.triangle_count == 0 or part.vertex_count == 0:
        return part

    cols = [np.round(part.vertices.astype(np.float64) * 1e5).astype(np.int64)]
    if part.normals is not None:
        cols.append(np.round(part.normals.astype(np.float64) * 1e4).astype(np.int64))
    if part.uvs is not None:
        cols.append(np.round(part.uvs.astype(np.float64) * 1e5).astype(np.int64))

    key = np.hstack(cols)
    _, unique_idx, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    new_verts = part.vertices[unique_idx].astype(np.float32)
    new_norms = part.normals[unique_idx].astype(np.float32) if part.normals is not None else None
    new_uvs = part.uvs[unique_idx].astype(np.float32) if part.uvs is not None else None
    new_tris = inverse[part.indices].astype(np.uint32).reshape(-1, 3)

    return MeshPart(
        name=part.name,
        vertices=new_verts,
        indices=new_tris,
        normals=new_norms,
        uvs=new_uvs,
        material=part.material,
    )
