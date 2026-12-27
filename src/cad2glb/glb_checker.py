"""Standalone GLB 2.0 binary reader & game-engine re-import preflight gate."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .models import CheckFinding, CheckReport, EngineTarget, Severity

_GLB_MAGIC = 0x46546C67
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942

_COMP_DTYPE = {
    5120: np.dtype("<i1"),
    5121: np.dtype("<u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}

_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

ENGINE_BUDGETS: dict[EngineTarget, dict[str, int]] = {
    EngineTarget.GODOT: {
        "max_triangles": 100_000,
        "max_draw_calls": 32,
        "max_materials": 16,
        "max_file_bytes": 25 * 1024 * 1024,
    },
    EngineTarget.UNITY: {
        "max_triangles": 100_000,
        "max_draw_calls": 32,
        "max_materials": 16,
        "max_file_bytes": 25 * 1024 * 1024,
    },
    EngineTarget.THREEJS: {
        "max_triangles": 50_000,
        "max_draw_calls": 16,
        "max_materials": 12,
        "max_file_bytes": 10 * 1024 * 1024,
    },
    EngineTarget.WEBGPU: {
        "max_triangles": 75_000,
        "max_draw_calls": 24,
        "max_materials": 16,
        "max_file_bytes": 15 * 1024 * 1024,
    },
    EngineTarget.GENERIC: {
        "max_triangles": 250_000,
        "max_draw_calls": 64,
        "max_materials": 32,
        "max_file_bytes": 50 * 1024 * 1024,
    },
}


def _quat_to_mat3(q: list[float]) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 1e-12:
        x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _node_local_matrix(node: dict[str, Any]) -> tuple[np.ndarray, list[float]]:
    """Return (4x4 column-vector matrix, extracted scale [sx, sy, sz])."""
    if "matrix" in node and len(node["matrix"]) == 16:
        # glTF stores 4x4 matrices in column-major order
        m = np.asarray(node["matrix"], dtype=np.float64).reshape((4, 4), order="F")
        sx = float(np.linalg.norm(m[:3, 0]))
        sy = float(np.linalg.norm(m[:3, 1]))
        sz = float(np.linalg.norm(m[:3, 2]))
        if np.linalg.det(m[:3, :3]) < 0:
            sz = -sz
        return m, [sx, sy, sz]

    t = [float(v) for v in node.get("translation", [0.0, 0.0, 0.0])]
    r = [float(v) for v in node.get("rotation", [0.0, 0.0, 0.0, 1.0])]
    s = [float(v) for v in node.get("scale", [1.0, 1.0, 1.0])]

    m = np.eye(4, dtype=np.float64)
    rot = _quat_to_mat3(r)
    m[:3, :3] = rot @ np.diag(s)
    m[:3, 3] = t
    return m, s


def _read_accessor(doc: dict[str, Any], bin_data: bytes, accessor_index: int) -> np.ndarray:
    acc = doc["accessors"][accessor_index]
    bv = doc["bufferViews"][acc["bufferView"]]
    comp_type = int(acc["componentType"])
    dtype = _COMP_DTYPE[comp_type]
    n_comp = _TYPE_COUNT[acc["type"]]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 0))
    item_bytes = dtype.itemsize * n_comp

    if stride == 0 or stride == item_bytes:
        raw = bin_data[offset : offset + count * item_bytes]
        arr = np.frombuffer(raw, dtype=dtype, count=count * n_comp)
        return arr.reshape((count, n_comp)) if n_comp > 1 else arr

    # Interleaved bufferView
    out = np.empty((count, n_comp), dtype=dtype)
    for i in range(count):
        start = offset + i * stride
        out[i] = np.frombuffer(bin_data[start : start + item_bytes], dtype=dtype, count=n_comp)
    return out if n_comp > 1 else out.reshape(-1)


def parse_glb(path: str | Path) -> tuple[dict[str, Any], bytes]:
    """Parse a .glb binary file into (gltf_json_dict, bin_chunk_bytes)."""
    p = Path(path)
    data = p.read_bytes()
    if len(data) < 12:
        raise ValueError("File is smaller than 12-byte GLB header.")
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    if magic != _GLB_MAGIC:
        raise ValueError(f"Invalid GLB magic header: 0x{magic:08X}")
    if version != 2:
        raise ValueError(f"Unsupported glTF version: {version} (expected 2)")
    if total_len != len(data):
        raise ValueError(f"GLB length mismatch: header={total_len}, actual={len(data)}")

    offset = 12
    json_doc: dict[str, Any] | None = None
    bin_bytes = b""

    while offset + 8 <= len(data):
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if offset + chunk_len > len(data):
            raise ValueError("Truncated GLB chunk.")
        chunk_data = data[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == _CHUNK_JSON and json_doc is None:
            json_doc = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == _CHUNK_BIN and not bin_bytes:
            bin_bytes = chunk_data

    if json_doc is None:
        raise ValueError("GLB contains no JSON chunk.")
    return json_doc, bin_bytes


def check_glb(
    path: str | Path,
    target: EngineTarget | str = EngineTarget.GODOT,
) -> CheckReport:
    """Run a full game-engine re-import preflight check on a .glb file."""
    p = Path(path)
    eng = EngineTarget(target) if isinstance(target, str) else target
    findings: list[CheckFinding] = []

    if not p.exists():
        findings.append(
            CheckFinding("FILE_NOT_FOUND", Severity.FAIL, f"GLB file does not exist: {p}")
        )
        return CheckReport(
            path=str(p),
            target=eng,
            status=Severity.FAIL,
            file_size_bytes=0,
            node_count=0,
            mesh_count=0,
            primitive_count=0,
            material_count=0,
            vertex_count=0,
            triangle_count=0,
            bbox_min=(0.0, 0.0, 0.0),
            bbox_max=(0.0, 0.0, 0.0),
            size_m=(0.0, 0.0, 0.0),
            has_uvs=False,
            has_normals=False,
            findings=findings,
        )

    file_size = p.stat().st_size
    try:
        doc, bin_data = parse_glb(p)
    except Exception as exc:
        findings.append(
            CheckFinding("GLB_INVALID_BINARY", Severity.FAIL, f"Invalid GLB binary: {exc}")
        )
        return CheckReport(
            path=str(p),
            target=eng,
            status=Severity.FAIL,
            file_size_bytes=file_size,
            node_count=0,
            mesh_count=0,
            primitive_count=0,
            material_count=0,
            vertex_count=0,
            triangle_count=0,
            bbox_min=(0.0, 0.0, 0.0),
            bbox_max=(0.0, 0.0, 0.0),
            size_m=(0.0, 0.0, 0.0),
            has_uvs=False,
            has_normals=False,
            findings=findings,
        )

    nodes = doc.get("nodes", [])
    meshes = doc.get("meshes", [])
    materials = doc.get("materials", [])
    scenes = doc.get("scenes", [])
    scene_idx = int(doc.get("scene", 0))
    root_nodes = (
        scenes[scene_idx].get("nodes", [])
        if scenes and 0 <= scene_idx < len(scenes)
        else list(range(len(nodes)))
    )

    # Walk scene graph for world transforms and scale traps
    world_mats: dict[int, np.ndarray] = {}
    non_unit_nodes: list[str] = []
    negative_scale_nodes: list[str] = []

    def _visit(node_idx: int, parent_mat: np.ndarray) -> None:
        if node_idx < 0 or node_idx >= len(nodes):
            return
        node = nodes[node_idx]
        local_mat, local_scale = _node_local_matrix(node)
        world = parent_mat @ local_mat
        world_mats[node_idx] = world
        nname = node.get("name", f"node_{node_idx}")

        if any(abs(abs(sv) - 1.0) > 1e-3 for sv in local_scale):
            non_unit_nodes.append(
                f"{nname}({local_scale[0]:.3g},{local_scale[1]:.3g},{local_scale[2]:.3g})"
            )
        if float(np.linalg.det(world[:3, :3])) < -1e-6:
            negative_scale_nodes.append(nname)

        for child in node.get("children", []):
            _visit(int(child), world)

    for rn in root_nodes:
        _visit(int(rn), np.eye(4, dtype=np.float64))

    if non_unit_nodes:
        findings.append(
            CheckFinding(
                "NON_UNIT_SCALE",
                Severity.WARN,
                f"Unapplied non-unit node scale detected on {len(non_unit_nodes)} node(s): {', '.join(non_unit_nodes[:4])}",
                {"nodes": non_unit_nodes},
            )
        )
    if negative_scale_nodes:
        findings.append(
            CheckFinding(
                "NEGATIVE_SCALE",
                Severity.FAIL,
                f"Negative/mirrored transform determinant on {len(negative_scale_nodes)} node(s) — normals will invert in game engines.",
                {"nodes": negative_scale_nodes},
            )
        )

    total_verts = 0
    total_tris = 0
    total_prims = 0
    total_degen = 0
    missing_uv_prims = 0
    missing_norm_prims = 0
    non_finite_found = False

    world_mins: list[np.ndarray] = []
    world_maxs: list[np.ndarray] = []

    # Map mesh -> list of world matrices (in case a mesh is instanced or referenced by a node)
    mesh_instances: list[tuple[int, np.ndarray]] = []
    for nidx, wmat in world_mats.items():
        node = nodes[nidx]
        if "mesh" in node:
            mesh_instances.append((int(node["mesh"]), wmat))
    if not mesh_instances:
        for midx in range(len(meshes)):
            mesh_instances.append((midx, np.eye(4, dtype=np.float64)))

    for midx, wmat in mesh_instances:
        mesh = meshes[midx]
        for prim in mesh.get("primitives", []):
            total_prims += 1
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                findings.append(
                    CheckFinding(
                        "MISSING_POSITION",
                        Severity.FAIL,
                        f"Mesh {midx} primitive missing POSITION attribute.",
                    )
                )
                continue

            pos = _read_accessor(doc, bin_data, int(attrs["POSITION"])).astype(np.float64)
            total_verts += int(pos.shape[0])

            if not np.isfinite(pos).all():
                non_finite_found = True

            if "NORMAL" not in attrs:
                missing_norm_prims += 1
            else:
                nrm = _read_accessor(doc, bin_data, int(attrs["NORMAL"]))
                if not np.isfinite(nrm).all():
                    non_finite_found = True

            if "TEXCOORD_0" not in attrs:
                missing_uv_prims += 1
            else:
                uv = _read_accessor(doc, bin_data, int(attrs["TEXCOORD_0"]))
                if not np.isfinite(uv).all():
                    non_finite_found = True

            # Transform positions to world space
            ones = np.ones((pos.shape[0], 1), dtype=np.float64)
            wpos = (np.hstack([pos, ones]) @ wmat.T)[:, :3]
            if wpos.size > 0 and np.isfinite(wpos).all():
                world_mins.append(wpos.min(axis=0))
                world_maxs.append(wpos.max(axis=0))

            # Triangles & degenerate check
            if "indices" in prim:
                idx = (
                    _read_accessor(doc, bin_data, int(prim["indices"])).astype(np.int64).reshape(-1)
                )
                n_tris = idx.shape[0] // 3
                tris = idx[: n_tris * 3].reshape(n_tris, 3)
            else:
                n_tris = pos.shape[0] // 3
                tris = np.arange(n_tris * 3, dtype=np.int64).reshape(n_tris, 3)

            total_tris += n_tris
            if n_tris > 0 and np.isfinite(wpos).all():
                v0 = wpos[tris[:, 0]]
                v1 = wpos[tris[:, 1]]
                v2 = wpos[tris[:, 2]]
                area2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
                total_degen += int(np.count_nonzero(area2 <= 1e-12))

    if non_finite_found:
        findings.append(
            CheckFinding(
                "NON_FINITE_ATTRIBUTES",
                Severity.FAIL,
                "Mesh contains NaN or Inf vertex attributes.",
            )
        )
    if missing_norm_prims > 0:
        findings.append(
            CheckFinding(
                "MISSING_NORMALS",
                Severity.FAIL,
                f"{missing_norm_prims}/{total_prims} primitive(s) missing NORMAL attribute.",
            )
        )
    if missing_uv_prims > 0:
        findings.append(
            CheckFinding(
                "MISSING_UVS",
                Severity.FAIL,
                f"{missing_uv_prims}/{total_prims} primitive(s) missing TEXCOORD_0 UVs — textures cannot map in {eng.value}.",
            )
        )

    if total_degen > 0 and total_tris > 0:
        ratio = total_degen / total_tris
        sev = Severity.FAIL if ratio >= 0.05 else Severity.WARN
        findings.append(
            CheckFinding(
                "DEGENERATE_TRIANGLES",
                sev,
                f"{total_degen} zero-area/degenerate triangle(s) ({ratio * 100:.2f}%).",
                {"count": total_degen, "ratio": round(ratio, 4)},
            )
        )

    if world_mins:
        bmin = np.min(np.vstack(world_mins), axis=0)
        bmax = np.max(np.vstack(world_maxs), axis=0)
    else:
        bmin = np.zeros(3, dtype=np.float64)
        bmax = np.zeros(3, dtype=np.float64)

    size = bmax - bmin
    max_ext = float(np.max(size)) if size.size else 0.0

    if max_ext > 20.0:
        findings.append(
            CheckFinding(
                "SCALE_TOO_LARGE_MM_TRAP",
                Severity.WARN,
                f"Asset max dimension is {max_ext:.2f} m — looks like unscaled millimeter CAD export (1000x too large for {eng.value}).",
                {"max_extent_m": round(max_ext, 4)},
            )
        )
    elif 0.0 < max_ext < 0.005:
        findings.append(
            CheckFinding(
                "SCALE_TOO_SMALL",
                Severity.WARN,
                f"Asset max dimension is {max_ext * 1000:.2f} mm — may appear microscopic in {eng.value}.",
                {"max_extent_m": round(max_ext, 6)},
            )
        )

    if max_ext > 0.0 and abs(float(bmin[1])) > max(0.05, max_ext * 0.15):
        findings.append(
            CheckFinding(
                "PIVOT_UNGROUNDED",
                Severity.WARN,
                f"Lowest vertex is at Y = {bmin[1]:.3f} m (not grounded on Y = 0 floor plane).",
                {"min_y": round(float(bmin[1]), 4)},
            )
        )

    # Engine budgets
    budget = ENGINE_BUDGETS[eng]
    if total_tris > budget["max_triangles"]:
        findings.append(
            CheckFinding(
                "BUDGET_TRIANGLES",
                Severity.WARN,
                f"Triangle count ({total_tris:,}) exceeds {eng.value} preset budget ({budget['max_triangles']:,}).",
            )
        )
    if total_prims > budget["max_draw_calls"]:
        findings.append(
            CheckFinding(
                "BUDGET_DRAW_CALLS",
                Severity.WARN,
                f"Draw calls / primitives ({total_prims}) exceed {eng.value} preset budget ({budget['max_draw_calls']}).",
            )
        )
    if len(materials) > budget["max_materials"]:
        findings.append(
            CheckFinding(
                "BUDGET_MATERIALS",
                Severity.WARN,
                f"Material count ({len(materials)}) exceeds {eng.value} preset budget ({budget['max_materials']}).",
            )
        )
    if file_size > budget["max_file_bytes"]:
        findings.append(
            CheckFinding(
                "BUDGET_FILE_SIZE",
                Severity.WARN,
                f"File size ({file_size / (1024 * 1024):.2f} MB) exceeds {eng.value} preset budget ({budget['max_file_bytes'] // (1024 * 1024)} MB).",
            )
        )

    if any(f.severity == Severity.FAIL for f in findings):
        overall = Severity.FAIL
    elif any(f.severity == Severity.WARN for f in findings):
        overall = Severity.WARN
    else:
        overall = Severity.PASS

    return CheckReport(
        path=str(p),
        target=eng,
        status=overall,
        file_size_bytes=file_size,
        node_count=len(nodes),
        mesh_count=len(meshes),
        primitive_count=total_prims,
        material_count=len(materials),
        vertex_count=total_verts,
        triangle_count=total_tris,
        bbox_min=(round(float(bmin[0]), 5), round(float(bmin[1]), 5), round(float(bmin[2]), 5)),
        bbox_max=(round(float(bmax[0]), 5), round(float(bmax[1]), 5), round(float(bmax[2]), 5)),
        size_m=(round(float(size[0]), 5), round(float(size[1]), 5), round(float(size[2]), 5)),
        has_uvs=(total_prims > 0 and missing_uv_prims == 0),
        has_normals=(total_prims > 0 and missing_norm_prims == 0),
        findings=findings,
    )
