"""Spec-compliant glTF 2.0 binary (.glb) writer — zero external 3D dependencies."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .models import MeshPart

_GLB_MAGIC = 0x46546C67  # b"glTF"
_GLB_VERSION = 2
_CHUNK_JSON = 0x4E4F534A  # b"JSON"
_CHUNK_BIN = 0x004E4942  # b"BIN\x00"

_ARRAY_BUFFER = 34962
_ELEMENT_ARRAY_BUFFER = 34963
_UNSIGNED_SHORT = 5123
_UNSIGNED_INT = 5125
_FLOAT = 5126


def _pad4(data: bytearray, pad_byte: bytes) -> None:
    rem = len(data) % 4
    if rem:
        data.extend(pad_byte * (4 - rem))


def write_glb(parts: list[MeshPart], output_path: str | Path) -> int:
    """Write one or more MeshPart objects into a spec-compliant glTF 2.0 .glb binary.

    Returns total written byte size.
    """
    valid_parts = [p for p in parts if p.triangle_count > 0 and p.vertex_count > 0]
    if not valid_parts:
        raise ValueError("Cannot write GLB: no non-empty mesh parts provided.")

    bin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []

    def _append_view(raw: bytes, target: int) -> int:
        _pad4(bin_buf, b"\x00")
        offset = len(bin_buf)
        bin_buf.extend(raw)
        view_idx = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": len(raw),
                "target": target,
            }
        )
        return view_idx

    for part in valid_parts:
        mat_idx = len(materials)
        r, g, b, a = [float(np.clip(c, 0.0, 1.0)) for c in part.material.base_color]
        materials.append(
            {
                "name": part.material.name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [round(r, 5), round(g, 5), round(b, 5), round(a, 5)],
                    "metallicFactor": round(float(np.clip(part.material.metallic, 0.0, 1.0)), 4),
                    "roughnessFactor": round(float(np.clip(part.material.roughness, 0.0, 1.0)), 4),
                },
                "doubleSided": False,
            }
        )

        # POSITION
        pos = np.ascontiguousarray(part.vertices, dtype="<f4")
        pos_view = _append_view(pos.tobytes(), _ARRAY_BUFFER)
        pos_min = [float(x) for x in pos.min(axis=0)]
        pos_max = [float(x) for x in pos.max(axis=0)]
        pos_acc = len(accessors)
        accessors.append(
            {
                "bufferView": pos_view,
                "componentType": _FLOAT,
                "count": int(pos.shape[0]),
                "type": "VEC3",
                "min": pos_min,
                "max": pos_max,
            }
        )

        attributes: dict[str, int] = {"POSITION": pos_acc}

        # NORMAL
        if part.normals is not None and part.normals.shape == pos.shape:
            norms = np.ascontiguousarray(part.normals, dtype="<f4")
            n_view = _append_view(norms.tobytes(), _ARRAY_BUFFER)
            n_acc = len(accessors)
            accessors.append(
                {
                    "bufferView": n_view,
                    "componentType": _FLOAT,
                    "count": int(norms.shape[0]),
                    "type": "VEC3",
                }
            )
            attributes["NORMAL"] = n_acc

        # TEXCOORD_0
        if part.uvs is not None and part.uvs.shape[0] == pos.shape[0]:
            uvs = np.ascontiguousarray(part.uvs, dtype="<f4")
            uv_view = _append_view(uvs.tobytes(), _ARRAY_BUFFER)
            uv_acc = len(accessors)
            accessors.append(
                {
                    "bufferView": uv_view,
                    "componentType": _FLOAT,
                    "count": int(uvs.shape[0]),
                    "type": "VEC2",
                }
            )
            attributes["TEXCOORD_0"] = uv_acc

        # INDICES
        flat_idx = part.indices.reshape(-1)
        if pos.shape[0] <= 65535:
            idx_arr = np.ascontiguousarray(flat_idx, dtype="<u2")
            idx_comp = _UNSIGNED_SHORT
        else:
            idx_arr = np.ascontiguousarray(flat_idx, dtype="<u4")
            idx_comp = _UNSIGNED_INT

        idx_view = _append_view(idx_arr.tobytes(), _ELEMENT_ARRAY_BUFFER)
        idx_acc = len(accessors)
        accessors.append(
            {
                "bufferView": idx_view,
                "componentType": idx_comp,
                "count": int(idx_arr.shape[0]),
                "type": "SCALAR",
            }
        )

        mesh_idx = len(meshes)
        meshes.append(
            {
                "name": part.name,
                "primitives": [
                    {
                        "attributes": attributes,
                        "indices": idx_acc,
                        "material": mat_idx,
                        "mode": 4,
                    }
                ],
            }
        )

        nodes.append({"name": part.name, "mesh": mesh_idx})

    _pad4(bin_buf, b"\x00")

    gltf_doc: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "cad2glb 0.1.0",
        },
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }

    json_bytes = bytearray(
        json.dumps(gltf_doc, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    )
    _pad4(json_bytes, b" ")

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<III", _GLB_MAGIC, _GLB_VERSION, total_length)
    json_header = struct.pack("<II", len(json_bytes), _CHUNK_JSON)
    bin_header = struct.pack("<II", len(bin_buf), _CHUNK_BIN)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(header)
        f.write(json_header)
        f.write(json_bytes)
        f.write(bin_header)
        f.write(bin_buf)

    return total_length
