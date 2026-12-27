"""Spec-compliant 3MF (.3mf) parser supporting multi-object scenes, transforms, and base materials."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

from ..models import MeshPart, PBRMaterial

_MODEL_NS = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
_RELS_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_START_PART_TYPE = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"

_UNIT_TO_METERS = {
    "micron": 1e-6,
    "millimeter": 1e-3,
    "centimeter": 1e-2,
    "inch": 0.0254,
    "foot": 0.3048,
    "meter": 1.0,
}


def _srgb_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def _parse_hex_color(value: str) -> tuple[float, float, float, float]:
    s = value.strip().lstrip("#")
    if len(s) == 6:
        r = int(s[0:2], 16) / 255.0
        g = int(s[2:4], 16) / 255.0
        b = int(s[4:6], 16) / 255.0
        return (_srgb_to_linear(r), _srgb_to_linear(g), _srgb_to_linear(b), 1.0)
    if len(s) == 8:
        r = int(s[0:2], 16) / 255.0
        g = int(s[2:4], 16) / 255.0
        b = int(s[4:6], 16) / 255.0
        a = int(s[6:8], 16) / 255.0
        return (_srgb_to_linear(r), _srgb_to_linear(g), _srgb_to_linear(b), a)
    return (0.78, 0.80, 0.84, 1.0)


def _parse_3mf_transform(attr: str | None) -> np.ndarray:
    """Parse a 3MF 12-float row-vector 4x3 affine transform into a 4x4 column-vector matrix."""
    mat = np.eye(4, dtype=np.float64)
    if not attr:
        return mat
    vals = [float(x) for x in attr.split()]
    if len(vals) != 12:
        return mat
    # 3MF spec: [m00 m01 m02 m10 m11 m12 m20 m21 m22 m30 m31 m32]
    # Applied to row vector [x y z 1]: x' = x*m00 + y*m10 + z*m20 + m30
    mat[0, 0], mat[1, 0], mat[2, 0] = vals[0], vals[1], vals[2]
    mat[0, 1], mat[1, 1], mat[2, 1] = vals[3], vals[4], vals[5]
    mat[0, 2], mat[1, 2], mat[2, 2] = vals[6], vals[7], vals[8]
    mat[0, 3], mat[1, 3], mat[2, 3] = vals[9], vals[10], vals[11]
    return mat


def _find_model_entry(zf: zipfile.ZipFile) -> str:
    if "_rels/.rels" in zf.namelist():
        rels_root = ET.fromstring(zf.read("_rels/.rels"))
        for rel in rels_root.findall(f"{{{_RELS_NS}}}Relationship"):
            if rel.attrib.get("Type") == _START_PART_TYPE:
                target = rel.attrib.get("Target", "").lstrip("/")
                if target in zf.namelist():
                    return target
    for name in zf.namelist():
        if name.lower().endswith(".model"):
            return name
    raise ValueError("Invalid 3MF archive: no .model XML file found.")


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def load_3mf(path: str | Path) -> list[MeshPart]:
    """Load a .3mf archive into MeshPart instances, preserving object names, transforms, and base materials."""
    p = Path(path)
    if not zipfile.is_zipfile(p):
        raise ValueError(f"Invalid 3MF file (not a ZIP archive): {p}")

    with zipfile.ZipFile(p, "r") as zf:
        model_entry = _find_model_entry(zf)
        xml_bytes = zf.read(model_entry)

    root = ET.fromstring(xml_bytes)
    unit_name = root.attrib.get("unit", "millimeter").lower()
    # Normalize every declared 3MF unit to millimeters, including transform translations.
    if unit_name not in _UNIT_TO_METERS:
        raise ValueError(f"Unsupported 3MF unit: {unit_name}")
    unit_to_m = _UNIT_TO_METERS[unit_name]
    coord_scale_to_mm = unit_to_m / 1e-3

    def _scaled_transform(attr: str | None) -> np.ndarray:
        matrix = _parse_3mf_transform(attr)
        matrix[:3, 3] *= coord_scale_to_mm
        return matrix

    # Parse base materials: map pid -> list[PBRMaterial]
    materials_by_pid: dict[str, list[PBRMaterial]] = {}
    objects_by_id: dict[str, dict] = {}

    resources = None
    build = None
    for child in root:
        tag = _strip_ns(child.tag)
        if tag == "resources":
            resources = child
        elif tag == "build":
            build = child

    if resources is None:
        raise ValueError("Invalid 3MF model: missing <resources> section.")

    for elem in resources:
        tag = _strip_ns(elem.tag)
        if tag == "basematerials":
            pid = elem.attrib.get("id", "")
            mats: list[PBRMaterial] = []
            for base in elem:
                if _strip_ns(base.tag) == "base":
                    mname = base.attrib.get("name", f"mat_{pid}_{len(mats)}")
                    color = _parse_hex_color(base.attrib.get("displaycolor", "#C7CCD6"))
                    mats.append(PBRMaterial(name=mname, base_color=color))
            materials_by_pid[pid] = mats
        elif tag == "object":
            oid = elem.attrib.get("id", "")
            oname = elem.attrib.get("name", f"object_{oid}")
            obj_pid = elem.attrib.get("pid")
            obj_pindex = int(elem.attrib["pindex"]) if "pindex" in elem.attrib else None

            mesh_verts: list[tuple[float, float, float]] = []
            mesh_tris: list[tuple[int, int, int, str | None, int | None]] = []
            components: list[tuple[str, np.ndarray]] = []

            for sub in elem:
                stag = _strip_ns(sub.tag)
                if stag == "mesh":
                    for mchild in sub:
                        mtag = _strip_ns(mchild.tag)
                        if mtag == "vertices":
                            for v in mchild:
                                if _strip_ns(v.tag) == "vertex":
                                    mesh_verts.append(
                                        (
                                            float(v.attrib["x"]) * coord_scale_to_mm,
                                            float(v.attrib["y"]) * coord_scale_to_mm,
                                            float(v.attrib["z"]) * coord_scale_to_mm,
                                        )
                                    )
                        elif mtag == "triangles":
                            for t in mchild:
                                if _strip_ns(t.tag) == "triangle":
                                    tpid = t.attrib.get("pid", obj_pid)
                                    tpidx = int(t.attrib["p1"]) if "p1" in t.attrib else obj_pindex
                                    mesh_tris.append(
                                        (
                                            int(t.attrib["v1"]),
                                            int(t.attrib["v2"]),
                                            int(t.attrib["v3"]),
                                            tpid,
                                            tpidx,
                                        )
                                    )
                elif stag == "components":
                    for comp in sub:
                        if _strip_ns(comp.tag) == "component":
                            ref_id = comp.attrib.get("objectid", "")
                            xform = _scaled_transform(comp.attrib.get("transform"))
                            components.append((ref_id, xform))

            objects_by_id[oid] = {
                "name": oname,
                "verts": mesh_verts,
                "tris": mesh_tris,
                "components": components,
                "pid": obj_pid,
                "pindex": obj_pindex,
            }

    parts: list[MeshPart] = []

    def _resolve_material(pid: str | None, pindex: int | None, fallback_name: str) -> PBRMaterial:
        if pid and pid in materials_by_pid and pindex is not None:
            mats = materials_by_pid[pid]
            if 0 <= pindex < len(mats):
                m = mats[pindex]
                return PBRMaterial(
                    name=m.name,
                    base_color=m.base_color,
                    metallic=m.metallic,
                    roughness=m.roughness,
                )
        return PBRMaterial(name=f"{fallback_name}_mat")

    def _emit_object(oid: str, parent_xform: np.ndarray, prefix: str = "") -> None:
        obj = objects_by_id.get(oid)
        if obj is None:
            return
        name = f"{prefix}{obj['name']}" if prefix else obj["name"]
        if obj["verts"] and obj["tris"]:
            verts = np.asarray(obj["verts"], dtype=np.float64)
            # Apply affine transform
            ones = np.ones((verts.shape[0], 1), dtype=np.float64)
            hom = np.hstack([verts, ones])
            transformed = (hom @ parent_xform.T)[:, :3].astype(np.float32)

            # Group triangles by (pid, pindex) so multi-color 3MF splits cleanly by material
            groups: dict[tuple[str | None, int | None], list[tuple[int, int, int]]] = {}
            for v1, v2, v3, tpid, tpidx in obj["tris"]:
                groups.setdefault((tpid, tpidx), []).append((v1, v2, v3))

            det = float(np.linalg.det(parent_xform[:3, :3]))
            for idx, ((gpid, gpidx), gtris) in enumerate(groups.items()):
                tri_arr = np.asarray(gtris, dtype=np.uint32)
                if det < 0:
                    tri_arr = tri_arr[:, [0, 2, 1]]
                # Compact vertices for this group
                used = np.unique(tri_arr)
                remap = np.empty(transformed.shape[0], dtype=np.uint32)
                remap[used] = np.arange(used.shape[0], dtype=np.uint32)
                sub_verts = transformed[used]
                sub_tris = remap[tri_arr]
                part_name = name if len(groups) == 1 else f"{name}_mat{idx}"
                mat = _resolve_material(gpid, gpidx, part_name)
                parts.append(
                    MeshPart(
                        name=part_name,
                        vertices=sub_verts,
                        indices=sub_tris,
                        material=mat,
                    )
                )

        for ref_id, comp_xform in obj["components"]:
            _emit_object(ref_id, parent_xform @ comp_xform, prefix=f"{name}_")

    if build is not None:
        items = [c for c in build if _strip_ns(c.tag) == "item"]
    else:
        items = []

    if items:
        for item in items:
            oid = item.attrib.get("objectid", "")
            xform = _scaled_transform(item.attrib.get("transform"))
            _emit_object(oid, xform)
    else:
        for oid in objects_by_id:
            _emit_object(oid, np.eye(4, dtype=np.float64))

    if not parts:
        raise ValueError("3MF file contains no renderable mesh triangles.")
    return parts
