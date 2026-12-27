"""Typed data models for cad2glb conversion and GLB preflight checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class EngineTarget(str, Enum):
    GODOT = "godot"
    UNITY = "unity"
    THREEJS = "threejs"
    WEBGPU = "webgpu"
    GENERIC = "generic"


class Severity(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass
class PBRMaterial:
    name: str = "cad_material"
    base_color: tuple[float, float, float, float] = (0.78, 0.80, 0.84, 1.0)
    metallic: float = 0.08
    roughness: float = 0.55


@dataclass
class MeshPart:
    """In-memory triangle mesh part with optional normals and UVs."""

    name: str
    vertices: np.ndarray  # (N, 3) float32
    indices: np.ndarray  # (M, 3) uint32
    normals: np.ndarray | None = None  # (N, 3) float32
    uvs: np.ndarray | None = None  # (N, 2) float32
    material: PBRMaterial = field(default_factory=PBRMaterial)

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.indices.shape[0])

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self.vertices.size == 0:
            z = np.zeros(3, dtype=np.float32)
            return z, z
        return self.vertices.min(axis=0), self.vertices.max(axis=0)


@dataclass
class ConversionOptions:
    units: str = "auto"  # auto | mm | cm | in | m
    up_axis: str = "z"  # z | y
    pivot: str = "bottom-center"  # bottom-center | center | origin | none
    split_parts: bool = True
    crease_angle: float = 35.0
    uv_mode: str = "box"  # box | planar | cylindrical | none
    uv_padding: float = 0.015
    weld_epsilon: float = 1e-5
    target: EngineTarget = EngineTarget.GODOT
    metallic: float = 0.08
    roughness: float = 0.55
    color: tuple[float, float, float, float] | None = None
    auto_palette: bool = True
    verify_reimport: bool = True
    uv_preview_path: str | None = None


@dataclass
class PartSummary:
    name: str
    vertices: int
    triangles: int
    material: str
    base_color_hex: str
    size_m: tuple[float, float, float]
    has_normals: bool
    has_uvs: bool


@dataclass
class CheckFinding:
    code: str
    severity: Severity
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class CheckReport:
    path: str
    target: EngineTarget
    status: Severity
    file_size_bytes: int
    node_count: int
    mesh_count: int
    primitive_count: int
    material_count: int
    vertex_count: int
    triangle_count: int
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    size_m: tuple[float, float, float]
    has_uvs: bool
    has_normals: bool
    findings: list[CheckFinding] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        if self.status == Severity.FAIL:
            return 2
        if self.status == Severity.WARN:
            return 1
        return 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "target": self.target.value,
            "status": self.status.value,
            "file_size_bytes": self.file_size_bytes,
            "node_count": self.node_count,
            "mesh_count": self.mesh_count,
            "primitive_count": self.primitive_count,
            "material_count": self.material_count,
            "vertex_count": self.vertex_count,
            "triangle_count": self.triangle_count,
            "bbox_min": list(self.bbox_min),
            "bbox_max": list(self.bbox_max),
            "size_m": list(self.size_m),
            "has_uvs": self.has_uvs,
            "has_normals": self.has_normals,
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass
class ConversionReport:
    input_path: str
    output_path: str
    source_format: str
    detected_units: str
    scale_factor: float
    input_triangles: int
    output_triangles: int
    removed_degenerate: int
    parts: list[PartSummary]
    size_m: tuple[float, float, float]
    output_bytes: int
    elapsed_ms: float
    reimport_check: CheckReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_path": self.input_path,
            "output_path": self.output_path,
            "source_format": self.source_format,
            "detected_units": self.detected_units,
            "scale_factor": self.scale_factor,
            "input_triangles": self.input_triangles,
            "output_triangles": self.output_triangles,
            "removed_degenerate": self.removed_degenerate,
            "parts": [asdict(p) for p in self.parts],
            "size_m": list(self.size_m),
            "output_bytes": self.output_bytes,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "reimport_check": self.reimport_check.to_dict() if self.reimport_check else None,
        }
