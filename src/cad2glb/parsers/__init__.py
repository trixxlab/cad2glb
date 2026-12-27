"""CAD file parsers (.stl binary/ASCII and .3mf)."""

from __future__ import annotations

from pathlib import Path

from ..models import MeshPart
from .stl import load_stl
from .threemf import load_3mf


def load_cad_file(path: str | Path) -> tuple[str, list[MeshPart]]:
    """Load a .stl or .3mf file into one or more MeshPart instances.

    Returns (source_format, parts).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".stl":
        return "stl", load_stl(p)
    if suffix == ".3mf":
        return "3mf", load_3mf(p)
    raise ValueError(f"Unsupported CAD format '{suffix}'. Supported: .stl, .3mf")


__all__ = ["load_cad_file", "load_stl", "load_3mf"]
