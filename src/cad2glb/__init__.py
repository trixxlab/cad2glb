"""cad2glb — Zero-Blender CAD (.stl / .3mf) to game-ready .glb converter & preflight gate."""

from .glb_checker import check_glb
from .models import (
    CheckFinding,
    CheckReport,
    ConversionOptions,
    ConversionReport,
    EngineTarget,
    MeshPart,
    PartSummary,
    Severity,
)
from .pipeline import batch_convert, convert_file

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CheckFinding",
    "CheckReport",
    "ConversionOptions",
    "ConversionReport",
    "EngineTarget",
    "MeshPart",
    "PartSummary",
    "Severity",
    "batch_convert",
    "check_glb",
    "convert_file",
]
