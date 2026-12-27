"""Test access to the shared sample generator in samples/generate_samples.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "samples" / "generate_samples.py"
_SPEC = importlib.util.spec_from_file_location("cad2glb_generate_samples", _PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Cannot load sample generator: {_PATH}")
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

generate_mechanical_bracket_stl = _MODULE.generate_mechanical_bracket_stl
generate_modular_crate_3mf = _MODULE.generate_modular_crate_3mf
generate_pen_cup_stl = _MODULE.generate_pen_cup_stl
generate_stress_gear_stl = _MODULE.generate_stress_gear_stl
generate_all = _MODULE.generate_all
make_box_tris = _MODULE.make_box_tris
make_hollow_cylinder_tris = _MODULE.make_hollow_cylinder_tris
make_solid_cylinder_tris = _MODULE.make_solid_cylinder_tris
write_binary_stl = _MODULE.write_binary_stl
