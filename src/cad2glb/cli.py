"""Command-line interface for cad2glb."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .glb_checker import check_glb
from .models import CheckReport, ConversionOptions, ConversionReport, EngineTarget, Severity
from .pipeline import batch_convert, convert_file


def _parse_hex_rgba(value: str) -> tuple[float, float, float, float]:
    s = value.strip().lstrip("#")
    if len(s) not in (6, 8):
        raise argparse.ArgumentTypeError("Color must be #RRGGBB or #RRGGBBAA")

    def _to_lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r = _to_lin(int(s[0:2], 16) / 255.0)
    g = _to_lin(int(s[2:4], 16) / 255.0)
    b = _to_lin(int(s[4:6], 16) / 255.0)
    a = int(s[6:8], 16) / 255.0 if len(s) == 8 else 1.0
    return (r, g, b, a)


def _format_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.2f} MB"


def _print_check_report(report: CheckReport) -> None:
    print(f"GLB Preflight [{report.target.value}] -> {report.status.value}  ({report.path})")
    print(
        f"  Geometry : {report.triangle_count:,} tris | {report.vertex_count:,} verts | "
        f"{report.mesh_count} meshes | {report.primitive_count} draw calls | {report.material_count} mats"
    )
    print(
        f"  Bounds   : {report.size_m[0]:.3f}m x {report.size_m[1]:.3f}m x {report.size_m[2]:.3f}m  "
        f"(min_y={report.bbox_min[1]:.3f}m)"
    )
    print(
        f"  Channels : NORMAL={'yes' if report.has_normals else 'NO'} | "
        f"TEXCOORD_0={'yes' if report.has_uvs else 'NO'} | Size={_format_bytes(report.file_size_bytes)}"
    )
    if report.findings:
        print("  Findings :")
        for f in report.findings:
            print(f"    [{f.severity.value}] {f.code}: {f.message}")
    else:
        print("  Findings : none (game-engine ready)")


def _print_conversion_report(report: ConversionReport) -> None:
    print(f"cad2glb {__version__}  {report.input_path} -> {report.output_path}")
    print(
        f"  Source   : {report.source_format.upper()} | units={report.detected_units} "
        f"(scale={report.scale_factor:g}) | {report.elapsed_ms:.1f} ms"
    )
    print(
        f"  Mesh     : {report.input_triangles:,} -> {report.output_triangles:,} tris "
        f"(removed {report.removed_degenerate} degenerate) | {len(report.parts)} part(s)"
    )
    print(
        f"  Bounds   : {report.size_m[0]:.3f}m x {report.size_m[1]:.3f}m x {report.size_m[2]:.3f}m | "
        f"Output={_format_bytes(report.output_bytes)}"
    )
    for part in report.parts:
        print(
            f"    - {part.name}: {part.triangles:,} tris, {part.vertices:,} verts, "
            f"color={part.base_color_hex}, UV={'yes' if part.has_uvs else 'no'}"
        )
    if report.reimport_check is not None:
        print("")
        _print_check_report(report.reimport_check)


def _add_conversion_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--units", choices=["auto", "mm", "cm", "in", "m"], default="auto")
    p.add_argument("--up", dest="up_axis", choices=["z", "y"], default="z")
    p.add_argument(
        "--pivot",
        choices=["bottom-center", "center", "origin", "none"],
        default="bottom-center",
    )
    p.add_argument(
        "--no-split", action="store_true", help="Keep disconnected shells merged in one mesh"
    )
    p.add_argument(
        "--crease-angle",
        type=float,
        default=35.0,
        help="Smooth/hard edge split threshold in degrees",
    )
    p.add_argument(
        "--uv", dest="uv_mode", choices=["box", "planar", "cylindrical", "none"], default="box"
    )
    p.add_argument("--uv-padding", type=float, default=0.015, help="UV atlas gutter padding")
    p.add_argument(
        "--uv-preview", type=str, default=None, help="Write SVG UV layout sheet to this path"
    )
    p.add_argument("--target", choices=[e.value for e in EngineTarget], default="godot")
    p.add_argument(
        "--color", type=_parse_hex_rgba, default=None, help="Override base color (#RRGGBB)"
    )
    p.add_argument("--metallic", type=float, default=0.08)
    p.add_argument("--roughness", type=float, default=0.55)
    p.add_argument(
        "--no-palette", action="store_true", help="Disable auto-distinct colors for split parts"
    )
    p.add_argument("--no-verify", action="store_true", help="Skip post-export GLB re-import check")
    p.add_argument(
        "--strict", action="store_true", help="Treat WARN preflight findings as non-zero exit"
    )
    p.add_argument(
        "--json", dest="as_json", action="store_true", help="Output machine-readable JSON"
    )


def _build_options(args: argparse.Namespace) -> ConversionOptions:
    return ConversionOptions(
        units=args.units,
        up_axis=args.up_axis,
        pivot=args.pivot,
        split_parts=not args.no_split,
        crease_angle=args.crease_angle,
        uv_mode=args.uv_mode,
        uv_padding=args.uv_padding,
        target=EngineTarget(args.target),
        metallic=args.metallic,
        roughness=args.roughness,
        color=args.color,
        auto_palette=not args.no_palette,
        verify_reimport=not args.no_verify,
        uv_preview_path=args.uv_preview,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cad2glb",
        description="Zero-Blender CLI turning raw CAD/AI .stl and .3mf meshes into UV-unwrapped, game-ready .glb assets.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_conv = sub.add_parser("convert", help="Convert a .stl or .3mf file into a game-ready .glb")
    p_conv.add_argument("input", help="Input .stl or .3mf file")
    p_conv.add_argument("-o", "--output", default=None, help="Output .glb path")
    _add_conversion_args(p_conv)

    p_batch = sub.add_parser("batch", help="Batch-convert a folder of .stl / .3mf files")
    p_batch.add_argument("input_dir", help="Input directory")
    p_batch.add_argument(
        "-o", "--output-dir", required=True, help="Output directory for .glb files"
    )
    p_batch.add_argument("-r", "--recursive", action="store_true")
    _add_conversion_args(p_batch)

    p_chk = sub.add_parser("check", help="Run game-engine re-import preflight on any .glb file")
    p_chk.add_argument("input", help="Path to .glb file")
    p_chk.add_argument("--target", choices=[e.value for e in EngineTarget], default="godot")
    p_chk.add_argument("--strict", action="store_true", help="Exit 1 on WARN findings")
    p_chk.add_argument("--json", dest="as_json", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "convert":
            opts = _build_options(args)
            report = convert_file(args.input, args.output, options=opts)
            if args.as_json:
                print(json.dumps(report.to_dict(), indent=2))
            else:
                _print_conversion_report(report)
            if report.reimport_check is not None:
                if report.reimport_check.status == Severity.FAIL:
                    return 2
                if args.strict and report.reimport_check.status == Severity.WARN:
                    return 1
            return 0

        if args.command == "batch":
            opts = _build_options(args)
            reports = batch_convert(
                args.input_dir, args.output_dir, options=opts, recursive=args.recursive
            )
            if args.as_json:
                print(json.dumps([r.to_dict() for r in reports], indent=2))
            else:
                print(f"Batch converted {len(reports)} file(s) -> {args.output_dir}")
                for r in reports:
                    st = r.reimport_check.status.value if r.reimport_check else "SKIP"
                    print(
                        f"  [{st}] {Path(r.input_path).name} -> {Path(r.output_path).name} "
                        f"({r.output_triangles:,} tris, {len(r.parts)} parts, {r.elapsed_ms:.1f} ms)"
                    )
            if any(r.reimport_check and r.reimport_check.status == Severity.FAIL for r in reports):
                return 2
            if args.strict and any(
                r.reimport_check and r.reimport_check.status == Severity.WARN for r in reports
            ):
                return 1
            return 0

        if args.command == "check":
            report = check_glb(args.input, target=EngineTarget(args.target))
            if args.as_json:
                print(json.dumps(report.to_dict(), indent=2))
            else:
                _print_check_report(report)
            if report.status == Severity.FAIL:
                return 2
            if args.strict and report.status == Severity.WARN:
                return 1
            return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
