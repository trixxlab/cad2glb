"""High-level CAD -> game-ready GLB conversion pipeline."""

from __future__ import annotations

import time
from pathlib import Path

from .geometry import (
    AUTO_PALETTE,
    apply_coordinate_normalization,
    compute_crease_normals,
    detect_unit_scale,
    global_bounds,
    remove_degenerate_triangles,
    split_connected_components,
)
from .glb_checker import check_glb
from .glb_writer import write_glb
from .models import (
    ConversionOptions,
    ConversionReport,
    MeshPart,
    PartSummary,
    PBRMaterial,
)
from .parsers import load_cad_file
from .uvs import export_uv_svg, unwrap_uvs

_DEFAULT_COLOR = (0.78, 0.80, 0.84, 1.0)


def _linear_to_srgb_hex(rgba: tuple[float, float, float, float]) -> str:
    def _enc(c: float) -> int:
        c = max(0.0, min(1.0, float(c)))
        s = 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055
        return max(0, min(255, int(round(s * 255))))

    return f"#{_enc(rgba[0]):02X}{_enc(rgba[1]):02X}{_enc(rgba[2]):02X}"


def convert_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    options: ConversionOptions | None = None,
) -> ConversionReport:
    """Convert a .stl or .3mf file into a game-ready .glb asset and run re-import preflight."""
    t0 = time.perf_counter()
    opts = options or ConversionOptions()
    src = Path(input_path)
    dst = Path(output_path) if output_path is not None else src.with_suffix(".glb")

    if src.resolve() == dst.resolve():
        raise ValueError(f"Output path would overwrite the input file: {src}")
    if dst.suffix.lower() != ".glb":
        raise ValueError(f"Output path must have a .glb extension: {dst}")

    source_format, raw_parts = load_cad_file(src)
    input_tris = sum(p.triangle_count for p in raw_parts)

    # 1. Clean degenerate triangles
    cleaned_parts: list[MeshPart] = []
    removed_degen = 0
    for p in raw_parts:
        v, idx, rem = remove_degenerate_triangles(p.vertices, p.indices)
        removed_degen += rem
        if idx.shape[0] > 0:
            cleaned_parts.append(
                MeshPart(name=p.name, vertices=v, indices=idx, material=p.material)
            )

    if not cleaned_parts:
        raise ValueError(f"All triangles in {src} were degenerate; nothing to export.")

    # 2. Optional connected-component part splitting (for multi-part STL / merged CAD shells)
    working_parts: list[MeshPart] = []
    if opts.split_parts:
        for p in cleaned_parts:
            working_parts.extend(split_connected_components(p, epsilon=opts.weld_epsilon))
    else:
        working_parts = cleaned_parts

    # 3. Unit detection & coordinate normalization (scale -> Z-up to Y-up -> pivot grounding)
    if source_format == "3mf" and opts.units.lower().strip() == "auto":
        # The 3MF parser already converts the file's declared unit to millimeters.
        detected_units, scale_factor = "mm (3mf)", 0.001
    else:
        detected_units, scale_factor = detect_unit_scale(working_parts, units=opts.units)
    apply_coordinate_normalization(
        working_parts,
        scale_factor=scale_factor,
        up_axis=opts.up_axis,
        pivot=opts.pivot,
    )

    # 4. Crease-angle smooth normals, UV unwrapping, and PBR material assignment
    processed_parts: list[MeshPart] = []
    for idx, p in enumerate(working_parts):
        # Preserve explicit 3MF colors unless user overrides with --color
        base_color = p.material.base_color
        if opts.color is not None:
            base_color = opts.color
        elif opts.auto_palette and len(working_parts) > 1 and base_color == _DEFAULT_COLOR:
            base_color = AUTO_PALETTE[idx % len(AUTO_PALETTE)]

        p.material = PBRMaterial(
            name=p.material.name or f"{p.name}_mat",
            base_color=base_color,
            metallic=opts.metallic,
            roughness=opts.roughness,
        )

        # Scale weld epsilon proportionally to normalized meter space
        norm_eps = max(opts.weld_epsilon * min(scale_factor, 1.0), 1e-7)
        with_normals = compute_crease_normals(
            p, crease_angle_deg=opts.crease_angle, weld_epsilon=norm_eps
        )
        with_uvs = unwrap_uvs(with_normals, mode=opts.uv_mode, padding=opts.uv_padding)
        processed_parts.append(with_uvs)

    if opts.uv_preview_path:
        export_uv_svg(processed_parts, opts.uv_preview_path)

    # 5. Write spec-compliant GLB 2.0 binary
    written_bytes = write_glb(processed_parts, dst)

    # 6. Mandatory post-export GLB binary re-import preflight check
    reimport = check_glb(dst, target=opts.target) if opts.verify_reimport else None

    lo, hi = global_bounds(processed_parts)
    total_size = tuple(round(float(x), 5) for x in (hi - lo))

    summaries: list[PartSummary] = []
    for p in processed_parts:
        plo, phi = p.bounds()
        psize = tuple(round(float(x), 5) for x in (phi - plo))
        summaries.append(
            PartSummary(
                name=p.name,
                vertices=p.vertex_count,
                triangles=p.triangle_count,
                material=p.material.name,
                base_color_hex=_linear_to_srgb_hex(p.material.base_color),
                size_m=psize,  # type: ignore[arg-type]
                has_normals=p.normals is not None,
                has_uvs=p.uvs is not None,
            )
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ConversionReport(
        input_path=str(src),
        output_path=str(dst),
        source_format=source_format,
        detected_units=detected_units,
        scale_factor=scale_factor,
        input_triangles=input_tris,
        output_triangles=sum(p.triangle_count for p in processed_parts),
        removed_degenerate=removed_degen,
        parts=summaries,
        size_m=total_size,  # type: ignore[arg-type]
        output_bytes=written_bytes,
        elapsed_ms=elapsed_ms,
        reimport_check=reimport,
    )


def batch_convert(
    input_dir: str | Path,
    output_dir: str | Path,
    options: ConversionOptions | None = None,
    recursive: bool = False,
) -> list[ConversionReport]:
    """Batch-convert all .stl and .3mf files in a directory."""
    in_root = Path(input_dir)
    out_root = Path(output_dir)
    if not in_root.is_dir():
        raise NotADirectoryError(f"Input directory not found: {in_root}")

    pattern = "**/*" if recursive else "*"
    files = sorted(
        p for p in in_root.glob(pattern) if p.is_file() and p.suffix.lower() in (".stl", ".3mf")
    )
    # Detect collisions before writing anything (for example part.stl and part.3mf).
    destinations: dict[Path, Path] = {}
    for src in files:
        rel = src.relative_to(in_root).with_suffix(".glb")
        if rel in destinations:
            raise ValueError(
                f"Batch output collision: {destinations[rel]} and {src} both map to {out_root / rel}"
            )
        destinations[rel] = src

    reports: list[ConversionReport] = []
    for src in files:
        rel = src.relative_to(in_root).with_suffix(".glb")
        dst = out_root / rel
        reports.append(convert_file(src, dst, options=options))
    return reports
