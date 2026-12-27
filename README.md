# cad2glb

**Convert CAD and 3D-printing meshes into game-ready GLB assets from one command, without Blender.**

cad2glb reads binary/ASCII STL and 3MF files, cleans and welds their geometry, converts coordinates to Y-up meters, generates normals and UVs, and writes a glTF 2.0 binary file. It then reopens that file and checks it against a game-engine preset. Its only runtime dependency is NumPy.

![cad2glb pipeline and measured benchmark results](benchmark-card.png)

## The problem

A mesh exported for manufacturing is rarely ready to drop into a game. STL stores a triangle soup: no units, no UV coordinates, and no materials. 3MF can store units, named objects, and colors, but those files still need to be translated into the conventions expected by a real-time renderer.

A direct repackaging into GLB can therefore leave you with:

- **Wrong scale:** a 100 mm part interpreted as 100 meters.
- **Wrong orientation or pivot:** CAD models are commonly Z-up, while glTF is Y-up; the model may also sit far from the origin.
- **Redundant vertices and harsh shading:** STL repeats vertices for every triangle, with no shared smoothing information.
- **No usable UVs:** textures have nowhere to map until the mesh is unwrapped.
- **Lost structure:** disconnected parts and 3MF colors need to survive as separate, usable meshes.

Doing this by hand for every prop means opening a DCC application and repeating the same cleanup. cad2glb puts that cleanup into a scriptable command that can also gate a CI pipeline.

## Install

Requires Python 3.10 or newer. From a local checkout:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e .
cad2glb --help
```

With uv:

```bash
uv venv
uv pip install -e .
source .venv/bin/activate
```

## Quick start

The repository includes four generated samples. Regenerate them at any time with:

```bash
python samples/generate_samples.py
```

Convert a single file:

```bash
cad2glb convert samples/out/pen_cup_twopart.stl -o converted/pen_cup.glb \
  --units mm --target godot --uv-preview converted/pen_cup-uv.svg --strict
```

Convert a folder, preserving subdirectories:

```bash
cad2glb batch samples/out --output-dir converted --recursive --target webgpu --strict --json
```

Check an existing GLB:

```bash
cad2glb check converted/pen_cup.glb --target threejs --strict
```

### Conversion options

| Option | Default | Description |
| --- | --- | --- |
| `--units auto\|mm\|cm\|in\|m` | `auto` | STL auto mode assumes millimeters when the largest dimension exceeds 15, otherwise meters. 3MF auto mode always uses the declared unit (millimeters if omitted). |
| `--up z\|y` | `z` | Input up axis. Output is always Y-up. |
| `--pivot bottom-center\|center\|origin\|none` | `bottom-center` | Center the asset on X/Z and place its lowest point at Y=0, center its bounding box, or preserve its translated position. |
| `--crease-angle` | `35` | Smooth across angles up to this threshold. `0` gives flat shading; `180` gives fully smooth shading. |
| `--uv box\|planar\|cylindrical\|none` | `box` | UV projection. Box mode creates six directional charts per part with uniform texel density. |
| `--uv-padding` | `0.015` | Padding around UV charts. |
| `--uv-preview PATH` | off | Export an SVG preview of the UV layout. |
| `--no-split` | off | Keep disconnected shells together within each input part. |
| `--color '#RRGGBB'` | material/palette | Override the base color. `#RRGGBBAA` is also accepted. |
| `--metallic`, `--roughness` | `0.08`, `0.55` | PBR material factors. |
| `--no-palette` | off | Disable automatic colors for multiple uncolored parts. |
| `--target` | `godot` | Preflight preset: `godot`, `threejs`, `webgpu`, `unity`, or `generic`. |
| `--strict` | off | Return exit code 1 for warnings as well as reporting failures. |
| `--json` | off | Print machine-readable output. |
| `--no-verify` | off | Skip the automatic post-export check. |

STL has no unit metadata, so pass `--units mm` explicitly for small STL parts whose largest dimension is 15 mm or less. An explicit `--units` value on a 3MF file overrides the automatic conversion and is applied to the parser's millimeter-normalized coordinates; leave 3MF files on `auto` unless you intend to override their scale.

Exit codes: **0** success, **1** warning in strict mode, **2** failed check or conversion error.

## Engine presets

All presets write the same standard GLB format. The preset selects the validation budget; it does not simplify the mesh.

| Preset | Max triangles | Max primitives | Max materials | Max file size |
| --- | ---: | ---: | ---: | ---: |
| `godot` | 100,000 | 32 | 16 | 25 MiB |
| `threejs` | 50,000 | 16 | 12 | 10 MiB |
| `webgpu` | 75,000 | 24 | 16 | 15 MiB |
| `unity` | 100,000 | 32 | 16 | 25 MiB |
| `generic` | 250,000 | 64 | 32 | 50 MiB |

These are conservative defaults chosen by cad2glb, not hard limits imposed by the engines. The checker also reports missing normals or UVs, non-finite attributes, degenerate triangles, suspicious scale, ungrounded pivots, and non-unit or mirrored node transforms.

**Godot 4**

```bash
cad2glb convert model.stl -o assets/model.glb --units mm --target godot --strict
```

Copy the GLB into your Godot project and drag it into a 3D scene.

**Three.js**

```bash
cad2glb convert assembly.3mf -o public/assembly.glb --target threejs --strict
```

```js
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const gltf = await new GLTFLoader().loadAsync("/assembly.glb");
scene.add(gltf.scene);
```

**WebGPU**

```bash
cad2glb convert assembly.3mf -o public/assembly.glb --target webgpu --strict
```

Load the result with a glTF-capable WebGPU renderer, such as Three.js `WebGPURenderer` with `GLTFLoader`. cad2glb writes float32 positions, normals, and UVs, plus unsigned 16-bit or 32-bit indices.

## Benchmarks

Measured on 2026-12-27T17:21:18+01:00 with an Intel Xeon CPU, Linux, Python 3.12.16, and NumPy 2.5.5. Each asset had one warm-up run followed by **5 measured runs**; values below are medians. Conversions used the Godot preset, default box UVs, and strict verification.

| Sample | Conversion (ms) | Full CLI process (ms) | Triangles in → out | GLB (bytes) |
| --- | ---: | ---: | ---: | ---: |
| `mechanical_bracket.stl` | 13.51 | 123.04 | 216 → 216 | 12,524 |
| `modular_crate.3mf` | 12.77 | 110.53 | 36 → 36 | 5,616 |
| `pen_cup_twopart.stl` | 22.11 | 128.44 | 1,280 → 1,280 | 53,236 |
| `stress_gear_24k.stl` | 213.58 | 334.38 | 24,000 → 24,000 | 921,428 |

| Sample | Input vertices | Welded positions | GLB vertices | UV coverage | Strict: Godot / Three.js / WebGPU |
| --- | ---: | ---: | ---: | ---: | --- |
| `mechanical_bracket.stl` | 648 | 114 | 250 | 27.6% | PASS / PASS / PASS |
| `modular_crate.3mf` | 24 | 24 | 72 | 27.0% | PASS / PASS / PASS |
| `pen_cup_twopart.stl` | 3,840 | 610 | 1,354 | 31.7% | PASS / PASS / PASS |
| `stress_gear_24k.stl` | 72,000 | 12,000 | 24,224 | 15.3% | PASS / PASS / PASS |

A single `cad2glb batch samples/out --output-dir ... --target webgpu --strict` converted all four files in a median **380.44 ms** for the full process (**263.38 ms** summed internal conversion time). All four batch outputs passed standalone strict checks.

Measurement definitions:

- **Conversion time** includes reading the input, processing, writing the GLB, and reopening it for verification. **Full CLI process time** also includes Python startup.
- **Welded positions** counts unique output positions per mesh. **GLB vertices** is higher because hard normals and UV seams require separate vertices at the same position. 3MF input is already indexed.
- **UV coverage** is the unweighted mean, across parts, of the fraction of each part's 0–1 UV square covered by triangles. Each part has its own UV space. Coverage is measured by rasterizing pixel centers at 512 × 512 and counts overlapping areas once.
- These four small synthetic fixtures are a reproducibility baseline, not a performance guarantee for every mesh.

Raw timings and results are in [benchmarks/results.json](benchmarks/results.json). Reproduce them with:

```bash
python benchmarks/run_benchmarks.py --runs 5
python -m pip install pillow
python benchmarks/render_card.py
```

## Python API

```python
from cad2glb import ConversionOptions, EngineTarget, convert_file

report = convert_file(
    "samples/out/modular_crate.3mf",
    "converted/crate.glb",
    options=ConversionOptions(target=EngineTarget.GODOT, uv_mode="box"),
)
print(report.to_dict())
```

## Scope and limitations

- Inputs are tessellated **STL and 3MF** meshes. Native parametric CAD formats such as STEP, and other formats such as OBJ or FBX, are not supported.
- 3MF support covers core meshes, components, build transforms, and base-material colors. Textures and extension-specific data are not transferred. Output materials are opaque.
- Automatic UVs are projections. Surfaces facing the same direction can overlap within a chart, so these UVs are suitable for tiling textures and quick material work, but not guaranteed to be unique lightmaps.
- cad2glb does not decimate meshes, perform Boolean unions, or repair arbitrary non-manifold geometry. Overlapping input shells remain separate unless their vertices connect.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -v
ruff check src tests samples benchmarks
ruff format --check src tests samples benchmarks
```

Tests treat warnings as errors. GitHub Actions runs linting and the test suite on Python 3.10 through 3.13.

```text
src/cad2glb/       Parsers, geometry processing, UVs, GLB writer, checker, CLI
samples/           Deterministic sample generator and bundled STL/3MF assets
tests/             Parser, geometry, UV, round-trip, checker, and CLI tests
benchmarks/        Benchmark runner, recorded results, and visual renderer
```

## License

[MIT](LICENSE). Copyright (c) 2026 TrixxLab.
