# Exporting and checking a botanical mesh

## Choose a format

Use `.glb` for a single file with PBR material factors, normals and linear vertex colors. Choose `.obj` for a Wavefront workflow. The writer places the material library in the same directory, with the same stem. Keep both files together and leave the `mtllib` reference intact when renaming them. Each export describes indexed triangles in a right-handed frame with Y up and one unit per metre.

```sh
floramesh export --preset sakura-cherry --depth 3 --seed 124 -o cherry.glb --json > cherry-glb.json
floramesh export --preset sakura-cherry --depth 3 --seed 124 -o cherry.obj --json > cherry-obj.json
```

The optional `--format` argument must match the extension. CLI generation ranges are depth 2–5, spread 0.5–1.8, foliage 0.35–2.0 and wind −0.7–0.7. Seeds are non-negative integers. These settings are checked before generating an export.

The two JSON records should agree on geometry, seed, materials and bounds. The CLI prints only the record to standard output when `--json` is selected. Send it to a distinct path. Shell redirection can truncate its destination before floramesh runs.

## Reproduce and verify

```python
import hashlib
import json
from pathlib import Path

from floramesh import FloraParams, build_glb_bytes, generate_flora

record = json.loads(Path("cherry-glb.json").read_text(encoding="utf-8"))
tree = generate_flora(FloraParams(**record["parameters"]))
payload = build_glb_bytes(tree)
entry = record["files"][0]
assert payload == Path(entry["name"]).read_bytes()
assert hashlib.sha256(payload).hexdigest() == entry["sha256"]

lo, hi = record["bounds_min_m"], record["bounds_max_m"]
print("Full height in metres", hi[1] - lo[1])
```

The example assumes files beside the report and runs from their directory. Only basenames appear in the record. The recorded parameters include each preset default that was used. The report gives the package and NumPy versions. Keep the same source revision and runtime when exact byte equality matters. ZIP member times and permissions are fixed, but compression can vary across zlib versions. For OBJ, keep the same MTL basename when comparing bytes.

The bounds cover every exported primitive, including the plinth if selected. `FloraStats.height_m` and the historical GLB `heightMeters` field give the rounded tree-top Y above the origin. They can differ from the full mesh height. For the bare tree, pass `--no-plinth`, clear **Include ground plinth** in Studio, or use `FloraParams(include_plinth=False)`.

## Import settings and precision

- **GLB** uses four-byte-aligned little-endian float32 position, normal and linear RGB streams. Indices are unsigned 32-bit. Materials retain roughness, metallic and double-sided flags. Every triangle references a single material bucket.
- **OBJ** uses UTF-8 with LF line endings, one-based indices and `v x y z r g b` records. Coordinates, normals and sRGB colors have nine significant digits to round-trip float32. The vertex-color extension is optional in readers. MTL provides an approximate diffuse color per material. Lighting, color management and double-sided settings can differ across applications.
- **Names** with ordinary spaces or Japanese characters work in the independent readers tested here. For readers that split `mtllib` on whitespace, use a simple stem such as `oak_01`. The writer rejects control characters, leading spaces, comment markers and path separators in the MTL basename. Group and material names must each be a single printable token.
- **Blender** converts GLB coordinates to its Z-up frame automatically. For OBJ use Y up, −Z forward and scale 1. With these settings the expected Blender coordinates are `(x, −z, y)`. Set scene unit scale to 1 when comparing metre measurements.

Both writers reject empty primitives, invalid material ranges, nonfinite or unsupported arrays, non-unit normals, out-of-range colors, fractional or overflowing indices and triangles that collapse at float32 precision. These checks concern serialization. They cannot guarantee watertight surfaces or botanically correct intersections.

`parse_glb` inspects the floramesh layout with a JSON chunk and one embedded BIN chunk. It checks chunk sizes, padding, buffer views and dense scalar/vector accessor ranges. Use the [Khronos glTF Validator](https://github.com/KhronosGroup/glTF-Validator) for full glTF validation. For file integrity, compare the recorded digests.

## Preserving existing files

The CLI and `export_glb` / `export_obj` refuse to replace existing files by default. Use `--overwrite` or `overwrite=True` deliberately. Directories and symlink targets are refused even with overwrite enabled. A companion MTL can belong to another OBJ, so use a new stem when in doubt.

The writer prepares all bytes in a temporary directory beside the targets before publishing. The MTL is published before the referencing OBJ. If publication fails, the writer attempts to restore prior files and remove newly created outputs. If recovery itself fails, the error identifies the retained directory. For an OBJ pair, `old-0` is the previous MTL and `old-1` the previous OBJ when those files existed.

Two separate path replacements cannot provide a single atomic transaction across a crash, power loss or simultaneous writes. Avoid competing writers and import only after the export finishes. On filesystems without hard links, creating a new file can briefly expose an empty reservation. Preserve independent backups of important work.

## Repeat interoperability checks

From a development checkout, run the ordinary test suite. Add the optional independent reader for a separate import check.

```sh
python -m pip install -e ".[dev]"
python -m pytest
python -m pip install "trimesh>=4.12,<5"
python -m pytest tests/test_export_interop.py
```

The optional tests compare vertex and triangle counts and bounds for all six defaults, a detailed palm and a tree without the plinth. They disable automatic processing to avoid welding vertices during the comparison. The standard package requires no extra reader or external application.
