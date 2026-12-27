# floramesh

Commercial-use, MIT-licensed **procedural 3D tree & botanical asset generator** in pure Python + NumPy. Synthesize realistic 3D branching trunks, limbs, and foliage canopies from a deterministic seed and export **binary glTF 2.0 (`.glb`)** and **Wavefront (`.obj` + `.mtl`)** ready for Blender, Unity, Unreal Engine, Godot, and Three.js.

Completes the commercial-use procedural 3D asset trio alongside [`citymesh`](https://github.com/proofgauge/citymesh) and [`terramesh`](https://github.com/proofgauge/terramesh).

![floramesh 3D turntable demo](docs/demo.gif)

## 6 Built-In Botanical Species

![floramesh 6-species proof sheet](docs/proof-sheet.png)

| Preset | Species | Scientific Name | Silhouette & Botanical Features |
| --- | --- | --- | --- |
| `sakura-cherry` | Sakura Cherry | *Prunus × yedoensis* | Dark gnarled bark, spreading limbs, blush-pink blossom clouds, fallen petals on mossy plinth |
| `ancient-oak` | Ancient Oak | *Quercus robur* | Thick fluted buttressed trunk, spreading horizontal boughs, sunlit emerald-olive dome |
| `alpine-spruce` | Alpine Spruce | *Picea abies* | Tall conical evergreen spire, whorled drooping needle boughs, snow-dusted upper tips |
| `bonsai-pine` | Bonsai Black Pine | *Pinus thunbergii* | Sculptural S-curved windswept trunk, flat layered horizontal Japanese needle pads |
| `tropical-palm` | Tropical Coconut Palm | *Cocos nucifera* | Curved ringed palm trunk, radiating arched feather fronds, coconut cluster at crownshaft |
| `autumn-maple` | Autumn Momiji Maple | *Acer palmatum* | Graceful 3-stem trunk, fiery crimson/vermilion/amber autumn foliage, fallen leaves |

## Engineering Highlights

- **Nominal branching-area rule**: Recorded radius splits are inspired by Leonardo’s branching relation (the sum of squared child radii matches the squared parent radius), paired with artistic phototropism, wind lean, gnarl and root flare. This is a numeric generation heuristic, not verification of every mesh junction’s physical cross section, actual tree physiology or wind resistance. See [scope and tests](docs/pipe-numeric-contract-20261225.md).
- **Zero-Texture Vertex-Color PBR**: Exported `.glb` meshes carry smooth outward vertex normals (`NORMAL`) and linear RGB vertex colors (`COLOR_0`) shading sunlit crown tips vs. shaded interior foliage—drop them straight into any 3D engine with no external texture files required.
- **100% CPU-Only & MIT Licensed**: No GPU, no Blender runtime, no restrictive asset licenses. Everything you generate is yours for commercial games, architectural visualization, or WebGL scenes.

## Quickstart

```bash
pip install -e .

# List all 6 species presets
floramesh list

# Export commercial-use binary glTF 2.0 (.glb)
floramesh export --preset sakura-cherry --format glb -o sakura.glb

# Export Wavefront .obj + .mtl (without the circular studio plinth)
floramesh export --preset ancient-oak --format obj --no-plinth -o oak.obj

# Render a 3D studio-turntable PNG preview on CPU
floramesh render --preset bonsai-pine --seed 412 -o bonsai.png

# Generate the 3x2 species proof sheet or turntable GIF
floramesh sheet -o proof-sheet.png
floramesh demo -o demo.gif

# Launch the dark-mode local interactive web studio
floramesh studio --port 8765
```

### Reliable exports

```bash
# The filename selects GLB or OBJ. Write a separate JSON record for replay.
floramesh export --preset bonsai-pine --seed 412 --no-plinth -o pine.obj --json > pine-report.json

# Replace a known output only when intended
floramesh export --preset bonsai-pine --seed 413 -o pine.glb --overwrite
```

**Existing files are protected by default.** An OBJ export checks both the `.obj` and the companion `.mtl` before writing. Use `--overwrite` on the CLI or `overwrite=True` in Python to replace existing regular files. If you supply `--format`, it must agree with the filename. Invalid export inputs and file conflicts give exit code 2.

Meshes use right-handed coordinates, Y up, and one metre per unit. The JSON record includes the resolved generation parameters, complete mesh bounds, file sizes and SHA-256 digests. See the [export and verification guide](docs/exports.md) for replay, precision, compatibility checks and recovery limits.

### Framing and image files

```bash
floramesh render --preset autumn-maple --width 100 --height 500 --azimuth 90 --elevation 68 --no-hud -o portrait.png
floramesh demo --width 320 --height 180 --fps 24 -o spin.gif
```

Camera distance accounts for the full orbit at the chosen elevation and aspect ratio. Each side has at least 4% space around the projected mesh vertices. The framing stays fixed as the tree rotates. Shadows and text are separate overlays. Small previews abbreviate or omit labels. Use `--no-hud` for an unobstructed view. Heights include the whole mesh, including the plinth when selected.

**Camera angles are in degrees.** Elevation 0 looks straight across, 90 looks straight down and −90 looks straight up. At either pole, azimuth rotates the subject in the image. Values outside −90 through 90 are rejected for elevation. To reproduce a view from earlier versions that silently limited elevation to 6 through 68, specify the old endpoint explicitly.

### Make a transparent layer

For an overhead tree with smooth edges, use the same controls in Studio and the CLI.

```bash
floramesh render --preset bonsai-pine --seed 412 --depth 2 --foliage 0.35 \
  --azimuth 20 --elevation 90 --width 820 --height 580 --supersample 2 \
  --transparent --no-plinth -o pine-layer.png
```

In Studio, select Bonsai Black Pine and Landscape. Set seed 412, depth 2, foliage 0.35, turntable angle 20° and camera elevation 90°. Keep the preset spread and wind. Clear **Include ground plinth** and enable **Smooth edges (2×)** and **Transparent PNG**. The checkerboard appears only in the preview.

- Transparent PNG writes an RGBA layer with no backdrop, floor shadow or labels. The plinth is mesh geometry and stays unless you turn it off. The PNG controls leave GLB and OBJ geometry unchanged.
- Studio starts at 1×. Use `--supersample 1` to match it. The CLI and Python default to 2×, rendering four times as many samples before downscaling to the requested dimensions. These are the two supported levels. For matching pixels, use the same dimensions, settings, software versions and fonts when labels are visible.
- In Python, pass `transparent=True` to `render_flora`. It also works with `pixel_depth=True`. Studio's `/api/render.png` accepts `transparent=0|1`, `hud=0|1` and `supersample=1|2`. Transparent mode always hides labels.

### File protection and timing

Use `.png` for `render` and `sheet`, and `.gif` for `demo`. The commands reject symlinks and protect existing files. Use `--overwrite` to replace an existing regular file. The Python helpers `render_demo_gif` and `render_proof_sheet` accept `overwrite=True`. Calling Pillow’s `Image.save` directly has its own file handling.

- The standard renderer accepts positive whole dimensions up to 16,384 pixels per side and 33,177,600 pixels per image, including a complete proof sheet. The gradient is calculated in strips. Large images still need memory for the canvas, supersampling and encoding.
- GIF output encodes each requested frame separately, including identical frames. This preserves frame numbers for editing and can increase file size. Encoded bytes stay in memory until the write. Limits are 4,096 frames and 268,435,456 total frame pixels. The selected rate must be an integer from 1 through 100. Delays round cumulative timestamps to GIF’s 10 ms units. At 24 fps the first three delays are 40, 40 and 50 ms. Some viewers lengthen short delays.
- Run `python -m pytest tests/test_preview_delivery.py` to check camera orientation, alpha coverage, matching Studio and CLI output, and repeated GIF frames.
- Run `python -m pytest tests/test_framing.py` to check all six species at four image shapes, four azimuths and three elevations, plus file protection, timing and Studio responses.

## Interactive Local Studio (`floramesh studio`)

Run `floramesh studio` and open `http://127.0.0.1:8765` for a dark-mode browser UI with live sliders for **Species Preset**, **Seed** (+ Randomize), **Branch Depth**, **Crown Spread**, **Foliage Density**, **Wind Lean**, **Turntable Angle**, a ground plinth toggle and one-click `.glb` / `.obj` + `.mtl` (ZIP) / `.png` downloads. Studio controls preserve the exact preset values, and the full mesh height includes any geometry below the origin.

Choose landscape (820 × 580), portrait (580 × 820) or square (720 × 720) for a preview. The preview request also returns the mesh statistics in the `X-Floramesh-Stats` header. Download PNG saves those exact image bytes. Studio enables the download links after the new image loads. Use **Retry preview** to recover after a connection error. The standalone `/api/stats` endpoint remains available.

## Python API

```python
from floramesh import FloraParams, export_glb, export_obj, generate_flora, render_flora

flora = generate_flora(
    FloraParams(
        preset="sakura-cherry",
        seed=104,
        branch_depth=4,
        crown_spread=1.25,
        foliage_density=1.4,
        wind_lean=0.1,
    )
)
export_glb(flora, "sakura.glb")
export_obj(flora, "sakura.obj")
render_flora(flora, width=960, height=720).save("sakura.png")
```

For a higher-detail coconut frond mesh, the Python API supports an **opt-in**:
```python
palm = generate_flora(FloraParams(preset="tropical-palm", palm_leaflet_detail=True))
export_glb(palm, "palm-detail.glb")
```
This uses 90 pairs of narrow folded leaflets per frond, a bare petiole,
and longer documented frond dimensions. It retains the original preset by
default; the additional geometry is more expensive. See the
[botanical references, comparisons and limitations](docs/coconut-pinnate-20261225.md).

The CPU preview also has a bounded, explicit visibility option:
```python
render_flora(palm, width=960, height=720, pixel_depth=True).save("palm-depth.png")
```
It uses pixel-center coverage and perspective-correct per-pixel depth,
rather than average-depth whole-polygon painting. Both modes use the same geometry and orbit framing. This mode is slower for some high
resolutions, is limited to 3,000,000 raw samples (including supersampling)
and has mesh/work budgets. See the
[validation and limitations](docs/pixel-depth-renderer-20261225.md).

## Engine Import Guide (`.glb` & `.obj`)

GLB carries linear vertex colors. OBJ uses a common sRGB vertex-color extension with MTL diffuse colors as a fallback. Readers differ in their support for vertex colors. Extract both files from the ZIP and keep them together.

- **Blender (3.6+ / 4.x)**: `File -> Import -> glTF 2.0 (.glb/.gltf)`. Materials automatically bind `COLOR_0` vertex colors to Principled BSDF Base Color; toggle `--no-plinth` if you only want the tree. For OBJ, choose Y up, −Z forward and scale 1.
- **Unity (2022+ / Unity 6)**: Drag `.glb` into `Assets/` (using `glTFast` or `UnityGLTF`), or import `.obj` + `.mtl` directly. Scale is 1 unit = 1 meter, Y-up.
- **Unreal Engine 5**: Drag `.glb` into the Content Browser (native glTF importer). Enable *Vertex Color* in your Foliage Material (`VertexColor -> Base Color`).
- **Godot 4**: Drop `.glb` directly into `res://`—Godot imports glTF 2.0 scenes with PBR materials and vertex colors out of the box.
- **Three.js**: Load with `GLTFLoader`; `MeshStandardMaterial` automatically multiplies `vertexColors` from `COLOR_0`.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## License

MIT License — see [LICENSE](LICENSE). Free for commercial and personal use.

### Check keyboard access and preview sizing

The check verifies form labels and confirms that the preview and controls fit at eight window widths, including 320 px.

Start Studio on the loopback interface. With Node.js, Playwright and its Chromium
browser installed for testing, run this command in another terminal from the
repository root, substituting the local URL printed by Studio.

```sh
node tests/check-studio.cjs http://127.0.0.1:8000/
```

Set `STUDIO_BROWSER` to `firefox` or `webkit` to run the same test with the
corresponding installed Playwright browser.
