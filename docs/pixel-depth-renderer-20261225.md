# Bounded CPU pixel-depth renderer opt-in — 2026-12-25 JST

**Candidate: narrow technical improvement; photographic-quality HOLD.**
Parent `5537c730300295d9872bc1b6e4978dd0835f54f2`. The original default image path, all six species,
all geometry, GLB bytes, materials, lighting, camera, face culling,
background, HUD and other APIs remain unchanged. No CLI/Studio behaviors
change. Explicit Python opt-in only:

```python
from floramesh import FloraParams, generate_flora, render_flora
palm = generate_flora(FloraParams(
    preset="tropical-palm", palm_leaflet_detail=True, palm_crown_phyllotaxis=True
))
render_flora(palm, width=960, height=720, pixel_depth=True).save("palm-depth.png")
```

## Why this improvement

The preceding [same-frame diagnosis](https://github.com/proofgauge/floramesh/blob/92c8ed797d24d94cc2b367a9cdea7abc1ec7e099/docs/palm-depth-coverage-diagnostic-20261225.md)
isolated the legacy whole-polygon painter's raster coverage and its
mean-depth ordering. At raw 1920×1440, the old painter covered 352,193
samples and true center sampling 295,317; in the upper band the old
method over-covered 29,744 samples, while 1,666 center-covered samples
had demonstrably wrong depth ordering. A new backend therefore needs
both correct pixel coverage and depth, not a new lighting trick.

The new private rasterizer retains the legacy projection and flat-face
colors, samples the triangle at pixel centers (with the same explicit
edge tolerance as the diagnostic) and chooses the maximal perspective
reciprocal depth Σλᵢ/zᵢ. Equal **computed** reciprocal depths choose the later triangle in the
legacy sort order. Constant camera-Z triangles use their direct reciprocal,
so different barycentric weights cannot introduce a false one-ULP tie break.
This is not an exact arithmetic coplanarity predicate for all varying-depth faces. The original accent artist's mean-depth bias stays
in the old default; in the new mode the vertex values are unshifted
physical depth, so bias affects exact-tie ordering only. Existing near
rejection (>0.15 camera depth) is retained; full near-plane clipping or
analytic antialiasing is not added.

The first sweep was correct but unnecessarily slow: one NumPy operation
per triangle made small images particularly expensive. The final
candidate batches **consecutive sorted** bounding rectangles into at
most 65,536 sample candidates, vectorizes barycentric coverage and
perspective depth, and sorts by pixel, depth and legacy rank to write
only each pixel's winning sample. Across batches the same later-wins
depth equality rule applies. A single large rectangle uses row tiles
instead. This does not allocate the four full-frame diagnostic buffers:
only RGB output and one float64 reciprocal-depth buffer persist at
frame resolution. Triangle and batch metadata are separately finite.

## Explicit CPU safety scope

The new mode validates before backdrop allocation: exact bool option;
integer sides 1–1920; supersample 1 or 2; total raw samples ≤3,000,000;
finite real scalar camera and ordered bounds, unmasked canonical float32
mesh/color buffers and valid integer indices. Bounds and positions limited to ±1,000,000 m; canopy radius
finite/bounded; color 0–1. It caps the actual input arrays to 120,000
vertices, 120,000 triangles, and at most 16 primitive buckets.
Before pixel-depth allocation, projected triangles/depth must be
finite with positive camera depth beyond the legacy near plane,
screen coordinates bounded ±100,000,000, and clipped bounding-rectangle
work ≤30,000,000 candidate samples. The real ranked 960×720 SS2 test
had 7,692,407 candidate samples; 320×240 SS1 had 213,800.
No HTTP endpoint or unbounded new work is exposed. Oversized or malformed numeric metadata/buffers raise ValueError;
there is no silent downgrade. The opt-in assumes a FloraMesh with its
material mapping intact, as produced by the generator.
Previous default size and camera policy deliberately unchanged.

The [input and exact constant-depth tie hardening](pixel-depth-hardening-20261225.md)
preserves the measured images below. The renderer, geometry and default API
remain unchanged.

## Real matched images and mesh invariance

Seed 523, ranked crown with 57,383 vertices/64,156 triangles; exact
geometry SHA-256 `bbd5dec4d3773f1253c685aa7c5170dc4d9cb3f304eafb19c814efa3f6530840`
(GLB bytes). Matched camera/lighting, 960×720 SS2, HUD off, azimuth 30°,
elevation 16°. Production candidate's pixel output exactly matched
the research oracle's nearest-depth result at every RGB value. The final
batched implementation also exactly matches the first serial backend
at both tested resolutions (raw RGB and JPEG digests). Geometry is
unchanged before/after rendering. 91,604 final RGB pixels differ from
legacy at 960×720, including 33,989 in the upper frame band.

![Legacy flat polygon painter](qa/pixel-depth-old-20261225.jpg)
![Explicit new pixel-depth render](qa/pixel-depth-new-20261225.jpg)

The new view clearly improves the upper leaflet patches from the
historical raster path, with finer separate strokes and more credible
edges. This is the same mesh and colors. It is still visibly synthetic
and bright/dark striping, shared crown geometry, bark/fruit and
unmodeled twisting remain. No independent artistic score/pass.

## Fresh-process CPU and memory

All measurements are on existing Linux CPython 3.12 / NumPy / Pillow,
with one BLAS thread. Each process generates the same geometry, then
measures only the actual render. RSS is process high-water (includes
geometry, imports and the render), not solely the z buffer.

|  | 320×240 SS1 | 960×720 SS2 |
|---|---:|---:|
| Legacy CPU seconds, two observed samples | 0.361 / 1.115 | 0.823 / 0.965 |
| Initial serial pixel-depth CPU seconds | 4.252 | 7.071 |
| Final batched pixel-depth CPU seconds | 0.427 | 2.767 |
| Observed initial→final acceleration | 9.95× | 2.56× |
| Last measured legacy render peak RSS | 81.11 MB | 167.85 MB |
| Final pixel-depth render peak RSS | 60.77 MB | 167.08 MB |

These are single observations per version in shared cloud conditions,
not a performance guarantee; final 960 mode remains roughly 3× the
legacy CPU time. The 960 backend's full-frame RGB output array is
8,294,400 bytes and one inverse-depth array 22,118,400 bytes; temporary
arrays are bounded by triangle/sample limits. No extra full-frame
winner IDs or mean-depth buffers. Preview animation/production throughput
is not claimed. See machine evidence for wall/CPU, RSS and hashes.

## Checks

- All six baseline species' complete RGB images (800×600 SS2 with HUD)
  match the existing renderer byte-for-byte; all six GLBs unchanged.
- Independently generated crossing-triangle oracle, tie and
  non-crossing positive/negative controls, tiled/batched/mixed draw-order
  controls (exact RGB), projected invalid/work and actual pre-render
  limits, explicit/default regression, actual 320×240 ranked preview:
  **7/7** direct tests, 5.57 s observed. Earlier six tests of the serial
  candidate also pass. Root can run the full pytest suite.
- Direct old/new actual ranked full render and oracle comparison,
  other-species small sakura option smoke; no sockets, external
  packages or expenditure. Final raw output digests match prior
  exact oracle validation, despite changing the inner loop strategy.

Three worst remaining faults, in order:
1. Scene still fails photographic appearance; unmodeled distal rachis
   twist, finite leaf contact, trunk/fruit detail and simplified surface
   reflectance remain separate from this visibility improvement.
2. Correct point coverage still aliases thin high-frequency leaflets
   despite supersampling; no physically measured material or complete
   near-plane clipping was added.
3. Higher-resolution opt-in is slower than default on CPU; batch
   sort and memory/geometry budget reject some large inputs. No UI
   exposure nor long-form video performance has been demonstrated.
