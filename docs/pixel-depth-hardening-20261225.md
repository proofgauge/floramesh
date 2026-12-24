# Independent pixel-depth input and constant-Z hardening — 2026-12-25 JST

Parent: `1cd88caa67699de33062e4949431144066773c96`.
This is a separate, narrow correction of the opt-in raster backend.
The generator, exporter, renderer, camera, default code path, shading, near
plane rejection, workspace/resource bounds and existing QA images are
unchanged. No additional dependencies or remote assets.

## Why this is necessary

A finite scalar camera check based only on `float(value)` could silently
discard the imaginary part of a NumPy complex scalar (with a warning).
Boolean/array/string angles and masked bounds/coordinates were also
accepted or unwrapped. A masked NaN mesh coordinate passed validation.
MeshPrimitive documents float32 positions/colors, but the parent accepted
other dtypes; finite float16 positions in a 500 m synthetic triangle
caused overflow in the legacy face-normal arithmetic, while the same
coordinates in canonical float32 did not. The private projected raster
also stripped masked arrays via `np.asarray` and could warn during a
float64 cast of finite wider values.

The new preflight accepts finite real scalar numeric metadata (no
booleans, container-to-scalar coercions or complex values). Bounds are
exactly three such coordinates, with the original range/order check.
MeshPrimitive inputs must be plain, unmasked ndarray positions/colors in
the declared float32 format and integer indices. The private projected
raster checks source shape/dtype/finiteness and representability before
the conversion to float64. It rejects masked/subclass/non-array buffers
instead of unwrapping them. These are input restrictions on the new mode
only; the original default remains unchanged. The usual generator
supplies all the required canonical arrays.

The original reciprocal-depth computation used
`lambda0/z0 + lambda1/z1 + lambda2/z2`. For triangles with all three
camera-depth values equal, the answer is exactly `1/z0`. Different
barycentric weights introduced a one-ULP round-off difference even
between truly constant equal-depth triangles, making the wrong triangle
win an intended legacy draw-order tie. The fixed backend uses a directly
computed reciprocal for constant-Z triangles in both its tiled and
batched paths. No `epsilon` depth comparison is added. Varying-depth
triangles retain the exact prior arithmetic, and equality is a tie of
computed reciprocal depths, not a general exact coplanarity predicate.

## Actual independent tests

Exact parent local geometry/exporter/base renderer blob readback:
`5f13d0eaeff7ad5cd55016c6c269a20e204596f7` /
`8a150eb7e78637ef870889fcded9bfb89c6ff5d8` /
`f5f34265f4d4d7c091154f7e7d45f36b1377bf15`.
New parent renderer is `045417cedeb4442160052fbeef070e3aa92333b5`;
only its raster import is replaced for the candidate test.

- All four negative-control groups fail on the old raster (two permissive
  input groups, a known constant-Z overlap, and the independent rational
  random oracle). With the fix they pass, and the near-plane control
  passes. Total direct execution: existing 7 + new 5 = **12/12**.
  Tests were loaded from exact source and invoked directly with pytest
  assertions on existing CPython/NumPy/Pillow; this is not a full
  pytest collection.
- 56 malformed input instances (including the platform's wider-float
  overflow pair) reject without warnings. Invalid external mode input
  reaches no backdrop allocation.
- Independent half-integer pixel oracle: 32 fixed-seed scenes with
  9 triangles per scene, exact rational barycentrics and reciprocal
  depths over 2,016 pixel samples. Parent passed 16 varying-depth scenes
  but disagreed on 159 pixels in the 16 equal constant-Z scenes.
  Candidate matches every pixel in all 32, including when tiny tile
  limits force tiled fallback. No near cutoff is weakened:
  exact .15 and below reject, next-representable above it passes,
  as do offscreen, empty and degenerate backdrop controls.
- For all six generated species at 180x120 SS1 / HUD on, the legacy
  render, fixed default and explicit false are unchanged (the existing
  direct tests cover the explicit false path); the parent and corrected
  explicit true also produce identical complete RGB. Every generated GLB
  stays byte-identical before/after.
- Ranked crown seed 523, azimuth 30 deg, elevation 16 deg, HUD off:
  both parent and corrected explicit true agree exactly at 320x240 SS1
  (raw RGB SHA-256 `86849f152bbdd74dc17ca3308c67dcc90912a1c771b08c2f562d6bfa412969f1`)
  and 960x720 SS2
  (`e2842ef4c2f3cd81b164377c004ac4de3da767b1d1d348d53a2024d3fa66fa6b`).
  The source GLB remains
  `bbd5dec4d3773f1253c685aa7c5170dc4d9cb3f304eafb19c814efa3f6530840`.
  Representative CPU measurements within one shared process (not a
  benchmark): parent/candidate 320 0.519/0.141 s, 960 4.016/2.934 s;
  no speed guarantee or independent RSS improvement is claimed.

Both parent actual JPEGs were independently viewed. Pixel-depth
preserves more separate upper leaflet silhouette strokes and less
painter over-coverage, but the source palm still has unnatural broad
green/dark bands, overly regular pinnate geometry and a crude plinth.
The hardening changes none of these tested actual images.

## Remaining limits

1. No photographic pass, finite foliage-contact proof or correct
   distal rachis twist is implied.
2. The legacy near-plane rejection is still not clipping. Edge
   tolerance, degenerate-area threshold and finite float64 raster
   arithmetic remain; exact rational agreement above is a bounded
   test, not proof over arbitrary near-degenerate projected triangles.
   There is no tolerance that could hide nearby distinct surfaces.
3. The existing per-invocation pixel/mesh/bounding-work limits remain;
   they do not guarantee a global RAM, concurrent-render, elapsed-time,
   animation or untrusted custom object budget. No new HTTP route.

Technical result: expanded regression evidence for the optional backend.
Artistic quality remains HOLD. Parent branch and main are not modified
by this research commit.
