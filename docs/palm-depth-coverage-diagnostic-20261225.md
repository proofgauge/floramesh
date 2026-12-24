# Same-frame palm coverage / depth diagnostic — 2026-12-25 JST

**Research only.** No change to production generator, renderer, default
images, camera, shading, materials, or lighting. Use the accepted ranked
crown at `5537c730300295d9872bc1b6e4978dd0835f54f2` (generator blob
`5f13d0eaeff7ad5cd55016c6c269a20e204596f7`, renderer blob
`f5f34265f4d4d7c091154f7e7d45f36b1377bf15`).
This is a single fixed rendered frame, not a new production backend or
photorealism pass.

## Hypothesis and controlled comparison

The old renderer fills whole projected triangles in far-to-near order
using mean vertex camera depth. This can both over-cover subpixel thin
leaflets and choose the wrong foreground on overlapping triangles.
Separating those changes is essential before attributing the visible
bright/dark upper crown patches to depth sorting.

- **A: Existing Pillow painter.** Exact legacy camera, projection, near
  rejection, face shading and RGB polygon painter. Reconstructed output
  must match the actual existing render byte for byte at final resolution.
- **B: Center-sample painter.** Same projected triangle list, colors,
  culling, mean-depth order and camera. Use pixel-center barycentric
  coverage. This changes coverage/rasterization, not the depth rule.
- **C: Center-sample nearest depth.** Same coverage and face colors
  as B, but select the nearest surface per sample using reciprocal
  perspective depth. B/C covered-pixel mask must be identical.

For a triangle projected to screen, let its screen barycentric weights
be λᵢ, and the three positive camera-space depths be zᵢ. Then the
reciprocal depth at a sample is Σλᵢ/zᵢ (because screen weights
are proportional to world weights times vertex z); nearest means largest
positive reciprocal. This is not linear interpolation of camera z.
Equal depth ties in this diagnostic use the same existing painter order.
Both paths have a 1e−12 dimensionless edge tolerance. Edge samples are
not a fully standardized top-left GPU coverage rule; the exact same
rule is used for the B/C control. Near-plane crossing triangles retain
the legacy rejection, not general clipping. No change to existing shade,
backdrop, face culling, or supersampling.

The research script freezes the projection/shading block from the named
renderer rather than replacing production code. It checks the current
legacy pixel result as a hard prerequisite; if the source drifts and
the check fails, rerun a new controlled study rather than silently
accepting differences. A Pillow RGB/RGBA winner-ID image encodes each
triangle's identity using 24-bit colors, again required to reconstruct
the raw actual legacy color image exactly. An initial integer-image
label technique did **not** reproduce 495 raw color channels and was
rejected. Only RGB label coverage is used for the final numbers.

## Result: actual ranked palm, seed 523

Final size 960×720, SS2 raw 1920×1440 (2,764,800 samples),
azimuth 30°, elevation 16°, HUD off; 57,383 vertices, 64,156 faces,
63,727 projected/shaded triangles. All three outputs use the same
mesh and camera. The top 36% of the frame is a fixed diagnostic
region containing the upper crown (not a claim to segment each frond).

| Raw count | Whole frame | Upper 36% |
|---|---:|---:|
| A legacy covered pixels | 352,193 | 103,147 |
| B/C shared center-covered pixels | 295,317 | 74,324 |
| Only A covered | 58,446 | 29,744 |
| Only B/C covered | 1,570 | 921 |
| A→B changed RGB pixels | 175,301 | 71,231 |
| B→C changed RGB pixels | 4,955 | 1,632 |
| B genuinely farther than C (>1 µm) | 5,008 | 1,666 |

A/B winner triangle identity differs on 178,049 samples; of those
118,033 are common-covered samples (coverage changed locally which
triangles participate in overdraw). B/C winner identity differs on
5,009 samples, of which 5,008 have >1 µm camera-depth error, about
1.70% of shared covered samples, and 2.24% of the upper region.
Among those positive-depth errors, camera depth difference median,
95th percentile, maximum: 19.20 mm, 130.23 mm, 320.45 mm. One remaining
winner disagreement is an effectively tied sample.

Both raw RGB label reconstruction and final legacy image replay are
exact. The first A/B/C run and the final instrumented run yielded
identical output-image hashes and the same B/C depth numbers. These
numbers are calculated from raw lossless render arrays, not JPEGs.

![A: exact legacy output](qa/palm-depth-legacy-20261225.jpg)
![B: pixel-center sample coverage, average-depth painter](qa/palm-depth-center-painter-20261225.jpg)
![C: identical pixel-center coverage, perspective nearest-depth](qa/palm-depth-center-nearest-20261225.jpg)

Direct visual comparison: A's upper leaves include coarse flat
bright/dark patches and horizontal breaks. Those become finer and less
solid in B — without changing the geometry, lighting or mean-depth
ordering. B to C changes some overlapping strips but the overall
appearance is almost unchanged. Thus **coverage/overdraw from the old
whole-polygon rasterization is the substantially larger demonstrated
contributor to this frame's appearance than mean-depth ordering**.
This does not mean the depth ordering is correct (see the thousands
of actual counterexamples) or that coverage is the only art flaw.
The pixel-center version still looks synthetic with narrow aliasing,
green/dark strip surfaces, and a crowded common crown base.

Kew's [Palms of New Guinea coconut morphology, 2024](https://powo.science.kew.org/taxon/urn:lsid:ipni.org:names:666160-1/general-information)
also describes distal rachis twist. That is missing from the present
geometry (as noted in the prior crown research) and unchanged in
all three images. No per-leaf collision, material microtexture,
curvature calibration, advanced shading, or wind is introduced here.
These are independent factors. The data only separate raster
coverage and visibility ordering for this same frame.

## CPU and memory

- Existing render 0.788 s, projection 0.328 s, exact legacy painter
  pass 0.240 s; matched B and C visibility updates together 7.541 s.
  The first same-frame run saw 0.998 s / 6.109 s for old / matched
  visibility. Shared CPU timings are single observations, not a
  claim that a single production z-buffer has this exact overhead.
- One float64 depth buffer 22,118,400 B; all four diagnostic
  visibility buffers 66,355,200 B; legacy labels 11,059,200 B,
  projection arrays 2,803,988 B. Process cumulative peak RSS after
  legacy 172.90 MB, after label/projection and visibility 204.70 MB.
  This is not isolated per-mode memory; it includes the whole process.
- Final diagnostic 11.37 s through metric construction, plus the
  final image resize/encoding. Existing NumPy/Pillow CPU only; no
  new packages, network access, or payments.

## Reproduction and analytic controls

From the project root (existing environment, no new dependency):

```sh
python tools/diagnose_palm_depth.py --out diagnostics-palm-depth-new
python -m pytest tests/test_palm_depth_diagnostic.py
```

The script creates a new output directory only (fails if it exists).
The controls are 8×8 overlapping screen triangles with a known
depth crossing, a disjoint/reversed and degenerate triangle,
constant and exact-tie depth comparisons, invalid z rejection,
and a small exact RGB label/painter test. An independent scalar
barycentric linear solve checks all fixture sample IDs/depths;
27 covered pixels and 18 incorrect mean-depth winners;
three small separate tests also passed in 0.022 seconds direct invocation.
This is a bounded research oracle, not a general rasterizer validation.

Remaining faults, worst first: subpixel coverage is still point-sampled
rather than analytic/multisample per triangle, color/shading remains
unchanged and simplistic; unmodeled real leaf twists and leaf-to-leaf
contact; CPU and buffer overhead. A production correction would need a
separate tested, optimized coverage backend and exact legacy mode,
not a direct adoption of this duplicated diagnostic script.
