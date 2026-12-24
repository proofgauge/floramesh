# Distal coconut rachis twist — rejected rigid-blade experiment (2026-12-25 JST)

**HOLD; do not promote/merge this shape option.** One bounded botanical
morphology experiment, parent `5537c730300295d9872bc1b6e4978dd0835f54f2`; the pixel-depth renderer work
is a separate branch and is not included. Existing six defaults and
the two preceding coconut shape options are unchanged.

## Biological references and observations

- Royal Botanic Gardens, Kew, [Palms of New Guinea (Baker et al., 2024),
  Cocos nucifera morphology](https://powo.science.kew.org/taxon/urn:lsid:ipni.org:names:666160-1/general-information):
  distal half of the rachis with a quarter-turn (about 90°), with
  regularly inserted pinnae. Their frond dimensions are not exactly
  the present modeled frond's dimensions: the account gives a leaf
  up to 6 m, short petiole, and rachis around 5.5 m. We borrow the
  documented magnitude, not a particular individual or stiffness.
- CSIRO, [Australian Tropical Rainforest Plants, Cocos nucifera account
  (2020)](https://apps.lucidcentral.org/rainforest/pdf/entities/cocos_nucifera.pdf#page=1):
  the petiole is approximately a quarter of total leaf length. This
  is the allocation already used in our preceding geometric model;
  general regional descriptions differ, so our combined geometry is
  not a single measured genotype.
- J. Dauzat & M.N. Eroy, [European Journal of Agronomy 7
  (1997) 63–74, sec. 2.2–2.3](https://amapstudio.cirad.fr/_media/dauzat_eroy_1997_light_coconut_eja.pdf#page=4):
  measured pinna insertion angles in vertical/horizontal planes and
  frond curvature. Their numerical per-rank insertion coefficients
  and material calibration are not available from this paper; no
  invented values are attributed to it.
- P.J. Anderson, [USDA palm identification species account](https://idtools.org/tools/1041/index.cfm?entityID=3208&packageID=1109):
  reduplicate folded pinnae, originally regular and later drooping.
  Actual photographs directly viewed:
  [Fairchild crown 2001](https://idtools.org/tools/1041/images/Cocos_habit_80797A_2001FTG.jpg),
  [Fairchild crown 2005](https://idtools.org/tools/1041/images/Cocos_hab78801E_2005FTG.jpg),
  [leaflet row](https://idtools.org/tools/1041/images/Cocos_leaflt_pja.jpg),
  [attachment and raised midrib](https://idtools.org/tools/1041/images/Cocos_close_leaflt_pja.jpg).
  Long thin pinnae retain a distinct midrib and individually hang
  from arched fronds, rather than acting as one broad, rigid sheet.

Sources re-read 2026-12-25 JST. References are links only, no source
images, textures, 3D models or code copied. The preceding accepted
crown architecture is a geometric synthesis, not an individual specimen.

## One non-destructive shape hypothesis

The isolated flag `palm_rachis_twist=True` requires the original
`palm_leaflet_detail=True`; it works with the ranked or unranked
detailed crown while both remain unchanged by default. The old leaf
centerline, frond lengths, attachment locations, blade count,
blade intrinsic folded geometry, trunk, and fruit are unchanged.
The distal half of the blade-bearing rachis corresponds to about
62.5%–100% of the full frond arclength with the old quarter petiole.
Rotate the actual swept tube rings around their local tangent from
zero to ±90° using a smoothstep. The interpolation and alternating
signs are **ours**; neither handedness distribution nor torsional
mechanics is measured. Place each pinna root directly on its actual
side-edge segment, and rotate its local folded blade frame rigidly
with that attachment. No force, elasticity, or wind model is added.

This deliberately isolates rotation from a change in leaflet surface
length or width, shape growth, rendering or material properties.
It is a geometric test of the descriptive torsion, not a physics claim.

## Actual geometry and two views

Seed 523, ranked crown, 5040 pinnae. The union bounds are used only
for presentation to lock the same framing for both meshes;
same legacy renderer (no pixel-depth work), lights and 30°/16°,
120°/25° cameras, 960×720 SS2.

| Quantity | Prior | Twisted |
|---|---:|---:|
| Vertices / triangles | 57,383 / 64,156 | 57,383 / 64,156 |
| GLB bytes | 2,839,752 | 2,839,752 |
| Degenerate triangles ≤1e−12 m² | 0 | 0 |
| Maximum unit-normal error | 1.79e−7 | 1.20e−7 |
| Minimum face dot folded-midline normal | 0.229007 | 0.228961 |
| Pinna root to actual swept edge max (m) | 8.906e−7 | 8.956e−7 |
| Actual tip axial angle range magnitude | zero | 89.9982°–90.0018° |
| Ring centerline change max | — | 0.479 µm |
| Max corresponding intrinsic distance change (all 55 vertex pairs/blade) | — | 1.325 µm |

2,240 of 5,040 pinnae retain their complete coordinate bytes; the
maximum proximal ring rotation numerical deviation is 0.000664°.
Exact trunk, fruit and old nominal pipe splits. All six default GLBs
and both preceding detailed mode GLBs are byte-identical to the
accepted parent. The new material geometry is not collapsed, but
that does not imply that nearby pinnae do not cross.

![Prior crown, view 1](qa/coconut-rachis-prior-view1-20261225.jpg)
![Twisted experiment, view 1](qa/coconut-rachis-twist-view1-20261225.jpg)
![Prior crown, view 2](qa/coconut-rachis-prior-view2-20261225.jpg)
![Twisted experiment, view 2](qa/coconut-rachis-twist-view2-20261225.jpg)

Direct visual inspection: leaf silhouettes acquire real out-of-plane
rotation, particularly distal ends, reducing a uniformly planar
arrangement. But the resulting ends resemble abruptly folded green
sheets, with too much material rotating together instead of the
slender individually drooping blades in the Fairchild photographs.
The legacy painter's coverage artifact remains present in both.
The change **does not pass visual quality**, even as an optional
candidate, and is retained only as a research counterexample.

## Finite-contact deterioration (rejection)

The independent local diagnostic checks 17,416 same-frond nearby
blade pairs (same side at rank distance 1/2; opposite side at ±1).
Finite triangle AABB screening then checks strict edge-crosses-face
interiors in both directions; this excludes parallel/coplanar and
boundary cases, and is not a complete global crown/continuous contact
certificate.

| Quantity | Prior | Twisted |
|---|---:|---:|
| Blade pairs AABB candidates | 9,464 | 9,296 |
| Triangle pairs AABB candidates | 250,499 | 233,723 |
| Strict interior-crossing blade pairs | 45 | **49** |
| Strict interior-crossing triangle pairs | 197 | **258** |

Net +4 blade pairs is **seven newly intersecting and three removed**,
not merely an aggregate or changed indexing. Seven new pairs are
the same local blade ids 99–101 in fronds 15,17,19,21,23,25,27
(zero-based). There are 70 new triangle-pair intersections and 9 removed.
One exact independently rational witness from the generated float32
geometry: frond 15, blades 99/101, faces 9/2, edge 1 of A.
Solving P+tD = B₀+uE₁+vE₂ by exact rational Cramer yields:

- t = 45922334279674603/46952808106303142 ≈ 0.978053
- u = 36796467764683841/46952808106303142 ≈ 0.783690
- v = 4250468276430996/23476404053151571 ≈ 0.181053

All strict inequalities 0<t<1, u>0, v>0, u+v<1 hold; the added
intersection is not a floating boundary or coplanar ambiguity.
Actual coordinates and identities in the machine evidence. None of
these tests loosen the contact requirement. Prior intersections are
also not treated as acceptable physical fidelity.

This is why merely rotating a pre-shaped blade (including its droop)
with a source-supported shaft twist is inadequate. In a future
approach separate the blade's local attachment frame from the
world-gravity curvature/relaxation, resolve contact with intrinsic
geometry constraints, and use real insertion-angle/shape data instead
of arbitrary cosmetic tweaks. Do not silently reduce twist or ignore
the new intersections to obtain a pass.

## Reproduction and bounded CPU

```sh
python tools/probe_palm_twist_contacts.py
python -m pytest tests/test_palm_twist_research.py
```

The contact script exactly reproduced all new/removed IDs and rational
witness from the saved candidate (22.58 s in concurrent cloud work).
Five new geometric/validation/contact controls passed in 28.52 s
direct invocation. **Geometric control tests passing is not an
acceptance of the contact or art result.** No additional dependencies,
network, or cost.

Observed CPU seconds in combined comparison: old/new generation
3.82/2.35 s; view 1 0.40/0.36 s, view 2 0.33/0.66 s. Total regression
and two-view render/adjacency comparison 37.29 s. Cumulative process
RSS after model generation both 59.0 MB, after diagnostics and old
views up to 219.6 MB, after twisted views up to 227.8 MB; includes both
geometry objects, test buffers, and image caching. No isolated memory
or speed improvement is claimed, since shared CPU timings vary.

**Three worst faults:** (1) verified new neighboring pinna crossings
and still no global contact or wind proof, (2) rigidly rotated droop
and folded sheet-like ends incompatible with the real leaf impression,
(3) fixed common crown root, stylized bark and lighting, and unknown
material/insertion data. Non-adoption is deliberate. Neither existing
shape options nor the default are changed on main.
