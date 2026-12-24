# Ranked coconut crown — one bounded research candidate (2026-12-25 JST)

**Research only; artistic and physical-contact acceptance HOLD.** This
branch builds on the independently preserved leaf-detail candidate
`695b65633c539418d5eb919ead3d6e8519bee2f1`. It is a second explicit Python opt-in, not a replacement for
that mode or the six legacy defaults.

```python
from floramesh import FloraParams, generate_flora
palm = generate_flora(FloraParams(
    preset="tropical-palm",
    palm_leaflet_detail=True,
    palm_crown_phyllotaxis=True,
))
```

## Basis in field observation

* Royal Botanic Gardens Kew, [Cocos nucifera, Palms of New Guinea (2024)](https://powo.science.kew.org/taxon/urn:lsid:ipni.org:names:666160-1/general-information):
  a mature crown typically has 20–40 leaves. Selected 28 for the normal
  detail example; 20–40 bounds in this new mode are an artistic mapping of
  the existing density control, not a growth model.
* T.A. Davis, [Aestivation of coconut flowers, Ceylon Coconut Quarterly
  20 (1969), pp. 128–129](https://fileserver-az.core.ac.uk/download/pdf/52172813.pdf#page=7):
  successive coconut leaf ranks near 138°; the author also reports Patel's
  137–141° range, and discusses the five apparent spirals and both
  handednesses. Choose a fixed positive 138° sequence in this single
  representative geometry, with deterministic phase, not a claim of a
  particular specimen's handedness.
* C. Jayasekara, N.P.A.D. Nainanayake and K.S. Jayasekara,
  [Photosynthetic characteristics and productivity of the coconut palm,
  COCOS 11 (1996), p.17](https://cocos.sljol.info/articles/2149/files/submission/proof/2149-1-7662-1-10-20100729.pdf#page=11):
  upright upper fronds, increasingly horizontal with rank, then
  increasingly downward after about rank 14. This source is qualitative
  about angles. Its experimental material is Sri Lankan hybrid palms.
* J. Dauzat & M.N. Eroy, [Simulating light regime and intercrop yields in
  coconut based farming systems, European Journal of Agronomy 7 (1997)
  63–74, sections 2.2–2.3](https://amapstudio.cirad.fr/_media/dauzat_eroy_1997_light_coconut_eja.pdf#page=4):
  Philippine Laguna Tall palms, 5/20/40-year groups, 50 trees sampled per
  group for architecture, ten palms for leaf-scar divergence angle, frond
  angle at the petiole/rachis junction measured with a clinometer, and
  the rank trend and curvature modeled in their method. The paper does
  not provide the regression coefficients needed to reconstruct those
  specimens. It models bending under gravity; ours does not.
* [Fairchild Tropical Botanic Garden adult palm photo, USDA IDTools](https://idtools.org/tools/1041/images/Cocos_habit_80797A_2001FTG.jpg),
  previously directly viewed: upper leaf cluster rises visibly, with
  outer leaves increasingly horizontal/downward and the pinnate skirt
  below. This evidence is a visual control, not a copied asset.

Sources read 2026-12-25 JST. No reference photos, models, or text
are used as generated assets. Specific angles below (— including
the rank anchors and curvature) are **ours**, not a numerical fit to
the field specimens. Crown leaf count and divergence are grounded in
the relevant species sources; the age/angle ordering is qualitative.

## One design, not a density-only increase

Keep the old root at the same trunk apex. Each of 28 frond ranks
rotates through 138° in azimuth. Young ranks 1–6 use the previous
young leaflets; middle 7–14 the existing middle leaflets; remaining
ranks the prior older blades. On the nominal petiole joint (quarter
arclength) specify illustrative inclination anchors +70°, 0° at rank 14,
and −32° for the oldest rank, with monotone interpolation. Specify
slightly higher insertion angles and a downward tip curvature. Build
12 equal-length 3D segments integrating midpoint directions in the
vertical plane so each chosen frond length remains exact, independent
of age/angle. It is not a structural mechanics simulation.

The tube's optional initial lateral frame, supplied only for this
new mode, keeps high-inclination leaf roots on the swept tube edge
without changing any original tube frame. The detailed pinna
geometry is from our preceding candidate. Stem and fruit are exactly
unchanged; shared apex location is unchanged, not a claim that
individual biological petiole bases really share a single point.
The new crown has more overlapping bases at the apex; a more accurate
crownshaft/leaf base model and global contact are future work.

## Actual two-view CPU comparison

Seed 523, 960×720, SS2, standard renderer, HUD off, 30°/16° and 120°/25°
azimuth/elevation. All legacy and prior detail modes unchanged.

| Quantity | Preceding detail | Ranked detail |
| --- | ---: | ---: |
| Fronds | 14 | 28 |
| Leaflets | 2,520 | 5,040 |
| Successive azimuth difference | 15–36° (old generation order) | 138° ±0.00003° |
| Measured joint angle ranks 1/14/28 (deg) | no age sequence | +70.000/−0.417/−32.417 |
| Whole frond arclength range (m) | 4.14–5.13 | 4.19–5.40 |
| Crown root error between fronds (m) | 3.1e−8 | 1.34e−7 |
| Leaflet root to tube max gap (m) | 8.78e−7 | 8.91e−7 |
| Vertices | 28,921 | 57,383 |
| Triangles | 32,516 | 64,156 |
| GLB byte length | 1,435,436 | 2,839,752 |
| Degenerate area≤1e−12 m² triangles | 0 | 0 |
| Maximum unit normal length error | 1.79e−7 | 1.79e−7 |
| Nominal pipe relative error | 3.11e−16 | 1.56e−16 |

![Preceding detail, view 1](qa/coconut-ranked-prior-view1-20261225.jpg)
![Ranked crown, view 1](qa/coconut-ranked-new-view1-20261225.jpg)
![Preceding detail, view 2](qa/coconut-ranked-prior-view2-20261225.jpg)
![Ranked crown, view 2](qa/coconut-ranked-new-view2-20261225.jpg)

Direct inspection: the upper flat horizontal plate-like silhouette
of the preceding model is replaced by an appreciably taller,
upright, spread leaf cluster, while middle/older fronds fan and fall
below. This is morphologically closer to the photographed crown and
not merely an increased number of identical leaves. However neither
view is photorealistic: overlapping leaf strips still look like
thick, bright/dark patterned sheets, especially in the upper crown;
lower fronds are very regular, and the common apex is crowded.
No artistic 7/10×2 judgment or global triangle non-intersection
is claimed.

## Regression and bounded CPU

12 old mode GLBs (all six default seeds and seed 1) plus two
preceding opt-in palm GLBs (default and seed 1) all exactly match
the preserved parent. Geometry measurements are from the actual
generated mesh, not a drawing. New tests check explicit opt-in
validation, precise piecewise arclength/angle ordering, full
actual root contact, finite geometry/normals, GLB structure, and
both 20/40 count extremes; 4/4 direct invocation in 23.71 s.
No socket, new package, external code or cost.

One shared-CPU comparison: model generation 2.84 s → 8.59 s;
GLB 1.44 MB → 2.84 MB; render 2.66 s → 1.95 s (view 1),
2.99 s → 1.47 s (view 2). The single time samples fluctuate with
other CPU work and give **no render speed claim**. 46.84 s for
the complete regression and two-view comparison. Existing modes
retain their geometry/size, so higher cost applies only to the explicit
new mode. Machine data: [JSON](qa/coconut-ranked-crown-20261225.json).

### Three worst remaining faults

1. Crowded common apex and first/older leaf overlap still produce
   a patterned flat sheet look in places; no verified independent
   artistic score. Roots are geometrically attached, but physical
   finite-contact/non-intersection and wind are not established.
2. No rank-specific sheath geometry, individual phased leaf bases,
   spiral handedness variation, distal twist, physical sag, or measured
   per-rank angle data. Geometry is an illustrative architecture.
3. Roughly 2× the previous detailed geometry and output bytes; stylized
   trunk, fruit and color/lighting remain visibly synthetic.
