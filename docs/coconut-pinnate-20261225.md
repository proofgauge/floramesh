# Opt-in coconut pinnate leaf geometry — 2026-12-25 (JST)

**Scope and verdict.** Retain all six established presets and their GLB byte
identity. Improve the measured and modeled leaflet anatomy of a single
`tropical-palm` optional Python mode, `palm_leaflet_detail=True`.
This is a botanical geometry candidate, **not an artistic photorealism pass**.
Work began at `1b60a99c` and was rebased exactly onto accepted pipe-numeric
HEAD `e47a7c6f193279eaf4ff3b9243f22f5bea8bea8d`; the existing numeric contract and its README distinction are retained.

## Primary references read and photographs observed

All accessed 2026-12-25 JST, only facts and visual observations used; none
of their pictures, geometry, textures or code is included in this repository.

- Royal Botanic Gardens, Kew, [Plants of the World Online, Palms of New Guinea (Baker et al., 2024)](https://powo.science.kew.org/taxon/urn:lsid:ipni.org:names:666160-1/general-information):
  crown 20–40 leaves; total leaf up to 6 m, about 90–120 pinnae per side,
  central pinna around 1 m long and 2–5 cm broad. It also records distal rachis
  twist, not implemented here.
- Singapore National Parks Board, [Cocos nucifera](https://www.nparks.gov.sg/florafaunaweb/flora/5/6/5618):
  80–100 pairs; leaflet dimensions 50–150 cm by 1.5–5 cm; raised longitudinal
  rib and increasingly drooping fronds. 90 pairs is within both these count ranges.
- CSIRO, [Australian Tropical Rainforest Plants, PDF (2020)](https://apps.lucidcentral.org/rainforest/pdf/entities/cocos_nucifera.pdf#page=1):
  frond 4.5–5.5 m with proximal leaf stalk about one quarter; regular linear
  pinnae; its count (100–125 pairs) differs from the other flora accounts.
  The code uses the overlapping NParks/Kew count, not a claim of fitting the
  Australian specimen. [USDA Forest Service 1989 / University of Hawaii 2003](https://www3.ctahr.hawaii.edu/gsp/doc/Forestry/Little_Skolmen_CFT/CFT_Cocos_nucifera.pdf#page=1)
  describes 3.7–6 m full leaves, and 0.5–1.1 m long, narrow pinnae; distal
  ones shorter. These inform the more modest leaf length selection.
- FAO [Maldives palm species account](https://www.fao.org/4/ai387e/AI387E07.htm):
  broadest mature frond lengths up to 6 m and widths 1.5–2 m.
- Patti J. Anderson, [USDA IDTools palm identification sheet](https://idtools.org/tools/1041/index.cfm?entityID=3208&packageID=1109):
  mature pinnae fold along the midrib (reduplicate, the two margins lower).
  Actual photos directly viewed: [Fairchild Tropical Botanic Garden whole palm](https://idtools.org/tools/1041/images/Cocos_habit_80797A_2001FTG.jpg),
  [leaflets](https://idtools.org/tools/1041/images/Cocos_leaflt_pja.jpg),
  [detail of leaflet attachment](https://idtools.org/tools/1041/images/Cocos_close_leaflt_pja.jpg),
  [underside midrib](https://idtools.org/tools/1041/images/Cocos_ramenta.jpg).
  Key observations: crowded, slender, individual blades distributed along
  both sides of a substantial rachis; insertion bases narrow, tip pointed;
  midrib pale and raised; lower mature fronds and pinnae curve down, whereas
  young blades rise. Crown and frond are not a single broad green card.

## Iterations and result

The original model's 14 fronds each had 11 pair stations, each card only
five vertices. First opt-in prototype kept its short rachides and packed 90
pairs onto each: quantitative dimensions improved but the actual render read
as broad paddles. Second iteration narrowed the gaps and made leaflet centerline
bend an arc (preserving the designed arc length), but the still-short axes
made blades visibly too broad relative to leaf length. Third and final
candidate uses the source-supported frond length and preserves the crown
attachment and original curve shape, trunk, fruit and default seed path.
It is not a change to trunk generation nor to physical branching laws.

The detailed option uses 90 pairs per frond, inserted by arclength starting
after the proximal quarter, mildly staggered. Each blade has an attached root,
three narrow folded cross-sections and acute tip (11 vertices, 12 positive
triangles). Fold, bend and local small tip variation are **our artistic
parameters**, not measurements of elasticity or wind response; no extra
random-state draws, and no new dependencies. Existing crown spread scales
the detailed geometry; extreme stylized custom scales are not treated as adult
botanical measurements. The dimensions are an informed synthesis, not a
particular measured individual.

### Seed 523, standard CPU renderer, 960×720 SS2, default viewing angles

| Quantity | Original | Opt-in |
| --- | ---: | ---: |
| Fronds (unchanged) | 14 | 14 |
| Leaflet pairs/frond | 11 | 90 |
| Individual pinnae | 308 | 2,520 |
| Total leaf arclength incl. petiole (m) | 2.51–3.69 | 4.14–5.13 |
| Blade max width range (cm) | 8.09–10.45 | 1.70–3.08 |
| Middle leaflet widths (cm) | — | 2.49–3.08 |
| Middle root-tip chord length (m) | — | 0.889–0.967 |
| Midrib ridge height (mm) | — | 2.72–4.93 |
| Largest base-to-tube surface gap (m) | — | 8.78e−7 |
| Total vertices | 2,741 | 28,921 |
| Total triangles | 3,200 | 32,516 |
| Degenerate triangles (area ≤1e−12 m²) | 0 | 0 |
| Maximum normal length error | ≤1.20e−7 | ≤1.79e−7 |
| GLB payload (bytes) | 141,144 | 1,435,436 |

Root coordinates (frond attachment centers, within 1 µm), stem and six
fruit meshes unchanged; stem and fruit positions/normals/colors/indices
are exact. The frond length, canopy bounds and leaf geometry intentionally
change in the opt-in. Same pipe splits; no claim of actual vascular area.
All legacy presets and their independent numeric contract are intact.

![Original preset](qa/coconut-pinnate-old-20261225.jpg)
![Opt-in pinnate detail](qa/coconut-pinnate-new-20261225.jpg)

Actual output directly inspected. The detailed result shows much finer
individual pinna lines and larger, more realistically slender fronds with
drooping lower blades; the old sparse sawtooth leaves are gone. Upper
overlapping leaf surfaces still look like flat green patches at this
camera scale. It remains a stylized low-poly tree rather than a photograph.

![Rejected first dense-leaflet prototype with short shafts](qa/coconut-pinnate-v1-hold-20261225.jpg)

### Reproduction and costs

`python -m pytest tests/test_palm_pinnate.py` will exercise five separate
tests: default compatibility, blade fold and unit geometry, actual paired
roots and dimensions, deterministic GLB and finite mesh/normals, and both
spread/density extremes. Direct execution in an existing Python 3.12
cloud environment passed these five and ten old cases (15/15, 10.60 s).
All six default and six seed=1 GLBs matched the latest accepted parent
byte for byte; the detail GLB also matched the pre-rebase candidate exactly.

Observed final before/after comparison generation times 0.25/2.33 s;
GLB serialization 0.0013/0.0353 s; CPU rendering 0.50/0.36 s,
all single samples on a shared cloud CPU. Do not infer a speedup from the
render timing. More geometry costs roughly 10.2× output size. Entire
final matched comparison took 5.74 s. The details and measurements for
the three attempts are in the JSON. No network in generation, no packages
installed, no expenditure. CLI/Studio and all six default settings remain unchanged.

### Three worst remaining faults

1. Whole crown is not photo-real: too few 14 fronds for the adult crown
   range in Kew, overly regular architecture and flat-looking overlap
   at the crown top; no aged/damaged blade or vegetative growth model.
2. No continuous inter-leaf collision/wind or leaf material model; the
   blade attachment is real geometry but neighboring leaf intersections
   are not globally certified. No distal rachis torsion or individual
   rib microtexture, no petiole sheath.
3. Simplified trunk, fruit and lighting remain stylized; high detail has
   higher geometry cost and aliasing. No artistic score/pass is claimed.
