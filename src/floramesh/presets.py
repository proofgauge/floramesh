"""Declarative botanical species presets for floramesh."""

from __future__ import annotations

from dataclasses import dataclass

RGB = tuple[float, float, float]


@dataclass(frozen=True)
class SpeciesPreset:
    """Declarative specification for a procedural 3D botanical species."""

    name: str
    display_name: str
    scientific_name: str
    archetype: str
    description: str
    default_seed: int
    trunk_height: float
    trunk_radius: float
    branch_depth: int
    crown_spread: float
    foliage_density: float
    wind_lean: float
    phototropism: float
    gnarl: float
    root_flare: float
    flute_strength: float
    bark_base: RGB
    bark_tip: RGB
    foliage_sun: RGB
    foliage_mid: RGB
    foliage_shade: RGB
    foliage_highlight: RGB
    plinth_top: RGB
    plinth_side: RGB
    accent_color: RGB
    accent_kind: str  # "none" | "petals" | "leaves" | "coconuts" | "snow"
    camera_azimuth: float
    camera_elevation: float


PRESETS: dict[str, SpeciesPreset] = {
    "sakura-cherry": SpeciesPreset(
        name="sakura-cherry",
        display_name="Sakura Cherry",
        scientific_name="Prunus x yedoensis",
        archetype="deciduous",
        description="Spreading Japanese cherry blossom with gnarled dark bark, blush-pink blossom clouds, and fallen petals.",
        default_seed=104,
        trunk_height=2.35,
        trunk_radius=0.27,
        branch_depth=4,
        crown_spread=1.24,
        foliage_density=1.42,
        wind_lean=0.08,
        phototropism=0.24,
        gnarl=0.34,
        root_flare=1.42,
        flute_strength=0.08,
        bark_base=(0.21, 0.14, 0.13),
        bark_tip=(0.33, 0.23, 0.21),
        foliage_sun=(1.00, 0.79, 0.87),
        foliage_mid=(0.96, 0.56, 0.72),
        foliage_shade=(0.72, 0.28, 0.46),
        foliage_highlight=(1.00, 0.92, 0.96),
        plinth_top=(0.24, 0.35, 0.21),
        plinth_side=(0.18, 0.17, 0.16),
        accent_color=(0.98, 0.78, 0.86),
        accent_kind="petals",
        camera_azimuth=34.0,
        camera_elevation=18.0,
    ),
    "ancient-oak": SpeciesPreset(
        name="ancient-oak",
        display_name="Ancient Oak",
        scientific_name="Quercus robur",
        archetype="oak",
        description="Broad stately temperate oak with thick fluted trunk, spreading horizontal boughs, and sunlit emerald canopy.",
        default_seed=209,
        trunk_height=2.95,
        trunk_radius=0.52,
        branch_depth=4,
        crown_spread=1.08,
        foliage_density=1.55,
        wind_lean=0.04,
        phototropism=0.20,
        gnarl=0.38,
        root_flare=1.68,
        flute_strength=0.22,
        bark_base=(0.25, 0.19, 0.14),
        bark_tip=(0.39, 0.30, 0.22),
        foliage_sun=(0.53, 0.70, 0.25),
        foliage_mid=(0.30, 0.51, 0.19),
        foliage_shade=(0.13, 0.26, 0.11),
        foliage_highlight=(0.68, 0.79, 0.34),
        plinth_top=(0.25, 0.33, 0.18),
        plinth_side=(0.20, 0.18, 0.15),
        accent_color=(0.45, 0.55, 0.22),
        accent_kind="none",
        camera_azimuth=28.0,
        camera_elevation=17.0,
    ),
    "alpine-spruce": SpeciesPreset(
        name="alpine-spruce",
        display_name="Alpine Spruce",
        scientific_name="Picea abies",
        archetype="conifer",
        description="Tall conical evergreen conifer with whorled drooping needle boughs and snow-dusted upper tips.",
        default_seed=317,
        trunk_height=7.60,
        trunk_radius=0.24,
        branch_depth=3,
        crown_spread=0.98,
        foliage_density=1.12,
        wind_lean=0.03,
        phototropism=0.06,
        gnarl=0.10,
        root_flare=1.38,
        flute_strength=0.06,
        bark_base=(0.31, 0.20, 0.14),
        bark_tip=(0.44, 0.29, 0.20),
        foliage_sun=(0.20, 0.45, 0.30),
        foliage_mid=(0.11, 0.30, 0.20),
        foliage_shade=(0.05, 0.16, 0.12),
        foliage_highlight=(0.91, 0.95, 0.98),
        plinth_top=(0.76, 0.82, 0.86),
        plinth_side=(0.20, 0.22, 0.25),
        accent_color=(0.92, 0.96, 0.99),
        accent_kind="snow",
        camera_azimuth=38.0,
        camera_elevation=15.0,
    ),
    "bonsai-pine": SpeciesPreset(
        name="bonsai-pine",
        display_name="Bonsai Black Pine",
        scientific_name="Pinus thunbergii",
        archetype="bonsai",
        description="Sculptural windswept Japanese black pine with dramatic S-curved trunk and flat layered needle pads.",
        default_seed=412,
        trunk_height=2.45,
        trunk_radius=0.27,
        branch_depth=3,
        crown_spread=1.18,
        foliage_density=1.32,
        wind_lean=0.18,
        phototropism=0.14,
        gnarl=0.52,
        root_flare=1.62,
        flute_strength=0.18,
        bark_base=(0.24, 0.22, 0.20),
        bark_tip=(0.37, 0.33, 0.30),
        foliage_sun=(0.34, 0.56, 0.29),
        foliage_mid=(0.21, 0.40, 0.20),
        foliage_shade=(0.10, 0.23, 0.13),
        foliage_highlight=(0.45, 0.65, 0.35),
        plinth_top=(0.23, 0.34, 0.19),
        plinth_side=(0.14, 0.14, 0.15),
        accent_color=(0.28, 0.42, 0.24),
        accent_kind="none",
        camera_azimuth=22.0,
        camera_elevation=19.0,
    ),
    "tropical-palm": SpeciesPreset(
        name="tropical-palm",
        display_name="Tropical Coconut Palm",
        scientific_name="Cocos nucifera",
        archetype="palm",
        description="Curved ringed palm trunk crowned with radiating arched feather fronds and a cluster of coconuts.",
        default_seed=523,
        trunk_height=6.80,
        trunk_radius=0.22,
        branch_depth=2,
        crown_spread=1.12,
        foliage_density=1.05,
        wind_lean=0.34,
        phototropism=0.30,
        gnarl=0.16,
        root_flare=1.45,
        flute_strength=0.05,
        bark_base=(0.46, 0.38, 0.30),
        bark_tip=(0.64, 0.54, 0.43),
        foliage_sun=(0.49, 0.72, 0.24),
        foliage_mid=(0.27, 0.52, 0.18),
        foliage_shade=(0.12, 0.29, 0.11),
        foliage_highlight=(0.66, 0.82, 0.33),
        plinth_top=(0.68, 0.58, 0.42),
        plinth_side=(0.26, 0.22, 0.17),
        accent_color=(0.35, 0.23, 0.12),
        accent_kind="coconuts",
        camera_azimuth=30.0,
        camera_elevation=16.0,
    ),
    "autumn-maple": SpeciesPreset(
        name="autumn-maple",
        display_name="Autumn Momiji Maple",
        scientific_name="Acer palmatum",
        archetype="maple",
        description="Graceful Japanese multi-stem maple with fiery crimson, vermilion, and golden autumn foliage.",
        default_seed=631,
        trunk_height=1.95,
        trunk_radius=0.17,
        branch_depth=4,
        crown_spread=1.22,
        foliage_density=1.15,
        wind_lean=0.09,
        phototropism=0.22,
        gnarl=0.36,
        root_flare=1.35,
        flute_strength=0.06,
        bark_base=(0.36, 0.29, 0.25),
        bark_tip=(0.50, 0.42, 0.37),
        foliage_sun=(0.95, 0.36, 0.12),
        foliage_mid=(0.82, 0.14, 0.11),
        foliage_shade=(0.46, 0.05, 0.09),
        foliage_highlight=(1.00, 0.76, 0.20),
        plinth_top=(0.24, 0.32, 0.18),
        plinth_side=(0.18, 0.16, 0.15),
        accent_color=(0.86, 0.20, 0.12),
        accent_kind="leaves",
        camera_azimuth=40.0,
        camera_elevation=18.0,
    ),
}


def list_presets() -> list[SpeciesPreset]:
    """Return all species presets in declarative order."""
    return list(PRESETS.values())


def get_preset(name: str) -> SpeciesPreset:
    """Lookup a species preset by slug (case-insensitive)."""
    key = name.strip().lower()
    if key not in PRESETS:
        available = ", ".join(PRESETS)
        raise KeyError(f"Unknown species preset '{name}'. Available: {available}")
    return PRESETS[key]
