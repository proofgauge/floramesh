"""floramesh: commercial-use procedural 3D tree & botanical mesh generator."""

from .exporter import build_glb_bytes, build_obj_mtl, export_glb, export_obj, parse_glb
from .generator import (
    FloraMesh,
    FloraParams,
    FloraStats,
    MaterialSpec,
    MeshPrimitive,
    generate_flora,
    pipe_model_child_radii,
)
from .presets import PRESETS, SpeciesPreset, get_preset, list_presets
from .renderer import render_demo_gif, render_flora, render_proof_sheet

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "PRESETS",
    "SpeciesPreset",
    "get_preset",
    "list_presets",
    "FloraParams",
    "FloraStats",
    "MaterialSpec",
    "MeshPrimitive",
    "FloraMesh",
    "generate_flora",
    "pipe_model_child_radii",
    "build_glb_bytes",
    "build_obj_mtl",
    "export_glb",
    "export_obj",
    "parse_glb",
    "render_flora",
    "render_proof_sheet",
    "render_demo_gif",
]
