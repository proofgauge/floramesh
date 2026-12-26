"""Shared checks for the triangles actually written by both mesh writers."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from .generator import FloraMesh, FloraParams, MaterialSpec, MeshPrimitive


def check_generation_settings(params: FloraParams) -> None:
    """Reject values that a CLI or studio export would otherwise silently clamp."""
    if params.seed is not None and params.seed < 0:
        raise ValueError("seed must be a non-negative integer")
    for name, value, low, high in (
        ("depth", params.branch_depth, 2, 5),
        ("spread", params.crown_spread, 0.5, 1.8),
        ("foliage", params.foliage_density, 0.35, 2.0),
        ("wind", params.wind_lean, -0.7, 0.7),
    ):
        if value is not None and (not math.isfinite(value) or not low <= value <= high):
            raise ValueError(f"{name} must be finite and between {low} and {high}")


def _vectors(values: np.ndarray, field: str) -> np.ndarray:
    if np.ma.isMaskedArray(values):
        raise ValueError(f"{field}: masked values are not supported")
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu" or raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError(f"{field}: expected a real (N, 3) array")
    if not np.isfinite(raw).all():
        raise ValueError(f"{field}: all values must be finite")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        out = np.ascontiguousarray(raw, dtype="<f4")
    if not np.isfinite(out).all():
        raise ValueError(f"{field}: value outside float32 range")
    return out


def _check_material(spec: MaterialSpec) -> None:
    for field in ("base_color", "roughness", "metallic"):
        value = getattr(spec, field)
        raw = np.asarray(value)
        shape = (3,) if field == "base_color" else ()
        if (np.ma.isMaskedArray(value) or raw.shape != shape or raw.dtype.kind not in "fiu"
                or not np.isfinite(raw).all() or np.any(raw < 0) or np.any(raw > 1)):
            raise ValueError(f"{spec.name}.{field}: expected finite values in [0, 1]")
    if not isinstance(spec.double_sided, (bool, np.bool_)):
        raise ValueError(f"{spec.name}.double_sided: expected a boolean")


def _check_primitive(name: str, primitive: MeshPrimitive) -> MeshPrimitive:
    pos = _vectors(primitive.positions, f"{name}.positions")
    normals = _vectors(primitive.normals, f"{name}.normals")
    colors = _vectors(primitive.colors, f"{name}.colors")
    if len(pos) != len(normals) or len(pos) != len(colors):
        raise ValueError(f"{name}: positions, normals and colors must have matching counts")
    if np.any(np.abs(np.linalg.norm(normals.astype(np.float64), axis=1) - 1.0) > 1e-5):
        raise ValueError(f"{name}.normals: expected unit vectors")
    raw_colors = np.asarray(primitive.colors)
    if np.any(raw_colors < 0) or np.any(raw_colors > 1):
        raise ValueError(f"{name}.colors: sRGB values must be in [0, 1]")

    indices = np.asarray(primitive.indices)
    if (np.ma.isMaskedArray(primitive.indices) or indices.ndim != 2 or indices.shape[1] != 3
            or indices.dtype.kind not in "iu"):
        raise ValueError(f"{name}.indices: expected an integer (M, 3) array")
    if not len(indices) or not len(pos):
        raise ValueError(f"{name}: expected a nonempty triangle mesh")
    # Check the original signedness and width before casting. 0xffffffff is
    # also reserved for primitive restart by glTF.
    if int(indices.min()) < 0 or int(indices.max()) >= min(len(pos), 0xFFFFFFFF):
        raise ValueError(f"{name}.indices: vertex index out of range")
    indices = np.ascontiguousarray(indices, dtype="<u4")
    # Coordinates can collapse together when rounded to the interchange dtype.
    # Test the actual float32 positions, using float64 for the cross product.
    for start in range(0, len(indices), 32768):
        a, b, c = pos[indices[start:start + 32768]].astype(np.float64).transpose(1, 0, 2)
        if np.any(np.all(np.cross(b - a, c - a) == 0, axis=1)):
            raise ValueError(f"{name}: degenerate triangle at float32 precision")
    return MeshPrimitive(pos, normals, colors, indices)


def checked_primitives(flora: FloraMesh) -> Iterator[tuple[str, MaterialSpec, MeshPrimitive]]:
    """Yield canonical little-endian arrays, preserving the generator's primitive order."""
    if not flora.primitives:
        raise ValueError("mesh contains no primitives")
    names = set()
    for key, primitive in flora.primitives.items():
        if key not in flora.materials:
            raise ValueError(f"{key}: missing material")
        spec = flora.materials[key]
        if not isinstance(spec.name, str) or not spec.name.strip() or spec.name in names:
            raise ValueError(f"{key}: expected a distinct, nonempty material name")
        names.add(spec.name)
        _check_material(spec)
        yield key, spec, _check_primitive(key, primitive)
