"""Strict opt-in raster input, near-plane and constant camera-Z tie regressions."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import warnings
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from floramesh import FloraParams, generate_flora, render_flora
from floramesh import raster, renderer


def test_bad_numeric_metadata_and_mesh_material_arrays_reject_before_backdrop():
    flora = generate_flora(FloraParams(preset="sakura-cherry"))
    bark = flora.primitives["bark"]
    masked_pos = np.ma.array(bark.positions.copy(), mask=False)
    masked_pos.data[0, 0] = np.nan
    masked_pos.mask[0, 0] = True
    malformed = (np.complex128(1 + 2j), np.array([1.]), np.array(True),
                 np.ma.array(1., mask=False), np.ma.masked, True, "1", 10**400, np.nan)
    with warnings.catch_warnings(record=True) as seen, patch.object(
            renderer, "_studio_backdrop", side_effect=AssertionError("invalid work")) as bg:
        warnings.simplefilter("always")
        for bad in malformed:
            for key in ("azimuth", "elevation"):
                with pytest.raises(ValueError):
                    render_flora(flora, pixel_depth=True, width=32, height=24, **{key: bad})
            for override in ({"canopy_radius_m": bad},
                             {"bounds_min": (bad, 0., 0.)}):
                copy = replace(flora, stats=replace(flora.stats, **override))
                with pytest.raises(ValueError):
                    render_flora(copy, pixel_depth=True, width=32, height=24)
        for field, buffer in (
                ("positions", masked_pos),
                ("colors", np.ma.array(bark.colors, mask=True)),
                ("indices", np.ma.array(bark.indices, mask=True)),
                ("positions", bark.positions.astype(np.float16)),
                ("positions", bark.positions.astype(np.int32)),
                ("colors", bark.colors.astype(np.float64)),
                ("positions", bark.positions.tolist()),
                ("indices", bark.indices.astype(np.float32)),
        ):
            copy = replace(flora, primitives={**flora.primitives, "bark": replace(bark, **{field: buffer})})
            with pytest.raises(ValueError):
                render_flora(copy, pixel_depth=True, width=32, height=24)
        bg.assert_not_called()
        assert not seen


def test_projected_masks_and_unrepresentable_values_reject_without_warning():
    p = np.array([[[0., 0.], [6., 0.], [0., 6.]]])
    z = np.array([[1., 2., 3.]])
    avg = z.mean(axis=1)
    colors = np.array([[255, 0, 0]], np.uint8)
    bg = Image.new("RGB", (8, 8))
    args = [p, z, avg, colors]
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for i in range(4):
            masked = list(args)
            masked[i] = np.ma.array(masked[i], mask=True)
            with pytest.raises(ValueError):
                raster.rasterize_pixel_depth(bg, *masked)
        bad_cases = [
            (p.tolist(), z, avg, colors),
            (p + 1j, z, avg, colors),
            (p, z.astype(bool), avg, colors),
            (p, z, avg + 1j, colors),
            (p + 1e9, z, avg, colors),
            (p, np.full_like(z, np.inf), avg, colors),
        ]
        if np.finfo(np.longdouble).max > np.finfo(np.float64).max:
            huge = np.finfo(np.longdouble).max
            bad_cases.extend([(np.full(p.shape, huge, dtype=np.longdouble), z, avg, colors),
                              (p, np.full(z.shape, huge, dtype=np.longdouble), avg, colors)])
        for bad in bad_cases:
            with pytest.raises(ValueError):
                raster.rasterize_pixel_depth(bg, *bad)
        # Float16 projected coordinates/depths are safe after the float64 cast.
        actual = raster.rasterize_pixel_depth(bg, p.astype(np.float16), z.astype(np.float16), avg, colors)
        expected = raster.rasterize_pixel_depth(bg, p, z, avg, colors)
        np.testing.assert_array_equal(actual, expected)
        assert not seen


def test_constant_camera_z_overlap_with_different_barycentrics_is_exact_tie():
    # Prior weighted summation of three equal reciprocals disagreed by an ULP.
    # At pixel (6,0) these different triangles are both interior and z=3.
    p = np.array([[[19, 11], [-2, 8], [16, -5]],
                  [[12, -3], [23, 0], [10, 23]]], dtype=float) / 2.
    z = np.full((2, 3), 3.)
    c = np.array([[255, 0, 0], [0, 255, 0]], np.uint8)
    bg = Image.new("RGB", (9, 7))
    for limit in (65536, 11):
        with patch.object(raster, "MAX_TILE_SAMPLES", limit):
            result = np.asarray(raster.rasterize_pixel_depth(bg, p, z, z.mean(axis=1), c))
        np.testing.assert_array_equal(result[0, 6], c[1])


def test_exact_rational_pixel_oracle_seeded_constant_and_variable_depth():
    rng = np.random.default_rng(19)
    width, height = 9, 7
    bg = Image.new("RGB", (width, height))
    for k in range(32):
        p2 = rng.integers(-6, 25, (9, 3, 2))
        z = rng.integers(1, 9, (9, 3)).astype(float) if k % 2 == 0 else np.full((9, 3), 3.)
        c = np.column_stack([np.arange(1, 10), np.zeros((9, 2))]).astype(np.uint8)
        avg = z.mean(axis=1)
        expected = np.asarray(bg).copy()
        for y in range(height):
            for x in range(width):
                best = Fraction(0)
                for i in np.argsort(-avg):
                    a, b, d = p2[i].tolist()
                    ex, ey = b[0] - a[0], b[1] - a[1]
                    fx, fy = d[0] - a[0], d[1] - a[1]
                    det = ex * fy - ey * fx
                    if det == 0:
                        continue
                    qx, qy = 2*x + 1 - a[0], 2*y + 1 - a[1]
                    u = Fraction(qx * fy - qy * fx, det)
                    v = Fraction(ex * qy - ey * qx, det)
                    w = 1 - u - v
                    if min(u, v, w) < 0:
                        continue
                    inv = w / int(z[i, 0]) + u / int(z[i, 1]) + v / int(z[i, 2])
                    if inv >= best:
                        expected[y, x] = c[i]
                        best = inv
        actual = raster.rasterize_pixel_depth(bg, p2 / 2, z, avg, c)
        np.testing.assert_array_equal(actual, expected)
        with patch.object(raster, "MAX_TILE_SAMPLES", 11):
            tiled = raster.rasterize_pixel_depth(bg, p2 / 2, z, avg, c)
        np.testing.assert_array_equal(tiled, expected)


def test_projected_near_plane_and_empty_controls_are_unchanged():
    p = np.array([[[0., 0.], [6., 0.], [0., 6.]]])
    c = np.array([[255, 0, 0]], np.uint8)
    bg = Image.new("RGB", (8, 8))
    for depth in (0., .15, np.nextafter(.15, 0.)):
        with pytest.raises(ValueError):
            raster.rasterize_pixel_depth(bg, p, np.full((1, 3), depth), np.array([depth]), c)
    for depth in (np.nextafter(.15, np.inf), np.float32(.15), 1.):
        z = np.full((1, 3), depth)
        actual = np.asarray(raster.rasterize_pixel_depth(bg, p, z, z.mean(axis=1), c))
        assert np.count_nonzero(actual[:, :, 0]) > 0
    z = np.ones((1, 3))
    for pp in (p + 1e6, p * 0):
        np.testing.assert_array_equal(raster.rasterize_pixel_depth(bg, pp, z, z.mean(axis=1), c), bg)
    np.testing.assert_array_equal(raster.rasterize_pixel_depth(bg, p[:0], z[:0], np.empty(0), c[:0]), bg)
