"""Bounded CPU pixel-depth option: independent analytic and regression controls."""
from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from floramesh import (
    PRESETS,
    FloraParams,
    build_glb_bytes,
    generate_flora,
    raster,
    render_flora,
    renderer,
)


def _triple():
    p = np.array([
        [[0., 0.], [6., 0.], [0., 6.]],  # crossing perspective red
        [[0., 0.], [6., 0.], [0., 6.]],  # constant-depth blue
        [[4., 4.], [4., 7.], [7., 4.]],  # disjoint reverse winding
        [[1., 1.], [2., 2.], [3., 3.]],  # degenerate
    ])
    z = np.array([[1., 5., 1.], [2., 2., 2.], [3., 3., 3.], [1., 1., 1.]])
    c = np.array([[200, 2, 3], [4, 5, 230], [6, 220, 8], [250, 0, 0]], np.uint8)
    return p, z, c


def test_pixel_depth_matches_independent_pixel_center_perspective_oracle():
    p, z, c = _triple()
    bg = Image.new("RGB", (8, 8), (12, 12, 12))
    actual = np.asarray(raster.rasterize_pixel_depth(bg, p, z, z.mean(axis=1), c))
    expected = np.asarray(bg).copy()
    for y in range(8):
        for x in range(8):
            best = 0.
            for i in np.argsort(-z.mean(axis=1)):
                mat = np.vstack((p[i].T, np.ones(3)))
                if abs(np.linalg.det(mat)) < 1e-12:
                    continue
                w = np.linalg.solve(mat, [x + .5, y + .5, 1.])
                if np.any(w < -1e-12):
                    continue
                inv = float(w @ (1. / z[i]))
                if inv >= best:
                    expected[y, x] = c[i]
                    best = inv
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[0, 0], c[0])
    np.testing.assert_array_equal(actual[0, 4], c[1])
    np.testing.assert_array_equal(actual[5, 4], c[2])
    np.testing.assert_array_equal(actual[7, 7], [12, 12, 12])


def test_tile_boundaries_and_exact_depth_ties_preserve_image():
    p, z, c = _triple()
    bg = Image.new("RGB", (8, 8), (12, 12, 12))
    baseline = raster.rasterize_pixel_depth(bg, p, z, z.mean(axis=1), c)
    with patch.object(raster, "MAX_TILE_SAMPLES", 8):
        tiled = raster.rasterize_pixel_depth(bg, p, z, z.mean(axis=1), c)
    np.testing.assert_array_equal(np.asarray(tiled), np.asarray(baseline))
    # Equal-depth overlaps deliberately retain the legacy sorting tie.
    same_z = np.full((2, 3), 2.)
    av = same_z.mean(axis=1)
    same = np.asarray(raster.rasterize_pixel_depth(bg, p[:2], same_z, av, c[:2]))
    np.testing.assert_array_equal(same[0, 0], c[np.argsort(-av)[-1]])
    apart = np.array([[2., 2., 2.], [4., 4., 4.]])
    closer = np.asarray(raster.rasterize_pixel_depth(bg, p[:2], apart, apart.mean(axis=1), c[:2]))
    np.testing.assert_array_equal(closer[0, 0], c[0])


def test_mixed_batches_and_tiled_fallback_keep_cross_batch_depth_ties():
    # Several identical projected triangles cross batch boundaries;
    # the wide rectangle uses tiled fallback between smaller batches.
    small = np.array([[0., 0.], [3., 0.], [0., 3.]])
    large = np.array([[0., 0.], [7., 0.], [0., 7.]])
    p = np.array([small, small, large, small, small, small])
    z = np.array([[2., 2., 2.], [2., 2., 2.], [2., 2., 2.],
                  [2., 2., 2.], [1., 5., 1.], [2., 2., 2.]])
    c = np.arange(18, dtype=np.uint8).reshape(6, 3) * 13
    av = z.mean(axis=1)
    bg = Image.new("RGB", (8, 8), (12, 12, 12))
    a = np.asarray(raster.rasterize_pixel_depth(bg, p, z, av, c))
    with patch.object(raster, "MAX_TILE_SAMPLES", 10):
        b = np.asarray(raster.rasterize_pixel_depth(bg, p, z, av, c))
    np.testing.assert_array_equal(a, b)
    assert np.any(a != np.asarray(bg))


def test_projected_invalid_or_excess_work_is_rejected_before_buffers():
    p, z, c = _triple()
    bg = Image.new("RGB", (8, 8), (12, 12, 12))
    with patch.object(raster, "MAX_BOUNDING_SAMPLES", 1), pytest.raises(ValueError, match="work"):
        raster.rasterize_pixel_depth(bg, p, z, z.mean(axis=1), c)
    for q, zz, av in (
        (p * np.nan, z, z.mean(axis=1)),
        (p * 1e30, z, z.mean(axis=1)),
        (p, z * 0, z.mean(axis=1)),
        (p, z * .01, z.mean(axis=1)),
        (p, z, z.mean(axis=1) * np.inf),
    ):
        with pytest.raises(ValueError):
            raster.rasterize_pixel_depth(bg, q, zz, av, c)
    with patch.object(raster, "MAX_MESH_TRIANGLES", 1), pytest.raises(ValueError, match="budget"):
        raster.rasterize_pixel_depth(bg, p, z, z.mean(axis=1), c)


def test_opt_in_limits_precede_backdrop_allocation():
    flora = generate_flora(FloraParams(preset="tropical-palm"))
    with patch.object(renderer, "_studio_backdrop", side_effect=AssertionError("unbounded work")) as bg:
        for extra in (
            {"width": 0}, {"width": 1921}, {"width": True}, {"height": 1.5},
            {"width": 1920, "height": 1080, "supersample": 2},
            {"supersample": 3}, {"azimuth": np.nan}, {"elevation": np.inf},
            {"pixel_depth": "yes"},
        ):
            args = {"width": 120, "height": 90, "pixel_depth": True, **extra}
            with pytest.raises(ValueError):
                render_flora(flora, **args)
        with patch.object(raster, "MAX_MESH_TRIANGLES", 1), pytest.raises(ValueError, match="mesh budget"):
            render_flora(flora, width=120, height=90, pixel_depth=True)
        saved = flora.primitives["bark"].positions[0, 0]
        try:
            flora.primitives["bark"].positions[0, 0] = np.nan
            with pytest.raises(ValueError, match="finite"):
                render_flora(flora, width=120, height=90, pixel_depth=True)
        finally:
            flora.primitives["bark"].positions[0, 0] = saved
        bg.assert_not_called()


def test_explicit_false_default_and_mesh_identity_across_species():
    for name in PRESETS:
        flora = generate_flora(FloraParams(preset=name))
        glb = build_glb_bytes(flora)
        a = render_flora(flora, width=180, height=120, supersample=1)
        b = render_flora(flora, width=180, height=120, supersample=1, pixel_depth=False)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        assert build_glb_bytes(flora) == glb


def test_actual_ranked_palm_small_optin_changes_pixels_not_geometry():
    flora = generate_flora(FloraParams(
        preset="tropical-palm", palm_leaflet_detail=True, palm_crown_phyllotaxis=True,
    ))
    glb = build_glb_bytes(flora)
    legacy = render_flora(flora, width=320, height=240, supersample=1, hud=False)
    new = render_flora(flora, width=320, height=240, supersample=1, hud=False, pixel_depth=True)
    assert new.size == legacy.size == (320, 240)
    assert not np.array_equal(np.asarray(legacy), np.asarray(new))
    assert build_glb_bytes(flora) == glb
