"""Small research rasterizer controls; no full production render."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from tools.diagnose_palm_depth import (
    Projection, fixture_check, image_from_ids, pillow_ids, pillow_painter, pixel_visibility,
)


def test_crossing_depth_independent_oracle():
    verdict = fixture_check()
    assert verdict["covered_samples"] == 27
    assert verdict["order_changes"] == 18
    assert verdict["independent_scalar_oracle_exact"]


def test_constant_non_crossing_and_equal_depth_controls():
    points = np.array([
        [[0., 0.], [5., 0.], [0., 5.]],
        [[0., 0.], [5., 0.], [0., 5.]],
    ])
    for z in (np.array([[2., 2., 2.], [4., 4., 4.]]),
              np.array([[2., 2., 2.], [2., 2., 2.]])):
        result = pixel_visibility(points, z, z.mean(axis=1), 6, 6)
        np.testing.assert_array_equal(result.painter, result.nearest)
        np.testing.assert_array_equal(result.painter_invz, result.nearest_invz)
        assert result.painter[5, 5] == -1
    with pytest.raises(ValueError, match="positive"):
        pixel_visibility(points, np.array([[2., 2., 2.], [4., 0., 4.]]), np.ones(2), 6, 6)
    with pytest.raises(ValueError, match="finite"):
        pixel_visibility(points * np.nan, np.ones((2, 3)), np.ones(2), 6, 6)


def test_rgb_label_instrument_is_the_actual_pillow_rasterization():
    points = np.array([
        [[1.333, 1.1], [5.28, 1.997], [2.35, 6.98]],
        [[1.8, .1], [6.95, 3.22], [2.30, 7.32]],
        [[1.9, 2.3], [1.90, 2.32], [1.94, 2.33]],
    ], dtype=np.float32)
    z = np.array([2., 3., 1.], np.float32)
    project = Projection(
        Image.new("RGB", (9, 9), (20, 30, 40)), points,
        z, np.repeat(z[:, None], 3, axis=1),
        np.array([[239, 9, 36], [27, 166, 199], [17, 83, 15]], dtype=np.uint8),
        np.array([True, True, False]),
    )
    labels = pillow_ids(project)
    np.testing.assert_array_equal(
        np.asarray(pillow_painter(project)), np.asarray(image_from_ids(project, labels)),
    )
    assert labels[8, 8] == -1
