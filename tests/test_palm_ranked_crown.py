"""Ranked crown experimental contract, independent of the prior detail option."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from floramesh import PRESETS, FloraParams, build_glb_bytes, generate_flora, parse_glb
from floramesh.generator import _palm_ranked_crown_spine


def _ranked(**kwargs):
    return FloraParams(
        preset="tropical-palm", palm_leaflet_detail=True,
        palm_crown_phyllotaxis=True, **kwargs,
    )


def _geometry(flora):
    blocks = flora.primitives["foliage"].positions.reshape(flora.stats.foliage_clusters, 2033, 3)
    rings = blocks[:, :52].reshape(-1, 13, 4, 3).astype(np.float64)
    centers = rings.mean(axis=2)
    leaves = blocks[:, 53:].reshape(-1, 180, 11, 3).astype(np.float64)
    return rings, centers, leaves


def test_crown_optin_and_prior_modes_are_separate():
    for name in PRESETS:
        p = FloraParams(preset=name)
        assert build_glb_bytes(generate_flora(p)) == build_glb_bytes(
            generate_flora(replace(p, palm_crown_phyllotaxis=False))
        )
    for wrong in (None, "yes", 1, np.bool_(True)):
        with pytest.raises(ValueError, match="must be a bool"):
            generate_flora(FloraParams(preset="tropical-palm",
                                       palm_leaflet_detail=True, palm_crown_phyllotaxis=wrong))
    with pytest.raises(ValueError, match="requires palm_leaflet_detail"):
        generate_flora(FloraParams(preset="tropical-palm", palm_crown_phyllotaxis=True))
    with pytest.raises(ValueError, match="only supported"):
        generate_flora(FloraParams(preset="ancient-oak",
                                   palm_leaflet_detail=True, palm_crown_phyllotaxis=True))


def test_analytic_rank_curve_retains_root_and_segment_lengths():
    crown = np.array([1.6, 6.8, .3])
    direction = np.array([1., 0., 0.])
    for n in (20, 28, 40):
        angles = []
        for rank in range(1, n + 1):
            spine = _palm_ranked_crown_spine(crown, direction, 4.8, rank, n)
            np.testing.assert_array_equal(spine[0], crown)
            np.testing.assert_allclose(np.linalg.norm(np.diff(spine, axis=0), axis=1),
                                       .4, atol=2e-15, rtol=0)
            vector = spine[4] - spine[2]
            angle = np.degrees(np.arctan2(vector[1], vector[0]))
            angles.append(angle)
        assert angles[0] > 65 and abs(angles[13]) < 3 and angles[-1] < -30
        assert np.all(np.diff(angles) < 0)


def test_default_ranked_crown_real_mesh_attachment_and_phyllotaxis():
    old = generate_flora(FloraParams(preset="tropical-palm", palm_leaflet_detail=True))
    new = generate_flora(_ranked())
    assert old.stats.foliage_clusters == 14 and new.stats.foliage_clusters == 28
    for name in ("bark", "accent"):
        for field in ("positions", "normals", "colors", "indices"):
            np.testing.assert_array_equal(
                getattr(old.primitives[name], field), getattr(new.primitives[name], field)
            )
    rings, centers, leaves = _geometry(new)
    _, initial, _ = _geometry(old)
    np.testing.assert_allclose(centers[:, 0], np.broadcast_to(initial[0, 0], (28, 3)),
                               rtol=0, atol=1e-6)
    first = centers[:, 1] - centers[:, 0]
    az = np.degrees(np.arctan2(first[:, 2], first[:, 0]))
    np.testing.assert_allclose(np.diff(az) % 360, 138.0, atol=.001, rtol=0)
    middle = centers[:, 4] - centers[:, 2]
    incl = np.degrees(np.arctan2(middle[:, 1], np.hypot(middle[:, 0], middle[:, 2])))
    assert np.all(np.diff(incl) < 0)
    assert incl[0] > 65 and abs(incl[13]) < 3 and incl[-1] < -30
    assert leaves.shape == (28, 180, 11, 3)
    for tube, blades in zip(rings, leaves, strict=True):
        for side in (0, 1):
            line = tube[:, 2 * side]
            seg = np.diff(line, axis=0)
            delta = blades[side::2, 0, None] - line[None, :-1]
            u = np.clip((delta * seg[None, :, :]).sum(axis=-1)
                        / (seg * seg).sum(axis=-1)[None], 0., 1.)
            distance = np.linalg.norm(delta - u[:, :, None] * seg[None], axis=-1)
            assert distance.min(axis=1).max() < 3e-6
    assert new.stats.pipe_model_max_error < 1e-9
    for prim in new.primitives.values():
        assert np.isfinite(prim.positions).all() and np.isfinite(prim.normals).all()
        assert np.allclose(np.linalg.norm(prim.normals, axis=1), 1., atol=1e-6)
        tri = prim.positions[prim.indices].astype(np.float64)
        assert np.all(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
                                     axis=1) > 1e-12)
        assert prim.indices.max() < prim.vertex_count
    raw = build_glb_bytes(new)
    parsed = parse_glb(raw)
    assert parsed["total_length"] == len(raw) and parsed["version"] == 2
    for bv in parsed["json"]["bufferViews"]:
        assert bv["byteOffset"] + bv["byteLength"] <= parsed["bin_length"]


def test_ranked_count_remains_bounded_under_density_extremes():
    for density, count in ((.35, 20), (2., 40)):
        flora = generate_flora(_ranked(foliage_density=density, crown_spread=.5,
                                      include_plinth=False, seed=501))
        assert flora.stats.foliage_clusters == count
        _, _, leaves = _geometry(flora)
        assert leaves.shape == (count, 180, 11, 3)
        assert np.isfinite(flora.primitives["foliage"].positions).all()
