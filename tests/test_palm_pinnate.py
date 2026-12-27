"""Opt-in coconut morphology, deterministic CPU geometry and GLB checks."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from floramesh import PRESETS, FloraParams, build_glb_bytes, generate_flora, parse_glb
from floramesh.generator import _palm_pinnate_leaflet


def _blocks(flora, detail):
    # Current 13-ring, 4-sided tapered rachis plus its tip cap vertex,
    # followed by 180 detailed 11-vertex blades or 22 legacy 5-vertex cards.
    n = 53 + (180 * 11 if detail else 22 * 5)
    return flora.primitives["foliage"].positions.reshape(flora.stats.foliage_clusters, n, 3)


def test_optin_is_explicit_and_legacy_default_equivalent():
    for name in PRESETS:
        p = FloraParams(preset=name)
        assert build_glb_bytes(generate_flora(p)) == build_glb_bytes(
            generate_flora(replace(p, palm_leaflet_detail=False))
        )
    with pytest.raises(ValueError, match="only supported"):
        generate_flora(FloraParams(preset="ancient-oak", palm_leaflet_detail=True))
    for invalid in (None, 1, "true", np.bool_(True)):
        with pytest.raises(ValueError, match="must be a bool"):
            generate_flora(FloraParams(preset="tropical-palm", palm_leaflet_detail=invalid))


def test_folded_leaflet_geometry_is_not_flat_or_degenerate():
    root = np.array([0., 2., 0.])
    tangent = np.array([1., 0., 0.])
    side = np.array([0., 0., 1.])
    for sign in (-1., 1.):
        for bend in (.28, .78, 1.35):
            verts, cols, faces = _palm_pinnate_leaflet(
                root, tangent, side, sign, .95, .03, bend,
                np.array([.2, .5, .1]), np.array([.1, .3, .08]),
            )
            assert verts.shape == cols.shape == (11, 3)
            assert faces.shape == (12, 3)
            np.testing.assert_array_equal(verts[0], root)
            assert verts[-1, 1] < root[1]
            for j in (1, 4, 7):
                assert verts[j + 1, 1] > (verts[j, 1] + verts[j + 2, 1]) / 2
            assert abs(np.linalg.norm(verts[6] - verts[4]) - .03) < 1e-12
            tri = verts[faces]
            normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            assert np.all(np.linalg.norm(normals, axis=1) > 1e-8)
            assert np.all(normals[:, 1] > 0)
            # 4 straight midrib panels approximate an arc of stated length,
            # never a sequence of stretched cards.
            arc = np.linalg.norm(np.diff(verts[[0, 2, 5, 8, 10]], axis=0), axis=1).sum()
            assert .98 * .95 < arc <= .95


def test_default_detailed_palm_morphology_and_exact_attachments():
    p = FloraParams(preset="tropical-palm")
    old = generate_flora(p)
    new = generate_flora(replace(p, palm_leaflet_detail=True))
    a, b = _blocks(old, False), _blocks(new, True)
    assert old.stats.foliage_clusters == new.stats.foliage_clusters == 14
    assert old.stats.branch_count == new.stats.branch_count
    assert old.pipe_splits == new.pipe_splits
    for name in ("bark", "accent"):
        for field in ("positions", "normals", "colors", "indices"):
            np.testing.assert_array_equal(
                getattr(old.primitives[name], field), getattr(new.primitives[name], field),
            )
    np.testing.assert_allclose(a[:, :4].mean(axis=1), b[:, :4].mean(axis=1), atol=1e-6, rtol=0)
    assert b.shape == (14, 2033, 3)
    leaf = b[:, 53:].reshape(14, 180, 11, 3).astype(np.float64)
    width = np.linalg.norm(leaf[:, :, 6] - leaf[:, :, 4], axis=-1)
    chord = np.linalg.norm(leaf[:, :, 10] - leaf[:, :, 0], axis=-1)
    assert np.min(width) >= .015 and np.max(width) <= .05
    assert np.min(width[:, 88:92]) >= .02 and np.max(width[:, 88:92]) <= .05
    assert np.min(chord[:, 88:92]) >= .85 and np.max(chord[:, 88:92]) <= 1.10

    for tube, leaves in zip(b[:, :53], leaf, strict=True):
        rings = tube[:52].reshape(13, 4, 3).astype(np.float64)
        centers = rings.mean(axis=1)
        segments = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        total = segments.sum()
        assert 4.1 <= total <= 5.6
        for side in (0, 1):
            line = rings[:, 2 * side]
            segments_side = np.diff(line, axis=0)
            anchors = leaves[side::2, 0]
            delta = anchors[:, None, :] - line[None, :-1, :]
            u = np.clip(
                (delta * segments_side[None, :, :]).sum(axis=2)
                / (segments_side * segments_side).sum(axis=1)[None, :], 0, 1,
            )
            distance = np.linalg.norm(delta - u[:, :, None] * segments_side[None, :, :], axis=2)
            nearest = distance.argmin(axis=1)
            assert np.max(distance.min(axis=1)) < 3e-6
            # Anchor fraction uses centerline arclength, even though the
            # surface edge varies slightly in radius.
            t = (np.r_[0., np.cumsum(segments)][nearest] + u[np.arange(90), nearest] * segments[nearest]) / total
            assert .25 < t.min() < .27 and .98 < t.max() < 1.
            assert np.all(np.diff(t) > 0)
    assert new.materials["foliage"].double_sided


def test_detailed_palm_glb_deterministic_finite_and_non_degenerate():
    p = FloraParams(preset="tropical-palm", palm_leaflet_detail=True)
    a, b = generate_flora(p), generate_flora(p)
    raw = build_glb_bytes(a)
    assert raw == build_glb_bytes(b)
    parsed = parse_glb(raw)
    assert parsed["total_length"] == len(raw) and parsed["version"] == 2
    for name, prim in a.primitives.items():
        assert np.isfinite(prim.positions).all() and np.isfinite(prim.normals).all()
        assert np.allclose(np.linalg.norm(prim.normals, axis=1), 1., atol=1e-6)
        assert np.all((prim.colors >= 0) & (prim.colors <= 1))
        assert prim.indices.max() < prim.vertex_count
        tri = prim.positions[prim.indices].astype(np.float64)
        assert np.all(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) > 1e-12), name
    for bv in parsed["json"]["bufferViews"]:
        assert bv["byteOffset"] + bv["byteLength"] <= parsed["bin_length"]
    foliage = next(p for p in parsed["json"]["meshes"][0]["primitives"]
                   if parsed["json"]["materials"][p["material"]]["name"] == "foliage")
    acc = parsed["json"]["accessors"]
    assert acc[foliage["attributes"]["POSITION"]]["count"] == a.primitives["foliage"].vertex_count
    assert acc[foliage["indices"]]["count"] == 3 * a.primitives["foliage"].triangle_count


def test_other_palm_spreads_and_foliage_counts_remain_bounded():
    for spread, density in ((.5, .35), (1.8, 2.0)):
        flora = generate_flora(FloraParams(
            preset="tropical-palm", seed=481, crown_spread=spread,
            foliage_density=density, include_plinth=False, palm_leaflet_detail=True,
        ))
        assert _blocks(flora, True).shape[0] == max(9, int(round(13 * density)))
        assert "plinth" not in flora.primitives
        prim = flora.primitives["foliage"]
        assert np.isfinite(prim.positions).all() and np.isfinite(prim.normals).all()
        assert np.allclose(np.linalg.norm(prim.normals, axis=1), 1., atol=1e-6)
