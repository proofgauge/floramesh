"""Geometric twist controls; separate contact evidence explicitly holds adoption."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from floramesh import FloraParams, build_glb_bytes, generate_flora, parse_glb
from floramesh.generator import _palm_distal_rachis_twist
from tools.probe_palm_twist_contacts import exact_edge_face_witness, fixture


def _fl(anchor, twist):
    return generate_flora(FloraParams(
        preset="tropical-palm", palm_leaflet_detail=True,
        palm_crown_phyllotaxis=anchor, palm_rachis_twist=twist,
    ))


def _mesh(flora):
    n = flora.stats.foliage_clusters
    blocks = flora.primitives["foliage"].positions.reshape(n, 2033, 3).astype(np.float64)
    rings = blocks[:, :52].reshape(n, 13, 4, 3)
    return rings, rings.mean(axis=2), blocks[:, 53:].reshape(n, 180, 11, 3)


def _root_check(rings, leaves):
    gap = []
    for tube, blades in zip(rings, leaves, strict=True):
        for side in (0, 1):
            line = tube[:, side * 2]
            seg = np.diff(line, axis=0)
            delta = blades[side::2, 0, None] - line[None, :-1]
            u = np.clip((delta * seg[None]).sum(axis=-1) / (seg * seg).sum(axis=-1)[None], 0, 1)
            gap.extend(np.linalg.norm(delta - u[:, :, None] * seg[None], axis=2).min(axis=1))
    assert max(gap) < 3e-6


def test_distal_twist_is_quarter_turn_by_arclength():
    spine = np.c_[np.linspace(0., 4.8, 13), np.zeros((13, 2))]
    for sign in (-1., 1.):
        a = _palm_distal_rachis_twist(spine, sign)
        assert np.array_equal(a[:8], np.zeros(8))
        assert np.all(np.diff(sign * a) >= 0)
        assert abs(a[-1] - sign * np.pi / 2) < 1e-12


def test_opt_in_validation_and_previous_detailed_mode():
    for wrong in (None, 1, "true", np.bool_(True)):
        with pytest.raises(ValueError, match="must be a bool"):
            generate_flora(FloraParams(preset="tropical-palm",
                                       palm_leaflet_detail=True, palm_rachis_twist=wrong))
    with pytest.raises(ValueError, match="requires palm_leaflet_detail"):
        generate_flora(FloraParams(preset="tropical-palm", palm_rachis_twist=True))
    with pytest.raises(ValueError, match="only supported"):
        generate_flora(FloraParams(preset="ancient-oak", palm_leaflet_detail=True,
                                   palm_rachis_twist=True))
    original = FloraParams(preset="tropical-palm", palm_leaflet_detail=True)
    assert build_glb_bytes(generate_flora(original)) == build_glb_bytes(
        generate_flora(replace(original, palm_rachis_twist=False))
    )


def test_actual_ranked_twist_preserves_root_and_leaf_intrinsic_lengths():
    a, b = _fl(True, False), _fl(True, True)
    ra, ca, la = _mesh(a)
    rb, cb, lb = _mesh(b)
    assert la.shape == lb.shape == (28, 180, 11, 3)
    assert a.pipe_splits == b.pipe_splits
    for name in ("bark", "accent"):
        for attr in ("positions", "normals", "colors", "indices"):
            np.testing.assert_array_equal(
                getattr(a.primitives[name], attr), getattr(b.primitives[name], attr)
            )
    assert np.linalg.norm(ca - cb, axis=-1).max() < 2e-6
    _root_check(rb, lb)
    u, v, w = ra[:, :, 0] - ca, ra[:, :, 1] - ca, rb[:, :, 0] - cb
    for q in (u, v, w):
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
    theta = np.degrees(np.arctan2((w * v).sum(axis=-1), (w * u).sum(axis=-1)))
    np.testing.assert_allclose(np.abs(theta[:, -1]), 90, atol=.003, rtol=0)
    assert np.abs(theta[:, :8]).max() < .002
    i, j = np.triu_indices(11, 1)
    old = np.linalg.norm(la[:, :, i] - la[:, :, j], axis=-1)
    new = np.linalg.norm(lb[:, :, i] - lb[:, :, j], axis=-1)
    assert np.abs(old - new).max() < 3e-6
    for prim in b.primitives.values():
        assert np.isfinite(prim.positions).all() and np.isfinite(prim.normals).all()
        assert np.allclose(np.linalg.norm(prim.normals, axis=1), 1., atol=1e-6)
        tri = prim.positions[prim.indices].astype(np.float64)
        assert np.all(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
                                     axis=1) > 1e-12)
    assert parse_glb(build_glb_bytes(b))["version"] == 2


def test_unranked_detailed_twist_retains_attachment():
    flora = _fl(False, True)
    rings, _, leaves = _mesh(flora)
    assert leaves.shape == (14, 180, 11, 3)
    _root_check(rings, leaves)


def test_contact_oracle_positive_and_negative():
    fixture()
    a = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
    b = np.array([[.5, .5, -1.], [.5, .5, 1.], [1.5, .5, 1.]])
    proof = exact_edge_face_witness(b, a)
    assert proof is not None
    _, t, u, v = proof
    assert 0 < t < 1 and u > 0 and v > 0 and u + v < 1
    assert exact_edge_face_witness(a + [0, 0, 2], a) is None
