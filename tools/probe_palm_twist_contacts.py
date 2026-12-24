"""Bounded local palm-blade contact diagnostic; not a global CCD solver."""
from __future__ import annotations

import numpy as np


# Use actual blade triangle connectivity (orientation doesn't affect crossing).
_FACES = np.array([
    [0, 1, 2], [0, 2, 3],
    [1, 4, 5], [1, 5, 2], [2, 5, 6], [2, 6, 3],
    [4, 7, 8], [4, 8, 5], [5, 8, 9], [5, 9, 6],
    [7, 10, 8], [8, 10, 9],
], dtype=np.int64)


def _edges_cross_faces(edges_of: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Test strict finite edge/other-face interior crossing in both directions.

    Excludes coplanar/parallel and edge/vertex boundary cases. This is a
    limited float64 diagnostic, not a certificate of non-intersection.
    """
    e1, e2 = faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]
    origins = edges_of
    direction = np.roll(edges_of, -1, axis=1) - origins
    p = np.cross(direction, e2[:, None, :])
    det = np.einsum("nij,nj->ni", p, e1)
    safe = np.where(np.abs(det) > 1e-12, det, 1.0)
    q0 = origins - faces[:, 0, None, :]
    u = np.einsum("nij,nij->ni", q0, p) / safe
    q = np.cross(q0, e1[:, None, :])
    v = np.einsum("nij,nij->ni", q, direction) / safe
    t = np.einsum("nij,nj->ni", q, e2) / safe
    return np.any((np.abs(det) > 1e-12) & (t > 1e-7) & (t < 1 - 1e-7)
                  & (u > 1e-7) & (v > 1e-7) & (u + v < 1 - 1e-7), axis=1)


def neighbor_contacts(leaves: np.ndarray) -> dict[str, object]:
    """Check same-frond neighboring pinnae only (rank 1/2 and opposite ±1).

    Input is (fronds, 180 blades, 11 vertices, XYZ), float64 meters.
    Full crown, rachis intersections, coplanar contacts and continuous
    motion are intentionally out of scope. Bounded at <=40 fronds.
    """
    p = np.asarray(leaves, dtype=np.float64)
    if (p.ndim != 4 or p.shape[1:] != (180, 11, 3)
            or not 1 <= len(p) <= 40 or not np.isfinite(p).all()):
        raise ValueError("bounded finite pinnate blade fixture required")
    pairs = []
    kind = []
    for a in range(180):
        for delta in (2, 4):
            if a + delta < 180:
                pairs.append((a, a + delta))
                kind.append(0)
    for n in range(90):
        for m in (n - 1, n, n + 1):
            if 0 <= m < 90:
                pairs.append((2 * n, 2 * m + 1))
                kind.append(1)
    pairs = np.asarray(pairs)
    kind = np.asarray(kind)
    out = {"tested_blade_pairs": int(len(pairs) * len(p)),
           "aabb_candidate_blade_pairs": 0, "aabb_candidate_triangle_pairs": 0,
           "strict_crossing_blade_pairs": 0, "strict_crossing_triangle_pairs": 0,
           "same_side_strict_crossing_blade_pairs": 0, "opposite_side_strict_crossing_blade_pairs": 0}
    blade_ids = []
    triangle_ids = []
    for frond_index, frond in enumerate(p):
        lo, hi = frond.min(axis=1), frond.max(axis=1)
        a, b = pairs.T
        possible = np.all((lo[a] <= hi[b]) & (lo[b] <= hi[a]), axis=1)
        rows = np.flatnonzero(possible)
        out["aabb_candidate_blade_pairs"] += len(rows)
        if not len(rows):
            continue
        triangles = frond[:, _FACES]
        lo, hi = triangles.min(axis=2), triangles.max(axis=2)
        ia, ib = a[rows], b[rows]
        overlap = np.all((lo[ia, :, None, :] <= hi[ib, None, :, :])
                         & (lo[ib, None, :, :] <= hi[ia, :, None, :]), axis=-1)
        ri, ti, tj = np.nonzero(overlap)
        out["aabb_candidate_triangle_pairs"] += len(ri)
        if not len(ri):
            continue
        ta = triangles[ia[ri], ti]
        tb = triangles[ib[ri], tj]
        crossing = _edges_cross_faces(ta, tb) | _edges_cross_faces(tb, ta)
        hit_rows = rows[np.unique(ri[crossing])]
        blade_ids.extend([frond_index, int(a[x]), int(b[x])] for x in hit_rows)
        triangle_ids.extend([frond_index, int(ia[r]), int(ib[r]), int(ti[idx]), int(tj[idx])]
                            for idx, r in enumerate(ri) if crossing[idx])
        out["strict_crossing_triangle_pairs"] += int(crossing.sum())
        out["strict_crossing_blade_pairs"] += len(hit_rows)
        out["same_side_strict_crossing_blade_pairs"] += int(np.sum(kind[hit_rows] == 0))
        out["opposite_side_strict_crossing_blade_pairs"] += int(np.sum(kind[hit_rows] == 1))
    out["strict_crossing_blade_ids"] = blade_ids
    out["strict_crossing_triangle_ids"] = triangle_ids
    return out


def fixture() -> None:
    a = np.array([[[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]]])
    b = np.array([[[.5, .5, -1.], [.5, .5, 1.], [1.5, .5, 1.]]])
    assert _edges_cross_faces(b, a)[0]
    assert not (_edges_cross_faces(a + [0, 0, 2], a)[0]
                or _edges_cross_faces(a, a)[0])


def exact_edge_face_witness(edges_of: np.ndarray, face: np.ndarray):
    """One exact crossing from binary32 mesh coordinates using rational Cramer."""
    from fractions import Fraction

    def vec(a):
        return tuple(Fraction(float(x)) for x in a)

    def sub(a, b):
        return tuple(x - y for x, y in zip(a, b, strict=True))

    def neg(a):
        return tuple(-x for x in a)

    def cross(a, b):
        return (a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0])

    def det(a, b, c):
        return sum(x * y for x, y in zip(a, cross(b, c), strict=True))

    a, b, c = map(vec, face)
    e1, e2 = sub(b, a), sub(c, a)
    for k in range(3):
        p, q = vec(edges_of[k]), vec(edges_of[(k + 1) % 3])
        d, r = sub(q, p), sub(a, p)
        denominator = det(d, neg(e1), neg(e2))
        if not denominator:
            continue
        t = det(r, neg(e1), neg(e2)) / denominator
        u = det(d, r, neg(e2)) / denominator
        v = det(d, neg(e1), r) / denominator
        if 0 < t < 1 and u > 0 and v > 0 and u + v < 1:
            return k, t, u, v
    return None


def compare() -> dict[str, object]:
    """Reproduce the recorded same-frond neighbor comparison and exact witness."""
    from floramesh import FloraParams, generate_flora

    fixture()
    kwargs = dict(preset="tropical-palm", palm_leaflet_detail=True, palm_crown_phyllotaxis=True)
    a = generate_flora(FloraParams(**kwargs))
    b = generate_flora(FloraParams(**kwargs, palm_rachis_twist=True))
    old = a.primitives["foliage"].positions.reshape(28, 2033, 3)[:, 53:].reshape(28, 180, 11, 3)
    new = b.primitives["foliage"].positions.reshape(28, 2033, 3)[:, 53:].reshape(28, 180, 11, 3)
    ca, cb = neighbor_contacts(old), neighbor_contacts(new)
    sa, sb = ({tuple(x) for x in info["strict_crossing_blade_ids"]} for info in (ca, cb))
    ta, tb = ({tuple(x) for x in info["strict_crossing_triangle_ids"]} for info in (ca, cb))
    for pair in sorted(tb - ta):
        fr, i, j, x, y = pair
        if (fr, i, j) not in sb - sa:
            continue
        a_tri, b_tri = new[fr, i, _FACES[x]], new[fr, j, _FACES[y]]
        proof = exact_edge_face_witness(a_tri, b_tri)
        direction = "Aedge/Bface"
        if proof is None:
            proof = exact_edge_face_witness(b_tri, a_tri)
            direction = "Bedge/Aface"
        if proof is not None:
            k, t, u, v = proof
            witness = {"triangle_pair": pair, "direction": direction, "edge": k,
                       "exact_fraction_tuv": [str(t), str(u), str(v)],
                       "float_tuv": [float(t), float(u), float(v)],
                       "A": a_tri.tolist(), "B": b_tri.tolist()}
            break
    else:
        witness = None
    return {"old": ca, "new": cb, "new_blade_pairs": sorted(sb - sa),
            "removed_blade_pairs": sorted(sa - sb),
            "new_triangle_pairs_count": len(tb - ta), "removed_triangle_pairs_count": len(ta - tb),
            "exact_positive_new_witness": witness}


if __name__ == "__main__":
    import json
    print(json.dumps(compare(), indent=2))
