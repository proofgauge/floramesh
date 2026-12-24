"""Procedural 3D botanical tree & foliage mesh generator using Leonardo da Vinci's pipe model."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .presets import RGB, SpeciesPreset, get_preset


@dataclass(frozen=True)
class FloraParams:
    """User-configurable parameters for generating a 3D botanical mesh."""

    preset: str = "sakura-cherry"
    seed: int | None = None
    branch_depth: int | None = None
    crown_spread: float | None = None
    foliage_density: float | None = None
    wind_lean: float | None = None
    include_plinth: bool = True
    palm_leaflet_detail: bool = False  # opt-in folded pinnate coconut leaflet mesh
    palm_crown_phyllotaxis: bool = False  # optional ranked crown; requires leaflet detail
    palm_rachis_twist: bool = False  # experimental distal twist; requires leaflet detail


@dataclass(frozen=True)
class MaterialSpec:
    """PBR material definition exported to glTF 2.0 and Wavefront MTL."""

    name: str
    base_color: RGB
    roughness: float = 0.85
    metallic: float = 0.0
    double_sided: bool = False


@dataclass
class MeshPrimitive:
    """Indexed triangle mesh bucket for a single material with vertex colors and normals."""

    positions: np.ndarray  # (N, 3) float32
    normals: np.ndarray  # (N, 3) float32
    colors: np.ndarray  # (N, 3) float32 in sRGB [0, 1]
    indices: np.ndarray  # (M, 3) uint32

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.indices.shape[0])


@dataclass(frozen=True)
class FloraStats:
    """Summary statistics for a generated botanical mesh."""

    vertex_count: int
    triangle_count: int
    branch_count: int
    foliage_clusters: int
    height_m: float
    canopy_radius_m: float
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    pipe_model_max_error: float


@dataclass
class FloraMesh:
    """Complete generated 3D botanical asset."""

    preset: SpeciesPreset
    seed: int
    params: FloraParams
    materials: dict[str, MaterialSpec]
    primitives: dict[str, MeshPrimitive]
    stats: FloraStats
    pipe_splits: list[tuple[float, list[float]]] = field(default_factory=list)


def pipe_model_child_radii(
    parent_radius: float,
    weights: list[float] | np.ndarray,
) -> np.ndarray:
    """Compute positive representable radii for a nominal area-preserving split.

    This is a numerical rule inspired by Leonardo's branching-area
    relation, not proof of physical area conservation in a rendered junction.
    """
    if (np.ma.isMaskedArray(parent_radius) or np.ma.isMaskedArray(weights)
            or isinstance(weights, (list, tuple)) and any(
                not isinstance(w, (int, float, np.integer, np.floating))
                or isinstance(w, (bool, np.bool_)) for w in weights)):
        raise ValueError("masked or non-real scalar weights are not supported")
    p0, w0 = np.asarray(parent_radius), np.asarray(weights)
    if (p0.ndim != 0 or p0.dtype.kind not in "fiu"
            or w0.ndim != 1 or not w0.size or w0.dtype.kind not in "fiu"):
        raise ValueError("positive finite scalar radius and one-dimensional real weights required")
    try:
        with np.errstate(over="raise", invalid="raise"):
            parent = float(p0)
            w = w0.astype(np.float64)
    except (FloatingPointError, OverflowError, ValueError) as exc:
        raise ValueError("radius or weights not representable as float64") from exc
    if not math.isfinite(parent) or parent <= 0 or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("radius and weights must be strictly positive and finite")

    def accepted(radii):
        if not np.isfinite(radii).all() or np.any(radii <= 0) or np.any(radii > parent):
            return False
        # Dimensionless check: squared physical radii can overflow/underflow.
        return abs(float(np.sum((radii / parent) ** 2)) - 1.0) <= 1e-12

    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        total = np.sum(w)
        if np.isfinite(total):
            # Exact original arithmetic for ordinary valid splits and meshes.
            ratios = w / total
            ordinary = parent * np.sqrt(ratios)
            if np.all(ratios >= np.finfo(np.float64).tiny) and accepted(ordinary):
                return ordinary
        # sqrt each weight before scaling to avoid lost tiny positive ratios,
        # and never square a huge radius or sum huge raw weights.
        roots = np.sqrt(w)
        scale = float(roots.max())
        normalized = roots / scale
        norm = float(np.sqrt(np.sum(normalized * normalized)))
        radii = parent * (normalized / norm)
        # For a tiny subnormal ratio and large parent, normalize the parent
        # before multiplying so that a representable small radius is retained.
        tiny = normalized < np.finfo(np.float64).tiny
        if parent > 1.0 and np.any(tiny):
            radii[tiny] = (parent / scale) * (roots[tiny] / norm)
        if not accepted(radii):
            raise ValueError("positive area-preserving split not representable as float64")
        return radii


class _MeshBuilder:
    """Accumulates vertices, vertex colors, and triangle indices, then computes smooth normals."""

    def __init__(self) -> None:
        self._pos: list[np.ndarray] = []
        self._col: list[np.ndarray] = []
        self._idx: list[np.ndarray] = []
        self._vcount = 0

    def add(self, pos: np.ndarray, col: np.ndarray, idx: np.ndarray) -> None:
        if pos.shape[0] == 0 or idx.shape[0] == 0:
            return
        pos32 = np.asarray(pos, dtype=np.float32)
        col32 = np.clip(np.asarray(col, dtype=np.float32), 0.0, 1.0)
        idx32 = np.asarray(idx, dtype=np.uint32) + np.uint32(self._vcount)
        self._pos.append(pos32)
        self._col.append(col32)
        self._idx.append(idx32)
        self._vcount += int(pos32.shape[0])

    def build(self) -> MeshPrimitive:
        if self._vcount == 0:
            return MeshPrimitive(
                positions=np.zeros((0, 3), dtype=np.float32),
                normals=np.zeros((0, 3), dtype=np.float32),
                colors=np.zeros((0, 3), dtype=np.float32),
                indices=np.zeros((0, 3), dtype=np.uint32),
            )
        pos = np.vstack(self._pos)
        col = np.vstack(self._col)
        idx = np.vstack(self._idx)
        normals = _compute_smooth_normals(pos, idx)
        return MeshPrimitive(positions=pos, normals=normals, colors=col, indices=idx)


def _compute_smooth_normals(pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Area-weighted smooth outward vertex normals."""
    v0 = pos[idx[:, 0]]
    v1 = pos[idx[:, 1]]
    v2 = pos[idx[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(pos, dtype=np.float32)
    np.add.at(normals, idx[:, 0], fn)
    np.add.at(normals, idx[:, 1], fn)
    np.add.at(normals, idx[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = np.where(lens > 1e-8, lens, 1.0)
    normals = normals / safe
    zero_mask = lens[:, 0] <= 1e-8
    if np.any(zero_mask):
        normals[zero_mask] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return normals


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return v / n


def _ortho_frame(tangent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = _normalize(tangent)
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(t, ref))) > 0.92:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u = _normalize(np.cross(ref, t))
    v = _normalize(np.cross(t, u))
    return u, v


def _make_icosphere(subdivisions: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Generate a unit icosphere with outward counter-clockwise triangle winding."""
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    verts = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.uint32,
    )
    for _ in range(subdivisions):
        vlist = verts.tolist()
        cache: dict[tuple[int, int], int] = {}

        def _midpoint(
            a: int,
            b: int,
            vl: list[list[float]] = vlist,
            c_map: dict[tuple[int, int], int] = cache,
        ) -> int:
            key = (a, b) if a < b else (b, a)
            if key in c_map:
                return c_map[key]
            m = (np.array(vl[a]) + np.array(vl[b])) * 0.5
            m /= np.linalg.norm(m)
            idx = len(vl)
            vl.append(m.tolist())
            c_map[key] = idx
            return idx

        new_faces = []
        for a, b, c in faces:
            ia, ib, ic = int(a), int(b), int(c)
            ab = _midpoint(ia, ib)
            bc = _midpoint(ib, ic)
            ca = _midpoint(ic, ia)
            new_faces.extend(
                [
                    [ia, ab, ca],
                    [ib, bc, ab],
                    [ic, ca, bc],
                    [ab, bc, ca],
                ]
            )
        verts = np.asarray(vlist, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.uint32)

    return verts.astype(np.float32), faces.astype(np.uint32)


_ICO1_VERTS, _ICO1_FACES = _make_icosphere(1)
_ICO0_VERTS, _ICO0_FACES = _make_icosphere(0)
_SUN_DIR = _normalize(np.array([0.45, 0.78, 0.42], dtype=np.float64))


def _lerp_rgb(a: RGB, b: RGB, t: float | np.ndarray) -> np.ndarray:
    ca = np.asarray(a, dtype=np.float32)
    cb = np.asarray(b, dtype=np.float32)
    tt = np.clip(t, 0.0, 1.0)
    if isinstance(tt, np.ndarray):
        return ca[None, :] * (1.0 - tt[:, None]) + cb[None, :] * tt[:, None]
    return ca * (1.0 - float(tt)) + cb * float(tt)


def _add_tube(
    builder: _MeshBuilder,
    points: np.ndarray,
    radii: np.ndarray,
    *,
    sides: int,
    bark_base: RGB,
    bark_tip: RGB,
    root_flare: float = 1.0,
    flute_strength: float = 0.0,
    ring_ridges: float = 0.0,
    cap_tip: bool = True,
    rng: np.random.Generator | None = None,
    initial_u: np.ndarray | None = None,
    ring_twist: np.ndarray | None = None,
) -> np.ndarray | None:
    """Sweep a tapered tubular branch along a 3D polyline with parallel-transport frames."""
    n_pts = points.shape[0]
    if n_pts < 2:
        return None
    if ring_twist is not None:
        ring_twist = np.asarray(ring_twist, dtype=np.float64)
        if ring_twist.shape != (n_pts,) or not np.isfinite(ring_twist).all():
            raise ValueError("ring_twist requires one finite angle per ring")

    tangents = np.zeros_like(points, dtype=np.float64)
    tangents[0] = _normalize(points[1] - points[0])
    for i in range(1, n_pts - 1):
        tangents[i] = _normalize(points[i + 1] - points[i - 1])
    tangents[-1] = _normalize(points[-1] - points[-2])

    u, v = _ortho_frame(tangents[0])
    if initial_u is not None:
        u = _normalize(initial_u - np.dot(initial_u, tangents[0]) * tangents[0])
        v = _normalize(np.cross(tangents[0], u))
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    flute_phase = float(rng.uniform(0.0, 2.0 * math.pi)) if rng is not None else 0.0

    verts_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []

    for i in range(n_pts):
        t_frac = i / max(1, n_pts - 1)
        if i > 0:
            t_cur = tangents[i]
            u = u - np.dot(u, t_cur) * t_cur
            if np.linalg.norm(u) < 1e-6:
                u, v = _ortho_frame(t_cur)
            else:
                u = _normalize(u)
                v = _normalize(np.cross(t_cur, u))

        r = float(radii[i])
        if root_flare > 1.0 and t_frac < 0.35:
            flare_t = (1.0 - t_frac / 0.35) ** 2.2
            r *= 1.0 + (root_flare - 1.0) * flare_t

        ring_r = np.full(sides, r, dtype=np.float64)
        if flute_strength > 0.0 and t_frac < 0.55:
            flute_fade = (1.0 - t_frac / 0.55) ** 1.4
            ring_r *= 1.0 + flute_strength * flute_fade * np.cos(5.0 * angles + flute_phase)
        if ring_ridges > 0.0:
            ridge = 1.0 + ring_ridges * math.sin(i * 2.55)
            ring_r *= ridge

        if ring_twist is not None and ring_twist[i] != 0.0:
            angle = float(ring_twist[i])
            ru = math.cos(angle) * u + math.sin(angle) * v
            rv = -math.sin(angle) * u + math.cos(angle) * v
            radial = cos_a[:, None] * ru[None, :] + sin_a[:, None] * rv[None, :]
        else:
            radial = cos_a[:, None] * u[None, :] + sin_a[:, None] * v[None, :]
        ring_pos = points[i][None, :] + ring_r[:, None] * radial
        verts_list.append(ring_pos)

        sun_dot = np.clip(radial @ _SUN_DIR, -1.0, 1.0)
        base_c = _lerp_rgb(bark_base, bark_tip, t_frac)
        shade = (0.86 + 0.16 * sun_dot)[:, None]
        ring_col = np.clip(base_c[None, :] * shade, 0.0, 1.0)
        cols_list.append(ring_col)

    verts = np.vstack(verts_list).astype(np.float32)
    cols = np.vstack(cols_list).astype(np.float32)

    faces: list[list[int]] = []
    for i in range(n_pts - 1):
        r0 = i * sides
        r1 = (i + 1) * sides
        for s in range(sides):
            sn = (s + 1) % sides
            faces.append([r0 + s, r0 + sn, r1 + sn])
            faces.append([r0 + s, r1 + sn, r1 + s])

    if cap_tip:
        tip_idx = verts.shape[0]
        tip_pt = (points[-1] + tangents[-1] * float(radii[-1]) * 0.45).astype(np.float32)
        verts = np.vstack([verts, tip_pt[None, :]])
        cols = np.vstack([cols, np.asarray(bark_tip, dtype=np.float32)[None, :]])
        last_ring = (n_pts - 1) * sides
        for s in range(sides):
            sn = (s + 1) % sides
            faces.append([last_ring + s, last_ring + sn, tip_idx])

    builder.add(verts, cols, np.asarray(faces, dtype=np.uint32))
    # The optional caller needs the actual ring surface edges for pinna roots.
    return np.asarray(verts_list) if ring_twist is not None else None


def _add_foliage_lobe(
    builder: _MeshBuilder,
    center: np.ndarray,
    radii: tuple[float, float, float],
    preset: SpeciesPreset,
    rng: np.random.Generator,
    *,
    crown_center: np.ndarray,
    crown_scale: float,
    snow_dusted: bool = False,
    low_poly: bool = False,
    color_bias: float = 0.0,
) -> None:
    """Add an organically perturbed 3D foliage cluster with botanical vertex-color shading."""
    base_v = _ICO0_VERTS if low_poly else _ICO1_VERTS
    base_f = _ICO0_FACES if low_poly else _ICO1_FACES

    yaw = float(rng.uniform(0.0, 2.0 * math.pi))
    cy, sy = math.cos(yaw), math.sin(yaw)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)

    phase = rng.uniform(0.0, 6.28, size=3).astype(np.float32)
    bump = 1.0 + 0.16 * np.sin(base_v[:, 0] * 3.2 + phase[0]) * np.cos(base_v[:, 1] * 2.7 + phase[1])
    bump += 0.09 * np.sin(base_v[:, 2] * 4.1 + phase[2])

    scale = np.asarray(radii, dtype=np.float32)
    local = (base_v * bump[:, None]) * scale[None, :]
    world = (local @ rot_y.T) + center.astype(np.float32)[None, :]

    n_dir = base_v @ rot_y.T
    n_dir /= np.maximum(np.linalg.norm(n_dir, axis=1, keepdims=True), 1e-6)
    sun_dot = n_dir @ _SUN_DIR.astype(np.float32)

    rel_crown = world - crown_center.astype(np.float32)[None, :]
    outward = np.linalg.norm(rel_crown, axis=1) / max(crown_scale, 0.5)
    height_rel = np.clip((rel_crown[:, 1] / max(crown_scale, 0.5)) * 0.5 + 0.5, 0.0, 1.0)

    t = np.clip(0.32 + 0.30 * sun_dot + 0.24 * height_rel + 0.18 * np.clip(outward, 0.0, 1.2) + color_bias, 0.0, 1.0)

    cols = np.zeros_like(world, dtype=np.float32)
    c_shade = np.asarray(preset.foliage_shade, dtype=np.float32)
    c_mid = np.asarray(preset.foliage_mid, dtype=np.float32)
    c_sun = np.asarray(preset.foliage_sun, dtype=np.float32)
    c_hi = np.asarray(preset.foliage_highlight, dtype=np.float32)

    m1 = t < 0.45
    m2 = (t >= 0.45) & (t < 0.82)
    m3 = t >= 0.82

    if np.any(m1):
        u = (t[m1] / 0.45)[:, None]
        cols[m1] = c_shade * (1.0 - u) + c_mid * u
    if np.any(m2):
        u = ((t[m2] - 0.45) / 0.37)[:, None]
        cols[m2] = c_mid * (1.0 - u) + c_sun * u
    if np.any(m3):
        u = ((t[m3] - 0.82) / 0.18)[:, None]
        cols[m3] = c_sun * (1.0 - u) + c_hi * u

    if snow_dusted:
        snow_w = np.clip((n_dir[:, 1] - 0.28) * 1.65, 0.0, 1.0) * np.clip(0.45 + 0.55 * height_rel, 0.0, 1.0)
        snow_c = np.asarray(preset.accent_color, dtype=np.float32)[None, :]
        cols = cols * (1.0 - snow_w[:, None]) + snow_c * snow_w[:, None]

    builder.add(world, cols, base_f)


def _add_plinth(
    builder: _MeshBuilder,
    radius: float,
    height: float,
    preset: SpeciesPreset,
    rng: np.random.Generator,
) -> None:
    """Create a sculpted beveled circular studio plinth with subtle mossy surface undulation."""
    sides = 36
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    r_bot = radius * 1.03
    r_top = radius * 0.96
    y_bot = -height
    y_bev = -height * 0.22
    undul = 0.025 * height * np.sin(3.0 * angles + float(rng.uniform(0, 6.28)))

    verts = []
    cols = []
    c_top = np.asarray(preset.plinth_top, dtype=np.float32)
    c_side = np.asarray(preset.plinth_side, dtype=np.float32)
    c_bot = c_side * 0.72

    verts.append([0.0, y_bot, 0.0])
    cols.append(c_bot)
    for s in range(sides):
        verts.append([r_bot * cos_a[s], y_bot, r_bot * sin_a[s]])
        cols.append(c_side * 0.85)
    for s in range(sides):
        verts.append([radius * cos_a[s], y_bev, radius * sin_a[s]])
        cols.append(c_side)
    for s in range(sides):
        verts.append([r_top * cos_a[s], float(undul[s]), r_top * sin_a[s]])
        cols.append(c_top * 0.92)
    verts.append([0.0, height * 0.16, 0.0])
    cols.append(np.clip(c_top * 1.06, 0.0, 1.0))

    b_rim = 1
    bev_rim = 1 + sides
    t_rim = 1 + 2 * sides
    t_ctr = 1 + 3 * sides

    faces: list[list[int]] = []
    for s in range(sides):
        sn = (s + 1) % sides
        faces.append([0, b_rim + s, b_rim + sn])
        faces.append([b_rim + s, bev_rim + sn, b_rim + sn])
        faces.append([b_rim + s, bev_rim + s, bev_rim + sn])
        faces.append([bev_rim + s, t_rim + sn, bev_rim + sn])
        faces.append([bev_rim + s, t_rim + s, t_rim + sn])
        faces.append([t_ctr, t_rim + sn, t_rim + s])

    builder.add(
        np.asarray(verts, dtype=np.float32),
        np.asarray(cols, dtype=np.float32),
        np.asarray(faces, dtype=np.uint32),
    )


def _add_scattered_petals(
    builder: _MeshBuilder,
    plinth_radius: float,
    trunk_radius: float,
    color: RGB,
    count: int,
    rng: np.random.Generator,
) -> None:
    """Scatter delicate fallen petals or autumn leaves across the plinth."""
    base_c = np.asarray(color, dtype=np.float32)
    for _ in range(count):
        rad = float(rng.uniform(trunk_radius * 1.4, plinth_radius * 0.88))
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        cx = rad * math.cos(ang)
        cz = rad * math.sin(ang)
        cy = 0.025 + 0.03 * max(0.0, 1.0 - rad / plinth_radius)
        size = float(rng.uniform(0.055, 0.115))
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        cyw, syw = math.cos(yaw), math.sin(yaw)

        pts = np.array(
            [
                [cx + size * cyw, cy + 0.004, cz + size * syw],
                [cx - 0.55 * size * syw, cy + 0.008, cz + 0.55 * size * cyw],
                [cx - size * cyw, cy + 0.004, cz - size * syw],
                [cx + 0.55 * size * syw, cy + 0.008, cz - 0.55 * size * cyw],
            ],
            dtype=np.float32,
        )
        tint = float(rng.uniform(0.85, 1.12))
        col = np.clip(np.tile(base_c * tint, (4, 1)), 0.0, 1.0)
        faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.uint32)
        builder.add(pts, col, faces)


def _tangents_last(pts: np.ndarray) -> np.ndarray:
    return _normalize(pts[-1] - pts[-2])


def _grow_recursive_branch(
    bark_builder: _MeshBuilder,
    tip_records: list[tuple[np.ndarray, np.ndarray, float, int]],
    pipe_splits: list[tuple[float, list[float]]],
    *,
    start: np.ndarray,
    direction: np.ndarray,
    length: float,
    radius: float,
    depth: int,
    max_depth: int,
    preset: SpeciesPreset,
    crown_spread: float,
    wind_lean: float,
    rng: np.random.Generator,
    is_trunk: bool = False,
    branch_counter: list[int],
) -> None:
    """Recursively grow a curved, gnarly, phototropic branch and split via the pipe model."""
    branch_counter[0] += 1
    steps = 8 if is_trunk else (6 if depth >= max_depth - 1 else 4)
    step_len = length / steps

    pts = [start.copy()]
    rads = [radius]
    cur_pos = start.copy()
    cur_dir = _normalize(direction)
    end_radius = radius * (0.64 if is_trunk else 0.58)
    wind_vec = np.array([wind_lean, 0.0, wind_lean * 0.28], dtype=np.float64)

    for s in range(1, steps + 1):
        frac = s / steps
        jitter = rng.normal(0.0, preset.gnarl * (0.14 if is_trunk else 0.22), size=3)
        if is_trunk and preset.archetype == "bonsai":
            s_bend = math.sin(frac * math.pi * 1.85) * 0.30
            cur_dir = _normalize(
                cur_dir
                + np.array([s_bend + wind_lean * 0.15, 0.28, math.cos(frac * math.pi) * 0.12])
                + jitter * 0.35
            )
        else:
            cur_dir = _normalize(
                cur_dir
                + np.array([0.0, preset.phototropism * 0.14, 0.0])
                + wind_vec * 0.12
                + jitter
            )
        cur_pos = cur_pos + cur_dir * step_len
        pts.append(cur_pos.copy())
        rads.append(radius * (1.0 - frac) + end_radius * frac)

    pts_arr = np.asarray(pts, dtype=np.float64)
    rads_arr = np.asarray(rads, dtype=np.float64)

    sides = 12 if is_trunk else (8 if depth >= max_depth - 1 else 6)
    _add_tube(
        bark_builder,
        pts_arr,
        rads_arr,
        sides=sides,
        bark_base=preset.bark_base,
        bark_tip=preset.bark_tip,
        root_flare=preset.root_flare if is_trunk else 1.0,
        flute_strength=preset.flute_strength if is_trunk else 0.0,
        cap_tip=(depth <= 1),
        rng=rng,
    )

    if depth <= 1:
        tip_records.append((cur_pos.copy(), cur_dir.copy(), end_radius, depth))
        return

    if is_trunk:
        if preset.archetype == "oak":
            n_children = 4
        elif preset.archetype == "bonsai":
            n_children = 3
        else:
            n_children = 3 if rng.random() < 0.65 else 4
    else:
        n_children = 2 if (depth <= 2 or rng.random() < 0.58) else 3

    weights = rng.uniform(0.65, 1.35, size=n_children)
    if is_trunk and preset.archetype == "bonsai":
        weights[0] *= 1.5
    child_radii = pipe_model_child_radii(end_radius, weights)
    pipe_splits.append((float(end_radius), [float(r) for r in child_radii]))

    u, v = _ortho_frame(cur_dir)
    base_az = float(rng.uniform(0.0, 2.0 * math.pi))

    if is_trunk and preset.archetype in ("oak", "bonsai") and len(pts) >= 4:
        mid_pt = pts_arr[int(len(pts) * 0.68)]
        lat_az = base_az + 1.15
        lat_dir = _normalize(
            math.cos(lat_az) * u
            + math.sin(lat_az) * v
            + np.array([0.0, 0.48 if preset.archetype == "oak" else 0.22, 0.0])
        )
        _grow_recursive_branch(
            bark_builder,
            tip_records,
            pipe_splits,
            start=mid_pt,
            direction=lat_dir,
            length=length * 0.64 * crown_spread,
            radius=end_radius * 0.55,
            depth=max(1, depth - 1),
            max_depth=max_depth,
            preset=preset,
            crown_spread=crown_spread,
            wind_lean=wind_lean,
            rng=rng,
            is_trunk=False,
            branch_counter=branch_counter,
        )

    for c in range(n_children):
        az = base_az + (2.0 * math.pi * c) / n_children + float(rng.uniform(-0.35, 0.35))
        spread_angle = (0.48 if is_trunk else 0.54) * crown_spread
        if preset.archetype == "bonsai":
            spread_angle = (0.72 if c > 0 else 0.32) * crown_spread
        elif preset.archetype == "oak":
            spread_angle = (0.64 if is_trunk else 0.56) * crown_spread
        spread_angle = max(0.22, min(1.18, spread_angle + float(rng.uniform(-0.10, 0.12))))

        radial = math.cos(az) * u + math.sin(az) * v
        child_dir = _normalize(math.cos(spread_angle) * cur_dir + math.sin(spread_angle) * radial)
        if preset.archetype == "bonsai" and c > 0:
            child_dir = _normalize(
                np.array([child_dir[0] + wind_lean * 0.5, max(-0.08, child_dir[1] * 0.38), child_dir[2]])
            )

        len_scale = (0.72 if is_trunk else 0.76) * (0.85 + 0.30 * (child_radii[c] / np.max(child_radii)))
        joint_start = pts_arr[-1] - _tangents_last(pts_arr) * (end_radius * 0.35)
        _grow_recursive_branch(
            bark_builder,
            tip_records,
            pipe_splits,
            start=joint_start,
            direction=child_dir,
            length=length * len_scale,
            radius=float(child_radii[c]),
            depth=depth - 1,
            max_depth=max_depth,
            preset=preset,
            crown_spread=crown_spread,
            wind_lean=wind_lean,
            rng=rng,
            is_trunk=False,
            branch_counter=branch_counter,
        )

    if depth == 2:
        tip_records.append((cur_pos.copy(), cur_dir.copy(), end_radius, depth))


def _generate_conifer(
    preset: SpeciesPreset,
    bark_builder: _MeshBuilder,
    foliage_builder: _MeshBuilder,
    pipe_splits: list[tuple[float, list[float]]],
    *,
    branch_depth: int,
    crown_spread: float,
    foliage_density: float,
    wind_lean: float,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Generate a tall conical alpine spruce with whorled drooping snow-dusted boughs."""
    height = preset.trunk_height
    r0 = preset.trunk_radius
    steps = 16
    pts = []
    rads = []
    for i in range(steps + 1):
        t = i / steps
        x = wind_lean * (t**1.8) * 1.1 + float(rng.normal(0.0, 0.02)) * t
        z = wind_lean * 0.3 * (t**1.8) + float(rng.normal(0.0, 0.02)) * t
        pts.append([x, t * height, z])
        rads.append(max(0.018, r0 * ((1.0 - t) ** 0.88)))
    pts_arr = np.asarray(pts, dtype=np.float64)
    rads_arr = np.asarray(rads, dtype=np.float64)

    _add_tube(
        bark_builder,
        pts_arr,
        rads_arr,
        sides=12,
        bark_base=preset.bark_base,
        bark_tip=preset.bark_tip,
        root_flare=preset.root_flare,
        flute_strength=preset.flute_strength,
        cap_tip=True,
        rng=rng,
    )

    branch_count = 1
    foliage_clusters = 0
    crown_center = np.array([wind_lean * 0.5, height * 0.52, 0.0], dtype=np.float64)
    crown_scale = height * 0.48

    n_whorls = 9 + min(4, branch_depth)
    for w in range(n_whorls):
        wt = 0.16 + 0.80 * (w / max(1, n_whorls - 1))
        idx_f = wt * steps
        i0 = min(steps - 1, int(idx_f))
        frac = idx_f - i0
        origin = pts_arr[i0] * (1.0 - frac) + pts_arr[i0 + 1] * frac
        trunk_r_here = float(rads_arr[i0] * (1.0 - frac) + rads_arr[i0 + 1] * frac)

        cone_factor = (1.0 - (wt - 0.12) / 0.90) ** 0.92
        bough_len = max(0.32, 2.25 * crown_spread * cone_factor)
        n_boughs = max(4, int(round(5 + 3 * cone_factor)))
        az_offset = w * 0.68 + float(rng.uniform(-0.15, 0.15))

        weights = [1.8] + [0.22] * n_boughs
        child_r = pipe_model_child_radii(trunk_r_here, weights)
        pipe_splits.append((trunk_r_here, [float(r) for r in child_r]))

        for b in range(n_boughs):
            az = az_offset + (2.0 * math.pi * b) / n_boughs + float(rng.uniform(-0.14, 0.14))
            blen = bough_len * float(rng.uniform(0.86, 1.14))
            droop = -0.34 * cone_factor + 0.16 * wt
            b_pts = []
            b_rads = []
            b_steps = 4
            br0 = float(child_r[b + 1]) * 0.85
            for s in range(b_steps + 1):
                st = s / b_steps
                dy = droop * blen * st + 0.18 * blen * (st**2.4)
                p = origin + np.array([math.cos(az) * blen * st, dy, math.sin(az) * blen * st])
                b_pts.append(p)
                b_rads.append(max(0.012, br0 * (1.0 - 0.72 * st)))

            _add_tube(
                bark_builder,
                np.asarray(b_pts, dtype=np.float64),
                np.asarray(b_rads, dtype=np.float64),
                sides=5,
                bark_base=preset.bark_base,
                bark_tip=preset.bark_tip,
                cap_tip=True,
                rng=rng,
            )
            branch_count += 1

            n_pads = max(2, int(round((2 + 2 * cone_factor) * foliage_density)))
            for p_idx in range(n_pads):
                pt_t = 0.35 + 0.65 * (p_idx / max(1, n_pads - 1))
                bi = min(b_steps - 1, int(pt_t * b_steps))
                bf = pt_t * b_steps - bi
                pad_c = b_pts[bi] * (1.0 - bf) + b_pts[bi + 1] * bf
                pad_c = pad_c + np.array([0.0, 0.06, 0.0]) + rng.normal(0.0, 0.05, size=3)
                rx = (0.34 + 0.28 * cone_factor) * (0.85 + 0.25 * (1.0 - pt_t))
                ry = rx * 0.44
                _add_foliage_lobe(
                    foliage_builder,
                    pad_c,
                    (rx, ry, rx * 0.92),
                    preset,
                    rng,
                    crown_center=crown_center,
                    crown_scale=crown_scale,
                    snow_dusted=True,
                    low_poly=(w < n_whorls - 2),
                )
                foliage_clusters += 1

    spire_top = pts_arr[-1]
    for k in range(3):
        c = spire_top + np.array([0.0, -0.18 + k * 0.22, 0.0])
        r = 0.34 - k * 0.09
        _add_foliage_lobe(
            foliage_builder,
            c,
            (r, r * 0.95, r),
            preset,
            rng,
            crown_center=crown_center,
            crown_scale=crown_scale,
            snow_dusted=True,
        )
        foliage_clusters += 1

    return branch_count, foliage_clusters


_PALM_PINNATE_PAIRS = 90


def _palm_pinnate_leaflet(
    root: np.ndarray, tan: np.ndarray, side: np.ndarray, sign: float,
    length: float, width: float, droop: float,
    base_color: np.ndarray, tip_color: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A linear-lanceolate folded blade: root, three cross-sections, acute tip."""
    up = _normalize(np.cross(side, tan))
    along = _normalize(sign * side * 0.95 + tan * 0.30)
    across = _normalize(tan - np.dot(tan, along) * along)
    # Crown-age bending and fold amplitude are artistic geometry choices,
    # not measured elastic constants. The raised midrib is actual geometry.
    def center(t: float) -> np.ndarray:
        angle = droop * t
        return root + along * (length * math.sin(angle) / droop) - up * (
            length * (1.0 - math.cos(angle)) / droop
        )

    pos = [root]
    col = [base_color]
    vein_color = np.clip(base_color * np.array([1.08, 1.06, 0.95]), 0, 1)
    for t, profile in ((0.12, 0.66), (0.52, 1.0), (0.82, 0.62)):
        mid = center(t)
        half = width * profile * 0.5
        edge = mid - up * (half * 0.32)
        pos.extend((edge - across * half, mid, edge + across * half))
        tint = base_color * (1.0 - t * 0.12) + tip_color * (t * 0.12)
        col.extend((tint, vein_color * (1.0 - t * 0.10) + tip_color * (t * 0.10), tint))
    pos.append(center(1.0))
    col.append(tip_color)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [1, 4, 5], [1, 5, 2], [2, 5, 6], [2, 6, 3],
        [4, 7, 8], [4, 8, 5], [5, 8, 9], [5, 9, 6],
        [7, 10, 8], [8, 10, 9],
    ], dtype=np.uint32)
    if np.dot(np.cross(along, across), up) < 0:
        faces = faces[:, [0, 2, 1]]
    return np.asarray(pos), np.asarray(col), faces


def _add_palm_pinnate_leaflets(
    builder: _MeshBuilder, spine: np.ndarray, spine_r: np.ndarray,
    side: np.ndarray, crown_spread: float, tier: int, preset: SpeciesPreset,
    twisted_rings: np.ndarray | None = None, ring_twist: np.ndarray | None = None,
) -> None:
    """Place a species-informed, opt-in set of 90 pairs on the existing rachis.

    The bare proximal quarter and regular paired stations are measured by
    polyline arclength. Side attachments use the swept tube's actual side
    edge. In the optional torsion experiment the edge and local blade
    frame follow the actual rotated rings instead of a fixed plane.
    """
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(spine, axis=0), axis=1))]
    pitch = 0.75 * arc[-1] / _PALM_PINNATE_PAIRS
    scale = crown_spread / 1.12  # preserve the existing artistic spread control
    positions, colors, indices = [], [], []
    c_sun = np.asarray(preset.foliage_sun)
    c_mid = np.asarray(preset.foliage_mid)
    c_shade = np.asarray(preset.foliage_shade)
    c_hi = np.asarray(preset.foliage_highlight)
    tip_color = c_shade * 0.35 + c_hi * 0.65 if tier == 0 else c_shade * 0.55 + c_mid * 0.45

    for n in range(_PALM_PINNATE_PAIRS):
        u = (n + 0.5) / _PALM_PINNATE_PAIRS
        env = math.sin(math.pi * u) ** 0.68
        length = (0.32 + 0.61 * env) * scale
        # Narrow blades in a dense row. Avoid increasing width beyond the
        # local insertion pitch, including the smaller stylized spread.
        width = max(0.015 * scale, min((0.5 + 0.5 * env) * 0.032 * scale, 0.72 * pitch))
        col_t = max(0.0, min(1.0, 0.85 - 0.45 * u + 0.25 * (tier == 0) - 0.20 * (tier == 2)))
        base = c_mid * (1.0 - col_t) + c_sun * col_t
        for sign in (-1.0, 1.0):
            # Mild stagger, identical pair count. No RNG consumed, so the
            # subsequent legacy rachides, stem, and accents stay stable.
            d = arc[-1] * 0.25 + (n + 0.5 + sign * 0.11) * pitch
            j = min(len(spine) - 2, int(np.searchsorted(arc, d, side="right") - 1))
            f = (d - arc[j]) / (arc[j + 1] - arc[j])
            tan = _normalize(spine[j + 1] - spine[j])
            root = (1.0 - f) * spine[j] + f * spine[j + 1]
            radius = (1.0 - f) * spine_r[j] + f * spine_r[j + 1]
            root += sign * side * radius
            local_side = side
            if twisted_rings is not None and (ring_twist[j] != 0.0 or ring_twist[j + 1] != 0.0):
                edge_idx = 0 if sign < 0 else 2
                center = (1.0 - f) * spine[j] + f * spine[j + 1]
                root = (1.0 - f) * twisted_rings[j, edge_idx] + f * twisted_rings[j + 1, edge_idx]
                lateral = sign * (root - center)
                local_side = _normalize(lateral - np.dot(lateral, tan) * tan)
            # A small coherent, deterministic tip variation avoids stamping
            # 180 identical blades. Older lower fronds droop more strongly.
            phase = n * 0.61 + sign * 0.37
            blade_length = length * (1.0 + 0.045 * math.sin(phase))
            bend = (0.28, 0.78, 1.35)[tier] * (1.0 + 0.09 * math.cos(phase))
            verts, cols, faces = _palm_pinnate_leaflet(
                root, tan, local_side, sign, blade_length, width, bend,
                base, tip_color,
            )
            indices.append(faces + 11 * len(positions))
            positions.append(verts)
            colors.append(cols)
    builder.add(np.vstack(positions), np.vstack(colors), np.vstack(indices))


def _palm_distal_rachis_twist(spine: np.ndarray, handedness: float) -> np.ndarray:
    """A geometric quarter-turn over the distal half of the blade-bearing rachis.

    The prior design reserves 25% of the full leaf for its petiole, so
    the midpoint of the remaining rachis is at 62.5% of the total
    arclength. Kew describes a distal half twist of 90 degrees.
    Its smoothstep distribution and the chosen signs are artistic choices,
    not measurements of a live palm's torsional stiffness.
    """
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(spine, axis=0), axis=1))]
    t = np.clip((arc / arc[-1] - 0.625) / 0.375, 0.0, 1.0)
    return handedness * (math.pi / 2.0) * t * t * (3.0 - 2.0 * t)


def _palm_ranked_crown_spine(
    crown: np.ndarray, radial: np.ndarray, total_length: float,
    rank: int, count: int, segments: int = 12,
) -> np.ndarray:
    """A planar frond with rank-dependent petiole angle and fixed arclength.

    The rank-14 horizontal transition and age trend follow coconut field
    observations. Exact +70/0/-32 degree anchors, terminal bends, and
    interpolation are our geometric approximation, not calibrated mechanics.
    """
    if not 1 <= rank <= count or count < 20:
        raise ValueError("ranked palm requires a valid mature crown rank")
    petiole_angle = float(np.interp(rank, (1, 14, count), (70.0, 0.0, -32.0)))
    tip_drop = float(np.interp(rank, (1, 14, count), (30.0, 45.0, 45.0)))
    # The measured biological station is the petiole/rachis joint (roughly
    # 1/4 of total leaf length), not the apex insertion at the trunk.
    u = (np.arange(segments, dtype=np.float64) + 0.5) / segments
    angle = np.deg2rad(np.interp(
        u, (0.0, 0.25, 1.0),
        (min(85.0, petiole_angle + 10.0), petiole_angle, petiole_angle - tip_drop),
    ))
    segments_v = radial[None, :] * np.cos(angle)[:, None]
    segments_v[:, 1] = np.sin(angle)
    return crown[None, :] + np.vstack((
        np.zeros((1, 3)), np.cumsum(segments_v * (total_length / segments), axis=0),
    ))


def _generate_palm(
    preset: SpeciesPreset,
    bark_builder: _MeshBuilder,
    foliage_builder: _MeshBuilder,
    accent_builder: _MeshBuilder,
    pipe_splits: list[tuple[float, list[float]]],
    *,
    crown_spread: float,
    foliage_density: float,
    wind_lean: float,
    rng: np.random.Generator,
    palm_leaflet_detail: bool = False,
    palm_crown_phyllotaxis: bool = False,
    palm_rachis_twist: bool = False,
) -> tuple[int, int]:
    """Generate a curved ringed tropical coconut palm with arched feather fronds & coconuts."""
    height = preset.trunk_height
    r0 = preset.trunk_radius
    steps = 22
    pts = []
    rads = []
    lean_ang = float(rng.uniform(-0.35, 0.35))
    lx, lz = math.cos(lean_ang), math.sin(lean_ang)
    for i in range(steps + 1):
        t = i / steps
        curve = math.sin(t * math.pi * 0.78) * (1.85 * wind_lean + 0.55) + (t**1.6) * wind_lean * 1.4
        pts.append([lx * curve, t * height, lz * curve])
        rads.append(max(0.09, r0 * (1.0 - 0.52 * t)))

    pts_arr = np.asarray(pts, dtype=np.float64)
    rads_arr = np.asarray(rads, dtype=np.float64)
    _add_tube(
        bark_builder,
        pts_arr,
        rads_arr,
        sides=12,
        bark_base=preset.bark_base,
        bark_tip=preset.bark_tip,
        root_flare=preset.root_flare,
        ring_ridges=0.065,
        cap_tip=True,
        rng=rng,
    )

    crown_pos = pts_arr[-1]
    n_fronds = max(9, int(round(13 * foliage_density)))
    if palm_crown_phyllotaxis:
        n_fronds = max(20, min(40, int(round(28 * foliage_density / preset.foliage_density))))
    azimuth0 = float(rng.uniform(0.0, 2.0 * math.pi)) if palm_crown_phyllotaxis else 0.0
    frond_radii = pipe_model_child_radii(float(rads_arr[-1]), np.ones(n_fronds))
    pipe_splits.append((float(rads_arr[-1]), [float(r) for r in frond_radii]))

    c_sun = np.asarray(preset.foliage_sun, dtype=np.float32)
    c_mid = np.asarray(preset.foliage_mid, dtype=np.float32)
    c_shade = np.asarray(preset.foliage_shade, dtype=np.float32)
    c_hi = np.asarray(preset.foliage_highlight, dtype=np.float32)

    branch_count = 1 + n_fronds
    for f in range(n_fronds):
        if palm_crown_phyllotaxis:
            rank = f + 1
            tier = 0 if rank <= 6 else (1 if rank <= 14 else 2)
            # Successive leaf ranks rotate by 138 degrees (near 2/5).
            az = azimuth0 + f * math.radians(138.0)
        else:
            tier = f % 3
            az = (2.0 * math.pi * f) / n_fronds + float(rng.uniform(-0.14, 0.14))
        flen = (2.45 + 0.35 * (tier == 1) - 0.25 * (tier == 0)) * crown_spread * float(rng.uniform(0.92, 1.08))
        elev_start = 0.85 if tier == 0 else (0.52 if tier == 1 else 0.24)
        droop_amt = 0.95 if tier == 0 else (1.55 if tier == 1 else 2.05)

        rad_dir = np.array([math.cos(az), 0.0, math.sin(az)], dtype=np.float64)
        side_dir = np.array([-math.sin(az), 0.0, math.cos(az)], dtype=np.float64)

        n_seg = 12
        spine = []
        spine_r = []
        for s in range(n_seg + 1):
            st = s / n_seg
            horiz = flen * st
            vert = flen * (elev_start * st - 0.48 * droop_amt * (st**2.15))
            p = crown_pos + rad_dir * horiz + np.array([0.0, vert, 0.0])
            spine.append(p)
            spine_r.append(max(0.008, 0.036 * (1.0 - 0.78 * st)))

        spine_arr = np.asarray(spine, dtype=np.float64)
        if palm_leaflet_detail:
            # The original compact rachis made densely inserted leaflets
            # read as a wide paddle. Match a modest mature frond's total
            # length, including its petiole, while preserving the arc shape.
            old_length = np.linalg.norm(np.diff(spine_arr, axis=0), axis=1).sum()
            legacy_base = 2.45 + 0.35 * (tier == 1) - 0.25 * (tier == 0)
            variation = flen / (legacy_base * crown_spread)
            target = (4.50, 4.90, 5.15)[tier] * (crown_spread / 1.12) * variation
            if palm_crown_phyllotaxis:
                spine_arr = _palm_ranked_crown_spine(crown_pos, rad_dir, target, rank, n_fronds, n_seg)
            else:
                spine_arr = crown_pos + (spine_arr - crown_pos) * (target / old_length)
        ring_twist = _palm_distal_rachis_twist(spine_arr, 1.0 if f % 2 == 0 else -1.0) if palm_rachis_twist else None
        twisted_rings = _add_tube(
            foliage_builder,
            spine_arr,
            np.asarray(spine_r, dtype=np.float64),
            sides=4,
            bark_base=preset.foliage_mid,
            bark_tip=preset.foliage_sun,
            cap_tip=True,
            rng=rng,
            initial_u=-side_dir if palm_crown_phyllotaxis or palm_rachis_twist else None,
            ring_twist=ring_twist,
        )

        if palm_leaflet_detail:
            _add_palm_pinnate_leaflets(
                foliage_builder, spine_arr, np.asarray(spine_r), side_dir, crown_spread, tier, preset,
                twisted_rings=twisted_rings, ring_twist=ring_twist,
            )
            continue

        for s in range(1, n_seg):
            st = s / n_seg
            p0 = spine_arr[s]
            tan = _normalize(spine_arr[s + 1] - spine_arr[s - 1])
            env = math.sin(st * math.pi) ** 0.72
            leaf_len = (0.68 * crown_spread) * max(0.28, env)
            leaf_w = 0.095 * (0.7 + 0.4 * env)

            col_t = max(0.0, min(1.0, 0.85 - 0.45 * st + 0.25 * (tier == 0) - 0.20 * (tier == 2)))
            base_col = c_mid * (1.0 - col_t) + c_sun * col_t
            tip_col = c_shade * 0.35 + c_hi * 0.65 if tier == 0 else c_shade * 0.55 + c_mid * 0.45

            for sign in (-1.0, 1.0):
                out = _normalize(sign * side_dir * 0.88 + tan * 0.42 + np.array([0.0, -0.22 - 0.30 * st, 0.0]))
                mid_p = p0 + out * (leaf_len * 0.52) + np.array([0.0, 0.055 * leaf_len, 0.0])
                tip_p = p0 + out * leaf_len + np.array([0.0, -0.14 * leaf_len, 0.0])
                v_a = p0 - tan * (leaf_w * 0.5)
                v_b = p0 + tan * (leaf_w * 0.5)
                v_m1 = mid_p - tan * (leaf_w * 0.42)
                v_m2 = mid_p + tan * (leaf_w * 0.42)

                verts = np.asarray([v_a, v_b, v_m2, v_m1, tip_p], dtype=np.float32)
                cols = np.asarray([base_col, base_col, base_col * 1.08, base_col * 1.08, tip_col], dtype=np.float32)
                faces = np.array([[0, 1, 2], [0, 2, 3], [3, 2, 4]], dtype=np.uint32)
                foliage_builder.add(verts, cols, faces)

    coco_c = np.asarray(preset.accent_color, dtype=np.float32)
    for k in range(6):
        ang = (2.0 * math.pi * k) / 6.0 + 0.3
        off = np.array([math.cos(ang) * 0.19, -0.16 - 0.06 * (k % 2), math.sin(ang) * 0.19], dtype=np.float32)
        c_pos = crown_pos.astype(np.float32) + off
        verts = (_ICO0_VERTS * np.array([0.15, 0.18, 0.15], dtype=np.float32)[None, :]) + c_pos[None, :]
        sun_s = np.clip(0.82 + 0.24 * (_ICO0_VERTS @ _SUN_DIR.astype(np.float32)), 0.55, 1.12)[:, None]
        cols = np.clip(coco_c[None, :] * sun_s, 0.0, 1.0)
        accent_builder.add(verts, cols, _ICO0_FACES)

    return branch_count, n_fronds


def generate_flora(params: FloraParams | None = None) -> FloraMesh:
    """Generate a complete commercial-use 3D botanical mesh from declarative params."""
    cfg = params or FloraParams()
    preset = get_preset(cfg.preset)
    if type(cfg.palm_leaflet_detail) is not bool:
        raise ValueError("palm_leaflet_detail must be a bool")
    if cfg.palm_leaflet_detail and preset.archetype != "palm":
        raise ValueError("palm_leaflet_detail is only supported by tropical-palm")
    if type(cfg.palm_crown_phyllotaxis) is not bool:
        raise ValueError("palm_crown_phyllotaxis must be a bool")
    if cfg.palm_crown_phyllotaxis and not cfg.palm_leaflet_detail:
        raise ValueError("palm_crown_phyllotaxis requires palm_leaflet_detail")
    if type(cfg.palm_rachis_twist) is not bool:
        raise ValueError("palm_rachis_twist must be a bool")
    if cfg.palm_rachis_twist and not cfg.palm_leaflet_detail:
        raise ValueError("palm_rachis_twist requires palm_leaflet_detail")
    seed = preset.default_seed if cfg.seed is None else int(cfg.seed)
    branch_depth = preset.branch_depth if cfg.branch_depth is None else max(2, min(5, int(cfg.branch_depth)))
    crown_spread = preset.crown_spread if cfg.crown_spread is None else max(0.5, min(1.8, float(cfg.crown_spread)))
    foliage_density = preset.foliage_density if cfg.foliage_density is None else max(0.35, min(2.0, float(cfg.foliage_density)))
    wind_lean = preset.wind_lean if cfg.wind_lean is None else max(-0.7, min(0.7, float(cfg.wind_lean)))

    rng = np.random.default_rng(seed)
    bark_builder = _MeshBuilder()
    foliage_builder = _MeshBuilder()
    plinth_builder = _MeshBuilder()
    accent_builder = _MeshBuilder()

    pipe_splits: list[tuple[float, list[float]]] = []
    branch_counter = [0]
    foliage_clusters = 0

    if preset.archetype == "conifer":
        branch_count, foliage_clusters = _generate_conifer(
            preset,
            bark_builder,
            foliage_builder,
            pipe_splits,
            branch_depth=branch_depth,
            crown_spread=crown_spread,
            foliage_density=foliage_density,
            wind_lean=wind_lean,
            rng=rng,
        )
    elif preset.archetype == "palm":
        branch_count, foliage_clusters = _generate_palm(
            preset,
            bark_builder,
            foliage_builder,
            accent_builder,
            pipe_splits,
            crown_spread=crown_spread,
            foliage_density=foliage_density,
            wind_lean=wind_lean,
            rng=rng,
            palm_leaflet_detail=cfg.palm_leaflet_detail,
            palm_crown_phyllotaxis=cfg.palm_crown_phyllotaxis,
            palm_rachis_twist=cfg.palm_rachis_twist,
        )
    else:
        tip_records: list[tuple[np.ndarray, np.ndarray, float, int]] = []
        if preset.archetype == "maple":
            stem_weights = np.array([1.25, 0.95, 0.80], dtype=np.float64)
            stem_radii = pipe_model_child_radii(preset.trunk_radius * 1.45, stem_weights)
            pipe_splits.append((preset.trunk_radius * 1.45, [float(r) for r in stem_radii]))
            for s_idx in range(3):
                az = (2.0 * math.pi * s_idx) / 3.0 + float(rng.uniform(-0.25, 0.25))
                lean_r = 0.24 + 0.08 * s_idx
                s_dir = _normalize(np.array([math.cos(az) * lean_r, 1.0, math.sin(az) * lean_r]))
                s_start = np.array([math.cos(az) * 0.06, 0.0, math.sin(az) * 0.06], dtype=np.float64)
                _grow_recursive_branch(
                    bark_builder,
                    tip_records,
                    pipe_splits,
                    start=s_start,
                    direction=s_dir,
                    length=preset.trunk_height * float(rng.uniform(0.88, 1.12)),
                    radius=float(stem_radii[s_idx]),
                    depth=branch_depth,
                    max_depth=branch_depth,
                    preset=preset,
                    crown_spread=crown_spread,
                    wind_lean=wind_lean,
                    rng=rng,
                    is_trunk=True,
                    branch_counter=branch_counter,
                )
        else:
            init_dir = _normalize(np.array([wind_lean * 0.35, 1.0, wind_lean * 0.10], dtype=np.float64))
            _grow_recursive_branch(
                bark_builder,
                tip_records,
                pipe_splits,
                start=np.array([0.0, 0.0, 0.0], dtype=np.float64),
                direction=init_dir,
                length=preset.trunk_height,
                radius=preset.trunk_radius,
                depth=branch_depth,
                max_depth=branch_depth,
                preset=preset,
                crown_spread=crown_spread,
                wind_lean=wind_lean,
                rng=rng,
                is_trunk=True,
                branch_counter=branch_counter,
            )

        branch_count = branch_counter[0]

        if tip_records:
            tip_pts = np.asarray([t[0] for t in tip_records], dtype=np.float64)
            crown_center = np.mean(tip_pts, axis=0)
            crown_scale = max(1.0, float(np.max(np.linalg.norm(tip_pts - crown_center[None, :], axis=1))))
        else:
            crown_center = np.array([0.0, preset.trunk_height * 1.4, 0.0], dtype=np.float64)
            crown_scale = 2.0

        lobes_per_tip = max(1, int(round((2.1 if preset.archetype == "bonsai" else 1.8) * foliage_density)))
        min_canopy_y = preset.trunk_height * (0.72 if preset.archetype == "maple" else 0.45)
        for pos, bdir, _rad, t_depth in tip_records:
            if float(pos[1]) < min_canopy_y:
                continue
            n_lobes = lobes_per_tip if t_depth == 1 else max(1, lobes_per_tip - 1)
            for lobe_i in range(n_lobes):
                if preset.archetype == "bonsai":
                    off = np.array(
                        [
                            float(rng.normal(0.0, 0.34)),
                            float(rng.uniform(-0.06, 0.14)),
                            float(rng.normal(0.0, 0.34)),
                        ]
                    )
                    rx = float(rng.uniform(0.58, 0.92)) * (0.9 + 0.15 * foliage_density)
                    ry = rx * float(rng.uniform(0.32, 0.42))
                    rz = rx * float(rng.uniform(0.82, 1.15))
                elif preset.archetype == "oak":
                    off = bdir * 0.22 + rng.normal(0.0, 0.48, size=3)
                    off[1] = abs(off[1]) * 0.50 + 0.12
                    rx = float(rng.uniform(0.86, 1.32))
                    ry = rx * float(rng.uniform(0.62, 0.82))
                    rz = rx * float(rng.uniform(0.86, 1.12))
                elif preset.archetype == "maple":
                    off = bdir * 0.18 + rng.normal(0.0, 0.34, size=3)
                    rx = float(rng.uniform(0.46, 0.78))
                    ry = rx * float(rng.uniform(0.48, 0.66))
                    rz = rx * float(rng.uniform(0.85, 1.12))
                else:
                    off = bdir * 0.22 + rng.normal(0.0, 0.42, size=3)
                    rx = float(rng.uniform(0.56, 0.96))
                    ry = rx * float(rng.uniform(0.54, 0.74))
                    rz = rx * float(rng.uniform(0.86, 1.14))

                color_bias = float(rng.uniform(-0.08, 0.10)) if lobe_i > 0 else 0.04
                _add_foliage_lobe(
                    foliage_builder,
                    pos + off,
                    (rx, ry, rz),
                    preset,
                    rng,
                    crown_center=crown_center,
                    crown_scale=crown_scale,
                    color_bias=color_bias,
                )
                foliage_clusters += 1

    bark_prim = bark_builder.build()
    foliage_prim = foliage_builder.build()

    all_pos = [p.positions for p in (bark_prim, foliage_prim) if p.vertex_count > 0]
    stacked = np.vstack(all_pos) if all_pos else np.zeros((1, 3), dtype=np.float32)
    canopy_r = float(np.max(np.hypot(stacked[:, 0], stacked[:, 2])))
    tree_h = float(np.max(stacked[:, 1]))

    if cfg.include_plinth:
        plinth_r = max(1.15, min(canopy_r * 0.62, 2.35))
        plinth_h = max(0.24, plinth_r * 0.18)
        _add_plinth(plinth_builder, plinth_r, plinth_h, preset, rng)
        if preset.accent_kind in ("petals", "leaves"):
            _add_scattered_petals(
                accent_builder,
                plinth_r,
                preset.trunk_radius,
                preset.accent_color,
                count=44,
                rng=rng,
            )

    plinth_prim = plinth_builder.build()
    accent_prim = accent_builder.build()

    materials: dict[str, MaterialSpec] = {
        "bark": MaterialSpec(name="bark", base_color=preset.bark_base, roughness=0.92, metallic=0.0, double_sided=False),
        "foliage": MaterialSpec(
            name="foliage",
            base_color=preset.foliage_mid,
            roughness=0.78,
            metallic=0.0,
            double_sided=(preset.archetype == "palm"),
        ),
        "plinth": MaterialSpec(name="plinth", base_color=preset.plinth_top, roughness=0.95, metallic=0.0, double_sided=False),
        "accent": MaterialSpec(
            name="accent",
            base_color=preset.accent_color,
            roughness=0.72,
            metallic=0.0,
            double_sided=(preset.accent_kind in ("petals", "leaves")),
        ),
    }

    primitives: dict[str, MeshPrimitive] = {}
    for key, prim in (
        ("bark", bark_prim),
        ("foliage", foliage_prim),
        ("plinth", plinth_prim),
        ("accent", accent_prim),
    ):
        if prim.vertex_count > 0 and prim.triangle_count > 0:
            primitives[key] = prim

    all_verts = np.vstack([p.positions for p in primitives.values()])
    bmin = tuple(float(x) for x in np.min(all_verts, axis=0))
    bmax = tuple(float(x) for x in np.max(all_verts, axis=0))

    max_pipe_err = 0.0
    for parent_r, child_rs in pipe_splits:
        lhs = parent_r * parent_r
        rhs = sum(cr * cr for cr in child_rs)
        err = abs(lhs - rhs) / max(lhs, 1e-12)
        if err > max_pipe_err:
            max_pipe_err = err

    stats = FloraStats(
        vertex_count=sum(p.vertex_count for p in primitives.values()),
        triangle_count=sum(p.triangle_count for p in primitives.values()),
        branch_count=branch_count,
        foliage_clusters=foliage_clusters,
        height_m=round(tree_h, 2),
        canopy_radius_m=round(canopy_r, 2),
        bounds_min=bmin,
        bounds_max=bmax,
        pipe_model_max_error=max_pipe_err,
    )

    return FloraMesh(
        preset=preset,
        seed=seed,
        params=cfg,
        materials=materials,
        primitives=primitives,
        stats=stats,
        pipe_splits=pipe_splits,
    )
