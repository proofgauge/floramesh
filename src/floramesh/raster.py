"""Bounded CPU pixel-center visibility backend (explicit opt-in)."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from .generator import FloraMesh


MAX_PIXEL_SIDE = 1920
MAX_RAW_PIXELS = 3_000_000
MAX_MESH_VERTICES = 120_000
MAX_MESH_TRIANGLES = 120_000
MAX_PRIMITIVES = 16
MAX_BOUNDING_SAMPLES = 30_000_000
MAX_TILE_SAMPLES = 65_536
_MAX_SCREEN_COORD = 1e8
_MAX_WORLD_COORD = 1e6


def _integer(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _real_scalar(value: object) -> float:
    """Finite binary64 scalar only; do not silently unwrap masks/arrays or complex values."""
    if (not isinstance(value, (int, float, np.integer, np.floating))
            or isinstance(value, (bool, np.bool_))):
        raise ValueError("pixel_depth requires a real numeric scalar")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("pixel_depth scalar is not representable") from exc
    if not math.isfinite(number):
        raise ValueError("pixel_depth requires finite scalar values")
    return number


def _bound_vector(value: object) -> tuple[float, float, float]:
    if (not isinstance(value, (tuple, list, np.ndarray))
            or np.ma.isMaskedArray(value)
            or (isinstance(value, np.ndarray) and value.shape != (3,))
            or len(value) != 3):
        raise ValueError("pixel_depth requires three finite real bound coordinates")
    return (_real_scalar(value[0]), _real_scalar(value[1]), _real_scalar(value[2]))


def _plain_array(value: object) -> bool:
    return type(value) is np.ndarray


def validate_pixel_depth_request(
    flora: FloraMesh, width: int, height: int, supersample: int,
    azimuth: float | None, elevation: float | None,
) -> None:
    """Bound the new mode before allocating a backdrop or projecting meshes."""
    if (not _integer(width) or not _integer(height) or not _integer(supersample)
            or not 1 <= width <= MAX_PIXEL_SIDE or not 1 <= height <= MAX_PIXEL_SIDE
            or supersample not in (1, 2)):
        raise ValueError("pixel_depth requires whole sides 1..1920 and supersample 1 or 2")
    if int(width) * int(height) * int(supersample) ** 2 > MAX_RAW_PIXELS:
        raise ValueError("pixel_depth exceeds the 3,000,000 raw pixel budget")
    try:
        angles = (
            flora.preset.camera_azimuth if azimuth is None else azimuth,
            flora.preset.camera_elevation if elevation is None else elevation,
        )
        for a in angles:
            _real_scalar(a)
        bounds = np.asarray([_bound_vector(flora.stats.bounds_min),
                             _bound_vector(flora.stats.bounds_max)], dtype=np.float64)
        if np.any(np.abs(bounds) > _MAX_WORLD_COORD) or np.any(bounds[0] > bounds[1]):
            raise ValueError("pixel_depth requires finite ordered bounds")
        canopy = _real_scalar(flora.stats.canopy_radius_m)
        if not 0 <= canopy <= _MAX_WORLD_COORD:
            raise ValueError("pixel_depth requires a finite canopy radius")
    except (TypeError, OverflowError) as exc:
        raise ValueError("pixel_depth requires finite camera and bounds") from exc
    if len(flora.primitives) > MAX_PRIMITIVES:
        raise ValueError("pixel_depth primitive budget exceeded")

    vertices = triangles = 0
    for prim in flora.primitives.values():
        if (not all(_plain_array(a) for a in (prim.positions, prim.colors, prim.indices))
                or prim.positions.ndim != 2 or prim.positions.shape[1] != 3
                or prim.colors.shape != prim.positions.shape
                or prim.indices.ndim != 2 or prim.indices.shape[1] != 3):
            raise ValueError("pixel_depth requires indexed XYZ triangles with RGB colors")
        vertices += len(prim.positions)
        triangles += len(prim.indices)
    if vertices > MAX_MESH_VERTICES or triangles > MAX_MESH_TRIANGLES:
        raise ValueError("pixel_depth mesh budget exceeded")
    # Check actual buffers, not just a possibly stale FloraStats count.
    for prim in flora.primitives.values():
        # MeshPrimitive's generated positions/colors are float32. Reject other
        # dtypes before legacy cross products and color sums; finite int/half
        # buffers can wrap or overflow there even while coordinates are bounded.
        if (prim.positions.dtype != np.float32 or prim.colors.dtype != np.float32
                or prim.indices.dtype.kind not in "iu"
                or not np.isfinite(prim.positions).all() or not np.isfinite(prim.colors).all()
                or np.any(prim.positions < -_MAX_WORLD_COORD) or np.any(prim.positions > _MAX_WORLD_COORD)
                or np.any(prim.colors < 0) or np.any(prim.colors > 1)
                or (prim.indices.size and (prim.indices.min() < 0
                                           or prim.indices.max() >= len(prim.positions)))):
            raise ValueError("pixel_depth requires finite mesh buffers and valid indices")


def rasterize_pixel_depth(
    backdrop: Image.Image, points: np.ndarray, vertex_z: np.ndarray,
    average_z: np.ndarray, colors: np.ndarray,
) -> Image.Image:
    """Rasterize the closest pixel-center sample using one reciprocal-z array.

    Colors, projection, culling and the mean-depth tie ordering are supplied
    by the legacy renderer. The winner uses perspective-correct 1/z. The
    only persistent per-pixel output buffers are RGB or RGBA and float64 inverse z.
    Bounding rectangle work is preflighted, and temporary tiles are bounded.
    """
    width, height = backdrop.size
    if (backdrop.mode not in ("RGB", "RGBA") or width < 1 or height < 1
            or max(width, height) > 2 * MAX_PIXEL_SIDE or width * height > MAX_RAW_PIXELS):
        raise ValueError("pixel_depth raster size exceeds the raw pixel budget")
    if not all(_plain_array(a) for a in (points, vertex_z, average_z, colors)):
        raise ValueError("pixel_depth requires unmasked projected mesh arrays")
    pts0 = points
    z0 = vertex_z
    if (pts0.ndim != 3 or pts0.shape[1:] != (3, 2) or len(pts0) > MAX_MESH_TRIANGLES
            or z0.shape != pts0.shape[:2] or pts0.dtype.kind not in "fiu" or z0.dtype.kind not in "fiu"):
        raise ValueError("pixel_depth projected mesh budget or shape invalid")
    order_z = average_z  # retain legacy dtype / equal-depth order
    rgb_tri = colors
    # Check source arrays before a possibly lossy/overflowing cast. Float64
    # scalar promotion is intentional for bounds against lower float dtypes.
    if (order_z.shape != (len(pts0),)
            or rgb_tri.shape != (len(pts0), 3) or rgb_tri.dtype != np.uint8
            or not np.isfinite(pts0).all() or np.any(pts0 < -np.float64(_MAX_SCREEN_COORD))
            or np.any(pts0 > np.float64(_MAX_SCREEN_COORD)) or not np.isfinite(z0).all()
            or np.any(z0 > np.finfo(np.float64).max)
            or np.any(z0 < -np.finfo(np.float64).max)
            or order_z.dtype.kind != "f" or not np.isfinite(order_z).all()):
        raise ValueError("pixel_depth requires finite representable projected mesh arrays")
    pts = pts0.astype(np.float64, copy=False)
    z = z0.astype(np.float64, copy=False)
    if np.any(z <= 0.15):
        raise ValueError("pixel_depth requires finite projected triangles beyond the 0.15 near plane")
    # Finite z strictly beyond the legacy 0.15 near plane guarantees
    # representable, positive reciprocals at the projected vertices.
    # Constant camera-Z triangles are exactly constant reciprocals;
    # avoid barycentric summation noise breaking their equal-depth ties.
    constant_z = np.all(z[:, 1:] == z[:, :1], axis=1)

    # Include off-screen / empty rectangles without integer overflow.
    lo = np.clip(np.ceil(pts.min(axis=1) - .5), (0, 0), (width, height)).astype(np.int64)
    hi = np.clip(np.floor(pts.max(axis=1) - .5), (-1, -1), (width - 1, height - 1)).astype(np.int64)
    wh = np.maximum(hi - lo + 1, 0)
    bbox_area = wh[:, 0] * wh[:, 1]
    if int(bbox_area.sum()) > MAX_BOUNDING_SAMPLES:
        raise ValueError("pixel_depth projected triangle work exceeds the 30,000,000 sample budget")
    edge1 = pts[:, 1] - pts[:, 0]
    edge2 = pts[:, 2] - pts[:, 0]
    den = edge1[:, 0] * edge2[:, 1] - edge1[:, 1] * edge2[:, 0]
    order = np.argsort(-order_z)
    order = order[(bbox_area[order] != 0) & (np.abs(den[order]) >= 1e-12)]

    rgb = np.asarray(backdrop).copy()
    if backdrop.mode == "RGBA":
        # Winning samples are opaque. Uncovered pixels retain their original alpha.
        rgb_tri = np.column_stack((rgb_tri, np.full(len(rgb_tri), 255, dtype=np.uint8)))
    closest = np.zeros((height, width), dtype=np.float64)
    def single(i: int) -> None:
        """A very large rectangle is processed in finite row tiles."""
        x0, y0 = map(int, lo[i])
        x1, y1 = map(int, hi[i])
        a = pts[i, 0]
        e1, e2 = edge1[i], edge2[i]
        d = den[i]
        x = np.arange(x0, x1 + 1, dtype=np.float64)[None, :] + .5 - a[0]
        tile_rows = max(1, MAX_TILE_SAMPLES // (x1 - x0 + 1))
        for ty in range(y0, y1 + 1, tile_rows):
            bottom = min(y1 + 1, ty + tile_rows)
            y = np.arange(ty, bottom, dtype=np.float64)[:, None] + .5 - a[1]
            l1 = (x * e2[1] - y * e2[0]) / d
            l2 = (e1[0] * y - e1[1] * x) / d
            l0 = 1.0 - l1 - l2
            inside = (l0 >= -1e-12) & (l1 >= -1e-12) & (l2 >= -1e-12)
            if not np.any(inside):
                continue
            # Same arithmetic as the diagnostic; retain full double precision.
            # The physical vertex depths are unshifted, even for accents.
            if constant_z[i]:
                invz = np.broadcast_to(1.0 / z[i, 0], l0.shape)
            else:
                invz = l0 / z[i, 0] + l1 / z[i, 1] + l2 / z[i, 2]
            sl = np.s_[ty:bottom, x0:x1 + 1]
            take = inside & (invz >= closest[sl])
            closest[sl][take] = invz[take]
            rgb[sl][take] = rgb_tri[i]

    def batch(ids: np.ndarray) -> None:
        """Flatten bounded consecutive sorted rectangles; choose one winner per pixel."""
        counts = bbox_area[ids]
        rank = np.repeat(np.arange(len(ids), dtype=np.int64), counts)
        tri = ids[rank]
        offsets = np.arange(len(rank), dtype=np.int64) - np.repeat(
            np.r_[0, np.cumsum(counts)[:-1]], counts,
        )
        sx = lo[tri, 0] + offsets % wh[tri, 0]
        sy = lo[tri, 1] + offsets // wh[tri, 0]
        x = sx.astype(np.float64) + .5 - pts[tri, 0, 0]
        y = sy.astype(np.float64) + .5 - pts[tri, 0, 1]
        l1 = (x * edge2[tri, 1] - y * edge2[tri, 0]) / den[tri]
        l2 = (edge1[tri, 0] * y - edge1[tri, 1] * x) / den[tri]
        l0 = 1.0 - l1 - l2
        inside = (l0 >= -1e-12) & (l1 >= -1e-12) & (l2 >= -1e-12)
        if not np.any(inside):
            return
        tri = tri[inside]
        pixels = sy[inside] * width + sx[inside]
        depth = l0[inside] / z[tri, 0] + l1[inside] / z[tri, 1] + l2[inside] / z[tri, 2]
        constant = constant_z[tri]
        depth[constant] = 1.0 / z[tri[constant], 0]
        # Primary key pixel, secondary inverse depth, last key the legacy
        # sorted draw rank. Pick each pixel's last row (nearest/later tie).
        ordered = np.lexsort((rank[inside], depth, pixels))
        last = np.r_[pixels[ordered[1:]] != pixels[ordered[:-1]], True]
        chosen = ordered[last]
        at = pixels[chosen]
        best = depth[chosen]
        target = closest.ravel()
        take = best >= target[at]
        target[at[take]] = best[take]
        rgb.reshape(-1, rgb.shape[-1])[at[take]] = rgb_tri[tri[chosen[take]]]

    # Partition one consecutive draw-order stream by a conservative total
    # number of rectangle samples. No additional full-frame winner buffers.
    prefix = np.r_[0, np.cumsum(bbox_area[order])]
    begin = 0
    while begin < len(order):
        if bbox_area[order[begin]] > MAX_TILE_SAMPLES:
            single(order[begin])
            begin += 1
        else:
            end = int(np.searchsorted(prefix, prefix[begin] + MAX_TILE_SAMPLES, side="right") - 1)
            batch(order[begin:end])
            begin = end
    return Image.fromarray(rgb)
