"""Research-only same-frame palm occlusion study (no renderer changes).

The projection/flat-face shading block is a frozen snapshot of floramesh
renderer.py at 5537c730. A legacy pixel-exact comparison is mandatory
before interpreting the two matched pixel-center rasterization paths.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from floramesh import FloraParams, generate_flora, render_flora
from floramesh.generator import FloraMesh
from floramesh.renderer import _studio_backdrop


@dataclass
class Projection:
    backdrop: Image.Image
    points: np.ndarray  # (triangle, xyz-free screen vertex, xy)
    average_z: np.ndarray
    vertex_z: np.ndarray
    colors: np.ndarray
    foliage: np.ndarray


def project_frame(
    flora: FloraMesh, *, width: int, height: int, azimuth: float,
    elevation: float, supersample: int,
) -> Projection:
    """Exact legacy camera/culling/shade snapshot, with vertex depths retained."""
    if flora.preset.name != "tropical-palm" or flora.preset.accent_kind != "coconuts":
        raise ValueError("this diagnostic is only for the coconut palm")
    ss = max(1, min(2, int(supersample)))
    rw, rh = width * ss, height * ss

    az_deg = flora.preset.camera_azimuth if azimuth is None else float(azimuth)
    el_deg = flora.preset.camera_elevation if elevation is None else float(elevation)
    az = math.radians(az_deg)
    el = math.radians(max(6.0, min(68.0, el_deg)))

    bmin = np.asarray(flora.stats.bounds_min, dtype=np.float32)
    bmax = np.asarray(flora.stats.bounds_max, dtype=np.float32)
    center = np.array(
        [
            (bmin[0] + bmax[0]) * 0.5,
            bmin[1] + (bmax[1] - bmin[1]) * 0.48,
            (bmin[2] + bmax[2]) * 0.5,
        ],
        dtype=np.float32,
    )

    extents = bmax - bmin
    radius_h = 0.5 * math.hypot(float(extents[0]), float(extents[2]))
    radius_v = 0.5 * float(extents[1])
    fov_y = math.radians(34.0)
    focal = (rh * 0.5) / math.tan(fov_y * 0.5)
    aspect = rw / max(rh, 1)

    dist_v = (radius_v * 1.40) / math.tan(fov_y * 0.5)
    dist_h = (radius_h * 1.30) / (math.tan(fov_y * 0.5) * max(aspect, 0.7))
    cam_dist = max(dist_v, dist_h, 3.5)

    cam_pos = center + np.array(
        [
            cam_dist * math.cos(el) * math.sin(az),
            cam_dist * math.sin(el),
            cam_dist * math.cos(el) * math.cos(az),
        ],
        dtype=np.float32,
    )

    fwd = center - cam_pos
    fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    right /= max(float(np.linalg.norm(right)), 1e-6)
    up = np.cross(right, fwd)

    sun_dir = np.array([0.54, 0.75, 0.38], dtype=np.float32)
    sun_dir /= np.linalg.norm(sun_dir)
    rim_dir = np.array([-0.68, 0.34, -0.65], dtype=np.float32)
    rim_dir /= np.linalg.norm(rim_dir)

    img = _studio_backdrop(rw, rh)
    draw = ImageDraw.Draw(img, "RGBA")

    plinth_base = np.array([0.0, bmin[1], 0.0], dtype=np.float32)
    rel_pb = plinth_base - cam_pos
    z_pb = float(np.dot(rel_pb, fwd))
    if z_pb > 0.2:
        sx_pb = rw * 0.5 + (float(np.dot(rel_pb, right)) / z_pb) * focal
        sy_pb = rh * 0.5 - (float(np.dot(rel_pb, up)) / z_pb) * focal
        sh_rx = (max(1.2, flora.stats.canopy_radius_m * 0.68) / z_pb) * focal
        sh_ry = sh_rx * max(0.20, math.sin(el) * 0.85)
        for k in range(3):
            s = 1.0 + k * 0.16
            alpha = int(52 - k * 14)
            draw.ellipse(
                [sx_pb - sh_rx * s, sy_pb - sh_ry * s, sx_pb + sh_rx * s, sy_pb + sh_ry * s],
                fill=(4, 6, 10, alpha),
            )

    tri_screen_list: list[np.ndarray] = []
    tri_depth_list: list[np.ndarray] = []
    tri_color_list: list[np.ndarray] = []
    tri_vertex_z_list: list[np.ndarray] = []
    tri_foliage_list: list[np.ndarray] = []

    h_span = max(float(bmax[1] - bmin[1]), 0.5)

    for mat_name, bucket in flora.primitives.items():
        if bucket.triangle_count == 0:
            continue
        spec = flora.materials[mat_name]
        pos = bucket.positions
        col = bucket.colors
        idx = bucket.indices

        v0 = pos[idx[:, 0]]
        v1 = pos[idx[:, 1]]
        v2 = pos[idx[:, 2]]

        rel = pos - cam_pos[None, :]
        cx = rel @ right
        cy = rel @ up
        cz = rel @ fwd

        z0 = cz[idx[:, 0]]
        z1 = cz[idx[:, 1]]
        z2 = cz[idx[:, 2]]

        valid = (z0 > 0.15) & (z1 > 0.15) & (z2 > 0.15)
        if not np.any(valid):
            continue

        e1 = v1 - v0
        e2 = v2 - v0
        fn = np.cross(e1, e2)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        valid &= fn_len[:, 0] > 1e-8
        if not np.any(valid):
            continue

        v0 = v0[valid]
        v1 = v1[valid]
        v2 = v2[valid]
        fn = fn[valid] / fn_len[valid]
        idx_v = idx[valid]
        z0 = z0[valid]
        z1 = z1[valid]
        z2 = z2[valid]

        centroid = (v0 + v1 + v2) / 3.0
        view_dir = cam_pos[None, :] - centroid
        view_len = np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-6)
        view_dir = view_dir / view_len
        facing = np.sum(fn * view_dir, axis=1)

        if not spec.double_sided:
            front = facing > -0.02
            if not np.any(front):
                continue
            fn = fn[front]
            idx_v = idx_v[front]
            centroid = centroid[front]
            view_dir = view_dir[front]
            facing = facing[front]
            z0 = z0[front]
            z1 = z1[front]
            z2 = z2[front]
        else:
            flip = np.where(facing < 0.0, -1.0, 1.0)[:, None]
            fn = fn * flip
            facing = np.abs(facing)

        p0x = rw * 0.5 + (cx[idx_v[:, 0]] / z0) * focal
        p0y = rh * 0.5 - (cy[idx_v[:, 0]] / z0) * focal
        p1x = rw * 0.5 + (cx[idx_v[:, 1]] / z1) * focal
        p1y = rh * 0.5 - (cy[idx_v[:, 1]] / z1) * focal
        p2x = rw * 0.5 + (cx[idx_v[:, 2]] / z2) * focal
        p2y = rh * 0.5 - (cy[idx_v[:, 2]] / z2) * focal

        albedo = (col[idx_v[:, 0]] + col[idx_v[:, 1]] + col[idx_v[:, 2]]) / 3.0

        ndotl = np.clip(fn @ sun_dir, 0.0, 1.0)
        hemi = 0.5 + 0.5 * fn[:, 1]
        rim = np.clip(fn @ rim_dir, 0.0, 1.0) * (1.0 - np.clip(facing, 0.0, 1.0)) ** 1.4
        ao = 0.78 + 0.22 * np.clip((centroid[:, 1] - bmin[1]) / h_span, 0.0, 1.0)

        shadow_mul = np.ones(centroid.shape[0], dtype=np.float32)
        if mat_name == "plinth":
            rad_xz = np.hypot(centroid[:, 0], centroid[:, 2])
            top_mask = fn[:, 1] > 0.55
            sh_r = max(0.8, flora.stats.canopy_radius_m * 0.52)
            sh_falloff = np.clip((rad_xz / sh_r) ** 1.6, 0.0, 1.0)
            shadow_mul = np.where(top_mask, 0.52 + 0.48 * sh_falloff, 1.0)

        key_light = (ndotl * shadow_mul)[:, None] * np.array([0.82, 0.79, 0.73], dtype=np.float32)[None, :]
        amb_light = (
            hemi[:, None] * np.array([0.28, 0.33, 0.42], dtype=np.float32)[None, :]
            + (1.0 - hemi)[:, None] * np.array([0.16, 0.14, 0.13], dtype=np.float32)[None, :]
        )
        rim_light = rim[:, None] * np.array([0.42, 0.35, 0.28], dtype=np.float32)[None, :]

        lit = albedo * (amb_light + key_light) * ao[:, None] + rim_light * (0.35 + 0.65 * albedo)
        lit_u8 = np.clip(lit * 255.0, 0, 255).astype(np.uint8)

        pts_2d = np.stack([p0x, p0y, p1x, p1y, p2x, p2y], axis=1)
        depth = (z0 + z1 + z2) / 3.0
        if mat_name == "accent" and flora.preset.accent_kind in ("petals", "leaves"):
            depth = depth - 0.08

        tri_screen_list.append(pts_2d)
        tri_depth_list.append(depth)
        tri_color_list.append(lit_u8)
        tri_vertex_z_list.append(np.stack([z0, z1, z2], axis=1))
        tri_foliage_list.append(np.full(len(z0), mat_name == "foliage", dtype=bool))

    return Projection(
        img, np.vstack(tri_screen_list).reshape(-1, 3, 2),
        np.concatenate(tri_depth_list), np.vstack(tri_vertex_z_list),
        np.vstack(tri_color_list), np.concatenate(tri_foliage_list),
    )


def pillow_painter(project: Projection) -> Image.Image:
    img = project.backdrop.copy()
    draw = ImageDraw.Draw(img, "RGBA")
    order = np.argsort(-project.average_z)
    pts_sorted = project.points[order].reshape(-1, 6).tolist()
    cols_sorted = project.colors[order].tolist()
    for p, c in zip(pts_sorted, cols_sorted, strict=True):
        draw.polygon(p, fill=(c[0], c[1], c[2], 255))
    return img


def pillow_ids(project: Projection) -> np.ndarray:
    """Instrument legacy coverage/winner labels using the same Pillow polygon path."""
    # Same RGB image and RGBA draw mode as the real painter: Pillow's
    # integer-image drawing mode can cover a handful of edge pixels
    # differently. Encode the triangle id in RGB, not on an I image.
    labels = Image.new("RGB", project.backdrop.size, (0, 0, 0))
    draw = ImageDraw.Draw(labels, "RGBA")
    if len(project.points) >= 2**24:
        raise ValueError("too many IDs for the diagnostic RGB label map")
    for i in np.argsort(-project.average_z):
        n = int(i) + 1
        draw.polygon(project.points[i].reshape(-1).tolist(),
                     fill=(n & 255, (n >> 8) & 255, (n >> 16) & 255, 255))
    rgb = np.asarray(labels, dtype=np.int32)
    return rgb[:, :, 0] + 256 * rgb[:, :, 1] + 65536 * rgb[:, :, 2] - 1


@dataclass
class Visibility:
    painter: np.ndarray
    nearest: np.ndarray
    painter_invz: np.ndarray
    nearest_invz: np.ndarray


def pixel_visibility(points: np.ndarray, vertex_z: np.ndarray,
                     average_z: np.ndarray, width: int, height: int) -> Visibility:
    """Same pixel-center coverage, two visibility rules.

    For perspective projection, barycentric screen interpolation of 1/z
    is linear, unlike camera-space z itself. The closest sample has the
    largest positive reciprocal depth. Both paths see precisely the same
    triangles, half-pixel sample positions and floating edge tolerance.
    Ties choose the later legacy-order triangle; ignore near-plane-crossing
    geometry already rejected by the source projection stage.
    """
    p = np.asarray(points, dtype=np.float64)
    z = np.asarray(vertex_z, dtype=np.float64)
    av = np.asarray(average_z)  # preserve the original sort's dtype and tie ordering
    if (p.ndim != 3 or p.shape[1:] != (3, 2) or z.shape != p.shape[:2]
            or av.shape != (len(p),) or not np.isfinite(p).all()
            or not np.isfinite(z).all() or not np.isfinite(av).all()
            or np.any(z <= 0.0) or width < 1 or height < 1):
        raise ValueError("finite screen triangles and positive camera depth required")
    painter = np.full((height, width), -1, dtype=np.int32)
    nearest = np.full_like(painter, -1)
    painter_invz = np.zeros((height, width), dtype=np.float64)
    nearest_invz = np.zeros_like(painter_invz)

    # Exactly preserve the previous ordering (including its tie order).
    for i in np.argsort(-av):
        a, b, c = p[i]
        e1, e2 = b - a, c - a
        denominator = e1[0] * e2[1] - e1[1] * e2[0]
        if abs(denominator) < 1e-12:
            continue
        x0 = max(0, math.ceil(min(a[0], b[0], c[0]) - .5))
        x1 = min(width - 1, math.floor(max(a[0], b[0], c[0]) - .5))
        y0 = max(0, math.ceil(min(a[1], b[1], c[1]) - .5))
        y1 = min(height - 1, math.floor(max(a[1], b[1], c[1]) - .5))
        if x1 < x0 or y1 < y0:
            continue
        x = np.arange(x0, x1 + 1, dtype=np.float64)[None, :] + .5 - a[0]
        y = np.arange(y0, y1 + 1, dtype=np.float64)[:, None] + .5 - a[1]
        l1 = (x * e2[1] - y * e2[0]) / denominator
        l2 = (e1[0] * y - e1[1] * x) / denominator
        l0 = 1.0 - l1 - l2
        inside = (l0 >= -1e-12) & (l1 >= -1e-12) & (l2 >= -1e-12)
        if not np.any(inside):
            continue
        invz = l0 / z[i, 0] + l1 / z[i, 1] + l2 / z[i, 2]
        sl = np.s_[y0:y1 + 1, x0:x1 + 1]
        painter[sl][inside] = i
        painter_invz[sl][inside] = invz[inside]
        take = inside & (invz >= nearest_invz[sl])
        nearest[sl][take] = i
        nearest_invz[sl][take] = invz[take]
    if not np.array_equal(painter >= 0, nearest >= 0):
        raise AssertionError("visibility paths must share an exact coverage mask")
    return Visibility(painter, nearest, painter_invz, nearest_invz)


def image_from_ids(project: Projection, ids: np.ndarray) -> Image.Image:
    rgb = np.asarray(project.backdrop).copy()
    visible = ids >= 0
    rgb[visible] = project.colors[ids[visible]]
    return Image.fromarray(rgb)


def fixture_check() -> dict[str, object]:
    """Overlapping projected triangles, partial, reversed, and degenerate cases."""
    p = np.array([
        [[0., 0.], [6., 0.], [0., 6.]],
        [[0., 0.], [6., 0.], [0., 6.]],
        [[4., 4.], [4., 7.], [7., 4.]],  # reverse winding, disjoint
        [[1., 1.], [2., 2.], [3., 3.]],  # degenerate
    ])
    z = np.array([[1., 5., 1.], [2., 2., 2.], [3., 3., 3.], [1., 1., 1.]])
    av = z.mean(axis=1)
    actual = pixel_visibility(p, z, av, 8, 8)
    # Independent scalar barycentric solve at every sample, with identical
    # explicit edge tolerance and sort tie convention.
    painter = np.full((8, 8), -1, np.int32)
    nearest = np.full_like(painter, -1)
    depths = np.zeros((8, 8))
    for y in range(8):
        for x in range(8):
            for i in np.argsort(-av):
                mat = np.vstack((p[i].T, np.ones(3)))
                if abs(np.linalg.det(mat)) < 1e-12:
                    continue
                w = np.linalg.solve(mat, [x + .5, y + .5, 1.])
                if np.min(w) < -1e-12:
                    continue
                d = float(w @ (1. / z[i]))
                painter[y, x] = i
                if d >= depths[y, x]:
                    depths[y, x] = d
                    nearest[y, x] = i
    np.testing.assert_array_equal(actual.painter, painter)
    np.testing.assert_array_equal(actual.nearest, nearest)
    np.testing.assert_allclose(actual.nearest_invz, depths, atol=1e-14, rtol=0)
    assert actual.painter[0, 0] == actual.painter[0, 4] == 1
    assert actual.nearest[0, 0] == 0 and actual.nearest[0, 4] == 1
    assert actual.painter[5, 4] == actual.nearest[5, 4] == 2
    assert actual.painter[7, 7] == actual.nearest[7, 7] == -1
    try:
        pixel_visibility(p, z * -1, av, 8, 8)
    except ValueError:
        pass
    else:
        raise AssertionError("nonpositive depth must be rejected")
    return {
        "covered_samples": int((actual.painter >= 0).sum()),
        "order_changes": int((actual.painter != actual.nearest).sum()),
        "near_red_and_far_blue_correct": True,
        "independent_scalar_oracle_exact": True,
    }


def peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def evaluate() -> tuple[dict[str, object], dict[str, Image.Image]]:
    """One fixed ranked palm, identical camera/projection/shading."""
    start = time.monotonic()
    fixture = fixture_check()
    flora = generate_flora(FloraParams(
        preset="tropical-palm", palm_leaflet_detail=True, palm_crown_phyllotaxis=True,
    ))
    w, h, ss = 960, 720, 2
    kwargs = dict(width=w, height=h, azimuth=30., elevation=16., supersample=ss)
    tick = time.monotonic()
    existing = render_flora(flora, hud=False, **kwargs)
    old_s = time.monotonic() - tick
    rss_legacy = peak_rss_bytes()
    tick = time.monotonic()
    projection = project_frame(flora, **kwargs)
    projected_s = time.monotonic() - tick
    tick = time.monotonic()
    legacy_image = pillow_painter(projection)
    pillow_s = time.monotonic() - tick
    legacy_final = legacy_image.resize((w, h), Image.Resampling.LANCZOS)
    np.testing.assert_array_equal(np.asarray(existing), np.asarray(legacy_final))
    original_ids = pillow_ids(projection)
    np.testing.assert_array_equal(
        np.asarray(legacy_image), np.asarray(image_from_ids(projection, original_ids)),
    )
    rss_projected = peak_rss_bytes()
    tick = time.monotonic()
    visibility = pixel_visibility(
        projection.points, projection.vertex_z, projection.average_z, w * ss, h * ss,
    )
    vis_s = time.monotonic() - tick
    rss_visibility = peak_rss_bytes()

    painter_image = image_from_ids(projection, visibility.painter)
    nearest_image = image_from_ids(projection, visibility.nearest)
    covered = visibility.painter >= 0
    original_covered = original_ids >= 0
    a_only = original_covered & ~covered
    b_only = covered & ~original_covered
    wrong = visibility.painter != visibility.nearest
    z_diff = (1. / visibility.painter_invz[covered] - 1. / visibility.nearest_invz[covered])
    assert z_diff.min() >= -1e-10
    farther = np.zeros_like(covered)
    farther[covered] = z_diff > 1e-6
    upper = np.s_[:int(h * ss * .36), :]
    old = np.asarray(legacy_image)
    pp = np.asarray(painter_image)
    zz = np.asarray(nearest_image)
    center_changes = np.any(old != pp, axis=2)
    depth_changes = np.any(pp != zz, axis=2)
    # Restrict the quantitative region without changing the render itself.
    foliage = np.zeros_like(covered)
    foliage[covered] = (
        projection.foliage[visibility.painter[covered]]
        | projection.foliage[visibility.nearest[covered]]
    )
    d = z_diff[z_diff > 1e-6]
    out = {
        "fixture": fixture, "geometry_vertices": flora.stats.vertex_count,
        "geometry_triangles": flora.stats.triangle_count,
        "projected_triangles": len(projection.points), "width": w, "height": h, "ss": ss,
        "legacy_reconstruction_exact_rgb": True,
        "raw_covered": int(covered.sum()), "raw_matching_coverage": True,
        "legacy_label_rgb_exact": True,
        "legacy_raw_covered": int(original_covered.sum()),
        "legacy_only_covered": int(a_only.sum()),
        "pixel_center_only_covered": int(b_only.sum()),
        "legacy_vs_center_id_pixels": int((original_ids != visibility.painter).sum()),
        "legacy_vs_center_common_covered_id_pixels": int(
            ((original_ids != visibility.painter) & covered & original_covered).sum()
        ),
        "legacy_vs_center_rgb_pixels": int(center_changes.sum()),
        "center_vs_nearest_id_pixels": int(wrong.sum()),
        "center_vs_nearest_rgb_pixels": int(depth_changes.sum()),
        "center_vs_nearest_farther_pixels_1um": int(farther.sum()),
        "upper_band_fraction": .36,
        "upper_band_covered": int(covered[upper].sum()),
        "upper_band_foliage_covered": int(foliage[upper].sum()),
        "upper_legacy_covered": int(original_covered[upper].sum()),
        "upper_legacy_only_covered": int(a_only[upper].sum()),
        "upper_pixel_center_only_covered": int(b_only[upper].sum()),
        "upper_legacy_vs_center_rgb_pixels": int(center_changes[upper].sum()),
        "upper_center_vs_nearest_rgb_pixels": int(depth_changes[upper].sum()),
        "upper_center_vs_nearest_farther_pixels_1um": int(farther[upper].sum()),
        "upper_foliage_center_vs_nearest_farther_pixels_1um": int((farther[upper] & foliage[upper]).sum()),
        "depth_error_m": [float(np.median(d)), float(np.quantile(d,.95)), float(d.max())] if d.size else [],
        "legacy_render_s": old_s, "project_s": projected_s, "legacy_painter_pass_s": pillow_s,
        "matched_two_visibility_pass_s": vis_s,
        "rss_legacy_peak_bytes": rss_legacy, "rss_projected_peak_bytes": rss_projected,
        "rss_visibility_peak_bytes": rss_visibility, "rss_kind": "cumulative process high-water, not isolated modes",
        "z_buffer_bytes": visibility.nearest_invz.nbytes,
        "legacy_label_bytes": original_ids.nbytes,
        "all_four_visibility_buffer_bytes": sum(a.nbytes for a in (
            visibility.nearest_invz, visibility.painter_invz, visibility.painter, visibility.nearest,
        )),
        "projected_arrays_bytes": sum(a.nbytes for a in (
            projection.points, projection.average_z, projection.vertex_z,
            projection.colors, projection.foliage,
        )),
        "total_s": time.monotonic() - start,
    }
    imgs = {
        "legacy": legacy_final,
        "pixel_painter": painter_image.resize((w, h), Image.Resampling.LANCZOS),
        "pixel_nearest": nearest_image.resize((w, h), Image.Resampling.LANCZOS),
    }
    return out, imgs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="write a new results directory")
    args = parser.parse_args()
    data, images = evaluate()
    args.out.mkdir(parents=True, exist_ok=False)
    for name, image in images.items():
        image.save(args.out / f"{name}.png")
    (args.out / "metrics.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
