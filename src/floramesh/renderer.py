"""Fast CPU 3D studio-turntable preview renderer, proof-sheet composer, and GIF maker."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .generator import FloraMesh, FloraParams, generate_flora
from .presets import list_presets
from .raster import rasterize_pixel_depth, validate_pixel_depth_request


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _studio_backdrop(width: int, height: int) -> Image.Image:
    """Create a dark studio gradient with a subtle radial spotlight behind the subject."""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    top = np.array([15.0, 19.0, 27.0], dtype=np.float32)
    bot = np.array([25.0, 30.0, 40.0], dtype=np.float32)
    bg = top[None, None, :] * (1.0 - y[:, :, None]) + bot[None, None, :] * y[:, :, None]

    dx = (x - 0.50) * (width / max(height, 1)) * 0.95
    dy = (y - 0.44) * 1.15
    dist2 = dx * dx + dy * dy
    spot = np.exp(-dist2 * 2.4)[:, :, None] * np.array([26.0, 32.0, 44.0], dtype=np.float32)[None, None, :]

    floor_glow = np.exp(-(((y - 0.78) / 0.16) ** 2)) * np.exp(-((x - 0.50) / 0.42) ** 2)
    bg = bg + spot + floor_glow[:, :, None] * np.array([14.0, 16.0, 22.0], dtype=np.float32)[None, None, :]

    rgb = np.clip(bg, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def render_flora(
    flora: FloraMesh,
    *,
    width: int = 800,
    height: int = 600,
    azimuth: float | None = None,
    elevation: float | None = None,
    hud: bool = True,
    supersample: int = 2,
    pixel_depth: bool = False,
) -> Image.Image:
    """Render a CPU studio preview; pixel_depth explicitly opts into bounded depth rasterization."""
    if type(pixel_depth) is not bool:
        raise ValueError("pixel_depth must be a bool")
    if pixel_depth:
        validate_pixel_depth_request(flora, width, height, supersample, azimuth, elevation)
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
    tri_vertex_depth_list: list[np.ndarray] = []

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
        if pixel_depth:
            tri_vertex_depth_list.append(np.stack([z0, z1, z2], axis=1))

    if tri_depth_list:
        all_pts = np.vstack(tri_screen_list)
        all_depth = np.concatenate(tri_depth_list)
        all_cols = np.vstack(tri_color_list)
        if pixel_depth:
            img = rasterize_pixel_depth(
                img, all_pts.reshape(-1, 3, 2),
                np.vstack(tri_vertex_depth_list), all_depth, all_cols,
            )
        else:
            order = np.argsort(-all_depth)

            pts_sorted = all_pts[order].tolist()
            cols_sorted = all_cols[order].tolist()
            poly = draw.polygon
            for p, c in zip(pts_sorted, cols_sorted, strict=True):
                poly(p, fill=(c[0], c[1], c[2], 255))

    if ss > 1:
        img = img.resize((width, height), Image.Resampling.LANCZOS)

    if hud:
        _draw_hud(img, flora)

    return img


def _draw_hud(img: Image.Image, flora: FloraMesh) -> None:
    """Overlay clean, non-overlapping species title & mesh telemetry HUD."""
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    scale = max(0.65, min(1.25, w / 640.0))

    f_title = _load_font(max(13, int(round(19 * scale))), bold=True)
    f_sub = _load_font(max(10, int(round(12 * scale))), bold=False)
    f_stat = _load_font(max(10, int(round(11.5 * scale))), bold=False)

    pad = max(10, int(round(14 * scale)))
    title = flora.preset.display_name
    sci = flora.preset.scientific_name

    tb = draw.textbbox((0, 0), title, font=f_title)
    sb = draw.textbbox((0, 0), sci, font=f_sub)
    box_w = max(tb[2] - tb[0], sb[2] - sb[0]) + int(22 * scale)
    box_h = (tb[3] - tb[1]) + (sb[3] - sb[1]) + int(18 * scale)

    draw.rounded_rectangle(
        [pad, pad, pad + box_w, pad + box_h],
        radius=int(8 * scale),
        fill=(10, 14, 21, 188),
        outline=(255, 255, 255, 36),
        width=1,
    )
    tx = pad + int(11 * scale)
    ty = pad + int(6 * scale)
    draw.text((tx, ty), title, font=f_title, fill=(244, 247, 252, 255))
    draw.text((tx, ty + (tb[3] - tb[1]) + int(4 * scale)), sci, font=f_sub, fill=(164, 180, 204, 235))

    stats_line = (
        f"Seed {flora.seed}  |  "
        f"{flora.stats.vertex_count:,} verts  |  "
        f"{flora.stats.triangle_count:,} tris  |  "
        f"{flora.stats.branch_count} branches  |  "
        f"{flora.stats.height_m:.1f} m"
    )
    stb = draw.textbbox((0, 0), stats_line, font=f_stat)
    sw = (stb[2] - stb[0]) + int(20 * scale)
    sh = (stb[3] - stb[1]) + int(12 * scale)
    sx = pad
    sy = h - pad - sh
    draw.rounded_rectangle(
        [sx, sy, min(w - pad, sx + sw), sy + sh],
        radius=int(7 * scale),
        fill=(10, 14, 21, 188),
        outline=(255, 255, 255, 30),
        width=1,
    )
    draw.text((sx + int(10 * scale), sy + int(5 * scale)), stats_line, font=f_stat, fill=(214, 224, 240, 245))


def render_proof_sheet(
    output_path: str | Path | None = None,
    *,
    panel_width: int = 620,
    panel_height: int = 480,
    supersample: int = 2,
) -> Image.Image:
    """Render a 3x2 comparison proof sheet showcasing all 6 botanical species."""
    presets = list_presets()
    cols, rows = 3, 2
    gap = 16
    banner_h = 74
    total_w = cols * panel_width + (cols + 1) * gap
    total_h = banner_h + rows * panel_height + (rows + 1) * gap

    sheet = Image.new("RGB", (total_w, total_h), (11, 14, 20))
    draw = ImageDraw.Draw(sheet)

    f_banner = _load_font(28, bold=True)
    f_sub = _load_font(15, bold=False)
    draw.text(
        (gap + 4, 14),
        "floramesh v1.0.0 — Procedural 3D Botanical Asset Suite",
        font=f_banner,
        fill=(242, 246, 252),
    )
    draw.text(
        (gap + 4, 48),
        "MIT Commercial-Use  |  Leonardo Pipe-Model Branching  |  Binary glTF 2.0 (.glb) & Wavefront (.obj / .mtl) Export",
        font=f_sub,
        fill=(152, 168, 192),
    )

    for idx, preset in enumerate(presets[:6]):
        r = idx // cols
        c = idx % cols
        flora = generate_flora(FloraParams(preset=preset.name))
        panel = render_flora(
            flora,
            width=panel_width,
            height=panel_height,
            hud=True,
            supersample=supersample,
        )
        px = gap + c * (panel_width + gap)
        py = banner_h + gap + r * (panel_height + gap)
        sheet.paste(panel, (px, py))
        draw.rectangle(
            [px, py, px + panel_width - 1, py + panel_height - 1],
            outline=(56, 68, 88),
            width=1,
        )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out, format="PNG", optimize=True)

    return sheet


def render_demo_gif(
    output_path: str | Path,
    *,
    width: int = 480,
    height: int = 270,
    fps: int = 10,
    frames_per_species: int = 16,
    species: tuple[str, ...] = ("sakura-cherry", "bonsai-pine", "alpine-spruce", "tropical-palm", "autumn-maple"),
) -> Path:
    """Render a smooth 3D studio-turntable demo GIF cycling across featured species."""
    frames: list[Image.Image] = []
    for sp in species:
        flora = generate_flora(FloraParams(preset=sp))
        base_az = flora.preset.camera_azimuth
        for i in range(frames_per_species):
            az = base_az + (360.0 * i) / frames_per_species
            frame = render_flora(
                flora,
                width=width,
                height=height,
                azimuth=az,
                hud=True,
                supersample=1,
            )
            frames.append(frame.quantize(colors=192, method=Image.Quantize.MEDIANCUT))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(40, int(round(1000.0 / max(1, fps))))
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out
