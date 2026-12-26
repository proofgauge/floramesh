"""Projection, preview output safety and the local Studio response contract."""

import io
import json
import math
from contextlib import closing
from http.client import HTTPConnection
from threading import Thread

import numpy as np
import pytest
from PIL import Image, ImageSequence

from floramesh import PRESETS, FloraParams, generate_flora, render_flora, renderer, studio
from floramesh.cli import main


@pytest.mark.parametrize("name", PRESETS)
def test_turntable_keeps_projected_triangles_in_frame(name, monkeypatch):
    tree = generate_flora(FloraParams(preset=name))
    samples = []

    def capture(image, points, vertex_z, avg_depth, colors):
        normalized = points / np.array(image.size)
        samples.append(float(np.max(np.abs(normalized - 0.5))))
        assert vertex_z.min() > 0.15
        return image

    # Inspect actual projected coordinates before the rasterizer can crop them.
    monkeypatch.setattr(renderer, "rasterize_pixel_depth", capture)
    for width, height in [(100, 500), (108, 192), (160, 90), (240, 180)]:
        for az in (0, 45, 90, 174):
            for el in (6, 35, 68):
                render_flora(
                    tree, width=width, height=height, azimuth=az, elevation=el,
                    hud=False, supersample=1, pixel_depth=True,
                )
    assert len(samples) == 48
    assert 0.40 < max(samples) <= 0.46001


def test_distance_fits_even_back_faces_on_a_windswept_tree():
    tree = generate_flora(FloraParams(
        preset="autumn-maple", seed=414, crown_spread=1.7, wind_lean=-0.65, include_plinth=False,
    ))
    xyz = np.vstack([p.positions for p in tree.primitives.values()]).astype(float)
    center = (xyz.max(axis=0) + xyz.min(axis=0)) / 2
    fov = math.radians(34)
    # Reproject with a separate view basis, using off-axis points and fractional angles.
    for aspect, elevation in [(0.38, 15.5), (2.4, 63.5)]:
        el = math.radians(elevation)
        distance = renderer._orbit_distance(tree, center, el, aspect, fov)
        for angle in range(0, 360, 17):
            az = math.radians(angle + 1.75)
            normal = np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
            right = np.array([np.cos(az), 0, -np.sin(az)])
            up = np.cross(normal, right)
            coordinates = xyz - (center + distance * normal)
            depth = coordinates @ -normal
            assert depth.min() > 0.15
            half_height = depth * np.tan(fov / 2)
            assert np.all(abs(coordinates @ up) <= 0.920001 * half_height)
            assert np.all(abs(coordinates @ right) <= 0.920001 * half_height * aspect)


def test_backdrop_bands_match_full_gradient_at_every_pixel():
    w, h = 481, 303
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    bg = np.float32([15, 19, 27]) * (1 - y[..., None]) + np.float32([25, 30, 40]) * y[..., None]
    r2 = ((x - 0.50) * (w / h) * 0.95) ** 2 + ((y - 0.44) * 1.15) ** 2
    spot = np.exp(-r2 * 2.4)[..., None] * np.float32([26, 32, 44])
    glow = np.exp(-(((y - 0.78) / 0.16) ** 2)) * np.exp(-((x - 0.50) / 0.42) ** 2)
    expected = bg + spot + glow[..., None] * np.float32([14, 16, 22])
    np.testing.assert_array_equal(np.asarray(renderer._studio_backdrop(w, h)), expected.astype(np.uint8))


def test_size_and_camera_rejections_precede_large_allocations(tmp_path, monkeypatch):
    tree = generate_flora(FloraParams(preset="bonsai-pine"))

    def guard(*args, **kwargs):
        pytest.fail("validation happened too late")

    monkeypatch.setattr(renderer, "_studio_backdrop", guard)
    monkeypatch.setattr(renderer, "generate_flora", guard)
    for params in [
        {"width": True}, {"height": 0}, {"width": 100.0}, {"width": 16385},
        {"height": 8192, "width": 8192}, {"azimuth": np.inf}, {"elevation": np.nan},
    ]:
        with pytest.raises(ValueError):
            render_flora(tree, **params)
    with pytest.raises(ValueError):
        renderer.render_proof_sheet(panel_width=4096, panel_height=3072)
    for params in [
        {"fps": 0}, {"fps": 101}, {"fps": 3.2}, {"species": ()}, {"frames_per_species": 0},
        {"frames_per_species": 5000}, {"width": 3840, "height": 2160},
    ]:
        with pytest.raises(ValueError):
            renderer.render_demo_gif(tmp_path / "animation.gif", **params)
    assert not list(tmp_path.iterdir())


def test_gif_24fps_uses_cumulative_centisecond_rounding(tmp_path, monkeypatch):
    def paint(tree, *, width, height, azimuth, **options):
        return Image.new("RGB", (width, height), (int(azimuth) % 256, 0, 0))

    monkeypatch.setattr(renderer, "render_flora", paint)
    path = renderer.render_demo_gif(
        tmp_path / "tree.GIF", width=19, height=17, fps=24, species=("bonsai-pine",),
        frames_per_species=24,
    )
    with Image.open(path) as gif:
        delays = [f.info["duration"] for f in ImageSequence.Iterator(gif)]
        assert gif.info["loop"] == 0
    assert len(delays) == 24
    assert sum(delays) == 1000
    assert max(abs(np.cumsum(delays) - np.arange(1, 25) * 1000 / 24)) <= 5.0001


@pytest.mark.parametrize("cmd,suffix", [("render", ".png"), ("sheet", ".png"), ("demo", ".gif")])
def test_preview_commands_preflight_output(tmp_path, cmd, suffix, capsys):
    target = tmp_path / ("protected" + suffix)
    target.write_bytes(b"original")
    assert main([cmd, "-o", str(target)]) == 2
    assert "already exists" in capsys.readouterr().err
    assert target.read_bytes() == b"original"
    wrong = tmp_path / "wrong.obj"
    assert main([cmd, "-o", str(wrong)]) == 2
    assert not wrong.exists()
    link = tmp_path / ("link" + suffix)
    try:
        link.symlink_to(target)
    except OSError:
        return  # symlinks may require developer mode on Windows
    assert main([cmd, "--overwrite", "-o", str(link)]) == 2
    assert target.read_bytes() == b"original" and link.is_symlink()


def test_cli_overwrite_only_after_complete_encoding(tmp_path, monkeypatch, capsys):
    target = tmp_path / "a" / "tree.PNG"
    args = ["render", "--preset", "bonsai-pine", "--width", "100", "--height", "500", "-o", str(target)]
    assert main([*args, "--wind", "nan"]) == 2
    assert not target.exists()
    assert main(args) == 0
    original = target.read_bytes()

    def fail_encoder(img, stream, **kwargs):
        stream.write(b"partial")
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(Image.Image, "save", fail_encoder)
        assert main([*args, "--overwrite"]) == 2
        assert "interrupted" in capsys.readouterr().err
    assert target.read_bytes() == original
    assert main([*args, "--overwrite", "--azimuth", "70"]) == 0
    assert target.read_bytes() != original
    with Image.open(target) as img:
        assert img.size == (100, 500)
        img.verify()


def test_studio_uses_species_camera_unless_overridden():
    for name, preset in PRESETS.items():
        params, az, el = studio._parse_params({"preset": [name]})
        assert params.preset == name
        assert (az, el) == (preset.camera_azimuth, preset.camera_elevation)
    assert studio._parse_params({"azimuth": ["0"], "elevation": ["31"]})[1:] == (0, 31)


def test_studio_reuses_generated_mesh_and_preserves_stats_endpoint(monkeypatch):
    calls = []

    def generate(params):
        calls.append(params)
        return generate_flora(params)

    monkeypatch.setattr(studio, "generate_flora", generate)
    with studio.create_studio_server(port=0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with closing(HTTPConnection(*server.server_address, timeout=15)) as client:
                for bad in ("azimuth=nan", "elevation=inf", "view=99999"):
                    client.request("GET", "/api/render.png?" + bad)
                    response = client.getresponse()
                    assert response.status == 400 and "error" in json.loads(response.read())
                assert not calls
                q = "?preset=bonsai-pine&plinth=0&seed=17"
                for view, expected in [("portrait", (580, 820)), ("square", (720, 720)), ("landscape", (820, 580))]:
                    client.request("GET", "/api/render.png" + q + "&view=" + view)
                    response = client.getresponse()
                    assert response.status == 200
                    stats = json.loads(response.getheader("X-Floramesh-Stats"))
                    with Image.open(io.BytesIO(response.read())) as img:
                        assert img.size == expected
                        img.verify()
                    assert stats["seed"] == 17
                assert len(calls) == 3
                client.request("GET", "/api/stats" + q)
                assert json.loads(client.getresponse().read()) == stats
        finally:
            server.shutdown()
            thread.join()
