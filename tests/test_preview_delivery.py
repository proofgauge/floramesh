"""Check camera geometry and delivery formats on a small, deterministic mesh."""

import io
import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import GifImagePlugin, Image, ImageSequence

from floramesh import FloraParams, cli, generate_flora, raster, render_flora, renderer, studio
from floramesh.generator import MaterialSpec, MeshPrimitive


@pytest.fixture(scope="module")
def tree():
    return generate_flora(
        FloraParams(
            preset="bonsai-pine",
            seed=412,
            branch_depth=2,
            foliage_density=0.35,
            include_plinth=False,
        )
    )


def _request(query):
    """Exercise the real Studio handler and PNG encoder without opening a socket."""
    handler = object.__new__(studio.StudioHandler)
    handler.path = "/api/render.png?" + query
    responses = []
    handler._send_bytes = lambda data, kind, **options: responses.append((data, kind, options))
    handler.do_GET()
    (response,) = responses
    return response


@pytest.mark.parametrize("elevation", [-90, 90])
def test_vertical_camera_retains_rotation_and_projects_a_horizontal_triangle(
    tree, monkeypatch, elevation
):
    # All three vertices must be equidistant in camera depth at either pole.
    vertices = np.array([[-1, 0, 0], [1, 0, 0], [0, 0, -1]], dtype=np.float32)
    mesh = replace(
        tree,
        materials={"sample": MaterialSpec("sample", (1, 1, 1), double_sided=True)},
        primitives={
            "sample": MeshPrimitive(
                vertices,
                np.zeros_like(vertices),
                np.ones_like(vertices),
                np.array([[0, 1, 2]], dtype=np.uint32),
            )
        },
        stats=replace(tree.stats, bounds_min=(-1, 0, -1), bounds_max=(1, 0, 1)),
    )
    projections = []

    def capture(image, xy, z, mean_depth, colors):
        np.testing.assert_allclose(z, z[0, 0])
        projections.append(xy[0])
        return image

    monkeypatch.setattr(renderer, "rasterize_pixel_depth", capture)
    for angle in (0, 90):
        render_flora(
            mesh, elevation=elevation, azimuth=angle, pixel_depth=True, width=64, height=64
        )
    front, turned = projections
    assert front[1, 0] - front[0, 0] > 10
    assert front[0, 1] == pytest.approx(front[1, 1])
    assert abs(turned[1, 1] - turned[0, 1]) > 10
    assert turned[0, 0] == pytest.approx(turned[1, 0])
    assert np.sign(front[0, 1] - front[2, 1]) == np.sign(elevation)


def test_horizontal_camera_and_orbit_wrap(tree):
    def view(azimuth, elevation):
        return render_flora(
            tree, azimuth=azimuth, elevation=elevation, width=97, height=65, supersample=1
        ).tobytes()

    assert view(20, 0) != view(20, 6)
    assert view(0, 0) == view(360, 0)


@pytest.mark.parametrize("elevation", [-90.1, 120])
def test_invalid_elevation_rejected_before_rendering(tree, tmp_path, monkeypatch, elevation):
    with pytest.raises(ValueError, match="elevation"):
        render_flora(tree, width=64, height=64, elevation=elevation)

    def unexpected(*args):
        pytest.fail("Invalid camera reached mesh generation")

    monkeypatch.setattr(cli, "generate_flora", unexpected)
    monkeypatch.setattr(studio, "generate_flora", unexpected)
    out = tmp_path / "existing.png"
    out.write_bytes(b"previous export")
    assert cli.main(["render", "--elevation", str(elevation), "-o", str(out), "--overwrite"]) == 2
    assert out.read_bytes() == b"previous export"
    data, _, options = _request(f"elevation={elevation}")
    assert options["status"] == 400
    assert "elevation" in json.loads(data)["error"]


@pytest.mark.parametrize("pixel_depth", [False, True])
@pytest.mark.parametrize("samples", [1, 2])
def test_compositing_layer_has_only_mesh_coverage(tree, pixel_depth, samples):
    options = dict(
        transparent=True, pixel_depth=pixel_depth, width=192, height=144, supersample=samples
    )
    image = render_flora(tree, **options)
    assert image.mode == "RGBA"
    assert image.tobytes() == render_flora(tree, hud=False, **options).tobytes()
    alpha = np.asarray(image.getchannel("A"))
    assert alpha.max() == 255
    assert not alpha[[0, -1], :].any() and not alpha[:, [0, -1]].any()
    assert bool(((alpha > 0) & (alpha < 255)).any()) == (samples == 2)
    empty = render_flora(replace(tree, primitives={}), **options)
    assert empty.getbbox() is None


@pytest.mark.parametrize("limit", [8, 128])
def test_black_stays_opaque_in_tiled_and_batched_depth_paths(monkeypatch, limit):
    monkeypatch.setattr(raster, "MAX_TILE_SAMPLES", limit)
    image = raster.rasterize_pixel_depth(
        Image.new("RGBA", (8, 8)),
        np.array([[[0, 0], [8, 0], [0, 8]]]),
        np.ones((1, 3)),
        np.ones(1),
        np.zeros((1, 3), dtype=np.uint8),
    )
    assert image.getpixel((1, 1)) == (0, 0, 0, 255)
    assert image.getpixel((7, 7)) == (0, 0, 0, 0)


@pytest.mark.parametrize(
    "options", [{"supersample": 3}, {"supersample": 1.5}, {"transparent": "false"}]
)
def test_python_rejects_ambiguous_layer_settings(tree, options):
    with pytest.raises(ValueError, match=next(iter(options))):
        render_flora(tree, width=32, height=32, **options)


@pytest.mark.parametrize(
    "query,args,mode",
    [
        ("", ["--supersample", "1"], "RGB"),
        ("hud=0", ["--no-hud", "--supersample", "1"], "RGB"),
        ("transparent=1&supersample=2", ["--transparent"], "RGBA"),
    ],
)
def test_replay_studio_png_through_cli(tmp_path, monkeypatch, query, args, mode):
    monkeypatch.setitem(studio._PREVIEW_SIZES, "landscape", (192, 144))
    settings = "preset=bonsai-pine&seed=412&plinth=0&depth=2&foliage=0.35&azimuth=20&elevation=90"
    data, kind, headers = _request(f"{settings}&{query}")
    assert kind == "image/png"
    assert json.loads(headers["stats"])["vertex_count"] > 0
    out = tmp_path / "replayed.png"
    command = (
        "render --preset bonsai-pine --seed 412 --no-plinth --depth 2 --foliage 0.35 "
        "--width 192 --height 144 --azimuth 20 --elevation 90"
    )
    assert cli.main([*command.split(), *args, "-o", str(out)]) == 0
    assert data == out.read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        assert image.mode == mode
        assert image.size == (192, 144)


@pytest.mark.parametrize("key,value", [("transparent", "yes"), ("hud", "2"), ("supersample", "3")])
def test_studio_rejects_mistyped_png_settings_before_mesh_generation(monkeypatch, key, value):
    monkeypatch.setattr(studio, "generate_flora", lambda *_: pytest.fail("Unexpected mesh"))
    data, _, options = _request(f"{key}={value}")
    assert options["status"] == 400
    assert key in json.loads(data)["error"]


def test_gif_keeps_identical_frames_with_their_own_delay_and_palette(tree, tmp_path, monkeypatch):
    red, blue = (255, 0, 0), (0, 0, 255)
    colors = [red, red, blue, blue]
    source = iter(colors)
    monkeypatch.setattr(renderer, "generate_flora", lambda params: tree)
    monkeypatch.setattr(
        renderer, "render_flora", lambda *a, **kw: Image.new("RGB", (8, 8), next(source))
    )
    output = renderer.render_demo_gif(
        tmp_path / "sequence.gif",
        species=("bonsai-pine",),
        width=8,
        height=8,
        fps=24,
        frames_per_species=4,
    )
    with Image.open(output) as image:
        assert image.info["loop"] == 0
        frames = [
            (frame.convert("RGB").getpixel((0, 0)), frame.info["duration"])
            for frame in ImageSequence.Iterator(image)
        ]
    assert frames == list(zip(colors, [40, 40, 50, 40], strict=True))


def test_gif_changed_region_restores_pixels_across_strip_boundary(tree, tmp_path, monkeypatch):
    base = Image.new("RGB", (256, 257), (20, 40, 60))
    dots = base.copy()
    dots.putpixel((55, 253), (255, 0, 0))
    dots.putpixel((88, 256), (0, 255, 0))
    expected = [base, dots, dots, base]
    source = iter(expected)
    monkeypatch.setattr(renderer, "generate_flora", lambda params: tree)
    monkeypatch.setattr(renderer, "render_flora", lambda *a, **kw: next(source))
    output = renderer.render_demo_gif(
        tmp_path / "changes.gif",
        species=("bonsai-pine",),
        width=base.width,
        height=base.height,
        frames_per_species=len(expected),
    )
    with Image.open(output) as image:
        decoded = [frame.convert("RGB").tobytes() for frame in ImageSequence.Iterator(image)]
    assert decoded == [frame.tobytes() for frame in expected]


def test_gif_mid_encode_error_keeps_previous_export(tree, tmp_path, monkeypatch):
    destination = tmp_path / "turntable.gif"
    destination.write_bytes(b"previous")
    monkeypatch.setattr(renderer, "generate_flora", lambda params: tree)
    getdata = GifImagePlugin.getdata
    calls = 0

    def interrupted(frame, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("second frame interrupted")
        return getdata(frame, **kwargs)

    monkeypatch.setattr(GifImagePlugin, "getdata", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        renderer.render_demo_gif(
            destination,
            species=("bonsai-pine",),
            width=16,
            height=16,
            frames_per_species=2,
            overwrite=True,
        )
    assert destination.read_bytes() == b"previous"
