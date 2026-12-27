"""Round-trip, consistency and file preservation checks for both mesh formats."""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import struct
import zipfile
from dataclasses import replace

import numpy as np
import pytest

from floramesh import (
    FloraParams,
    MeshPrimitive,
    _output,
    build_glb_bytes,
    build_obj_mtl,
    export_glb,
    export_obj,
    generate_flora,
    parse_glb,
)
from floramesh.cli import main
from floramesh.studio import _build_obj_zip


@pytest.fixture(scope="module")
def tree():
    return generate_flora(FloraParams(preset="bonsai-pine"))


@pytest.fixture
def sample(tree):
    # Three different vertices that would collapse to a point at five decimal places.
    primitive = MeshPrimitive(
        positions=np.array([[1, 2, 0], [1.000001, 2, 0], [1, 2.000001, 0]], dtype=">f4"),
        normals=np.array([[0, 0, 1]] * 3, dtype=">f4"),
        colors=np.array([[0, 0.5, 1], [0.1, 0.4, 0.7], [1, 1, 1]], dtype=">f4"),
        indices=np.array([[0, 1, 2]], dtype=">i8"),
    )
    return replace(tree, primitives={"bark": primitive},
                   stats=replace(tree.stats, vertex_count=3, triangle_count=1))


def test_little_endian_binary_and_linear_colors(sample):
    parsed = parse_glb(build_glb_bytes(sample))
    doc = parsed["json"]
    assert len(doc["materials"]) == 1
    assert doc["materials"][0]["name"] == "bark"
    views = doc["bufferViews"]
    assert len(views) == 4

    def values(view, dtype):
        start = view["byteOffset"]
        return np.frombuffer(parsed["bin"][start:start + view["byteLength"]], dtype=dtype).reshape(-1, 3)

    bucket = sample.primitives["bark"]
    np.testing.assert_array_equal(values(views[0], "<f4"), bucket.positions)
    np.testing.assert_array_equal(values(views[1], "<f4"), bucket.normals)
    np.testing.assert_array_equal(values(views[3], "<u4"), bucket.indices)
    assert values(views[2], "<f4")[0] == pytest.approx([0, 0.21404114, 1])
    # The exporter must neither rewrite arrays nor depend on the host byte order.
    assert bucket.positions.dtype.str == ">f4"
    assert bucket.indices.dtype.str == ">i8"


def test_obj_round_trips_small_details_and_material_offsets(sample):
    prim = sample.primitives["bark"]
    mesh = replace(sample, primitives={"bark": prim, "foliage": prim},
                   stats=replace(sample.stats, vertex_count=6, triangle_count=2))
    obj, mtl = build_obj_mtl(mesh, "tree.mtl")
    vertices = np.array([line.split()[1:] for line in obj.splitlines() if line.startswith("v ")], np.float32)
    normals = np.array([line.split()[1:] for line in obj.splitlines() if line.startswith("vn ")], np.float32)
    np.testing.assert_array_equal(vertices[:, :3], np.vstack([prim.positions] * 2))
    np.testing.assert_array_equal(vertices[:, 3:], np.vstack([prim.colors] * 2))
    np.testing.assert_array_equal(normals, np.vstack([prim.normals] * 2))
    assert "f 1//1 2//2 3//3\n" in obj
    assert "f 4//4 5//5 6//6\n" in obj
    assert "mtllib tree.mtl\n" in obj and "1 unit = 1 m" in obj
    for key in mesh.primitives:
        assert f"usemtl {key}\n" in obj and f"newmtl {key}\n" in mtl


@pytest.mark.parametrize(("field", "values"), [
    ("positions", [[np.nan, 0, 1]] * 3),
    ("positions", [[np.inf, 0, 1]] * 3),
    ("positions", [[1e39, 0, 1]] * 3),
    ("positions", [[0, 0, 0], [1, 1, 1], [2, 2, 2]]),
    ("positions", [[1, 1, 0], [1.00000000000001, 1, 0], [1, 2, 0]]),
    ("positions", np.ma.array(np.eye(3), mask=True)),
    ("positions", np.eye(3, dtype=complex)),
    ("normals", [[0, 0, 0]] * 3),
    ("normals", [[0, 0, 1.1]] * 3),
    ("normals", np.eye(2)),
    ("colors", [[0, 1, 0]] * 2),
    ("colors", [[0, 1, 1.0000000001]] * 3),
    ("colors", [[0, 1, -0.1]] * 3),
    ("colors", [[0, np.nan, 0]] * 3),
    ("indices", [[0, 0, 1]]),
    ("indices", [[0, 1, -1]]),
    ("indices", [[0, 1, 3]]),
    ("indices", [[0, 1, 2**32 + 2]]),
    ("indices", [[0.0, 1.0, 2.0]]),
    ("indices", [[0, 1, 1.5]]),
    ("indices", np.empty((0, 3), dtype=np.uint32)),
    ("indices", [0, 1, 2]),
])
def test_invalid_geometry_is_rejected_by_both_writers(sample, field, values):
    setattr(sample.primitives["bark"], field, np.asanyarray(values))
    for serializer in (build_glb_bytes, build_obj_mtl):
        with pytest.raises(ValueError, match="bark"):
            serializer(sample)


@pytest.mark.parametrize("changes", [
    {"roughness": np.nan}, {"metallic": 2}, {"base_color": (1.01, 0.1, 1)},
    {"base_color": (0, 1)}, {"double_sided": "false"}, {"name": ""},
])
def test_invalid_materials(sample, changes):
    material = replace(sample.materials["bark"], **changes)
    for serializer in (build_glb_bytes, build_obj_mtl):
        with pytest.raises(ValueError):
            serializer(replace(sample, materials={"bark": material}))


def test_invalid_mesh_and_metadata(sample):
    for serializer in (build_glb_bytes, build_obj_mtl):
        with pytest.raises(ValueError, match="no primitives"):
            serializer(replace(sample, primitives={}))
        with pytest.raises(ValueError, match="missing material"):
            serializer(replace(sample, materials={}))
    with pytest.raises(ValueError):
        build_glb_bytes(replace(sample, stats=replace(sample.stats, height_m=np.inf)))
    with pytest.raises(ValueError, match="material"):
        build_obj_mtl(replace(sample, materials={"bark": replace(sample.materials["bark"], name="two\nlines")}))


@pytest.mark.parametrize("name", ["", "foo.mtl\n", "../foo.mtl", "folder\\x.mtl", "x#y.mtl", " a.mtl", "foo.obj"])
def test_ambiguous_library_reference_is_rejected(sample, name):
    with pytest.raises(ValueError, match="MTL|mtl"):
        build_obj_mtl(sample, name)


def test_parser_checks_remaining_chunk_size_and_trailing_bytes(sample):
    raw = build_glb_bytes(sample)
    bin_start = 20 + struct.unpack_from("<I", raw, 12)[0]
    for altered in (raw[:12], raw[:20], raw[:bin_start], raw[:-4], raw + b"junk"):
        payload = bytearray(altered)
        struct.pack_into("<I", payload, 8, len(payload))
        with pytest.raises(ValueError):
            parse_glb(payload)
    for offset in [12, bin_start]:
        for bad_length in [0, 1, 0xFFFFFFFC]:
            payload = bytearray(raw)
            struct.pack_into("<I", payload, offset, bad_length)
            with pytest.raises(ValueError):
                parse_glb(payload)


@pytest.mark.parametrize(("section", "key", "value"), [
    ("buffers", "byteLength", 1), ("bufferViews", "buffer", 3),
    ("bufferViews", "byteLength", 0), ("bufferViews", "byteOffset", -2),
    ("bufferViews", "byteOffset", 1000), ("bufferViews", "byteStride", 4),
    ("accessors", "count", 5), ("accessors", "count", True),
    ("accessors", "byteOffset", 1), ("accessors", "bufferView", 55),
])
def test_parser_rejects_invalid_view_or_accessor(sample, section, key, value):
    parsed = parse_glb(build_glb_bytes(sample))
    doc = parsed["json"]
    doc[section][0][key] = value
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    binary = parsed["bin"]
    payload = (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(text) + len(binary), len(text), b"JSON")
               + text + struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    with pytest.raises(ValueError):
        parse_glb(payload)


def test_studio_obj_archive_reproducible_and_self_contained(tree):
    first = _build_obj_zip(tree)
    assert first == _build_obj_zip(tree)
    with zipfile.ZipFile(io.BytesIO(first)) as z:
        assert z.testzip() is None
        assert z.namelist() == ["bonsai-pine.obj", "bonsai-pine.mtl"]
        assert all(info.date_time == (2000, 1, 1, 0, 0, 0) for info in z.infolist())
        obj, mtl = build_obj_mtl(tree, "bonsai-pine.mtl")
        assert z.read("bonsai-pine.obj") == obj.encode()
        assert z.read("bonsai-pine.mtl") == mtl.encode()


def test_obj_rejects_existing_companion_and_preserves_both_files(tmp_path, sample):
    obj = tmp_path / "oak.obj"
    mtl = tmp_path / "oak.mtl"
    mtl.write_bytes(b"previous")
    with pytest.raises(FileExistsError):
        export_obj(sample, obj)
    assert not obj.exists() and mtl.read_bytes() == b"previous"
    obj.write_bytes(b"previous obj")
    with pytest.raises(ValueError):
        export_obj(sample, mtl, overwrite=True)
    assert mtl.read_bytes() == b"previous"
    export_obj(sample, obj, overwrite=True)
    assert (obj.read_bytes(), mtl.read_bytes()) == tuple(s.encode() for s in build_obj_mtl(sample, mtl.name))


def test_glb_rejects_overwrite_and_leaves_bad_input_untouched(sample, tmp_path):
    path = tmp_path / "tree.glb"
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        export_glb(sample, path)
    with pytest.raises(ValueError):
        export_glb(sample, path, overwrite="false")
    sample.primitives["bark"].indices[0, 1] = -1
    with pytest.raises(ValueError):
        export_glb(sample, path, overwrite=True)
    assert path.read_bytes() == b"original"


def test_symlink_and_directory_targets_are_preserved(tmp_path, sample):
    folder = tmp_path / "tree.glb"
    folder.mkdir()
    with pytest.raises(ValueError):
        export_glb(sample, folder, overwrite=True)
    companion = tmp_path / "tree.mtl"
    try:
        companion.symlink_to(tmp_path / "missing.mtl")
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(ValueError, match="symlink"):
        export_obj(sample, tmp_path / "tree.obj", overwrite=True)
    assert companion.is_symlink() and not (tmp_path / "tree.obj").exists()


@pytest.mark.parametrize("old_mtl", [True, False])
def test_second_publish_failure_rolls_back_the_pair(tmp_path, sample, monkeypatch, old_mtl):
    obj, mtl = tmp_path / "tree.obj", tmp_path / "tree.mtl"
    obj.write_bytes(b"old obj")
    if old_mtl:
        mtl.write_bytes(b"old mtl")
    real_replace = os.replace

    def fail_obj(source, destination):
        if destination == obj:
            raise OSError("simulated write failure")
        real_replace(source, destination)

    monkeypatch.setattr(_output.os, "replace", fail_obj)
    with pytest.raises(OSError, match="simulated"):
        export_obj(sample, obj, overwrite=True)
    assert obj.read_bytes() == b"old obj"
    if old_mtl:
        assert mtl.read_bytes() == b"old mtl"
    else:
        assert not mtl.exists()
    assert not list(tmp_path.glob(".floramesh-*"))


def test_publication_race_does_not_clobber_new_file(tmp_path, sample, monkeypatch):
    obj = tmp_path / "tree.obj"
    original = os.link

    def race(source, target):
        if target == obj:
            target.write_bytes(b"other process")
        return original(source, target)

    monkeypatch.setattr(_output.os, "link", race)
    with pytest.raises(FileExistsError):
        export_obj(sample, obj)
    assert obj.read_bytes() == b"other process"
    assert not obj.with_suffix(".mtl").exists()


def test_exclusive_fallback_without_hard_links(tmp_path, sample, monkeypatch):
    def unsupported(*args):
        raise OSError(errno.ENOTSUP, "hard links unsupported")

    monkeypatch.setattr(_output.os, "link", unsupported)
    path = export_glb(sample, tmp_path / "tree.glb")
    assert path.read_bytes() == build_glb_bytes(sample)


@pytest.mark.parametrize("suffix", ["obj", "glb"])
def test_cli_infers_suffix_and_report_replays(tmp_path, capsys, suffix):
    out = tmp_path / "test space" / ("さくら 春." + suffix)
    args = ["export", "--preset", "sakura-cherry", "--depth", "2", "--no-plinth", "--wind", "-0.3",
            "-o", str(out), "--json"]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["format"] == suffix
    assert report["units"] == "metre" and report["up_axis"] == "Y"
    assert report["parameters"]["seed"] == 104 and None not in report["parameters"].values()
    regenerated = generate_flora(FloraParams(**report["parameters"]))
    assert list(regenerated.stats.bounds_min) == report["bounds_min_m"]
    assert list(regenerated.stats.bounds_max) == report["bounds_max_m"]
    if suffix == "glb":
        assert build_glb_bytes(regenerated) == out.read_bytes()
    else:
        assert build_obj_mtl(regenerated, "さくら 春.mtl")[0].encode() == out.read_bytes()
    for entry in report["files"]:
        data = (out.parent / entry["name"]).read_bytes()
        assert len(data) == entry["bytes"]
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
    assert main(args) == 2
    assert "--overwrite" in capsys.readouterr().err
    assert main([*args, "--overwrite"]) == 0
    assert json.loads(capsys.readouterr().out) == report


@pytest.mark.parametrize("options", [
    ["--format", "glb"], ["--depth", "6"], ["--spread", "nan"], ["--wind", "inf"], ["--seed", "-2"],
])
def test_cli_rejects_bad_requests_without_writes(tmp_path, capsys, options):
    path = tmp_path / "oak.obj"
    assert main(["export", "-o", str(path), *options]) == 2
    captured = capsys.readouterr()
    assert not captured.out and "floramesh:" in captured.err and "Traceback" not in captured.err
    assert not list(tmp_path.iterdir())


def test_staging_failure_leaves_existing_pair_untouched(tmp_path, sample, monkeypatch):
    obj, mtl = tmp_path / "tree.obj", tmp_path / "tree.mtl"
    obj.write_bytes(b"old obj")
    mtl.write_bytes(b"old mtl")

    def fail_sync(_fd):
        raise OSError("simulated disk error")

    monkeypatch.setattr(_output.os, "fsync", fail_sync)
    with pytest.raises(OSError, match="simulated disk error"):
        export_obj(sample, obj, overwrite=True)
    assert obj.read_bytes() == b"old obj" and mtl.read_bytes() == b"old mtl"
    assert not list(tmp_path.glob(".floramesh-*"))


def test_recovery_failure_preserves_backups(tmp_path, sample, monkeypatch):
    obj, mtl = tmp_path / "tree.obj", tmp_path / "tree.mtl"
    obj.write_bytes(b"old obj")
    mtl.write_bytes(b"old mtl")
    real_replace = os.replace

    def deny_recovery(source, target):
        if target == obj or source.name.startswith("old-"):
            raise OSError("simulated second failure")
        real_replace(source, target)

    monkeypatch.setattr(_output.os, "replace", deny_recovery)
    with pytest.raises(OSError, match="Recovery files retained") as exc:
        export_obj(sample, obj, overwrite=True)
    (backup,) = tmp_path.glob(".floramesh-*")
    assert str(backup) in str(exc.value)
    assert (backup / "old-0").read_bytes() == b"old mtl"
    assert (backup / "old-1").read_bytes() == b"old obj"


def test_studio_sliders_can_represent_exact_preset_defaults():
    from decimal import Decimal
    from html.parser import HTMLParser

    from floramesh.studio import _preset_payload, build_studio_html

    controls = {}

    class Inputs(HTMLParser):
        def handle_starttag(self, tag, attrs):
            fields = dict(attrs)
            if tag == "input" and fields.get("type") == "range":
                controls[fields["id"]] = fields

    Inputs().feed(build_studio_html())
    for name, key in [("spread", "crown_spread"), ("foliage", "foliage_density"), ("wind", "wind_lean"),
                      ("depth", "branch_depth"), ("azimuth", "camera_azimuth")]:
        lo, hi, step = (Decimal(controls[name][field]) for field in ("min", "max", "step"))
        for preset in _preset_payload():
            value = Decimal(str(preset[key]))
            assert lo <= value <= hi and (value - lo) % step == 0


def test_studio_settings_reject_non_finite_values_and_support_no_plinth():
    from floramesh.studio import _parse_params

    params, _, _ = _parse_params({"preset": ["bonsai-pine"], "plinth": ["0"]})
    assert not params.include_plinth
    assert "plinth" not in generate_flora(params).primitives
    for query in ({"plinth": ["wrong"]}, {"wind": ["NaN"]}, {"spread": ["inf"]}, {"depth": ["7"]}):
        with pytest.raises(ValueError):
            _parse_params(query)


def test_studio_rejects_bad_generated_output_before_starting_download(sample, monkeypatch):
    from contextlib import closing
    from http.client import HTTPConnection
    from threading import Thread

    from floramesh import studio

    sample.primitives["bark"].indices[0, 0] = -1
    monkeypatch.setattr(studio, "generate_flora", lambda params: sample)
    with studio.create_studio_server(port=0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for path in ("/api/export.glb", "/api/export.zip"):
                with closing(HTTPConnection(*server.server_address, timeout=5)) as client:
                    client.request("GET", path)
                    with client.getresponse() as response:
                        assert response.status == 400
                        assert response.headers["Content-Disposition"] is None
                        assert "indices" in json.load(response)["error"]
        finally:
            server.shutdown()
            thread.join()
