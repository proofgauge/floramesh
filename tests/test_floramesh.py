"""Comprehensive test suite for floramesh."""

from __future__ import annotations

import json
import threading
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from floramesh import (
    PRESETS,
    FloraParams,
    build_glb_bytes,
    export_glb,
    export_obj,
    generate_flora,
    get_preset,
    list_presets,
    parse_glb,
    pipe_model_child_radii,
    render_flora,
    render_proof_sheet,
)
from floramesh.cli import main as cli_main
from floramesh.studio import create_studio_server


def test_presets_table_complete() -> None:
    presets = list_presets()
    assert len(presets) == 6
    expected = {
        "sakura-cherry",
        "ancient-oak",
        "alpine-spruce",
        "bonsai-pine",
        "tropical-palm",
        "autumn-maple",
    }
    assert set(PRESETS.keys()) == expected
    assert get_preset("SAKURA-CHERRY").name == "sakura-cherry"
    with pytest.raises(KeyError):
        get_preset("unknown-species")


def test_pipe_model_area_conservation() -> None:
    parent_r = 0.42
    children = pipe_model_child_radii(parent_r, [1.4, 0.9, 0.7])
    assert len(children) == 3
    assert np.all(children > 0.0)
    assert np.all(children < parent_r)
    assert abs(float(np.sum(children**2)) - parent_r**2) < 1e-12

    with pytest.raises(ValueError):
        pipe_model_child_radii(0.0, [1.0, 1.0])
    with pytest.raises(ValueError):
        pipe_model_child_radii(0.5, [])


@pytest.mark.parametrize("preset_name", list(PRESETS.keys()))
def test_all_species_generate_valid_meshes(preset_name: str) -> None:
    flora = generate_flora(FloraParams(preset=preset_name))
    assert flora.stats.vertex_count > 300
    assert flora.stats.triangle_count > 400
    assert flora.stats.branch_count >= 1
    assert flora.stats.height_m > 1.5
    assert flora.stats.pipe_model_max_error < 1e-9
    assert len(flora.pipe_splits) >= 1

    assert "bark" in flora.primitives
    assert "foliage" in flora.primitives
    assert "plinth" in flora.primitives

    for prim in flora.primitives.values():
        assert np.all(np.isfinite(prim.positions))
        assert np.all(np.isfinite(prim.normals))
        assert np.all((prim.colors >= 0.0) & (prim.colors <= 1.0))
        norms = np.linalg.norm(prim.normals, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-3)
        assert int(np.max(prim.indices)) < prim.vertex_count
        assert int(np.min(prim.indices)) >= 0


def test_deterministic_seed_and_variation() -> None:
    a = generate_flora(FloraParams(preset="sakura-cherry", seed=777))
    b = generate_flora(FloraParams(preset="sakura-cherry", seed=777))
    c = generate_flora(FloraParams(preset="sakura-cherry", seed=778))

    assert build_glb_bytes(a) == build_glb_bytes(b)
    assert build_glb_bytes(a) != build_glb_bytes(c)


def test_include_plinth_toggle() -> None:
    flora = generate_flora(FloraParams(preset="ancient-oak", include_plinth=False))
    assert "plinth" not in flora.primitives
    assert "bark" in flora.primitives
    assert "foliage" in flora.primitives


@pytest.mark.parametrize("preset_name", ["sakura-cherry", "alpine-spruce", "tropical-palm"])
def test_glb_binary_schema_roundtrip(preset_name: str, tmp_path: Path) -> None:
    flora = generate_flora(FloraParams(preset=preset_name))
    out = export_glb(flora, tmp_path / f"{preset_name}.glb")
    raw = out.read_bytes()

    parsed = parse_glb(raw)
    assert parsed["version"] == 2
    assert parsed["total_length"] == len(raw)

    doc = parsed["json"]
    assert doc["asset"]["version"] == "2.0"
    assert doc["asset"]["extras"]["species"] == preset_name
    assert len(doc["meshes"]) == 1
    prims = doc["meshes"][0]["primitives"]
    assert len(prims) == len(flora.primitives)

    for p in prims:
        attrs = p["attributes"]
        assert "POSITION" in attrs
        assert "NORMAL" in attrs
        assert "COLOR_0" in attrs
        pos_acc = doc["accessors"][attrs["POSITION"]]
        assert pos_acc["type"] == "VEC3"
        assert pos_acc["componentType"] == 5126
        assert len(pos_acc["min"]) == 3
        assert len(pos_acc["max"]) == 3
        idx_acc = doc["accessors"][p["indices"]]
        assert idx_acc["type"] == "SCALAR"
        assert idx_acc["count"] % 3 == 0

    for bv in doc["bufferViews"]:
        assert bv["byteOffset"] + bv["byteLength"] <= parsed["bin_length"]


def test_obj_mtl_export(tmp_path: Path) -> None:
    flora = generate_flora(FloraParams(preset="bonsai-pine"))
    obj_p, mtl_p = export_obj(flora, tmp_path / "bonsai.obj")
    assert obj_p.exists()
    assert mtl_p.exists()

    obj_txt = obj_p.read_text(encoding="utf-8")
    mtl_txt = mtl_p.read_text(encoding="utf-8")
    assert "mtllib bonsai.mtl" in obj_txt
    assert "usemtl bark" in obj_txt
    assert "usemtl foliage" in obj_txt
    assert "\nv " in obj_txt
    assert "\nvn " in obj_txt
    assert "\nf " in obj_txt
    assert "newmtl bark" in mtl_txt
    assert "newmtl foliage" in mtl_txt
    assert "Kd " in mtl_txt


def test_renderer_and_proof_sheet(tmp_path: Path) -> None:
    flora = generate_flora(FloraParams(preset="autumn-maple"))
    img = render_flora(flora, width=320, height=240, supersample=1)
    assert img.size == (320, 240)
    arr = np.asarray(img)
    assert arr.std() > 15.0

    sheet_path = tmp_path / "sheet.png"
    sheet = render_proof_sheet(sheet_path, panel_width=240, panel_height=180, supersample=1)
    assert sheet_path.exists()
    assert sheet.width > 700
    assert sheet.height > 400


def test_cli_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["list"]) == 0
    out = capsys.readouterr().out
    assert "sakura-cherry" in out
    assert "tropical-palm" in out

    glb_out = tmp_path / "tree.glb"
    assert cli_main(["export", "--preset", "sakura-cherry", "--format", "glb", "-o", str(glb_out)]) == 0
    assert glb_out.exists()
    assert parse_glb(glb_out.read_bytes())["version"] == 2

    obj_out = tmp_path / "tree.obj"
    assert cli_main(["export", "--preset", "ancient-oak", "--format", "obj", "-o", str(obj_out)]) == 0
    assert obj_out.exists()
    assert obj_out.with_suffix(".mtl").exists()

    png_out = tmp_path / "tree.png"
    assert cli_main(["render", "--preset", "bonsai-pine", "--width", "240", "--height", "180", "-o", str(png_out)]) == 0
    assert png_out.exists()


def test_studio_http_endpoints() -> None:
    server = create_studio_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/") as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "floramesh Studio" in html

        with urllib.request.urlopen(f"{base}/api/presets") as r:
            presets = json.loads(r.read().decode("utf-8"))
            assert len(presets) == 6

        with urllib.request.urlopen(f"{base}/api/stats?preset=sakura-cherry&seed=104") as r:
            stats = json.loads(r.read().decode("utf-8"))
            assert stats["preset"] == "sakura-cherry"
            assert stats["triangle_count"] > 400

        with urllib.request.urlopen(f"{base}/api/export.glb?preset=tropical-palm") as r:
            glb = r.read()
            assert parse_glb(glb)["version"] == 2

        with urllib.request.urlopen(f"{base}/api/export.zip?preset=bonsai-pine") as r:
            zdata = r.read()
            with zipfile.ZipFile(BytesIO(zdata)) as zf:
                names = set(zf.namelist())
                assert "bonsai-pine.obj" in names
                assert "bonsai-pine.mtl" in names

        with urllib.request.urlopen(f"{base}/api/render.png?preset=alpine-spruce") as r:
            png = r.read()
            assert png[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        server.shutdown()
        server.server_close()
