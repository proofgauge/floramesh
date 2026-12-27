"""Optional independent reader checks. Install trimesh 4.12+ to enable."""

import numpy as np
import pytest

from floramesh import PRESETS, FloraParams, export_glb, export_obj, generate_flora

trimesh = pytest.importorskip("trimesh", minversion="4.12")


@pytest.mark.parametrize("name", [*PRESETS, "palm-detail", "no-plinth"])
def test_trimesh_loads_matching_geometry(tmp_path, name):
    if name == "palm-detail":
        cfg = FloraParams(preset="tropical-palm", palm_leaflet_detail=True, palm_crown_phyllotaxis=True)
    elif name == "no-plinth":
        cfg = FloraParams(preset="ancient-oak", seed=182, include_plinth=False)
    else:
        cfg = FloraParams(preset=name)
    tree = generate_flora(cfg)
    glb = export_glb(tree, tmp_path / f"{name}.glb")
    obj, _ = export_obj(tree, tmp_path / f"{name} tree.obj")
    for path in (glb, obj):
        scene = trimesh.load_scene(path, process=False)
        parts = list(scene.geometry.values())
        assert sum(len(p.vertices) for p in parts) == tree.stats.vertex_count
        assert sum(len(p.faces) for p in parts) == tree.stats.triangle_count
        np.testing.assert_allclose(scene.bounds, [tree.stats.bounds_min, tree.stats.bounds_max], atol=1e-6, rtol=0)
