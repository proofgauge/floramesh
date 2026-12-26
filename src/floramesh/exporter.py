"""Binary glTF 2.0 (.glb) and Wavefront (.obj + .mtl) exporters for floramesh."""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ._mesh_export import checked_primitives
from ._output import check_target, write_outputs
from .generator import FloraMesh

GLB_MAGIC = b"glTF"
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942


def _pad4(data: bytes, pad_byte: bytes) -> bytes:
    rem = len(data) % 4
    if rem == 0:
        return data
    return data + pad_byte * (4 - rem)


def _srgb_to_linear(colors: np.ndarray) -> np.ndarray:
    """Convert sRGB vertex colors in [0, 1] to linear RGB for glTF 2.0 COLOR_0."""
    c = np.clip(np.asarray(colors, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def build_glb_bytes(flora: FloraMesh) -> bytes:
    """Serialize a FloraMesh into a spec-compliant binary glTF 2.0 (.glb) payload."""
    bin_parts: list[bytes] = []
    bin_offset = 0
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    materials_gltf: list[dict[str, Any]] = []
    primitives_gltf: list[dict[str, Any]] = []

    def append_buffer(raw: bytes, target: int) -> int:
        nonlocal bin_offset
        aligned = _pad4(raw, b"\x00")
        bv_idx = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": bin_offset,
                "byteLength": len(raw),
                "target": target,
            }
        )
        bin_parts.append(aligned)
        bin_offset += len(aligned)
        return bv_idx

    for _, spec, bucket in checked_primitives(flora):
        mat_idx = len(materials_gltf)
        materials_gltf.append(
            {
                "name": spec.name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": round(float(spec.metallic), 4),
                    "roughnessFactor": round(float(spec.roughness), 4),
                },
                "doubleSided": bool(spec.double_sided),
            }
        )

        pos = bucket.positions
        nrm = bucket.normals
        col = np.ascontiguousarray(_srgb_to_linear(bucket.colors), dtype="<f4")
        idx = bucket.indices.reshape(-1)

        pos_bv = append_buffer(pos.tobytes(), 34962)
        nrm_bv = append_buffer(nrm.tobytes(), 34962)
        col_bv = append_buffer(col.tobytes(), 34962)
        idx_bv = append_buffer(idx.tobytes(), 34963)

        pos_acc = len(accessors)
        accessors.append(
            {
                "bufferView": pos_bv,
                "componentType": 5126,
                "count": int(pos.shape[0]),
                "type": "VEC3",
                "min": [float(v) for v in np.min(pos, axis=0)],
                "max": [float(v) for v in np.max(pos, axis=0)],
            }
        )

        nrm_acc = len(accessors)
        accessors.append(
            {
                "bufferView": nrm_bv,
                "componentType": 5126,
                "count": int(nrm.shape[0]),
                "type": "VEC3",
            }
        )

        col_acc = len(accessors)
        accessors.append(
            {
                "bufferView": col_bv,
                "componentType": 5126,
                "count": int(col.shape[0]),
                "type": "VEC3",
            }
        )

        idx_acc = len(accessors)
        accessors.append(
            {
                "bufferView": idx_bv,
                "componentType": 5125,
                "count": int(idx.shape[0]),
                "type": "SCALAR",
                "min": [int(np.min(idx))],
                "max": [int(np.max(idx))],
            }
        )

        primitives_gltf.append(
            {
                "attributes": {
                    "POSITION": pos_acc,
                    "NORMAL": nrm_acc,
                    "COLOR_0": col_acc,
                },
                "indices": idx_acc,
                "material": mat_idx,
                "mode": 4,
            }
        )

    bin_blob = b"".join(bin_parts)
    gltf_doc: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "floramesh 1.0.0 (MIT)",
            "extras": {
                "species": flora.preset.name,
                "scientificName": flora.preset.scientific_name,
                "seed": flora.seed,
                "heightMeters": flora.stats.height_m,
                "branchCount": flora.stats.branch_count,
            },
        },
        "scene": 0,
        "scenes": [{"name": flora.preset.name, "nodes": [0]}],
        "nodes": [{"name": flora.preset.display_name, "mesh": 0}],
        "meshes": [{"name": flora.preset.name, "primitives": primitives_gltf}],
        "materials": materials_gltf,
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_bytes = _pad4(json.dumps(gltf_doc, separators=(",", ":"), allow_nan=False).encode("utf-8"), b" ")
    bin_bytes = _pad4(bin_blob, b"\x00")

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    if total_length > 0xFFFFFFFF:
        raise ValueError("GLB payload exceeds the 32-bit length limit")
    header = struct.pack("<4sII", GLB_MAGIC, GLB_VERSION, total_length)
    json_chunk = struct.pack("<II", len(json_bytes), CHUNK_JSON) + json_bytes
    bin_chunk = struct.pack("<II", len(bin_bytes), CHUNK_BIN) + bin_bytes
    return header + json_chunk + bin_chunk


def _chunk(data: bytes, offset: int, kind: int) -> tuple[bytes, int]:
    name = "JSON" if kind == CHUNK_JSON else "BIN"
    if offset + 8 > len(data):
        raise ValueError(f"missing GLB {name} chunk header")
    size, actual_kind = struct.unpack_from("<II", data, offset)
    if actual_kind != kind:
        raise ValueError(f"expected GLB {name} chunk")
    if size == 0 or size % 4:
        raise ValueError(f"invalid or unaligned GLB {name} chunk length")
    start = offset + 8
    end = start + size
    if end > len(data):
        raise ValueError(f"truncated GLB {name} chunk")
    return data[start:end], end


def _number(record: dict, field: str, default=None) -> int:
    value = record.get(field, default)
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid GLB {field}")
    return value


def _check_layout(doc: dict, binary: bytes) -> None:
    """Validate the single-buffer, dense accessor layout used by floramesh."""
    asset = doc.get("asset")
    if not isinstance(asset, dict) or asset.get("version") != "2.0":
        raise ValueError("expected glTF asset version 2.0")
    buffers = doc.get("buffers")
    if not isinstance(buffers, list) or len(buffers) != 1 or not isinstance(buffers[0], dict) or "uri" in buffers[0]:
        raise ValueError("expected one embedded GLB buffer")
    size = _number(buffers[0], "byteLength")
    if not size or not 0 <= len(binary) - size <= 3 or any(binary[size:]):
        raise ValueError("BIN size or padding disagrees with buffer.byteLength")
    views = doc.get("bufferViews")
    accessors = doc.get("accessors")
    if not isinstance(views, list) or not views or not isinstance(accessors, list) or not accessors:
        raise ValueError("expected nonempty GLB bufferViews and accessors")
    for view in views:
        if not isinstance(view, dict) or _number(view, "buffer") != 0:
            raise ValueError("invalid GLB bufferView")
        length = _number(view, "byteLength")
        if not length or _number(view, "byteOffset", 0) + length > size:
            raise ValueError("GLB bufferView exceeds the buffer")
    components = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
    widths = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    for accessor in accessors:
        if not isinstance(accessor, dict) or "sparse" in accessor:
            raise ValueError("expected a dense GLB accessor")
        idx = _number(accessor, "bufferView")
        component = _number(accessor, "componentType")
        kind = accessor.get("type")
        if idx >= len(views) or component not in components or not isinstance(kind, str) or kind not in widths:
            raise ValueError("unsupported GLB accessor or missing bufferView")
        view = views[idx]
        count = _number(accessor, "count")
        start = _number(accessor, "byteOffset", 0)
        unit = components[component]
        element = widths[kind] * unit
        stride = _number(view, "byteStride", element)
        if (not count or stride < element or start % unit or stride % unit
                or (view.get("byteOffset", 0) + start) % unit
                or start + (count - 1) * stride + element > view["byteLength"]):
            raise ValueError("misaligned or out-of-bounds GLB accessor")


def _invalid_json_number(value: str):
    raise ValueError(f"invalid GLB JSON number {value}")


def parse_glb(data: bytes) -> dict[str, Any]:
    """Inspect a floramesh GLB container, chunk lengths, views and dense accessor ranges."""
    if len(data) < 12:
        raise ValueError("GLB payload too short")
    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"Invalid GLB magic: {magic!r}")
    if version != GLB_VERSION:
        raise ValueError(f"Unsupported GLB version: {version}")
    if total_len != len(data):
        raise ValueError(f"GLB length mismatch: header={total_len}, actual={len(data)}")
    raw_json, offset = _chunk(data, 12, CHUNK_JSON)
    binary, end = _chunk(data, offset, CHUNK_BIN)
    if end != total_len:
        raise ValueError("unexpected trailing bytes after GLB BIN chunk")
    doc = json.loads(raw_json.decode("utf-8"), parse_constant=_invalid_json_number)
    if not isinstance(doc, dict):
        raise ValueError("expected a GLB JSON object")
    _check_layout(doc, binary)
    return {
        "version": version,
        "total_length": total_len,
        "json": doc,
        "bin_length": len(binary),
        "bin": binary,
    }


def export_paths(path: str | Path, fmt: str | None = None, *, overwrite: bool = False) -> tuple[Path, ...]:
    """Resolve and preflight all companion files before generation or serialization."""
    out = Path(path)
    kind = out.suffix.lower()[1:]
    if kind not in ("glb", "obj") or (fmt is not None and kind != fmt):
        raise ValueError("use a .glb or .obj filename matching the selected format")
    paths = (out,) if kind == "glb" else (out, out.with_suffix(".mtl"))
    if kind == "obj":
        _mtl_basename(paths[1].name)
    for target in paths:
        check_target(target, overwrite=overwrite)
    return paths


def export_glb(flora: FloraMesh, path: str | Path, *, overwrite: bool = False) -> Path:
    """Write a checked GLB without replacing existing files unless explicitly requested."""
    (out,) = export_paths(path, "glb", overwrite=overwrite)
    write_outputs({out: build_glb_bytes(flora)}, overwrite=overwrite)
    return out


def _token(value: str, field: str) -> None:
    if not isinstance(value, str) or not value or not value.isprintable() or any(
        ch.isspace() or ch in "#\\/" for ch in value
    ):
        raise ValueError(f"{field} must be one printable token without spaces, # or path separators")


def _mtl_basename(name: str) -> None:
    if (not isinstance(name, str) or name != name.strip() or not name.isprintable()
            or any(ch in name for ch in "#:\\/") or not name.lower().endswith(".mtl")):
        raise ValueError("expected one printable companion .mtl basename")


def build_obj_mtl(flora: FloraMesh, mtl_filename: str = "flora.mtl") -> tuple[str, str]:
    """Serialize a FloraMesh into Wavefront .obj (with vertex colors) and companion .mtl text."""
    _mtl_basename(mtl_filename)
    _token(flora.preset.name, "species")
    if not flora.preset.display_name.isprintable() or not flora.preset.scientific_name.isprintable():
        raise ValueError("expected single-line species labels")
    primitives = list(checked_primitives(flora))
    vertices = sum(bucket.vertex_count for _, _, bucket in primitives)
    triangles = sum(bucket.triangle_count for _, _, bucket in primitives)
    obj_lines: list[str] = [
        f"# floramesh 1.0.0 - {flora.preset.display_name} ({flora.preset.scientific_name})",
        "# Units: metres (1 unit = 1 m). Right-handed, Y up.",
        "# Vertex extension: v x y z r g b (sRGB).",
        f"# species={flora.preset.name} seed={flora.seed} verts={vertices} tris={triangles}",
        f"mtllib {mtl_filename}",
        f"o {flora.preset.name}",
    ]
    mtl_lines: list[str] = [
        f"# floramesh 1.0.0 materials for {flora.preset.name}",
    ]

    v_offset = 1
    for mat_name, spec, bucket in primitives:
        _token(mat_name, "group")
        _token(spec.name, "material")
        r, g, b = spec.base_color
        ns = max(4.0, (1.0 - spec.roughness) * 96.0)
        mtl_lines.extend(
            [
                "",
                f"newmtl {spec.name}",
                f"Ka {r * 0.25:.4f} {g * 0.25:.4f} {b * 0.25:.4f}",
                f"Kd {r:.4f} {g:.4f} {b:.4f}",
                "Ks 0.0800 0.0800 0.0800",
                f"Ns {ns:.2f}",
                "d 1.0000",
                "illum 2",
            ]
        )

        obj_lines.append(f"g {mat_name}")
        obj_lines.append(f"usemtl {spec.name}")

        # Nine significant digits round-trip float32, including small details.
        for position, color in zip(bucket.positions, bucket.colors, strict=True):
            obj_lines.append("v " + " ".join(f"{v:.9g}" for v in (*position, *color)))
        for normal in bucket.normals:
            obj_lines.append("vn " + " ".join(f"{v:.9g}" for v in normal))
        for a, b_idx, c in bucket.indices:
            ia = int(a) + v_offset
            ib = int(b_idx) + v_offset
            ic = int(c) + v_offset
            obj_lines.append(f"f {ia}//{ia} {ib}//{ib} {ic}//{ic}")

        v_offset += bucket.vertex_count

    return "\n".join(obj_lines) + "\n", "\n".join(mtl_lines) + "\n"


def export_obj(flora: FloraMesh, path: str | Path, *, overwrite: bool = False) -> tuple[Path, Path]:
    """Stage both Wavefront files before publishing the MTL followed by the OBJ."""
    obj_path, mtl_path = export_paths(path, "obj", overwrite=overwrite)
    obj, mtl = build_obj_mtl(flora, mtl_filename=mtl_path.name)
    write_outputs({mtl_path: mtl.encode("utf-8"), obj_path: obj.encode("utf-8")}, overwrite=overwrite)
    return obj_path, mtl_path


def export_report(flora: FloraMesh, paths: tuple[Path, ...]) -> dict:
    """Reproducible export summary for CLI-generated meshes, excluding local paths and time."""
    from . import __version__

    params = {**asdict(flora.params), "seed": flora.seed}
    for name in ("branch_depth", "crown_spread", "foliage_density", "wind_lean"):
        if params[name] is None:
            params[name] = getattr(flora.preset, name)
    return {
        "floramesh_version": __version__,
        "numpy_version": np.__version__,
        "format": paths[0].suffix.lower()[1:],
        "units": "metre",
        "up_axis": "Y",
        "handedness": "right",
        "parameters": params,
        "bounds_min_m": flora.stats.bounds_min,
        "bounds_max_m": flora.stats.bounds_max,
        "vertex_count": flora.stats.vertex_count,
        "triangle_count": flora.stats.triangle_count,
        "materials": [flora.materials[name].name for name in flora.primitives],
        "files": [
            {"name": path.name, "bytes": path.stat().st_size, "sha256": _file_digest(path)} for path in paths
        ],
    }


def _file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
