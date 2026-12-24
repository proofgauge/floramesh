"""Binary glTF 2.0 (.glb) and Wavefront (.obj + .mtl) exporters for floramesh."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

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

    for mat_name, bucket in flora.primitives.items():
        if bucket.vertex_count == 0 or bucket.triangle_count == 0:
            continue

        spec = flora.materials[mat_name]
        mat_idx = len(materials_gltf)
        materials_gltf.append(
            {
                "name": spec.name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": round(spec.metallic, 4),
                    "roughnessFactor": round(spec.roughness, 4),
                },
                "doubleSided": bool(spec.double_sided),
            }
        )

        pos = np.ascontiguousarray(bucket.positions, dtype=np.float32)
        nrm = np.ascontiguousarray(bucket.normals, dtype=np.float32)
        col = np.ascontiguousarray(_srgb_to_linear(bucket.colors), dtype=np.float32)
        idx = np.ascontiguousarray(bucket.indices.reshape(-1), dtype=np.uint32)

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

    json_bytes = _pad4(json.dumps(gltf_doc, separators=(",", ":")).encode("utf-8"), b" ")
    bin_bytes = _pad4(bin_blob, b"\x00")

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = struct.pack("<4sII", GLB_MAGIC, GLB_VERSION, total_length)
    json_chunk = struct.pack("<II", len(json_bytes), CHUNK_JSON) + json_bytes
    bin_chunk = struct.pack("<II", len(bin_bytes), CHUNK_BIN) + bin_bytes
    return header + json_chunk + bin_chunk


def parse_glb(data: bytes) -> dict[str, Any]:
    """Parse and validate a binary glTF 2.0 (.glb) buffer, returning header, json, and bin length."""
    if len(data) < 20:
        raise ValueError("GLB payload too short")
    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"Invalid GLB magic: {magic!r}")
    if version != GLB_VERSION:
        raise ValueError(f"Unsupported GLB version: {version}")
    if total_len != len(data):
        raise ValueError(f"GLB length mismatch: header={total_len}, actual={len(data)}")

    offset = 12
    json_len, json_type = struct.unpack_from("<II", data, offset)
    offset += 8
    if json_type != CHUNK_JSON:
        raise ValueError("First GLB chunk is not JSON")
    if json_len % 4 != 0:
        raise ValueError("JSON chunk length is not 4-byte aligned")
    gltf_json = json.loads(data[offset : offset + json_len].decode("utf-8"))
    offset += json_len

    bin_len, bin_type = struct.unpack_from("<II", data, offset)
    offset += 8
    if bin_type != CHUNK_BIN:
        raise ValueError("Second GLB chunk is not BIN")
    if bin_len % 4 != 0:
        raise ValueError("BIN chunk length is not 4-byte aligned")
    bin_data = data[offset : offset + bin_len]

    return {
        "version": version,
        "total_length": total_len,
        "json": gltf_json,
        "bin_length": len(bin_data),
        "bin": bin_data,
    }


def export_glb(flora: FloraMesh, path: str | Path) -> Path:
    """Write a FloraMesh to a binary glTF 2.0 (.glb) file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(build_glb_bytes(flora))
    return out


def build_obj_mtl(flora: FloraMesh, mtl_filename: str = "flora.mtl") -> tuple[str, str]:
    """Serialize a FloraMesh into Wavefront .obj (with vertex colors) and companion .mtl text."""
    obj_lines: list[str] = [
        f"# floramesh 1.0.0 - {flora.preset.display_name} ({flora.preset.scientific_name})",
        f"# species={flora.preset.name} seed={flora.seed} verts={flora.stats.vertex_count} tris={flora.stats.triangle_count}",
        f"mtllib {mtl_filename}",
        f"o {flora.preset.name}",
    ]
    mtl_lines: list[str] = [
        f"# floramesh 1.0.0 materials for {flora.preset.name}",
    ]

    v_offset = 1
    for mat_name, bucket in flora.primitives.items():
        if bucket.vertex_count == 0 or bucket.triangle_count == 0:
            continue
        spec = flora.materials[mat_name]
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

        pos = bucket.positions
        col = bucket.colors
        nrm = bucket.normals
        for i in range(bucket.vertex_count):
            px, py, pz = pos[i]
            cr, cg, cb = col[i]
            obj_lines.append(f"v {px:.5f} {py:.5f} {pz:.5f} {cr:.4f} {cg:.4f} {cb:.4f}")
        for i in range(bucket.vertex_count):
            nx, ny, nz = nrm[i]
            obj_lines.append(f"vn {nx:.5f} {ny:.5f} {nz:.5f}")
        for a, b_idx, c in bucket.indices:
            ia = int(a) + v_offset
            ib = int(b_idx) + v_offset
            ic = int(c) + v_offset
            obj_lines.append(f"f {ia}//{ia} {ib}//{ib} {ic}//{ic}")

        v_offset += bucket.vertex_count

    return "\n".join(obj_lines) + "\n", "\n".join(mtl_lines) + "\n"


def export_obj(flora: FloraMesh, path: str | Path) -> tuple[Path, Path]:
    """Write Wavefront .obj and companion .mtl files."""
    obj_path = Path(path)
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = obj_path.with_suffix(".mtl")
    obj_text, mtl_text = build_obj_mtl(flora, mtl_filename=mtl_path.name)
    obj_path.write_text(obj_text, encoding="utf-8")
    mtl_path.write_text(mtl_text, encoding="utf-8")
    return obj_path, mtl_path
