"""Dark-mode local interactive 3D botanical studio web UI (stdlib HTTP server)."""

from __future__ import annotations

import io
import json
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .exporter import build_glb_bytes, build_obj_mtl
from .generator import FloraMesh, FloraParams, generate_flora
from .presets import list_presets
from .renderer import render_flora


def _parse_params(qs: dict[str, list[str]]) -> tuple[FloraParams, float, float]:
    def _get_str(key: str, default: str) -> str:
        vals = qs.get(key)
        return vals[0] if vals and vals[0] != "" else default

    def _get_int(key: str) -> int | None:
        vals = qs.get(key)
        if not vals or vals[0] == "":
            return None
        return int(vals[0])

    def _get_float(key: str) -> float | None:
        vals = qs.get(key)
        if not vals or vals[0] == "":
            return None
        return float(vals[0])

    preset = _get_str("preset", "sakura-cherry")
    params = FloraParams(
        preset=preset,
        seed=_get_int("seed"),
        branch_depth=_get_int("depth"),
        crown_spread=_get_float("spread"),
        foliage_density=_get_float("foliage"),
        wind_lean=_get_float("wind"),
    )
    az = _get_float("azimuth")
    el = _get_float("elevation")
    return params, (34.0 if az is None else az), (18.0 if el is None else el)


def _preset_payload() -> list[dict[str, Any]]:
    return [
        {
            "name": p.name,
            "display_name": p.display_name,
            "scientific_name": p.scientific_name,
            "description": p.description,
            "default_seed": p.default_seed,
            "branch_depth": p.branch_depth,
            "crown_spread": p.crown_spread,
            "foliage_density": p.foliage_density,
            "wind_lean": p.wind_lean,
            "camera_azimuth": p.camera_azimuth,
            "camera_elevation": p.camera_elevation,
        }
        for p in list_presets()
    ]


_STUDIO_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>floramesh Studio — Procedural 3D Botanical Generator</title>
<style>
  :root {
    --bg: #0c1017;
    --panel: #141a24;
    --border: #253044;
    --text: #e8eef7;
    --muted: #8fa3bf;
    --accent: #4ade80;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif;
    background: var(--bg); color: var(--text);
    display: grid; grid-template-columns: 330px 1fr; min-height: 100vh;
  }
  aside {
    background: var(--panel); border-right: 1px solid var(--border);
    padding: 20px; display: flex; flex-direction: column; gap: 14px;
  }
  h1 { margin: 0; font-size: 1.25rem; letter-spacing: -0.01em; }
  .badge { font-size: 0.72rem; color: var(--accent); font-weight: 600; }
  label { display: flex; flex-direction: column; gap: 5px; font-size: 0.84rem; color: var(--muted); }
  .row { display: flex; justify-content: space-between; align-items: center; color: var(--text); }
  select, input[type="number"] {
    background: #0d121a; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 7px 9px; font-size: 0.9rem;
  }
  input[type="range"] { width: 100%; accent-color: var(--accent); }
  .btns { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 6px; }
  button, a.btn {
    display: inline-flex; justify-content: center; align-items: center;
    padding: 9px 12px; border-radius: 7px; border: 1px solid var(--border);
    background: #1b2433; color: var(--text); text-decoration: none;
    font-size: 0.84rem; font-weight: 600; cursor: pointer;
  }
  button.primary, a.btn.primary { background: #1e4630; border-color: #2f7a4f; color: #c7f9d9; }
  button:hover, a.btn:hover { filter: brightness(1.15); }
  main {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    padding: 24px; gap: 16px;
  }
  #preview {
    max-width: 100%; max-height: 76vh; border-radius: 12px;
    border: 1px solid var(--border); box-shadow: 0 18px 50px rgba(0,0,0,0.55);
  }
  .meta {
    display: flex; gap: 18px; flex-wrap: wrap; font-size: 0.85rem; color: var(--muted);
    background: var(--panel); padding: 10px 16px; border-radius: 9px; border: 1px solid var(--border);
  }
  .meta strong { color: var(--text); }
</style>
</head>
<body>
<aside>
  <div>
    <h1>floramesh Studio</h1>
    <div class="badge">MIT Commercial-Use 3D Botanical Generator</div>
  </div>
  <label>
    Species Preset
    <select id="preset"></select>
  </label>
  <label>
    <span class="row"><span>Seed</span><button type="button" id="randBtn" style="padding:3px 8px;font-size:0.75rem;">Randomize</button></span>
    <input type="number" id="seed" value="104" />
  </label>
  <label>
    <span class="row"><span>Branch Depth</span><span id="depthVal">4</span></span>
    <input type="range" id="depth" min="2" max="5" step="1" value="4" />
  </label>
  <label>
    <span class="row"><span>Crown Spread</span><span id="spreadVal">1.24</span></span>
    <input type="range" id="spread" min="0.55" max="1.65" step="0.05" value="1.24" />
  </label>
  <label>
    <span class="row"><span>Foliage Density</span><span id="foliageVal">1.15</span></span>
    <input type="range" id="foliage" min="0.40" max="1.80" step="0.05" value="1.15" />
  </label>
  <label>
    <span class="row"><span>Wind Lean</span><span id="windVal">0.08</span></span>
    <input type="range" id="wind" min="-0.60" max="0.60" step="0.04" value="0.08" />
  </label>
  <label>
    <span class="row"><span>Turntable Angle</span><span id="azVal">34°</span></span>
    <input type="range" id="azimuth" min="0" max="360" step="6" value="34" />
  </label>
  <div class="btns">
    <a class="btn primary" id="dlGlb" download>Download .glb</a>
    <a class="btn" id="dlObj" download>Download .obj</a>
    <a class="btn" id="dlPng" download>Download .png</a>
    <button type="button" id="resetBtn">Reset Preset</button>
  </div>
</aside>
<main>
  <img id="preview" alt="3D Botanical Preview" />
  <div class="meta" id="stats">Loading botanical mesh...</div>
</main>
<script>
const PRESETS = __PRESETS_JSON__;
const els = {
  preset: document.getElementById("preset"),
  seed: document.getElementById("seed"),
  depth: document.getElementById("depth"),
  spread: document.getElementById("spread"),
  foliage: document.getElementById("foliage"),
  wind: document.getElementById("wind"),
  azimuth: document.getElementById("azimuth"),
  preview: document.getElementById("preview"),
  stats: document.getElementById("stats"),
  dlGlb: document.getElementById("dlGlb"),
  dlObj: document.getElementById("dlObj"),
  dlPng: document.getElementById("dlPng"),
};

for (const p of PRESETS) {
  const opt = document.createElement("option");
  opt.value = p.name;
  opt.textContent = p.display_name + " (" + p.scientific_name + ")";
  els.preset.appendChild(opt);
}

function applyPresetDefaults(name) {
  const p = PRESETS.find(function(x) { return x.name === name; }) || PRESETS[0];
  els.seed.value = p.default_seed;
  els.depth.value = p.branch_depth;
  els.spread.value = p.crown_spread;
  els.foliage.value = p.foliage_density;
  els.wind.value = p.wind_lean;
  els.azimuth.value = p.camera_azimuth;
}

function queryStr() {
  return new URLSearchParams({
    preset: els.preset.value,
    seed: els.seed.value,
    depth: els.depth.value,
    spread: els.spread.value,
    foliage: els.foliage.value,
    wind: els.wind.value,
    azimuth: els.azimuth.value,
  }).toString();
}

let timer = null;
function refresh() {
  document.getElementById("depthVal").textContent = els.depth.value;
  document.getElementById("spreadVal").textContent = Number(els.spread.value).toFixed(2);
  document.getElementById("foliageVal").textContent = Number(els.foliage.value).toFixed(2);
  document.getElementById("windVal").textContent = Number(els.wind.value).toFixed(2);
  document.getElementById("azVal").textContent = els.azimuth.value + "°";

  const q = queryStr();
  const slug = els.preset.value;
  els.dlGlb.href = "/api/export.glb?" + q;
  els.dlGlb.download = slug + ".glb";
  els.dlObj.href = "/api/export.zip?" + q;
  els.dlObj.download = slug + "-obj.zip";
  els.dlPng.href = "/api/render.png?" + q;
  els.dlPng.download = slug + ".png";

  clearTimeout(timer);
  timer = setTimeout(async function() {
    els.preview.src = "/api/render.png?" + q + "&_=" + Date.now();
    const res = await fetch("/api/stats?" + q);
    if (res.ok) {
      const s = await res.json();
      els.stats.innerHTML =
        "<span><strong>" + s.display_name + "</strong></span>" +
        "<span>Verts: <strong>" + s.vertex_count.toLocaleString() + "</strong></span>" +
        "<span>Tris: <strong>" + s.triangle_count.toLocaleString() + "</strong></span>" +
        "<span>Branches: <strong>" + s.branch_count + "</strong></span>" +
        "<span>Height: <strong>" + s.height_m + " m</strong></span>";
    }
  }, 120);
}

els.preset.addEventListener("change", function() { applyPresetDefaults(els.preset.value); refresh(); });
for (const k of ["seed", "depth", "spread", "foliage", "wind", "azimuth"]) {
  els[k].addEventListener("input", refresh);
}
document.getElementById("randBtn").addEventListener("click", function() {
  els.seed.value = Math.floor(Math.random() * 99999) + 1;
  refresh();
});
document.getElementById("resetBtn").addEventListener("click", function() {
  applyPresetDefaults(els.preset.value);
  refresh();
});

applyPresetDefaults(PRESETS[0].name);
refresh();
</script>
</body>
</html>
"""


def build_studio_html() -> str:
    """Return the complete HTML document for floramesh studio."""
    return _STUDIO_HTML_TEMPLATE.replace("__PRESETS_JSON__", json.dumps(_preset_payload()))


def _build_obj_zip(flora: FloraMesh) -> bytes:
    mtl_name = f"{flora.preset.name}.mtl"
    obj_text, mtl_text = build_obj_mtl(flora, mtl_filename=mtl_name)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{flora.preset.name}.obj", obj_text)
        zf.writestr(mtl_name, mtl_text)
    return buf.getvalue()


class StudioHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the floramesh studio UI and asset export endpoints."""

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send_bytes(
        self,
        payload: bytes,
        content_type: str,
        *,
        status: int = HTTPStatus.OK,
        filename: str | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)

        if parsed.path in ("/", "/index.html"):
            self._send_bytes(build_studio_html().encode("utf-8"), "text/html; charset=utf-8")
            return

        if parsed.path == "/api/presets":
            body = json.dumps(_preset_payload()).encode("utf-8")
            self._send_bytes(body, "application/json; charset=utf-8")
            return

        try:
            params, az, el = _parse_params(qs)
            flora = generate_flora(params)
        except Exception as exc:  # noqa: BLE001
            self._send_bytes(
                json.dumps({"error": str(exc)}).encode("utf-8"),
                "application/json; charset=utf-8",
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        if parsed.path == "/api/stats":
            body = json.dumps(
                {
                    "preset": flora.preset.name,
                    "display_name": flora.preset.display_name,
                    "scientific_name": flora.preset.scientific_name,
                    "seed": flora.seed,
                    "vertex_count": flora.stats.vertex_count,
                    "triangle_count": flora.stats.triangle_count,
                    "branch_count": flora.stats.branch_count,
                    "foliage_clusters": flora.stats.foliage_clusters,
                    "height_m": flora.stats.height_m,
                    "canopy_radius_m": flora.stats.canopy_radius_m,
                    "pipe_model_max_error": flora.stats.pipe_model_max_error,
                }
            ).encode("utf-8")
            self._send_bytes(body, "application/json; charset=utf-8")
            return

        if parsed.path == "/api/render.png":
            img = render_flora(flora, width=820, height=580, azimuth=az, elevation=el, hud=True, supersample=1)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            self._send_bytes(buf.getvalue(), "image/png")
            return

        if parsed.path == "/api/export.glb":
            glb = build_glb_bytes(flora)
            self._send_bytes(glb, "model/gltf-binary", filename=f"{flora.preset.name}.glb")
            return

        if parsed.path == "/api/export.zip":
            zbytes = _build_obj_zip(flora)
            self._send_bytes(zbytes, "application/zip", filename=f"{flora.preset.name}-obj.zip")
            return

        self._send_bytes(b"Not found", "text/plain; charset=utf-8", status=HTTPStatus.NOT_FOUND)


def create_studio_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a local ThreadingHTTPServer for floramesh studio."""
    return ThreadingHTTPServer((host, port), StudioHandler)


def run_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Run the interactive floramesh studio web server."""
    server = create_studio_server(host=host, port=port)
    actual_port = server.server_address[1]
    print(f"floramesh studio running at http://{host}:{actual_port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
