"""Dark-mode local interactive 3D botanical studio web UI (stdlib HTTP server)."""

from __future__ import annotations

import contextlib
import io
import json
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from ._mesh_export import check_generation_settings
from .exporter import build_glb_bytes, build_obj_mtl
from .generator import FloraMesh, FloraParams, generate_flora
from .presets import get_preset, list_presets
from .renderer import _camera_angles, render_flora

_PREVIEW_SIZES = {
    "landscape": (820, 580),
    "portrait": (580, 820),
    "square": (720, 720),
}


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
    plinth = _get_str("plinth", "1")
    if plinth not in ("0", "1"):
        raise ValueError("plinth must be 0 or 1")
    params = FloraParams(
        include_plinth=plinth == "1",
        preset=preset,
        seed=_get_int("seed"),
        branch_depth=_get_int("depth"),
        crown_spread=_get_float("spread"),
        foliage_density=_get_float("foliage"),
        wind_lean=_get_float("wind"),
    )
    check_generation_settings(params)
    az, el = _camera_angles(
        get_preset(preset), _get_float("azimuth"), _get_float("elevation"),
    )
    return params, az, el


def _png_options(qs: dict[str, list[str]]) -> tuple[bool, bool, int]:
    def choice(name: str, default: str, other: str) -> str:
        values = qs.get(name, [default])
        if len(values) != 1 or values[0] not in (default, other):
            raise ValueError(f"{name} must be {default} or {other}")
        return values[0]

    hud = choice("hud", "1", "0") == "1"
    transparent = choice("transparent", "0", "1") == "1"
    return hud, transparent, int(choice("supersample", "1", "2"))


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
    display: grid; grid-template-columns: 330px minmax(0, 1fr); min-height: 100vh;
  }
  aside {
    background: var(--panel); border-right: 1px solid var(--border);
    padding: 20px; display: flex; flex-direction: column; gap: 14px;
  }
  h1 { margin: 0; font-size: 1.25rem; letter-spacing: -0.01em; }
  .badge { font-size: 0.72rem; color: var(--accent); font-weight: 600; }
  .seed-field, label { display: flex; flex-direction: column; gap: 5px; font-size: 0.84rem; color: var(--muted); }
  .row { display: flex; justify-content: space-between; align-items: center; color: var(--text); }
  select, input[type="number"] {
    width: 100%; min-width: 0;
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
  a.btn:not([href]) { opacity: 0.6; cursor: default; }
  button[hidden] { display: none; }
  button:hover, a.btn:hover { filter: brightness(1.15); }
  main {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    padding: 24px; gap: 16px;
  }
  #preview {
    max-width: 100%; max-height: 76vh; border-radius: 12px;
    border: 1px solid var(--border); box-shadow: 0 18px 50px rgba(0,0,0,0.55);
  }
  #preview[data-transparent="1"] {
    background: repeating-conic-gradient(#253041 0 25%, #141a24 0 50%) 0 0 / 20px 20px;
  }
  .meta {
    display: flex; gap: 18px; flex-wrap: wrap; font-size: 0.85rem; color: var(--muted);
    background: var(--panel); padding: 10px 16px; border-radius: 9px; border: 1px solid var(--border);
  }
  .meta strong { color: var(--text); }
  label.row { flex-direction: row; justify-content: flex-start; }
  input[type="checkbox"] { accent-color: var(--accent); }
  @media (max-width: 780px) {
    body { grid-template-columns: minmax(0, 1fr); }
    main { grid-row: 1; padding: 12px; }
    aside { padding: 14px; }
    .meta { gap: 8px; }
  }

:root { color-scheme: dark; }
input:focus-visible, select:focus-visible, textarea:focus-visible,
button:focus-visible, a:focus-visible {
  outline: 3px solid #88dbff;
  outline-offset: 2px;
}
@media (forced-colors: active) {
  :focus-visible { outline-color: Highlight; }
}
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
  <div class="seed-field">
    <div class="row">
      <label for="seed">Seed</label>
      <button type="button" id="randBtn" style="padding:3px 8px;font-size:0.75rem;">Randomize</button>
    </div>
    <input type="number" id="seed" min="0" step="1" required value="104" />
  </div>
  <label>
    <span class="row"><span>Branch Depth</span><span id="depthVal">4</span></span>
    <input type="range" id="depth" min="2" max="5" step="1" value="4" />
  </label>
  <label>
    <span class="row"><span>Crown Spread</span><span id="spreadVal">1.24</span></span>
    <input type="range" id="spread" min="0.5" max="1.8" step="0.01" value="1.24" />
  </label>
  <label>
    <span class="row"><span>Foliage Density</span><span id="foliageVal">1.15</span></span>
    <input type="range" id="foliage" min="0.35" max="2.0" step="0.01" value="1.15" />
  </label>
  <label>
    <span class="row"><span>Wind Lean</span><span id="windVal">0.08</span></span>
    <input type="range" id="wind" min="-0.7" max="0.7" step="0.01" value="0.08" />
  </label>
  <label>
    Preview and PNG size
    <select id="view">
      <option value="landscape">Landscape · 820 × 580</option>
      <option value="portrait">Portrait · 580 × 820</option>
      <option value="square">Square · 720 × 720</option>
    </select>
  </label>
  <label>
    <span class="row"><span>Turntable Angle</span><span id="azVal">34°</span></span>
    <input type="range" id="azimuth" min="0" max="360" step="1" value="34" />
  </label>
  <label>
    <span class="row"><span>Camera Elevation</span><span id="elVal">0°</span></span>
    <input type="range" id="elevation" min="-90" max="90" step="1" value="0" />
  </label>
  <label class="row"><input id="plinth" type="checkbox" checked /> Include ground plinth</label>
  <label class="row"><input id="supersample" type="checkbox" /> Smooth edges (2×)</label>
  <label class="row"><input id="hud" type="checkbox" checked /> Show labels</label>
  <label class="row"><input id="transparent" type="checkbox" /> Transparent PNG without labels or shadow</label>
  <div class="badge">1 unit = 1 metre · Y up</div>
  <div class="btns">
    <a class="btn primary" id="dlGlb" download>Download .glb</a>
    <a class="btn" id="dlObj" download>OBJ + MTL (.zip)</a>
    <a class="btn" id="dlPng" download>Download .png</a>
    <button type="button" id="resetBtn">Reset Preset</button>
  </div>
</aside>
<main>
  <img id="preview" hidden alt="3D Botanical Preview" />
  <div class="meta" id="stats" role="status">Loading botanical mesh...</div>
  <button type="button" id="retryBtn" hidden>Retry preview</button>
</main>
<script>
const PRESETS = __PRESETS_JSON__;
const els = {
  preset: document.getElementById("preset"),
  view: document.getElementById("view"),
  retry: document.getElementById("retryBtn"),
  seed: document.getElementById("seed"),
  depth: document.getElementById("depth"),
  spread: document.getElementById("spread"),
  foliage: document.getElementById("foliage"),
  wind: document.getElementById("wind"),
  azimuth: document.getElementById("azimuth"),
  elevation: document.getElementById("elevation"),
  hud: document.getElementById("hud"),
  transparent: document.getElementById("transparent"),
  supersample: document.getElementById("supersample"),
  plinth: document.getElementById("plinth"),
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
  els.plinth.checked = true;
  els.depth.value = p.branch_depth;
  els.spread.value = p.crown_spread;
  els.foliage.value = p.foliage_density;
  els.wind.value = p.wind_lean;
  els.azimuth.value = p.camera_azimuth;
  els.elevation.value = p.camera_elevation;
}

function queryStr() {
  return new URLSearchParams({
    preset: els.preset.value,
    plinth: els.plinth.checked ? "1" : "0",
    seed: String(els.seed.valueAsNumber),
    view: els.view.value,
    depth: els.depth.value,
    spread: els.spread.value,
    foliage: els.foliage.value,
    wind: els.wind.value,
    azimuth: els.azimuth.value,
    elevation: els.elevation.value,
    hud: els.hud.checked && !els.transparent.checked ? "1" : "0",
    transparent: els.transparent.checked ? "1" : "0",
    supersample: els.supersample.checked ? "2" : "1",
  }).toString();
}

let timer = null;
let pending = null;
let imageUrl = null;
function refresh() {
  document.getElementById("depthVal").textContent = els.depth.value;
  document.getElementById("spreadVal").textContent = Number(els.spread.value).toFixed(2);
  document.getElementById("foliageVal").textContent = Number(els.foliage.value).toFixed(2);
  document.getElementById("windVal").textContent = Number(els.wind.value).toFixed(2);
  document.getElementById("azVal").textContent = els.azimuth.value + "°";
  document.getElementById("elVal").textContent = els.elevation.value + "°";
  els.hud.disabled = els.transparent.checked;

  clearTimeout(timer);
  if (pending) pending.abort();
  if (imageUrl) URL.revokeObjectURL(imageUrl);
  imageUrl = null;
  els.retry.hidden = true;
  for (const a of [els.dlGlb, els.dlObj, els.dlPng]) a.removeAttribute("href");
  if (!els.seed.validity.valid || !Number.isSafeInteger(els.seed.valueAsNumber)) {
    els.preview.hidden = true;
    els.stats.textContent = "Enter a seed from 0 to 9007199254740991.";
    return;
  }

  const q = queryStr();
  const slug = els.preset.value;
  els.stats.textContent = "Updating preview…";
  timer = setTimeout(async function() {
    pending = new AbortController();
    const signal = pending.signal;
    try {
      // One generation provides the preview, the statistics and the downloadable PNG.
      const res = await fetch("/api/render.png?" + q, {signal});
      if (!res.ok) throw new Error("Preview failed");
      const s = JSON.parse(res.headers.get("X-Floramesh-Stats"));
      const blob = await res.blob();
      if (signal.aborted) return;
      imageUrl = URL.createObjectURL(blob);
      els.preview.src = imageUrl;
      await els.preview.decode();
      if (signal.aborted) return;
      els.preview.dataset.transparent = els.transparent.checked ? "1" : "0";
      els.preview.hidden = false;
      els.preview.alt = s.display_name + " at azimuth " + els.azimuth.value +
        "°, elevation " + els.elevation.value + "°";
      els.dlGlb.href = "/api/export.glb?" + q;
      els.dlGlb.download = slug + ".glb";
      els.dlObj.href = "/api/export.zip?" + q;
      els.dlObj.download = slug + "-obj.zip";
      els.dlPng.href = imageUrl;
      els.dlPng.download = slug + ".png";
      els.stats.innerHTML =
        "<span><strong>" + s.display_name + "</strong></span>" +
        "<span>Verts: <strong>" + s.vertex_count.toLocaleString() + "</strong></span>" +
        "<span>Tris: <strong>" + s.triangle_count.toLocaleString() + "</strong></span>" +
        "<span>Branches: <strong>" + s.branch_count + "</strong></span>" +
        "<span>Tree top Y: <strong>" + s.height_m.toFixed(2) + " m</strong></span>" +
        "<span>Full height: <strong>" + s.extents_m[1].toFixed(3) + " m</strong></span>";
    } catch {
      if (signal.aborted) return;
      els.preview.hidden = true;
      els.stats.textContent = "Preview unavailable. Check the studio server and retry.";
      els.retry.hidden = false;
    }
  }, 120);
}

els.retry.addEventListener("click", refresh);
els.view.addEventListener("change", refresh);
els.preset.addEventListener("change", function() { applyPresetDefaults(els.preset.value); refresh(); });
for (const k of ["seed", "depth", "spread", "foliage", "wind", "azimuth", "elevation",
                 "plinth", "hud", "transparent", "supersample"]) {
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
        for name, text in ((f"{flora.preset.name}.obj", obj_text), (mtl_name, mtl_text)):
            info = zipfile.ZipInfo(name, date_time=(2000, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            zf.writestr(info, text.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def _stats_json(flora: FloraMesh) -> str:
    """Share the same ASCII-safe metadata across stats and preview responses."""
    return json.dumps(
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
            "extents_m": [hi - lo for lo, hi in zip(
                flora.stats.bounds_min, flora.stats.bounds_max, strict=True
            )],
            "canopy_radius_m": flora.stats.canopy_radius_m,
            "pipe_model_max_error": flora.stats.pipe_model_max_error,
        },
        ensure_ascii=True, allow_nan=False, separators=(",", ":"),
    )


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
        stats: str | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        if stats:
            self.send_header("X-Floramesh-Stats", stats)
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        # Rapid slider changes can cancel a preview while it is being computed.
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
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

        if parsed.path not in ("/api/stats", "/api/render.png", "/api/export.glb", "/api/export.zip"):
            self._send_bytes(b"Not found", "text/plain; charset=utf-8", status=HTTPStatus.NOT_FOUND)
            return

        filename = None
        stats = None
        try:
            params, az, el = _parse_params(qs)
            view = qs.get("view", ["landscape"])[0]
            if view not in _PREVIEW_SIZES:
                raise ValueError("view must be landscape, portrait or square")
            hud, transparent, supersample = _png_options(qs)
            flora = generate_flora(params)
            if parsed.path == "/api/export.glb":
                payload, content_type, filename = build_glb_bytes(flora), "model/gltf-binary", f"{flora.preset.name}.glb"
            elif parsed.path == "/api/export.zip":
                payload, content_type, filename = _build_obj_zip(flora), "application/zip", f"{flora.preset.name}-obj.zip"
            elif parsed.path == "/api/stats":
                payload = _stats_json(flora).encode("utf-8")
                content_type = "application/json; charset=utf-8"
            else:
                width, height = _PREVIEW_SIZES[view]
                img = render_flora(
                    flora, width=width, height=height, azimuth=az, elevation=el,
                    hud=hud, transparent=transparent, supersample=supersample,
                )
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                payload, content_type = buf.getvalue(), "image/png"
                stats = _stats_json(flora)
        except Exception as exc:  # noqa: BLE001
            self._send_bytes(
                json.dumps({"error": str(exc)}).encode("utf-8"),
                "application/json; charset=utf-8",
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        self._send_bytes(payload, content_type, filename=filename, stats=stats)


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
