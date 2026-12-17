"""HTML/Three.js bridge that renders the offline 3D diorama in Streamlit."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import streamlit.components.v1 as components

STATIC_DIR: Path = Path(__file__).resolve().parent.parent / "static"


@lru_cache(maxsize=1)
def _load_static_bundle() -> dict[str, str]:
    """Read vendored Three.js, CSS, and modular JS files once from disk."""
    files = {
        "three_js": STATIC_DIR / "vendor" / "three.min.js",
        "orbit_js": STATIC_DIR / "vendor" / "OrbitControls.js",
        "hud_css": STATIC_DIR / "css" / "hud.css",
        "city_builder_js": STATIC_DIR / "js" / "city_builder.js",
        "entities_js": STATIC_DIR / "js" / "entities.js",
        "effects_js": STATIC_DIR / "js" / "effects.js",
        "timeline_js": STATIC_DIR / "js" / "timeline.js",
        "hud_js": STATIC_DIR / "js" / "hud.js",
        "main_js": STATIC_DIR / "js" / "main.js",
    }
    return {key: path.read_text(encoding="utf-8") for key, path in files.items()}


def build_scene_html(payload: dict[str, Any]) -> str:
    """Assemble a self-contained offline HTML document for the 3D viewport.

    Args:
        payload: Serialized scene dictionary from ``ui.payloads.build_scene_payload``.

    Returns:
        Complete HTML string ready for ``st.components.v1.html``.
    """
    bundle = _load_static_bundle()
    safe_json = json.dumps(payload).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
{bundle["hud_css"]}
</style>
</head>
<body>
<div id="dakiya-root">
  <canvas id="dakiya-canvas"></canvas>

  <div class="hud-top-left">
    <div class="hud-chip hud-title">
      <span class="dot"></span>
      <span id="hud-algo-label">A*</span>
      <span id="hud-preview-badge" class="badge-preview">PREVIEW</span>
    </div>
    <div class="hud-chip hud-stats" id="hud-stats">
      Step 0 / 0 &bull; Delivered 0 / 0 &bull; Slip 0.22
    </div>
  </div>

  <div class="hud-top-right">
    <div class="cam-group">
      <button class="cam-btn active" data-cam="iso">Isometric</button>
      <button class="cam-btn" data-cam="chase">Chase Cam</button>
      <button class="cam-btn" data-cam="top">Top-Down</button>
      <button class="cam-btn" data-cam="rival">Rival</button>
    </div>
    <div id="hud-legend" class="hud-legend"></div>
  </div>

  <div id="hud-inspector" class="hud-inspector hidden"></div>

  <div class="hud-bottom">
    <div class="playback-bar">
      <button id="btn-step-back" class="ctrl-btn" title="Step Back">&#9664;&#124;</button>
      <button id="btn-play-pause" class="ctrl-btn primary" title="Play / Pause">&#9654;</button>
      <button id="btn-step-fwd" class="ctrl-btn" title="Step Forward">&#124;&#9654;</button>
      <input id="timeline-scrubber" type="range" min="0" max="0" value="0" />
      <select id="speed-select" title="Playback Speed">
        <option value="0.5">0.5x</option>
        <option value="1" selected>1x</option>
        <option value="2">2x</option>
        <option value="4">4x</option>
      </select>
    </div>
    <div class="hud-stamp" id="hud-stamp"></div>
  </div>
</div>

<script>
{bundle["three_js"]}
</script>
<script>
{bundle["orbit_js"]}
</script>
<script>
window.DAKIYA_PAYLOAD = {safe_json};
</script>
<script>
{bundle["city_builder_js"]}
{bundle["entities_js"]}
{bundle["effects_js"]}
{bundle["timeline_js"]}
{bundle["hud_js"]}
{bundle["main_js"]}
</script>
</body>
</html>
"""


def render_3d_scene(payload: dict[str, Any], height: int = 660) -> None:
    """Render the interactive Three.js 3D diorama inside Streamlit.

    Args:
        payload: Scene payload produced by ``build_scene_payload``.
        height: Viewport height in pixels.
    """
    html = build_scene_html(payload)
    components.html(html, height=height, scrolling=False)
