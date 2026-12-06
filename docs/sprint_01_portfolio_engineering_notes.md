# Sprint 01 — Engineering, Architecture & Portfolio Notes

**Project:** Dakiya — Autonomous Delivery Agent under Uncertainty and Competition (CS-370 AI OEL)  
**Branch:** `chore/venv-baseline` (pushed to `origin/chore/venv-baseline`)  
**Verified Commits:** `ae28ac9`, `ff39380`, `50cb7e8`, `938e89c`  
**Stack:** Python `3.13.7`, NumPy `2.5.5`, Streamlit `1.68.0`, Three.js (r147, offline vendored), `OrbitControls`, `pytest 9.2.0`

---

## 1. Executive Summary

Sprint 01 established the reproducible Python `3.13.7` runtime environment, fixed dependency and Streamlit module-resolution blockers, added automated UI payload and headless app-render tests (`23 passed`), and upgraded the `33x33` (`1,089`-cell) 3D Mission Control interface into a **daylight-themed Soft 3D Isometric Claymorphism** visualization with high-contrast terrain differentiation and offline asset bundling.

---

## 2. Portfolio Achievement Statements (Formula-Aligned)

Each statement below follows:  
**`[Strong Engineering Verb] + [Specific Architecture / Mechanism] + [Quantified Baseline-to-Result Delta or Scale] + [Constraint / Trade-off Solved]`**

1. **Resolved** a cross-version `numpy==2.5.3` dependency lock and isolated Python `3.13.7` `.venv` environment in [requirements.txt](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/requirements.txt) and [world/instance.py](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/world/instance.py), shifting from `0` local virtual-environment tests to **23/23 passing automated tests (`3.97s`)** while preserving deterministic `SHA-256` regeneration of official instance `de0537b9` (`33x33` grid) under `numpy>=2.3,<3.0` (`2.5.5`).
2. **Engineered** a repository-root `sys.path` bootstrap in [ui/app.py](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/ui/app.py#L7-L13) paired with an automated `streamlit.testing.v1.AppTest` regression check in [tests/test_ui_payloads.py](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/tests/test_ui_payloads.py#L72-L78), eliminating a runtime `ModuleNotFoundError: No module named 'ui'` crash (`100%` startup failure -> `0` exceptions across all `4` tabs) when launching via `streamlit run ui/app.py` without modifying global `PYTHONPATH`.
3. **Architected** an offline-bundled Streamlit-to-Three.js JSON bridge (`schema_version == "1.0"`) in [ui/payloads.py](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/ui/payloads.py) and [ui/components/scene_bridge.py](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/ui/components/scene_bridge.py), decoupling pure-Python AI simulation state from WebGL rendering and removing external CDN dependencies (`0` external script requests).
4. **Built** a procedural **Soft 3D Isometric Claymorphism** city renderer in [ui/static/js/city_builder.js](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/ui/static/js/city_builder.js) using beveled rounded-rectangle `THREE.ExtrudeGeometry` (`3` bevel segments) and `THREE.InstancedMesh` batching across **`1,089` grid cells** (`33x33`), replacing flat sharp-edged primitives with tactile clay geometry while keeping core terrain draw calls grouped by material type (`5` terrain/obstacle categories).
5. **Synthesized** five offline procedural HTML5 `CanvasTexture` materials (`128x128`, `sRGBEncoding`) and a narrow `26°` soft-isometric camera rig in [ui/static/js/city_builder.js](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/ui/static/js/city_builder.js), [ui/static/js/main.js](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/ui/static/js/main.js), and [ui/static/js/timeline.js](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/ui/static/js/timeline.js), enabling zero-network visual differentiation across `road`, `grass`, slick `mud` (amber caution chevrons + glossy puddle), wet `ford` (water ripples), and `blocked` buildings.
6. **Diagnosed and eliminated** severe top-down terrain washout in [ui/static/js/main.js](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/ui/static/js/main.js) and [ui/static/js/effects.js](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/ui/static/js/effects.js) by cutting ACES tone-mapping exposure (`1.05 -> 0.90`), lowering distance fog (`0.0042 -> 0.0012`), anchoring the map in a dark slate tray (`0x334155` / `0x0f172a`), and replacing solid translucent frontier tiles (`0.86x0.86`, `opacity: 0.34`) with hollow perimeter borders (`ShapeGeometry` with inner hole) plus a coral-orange `TubeGeometry` route (`0xf97316`), preserving `100%` unobstructed terrain color visibility under search overlays.

---

## 3. Engineering Decisions & Trade-Offs

| Decision | Choice Made | Alternative Rejected | Constraint / Trade-Off Solved |
| :--- | :--- | :--- | :--- |
| **Python Runtime** | Python `3.13.7` `.venv` + `numpy>=2.3,<3.0` | Python `3.14` or strict `numpy==2.5.3` pin | `numpy==2.5.3` failed/mismatched local wheels; `3.13.7` provides prebuilt Windows wheels for `scipy`, `matplotlib`, `streamlit`, and `langchain-google-genai` while deterministically matching `de0537b9`. |
| **Isometric Projection** | Narrow `26°` `PerspectiveCamera` at `N * 1.15` distance | `THREE.OrthographicCamera` | Delivers low-distortion soft isometric framing while keeping `Chase Cam`, `Rival`, `OrbitControls` distance limits, and `Raycaster` picking unified under one camera model. |
| **Offline 3D Assets** | Vendored `three.min.js`, `OrbitControls.js`, and procedural `CanvasTexture` | External CDN scripts / `.png` texture files | Guarantees air-gapped / viva-ready rendering inside Streamlit's `components.v1.html` iframe with zero CORS or network flakiness. |
| **Daylight Light Theme** | [.streamlit/config.toml](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/.streamlit/config.toml) (`base="light"`) + `#e2e8f0` studio canvas + `#0f172a`/`#334155` board frame | Dark navy scene (`#0b1120`) or pure white-on-white plinth | Satisfies light-theme readability for HUD panels while using a dark board tray to prevent white buildings from blending into the light background. |
| **UI-to-Core Decoupling** | JSON payload contract (`schema_version: "1.0"`) in [ui/payloads.py](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/ui/payloads.py) | Importing Streamlit inside `world/` or `search/` | Keeps `world/` and upcoming `search/`, `game/`, `llm_agent/` headless-testable via `pytest` and CLI `run_all.py`. |

---

## 4. Technical Architecture & Mechanisms

### 4.1 Python-to-WebGL Scene Bridge
- **Data Flow:** `world.instance.load_instance()` -> `ui.state.load_active_instance()` -> `ui.payloads.build_scene_payload()` -> `ui.components.scene_bridge.build_scene_html()` -> `window.DAKIYA_PAYLOAD` injected into an inline standalone HTML5 document rendered via `streamlit.components.v1.html(..., height=660)`.
- **Mandatory Attribution Compliance:** `config.STAMP` (`Muhammad Hamza Haider (454989) | Muhammad Azfar (467959) | Abdullah Saeed (465115)`) is rendered both in the Streamlit header ([ui/components/stamp_banner.py](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/ui/components/stamp_banner.py)) and inside the 3D HUD (`#hud-stamp`).
- **Deterministic Instance Generation ([oel_instance.py](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/oel_instance.py), [config.py](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/config.py)):** Sorted CMS IDs (`454989|465115|467959`) hashed via `SHA-256` seed `numpy.random.default_rng(int(h[:16], 16))` to produce `instance_id = "de0537b9"` (`33x33` grid, BFS-verified reachability from `start` to all `delivery_stops`).

### 4.2 Procedural 3D Claymorphism Pipeline
- **Beveled Clay Geometry (`Dakiya3D.createClayBlockGeo`):** Builds a rounded-corner 2D `THREE.Shape`, extrudes with `bevelEnabled: true, bevelSegments: 3`, centers on local origin, and normalizes top-face UVs to `[0, 1] x [0, 1]` so procedural textures align without UV distortion.
- **Terrain Visual Encoding & Slip Awareness:**
  - `road (0)`: Dark asphalt (`#273244`), slate curb border, dashed cream lane centerlines.
  - `grass (1)`: Botanical green (`#2e8b57`), meadow stippling, instanced trunk + spherical-crown park trees on a deterministic subset (`hashCell`) excluding `start` and `delivery_stops`.
  - `mud (2)`: Deep terracotta (`#7c2d12`), glossy wet puddle (`roughness: 0.28`), amber corner caution chevrons.
  - `ford (3)`: Translucent cerulean (`#0284c7`, `roughness: 0.14`, `opacity: 0.90`), lowered basin height (`0.12`), white ripple crests.
  - `blocked (-1)`: Ivory architectural blocks (`#f1f5f9`) with window grids and slate rooftop caps (`0x475569`).
- **Interactive HUD & Raycasting ([ui/static/js/hud.js](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/ui/static/js/hud.js)):** `THREE.Raycaster` reads `hit.instanceId` against `city.pickables` to display live cell coordinates, terrain cost, toll fee, and slick-surface risk (`mud`/`ford` flagged against `slip_probability`), alongside a dynamic `#hud-legend` populated from `payload.instance.terrain_cost`.

---

## 5. Challenges & Root-Cause Fixes

1. **`ModuleNotFoundError: No module named 'ui'` on `streamlit run ui/app.py`:**
   - *Root Cause:* Streamlit inserts the script's parent directory (`ui/`) rather than the repo root onto `sys.path`.
   - *Fix:* Inserted `_REPO_ROOT` (`Path(__file__).resolve().parent.parent`) at `sys.path[0]` in [ui/app.py](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/ui/app.py#L7-L13) and locked the behavior with `test_streamlit_app_renders_via_apptest`.
2. **Washed-Out Top-Down Map & Invisible Route Ribbon (observed in user screenshot):**
   - *Root Cause:* Over-bright combined lighting + `toneMappingExposure: 1.05`, `FogExp2` (`0.0042`) attenuating at top-down camera distance (`~67` units), pale plinth blending into `#f2f5fa`, and a `0.34`-opacity solid cyan `waveMesh` covering almost every expanded tile.
   - *Fix:* Reduced exposure (`0.90`) and fog (`0.0012`), darkened plinth/tray (`0x334155` / `0x0f172a`), deepened terrain textures, converted `waveMesh` to a hollow `ShapeGeometry` perimeter frame (`y = 0.215`), and switched `routeTube` to coral-orange (`0xf97316`).
3. **Automated Chrome DevTools MCP Attach Failure:**
   - *Root Cause:* Missing `DevToolsActivePort` in the default Chrome profile prevented automated CDP attachment.
   - *Resolution:* Verified headless rendering via `streamlit.testing.v1.AppTest` inside `pytest` plus manual live browser verification on `http://localhost:8501/`.

---

## 6. Verified Outcomes vs. Unquantified Measurements

### Verified & Measured
- **Official Instance Determinism:** Verified `numpy 2.5.5` on Python `3.13.7` generates `instance_id: de0537b9` with shape `(33, 33)` (`1,089` cells) and zero stray `.npy` files written.
- **Automated Test Suite (`.\.venv\Scripts\python.exe -m pytest -v`):** **`23 passed` in `3.97s`** (`0` failed, `0` skipped) across:
  - [tests/test_config.py](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/tests/test_config.py) (`4` tests)
  - [tests/test_instance.py](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/tests/test_instance.py) (`10` tests)
  - [tests/test_stamping.py](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/tests/test_stamping.py) (`5` tests)
  - [tests/test_ui_payloads.py](file:///d:/Courses/7th%20Semester/AI/Lab/OEL/tests/test_ui_payloads.py) (`4` tests, including `AppTest` full-app render)
- **Live UI Verification:** Confirmed `streamlit run ui/app.py` serves `http://localhost:8501` cleanly with all `4` tabs, light theme, group stamp, and claymorphic 3D diorama.

### Explicitly Unquantified (Not Measured in Sprint 01)
- **Runtime WebGL Frame Rate (FPS), Frame Time (ms), and GPU Draw-Call / Triangle Counts:** Not profiled via browser Performance/WebGL inspector yet (*unquantified*).
- **Search / Adversarial / LLM Benchmark Metrics:** Deferred to Sprints 02–11 (*unquantified*).

---

## 7. ATS-Friendly Resume Bullet Bank (Derived from Verified Sprint 01 Work)

- *Engineered a decoupled Streamlit + Three.js (WebGL) 3D simulation dashboard using a versioned JSON payload bridge (`schema v1.0`) and offline-vendored assets, enabling zero-CDN interactive visualization of a `33x33` (`1,089`-cell) multi-terrain grid.*
- *Built a procedural Soft 3D Isometric Claymorphism renderer using beveled `ExtrudeGeometry`, `InstancedMesh` batching, and `128x128` procedural `CanvasTexture` materials (`sRGB`) to distinguish 5 terrain and hazard classes with interactive `Raycaster` tile inspection.*
- *Diagnosed and resolved top-down 3D contrast washout by tuning ACES Filmic tone mapping (`1.05 -> 0.90`), minimizing distance fog (`0.0042 -> 0.0012`), and replacing solid frontier overlays with hollow `ShapeGeometry` perimeter frames.*
- *Standardized a Python `3.13.7` virtual environment and automated `pytest` + `streamlit.testing.v1.AppTest` regression suite (`23/23` passing tests), fixing a `ModuleNotFoundError` startup path bug and enforcing deterministic `SHA-256` instance validation.*
