# Dakiya 3D Mission Control — Tech Stack, Architecture & Visual Design

**Project:** CS-370 Artificial Intelligence — Open Ended Lab (OEL)  
**Group Stamp:** `Muhammad Hamza Haider (454989) | Muhammad Azfar (467959) | Abdullah Saeed (465115)`  
**Instance:** `de0537b9` (`33×33` grid, `interceptor` rival depth `3`, slip `0.22`, twists: `toll_gates_budget`, `wind_drift`)

---

## 1. Tech Stack Overview

| Layer | Technology | Role & Justification |
| :--- | :--- | :--- |
| **Application Shell** | **Streamlit** (`streamlit run ui/app.py`) | Complies directly with OEL Section 2 & Part E (`streamlit / pygame / tkinter`). Hosts sidebar controls, live viva overrides, mode tabs, and metrics. |
| **3D Rendering Engine** | **Vanilla Three.js (r147, WebGL2)** via `st.components.v1.html` | Delivers 60 FPS 3D rendering inside Streamlit with **zero Node.js, npm, or Vite build step**. Keeps the codebase easy for every member to explain in the viva. |
| **Offline Asset Bundling** | **Vendored `three.min.js` & `OrbitControls.js`** | Stored locally in `ui/static/vendor/` and inlined into the iframe HTML by `ui/components/scene_bridge.py`, guaranteeing **100% offline execution** in the lab. |
| **3D Geometry Strategy** | **Procedural Low-Poly + `THREE.InstancedMesh`** | Batches all `33×33` (`1,089`) terrain tiles and obstacles into ~10–15 WebGL draw calls, ensuring smooth performance on integrated laptop GPUs. |
| **Python–WebGL Bridge** | **Versioned JSON Payload (`schema_version: "1.0"`)** | `ui/payloads.py` serializes `Instance`, search traces, and rival timelines into pure JSON. The 3D renderer has zero AI business logic. |
| **Core AI & Analytics** | `numpy==2.5.3`, `scipy`, `pandas`, `matplotlib` | `numpy==2.5.3` preserves deterministic instance generation (`de0537b9`). All Part B/C algorithms remain pure from-scratch Python. |
| **LLM Dispatcher (Part D)** | `langchain`, `langchain-google-genai`, `pydantic` | Powers the natural-language dispatcher and pre-execution argument validation layer. |

---

## 2. Production `ui/` Architecture

```text
ui/
├── __init__.py
├── app.py                     # Streamlit entry point (Single-Screen Mission Control)
├── state.py                   # Session state & live viva parameter overrides
├── payloads.py                # Pure-Python serializer -> JSON schema 1.0
├── components/
│   ├── __init__.py
│   ├── stamp_banner.py        # Group stamp + Official / Modified instance badge
│   ├── sidebar_controls.py    # Algorithm picker, 3D toggles, live viva sliders
│   └── scene_bridge.py        # Reads static assets + injects JSON into st.components.v1.html
└── static/
    ├── vendor/
    │   ├── three.min.js       # Offline Three.js r147
    │   └── OrbitControls.js   # Offline camera orbit controls
    ├── css/
    │   └── hud.css            # Glassmorphic 3D viewport HUD styling
    └── js/
        ├── city_builder.js    # Plinth, InstancedMesh terrains, buildings, depot, beacons, tolls
        ├── entities.js        # Procedural Dakiya courier + parcel stack, Interceptor rival
        ├── effects.js         # Search frontier wave, 3D path ribbon, rival lookahead, wind FX
        ├── timeline.js        # 60 FPS playback loop, interpolation, slip wobble, camera modes
        ├── hud.js             # Scrubber, speed selector, camera presets, raycaster inspector
        └── main.js            # WebGLRenderer, twilight lighting, ResizeObserver, render loop
```

### Architectural Rules
1. **Strict Decoupling:** `world/`, `search/`, `game/`, and `llm_agent/` never import Streamlit or UI code. They pass results into `ui/payloads.py`.
2. **Single-Screen Mission Control:** The 3D city remains persistently visible at the top/center while Part B, C, D, and E details live in bottom tabs (`Route Search`, `Rival & Tournament`, `LLM Dispatcher`, `Metrics & Reproducibility`).
3. **Viva 5-Minute Live Modification:** Sidebar controls override parameters in `st.session_state` without mutating `config.py`, while `Reset to Official Defaults` restores the exact `config.py` state.

---

## 3. JSON Payload Contract (`schema_version: "1.0"`)

`ui/payloads.py::build_scene_payload(...)` outputs:

```json
{
  "schema_version": "1.0",
  "stamp": "Muhammad Hamza Haider (454989) | Muhammad Azfar (467959) | Abdullah Saeed (465115)",
  "instance": {
    "id": "de0537b9",
    "grid_size": 33,
    "grid": [[...]],
    "terrain_names": ["road", "grass", "mud", "ford"],
    "terrain_cost": {"road": 1, "grass": 3, "mud": 4, "ford": 5},
    "start": [9, 4],
    "delivery_stops": [[6, 17], [17, 20], [3, 10]],
    "adversary": "interceptor",
    "slip_probability": 0.22,
    "adversary_search_depth": 3,
    "assigned_twists": ["toll_gates_budget", "wind_drift"],
    "is_official": true,
    "overrides_applied": []
  },
  "twists": {
    "tolls_enabled": true,
    "toll_gates": [{"row": 0, "col": 0, "toll": 3}],
    "toll_budget": 15,
    "wind_enabled": true,
    "wind_direction": [0, 1],
    "wind_probability": 0.15,
    "third_twist_enabled": false,
    "custom_overlays": []
  },
  "search": {
    "algorithm": "A*",
    "is_preview": true,
    "show_wave": true,
    "expanded_order": [[9, 4], ...],
    "planned_path": [[9, 4], ...]
  },
  "simulation": {
    "show_rival_lookahead": true,
    "rival_lookahead": [[...]],
    "timeline": [
      {
        "step": 0,
        "agent": [9, 4],
        "rival": [16, 16],
        "slipped": false,
        "wind_pushed": false,
        "replanned": false,
        "toll_paid": 0,
        "delivered": []
      }
    ]
  }
}
```

---

## 4. Visual & Interactive Design Specification

### 4.1 Aesthetic & Lighting
* **Style:** Stylized Low-Poly Diorama City on an elevated dark-slate plinth (`#0f172a`).
* **Lighting:** Twilight `HemisphereLight` (`0xbae6fd` sky / `0x1e293b` ground) + shadow-casting `DirectionalLight` (`2048×2048` `PCFSoftShadowMap`) + `FogExp2(0x0b1120, 0.011)` + `ACESFilmicToneMapping` (`exposure: 1.08`).

### 4.2 Terrain, Buildings & Twist Visuals
* **Road (`0`):** Flat dark slate (`#334155`, height `0.18`).
* **Grass (`1`):** Raised matte green (`#2f855a`, height `0.26`).
* **Mud (`2`):** Recessed brown (`#7c4a2d`, height `0.14`).
* **Ford (`3`):** Translucent water-blue (`#0284c7`, height `0.11`, opacity `0.88`).
* **Blocked (`-1`):** Procedural low-poly buildings (`InstancedMesh`) with deterministic per-cell height (`0.75`–`2.20`) and subtle shade variation.
* **Start Depot:** Glowing emerald cylinder pad (`#10b981`).
* **Delivery Stops:** Vertical amber light pillars with rotating floating parcel cubes that vanish and turn the pillar emerald (`#10b981`) once delivered.
* **Toll Gates:** 3D amber gate arches placed on toll cells.
* **Wind Drift:** 90 instanced directional wind-streak particles drifting across the city along `wind_direction`.

### 4.3 Entities & AI Animations
* **Dakiya Courier:** Cyan low-poly delivery vehicle (`#38bdf8`) with illuminated cab and stacked parcel cubes on the rear deck that decrement as stops are completed. Exhibits a visible lateral tilt/wobble when `slipped == true`.
* **Interceptor Rival:** Crimson hexagonal hunter unit (`#ef4444`) with an animated pulsing ground threat ring and optional dashed red lookahead path (`rival_lookahead`).
* **Search Frontier Wave:** Translucent cyan tile overlay (`InstancedMesh`) that sweeps through `expanded_order` chronologically before highlighting the `TubeGeometry` 3D route ribbon.

### 4.4 Interactive HUD & Camera Modes
* **Playback Controls:** `Play / Pause`, `Step Back`, `Step Forward`, `Timeline Scrubber`, and `Speed` (`0.5x`, `1x`, `2x`, `4x`).
* **Camera Presets:** `Isometric` (full city diorama), `Chase Cam` (follows Dakiya), `Top-Down` (tactical grid view), and `Rival` (tracks the Interceptor), all backed by damped `OrbitControls`.
* **Tile Raycaster Inspector:** Hovering any tile or building displays a floating tooltip with `(row, col)`, terrain type, travel cost (or `Blocked`), and toll fee.
* **Mandatory Group Stamp:** Displayed in both the Streamlit `stamp_banner` header and the bottom-right corner of the WebGL viewport (`#hud-stamp`).
