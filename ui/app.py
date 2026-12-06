"""Streamlit Mission Control entry point for Dakiya (CS-370 OEL).

Run with:
    streamlit run ui/app.py
"""

from pathlib import Path
import sys

# Ensure repository root is importable when launched via `streamlit run ui/app.py`.
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import streamlit as st

from ui.components.scene_bridge import render_3d_scene
from ui.components.sidebar_controls import render_sidebar_controls
from ui.components.stamp_banner import render_stamp_banner
from ui.payloads import build_scene_payload
from ui.state import init_session_state, load_active_instance
from world import load_instance

st.set_page_config(
    page_title="Dakiya 3D — CS-370 OEL Mission Control",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 1.5rem;
    }
    iframe[title="streamlit_components_v1.html"],
    div[data-testid="stIFrame"] iframe {
        border-radius: 14px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 18px rgba(15, 23, 42, 0.06);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def main() -> None:
    """Render the Single-Screen 3D Mission Control interface."""
    base_instance = load_instance()
    init_session_state(st.session_state, base_instance)
    render_sidebar_controls(base_instance)

    active_instance = load_active_instance(st.session_state)
    render_stamp_banner(active_instance)

    payload = build_scene_payload(
        instance=active_instance,
        algorithm=st.session_state["ui_algorithm"],
        tolls_enabled=st.session_state["ui_tolls_enabled"],
        wind_enabled=st.session_state["ui_wind_enabled"],
        third_twist_enabled=st.session_state["ui_third_twist_enabled"],
        show_search_wave=st.session_state["ui_show_search_wave"],
        show_rival_lookahead=st.session_state["ui_show_rival_lookahead"],
    )

    render_3d_scene(payload, height=660)

    tab_search, tab_rival, tab_llm, tab_metrics = st.tabs(
        [
            "Route Search (Part B)",
            "Rival & Tournament (Part C)",
            "LLM Dispatcher (Part D)",
            "Metrics & Reproducibility (Part E)",
        ]
    )

    with tab_search:
        st.info(
            f"Active planner: **{st.session_state['ui_algorithm']}**. "
            "Currently displaying a BFS grid-connectivity preview on the 33x33 city until "
            "Part B planners (`search/`) are connected."
        )

    with tab_rival:
        st.info(
            f"Rival type: **{active_instance.adversary}** "
            f"(search depth {active_instance.adversary_search_depth}). "
            "Minimax / Alpha-Beta traces and 30-game tournament CIs will appear here once `game/` is built."
        )

    with tab_llm:
        st.info(
            "Gemini Dispatcher (`llm_agent/`) console, argument validator logs, and "
            "Sense-Reason-Act traces will be wired here in Part D."
        )

    with tab_metrics:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Grid Size", f"{active_instance.grid_size} x {active_instance.grid_size}")
        col2.metric("Delivery Stops", len(active_instance.delivery_stops))
        col3.metric("Slip Probability", f"{active_instance.slip_probability:.2f}")
        col4.metric("Obstacle Density", f"{active_instance.obstacle_density:.3f}")


if __name__ == "__main__":
    main()
