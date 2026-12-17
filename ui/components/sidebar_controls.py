"""Sidebar controls for algorithm selection and live viva overrides."""

import streamlit as st

from ui.state import reset_to_official_defaults
from world import Instance

ALGORITHMS: list[str] = ["A*", "Weighted A*", "Greedy Best-First", "UCS", "IDS", "DLS", "BFS"]
HEURISTICS: list[str] = ["h_dakiya", "h_farthest", "h_manhattan"]
INFORMED_UI_ALGORITHMS: tuple[str, ...] = ("A*", "Weighted A*", "Greedy Best-First")


def render_sidebar_controls(base_instance: Instance) -> None:
    """Render algorithm, visualization, and live viva parameter controls.

    Args:
        base_instance: Unmodified official instance for reset reference.
    """
    with st.sidebar:
        st.header("Mission Control")

        st.selectbox(
            "Route Algorithm (Part B)",
            options=ALGORITHMS,
            key="ui_algorithm",
            help="Select the from-scratch search algorithm to visualize.",
        )

        active_algo = st.session_state.get("ui_algorithm")
        if active_algo in INFORMED_UI_ALGORITHMS:
            st.selectbox(
                "Heuristic",
                options=HEURISTICS,
                key="ui_heuristic",
                help="Select h_dakiya (MST+entry bound), h_farthest, or h_manhattan.",
            )

        if active_algo == "Weighted A*":
            st.slider(
                "Heuristic weight (w)",
                min_value=1.2,
                max_value=3.0,
                step=0.05,
                key="ui_wa_weight",
                help="Weight w in f(n) = g(n) + w * h(n). Values > 1 trade optimality for speed.",
            )

        if active_algo == "DLS":
            st.slider(
                "DLS depth limit",
                min_value=5,
                max_value=60,
                step=1,
                key="ui_dls_depth_limit",
                help="Maximum tree depth explored by DLS before cutting off.",
            )

        st.subheader("3D Visualization")
        st.checkbox("Animate search frontier wave", key="ui_show_search_wave")
        st.checkbox("Show rival lookahead ghost", key="ui_show_rival_lookahead")

        st.subheader("Stochastic Simulator")
        st.checkbox(
            "Run live stochastic rollout",
            key="ui_live_simulation",
            help="Simulate real slips, wind drift, jammer zones, and dynamic A* replanning.",
        )
        if st.session_state.get("ui_live_simulation", True):
            st.checkbox(
                "Enable live Interceptor rival",
                key="ui_enable_rival",
                help="Run Alpha-Beta pursuit by the Interceptor unit during the live simulation.",
            )
            st.number_input(
                "Simulation seed",
                min_value=0,
                max_value=9999,
                step=1,
                key="ui_sim_seed",
                help="Deterministic RNG seed for reproducible stochastic slip/wind rollouts.",
            )

        st.divider()
        st.subheader("Live Viva Overrides")
        st.slider(
            "Slip probability",
            min_value=0.0,
            max_value=0.60,
            step=0.01,
            key="ui_slip_probability",
            help="Official instance default is 0.22. Adjust to test viva live changes.",
        )
        st.checkbox("Enable Toll Gates twist", key="ui_tolls_enabled")
        st.checkbox("Enable Wind Drift twist", key="ui_wind_enabled")
        st.checkbox("Enable 3rd Custom Twist", key="ui_third_twist_enabled")

        if st.button("Reset to Official Defaults", use_container_width=True):
            reset_to_official_defaults(st.session_state, base_instance)
            st.rerun()

        st.divider()
        st.caption(
            f"Terrain costs: road {base_instance.terrain_cost['road']}, "
            f"grass {base_instance.terrain_cost['grass']}, "
            f"mud {base_instance.terrain_cost['mud']}, "
            f"ford {base_instance.terrain_cost['ford']}"
        )
