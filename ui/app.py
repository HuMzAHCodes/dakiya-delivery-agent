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

import numpy as np
import pandas as pd
import streamlit as st

from ui.components.scene_bridge import render_3d_scene
from ui.components.sidebar_controls import render_sidebar_controls
from ui.components.stamp_banner import render_stamp_banner
from ui.payloads import build_scene_payload
from ui.state import init_session_state, load_active_instance
from world import (
    Instance,
    benchmark_cost_map,
    benchmark_scaling,
    build_cost_map_vectorized,
    load_instance,
    summarize_terrain_distribution,
)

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


@st.cache_data(show_spinner=False)
def _cached_part_a_benchmark(
    _instance: Instance,
    instance_id: str,
    terrain_items: tuple[tuple[str, int], ...],
    nonce: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Run and cache Part A vectorized vs loop benchmarks for responsive UI."""
    del instance_id, terrain_items, nonce
    official = benchmark_cost_map(_instance, repeats=200)
    scaling = benchmark_scaling(_instance, sizes=(20, _instance.grid_size, 64, 128, 256), repeats=50)
    scaling_df = pd.DataFrame(
        [
            {
                "Grid": f"{row.grid_size}x{row.grid_size}",
                "Cells": row.num_cells,
                "Vectorized (ms)": round(row.vectorized_mean_ms, 5),
                "Loop (ms)": round(row.loop_mean_ms, 5),
                "Speedup (x)": round(row.speedup, 2),
                "Identical": row.outputs_identical,
            }
            for row in scaling
        ]
    )
    summary = {
        "vectorized_ms": official.vectorized_mean_ms,
        "loop_ms": official.loop_mean_ms,
        "speedup": official.speedup,
        "identical": official.outputs_identical,
    }
    return summary, scaling_df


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
        cost_matrix = build_cost_map_vectorized(active_instance)
        finite_costs = cost_matrix[np.isfinite(cost_matrix)]
        terrain_df = pd.DataFrame(summarize_terrain_distribution(active_instance))
        with st.expander("Terrain Cost Matrix & Cell Breakdown (Part A)", expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Traversable Cells", int(finite_costs.size))
            c2.metric("Blocked Cells", int(cost_matrix.size - finite_costs.size))
            c3.metric("Min / Max Finite Cost", f"{int(finite_costs.min())} / {int(finite_costs.max())}")
            c4.metric("Mean Traversable Cost", f"{float(finite_costs.mean()):.2f}")
            st.dataframe(terrain_df, use_container_width=True, hide_index=True)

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

        st.divider()
        if "part_a_bench_nonce" not in st.session_state:
            st.session_state["part_a_bench_nonce"] = 0

        head_col, btn_col = st.columns([4, 1])
        head_col.subheader("Part A — Vectorized Cost Map & Speedup Benchmark")
        if btn_col.button("Re-run Benchmark", use_container_width=True):
            st.session_state["part_a_bench_nonce"] += 1

        bench_summary, scaling_df = _cached_part_a_benchmark(
            active_instance,
            active_instance.instance_id,
            tuple(sorted(active_instance.terrain_cost.items())),
            int(st.session_state["part_a_bench_nonce"]),
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Vectorized Mean (200x)", f"{bench_summary['vectorized_ms']:.4f} ms")
        m2.metric("Python Loop Mean (200x)", f"{bench_summary['loop_ms']:.4f} ms")
        m3.metric("NumPy Speedup", f"{bench_summary['speedup']:.1f}x")
        m4.metric("Bit-for-Bit Match", "Identical" if bench_summary["identical"] else "Mismatch")

        left_col, right_col = st.columns(2)
        with left_col:
            st.caption("Official Terrain Distribution (`de0537b9`)")
            st.dataframe(
                pd.DataFrame(summarize_terrain_distribution(active_instance)),
                use_container_width=True,
                hide_index=True,
            )
        with right_col:
            st.caption("Vectorized vs Loop Scaling Across Grid Sizes")
            st.dataframe(scaling_df, use_container_width=True, hide_index=True)

        st.line_chart(
            scaling_df.set_index("Grid")[["Vectorized (ms)", "Loop (ms)"]],
            use_container_width=True,
        )

        with st.expander("Part A — PEAS, Environment Properties & Agent Justification", expanded=False):
            st.markdown(
                """
                - **Agent Architecture:** Goal-Based (`DeliveryState(row, col, delivered_mask, budget_left)`) paired with Utility-Based cost/risk minimization; Simple Reflex fails on `26.26%` blocked corridors, multi-stop state tracking, `toll_gates_budget` exhaustion, and `interceptor` avoidance.
                - **Environment Classification:** Fully Observable (state vars) | **Stochastic** (`slip=0.22`, `wind_drift`, `jammer_zones`) | **Sequential** | **Dynamic** (`interceptor` depth 3) | **Discrete** | **Multi-Agent Competitive**.
                - **Full Formalization:** See `docs/part_a_peas_and_environment.md`.
                """
            )


if __name__ == "__main__":
    main()
