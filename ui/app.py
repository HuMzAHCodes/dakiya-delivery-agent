"""Streamlit Mission Control entry point for Dakiya (CS-370 OEL).

Run with:
    streamlit run ui/app.py
"""

import json
from pathlib import Path
import sys
from typing import Any

# Ensure repository root is importable when launched via `streamlit run ui/app.py`.
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import config
from experiments.exp_task2_csp import run_task2_csp
from experiments.exp_task3_risk import find_risk_detour_case
from risk import (
    benchmark_rejection_vs_exact,
    build_delivery_risk_bn,
    build_risk_multiplier_map,
    exact_query,
    explaining_away_analysis,
    export_bn_artifacts,
    render_bn_dag_figure,
)
from game import (
    BASELINE_EVAL_WEIGHTS,
    FEATURE_DESCRIPTIONS,
    TOURNAMENT_STRATEGIES,
    EvaluationWeights,
    benchmark_minimax_vs_alphabeta,
    chebyshev_distance,
    replay_tournament_match,
    run_tournament,
    tune_evaluation_weights,
)
from llm_agent import (
    DEFAULT_RECORDED_TRACES_PATH,
    PART_D_REQUESTS,
    DispatcherResult,
    PartDBenchmarkBundle,
    dispatch_command,
    get_gemini_model_name,
    get_request_by_id,
    has_gemini_api_key,
    replay_single_recorded_request,
    run_part_d_evaluation,
)
from scheduling import (
    RULE_LABELS,
    CSPSolveResult,
    FleetSchedulingProblem,
    ParcelTask,
    build_slot_routes,
    generate_daily_parcels,
    generate_stress_test_parcels,
    solve_backtracking_mrv_fc,
    solve_min_conflicts,
)
from search import (
    DeliverySearchProblem,
    INFORMED_ALGORITHMS,
    SearchResult,
    astar,
    bfs,
    cost as oel_cost,
    greedy_best_first,
    plan as oel_plan,
    ucs,
    weighted_astar,
)
from ui.components.scene_bridge import render_3d_scene
from ui.components.sidebar_controls import render_sidebar_controls
from ui.components.stamp_banner import render_stamp_banner
from ui.payloads import (
    UI_TREE_SEARCH_MAX_EXPANSIONS,
    build_scene_payload,
    run_live_planner,
    run_live_simulation,
)
from ui.state import init_session_state, load_active_instance
from world import (
    Instance,
    ProjectExtension,
    SimulationResult,
    benchmark_cost_map,
    benchmark_scaling,
    build_cost_map_vectorized,
    load_instance,
    load_project_extension,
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


@st.cache_data(show_spinner=False)
def _cached_part_b_search(
    _instance: Instance,
    instance_id: str,
    algorithm: str,
    heuristic: str,
    wa_weight: float,
    dls_depth_limit: int,
    tolls_enabled: bool,
    third_twist_enabled: bool,
    terrain_items: tuple[tuple[str, int], ...],
    start: tuple[int, int],
    delivery_stops: tuple[tuple[int, int], ...],
) -> SearchResult | None:
    """Run and cache the selected Part B planner for responsive Mission Control."""
    del (
        instance_id,
        tolls_enabled,
        third_twist_enabled,
        terrain_items,
        start,
        delivery_stops,
    )
    return run_live_planner(
        instance=_instance,
        algorithm=algorithm,
        dls_depth_limit=dls_depth_limit,
        heuristic=heuristic,
        wa_weight=wa_weight,
    )


@st.cache_data(show_spinner=False)
def _cached_stochastic_simulation(
    _instance: Instance,
    _initial_plan: SearchResult | None,
    instance_id: str,
    slip_probability: float,
    tolls_enabled: bool,
    wind_enabled: bool,
    wind_direction: tuple[int, int],
    third_twist_enabled: bool,
    enable_rival: bool,
    sim_seed: int,
    terrain_items: tuple[tuple[str, int], ...],
    start: tuple[int, int],
    delivery_stops: tuple[tuple[int, int], ...],
) -> SimulationResult:
    """Run and cache a closed-loop stochastic delivery simulation."""
    del (
        instance_id,
        slip_probability,
        tolls_enabled,
        wind_enabled,
        wind_direction,
        third_twist_enabled,
        terrain_items,
        start,
        delivery_stops,
    )
    return run_live_simulation(
        instance=_instance,
        seed=int(sim_seed),
        initial_plan=_initial_plan,
        enable_rival=bool(enable_rival),
    )


@st.cache_data(show_spinner=False)
def _cached_part_c_pruning_benchmark(
    _instance: Instance,
    instance_id: str,
    agent_pos: tuple[int, int],
    rival_pos: tuple[int, int],
    delivered_mask: int,
    budget_left: int,
    max_depth: int,
) -> pd.DataFrame:
    """Compare Minimax vs Alpha-Beta node counts across depths 2..max_depth."""
    del instance_id
    depths = list(range(2, max(2, int(max_depth)) + 1))
    rows = benchmark_minimax_vs_alphabeta(
        _instance,
        agent_pos=agent_pos,
        rival_pos=rival_pos,
        delivered_mask=int(delivered_mask),
        budget_left=int(budget_left),
        depths=depths,
    )
    return pd.DataFrame(
        [
            {
                "Depth": row["depth"],
                "Minimax Score": round(float(row["minimax_score"]), 2),
                "Alpha-Beta Score": round(float(row["alphabeta_score"]), 2),
                "Optimal Match": "Identical" if row["scores_match"] else "Mismatch",
                "Minimax Nodes": row["minimax_nodes"],
                "Alpha-Beta Nodes": row["alphabeta_nodes"],
                "Nodes Saved": row["nodes_saved"],
                "Pruning (%)": round(float(row["pruning_pct"]), 2),
                "Cutoffs": row["cutoffs"],
                "Minimax (ms)": row["minimax_ms"],
                "Alpha-Beta (ms)": row["alphabeta_ms"],
            }
            for row in rows
        ]
    )


def _load_official_part_c_artifacts() -> (
    tuple[EvaluationWeights, pd.DataFrame, pd.DataFrame, pd.DataFrame] | None
):
    """Fast-load stamped official Part C CSV artifacts when already generated."""
    out_dir = Path(_REPO_ROOT) / "outputs" / "part_c"
    tuning_path = out_dir / "eval_weight_tuning.csv"
    summary_path = out_dir / "tournament_summary.csv"
    matches_path = out_dir / "tournament_matches.csv"
    if not (tuning_path.exists() and summary_path.exists() and matches_path.exists()):
        return None
    tuning_df = pd.read_csv(tuning_path, comment="#")
    summary_df = pd.read_csv(summary_path, comment="#")
    matches_df = pd.read_csv(matches_path, comment="#")
    if tuning_df.empty or summary_df.empty or matches_df.empty:
        return None
    top = tuning_df.iloc[0]
    tuned_weights = EvaluationWeights(
        w_tour=float(top["w_tour"]),
        w_threat=float(top["w_threat"]),
        w_hazard=float(top["w_hazard"]),
        w_budget=float(top["w_budget"]),
    )
    return tuned_weights, tuning_df, summary_df, matches_df


def _load_part_e_outputs() -> dict[str, Any]:
    """Load stamped Part E CSVs, run_all manifest, and output figure paths from outputs/."""
    out_root = Path(_REPO_ROOT) / "outputs"
    part_e_dir = out_root / "part_e"

    manifest: dict[str, Any] | None = None
    manifest_path = out_root / "run_all_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = None

    def _read_csv(path: Path) -> pd.DataFrame | None:
        if not path.exists():
            return None
        try:
            df = pd.read_csv(path, comment="#")
            return df if not df.empty else None
        except Exception:
            return None

    return {
        "manifest": manifest,
        "run_all_df": _read_csv(out_root / "run_all_summary.csv"),
        "summary_df": _read_csv(part_e_dir / "part_e_30_scenarios_summary.csv"),
        "ablation_df": _read_csv(part_e_dir / "part_e_ablation_summary.csv"),
        "failure_df": _read_csv(part_e_dir / "part_e_failure_analysis.csv"),
        "ci_fig": part_e_dir / "part_e_30_scenario_ci.png",
        "ablation_fig": part_e_dir / "part_e_ablation_and_failures.png",
        "part_a_fig": out_root / "part_a" / "cost_map_speedup.png",
        "part_b_fig": out_root / "part_b" / "part_b_search_comparison.png",
        "part_c_pruning_fig": out_root / "part_c" / "minimax_vs_alphabeta.png",
        "part_c_tournament_fig": out_root / "part_c" / "tournament_outcomes_ci.png",
        "part_d_fig": out_root / "part_d_comparison.png",
    }


def _run_viva_snapshot(instance: Any, num_rollouts: int = 10) -> dict[str, Any]:
    """Run a fast live Viva check on the active instance (A* + 10 stochastic rollouts)."""
    from world import StochasticSimulator

    prob = DeliverySearchProblem(instance)
    opt_res = astar(prob, "h_dakiya")

    sim = StochasticSimulator(instance, enable_rival=True, max_steps=160)
    seed_base = config.seed_for("viva_snapshot")
    success_count = 0
    captured_count = 0
    slips_total = 0
    replans_total = 0
    for idx in range(num_rollouts):
        sim_res = sim.run(rng=np.random.default_rng(seed_base + idx), initial_plan=opt_res)
        if sim_res.success:
            success_count += 1
        if sim_res.captured:
            captured_count += 1
        slips_total += int(sim_res.slip_count)
        replans_total += int(sim_res.replan_count)

    return {
        "instance_id": instance.instance_id,
        "slip_probability": float(instance.slip_probability),
        "wind_probability": float(instance.wind_probability),
        "toll_budget": int(instance.toll_budget),
        "overrides_applied": list(instance.overrides_applied),
        "astar_success": bool(opt_res.success),
        "astar_cost": int(opt_res.total_cost) if opt_res.success else None,
        "astar_nodes": int(opt_res.nodes_expanded),
        "astar_runtime_ms": round(float(opt_res.runtime_ms), 2),
        "num_rollouts": num_rollouts,
        "rollout_success_pct": round((success_count / num_rollouts) * 100.0, 1),
        "capture_rate_pct": round((captured_count / num_rollouts) * 100.0, 1),
        "mean_slips": round(slips_total / num_rollouts, 2),
        "mean_replans": round(replans_total / num_rollouts, 2),
    }


def _trace_to_dataframe(sra_trace: tuple[Any, ...]) -> pd.DataFrame:
    """Convert an SRA trace tuple into a display DataFrame for Tab 3."""
    return pd.DataFrame(
        [
            {
                "Step": step.step_index,
                "Sense": step.sense,
                "Reason (Thought)": step.reason,
                "Action": (
                    f"{step.action_tool}({step.action_args})"
                    if step.action_tool
                    else "final_response"
                ),
                "Validator": step.validator_status,
                "Observation": step.observation,
                "Time (ms)": round(step.elapsed_ms, 2),
            }
            for step in sra_trace
        ]
    )


def _load_official_part_d_artifacts() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Fast-load stamped Part D 20-request CSV artifacts when already generated."""
    out_dir = Path(_REPO_ROOT) / "outputs"
    comp_path = out_dir / "part_d_comparison.csv"
    reqs_path = out_dir / "part_d_20_requests.csv"
    if not (comp_path.exists() and reqs_path.exists()):
        return None
    comp_df = pd.read_csv(comp_path, comment="#")
    reqs_df = pd.read_csv(reqs_path, comment="#")
    if comp_df.empty or reqs_df.empty:
        return None
    return comp_df, reqs_df


@st.cache_data(show_spinner=False)
def _cached_single_part_d_replay(
    _instance: Instance,
    instance_id: str,
    selected_req_id: str,
    traces_mtime: float,
    tolls_enabled: bool,
    wind_enabled: bool,
    third_twist_enabled: bool,
    terrain_items: tuple[tuple[str, int], ...],
    start: tuple[int, int],
    delivery_stops: tuple[tuple[int, int], ...],
) -> tuple[DispatcherResult, DispatcherResult, str]:
    """Replay a single request's Raw & Validated turns live on ``_instance``."""
    del (
        instance_id,
        traces_mtime,
        tolls_enabled,
        wind_enabled,
        third_twist_enabled,
        terrain_items,
        start,
        delivery_stops,
    )
    return replay_single_recorded_request(selected_req_id, _instance)


@st.cache_data(show_spinner="Evaluating 20 Part D requests across Direct / Raw LLM / Validated LLM...")
def _cached_part_d_evaluation(
    _instance: Instance,
    instance_id: str,
    traces_mtime: float,
    tolls_enabled: bool,
    wind_enabled: bool,
    third_twist_enabled: bool,
    terrain_items: tuple[tuple[str, int], ...],
    start: tuple[int, int],
    delivery_stops: tuple[tuple[int, int], ...],
) -> PartDBenchmarkBundle | None:
    """Run deterministic offline replay of the 20 Part D benchmark requests."""
    del (
        instance_id,
        traces_mtime,
        tolls_enabled,
        wind_enabled,
        third_twist_enabled,
        terrain_items,
        start,
        delivery_stops,
    )
    if not DEFAULT_RECORDED_TRACES_PATH.exists():
        return None
    return run_part_d_evaluation(_instance, live_llm=False)


@st.cache_data(show_spinner="Running Part C weight tuning & 30-game tournament...")
def _cached_part_c_tournament(
    _instance: Instance,
    instance_id: str,
    slip_probability: float,
    tolls_enabled: bool,
    wind_enabled: bool,
    third_twist_enabled: bool,
    terrain_items: tuple[tuple[str, int], ...],
    nonce: int,
) -> tuple[EvaluationWeights, pd.DataFrame, pd.DataFrame, pd.DataFrame, float, float]:
    """Run live weight grid search + 30-game tournament on the active instance."""
    del (
        instance_id,
        slip_probability,
        tolls_enabled,
        wind_enabled,
        third_twist_enabled,
        terrain_items,
        nonce,
    )
    tuning_res = tune_evaluation_weights(_instance, baseline_weights=BASELINE_EVAL_WEIGHTS)
    tourney_res = run_tournament(
        _instance,
        num_games=30,
        baseline_weights=BASELINE_EVAL_WEIGHTS,
        tuned_weights=tuning_res.best_weights,
    )
    return (
        tuning_res.best_weights,
        tuning_res.candidates_df,
        tourney_res.summary_df,
        tourney_res.matches_df,
        tuning_res.runtime_s,
        tourney_res.runtime_s,
    )


@st.cache_data(show_spinner="Comparing Part B algorithms on active city...")
def _cached_part_b_comparison(
    _instance: Instance,
    instance_id: str,
    wa_weight: float,
    tolls_enabled: bool,
    third_twist_enabled: bool,
    terrain_items: tuple[tuple[str, int], ...],
    start: tuple[int, int],
    delivery_stops: tuple[tuple[int, int], ...],
) -> pd.DataFrame:
    """Benchmark BFS, UCS, Greedy, A* (3 heuristics), and Weighted A* for Tab 1."""
    del (
        instance_id,
        tolls_enabled,
        third_twist_enabled,
        terrain_items,
        start,
        delivery_stops,
    )
    prob = DeliverySearchProblem(_instance)
    ucs_res = ucs(prob)
    opt_cost = ucs_res.total_cost

    suite: list[tuple[str, str, SearchResult]] = [
        ("BFS", "-", bfs(prob)),
        ("UCS", "-", ucs_res),
        ("Greedy Best-First", "h_dakiya", greedy_best_first(prob, heuristic="h_dakiya")),
        ("A*", "h_manhattan", astar(prob, heuristic="h_manhattan")),
        ("A*", "h_farthest", astar(prob, heuristic="h_farthest")),
        ("A*", "h_dakiya", astar(prob, heuristic="h_dakiya")),
        (f"Weighted A* (w={wa_weight:.2f})", "h_dakiya", weighted_astar(prob, heuristic="h_dakiya", weight=wa_weight)),
    ]

    rows: list[dict[str, object]] = []
    for planner_name, h_name, res in suite:
        gap_str = "—"
        if res.success and opt_cost > 0:
            gap_pct = ((res.total_cost - opt_cost) / opt_cost) * 100.0
            gap_str = f"{gap_pct:.2f}%"
        rows.append(
            {
                "Planner": planner_name,
                "Heuristic": h_name,
                "Success": res.success,
                "Total Cost": res.total_cost if res.success else "—",
                "Opt Gap": gap_str,
                "Steps": res.path_length if res.success else "—",
                "Nodes Expanded": res.nodes_expanded,
                "Runtime (ms)": round(res.runtime_ms, 2),
                "Peak Mem (KB)": round(res.peak_memory_kb, 1),
                "Toll Used": res.budget_used if res.success and _instance.toll_gates else 0,
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def _cached_project_parcels(
    _instance: Instance,
    _ext: ProjectExtension,
    instance_id: str,
    dataset: str,
) -> tuple[ParcelTask, ...]:
    del instance_id
    if dataset == "Stress-Test (139)":
        return generate_stress_test_parcels(_instance, _ext)
    return generate_daily_parcels(_instance, _ext)


@st.cache_data(show_spinner=False)
def _cached_csp_solve(
    _instance: Instance,
    _ext: ProjectExtension,
    _parcels: tuple[ParcelTask, ...],
    instance_id: str,
    dataset: str,
    solver_name: str,
) -> CSPSolveResult:
    del instance_id, dataset
    problem = FleetSchedulingProblem(_instance, _ext, _parcels)
    if solver_name == "Backtracking (MRV+FC)":
        return solve_backtracking_mrv_fc(problem)
    return solve_min_conflicts(problem)


@st.cache_data(show_spinner=False)
def _cached_slot_routes(
    _instance: Instance,
    _ext: ProjectExtension,
    _parcels: tuple[ParcelTask, ...],
    schedule_items: tuple[tuple[str, tuple[int, int]], ...],
    slot: int,
    instance_id: str,
) -> list[dict[str, Any]]:
    del instance_id
    problem = FleetSchedulingProblem(_instance, _ext, _parcels)
    routes = build_slot_routes(problem, dict(schedule_items), slot)
    colors = {0: "#10b981", 1: "#f59e0b", 2: "#a855f7"}
    return [
        {
            "vehicle_id": v_id,
            "name": f"V{v_id}",
            "color": colors.get(v_id, "#38bdf8"),
            "path": [[r, c] for r, c in res.path],
            "total_cost": int(res.total_cost),
            "steps": int(res.path_length),
        }
        for v_id, res in sorted(routes.items())
        if res.success and res.path
    ]


def _render_control_tower_header(project_ext: ProjectExtension) -> None:
    """Render the Control Tower fleet, capacity, and disruption summary header."""
    m_cols = st.columns(6)
    m_cols[0].metric("Fleet Size", f"{project_ext.fleet_size} vehicles")
    m_cols[1].metric("Slot Capacity", f"{project_ext.vehicle_capacity} / trip")
    m_cols[2].metric("Daily / Stress", f"{project_ext.parcels_per_day} / {project_ext.stress_test_parcels}")
    m_cols[3].metric("Horizon", f"{project_ext.horizon_slots} slots")
    m_cols[4].metric("Charging Bays", f"{project_ext.charging_bays} at depot")
    m_cols[5].metric("Risk Factor λ", f"{project_ext.risk_lambda:.2f}")

    cap_badges = " | ".join(
        f"**V{idx}**: `[{', '.join(caps)}]`"
        for idx, caps in enumerate(project_ext.vehicle_capabilities)
    )
    st.markdown(f"**Fleet Capabilities:** {cap_badges}")

    disruption_labels = " | ".join(
        f"Slot {d.slot}: `{d.event_type}` (target={d.target})"
        for d in project_ext.disruptions
    )
    st.warning(f"**Scheduled Disruptions:** {disruption_labels}")


def _render_control_tower_tabs(
    active_instance: Instance,
    project_ext: ProjectExtension,
    parcels: tuple[ParcelTask, ...],
    csp_result: CSPSolveResult,
    slot_routes: list[dict[str, Any]],
) -> None:
    """Render the 4 Smart City Delivery Control Tower tabs."""
    tab_csp, tab_bn, tab_tower, tab_disp = st.tabs(
        [
            "Fleet Schedule (Task 2)",
            "Risk & BN (Task 3)",
            "Daily Tower & C0/C1/C2 (Task 4)",
            "4-Tool LLM Dispatcher (Task 4)",
        ]
    )

    with tab_csp:
        st.subheader("Task 2 — Fleet Scheduling CSP Model & 6-Constraint Matrix")
        ds_col, stat1, stat2, stat3 = st.columns([2, 1, 1, 1])
        ds_col.radio(
            "Workload Dataset",
            options=["Daily (35)", "Stress-Test (139)"],
            horizontal=True,
            key="ui_csp_dataset",
        )
        n_std = sum(1 for p in parcels if p.parcel_class == "standard")
        n_haz = sum(1 for p in parcels if p.parcel_class == "hazmat")
        n_frag = sum(1 for p in parcels if p.parcel_class == "fragile")
        stat1.metric("Standard (Blue)", str(n_std))
        stat2.metric("Hazmat (Crimson)", str(n_haz))
        stat3.metric("Fragile (Violet)", str(n_frag))

        problem = FleetSchedulingProblem(active_instance, project_ext, parcels)
        cap_rows = [
            {
                "Vehicle": v.name,
                "Standard": "Yes" if "standard" in v.capabilities else "No",
                "Hazmat": "Yes" if "hazmat" in v.capabilities else "No",
                "Fragile": "Yes" if "fragile" in v.capabilities else "No",
                "Slot Capacity": v.capacity,
                "Wave Toll Allowance": v.toll_allowance,
            }
            for v in problem.vehicles
        ]
        rule_rows = [
            {"Rule ID": code, "Formal CSP Constraint": desc}
            for code, desc in RULE_LABELS.items()
        ]
        c_left, c_right = st.columns(2)
        with c_left:
            st.caption("Fleet Capability & Allowance Matrix")
            st.dataframe(pd.DataFrame(cap_rows), use_container_width=True, hide_index=True)
        with c_right:
            st.caption("Formal Constraints (a)–(f)")
            st.dataframe(pd.DataFrame(rule_rows), use_container_width=True, hide_index=True)

        parcel_rows = [
            {
                "Parcel": p.parcel_id,
                "Class": p.parcel_class,
                "Drop Cell": f"({p.destination[0]}, {p.destination[1]})",
                "Time Window": f"[{p.window_start}, {p.window_end}]",
                "Depot A* Cost": round(p.depot_cost, 1),
                "Est. Toll": p.estimated_toll,
            }
            for p in parcels
        ]
        st.caption(f"Generated Parcel Queue ({len(parcels)} parcels)")
        st.dataframe(pd.DataFrame(parcel_rows), use_container_width=True, hide_index=True, height=240)

        st.divider()
        st.subheader("Live CSP Solver, Vehicle × Slot Gantt & 3D Slot Routes")
        s_col1, s_col2 = st.columns([2, 1])
        s_col1.radio(
            "From-Scratch CSP Solver",
            options=["Min-Conflicts", "Backtracking (MRV+FC)"],
            horizontal=True,
            key="ui_csp_solver",
        )
        selected_slot = int(
            s_col2.selectbox(
                "3D Route Slot",
                options=list(range(project_ext.horizon_slots)),
                format_func=lambda s: f"Slot {s}",
                key="ui_csp_selected_slot",
            )
        )

        ver = csp_result.verification
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Status", "Solved" if csp_result.solved else ("Timed Out" if csp_result.timed_out else "Partial"))
        k2.metric("Violations", str(len(ver.violations)))
        k3.metric("Assignments Tried", f"{csp_result.assignments_tried:,}")
        k4.metric("Backtracks", f"{csp_result.backtracks:,}")
        k5.metric("Runtime", f"{csp_result.runtime_ms:.1f} ms")

        if not csp_result.solved and ver.violations:
            st.warning(f"Remaining constraint violations: {ver.counts_by_rule}")

        # Build 3x10 Vehicle x Slot Gantt matrix
        parcel_map = {p.parcel_id: p for p in parcels}
        gantt_rows: list[dict[str, Any]] = []
        for v in problem.vehicles:
            row: dict[str, Any] = {"Vehicle": f"{v.name} ({'/'.join(c[0].upper() for c in v.capabilities)})"}
            for s in range(project_ext.horizon_slots):
                wave = [
                    parcel_map[pid]
                    for pid, (vid, sl) in csp_result.schedule.items()
                    if vid == v.vehicle_id and sl == s and pid in parcel_map
                ]
                if not wave:
                    row[f"S{s}"] = "—"
                else:
                    c_s = sum(1 for p in wave if p.parcel_class == "standard")
                    c_h = sum(1 for p in wave if p.parcel_class == "hazmat")
                    c_f = sum(1 for p in wave if p.parcel_class == "fragile")
                    row[f"S{s}"] = f"{len(wave)} ({c_s}S/{c_h}H/{c_f}F)"
            gantt_rows.append(row)
        bay_row: dict[str, Any] = {"Vehicle": "Charging Bays Used"}
        for s in range(project_ext.horizon_slots):
            bay_row[f"S{s}"] = f"{ver.slot_bays_used.get(s, 0)}/{problem.active_charging_bays(s)}"
        gantt_rows.append(bay_row)
        st.caption("Vehicle × Slot Dispatch Gantt Matrix")
        st.dataframe(pd.DataFrame(gantt_rows), use_container_width=True, hide_index=True)

        if slot_routes:
            route_summary = " | ".join(
                f"**{r['name']}**: {r['steps']} steps (cost {r['total_cost']})"
                for r in slot_routes
            )
            st.success(f"3D Viewport tracing **Slot {selected_slot}** routes: {route_summary}")
        else:
            st.info(f"No vehicles scheduled to depart in Slot {selected_slot}.")

        with st.expander("OEL Core Facade Quick Check (search.plan & search.cost)", expanded=False):
            c1, c2, c3 = st.columns(3)
            goal_idx = c1.selectbox(
                "Sample Goal Stop",
                options=list(range(len(active_instance.delivery_stops))),
                format_func=lambda i: f"Stop {i}: {active_instance.delivery_stops[i]}",
            )
            target_cell = active_instance.delivery_stops[int(goal_idx)]
            pair_cost = oel_cost(active_instance.start, target_cell, instance=active_instance)
            plan_res = oel_plan(active_instance.start, active_instance.delivery_stops, instance=active_instance)
            c2.metric(f"cost({active_instance.start}, {target_cell})", f"{pair_cost:.1f}")
            c3.metric("Full Multi-Stop plan() Cost", f"{plan_res.total_cost} ({plan_res.path_length} steps)")

        st.divider()
        st.subheader("Task 2 Benchmark — Daily (35) vs Stress-Test (139) Scalability")
        bench_dir = Path(config.OUTPUT_DIR) / "project" / "task2"
        bench_csv = bench_dir / "task2_csp_comparison.csv"
        bench_png = bench_dir / "task2_csp_comparison.png"

        b_col1, b_col2 = st.columns([2, 1])
        b_col1.caption(f"Stamped Output Stamp: `{config.STAMP}`")
        if b_col2.button("Run Live Task 2 Benchmark", key="ui_run_task2_bench_btn", type="primary"):
            with st.spinner("Running 2×2 Task 2 CSP benchmark (MRV+FC & Min-Conflicts on 35 & 139 parcels)..."):
                run_task2_csp(instance=active_instance, extension=project_ext, output_dir=bench_dir)
            st.success("Task 2 benchmark completed and stamped artifacts updated.")

        if bench_csv.exists():
            bench_df = pd.read_csv(bench_csv, comment="#")
            st.dataframe(bench_df, use_container_width=True, hide_index=True)
            if bench_png.exists():
                st.image(str(bench_png), caption="Task 2 Log-Scale Runtime & Assignments Tried Comparison", use_container_width=True)
            with st.expander("Algorithmic Trade-off Analysis (MRV+FC vs Min-Conflicts)", expanded=False):
                st.markdown(
                    "- **Backtracking (MRV + Forward Checking):** Guarantees completeness on feasible instances "
                    "by pruning invalid `(vehicle, slot)` pairs early; solves **Daily (35)** cleanly with 0 violations, "
                    "but hits exponential thrashing under **Stress-Test (139/140 capacity)** coupling.\n"
                    "- **Min-Conflicts Local Search:** Starts with a full capability-feasible assignment and applies "
                    "load-aware moves, 2-parcel swaps, and restarts; solves both **35** and **139** parcels with 0 violations."
                )
        else:
            st.info(
                "No precomputed Task 2 benchmark found yet. Click **Run Live Task 2 Benchmark** "
                "or run `python experiments/exp_task2_csp.py`."
            )

    with tab_bn:
        st.subheader("Delivery Risk Bayesian Network (Task 3)")
        bn_cache_key = (active_instance.instance_id, tuple(project_ext.bn_extra_causes))
        if (
            "project_bn" not in st.session_state
            or st.session_state.get("project_bn_key") != bn_cache_key
        ):
            st.session_state["project_bn"] = build_delivery_risk_bn(
                active_instance, project_ext, num_runs=2500, alpha=1.0, seed=42
            )
            st.session_state["project_bn_key"] = bn_cache_key

        bn_col_ctrl1, bn_col_ctrl2 = st.columns([3, 1])
        with bn_col_ctrl1:
            st.caption(
                f"6-Node DAG (`weather`, `rush_hour`, `roadworks`, `sensor_outage` → `congestion` → `delay`) | "
                f"BN Extra Causes: `{list(project_ext.bn_extra_causes)}` | Risk λ = `{project_ext.risk_lambda}`"
            )
        with bn_col_ctrl2:
            if st.button("Re-run 2,500-Run Simulator", key="ui_rerun_bn_sim_btn", use_container_width=True):
                with st.spinner("Running 2,500 stochastic corridor simulations..."):
                    bn_new = build_delivery_risk_bn(
                        active_instance, project_ext, num_runs=2500, alpha=1.0, seed=42
                    )
                    export_bn_artifacts(bn_new)
                    st.session_state["project_bn"] = bn_new
                    st.session_state["project_bn_key"] = bn_cache_key
                st.success("Estimated CPTs from N = 2,500 runs and exported stamped artifacts.")

        bn_model = st.session_state["project_bn"]
        m_bn1, m_bn2, m_bn3, m_bn4 = st.columns(4)
        m_bn1.metric("Simulator Trials", f"N = {bn_model.num_runs:,} runs")
        m_bn2.metric("Empirical Delay Rate", f"{bn_model.delay_rate:.1%}")
        m_bn3.metric("Mean Corridor Cost", f"{bn_model.mean_corridor_cost:.2f}")
        m_bn4.metric("Laplace Smoothing", f"α = {bn_model.alpha:g}")

        dag_col, cpt_col = st.columns([1.05, 1.0])
        with dag_col:
            fig_bn = render_bn_dag_figure(bn_model)
            st.pyplot(fig_bn, use_container_width=True)
            plt.close(fig_bn)
        with cpt_col:
            selected_node = st.selectbox(
                "Interactive CPT Inspector",
                list(bn_model.nodes),
                index=len(bn_model.nodes) - 1,
                key="ui_bn_cpt_node",
            )
            cpt_obj = bn_model.cpts[selected_node]
            parent_text = ", ".join(cpt_obj.parents) if cpt_obj.parents else "None (Root Prior)"
            st.caption(f"Parents of `{selected_node}`: `{parent_text}` | States: `{list(cpt_obj.states)}`")
            cpt_df = cpt_obj.to_dataframe()
            st.dataframe(cpt_df, use_container_width=True, hide_index=True)
            st.caption("All CPT conditional rows normalized to 1.000000 (±1e-9).")

        st.divider()
        st.markdown("#### Live `pgmpy` Exact Inference, Explaining Away & From-Scratch Rejection Sampling")
        ev_c1, ev_c2, ev_c3, ev_c4, ev_c5 = st.columns([1, 1, 1, 1, 1.3])
        with ev_c1:
            ev_weather = st.selectbox("Weather", ["Any", "Clear", "Rain"], index=1, key="ui_bn_ev_weather")
        with ev_c2:
            ev_rush = st.selectbox("Rush Hour", ["Any", "OffPeak", "Peak"], index=1, key="ui_bn_ev_rush")
        with ev_c3:
            ev_road = st.selectbox("Roadworks", ["Any", "Inactive", "Active"], index=0, key="ui_bn_ev_road")
        with ev_c4:
            ev_outage = st.selectbox("Sensor Outage", ["Any", "Ok", "Outage"], index=0, key="ui_bn_ev_outage")
        with ev_c5:
            st.write("")
            st.checkbox(
                "Risk-Aware Corridor Overlay (3D)",
                value=bool(st.session_state.get("ui_show_risk_overlay", False)),
                key="ui_show_risk_overlay",
                help="Render translucent amber/red P(delay) heatmap tiles and Baseline vs Risk-Aware (λ=1.73) detour in 3D.",
            )

        live_ev: dict[str, str] = {}
        if ev_weather != "Any":
            live_ev["weather"] = ev_weather
        if ev_rush != "Any":
            live_ev["rush_hour"] = ev_rush
        if ev_road != "Any":
            live_ev["roadworks"] = ev_road
        if ev_outage != "Any":
            live_ev["sensor_outage"] = ev_outage

        bn_inf_key = (bn_cache_key, tuple(sorted(live_ev.items())))
        if st.session_state.get("project_bn_inf_key") != bn_inf_key:
            exact_delay = exact_query(bn_model, "delay", live_ev)
            rej_bench = benchmark_rejection_vs_exact(
                bn_model, "delay", live_ev, sample_counts=(1000, 100000), seed=42
            )
            exp_away = explaining_away_analysis(bn_model)
            p_delay_map, _ = build_risk_multiplier_map(
                bn_model,
                active_instance,
                evidence=live_ev,
                risk_lambda=project_ext.risk_lambda,
            )
            detour_info = find_risk_detour_case(
                active_instance, project_ext, bn_model, p_delay_map=p_delay_map
            )
            st.session_state["project_bn_inf_key"] = bn_inf_key
            st.session_state["project_bn_inf_cache"] = (
                exact_delay,
                rej_bench,
                exp_away,
                p_delay_map,
                detour_info,
            )
        else:
            exact_delay, rej_bench, exp_away, p_delay_map, detour_info = st.session_state[
                "project_bn_inf_cache"
            ]

        inf_c1, inf_c2, inf_c3, inf_c4 = st.columns(4)
        inf_c1.metric("Exact P(delay=Delayed)", f"{exact_delay['Delayed']:.4f}")
        inf_c2.metric(
            "Rejection 1k P(Delayed)",
            f"{rej_bench[0]['approx_probs']['Delayed']:.4f}",
            delta=f"err {abs(rej_bench[0]['approx_probs']['Delayed'] - exact_delay['Delayed']):.4f}",
            delta_color="inverse",
        )
        inf_c3.metric(
            "Rejection 100k P(Delayed)",
            f"{rej_bench[1]['approx_probs']['Delayed']:.4f}",
            delta=f"err {abs(rej_bench[1]['approx_probs']['Delayed'] - exact_delay['Delayed']):.4f}",
            delta_color="inverse",
        )
        inf_c4.metric(
            "Explaining Away (Rain | Delay, Roadworks)",
            f"{exp_away['p_rain_given_delay_and_roadworks']:.4f}",
            delta=f"{exp_away['delta']:+.4f} vs {exp_away['p_rain_given_delay']:.4f}",
        )

        if detour_info.get("detour_found"):
            st.success(
                f"Risk-Aware Detour Verified (`{detour_info['start']}` → `{detour_info['stop']}`): "
                f"Baseline A* (λ=0) = `{detour_info['baseline_cost']:.2f}` ({detour_info['baseline_steps']} steps, "
                f"mean P(delay)={detour_info['baseline_mean_p_delay']:.3f}) vs "
                f"Risk-Aware A* (λ={project_ext.risk_lambda}) = `{detour_info['risk_aware_cost']:.2f}` "
                f"({detour_info['risk_aware_steps']} steps, mean P(delay)={detour_info['risk_aware_mean_p_delay']:.3f})."
            )

    with tab_tower:
        st.subheader("Daily Control Tower Loop & C0 vs C1 vs C2 Evaluation (Task 4)")
        st.info(
            f"10-slot horizon with {len(project_ext.disruptions)} scheduled disruptions. "
            "Sprint P07 & P09 will add animated 3-vehicle 3D replay and 15-day C0/C1/C2 95% CI benchmarks."
        )

    with tab_disp:
        st.subheader("4-Tool Control Tower LLM Dispatcher (Task 4)")
        st.info(
            "Sprint P08 will wire mode-aware 4-tool registration (`plan_route`, `simulate`, `reschedule`, `query_risk`), "
            "pre-execution state validation, and 12+ natural-language request audits."
        )


def main() -> None:
    """Render the Single-Screen 3D Mission Control interface."""
    base_instance = load_instance()
    init_session_state(st.session_state, base_instance)
    render_sidebar_controls(base_instance)

    active_instance = load_active_instance(st.session_state)
    render_stamp_banner(active_instance)

    mode_col, _ = st.columns([2, 3])
    with mode_col:
        app_mode = st.radio(
            "Mission Mode",
            options=["Control Tower Mode", "OEL Mode"],
            horizontal=True,
            key="ui_app_mode",
            label_visibility="collapsed",
        )
    is_control_tower = app_mode == "Control Tower Mode"
    project_ext = load_project_extension() if is_control_tower else None
    project_parcels: tuple[ParcelTask, ...] = ()
    project_parcel_dicts: list[dict[str, Any]] = []
    csp_solve_result: CSPSolveResult | None = None
    slot_vehicle_routes: list[dict[str, Any]] = []
    if is_control_tower and project_ext is not None:
        _render_control_tower_header(project_ext)
        selected_dataset = str(st.session_state.get("ui_csp_dataset", "Daily (35)"))
        selected_solver = str(st.session_state.get("ui_csp_solver", "Min-Conflicts"))
        selected_slot = int(st.session_state.get("ui_csp_selected_slot", 0))
        project_parcels = _cached_project_parcels(
            active_instance,
            project_ext,
            active_instance.instance_id,
            selected_dataset,
        )
        project_parcel_dicts = [
            {
                "parcel_id": p.parcel_id,
                "row": p.destination[0],
                "col": p.destination[1],
                "parcel_class": p.parcel_class,
            }
            for p in project_parcels
        ]
        csp_solve_result = _cached_csp_solve(
            active_instance,
            project_ext,
            project_parcels,
            active_instance.instance_id,
            selected_dataset,
            selected_solver,
        )
        slot_vehicle_routes = _cached_slot_routes(
            active_instance,
            project_ext,
            project_parcels,
            tuple(sorted(csp_solve_result.schedule.items())),
            selected_slot,
            active_instance.instance_id,
        )

    active_algo = str(st.session_state["ui_algorithm"])
    active_heuristic = str(st.session_state["ui_heuristic"])
    wa_weight = float(st.session_state["ui_wa_weight"])
    dls_limit = int(st.session_state["ui_dls_depth_limit"])
    search_result = _cached_part_b_search(
        active_instance,
        active_instance.instance_id,
        active_algo,
        active_heuristic,
        wa_weight,
        dls_limit,
        bool(st.session_state["ui_tolls_enabled"]),
        bool(st.session_state["ui_third_twist_enabled"]),
        tuple(sorted(active_instance.terrain_cost.items())),
        active_instance.start,
        active_instance.delivery_stops,
    )

    live_sim_enabled = bool(st.session_state.get("ui_live_simulation", True))
    enable_rival = bool(st.session_state.get("ui_enable_rival", True))
    sim_seed = int(st.session_state.get("ui_sim_seed", 42))
    replay_seed = st.session_state.get("ui_part_c_replay_seed")
    replay_strategy = str(st.session_state.get("ui_part_c_replay_strategy", "Tuned Hybrid"))
    replay_game_num = st.session_state.get("ui_part_c_replay_game")
    replay_weights_dict = st.session_state.get("ui_part_c_replay_weights")

    sim_initial_plan = (
        search_result
        if (search_result is not None and active_algo == "A*" and active_heuristic == "h_dakiya")
        else None
    )
    sim_result: SimulationResult | None = None
    payload_tolls_enabled = bool(st.session_state["ui_tolls_enabled"])
    payload_wind_enabled = bool(st.session_state["ui_wind_enabled"])
    payload_third_twist_enabled = bool(st.session_state["ui_third_twist_enabled"])
    llm_viewport_active = bool(st.session_state.get("ui_llm_viewport_active", False))
    llm_state_result = st.session_state.get("ui_llm_result")

    if replay_seed is not None:
        tuned_w = (
            EvaluationWeights(**replay_weights_dict)
            if isinstance(replay_weights_dict, dict)
            else BASELINE_EVAL_WEIGHTS
        )
        sim_result = replay_tournament_match(
            active_instance,
            seed=int(replay_seed),
            strategy=replay_strategy,
            baseline_weights=BASELINE_EVAL_WEIGHTS,
            tuned_weights=tuned_w,
        )
        banner_col, btn_col = st.columns([5, 1])
        banner_col.info(
            f"**3D Match Replay Active:** Tournament Game #{replay_game_num} | "
            f"Strategy: **{replay_strategy}** | Seed `{replay_seed}` | "
            f"{'Delivered Safely' if (sim_result.success and not sim_result.captured) else (sim_result.failure_reason or 'Stopped')}"
        )
        if btn_col.button("Exit Match Replay", use_container_width=True):
            st.session_state["ui_part_c_replay_game"] = None
            st.session_state["ui_part_c_replay_seed"] = None
            st.session_state["ui_part_c_replay_weights"] = None
            st.rerun()
    elif llm_viewport_active and isinstance(llm_state_result, DispatcherResult):
        if llm_state_result.last_search_result is not None:
            search_result = llm_state_result.last_search_result
        sim_result = llm_state_result.last_simulation_result
        if llm_state_result.effective_tolls_enabled is not None:
            payload_tolls_enabled = bool(llm_state_result.effective_tolls_enabled)
        if llm_state_result.effective_wind_enabled is not None:
            payload_wind_enabled = bool(llm_state_result.effective_wind_enabled)
        if llm_state_result.effective_third_twist_enabled is not None:
            payload_third_twist_enabled = bool(llm_state_result.effective_third_twist_enabled)

        banner_col, btn_col = st.columns([5, 1])
        banner_col.info(
            f"**LLM Dispatch Active in 3D Viewport:** `{llm_state_result.prompt}` | "
            f"Mode: **{llm_state_result.mode}** | "
            f"Validator: **{'ON' if llm_state_result.use_validator else 'OFF'}**"
        )
        if btn_col.button("Exit LLM Dispatch", use_container_width=True):
            st.session_state["ui_llm_viewport_active"] = False
            st.rerun()
    elif live_sim_enabled:
        sim_result = _cached_stochastic_simulation(
            active_instance,
            sim_initial_plan,
            active_instance.instance_id,
            float(active_instance.slip_probability),
            bool(st.session_state["ui_tolls_enabled"]),
            bool(st.session_state["ui_wind_enabled"]),
            active_instance.wind_direction,
            bool(st.session_state["ui_third_twist_enabled"]),
            enable_rival,
            sim_seed,
            tuple(sorted(active_instance.terrain_cost.items())),
            active_instance.start,
            active_instance.delivery_stops,
        )

    project_risk_overlay: dict[str, Any] | None = None
    if is_control_tower and project_ext is not None and st.session_state.get("ui_show_risk_overlay", False):
        bn_overlay = st.session_state.get("project_bn")
        if bn_overlay is None:
            bn_overlay = build_delivery_risk_bn(
                active_instance, project_ext, num_runs=2500, alpha=1.0, seed=42
            )
            st.session_state["project_bn"] = bn_overlay
        ev_overlay: dict[str, str] = {}
        if st.session_state.get("ui_bn_ev_weather", "Clear") != "Any":
            ev_overlay["weather"] = str(st.session_state.get("ui_bn_ev_weather", "Clear"))
        if st.session_state.get("ui_bn_ev_rush", "OffPeak") != "Any":
            ev_overlay["rush_hour"] = str(st.session_state.get("ui_bn_ev_rush", "OffPeak"))
        if st.session_state.get("ui_bn_ev_road", "Any") != "Any":
            ev_overlay["roadworks"] = str(st.session_state["ui_bn_ev_road"])
        if st.session_state.get("ui_bn_ev_outage", "Any") != "Any":
            ev_overlay["sensor_outage"] = str(st.session_state["ui_bn_ev_outage"])

        p_delay_ov, _ = build_risk_multiplier_map(
            bn_overlay,
            active_instance,
            evidence=ev_overlay,
            risk_lambda=project_ext.risk_lambda,
        )
        detour_ov = find_risk_detour_case(
            active_instance, project_ext, bn_overlay, p_delay_map=p_delay_ov
        )
        heatmap_cells = [
            {"row": int(r), "col": int(c), "p_delay": round(float(p_delay_ov[r, c]), 4)}
            for r in range(active_instance.grid_size)
            for c in range(active_instance.grid_size)
            if int(active_instance.grid[r, c]) >= 0 and float(p_delay_ov[r, c]) > 0.25
        ]
        project_risk_overlay = {
            "heatmap_cells": heatmap_cells,
            "baseline_path": detour_ov.get("baseline_path", []),
            "risk_aware_path": detour_ov.get("risk_aware_path", []),
        }

    payload = build_scene_payload(
        instance=active_instance,
        algorithm=active_algo,
        tolls_enabled=payload_tolls_enabled,
        wind_enabled=payload_wind_enabled,
        third_twist_enabled=payload_third_twist_enabled,
        show_search_wave=st.session_state["ui_show_search_wave"],
        show_rival_lookahead=st.session_state["ui_show_rival_lookahead"],
        search_result=search_result,
        simulation_result=sim_result,
        dls_depth_limit=dls_limit,
        heuristic=active_heuristic,
        wa_weight=wa_weight,
        project_mode=is_control_tower,
        project_extension=project_ext,
        project_parcels=project_parcel_dicts if is_control_tower else None,
        project_vehicle_routes=slot_vehicle_routes if is_control_tower else None,
        project_risk_overlay=project_risk_overlay,
    )

    render_3d_scene(payload, height=660)

    if is_control_tower and project_ext is not None and csp_solve_result is not None:
        _render_control_tower_tabs(
            active_instance,
            project_ext,
            project_parcels,
            csp_solve_result,
            slot_vehicle_routes,
        )
        return

    tab_search, tab_rival, tab_llm, tab_metrics = st.tabs(
        [
            "Route Search (Part B)",
            "Rival & Tournament (Part C)",
            "LLM Dispatcher (Part D)",
            "Metrics & Reproducibility (Part E)",
        ]
    )

    with tab_search:
        if search_result is None:
            st.info(
                f"Active planner: **{active_algo}**. "
                "Displaying a BFS grid-connectivity preview."
            )
        else:
            heuristic_tag = f" | Heuristic: `{active_heuristic}`" if active_algo in INFORMED_ALGORITHMS else ""
            weight_tag = f" | w = `{wa_weight:.2f}`" if active_algo == "Weighted A*" else ""
            if search_result.success:
                st.success(
                    f"**LIVE — {search_result.algorithm}**{heuristic_tag}{weight_tag} found a valid multi-stop "
                    f"delivery tour across all {len(active_instance.delivery_stops)} stops."
                )
            else:
                st.warning(
                    f"**LIVE — {search_result.algorithm}** terminated before completing all stops "
                    f"(`{search_result.failure_reason}`, UI tree cap = {UI_TREE_SEARCH_MAX_EXPANSIONS:,} expansions). "
                    "Its real partial 3D search frontier is highlighted above."
                )

            s1, s2, s3, s4, s5, s6 = st.columns(6)
            s1.metric("Total Cost", f"{search_result.total_cost}" if search_result.success else "—")
            s2.metric("Path Steps", f"{search_result.path_length}" if search_result.success else "—")
            s3.metric("Nodes Expanded", f"{search_result.nodes_expanded:,}")
            s4.metric("Runtime", f"{search_result.runtime_ms:.2f} ms")
            s5.metric("Peak Memory", f"{search_result.peak_memory_kb:.1f} KB")
            s6.metric(
                "Toll Budget Used",
                f"{search_result.budget_used} / {active_instance.toll_budget}"
                if active_instance.toll_gates
                else "Off",
            )

        if sim_result is not None:
            st.subheader(f"Live Stochastic Rollout (Seed {sim_seed} | Closed-Loop A* Replanning)")
            if sim_result.success:
                st.caption(
                    f"Completed all {len(sim_result.delivered_stops)} stops under "
                    f"slip={active_instance.slip_probability:.2f}, "
                    f"wind={'on' if active_instance.wind_probability > 0 else 'off'}, "
                    f"jammer_steps={sim_result.jammer_steps}, "
                    f"tolls_paid={sim_result.tolls_paid}/{active_instance.toll_budget}."
                )
            else:
                st.warning(
                    f"Stochastic rollout stopped early: `{sim_result.failure_reason}` "
                    f"(delivered {len(sim_result.delivered_stops)} / {len(active_instance.delivery_stops)} stops)."
                )
            r1, r2, r3, r4, r5, r6 = st.columns(6)
            r1.metric("Executed Cost", f"{int(sim_result.total_cost)}" if sim_result.total_cost < float("inf") else "—")
            r2.metric(
                "Extra Slip/Wind Cost",
                f"+{int(sim_result.extra_slip_cost)}"
                if sim_result.extra_slip_cost not in (float("inf"), float("-inf")) and sim_result.extra_slip_cost >= 0
                else (
                    f"{int(sim_result.extra_slip_cost)}"
                    if sim_result.extra_slip_cost not in (float("inf"), float("-inf"))
                    else "—"
                ),
            )
            r3.metric("Steps Taken", f"{sim_result.steps_taken}")
            r4.metric("Slips", f"{sim_result.slip_count}")
            r5.metric("Wind Pushes", f"{sim_result.wind_push_count}")
            r6.metric("Replans Triggered", f"{sim_result.replan_count}")

        comp_df = _cached_part_b_comparison(
            active_instance,
            active_instance.instance_id,
            wa_weight,
            bool(st.session_state["ui_tolls_enabled"]),
            bool(st.session_state["ui_third_twist_enabled"]),
            tuple(sorted(active_instance.terrain_cost.items())),
            active_instance.start,
            active_instance.delivery_stops,
        )
        st.subheader("Live Part B Algorithm & Heuristic Comparison")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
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
        st.subheader("Part C — 11x11 Tactical Duel & Alpha-Beta Pruning")
        st.caption(f"Stamp: `{config.STAMP}` | Instance: `{active_instance.instance_id}`")

        tactical_agent = active_instance.start
        tactical_rival = (
            min(active_instance.grid_size - 1, active_instance.start[0] + 3),
            min(active_instance.grid_size - 1, active_instance.start[1] + 4),
        )
        tactical_mask = 0
        tactical_budget = int(active_instance.toll_budget)
        if not active_instance.is_free(tactical_rival):
            for nr in range(max(0, tactical_agent[0] - 4), min(active_instance.grid_size, tactical_agent[0] + 5)):
                found = False
                for nc in range(max(0, tactical_agent[1] - 4), min(active_instance.grid_size, tactical_agent[1] + 5)):
                    if active_instance.is_free((nr, nc)) and (nr, nc) != tactical_agent:
                        tactical_rival = (nr, nc)
                        found = True
                        break
                if found:
                    break

        if sim_result is not None:
            for frame in sim_result.frames:
                if chebyshev_distance(frame.agent, frame.rival) <= 10:
                    tactical_agent = frame.agent
                    tactical_rival = frame.rival
                    delivered_set = set(frame.delivered)
                    tactical_mask = sum(
                        (1 << idx)
                        for idx, s in enumerate(active_instance.delivery_stops)
                        if s in delivered_set
                    )
                    tactical_budget = frame.budget_left
                    break

        outcome_label = "Simulation Off"
        if sim_result is not None:
            if not enable_rival:
                outcome_label = "Solo Rollout (Rival Off)"
            elif sim_result.captured:
                outcome_label = f"Intercepted (Step {sim_result.steps_taken})"
            elif sim_result.success:
                outcome_label = "Delivered Safely"
            else:
                outcome_label = "Route Failed"

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Rival Type", str(active_instance.adversary).title())
        r2.metric("Search Depth (Plies)", int(active_instance.adversary_search_depth))
        r3.metric("Live Duel Outcome", outcome_label)
        r4.metric(
            "Lookahead PV Waypoints",
            len(sim_result.rival_lookahead) if sim_result is not None else 0,
        )

        pruning_df = _cached_part_c_pruning_benchmark(
            active_instance,
            active_instance.instance_id,
            tactical_agent,
            tactical_rival,
            tactical_mask,
            tactical_budget,
            int(active_instance.adversary_search_depth),
        )
        st.caption(
            f"11x11 Tactical Snapshot — Dakiya `{tactical_agent}` vs Interceptor `{tactical_rival}` "
            f"| Delivered stops bitmask `{tactical_mask}`"
        )
        st.dataframe(pruning_df, use_container_width=True, hide_index=True)

        if not pruning_df.empty:
            st.bar_chart(
                pruning_df.set_index("Depth")[["Minimax Nodes", "Alpha-Beta Nodes"]],
                use_container_width=True,
            )

        if sim_result is not None and sim_result.rival_lookahead:
            st.caption(
                "Latest Interceptor Alpha-Beta Principal Variation: "
                + " -> ".join(f"`{pos}`" for pos in sim_result.rival_lookahead)
            )

        st.divider()
        hdr_c1, hdr_c2 = st.columns([4, 1])
        hdr_c1.subheader("4-Feature Evaluation Tuning & 30-Game Tournament")
        if hdr_c2.button("Run Live Tuning & 30 Games", use_container_width=True):
            st.session_state["ui_part_c_run_live"] = True
            st.session_state["ui_part_c_live_nonce"] = (
                int(st.session_state.get("ui_part_c_live_nonce", 0)) + 1
            )

        with st.expander("4-Feature Weighted Evaluation Design & Justifications", expanded=False):
            feat_rows = [
                {
                    "Feature": key,
                    "Component": meta["name"],
                    "Formula": meta["formula"],
                    "Justification": meta["justification"],
                }
                for key, meta in FEATURE_DESCRIPTIONS.items()
            ]
            st.dataframe(pd.DataFrame(feat_rows), use_container_width=True, hide_index=True)

        official_artifacts = (
            _load_official_part_c_artifacts()
            if (active_instance.is_official and not st.session_state.get("ui_part_c_run_live", False))
            else None
        )

        tuned_weights_obj: EvaluationWeights | None = None
        tuning_df_view: pd.DataFrame | None = None
        summary_df_view: pd.DataFrame | None = None
        matches_df_view: pd.DataFrame | None = None
        data_source_label = ""

        if official_artifacts is not None:
            tuned_weights_obj, tuning_df_view, summary_df_view, matches_df_view = official_artifacts
            data_source_label = "Precomputed Official Benchmark (`outputs/part_c/`)"
        elif st.session_state.get("ui_part_c_run_live", False):
            (
                tuned_weights_obj,
                tuning_df_view,
                summary_df_view,
                matches_df_view,
                tune_s,
                tour_s,
            ) = _cached_part_c_tournament(
                active_instance,
                active_instance.instance_id,
                float(active_instance.slip_probability),
                bool(st.session_state["ui_tolls_enabled"]),
                bool(st.session_state["ui_wind_enabled"]),
                bool(st.session_state["ui_third_twist_enabled"]),
                tuple(sorted(active_instance.terrain_cost.items())),
                int(st.session_state.get("ui_part_c_live_nonce", 0)),
            )
            data_source_label = f"Live Run ({tune_s:.1f}s tuning, {tour_s:.1f}s tournament)"

        if tuned_weights_obj is not None and summary_df_view is not None and tuning_df_view is not None and matches_df_view is not None:
            st.caption(f"Source: {data_source_label} | Stamp: `{config.STAMP}`")
            base_tune = tuning_df_view[tuning_df_view["is_baseline"] == True].iloc[0]
            top_tune = tuning_df_view.iloc[0]
            w1, w2, w3, w4 = st.columns(4)
            w1.metric("Baseline Weights", BASELINE_EVAL_WEIGHTS.label())
            w2.metric("Tuned Weights", tuned_weights_obj.label())
            w3.metric(
                "Tuning Win Rate",
                f"{float(top_tune['win_rate']) * 100.0:.1f}%",
                delta=f"{(float(top_tune['win_rate']) - float(base_tune['win_rate'])) * 100.0:+.1f}% vs baseline",
            )
            w4.metric("Games Per Strategy", int(summary_df_view.iloc[0]["games"]))

            with st.expander("Grid-Search Evaluation Weight Candidates (Disjoint Tuning Seeds)", expanded=False):
                st.dataframe(
                    tuning_df_view[
                        ["weights_label", "is_baseline", "games", "wins", "draws", "losses", "win_rate", "mean_cost", "mean_replans"]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

            st.subheader("30-Game Scoreboard with Wilson & Student-t 95% CIs")
            scoreboard_cols = [
                "strategy",
                "wins",
                "draws",
                "losses",
                "win_rate_95ci",
                "draw_rate_95ci",
                "loss_rate_95ci",
                "win_cost_95ci",
                "extra_slip_cost_95ci",
                "replans_95ci",
                "det_divergence_95ci",
            ]
            st.dataframe(summary_df_view[scoreboard_cols], use_container_width=True, hide_index=True)

            rate_chart_df = pd.DataFrame(
                {
                    "Win %": summary_df_view["win_rate"].to_numpy(dtype=float) * 100.0,
                    "Draw %": summary_df_view["draw_rate"].to_numpy(dtype=float) * 100.0,
                    "Loss %": summary_df_view["loss_rate"].to_numpy(dtype=float) * 100.0,
                },
                index=list(summary_df_view["strategy"]),
            )
            st.bar_chart(rate_chart_df, use_container_width=True)

            st.subheader("3D Match Replay Selector (Games #1–#30)")
            rp_col1, rp_col2, rp_col3 = st.columns([2, 3, 2])
            replay_strat_pick = rp_col1.selectbox(
                "Replay Strategy",
                options=list(TOURNAMENT_STRATEGIES),
                index=list(TOURNAMENT_STRATEGIES).index(
                    replay_strategy if replay_strategy in TOURNAMENT_STRATEGIES else "Tuned Hybrid"
                ),
            )
            strat_matches = matches_df_view[matches_df_view["strategy"] == replay_strat_pick].copy()
            match_options = list(strat_matches["game_number"].astype(int))
            match_labels = {
                int(row["game_number"]): (
                    f"Game #{int(row['game_number']):02d} — {str(row['outcome']).upper()} "
                    f"(stops={int(row['delivered_count'])}/{len(active_instance.delivery_stops)}, "
                    f"steps={int(row['steps_taken'])}, seed={int(row['seed'])})"
                )
                for _, row in strat_matches.iterrows()
            }
            selected_game = rp_col2.selectbox(
                "Select Match (#1–#30)",
                options=match_options,
                format_func=lambda g: match_labels.get(int(g), f"Game #{g}"),
            )
            if rp_col3.button("Load Match into 3D Viewport", use_container_width=True):
                picked_row = strat_matches[strat_matches["game_number"].astype(int) == int(selected_game)].iloc[0]
                st.session_state["ui_part_c_replay_game"] = int(picked_row["game_number"])
                st.session_state["ui_part_c_replay_seed"] = int(picked_row["seed"])
                st.session_state["ui_part_c_replay_strategy"] = str(replay_strat_pick)
                st.session_state["ui_part_c_replay_weights"] = tuned_weights_obj.as_dict()
                st.session_state["ui_llm_viewport_active"] = False
                st.rerun()
        else:
            st.info(
                "Click **Run Live Tuning & 30 Games** to run the 4-feature weight grid search "
                "and 30-game CI tournament on the current live instance parameters."
            )

    with tab_llm:
        st.subheader("Part D — LangChain Gemini Dispatcher & Pre-Execution Validator")
        api_available = has_gemini_api_key()
        if api_available:
            st.caption(
                f"Backend: **Live Gemini (`{get_gemini_model_name()}`)** | Tools: `plan_route`, `simulate`, "
                f"`inspect_tolls_and_jammers` | Stamp: `{config.STAMP}`"
            )
        else:
            st.caption(
                f"Backend: **Deterministic Offline Mock/Parser Mode** (`GEMINI_API_KEY` / `GOOGLE_API_KEY` not found) | "
                f"Tools: `plan_route`, `simulate`, `inspect_tolls_and_jammers` | Stamp: `{config.STAMP}`"
            )

        preset_prompts = [
            ("Stop 2 First (A* + Wind)", "Deliver stop 2 first using A* with wind enabled"),
            ("Avoid Ford (UCS)", "Plan route with UCS avoiding ford"),
            ("Inspect Tolls & Jammers", "Inspect tolls and jammers with jammers enabled"),
            ("Invalid Hallucination Demo", "Plan route to (99, 99) with Dijkstra and toll budget -2"),
        ]
        p_cols = st.columns(len(preset_prompts))
        for col, (label, preset_text) in zip(p_cols, preset_prompts):
            if col.button(label, use_container_width=True):
                st.session_state["ui_llm_prompt"] = preset_text
                st.rerun()

        prompt_input = st.text_input(
            "Natural-Language Dispatcher Command",
            key="ui_llm_prompt",
            placeholder="e.g., Deliver stop 2 first using A* with wind enabled",
        )
        ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.4, 1.6, 1.3, 1.7])
        validate_flag = ctrl_col1.checkbox("Validate Arguments", key="ui_llm_validate")
        auto_send_3d = ctrl_col2.checkbox("Auto-send to 3D Viewport", key="ui_llm_auto_send_3d")
        dispatch_clicked = ctrl_col3.button(
            "Dispatch Command",
            type="primary",
            use_container_width=True,
        )
        send_3d_clicked = ctrl_col4.button(
            "Send Result to 3D Viewport",
            use_container_width=True,
        )

        if dispatch_clicked and prompt_input.strip():
            dispatched = dispatch_command(
                prompt_input.strip(),
                active_instance,
                use_validator=bool(validate_flag),
            )
            st.session_state["ui_llm_result"] = dispatched
            has_3d_payload = (
                dispatched.last_search_result is not None
                or dispatched.last_simulation_result is not None
            )
            if auto_send_3d and has_3d_payload and dispatched.success:
                st.session_state["ui_llm_viewport_active"] = True
                st.session_state["ui_part_c_replay_game"] = None
                st.session_state["ui_part_c_replay_seed"] = None
                st.session_state["ui_part_c_replay_weights"] = None
                st.rerun()

        latest_llm_res = st.session_state.get("ui_llm_result")
        if send_3d_clicked and isinstance(latest_llm_res, DispatcherResult):
            if (
                latest_llm_res.last_search_result is not None
                or latest_llm_res.last_simulation_result is not None
            ):
                st.session_state["ui_llm_viewport_active"] = True
                st.session_state["ui_part_c_replay_game"] = None
                st.session_state["ui_part_c_replay_seed"] = None
                st.session_state["ui_part_c_replay_weights"] = None
                st.rerun()
            else:
                st.warning("Latest dispatch did not produce a route or simulation trace for 3D rendering.")

        if isinstance(latest_llm_res, DispatcherResult):
            if latest_llm_res.validation_failures > 0:
                st.warning(
                    f"**Validator BLOCKED** — Intercepted {latest_llm_res.validation_failures} invalid "
                    f"tool request(s) before execution."
                )
            elif latest_llm_res.execution_errors:
                st.error(
                    f"**Validator BYPASSED — Execution Error** — "
                    f"{'; '.join(latest_llm_res.execution_errors)}"
                )
            elif latest_llm_res.use_validator and latest_llm_res.tool_calls_count > 0:
                st.success(
                    f"**Validator PASSED** — Executed {latest_llm_res.tool_calls_count} validated "
                    f"tool call(s) via `{latest_llm_res.mode}`."
                )
            elif not latest_llm_res.use_validator:
                st.warning(
                    f"**Validator BYPASSED (RAW)** — Executed {latest_llm_res.tool_calls_count} "
                    f"unvalidated tool call(s) via `{latest_llm_res.mode}`."
                )

            lm1, lm2, lm3, lm4 = st.columns(4)
            lm1.metric("Tool Calls", latest_llm_res.tool_calls_count)
            lm2.metric("Validator Blocks", latest_llm_res.validation_failures)
            lm3.metric("Execution Errors", len(latest_llm_res.execution_errors))
            lm4.metric("Dispatch Time", f"{latest_llm_res.total_runtime_ms:.1f} ms")

            st.markdown(f"**Final Dispatcher Response:** {latest_llm_res.final_answer}")

            if latest_llm_res.sra_trace:
                st.markdown("#### Lab-3 Sense-Reason-Act (SRA) Trace")
                st.dataframe(
                    _trace_to_dataframe(latest_llm_res.sra_trace),
                    use_container_width=True,
                    hide_index=True,
                )

            if latest_llm_res.last_inspection is not None:
                with st.expander("Toll & Jammer Inspection JSON", expanded=False):
                    st.json(latest_llm_res.last_inspection)
        else:
            st.info(
                "Enter a natural-language command or pick a preset above, toggle **Validate Arguments**, "
                "and click **Dispatch Command** to inspect the Sense-Reason-Act trace and 3D route."
            )

        st.divider()
        pd_head, pd_btn = st.columns([4, 1.8])
        pd_head.subheader("Part D — 20-Request Benchmark & Raw vs Validated Trace Replay")
        if pd_btn.button("Re-run 20-Request Replay", use_container_width=True):
            st.session_state["ui_part_d_run_live"] = True

        traces_mtime = (
            DEFAULT_RECORDED_TRACES_PATH.stat().st_mtime
            if DEFAULT_RECORDED_TRACES_PATH.exists()
            else 0.0
        )
        run_live_part_d = bool(st.session_state.get("ui_part_d_run_live", False))
        saved_part_d = None if run_live_part_d else _load_official_part_d_artifacts()

        comp_df: pd.DataFrame | None = None
        reqs_df: pd.DataFrame | None = None
        bench_bundle: PartDBenchmarkBundle | None = None
        bench_source_label = ""
        bench_model_label = get_gemini_model_name()

        if saved_part_d is not None and active_instance.is_official:
            comp_df, reqs_df = saved_part_d
            bench_source_label = f"saved stamped CSVs + live single-trace replay ({bench_model_label})"
        elif run_live_part_d and DEFAULT_RECORDED_TRACES_PATH.exists():
            bench_bundle = _cached_part_d_evaluation(
                active_instance,
                active_instance.instance_id,
                traces_mtime,
                bool(active_instance.toll_gates),
                active_instance.wind_probability > 0.0,
                bool(active_instance.jammer_towers),
                tuple(sorted(active_instance.terrain_cost.items())),
                active_instance.start,
                active_instance.delivery_stops,
            )
            if bench_bundle is not None:
                comp_df = bench_bundle.comparison_df
                reqs_df = bench_bundle.requests_df
                bench_source_label = bench_bundle.source_mode
                bench_model_label = bench_bundle.model_name
        elif saved_part_d is not None:
            comp_df, reqs_df = saved_part_d
            bench_source_label = (
                f"official baseline CSVs (click 'Re-run 20-Request Replay' for live override evaluation)"
            )

        if comp_df is not None and reqs_df is not None:
            raw_row = comp_df.iloc[1]
            val_row = comp_df.iloc[2]

            st.caption(
                f"Evaluation Source: `{bench_source_label}` (validated live via `validate_tool_call` "
                f"& Part B/C tools) | Stamp: `{config.STAMP}`"
            )
            bm1, bm2, bm3, bm4 = st.columns(4)
            bm1.metric(
                "Validated Compliance",
                f"{float(val_row['compliant_success_rate_pct']):.1f}%",
                delta=f"{float(val_row['compliant_success_rate_pct']) - float(raw_row['compliant_success_rate_pct']):+.1f}% vs Raw",
            )
            bm2.metric(
                "Raw Execution Crashes",
                int(raw_row["execution_crash_count"]),
                delta=f"{int(val_row['execution_crash_count']) - int(raw_row['execution_crash_count'])} with Validator",
                delta_color="inverse",
            )
            bm3.metric(
                "Unblocked Invalid Args",
                int(raw_row["unblocked_invented_args_count"]),
                delta=f"{int(val_row['unblocked_invented_args_count']) - int(raw_row['unblocked_invented_args_count'])} with Validator",
                delta_color="inverse",
            )
            bm4.metric(
                "Validator Interceptions",
                int(val_row["validator_blocks_count"]),
                delta=f"Source: {bench_model_label}",
            )

            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            display_reqs = reqs_df[
                [
                    "id",
                    "tier",
                    "prompt",
                    "expected_tool",
                    "feasible",
                    "direct_success",
                    "raw_success",
                    "raw_errors",
                    "val_success",
                    "val_blocks",
                    "val_errors",
                ]
            ].rename(
                columns={
                    "id": "ID",
                    "tier": "Tier",
                    "prompt": "Natural-Language Prompt",
                    "expected_tool": "Expected Tool",
                    "feasible": "Feasible",
                    "direct_success": "Direct OK",
                    "raw_success": "Raw OK",
                    "raw_errors": "Raw Failure Breakdown",
                    "val_success": "Validated OK",
                    "val_blocks": "Validator Blocks",
                    "val_errors": "Validated Diagnostics",
                }
            )
            st.dataframe(display_reqs, use_container_width=True, hide_index=True)

            st.markdown("#### Inspect Raw vs Validated SRA Trace (#1–#20) & Replay in 3D")
            req_labels = {
                req.request_id: (
                    f"{req.request_id} ({req.tier}) — {req.prompt[:72]}"
                    + ("..." if len(req.prompt) > 72 else "")
                )
                for req in PART_D_REQUESTS
            }
            insp_col1, insp_col2 = st.columns([4, 1.5])
            selected_req_id = insp_col1.selectbox(
                "Select Benchmark Request",
                options=[req.request_id for req in PART_D_REQUESTS],
                key="ui_llm_selected_req_id",
                format_func=lambda rid: req_labels.get(rid, rid),
            )
            if bench_bundle is not None:
                raw_inspect_res = bench_bundle.raw_results[selected_req_id]
                val_inspect_res = bench_bundle.validated_results[selected_req_id]
            else:
                raw_inspect_res, val_inspect_res, _ = _cached_single_part_d_replay(
                    active_instance,
                    active_instance.instance_id,
                    selected_req_id,
                    traces_mtime,
                    bool(active_instance.toll_gates),
                    active_instance.wind_probability > 0.0,
                    bool(active_instance.jammer_towers),
                    tuple(sorted(active_instance.terrain_cost.items())),
                    active_instance.start,
                    active_instance.delivery_stops,
                )
            selected_spec = get_request_by_id(selected_req_id)

            if insp_col2.button("Replay Trace in 3D", use_container_width=True):
                target_res = (
                    val_inspect_res
                    if (
                        val_inspect_res.last_search_result is not None
                        or val_inspect_res.last_simulation_result is not None
                    )
                    else raw_inspect_res
                )
                if (
                    target_res.last_search_result is not None
                    or target_res.last_simulation_result is not None
                ):
                    st.session_state["ui_llm_result"] = target_res
                    st.session_state["ui_llm_viewport_active"] = True
                    st.session_state["ui_part_c_replay_game"] = None
                    st.session_state["ui_part_c_replay_seed"] = None
                    st.session_state["ui_part_c_replay_weights"] = None
                    st.rerun()
                else:
                    st.warning(
                        f"{selected_req_id} ({selected_spec.failure_mode_target}) was safely blocked "
                        "before execution, so there is no unsafe path to render in 3D."
                    )

            raw_col, val_col = st.columns(2)
            with raw_col:
                st.markdown("**Raw LLM (Validator BYPASSED)**")
                st.caption(
                    f"Calls: `{raw_inspect_res.tool_calls_count}` | "
                    f"Exec Errors: `{len(raw_inspect_res.execution_errors)}` | "
                    f"Cost: `{raw_inspect_res.last_search_result.total_cost if raw_inspect_res.last_search_result and raw_inspect_res.last_search_result.success else 'N/A'}`"
                )
                if raw_inspect_res.sra_trace:
                    st.dataframe(
                        _trace_to_dataframe(raw_inspect_res.sra_trace),
                        use_container_width=True,
                        hide_index=True,
                    )
                st.caption(f"Final Answer: {raw_inspect_res.final_answer}")
            with val_col:
                st.markdown("**Validated LLM (Pre-Execution Gate)**")
                st.caption(
                    f"Calls: `{val_inspect_res.tool_calls_count}` | "
                    f"Validator Blocks: `{val_inspect_res.validation_failures}` | "
                    f"Exec Errors: `{len(val_inspect_res.execution_errors)}` | "
                    f"Cost: `{val_inspect_res.last_search_result.total_cost if val_inspect_res.last_search_result and val_inspect_res.last_search_result.success else 'N/A'}`"
                )
                if val_inspect_res.sra_trace:
                    st.dataframe(
                        _trace_to_dataframe(val_inspect_res.sra_trace),
                        use_container_width=True,
                        hide_index=True,
                    )
                st.caption(f"Final Answer: {val_inspect_res.final_answer}")
        else:
            st.info(
                "Click **Re-run 20-Request Replay** or run `python experiments/exp_part_d.py` "
                "to populate the 20-request benchmark comparison."
            )

    with tab_metrics:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Grid Size", f"{active_instance.grid_size} x {active_instance.grid_size}")
        col2.metric("Delivery Stops", len(active_instance.delivery_stops))
        col3.metric("Slip Probability", f"{active_instance.slip_probability:.2f}")
        col4.metric("Obstacle Density", f"{active_instance.obstacle_density:.3f}")

        st.divider()
        viva_head, viva_btn_col = st.columns([4, 1])
        viva_head.subheader("Viva Live Snapshot (Active `config.py` & Sidebar Parameters)")
        if viva_btn_col.button("Run Viva Snapshot", type="primary", use_container_width=True):
            with st.spinner("Running live A* + 10 stochastic rollouts on active instance..."):
                st.session_state["viva_snapshot"] = _run_viva_snapshot(active_instance)

        viva_snap = st.session_state.get("viva_snapshot")
        if viva_snap is not None:
            v1, v2, v3, v4 = st.columns(4)
            v1.metric("A* Optimal Cost", viva_snap["astar_cost"] if viva_snap["astar_success"] else "Blocked")
            v2.metric("A* Nodes Expanded", f"{viva_snap['astar_nodes']:,}")
            v3.metric("10-Rollout Success", f"{viva_snap['rollout_success_pct']:.1f}%")
            v4.metric("Mean Slips / Replans", f"{viva_snap['mean_slips']} / {viva_snap['mean_replans']}")
            st.caption(
                f"Instance `{viva_snap['instance_id']}` | `slip={viva_snap['slip_probability']:.2f}` | "
                f"`wind={viva_snap['wind_probability']:.2f}` | `budget={viva_snap['toll_budget']}` | "
                f"Overrides: `{viva_snap['overrides_applied'] or ['None (Official)']}`"
            )
        else:
            st.info(
                "Click **Run Viva Snapshot** to verify current `config.py` / sidebar overrides "
                "live with `A*` and 10 stochastic rollouts."
            )

        st.divider()
        st.subheader("Part E — 30-Scenario Benchmark, Ablation Study & Reproducibility (`outputs/`)")
        part_e_data = _load_part_e_outputs()
        manifest = part_e_data["manifest"]
        if manifest is not None:
            m_cols = st.columns(4)
            m_cols[0].metric("run_all.py Runtime", f"{manifest.get('total_runtime_s', 0):.2f} s")
            m_cols[1].metric("Seeded Scenarios", str(manifest.get("num_scenarios", 30)))
            m_cols[2].metric("Manifest Slip", f"{manifest.get('slip_probability', 0.0):.2f}")
            m_cols[3].metric("Live LLM Mode", "Yes" if manifest.get("live_llm") else "Offline Replay")
        if part_e_data["run_all_df"] is not None:
            st.caption("Single-Command Reproduction Pipeline (`python run_all.py`)")
            st.dataframe(part_e_data["run_all_df"], use_container_width=True, hide_index=True)

        if part_e_data["summary_df"] is not None:
            st.markdown("**1. 30-Scenario Planner Comparison (Mean ± 95% Student-t CI)**")
            st.dataframe(part_e_data["summary_df"], use_container_width=True, hide_index=True)

        if part_e_data["ablation_df"] is not None:
            st.markdown("**2. Heuristic Ablation Study (`h_dakiya` vs `h_dakiya_no_entry_cost` vs `h_manhattan`)**")
            st.dataframe(part_e_data["ablation_df"], use_container_width=True, hide_index=True)

        if part_e_data["failure_df"] is not None:
            st.markdown("**3. Stress & Failure Regimes (High Slip `0.50`, Zero Budget `0`, Extreme Storm)**")
            st.dataframe(part_e_data["failure_df"], use_container_width=True, hide_index=True)

        if part_e_data["ci_fig"].exists() or part_e_data["ablation_fig"].exists():
            fig_c1, fig_c2 = st.columns(2)
            with fig_c1:
                if part_e_data["ci_fig"].exists():
                    st.image(str(part_e_data["ci_fig"]), caption="Part E: 30-Scenario Search Effort & Optimality Gap (95% CI)")
            with fig_c2:
                if part_e_data["ablation_fig"].exists():
                    st.image(str(part_e_data["ablation_fig"]), caption="Part E: Heuristic Ablation & Failure Regimes")
        else:
            st.info("Run `python run_all.py` (or `python experiments/exp_part_e.py`) to generate stamped Part E tables and charts under `outputs/part_e/`.")

        with st.expander("Stamped Figures Across Parts A–D (`outputs/`)", expanded=False):
            fig_specs = [
                ("Part A: Cost-Map Speedup", part_e_data["part_a_fig"]),
                ("Part B: Search & Memory Comparison", part_e_data["part_b_fig"]),
                ("Part C: Minimax vs Alpha-Beta Pruning", part_e_data["part_c_pruning_fig"]),
                ("Part C: 30-Game Tournament (95% CI)", part_e_data["part_c_tournament_fig"]),
                ("Part D: 20-Request LLM Dispatch & Validation", part_e_data["part_d_fig"]),
            ]
            available_figs = [(label, path) for label, path in fig_specs if path.exists()]
            if available_figs:
                for label, path in available_figs:
                    st.image(str(path), caption=label)
            else:
                st.caption("No stamped Part A–D figures found yet. Run `python run_all.py` to generate all figures.")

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
