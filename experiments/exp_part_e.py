"""Part E Experiment: 30-Scenario Benchmark, Heuristic Ablation & Failure Analysis.

Run directly with:
    python experiments/exp_part_e.py
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import math
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import config
from search import (
    DeliverySearchProblem,
    SearchResult,
    astar,
    greedy_best_first,
    h_dakiya,
    h_dakiya_no_entry_cost,
    h_manhattan,
    ucs,
    weighted_astar,
)
from utils.stamping import (
    format_stamped_table,
    print_stamped,
    save_stamped_figure,
    save_stamped_table,
)
from world import Instance, StochasticSimulator, load_instance

# Exact two-sided 95% Student-t critical values for small sample sizes (df = n - 1).
_T_CRIT_95: dict[int, float] = {
    1: 12.7062,
    2: 4.3027,
    3: 3.1824,
    4: 2.7764,
    5: 2.5706,
    6: 2.4469,
    7: 2.3646,
    8: 2.3060,
    9: 2.2622,
    10: 2.2281,
    14: 2.1448,
    19: 2.0930,
    24: 2.0639,
    29: 2.0452,
}


def _t_critical_95(n: int) -> float:
    """Return two-sided 95% Student-t critical value for sample size ``n``."""
    if n <= 1:
        return 0.0
    df = n - 1
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df < 30:
        # Linear interpolation between closest tabulated dfs
        keys = sorted(_T_CRIT_95)
        for lo, hi in zip(keys, keys[1:]):
            if lo < df < hi:
                frac = (df - lo) / (hi - lo)
                return _T_CRIT_95[lo] + frac * (_T_CRIT_95[hi] - _T_CRIT_95[lo])
    return 1.96


def compute_mean_ci95(values: list[float] | np.ndarray) -> dict[str, float]:
    """Compute mean, sample std, and 95% Student-t CI half-width and bounds."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "ci95": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    mean = float(np.mean(arr))
    if n == 1:
        return {"n": 1, "mean": mean, "std": 0.0, "ci95": 0.0, "ci_low": mean, "ci_high": mean}
    std = float(np.std(arr, ddof=1))
    hw = _t_critical_95(n) * (std / math.sqrt(n))
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95": hw,
        "ci_low": mean - hw,
        "ci_high": mean + hw,
    }


def _wilson_ci95(successes: int, total: int) -> tuple[float, float, float]:
    """Return (rate_pct, ci_low_pct, ci_high_pct) using Wilson 95% score interval."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    z = 1.96
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(p * 100.0, 2), round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)


def _all_stops_reachable(grid: np.ndarray, start: tuple[int, int], stops: tuple[tuple[int, int], ...]) -> bool:
    """Fast O(V) grid flood-fill pre-check so unreachable random draws skip A*."""
    size = int(grid.shape[0])
    target_set = set(stops)
    visited = {start}
    queue = deque([start])
    found = 0
    while queue:
        r, c = queue.popleft()
        if (r, c) in target_set:
            found += 1
            if found == len(target_set):
                return True
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size and grid[nr, nc] >= 0 and (nr, nc) not in visited:
                visited.add((nr, nc))
                queue.append((nr, nc))
    return False


def generate_seeded_scenarios(
    base_inst: Instance,
    num_scenarios: int = config.NUM_SCENARIOS,
    num_stops: int = 2,
) -> list[dict[str, Any]]:
    """Sample ``num_scenarios`` solvable (start, stops) scenarios from ``seed_for("experiments")``."""
    rng = np.random.default_rng(config.seed_for("experiments"))
    traversable = np.argwhere(base_inst.grid >= 0)
    if len(traversable) < num_stops + 1:
        raise ValueError("Not enough traversable cells to sample distinct start and delivery stops.")

    scenarios: list[dict[str, Any]] = []
    seen_keys: set[tuple[tuple[int, int], tuple[tuple[int, int], ...]]] = set()
    attempts = 0
    max_attempts = max(200, num_scenarios * 25)

    while len(scenarios) < num_scenarios and attempts < max_attempts:
        attempts += 1
        picks = rng.choice(len(traversable), size=num_stops + 1, replace=False)
        start = (int(traversable[picks[0]][0]), int(traversable[picks[0]][1]))
        stops = tuple((int(traversable[p][0]), int(traversable[p][1])) for p in picks[1:])
        key = (start, tuple(sorted(stops)))
        if key in seen_keys:
            continue
        if not _all_stops_reachable(base_inst.grid, start, stops):
            continue

        scen_inst = replace(base_inst, start=start, delivery_stops=stops)
        prob = DeliverySearchProblem(scen_inst)
        opt_res = astar(prob, "h_dakiya", max_expansions=12_000)
        if not opt_res.success:
            continue

        seen_keys.add(key)
        scenarios.append(
            {
                "scenario_id": f"S{len(scenarios) + 1:02d}",
                "instance": scen_inst,
                "problem": prob,
                "optimal_result": opt_res,
            }
        )

    if len(scenarios) < num_scenarios:
        raise RuntimeError(
            f"Generated only {len(scenarios)}/{num_scenarios} solvable scenarios after {attempts} attempts."
        )
    return scenarios


def _run_planner_benchmark(scenarios: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Benchmark A*, UCS, Greedy Best-First, and Weighted A* (w=1.5) across 30 scenarios."""
    raw_rows: list[dict[str, Any]] = []
    planner_specs: list[tuple[str, Any]] = [
        ("A* (h_dakiya)", lambda prob, opt: opt),
        ("UCS", lambda prob, _opt: ucs(prob, max_expansions=10_000)),
        ("Greedy Best-First", lambda prob, _opt: greedy_best_first(prob, "h_dakiya", max_expansions=10_000)),
        ("Weighted A* (w=1.5)", lambda prob, _opt: weighted_astar(prob, "h_dakiya", weight=1.5, max_expansions=10_000)),
    ]

    for scen in scenarios:
        scen_id = scen["scenario_id"]
        prob: DeliverySearchProblem = scen["problem"]
        opt_res: SearchResult = scen["optimal_result"]
        opt_cost = float(opt_res.total_cost)

        for label, runner in planner_specs:
            res: SearchResult = runner(prob, opt_res)
            gap_pct = (
                round(((res.total_cost - opt_cost) / opt_cost) * 100.0, 2)
                if res.success and opt_cost > 0
                else float("nan")
            )
            raw_rows.append(
                {
                    "scenario_id": scen_id,
                    "planner": label,
                    "success": bool(res.success),
                    "total_cost": float(res.total_cost) if res.success else float("nan"),
                    "optimality_gap_pct": gap_pct,
                    "nodes_expanded": int(res.nodes_expanded),
                    "nodes_generated": int(res.nodes_generated),
                    "runtime_ms": float(res.runtime_ms),
                    "peak_memory_kb": float(res.peak_memory_kb),
                }
            )

    raw_df = pd.DataFrame(raw_rows)
    summary_rows: list[dict[str, Any]] = []
    for label, _ in planner_specs:
        sub = raw_df[raw_df["planner"] == label]
        n_total = len(sub)
        n_ok = int(sub["success"].sum())
        sr_pct, sr_lo, sr_hi = _wilson_ci95(n_ok, n_total)

        nodes_ci = compute_mean_ci95(sub["nodes_expanded"].to_numpy(dtype=float))
        rt_ci = compute_mean_ci95(sub["runtime_ms"].to_numpy(dtype=float))
        mem_ci = compute_mean_ci95(sub["peak_memory_kb"].to_numpy(dtype=float))
        ok_sub = sub[sub["success"]]
        cost_ci = compute_mean_ci95(ok_sub["total_cost"].to_numpy(dtype=float))
        gap_ci = compute_mean_ci95(ok_sub["optimality_gap_pct"].to_numpy(dtype=float))

        summary_rows.append(
            {
                "planner": label,
                "scenarios": n_total,
                "success_rate_pct": sr_pct,
                "success_ci95_range": f"[{sr_lo:.1f}, {sr_hi:.1f}]",
                "cost_mean": round(cost_ci["mean"], 2),
                "cost_ci95": round(cost_ci["ci95"], 2),
                "opt_gap_mean_pct": round(gap_ci["mean"], 2),
                "opt_gap_ci95_pct": round(gap_ci["ci95"], 2),
                "nodes_mean": round(nodes_ci["mean"], 1),
                "nodes_ci95": round(nodes_ci["ci95"], 1),
                "runtime_mean_ms": round(rt_ci["mean"], 2),
                "runtime_ci95_ms": round(rt_ci["ci95"], 2),
                "memory_mean_kb": round(mem_ci["mean"], 1),
            }
        )

    return raw_df, pd.DataFrame(summary_rows)


def _run_heuristic_ablation(scenarios: list[dict[str, Any]]) -> pd.DataFrame:
    """Ablate A* across h_dakiya (full), h_dakiya_no_entry_cost, and h_manhattan."""
    variants = [
        ("A* + h_dakiya (Full: MST + Stop Entry)", h_dakiya),
        ("A* + h_dakiya_no_entry_cost (Ablated: MST Only)", h_dakiya_no_entry_cost),
        ("A* + h_manhattan (Baseline: Nearest Stop)", h_manhattan),
    ]

    per_variant_nodes: dict[str, list[float]] = {name: [] for name, _ in variants}
    per_variant_gen: dict[str, list[float]] = {name: [] for name, _ in variants}
    per_variant_rt: dict[str, list[float]] = {name: [] for name, _ in variants}
    per_variant_cost: dict[str, list[float]] = {name: [] for name, _ in variants}

    for scen in scenarios:
        prob: DeliverySearchProblem = scen["problem"]
        for name, h_fn in variants:
            if h_fn is h_dakiya:
                res = scen["optimal_result"]
            else:
                res = astar(prob, heuristic=h_fn, max_expansions=10_000)
            per_variant_nodes[name].append(float(res.nodes_expanded))
            per_variant_gen[name].append(float(res.nodes_generated))
            per_variant_rt[name].append(float(res.runtime_ms))
            per_variant_cost[name].append(float(res.total_cost) if res.success else float("nan"))

    baseline_nodes_mean = compute_mean_ci95(per_variant_nodes[variants[-1][0]])["mean"]
    rows: list[dict[str, Any]] = []
    for name, _ in variants:
        n_ci = compute_mean_ci95(per_variant_nodes[name])
        g_ci = compute_mean_ci95(per_variant_gen[name])
        r_ci = compute_mean_ci95(per_variant_rt[name])
        c_ci = compute_mean_ci95(per_variant_cost[name])
        reduction_pct = (
            ((baseline_nodes_mean - n_ci["mean"]) / baseline_nodes_mean) * 100.0
            if baseline_nodes_mean > 0
            else 0.0
        )
        rows.append(
            {
                "ablation_variant": name,
                "scenarios": len(scenarios),
                "nodes_mean": round(n_ci["mean"], 1),
                "nodes_ci95": round(n_ci["ci95"], 1),
                "generated_mean": round(g_ci["mean"], 1),
                "runtime_mean_ms": round(r_ci["mean"], 2),
                "runtime_ci95_ms": round(r_ci["ci95"], 2),
                "cost_mean": round(c_ci["mean"], 2),
                "node_reduction_vs_manhattan_pct": round(reduction_pct, 1),
            }
        )
    return pd.DataFrame(rows)


def _run_failure_analysis(base_inst: Instance, scenarios: list[dict[str, Any]]) -> pd.DataFrame:
    """Stress-test deterministic planning & stochastic rollouts under high slip & zero budget."""
    regimes = [
        (
            "Baseline Active Config",
            float(base_inst.slip_probability),
            float(base_inst.wind_probability),
            int(base_inst.toll_budget),
        ),
        (
            "High Slip (slip=0.50)",
            0.50,
            float(base_inst.wind_probability),
            int(base_inst.toll_budget),
        ),
        (
            "Zero Toll Budget (budget=0)",
            float(base_inst.slip_probability),
            float(base_inst.wind_probability),
            0,
        ),
        (
            "Extreme Storm (slip=0.50, wind=0.30)",
            0.50,
            0.30,
            int(base_inst.toll_budget),
        ),
    ]

    seed_base = config.seed_for("part_e_failure")
    rows: list[dict[str, Any]] = []

    stress_scenarios = scenarios[: min(15, len(scenarios))]
    for r_idx, (regime_name, slip_p, wind_p, budget) in enumerate(regimes):
        search_ok = 0
        rollout_ok = 0
        captured_count = 0
        slips_list: list[float] = []
        wind_list: list[float] = []
        replan_list: list[float] = []
        steps_list: list[float] = []

        for s_idx, scen in enumerate(stress_scenarios):
            mod_inst = replace(
                scen["instance"],
                slip_probability=slip_p,
                wind_probability=wind_p,
                toll_budget=budget,
            )
            prob = DeliverySearchProblem(mod_inst)
            init_plan = astar(prob, "h_dakiya", max_expansions=10_000)
            if init_plan.success:
                search_ok += 1

            sim = StochasticSimulator(
                mod_inst,
                enable_rival=False,
                max_steps=75,
                planner_fn=lambda inst_, st_: astar(
                    DeliverySearchProblem(inst_, initial_state=st_),
                    "h_dakiya",
                    max_expansions=3_500,
                ),
            )
            sim_rng = np.random.default_rng(seed_base + r_idx * 1000 + s_idx)
            sim_res = sim.run(rng=sim_rng, initial_plan=init_plan)

            if sim_res.success:
                rollout_ok += 1
            if sim_res.captured:
                captured_count += 1
            slips_list.append(float(sim_res.slip_count))
            wind_list.append(float(sim_res.wind_push_count))
            replan_list.append(float(sim_res.replan_count))
            steps_list.append(float(sim_res.steps_taken))

        n = len(stress_scenarios)
        sr_pct, _, _ = _wilson_ci95(search_ok, n)
        rr_pct, rr_lo, rr_hi = _wilson_ci95(rollout_ok, n)
        cap_pct, _, _ = _wilson_ci95(captured_count, n)
        slip_ci = compute_mean_ci95(slips_list)
        replan_ci = compute_mean_ci95(replan_list)
        step_ci = compute_mean_ci95(steps_list)

        rows.append(
            {
                "regime": regime_name,
                "slip_prob": slip_p,
                "wind_prob": wind_p,
                "toll_budget": budget,
                "search_solvable_pct": sr_pct,
                "rollout_success_pct": rr_pct,
                "rollout_ci95_range": f"[{rr_lo:.1f}, {rr_hi:.1f}]",
                "rival_capture_pct": cap_pct,
                "mean_slips": round(slip_ci["mean"], 2),
                "mean_wind_pushes": round(compute_mean_ci95(wind_list)["mean"], 2),
                "mean_replans": round(replan_ci["mean"], 2),
                "mean_steps": round(step_ci["mean"], 1),
            }
        )
    return pd.DataFrame(rows)


def _plot_30_scenario_ci(summary_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot 30-scenario planner nodes expanded (mean +- 95% CI) and optimality gap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    labels = [lbl.replace(" ", "\n", 1) for lbl in summary_df["planner"]]
    x = np.arange(len(labels))

    nodes_mean = summary_df["nodes_mean"].to_numpy(dtype=float)
    nodes_ci = summary_df["nodes_ci95"].to_numpy(dtype=float)
    colors = ["#0284c7", "#64748b", "#f59e0b", "#10b981"]

    bars1 = ax1.bar(x, nodes_mean, yerr=nodes_ci, capsize=5, color=colors, width=0.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Nodes Expanded (Mean +- 95% CI)")
    ax1.set_title("30-Scenario Search Effort (Mean +- 95% CI)")
    ax1.grid(axis="y", alpha=0.25)
    for bar, m, ci in zip(bars1, nodes_mean, nodes_ci):
        ax1.annotate(
            f"{m:.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, m + ci),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    gaps = summary_df["opt_gap_mean_pct"].to_numpy(dtype=float)
    gap_ci = summary_df["opt_gap_ci95_pct"].to_numpy(dtype=float)
    bars2 = ax2.bar(x, gaps, yerr=gap_ci, capsize=5, color=colors, width=0.55)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Optimality Gap vs A* (%)")
    ax2.set_title("30-Scenario Solution Cost Gap (Mean +- 95% CI)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_ylim(0, max(5.0, float(np.max(gaps + gap_ci)) * 1.25))
    for bar, g, ci in zip(bars2, gaps, gap_ci):
        ax2.annotate(
            f"{g:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, g + ci),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return save_stamped_figure(fig, out_path)


def _plot_ablation_and_failures(
    ablation_df: pd.DataFrame,
    failure_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot heuristic ablation nodes (mean +- 95% CI) alongside failure stress regimes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))

    ab_labels = ["h_dakiya\n(Full)", "h_dakiya\n(No Entry Bonus)", "h_manhattan\n(Baseline)"]
    x1 = np.arange(len(ab_labels))
    ab_nodes = ablation_df["nodes_mean"].to_numpy(dtype=float)
    ab_ci = ablation_df["nodes_ci95"].to_numpy(dtype=float)
    bars1 = ax1.bar(x1, ab_nodes, yerr=ab_ci, capsize=5, color=["#0284c7", "#38bdf8", "#94a3b8"], width=0.52)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(ab_labels, fontsize=8.8)
    ax1.set_ylabel("A* Nodes Expanded (Mean +- 95% CI)")
    ax1.set_title("Heuristic Ablation Across 30 Scenarios")
    ax1.grid(axis="y", alpha=0.25)
    for bar, m, ci, red in zip(bars1, ab_nodes, ab_ci, ablation_df["node_reduction_vs_manhattan_pct"]):
        tag = f"{m:.0f}\n(-{red:.1f}%)" if red > 0 else f"{m:.0f}"
        ax1.annotate(
            tag,
            xy=(bar.get_x() + bar.get_width() / 2, m + ci),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8.2,
            fontweight="bold",
        )
    ax1.set_ylim(0, float(np.max(ab_nodes + ab_ci)) * 1.24)

    reg_labels = ["Baseline", "High Slip\n(0.50)", "Zero Budget\n(0)", "Extreme Storm\n(0.50 / 0.30)"]
    x2 = np.arange(len(reg_labels))
    w = 0.35
    sr = failure_df["search_solvable_pct"].to_numpy(dtype=float)
    rr = failure_df["rollout_success_pct"].to_numpy(dtype=float)
    b_sr = ax2.bar(x2 - w / 2, sr, w, label="Search Solvable (%)", color="#0284c7")
    b_rr = ax2.bar(x2 + w / 2, rr, w, label="Stochastic Rollout Success (%)", color="#ef4444")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(reg_labels, fontsize=8.5)
    ax2.set_ylabel("Rate (%)")
    ax2.set_ylim(0, 118)
    ax2.set_title("Failure & Stress Analysis (30 Scenarios)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.2)
    for bar in list(b_sr) + list(b_rr):
        h = float(bar.get_height())
        ax2.annotate(
            f"{h:.0f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
        )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return save_stamped_figure(fig, out_path)


def run_part_e(
    instance: Instance | None = None,
    output_dir: str | Path | None = None,
    num_scenarios: int | None = None,
) -> dict[str, Any]:
    """Run Part E 30-scenario benchmarks, ablation study, and failure analysis."""
    t0 = time.perf_counter()
    inst = instance if instance is not None else load_instance()
    n_scen = int(num_scenarios) if num_scenarios is not None else int(config.NUM_SCENARIOS)
    out_dir = Path(output_dir) if output_dir is not None else Path(config.OUTPUT_DIR) / "part_e"
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = generate_seeded_scenarios(inst, num_scenarios=n_scen)
    raw_df, summary_df = _run_planner_benchmark(scenarios)
    ablation_df = _run_heuristic_ablation(scenarios)
    failure_df = _run_failure_analysis(inst, scenarios)

    raw_csv = save_stamped_table(
        raw_df,
        out_dir / "part_e_30_scenarios_raw.csv",
        title=f"Part E Raw {n_scen}-Scenario Planner Metrics ({inst.instance_id})",
    )
    summary_csv = save_stamped_table(
        summary_df,
        out_dir / "part_e_30_scenarios_summary.csv",
        title=f"Part E {n_scen}-Scenario Benchmark (Mean +- 95% CI)",
    )
    summary_md = save_stamped_table(
        summary_df,
        out_dir / "part_e_30_scenarios_summary.md",
        title=f"Part E {n_scen}-Scenario Benchmark (Mean +- 95% CI, slip={inst.slip_probability:.2f})",
    )
    ablation_csv = save_stamped_table(
        ablation_df,
        out_dir / "part_e_ablation_summary.csv",
        title=f"Part E Heuristic Ablation ({n_scen} Scenarios, Mean +- 95% CI)",
    )
    ablation_md = save_stamped_table(
        ablation_df,
        out_dir / "part_e_ablation_summary.md",
        title=f"Part E Heuristic Ablation ({n_scen} Scenarios)",
    )
    failure_csv = save_stamped_table(
        failure_df,
        out_dir / "part_e_failure_analysis.csv",
        title=f"Part E Failure & Stress Analysis ({n_scen} Scenarios)",
    )
    failure_md = save_stamped_table(
        failure_df,
        out_dir / "part_e_failure_analysis.md",
        title=f"Part E Failure & Stress Analysis ({n_scen} Scenarios)",
    )

    ci_fig = _plot_30_scenario_ci(summary_df, out_dir / "part_e_30_scenario_ci.png")
    ab_fail_fig = _plot_ablation_and_failures(
        ablation_df,
        failure_df,
        out_dir / "part_e_ablation_and_failures.png",
    )
    elapsed_s = round(time.perf_counter() - t0, 2)

    print_stamped(
        format_stamped_table(
            summary_df,
            f"Part E {n_scen}-Scenario Benchmark (Mean +- 95% CI, {elapsed_s:.2f}s)",
        )
    )
    print_stamped(format_stamped_table(ablation_df, "Part E Heuristic Ablation Study"))
    print_stamped(format_stamped_table(failure_df, "Part E Failure & Stress Regimes"))

    return {
        "instance_id": inst.instance_id,
        "num_scenarios": n_scen,
        "elapsed_s": elapsed_s,
        "raw_df": raw_df,
        "summary_df": summary_df,
        "ablation_df": ablation_df,
        "failure_df": failure_df,
        "files": {
            "raw_csv": str(raw_csv),
            "summary_csv": str(summary_csv),
            "summary_md": str(summary_md),
            "ablation_csv": str(ablation_csv),
            "ablation_md": str(ablation_md),
            "failure_csv": str(failure_csv),
            "failure_md": str(failure_md),
            "ci_fig": str(ci_fig),
            "ablation_failure_fig": str(ab_fail_fig),
        },
    }


if __name__ == "__main__":
    run_part_e()
