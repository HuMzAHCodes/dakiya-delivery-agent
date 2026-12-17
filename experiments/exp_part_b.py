"""Part B Experiment: Uninformed vs Informed Search, Heuristics, wA* Gap & IDS Memory Limit.

Run directly with:
    python experiments/exp_part_b.py
"""

from dataclasses import replace
from pathlib import Path
import sys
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
    HEURISTICS,
    DeliverySearchProblem,
    SearchResult,
    astar,
    bfs,
    check_admissibility_empirical,
    check_consistency_empirical,
    dls,
    greedy_best_first,
    ids,
    ucs,
    weighted_astar,
)
from utils.stamping import (
    format_stamped_table,
    print_stamped,
    save_stamped_figure,
    save_stamped_table,
)
from world import Instance, load_instance


def _row_from_result(
    label: str,
    heuristic_name: str,
    weight: float | None,
    result: SearchResult,
    optimal_cost: int,
) -> dict[str, Any]:
    """Convert a ``SearchResult`` into a standardized summary dictionary."""
    gap_pct: float | None = None
    if result.success and optimal_cost > 0:
        gap_pct = round(((result.total_cost - optimal_cost) / optimal_cost) * 100.0, 2)
    return {
        "planner": label,
        "heuristic": heuristic_name,
        "weight": weight if weight is not None else "-",
        "success": result.success,
        "total_cost": result.total_cost if result.success else None,
        "optimality_gap_pct": gap_pct,
        "path_length": result.path_length if result.success else None,
        "nodes_expanded": result.nodes_expanded,
        "nodes_generated": result.nodes_generated,
        "runtime_ms": round(result.runtime_ms, 2),
        "peak_memory_kb": round(result.peak_memory_kb, 2),
        "budget_used": result.budget_used if result.success else None,
        "failure_reason": result.failure_reason or "ok",
    }


def _run_randomized_heuristic_audit(base_inst: Instance, num_variants: int = 8) -> pd.DataFrame:
    """Audit admissibility and edge consistency of all 3 heuristics across random stop sets."""
    rng = np.random.default_rng(config.seed_for("part_b_heuristic_audit"))
    traversable = np.argwhere(base_inst.grid >= 0)
    rows: list[dict[str, Any]] = []

    for seed_idx in range(num_variants):
        picks = rng.choice(len(traversable), size=4, replace=False)
        start = (int(traversable[picks[0]][0]), int(traversable[picks[0]][1]))
        stops = tuple((int(traversable[p][0]), int(traversable[p][1])) for p in picks[1:])
        variant = replace(base_inst, start=start, delivery_stops=stops, toll_gates={})
        prob = DeliverySearchProblem(variant)
        ucs_res = ucs(prob, max_expansions=40_000)
        if not ucs_res.success:
            continue
        opt_cost = ucs_res.total_cost
        for h_name, h_fn in HEURISTICS.items():
            c_res = check_consistency_empirical(prob, h_fn, max_states=4000)
            a_res = check_admissibility_empirical(prob, h_fn, ucs_res.states_path, opt_cost)
            astar_res = astar(prob, h_name)
            rows.append(
                {
                    "variant": f"rand_{seed_idx}",
                    "heuristic": h_name,
                    "consistent": bool(c_res["consistent"]),
                    "admissible": bool(a_res["admissible"]),
                    "states_checked": int(c_res["states_checked"]),
                    "edges_checked": int(c_res["edges_checked"]),
                    "optimal_cost": opt_cost,
                    "astar_cost": astar_res.total_cost,
                    "nodes_expanded": astar_res.nodes_expanded,
                }
            )
    return pd.DataFrame(rows)


def run_part_b(
    instance: Instance | None = None,
    output_dir: str | Path | None = None,
    tree_max_expansions: int = 20_000,
    memory_cap_kb: float = 20.0,
) -> dict[str, Any]:
    """Execute the full Part B search benchmark suite and save stamped CSV/MD/PNG outputs."""
    inst = instance if instance is not None else load_instance()
    out_dir = Path(output_dir) if output_dir is not None else Path(config.OUTPUT_DIR) / "part_b"
    out_dir.mkdir(parents=True, exist_ok=True)

    prob = DeliverySearchProblem(inst)

    # 1. Core planners on the official 3-stop problem
    ucs_res = ucs(prob)
    opt_cost = ucs_res.total_cost
    bfs_res = bfs(prob)
    dls_res = dls(prob, depth_limit=25, max_expansions=tree_max_expansions)
    ids_res = ids(prob, max_depth=60, max_expansions=tree_max_expansions)
    greedy_res = greedy_best_first(prob, heuristic="h_dakiya")

    astar_results = {h_name: astar(prob, heuristic=h_name) for h_name in ("h_manhattan", "h_farthest", "h_dakiya")}
    wa_weights = (1.25, 1.5, 2.0, 3.0)
    wa_results = {w: weighted_astar(prob, heuristic="h_dakiya", weight=w) for w in wa_weights}

    comparison_rows = [
        _row_from_result("BFS", "-", None, bfs_res, opt_cost),
        _row_from_result("UCS", "-", None, ucs_res, opt_cost),
        _row_from_result(f"DLS (d<=25, cap={tree_max_expansions})", "-", None, dls_res, opt_cost),
        _row_from_result(f"IDS (max=60, cap={tree_max_expansions})", "-", None, ids_res, opt_cost),
        _row_from_result("Greedy Best-First", "h_dakiya", None, greedy_res, opt_cost),
        _row_from_result("A*", "h_manhattan", 1.0, astar_results["h_manhattan"], opt_cost),
        _row_from_result("A*", "h_farthest", 1.0, astar_results["h_farthest"], opt_cost),
        _row_from_result("A*", "h_dakiya", 1.0, astar_results["h_dakiya"], opt_cost),
    ]
    for w in wa_weights:
        comparison_rows.append(_row_from_result(f"Weighted A* (w={w})", "h_dakiya", w, wa_results[w], opt_cost))

    comparison_df = pd.DataFrame(comparison_rows)

    # 2. Official instance empirical consistency & admissibility audit
    official_audit_rows = []
    for h_name in ("h_manhattan", "h_farthest", "h_dakiya"):
        h_fn = HEURISTICS[h_name]
        c_res = check_consistency_empirical(prob, h_fn, max_states=15_000)
        a_res = check_admissibility_empirical(prob, h_fn, ucs_res.states_path, opt_cost)
        official_audit_rows.append(
            {
                "variant": f"official_{inst.instance_id}",
                "heuristic": h_name,
                "consistent": bool(c_res["consistent"]),
                "admissible": bool(a_res["admissible"]),
                "states_checked": int(c_res["states_checked"]),
                "edges_checked": int(c_res["edges_checked"]),
                "optimal_cost": opt_cost,
                "astar_cost": astar_results[h_name].total_cost,
                "nodes_expanded": astar_results[h_name].nodes_expanded,
            }
        )
    random_audit_df = _run_randomized_heuristic_audit(inst, num_variants=8)
    audit_df = pd.concat([pd.DataFrame(official_audit_rows), random_audit_df], ignore_index=True)

    # 3. Tight memory-limit benchmark (1-stop subproblem of de0537b9 where IDS fits O(d) stack)
    mem_sub_inst = replace(inst, delivery_stops=(inst.delivery_stops[2],))
    mem_sub_prob = DeliverySearchProblem(mem_sub_inst)
    mem_ucs = ucs(mem_sub_prob, memory_limit_kb=memory_cap_kb)
    mem_astar = astar(mem_sub_prob, heuristic="h_manhattan", memory_limit_kb=memory_cap_kb)
    mem_ids = ids(mem_sub_prob, max_depth=16, memory_limit_kb=memory_cap_kb)

    memory_df = pd.DataFrame(
        [
            {
                "algorithm": "UCS",
                "memory_limit_kb": memory_cap_kb,
                "success": mem_ucs.success,
                "total_cost": mem_ucs.total_cost if mem_ucs.success else None,
                "nodes_expanded": mem_ucs.nodes_expanded,
                "peak_memory_kb": round(mem_ucs.peak_memory_kb, 2),
                "failure_reason": mem_ucs.failure_reason or "ok",
            },
            {
                "algorithm": "A* (h_manhattan)",
                "memory_limit_kb": memory_cap_kb,
                "success": mem_astar.success,
                "total_cost": mem_astar.total_cost if mem_astar.success else None,
                "nodes_expanded": mem_astar.nodes_expanded,
                "peak_memory_kb": round(mem_astar.peak_memory_kb, 2),
                "failure_reason": mem_astar.failure_reason or "ok",
            },
            {
                "algorithm": "IDS (O(d) stack)",
                "memory_limit_kb": memory_cap_kb,
                "success": mem_ids.success,
                "total_cost": mem_ids.total_cost if mem_ids.success else None,
                "nodes_expanded": mem_ids.nodes_expanded,
                "peak_memory_kb": round(mem_ids.peak_memory_kb, 2),
                "failure_reason": mem_ids.failure_reason or "ok",
            },
        ]
    )

    comp_csv = save_stamped_table(
        comparison_df,
        out_dir / "part_b_search_comparison.csv",
        title=f"Part B Search Benchmark ({inst.instance_id}, {inst.grid_size}x{inst.grid_size})",
    )
    comp_md = save_stamped_table(
        comparison_df,
        out_dir / "part_b_search_comparison.md",
        title=f"Part B Search Benchmark ({inst.instance_id})",
    )
    audit_csv = save_stamped_table(
        audit_df,
        out_dir / "heuristic_admissibility_consistency.csv",
        title=f"Heuristic Admissibility & Consistency Audit ({inst.instance_id})",
    )
    memory_csv = save_stamped_table(
        memory_df,
        out_dir / "ids_vs_astar_memory.csv",
        title=f"Tight Memory Cap ({memory_cap_kb:.1f} KiB) Suite (1-stop {inst.delivery_stops[2]})",
    )

    # 4. Stamped 3-panel summary chart
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.7))
    fig.patch.set_facecolor("#ffffff")

    exp_labels = ["UCS", "A*\nManh.", "A*\nFarth.", "A*\nDakiya", "wA*\nw=1.5", "Greedy\nDakiya"]
    exp_vals = [
        ucs_res.nodes_expanded,
        astar_results["h_manhattan"].nodes_expanded,
        astar_results["h_farthest"].nodes_expanded,
        astar_results["h_dakiya"].nodes_expanded,
        wa_results[1.5].nodes_expanded,
        greedy_res.nodes_expanded,
    ]
    exp_colors = ["#64748b", "#0ea5e9", "#0284c7", "#059669", "#f59e0b", "#ef4444"]
    bars = ax1.bar(exp_labels, exp_vals, color=exp_colors, width=0.6)
    ax1.set_ylabel("Nodes Expanded")
    ax1.set_title(f"Search Space Pruning on {inst.instance_id}")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_ylim(0, max(exp_vals) * 1.15)
    for b, val in zip(bars, exp_vals):
        ax1.text(b.get_x() + b.get_width() * 0.5, val + max(exp_vals) * 0.02, f"{val:,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    w_points = [1.0, *wa_weights]
    w_exp = [astar_results["h_dakiya"].nodes_expanded, *[wa_results[w].nodes_expanded for w in wa_weights]]
    w_gaps = [0.0, *[((wa_results[w].total_cost - opt_cost) / opt_cost) * 100.0 for w in wa_weights]]
    ax2_twin = ax2.twinx()
    l1 = ax2.plot(w_points, w_exp, marker="o", color="#0284c7", linewidth=2.2, label="Nodes Expanded")
    l2 = ax2_twin.plot(w_points, w_gaps, marker="s", linestyle="--", color="#dc2626", linewidth=2.0, label="Optimality Gap (%)")
    ax2.set_xlabel("Heuristic Weight w (f = g + w * h_dakiya)")
    ax2.set_ylabel("Nodes Expanded", color="#0284c7")
    ax2_twin.set_ylabel("Cost Gap vs UCS (%)", color="#dc2626")
    ax2.set_title("Weighted A*: Speed vs Suboptimality")
    ax2.grid(True, linestyle="--", alpha=0.3)
    lines = l1 + l2
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8)

    mem_labels = ["UCS", "A*\n(Manh.)", "IDS\n(O(d))"]
    mem_vals = [mem_ucs.peak_memory_kb, mem_astar.peak_memory_kb, mem_ids.peak_memory_kb]
    mem_colors = ["#ef4444" if not r.success else "#10b981" for r in (mem_ucs, mem_astar, mem_ids)]
    m_bars = ax3.bar(mem_labels, mem_vals, color=mem_colors, width=0.52)
    ax3.axhline(memory_cap_kb, color="#0f172a", linestyle="--", linewidth=1.6, label=f"Cap ({memory_cap_kb:.0f} KiB)")
    ax3.set_ylabel("Peak Traced Heap (KiB)")
    ax3.set_title("Strict Memory Cap: IDS vs Best-First")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.set_ylim(0, max(*mem_vals, memory_cap_kb) * 1.25)
    ax3.legend(loc="upper right", fontsize=8)
    for b, val, res in zip(m_bars, mem_vals, (mem_ucs, mem_astar, mem_ids)):
        status_tag = "OK" if res.success else "OOM"
        ax3.text(b.get_x() + b.get_width() * 0.5, val + 0.6, f"{val:.1f} KiB\n({status_tag})", ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig_path = save_stamped_figure(fig, out_dir / "part_b_search_comparison.png")
    plt.close(fig)

    print_stamped(
        f"Part B Complete (Official {inst.instance_id} Optimal Cost = {opt_cost})\n\n"
        + format_stamped_table(comparison_df, "Part B Search Comparison")
        + "\n\n"
        + format_stamped_table(memory_df, f"Tight Memory Limit ({memory_cap_kb:.1f} KiB) Comparison")
    )

    return {
        "comparison_df": comparison_df,
        "audit_df": audit_df,
        "memory_df": memory_df,
        "optimal_cost": opt_cost,
        "artifacts": {
            "comparison_csv": comp_csv,
            "comparison_md": comp_md,
            "audit_csv": audit_csv,
            "memory_csv": memory_csv,
            "comparison_png": fig_path,
        },
    }


if __name__ == "__main__":
    run_part_b()
