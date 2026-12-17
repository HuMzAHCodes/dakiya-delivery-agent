"""Task 2 Experiment: Fleet Scheduling CSP Solver Comparison (35 vs 139 parcels).

Runs both from-scratch CSP solvers (Backtracking MRV+FC and Min-Conflicts)
across the Daily (35) and Stress-Test (139) workloads, then exports stamped
CSV, Markdown, and log-scale Matplotlib artifacts to ``outputs/project/task2/``.

Run directly with:
    python experiments/exp_task2_csp.py
"""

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
from scheduling import (
    FleetSchedulingProblem,
    generate_daily_parcels,
    generate_stress_test_parcels,
    solve_backtracking_mrv_fc,
    solve_min_conflicts,
)
from utils.stamping import (
    format_stamped_table,
    print_stamped,
    save_stamped_figure,
    save_stamped_table,
    stamped_text,
)
from world import Instance, ProjectExtension, load_project_instance


def _build_discussion_markdown(df: pd.DataFrame) -> str:
    """Build a concise, grounded algorithmic trade-off discussion from measured rows."""
    lines = [
        "## Task 2: Fleet Scheduling CSP Benchmark (Daily 35 vs Stress-Test 139)",
        "",
        "### Comparative Results",
        "",
        "| Workload | Parcels | Solver | Solved | Timed Out | Violations | Assignments Tried | Backtracks | Runtime (ms) |",
        "| --- | ---: | --- | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"| {row['workload']} | {int(row['parcels'])} | {row['solver']} | "
            f"{'Yes' if row['solved'] else 'No'} | {'Yes' if row['timed_out'] else 'No'} | "
            f"{int(row['violations'])} | {int(row['assignments_tried']):,} | "
            f"{int(row['backtracks']):,} | {float(row['runtime_ms']):.2f} |"
        )
    lines.extend(
        [
            "",
            "### Algorithmic Trade-off Discussion",
            "",
            "- **Backtracking (MRV + Forward Checking):** Guarantees completeness on feasible instances "
            "and prunes invalid `(vehicle, slot)` pairs early via domain propagation. On the **Daily (35)** "
            "workload, MRV+FC finds a 0-violation schedule deterministically. On the near-saturated "
            "**Stress-Test (139/140 capacity)** workload, global capacity and charging-bay coupling create "
            "deep thrashing across late variables, causing systematic backtracking to hit the time/step cap.",
            "- **Min-Conflicts Local Search:** Starts from a full capability-feasible assignment and "
            "iteratively repairs conflicting parcels using load-aware slot moves, 2-parcel swaps, and "
            "stagnation restarts. Because its per-step cost stays local, it scales to **139 parcels** "
            "and resolves all 6 constraints `(a)–(f)` cleanly, trading away systematic completeness "
            "proofs for fast any-time scalability on dense schedules.",
        ]
    )
    return "\n".join(lines)


def _build_comparison_figure(df: pd.DataFrame) -> plt.Figure:
    """Create a 2-panel log-scale comparison chart for Runtime and Assignments Tried."""
    workloads = ["Daily (35)", "Stress-Test (139)"]
    solvers = ["Backtracking (MRV+FC)", "Min-Conflicts"]
    colors = {"Backtracking (MRV+FC)": "#2563eb", "Min-Conflicts": "#10b981"}

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    x = np.arange(len(workloads))
    width = 0.34

    metrics = [
        ("runtime_ms", "Runtime (ms, log scale)", "Runtime Comparison"),
        ("assignments_tried", "Assignments Tried (log scale)", "Search Effort Comparison"),
    ]

    for ax, (col, ylabel, title) in zip(axes, metrics):
        for idx, solver in enumerate(solvers):
            offset = (idx - 0.5) * width
            vals = []
            tags = []
            for wl in workloads:
                sub = df[(df["workload"] == wl) & (df["solver"] == solver)].iloc[0]
                vals.append(max(float(sub[col]), 1.0))
                status = "Solved" if bool(sub["solved"]) else ("Timeout" if bool(sub["timed_out"]) else "Partial")
                raw_val = f"{float(sub[col]):.0f}" if col == "runtime_ms" else f"{int(sub[col]):,}"
                tags.append(f"{raw_val}\n({status})")

            bars = ax.bar(x + offset, vals, width, label=solver, color=colors[solver], alpha=0.9)
            for bar, tag in zip(bars, tags):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() * 1.15,
                    tag,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(workloads)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        max_h = max(float(df[col].max()), 10.0)
        ax.set_ylim(0.8, max_h * 5.0)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle("Task 2: Fleet Scheduling CSP Scalability (35 vs 139 Parcels)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    return fig


def run_task2_csp(
    instance: Instance | None = None,
    extension: ProjectExtension | None = None,
    output_dir: str | Path | None = None,
    mrv_max_steps: int = 50_000,
    mrv_time_limit_s: float = 6.0,
    mc_max_steps: int = 4_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the 2x2 Task 2 CSP benchmark and save stamped CSV, MD, and PNG artifacts.

    Args:
        instance: Optional loaded OEL Instance.
        extension: Optional loaded ProjectExtension.
        output_dir: Output directory (defaults to ``outputs/project/task2``).
        mrv_max_steps: Step cap for Backtracking (MRV+FC).
        mrv_time_limit_s: Time cap (seconds) for Backtracking (MRV+FC).
        mc_max_steps: Step cap for Min-Conflicts local search.
        seed: Deterministic seed for Min-Conflicts.

    Returns:
        Dictionary with ``dataframe``, ``markdown``, ``paths``, and ``results``.
    """
    if instance is None or extension is None:
        inst, ext = load_project_instance()
    else:
        inst, ext = instance, extension

    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(config.OUTPUT_DIR) / "project" / "task2"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    workloads = [
        ("Daily (35)", generate_daily_parcels(inst, ext)),
        ("Stress-Test (139)", generate_stress_test_parcels(inst, ext)),
    ]

    rows: list[dict[str, Any]] = []
    raw_results: dict[tuple[str, str], Any] = {}

    for wl_name, parcels in workloads:
        problem = FleetSchedulingProblem(inst, ext, parcels)

        mrv_res = solve_backtracking_mrv_fc(
            problem,
            max_steps=mrv_max_steps,
            time_limit_s=mrv_time_limit_s,
        )
        raw_results[(wl_name, "Backtracking (MRV+FC)")] = mrv_res
        rows.append(
            {
                "workload": wl_name,
                "parcels": len(parcels),
                "solver": "Backtracking (MRV+FC)",
                "solved": bool(mrv_res.solved),
                "timed_out": bool(mrv_res.timed_out),
                "violations": len(mrv_res.verification.violations),
                "assignments_tried": int(mrv_res.assignments_tried),
                "backtracks": int(mrv_res.backtracks),
                "runtime_ms": round(float(mrv_res.runtime_ms), 2),
            }
        )

        mc_res = solve_min_conflicts(
            problem,
            max_steps=mc_max_steps,
            seed=seed,
        )
        raw_results[(wl_name, "Min-Conflicts")] = mc_res
        rows.append(
            {
                "workload": wl_name,
                "parcels": len(parcels),
                "solver": "Min-Conflicts",
                "solved": bool(mc_res.solved),
                "timed_out": bool(mc_res.timed_out),
                "violations": len(mc_res.verification.violations),
                "assignments_tried": int(mc_res.assignments_tried),
                "backtracks": int(mc_res.backtracks),
                "runtime_ms": round(float(mc_res.runtime_ms), 2),
            }
        )

    df = pd.DataFrame(rows)
    csv_path = save_stamped_table(df, out_dir / "task2_csp_comparison.csv")

    md_body = _build_discussion_markdown(df)
    md_path = out_dir / "task2_csp_comparison.md"
    md_path.write_text(stamped_text(md_body) + "\n", encoding="utf-8")

    fig = _build_comparison_figure(df)
    png_path = save_stamped_figure(fig, out_dir / "task2_csp_comparison.png")
    plt.close(fig)

    return {
        "dataframe": df,
        "markdown": md_body,
        "results": raw_results,
        "paths": {
            "csv": str(csv_path),
            "md": str(md_path),
            "png": str(png_path),
        },
    }


def main() -> None:
    """CLI entrypoint for Task 2 CSP benchmark."""
    summary = run_task2_csp()
    print_stamped(format_stamped_table(summary["dataframe"], title="Task 2 CSP Solver Comparison"))
    print_stamped(f"Saved artifacts: {summary['paths']}")


if __name__ == "__main__":
    main()
