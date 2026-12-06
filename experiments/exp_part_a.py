"""Part A Experiment: Vectorized vs Pure-Python Loop Cost-Map Benchmark.

Run directly with:
    python experiments/exp_part_a.py
"""

from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import config
from utils.stamping import (
    format_stamped_table,
    print_stamped,
    save_stamped_figure,
    save_stamped_table,
)
from world import (
    Instance,
    benchmark_cost_map,
    benchmark_scaling,
    load_instance,
    summarize_terrain_distribution,
)


def run_part_a(
    instance: Instance | None = None,
    output_dir: str | Path | None = None,
    repeats: int = 200,
) -> dict[str, Any]:
    """Run Part A cost-map benchmarks and save stamped charts and tables.

    Args:
        instance: Optional loaded instance (defaults to official ``de0537b9``).
        output_dir: Base output folder (defaults to ``config.OUTPUT_DIR / "part_a"``).
        repeats: Timed repetitions for the primary ``33x33`` benchmark.

    Returns:
        Dictionary containing benchmark results, DataFrames, and written file paths.
    """
    inst = instance if instance is not None else load_instance()
    out_dir = Path(output_dir) if output_dir is not None else Path(config.OUTPUT_DIR) / "part_a"
    out_dir.mkdir(parents=True, exist_ok=True)

    official_bench = benchmark_cost_map(inst, repeats=repeats)
    scaling_results = benchmark_scaling(inst, sizes=(20, inst.grid_size, 64, 128, 256), repeats=max(40, repeats // 4))
    terrain_rows = summarize_terrain_distribution(inst)

    bench_df = pd.DataFrame(
        [
            {
                "grid_size": f"{res.grid_size}x{res.grid_size}",
                "cells": res.num_cells,
                "repeats": res.repeats,
                "vectorized_ms": round(res.vectorized_mean_ms, 5),
                "vectorized_std_ms": round(res.vectorized_std_ms, 5),
                "loop_ms": round(res.loop_mean_ms, 5),
                "loop_std_ms": round(res.loop_std_ms, 5),
                "speedup_x": round(res.speedup, 2),
                "identical": res.outputs_identical,
            }
            for res in scaling_results
        ]
    )
    terrain_df = pd.DataFrame(terrain_rows)

    bench_csv = save_stamped_table(
        bench_df,
        out_dir / "cost_map_benchmark.csv",
        title="Part A Cost-Map Vectorization Speedup",
    )
    bench_md = save_stamped_table(
        bench_df,
        out_dir / "cost_map_benchmark.md",
        title=f"Part A Cost-Map Benchmark (Official {inst.instance_id} = {inst.grid_size}x{inst.grid_size})",
    )
    terrain_csv = save_stamped_table(
        terrain_df,
        out_dir / "terrain_distribution.csv",
        title=f"Terrain Distribution ({inst.instance_id})",
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    fig.patch.set_facecolor("#ffffff")

    methods = ["Vectorized\n(NumPy Fancy Index)", "Pure-Python\n(Nested Loop)"]
    times_ms = [official_bench.vectorized_mean_ms, official_bench.loop_mean_ms]
    errs_ms = [official_bench.vectorized_std_ms, official_bench.loop_std_ms]
    bars = ax1.bar(methods, times_ms, yerr=errs_ms, capsize=5, color=["#0284c7", "#64748b"], width=0.52)
    ax1.set_ylabel("Mean Build Time (ms)")
    ax1.set_title(
        f"Official {inst.grid_size}x{inst.grid_size} ({inst.instance_id}) Speedup: {official_bench.speedup:.1f}x"
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_ylim(0, max(t + e for t, e in zip(times_ms, errs_ms)) * 1.20)
    for bar, val, err in zip(bars, times_ms, errs_ms):
        ax1.text(
            bar.get_x() + bar.get_width() * 0.5,
            val + err + max(times_ms) * 0.025,
            f"{val:.4f} ms",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    sizes = [res.grid_size for res in scaling_results]
    vec_series = [res.vectorized_mean_ms for res in scaling_results]
    loop_series = [res.loop_mean_ms for res in scaling_results]
    ax2.plot(sizes, loop_series, marker="o", color="#475569", linewidth=2.0, label="Pure-Python Loop")
    ax2.plot(sizes, vec_series, marker="s", color="#0284c7", linewidth=2.2, label="NumPy Vectorized")
    ax2.axvline(inst.grid_size, color="#f97316", linestyle=":", linewidth=1.6, label=f"Official ({inst.grid_size}x{inst.grid_size})")
    ax2.set_yscale("log")
    ax2.set_xlabel("Square Grid Width N (N x N cells)")
    ax2.set_ylabel("Mean Build Time (ms, log scale)")
    ax2.set_title("Vectorization Scaling Across Grid Sizes")
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)
    ax2.legend(frameon=True, fontsize=8.5)

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig_path = save_stamped_figure(fig, out_dir / "cost_map_speedup.png")
    plt.close(fig)

    summary_text = (
        f"Part A Cost-Map Benchmark (Instance {inst.instance_id}, {inst.grid_size}x{inst.grid_size}, {repeats} repeats)\n"
        f"Vectorized: {official_bench.vectorized_mean_ms:.5f} ms | "
        f"Loop: {official_bench.loop_mean_ms:.5f} ms | "
        f"Speedup: {official_bench.speedup:.2f}x | "
        f"Bit-for-bit identical: {official_bench.outputs_identical}\n\n"
        + format_stamped_table(bench_df, "Grid Scaling Summary")
    )
    print_stamped(summary_text)

    return {
        "official_benchmark": official_bench,
        "scaling": scaling_results,
        "benchmark_df": bench_df,
        "terrain_df": terrain_df,
        "artifacts": {
            "benchmark_csv": bench_csv,
            "benchmark_md": bench_md,
            "terrain_csv": terrain_csv,
            "speedup_png": fig_path,
        },
    }


if __name__ == "__main__":
    run_part_a()
