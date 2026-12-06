"""Single-command reproducible orchestrator for Dakiya (CS-370 OEL Parts A–E).

Usage:
    python run_all.py
    python run_all.py --live-llm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd

_REPO_ROOT = str(Path(__file__).resolve().parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import config
from experiments.exp_part_a import run_part_a
from experiments.exp_part_b import run_part_b
from experiments.exp_part_c import run_part_c_experiments
from experiments.exp_part_d import run_part_d_experiment
from experiments.exp_part_e import run_part_e
from utils.stamping import format_stamped_table, print_stamped, save_stamped_table
from world import load_instance


def run_all(
    *,
    output_dir: str | Path | None = None,
    live_llm: bool = False,
    num_scenarios: int | None = None,
    num_games: int | None = None,
) -> dict[str, Any]:
    """Run Parts A through E sequentially and persist stamped summary artifacts."""
    total_t0 = time.perf_counter()
    out_root = Path(output_dir) if output_dir is not None else Path(config.OUTPUT_DIR)
    out_root.mkdir(parents=True, exist_ok=True)

    inst = load_instance()
    n_scen = int(num_scenarios) if num_scenarios is not None else int(config.NUM_SCENARIOS)
    n_games = int(num_games) if num_games is not None else int(config.NUM_GAMES)

    summary_rows: list[dict[str, Any]] = []
    part_results: dict[str, Any] = {}

    # Part A
    t0 = time.perf_counter()
    res_a = run_part_a(instance=inst, output_dir=out_root / "part_a")
    dt_a = round(time.perf_counter() - t0, 2)
    part_results["A"] = res_a
    summary_rows.append(
        {
            "part": "Part A",
            "description": "Vectorized Cost Map & World Model",
            "runtime_s": dt_a,
            "status": "OK",
            "key_metric": f"Official {inst.grid_size}x{inst.grid_size} speedup={res_a['official_benchmark'].speedup:.1f}x",
            "primary_artifact": str(res_a["artifacts"]["speedup_png"]),
        }
    )

    # Part B
    t0 = time.perf_counter()
    res_b = run_part_b(instance=inst, output_dir=out_root / "part_b")
    dt_b = round(time.perf_counter() - t0, 2)
    part_results["B"] = res_b
    summary_rows.append(
        {
            "part": "Part B",
            "description": "Single-Agent Search & Heuristic Audit",
            "runtime_s": dt_b,
            "status": "OK",
            "key_metric": f"Optimal cost={res_b['optimal_cost']}",
            "primary_artifact": str(res_b["artifacts"]["comparison_png"]),
        }
    )

    # Part C
    t0 = time.perf_counter()
    res_c = run_part_c_experiments(instance=inst, output_dir=out_root / "part_c", num_games=n_games)
    dt_c = round(time.perf_counter() - t0, 2)
    part_results["C"] = res_c
    t_df = res_c["tournament_result"].summary_df
    hybrid_row = t_df[t_df["strategy"].astype(str).str.contains("Hybrid", case=False)]
    key_c = (
        f"Hybrid win={hybrid_row.iloc[0]['win_rate_95ci']}"
        if not hybrid_row.empty
        else f"{n_games} games complete"
    )
    summary_rows.append(
        {
            "part": "Part C",
            "description": f"Adversarial Reduced Game & {n_games}-Game Tournament",
            "runtime_s": dt_c,
            "status": "OK",
            "key_metric": key_c,
            "primary_artifact": str(res_c["artifacts"]["tournament_fig"]),
        }
    )

    # Part D
    t0 = time.perf_counter()
    res_d = run_part_d_experiment(output_dir=out_root, live_llm=live_llm)
    dt_d = round(time.perf_counter() - t0, 2)
    part_results["D"] = res_d
    comp_d = res_d["comparison"]
    raw_rate = float(comp_d.iloc[1]["compliant_success_rate_pct"])
    val_rate = float(comp_d.iloc[2]["compliant_success_rate_pct"])
    summary_rows.append(
        {
            "part": "Part D",
            "description": f"20-Request LLM Dispatcher ({res_d['bundle'].source_mode})",
            "runtime_s": dt_d,
            "status": "OK",
            "key_metric": f"Raw={raw_rate:.0f}% -> Validated={val_rate:.0f}%",
            "primary_artifact": str(res_d["files"]["comparison_fig"]),
        }
    )

    # Part E
    t0 = time.perf_counter()
    res_e = run_part_e(instance=inst, output_dir=out_root / "part_e", num_scenarios=n_scen)
    dt_e = round(time.perf_counter() - t0, 2)
    part_results["E"] = res_e
    ab_df = res_e["ablation_df"]
    astar_red = float(ab_df.iloc[0]["node_reduction_vs_manhattan_pct"])
    summary_rows.append(
        {
            "part": "Part E",
            "description": f"{n_scen}-Scenario Benchmark, Ablation & Failures",
            "runtime_s": dt_e,
            "status": "OK",
            "key_metric": f"h_dakiya reduces nodes by {astar_red:.1f}% vs Manhattan",
            "primary_artifact": str(res_e["files"]["ci_fig"]),
        }
    )

    total_runtime_s = round(time.perf_counter() - total_t0, 2)
    summary_df = pd.DataFrame(summary_rows)
    summary_csv = save_stamped_table(
        summary_df,
        out_root / "run_all_summary.csv",
        title=f"Dakiya Full Reproduction Summary (Total={total_runtime_s:.2f}s)",
    )
    summary_md = save_stamped_table(
        summary_df,
        out_root / "run_all_summary.md",
        title=f"Dakiya Full Reproduction Summary ({inst.instance_id}, Total={total_runtime_s:.2f}s)",
    )

    manifest = {
        "stamp": config.STAMP,
        "instance_id": inst.instance_id,
        "grid_size": inst.grid_size,
        "slip_probability": float(inst.slip_probability),
        "wind_probability": float(inst.wind_probability),
        "toll_budget": int(inst.toll_budget),
        "tolls_enabled": bool(config.TOLLS_ENABLED),
        "wind_enabled": bool(config.WIND_ENABLED),
        "third_twist_enabled": bool(config.THIRD_TWIST_ENABLED),
        "num_scenarios": n_scen,
        "num_games": n_games,
        "live_llm": bool(live_llm),
        "total_runtime_s": total_runtime_s,
        "parts": summary_rows,
        "summary_csv": str(summary_csv),
        "summary_md": str(summary_md),
    }
    manifest_path = out_root / "run_all_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print_stamped(
        format_stamped_table(
            summary_df,
            f"DAKIYA FULL REPRODUCTION COMPLETE | Instance={inst.instance_id} | "
            f"slip={inst.slip_probability:.2f} | Total={total_runtime_s:.2f}s",
        )
    )

    return {
        "manifest": manifest,
        "manifest_path": str(manifest_path),
        "summary_df": summary_df,
        "summary_csv": str(summary_csv),
        "summary_md": str(summary_md),
        "total_runtime_s": total_runtime_s,
        "results": part_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run all Dakiya OEL experiments (Parts A–E).")
    parser.add_argument(
        "--live-llm",
        action="store_true",
        help="Refresh Part D recorded traces against live Gemini instead of offline replay.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Root output directory (defaults to config.OUTPUT_DIR).",
    )
    parser.add_argument(
        "--num-scenarios",
        type=int,
        default=None,
        help="Override number of Part E scenarios (default: config.NUM_SCENARIOS = 30).",
    )
    parser.add_argument(
        "--num-games",
        type=int,
        default=None,
        help="Override number of Part C tournament games (default: config.NUM_GAMES = 30).",
    )
    args = parser.parse_args(argv)
    run_all(
        output_dir=args.output_dir,
        live_llm=args.live_llm,
        num_scenarios=args.num_scenarios,
        num_games=args.num_games,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
