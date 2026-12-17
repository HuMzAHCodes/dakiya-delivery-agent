"""Task 3 Part 2 experiment: pgmpy exact inference, explaining away,
from-scratch rejection sampling (1,000 vs 100,000), and risk-aware detour routing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from risk.bayesian_network import DeliveryRiskBN, build_delivery_risk_bn
from risk.inference import (
    benchmark_rejection_vs_exact,
    build_pgmpy_model,
    build_risk_multiplier_map,
    exact_query,
    explaining_away_analysis,
)
from search.api import plan
from utils.stamping import save_stamped_figure, save_stamped_table
from world import Instance, ProjectExtension, load_project_instance


def find_risk_detour_case(
    instance: Instance,
    ext: ProjectExtension,
    bn: DeliveryRiskBN,
    *,
    p_delay_map: np.ndarray | None = None,
    evidence: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Locate a real ``(start, stop)`` corridor pair where ``risk_lambda=1.73`` changes the route."""
    if p_delay_map is None:
        ev = dict(evidence) if evidence is not None else {"weather": "Clear", "rush_hour": "OffPeak"}
        p_delay_map, _ = build_risk_multiplier_map(
            bn, instance, evidence=ev, risk_lambda=ext.risk_lambda
        )

    candidates: list[tuple[tuple[int, int], tuple[int, int]]] = [
        (instance.start, stop) for stop in instance.delivery_stops
    ]
    # Also include pairwise stop-to-stop or depot-to-far-corner pairs if needed
    for s1 in instance.delivery_stops[:6]:
        for s2 in instance.delivery_stops[1:8]:
            if s1 != s2:
                candidates.append((s1, s2))

    # Add jammer-adjacent anchor pairs on the 33x33 grid if stop pairs happen to tie
    for jt in instance.jammer_towers:
        jr, jc = jt
        for dr, dc in ((-4, -4), (-5, 0), (0, -5)):
            a = (max(1, min(instance.grid_size - 2, jr + dr)), max(1, min(instance.grid_size - 2, jc + dc)))
            b = (max(1, min(instance.grid_size - 2, jr - dr)), max(1, min(instance.grid_size - 2, jc - dc)))
            if instance.is_free(a) and instance.is_free(b) and a != b:
                candidates.append((a, b))

    for start_cell, stop_cell in candidates:
        base_res = plan(start_cell, (stop_cell,), instance=instance)
        if not base_res.success or len(base_res.path) < 2:
            continue
        risk_res = plan(
            start_cell,
            (stop_cell,),
            instance=instance,
            risk_map=p_delay_map,
            risk_lambda=ext.risk_lambda,
        )
        if not risk_res.success or len(risk_res.path) < 2:
            continue
        if list(base_res.path) != list(risk_res.path):
            base_risk = float(np.mean([p_delay_map[r, c] for r, c in base_res.path]))
            risk_risk = float(np.mean([p_delay_map[r, c] for r, c in risk_res.path]))
            return {
                "detour_found": True,
                "start": list(start_cell),
                "stop": list(stop_cell),
                "baseline_path": [list(c) for c in base_res.path],
                "risk_aware_path": [list(c) for c in risk_res.path],
                "baseline_cost": float(base_res.total_cost),
                "risk_aware_cost": float(risk_res.total_cost),
                "baseline_steps": len(base_res.path) - 1,
                "risk_aware_steps": len(risk_res.path) - 1,
                "baseline_mean_p_delay": base_risk,
                "risk_aware_mean_p_delay": risk_risk,
            }

    return {"detour_found": False}


def run_task3_risk_experiment(output_dir: Path | None = None) -> dict[str, Any]:
    """Run all Task 3 Part 2 checks and export stamped CSV/MD/PNG artifacts."""
    out_dir = output_dir or (Path(config.OUTPUT_DIR) / "project" / "task3")
    out_dir.mkdir(parents=True, exist_ok=True)

    instance, ext = load_project_instance()
    bn = build_delivery_risk_bn(instance, ext, num_runs=2500, alpha=1.0, seed=42)
    pgmpy_model = build_pgmpy_model(bn)

    # 1. Exact inference queries (>= 3, including explaining away)
    exp_away = explaining_away_analysis(pgmpy_model)
    queries = [
        ("Q1_Delay_WorstCase", "delay", {"weather": "Rain", "rush_hour": "Peak", "roadworks": "Active", "sensor_outage": "Outage"}, "Delayed"),
        ("Q2_Delay_Calm", "delay", {"weather": "Clear", "rush_hour": "OffPeak", "roadworks": "Inactive", "sensor_outage": "Ok"}, "Delayed"),
        ("Q3_ExplainAway_Base", "weather", {"delay": "Delayed"}, "Rain"),
        ("Q4_ExplainAway_Roadworks", "weather", {"delay": "Delayed", "roadworks": "Active"}, "Rain"),
    ]
    query_rows: list[dict[str, Any]] = []
    for qid, qvar, ev, target_state in queries:
        exact_p = exact_query(pgmpy_model, qvar, ev)
        bench = benchmark_rejection_vs_exact(
            bn, qvar, ev, sample_counts=(1000, 100000), seed=42
        )
        b1k, b100k = bench[0], bench[1]
        query_rows.append(
            {
                "QueryID": qid,
                "QueryVar": qvar,
                "TargetState": target_state,
                "Evidence": json.dumps(ev, sort_keys=True),
                "ExactProb": round(float(exact_p[target_state]), 6),
                "Rej1kProb": round(float(b1k["approx_probs"][target_state]), 6),
                "Rej1kAbsErr": round(abs(float(b1k["approx_probs"][target_state]) - float(exact_p[target_state])), 6),
                "Rej1kAccepted": int(b1k["accepted_samples"]),
                "Rej100kProb": round(float(b100k["approx_probs"][target_state]), 6),
                "Rej100kAbsErr": round(abs(float(b100k["approx_probs"][target_state]) - float(exact_p[target_state])), 6),
                "Rej100kAccepted": int(b100k["accepted_samples"]),
            }
        )

    df_queries = pd.DataFrame(query_rows)
    csv_path = save_stamped_table(df_queries, out_dir / "task3_risk_inference.csv", title="Task 3 BN Inference & Rejection Sampling")
    md_path = save_stamped_table(df_queries, out_dir / "task3_risk_inference.md", title="Task 3 BN Inference & Rejection Sampling")

    # 2. Spatial risk map & detour case study
    p_delay_map, _ = build_risk_multiplier_map(
        bn,
        instance,
        evidence={"weather": "Clear", "rush_hour": "OffPeak"},
        risk_lambda=ext.risk_lambda,
    )
    detour = find_risk_detour_case(instance, ext, bn, p_delay_map=p_delay_map)

    # 3. Plot: Rejection Sampling Error (1k vs 100k) + 2D Risk Heatmap & Detour
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=150)

    x = np.arange(len(df_queries))
    w = 0.36
    ax1.bar(x - w / 2, df_queries["Rej1kAbsErr"], width=w, color="#f59e0b", label="Rejection Sampling (1,000)")
    ax1.bar(x + w / 2, df_queries["Rej100kAbsErr"], width=w, color="#0ea5e9", label="Rejection Sampling (100,000)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_queries["QueryID"], rotation=15, ha="right", fontsize=8)
    ax1.set_ylabel("Absolute Error vs pgmpy Exact")
    ax1.set_title("Rejection Sampling Convergence (1k vs 100k)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8)

    masked_risk = np.where(instance.grid < 0, np.nan, p_delay_map)
    im = ax2.imshow(masked_risk, cmap="YlOrRd", origin="upper")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="P(delay = Delayed)")
    if detour.get("detour_found"):
        bp = np.array(detour["baseline_path"])
        rp = np.array(detour["risk_aware_path"])
        ax2.plot(bp[:, 1], bp[:, 0], "--", color="#1e293b", linewidth=2.0, label="Baseline A* (λ=0)")
        ax2.plot(rp[:, 1], rp[:, 0], "-", color="#06b6d4", linewidth=2.4, label=f"Risk-Aware A* (λ={ext.risk_lambda})")
        ax2.scatter([bp[0, 1], bp[-1, 1]], [bp[0, 0], bp[-1, 0]], c="#10b981", s=45, zorder=5)
        ax2.legend(loc="lower right", fontsize=8)
    ax2.set_title("Spatial P(delay) Heatmap & Risk-Aware Detour")
    ax2.set_xlabel("Grid Column")
    ax2.set_ylabel("Grid Row")

    fig.suptitle(f"Task 3 | Explaining-Away Δ={exp_away['delta']:+.4f} | λ={ext.risk_lambda}", fontsize=11, y=0.99)
    fig.tight_layout()
    png_path = save_stamped_figure(fig, out_dir / "task3_risk_inference.png")
    plt.close(fig)

    return {
        "explaining_away": exp_away,
        "queries": query_rows,
        "detour": detour,
        "artifacts": {
            "csv": str(csv_path),
            "md": str(md_path),
            "png": str(png_path),
        },
    }


if __name__ == "__main__":
    summary = run_task3_risk_experiment()
    print("Explaining away:", summary["explaining_away"])
    print("Detour found:", summary["detour"].get("detour_found"), summary["detour"].get("start"), "->", summary["detour"].get("stop"))
    print("Artifacts:", summary["artifacts"])
