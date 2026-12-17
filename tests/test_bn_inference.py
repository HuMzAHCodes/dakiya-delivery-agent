"""Tests for Sprint P06: pgmpy exact inference, explaining away,
from-scratch rejection sampling, risk_map routing, and Task 3 experiment outputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config
from experiments.exp_task3_risk import run_task3_risk_experiment
from risk import (
    benchmark_rejection_vs_exact,
    build_delivery_risk_bn,
    build_pgmpy_model,
    explaining_away_analysis,
)
from search import cost, plan
from world import load_project_instance


def test_explaining_away_holds() -> None:
    inst, ext = load_project_instance()
    bn = build_delivery_risk_bn(inst, ext, num_runs=2500, alpha=1.0, seed=42)
    model = build_pgmpy_model(bn)
    res = explaining_away_analysis(model)
    assert res["explained_away"] is True
    assert res["p_rain_given_delay_and_roadworks"] < res["p_rain_given_delay"]
    assert res["delta"] < 0.0


def test_rejection_sampling_from_scratch_no_pgmpy_sampling() -> None:
    import ast

    tree = ast.parse(Path("risk/inference.py").read_text(encoding="utf-8"))
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)
    assert not any("pgmpy.sampling" in mod for mod in imported_modules)

    inst, ext = load_project_instance()
    bn = build_delivery_risk_bn(inst, ext, num_runs=2500, alpha=1.0, seed=42)

    bench_delay = benchmark_rejection_vs_exact(
        bn,
        "delay",
        {"weather": "Clear", "rush_hour": "OffPeak"},
        sample_counts=(1000, 100000),
        seed=42,
    )
    assert bench_delay[1]["max_abs_error"] < bench_delay[0]["max_abs_error"]
    assert bench_delay[1]["max_abs_error"] < 0.02

    bench_weather = benchmark_rejection_vs_exact(
        bn,
        "weather",
        {"delay": "Delayed", "roadworks": "Active"},
        sample_counts=(1000, 100000),
        seed=42,
    )
    assert bench_weather[1]["max_abs_error"] < bench_weather[0]["max_abs_error"]


def test_search_plan_and_cost_accept_risk_map() -> None:
    inst, ext = load_project_instance()
    uniform_p = np.full((inst.grid_size, inst.grid_size), 0.5, dtype=float)
    stop = inst.delivery_stops[0]

    base_res = plan(inst.start, stop, instance=inst)
    risk_res = plan(
        inst.start,
        stop,
        instance=inst,
        risk_map=uniform_p,
        risk_lambda=ext.risk_lambda,
    )
    assert base_res.success and risk_res.success
    expected_factor = 1.0 + ext.risk_lambda * 0.5
    assert abs(risk_res.total_cost - base_res.total_cost * expected_factor) < 1e-6

    c_base = cost(inst.start, stop, instance=inst)
    c_risk = cost(inst.start, stop, instance=inst, risk_map=uniform_p, risk_lambda=ext.risk_lambda)
    assert abs(c_risk - c_base * expected_factor) < 1e-6


def test_task3_detour_and_experiment_outputs(tmp_path: Path) -> None:
    summary = run_task3_risk_experiment(output_dir=tmp_path)
    assert summary["explaining_away"]["explained_away"] is True
    assert summary["detour"]["detour_found"] is True
    assert summary["detour"]["baseline_path"] != summary["detour"]["risk_aware_path"]

    csv_path = Path(summary["artifacts"]["csv"])
    md_path = Path(summary["artifacts"]["md"])
    png_path = Path(summary["artifacts"]["png"])
    assert csv_path.exists() and md_path.exists() and png_path.exists()

    raw_header = csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert config.STAMP in raw_header

    df = pd.read_csv(csv_path, comment="#")
    assert len(df) == 4
    assert (df["Rej100kAbsErr"] < df["Rej1kAbsErr"]).all()
