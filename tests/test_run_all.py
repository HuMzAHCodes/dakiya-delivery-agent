"""Tests for Part E 30-scenario benchmarks, ablation study, and run_all.py."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import config
from experiments.exp_part_e import compute_mean_ci95, run_part_e
from run_all import run_all
from search import (
    DeliverySearchProblem,
    check_admissibility_empirical,
    check_consistency_empirical,
    h_dakiya,
    h_dakiya_no_entry_cost,
)
from world import load_instance


def test_h_dakiya_no_entry_cost_admissible_and_dominated() -> None:
    """Ablated heuristic must remain admissible, consistent, and <= h_dakiya."""
    inst = load_instance()
    prob = DeliverySearchProblem(inst)
    init = prob.initial_state
    assert 0 <= h_dakiya_no_entry_cost(init, prob) <= h_dakiya(init, prob)

    cons = check_consistency_empirical(prob, h_dakiya_no_entry_cost, max_states=1500)
    assert cons["consistent"] is True

    # Check exact goal = 0
    from search import DeliveryState

    goal_state = DeliveryState(inst.start[0], inst.start[1], prob.all_stops_mask, inst.toll_budget)
    assert h_dakiya_no_entry_cost(goal_state, prob) == 0

    from search import astar

    opt = astar(prob, "h_dakiya")
    assert opt.success
    adm = check_admissibility_empirical(prob, h_dakiya_no_entry_cost, opt.states_path, opt.total_cost)
    assert adm["admissible"] is True


def test_compute_mean_ci95_basic() -> None:
    """95% CI helper computes accurate mean and positive half-width for varied samples."""
    stats = compute_mean_ci95([10.0, 12.0, 14.0, 16.0, 18.0])
    assert stats["n"] == 5
    assert abs(stats["mean"] - 14.0) < 1e-9
    assert stats["ci95"] > 0.0
    assert stats["ci_low"] < stats["mean"] < stats["ci_high"]


def test_part_e_outputs_and_stamping(tmp_path: Path) -> None:
    """run_part_e generates stamped CSVs, Markdown tables, and PNG figures."""
    out = run_part_e(output_dir=tmp_path / "part_e", num_scenarios=3)
    assert out["num_scenarios"] == 3
    assert len(out["summary_df"]) == 4
    assert len(out["ablation_df"]) == 3
    assert len(out["failure_df"]) == 4

    for key, path_str in out["files"].items():
        path = Path(path_str)
        assert path.exists(), f"Missing Part E artifact: {key} -> {path}"
        assert path.stat().st_size > 0
        if path.suffix in {".csv", ".md"}:
            text = path.read_text(encoding="utf-8")
            assert config.STAMP in text, f"Missing group stamp in {path.name}"

    ab_df: pd.DataFrame = out["ablation_df"]
    full_nodes = float(ab_df.iloc[0]["nodes_mean"])
    manh_nodes = float(ab_df.iloc[2]["nodes_mean"])
    assert full_nodes <= manh_nodes


def test_run_all_orchestration_in_temp_dir(tmp_path: Path) -> None:
    """run_all executes Parts A-E cleanly and writes stamped summary + manifest."""
    res = run_all(
        output_dir=tmp_path / "outputs",
        live_llm=False,
        num_scenarios=2,
        num_games=2,
    )
    summary_df: pd.DataFrame = res["summary_df"]
    assert list(summary_df["part"]) == ["Part A", "Part B", "Part C", "Part D", "Part E"]
    assert all(summary_df["status"] == "OK")

    manifest_path = Path(res["manifest_path"])
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["stamp"] == config.STAMP
    assert manifest["instance_id"] == config.EXPECTED_INSTANCE_ID
    assert manifest["live_llm"] is False
    assert len(manifest["parts"]) == 5

    summary_csv = Path(res["summary_csv"])
    assert config.STAMP in summary_csv.read_text(encoding="utf-8")
