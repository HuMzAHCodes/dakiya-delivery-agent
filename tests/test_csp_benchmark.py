"""Tests for Sprint P04 Task 2 CSP benchmark and stamped artifacts."""

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

import config
from experiments.exp_task2_csp import run_task2_csp


def test_run_task2_csp_exports_stamped_artifacts(tmp_path: Path) -> None:
    """run_task2_csp runs all 4 cells and saves stamped CSV, MD, and PNG files."""
    summary = run_task2_csp(output_dir=tmp_path, mrv_time_limit_s=6.0, mc_max_steps=4_000)

    df = summary["dataframe"]
    assert len(df) == 4
    assert set(df["workload"]) == {"Daily (35)", "Stress-Test (139)"}
    assert set(df["solver"]) == {"Backtracking (MRV+FC)", "Min-Conflicts"}
    assert (df["runtime_ms"] > 0).all()
    assert (df["assignments_tried"] > 0).all()

    daily_rows = df[df["workload"] == "Daily (35)"]
    assert bool(daily_rows["solved"].all())
    assert (daily_rows["violations"] == 0).all()

    stress_mc = df[(df["workload"] == "Stress-Test (139)") & (df["solver"] == "Min-Conflicts")].iloc[0]
    assert bool(stress_mc["solved"]) is True
    assert int(stress_mc["violations"]) == 0

    csv_path = Path(summary["paths"]["csv"])
    md_path = Path(summary["paths"]["md"])
    png_path = Path(summary["paths"]["png"])
    assert csv_path.exists()
    assert md_path.exists()
    assert png_path.exists()
    assert png_path.stat().st_size > 1_000

    assert config.STAMP in csv_path.read_text(encoding="utf-8")
    assert config.STAMP in md_path.read_text(encoding="utf-8")

    parsed_df = pd.read_csv(csv_path, comment="#")
    assert len(parsed_df) == 4


def test_ui_control_tower_tab1_shows_task2_benchmark() -> None:
    """Control Tower Mode Tab 1 renders the Task 2 benchmark button and stamped table."""
    app_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception

    bench_buttons = [b for b in at.button if b.key == "ui_run_task2_bench_btn"]
    assert len(bench_buttons) == 1
