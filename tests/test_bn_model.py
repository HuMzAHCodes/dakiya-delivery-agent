"""Tests for Sprint P05: 6-Node Delivery Risk BN & 2,500-Run CPT Estimator."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import config
from risk import (
    DAG_EDGES,
    DAG_PARENTS,
    NODE_ORDER,
    NODE_STATES,
    build_delivery_risk_bn,
    export_bn_artifacts,
    run_risk_simulator,
)
from world import load_project_instance


def test_bn_dag_topology_and_extra_causes() -> None:
    """BN has 6 nodes including project bn_extra_causes and expected parent edges."""
    _inst, ext = load_project_instance()
    assert len(NODE_ORDER) == 6
    for cause in ext.bn_extra_causes:
        assert cause in NODE_ORDER
    assert DAG_PARENTS["congestion"] == ("weather", "rush_hour", "roadworks")
    assert DAG_PARENTS["delay"] == ("congestion", "sensor_outage")
    assert len(DAG_EDGES) == 5


def test_simulator_and_cpt_normalization_2500_runs() -> None:
    """Every CPT row sums to 1.0 (+/-1e-9), uses 2,500 trials, and preserves risk monotonicity."""
    inst, ext = load_project_instance()
    sim = run_risk_simulator(inst, ext, num_runs=2500, seed=42)
    assert sim.num_runs == 2500
    assert len(sim.trials) == 2500
    assert 0.0 < sim.delay_rate < 1.0
    assert sim.mean_corridor_cost > 0.0

    bn = build_delivery_risk_bn(inst, ext, num_runs=2500, alpha=1.0, seed=42)
    assert bn.num_runs == 2500
    for node, cpt in bn.cpts.items():
        df = cpt.to_dataframe()
        assert not df.empty
        assert int(df["RawTrials"].sum()) == 2500
        for row_sum in df["RowSum"]:
            assert row_sum == pytest.approx(1.0, abs=1e-9)
        for combo, p_map in cpt.probs.items():
            assert sum(p_map.values()) == pytest.approx(1.0, abs=1e-9)
            for s in NODE_STATES[node]:
                assert 0.0 <= p_map[s] <= 1.0

    p_delay_high_out = bn.cpts["delay"].prob("Delayed", ("High", "Outage"))
    p_delay_low_ok = bn.cpts["delay"].prob("Delayed", ("Low", "Ok"))
    assert p_delay_high_out > p_delay_low_ok

    p_cong_worst = bn.cpts["congestion"].prob("High", ("Rain", "Peak", "Active"))
    p_cong_best = bn.cpts["congestion"].prob("High", ("Clear", "OffPeak", "Inactive"))
    assert p_cong_worst > p_cong_best


def test_export_bn_artifacts_stamped(tmp_path: Path) -> None:
    """Exported DAG PNG, CPT CSV, and CPT MD include config.STAMP."""
    inst, ext = load_project_instance()
    bn = build_delivery_risk_bn(inst, ext, num_runs=2500, alpha=1.0, seed=42)
    paths = export_bn_artifacts(bn, output_dir=tmp_path)

    assert paths["dag_png"].exists() and paths["dag_png"].stat().st_size > 1000
    assert paths["cpts_csv"].exists()
    assert paths["cpts_md"].exists()

    csv_text = paths["cpts_csv"].read_text(encoding="utf-8")
    md_text = paths["cpts_md"].read_text(encoding="utf-8")
    assert config.STAMP in csv_text
    assert config.STAMP in md_text

    df = pd.read_csv(paths["cpts_csv"], comment="#")
    assert set(df["Node"].unique()) == set(NODE_ORDER)


def test_ui_tab2_renders_bn_and_cpt_inspector() -> None:
    """Streamlit Tab 2 renders the 6-node BN metrics and CPT inspector without error."""
    app_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    assert not at.exception

    metric_values = [m.value for m in at.metric]
    assert any("2,500" in str(v) for v in metric_values)
    sb_labels = [sb.label for sb in at.selectbox]
    assert "Interactive CPT Inspector" in sb_labels
