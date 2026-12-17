"""Tests for Sprint 10 Part D evaluation: 20 progressive requests, failure taxonomy & trace replay."""

from __future__ import annotations

from pathlib import Path

from experiments.exp_part_d import run_part_d_experiment
from llm_agent import (
    DEFAULT_RECORDED_TRACES_PATH,
    PART_D_REQUESTS,
    get_request_by_id,
    load_recorded_traces,
    run_part_d_evaluation,
)
from world import load_instance


def test_part_d_20_requests_catalog_and_tiers():
    assert len(PART_D_REQUESTS) == 20
    ids = [req.request_id for req in PART_D_REQUESTS]
    numbers = [req.number for req in PART_D_REQUESTS]
    assert len(set(ids)) == 20
    assert numbers == list(range(1, 21))

    tiers = {req.tier for req in PART_D_REQUESTS}
    assert len(tiers) == 4
    r14 = get_request_by_id("R14")
    assert not r14.feasible
    assert "blocked" in r14.failure_mode_target

    r18 = get_request_by_id("R18")
    assert r18.feasible and r18.recoverable_with_validator


def test_offline_part_d_evaluation_shows_validator_improvement():
    assert DEFAULT_RECORDED_TRACES_PATH.exists()
    traces_payload = load_recorded_traces(DEFAULT_RECORDED_TRACES_PATH)
    assert len(traces_payload["requests"]) == 20

    inst = load_instance()
    bundle = run_part_d_evaluation(inst, live_llm=False)

    comp = bundle.comparison_df.set_index("mode")
    raw = comp.loc["Raw LLM (No Validator)"]
    val = comp.loc["Validated LLM (Pydantic + Instance Gate)"]
    direct = comp.loc["Direct Planner"]

    assert int(direct["requests"]) == 20
    assert float(direct["feasible_success_rate_pct"]) == 100.0
    assert int(val["unblocked_invented_args_count"]) == 0
    assert int(val["execution_crash_count"]) == 0
    assert int(val["validator_blocks_count"]) >= 1
    assert float(val["compliant_success_rate_pct"]) > float(
        raw["compliant_success_rate_pct"]
    )

    reqs = bundle.requests_df.set_index("id")
    # Canonical Request #14 blocked-cell hallucination must fail Raw and be safely blocked by Validated.
    assert not bool(reqs.loc["R14", "raw_success"])
    assert bool(reqs.loc["R14", "val_success"])
    assert int(reqs.loc["R14", "val_blocks"]) >= 1


def test_exp_part_d_exports_stamped_artifacts_and_sra_traces(tmp_path: Path):
    res = run_part_d_experiment(output_dir=tmp_path, live_llm=False)
    for key in (
        "comparison_csv",
        "requests_csv",
        "taxonomy_csv",
        "sra_markdown",
        "comparison_fig",
    ):
        artifact_path = Path(res["files"][key])
        assert artifact_path.exists()
        assert artifact_path.stat().st_size > 0

    sra_text = Path(res["files"]["sra_markdown"]).read_text(encoding="utf-8")
    assert "Sense" in sra_text
    assert "Reason" in sra_text
    assert "Act" in sra_text
    assert "Observation" in sra_text
    assert sra_text.count("## Request R") >= 2
