"""Part D Experiment: Direct Planner vs Raw LLM vs Validated LLM across 20 Requests.

Run offline (using recorded real Gemini traces + live Pydantic/instance validator):
    python experiments/exp_part_d.py

Refresh ``llm_agent/recorded_traces.json`` against live Gemini (`gemini-3.1-flash-lite`):
    python experiments/exp_part_d.py --live-llm
"""

from __future__ import annotations

import argparse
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
from llm_agent.eval_harness import (
    DEFAULT_RECORDED_TRACES_PATH,
    PartDBenchmarkBundle,
    format_sra_transcript_markdown,
    run_part_d_evaluation,
)
from llm_agent.requests import get_request_by_id
from utils.stamping import (
    format_stamped_table,
    print_stamped,
    save_stamped_figure,
    save_stamped_table,
)
from world import load_instance


def _plot_part_d_comparison(comparison_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot compliance rates and LLM failure-taxonomy reduction before vs after validation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Left panel: Success & Compliance Rates across Direct, Raw LLM, Validated LLM
    modes = [
        "Direct\nPlanner",
        "Raw LLM\n(No Validator)",
        "Validated LLM\n(With Validator)",
    ]
    x = np.arange(len(modes))
    width = 0.34
    overall_rates = comparison_df["compliant_success_rate_pct"].to_numpy(dtype=float)
    feasible_rates = comparison_df["feasible_success_rate_pct"].to_numpy(dtype=float)

    bars1 = ax1.bar(
        x - width / 2,
        overall_rates,
        width,
        label="Strict Compliance (All 20)",
        color="#0284c7",
    )
    bars2 = ax1.bar(
        x + width / 2,
        feasible_rates,
        width,
        label="Feasible Subset Success",
        color="#10b981",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(modes)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Rate (%)")
    ax1.set_title("Part D Dispatch Success & Safety Compliance (20 Requests)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.5)
    for bar in list(bars1) + list(bars2):
        h = float(bar.get_height())
        ax1.annotate(
            f"{h:.0f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    # Right panel: Error Breakdown (Raw LLM vs Validated LLM)
    raw_row = comparison_df.iloc[1]
    val_row = comparison_df.iloc[2]
    categories = [
        "Wrong\nTool",
        "Unblocked\nInvalid Args",
        "Ignored\nConstraint",
        "Execution\nCrashes",
    ]
    raw_counts = [
        int(raw_row["wrong_tool_count"]),
        int(raw_row["unblocked_invented_args_count"]),
        int(raw_row["ignored_constraint_count"]),
        int(raw_row["execution_crash_count"]),
    ]
    val_counts = [
        int(val_row["wrong_tool_count"]),
        int(val_row["unblocked_invented_args_count"]),
        int(val_row["ignored_constraint_count"]),
        int(val_row["execution_crash_count"]),
    ]
    cx = np.arange(len(categories))
    cwidth = 0.35
    rb = ax2.bar(cx - cwidth / 2, raw_counts, cwidth, label="Raw LLM", color="#ef4444")
    vb = ax2.bar(cx + cwidth / 2, val_counts, cwidth, label="Validated LLM", color="#0ea5e9")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(categories)
    ax2.set_ylabel("Error Count across 20 Requests")
    ax2.set_title("LLM Failure Taxonomy: Raw vs Pre-Execution Validator")
    ax2.set_ylim(0, max(max(raw_counts, default=1), max(val_counts, default=1), 1) + 2)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8.5)
    for bar in list(rb) + list(vb):
        h = int(round(bar.get_height()))
        ax2.annotate(
            f"{h}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return save_stamped_figure(fig, out_path)


def _build_taxonomy_table(requests_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize Part D error taxonomy comparing Raw vs Validated LLM."""
    raw_wrong = int(requests_df["raw_wrong_tool"].sum())
    val_wrong = int(requests_df["val_wrong_tool"].sum())
    raw_inv = int(requests_df["raw_invented_args"].sum())
    val_inv = int(requests_df["val_unblocked_invalid"].sum())
    val_caught = int(requests_df["val_invented_args_caught"].sum())
    raw_ign = int(requests_df["raw_ignored_constraint"].sum())
    val_ign = int(requests_df["val_ignored_constraint"].sum())
    raw_crash = int(requests_df["raw_exec_error"].sum())
    val_crash = int(requests_df["val_exec_error"].sum())

    rows = [
        {
            "failure_category": "Wrong Tool Selection",
            "raw_llm_count": raw_wrong,
            "validated_llm_count": val_wrong,
            "validator_interceptions": 0,
            "affected_requests_raw": ", ".join(requests_df.loc[requests_df["raw_wrong_tool"], "id"]),
        },
        {
            "failure_category": "Invented / Out-of-Bounds / Blocked Args",
            "raw_llm_count": raw_inv,
            "validated_llm_count": val_inv,
            "validator_interceptions": val_caught,
            "affected_requests_raw": ", ".join(requests_df.loc[requests_df["raw_invented_args"], "id"]),
        },
        {
            "failure_category": "Ignored Constraint (Algo / Terrain / Stops / Budget)",
            "raw_llm_count": raw_ign,
            "validated_llm_count": val_ign,
            "validator_interceptions": 0,
            "affected_requests_raw": ", ".join(
                requests_df.loc[requests_df["raw_ignored_constraint"], "id"]
            ),
        },
        {
            "failure_category": "Unhandled Execution Crash",
            "raw_llm_count": raw_crash,
            "validated_llm_count": val_crash,
            "validator_interceptions": int(requests_df["val_blocks"].sum()),
            "affected_requests_raw": ", ".join(requests_df.loc[requests_df["raw_exec_error"], "id"]),
        },
    ]
    return pd.DataFrame(rows)


def _export_sra_transcripts(
    bundle: PartDBenchmarkBundle,
    out_path: Path,
    trace_ids: tuple[str, ...] = ("R03", "R14", "R18"),
) -> Path:
    """Write complete Lab-3 Sense-Reason-Act transcripts for >= 2 key requests."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sections = [
        "# Part D Lab-3 Sense-Reason-Act (SRA) Dispatcher Transcripts",
        f"Stamp: `{config.STAMP}` | Source: `{bundle.source_mode}`",
        "",
        "| Lab-3 Stage | Dispatcher Agent Component | Role |",
        "| :--- | :--- | :--- |",
        "| **Sense** | `_build_sense_summary` + `ToolMessage` | Reads grid bounds, stops, toll budget, wind, and validator/tool observations. |",
        "| **Reason** | Gemini LLM `thought` (`AIMessage.content`) | Translates NL constraints into tool args or repairs failed proposals from diagnostics. |",
        "| **Act** | `validate_tool_call` gate -> `RAW_TOOL_EXECUTORS` | Intercepts invalid args before execution or executes Part B/C solver/simulator. |",
        "",
    ]
    for req_id in trace_ids:
        spec = get_request_by_id(req_id)
        sections.append(f"## Request {req_id} — {spec.tier}")
        sections.append(
            format_sra_transcript_markdown(
                spec,
                bundle.raw_results[req_id],
                label="Raw LLM (No Validator)",
            )
        )
        sections.append("")
        sections.append(
            format_sra_transcript_markdown(
                spec,
                bundle.validated_results[req_id],
                label="Validated LLM (With Validator)",
            )
        )
        sections.append("\n---\n")

    out_path.write_text("\n".join(sections), encoding="utf-8")
    return out_path


def run_part_d_experiment(
    output_dir: str | Path = "outputs",
    *,
    live_llm: bool = False,
    traces_path: Path = DEFAULT_RECORDED_TRACES_PATH,
) -> dict[str, Any]:
    """Run full 20-request Part D comparison and write stamped artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    instance = load_instance()
    bundle = run_part_d_evaluation(
        instance,
        live_llm=live_llm,
        traces_path=traces_path,
        save_live_traces=live_llm,
    )
    taxonomy_df = _build_taxonomy_table(bundle.requests_df)

    comp_csv = save_stamped_table(bundle.comparison_df, out_dir / "part_d_comparison.csv")
    req_csv = save_stamped_table(bundle.requests_df, out_dir / "part_d_20_requests.csv")
    tax_csv = save_stamped_table(taxonomy_df, out_dir / "part_d_error_taxonomy.csv")
    sra_md = _export_sra_transcripts(bundle, out_dir / "part_d_sra_traces.md")
    comp_fig = _plot_part_d_comparison(bundle.comparison_df, out_dir / "part_d_comparison.png")

    return {
        "instance": instance,
        "bundle": bundle,
        "comparison": bundle.comparison_df,
        "requests": bundle.requests_df,
        "taxonomy": taxonomy_df,
        "files": {
            "comparison_csv": str(comp_csv),
            "requests_csv": str(req_csv),
            "taxonomy_csv": str(tax_csv),
            "sra_markdown": str(sra_md),
            "comparison_fig": str(comp_fig),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Part D 20-request LLM Dispatcher benchmark.")
    parser.add_argument(
        "--live-llm",
        action="store_true",
        help="Call live Gemini API and refresh llm_agent/recorded_traces.json (default: offline replay).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for stamped Part D CSV/Markdown/PNG outputs.",
    )
    args = parser.parse_args(argv)

    results = run_part_d_experiment(output_dir=args.output_dir, live_llm=args.live_llm)
    bundle: PartDBenchmarkBundle = results["bundle"]
    print_stamped(
        "\n".join(
            [
                f"Part D 20-Request Benchmark ({bundle.source_mode}):",
                format_stamped_table(
                    results["comparison"], title="Direct vs Raw LLM vs Validated LLM"
                ),
                format_stamped_table(
                    results["taxonomy"], title="Failure Taxonomy Breakdown"
                ),
                f"Saved artifacts: {results['files']}",
            ]
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
