"""Part C Experiment: Minimax/Alpha-Beta Pruning, Eval Tuning & 30-Game Tournament.

Run directly with:
    python experiments/exp_part_c.py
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
from game.adversarial import benchmark_minimax_vs_alphabeta
from game.evaluation import (
    BASELINE_EVAL_WEIGHTS,
    FEATURE_DESCRIPTIONS,
    EvaluationWeights,
    tune_evaluation_weights,
)
from game.reduced_game import chebyshev_distance
from game.tournament import TournamentResult, run_tournament
from utils.stamping import (
    format_stamped_table,
    print_stamped,
    save_stamped_figure,
    save_stamped_table,
)
from world import Instance, StochasticSimulator, load_instance


def _find_tactical_snapshot(instance: Instance) -> tuple[tuple[int, int], tuple[int, int], int, int]:
    """Locate a realistic 11x11 duel snapshot from a baseline rollout if available."""
    sim = StochasticSimulator(instance, enable_rival=True)
    res = sim.run(rng=config.seed_for("part_c_snapshot"))
    for frame in res.frames:
        if chebyshev_distance(frame.agent, frame.rival) <= 10:
            delivered_set = set(frame.delivered)
            mask = sum(
                (1 << idx)
                for idx, stop in enumerate(instance.delivery_stops)
                if stop in delivered_set
            )
            return frame.agent, frame.rival, mask, frame.budget_left

    agent = instance.start
    rival = (min(instance.grid_size - 1, agent[0] + 3), min(instance.grid_size - 1, agent[1] + 4))
    return agent, rival, 0, int(instance.toll_budget)


def _plot_pruning_by_depth(pruning_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot Minimax vs Alpha-Beta evaluated nodes across depths."""
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    x = np.arange(len(pruning_df))
    width = 0.36
    ax.bar(x - width / 2, pruning_df["minimax_nodes"], width, label="Minimax Nodes", color="#64748b")
    ax.bar(
        x + width / 2,
        pruning_df["alphabeta_nodes"],
        width,
        label="Alpha-Beta + Ordering",
        color="#0284c7",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"Depth {int(d)}" for d in pruning_df["depth"]])
    ax.set_ylabel("Game-Tree Nodes Evaluated")
    ax.set_title("Minimax vs Alpha-Beta (Move Ordering) on 11x11 Reduced Game")
    ax.grid(axis="y", alpha=0.28)
    ax.legend()

    for idx, row in pruning_df.iterrows():
        ax.annotate(
            f"-{row['pruning_pct']:.1f}%",
            xy=(idx + width / 2, row["alphabeta_nodes"]),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#0369a1",
        )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return save_stamped_figure(fig, out_path)


def _plot_tournament_outcomes(summary_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot Win/Draw/Loss rates with Wilson 95% confidence-interval whiskers."""
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    strategies = list(summary_df["strategy"])
    x = np.arange(len(strategies))
    width = 0.25

    metrics = [
        ("win", "Win %", "#10b981", -width),
        ("draw", "Draw %", "#f59e0b", 0.0),
        ("loss", "Loss %", "#ef4444", width),
    ]
    for prefix, label, color, offset in metrics:
        rates = summary_df[f"{prefix}_rate"].to_numpy(dtype=float) * 100.0
        lows = summary_df[f"{prefix}_ci_low"].to_numpy(dtype=float) * 100.0
        highs = summary_df[f"{prefix}_ci_high"].to_numpy(dtype=float) * 100.0
        yerr = np.vstack([np.maximum(0.0, rates - lows), np.maximum(0.0, highs - rates)])
        ax.bar(x + offset, rates, width, yerr=yerr, capsize=4, label=label, color=color, alpha=0.92)

    ax.set_xticks(x)
    ax.set_xticklabels(strategies)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Outcome Rate (%) with Wilson 95% CI")
    ax.set_title("30-Game Adversarial Duel Tournament vs Depth-3 Interceptor")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(ncol=3, loc="upper center")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return save_stamped_figure(fig, out_path)


def run_part_c_experiments(
    instance: Instance | None = None,
    output_dir: str | Path = "outputs/part_c",
    num_games: int = 30,
) -> dict[str, Any]:
    """Run all Part C experiments and export stamped CSV/MD/PNG artifacts."""
    inst = instance if instance is not None else load_instance()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Minimax vs Alpha-Beta pruning benchmark (depths 2..adversary_search_depth)
    snap_agent, snap_rival, snap_mask, snap_budget = _find_tactical_snapshot(inst)
    depths = list(range(2, max(2, int(inst.adversary_search_depth)) + 1))
    pruning_rows = benchmark_minimax_vs_alphabeta(
        inst,
        agent_pos=snap_agent,
        rival_pos=snap_rival,
        delivered_mask=snap_mask,
        budget_left=snap_budget,
        depths=depths,
    )
    pruning_df = pd.DataFrame(pruning_rows)
    save_stamped_table(
        pruning_df,
        out_root / "pruning_depth_comparison.csv",
        title="Part C Minimax vs Alpha-Beta Pruning Benchmark",
    )
    save_stamped_table(
        pruning_df,
        out_root / "pruning_depth_comparison.md",
        title="Part C Minimax vs Alpha-Beta Pruning Benchmark",
    )
    pruning_fig = _plot_pruning_by_depth(pruning_df, out_root / "pruning_nodes_by_depth.png")

    # 2. 4-Feature Evaluation Documentation
    features_df = pd.DataFrame(
        [
            {"feature_key": key, **meta}
            for key, meta in FEATURE_DESCRIPTIONS.items()
        ]
    )
    save_stamped_table(
        features_df,
        out_root / "eval_features.csv",
        title="Part C 4-Feature Evaluation Design & Justifications",
    )
    save_stamped_table(
        features_df,
        out_root / "eval_features.md",
        title="Part C 4-Feature Evaluation Design & Justifications",
    )

    # 3. Disjoint-Seed Weight Grid Search
    tuning_res = tune_evaluation_weights(inst, baseline_weights=BASELINE_EVAL_WEIGHTS)
    save_stamped_table(
        tuning_res.candidates_df,
        out_root / "eval_weight_tuning.csv",
        title="Part C Evaluation Weight Grid Search (Disjoint Tuning Seeds)",
    )
    save_stamped_table(
        tuning_res.candidates_df,
        out_root / "eval_weight_tuning.md",
        title="Part C Evaluation Weight Grid Search (Disjoint Tuning Seeds)",
    )

    # 4. 30-Game Paired Tournament + CIs
    tournament_res: TournamentResult = run_tournament(
        inst,
        num_games=num_games,
        baseline_weights=BASELINE_EVAL_WEIGHTS,
        tuned_weights=tuning_res.best_weights,
    )
    save_stamped_table(
        tournament_res.summary_df,
        out_root / "tournament_summary.csv",
        title=f"Part C {num_games}-Game Tournament Summary (Wilson & Student-t 95% CIs)",
    )
    save_stamped_table(
        tournament_res.summary_df,
        out_root / "tournament_summary.md",
        title=f"Part C {num_games}-Game Tournament Summary (Wilson & Student-t 95% CIs)",
    )
    save_stamped_table(
        tournament_res.matches_df,
        out_root / "tournament_matches.csv",
        title=f"Part C {num_games}-Game Per-Match Log",
    )
    tournament_fig = _plot_tournament_outcomes(
        tournament_res.summary_df,
        out_root / "tournament_outcomes_ci.png",
    )

    return {
        "snapshot": (snap_agent, snap_rival, snap_mask, snap_budget),
        "pruning_df": pruning_df,
        "features_df": features_df,
        "tuning_result": tuning_res,
        "tournament_result": tournament_res,
        "artifacts": {
            "pruning_fig": str(pruning_fig),
            "tournament_fig": str(tournament_fig),
        },
    }


if __name__ == "__main__":
    results = run_part_c_experiments()
    print_stamped(
        f"Part C complete | Tactical snapshot: {results['snapshot']} | "
        f"Tuning runtime: {results['tuning_result'].runtime_s:.2f}s | "
        f"Tournament runtime: {results['tournament_result'].runtime_s:.2f}s"
    )
    print(format_stamped_table(results["pruning_df"], "Minimax vs Alpha-Beta Pruning"))
    print(
        format_stamped_table(
            results["tuning_result"].candidates_df[
                ["weights_label", "is_baseline", "wins", "draws", "losses", "win_rate", "mean_cost"]
            ],
            "Evaluation Weight Grid Search (Disjoint Seeds)",
        )
    )
    print(
        format_stamped_table(
            results["tournament_result"].summary_df[
                [
                    "strategy",
                    "wins",
                    "draws",
                    "losses",
                    "win_rate_95ci",
                    "draw_rate_95ci",
                    "loss_rate_95ci",
                    "win_cost_95ci",
                    "replans_95ci",
                    "det_divergence_95ci",
                ]
            ],
            "30-Game Rival Tournament Summary (95% CIs)",
        )
    )
