"""Tests for Sprint 08 Part C evaluation tuning, 30-game tournament, and 95% CIs."""

import math
from pathlib import Path

import pandas as pd

import config
from experiments.exp_part_c import run_part_c_experiments
from game import (
    BASELINE_EVAL_WEIGHTS,
    CAPTURE_UTILITY,
    DELIVERY_UTILITY,
    FEATURE_DESCRIPTIONS,
    MAX_PLAYER,
    STRATEGY_BASELINE_ASTAR,
    STRATEGY_TUNED_HYBRID,
    STRATEGY_UNTUNED_HYBRID,
    TOURNAMENT_STRATEGIES,
    EvaluationWeights,
    ReducedGameContext,
    ReducedGameState,
    WeightedEvaluation,
    classify_outcome,
    extract_features,
    make_hybrid_agent_policy,
    mean_t_ci,
    replay_tournament_match,
    run_tournament,
    tune_evaluation_weights,
    wilson_ci,
)
from world import StochasticSimulator, load_instance


def test_four_feature_extraction_and_terminal_parity():
    inst = load_instance()
    assert len(FEATURE_DESCRIPTIONS) == 4

    ctx = ReducedGameContext.from_positions(inst, (5, 5), (10, 12))
    non_terminal = ReducedGameState(
        agent_pos=(5, 5),
        rival_pos=(10, 12),
        delivered_mask=0,
        turn=MAX_PLAYER,
        ply=2,
        budget_left=inst.toll_budget,
    )
    feats = extract_features(non_terminal, ctx)
    assert set(feats.keys()) == {"f_tour", "f_threat", "f_hazard", "f_budget"}
    assert all(math.isfinite(val) for val in feats.values())

    evaluator = WeightedEvaluation(EvaluationWeights(12.0, 3.0, 1.5, 1.5))
    score = evaluator(non_terminal, ctx)
    expected = (
        12.0 * feats["f_tour"]
        + 3.0 * feats["f_threat"]
        + 1.5 * feats["f_hazard"]
        + 1.5 * feats["f_budget"]
    )
    assert math.isclose(score, expected, rel_tol=1e-9, abs_tol=1e-9)

    captured_state = ReducedGameState(
        agent_pos=(5, 5),
        rival_pos=(5, 5),
        delivered_mask=0,
        turn=MAX_PLAYER,
        ply=3,
        budget_left=inst.toll_budget,
    )
    assert evaluator(captured_state, ctx) == -CAPTURE_UTILITY + 3.0

    delivered_state = ReducedGameState(
        agent_pos=(5, 5),
        rival_pos=(10, 12),
        delivered_mask=ctx.all_stops_mask,
        turn=MAX_PLAYER,
        ply=4,
        budget_left=inst.toll_budget,
    )
    assert evaluator(delivered_state, ctx) == DELIVERY_UTILITY - 4.0


def test_wilson_and_student_t_confidence_intervals():
    lo0, hi0 = wilson_ci(0, 30)
    assert math.isclose(lo0, 0.0, abs_tol=1e-12)
    assert 0.05 < hi0 < 0.2

    lo_mid, hi_mid = wilson_ci(15, 30)
    assert 0.30 < lo_mid < 0.5 < hi_mid < 0.70

    lo1, hi1 = wilson_ci(30, 30)
    assert 0.85 < lo1 < 1.0
    assert math.isclose(hi1, 1.0, abs_tol=1e-12)

    mu, t_lo, t_hi = mean_t_ci([100.0, 110.0, 120.0, 130.0])
    assert math.isclose(mu, 115.0, abs_tol=1e-9)
    assert t_lo < mu < t_hi


def test_disjoint_weight_tuning_and_hybrid_policy_determinism():
    inst = load_instance()
    tuning_seeds = tuple(config.seed_for("part_c_tune") + idx for idx in range(4))
    tourney_seed_base = config.seed_for("part_c_tournament")
    tourney_seeds = {tourney_seed_base + idx for idx in range(30)}
    assert tourney_seeds.isdisjoint(set(tuning_seeds))

    small_grid = [
        BASELINE_EVAL_WEIGHTS,
        EvaluationWeights(16.0, 3.0, 1.5, 1.5),
    ]
    res = tune_evaluation_weights(
        inst,
        weight_grid=small_grid,
        tuning_seeds=tuning_seeds,
        max_steps=120,
    )
    assert len(res.candidates_df) == 2
    assert res.best_weights in small_grid
    assert res.best_win_rate >= res.baseline_win_rate

    pol_a = make_hybrid_agent_policy(inst, weights=res.best_weights)
    pol_b = make_hybrid_agent_policy(inst, weights=res.best_weights)
    r1 = StochasticSimulator(inst, max_steps=155, enable_rival=True, agent_policy=pol_a).run(rng=42)
    r2 = StochasticSimulator(inst, max_steps=155, enable_rival=True, agent_policy=pol_b).run(rng=42)
    assert r1.executed_path == r2.executed_path
    assert r1.captured == r2.captured
    assert r1.steps_taken == r2.steps_taken


def test_thirty_game_tournament_runtime_and_replay():
    inst = load_instance()
    tuned = EvaluationWeights(16.0, 3.0, 1.5, 1.5)
    tour = run_tournament(
        inst,
        num_games=30,
        baseline_weights=BASELINE_EVAL_WEIGHTS,
        tuned_weights=tuned,
    )

    assert tour.num_games == 30
    assert tour.runtime_s < 30.0
    assert len(tour.summary_df) == len(TOURNAMENT_STRATEGIES) == 3
    assert len(tour.matches_df) == 90

    for _, row in tour.summary_df.iterrows():
        assert int(row["wins"]) + int(row["draws"]) + int(row["losses"]) == 30
        assert 0.0 <= float(row["win_ci_low"]) <= float(row["win_rate"]) <= float(row["win_ci_high"]) <= 1.0
        assert 0.0 <= float(row["draw_ci_low"]) <= float(row["draw_rate"]) <= float(row["draw_ci_high"]) <= 1.0
        assert 0.0 <= float(row["loss_ci_low"]) <= float(row["loss_rate"]) <= float(row["loss_ci_high"]) <= 1.0

    # Game #11 replay matches exact outcome/steps/cost recorded in matches_df.
    game11_row = tour.matches_df[
        (tour.matches_df["strategy"] == STRATEGY_TUNED_HYBRID)
        & (tour.matches_df["game_number"] == 11)
    ].iloc[0]
    replay_res = replay_tournament_match(
        inst,
        seed=int(game11_row["seed"]),
        strategy=STRATEGY_TUNED_HYBRID,
        baseline_weights=BASELINE_EVAL_WEIGHTS,
        tuned_weights=tuned,
    )
    assert classify_outcome(replay_res) == game11_row["outcome"]
    assert replay_res.steps_taken == int(game11_row["steps_taken"])

    baseline_row = tour.summary_df[tour.summary_df["strategy"] == STRATEGY_BASELINE_ASTAR].iloc[0]
    untuned_row = tour.summary_df[tour.summary_df["strategy"] == STRATEGY_UNTUNED_HYBRID].iloc[0]
    tuned_row = tour.summary_df[tour.summary_df["strategy"] == STRATEGY_TUNED_HYBRID].iloc[0]
    assert int(tuned_row["losses"]) <= int(baseline_row["losses"])
    assert int(untuned_row["losses"]) <= int(baseline_row["losses"])


def test_exp_part_c_exports_stamped_artifacts(tmp_path: Path):
    inst = load_instance()
    # Smoke-check full artifact generation pipeline on 4 games.
    res = run_part_c_experiments(instance=inst, output_dir=tmp_path, num_games=4)
    for fname in (
        "pruning_depth_comparison.csv",
        "pruning_depth_comparison.md",
        "pruning_nodes_by_depth.png",
        "eval_features.csv",
        "eval_weight_tuning.csv",
        "tournament_summary.csv",
        "tournament_summary.md",
        "tournament_matches.csv",
        "tournament_outcomes_ci.png",
    ):
        fpath = tmp_path / fname
        assert fpath.exists() and fpath.stat().st_size > 0
        if fpath.suffix in (".csv", ".md"):
            content = fpath.read_text(encoding="utf-8")
            assert config.STAMP in content
    loaded = pd.read_csv(tmp_path / "tournament_summary.csv", comment="#")
    assert len(loaded) == 3
