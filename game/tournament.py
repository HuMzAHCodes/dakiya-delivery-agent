"""30-game adversarial duel tournament, Wilson/t 95% CIs, and match replay (Part C).

Evaluates Dakiya against the depth-limited ``Interceptor`` across paired
stochastic seeds (`num_games=30` by default) comparing:
1. ``Baseline A*`` (global Part B planner + closed-loop slip replanning only)
2. ``Untuned Hybrid`` (A* outside 11x11 + Alpha-Beta MAX with baseline weights)
3. ``Tuned Hybrid`` (A* outside 11x11 + Alpha-Beta MAX with grid-tuned weights)
"""

from dataclasses import dataclass
import math
import time
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from scipy import stats

import config
from game.adversarial import make_interceptor_policy
from game.evaluation import (
    BASELINE_EVAL_WEIGHTS,
    EvaluationWeights,
    make_hybrid_agent_policy,
)
from game.reduced_game import bfs_distance_map
from world.cost_map import build_cost_map_vectorized
from world.instance import Instance
from world.simulator import AgentPolicyFn, SimulationResult, StochasticSimulator

OutcomeLabel = Literal["win", "draw", "loss"]

STRATEGY_BASELINE_ASTAR = "Baseline A*"
STRATEGY_UNTUNED_HYBRID = "Untuned Hybrid"
STRATEGY_TUNED_HYBRID = "Tuned Hybrid"
TOURNAMENT_STRATEGIES: tuple[str, ...] = (
    STRATEGY_BASELINE_ASTAR,
    STRATEGY_UNTUNED_HYBRID,
    STRATEGY_TUNED_HYBRID,
)


def classify_outcome(sim_result: SimulationResult) -> OutcomeLabel:
    """Classify a rollout result into ``win``, ``draw``, or ``loss``.

    - ``win``: all parcels delivered without Interceptor capture.
    - ``draw``: timeout at ``max_steps`` without capture or failed route.
    - ``loss``: captured by Interceptor, budget exhaustion, or unrecoverable plan failure.
    """
    if sim_result.success and not sim_result.captured:
        return "win"
    if sim_result.captured:
        return "loss"
    if sim_result.failure_reason and "Exceeded max_steps" in sim_result.failure_reason:
        return "draw"
    return "loss"


def wilson_ci(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Return Wilson score 95% confidence interval ``(lower, upper)`` in ``[0, 1]``."""
    if total <= 0:
        return 0.0, 0.0
    p = float(successes) / float(total)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return max(0.0, center - half), min(1.0, center + half)


def mean_t_ci(
    values: Sequence[float],
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Return ``(mean, ci_low, ci_high)`` using Student's t-distribution."""
    arr = np.asarray([float(v) for v in values if np.isfinite(v)], dtype=float)
    n = len(arr)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mu = float(np.mean(arr))
    if n == 1:
        return mu, mu, mu
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return mu, mu, mu
    t_crit = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
    half = t_crit * (sd / math.sqrt(n))
    return mu, mu - half, mu + half


def format_pct_ci(rate: float, lo: float, hi: float) -> str:
    """Format a rate + Wilson interval as ``'83.3% [66.4%, 92.7%]'``."""
    return f"{rate * 100.0:.1f}% [{lo * 100.0:.1f}%, {hi * 100.0:.1f}%]"


def format_val_ci(mu: float, lo: float, hi: float, decimals: int = 2) -> str:
    """Format mean + Student-t 95% interval cleanly."""
    if not np.isfinite(mu):
        return "—"
    return f"{mu:.{decimals}f} [{lo:.{decimals}f}, {hi:.{decimals}f}]"


@dataclass(frozen=True)
class TournamentResult:
    """Complete 30-game paired comparison dataset and summary CI tables."""

    num_games: int
    seeds: tuple[int, ...]
    baseline_weights: EvaluationWeights
    tuned_weights: EvaluationWeights
    summary_df: pd.DataFrame
    matches_df: pd.DataFrame
    runtime_s: float


def _build_agent_policy_for_strategy(
    instance: Instance,
    strategy: str,
    baseline_weights: EvaluationWeights,
    tuned_weights: EvaluationWeights,
    depth: int,
    *,
    cached_cost_map: np.ndarray | None = None,
    cached_stop_maps: dict[tuple[int, int], np.ndarray] | None = None,
) -> AgentPolicyFn | None:
    if strategy == STRATEGY_BASELINE_ASTAR:
        return None
    if strategy == STRATEGY_UNTUNED_HYBRID:
        return make_hybrid_agent_policy(
            instance,
            weights=baseline_weights,
            depth=depth,
            cached_cost_map=cached_cost_map,
            cached_stop_maps=cached_stop_maps,
        )
    if strategy == STRATEGY_TUNED_HYBRID:
        return make_hybrid_agent_policy(
            instance,
            weights=tuned_weights,
            depth=depth,
            cached_cost_map=cached_cost_map,
            cached_stop_maps=cached_stop_maps,
        )
    raise ValueError(f"Unknown tournament strategy {strategy!r}.")


def replay_tournament_match(
    instance: Instance,
    *,
    seed: int,
    strategy: str = STRATEGY_TUNED_HYBRID,
    baseline_weights: EvaluationWeights = BASELINE_EVAL_WEIGHTS,
    tuned_weights: EvaluationWeights | None = None,
    depth: int | None = None,
    max_steps: int = 155,
) -> SimulationResult:
    """Reproduce any exact tournament match rollout for inspection or 3D replay."""
    search_depth = int(depth if depth is not None else instance.adversary_search_depth)
    active_tuned = tuned_weights or baseline_weights
    agent_policy = _build_agent_policy_for_strategy(
        instance,
        strategy=strategy,
        baseline_weights=baseline_weights,
        tuned_weights=active_tuned,
        depth=search_depth,
    )
    rival_policy = make_interceptor_policy(instance, depth=search_depth)
    simulator = StochasticSimulator(
        instance,
        rival_policy=rival_policy,
        max_steps=max_steps,
        enable_rival=True,
        agent_policy=agent_policy,
    )
    return simulator.run(rng=int(seed))


def run_tournament(
    instance: Instance,
    *,
    num_games: int = 30,
    seed_base: int | None = None,
    baseline_weights: EvaluationWeights = BASELINE_EVAL_WEIGHTS,
    tuned_weights: EvaluationWeights | None = None,
    depth: int | None = None,
    max_steps: int = 155,
) -> TournamentResult:
    """Play ``num_games`` paired duels across Baseline A*, Untuned & Tuned Hybrid."""
    t0 = time.perf_counter()
    if num_games < 1:
        raise ValueError("num_games must be >= 1.")

    base_seed = int(seed_base if seed_base is not None else config.seed_for("part_c_tournament"))
    seeds = tuple(base_seed + idx for idx in range(num_games))
    search_depth = int(depth if depth is not None else instance.adversary_search_depth)
    active_tuned = tuned_weights or baseline_weights

    from search.informed import astar
    from search.problem import DeliverySearchProblem, DeliveryState

    # Share cached rival policy, BFS maps, and global A* problem across all 3xN matches.
    shared_rival_policy = make_interceptor_policy(instance, depth=search_depth)
    shared_cost_map = build_cost_map_vectorized(instance)
    shared_stop_maps = {stop: bfs_distance_map(instance, stop) for stop in instance.delivery_stops}
    shared_problem = DeliverySearchProblem(instance)

    def shared_planner(inst: Instance, st: DeliveryState) -> Any:
        del inst
        return astar(shared_problem, heuristic="h_dakiya", initial_state=st, track_memory=False)

    init_mask = sum(
        (1 << idx)
        for idx, stop in enumerate(instance.delivery_stops)
        if stop == instance.start
    )
    shared_init_state = DeliveryState(
        instance.start[0],
        instance.start[1],
        init_mask,
        int(instance.toll_budget) if instance.toll_gates else 0,
    )
    shared_initial_plan = astar(
        shared_problem,
        heuristic="h_dakiya",
        initial_state=shared_init_state,
        track_memory=False,
    )

    match_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for strategy in TOURNAMENT_STRATEGIES:
        strategy_records: list[dict[str, Any]] = []
        for idx, seed in enumerate(seeds, start=1):
            agent_policy = _build_agent_policy_for_strategy(
                instance,
                strategy=strategy,
                baseline_weights=baseline_weights,
                tuned_weights=active_tuned,
                depth=search_depth,
                cached_cost_map=shared_cost_map,
                cached_stop_maps=shared_stop_maps,
            )
            simulator = StochasticSimulator(
                instance,
                planner_fn=shared_planner,
                rival_policy=shared_rival_policy,
                max_steps=max_steps,
                enable_rival=True,
                agent_policy=agent_policy,
            )
            res = simulator.run(rng=seed, initial_plan=shared_initial_plan)
            outcome = classify_outcome(res)
            outcome_diverged = outcome != "win"
            det_cost = res.deterministic_baseline_cost
            extra_cost = res.extra_slip_cost if np.isfinite(res.extra_slip_cost) else float("nan")
            record = {
                "game_number": idx,
                "seed": seed,
                "strategy": strategy,
                "outcome": outcome,
                "delivered_count": len(res.delivered_stops),
                "captured": bool(res.captured),
                "total_cost": float(res.total_cost) if np.isfinite(res.total_cost) else float("nan"),
                "det_baseline_cost": float(det_cost) if np.isfinite(det_cost) else float("nan"),
                "extra_slip_cost": extra_cost,
                "steps_taken": int(res.steps_taken),
                "slip_count": int(res.slip_count),
                "wind_push_count": int(res.wind_push_count),
                "replan_count": int(res.replan_count),
                "jammer_steps": int(res.jammer_steps),
                "tolls_paid": int(res.tolls_paid),
                "outcome_diverged": bool(outcome_diverged),
                "failure_reason": res.failure_reason or "ok",
            }
            strategy_records.append(record)
            match_rows.append(record)

        wins = sum(1 for r in strategy_records if r["outcome"] == "win")
        draws = sum(1 for r in strategy_records if r["outcome"] == "draw")
        losses = sum(1 for r in strategy_records if r["outcome"] == "loss")
        win_rate = wins / num_games
        draw_rate = draws / num_games
        loss_rate = losses / num_games
        win_lo, win_hi = wilson_ci(wins, num_games)
        draw_lo, draw_hi = wilson_ci(draws, num_games)
        loss_lo, loss_hi = wilson_ci(losses, num_games)

        win_costs = [r["total_cost"] for r in strategy_records if r["outcome"] == "win"]
        all_costs = [r["total_cost"] for r in strategy_records]
        win_extra = [r["extra_slip_cost"] for r in strategy_records if r["outcome"] == "win"]
        replans = [float(r["replan_count"]) for r in strategy_records]
        slips = [float(r["slip_count"]) for r in strategy_records]
        steps = [float(r["steps_taken"]) for r in strategy_records]
        diverged_count = sum(1 for r in strategy_records if r["outcome_diverged"])
        div_lo, div_hi = wilson_ci(diverged_count, num_games)

        c_mu, c_lo, c_hi = mean_t_ci(all_costs)
        wc_mu, wc_lo, wc_hi = mean_t_ci(win_costs)
        ex_mu, ex_lo, ex_hi = mean_t_ci(win_extra)
        rp_mu, rp_lo, rp_hi = mean_t_ci(replans)
        sl_mu, sl_lo, sl_hi = mean_t_ci(slips)
        st_mu, st_lo, st_hi = mean_t_ci(steps)

        summary_rows.append(
            {
                "strategy": strategy,
                "games": num_games,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "win_rate": round(win_rate, 4),
                "win_ci_low": round(win_lo, 4),
                "win_ci_high": round(win_hi, 4),
                "win_rate_95ci": format_pct_ci(win_rate, win_lo, win_hi),
                "draw_rate": round(draw_rate, 4),
                "draw_ci_low": round(draw_lo, 4),
                "draw_ci_high": round(draw_hi, 4),
                "draw_rate_95ci": format_pct_ci(draw_rate, draw_lo, draw_hi),
                "loss_rate": round(loss_rate, 4),
                "loss_ci_low": round(loss_lo, 4),
                "loss_ci_high": round(loss_hi, 4),
                "loss_rate_95ci": format_pct_ci(loss_rate, loss_lo, loss_hi),
                "det_divergence_rate": round(diverged_count / num_games, 4),
                "det_divergence_95ci": format_pct_ci(diverged_count / num_games, div_lo, div_hi),
                "mean_win_cost": round(wc_mu, 2) if np.isfinite(wc_mu) else float("nan"),
                "win_cost_95ci": format_val_ci(wc_mu, wc_lo, wc_hi),
                "mean_cost_all": round(c_mu, 2) if np.isfinite(c_mu) else float("nan"),
                "all_cost_95ci": format_val_ci(c_mu, c_lo, c_hi),
                "mean_extra_slip_cost_win": round(ex_mu, 2) if np.isfinite(ex_mu) else float("nan"),
                "extra_slip_cost_95ci": format_val_ci(ex_mu, ex_lo, ex_hi),
                "mean_replans": round(rp_mu, 2),
                "replans_95ci": format_val_ci(rp_mu, rp_lo, rp_hi),
                "mean_slips": round(sl_mu, 2),
                "slips_95ci": format_val_ci(sl_mu, sl_lo, sl_hi),
                "mean_steps": round(st_mu, 2),
                "steps_95ci": format_val_ci(st_mu, st_lo, st_hi),
            }
        )

    runtime_s = round(time.perf_counter() - t0, 3)
    return TournamentResult(
        num_games=num_games,
        seeds=seeds,
        baseline_weights=baseline_weights,
        tuned_weights=active_tuned,
        summary_df=pd.DataFrame(summary_rows),
        matches_df=pd.DataFrame(match_rows),
        runtime_s=runtime_s,
    )
