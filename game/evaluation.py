"""Custom 4-feature weighted evaluation and grid-search tuning (Part C).

Implements:
1. Four domain-justified state evaluation features over ``ReducedGameState``:
   - ``f_tour``: Remaining multi-stop tour lower bound + parcel progress
   - ``f_threat``: Interceptor separation, acute capture hinge, and corridor lead
   - ``f_hazard``: Local terrain step cost and active jammer exposure penalty
   - ``f_budget``: Toll-budget efficiency reserve against late-game lockout
2. ``WeightedEvaluation`` zero-sum evaluator with exact terminal payoff parity.
3. ``make_hybrid_agent_policy``: global ``A*`` outside tactical range switching
   to ``alpha_beta_decision`` (``MAX``) inside the ``11x11`` arena.
4. ``tune_evaluation_weights``: disjoint-seed factorial grid search over
   ``StochasticSimulator`` rollouts optimizing win rate and cost efficiency.
"""

from dataclasses import dataclass
from itertools import product
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

import config
from game.adversarial import EvalFn, alpha_beta_decision
from game.reduced_game import (
    CAPTURE_UTILITY,
    DEFAULT_WINDOW_SIZE,
    DELIVERY_UTILITY,
    MAX_PLAYER,
    ReducedGameContext,
    ReducedGameState,
    bfs_distance_map,
    chebyshev_distance,
    manhattan_distance,
)
from world.cost_map import build_cost_map_vectorized
from world.instance import Instance
from world.simulator import AgentPolicyFn, StochasticSimulator
from world.twists import CARDINAL_DIRECTIONS, jammer_step_cost

_UNREACHABLE_DIST: int = 10_000

FEATURE_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "f_tour": {
        "name": "Threat-Discounted Remaining Tour Progress",
        "formula": "30 * delivered_count - d_target_stop, choosing target via min(d - 0.4 * d_rival_manhattan)",
        "justification": (
            "Combines parcel completion rewards with obstacle-aware BFS distance to the "
            "selected undelivered stop while dynamically preferring unguarded stops over "
            "stops currently screened by the Interceptor."
        ),
    },
    "f_threat": {
        "name": "Interceptor Acute Capture & Corridor Margin",
        "formula": (
            "min(d_rival, 4) - 2.0 * max(0, 4 - d_rival)^2 + "
            "0.25 * clamp(d_rival_to_stop - d_agent_to_stop, -4, 4)"
        ),
        "justification": (
            "Confines threat evasion to an acute <=4-cell radius with a quadratic capture "
            "hinge plus corridor lead margin so Dakiya sprints cleanly when clear and "
            "executes sharp close-quarters dodges when pressed."
        ),
    },
    "f_hazard": {
        "name": "Active Jammer & Terrain Exposure",
        "formula": "-((terrain_cost - 1) + 1.5 * jammer_step_cost)",
        "justification": (
            "Penalizes high-cost mud/ford tiles and 2x-slip signal/rival jammer zones where "
            "deterministic search ignores elevated skid risk and extra stabilization cost."
        ),
    },
    "f_budget": {
        "name": "Toll-Budget Efficiency Reserve",
        "formula": "2.0 * (budget_left / max(1, toll_budget)) - 2.5 * I[budget_left == 0 and rem_stops > 0]",
        "justification": (
            "Preserves toll-gate spending margin for late-game Interceptor escapes and "
            "penalizes zero-budget lockouts when parcels remain undelivered."
        ),
    },
}


@dataclass(frozen=True)
class EvaluationWeights:
    """Feature weight vector for the 4-component Part C state evaluator."""

    w_tour: float = 8.0
    w_threat: float = 3.5
    w_hazard: float = 1.0
    w_budget: float = 1.0

    def as_dict(self) -> dict[str, float]:
        """Serialize weights into a plain mapping."""
        return {
            "w_tour": float(self.w_tour),
            "w_threat": float(self.w_threat),
            "w_hazard": float(self.w_hazard),
            "w_budget": float(self.w_budget),
        }

    def label(self) -> str:
        """Compact human-readable tag for logs and UI tables."""
        return (
            f"({self.w_tour:g}, {self.w_threat:g}, "
            f"{self.w_hazard:g}, {self.w_budget:g})"
        )


BASELINE_EVAL_WEIGHTS = EvaluationWeights(
    w_tour=8.0,
    w_threat=6.5,
    w_hazard=1.0,
    w_budget=1.0,
)


def _remaining_mst_lower_bound(
    stops: list[tuple[int, int]],
    stop_dist_maps: dict[tuple[int, int], np.ndarray],
) -> int:
    """Compute Prim's MST lower bound over undelivered stop coordinates."""
    n = len(stops)
    if n <= 1:
        return 0
    in_tree = [False] * n
    in_tree[0] = True
    best_edge = [0] * n
    s0 = stops[0]
    dmap0 = stop_dist_maps[s0]
    for j in range(1, n):
        r, c = stops[j]
        d = int(dmap0[r, c])
        best_edge[j] = d if d < _UNREACHABLE_DIST else manhattan_distance(s0, stops[j])

    total = 0
    for _ in range(n - 1):
        pick = -1
        pick_w = _UNREACHABLE_DIST * 10
        for j in range(n):
            if not in_tree[j] and best_edge[j] < pick_w:
                pick_w = best_edge[j]
                pick = j
        if pick < 0:
            break
        in_tree[pick] = True
        total += pick_w
        sp = stops[pick]
        dmapp = stop_dist_maps[sp]
        for j in range(n):
            if not in_tree[j]:
                r, c = stops[j]
                d = int(dmapp[r, c])
                w = d if d < _UNREACHABLE_DIST else manhattan_distance(sp, stops[j])
                if w < best_edge[j]:
                    best_edge[j] = w
    return total


def extract_features(
    state: ReducedGameState,
    context: ReducedGameContext,
) -> dict[str, float]:
    """Compute the 4 domain-justified evaluation features for ``state``."""
    delivered_count = bin(state.delivered_mask).count("1")
    undelivered = [
        stop
        for stop, bit in context.stop_to_bit.items()
        if not (state.delivered_mask & bit)
    ]
    ar, ac = state.agent_pos
    rr, rc = state.rival_pos

    if not undelivered:
        f_tour = 30.0 * float(delivered_count)
        agent_target_dist = 0
        rival_target_dist = 0
    else:
        best_stop = undelivered[0]
        best_dist = _UNREACHABLE_DIST + 1
        best_score = float("inf")
        multi_rem = len(undelivered) > 1
        for stop in undelivered:
            d = int(context.stop_dist_maps[stop][ar, ac])
            if d >= _UNREACHABLE_DIST:
                d = manhattan_distance(state.agent_pos, stop)
            rival_gap = float(manhattan_distance(state.rival_pos, stop)) if multi_rem else 0.0
            target_score = float(d) - 0.4 * rival_gap
            if target_score < best_score:
                best_score = target_score
                best_dist = d
                best_stop = stop
        agent_target_dist = best_dist
        raw_rival_d = int(context.stop_dist_maps[best_stop][rr, rc])
        rival_target_dist = (
            raw_rival_d
            if raw_rival_d < _UNREACHABLE_DIST
            else manhattan_distance(state.rival_pos, best_stop)
        )
        f_tour = 30.0 * float(delivered_count) - float(agent_target_dist)

    man_sep = manhattan_distance(state.agent_pos, state.rival_pos)
    sep_term = float(min(man_sep, 4))
    acute_hinge = float(max(0, 4 - man_sep) ** 2)
    corridor_lead = float(max(-4, min(4, rival_target_dist - agent_target_dist)))
    f_threat = sep_term - 2.0 * acute_hinge + 0.25 * corridor_lead

    terrain_val = int(context.cost_map[ar, ac])
    terrain_excess = float(max(0, terrain_val - 1))
    active_rival = state.rival_pos if context.instance.rival_jammer_radius > 0 else None
    jam_pen = float(jammer_step_cost(state.agent_pos, context.instance, rival_pos=active_rival))
    f_hazard = -(terrain_excess + 1.5 * jam_pen)

    if context.instance.toll_gates and context.instance.toll_budget > 0:
        reserve_ratio = min(
            1.0,
            max(0.0, float(state.budget_left) / float(context.instance.toll_budget)),
        )
        lockout = 1.0 if (state.budget_left == 0 and len(undelivered) > 0) else 0.0
        f_budget = 2.0 * reserve_ratio - 2.5 * lockout
    else:
        f_budget = 0.0

    return {
        "f_tour": f_tour,
        "f_threat": f_threat,
        "f_hazard": f_hazard,
        "f_budget": f_budget,
    }


class WeightedEvaluation:
    """Zero-sum linear 4-feature state evaluator usable as ``EvalFn``."""

    def __init__(self, weights: EvaluationWeights | None = None) -> None:
        self.weights = weights or BASELINE_EVAL_WEIGHTS

    def __call__(self, state: ReducedGameState, context: ReducedGameContext) -> float:
        """Evaluate terminal payoffs strictly, else linear combination of 4 features."""
        if state.agent_pos == state.rival_pos:
            return -CAPTURE_UTILITY + float(state.ply)
        if state.delivered_mask == context.all_stops_mask:
            return DELIVERY_UTILITY - float(state.ply)

        feats = extract_features(state, context)
        w = self.weights
        return (
            w.w_tour * feats["f_tour"]
            + w.w_threat * feats["f_threat"]
            + w.w_hazard * feats["f_hazard"]
            + w.w_budget * feats["f_budget"]
        )


def make_hybrid_agent_policy(
    instance: Instance,
    *,
    eval_fn: EvalFn | None = None,
    weights: EvaluationWeights | None = None,
    depth: int | None = None,
    window_size: int = DEFAULT_WINDOW_SIZE,
    use_move_ordering: bool = True,
    revisit_penalty: float = 20.0,
    cached_cost_map: np.ndarray | None = None,
    cached_stop_maps: dict[tuple[int, int], np.ndarray] | None = None,
) -> AgentPolicyFn:
    """Build Dakiya's Tactical Hybrid policy for ``StochasticSimulator``.

    Outside the ``11x11`` tactical arena (``chebyshev_distance > window_size - 1``),
    returns ``None`` so ``StochasticSimulator`` follows the global optimal ``A*``
    multi-stop tour. Once the Interceptor enters tactical range, computes the
    ``MAX`` best move via Alpha-Beta lookahead using ``eval_fn``, augmented with
    per-episode ``(cell, delivered_mask)`` visit penalties to prevent horizon-depth
    oscillations and corner stalemates.
    """
    search_depth = int(depth if depth is not None else instance.adversary_search_depth)
    active_eval: EvalFn = eval_fn if eval_fn is not None else WeightedEvaluation(weights)
    cost_map_cache = cached_cost_map if cached_cost_map is not None else build_cost_map_vectorized(instance)
    stop_maps_cache = (
        cached_stop_maps
        if cached_stop_maps is not None
        else {stop: bfs_distance_map(instance, stop) for stop in instance.delivery_stops}
    )
    visit_counts: dict[tuple[tuple[int, int], int], int] = {}
    last_step_state: dict[str, int] = {"last_mask": 0, "last_budget": -1}

    def loop_aware_eval(state: ReducedGameState, context: ReducedGameContext) -> float:
        base_score = active_eval(state, context)
        if state.agent_pos == state.rival_pos or state.delivered_mask == context.all_stops_mask:
            return base_score
        visits = visit_counts.get((state.agent_pos, state.delivered_mask), 0)
        if visits <= 0:
            return base_score
        return base_score - revisit_penalty * float(visits)

    def policy(
        agent_pos: tuple[int, int],
        rival_pos: tuple[int, int],
        inst: Instance,
        delivered_mask: int,
        budget_left: int,
    ) -> tuple[int, int] | None:
        # Reset taboo visit table cleanly when starting a fresh episode (mask dropped or new start).
        if (
            delivered_mask < last_step_state["last_mask"]
            or (agent_pos == inst.start and delivered_mask == 0 and budget_left >= last_step_state["last_budget"])
        ):
            visit_counts.clear()
        last_step_state["last_mask"] = delivered_mask
        last_step_state["last_budget"] = budget_left

        if chebyshev_distance(agent_pos, rival_pos) > window_size - 1:
            return None

        key = (agent_pos, delivered_mask)
        visit_counts[key] = visit_counts.get(key, 0) + 1

        ctx = ReducedGameContext.from_positions(
            inst,
            agent_pos=agent_pos,
            rival_pos=rival_pos,
            window_size=window_size,
            cached_stop_maps=stop_maps_cache,
            cached_cost_map=cost_map_cache,
        )
        root = ReducedGameState(
            agent_pos=agent_pos,
            rival_pos=rival_pos,
            delivered_mask=delivered_mask,
            turn=MAX_PLAYER,
            ply=0,
            budget_left=budget_left,
        )
        result = alpha_beta_decision(
            root,
            ctx,
            depth=search_depth,
            eval_fn=loop_aware_eval,
            use_move_ordering=use_move_ordering,
        )
        return result.best_move

    return policy


@dataclass(frozen=True)
class WeightTuningResult:
    """Grid-search output comparing baseline vs tuned 4-feature weights."""

    best_weights: EvaluationWeights
    baseline_weights: EvaluationWeights
    tuning_seeds: tuple[int, ...]
    candidates_df: pd.DataFrame
    baseline_win_rate: float
    best_win_rate: float
    baseline_mean_cost: float
    best_mean_cost: float
    runtime_s: float


def default_weight_grid() -> list[EvaluationWeights]:
    """Generate a focused 6-candidate grid capturing key tactical trade-offs."""
    grid: list[EvaluationWeights] = []
    seen: set[EvaluationWeights] = set()
    candidates = [
        BASELINE_EVAL_WEIGHTS,
        EvaluationWeights(w_tour=12.0, w_threat=3.0, w_hazard=1.5, w_budget=1.5),
        EvaluationWeights(w_tour=16.0, w_threat=3.0, w_hazard=1.5, w_budget=1.5),
        EvaluationWeights(w_tour=16.0, w_threat=4.0, w_hazard=1.5, w_budget=1.5),
        EvaluationWeights(w_tour=14.0, w_threat=3.5, w_hazard=1.5, w_budget=1.5),
        EvaluationWeights(w_tour=10.0, w_threat=6.0, w_hazard=2.0, w_budget=2.0),
    ]
    for w in candidates:
        if w not in seen:
            seen.add(w)
            grid.append(w)
    return grid


def tune_evaluation_weights(
    instance: Instance,
    *,
    weight_grid: list[EvaluationWeights] | None = None,
    tuning_seeds: tuple[int, ...] | None = None,
    depth: int | None = None,
    baseline_weights: EvaluationWeights = BASELINE_EVAL_WEIGHTS,
    max_steps: int = 155,
) -> WeightTuningResult:
    """Grid-search evaluation weights across disjoint seeded rival duels.

    Uses ``part_c_tune`` seeds by default (strictly disjoint from the 30
    ``part_c_tournament`` evaluation seeds) to prevent overfitting.
    """
    t0 = time.perf_counter()
    seeds = (
        tuning_seeds
        if tuning_seeds is not None
        else tuple(config.seed_for("part_c_tune") + idx for idx in range(15))
    )
    grid = list(weight_grid) if weight_grid is not None else default_weight_grid()
    if baseline_weights not in grid:
        grid.insert(0, baseline_weights)

    search_depth = int(depth if depth is not None else instance.adversary_search_depth)
    rows: list[dict[str, Any]] = []

    from game.adversarial import make_interceptor_policy
    from search.informed import astar
    from search.problem import DeliverySearchProblem, DeliveryState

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

    for cand_idx, weights in enumerate(grid):
        wins = 0
        draws = 0
        losses = 0
        finite_costs: list[float] = []
        win_costs: list[float] = []
        replans: list[int] = []

        for seed in seeds:
            agent_policy = make_hybrid_agent_policy(
                instance,
                weights=weights,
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
            sim_res = simulator.run(rng=int(seed), initial_plan=shared_initial_plan)
            if sim_res.success and not sim_res.captured:
                wins += 1
                win_costs.append(float(sim_res.total_cost))
            elif sim_res.captured or (
                sim_res.failure_reason and "Exceeded max_steps" not in sim_res.failure_reason
            ):
                losses += 1
            else:
                draws += 1
            if np.isfinite(sim_res.total_cost):
                finite_costs.append(float(sim_res.total_cost))
            replans.append(int(sim_res.replan_count))

        n = len(seeds)
        win_rate = wins / n
        loss_rate = losses / n
        draw_rate = draws / n
        mean_cost = float(np.mean(win_costs)) if win_costs else (
            float(np.mean(finite_costs)) if finite_costs else float("inf")
        )
        rows.append(
            {
                "candidate_id": cand_idx,
                "weights_label": weights.label(),
                "w_tour": weights.w_tour,
                "w_threat": weights.w_threat,
                "w_hazard": weights.w_hazard,
                "w_budget": weights.w_budget,
                "is_baseline": weights == baseline_weights,
                "games": n,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "win_rate": round(win_rate, 4),
                "draw_rate": round(draw_rate, 4),
                "loss_rate": round(loss_rate, 4),
                "mean_cost": round(mean_cost, 2) if np.isfinite(mean_cost) else float("inf"),
                "mean_replans": round(float(np.mean(replans)), 2),
                "_weights_obj": weights,
            }
        )

    rows_sorted = sorted(
        rows,
        key=lambda r: (
            -float(r["win_rate"]),
            float(r["loss_rate"]),
            float(r["mean_cost"]),
            not bool(r["is_baseline"]),
        ),
    )
    best_row = rows_sorted[0]
    best_weights: EvaluationWeights = best_row["_weights_obj"]

    baseline_row = next((r for r in rows if r["is_baseline"]), rows_sorted[-1])
    for r in rows_sorted:
        r.pop("_weights_obj", None)
    df = pd.DataFrame(rows_sorted)
    runtime_s = time.perf_counter() - t0

    return WeightTuningResult(
        best_weights=best_weights,
        baseline_weights=baseline_weights,
        tuning_seeds=seeds,
        candidates_df=df,
        baseline_win_rate=float(baseline_row["win_rate"]),
        best_win_rate=float(best_row["win_rate"]),
        baseline_mean_cost=float(baseline_row["mean_cost"]),
        best_mean_cost=float(best_row["mean_cost"]),
        runtime_s=round(runtime_s, 3),
    )
