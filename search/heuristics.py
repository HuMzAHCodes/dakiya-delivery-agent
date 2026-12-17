"""Domain-specific heuristics and admissibility/consistency verifiers (Part B).

Implements two admissible baselines (``h_manhattan``, ``h_farthest``) and our
custom Dakiya heuristic (``h_dakiya``) combining Prim's Minimum Spanning Tree
over ``{pos} U undelivered_stops`` with an exact per-stop entry terrain, toll,
and static jammer lower bound.
"""

from collections import deque
from dataclasses import dataclass
from typing import Callable
from weakref import WeakKeyDictionary

import numpy as np

from search.problem import DeliverySearchProblem, DeliveryState

HeuristicFn = Callable[[DeliveryState, DeliverySearchProblem], int]


@dataclass(frozen=True)
class _ProblemMeta:
    """Precomputed static per-problem tables for fast O(k) heuristic calls."""

    stops: tuple[tuple[int, int], ...]
    all_stops_mask: int
    min_step_cost: int
    stop_extra_entry: tuple[int, ...]
    mst_by_mask: dict[int, int]


_META_CACHE: WeakKeyDictionary[DeliverySearchProblem, _ProblemMeta] = WeakKeyDictionary()


def _get_meta(problem: DeliverySearchProblem) -> _ProblemMeta:
    """Fetch or compute immutable heuristic lookup data for ``problem``."""
    cached = _META_CACHE.get(problem)
    if cached is not None:
        return cached

    traversable_mask = problem.grid >= 0
    valid_costs = problem.cost_map[traversable_mask]
    min_step_cost = max(0, int(np.min(valid_costs))) if valid_costs.size > 0 else 1

    extra_entries: list[int] = []
    seen_coords: set[tuple[int, int]] = set()
    size = problem.grid_size
    for sr, sc in problem.delivery_stops:
        if (sr, sc) in seen_coords or not (0 <= sr < size and 0 <= sc < size):
            extra_entries.append(0)
            continue
        seen_coords.add((sr, sc))
        if int(problem.grid[sr, sc]) < 0:
            extra_entries.append(0)
            continue
        terrain = int(problem.cost_map[sr, sc])
        toll = int(problem._toll_grid[sr, sc])
        jammer = int(problem._jammer_cost_grid[sr, sc])
        extra_entries.append(max(0, (terrain - min_step_cost) + toll + jammer))

    mst_by_mask: dict[int, int] = {}
    num_stops = len(problem.delivery_stops)
    if num_stops <= 12:
        for mask in range(1 << num_stops):
            rem = [problem.delivery_stops[idx] for idx in range(num_stops) if not (mask & (1 << idx))]
            mst_by_mask[mask] = _prim_mst_manhattan(rem)

    meta = _ProblemMeta(
        stops=problem.delivery_stops,
        all_stops_mask=problem.all_stops_mask,
        min_step_cost=min_step_cost,
        stop_extra_entry=tuple(extra_entries),
        mst_by_mask=mst_by_mask,
    )
    _META_CACHE[problem] = meta
    return meta


def _undelivered_indices(mask: int, num_stops: int) -> list[int]:
    """Return sorted indices of delivery stops not yet marked in ``mask``."""
    return [idx for idx in range(num_stops) if not (mask & (1 << idx))]


def h_manhattan(state: DeliveryState, problem: DeliverySearchProblem) -> int:
    """Admissible & consistent nearest-stop scaled Manhattan heuristic.

    Computes ``min_s |r - r_s| + |c - c_s|`` multiplied by the global minimum
    traversable terrain step cost over all undelivered stops ``s``.
    """
    meta = _get_meta(problem)
    if state.delivered_mask == meta.all_stops_mask:
        return 0
    remaining = _undelivered_indices(state.delivered_mask, len(meta.stops))
    if not remaining:
        return 0
    r, c = state.row, state.col
    min_dist = min(abs(r - meta.stops[idx][0]) + abs(c - meta.stops[idx][1]) for idx in remaining)
    return min_dist * meta.min_step_cost


def h_farthest(state: DeliveryState, problem: DeliverySearchProblem) -> int:
    """Admissible & consistent farthest-stop scaled Manhattan heuristic.

    Computes ``max_s |r - r_s| + |c - c_s|`` multiplied by ``min_step_cost``.
    Strictly dominates ``h_manhattan`` whenever multiple stops remain.
    """
    meta = _get_meta(problem)
    if state.delivered_mask == meta.all_stops_mask:
        return 0
    remaining = _undelivered_indices(state.delivered_mask, len(meta.stops))
    if not remaining:
        return 0
    r, c = state.row, state.col
    max_dist = max(abs(r - meta.stops[idx][0]) + abs(c - meta.stops[idx][1]) for idx in remaining)
    return max_dist * meta.min_step_cost


def _prim_mst_manhattan(nodes: list[tuple[int, int]]) -> int:
    """Compute exact Prim's MST total L1 edge length over ``nodes`` from scratch."""
    n = len(nodes)
    if n <= 1:
        return 0
    in_tree = [False] * n
    min_dist = [10**12] * n
    min_dist[0] = 0
    total_len = 0

    for _ in range(n):
        best_u = -1
        best_d = 10**12
        for i in range(n):
            if not in_tree[i] and min_dist[i] < best_d:
                best_d = min_dist[i]
                best_u = i
        if best_u == -1:
            break
        in_tree[best_u] = True
        total_len += best_d
        ur, uc = nodes[best_u]
        for v in range(n):
            if not in_tree[v]:
                vr, vc = nodes[v]
                d = abs(ur - vr) + abs(uc - vc)
                if d < min_dist[v]:
                    min_dist[v] = d
    return total_len


def h_dakiya(state: DeliveryState, problem: DeliverySearchProblem) -> int:
    """Custom Dakiya heuristic: connect-to-MST(U) + exact stop-entry lower bound.

    For current cell ``pos`` and undelivered stops ``U``:
    ``h_dakiya(s) = min_step_cost * (min_{u in U} d1(pos, u) + MST(U)) + sum_{u in U, u != pos} extra_entry(u)``
    where ``extra_entry(u) = (terrain(u) - min_step_cost) + toll(u) + jammer(u)``.

    Separating ``min_{u in U} d1(pos, u)`` from ``MST(U)`` avoids the multi-degree
    Steiner-hub drop on ``pos`` (so ``h`` changes by at most ``min_step_cost`` per
    step and satisfies ``h(u) <= c(u, v) + h(v)`` on every grid and stop-delivery
    edge) while strictly dominating both ``h_manhattan`` and ``h_farthest``.
    """
    meta = _get_meta(problem)
    if state.delivered_mask == meta.all_stops_mask:
        return 0
    remaining = _undelivered_indices(state.delivered_mask, len(meta.stops))
    if not remaining:
        return 0

    pos = (state.row, state.col)
    nearest_dist = min(abs(pos[0] - meta.stops[idx][0]) + abs(pos[1] - meta.stops[idx][1]) for idx in remaining)
    mst_steps = meta.mst_by_mask.get(state.delivered_mask)
    if mst_steps is None:
        mst_steps = _prim_mst_manhattan([meta.stops[idx] for idx in remaining])
    entry_bonus = sum(
        meta.stop_extra_entry[idx]
        for idx in remaining
        if meta.stops[idx] != pos
    )
    return (nearest_dist + mst_steps) * meta.min_step_cost + entry_bonus


def h_dakiya_no_entry_cost(state: DeliveryState, problem: DeliverySearchProblem) -> int:
    """Ablation variant of ``h_dakiya`` without stop terrain/toll/jammer entry bonuses.

    Retains ``min_step_cost * (min_{u in U} d1(pos, u) + MST(U))`` so it remains
    admissible and consistent while isolating the exact speedup contributed by
    the stop-entry lower bound in Part E's ablation study.
    """
    meta = _get_meta(problem)
    if state.delivered_mask == meta.all_stops_mask:
        return 0
    remaining = _undelivered_indices(state.delivered_mask, len(meta.stops))
    if not remaining:
        return 0

    pos = (state.row, state.col)
    nearest_dist = min(abs(pos[0] - meta.stops[idx][0]) + abs(pos[1] - meta.stops[idx][1]) for idx in remaining)
    mst_steps = meta.mst_by_mask.get(state.delivered_mask)
    if mst_steps is None:
        mst_steps = _prim_mst_manhattan([meta.stops[idx] for idx in remaining])
    return (nearest_dist + mst_steps) * meta.min_step_cost


HEURISTICS: dict[str, HeuristicFn] = {
    "h_dakiya": h_dakiya,
    "h_farthest": h_farthest,
    "h_manhattan": h_manhattan,
}


def get_heuristic(name: str) -> HeuristicFn:
    """Look up a registered Part B heuristic function by name."""
    if name not in HEURISTICS:
        raise ValueError(f"Unknown heuristic {name!r}; expected one of {tuple(HEURISTICS)}")
    return HEURISTICS[name]


def check_consistency_empirical(
    problem: DeliverySearchProblem,
    heuristic_fn: HeuristicFn,
    max_states: int = 3000,
) -> dict[str, object]:
    """Verify ``h(goal) == 0`` and ``h(u) <= c(u, v) + h(v)`` across reachable edges."""
    start = problem.initial_state
    queue: deque[DeliveryState] = deque([start])
    visited: set[DeliveryState] = {start}
    violations: list[dict[str, object]] = []
    edges_checked = 0
    goal_zero_ok = True

    while queue and len(visited) <= max_states:
        u = queue.popleft()
        h_u = heuristic_fn(u, problem)
        if problem.is_goal(u) and h_u != 0:
            goal_zero_ok = False
        for _, v, step_cost in problem.successors(u):
            h_v = heuristic_fn(v, problem)
            edges_checked += 1
            if h_u > step_cost + h_v:
                violations.append(
                    {
                        "u": u,
                        "v": v,
                        "h_u": h_u,
                        "step_cost": step_cost,
                        "h_v": h_v,
                    }
                )
            if v not in visited and len(visited) < max_states:
                visited.add(v)
                queue.append(v)

    return {
        "consistent": goal_zero_ok and len(violations) == 0,
        "goal_zero_ok": goal_zero_ok,
        "states_checked": len(visited),
        "edges_checked": edges_checked,
        "violations": violations,
    }


def check_admissibility_empirical(
    problem: DeliverySearchProblem,
    heuristic_fn: HeuristicFn,
    optimal_states_path: tuple[DeliveryState, ...] | None = None,
    optimal_cost: int | None = None,
) -> dict[str, object]:
    """Verify ``h(s) <= h*(s)`` along an optimal trajectory and at the start state."""
    if optimal_states_path is None or optimal_cost is None:
        from search.uninformed import ucs

        ucs_res = ucs(problem)
        if not ucs_res.success:
            return {
                "admissible": False,
                "states_checked": 0,
                "violations": [],
                "reason": ucs_res.failure_reason or "no_optimal_solution",
            }
        optimal_states_path = ucs_res.states_path
        optimal_cost = ucs_res.total_cost

    g_so_far = 0
    violations: list[dict[str, object]] = []
    for idx, st in enumerate(optimal_states_path):
        if idx > 0:
            g_so_far += problem.step_cost(optimal_states_path[idx - 1], st)
        true_h_star = optimal_cost - g_so_far
        h_val = heuristic_fn(st, problem)
        if h_val > true_h_star:
            violations.append(
                {
                    "state": st,
                    "h_val": h_val,
                    "h_star": true_h_star,
                }
            )

    return {
        "admissible": len(violations) == 0,
        "states_checked": len(optimal_states_path),
        "optimal_cost": optimal_cost,
        "start_h": heuristic_fn(problem.initial_state, problem),
        "violations": violations,
    }
