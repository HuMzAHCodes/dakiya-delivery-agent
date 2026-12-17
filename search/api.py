"""Clean reusable ``plan(start, goals)`` and ``cost(a, b)`` facades over OEL search."""

from dataclasses import replace
from typing import Callable, Iterable, MutableMapping

import numpy as np

from search.heuristics import HeuristicFn
from search.informed import astar
from search.problem import (
    CARDINAL_DIRECTIONS,
    DIRECTION_NAMES,
    DeliverySearchProblem,
    DeliveryState,
    SearchResult,
)
from world import Instance, load_instance

Cell = tuple[int, int]
RiskMultiplier = np.ndarray | Callable[[int, int], float]


class _RiskWeightedSearchProblem(DeliverySearchProblem):
    """``DeliverySearchProblem`` subclass applying ``1 + lambda * P(delay)`` multipliers."""

    def __init__(
        self,
        instance: Instance,
        risk_multiplier: RiskMultiplier,
        cost_map_override: np.ndarray | None = None,
    ) -> None:
        super().__init__(instance)
        if cost_map_override is not None:
            self.cost_map = np.asarray(cost_map_override)
        size = self.grid_size
        if callable(risk_multiplier):
            grid = np.ones((size, size), dtype=float)
            for r in range(size):
                for c in range(size):
                    grid[r, c] = max(1.0, float(risk_multiplier(r, c)))
            self._risk_grid = grid
        else:
            self._risk_grid = np.maximum(1.0, np.asarray(risk_multiplier, dtype=float))

    def step_cost(self, state: DeliveryState, next_state: DeliveryState) -> float:  # type: ignore[override]
        base = super().step_cost(state, next_state)
        return float(base) * float(self._risk_grid[next_state.row, next_state.col])

    def successors(self, state: DeliveryState) -> list[tuple[str, DeliveryState, float]]:  # type: ignore[override]
        r, c = state.row, state.col
        mask = state.delivered_mask
        budget = state.budget_left
        size = self.grid_size
        results: list[tuple[str, DeliveryState, float]] = []

        for dr, dc in CARDINAL_DIRECTIONS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < size and 0 <= nc < size):
                continue
            if int(self.grid[nr, nc]) < 0:
                continue

            toll_fee = int(self._toll_grid[nr, nc])
            if budget < toll_fee:
                continue

            terrain = float(self.cost_map[nr, nc])
            jammer = float(self._jammer_cost_grid[nr, nc])
            base_cost = terrain + float(toll_fee) + jammer
            weighted_cost = base_cost * float(self._risk_grid[nr, nc])

            nxt_mask = mask | int(self._stop_mask_grid[nr, nc])
            nxt_state = DeliveryState(
                row=nr,
                col=nc,
                delivered_mask=nxt_mask,
                budget_left=budget - toll_fee,
            )
            results.append((DIRECTION_NAMES[(dr, dc)], nxt_state, weighted_cost))

        return results


def _normalize_goals(goals: Cell | Iterable[Cell]) -> tuple[Cell, ...]:
    if (
        isinstance(goals, tuple)
        and len(goals) == 2
        and isinstance(goals[0], (int, np.integer))
        and isinstance(goals[1], (int, np.integer))
    ):
        return ((int(goals[0]), int(goals[1])),)
    return tuple((int(r), int(c)) for r, c in goals)


def _resolve_risk_multiplier(
    risk_multiplier: RiskMultiplier | None,
    risk_map: RiskMultiplier | None,
    risk_lambda: float,
) -> RiskMultiplier | None:
    if risk_multiplier is not None:
        return risk_multiplier
    if risk_map is None:
        return None
    lam = float(risk_lambda)
    if callable(risk_map):
        return lambda r, c: 1.0 + lam * max(0.0, float(risk_map(r, c)))
    return 1.0 + lam * np.maximum(0.0, np.asarray(risk_map, dtype=float))


def plan(
    start: Cell,
    goals: Cell | Iterable[Cell],
    *,
    instance: Instance | None = None,
    cost_map: np.ndarray | None = None,
    heuristic: str | HeuristicFn = "h_dakiya",
    risk_multiplier: RiskMultiplier | None = None,
    risk_map: RiskMultiplier | None = None,
    risk_lambda: float = 1.73,
    max_expansions: int | None = None,
) -> SearchResult:
    """Plan an optimal multi-stop path from ``start`` visiting all ``goals`` via OEL A*."""
    base_inst = instance if instance is not None else load_instance()
    norm_start = (int(start[0]), int(start[1]))
    norm_goals = _normalize_goals(goals)
    scoped = replace(base_inst, start=norm_start, delivery_stops=norm_goals)
    effective_multiplier = _resolve_risk_multiplier(risk_multiplier, risk_map, risk_lambda)

    if effective_multiplier is not None:
        problem: DeliverySearchProblem = _RiskWeightedSearchProblem(
            scoped,
            risk_multiplier=effective_multiplier,
            cost_map_override=cost_map,
        )
    else:
        problem = DeliverySearchProblem(scoped)
        if cost_map is not None:
            problem.cost_map = np.asarray(cost_map)

    return astar(
        problem,
        heuristic=heuristic,
        max_expansions=max_expansions,
        track_memory=False,
    )


def cost(
    a: Cell,
    b: Cell,
    *,
    instance: Instance | None = None,
    cost_map: np.ndarray | None = None,
    heuristic: str | HeuristicFn = "h_dakiya",
    risk_multiplier: RiskMultiplier | None = None,
    risk_map: RiskMultiplier | None = None,
    risk_lambda: float = 1.73,
    cache: MutableMapping[tuple[Cell, Cell], float] | None = None,
) -> float:
    """Return exact minimum OEL travel cost between grid cells ``a`` and ``b``."""
    ca = (int(a[0]), int(a[1]))
    cb = (int(b[0]), int(b[1]))
    if ca == cb:
        return 0.0
    key = (ca, cb)
    if cache is not None and key in cache:
        return cache[key]

    result = plan(
        ca,
        (cb,),
        instance=instance,
        cost_map=cost_map,
        heuristic=heuristic,
        risk_multiplier=risk_multiplier,
        risk_map=risk_map,
        risk_lambda=risk_lambda,
    )
    val = float(result.total_cost) if result.success else float("inf")
    if cache is not None:
        cache[key] = val
    return val
