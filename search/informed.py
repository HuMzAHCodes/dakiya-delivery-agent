"""From-scratch informed search algorithms for Dakiya (Part B).

Implements Greedy Best-First Search, A*, and Weighted A* over
``DeliverySearchProblem`` with zero external shortest-path dependencies.
"""

import heapq

from search._common import (
    INF,
    CellTrace,
    MemoryGuard,
    build_failure_result,
    build_success_result,
    reconstruct_path,
)
from search.heuristics import HeuristicFn, get_heuristic
from search.problem import DeliverySearchProblem, DeliveryState, SearchResult

INFORMED_ALGORITHMS: tuple[str, ...] = ("Greedy Best-First", "A*", "Weighted A*")


def _resolve_heuristic(heuristic: str | HeuristicFn) -> HeuristicFn:
    """Resolve either a heuristic registry name or callable."""
    if callable(heuristic):
        return heuristic
    return get_heuristic(heuristic)


def _weighted_best_first(
    problem: DeliverySearchProblem,
    heuristic: str | HeuristicFn,
    weight: float,
    algorithm_label: str,
    max_expansions: int | None = None,
    memory_limit_kb: float | None = None,
    initial_state: DeliveryState | None = None,
    track_memory: bool = True,
) -> SearchResult:
    """Shared weighted best-first solver for A* (``weight=1``) and Weighted A*."""
    if weight < 0.0:
        raise ValueError(f"weight must be >= 0.0, got {weight}")

    h_fn = _resolve_heuristic(heuristic)
    trace = CellTrace()
    with MemoryGuard(
        max_expansions=max_expansions,
        memory_limit_kb=memory_limit_kb,
        track_memory=track_memory,
    ) as guard:
        start = initial_state if initial_state is not None else problem.initial_state
        nodes_expanded = 0
        nodes_generated = 1

        best_cost: dict[DeliveryState, int] = {start: 0}
        parent: dict[DeliveryState, DeliveryState | None] = {start: None}
        tie_counter = 0
        h0 = h_fn(start, problem)
        f0 = float(weight * h0)
        heap: list[tuple[float, int, int, int, DeliveryState]] = [(f0, h0, tie_counter, 0, start)]

        while heap:
            _, _, _, g_cost, state = heapq.heappop(heap)
            if g_cost > best_cost.get(state, INF):
                continue

            if problem.is_goal(state):
                trace.record(state)
                states_path = reconstruct_path(parent, state)
                return build_success_result(
                    algorithm_label, problem, states_path, trace, nodes_expanded, nodes_generated, guard
                )

            budget_reason = guard.check_budget(nodes_expanded)
            if budget_reason is not None:
                return build_failure_result(
                    algorithm_label, trace, nodes_expanded, nodes_generated, guard, budget_reason
                )

            trace.record(state)
            nodes_expanded += 1

            for _, nxt, step_cost in problem.successors(state):
                new_g = g_cost + step_cost
                if new_g < best_cost.get(nxt, INF):
                    best_cost[nxt] = new_g
                    parent[nxt] = state
                    h_nxt = h_fn(nxt, problem)
                    f_nxt = float(new_g) + weight * float(h_nxt)
                    tie_counter += 1
                    nodes_generated += 1
                    heapq.heappush(heap, (f_nxt, h_nxt, tie_counter, new_g, nxt))

        return build_failure_result(algorithm_label, trace, nodes_expanded, nodes_generated, guard, "no_solution")


def greedy_best_first(
    problem: DeliverySearchProblem,
    heuristic: str | HeuristicFn = "h_dakiya",
    max_expansions: int | None = None,
    memory_limit_kb: float | None = None,
    initial_state: DeliveryState | None = None,
    track_memory: bool = True,
) -> SearchResult:
    """Run from-scratch Greedy Best-First Search minimizing ``f(n) = h(n)``."""
    h_fn = _resolve_heuristic(heuristic)
    trace = CellTrace()
    with MemoryGuard(
        max_expansions=max_expansions,
        memory_limit_kb=memory_limit_kb,
        track_memory=track_memory,
    ) as guard:
        start = initial_state if initial_state is not None else problem.initial_state
        nodes_expanded = 0
        nodes_generated = 1

        visited: set[DeliveryState] = {start}
        parent: dict[DeliveryState, DeliveryState | None] = {start: None}
        tie_counter = 0
        heap: list[tuple[int, int, DeliveryState]] = [(h_fn(start, problem), tie_counter, start)]

        while heap:
            _, _, state = heapq.heappop(heap)
            if problem.is_goal(state):
                trace.record(state)
                states_path = reconstruct_path(parent, state)
                return build_success_result(
                    "Greedy Best-First", problem, states_path, trace, nodes_expanded, nodes_generated, guard
                )

            budget_reason = guard.check_budget(nodes_expanded)
            if budget_reason is not None:
                return build_failure_result(
                    "Greedy Best-First", trace, nodes_expanded, nodes_generated, guard, budget_reason
                )

            trace.record(state)
            nodes_expanded += 1

            for _, nxt, _ in problem.successors(state):
                if nxt in visited:
                    continue
                visited.add(nxt)
                parent[nxt] = state
                tie_counter += 1
                nodes_generated += 1
                heapq.heappush(heap, (h_fn(nxt, problem), tie_counter, nxt))

        return build_failure_result("Greedy Best-First", trace, nodes_expanded, nodes_generated, guard, "no_solution")


def astar(
    problem: DeliverySearchProblem,
    heuristic: str | HeuristicFn = "h_dakiya",
    max_expansions: int | None = None,
    memory_limit_kb: float | None = None,
    initial_state: DeliveryState | None = None,
    track_memory: bool = True,
) -> SearchResult:
    """Run from-scratch A* Search minimizing ``f(n) = g(n) + h(n)``."""
    return _weighted_best_first(
        problem,
        heuristic=heuristic,
        weight=1.0,
        algorithm_label="A*",
        max_expansions=max_expansions,
        memory_limit_kb=memory_limit_kb,
        initial_state=initial_state,
        track_memory=track_memory,
    )


def weighted_astar(
    problem: DeliverySearchProblem,
    heuristic: str | HeuristicFn = "h_dakiya",
    weight: float = 1.5,
    max_expansions: int | None = None,
    memory_limit_kb: float | None = None,
    initial_state: DeliveryState | None = None,
    track_memory: bool = True,
) -> SearchResult:
    """Run from-scratch Weighted A* Search minimizing ``f(n) = g(n) + w * h(n)``."""
    return _weighted_best_first(
        problem,
        heuristic=heuristic,
        weight=weight,
        algorithm_label="Weighted A*",
        max_expansions=max_expansions,
        memory_limit_kb=memory_limit_kb,
        initial_state=initial_state,
        track_memory=track_memory,
    )


def solve_informed(
    problem: DeliverySearchProblem,
    algorithm: str,
    heuristic: str | HeuristicFn = "h_dakiya",
    weight: float = 1.5,
    max_expansions: int | None = None,
    memory_limit_kb: float | None = None,
    initial_state: DeliveryState | None = None,
    track_memory: bool = True,
) -> SearchResult:
    """Dispatch an informed Part B search algorithm by name."""
    normalized = algorithm.strip()
    if normalized in ("Greedy", "Greedy Best-First"):
        return greedy_best_first(
            problem,
            heuristic=heuristic,
            max_expansions=max_expansions,
            memory_limit_kb=memory_limit_kb,
            initial_state=initial_state,
            track_memory=track_memory,
        )
    if normalized == "A*":
        return astar(
            problem,
            heuristic=heuristic,
            max_expansions=max_expansions,
            memory_limit_kb=memory_limit_kb,
            initial_state=initial_state,
            track_memory=track_memory,
        )
    if normalized == "Weighted A*":
        return weighted_astar(
            problem,
            heuristic=heuristic,
            weight=weight,
            max_expansions=max_expansions,
            memory_limit_kb=memory_limit_kb,
            initial_state=initial_state,
            track_memory=track_memory,
        )
    raise ValueError(f"Unsupported informed algorithm {algorithm!r}; expected one of {INFORMED_ALGORITHMS}")
