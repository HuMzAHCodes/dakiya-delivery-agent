"""From-scratch uninformed search algorithms for Dakiya (Part B).

Implements Breadth-First Search (BFS), Uniform-Cost Search (UCS), Depth-Limited
Search (DLS), and Iterative Deepening Search (IDS) over ``DeliverySearchProblem``.
Contains zero external shortest-path or graph-search dependencies.
"""

from collections import deque
from dataclasses import dataclass
import heapq

from search._common import (
    INF as _INF,
    CellTrace as _CellTrace,
    MemoryGuard as _MemoryGuard,
    build_failure_result as _build_failure_result,
    build_success_result as _build_success_result,
    reconstruct_path as _reconstruct_path,
)
from search.problem import DeliverySearchProblem, DeliveryState, SearchResult


def bfs(
    problem: DeliverySearchProblem,
    max_expansions: int | None = None,
    memory_limit_kb: float | None = None,
) -> SearchResult:
    """Run from-scratch graph Breadth-First Search (minimum step count)."""
    trace = _CellTrace()
    with _MemoryGuard(max_expansions=max_expansions, memory_limit_kb=memory_limit_kb) as guard:
        start = problem.initial_state
        nodes_expanded = 0
        nodes_generated = 1

        if problem.is_goal(start):
            trace.record(start)
            return _build_success_result("BFS", problem, (start,), trace, 0, nodes_generated, guard)

        queue: deque[DeliveryState] = deque([start])
        visited: set[DeliveryState] = {start}
        parent: dict[DeliveryState, DeliveryState | None] = {start: None}

        while queue:
            budget_reason = guard.check_budget(nodes_expanded)
            if budget_reason is not None:
                return _build_failure_result("BFS", trace, nodes_expanded, nodes_generated, guard, budget_reason)

            state = queue.popleft()
            trace.record(state)
            nodes_expanded += 1

            for _, nxt, _ in problem.successors(state):
                if nxt in visited:
                    continue
                visited.add(nxt)
                parent[nxt] = state
                nodes_generated += 1
                if problem.is_goal(nxt):
                    states_path = _reconstruct_path(parent, nxt)
                    return _build_success_result(
                        "BFS", problem, states_path, trace, nodes_expanded, nodes_generated, guard
                    )
                queue.append(nxt)

        return _build_failure_result("BFS", trace, nodes_expanded, nodes_generated, guard, "no_solution")


def ucs(
    problem: DeliverySearchProblem,
    max_expansions: int | None = None,
    memory_limit_kb: float | None = None,
) -> SearchResult:
    """Run from-scratch Uniform-Cost Search (minimum twist-aware cumulative cost)."""
    trace = _CellTrace()
    with _MemoryGuard(max_expansions=max_expansions, memory_limit_kb=memory_limit_kb) as guard:
        start = problem.initial_state
        nodes_expanded = 0
        nodes_generated = 1

        best_cost: dict[DeliveryState, int] = {start: 0}
        parent: dict[DeliveryState, DeliveryState | None] = {start: None}
        tie_counter = 0
        heap: list[tuple[int, int, DeliveryState]] = [(0, tie_counter, start)]

        while heap:
            g_cost, _, state = heapq.heappop(heap)
            if g_cost > best_cost.get(state, _INF):
                continue

            if problem.is_goal(state):
                trace.record(state)
                states_path = _reconstruct_path(parent, state)
                return _build_success_result(
                    "UCS", problem, states_path, trace, nodes_expanded, nodes_generated, guard
                )

            budget_reason = guard.check_budget(nodes_expanded)
            if budget_reason is not None:
                return _build_failure_result("UCS", trace, nodes_expanded, nodes_generated, guard, budget_reason)

            trace.record(state)
            nodes_expanded += 1

            for _, nxt, step_cost in problem.successors(state):
                new_cost = g_cost + step_cost
                if new_cost < best_cost.get(nxt, _INF):
                    best_cost[nxt] = new_cost
                    parent[nxt] = state
                    tie_counter += 1
                    nodes_generated += 1
                    heapq.heappush(heap, (new_cost, tie_counter, nxt))

        return _build_failure_result("UCS", trace, nodes_expanded, nodes_generated, guard, "no_solution")


@dataclass
class _DlsFrame:
    """Explicit stack frame for iterative Depth-Limited Search."""

    state: DeliveryState
    depth: int
    children: list[DeliveryState]
    next_idx: int = 0


def _dls_pass(
    problem: DeliverySearchProblem,
    depth_limit: int,
    guard: _MemoryGuard,
    trace: _CellTrace,
    nodes_expanded: int,
    nodes_generated: int,
) -> tuple[tuple[DeliveryState, ...] | None, bool, int, int, str | None]:
    """Execute one iterative Depth-Limited Search pass with ``on_path`` cycle checks."""
    start = problem.initial_state
    nodes_generated += 1
    if problem.is_goal(start):
        trace.record(start)
        return (start,), False, nodes_expanded, nodes_generated, None

    if depth_limit <= 0:
        return None, True, nodes_expanded, nodes_generated, None

    path_stack: list[DeliveryState] = [start]
    on_path: set[DeliveryState] = {start}

    budget_reason = guard.check_budget(nodes_expanded)
    if budget_reason is not None:
        return None, False, nodes_expanded, nodes_generated, budget_reason

    trace.record(start)
    nodes_expanded += 1
    root_children = [nxt for _, nxt, _ in problem.successors(start) if nxt not in on_path]
    nodes_generated += len(root_children)
    frames: list[_DlsFrame] = [_DlsFrame(state=start, depth=0, children=root_children)]
    cutoff_seen = False

    while frames:
        top = frames[-1]
        if top.next_idx >= len(top.children):
            frames.pop()
            popped = path_stack.pop()
            on_path.remove(popped)
            continue

        nxt = top.children[top.next_idx]
        top.next_idx += 1
        nxt_depth = top.depth + 1

        if problem.is_goal(nxt):
            trace.record(nxt)
            return tuple([*path_stack, nxt]), False, nodes_expanded, nodes_generated, None

        if nxt_depth >= depth_limit:
            cutoff_seen = True
            continue

        budget_reason = guard.check_budget(nodes_expanded)
        if budget_reason is not None:
            return None, cutoff_seen, nodes_expanded, nodes_generated, budget_reason

        path_stack.append(nxt)
        on_path.add(nxt)
        trace.record(nxt)
        nodes_expanded += 1

        nxt_children = [child for _, child, _ in problem.successors(nxt) if child not in on_path]
        nodes_generated += len(nxt_children)
        frames.append(_DlsFrame(state=nxt, depth=nxt_depth, children=nxt_children))

    return None, cutoff_seen, nodes_expanded, nodes_generated, None


def dls(
    problem: DeliverySearchProblem,
    depth_limit: int = 25,
    max_expansions: int | None = None,
    memory_limit_kb: float | None = None,
) -> SearchResult:
    """Run iterative Depth-Limited Search avoiding cycles along the current path."""
    if depth_limit < 0:
        raise ValueError(f"depth_limit must be non-negative, got {depth_limit}")

    trace = _CellTrace()
    with _MemoryGuard(max_expansions=max_expansions, memory_limit_kb=memory_limit_kb) as guard:
        solution, cutoff, expanded, generated, budget_reason = _dls_pass(
            problem=problem,
            depth_limit=depth_limit,
            guard=guard,
            trace=trace,
            nodes_expanded=0,
            nodes_generated=0,
        )
        if solution is not None:
            return _build_success_result("DLS", problem, solution, trace, expanded, generated, guard)

        reason = budget_reason or ("depth_limit_reached" if cutoff else "no_solution")
        return _build_failure_result("DLS", trace, expanded, generated, guard, reason)


def ids(
    problem: DeliverySearchProblem,
    max_depth: int = 60,
    max_expansions: int | None = None,
    memory_limit_kb: float | None = None,
) -> SearchResult:
    """Run Iterative Deepening Search up to ``max_depth`` with ``on_path`` pruning."""
    if max_depth < 0:
        raise ValueError(f"max_depth must be non-negative, got {max_depth}")

    trace = _CellTrace()
    with _MemoryGuard(max_expansions=max_expansions, memory_limit_kb=memory_limit_kb) as guard:
        total_expanded = 0
        total_generated = 0
        last_cutoff = False

        for limit in range(max_depth + 1):
            solution, cutoff, total_expanded, total_generated, budget_reason = _dls_pass(
                problem=problem,
                depth_limit=limit,
                guard=guard,
                trace=trace,
                nodes_expanded=total_expanded,
                nodes_generated=total_generated,
            )
            if solution is not None:
                return _build_success_result(
                    "IDS", problem, solution, trace, total_expanded, total_generated, guard
                )
            if budget_reason is not None:
                return _build_failure_result(
                    "IDS", trace, total_expanded, total_generated, guard, budget_reason
                )
            if not cutoff:
                return _build_failure_result(
                    "IDS", trace, total_expanded, total_generated, guard, "no_solution"
                )
            last_cutoff = cutoff

        reason = "max_depth_reached" if last_cutoff else "no_solution"
        return _build_failure_result("IDS", trace, total_expanded, total_generated, guard, reason)


UNINFORMED_ALGORITHMS: tuple[str, ...] = ("BFS", "UCS", "DLS", "IDS")


def solve_uninformed(
    algorithm: str,
    problem: DeliverySearchProblem,
    depth_limit: int = 25,
    max_depth: int = 60,
    max_expansions: int | None = None,
    memory_limit_kb: float | None = None,
) -> SearchResult:
    """Dispatch an uninformed planner name to its from-scratch implementation."""
    dispatch = {
        "BFS": lambda: bfs(problem, max_expansions=max_expansions, memory_limit_kb=memory_limit_kb),
        "UCS": lambda: ucs(problem, max_expansions=max_expansions, memory_limit_kb=memory_limit_kb),
        "DLS": lambda: dls(
            problem,
            depth_limit=depth_limit,
            max_expansions=max_expansions,
            memory_limit_kb=memory_limit_kb,
        ),
        "IDS": lambda: ids(
            problem,
            max_depth=max_depth,
            max_expansions=max_expansions,
            memory_limit_kb=memory_limit_kb,
        ),
    }
    runner = dispatch.get(algorithm)
    if runner is None:
        raise ValueError(f"Unsupported uninformed algorithm {algorithm!r}; expected one of {UNINFORMED_ALGORITHMS}.")
    return runner()

