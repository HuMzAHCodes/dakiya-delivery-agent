"""Shared instrumentation, wavefront tracing, and result builders for Part B search."""

import time
import tracemalloc

from search.problem import DeliverySearchProblem, DeliveryState, SearchResult

INF: int = 10**15
_MEM_CHECK_STRIDE: int = 64


class MemoryGuard:
    """Measure peak traced heap delta and enforce optional memory/expansion caps."""

    def __init__(
        self,
        max_expansions: int | None,
        memory_limit_kb: float | None,
        track_memory: bool = True,
    ) -> None:
        self.max_expansions = max_expansions
        self.memory_limit_kb = memory_limit_kb
        self._track_memory = track_memory or (memory_limit_kb is not None)
        self._was_tracing = False
        self._baseline_bytes = 0
        self._started_t = 0.0

    def __enter__(self) -> "MemoryGuard":
        if self._track_memory:
            self._was_tracing = tracemalloc.is_tracing()
            if self._was_tracing:
                current, _ = tracemalloc.get_traced_memory()
                self._baseline_bytes = current
                tracemalloc.reset_peak()
            else:
                tracemalloc.start()
                self._baseline_bytes = 0
        self._started_t = time.perf_counter()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        if self._track_memory and not self._was_tracing and tracemalloc.is_tracing():
            tracemalloc.stop()

    def elapsed_ms(self) -> float:
        """Elapsed wall-clock time in milliseconds."""
        return (time.perf_counter() - self._started_t) * 1000.0

    def peak_kb(self) -> float:
        """Peak heap memory allocated since search start in KiB."""
        if not tracemalloc.is_tracing():
            return 0.0
        _, peak = tracemalloc.get_traced_memory()
        return max(0.0, float(peak - self._baseline_bytes) / 1024.0)

    def check_budget(self, nodes_expanded: int) -> str | None:
        """Return a failure reason string if a node or memory budget is exceeded."""
        if self.max_expansions is not None and nodes_expanded >= self.max_expansions:
            return "node_budget_exceeded"
        if (
            self.memory_limit_kb is not None
            and (nodes_expanded % _MEM_CHECK_STRIDE == 0 or (nodes_expanded > 0 and self.memory_limit_kb < 64.0))
        ):
            if self.peak_kb() > self.memory_limit_kb:
                return "memory_limit_exceeded"
        return None


class CellTrace:
    """Track unique ``(row, col)`` cells in order of first expansion."""

    def __init__(self) -> None:
        self._seen: set[tuple[int, int]] = set()
        self.order: list[tuple[int, int]] = []

    def record(self, state: DeliveryState) -> None:
        """Record ``(state.row, state.col)`` on first visit."""
        cell = (state.row, state.col)
        if cell not in self._seen:
            self._seen.add(cell)
            self.order.append(cell)


def reconstruct_path(
    parent: dict[DeliveryState, DeliveryState | None],
    goal_state: DeliveryState,
) -> tuple[DeliveryState, ...]:
    """Walk parent pointers backward from ``goal_state`` to depot start."""
    states: list[DeliveryState] = []
    curr: DeliveryState | None = goal_state
    while curr is not None:
        states.append(curr)
        curr = parent[curr]
    states.reverse()
    return tuple(states)


def build_success_result(
    algorithm: str,
    problem: DeliverySearchProblem,
    states_path: tuple[DeliveryState, ...],
    trace: CellTrace,
    nodes_expanded: int,
    nodes_generated: int,
    guard: MemoryGuard,
) -> SearchResult:
    """Build a completed ``SearchResult`` from a goal trajectory."""
    cells_path = tuple((s.row, s.col) for s in states_path)
    total_cost = problem.path_cost(states_path)
    start_budget = states_path[0].budget_left
    budget_used = start_budget - states_path[-1].budget_left if start_budget > 0 else 0
    return SearchResult(
        algorithm=algorithm,
        success=True,
        path=cells_path,
        states_path=states_path,
        expanded_order=tuple(trace.order),
        total_cost=total_cost,
        path_length=max(0, len(cells_path) - 1),
        nodes_expanded=nodes_expanded,
        nodes_generated=nodes_generated,
        runtime_ms=guard.elapsed_ms(),
        peak_memory_kb=guard.peak_kb(),
        budget_used=budget_used,
        failure_reason=None,
    )


def build_failure_result(
    algorithm: str,
    trace: CellTrace,
    nodes_expanded: int,
    nodes_generated: int,
    guard: MemoryGuard,
    reason: str,
) -> SearchResult:
    """Build a failed ``SearchResult`` preserving partial expansion telemetry."""
    return SearchResult(
        algorithm=algorithm,
        success=False,
        path=(),
        states_path=(),
        expanded_order=tuple(trace.order),
        total_cost=0,
        path_length=0,
        nodes_expanded=nodes_expanded,
        nodes_generated=nodes_generated,
        runtime_ms=guard.elapsed_ms(),
        peak_memory_kb=guard.peak_kb(),
        budget_used=0,
        failure_reason=reason,
    )
