"""Single-search multi-stop state space formulation for Dakiya (Part B).

Models the full multi-parcel delivery task with active twists (toll gates
with budget and Signal Jammer stabilization cost) as one unified deterministic
search problem without any UI or external pathfinding library dependencies.
"""

from dataclasses import dataclass

import numpy as np

from world import Instance, build_cost_map_vectorized

CARDINAL_DIRECTIONS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
DIRECTION_NAMES: dict[tuple[int, int], str] = {
    (-1, 0): "N",
    (1, 0): "S",
    (0, -1): "W",
    (0, 1): "E",
}


@dataclass(frozen=True, slots=True)
class DeliveryState:
    """Immutable hashable search state for single-search multi-stop planning.

    Attributes:
        row: Current grid row index.
        col: Current grid column index.
        delivered_mask: Bitmask of delivery stops visited so far.
        budget_left: Remaining toll budget (>= 0).
    """

    row: int
    col: int
    delivered_mask: int
    budget_left: int


@dataclass(frozen=True)
class SearchResult:
    """Structured output returned by every Part B search algorithm.

    Attributes:
        algorithm: Planner identifier (e.g., ``"BFS"``, ``"UCS"``, ``"DLS"``, ``"IDS"``).
        success: True when a goal state with ``delivered_mask == all_stops_mask`` was reached.
        path: Sequence of ``(row, col)`` cells from depot start to final delivery cell.
        states_path: Full ``DeliveryState`` trajectory corresponding to ``path``.
        expanded_order: Distinct ``(row, col)`` cells in first-expanded order for wavefront UI.
        total_cost: Cumulative terrain + toll + static jammer path cost (0 on failure).
        path_length: Number of movement steps ``max(0, len(path) - 1)``.
        nodes_expanded: Total state expansions performed during search.
        nodes_generated: Total successor states generated (including start).
        runtime_ms: Wall-clock search duration in milliseconds.
        peak_memory_kb: Peak traced heap allocation during search in KiB.
        budget_used: Total toll units consumed along the returned route.
        failure_reason: Diagnostic reason when ``success`` is False, otherwise None.
    """

    algorithm: str
    success: bool
    path: tuple[tuple[int, int], ...]
    states_path: tuple[DeliveryState, ...]
    expanded_order: tuple[tuple[int, int], ...]
    total_cost: int
    path_length: int
    nodes_expanded: int
    nodes_generated: int
    runtime_ms: float
    peak_memory_kb: float
    budget_used: int
    failure_reason: str | None = None


class DeliverySearchProblem:
    """Twist-aware multi-stop deterministic search problem built from ``Instance``.

    Transition model on cardinal step ``(r, c) -> (nr, nc)``:
    - Cell ``(nr, nc)`` must be in bounds and traversable (non-blocked terrain).
    - If ``toll_gates`` contains ``(nr, nc)`` with fee ``f``, ``budget_left >= f`` is
      required and ``budget_left`` decreases by ``f``.
    - If ``(nr, nc)`` lies within static ``jammer_towers`` radius when enabled,
      ``jammer_shield_cost`` is added to the step cost.
    - Step cost equals ``terrain_cost(nr, nc) + toll_fee + jammer_cost``.
    """

    def __init__(
        self,
        instance: Instance,
        initial_state: DeliveryState | None = None,
    ) -> None:
        self.instance = instance
        self._custom_initial_state: DeliveryState | None = initial_state
        self.grid_size: int = instance.grid_size
        self.grid: np.ndarray = instance.grid
        self.cost_map: np.ndarray = build_cost_map_vectorized(instance)

        self.delivery_stops: tuple[tuple[int, int], ...] = instance.delivery_stops
        self.stop_to_bit: dict[tuple[int, int], int] = {
            stop: idx for idx, stop in enumerate(self.delivery_stops)
        }
        self.all_stops_mask: int = (1 << len(self.delivery_stops)) - 1
        self.initial_budget: int = int(instance.toll_budget) if instance.toll_gates else 0

        # Precompute static lookup grids for O(1) twist transitions in tight search loops.
        size = self.grid_size
        self._stop_mask_grid: np.ndarray = np.zeros((size, size), dtype=np.int64)
        for stop, idx in self.stop_to_bit.items():
            self._stop_mask_grid[stop[0], stop[1]] = 1 << idx

        self._toll_grid: np.ndarray = np.zeros((size, size), dtype=np.int64)
        for (tr, tc), fee in instance.toll_gates.items():
            if 0 <= tr < size and 0 <= tc < size:
                self._toll_grid[tr, tc] = int(fee)

        self._jammer_cost_grid: np.ndarray = np.zeros((size, size), dtype=np.int64)
        if instance.jammer_shield_cost > 0 and instance.jammer_radius > 0 and instance.jammer_towers:
            rows = np.arange(size, dtype=np.int64)[:, None]
            cols = np.arange(size, dtype=np.int64)[None, :]
            r2 = int(instance.jammer_radius) ** 2
            in_jammer = np.zeros((size, size), dtype=bool)
            for jr, jc in instance.jammer_towers:
                in_jammer |= ((rows - jr) ** 2 + (cols - jc) ** 2) <= r2
            self._jammer_cost_grid[in_jammer] = int(instance.jammer_shield_cost)

    @property
    def initial_state(self) -> DeliveryState:
        """Return the root search state (custom override or depot start cell)."""
        if self._custom_initial_state is not None:
            return self._custom_initial_state
        sr, sc = self.instance.start
        start_mask = int(self._stop_mask_grid[sr, sc])
        return DeliveryState(
            row=sr,
            col=sc,
            delivered_mask=start_mask,
            budget_left=self.initial_budget,
        )

    def is_goal(self, state: DeliveryState) -> bool:
        """Return True once every delivery stop bit in ``delivered_mask`` is set."""
        return state.delivered_mask == self.all_stops_mask

    def step_cost(self, state: DeliveryState, next_state: DeliveryState) -> int:
        """Return exact edge cost ``terrain + toll + jammer`` for stepping into ``next_state``."""
        del state
        nr, nc = next_state.row, next_state.col
        terrain = int(self.cost_map[nr, nc])
        toll = int(self._toll_grid[nr, nc])
        jammer = int(self._jammer_cost_grid[nr, nc])
        return terrain + toll + jammer

    def successors(self, state: DeliveryState) -> list[tuple[str, DeliveryState, int]]:
        """Generate legal ``(action, next_state, step_cost)`` transitions from ``state``."""
        r, c = state.row, state.col
        mask = state.delivered_mask
        budget = state.budget_left
        size = self.grid_size
        results: list[tuple[str, DeliveryState, int]] = []

        for dr, dc in CARDINAL_DIRECTIONS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < size and 0 <= nc < size):
                continue
            if int(self.grid[nr, nc]) < 0:
                continue

            toll_fee = int(self._toll_grid[nr, nc])
            if budget < toll_fee:
                continue

            terrain = int(self.cost_map[nr, nc])
            jammer = int(self._jammer_cost_grid[nr, nc])
            nxt_mask = mask | int(self._stop_mask_grid[nr, nc])
            nxt_state = DeliveryState(
                row=nr,
                col=nc,
                delivered_mask=nxt_mask,
                budget_left=budget - toll_fee,
            )
            results.append((DIRECTION_NAMES[(dr, dc)], nxt_state, terrain + toll_fee + jammer))

        return results

    def path_cost(self, states_path: tuple[DeliveryState, ...] | list[DeliveryState]) -> int:
        """Sum exact transition costs along an existing trajectory of states."""
        if len(states_path) <= 1:
            return 0
        total = 0
        for idx in range(len(states_path) - 1):
            total += self.step_cost(states_path[idx], states_path[idx + 1])
        return total
