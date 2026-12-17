"""11x11 reduced two-player zero-sum game model for Part C.

Encapsulates the bounded local tactical window around Dakiya (``MAX``) and
the rival Interceptor (``MIN``), fast cached BFS distance maps toward
undelivered stops, legal move generation, terminal/capture transitions, and a
deterministic baseline zero-sum state evaluator.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from world.cost_map import build_cost_map_vectorized
from world.instance import BLOCKED_CELL, Instance
from world.twists import CARDINAL_DIRECTIONS, jammer_step_cost

PlayerRole = Literal["agent", "rival"]

MAX_PLAYER: PlayerRole = "agent"
MIN_PLAYER: PlayerRole = "rival"

DEFAULT_WINDOW_SIZE: int = 11
DELIVERY_UTILITY: float = 10_000.0
CAPTURE_UTILITY: float = 10_000.0
_UNREACHABLE_DIST: int = 10_000


def manhattan_distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    """Return L1 grid distance between two ``(row, col)`` coordinates."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def chebyshev_distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    """Return L-infinity chessboard distance between two coordinates."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


@dataclass(frozen=True)
class ReducedWindow:
    """Inclusive ``11x11`` (or smaller on tiny grids) subgrid bounds."""

    row_min: int
    row_max: int
    col_min: int
    col_max: int

    @property
    def height(self) -> int:
        """Number of grid rows spanned by the tactical window."""
        return self.row_max - self.row_min + 1

    @property
    def width(self) -> int:
        """Number of grid columns spanned by the tactical window."""
        return self.col_max - self.col_min + 1

    def contains(self, pos: tuple[int, int]) -> bool:
        """Return True iff ``pos`` falls inside the inclusive bounds."""
        r, c = pos
        return self.row_min <= r <= self.row_max and self.col_min <= c <= self.col_max


def _bounded_axis_span(
    center: int,
    required_a: int,
    required_b: int,
    grid_size: int,
    window_size: int,
) -> tuple[int, int]:
    """Compute an inclusive axis span of up to ``window_size`` within ``grid_size``."""
    effective_len = min(window_size, grid_size)
    half = effective_len // 2
    lo = max(0, min(center - half, grid_size - effective_len))
    hi = lo + effective_len - 1

    if abs(required_a - required_b) <= effective_len - 1:
        pair_min = min(required_a, required_b)
        pair_max = max(required_a, required_b)
        if pair_min < lo:
            lo = pair_min
            hi = lo + effective_len - 1
        elif pair_max > hi:
            hi = pair_max
            lo = hi - effective_len + 1
    return lo, hi


def compute_tactical_window(
    agent_pos: tuple[int, int],
    rival_pos: tuple[int, int],
    grid_size: int,
    window_size: int = DEFAULT_WINDOW_SIZE,
) -> ReducedWindow:
    """Build an ``11x11`` bounding tactical window around Dakiya and Rival.

    When ``chebyshev_distance(agent_pos, rival_pos) <= window_size - 1``, both
    agents are guaranteed to fall inside the returned bounds.
    """
    mid_r = (agent_pos[0] + rival_pos[0]) // 2
    mid_c = (agent_pos[1] + rival_pos[1]) // 2
    row_min, row_max = _bounded_axis_span(mid_r, agent_pos[0], rival_pos[0], grid_size, window_size)
    col_min, col_max = _bounded_axis_span(mid_c, agent_pos[1], rival_pos[1], grid_size, window_size)
    return ReducedWindow(row_min=row_min, row_max=row_max, col_min=col_min, col_max=col_max)


def bfs_distance_map(instance: Instance, target: tuple[int, int]) -> np.ndarray:
    """Compute shortest obstacle-aware hop distances from every cell to ``target``."""
    n = instance.grid_size
    dist = np.full((n, n), _UNREACHABLE_DIST, dtype=np.int32)
    tr, tc = target
    if not (0 <= tr < n and 0 <= tc < n) or int(instance.grid[tr, tc]) == BLOCKED_CELL:
        return dist

    dist[tr, tc] = 0
    queue: deque[tuple[int, int]] = deque([(tr, tc)])
    grid = instance.grid
    while queue:
        r, c = queue.popleft()
        next_d = int(dist[r, c]) + 1
        for dr, dc in CARDINAL_DIRECTIONS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and int(grid[nr, nc]) != BLOCKED_CELL:
                if int(dist[nr, nc]) > next_d:
                    dist[nr, nc] = next_d
                    queue.append((nr, nc))
    return dist


def bfs_next_step(
    instance: Instance,
    start: tuple[int, int],
    goal: tuple[int, int],
    dist_map_to_goal: np.ndarray | None = None,
) -> tuple[int, int]:
    """Return the first deterministic cardinal move from ``start`` toward ``goal``."""
    if start == goal:
        return start
    dmap = dist_map_to_goal if dist_map_to_goal is not None else bfs_distance_map(instance, goal)
    n = instance.grid_size
    best_pos = start
    best_dist = int(dmap[start[0], start[1]]) if (0 <= start[0] < n and 0 <= start[1] < n) else _UNREACHABLE_DIST

    for dr, dc in CARDINAL_DIRECTIONS:
        nr, nc = start[0] + dr, start[1] + dc
        if instance.is_free((nr, nc)):
            cand_d = int(dmap[nr, nc])
            if cand_d < best_dist:
                best_dist = cand_d
                best_pos = (nr, nc)

    if best_pos != start:
        return best_pos

    # Fallback: pick free neighbor decreasing Manhattan distance to goal.
    best_manh = manhattan_distance(start, goal)
    for dr, dc in CARDINAL_DIRECTIONS:
        nr, nc = start[0] + dr, start[1] + dc
        if instance.is_free((nr, nc)):
            cand_manh = manhattan_distance((nr, nc), goal)
            if cand_manh < best_manh:
                best_manh = cand_manh
                best_pos = (nr, nc)
    return best_pos


@dataclass(frozen=True)
class ReducedGameState:
    """Zero-sum state inside the bounded ``11x11`` tactical arena."""

    agent_pos: tuple[int, int]
    rival_pos: tuple[int, int]
    delivered_mask: int
    turn: PlayerRole
    ply: int = 0
    budget_left: int = 0

    def active_pos(self) -> tuple[int, int]:
        """Return coordinate of the player whose turn it is to move."""
        return self.agent_pos if self.turn == MAX_PLAYER else self.rival_pos


@dataclass
class ReducedGameContext:
    """Immutable search helpers & precomputed stop distance maps for one tree search."""

    instance: Instance
    window: ReducedWindow
    cost_map: np.ndarray = field(init=False)
    stop_to_bit: dict[tuple[int, int], int] = field(init=False)
    all_stops_mask: int = field(init=False)
    stop_dist_maps: dict[tuple[int, int], np.ndarray] = field(init=False)

    def __post_init__(self) -> None:
        self.cost_map = build_cost_map_vectorized(self.instance)
        self.stop_to_bit = {stop: (1 << idx) for idx, stop in enumerate(self.instance.delivery_stops)}
        self.all_stops_mask = (1 << len(self.instance.delivery_stops)) - 1
        self.stop_dist_maps = {
            stop: bfs_distance_map(self.instance, stop)
            for stop in self.instance.delivery_stops
        }

    @classmethod
    def from_positions(
        cls,
        instance: Instance,
        agent_pos: tuple[int, int],
        rival_pos: tuple[int, int],
        window_size: int = DEFAULT_WINDOW_SIZE,
        cached_stop_maps: dict[tuple[int, int], np.ndarray] | None = None,
        cached_cost_map: np.ndarray | None = None,
    ) -> "ReducedGameContext":
        """Construct a tactical window context around ``(agent_pos, rival_pos)``."""
        window = compute_tactical_window(
            agent_pos=agent_pos,
            rival_pos=rival_pos,
            grid_size=instance.grid_size,
            window_size=window_size,
        )
        obj = cls.__new__(cls)
        obj.instance = instance
        obj.window = window
        obj.cost_map = cached_cost_map if cached_cost_map is not None else build_cost_map_vectorized(instance)
        obj.stop_to_bit = {stop: (1 << idx) for idx, stop in enumerate(instance.delivery_stops)}
        obj.all_stops_mask = (1 << len(instance.delivery_stops)) - 1
        obj.stop_dist_maps = (
            cached_stop_maps
            if cached_stop_maps is not None
            else {stop: bfs_distance_map(instance, stop) for stop in instance.delivery_stops}
        )
        return obj

    def toll_at(self, pos: tuple[int, int]) -> int:
        """Return integer toll fee at ``pos`` (0 if no toll gate)."""
        return int(self.instance.toll_gates.get(pos, 0))

    def next_target_stop(self, agent_pos: tuple[int, int], delivered_mask: int) -> tuple[int, int] | None:
        """Return the closest undelivered stop by BFS hop distance from ``agent_pos``."""
        best_stop: tuple[int, int] | None = None
        best_dist = _UNREACHABLE_DIST + 1
        ar, ac = agent_pos
        for stop, bit in self.stop_to_bit.items():
            if delivered_mask & bit:
                continue
            d = int(self.stop_dist_maps[stop][ar, ac])
            if d < best_dist:
                best_dist = d
                best_stop = stop
        return best_stop

    def remaining_target_distance(self, agent_pos: tuple[int, int], delivered_mask: int) -> int:
        """Return BFS distance to the closest undelivered stop (0 if all delivered)."""
        target = self.next_target_stop(agent_pos, delivered_mask)
        if target is None:
            return 0
        d = int(self.stop_dist_maps[target][agent_pos[0], agent_pos[1]])
        if d >= _UNREACHABLE_DIST:
            return manhattan_distance(agent_pos, target)
        return d

    def is_terminal(self, state: ReducedGameState) -> bool:
        """Check capture or complete parcel delivery terminal condition."""
        if state.agent_pos == state.rival_pos:
            return True
        if state.delivered_mask == self.all_stops_mask:
            return True
        return False

    def legal_moves(
        self,
        state: ReducedGameState,
        *,
        include_stay: bool = True,
    ) -> list[tuple[int, int]]:
        """Generate legal target cells within the bounded tactical window."""
        pos = state.active_pos()
        moves: list[tuple[int, int]] = []
        check_budget = state.turn == MAX_PLAYER and bool(self.instance.toll_gates)

        for dr, dc in CARDINAL_DIRECTIONS:
            nxt = (pos[0] + dr, pos[1] + dc)
            if not self.window.contains(nxt):
                continue
            if not self.instance.is_free(nxt):
                continue
            if check_budget and state.budget_left < self.toll_at(nxt):
                continue
            moves.append(nxt)

        if include_stay and self.window.contains(pos) and self.instance.is_free(pos):
            moves.append(pos)

        return moves

    def apply_move(self, state: ReducedGameState, target_pos: tuple[int, int]) -> ReducedGameState:
        """Apply a deterministic ply transition and alternate active player."""
        if state.turn == MAX_PLAYER:
            moved = target_pos != state.agent_pos
            toll = self.toll_at(target_pos) if (moved and self.instance.toll_gates) else 0
            new_budget = max(0, state.budget_left - toll) if self.instance.toll_gates else state.budget_left
            new_mask = state.delivered_mask | self.stop_to_bit.get(target_pos, 0)
            return ReducedGameState(
                agent_pos=target_pos,
                rival_pos=state.rival_pos,
                delivered_mask=new_mask,
                turn=MIN_PLAYER,
                ply=state.ply + 1,
                budget_left=new_budget,
            )

        return ReducedGameState(
            agent_pos=state.agent_pos,
            rival_pos=target_pos,
            delivered_mask=state.delivered_mask,
            turn=MAX_PLAYER,
            ply=state.ply + 1,
            budget_left=state.budget_left,
        )


def default_evaluate_state(state: ReducedGameState, context: ReducedGameContext) -> float:
    """Zero-sum state utility from Dakiya's (MAX) perspective.

    Captures exact terminal payoffs (+/-10,000 with faster-resolution ply
    tie-breakers) and non-terminal tactical tradeoffs across delivery progress,
    obstacle-aware distance to the next stop, Interceptor separation, corridor
    interception pressure, and local terrain/jammer exposure.
    """
    if state.agent_pos == state.rival_pos:
        return -CAPTURE_UTILITY + float(state.ply)
    if state.delivered_mask == context.all_stops_mask:
        return DELIVERY_UTILITY - float(state.ply)

    delivered_count = bin(state.delivered_mask).count("1")
    target = context.next_target_stop(state.agent_pos, state.delivered_mask)
    if target is None:
        agent_target_dist = 0
        rival_target_dist = 0
    else:
        dmap = context.stop_dist_maps[target]
        raw_ad = int(dmap[state.agent_pos[0], state.agent_pos[1]])
        raw_rd = int(dmap[state.rival_pos[0], state.rival_pos[1]])
        agent_target_dist = raw_ad if raw_ad < _UNREACHABLE_DIST else manhattan_distance(state.agent_pos, target)
        rival_target_dist = raw_rd if raw_rd < _UNREACHABLE_DIST else manhattan_distance(state.rival_pos, target)

    separation = min(manhattan_distance(state.agent_pos, state.rival_pos), 12)
    terrain_val = int(context.cost_map[state.agent_pos[0], state.agent_pos[1]])
    active_rival = state.rival_pos if context.instance.rival_jammer_radius > 0 else None
    jam_pen = jammer_step_cost(state.agent_pos, context.instance, rival_pos=active_rival)

    return (
        200.0 * float(delivered_count)
        - 8.0 * float(agent_target_dist)
        + 3.5 * float(separation)
        + 1.5 * float(rival_target_dist)
        - 1.0 * float(terrain_val + jam_pen)
    )
