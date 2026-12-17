"""Seeded twist generators and feasibility verification for Dakiya (Part A / Twists).

Materializes all three twists deterministically from ``config.seed_for("twists")``:
1. ``toll_gates_budget``: Corridor-weighted toll gates (fee 1..3) with an exact
   multi-stop minimum-toll feasibility guarantee.
2. ``wind_drift``: Deterministic cardinal wind vector and drift probability.
3. ``jammer_zones`` (3rd custom twist): Fixed Signal Jammer Towers (radius 2) plus
   dynamic Interference radius (3) around the Interceptor, imposing +2 stabilization
   cost and 2x local slip probability (capped at 0.60).
"""

from collections import deque
from dataclasses import dataclass
import hashlib
import heapq
from typing import TYPE_CHECKING

import numpy as np

import config

if TYPE_CHECKING:
    from world.instance import Instance

CARDINAL_DIRECTIONS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass(frozen=True)
class TwistConfig:
    """Deterministic twist configuration materialized for a grid city."""

    toll_gates: dict[tuple[int, int], int]
    toll_budget: int
    wind_direction: tuple[int, int]
    wind_probability: float
    jammer_towers: tuple[tuple[int, int], ...]
    jammer_radius: int
    rival_jammer_radius: int
    jammer_shield_cost: int


def _subseed(base_seed: int, component: str) -> int:
    """Derive an independent 64-bit sub-seed per twist so toggles stay decoupled."""
    digest = hashlib.sha256(f"{base_seed}:{component}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _shortest_corridor_cells(
    grid: np.ndarray,
    start: tuple[int, int],
    delivery_stops: tuple[tuple[int, int], ...],
) -> list[tuple[int, int]]:
    """Collect traversable non-terminal cells along leg-by-leg BFS corridors."""
    size = int(grid.shape[0])
    excluded = {start, *delivery_stops}
    corridor: list[tuple[int, int]] = []
    seen_corridor: set[tuple[int, int]] = set()
    current = start

    for target in delivery_stops:
        queue: deque[tuple[int, int]] = deque([current])
        parent: dict[tuple[int, int], tuple[int, int] | None] = {current: None}
        found = False
        while queue:
            cell = queue.popleft()
            if cell == target:
                found = True
                break
            for dr, dc in CARDINAL_DIRECTIONS:
                nr, nc = cell[0] + dr, cell[1] + dc
                nxt = (nr, nc)
                if 0 <= nr < size and 0 <= nc < size and int(grid[nr, nc]) >= 0 and nxt not in parent:
                    parent[nxt] = cell
                    queue.append(nxt)
        if found:
            node: tuple[int, int] | None = target
            while node is not None:
                if node not in excluded and node not in seen_corridor:
                    seen_corridor.add(node)
                    corridor.append(node)
                node = parent[node]
            current = target

    return corridor


def minimum_toll_for_all_stops(
    grid: np.ndarray,
    start: tuple[int, int],
    delivery_stops: tuple[tuple[int, int], ...],
    toll_gates: dict[tuple[int, int], int],
) -> int | None:
    """Compute the exact minimum total toll required to visit all delivery stops.

    Runs from-scratch multi-stop Dijkstra over ``(row, col, delivered_mask)``
    where edge weights equal the toll fee charged upon entering ``(nr, nc)``.

    Returns:
        Minimum total toll across any valid tour, or ``None`` if unreachable.
    """
    stop_index = {stop: idx for idx, stop in enumerate(delivery_stops)}
    all_mask = (1 << len(delivery_stops)) - 1
    start_mask = 1 << stop_index[start] if start in stop_index else 0
    if start_mask == all_mask:
        return 0

    size = int(grid.shape[0])
    start_state = (start[0], start[1], start_mask)
    best_toll: dict[tuple[int, int, int], int] = {start_state: 0}
    pq: list[tuple[int, int, int, int]] = [(0, start[0], start[1], start_mask)]

    while pq:
        paid, r, c, mask = heapq.heappop(pq)
        state = (r, c, mask)
        if paid > best_toll.get(state, 10**12):
            continue
        if mask == all_mask:
            return paid

        for dr, dc in CARDINAL_DIRECTIONS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < size and 0 <= nc < size) or int(grid[nr, nc]) < 0:
                continue
            nxt = (nr, nc)
            nxt_mask = mask | (1 << stop_index[nxt]) if nxt in stop_index else mask
            nxt_paid = paid + int(toll_gates.get(nxt, 0))
            nxt_state = (nr, nc, nxt_mask)
            if nxt_paid < best_toll.get(nxt_state, 10**12):
                best_toll[nxt_state] = nxt_paid
                heapq.heappush(pq, (nxt_paid, nr, nc, nxt_mask))

    return None


def _place_toll_gates(
    grid: np.ndarray,
    start: tuple[int, int],
    delivery_stops: tuple[tuple[int, int], ...],
    rng: np.random.Generator,
) -> tuple[dict[tuple[int, int], int], int]:
    """Place corridor-weighted toll gates and verify budget feasibility."""
    size = int(grid.shape[0])
    excluded = {start, *delivery_stops}
    free_cells = [
        (r, c)
        for r in range(size)
        for c in range(size)
        if int(grid[r, c]) >= 0 and (r, c) not in excluded
    ]
    if not free_cells:
        return {}, 0

    target_count = min(20, max(1, len(free_cells) // 20))
    corridor_cells = _shortest_corridor_cells(grid, start, delivery_stops)

    chosen: list[tuple[int, int]] = []
    chosen_set: set[tuple[int, int]] = set()

    if corridor_cells:
        corridor_target = min(len(corridor_cells), max(1, int(round(target_count * 0.4))))
        indices = rng.choice(len(corridor_cells), size=corridor_target, replace=False)
        for idx in np.atleast_1d(indices):
            cell = corridor_cells[int(idx)]
            chosen.append(cell)
            chosen_set.add(cell)

    remaining = [cell for cell in free_cells if cell not in chosen_set]
    needed = target_count - len(chosen)
    if needed > 0 and remaining:
        pick_count = min(needed, len(remaining))
        indices = rng.choice(len(remaining), size=pick_count, replace=False)
        for idx in np.atleast_1d(indices):
            cell = remaining[int(idx)]
            chosen.append(cell)
            chosen_set.add(cell)

    toll_gates: dict[tuple[int, int], int] = {
        cell: int(rng.integers(1, 4)) for cell in sorted(chosen)
    }

    min_required = minimum_toll_for_all_stops(grid, start, delivery_stops, toll_gates)
    if min_required is None:
        raise ValueError("Cannot place toll gates: city has no valid tour visiting all delivery stops.")

    toll_budget = max(8, int(min_required) + 6)
    return toll_gates, toll_budget


def _place_jammer_towers(
    grid: np.ndarray,
    start: tuple[int, int],
    delivery_stops: tuple[tuple[int, int], ...],
    rng: np.random.Generator,
) -> tuple[tuple[int, int], ...]:
    """Place fixed Signal Jammer Towers spread away from start and delivery stops."""
    size = int(grid.shape[0])
    terminals = (start, *delivery_stops)
    free_cells = [
        (r, c)
        for r in range(size)
        for c in range(size)
        if int(grid[r, c]) >= 0 and (r, c) not in terminals
    ]
    if not free_cells:
        return ()

    # Prefer cells at least 2 tiles away from start/stops so terminals start clear.
    buffered = [
        (r, c)
        for (r, c) in free_cells
        if all((r - tr) ** 2 + (c - tc) ** 2 > 2 for tr, tc in terminals)
    ]
    pool = buffered if buffered else free_cells
    target_towers = min(4, max(1, len(free_cells) // 25))

    order = rng.permutation(len(pool))
    towers: list[tuple[int, int]] = []
    min_spacing_sq = 16  # 4 cells apart when grid size supports it

    for idx in order:
        cand = pool[int(idx)]
        if all((cand[0] - tr) ** 2 + (cand[1] - tc) ** 2 >= min_spacing_sq for tr, tc in towers):
            towers.append(cand)
            if len(towers) == target_towers:
                break

    if len(towers) < target_towers:
        existing = set(towers)
        for idx in order:
            cand = pool[int(idx)]
            if cand not in existing:
                towers.append(cand)
                existing.add(cand)
                if len(towers) == target_towers:
                    break

    return tuple(sorted(towers))


def generate_twists_for_grid(
    grid: np.ndarray,
    start: tuple[int, int],
    delivery_stops: tuple[tuple[int, int], ...],
    tolls_enabled: bool | None = None,
    wind_enabled: bool | None = None,
    third_twist_enabled: bool | None = None,
    seed: int | None = None,
) -> TwistConfig:
    """Materialize deterministic twists from grid geometry and toggle flags."""
    use_tolls = config.TOLLS_ENABLED if tolls_enabled is None else bool(tolls_enabled)
    use_wind = config.WIND_ENABLED if wind_enabled is None else bool(wind_enabled)
    use_jammers = config.THIRD_TWIST_ENABLED if third_twist_enabled is None else bool(third_twist_enabled)
    base_seed = config.seed_for("twists") if seed is None else int(seed)

    if use_tolls:
        toll_rng = np.random.default_rng(_subseed(base_seed, "tolls"))
        toll_gates, toll_budget = _place_toll_gates(grid, start, delivery_stops, toll_rng)
    else:
        toll_gates, toll_budget = {}, 0

    if use_wind:
        wind_rng = np.random.default_rng(_subseed(base_seed, "wind"))
        wind_idx = int(wind_rng.integers(0, len(CARDINAL_DIRECTIONS)))
        wind_direction = CARDINAL_DIRECTIONS[wind_idx]
        wind_probability = float(config.WIND_PROBABILITY)
    else:
        wind_direction = (0, 0)
        wind_probability = 0.0

    if use_jammers:
        jammer_rng = np.random.default_rng(_subseed(base_seed, "jammers"))
        jammer_towers = _place_jammer_towers(grid, start, delivery_stops, jammer_rng)
        jammer_radius = int(config.JAMMER_RADIUS)
        rival_jammer_radius = int(config.RIVAL_JAMMER_RADIUS)
        jammer_shield_cost = int(config.JAMMER_COST)
    else:
        jammer_towers = ()
        jammer_radius = 0
        rival_jammer_radius = 0
        jammer_shield_cost = 0

    return TwistConfig(
        toll_gates=toll_gates,
        toll_budget=toll_budget,
        wind_direction=wind_direction,
        wind_probability=wind_probability,
        jammer_towers=jammer_towers,
        jammer_radius=jammer_radius,
        rival_jammer_radius=rival_jammer_radius,
        jammer_shield_cost=jammer_shield_cost,
    )


def generate_twists(
    instance: "Instance",
    tolls_enabled: bool | None = None,
    wind_enabled: bool | None = None,
    third_twist_enabled: bool | None = None,
    seed: int | None = None,
) -> TwistConfig:
    """Materialize all three twists deterministically for an ``Instance``.

    Args:
        instance: City grid, start cell, and delivery stops.
        tolls_enabled: Override ``config.TOLLS_ENABLED`` when provided.
        wind_enabled: Override ``config.WIND_ENABLED`` when provided.
        third_twist_enabled: Override ``config.THIRD_TWIST_ENABLED`` when provided.
        seed: Optional seed override (defaults to ``config.seed_for("twists")``).

    Returns:
        A ``TwistConfig`` with verified feasible toll budget, wind parameters,
        and Signal Jammer Zone specs.
    """
    return generate_twists_for_grid(
        grid=instance.grid,
        start=instance.start,
        delivery_stops=instance.delivery_stops,
        tolls_enabled=tolls_enabled,
        wind_enabled=wind_enabled,
        third_twist_enabled=third_twist_enabled,
        seed=seed,
    )


def is_toll_budget_feasible(instance: "Instance") -> bool:
    """Return True if a valid all-stop tour exists within ``instance.toll_budget``."""
    min_required = minimum_toll_for_all_stops(
        instance.grid,
        instance.start,
        instance.delivery_stops,
        instance.toll_gates,
    )
    return min_required is not None and min_required <= instance.toll_budget


def is_in_jammer_zone(
    pos: tuple[int, int],
    jammer_towers: tuple[tuple[int, int], ...],
    rival_pos: tuple[int, int] | None = None,
    jammer_radius: int = config.JAMMER_RADIUS,
    rival_jammer_radius: int = config.RIVAL_JAMMER_RADIUS,
) -> bool:
    """Return True when ``pos`` lies within Euclidean radius of a tower or rival."""
    r, c = pos
    if jammer_radius > 0:
        r2 = jammer_radius * jammer_radius
        for tr, tc in jammer_towers:
            if (r - tr) ** 2 + (c - tc) ** 2 <= r2:
                return True
    if rival_pos is not None and rival_jammer_radius > 0:
        rr, rc = rival_pos
        if (r - rr) ** 2 + (c - rc) ** 2 <= rival_jammer_radius * rival_jammer_radius:
            return True
    return False


def effective_slip_probability(base_slip: float, in_jammer: bool) -> float:
    """Apply Signal Jammer interference multiplier (2x slip capped at 0.60)."""
    if not in_jammer:
        return float(base_slip)
    return float(min(config.JAMMER_MAX_SLIP, float(base_slip) * config.JAMMER_SLIP_MULTIPLIER))


def jammer_step_cost(
    pos: tuple[int, int],
    instance: "Instance",
    rival_pos: tuple[int, int] | None = None,
) -> int:
    """Return the extra Signal Jammer stabilization cost for stepping onto ``pos``."""
    if instance.jammer_shield_cost <= 0:
        return 0
    in_zone = is_in_jammer_zone(
        pos,
        instance.jammer_towers,
        rival_pos=rival_pos if instance.rival_jammer_radius > 0 else None,
        jammer_radius=instance.jammer_radius,
        rival_jammer_radius=instance.rival_jammer_radius,
    )
    return instance.jammer_shield_cost if in_zone else 0
