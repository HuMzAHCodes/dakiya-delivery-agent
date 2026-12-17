"""Task 2 Fleet Scheduling CSP domain model, parcel generators, and 6-rule verifier."""

from collections import deque
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

import config
from search import cost, plan
from world import Instance, ProjectExtension, load_project_instance

Cell = tuple[int, int]

RULE_LABELS: dict[str, str] = {
    "a_time_window": "(a) Time Window [window_start, window_end]",
    "b_capability": "(b) Vehicle Capability Compatibility",
    "c_capacity": "(c) Per-Slot Vehicle Capacity (<= 7)",
    "d_travel_time": "(d) OEL Travel-Time Feasibility (search.cost <= budget)",
    "e_charging_bays": "(e) Depot Charging Bay Limit (<= 2 bays/slot)",
    "f_toll_budget": "(f) Twist: Toll-Gates Budget per Dispatch Wave",
}

DEFAULT_SLOT_COST_BUDGET: float = 400.0


@dataclass(frozen=True)
class ParcelTask:
    """Single parcel delivery task in the Fleet Scheduling CSP."""

    parcel_id: str
    destination: Cell
    parcel_class: str
    window_start: int
    window_end: int
    depot_cost: float
    estimated_toll: int


@dataclass(frozen=True)
class VehicleSpec:
    """Fleet vehicle specification and daily toll allowance."""

    vehicle_id: int
    name: str
    capabilities: tuple[str, ...]
    capacity: int
    toll_allowance: int


@dataclass(frozen=True)
class ConstraintViolation:
    """Structured violation emitted by ``FleetSchedulingProblem.verify_schedule``."""

    rule: str
    message: str
    parcel_id: str | None = None
    vehicle_id: int | None = None
    slot: int | None = None


@dataclass(frozen=True)
class ScheduleVerification:
    """Full audit of a candidate ``parcel_id -> (vehicle_id, slot)`` schedule."""

    is_valid: bool
    violations: tuple[ConstraintViolation, ...]
    counts_by_rule: dict[str, int]
    vehicle_slot_counts: dict[tuple[int, int], int]
    vehicle_toll_used: dict[int, int]
    slot_bays_used: dict[int, int]
    slot_route_costs: dict[tuple[int, int], float]


def _reachable_free_cells(instance: Instance) -> list[Cell]:
    """Return all grid cells reachable from ``instance.start`` (excluding depot)."""
    size = instance.grid_size
    start = instance.start
    visited = {start}
    queue: deque[Cell] = deque([start])
    cells: list[Cell] = []

    while queue:
        r, c = queue.popleft()
        if (r, c) != start:
            cells.append((r, c))
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            nxt = (nr, nc)
            if 0 <= nr < size and 0 <= nc < size and int(instance.grid[nr, nc]) >= 0 and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return cells


def _generate_stratified_parcels(
    count: int,
    dataset_tag: str,
    instance: Instance,
    ext: ProjectExtension,
) -> tuple[ParcelTask, ...]:
    """Generate deterministic stratified parcels with guaranteed slot/capability balance."""
    rng = np.random.default_rng(config.seed_for(f"project_csp_{dataset_tag}_{count}"))
    reachable = _reachable_free_cells(instance)
    if not reachable:
        raise RuntimeError("No reachable delivery cells found from depot.")

    # Stratified counts: ~15% fragile (V2 only), ~25% hazmat (V1/V2), ~60% standard.
    n_fragile = max(1, min(ext.horizon_slots * ext.vehicle_capacity - 1, round(count * 0.15)))
    n_hazmat = max(1, round(count * 0.25))
    n_standard = max(0, count - n_fragile - n_hazmat)
    classes = (["fragile"] * n_fragile) + (["hazmat"] * n_hazmat) + (["standard"] * n_standard)
    rng.shuffle(classes)

    # Constructive slot ledger so every slot has <= charging_bays*capacity total and <= capacity fragile.
    slot_total = [0] * ext.horizon_slots
    slot_fragile = [0] * ext.horizon_slots
    max_per_slot = ext.charging_bays * ext.vehicle_capacity
    width = max(1, ext.time_window_width_slots)

    # Pick destination cells with replacement only if count > len(reachable) (803 >> 139).
    replace_flag = count > len(reachable)
    chosen_indices = rng.choice(len(reachable), size=count, replace=replace_flag)

    cost_cache: dict[tuple[Cell, Cell], float] = {}
    parcels: list[ParcelTask] = []

    for idx in range(count):
        p_class = classes[idx]
        dest = reachable[int(chosen_indices[idx])]

        # Pick least-loaded feasible target slot first so 139/140 capacity stays satisfiable.
        candidate_slots = [
            s
            for s in range(ext.horizon_slots)
            if slot_total[s] < max_per_slot and (p_class != "fragile" or slot_fragile[s] < ext.vehicle_capacity)
        ]
        if not candidate_slots:
            candidate_slots = list(range(ext.horizon_slots))
        min_load = min(slot_total[s] for s in candidate_slots)
        best_slots = [s for s in candidate_slots if slot_total[s] == min_load]
        target_slot = int(best_slots[int(rng.integers(0, len(best_slots)))])

        slot_total[target_slot] += 1
        if p_class == "fragile":
            slot_fragile[target_slot] += 1

        # Build 2-slot window containing target_slot.
        if target_slot == ext.horizon_slots - 1:
            w_start = max(0, target_slot - (width - 1))
        else:
            offset = int(rng.integers(0, width))
            w_start = max(0, min(ext.horizon_slots - width, target_slot - offset))
        w_end = min(ext.horizon_slots - 1, w_start + width - 1)

        res = plan(instance.start, dest, instance=instance)
        depot_cost = float(res.total_cost) if res.success else cost(instance.start, dest, instance=instance, cache=cost_cache)
        est_toll = int(res.budget_used) if res.success else 0

        parcels.append(
            ParcelTask(
                parcel_id=f"P{idx:03d}",
                destination=dest,
                parcel_class=p_class,
                window_start=w_start,
                window_end=w_end,
                depot_cost=depot_cost,
                estimated_toll=est_toll,
            )
        )

    return tuple(parcels)


def generate_daily_parcels(
    instance: Instance | None = None,
    ext: ProjectExtension | None = None,
) -> tuple[ParcelTask, ...]:
    """Generate the deterministic 35-parcel daily workload."""
    base_inst, proj_ext = (instance, ext) if (instance is not None and ext is not None) else load_project_instance()
    return _generate_stratified_parcels(proj_ext.parcels_per_day, "daily", base_inst, proj_ext)


def generate_stress_test_parcels(
    instance: Instance | None = None,
    ext: ProjectExtension | None = None,
) -> tuple[ParcelTask, ...]:
    """Generate the deterministic 139-parcel stress-test workload."""
    base_inst, proj_ext = (instance, ext) if (instance is not None and ext is not None) else load_project_instance()
    return _generate_stratified_parcels(proj_ext.stress_test_parcels, "stress", base_inst, proj_ext)


class FleetSchedulingProblem:
    """Formal 6-constraint CSP model for Task 2 multi-vehicle parcel scheduling."""

    def __init__(
        self,
        instance: Instance,
        extension: ProjectExtension,
        parcels: Sequence[ParcelTask],
        *,
        slot_cost_budget: float = DEFAULT_SLOT_COST_BUDGET,
        blocked_vehicles: set[int] | None = None,
        slot_bay_overrides: Mapping[int, int] | None = None,
    ) -> None:
        self.instance = instance
        self.extension = extension
        self.parcels: tuple[ParcelTask, ...] = tuple(parcels)
        self.parcel_by_id: dict[str, ParcelTask] = {p.parcel_id: p for p in self.parcels}
        self.slot_cost_budget = float(slot_cost_budget)
        self.blocked_vehicles: set[int] = set(blocked_vehicles or ())
        self.slot_bay_overrides: dict[int, int] = dict(slot_bay_overrides or {})
        self.cost_cache: dict[tuple[Cell, Cell], float] = {}

        toll_allowance = int(instance.toll_budget) if instance.toll_gates else 999
        self.vehicles: tuple[VehicleSpec, ...] = tuple(
            VehicleSpec(
                vehicle_id=v_id,
                name=f"V{v_id}",
                capabilities=extension.vehicle_capabilities[v_id],
                capacity=extension.vehicle_capacity,
                toll_allowance=toll_allowance,
            )
            for v_id in range(extension.fleet_size)
        )

    def active_charging_bays(self, slot: int) -> int:
        """Return available depot charging bays in ``slot``."""
        if slot in self.slot_bay_overrides:
            return max(0, int(self.slot_bay_overrides[slot]))
        return int(self.extension.charging_bays)

    def unary_domain(self, parcel: ParcelTask) -> list[tuple[int, int]]:
        """Return all ``(vehicle_id, slot)`` pairs satisfying unary rules (a) and (b)."""
        domain: list[tuple[int, int]] = []
        for v in self.vehicles:
            if v.vehicle_id in self.blocked_vehicles:
                continue
            if parcel.parcel_class not in v.capabilities:
                continue
            for slot in range(parcel.window_start, parcel.window_end + 1):
                if 0 <= slot < self.extension.horizon_slots:
                    domain.append((v.vehicle_id, slot))
        return domain

    def estimate_wave_route_cost(self, stops: Sequence[Cell]) -> float:
        """Estimate nearest-neighbor round-trip OEL ``search.cost`` from depot."""
        if not stops:
            return 0.0
        depot = self.instance.start
        remaining = list(dict.fromkeys(stops))
        cur = depot
        total = 0.0
        while remaining:
            nxt = min(
                remaining,
                key=lambda s: cost(cur, s, instance=self.instance, cache=self.cost_cache),
            )
            leg = cost(cur, nxt, instance=self.instance, cache=self.cost_cache)
            if not np.isfinite(leg):
                return float("inf")
            total += leg
            cur = nxt
            remaining.remove(nxt)
        ret = cost(cur, depot, instance=self.instance, cache=self.cost_cache)
        if not np.isfinite(ret):
            return float("inf")
        return total + ret

    def verify_schedule(
        self,
        assignment: Mapping[str, tuple[int, int]],
    ) -> ScheduleVerification:
        """Audit all 6 CSP constraints (a)–(f) on a ``parcel_id -> (vehicle_id, slot)`` map."""
        violations: list[ConstraintViolation] = []
        counts_by_rule: dict[str, int] = {rule: 0 for rule in RULE_LABELS}

        def _add(rule: str, msg: str, *, parcel_id: str | None = None, vehicle_id: int | None = None, slot: int | None = None) -> None:
            counts_by_rule[rule] += 1
            violations.append(
                ConstraintViolation(
                    rule=rule,
                    message=msg,
                    parcel_id=parcel_id,
                    vehicle_id=vehicle_id,
                    slot=slot,
                )
            )

        wave_parcels: dict[tuple[int, int], list[ParcelTask]] = {}
        slot_vehicles: dict[int, set[int]] = {}
        vehicle_toll_used: dict[int, int] = {v.vehicle_id: 0 for v in self.vehicles}

        for parcel in self.parcels:
            if parcel.parcel_id not in assignment:
                _add(
                    "a_time_window",
                    f"Parcel {parcel.parcel_id} is unassigned.",
                    parcel_id=parcel.parcel_id,
                )
                continue

            v_id, slot = assignment[parcel.parcel_id]
            # (a) Time window
            if not (parcel.window_start <= slot <= parcel.window_end and 0 <= slot < self.extension.horizon_slots):
                _add(
                    "a_time_window",
                    f"{parcel.parcel_id} assigned to slot {slot} outside [{parcel.window_start}, {parcel.window_end}].",
                    parcel_id=parcel.parcel_id,
                    vehicle_id=v_id,
                    slot=slot,
                )

            # (b) Vehicle capability
            if not (0 <= v_id < len(self.vehicles)) or v_id in self.blocked_vehicles:
                _add(
                    "b_capability",
                    f"{parcel.parcel_id} assigned to unavailable vehicle V{v_id}.",
                    parcel_id=parcel.parcel_id,
                    vehicle_id=v_id,
                    slot=slot,
                )
            else:
                veh = self.vehicles[v_id]
                if parcel.parcel_class not in veh.capabilities:
                    _add(
                        "b_capability",
                        f"{parcel.parcel_id} ({parcel.parcel_class}) incompatible with V{v_id} {veh.capabilities}.",
                        parcel_id=parcel.parcel_id,
                        vehicle_id=v_id,
                        slot=slot,
                    )
                vehicle_toll_used[v_id] += parcel.estimated_toll

            wave_parcels.setdefault((v_id, slot), []).append(parcel)
            slot_vehicles.setdefault(slot, set()).add(v_id)

        # (c) Per-slot vehicle capacity & (d) OEL travel-time feasibility
        vehicle_slot_counts: dict[tuple[int, int], int] = {}
        slot_route_costs: dict[tuple[int, int], float] = {}
        for (v_id, slot), group in sorted(wave_parcels.items()):
            vehicle_slot_counts[(v_id, slot)] = len(group)
            cap = self.vehicles[v_id].capacity if 0 <= v_id < len(self.vehicles) else self.extension.vehicle_capacity
            if len(group) > cap:
                _add(
                    "c_capacity",
                    f"V{v_id} in slot {slot} has {len(group)} parcels > capacity {cap}.",
                    vehicle_id=v_id,
                    slot=slot,
                )

            wave_cost = self.estimate_wave_route_cost([p.destination for p in group])
            slot_route_costs[(v_id, slot)] = wave_cost
            if not np.isfinite(wave_cost) or wave_cost > self.slot_cost_budget:
                _add(
                    "d_travel_time",
                    f"V{v_id} slot {slot} route cost {wave_cost:.1f} exceeds budget {self.slot_cost_budget:.1f}.",
                    vehicle_id=v_id,
                    slot=slot,
                )

            # (f) Twist rule: per-wave toll_gates_budget allowance
            wave_toll = sum(p.estimated_toll for p in group)
            toll_cap = self.vehicles[v_id].toll_allowance if 0 <= v_id < len(self.vehicles) else int(self.instance.toll_budget)
            if wave_toll > toll_cap:
                _add(
                    "f_toll_budget",
                    f"V{v_id} slot {slot} toll {wave_toll} exceeds wave allowance {toll_cap}.",
                    vehicle_id=v_id,
                    slot=slot,
                )

        # (e) Depot charging bay limit
        slot_bays_used: dict[int, int] = {}
        for slot, active_vs in sorted(slot_vehicles.items()):
            bays_used = len(active_vs)
            slot_bays_used[slot] = bays_used
            bay_cap = self.active_charging_bays(slot)
            if bays_used > bay_cap:
                _add(
                    "e_charging_bays",
                    f"Slot {slot} dispatches {bays_used} vehicles > {bay_cap} charging bays.",
                    slot=slot,
                )

        return ScheduleVerification(
            is_valid=len(violations) == 0,
            violations=tuple(violations),
            counts_by_rule=counts_by_rule,
            vehicle_slot_counts=vehicle_slot_counts,
            vehicle_toll_used=vehicle_toll_used,
            slot_bays_used=slot_bays_used,
            slot_route_costs=slot_route_costs,
        )
