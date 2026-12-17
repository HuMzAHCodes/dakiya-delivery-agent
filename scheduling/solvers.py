"""From-scratch Task 2 CSP solvers: Backtracking (MRV+FC) and Min-Conflicts."""

from dataclasses import dataclass
import time
from typing import Mapping

import numpy as np

from scheduling.csp_model import (
    FleetSchedulingProblem,
    ParcelTask,
    ScheduleVerification,
)
from search import SearchResult, plan

Assignment = dict[str, tuple[int, int]]


@dataclass(frozen=True)
class CSPSolveResult:
    """Structured result from a Task 2 CSP solver."""

    algorithm: str
    schedule: Assignment
    solved: bool
    assignments_tried: int
    backtracks: int
    runtime_ms: float
    verification: ScheduleVerification
    timed_out: bool = False


def _parcel_specificity(parcel: ParcelTask, v_id: int, problem: FleetSchedulingProblem) -> int:
    """Prefer saving V2 (fragile-capable) for fragile parcels and V0 for standard."""
    return len(problem.vehicles[v_id].capabilities)


def _cached_wave_cost(
    problem: FleetSchedulingProblem,
    stops: list[tuple[int, int]],
    wave_memo: dict[tuple[tuple[int, int], ...], float],
) -> float:
    """Memoize ``estimate_wave_route_cost`` by sorted unique stop tuple."""
    if not stops:
        return 0.0
    key = tuple(sorted(set(stops)))
    if key in wave_memo:
        return wave_memo[key]
    # Fast upper-bound short-circuit: sum of 2*depot_cost <= budget guarantees feasibility
    val = problem.estimate_wave_route_cost(list(key))
    wave_memo[key] = val
    return val


def solve_backtracking_mrv_fc(
    problem: FleetSchedulingProblem,
    *,
    max_steps: int = 50_000,
    time_limit_s: float = 10.0,
) -> CSPSolveResult:
    """Solve ``FleetSchedulingProblem`` using from-scratch Backtracking with MRV + Forward Checking."""
    t0 = time.perf_counter()
    parcels = problem.parcels
    if not parcels:
        ver = problem.verify_schedule({})
        return CSPSolveResult("MRV+FC", {}, ver.is_valid, 0, 0, 0.0, ver, False)

    domains: dict[str, list[tuple[int, int]]] = {
        p.parcel_id: problem.unary_domain(p) for p in parcels
    }
    if any(len(d) == 0 for d in domains.values()):
        ver = problem.verify_schedule({})
        return CSPSolveResult("MRV+FC", {}, False, 0, 0, (time.perf_counter() - t0) * 1000.0, ver, False)

    degree: dict[str, int] = {}
    for p in parcels:
        deg = 0
        for q in parcels:
            if q.parcel_id != p.parcel_id and not (p.window_end < q.window_start or q.window_end < p.window_start):
                deg += 1
        degree[p.parcel_id] = deg

    assignment: Assignment = {}
    wave_parcels: dict[tuple[int, int], list[ParcelTask]] = {}
    wave_toll: dict[tuple[int, int], int] = {}
    slot_veh_counts: dict[int, dict[int, int]] = {s: {} for s in range(problem.extension.horizon_slots)}
    wave_memo: dict[tuple[tuple[int, int], ...], float] = {}

    assignments_tried = 0
    backtracks = 0
    timed_out = False
    best_partial: Assignment = {}
    unassigned: set[str] = {p.parcel_id for p in parcels}

    def _is_locally_consistent(parcel: ParcelTask, v_id: int, slot: int) -> bool:
        veh = problem.vehicles[v_id]
        wave = wave_parcels.get((v_id, slot), [])
        if len(wave) >= veh.capacity:
            return False
        active_vs = slot_veh_counts[slot]
        if v_id not in active_vs and len(active_vs) >= problem.active_charging_bays(slot):
            return False
        if wave_toll.get((v_id, slot), 0) + parcel.estimated_toll > veh.toll_allowance:
            return False
        # Admissible fast bound: if sum of round-trip depot costs <= budget, route cost <= budget.
        round_trip_bound = 2.0 * (sum(p.depot_cost for p in wave) + parcel.depot_cost)
        if round_trip_bound > problem.slot_cost_budget:
            stops = [p.destination for p in wave] + [parcel.destination]
            if _cached_wave_cost(problem, stops, wave_memo) > problem.slot_cost_budget:
                return False
        return True

    def _forward_check(
        cur_domains: dict[str, list[tuple[int, int]]],
        assigned_v: int,
        assigned_s: int,
    ) -> dict[str, list[tuple[int, int]]] | None:
        veh_cap = problem.vehicles[assigned_v].capacity
        wave_full = len(wave_parcels.get((assigned_v, assigned_s), [])) >= veh_cap
        bays_full = len(slot_veh_counts[assigned_s]) >= problem.active_charging_bays(assigned_s)
        active_in_slot = slot_veh_counts[assigned_s]

        next_domains: dict[str, list[tuple[int, int]]] = {}
        for uid in unassigned:
            filtered: list[tuple[int, int]] = []
            for v_id, s in cur_domains[uid]:
                if s == assigned_s:
                    if wave_full and v_id == assigned_v:
                        continue
                    if bays_full and v_id not in active_in_slot:
                        continue
                filtered.append((v_id, s))
            if not filtered:
                return None
            next_domains[uid] = filtered
        return next_domains

    def _select_mrv(cur_domains: dict[str, list[tuple[int, int]]]) -> str:
        return min(
            unassigned,
            key=lambda pid: (len(cur_domains[pid]), -degree[pid], pid),
        )

    def _order_values(parcel: ParcelTask, vals: list[tuple[int, int]]) -> list[tuple[int, int]]:
        def _score(vs: tuple[int, int]) -> tuple[int, int, int]:
            v_id, s = vs
            already_active = 0 if v_id in slot_veh_counts[s] else 1
            spec = _parcel_specificity(parcel, v_id, problem)
            load = len(wave_parcels.get((v_id, s), []))
            return (already_active, spec, load)

        return sorted(vals, key=_score)

    def _backtrack(cur_domains: dict[str, list[tuple[int, int]]]) -> bool:
        nonlocal assignments_tried, backtracks, timed_out, best_partial
        if not unassigned:
            return True
        if assignments_tried >= max_steps or (time.perf_counter() - t0) >= time_limit_s:
            timed_out = True
            return False

        pid = _select_mrv(cur_domains)
        parcel = problem.parcel_by_id[pid]
        for v_id, slot in _order_values(parcel, cur_domains[pid]):
            if assignments_tried >= max_steps or (time.perf_counter() - t0) >= time_limit_s:
                timed_out = True
                return False
            if not _is_locally_consistent(parcel, v_id, slot):
                continue

            assignments_tried += 1
            assignment[pid] = (v_id, slot)
            unassigned.remove(pid)
            wave_parcels.setdefault((v_id, slot), []).append(parcel)
            wave_toll[(v_id, slot)] = wave_toll.get((v_id, slot), 0) + parcel.estimated_toll
            slot_veh_counts[slot][v_id] = slot_veh_counts[slot].get(v_id, 0) + 1

            if len(assignment) > len(best_partial):
                best_partial = dict(assignment)

            next_domains = _forward_check(cur_domains, v_id, slot)
            if next_domains is not None and _backtrack(next_domains):
                return True

            unassigned.add(pid)
            del assignment[pid]
            wave_parcels[(v_id, slot)].pop()
            if not wave_parcels[(v_id, slot)]:
                del wave_parcels[(v_id, slot)]
            wave_toll[(v_id, slot)] -= parcel.estimated_toll
            slot_veh_counts[slot][v_id] -= 1
            if slot_veh_counts[slot][v_id] == 0:
                del slot_veh_counts[slot][v_id]
            backtracks += 1
            if timed_out:
                return False

        return False

    solved_bt = _backtrack(domains)
    final_schedule = dict(assignment) if solved_bt else dict(best_partial)
    ver = problem.verify_schedule(final_schedule)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CSPSolveResult(
        algorithm="MRV+FC",
        schedule=final_schedule,
        solved=bool(solved_bt and ver.is_valid),
        assignments_tried=assignments_tried,
        backtracks=backtracks,
        runtime_ms=elapsed_ms,
        verification=ver,
        timed_out=timed_out and not (solved_bt and ver.is_valid),
    )


def solve_min_conflicts(
    problem: FleetSchedulingProblem,
    *,
    max_steps: int = 4_000,
    seed: int = 42,
) -> CSPSolveResult:
    """Solve ``FleetSchedulingProblem`` using from-scratch Min-Conflicts local search."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    parcels = problem.parcels
    if not parcels:
        ver = problem.verify_schedule({})
        return CSPSolveResult("Min-Conflicts", {}, ver.is_valid, 0, 0, 0.0, ver, False)

    domains: dict[str, list[tuple[int, int]]] = {
        p.parcel_id: problem.unary_domain(p) for p in parcels
    }
    if any(len(d) == 0 for d in domains.values()):
        ver = problem.verify_schedule({})
        return CSPSolveResult("Min-Conflicts", {}, False, 0, 0, (time.perf_counter() - t0) * 1000.0, ver, False)

    wave_parcels: dict[tuple[int, int], list[ParcelTask]] = {}
    wave_toll: dict[tuple[int, int], int] = {}
    slot_veh_counts: dict[int, dict[int, int]] = {s: {} for s in range(problem.extension.horizon_slots)}
    wave_memo: dict[tuple[tuple[int, int], ...], float] = {}
    schedule: Assignment = {}

    def _add(pid: str, v_id: int, slot: int) -> None:
        p = problem.parcel_by_id[pid]
        schedule[pid] = (v_id, slot)
        wave_parcels.setdefault((v_id, slot), []).append(p)
        wave_toll[(v_id, slot)] = wave_toll.get((v_id, slot), 0) + p.estimated_toll
        slot_veh_counts[slot][v_id] = slot_veh_counts[slot].get(v_id, 0) + 1

    def _remove(pid: str) -> tuple[int, int]:
        v_id, slot = schedule[pid]
        p = problem.parcel_by_id[pid]
        wave_parcels[(v_id, slot)].remove(p)
        if not wave_parcels[(v_id, slot)]:
            del wave_parcels[(v_id, slot)]
        wave_toll[(v_id, slot)] -= p.estimated_toll
        slot_veh_counts[slot][v_id] -= 1
        if slot_veh_counts[slot][v_id] == 0:
            del slot_veh_counts[slot][v_id]
        return v_id, slot

    def _delta_conflicts(pid: str, v_id: int, slot: int, *, check_travel: bool = True) -> tuple[int, int, int]:
        p = problem.parcel_by_id[pid]
        veh = problem.vehicles[v_id]
        wave = wave_parcels.get((v_id, slot), [])
        cur_load = len(wave)
        cap_excess = max(0, (cur_load + 1) - veh.capacity)

        active_vs = slot_veh_counts[slot]
        new_bay = 0 if v_id in active_vs else 1
        bay_excess = max(0, (len(active_vs) + new_bay) - problem.active_charging_bays(slot))

        cur_toll = wave_toll.get((v_id, slot), 0) + p.estimated_toll
        toll_excess = max(0, cur_toll - veh.toll_allowance)

        travel_excess = 0
        if check_travel and cap_excess == 0 and bay_excess == 0 and toll_excess == 0 and wave:
            rt_bound = 2.0 * (sum(x.depot_cost for x in wave) + p.depot_cost)
            if rt_bound > problem.slot_cost_budget:
                cost_val = _cached_wave_cost(
                    problem,
                    [x.destination for x in wave] + [p.destination],
                    wave_memo,
                )
                if cost_val > problem.slot_cost_budget:
                    travel_excess = 1

        penalty = bay_excess * 100 + cap_excess * 50 + toll_excess * 20 + travel_excess * 20
        return (penalty, new_bay, _parcel_specificity(p, v_id, problem))

    def _wave_pen(v_id: int, slot: int) -> int:
        group = wave_parcels.get((v_id, slot), [])
        if not group:
            return 0
        veh = problem.vehicles[v_id]
        cap_ex = max(0, len(group) - veh.capacity)
        toll_ex = max(0, wave_toll.get((v_id, slot), 0) - veh.toll_allowance)
        return cap_ex * 50 + toll_ex * 20

    def _slot_bay_pen(slot: int) -> int:
        bay_ex = max(0, len(slot_veh_counts[slot]) - problem.active_charging_bays(slot))
        return bay_ex * 100

    def _run_warm_start(order_seed: int) -> None:
        wave_parcels.clear()
        wave_toll.clear()
        for s in slot_veh_counts:
            slot_veh_counts[s].clear()
        schedule.clear()
        local_rng = np.random.default_rng(order_seed)
        tie_noise = {p.parcel_id: float(local_rng.random()) for p in parcels}
        ordered_init = sorted(
            parcels,
            key=lambda p: (len(domains[p.parcel_id]), -p.estimated_toll, tie_noise[p.parcel_id]),
        )
        nonlocal assignments_tried
        for p in ordered_init:
            dom = domains[p.parcel_id]
            best_val = min(
                dom,
                key=lambda vs: (
                    _delta_conflicts(p.parcel_id, vs[0], vs[1], check_travel=False),
                    wave_toll.get(vs, 0) + p.estimated_toll,
                    len(wave_parcels.get(vs, [])),
                ),
            )
            _add(p.parcel_id, best_val[0], best_val[1])
            assignments_tried += 1

    assignments_tried = 0
    _run_warm_start(seed)

    def _total_penalty_and_conflicted(*, check_travel: bool = False) -> tuple[int, list[str]]:
        total_pen = 0
        bad_waves: set[tuple[int, int]] = set()
        for (v_id, slot), group in wave_parcels.items():
            veh = problem.vehicles[v_id]
            cap_ex = max(0, len(group) - veh.capacity)
            toll_ex = max(0, wave_toll.get((v_id, slot), 0) - veh.toll_allowance)
            trav_ex = 0
            if check_travel and cap_ex == 0 and toll_ex == 0:
                rt_bound = 2.0 * sum(x.depot_cost for x in group)
                if rt_bound > problem.slot_cost_budget:
                    if _cached_wave_cost(problem, [x.destination for x in group], wave_memo) > problem.slot_cost_budget:
                        trav_ex = 1
            if cap_ex > 0 or toll_ex > 0 or trav_ex > 0:
                bad_waves.add((v_id, slot))
                total_pen += cap_ex * 50 + toll_ex * 20 + trav_ex * 20

        bad_slots: set[int] = set()
        for slot, vs in slot_veh_counts.items():
            bay_ex = max(0, len(vs) - problem.active_charging_bays(slot))
            if bay_ex > 0:
                bad_slots.add(slot)
                total_pen += bay_ex * 100

        conflicted = [
            pid for pid, (v_id, slot) in schedule.items()
            if (v_id, slot) in bad_waves or slot in bad_slots
        ]
        return total_pen, conflicted

    best_schedule = dict(schedule)
    best_pen, _ = _total_penalty_and_conflicted(check_travel=True)
    stagnant_steps = 0
    restart_idx = 0

    for _step in range(max_steps):
        cur_pen, conflicted = _total_penalty_and_conflicted(check_travel=(best_pen == 0 or _step % 100 == 0))
        if cur_pen == 0:
            full_pen, conflicted = _total_penalty_and_conflicted(check_travel=True)
            if full_pen == 0:
                best_schedule = dict(schedule)
                best_pen = 0
                break
            cur_pen = full_pen

        if stagnant_steps >= 100:
            restart_idx += 1
            _run_warm_start(seed + restart_idx * 17)
            stagnant_steps = 0
            r_pen, _ = _total_penalty_and_conflicted(check_travel=False)
            if r_pen < best_pen:
                best_pen = r_pen
                best_schedule = dict(schedule)
            continue

        pid = conflicted[int(rng.integers(0, len(conflicted)))]
        dom = domains[pid]
        old_v, old_s = _remove(pid)

        if rng.random() < 0.12:
            chosen = dom[int(rng.integers(0, len(dom)))]
        else:
            scored = [
                (_delta_conflicts(pid, v, s, check_travel=False), len(wave_parcels.get((v, s), [])), v, s)
                for v, s in dom
            ]
            min_key = min((item[0], item[1]) for item in scored)
            ties = [(v, s) for sc, ld, v, s in scored if (sc, ld) == min_key]
            chosen = ties[int(rng.integers(0, len(ties)))]

        _add(pid, chosen[0], chosen[1])
        assignments_tried += 1

        new_pen, _ = _total_penalty_and_conflicted(check_travel=False)
        if new_pen < best_pen:
            best_pen = new_pen
            best_schedule = dict(schedule)
            stagnant_steps = 0
        else:
            stagnant_steps += 1
            if chosen == (old_v, old_s) or new_pen >= cur_pen:
                # O(1) directed 2-parcel swap with a parcel in another wave
                cur_v, cur_s = schedule[pid]
                best_swap_pid: str | None = None
                best_swap_delta = 0
                candidates = [
                    q.parcel_id
                    for q in parcels
                    if q.parcel_id != pid
                    and schedule[q.parcel_id] != (cur_v, cur_s)
                    and schedule[q.parcel_id] in domains[pid]
                    and (cur_v, cur_s) in domains[q.parcel_id]
                ]
                if candidates:
                    sample_size = min(35, len(candidates))
                    chosen_idx = rng.choice(len(candidates), size=sample_size, replace=False)
                    for c_idx in chosen_idx:
                        other_pid = candidates[int(c_idx)]
                        ov, os_slot = schedule[other_pid]
                        before_local = _wave_pen(cur_v, cur_s) + _wave_pen(ov, os_slot) + _slot_bay_pen(cur_s) + _slot_bay_pen(os_slot)
                        _remove(pid)
                        _remove(other_pid)
                        _add(pid, ov, os_slot)
                        _add(other_pid, cur_v, cur_s)
                        assignments_tried += 2
                        after_local = _wave_pen(cur_v, cur_s) + _wave_pen(ov, os_slot) + _slot_bay_pen(cur_s) + _slot_bay_pen(os_slot)
                        delta = after_local - before_local
                        if delta < best_swap_delta:
                            best_swap_delta = delta
                            best_swap_pid = other_pid
                        _remove(pid)
                        _remove(other_pid)
                        _add(pid, cur_v, cur_s)
                        _add(other_pid, ov, os_slot)

                    if best_swap_pid is not None:
                        ov, os_slot = schedule[best_swap_pid]
                        _remove(pid)
                        _remove(best_swap_pid)
                        _add(pid, ov, os_slot)
                        _add(best_swap_pid, cur_v, cur_s)
                        post_pen, _ = _total_penalty_and_conflicted(check_travel=False)
                        if post_pen < best_pen:
                            best_pen = post_pen
                            best_schedule = dict(schedule)
                            stagnant_steps = 0

    final_schedule = best_schedule if best_pen <= _total_penalty_and_conflicted(check_travel=True)[0] else dict(schedule)
    ver = problem.verify_schedule(final_schedule)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CSPSolveResult(
        algorithm="Min-Conflicts",
        schedule=final_schedule,
        solved=ver.is_valid,
        assignments_tried=assignments_tried,
        backtracks=0,
        runtime_ms=elapsed_ms,
        verification=ver,
        timed_out=False,
    )


def build_slot_routes(
    problem: FleetSchedulingProblem,
    schedule: Mapping[str, tuple[int, int]],
    slot: int,
) -> dict[int, SearchResult]:
    """Plan exact OEL multi-stop ``search.plan`` routes for every vehicle active in ``slot``."""
    by_vehicle: dict[int, list[tuple[int, int]]] = {}
    for pid, (v_id, s) in schedule.items():
        if s == slot and pid in problem.parcel_by_id:
            dest = problem.parcel_by_id[pid].destination
            if dest not in by_vehicle.setdefault(v_id, []):
                by_vehicle[v_id].append(dest)

    routes: dict[int, SearchResult] = {}
    for v_id, stops in sorted(by_vehicle.items()):
        routes[v_id] = plan(problem.instance.start, stops, instance=problem.instance)
    return routes
