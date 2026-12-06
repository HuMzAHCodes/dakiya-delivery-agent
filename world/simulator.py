"""Stochastic gridworld simulator with dynamic replanning (Part A / C).

Separates deterministic planning from noisy real-world execution:
- ``slip_probability`` induces lateral (orthogonal) skids or in-place wall skids.
- ``jammer_zones`` apply a 2x local slip multiplier (capped at 0.60) and +2
  stabilization cost inside Signal Jammer Tower or Rival Jammer radii.
- ``wind_drift`` applies a secondary 1-cell downwind push when free and
  affordable within the remaining toll budget.
- Deviations trigger automatic dynamic replanning from the exact live
  ``(pos, delivered_mask, budget_left)`` state.
"""

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

import config
from world.cost_map import build_cost_map_vectorized
from world.instance import BLOCKED_CELL, Instance
from world.twists import (
    CARDINAL_DIRECTIONS,
    effective_slip_probability,
    jammer_step_cost,
)

if TYPE_CHECKING:
    from search.problem import DeliverySearchProblem, DeliveryState, SearchResult

PlannerFn = Callable[[Instance, "DeliveryState"], "SearchResult"]
AgentPolicyFn = Callable[
    [tuple[int, int], tuple[int, int], Instance, int, int],
    tuple[int, int] | None,
]
RivalPolicyFn = Callable[
    [tuple[int, int], tuple[int, int], Instance, int, int],
    tuple[int, int] | tuple[tuple[int, int], tuple[tuple[int, int], ...]],
]


@dataclass(frozen=True)
class SimulationFrame:
    """Single step snapshot compatible with the Three.js HUD timeline schema."""

    step: int
    agent: tuple[int, int]
    rival: tuple[int, int]
    intended_cell: tuple[int, int] | None
    slipped: bool
    wind_pushed: bool
    replanned: bool
    jammed: bool
    toll_paid: int
    step_cost: int
    cumulative_cost: int
    budget_left: int
    delivered: tuple[tuple[int, int], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize frame into the ``ui/payloads.py`` timeline dictionary shape."""
        return {
            "step": self.step,
            "agent": [self.agent[0], self.agent[1]],
            "rival": [self.rival[0], self.rival[1]],
            "slipped": self.slipped,
            "wind_pushed": self.wind_pushed,
            "replanned": self.replanned,
            "jammed": self.jammed,
            "toll_paid": self.toll_paid,
            "delivered": [[r, c] for r, c in self.delivered],
        }


@dataclass(frozen=True)
class SimulationResult:
    """Structured rollout metrics and timeline produced by ``StochasticSimulator``."""

    success: bool
    captured: bool
    total_cost: float
    deterministic_baseline_cost: float
    extra_slip_cost: float
    steps_taken: int
    slip_count: int
    wind_push_count: int
    replan_count: int
    jammer_steps: int
    tolls_paid: int
    budget_remaining: int
    delivered_stops: tuple[tuple[int, int], ...]
    executed_path: list[tuple[int, int]]
    frames: list[SimulationFrame]
    rival_lookahead: tuple[tuple[int, int], ...] = ()
    failure_reason: str | None = None

    def to_timeline(self) -> list[dict[str, Any]]:
        """Convert all frames into JSON-ready dictionaries for ``build_scene_payload``."""
        return [frame.to_dict() for frame in self.frames]


def _default_planner(instance: Instance, state: "DeliveryState") -> "SearchResult":
    """Default mid-run replanner using admissible ``A*`` with ``h_dakiya``."""
    from search.informed import astar
    from search.problem import DeliverySearchProblem

    problem = DeliverySearchProblem(instance, initial_state=state)
    return astar(problem, heuristic="h_dakiya")


def _default_rival_spawn(instance: Instance) -> tuple[int, int]:
    """Find a deterministic free cell near grid center without overlapping terminals."""
    size = instance.grid_size
    center = (size // 2, size // 2)
    excluded = {instance.start, *instance.delivery_stops}
    if instance.is_free(center) and center not in excluded:
        return center

    queue: deque[tuple[int, int]] = deque([center])
    visited: set[tuple[int, int]] = {center}
    fallback: tuple[int, int] | None = None

    while queue:
        r, c = queue.popleft()
        if instance.is_free((r, c)):
            if (r, c) not in excluded:
                return (r, c)
            if fallback is None:
                fallback = (r, c)
        for dr, dc in CARDINAL_DIRECTIONS:
            nr, nc = r + dr, c + dc
            nxt = (nr, nc)
            if 0 <= nr < size and 0 <= nc < size and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    return fallback if fallback is not None else instance.start


def _delivered_tuple(stops: tuple[tuple[int, int], ...], mask: int) -> tuple[tuple[int, int], ...]:
    """Extract ordered stop coordinates currently marked delivered in ``mask``."""
    return tuple(stop for idx, stop in enumerate(stops) if mask & (1 << idx))


class StochasticSimulator:
    """Executes closed-loop delivery rollouts under slips, wind drift, jammers, and rivals."""

    def __init__(
        self,
        instance: Instance,
        planner_fn: PlannerFn | None = None,
        rival_policy: RivalPolicyFn | None = None,
        max_steps: int | None = None,
        initial_rival_pos: tuple[int, int] | None = None,
        *,
        enable_rival: bool = False,
        agent_policy: AgentPolicyFn | None = None,
        rival_pause_interval: int = 3,
    ) -> None:
        self.instance = instance
        self._cached_problem: "DeliverySearchProblem | None" = None
        self.planner_fn: PlannerFn = (
            planner_fn if planner_fn is not None else self._default_cached_plan
        )
        self.agent_policy: AgentPolicyFn | None = agent_policy
        self.rival_pause_interval: int = int(rival_pause_interval)
        if rival_policy is not None:
            self.rival_policy: RivalPolicyFn | None = rival_policy
        elif enable_rival and instance.adversary == "interceptor":
            from game.adversarial import make_interceptor_policy

            self.rival_policy = make_interceptor_policy(instance)
        else:
            self.rival_policy = None
        self.enable_rival: bool = self.rival_policy is not None
        self.max_steps: int = (
            int(max_steps)
            if max_steps is not None
            else max(250, instance.grid_size * instance.grid_size // 2)
        )
        self.initial_rival_pos: tuple[int, int] = (
            initial_rival_pos if initial_rival_pos is not None else _default_rival_spawn(instance)
        )
        self._cost_map: np.ndarray = build_cost_map_vectorized(instance)
        self._stop_to_bit: dict[tuple[int, int], int] = {
            stop: idx for idx, stop in enumerate(instance.delivery_stops)
        }
        self._all_stops_mask: int = (1 << len(instance.delivery_stops)) - 1

    def _default_cached_plan(self, instance: Instance, state: "DeliveryState") -> "SearchResult":
        """Run default A* (``h_dakiya``) reusing cached static grids and MST tables."""
        from search.informed import astar
        from search.problem import DeliverySearchProblem

        if self._cached_problem is None:
            self._cached_problem = DeliverySearchProblem(instance)
        return astar(
            self._cached_problem,
            heuristic="h_dakiya",
            initial_state=state,
            track_memory=False,
        )

    def _toll_at(self, pos: tuple[int, int]) -> int:
        """Return the integer toll fee charged on entering ``pos``."""
        return int(self.instance.toll_gates.get(pos, 0))

    def _deliver_mask_at(self, pos: tuple[int, int], mask: int) -> int:
        """Set the delivery bit if ``pos`` is an active delivery stop."""
        bit = self._stop_to_bit.get(pos)
        return mask | (1 << bit) if bit is not None else mask

    def _resolve_slip_step(
        self,
        pos: tuple[int, int],
        expected_next: tuple[int, int],
        budget_left: int,
        effective_slip: float,
        rng: np.random.Generator,
    ) -> tuple[tuple[int, int], bool, int]:
        """Resolve intended movement vs orthogonal/in-place skid under ``effective_slip``."""
        if expected_next == pos:
            return pos, False, 0

        slipped = effective_slip > 0.0 and float(rng.random()) < effective_slip
        if not slipped:
            toll = self._toll_at(expected_next)
            if self.instance.is_free(expected_next) and budget_left >= toll:
                return expected_next, False, toll
            return pos, False, 0

        dr = expected_next[0] - pos[0]
        dc = expected_next[1] - pos[1]
        orth_dirs = [(-dc, dr), (dc, -dr)] if (abs(dr) + abs(dc) == 1) else list(CARDINAL_DIRECTIONS)
        candidates: list[tuple[tuple[int, int], int]] = []
        for odr, odc in orth_dirs:
            cand = (pos[0] + odr, pos[1] + odc)
            toll = self._toll_at(cand)
            if self.instance.is_free(cand) and budget_left >= toll:
                candidates.append((cand, toll))

        if not candidates:
            return pos, True, 0

        pick_idx = int(rng.integers(0, len(candidates)))
        chosen_pos, chosen_toll = candidates[pick_idx]
        return chosen_pos, True, chosen_toll

    def _resolve_wind_step(
        self,
        pos: tuple[int, int],
        budget_left: int,
        rng: np.random.Generator,
    ) -> tuple[tuple[int, int], bool, int]:
        """Apply optional secondary 1-cell downwind drift if traversable and affordable."""
        wdr, wdc = self.instance.wind_direction
        wind_prob = float(self.instance.wind_probability)
        if wind_prob <= 0.0 or (wdr == 0 and wdc == 0):
            return pos, False, 0
        if float(rng.random()) >= wind_prob:
            return pos, False, 0

        target = (pos[0] + int(wdr), pos[1] + int(wdc))
        toll = self._toll_at(target)
        if self.instance.is_free(target) and budget_left >= toll:
            return target, True, toll
        return pos, False, 0

    def _advance_rival(
        self,
        agent_pos: tuple[int, int],
        rival_pos: tuple[int, int],
        delivered_mask: int,
        budget_left: int,
        latest_lookahead: tuple[tuple[int, int], ...],
    ) -> tuple[tuple[int, int], tuple[tuple[int, int], ...]]:
        """Query optional rival policy and normalize optional lookahead coordinates."""
        if self.rival_policy is None:
            return rival_pos, latest_lookahead
        outcome = self.rival_policy(agent_pos, rival_pos, self.instance, delivered_mask, budget_left)
        if isinstance(outcome, tuple) and len(outcome) == 2 and isinstance(outcome[0], (tuple, list)):
            next_rival = (int(outcome[0][0]), int(outcome[0][1]))
            pv = tuple((int(r), int(c)) for r, c in outcome[1])
            return next_rival, pv
        return (int(outcome[0]), int(outcome[1])), latest_lookahead  # type: ignore[index]

    def _build_result(
        self,
        *,
        success: bool,
        captured: bool,
        total_cost: float,
        det_baseline_cost: float,
        steps_taken: int,
        slip_count: int,
        wind_push_count: int,
        replan_count: int,
        jammer_steps: int,
        tolls_paid: int,
        budget_left: int,
        delivered_mask: int,
        executed_path: list[tuple[int, int]],
        frames: list[SimulationFrame],
        rival_lookahead: tuple[tuple[int, int], ...] = (),
        failure_reason: str | None = None,
    ) -> SimulationResult:
        """Assemble immutable ``SimulationResult`` summary from rollout counters."""
        extra_cost = (
            float("inf")
            if total_cost == float("inf") or det_baseline_cost == float("inf")
            else float(total_cost) - det_baseline_cost
        )
        return SimulationResult(
            success=success,
            captured=captured,
            total_cost=float(total_cost),
            deterministic_baseline_cost=det_baseline_cost,
            extra_slip_cost=extra_cost,
            steps_taken=steps_taken,
            slip_count=slip_count,
            wind_push_count=wind_push_count,
            replan_count=replan_count,
            jammer_steps=jammer_steps,
            tolls_paid=tolls_paid,
            budget_remaining=budget_left,
            delivered_stops=_delivered_tuple(self.instance.delivery_stops, delivered_mask),
            executed_path=executed_path,
            frames=frames,
            rival_lookahead=rival_lookahead,
            failure_reason=failure_reason,
        )

    def run(
        self,
        rng: np.random.Generator | int | None = None,
        initial_plan: "SearchResult | None" = None,
    ) -> SimulationResult:
        """Run a full stochastic delivery rollout from ``instance.start``."""
        from search.problem import DeliveryState

        if isinstance(rng, np.random.Generator):
            gen = rng
        elif rng is None:
            gen = np.random.default_rng(config.seed_for("simulator"))
        else:
            gen = np.random.default_rng(int(rng))

        inst = self.instance
        pos = inst.start
        rival_pos = self.initial_rival_pos
        delivered_mask = self._deliver_mask_at(pos, 0)
        budget_left = int(inst.toll_budget) if inst.toll_gates else 0

        init_state = DeliveryState(pos[0], pos[1], delivered_mask, budget_left)
        plan_res = initial_plan if initial_plan is not None else self.planner_fn(inst, init_state)
        det_baseline_cost = float(plan_res.total_cost) if plan_res.success else float("inf")

        frames: list[SimulationFrame] = [
            SimulationFrame(
                step=0,
                agent=pos,
                rival=rival_pos,
                intended_cell=None,
                slipped=False,
                wind_pushed=False,
                replanned=False,
                jammed=jammer_step_cost(
                    pos,
                    inst,
                    rival_pos=rival_pos if inst.rival_jammer_radius > 0 else None,
                )
                > 0,
                toll_paid=0,
                step_cost=0,
                cumulative_cost=0,
                budget_left=budget_left,
                delivered=_delivered_tuple(inst.delivery_stops, delivered_mask),
            )
        ]
        executed_path: list[tuple[int, int]] = [pos]

        if not plan_res.success or not plan_res.path:
            return self._build_result(
                success=False,
                captured=False,
                total_cost=float("inf"),
                det_baseline_cost=det_baseline_cost,
                steps_taken=0,
                slip_count=0,
                wind_push_count=0,
                replan_count=0,
                jammer_steps=0,
                tolls_paid=0,
                budget_left=budget_left,
                delivered_mask=delivered_mask,
                executed_path=executed_path,
                frames=frames,
                failure_reason=plan_res.failure_reason or "Initial plan failed.",
            )

        current_plan: list[tuple[int, int]] = list(plan_res.path)
        plan_cursor = 1
        plan_delivered_mask = delivered_mask
        cumulative_cost = 0
        slip_count = 0
        wind_push_count = 0
        replan_count = 0
        jammer_steps = 0
        tolls_paid = 0
        rival_lookahead: tuple[tuple[int, int], ...] = ()

        if delivered_mask == self._all_stops_mask:
            return self._build_result(
                success=True,
                captured=False,
                total_cost=0.0,
                det_baseline_cost=0.0,
                steps_taken=0,
                slip_count=0,
                wind_push_count=0,
                replan_count=0,
                jammer_steps=0,
                tolls_paid=0,
                budget_left=budget_left,
                delivered_mask=delivered_mask,
                executed_path=executed_path,
                frames=frames,
            )

        for step_idx in range(1, self.max_steps + 1):
            policy_next = (
                self.agent_policy(pos, rival_pos, inst, delivered_mask, budget_left)
                if self.agent_policy is not None
                else None
            )
            used_agent_policy = policy_next is not None

            if used_agent_policy:
                assert policy_next is not None
                expected_next = (int(policy_next[0]), int(policy_next[1]))
            else:
                need_global_sync = (
                    plan_cursor >= len(current_plan)
                    or current_plan[plan_cursor - 1] != pos
                    or (self.agent_policy is not None and plan_delivered_mask != delivered_mask)
                )
                if need_global_sync:
                    replan_state = DeliveryState(pos[0], pos[1], delivered_mask, budget_left)
                    plan_res = self.planner_fn(inst, replan_state)
                    if not plan_res.success or len(plan_res.path) < 2:
                        return self._build_result(
                            success=False,
                            captured=False,
                            total_cost=float(cumulative_cost),
                            det_baseline_cost=det_baseline_cost,
                            steps_taken=step_idx - 1,
                            slip_count=slip_count,
                            wind_push_count=wind_push_count,
                            replan_count=replan_count,
                            jammer_steps=jammer_steps,
                            tolls_paid=tolls_paid,
                            budget_left=budget_left,
                            delivered_mask=delivered_mask,
                            executed_path=executed_path,
                            frames=frames,
                            rival_lookahead=rival_lookahead,
                            failure_reason=plan_res.failure_reason or f"Plan exhausted at {pos}.",
                        )
                    current_plan = list(plan_res.path)
                    plan_cursor = 1
                    plan_delivered_mask = delivered_mask
                    replan_count += 1

                expected_next = current_plan[plan_cursor]
            active_rival_for_jammer = rival_pos if inst.rival_jammer_radius > 0 else None
            in_jammer_now = jammer_step_cost(pos, inst, rival_pos=active_rival_for_jammer) > 0
            eff_slip = effective_slip_probability(inst.slip_probability, in_jammer_now)

            after_slip_pos, slipped, toll_slip = self._resolve_slip_step(
                pos=pos,
                expected_next=expected_next,
                budget_left=budget_left,
                effective_slip=eff_slip,
                rng=gen,
            )
            budget_after_slip = budget_left - toll_slip
            if after_slip_pos != pos:
                delivered_mask = self._deliver_mask_at(after_slip_pos, delivered_mask)

            final_pos, wind_pushed, toll_wind = self._resolve_wind_step(
                pos=after_slip_pos,
                budget_left=budget_after_slip,
                rng=gen,
            )
            budget_left = budget_after_slip - toll_wind
            delivered_mask = self._deliver_mask_at(final_pos, delivered_mask)

            step_toll = toll_slip + toll_wind
            tolls_paid += step_toll
            if slipped:
                slip_count += 1
            if wind_pushed:
                wind_push_count += 1

            jam_cost = jammer_step_cost(final_pos, inst, rival_pos=active_rival_for_jammer)
            jammed = jam_cost > 0
            if jammed:
                jammer_steps += 1

            terrain_val = int(self._cost_map[final_pos[0], final_pos[1]])
            if int(inst.grid[final_pos[0], final_pos[1]]) == BLOCKED_CELL:
                raise RuntimeError(f"Simulator stepped onto blocked cell {final_pos}.")
            step_cost = terrain_val + step_toll + jam_cost
            cumulative_cost += step_cost

            all_done = delivered_mask == self._all_stops_mask
            if self.rival_policy is not None and final_pos == rival_pos:
                captured = True
            elif all_done:
                captured = False
            else:
                rival_paused = self.rival_pause_interval > 1 and (step_idx % self.rival_pause_interval == 0)
                if not rival_paused:
                    rival_pos, rival_lookahead = self._advance_rival(
                        agent_pos=final_pos,
                        rival_pos=rival_pos,
                        delivered_mask=delivered_mask,
                        budget_left=budget_left,
                        latest_lookahead=rival_lookahead,
                    )
                captured = self.rival_policy is not None and final_pos == rival_pos

            pos = final_pos
            executed_path.append(pos)

            replanned = False
            replan_failed_reason: str | None = None

            if not all_done and not captured:
                deviated = (pos != expected_next) or slipped or wind_pushed
                if used_agent_policy:
                    if deviated:
                        replan_count += 1
                        replanned = True
                elif deviated:
                    replan_state = DeliveryState(pos[0], pos[1], delivered_mask, budget_left)
                    replan_res = self.planner_fn(inst, replan_state)
                    replan_count += 1
                    replanned = True
                    if not replan_res.success or len(replan_res.path) < 2:
                        replan_failed_reason = (
                            replan_res.failure_reason or f"Replan failed at {pos}."
                        )
                    else:
                        current_plan = list(replan_res.path)
                        plan_cursor = 1
                        plan_delivered_mask = delivered_mask
                else:
                    plan_cursor += 1

            frames.append(
                SimulationFrame(
                    step=step_idx,
                    agent=pos,
                    rival=rival_pos,
                    intended_cell=expected_next,
                    slipped=slipped,
                    wind_pushed=wind_pushed,
                    replanned=replanned,
                    jammed=jammed,
                    toll_paid=step_toll,
                    step_cost=step_cost,
                    cumulative_cost=cumulative_cost,
                    budget_left=budget_left,
                    delivered=_delivered_tuple(inst.delivery_stops, delivered_mask),
                )
            )

            if captured or all_done or replan_failed_reason is not None:
                return self._build_result(
                    success=all_done and not captured,
                    captured=captured,
                    total_cost=float(cumulative_cost),
                    det_baseline_cost=det_baseline_cost,
                    steps_taken=step_idx,
                    slip_count=slip_count,
                    wind_push_count=wind_push_count,
                    replan_count=replan_count,
                    jammer_steps=jammer_steps,
                    tolls_paid=tolls_paid,
                    budget_left=budget_left,
                    delivered_mask=delivered_mask,
                    executed_path=executed_path,
                    frames=frames,
                    rival_lookahead=rival_lookahead,
                    failure_reason=(
                        f"Intercepted by rival at {pos} on step {step_idx}."
                        if captured
                        else replan_failed_reason
                    ),
                )

        return self._build_result(
            success=False,
            captured=False,
            total_cost=float(cumulative_cost),
            det_baseline_cost=det_baseline_cost,
            steps_taken=self.max_steps,
            slip_count=slip_count,
            wind_push_count=wind_push_count,
            replan_count=replan_count,
            jammer_steps=jammer_steps,
            tolls_paid=tolls_paid,
            budget_left=budget_left,
            delivered_mask=delivered_mask,
            executed_path=executed_path,
            frames=frames,
            rival_lookahead=rival_lookahead,
            failure_reason=f"Exceeded max_steps={self.max_steps}.",
        )
