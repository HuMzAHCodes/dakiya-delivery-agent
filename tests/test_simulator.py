"""Tests for Sprint 06 StochasticSimulator (slip, wind, jammer, tolls, replanning)."""

import numpy as np

from search import DeliverySearchProblem, astar
from world import StochasticSimulator, load_instance
from world.instance import BLOCKED_CELL, Instance


def _make_synthetic_instance(
    grid: np.ndarray,
    *,
    start: tuple[int, int] = (0, 0),
    delivery_stops: tuple[tuple[int, int], ...] = ((0, 4),),
    slip_probability: float = 0.0,
    toll_gates: dict[tuple[int, int], int] | None = None,
    toll_budget: int = 0,
    wind_direction: tuple[int, int] = (0, 0),
    wind_probability: float = 0.0,
    jammer_towers: tuple[tuple[int, int], ...] = (),
    jammer_radius: int = 0,
    rival_jammer_radius: int = 0,
    jammer_shield_cost: int = 0,
) -> Instance:
    readonly_grid = np.asarray(grid, dtype=np.int64).copy()
    readonly_grid.flags.writeable = False
    return Instance(
        instance_id="test_sim",
        grid=readonly_grid,
        terrain_cost={"road": 1, "grass": 3, "mud": 4, "ford": 5},
        obstacle_density=0.0,
        start=start,
        delivery_stops=delivery_stops,
        adversary="interceptor",
        slip_probability=slip_probability,
        adversary_search_depth=3,
        assigned_twists=("toll_gates_budget", "wind_drift"),
        toll_gates=toll_gates or {},
        toll_budget=toll_budget,
        wind_direction=wind_direction,
        wind_probability=wind_probability,
        jammer_towers=jammer_towers,
        jammer_radius=jammer_radius,
        rival_jammer_radius=rival_jammer_radius,
        jammer_shield_cost=jammer_shield_cost,
        overrides_applied=("synthetic_test",),
    )


def test_deterministic_zero_noise_matches_astar_baseline():
    inst = load_instance(slip_probability_override=0.0, wind_enabled=False, third_twist_enabled=False)
    baseline = astar(DeliverySearchProblem(inst), heuristic="h_dakiya")
    assert baseline.success

    sim = StochasticSimulator(inst)
    res = sim.run(rng=42)

    assert res.success is True
    assert res.captured is False
    assert tuple(res.executed_path) == tuple(baseline.path)
    assert res.total_cost == baseline.total_cost
    assert res.deterministic_baseline_cost == baseline.total_cost
    assert res.extra_slip_cost == 0.0
    assert res.slip_count == 0
    assert res.wind_push_count == 0
    assert res.replan_count == 0
    assert res.tolls_paid == baseline.budget_used
    assert res.budget_remaining == inst.toll_budget - res.tolls_paid
    assert len(res.frames) == res.steps_taken + 1


def test_official_and_viva_high_slip_increase_replans_and_extra_cost():
    inst_22 = load_instance(slip_probability_override=0.22, wind_enabled=True, third_twist_enabled=False)
    inst_50 = load_instance(slip_probability_override=0.50, wind_enabled=True, third_twist_enabled=False)

    sim_22 = StochasticSimulator(inst_22)
    sim_50 = StochasticSimulator(inst_50)

    # Seed reproducibility check
    r_a = sim_22.run(rng=42)
    r_b = sim_22.run(rng=42)
    assert r_a.executed_path == r_b.executed_path
    assert r_a.total_cost == r_b.total_cost
    assert r_a.replan_count == r_b.replan_count
    assert r_a.to_timeline() == r_b.to_timeline()

    results_22 = [sim_22.run(rng=seed) for seed in range(6)]
    results_50 = [sim_50.run(rng=seed) for seed in range(6)]

    avg_slips_22 = sum(r.slip_count for r in results_22) / len(results_22)
    avg_slips_50 = sum(r.slip_count for r in results_50) / len(results_50)
    avg_replans_50 = sum(r.replan_count for r in results_50) / len(results_50)

    assert avg_slips_22 > 0
    assert avg_slips_50 > avg_slips_22
    assert avg_replans_50 > 0
    assert any(r.extra_slip_cost > 0 for r in results_50)


def test_wind_drift_deflection_and_wall_clamping():
    # Open 7x7 road grid with constant southward wind pushing (+1 row)
    grid = np.zeros((7, 7), dtype=np.int64)
    open_inst = _make_synthetic_instance(
        grid,
        start=(0, 0),
        delivery_stops=((0, 3),),
        slip_probability=0.0,
        wind_direction=(1, 0),
        wind_probability=1.0,
        toll_gates={(0, 2): 1},
        toll_budget=5,
    )
    res = StochasticSimulator(open_inst, max_steps=40).run(rng=7)
    assert res.wind_push_count >= 1
    assert any(f.wind_pushed for f in res.frames)
    assert any(f.replanned for f in res.frames)

    # Blocked rows above/below path clamp wind against impassable walls.
    sq_grid = np.full((5, 5), BLOCKED_CELL, dtype=np.int64)
    sq_grid[2, :] = 0
    walled_inst = _make_synthetic_instance(
        sq_grid,
        start=(2, 0),
        delivery_stops=((2, 4),),
        slip_probability=0.0,
        wind_direction=(1, 0),
        wind_probability=1.0,
    )
    walled_res = StochasticSimulator(walled_inst).run(rng=0)
    assert walled_res.success is True
    assert walled_res.wind_push_count == 0
    assert walled_res.executed_path == [(2, 0), (2, 1), (2, 2), (2, 3), (2, 4)]


def test_orthogonal_slip_wall_bounce_and_jammer_zone_effects():
    # 5x5 square where middle row only is open -> slip=1.0 causes in-place wall skid once max_steps stops
    corridor = np.full((5, 5), BLOCKED_CELL, dtype=np.int64)
    corridor[2, :] = 0
    wall_slip_inst = _make_synthetic_instance(
        corridor,
        start=(2, 0),
        delivery_stops=((2, 2),),
        slip_probability=1.0,
    )
    wall_res = StochasticSimulator(wall_slip_inst, max_steps=5).run(rng=1)
    assert wall_res.success is False
    assert wall_res.slip_count == 5
    assert all(cell == (2, 0) for cell in wall_res.executed_path)
    assert wall_res.total_cost == 5.0  # wasted terrain cost per failed skid

    # Open 7x7 grid with central Jammer Tower: adds +2 shield cost & doubles slip (0.25 -> 0.50)
    open_grid = np.zeros((7, 7), dtype=np.int64)
    jammed_inst = _make_synthetic_instance(
        open_grid,
        start=(3, 0),
        delivery_stops=((3, 6),),
        slip_probability=0.25,
        jammer_towers=((3, 3),),
        jammer_radius=2,
        rival_jammer_radius=0,
        jammer_shield_cost=2,
    )
    res = StochasticSimulator(jammed_inst, max_steps=120).run(rng=11)
    assert res.success is True
    assert res.jammer_steps > 0
    assert any(f.jammed for f in res.frames)
    assert res.total_cost >= res.steps_taken + 2 * res.jammer_steps


def test_timeline_contract_and_rival_capture_hook():
    grid = np.zeros((7, 7), dtype=np.int64)
    inst = _make_synthetic_instance(
        grid,
        start=(3, 0),
        delivery_stops=((3, 5),),
        slip_probability=0.0,
        toll_gates={(3, 1): 2},
        toll_budget=4,
    )

    # Rival immediately jumps onto the courier's cell -> capture triggers cleanly.
    def intercept_immediately(agent_pos, _rival_pos, _inst, _mask, _budget):
        return agent_pos, (agent_pos, (3, 2))

    cap_res = StochasticSimulator(
        inst,
        rival_policy=intercept_immediately,
        initial_rival_pos=(0, 0),
    ).run(rng=0)
    assert cap_res.success is False
    assert cap_res.captured is True
    assert cap_res.steps_taken == 1
    assert cap_res.rival_lookahead == ((3, 1), (3, 2)) or cap_res.rival_lookahead[-1] == (3, 2)

    timeline = cap_res.to_timeline()
    expected_keys = {
        "step",
        "agent",
        "rival",
        "slipped",
        "wind_pushed",
        "replanned",
        "jammed",
        "toll_paid",
        "delivered",
    }
    for frame_dict in timeline:
        assert expected_keys.issubset(frame_dict.keys())
