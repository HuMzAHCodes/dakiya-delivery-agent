"""Tests for world/twists.py and twist integration in world/instance.py."""

import numpy as np
import pytest

import config
from world import (
    effective_slip_probability,
    generate_twists,
    generate_twists_for_grid,
    is_in_jammer_zone,
    is_toll_budget_feasible,
    jammer_step_cost,
    load_instance,
    minimum_toll_for_all_stops,
)


def test_official_instance_twists_deterministic_and_valid():
    inst1 = load_instance()
    inst2 = load_instance()

    assert inst1.toll_gates == inst2.toll_gates
    assert inst1.toll_budget == inst2.toll_budget
    assert inst1.wind_direction == inst2.wind_direction
    assert inst1.wind_probability == pytest.approx(inst2.wind_probability)

    # Assigned twists active on official instance; 3rd custom twist off by default.
    assert len(inst1.toll_gates) == 20
    assert inst1.toll_budget >= 8
    assert inst1.wind_direction in {(-1, 0), (1, 0), (0, -1), (0, 1)}
    assert inst1.wind_probability == pytest.approx(config.WIND_PROBABILITY)
    assert inst1.jammer_towers == ()
    assert inst1.jammer_radius == 0
    assert inst1.jammer_shield_cost == 0

    forbidden = {inst1.start, *inst1.delivery_stops}
    for cell, fee in inst1.toll_gates.items():
        assert inst1.is_free(cell)
        assert cell not in forbidden
        assert fee in (1, 2, 3)


def test_toll_budget_feasibility_official_and_synthetic_bottleneck():
    inst = load_instance()
    min_required = minimum_toll_for_all_stops(
        inst.grid,
        inst.start,
        inst.delivery_stops,
        inst.toll_gates,
    )
    assert min_required is not None
    assert min_required <= inst.toll_budget
    assert is_toll_budget_feasible(inst) is True

    # Synthetic corridor grid where only one bridge row (row 2) connects left & right.
    grid = np.full((5, 5), -1, dtype=np.int64)
    grid[2, :] = 0
    twists = generate_twists_for_grid(
        grid=grid,
        start=(2, 0),
        delivery_stops=((2, 4),),
        tolls_enabled=True,
        wind_enabled=False,
        third_twist_enabled=False,
        seed=12345,
    )
    min_synth = minimum_toll_for_all_stops(grid, (2, 0), ((2, 4),), twists.toll_gates)
    assert min_synth is not None
    assert min_synth <= twists.toll_budget


def test_twist_toggles_are_clean_and_decoupled(monkeypatch):
    base = load_instance()

    # Disabling tolls must clear tolls while keeping wind identical.
    monkeypatch.setattr(config, "TOLLS_ENABLED", False)
    no_tolls = load_instance()
    assert no_tolls.toll_gates == {}
    assert no_tolls.toll_budget == 0
    assert no_tolls.wind_direction == base.wind_direction
    assert no_tolls.wind_probability == pytest.approx(base.wind_probability)
    monkeypatch.undo()

    # Disabling wind must clear wind while keeping tolls identical.
    monkeypatch.setattr(config, "WIND_ENABLED", False)
    no_wind = load_instance()
    assert no_wind.wind_direction == (0, 0)
    assert no_wind.wind_probability == 0.0
    assert no_wind.toll_gates == base.toll_gates
    assert no_wind.toll_budget == base.toll_budget
    monkeypatch.undo()

    # Enabling 3rd twist populates 4 free jammer towers without shifting tolls or wind.
    monkeypatch.setattr(config, "THIRD_TWIST_ENABLED", True)
    with_jammers = load_instance()
    assert len(with_jammers.jammer_towers) == 4
    assert with_jammers.jammer_radius == config.JAMMER_RADIUS == 2
    assert with_jammers.rival_jammer_radius == config.RIVAL_JAMMER_RADIUS == 3
    assert with_jammers.jammer_shield_cost == config.JAMMER_COST == 2
    forbidden = {with_jammers.start, *with_jammers.delivery_stops}
    for tower in with_jammers.jammer_towers:
        assert with_jammers.is_free(tower)
        assert tower not in forbidden
    assert with_jammers.toll_gates == base.toll_gates
    assert with_jammers.wind_direction == base.wind_direction
    assert generate_twists(base, third_twist_enabled=True).jammer_towers == with_jammers.jammer_towers


def test_jammer_euclidean_radius_and_slip_cost_helpers():
    inst_off = load_instance(third_twist_enabled=False)
    inst_on = load_instance(third_twist_enabled=True)
    tower = inst_on.jammer_towers[0]
    tr, tc = tower

    # Orthogonal distance 2 (<= 2) is inside; diagonal (2, 2) -> sqrt(8) > 2 is outside.
    assert is_in_jammer_zone((tr, tc), inst_on.jammer_towers) is True
    assert is_in_jammer_zone((tr + 2, tc), inst_on.jammer_towers) is True
    assert is_in_jammer_zone((tr + 1, tc + 1), inst_on.jammer_towers) is True
    assert is_in_jammer_zone((tr + 2, tc + 2), ((tr, tc),)) is False

    # Moving rival jammer (Euclidean radius 3) triggers interference nearby.
    assert is_in_jammer_zone((10, 13), (), rival_pos=(10, 10), rival_jammer_radius=3) is True
    assert is_in_jammer_zone((12, 13), (), rival_pos=(10, 10), rival_jammer_radius=3) is False

    # Stabilization cost & slip cap.
    assert jammer_step_cost(tower, inst_on) == 2
    assert jammer_step_cost(tower, inst_off) == 0
    assert effective_slip_probability(0.22, in_jammer=False) == pytest.approx(0.22)
    assert effective_slip_probability(0.22, in_jammer=True) == pytest.approx(0.44)
    assert effective_slip_probability(0.40, in_jammer=True) == pytest.approx(0.60)
