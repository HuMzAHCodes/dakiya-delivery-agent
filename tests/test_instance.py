"""Tests for world/instance.py: our instance loads exactly as generated."""

import numpy as np
import pytest

from world import BLOCKED_CELL, InvalidOverrideError, load_instance


@pytest.fixture(scope="module")
def instance():
    """The official instance, loaded once for all tests in this file."""
    return load_instance()


def test_instance_id_matches_report(instance):
    assert instance.instance_id == "de0537b9"
    assert instance.is_official


def test_generated_values(instance):
    assert instance.grid_size == 33
    assert instance.grid.shape == (33, 33)
    assert instance.terrain_cost == {"road": 1, "grass": 3, "mud": 4, "ford": 5}
    assert instance.start == (9, 4)
    assert instance.delivery_stops == ((6, 17), (17, 20), (3, 10))
    assert instance.adversary == "interceptor"
    assert instance.slip_probability == pytest.approx(0.22)
    assert instance.adversary_search_depth == 3
    assert set(instance.assigned_twists) == {"toll_gates_budget", "wind_drift"}


def test_cell_counts(instance):
    counts = {value: int(np.sum(instance.grid == value)) for value in (BLOCKED_CELL, 0, 1, 2, 3)}
    assert counts == {BLOCKED_CELL: 286, 0: 324, 1: 239, 2: 166, 3: 74}


def test_start_and_stops_are_free(instance):
    assert instance.is_free(instance.start)
    for stop in instance.delivery_stops:
        assert instance.is_free(stop)


def test_grid_is_read_only(instance):
    with pytest.raises(ValueError):
        instance.grid[0, 0] = 0


def test_slip_override():
    modified = load_instance(slip_probability_override=0.5)
    assert modified.slip_probability == 0.5
    assert modified.overrides_applied == ("slip_probability",)
    assert not modified.is_official


def test_slip_override_out_of_range():
    with pytest.raises(InvalidOverrideError):
        load_instance(slip_probability_override=1.5)


def test_valid_stop_override():
    modified = load_instance(delivery_stops_override=[(3, 10), (6, 17)])
    assert modified.delivery_stops == ((3, 10), (6, 17))


def test_blocked_stop_override_rejected():
    # (0, 0) is a blocked cell in our grid.
    with pytest.raises(InvalidOverrideError):
        load_instance(delivery_stops_override=[(0, 0)])


def test_outside_grid_stop_override_rejected():
    with pytest.raises(InvalidOverrideError):
        load_instance(delivery_stops_override=[(40, 40)])
