"""Tests for Sprint P01: pgmpy, ProjectExtension loader, search.plan/cost, and Control Tower UI payload."""

import numpy as np
import pytest

from search import cost, plan
from ui.payloads import SCHEMA_VERSION, build_scene_payload
from world import (
    InvalidOverrideError,
    load_instance,
    load_project_extension,
    load_project_instance,
)


def test_pgmpy_available() -> None:
    """Verify pgmpy is installed and importable in the active environment."""
    import pgmpy  # noqa: F401
    from pgmpy.inference import VariableElimination  # noqa: F401
    from pgmpy.models import DiscreteBayesianNetwork  # noqa: F401


def test_load_project_instance_official_de0537b9() -> None:
    """Verify official --project parameters for de0537b9 match exactly."""
    base, ext = load_project_instance()
    assert base.instance_id == "de0537b9"
    assert ext.fleet_size == 3
    assert ext.vehicle_capacity == 7
    assert ext.vehicle_capabilities == (
        ("standard",),
        ("standard", "hazmat"),
        ("standard", "hazmat", "fragile"),
    )
    assert ext.special_parcel_classes == ("hazmat", "fragile")
    assert ext.parcels_per_day == 35
    assert ext.stress_test_parcels == 139
    assert ext.horizon_slots == 10
    assert ext.time_window_width_slots == 2
    assert ext.charging_bays == 2
    assert ext.bn_extra_causes == ("roadworks", "sensor_outage")
    assert ext.risk_lambda == pytest.approx(1.73)
    assert [(d.slot, d.event_type, d.target) for d in ext.disruptions] == [
        (4, "depot_outage", 1),
        (6, "vehicle_breakdown", 1),
        (7, "rival_swarm", 3),
    ]


def test_project_extension_viva_overrides_and_validation() -> None:
    """Verify viva overrides work cleanly and invalid values raise InvalidOverrideError."""
    ext = load_project_extension(fleet_size=4, charging_bays=3, risk_lambda=2.0)
    assert ext.fleet_size == 4
    assert len(ext.vehicle_capabilities) == 4
    assert ext.charging_bays == 3
    assert ext.risk_lambda == pytest.approx(2.0)
    assert ext.overrides_applied == {"fleet_size": 4, "charging_bays": 3, "risk_lambda": 2.0}

    with pytest.raises(InvalidOverrideError):
        load_project_extension(fleet_size=0)
    with pytest.raises(InvalidOverrideError):
        load_project_extension(risk_lambda=-0.1)


def test_search_plan_and_cost_facades() -> None:
    """Verify search.plan() and search.cost() reuse OEL A* cleanly."""
    inst = load_instance()
    stop0 = inst.delivery_stops[0]

    res_all = plan(inst.start, inst.delivery_stops, instance=inst)
    assert res_all.success is True
    assert res_all.path[0] == inst.start
    for stop in inst.delivery_stops:
        assert stop in res_all.path
    for r, c in res_all.path:
        assert inst.is_free((r, c))

    cache: dict[tuple[tuple[int, int], tuple[int, int]], float] = {}
    assert cost(inst.start, inst.start, instance=inst, cache=cache) == 0.0
    c_val = cost(inst.start, stop0, instance=inst, cache=cache)
    assert np.isfinite(c_val)
    assert c_val > 0.0
    assert (inst.start, stop0) in cache
    assert cost(inst.start, stop0, instance=inst, cache=cache) == c_val

    # Blocked cell must return inf
    blocked = tuple(int(x) for x in np.argwhere(inst.grid < 0)[0])
    assert cost(inst.start, (blocked[0], blocked[1]), instance=inst) == float("inf")

    # Risk multiplier increases route cost proportionally
    risk_mult = np.full((inst.grid_size, inst.grid_size), 1.0 + 1.73 * 0.5, dtype=float)
    res_risk = plan(inst.start, stop0, instance=inst, risk_multiplier=risk_mult)
    assert res_risk.success is True
    assert float(res_risk.total_cost) > c_val


def test_ui_payload_project_mode_backward_compatibility() -> None:
    """Verify build_scene_payload preserves OEL schema and emits project_mode when enabled."""
    inst = load_instance()
    oel_payload = build_scene_payload(inst)
    assert oel_payload["schema_version"] == SCHEMA_VERSION
    assert "project_mode" not in oel_payload

    proj_payload = build_scene_payload(inst, project_mode=True)
    assert proj_payload["schema_version"] == SCHEMA_VERSION
    assert proj_payload["project_mode"]["enabled"] is True
    assert proj_payload["project_mode"]["charging_bays"] == 2
    assert proj_payload["project_mode"]["fleet_size"] == 3
    assert len(proj_payload["project_mode"]["disruptions"]) == 3


def test_streamlit_control_tower_mode_launches_by_default() -> None:
    """Verify Control Tower Mode launches cleanly by default and switches to OEL Mode."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=30)
    assert not at.exception
    assert at.radio[0].value == "Control Tower Mode"
    assert len(at.tabs) == 4
    assert any("Fleet Size" in m.label for m in at.metric)
    assert any("Charging Bays" in m.label for m in at.metric)

    at.radio[0].set_value("OEL Mode").run(timeout=30)
    assert not at.exception
    assert at.radio[0].value == "OEL Mode"
    assert any("Replans Triggered" in m.label for m in at.metric)

