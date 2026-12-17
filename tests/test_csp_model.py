"""Tests for Sprint P02: Fleet Scheduling CSP model, 35/139 datasets, and 6 rules (a-f)."""

from pathlib import Path

from scheduling import (
    RULE_LABELS,
    FleetSchedulingProblem,
    ParcelTask,
    generate_daily_parcels,
    generate_stress_test_parcels,
)
from ui.payloads import SCHEMA_VERSION, build_scene_payload
from world import load_project_instance


def test_daily_and_stress_parcel_generators() -> None:
    """Verify 35-parcel daily and 139-parcel stress datasets are deterministic and feasible."""
    inst, ext = load_project_instance()
    daily1 = generate_daily_parcels(inst, ext)
    daily2 = generate_daily_parcels(inst, ext)
    assert len(daily1) == 35
    assert daily1 == daily2

    stress = generate_stress_test_parcels(inst, ext)
    assert len(stress) == 139

    problem = FleetSchedulingProblem(inst, ext, stress)
    for parcel in stress:
        assert parcel.destination != inst.start
        assert inst.is_free(parcel.destination)
        assert 0 <= parcel.window_start <= parcel.window_end < ext.horizon_slots
        assert (parcel.window_end - parcel.window_start) < ext.time_window_width_slots
        dom = problem.unary_domain(parcel)
        assert len(dom) >= 1
        if parcel.parcel_class == "fragile":
            assert all(v_id == 2 for v_id, _ in dom)


def test_all_six_constraints_a_through_f_and_valid_schedule() -> None:
    """Verify synthetic valid schedule passes and each rule (a)-(f) triggers deterministically."""
    inst, ext = load_project_instance()
    stop0 = inst.delivery_stops[0]
    stop1 = inst.delivery_stops[1]

    # 1. Valid 2-parcel schedule
    p_std = ParcelTask("P0", stop0, "standard", 0, 1, 10.0, 1)
    p_frag = ParcelTask("P1", stop1, "fragile", 0, 1, 10.0, 1)
    prob = FleetSchedulingProblem(inst, ext, [p_std, p_frag])
    res_ok = prob.verify_schedule({"P0": (0, 0), "P1": (2, 0)})
    assert res_ok.is_valid is True
    assert all(res_ok.counts_by_rule[r] == 0 for r in RULE_LABELS)

    # (a) Time window violation
    res_a = prob.verify_schedule({"P0": (0, 5), "P1": (2, 0)})
    assert res_a.is_valid is False
    assert res_a.counts_by_rule["a_time_window"] >= 1

    # (b) Capability violation (fragile on V0)
    res_b = prob.verify_schedule({"P0": (0, 0), "P1": (0, 0)})
    assert res_b.is_valid is False
    assert res_b.counts_by_rule["b_capability"] >= 1

    # (c) Per-slot vehicle capacity > 7
    eight_parcels = [ParcelTask(f"C{i}", stop0, "standard", 0, 1, 10.0, 0) for i in range(8)]
    prob_c = FleetSchedulingProblem(inst, ext, eight_parcels)
    res_c = prob_c.verify_schedule({f"C{i}": (0, 0) for i in range(8)})
    assert res_c.is_valid is False
    assert res_c.counts_by_rule["c_capacity"] >= 1

    # (d) Travel-time feasibility via tight slot_cost_budget
    prob_d = FleetSchedulingProblem(inst, ext, [p_std], slot_cost_budget=1.0)
    res_d = prob_d.verify_schedule({"P0": (0, 0)})
    assert res_d.is_valid is False
    assert res_d.counts_by_rule["d_travel_time"] >= 1

    # (e) Charging bay limit (3 vehicles in slot 0 > 2 bays, and 2 vehicles during slot-4 outage > 1)
    three_parcels = [ParcelTask(f"E{i}", stop0, "standard", 0, 5, 10.0, 0) for i in range(3)]
    prob_e = FleetSchedulingProblem(inst, ext, three_parcels, slot_bay_overrides={4: 1})
    res_e = prob_e.verify_schedule({"E0": (0, 0), "E1": (1, 0), "E2": (2, 0)})
    assert res_e.is_valid is False
    assert res_e.counts_by_rule["e_charging_bays"] >= 1

    prob_e4 = FleetSchedulingProblem(inst, ext, three_parcels[:2], slot_bay_overrides={4: 1})
    res_e4 = prob_e4.verify_schedule({"E0": (0, 4), "E1": (1, 4)})
    assert res_e4.is_valid is False
    assert res_e4.counts_by_rule["e_charging_bays"] >= 1

    # (f) Twist rule: toll_gates_budget per wave
    toll_parcels = [
        ParcelTask("T0", stop0, "standard", 0, 1, 10.0, 5),
        ParcelTask("T1", stop1, "standard", 0, 1, 10.0, 5),
    ]
    prob_f = FleetSchedulingProblem(inst, ext, toll_parcels)
    res_f = prob_f.verify_schedule({"T0": (0, 0), "T1": (0, 0)})
    assert res_f.is_valid is False
    assert res_f.counts_by_rule["f_toll_budget"] >= 1


def test_ui_payload_and_apptest_parcel_markers() -> None:
    """Verify parcel markers serialize in payload and Tab 1 renders 35/139 datasets cleanly."""
    from streamlit.testing.v1 import AppTest

    inst, ext = load_project_instance()
    daily = generate_daily_parcels(inst, ext)
    parcel_dicts = [
        {"parcel_id": p.parcel_id, "row": p.destination[0], "col": p.destination[1], "parcel_class": p.parcel_class}
        for p in daily
    ]
    payload = build_scene_payload(inst, project_mode=True, project_extension=ext, project_parcels=parcel_dicts)
    assert payload["schema_version"] == SCHEMA_VERSION
    assert len(payload["project_mode"]["parcels"]) == 35

    app_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=30)
    assert not at.exception
    assert any("Standard (Blue)" in m.label for m in at.metric)

    ds_radio = next(r for r in at.radio if r.label == "Workload Dataset")
    ds_radio.set_value("Stress-Test (139)").run(timeout=30)
    assert not at.exception
    std_metric = next(m for m in at.metric if m.label == "Standard (Blue)")
    assert int(std_metric.value) > 50
