"""Tests for Sprint P03: from-scratch MRV+FC, Min-Conflicts, and 3D slot routes."""

import ast
from pathlib import Path

from scheduling import (
    FleetSchedulingProblem,
    build_slot_routes,
    generate_daily_parcels,
    generate_stress_test_parcels,
    solve_backtracking_mrv_fc,
    solve_min_conflicts,
)
from ui.payloads import SCHEMA_VERSION, build_scene_payload
from world import load_project_instance


def test_zero_csp_library_imports() -> None:
    """Verify scheduling/ has zero imports from external CSP/OR libraries."""
    forbidden = {"constraint", "python_constraint", "ortools", "simpleai", "aima", "pulp"}
    sched_dir = Path(__file__).resolve().parent.parent / "scheduling"
    for py_file in sched_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0].lower() not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0].lower() not in forbidden


def test_mrv_fc_and_min_conflicts_daily_35() -> None:
    """Verify both MRV+FC and Min-Conflicts solve the 35-parcel daily workload with 0 violations."""
    inst, ext = load_project_instance()
    daily = generate_daily_parcels(inst, ext)
    problem = FleetSchedulingProblem(inst, ext, daily)

    res_bt = solve_backtracking_mrv_fc(problem)
    assert res_bt.solved is True
    assert res_bt.verification.is_valid is True
    assert len(res_bt.schedule) == 35
    assert len(res_bt.verification.violations) == 0

    res_mc = solve_min_conflicts(problem)
    assert res_mc.solved is True
    assert res_mc.verification.is_valid is True
    assert len(res_mc.schedule) == 35
    assert len(res_mc.verification.violations) == 0

    # Verify build_slot_routes returns valid depot-origin paths for an active slot
    active_slot = next(s for s, cnt in res_mc.verification.slot_bays_used.items() if cnt > 0)
    routes = build_slot_routes(problem, res_mc.schedule, active_slot)
    assert len(routes) >= 1
    for res in routes.values():
        assert res.success is True
        assert res.path[0] == inst.start
        assert all(inst.is_free(cell) for cell in res.path)


def test_min_conflicts_stress_139_and_ui_gantt() -> None:
    """Verify Min-Conflicts solves the 139-parcel stress test with 0 violations and UI renders Gantt."""
    from streamlit.testing.v1 import AppTest

    inst, ext = load_project_instance()
    stress = generate_stress_test_parcels(inst, ext)
    problem = FleetSchedulingProblem(inst, ext, stress)

    res_mc = solve_min_conflicts(problem)
    assert res_mc.solved is True
    assert res_mc.verification.is_valid is True
    assert len(res_mc.schedule) == 139
    assert len(res_mc.verification.violations) == 0

    # Verify vehicle_routes serialize cleanly in UI payload
    routes = build_slot_routes(problem, res_mc.schedule, 0)
    vr_payload = [
        {"vehicle_id": v_id, "name": f"V{v_id}", "color": "#10b981", "path": [[r, c] for r, c in res.path]}
        for v_id, res in routes.items()
    ]
    payload = build_scene_payload(inst, project_mode=True, project_extension=ext, project_vehicle_routes=vr_payload)
    assert payload["schema_version"] == SCHEMA_VERSION
    assert len(payload["project_mode"]["vehicle_routes"]) == len(vr_payload)

    app_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=30)
    assert not at.exception
    assert any("Assignments Tried" in m.label for m in at.metric)
    assert any("3D Route Slot" in sb.label for sb in at.selectbox)
