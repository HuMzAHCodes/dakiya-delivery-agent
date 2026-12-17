"""Tests for 3D UI payload serialization and standalone Three.js HTML bundling."""

from pathlib import Path

import config
from ui.components.scene_bridge import build_scene_html
from ui.payloads import SCHEMA_VERSION, build_scene_payload, run_live_simulation
from world.instance import load_instance


def test_build_scene_payload_schema_and_stamp():
    inst = load_instance()
    payload = build_scene_payload(inst)

    assert payload["schema_version"] == SCHEMA_VERSION == "1.0"
    assert payload["stamp"] == config.STAMP
    for cms_id in config.CMS_IDS:
        assert cms_id in payload["stamp"]

    inst_block = payload["instance"]
    assert inst_block["id"] == config.EXPECTED_INSTANCE_ID
    assert inst_block["grid_size"] == inst.grid_size == 33
    assert len(inst_block["grid"]) == 33
    assert len(inst_block["grid"][0]) == 33
    assert inst_block["is_official"] is True
    assert inst_block["start"] == [inst.start[0], inst.start[1]]
    assert inst_block["delivery_stops"] == [[r, c] for r, c in inst.delivery_stops]


def test_build_scene_payload_preview_and_live_override():
    inst = load_instance()
    preview = build_scene_payload(
        inst,
        algorithm="Preview (BFS)",
        tolls_enabled=False,
        wind_enabled=False,
        third_twist_enabled=True,
    )

    assert preview["search"]["is_preview"] is True
    assert len(preview["search"]["expanded_order"]) > 0
    assert len(preview["search"]["planned_path"]) > 0
    assert preview["search"]["planned_path"][0] == [inst.start[0], inst.start[1]]
    assert preview["twists"]["tolls_enabled"] is False
    assert preview["twists"]["wind_enabled"] is False
    assert preview["twists"]["third_twist_enabled"] is True
    assert len(preview["twists"]["custom_overlays"]) == 5
    tower_overlays = [ov for ov in preview["twists"]["custom_overlays"] if ov["type"] == "jammer_tower"]
    rival_overlays = [ov for ov in preview["twists"]["custom_overlays"] if ov["type"] == "rival_jammer"]
    assert len(tower_overlays) == 4
    assert all(ov["radius"] == config.JAMMER_RADIUS for ov in tower_overlays)
    assert rival_overlays == [{"type": "rival_jammer", "radius": config.RIVAL_JAMMER_RADIUS}]

    no_third = build_scene_payload(inst, third_twist_enabled=False)
    assert no_third["twists"]["custom_overlays"] == []
    assert len(no_third["twists"]["toll_gates"]) == 20

    live = build_scene_payload(
        inst,
        algorithm="UCS",
        expanded_order=[inst.start],
        planned_path=[inst.start, inst.delivery_stops[0]],
    )
    assert live["search"]["is_preview"] is False
    assert live["search"]["algorithm"] == "UCS"
    assert live["search"]["planned_path"] == [
        [inst.start[0], inst.start[1]],
        [inst.delivery_stops[0][0], inst.delivery_stops[0][1]],
    ]


def test_build_scene_html_bundles_offline_threejs_and_payload():
    inst = load_instance()
    payload = build_scene_payload(inst)
    html = build_scene_html(payload)

    assert "window.DAKIYA_PAYLOAD" in html
    assert "hud-legend" in html
    assert "badge-live" in html
    assert "createClayBlockGeo" in html
    assert "Dakiya3D" in html
    assert "OrbitControls" in html
    assert "THREE" in html
    assert "https://cdn" not in html
    assert config.EXPECTED_INSTANCE_ID in html
    assert config.STAMP in html


def test_build_scene_payload_runs_live_uninformed_and_informed_planners():
    inst = load_instance()
    ucs_payload = build_scene_payload(inst, algorithm="UCS")
    assert ucs_payload["search"]["is_preview"] is False
    assert ucs_payload["search"]["algorithm"] == "UCS"
    assert len(ucs_payload["search"]["expanded_order"]) > 0
    assert len(ucs_payload["search"]["planned_path"]) > 0
    path_tuples = {(r, c) for r, c in ucs_payload["search"]["planned_path"]}
    for stop in inst.delivery_stops:
        assert stop in path_tuples

    astar_payload = build_scene_payload(inst, algorithm="A*", heuristic="h_dakiya")
    assert astar_payload["search"]["is_preview"] is False
    assert astar_payload["search"]["algorithm"] == "A*"
    assert astar_payload["search"]["heuristic"] == "h_dakiya"
    assert len(astar_payload["search"]["expanded_order"]) < len(ucs_payload["search"]["expanded_order"])

    wa_payload = build_scene_payload(inst, algorithm="Weighted A*", heuristic="h_dakiya", wa_weight=2.0)
    assert wa_payload["search"]["is_preview"] is False
    assert wa_payload["search"]["weight"] == 2.0


def test_streamlit_app_renders_via_apptest():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=30)
    assert not at.exception
    at.radio[0].set_value("OEL Mode").run(timeout=30)
    assert not at.exception
    assert len(at.tabs) == 4
    assert at.sidebar.selectbox[0].value == "A*"
    assert at.sidebar.selectbox[1].value == "h_dakiya"

    # Switching to Weighted A* reveals heuristic weight slider cleanly.
    at.sidebar.selectbox[0].set_value("Weighted A*").run(timeout=30)
    assert not at.exception
    assert any("Heuristic weight" in s.label for s in at.sidebar.slider)

    # Switching to DLS reveals contextual depth slider and runs cleanly under cap.
    at.sidebar.selectbox[0].set_value("DLS").run(timeout=30)
    assert not at.exception
    assert any("DLS depth limit" in s.label for s in at.sidebar.slider)

    # Toggle the 3rd Custom Twist checkbox in sidebar and verify clean re-run.
    jammer_box = next(cb for cb in at.sidebar.checkbox if "3rd Custom Twist" in cb.label)
    jammer_box.set_value(True).run(timeout=30)
    assert not at.exception

    # Live stochastic rollout metrics & Simulation seed control are rendered and react to slip=0.50.
    assert any("Simulation seed" in ni.label for ni in at.sidebar.number_input)
    slip_slider = next(s for s in at.sidebar.slider if "Slip probability" in s.label)
    slip_slider.set_value(0.50).run(timeout=30)
    assert not at.exception
    assert any("Replans Triggered" in m.label for m in at.metric)


def test_build_scene_payload_wires_live_stochastic_simulation():
    inst = load_instance(slip_probability_override=0.50, wind_enabled=True)
    sim_res = run_live_simulation(inst, seed=42)
    payload = build_scene_payload(inst, algorithm="A*", simulation_result=sim_res)

    assert payload["simulation"]["mode"] == "live_stochastic"
    assert len(payload["simulation"]["timeline"]) == len(sim_res.frames)
    assert len(payload["simulation"]["rival_lookahead"]) >= 2
    assert any(
        f["slipped"] or f["wind_pushed"] or f["replanned"]
        for f in payload["simulation"]["timeline"]
    )
    # Rival units should actively move away from their initial spawn during live rollouts.
    rival_positions = {tuple(f["rival"]) for f in payload["simulation"]["timeline"]}
    assert len(rival_positions) > 1


def test_streamlit_rival_tab_displays_pruning_metrics():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=30)
    assert not at.exception
    at.radio[0].set_value("OEL Mode").run(timeout=30)
    assert not at.exception
    assert any("Enable live Interceptor rival" in cb.label for cb in at.sidebar.checkbox)
    assert any(m.label == "Live Duel Outcome" for m in at.metric)
    assert any(m.label == "Lookahead PV Waypoints" for m in at.metric)

    # Verify Part C Tournament scoreboard and 3D Match Replay controls load cleanly.
    if any(m.label == "Games Per Strategy" for m in at.metric):
        load_btn = next(b for b in at.button if "Load Match into 3D Viewport" in b.label)
        load_btn.click().run(timeout=30)
        assert not at.exception
        assert at.session_state["ui_part_c_replay_seed"] is not None
        exit_btn = next(b for b in at.button if "Exit Match Replay" in b.label)
        exit_btn.click().run(timeout=30)
        assert not at.exception
        assert at.session_state["ui_part_c_replay_seed"] is None


def test_streamlit_llm_dispatcher_tab_validation_and_3d_wiring(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("OEL_LLM_FORCE_OFFLINE", "1")
    app_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=30)
    assert not at.exception
    at.radio[0].set_value("OEL Mode").run(timeout=30)
    assert not at.exception

    assert any("Natural-Language Dispatcher Command" in ti.label for ti in at.text_input)
    assert any("Validate Arguments" in cb.label for cb in at.checkbox)
    assert any("Select Benchmark Request" in sb.label for sb in at.selectbox)
    assert any("Replay Trace in 3D" in b.label for b in at.button)

    dispatch_btn = next(b for b in at.button if "Dispatch Command" in b.label)
    dispatch_btn.click().run(timeout=30)
    assert not at.exception

    llm_res = at.session_state["ui_llm_result"]
    assert llm_res is not None
    assert llm_res.success
    assert llm_res.validation_failures == 0
    assert at.session_state["ui_llm_viewport_active"] is True

    exit_llm_btn = next(b for b in at.button if "Exit LLM Dispatch" in b.label)
    exit_llm_btn.click().run(timeout=30)
    assert not at.exception
    assert at.session_state["ui_llm_viewport_active"] is False

    bad_preset = next(b for b in at.button if "Invalid Hallucination Demo" in b.label)
    bad_preset.click().run(timeout=30)
    assert not at.exception
    dispatch_btn = next(b for b in at.button if "Dispatch Command" in b.label)
    dispatch_btn.click().run(timeout=30)
    assert not at.exception
    bad_res = at.session_state["ui_llm_result"]
    assert bad_res is not None
    assert bad_res.validation_failures >= 1

    # Verify selecting a feasible request (R03) from the 20-request benchmark can replay in 3D.
    if any(m.label == "Validated Compliance" for m in at.metric):
        req_box = next(sb for sb in at.selectbox if "Select Benchmark Request" in sb.label)
        req_box.set_value("R03").run(timeout=30)
        assert not at.exception
        replay_btn = next(b for b in at.button if "Replay Trace in 3D" in b.label)
        replay_btn.click().run(timeout=30)
        assert not at.exception
        assert at.session_state["ui_llm_viewport_active"] is True


def test_streamlit_metrics_tab_viva_snapshot_and_part_e(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("OEL_LLM_FORCE_OFFLINE", "1")
    app_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=30)
    assert not at.exception
    at.radio[0].set_value("OEL Mode").run(timeout=30)
    assert not at.exception

    assert any("Run Viva Snapshot" in b.label for b in at.button)
    viva_btn = next(b for b in at.button if "Run Viva Snapshot" in b.label)
    viva_btn.click().run(timeout=30)
    assert not at.exception

    snap = at.session_state["viva_snapshot"]
    assert snap is not None
    assert snap["astar_success"] is True
    assert snap["num_rollouts"] == 10
    assert any(m.label == "10-Rollout Success" for m in at.metric)



