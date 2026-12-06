"""Tests for 3D UI payload serialization and standalone Three.js HTML bundling."""

from pathlib import Path

import config
from ui.components.scene_bridge import build_scene_html
from ui.payloads import SCHEMA_VERSION, build_scene_payload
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
    preview = build_scene_payload(inst, tolls_enabled=False, wind_enabled=False, third_twist_enabled=True)

    assert preview["search"]["is_preview"] is True
    assert len(preview["search"]["expanded_order"]) > 0
    assert len(preview["search"]["planned_path"]) > 0
    assert preview["search"]["planned_path"][0] == [inst.start[0], inst.start[1]]
    assert preview["twists"]["tolls_enabled"] is False
    assert preview["twists"]["wind_enabled"] is False
    assert preview["twists"]["third_twist_enabled"] is True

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
    assert "createClayBlockGeo" in html
    assert "Dakiya3D" in html
    assert "OrbitControls" in html
    assert "THREE" in html
    assert "https://cdn" not in html
    assert config.EXPECTED_INSTANCE_ID in html
    assert config.STAMP in html


def test_streamlit_app_renders_via_apptest():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=20)
    assert not at.exception
    assert len(at.tabs) == 4

