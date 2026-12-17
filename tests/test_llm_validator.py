"""Tests for Sprint 09 Part D: Pydantic validator, 3 domain tools, and LangChain/offline agent."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage
import numpy as np

from llm_agent import (
    ToolExecutionArtifacts,
    dispatch_command,
    run_inspect_tolls_and_jammers,
    run_plan_route,
    run_simulate,
    validate_tool_call,
)
from oel_instance import TERRAINS
from world import BLOCKED_CELL, load_instance


def _find_blocked_cell(instance) -> tuple[int, int]:
    """Locate a blocked obstacle cell on the loaded city grid."""
    rows, cols = np.where(instance.grid == BLOCKED_CELL)
    assert len(rows) > 0
    return int(rows[0]), int(cols[0])


def test_validator_rejects_malformed_and_infeasible_arguments():
    inst = load_instance()
    blocked_cell = _find_blocked_cell(inst)

    # 1. Unknown tool name
    v_tool = validate_tool_call("teleport_parcel", {}, inst)
    assert not v_tool.valid
    assert "Unknown tool" in v_tool.format_error_message()

    # 2. Invalid / unsupported algorithm name
    v_algo = validate_tool_call("plan_route", {"algorithm": "Dijkstra"}, inst)
    assert not v_algo.valid
    assert "Unknown algorithm" in v_algo.format_error_message()

    # 3. Unknown heuristic
    v_heur = validate_tool_call(
        "plan_route", {"algorithm": "A*", "heuristic": "euclidean"}, inst
    )
    assert not v_heur.valid

    # 4. Out-of-grid stop coordinate
    v_oob = validate_tool_call("plan_route", {"stops": [(99, 99)]}, inst)
    assert not v_oob.valid
    assert "outside" in v_oob.format_error_message()

    # 5. Blocked obstacle stop coordinate
    v_blk = validate_tool_call("plan_route", {"stops": [blocked_cell]}, inst)
    assert not v_blk.valid
    assert "blocked obstacle" in v_blk.format_error_message()

    # 6. Duplicate stops and empty stops
    v_dup = validate_tool_call("plan_route", {"stops": [1, 1]}, inst)
    assert not v_dup.valid
    assert "Duplicate stop" in v_dup.format_error_message()

    v_empty = validate_tool_call("plan_route", {"stops": []}, inst)
    assert not v_empty.valid

    # 7. Invented extra arguments
    v_extra = validate_tool_call("plan_route", {"fuel_limit": 50}, inst)
    assert not v_extra.valid

    # 8. Unknown terrain and stop-terrain conflict
    v_terr = validate_tool_call("plan_route", {"avoid_terrains": ["lava"]}, inst)
    assert not v_terr.valid

    start_terrain = TERRAINS[int(inst.grid[inst.start[0], inst.start[1]])]
    v_conflict = validate_tool_call(
        "plan_route", {"avoid_terrains": [start_terrain]}, inst
    )
    assert not v_conflict.valid

    # Avoiding 'mud' disconnects a corridor on instance de0537b9 -> caught before search runs
    v_disconn = validate_tool_call("plan_route", {"avoid_terrains": ["mud"]}, inst)
    assert not v_disconn.valid
    assert "unreachable" in v_disconn.format_error_message()

    # 9. Negative toll budget & invalid slip_probability & non-contiguous route
    v_neg_budget = validate_tool_call("plan_route", {"toll_budget": -2}, inst)
    assert not v_neg_budget.valid

    v_bad_slip = validate_tool_call("simulate", {"slip_probability": 1.3}, inst)
    assert not v_bad_slip.valid

    v_teleport = validate_tool_call(
        "simulate", {"route_cells": [(0, 0), (5, 5)]}, inst
    )
    assert not v_teleport.valid

    # 10. Positive but infeasible toll_budget < minimum_toll_for_all_stops
    corridor_grid = np.zeros((5, 5), dtype=np.int64)
    corridor_grid[1:4, :] = BLOCKED_CELL
    corridor_grid[0, :] = 0
    corridor_grid.setflags(write=False)
    tiny_inst = replace(
        inst,
        grid=corridor_grid,
        start=(0, 0),
        delivery_stops=((0, 4),),
        toll_gates={(0, 2): 4},
        toll_budget=4,
    )
    v_short = validate_tool_call("plan_route", {"toll_budget": 2}, tiny_inst)
    assert not v_short.valid
    assert "Infeasible toll_budget=2" in v_short.format_error_message()


def test_validator_accepts_and_canonicalizes_valid_calls():
    inst = load_instance()
    v_plan = validate_tool_call(
        "plan_route",
        {
            "algorithm": "astar",
            "heuristic": "manhattan",
            "stops": [2, 1, 3],
            "strict_order": True,
            "avoid_terrains": ["ford"],
        },
        inst,
    )
    assert v_plan.valid
    assert v_plan.sanitized_args["algorithm"] == "A*"
    assert v_plan.sanitized_args["heuristic"] == "h_manhattan"
    assert v_plan.sanitized_args["resolved_stops"] == [
        inst.delivery_stops[1],
        inst.delivery_stops[0],
        inst.delivery_stops[2],
    ]

    v_inspect = validate_tool_call("inspect_tolls_and_jammers", {}, inst)
    assert v_inspect.valid


def test_tools_execute_stop_order_terrain_avoidance_simulation_and_twist_inspection():
    inst = load_instance()
    artifacts = ToolExecutionArtifacts()

    # 1. strict_order=[2, 1, 3] visits Stop #2 before Stop #1
    plan_summary = run_plan_route(
        inst,
        {
            "algorithm": "A*",
            "stops": [2, 1, 3],
            "strict_order": True,
        },
        artifacts=artifacts,
    )
    assert plan_summary["success"]
    sr = artifacts.last_search_result
    assert sr is not None
    idx_s2 = sr.path.index(inst.delivery_stops[1])
    idx_s1 = sr.path.index(inst.delivery_stops[0])
    idx_s3 = sr.path.index(inst.delivery_stops[2])
    assert idx_s2 < idx_s1
    assert idx_s2 < idx_s3

    # 2. avoid_terrains=["ford"] is feasible on de0537b9 and avoids every ford cell
    ford_idx = TERRAINS.index("ford")
    avoid_summary = run_plan_route(
        inst,
        {"algorithm": "UCS", "avoid_terrains": ["ford"]},
        artifacts=artifacts,
    )
    assert avoid_summary["success"]
    assert artifacts.last_search_result is not None
    assert all(
        int(inst.grid[r, c]) != ford_idx
        for r, c in artifacts.last_search_result.path
    )

    # 3. simulate with wind enabled produces valid SimulationResult timeline
    sim_summary = run_simulate(
        inst,
        {
            "algorithm": "A*",
            "stops": [2, 1, 3],
            "strict_order": True,
            "wind_enabled": True,
            "seed": 42,
        },
        artifacts=artifacts,
    )
    assert sim_summary["wind_enabled"] is True
    assert artifacts.last_simulation_result is not None
    assert artifacts.last_simulation_result.steps_taken >= 1

    # 4. inspect_tolls_and_jammers returns tolls, budget margin, and Signal Jammer towers
    insp_summary = run_inspect_tolls_and_jammers(
        inst,
        {"third_twist_enabled": True},
        artifacts=artifacts,
    )
    assert insp_summary["toll_gate_count"] == len(inst.toll_gates)
    assert insp_summary["toll_budget"] == inst.toll_budget
    assert insp_summary["jammers"]["enabled"] is True
    assert len(insp_summary["jammers"]["towers"]) >= 1
    assert insp_summary["route_analysis"] is not None


def test_offline_dispatcher_stop_order_wind_and_validator_comparison():
    inst = load_instance()

    res_ok = dispatch_command(
        "Deliver stop 2 first using A* with wind enabled",
        inst,
        use_validator=True,
        force_offline=True,
    )
    assert res_ok.mode == "offline-mock"
    assert res_ok.success
    assert res_ok.validation_failures == 0
    assert res_ok.tool_calls_count == 2
    assert res_ok.last_search_result is not None
    assert res_ok.last_simulation_result is not None
    idx_s2 = res_ok.last_search_result.path.index(inst.delivery_stops[1])
    idx_s1 = res_ok.last_search_result.path.index(inst.delivery_stops[0])
    assert idx_s2 < idx_s1
    assert any(step.validator_status == "PASSED" for step in res_ok.sra_trace)

    bad_prompt = "Plan route to (99, 99) with Dijkstra and toll budget -2"
    res_guarded = dispatch_command(
        bad_prompt, inst, use_validator=True, force_offline=True
    )
    assert not res_guarded.success
    assert res_guarded.validation_failures == 1
    assert len(res_guarded.execution_errors) == 0
    assert res_guarded.sra_trace[0].validator_status == "FAILED"

    res_raw = dispatch_command(
        bad_prompt, inst, use_validator=False, force_offline=True
    )
    assert not res_raw.success
    assert res_raw.validation_failures == 0
    assert len(res_raw.execution_errors) == 1
    assert res_raw.sra_trace[0].validator_status == "BYPASSED"


def test_injected_langchain_agent_self_corrects_via_validator_observation():
    inst = load_instance()

    class _FakeToolCallingModel:
        """Simulates Gemini hallucinating Dijkstra on round 1, then repairing after validator feedback."""

        def __init__(self) -> None:
            self.round = 0

        def bind_tools(self, tools):
            assert len(tools) == 3
            return self

        def invoke(self, messages):
            self.round += 1
            if self.round == 1:
                return AIMessage(
                    content="I will try planning the route using Dijkstra first.",
                    tool_calls=[
                        {
                            "name": "plan_route",
                            "args": {"algorithm": "Dijkstra", "stops": [2, 1, 3]},
                            "id": "call_1",
                        }
                    ],
                )
            if self.round == 2:
                # Confirm the validator diagnostic was passed back as a ToolMessage observation.
                assert isinstance(messages[-1], ToolMessage)
                assert "validation_error" in str(messages[-1].content)
                return AIMessage(
                    content="Validator rejected Dijkstra; switching to A* with stop 2 first.",
                    tool_calls=[
                        {
                            "name": "plan_route",
                            "args": {
                                "algorithm": "A*",
                                "stops": [2, 1, 3],
                                "strict_order": True,
                            },
                            "id": "call_2",
                        }
                    ],
                )
            return AIMessage(
                content="Successfully repaired route using A* visiting stop 2 first.",
                tool_calls=[],
            )

    res = dispatch_command(
        "Deliver stop 2 first",
        inst,
        use_validator=True,
        llm_client=_FakeToolCallingModel(),
    )
    assert res.mode == "injected-llm"
    assert res.success
    assert res.tool_calls_count == 2
    assert res.validation_failures == 1
    assert res.last_search_result is not None and res.last_search_result.success
    statuses = [step.validator_status for step in res.sra_trace]
    assert statuses == ["FAILED", "PASSED", "N/A"]


def test_llm_agent_has_no_ui_or_streamlit_dependency():
    pkg_dir = Path(__file__).resolve().parent.parent / "llm_agent"
    for py_file in pkg_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "import streamlit" not in text
        assert "from ui" not in text
