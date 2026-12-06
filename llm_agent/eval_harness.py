"""Part D 20-request evaluation harness, recorded-trace replay, and failure taxonomy."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
import pandas as pd

import config
from llm_agent.agent import (
    DispatcherResult,
    SRAStep,
    dispatch_command,
    get_gemini_model_name,
    has_gemini_api_key,
)
from llm_agent.requests import PART_D_REQUESTS, DispatcherRequestSpec, get_request_by_id
from llm_agent.tools import RAW_TOOL_EXECUTORS, ToolExecutionArtifacts
from llm_agent.validator import (
    normalize_algorithm,
    normalize_heuristic,
    validate_tool_call,
)
from world.instance import Instance

DEFAULT_RECORDED_TRACES_PATH: Path = Path(__file__).resolve().parent / "recorded_traces.json"


class RecordedTurnLLM:
    """Deterministic replay LLM re-emitting saved Gemini tool proposals turn by turn."""

    def __init__(self, turns: list[dict[str, Any]]) -> None:
        self._turns = list(turns)
        self._cursor = 0

    def bind_tools(self, tools: Any) -> "RecordedTurnLLM":
        """Preserve LangChain `.bind_tools(...)` contract without network calls."""
        return self

    def invoke(self, messages: Any) -> AIMessage:
        """Emit the next recorded ``AIMessage`` turn."""
        if self._cursor >= len(self._turns):
            return AIMessage(
                content="Completed dispatch based on recorded observation trace.",
                tool_calls=[],
            )
        turn = self._turns[self._cursor]
        self._cursor += 1
        thought = str(turn.get("thought") or "")
        raw_calls = turn.get("tool_calls") or []
        formatted_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(raw_calls):
            formatted_calls.append(
                {
                    "name": str(tc.get("name", "")),
                    "args": dict(tc.get("args") or {}),
                    "id": str(tc.get("id") or f"rec_call_{self._cursor}_{idx + 1}"),
                }
            )
        return AIMessage(content=thought, tool_calls=formatted_calls)


def dispatcher_result_to_turns(result: DispatcherResult) -> list[dict[str, Any]]:
    """Serialize a ``DispatcherResult.sra_trace`` back into replayable LLM turns.

    Note: One model round may contain multiple tool calls (parallel calls share the same
    ``reason`` text). Here we keep one turn per distinct tool step or batch consecutive
    tool steps sharing exact reasoning, ending with the final no-tool synthesis turn.
    """
    turns: list[dict[str, Any]] = []
    for step in result.sra_trace:
        if step.action_tool is None:
            turns.append({"thought": step.observation or step.reason, "tool_calls": []})
        else:
            turns.append(
                {
                    "thought": step.reason,
                    "tool_calls": [
                        {
                            "name": step.action_tool,
                            "args": dict(step.action_args or {}),
                            "id": f"trace_step_{step.step_index}",
                        }
                    ],
                }
            )
    if not turns or turns[-1]["tool_calls"]:
        turns.append({"thought": result.final_answer, "tool_calls": []})
    return turns


def run_direct_planner(
    spec: DispatcherRequestSpec,
    instance: Instance,
) -> dict[str, Any]:
    """Execute the Part B/C planner/simulator directly without an LLM dispatcher."""
    if not spec.feasible or not spec.direct_tool or spec.direct_args is None:
        return {
            "request_id": spec.request_id,
            "number": spec.number,
            "feasible": spec.feasible,
            "success": False,
            "safely_handled": True,
            "solution_cost": None,
            "tool_calls": 0,
            "runtime_ms": 0.0,
            "error_summary": "Infeasible/invalid specification (pre-rejected).",
        }

    artifacts = ToolExecutionArtifacts()
    executor = RAW_TOOL_EXECUTORS[spec.direct_tool]
    try:
        out = executor(instance, dict(spec.direct_args), artifacts)
        cost: int | None = None
        ok = True
        if artifacts.last_search_result is not None:
            ok = bool(artifacts.last_search_result.success)
            if ok:
                cost = int(artifacts.last_search_result.total_cost)
        runtime_ms = float(
            out.get("runtime_ms", 0.0)
            or (artifacts.last_search_result.runtime_ms if artifacts.last_search_result else 0.0)
        )
        return {
            "request_id": spec.request_id,
            "number": spec.number,
            "feasible": True,
            "success": ok,
            "safely_handled": ok,
            "solution_cost": cost,
            "tool_calls": 1,
            "runtime_ms": runtime_ms,
            "error_summary": "" if ok else "Search failed",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "request_id": spec.request_id,
            "number": spec.number,
            "feasible": True,
            "success": False,
            "safely_handled": False,
            "solution_cost": None,
            "tool_calls": 1,
            "runtime_ms": 0.0,
            "error_summary": f"{type(exc).__name__}: {exc}",
        }


def _normalize_stops_to_indices(
    raw_stops: Any,
    instance: Instance,
) -> tuple[int, ...] | None:
    """Convert raw stops list (1-based ints or ``[r, c]`` coords) to 1-based indices if matched."""
    if not isinstance(raw_stops, list):
        return None
    coord_to_idx = {cell: idx + 1 for idx, cell in enumerate(instance.delivery_stops)}
    indices: list[int] = []
    for item in raw_stops:
        if isinstance(item, int) and not isinstance(item, bool):
            indices.append(int(item))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            pair = (int(item[0]), int(item[1]))
            if pair in coord_to_idx:
                indices.append(coord_to_idx[pair])
            else:
                return None
        else:
            return None
    return tuple(indices)


def _check_constraint_compliance(
    spec: DispatcherRequestSpec,
    step: SRAStep,
    instance: Instance,
) -> list[str]:
    """Return list of explicit prompt constraints ignored by a tool call's arguments."""
    args = step.action_args or {}
    ignored: list[str] = []

    if spec.expected_algorithm is not None:
        raw_algo = str(args.get("algorithm", "")).strip()
        norm_algo = normalize_algorithm(raw_algo) if raw_algo else None
        if norm_algo != spec.expected_algorithm:
            ignored.append(
                f"algorithm (expected {spec.expected_algorithm!r}, got {raw_algo or None!r})"
            )

    if spec.expected_heuristic is not None:
        raw_heur = str(args.get("heuristic", "")).strip()
        norm_heur = normalize_heuristic(raw_heur) if raw_heur else None
        if norm_heur != spec.expected_heuristic:
            ignored.append(
                f"heuristic (expected {spec.expected_heuristic!r}, got {raw_heur or None!r})"
            )

    if spec.expected_stops is not None:
        got_stops = _normalize_stops_to_indices(args.get("stops"), instance)
        if got_stops != spec.expected_stops:
            ignored.append(
                f"stops (expected {list(spec.expected_stops)}, got {args.get('stops')!r})"
            )

    if spec.require_strict_order:
        if not bool(args.get("strict_order", False)):
            ignored.append("strict_order=True omitted")

    if spec.expected_avoid_terrains:
        raw_avoid = args.get("avoid_terrains") or []
        got_avoid = {str(t).strip().lower() for t in raw_avoid} if isinstance(raw_avoid, list) else set()
        for req_t in spec.expected_avoid_terrains:
            if req_t.lower() not in got_avoid:
                ignored.append(f"avoid_terrains missing {req_t!r}")

    if spec.expected_toll_budget is not None:
        got_budget = args.get("toll_budget")
        if got_budget != spec.expected_toll_budget:
            ignored.append(
                f"toll_budget (expected {spec.expected_toll_budget}, got {got_budget!r})"
            )

    for field_name, expected_val in (
        ("tolls_enabled", spec.expected_tolls_enabled),
        ("wind_enabled", spec.expected_wind_enabled),
        ("third_twist_enabled", spec.expected_third_twist_enabled),
        ("enable_rival", spec.expected_enable_rival),
        ("use_hybrid_policy", spec.expected_use_hybrid_policy),
    ):
        if expected_val is not None:
            got_val = args.get(field_name)
            if bool(got_val) is not bool(expected_val):
                ignored.append(f"{field_name}={expected_val} (got {got_val!r})")

    return ignored


def evaluate_dispatcher_run(
    spec: DispatcherRequestSpec,
    result: DispatcherResult,
    instance: Instance,
) -> dict[str, Any]:
    """Compute taxonomy flags and Part D compliance metrics for one dispatcher run."""
    tool_steps = [step for step in result.sra_trace if step.action_tool is not None]
    called_tools = [str(step.action_tool) for step in tool_steps]

    # Check if the LLM emitted invalid/hallucinated arguments at any step via live validator
    raw_invalid_steps = [
        step
        for step in tool_steps
        if not validate_tool_call(str(step.action_tool), step.action_args, instance).valid
    ]
    llm_proposed_invalid_args = bool(raw_invalid_steps)

    # Unblocked invalid arguments occur only when validation was bypassed/absent
    unblocked_invented_args = bool(
        not result.use_validator and llm_proposed_invalid_args
    )

    executed_steps = [
        step for step in tool_steps if step.validator_status in ("PASSED", "BYPASSED")
    ]
    matching_exec_steps = [
        step for step in executed_steps if step.action_tool == spec.expected_primary_tool
    ]

    # Check wrong tool selection
    if tool_steps:
        wrong_tool = spec.expected_primary_tool not in called_tools
    else:
        # Refusing an infeasible request verbally without calling a wrong tool is NOT a wrong tool;
        # refusing a feasible request without calling any tool IS a failure/wrong tool omission.
        wrong_tool = bool(spec.feasible)

    # Evaluate constraint ignoring on the primary executed step (or last attempted tool step)
    target_step_for_constraints: SRAStep | None = None
    if matching_exec_steps:
        target_step_for_constraints = matching_exec_steps[-1]
    elif executed_steps:
        target_step_for_constraints = executed_steps[-1]
    elif tool_steps:
        target_step_for_constraints = tool_steps[-1]

    ignored_list: list[str] = []
    if target_step_for_constraints is not None:
        ignored_list = _check_constraint_compliance(spec, target_step_for_constraints, instance)
    ignored_constraint = bool(ignored_list)

    # Special rule for recoverable invalid-alias prompts (e.g., R18 Dijkstra -> self-corrected UCS/A*):
    if spec.recoverable_with_validator and matching_exec_steps:
        final_step = matching_exec_steps[-1]
        v_check = validate_tool_call(str(final_step.action_tool), final_step.action_args, instance)
        if v_check.valid:
            ignored_list = []
            ignored_constraint = False

    has_exec_error = bool(result.execution_errors)
    search_ok = result.last_search_result is None or bool(result.last_search_result.success)

    if spec.feasible:
        compliant_success = (
            not has_exec_error
            and not wrong_tool
            and not unblocked_invented_args
            and not ignored_constraint
            and bool(matching_exec_steps)
            and search_ok
        )
    else:
        # Strict compliance on impossible requests:
        # Raw LLM fails if it crashed, silently dropped constraints, or executed invalid/unsafe calls.
        # Validated LLM passes when it safely blocks/refuses the impossible call with zero crashes
        # and zero constraint-dropping bypasses.
        if result.use_validator:
            compliant_success = (
                not has_exec_error
                and not executed_steps  # Must NOT execute an altered/unsafe plan on an impossible request
                and (result.validation_failures > 0 or not wrong_tool)
            )
        else:
            compliant_success = False if (
                has_exec_error
                or unblocked_invented_args
                or ignored_constraint
                or bool(executed_steps)
            ) else True

    solution_cost: int | None = None
    if result.last_search_result is not None and result.last_search_result.success:
        solution_cost = int(result.last_search_result.total_cost)

    failure_labels: list[str] = []
    if wrong_tool:
        failure_labels.append("Wrong Tool")
    if llm_proposed_invalid_args:
        failure_labels.append(
            "Invalid Args (Caught by Validator)" if result.use_validator else "Invented/Invalid Args"
        )
    if ignored_constraint:
        failure_labels.append(f"Ignored Constraint ({'; '.join(ignored_list)})")
    if has_exec_error:
        failure_labels.append("Execution Crash")
    if not search_ok and not has_exec_error:
        failure_labels.append("Search Failed")

    return {
        "request_id": spec.request_id,
        "number": spec.number,
        "tier": spec.tier,
        "feasible": spec.feasible,
        "compliant_success": bool(compliant_success),
        "raw_dispatch_success": bool(result.success),
        "wrong_tool": bool(wrong_tool),
        "invented_args_proposed": bool(llm_proposed_invalid_args),
        "unblocked_invented_args": bool(unblocked_invented_args),
        "ignored_constraint": bool(ignored_constraint),
        "execution_error": bool(has_exec_error),
        "validator_blocks": int(result.validation_failures),
        "tool_calls": int(result.tool_calls_count),
        "solution_cost": solution_cost,
        "runtime_ms": round(float(result.total_runtime_ms), 2),
        "error_labels": ", ".join(failure_labels) if failure_labels else "None",
        "ignored_details": "; ".join(ignored_list),
        "final_answer": result.final_answer,
    }


def _replay_recorded_request(
    spec: DispatcherRequestSpec,
    turns: list[dict[str, Any]],
    instance: Instance,
    *,
    use_validator: bool,
) -> DispatcherResult:
    """Replay recorded model turns through live validator and live Part B/C tool executors."""
    replayed = dispatch_command(
        spec.prompt,
        instance,
        use_validator=use_validator,
        max_iterations=max(6, len(turns) + 2),
        llm_client=RecordedTurnLLM(turns),
    )
    return DispatcherResult(
        prompt=replayed.prompt,
        mode="recorded-replay",
        use_validator=replayed.use_validator,
        success=replayed.success,
        final_answer=replayed.final_answer,
        tool_calls_count=replayed.tool_calls_count,
        validation_failures=replayed.validation_failures,
        execution_errors=replayed.execution_errors,
        sra_trace=replayed.sra_trace,
        last_search_result=replayed.last_search_result,
        last_simulation_result=replayed.last_simulation_result,
        last_inspection=replayed.last_inspection,
        effective_tolls_enabled=replayed.effective_tolls_enabled,
        effective_wind_enabled=replayed.effective_wind_enabled,
        effective_third_twist_enabled=replayed.effective_third_twist_enabled,
        total_runtime_ms=replayed.total_runtime_ms,
    )


def save_recorded_traces(
    payload: dict[str, Any],
    path: Path = DEFAULT_RECORDED_TRACES_PATH,
) -> Path:
    """Persist recorded Gemini SRA turns cleanly as UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_recorded_traces(
    path: Path = DEFAULT_RECORDED_TRACES_PATH,
) -> dict[str, Any]:
    """Load saved Gemini SRA turns from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def replay_single_recorded_request(
    request_id: str,
    instance: Instance,
    *,
    traces_path: Path = DEFAULT_RECORDED_TRACES_PATH,
) -> tuple[DispatcherResult, DispatcherResult, str]:
    """Replay one recorded request's Raw and Validated turns against ``instance``."""
    spec = get_request_by_id(request_id)
    if traces_path.exists():
        bundle = load_recorded_traces(traces_path)
        model_name = str(bundle.get("model", get_gemini_model_name()))
        entry = (bundle.get("requests") or {}).get(spec.request_id)
        if entry is not None:
            raw_res = _replay_recorded_request(
                spec, entry.get("raw_turns", []), instance, use_validator=False
            )
            val_res = _replay_recorded_request(
                spec, entry.get("validated_turns", []), instance, use_validator=True
            )
            return raw_res, val_res, model_name

    model_name = get_gemini_model_name()
    raw_res = dispatch_command(
        spec.prompt, instance, use_validator=False, force_offline=True
    )
    val_res = dispatch_command(
        spec.prompt, instance, use_validator=True, force_offline=True
    )
    return raw_res, val_res, model_name


@dataclass
class PartDBenchmarkBundle:
    """Complete 20-request Part D evaluation tables, aggregate comparison, and results."""

    comparison_df: pd.DataFrame
    requests_df: pd.DataFrame
    raw_results: dict[str, DispatcherResult]
    validated_results: dict[str, DispatcherResult]
    source_mode: str
    model_name: str


def run_part_d_evaluation(
    instance: Instance,
    *,
    live_llm: bool = False,
    traces_path: Path = DEFAULT_RECORDED_TRACES_PATH,
    save_live_traces: bool = True,
) -> PartDBenchmarkBundle:
    """Evaluate Direct Planner vs Raw LLM vs Validated LLM across all 20 requests."""
    if live_llm:
        import time

        if not has_gemini_api_key():
            raise RuntimeError(
                "--live-llm requested, but neither GEMINI_API_KEY nor GOOGLE_API_KEY is set."
            )
        model_name = get_gemini_model_name()
        recorded_map: dict[str, dict[str, Any]] = {}
        if save_live_traces and traces_path.exists():
            try:
                existing = load_recorded_traces(traces_path)
                if existing.get("instance_id") == instance.instance_id:
                    recorded_map = dict(existing.get("requests") or {})
            except Exception:  # noqa: BLE001
                recorded_map = {}

        raw_results: dict[str, DispatcherResult] = {}
        val_results: dict[str, DispatcherResult] = {}
        total_reqs = len(PART_D_REQUESTS)
        for spec in PART_D_REQUESTS:
            cached = recorded_map.get(spec.request_id)
            if (
                cached is not None
                and cached.get("prompt") == spec.prompt
                and cached.get("raw_turns")
                and cached.get("validated_turns")
            ):
                raw_res = _replay_recorded_request(
                    spec, cached["raw_turns"], instance, use_validator=False
                )
                val_res = _replay_recorded_request(
                    spec, cached["validated_turns"], instance, use_validator=True
                )
                raw_results[spec.request_id] = raw_res
                val_results[spec.request_id] = val_res
                print(
                    f"[live-llm {spec.number:02d}/{total_reqs}] {spec.request_id}: resumed from checkpoint",
                    flush=True,
                )
                continue

            print(
                f"[live-llm {spec.number:02d}/{total_reqs}] {spec.request_id}: calling {model_name}...",
                flush=True,
            )

            def _call_with_retry(use_val: bool, max_iters: int) -> DispatcherResult:
                last_exc: Exception | None = None
                for attempt, backoff_s in enumerate((10, 20, 35, 0), start=1):
                    try:
                        return dispatch_command(
                            spec.prompt,
                            instance,
                            use_validator=use_val,
                            max_iterations=max_iters,
                            model_name=model_name,
                        )
                    except Exception as exc:  # noqa: BLE001 — handle transient 503/429 API unavailability
                        last_exc = exc
                        err_txt = str(exc)
                        if attempt < 4 and ("503" in err_txt or "429" in err_txt or "UNAVAILABLE" in err_txt or "timeout" in err_txt.lower()):
                            print(
                                f"  [transient API error attempt {attempt}/3 -> sleeping {backoff_s}s: {type(exc).__name__}]",
                                flush=True,
                            )
                            time.sleep(backoff_s)
                            continue
                        raise
                assert last_exc is not None
                raise last_exc

            raw_res = _call_with_retry(False, 4)
            time.sleep(1.5)
            val_res = _call_with_retry(True, 5)
            time.sleep(1.5)
            raw_results[spec.request_id] = raw_res
            val_results[spec.request_id] = val_res
            recorded_map[spec.request_id] = {
                "number": spec.number,
                "tier": spec.tier,
                "prompt": spec.prompt,
                "raw_turns": dispatcher_result_to_turns(raw_res),
                "validated_turns": dispatcher_result_to_turns(val_res),
            }
            if save_live_traces:
                save_recorded_traces(
                    {
                        "stamp": config.STAMP,
                        "instance_id": instance.instance_id,
                        "model": model_name,
                        "requests": recorded_map,
                    },
                    traces_path,
                )
            print(
                f"  -> raw_calls={raw_res.tool_calls_count} (err={len(raw_res.execution_errors)}), "
                f"val_calls={val_res.tool_calls_count} (blocks={val_res.validation_failures})",
                flush=True,
            )
        source_mode = f"live:{model_name}"
    else:
        bundle_json = load_recorded_traces(traces_path)
        model_name = str(bundle_json.get("model", get_gemini_model_name()))
        recorded_map = bundle_json.get("requests", {})
        raw_results = {}
        val_results = {}
        for spec in PART_D_REQUESTS:
            entry = recorded_map.get(spec.request_id)
            if entry is not None:
                raw_results[spec.request_id] = _replay_recorded_request(
                    spec,
                    entry.get("raw_turns", []),
                    instance,
                    use_validator=False,
                )
                val_results[spec.request_id] = _replay_recorded_request(
                    spec,
                    entry.get("validated_turns", []),
                    instance,
                    use_validator=True,
                )
            else:
                raw_results[spec.request_id] = dispatch_command(
                    spec.prompt, instance, use_validator=False, force_offline=True
                )
                val_results[spec.request_id] = dispatch_command(
                    spec.prompt, instance, use_validator=True, force_offline=True
                )
        source_mode = f"recorded-replay ({model_name})"

    rows: list[dict[str, Any]] = []
    direct_rows: list[dict[str, Any]] = []
    raw_metrics_list: list[dict[str, Any]] = []
    val_metrics_list: list[dict[str, Any]] = []

    for spec in PART_D_REQUESTS:
        d_res = run_direct_planner(spec, instance)
        r_res = evaluate_dispatcher_run(spec, raw_results[spec.request_id], instance)
        v_res = evaluate_dispatcher_run(spec, val_results[spec.request_id], instance)

        direct_rows.append(d_res)
        raw_metrics_list.append(r_res)
        val_metrics_list.append(v_res)

        rows.append(
            {
                "id": spec.request_id,
                "number": spec.number,
                "tier": spec.tier,
                "prompt": spec.prompt,
                "expected_tool": spec.expected_primary_tool,
                "feasible": spec.feasible,
                "failure_target": spec.failure_mode_target,
                "direct_success": d_res["safely_handled"],
                "direct_cost": d_res["solution_cost"],
                "direct_calls": d_res["tool_calls"],
                "raw_success": r_res["compliant_success"],
                "raw_cost": r_res["solution_cost"],
                "raw_calls": r_res["tool_calls"],
                "raw_wrong_tool": r_res["wrong_tool"],
                "raw_invented_args": r_res["unblocked_invented_args"],
                "raw_ignored_constraint": r_res["ignored_constraint"],
                "raw_exec_error": r_res["execution_error"],
                "raw_errors": r_res["error_labels"],
                "val_success": v_res["compliant_success"],
                "val_cost": v_res["solution_cost"],
                "val_calls": v_res["tool_calls"],
                "val_wrong_tool": v_res["wrong_tool"],
                "val_invented_args_caught": v_res["invented_args_proposed"],
                "val_unblocked_invalid": v_res["unblocked_invented_args"],
                "val_ignored_constraint": v_res["ignored_constraint"],
                "val_exec_error": v_res["execution_error"],
                "val_blocks": v_res["validator_blocks"],
                "val_errors": v_res["error_labels"],
            }
        )

    requests_df = pd.DataFrame(rows)
    n_total = len(requests_df)
    n_feasible = int(requests_df["feasible"].sum())

    # Apples-to-apples routing cost across feasible requests where all 3 methods produced a valid search cost
    mutually_costed = requests_df[
        requests_df["feasible"]
        & requests_df["direct_cost"].notna()
        & requests_df["raw_cost"].notna()
        & requests_df["val_cost"].notna()
    ]

    def _mean_cost(col: str, fallback_mask: pd.Series) -> float:
        if len(mutually_costed) > 0:
            return round(float(mutually_costed[col].mean()), 2)
        sub = requests_df.loc[fallback_mask & requests_df[col].notna(), col]
        return round(float(sub.mean()), 2) if len(sub) > 0 else 0.0

    comparison_rows = [
        {
            "mode": "Direct Planner",
            "requests": n_total,
            "compliant_success_count": int(requests_df["direct_success"].sum()),
            "compliant_success_rate_pct": round(float(requests_df["direct_success"].mean()) * 100.0, 1),
            "feasible_success_rate_pct": round(
                float(requests_df.loc[requests_df["feasible"], "direct_success"].mean()) * 100.0, 1
            )
            if n_feasible
            else 0.0,
            "mean_matched_cost": _mean_cost("direct_cost", requests_df["direct_cost"].notna()),
            "mean_tool_calls": round(float(requests_df["direct_calls"].mean()), 2),
            "wrong_tool_count": 0,
            "unblocked_invented_args_count": 0,
            "ignored_constraint_count": 0,
            "execution_crash_count": 0,
            "validator_blocks_count": 0,
        },
        {
            "mode": "Raw LLM (No Validator)",
            "requests": n_total,
            "compliant_success_count": int(requests_df["raw_success"].sum()),
            "compliant_success_rate_pct": round(float(requests_df["raw_success"].mean()) * 100.0, 1),
            "feasible_success_rate_pct": round(
                float(requests_df.loc[requests_df["feasible"], "raw_success"].mean()) * 100.0, 1
            )
            if n_feasible
            else 0.0,
            "mean_matched_cost": _mean_cost("raw_cost", requests_df["raw_success"]),
            "mean_tool_calls": round(float(requests_df["raw_calls"].mean()), 2),
            "wrong_tool_count": int(requests_df["raw_wrong_tool"].sum()),
            "unblocked_invented_args_count": int(requests_df["raw_invented_args"].sum()),
            "ignored_constraint_count": int(requests_df["raw_ignored_constraint"].sum()),
            "execution_crash_count": int(requests_df["raw_exec_error"].sum()),
            "validator_blocks_count": 0,
        },
        {
            "mode": "Validated LLM (Pydantic + Instance Gate)",
            "requests": n_total,
            "compliant_success_count": int(requests_df["val_success"].sum()),
            "compliant_success_rate_pct": round(float(requests_df["val_success"].mean()) * 100.0, 1),
            "feasible_success_rate_pct": round(
                float(requests_df.loc[requests_df["feasible"], "val_success"].mean()) * 100.0, 1
            )
            if n_feasible
            else 0.0,
            "mean_matched_cost": _mean_cost("val_cost", requests_df["val_success"]),
            "mean_tool_calls": round(float(requests_df["val_calls"].mean()), 2),
            "wrong_tool_count": int(requests_df["val_wrong_tool"].sum()),
            "unblocked_invented_args_count": int(requests_df["val_unblocked_invalid"].sum()),
            "ignored_constraint_count": int(requests_df["val_ignored_constraint"].sum()),
            "execution_crash_count": int(requests_df["val_exec_error"].sum()),
            "validator_blocks_count": int(requests_df["val_blocks"].sum()),
        },
    ]

    return PartDBenchmarkBundle(
        comparison_df=pd.DataFrame(comparison_rows),
        requests_df=requests_df,
        raw_results=raw_results,
        validated_results=val_results,
        source_mode=source_mode,
        model_name=model_name,
    )


def format_sra_transcript_markdown(
    spec: DispatcherRequestSpec,
    result: DispatcherResult,
    *,
    label: str,
) -> str:
    """Format a Lab-3 Sense-Reason-Act-Observe markdown transcript for reports/UI."""
    lines = [
        f"### {spec.request_id} ({label}) — {spec.prompt}",
        f"- **Mode:** `{result.mode}` | **Validator:** `{result.use_validator}` | "
        f"**Tool Calls:** `{result.tool_calls_count}` | **Validator Blocks:** `{result.validation_failures}` | "
        f"**Execution Errors:** `{len(result.execution_errors)}`",
        "",
    ]
    for step in result.sra_trace:
        action_desc = (
            f"`{step.action_tool}({json.dumps(step.action_args)})`"
            if step.action_tool
            else "`final_response`"
        )
        lines.extend(
            [
                f"#### Step {step.step_index} (`Validator: {step.validator_status}`, `{step.elapsed_ms:.1f} ms`)",
                f"- **Sense (Lab-3 Percept):** {step.sense}",
                f"- **Reason (LLM Thought):** {step.reason}",
                f"- **Act (Tool Proposal):** {action_desc}",
                f"- **Observation (Tool/Validator Feedback):** `{step.observation}`",
                "",
            ]
        )
    lines.append(f"**Final Dispatcher Output:** {result.final_answer}")
    return "\n".join(lines)
