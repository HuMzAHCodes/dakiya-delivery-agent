"""LangChain Gemini dispatcher and deterministic offline SRA fallback (Part D)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from llm_agent.tools import (
    RAW_TOOL_EXECUTORS,
    ToolExecutionArtifacts,
    build_langchain_tools,
)
from llm_agent.validator import SUPPORTED_TERRAINS, validate_tool_call
from search.problem import SearchResult
from world.instance import Instance
from world.simulator import SimulationResult


DEFAULT_GEMINI_MODEL: str = "gemini-3.1-flash-lite"


@dataclass(frozen=True)
class SRAStep:
    """One Sense-Reason-Act-Observe cycle step recorded during dispatch."""

    step_index: int
    sense: str
    reason: str
    action_tool: str | None
    action_args: dict[str, Any]
    validator_status: str
    validator_errors: tuple[str, ...]
    observation: str
    elapsed_ms: float


DEFAULT_GEMINI_MODEL: str = "gemini-3.1-flash-lite"


@dataclass(frozen=True)
class DispatcherResult:
    """Complete output, metrics, SRA trace, and 3D artifacts from a dispatcher run."""

    prompt: str
    mode: str
    use_validator: bool
    success: bool
    final_answer: str
    tool_calls_count: int
    validation_failures: int
    execution_errors: tuple[str, ...]
    sra_trace: tuple[SRAStep, ...]
    last_search_result: SearchResult | None = None
    last_simulation_result: SimulationResult | None = None
    last_inspection: dict[str, Any] | None = None
    effective_tolls_enabled: bool | None = None
    effective_wind_enabled: bool | None = None
    effective_third_twist_enabled: bool | None = None
    total_runtime_ms: float = 0.0


def build_system_prompt(instance: Instance) -> str:
    """Build system context grounding Gemini in Dakiya's instance and Part D tools."""
    stops_desc = ", ".join(
        f"Stop {idx + 1}={list(cell)}" for idx, cell in enumerate(instance.delivery_stops)
    )
    return (
        "You are Dakiya's autonomous delivery dispatcher.\n"
        f"Instance ID: {instance.instance_id} | Grid: {instance.grid_size}x{instance.grid_size} | "
        f"Depot start: {list(instance.start)} | Stops: [{stops_desc}]\n"
        f"Active twists: toll_gates={len(instance.toll_gates)} (budget={instance.toll_budget}), "
        f"wind_dir={list(instance.wind_direction)} (p={instance.wind_probability:.2f}), "
        f"slip_probability={instance.slip_probability:.2f}, "
        f"jammer_towers={len(instance.jammer_towers)}.\n"
        "Supported Part B algorithms: BFS, UCS, DLS, IDS, Greedy Best-First, A*, Weighted A*.\n"
        f"Supported heuristics: h_manhattan, h_farthest, h_dakiya.\n"
        f"Supported terrains: {', '.join(SUPPORTED_TERRAINS)}.\n"
        "Tools available:\n"
        "- plan_route: plan a multi-stop route (use 1-based indices e.g. stops=[2, 1, 3] or None for all stops; "
        "do NOT split [row, col] pairs into flat integers; set strict_order=True when order is specified).\n"
        "- simulate: run stochastic simulation under slips, wind drift, tolls, jammers, and optional Interceptor rival "
        "(leave route_cells=None so the simulator plans obstacle-free trajectories automatically).\n"
        "- inspect_tolls_and_jammers: inspect toll gates, min required toll vs budget, wind, and jammer zones.\n"
        "Call only the tool(s) directly requested by the user. In each turn, state concise reasoning before emitting tool calls. "
        "If the user names an explicit constraint (specific algorithm, heuristic, terrain avoidance, waypoint, or negative/invalid parameter), "
        "faithfully pass the user's exact constraint—never silently drop constraints or swap impossible waypoints. "
        "If the validator blocks a request because a hard constraint (terrain avoidance, negative budget, blocked waypoint, nonexistent stop) "
        "is infeasible or invalid on this instance, DO NOT retry without that constraint; stop and explain clearly why the request cannot be fulfilled."
    )


def get_gemini_api_key() -> str:
    """Return configured Gemini API key from ``GEMINI_API_KEY`` or ``GOOGLE_API_KEY``."""
    load_dotenv(override=False)
    for var_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = (os.getenv(var_name) or "").strip()
        if val:
            return val
    return ""


def get_gemini_model_name(override: str | None = None) -> str:
    """Return active Gemini model identifier, defaulting to ``gemini-3.1-flash-lite``."""
    load_dotenv(override=False)
    if override and override.strip():
        return override.strip()
    env_model = (os.getenv("GEMINI_MODEL") or "").strip()
    return env_model or DEFAULT_GEMINI_MODEL


def has_gemini_api_key() -> bool:
    """Return True if a non-empty Gemini API key is configured in env or ``.env``."""
    return bool(get_gemini_api_key())


def _build_sense_summary(instance: Instance, last_obs: str | None) -> str:
    """Format the Lab-3 Sense percept visible at the start of an iteration."""
    base = (
        f"Grid={instance.grid_size}x{instance.grid_size}, Depot={instance.start}, "
        f"Stops={len(instance.delivery_stops)}, TollBudget={instance.toll_budget}, "
        f"Slip={instance.slip_probability:.2f}, WindP={instance.wind_probability:.2f}"
    )
    if not last_obs:
        return base
    trimmed = last_obs if len(last_obs) <= 180 else f"{last_obs[:177]}..."
    return f"{base} | LastObservation={trimmed}"


def _execute_tool_with_gate(
    *,
    tool_name: str,
    raw_args: dict[str, Any],
    instance: Instance,
    use_validator: bool,
    artifacts: ToolExecutionArtifacts,
) -> tuple[str, tuple[str, ...], str, str | None]:
    """Run validator gate (when enabled) followed by tool execution; return observation JSON."""
    if use_validator:
        v_res = validate_tool_call(tool_name, raw_args, instance)
        if not v_res.valid:
            obs_payload = {
                "validation_error": True,
                "tool": tool_name,
                "message": v_res.format_error_message(),
                "valid_stops": [list(s) for s in instance.delivery_stops],
                "grid_bounds": [0, instance.grid_size - 1],
                "instance_toll_budget": instance.toll_budget,
            }
            return (
                "FAILED",
                v_res.errors,
                json.dumps(obs_payload),
                None,
            )
        exec_args = v_res.sanitized_args
        v_status = "PASSED"
    else:
        exec_args = dict(raw_args)
        v_status = "BYPASSED"

    executor = RAW_TOOL_EXECUTORS.get(tool_name)
    if executor is None:
        err_msg = f"Unknown tool {tool_name!r}; cannot execute."
        return v_status, (), json.dumps({"execution_error": err_msg}), err_msg

    try:
        result = executor(instance, exec_args, artifacts)
        return v_status, (), json.dumps(result), None
    except Exception as exc:  # noqa: BLE001 — unvalidated raw mode explicitly captures runtime tool crashes
        err_msg = f"{type(exc).__name__}: {exc}"
        return v_status, (), json.dumps({"execution_error": err_msg}), err_msg


def _extract_ai_reasoning(ai_message: AIMessage) -> str:
    """Extract clean human-readable Thought text from an AIMessage across response shapes."""
    content = ai_message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return " ".join(parts).strip()
    return str(content or "").strip()


def _run_tool_calling_agent(
    *,
    prompt: str,
    instance: Instance,
    use_validator: bool,
    llm_with_tools: Any,
    mode_label: str,
    max_iterations: int,
) -> DispatcherResult:
    """Execute a multi-step LangChain tool-calling Sense-Reason-Act loop."""
    t0 = time.perf_counter()
    artifacts = ToolExecutionArtifacts()
    trace: list[SRAStep] = []
    exec_errors: list[str] = []
    tool_calls_count = 0
    validation_failures = 0
    last_obs: str | None = None

    messages: list[Any] = [
        SystemMessage(content=build_system_prompt(instance)),
        HumanMessage(content=prompt),
    ]
    final_answer = ""

    for _ in range(max_iterations):
        step_t0 = time.perf_counter()
        sense_text = _build_sense_summary(instance, last_obs)
        ai_msg: AIMessage = llm_with_tools.invoke(messages)
        messages.append(ai_msg)

        thought = _extract_ai_reasoning(ai_msg)
        calls = getattr(ai_msg, "tool_calls", None) or []

        if not calls:
            final_answer = thought or "Completed dispatch without further tool calls."
            trace.append(
                SRAStep(
                    step_index=len(trace) + 1,
                    sense=sense_text,
                    reason=thought or "All constraints satisfied; formulating final answer.",
                    action_tool=None,
                    action_args={},
                    validator_status="N/A",
                    validator_errors=(),
                    observation=final_answer,
                    elapsed_ms=(time.perf_counter() - step_t0) * 1000.0,
                )
            )
            break

        for tc in calls:
            tool_name = str(tc.get("name", ""))
            raw_args = dict(tc.get("args") or {})
            tc_id = str(tc.get("id") or f"call_{tool_calls_count + 1}")
            tool_calls_count += 1

            v_status, v_errs, obs_json, exec_err = _execute_tool_with_gate(
                tool_name=tool_name,
                raw_args=raw_args,
                instance=instance,
                use_validator=use_validator,
                artifacts=artifacts,
            )
            if v_status == "FAILED":
                validation_failures += 1
            if exec_err is not None:
                exec_errors.append(exec_err)

            last_obs = obs_json
            messages.append(ToolMessage(content=obs_json, tool_call_id=tc_id))
            trace.append(
                SRAStep(
                    step_index=len(trace) + 1,
                    sense=sense_text,
                    reason=thought or f"Invoke {tool_name} based on user dispatcher request.",
                    action_tool=tool_name,
                    action_args=raw_args,
                    validator_status=v_status,
                    validator_errors=v_errs,
                    observation=obs_json,
                    elapsed_ms=(time.perf_counter() - step_t0) * 1000.0,
                )
            )
    else:
        final_answer = (
            "Reached maximum Sense-Reason-Act iteration budget before final synthesis."
        )

    has_successful_tool = any(
        (step.action_tool is not None and step.validator_status in ("PASSED", "BYPASSED"))
        for step in trace
    )
    search_ok = artifacts.last_search_result is None or artifacts.last_search_result.success
    success = (not exec_errors) and search_ok and (has_successful_tool or bool(final_answer))
    if validation_failures > 0 and not has_successful_tool:
        success = False

    return DispatcherResult(
        prompt=prompt,
        mode=mode_label,
        use_validator=use_validator,
        success=success,
        final_answer=final_answer,
        tool_calls_count=tool_calls_count,
        validation_failures=validation_failures,
        execution_errors=tuple(exec_errors),
        sra_trace=tuple(trace),
        last_search_result=artifacts.last_search_result,
        last_simulation_result=artifacts.last_simulation_result,
        last_inspection=artifacts.last_inspection,
        effective_tolls_enabled=artifacts.effective_tolls_enabled,
        effective_wind_enabled=artifacts.effective_wind_enabled,
        effective_third_twist_enabled=artifacts.effective_third_twist_enabled,
        total_runtime_ms=(time.perf_counter() - t0) * 1000.0,
    )


def _parse_offline_tool_plan(prompt: str, instance: Instance) -> list[dict[str, Any]]:
    """Deterministic NL command parser producing tool proposals for offline mode."""
    lower = prompt.lower()

    # 1. Algorithm detection (including invalid algorithms when user explicitly asks for them)
    algorithm = "A*"
    explicit_algo_patterns: list[tuple[str, str]] = [
        (r"\bweighted\s*a\*|\bwastar\b|\bwa\*", "Weighted A*"),
        (r"\ba\*|\bastar\b", "A*"),
        (r"\bgreedy\b", "Greedy"),
        (r"\bucs\b|uniform[\s-]cost", "UCS"),
        (r"\bbfs\b|breadth[\s-]first", "BFS"),
        (r"\bdls\b|depth[\s-]limited", "DLS"),
        (r"\bids\b|iterative[\s-]deepening", "IDS"),
        (r"\bdijkstra\b", "Dijkstra"),
        (r"\bdfs\b", "DFS"),
        (r"\brrt\*|\brrt\b", "RRT*"),
    ]
    for pattern, algo_name in explicit_algo_patterns:
        if re.search(pattern, lower):
            algorithm = algo_name
            break

    # 2. Heuristic detection
    heuristic = "h_dakiya"
    if "manhattan" in lower:
        heuristic = "h_manhattan"
    elif "farthest" in lower:
        heuristic = "h_farthest"

    # 3. Coordinate literals e.g. "(99, 99)" or "(0, 0)"
    coord_matches = re.findall(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", lower)
    explicit_coords: list[tuple[int, int]] = [
        (int(r), int(c)) for r, c in coord_matches
    ]

    # 4. Stop indices e.g. "deliver stop 2 first" or "stop 3 then stop 1"
    stop_indices = [int(m) for m in re.findall(r"\bstop\s+(\d+)\b", lower)]
    stops_arg: list[Any] | None = None
    strict_order = False
    n_stops = len(instance.delivery_stops)

    if explicit_coords:
        stops_arg = list(explicit_coords)
        strict_order = "first" in lower or len(explicit_coords) > 1
    elif stop_indices:
        if "first" in lower and len(stop_indices) == 1:
            first_idx = stop_indices[0]
            remaining = [i for i in range(1, n_stops + 1) if i != first_idx]
            stops_arg = [first_idx, *remaining]
            strict_order = True
        elif "only" in lower:
            stops_arg = stop_indices
            strict_order = False
        else:
            ordered = list(dict.fromkeys(stop_indices))
            if "then" in lower or "first" in lower or len(ordered) > 1:
                for i in range(1, n_stops + 1):
                    if i not in ordered:
                        ordered.append(i)
                strict_order = True
            stops_arg = ordered

    # 5. Avoid terrains (including invalid terrain tokens like "lava" after avoid/no)
    avoid_terrains: list[str] = []
    for terrain in SUPPORTED_TERRAINS:
        if re.search(rf"\b(?:avoid|skip|no)\s+{terrain}\b", lower):
            avoid_terrains.append(terrain)
    invalid_avoid = re.findall(r"\bavoid\s+([a-z]+)\b", lower)
    for word in invalid_avoid:
        if word not in SUPPORTED_TERRAINS and word not in ("tolls", "toll", "jammers", "jammer", "rival", "wind"):
            if word not in avoid_terrains:
                avoid_terrains.append(word)

    # 6. Budget parsing e.g. "budget -2", "budget 4", "toll <= 5"
    toll_budget: int | None = None
    budget_match = re.search(
        r"(?:toll\s*budget|budget|toll)\s*(?:of|<=|=|:)?\s*(-?\d+)", lower
    )
    if budget_match:
        toll_budget = int(budget_match.group(1))

    # 7. Slip / wind / rival / jammer flags
    slip_probability: float | None = None
    slip_match = re.search(r"slip\s*(?:prob(?:ability)?|=|:)?\s*(-?\d+(?:\.\d+)?)", lower)
    if slip_match:
        slip_probability = float(slip_match.group(1))

    wind_enabled: bool | None = None
    if re.search(r"\b(?:with\s+wind|wind\s+enabled|enable\s+wind)\b", lower):
        wind_enabled = True
    elif re.search(r"\b(?:no\s+wind|wind\s+off|disable\s+wind|without\s+wind)\b", lower):
        wind_enabled = False

    third_twist_enabled: bool | None = None
    if "jammer" in lower or "shield" in lower:
        third_twist_enabled = True

    enable_rival = bool(re.search(r"\b(?:rival|interceptor|adversary|evade)\b", lower))
    wants_inspect = bool(re.search(r"\b(?:inspect|check\s+toll|check\s+jammer|list\s+toll)\b", lower))
    wants_sim = bool(
        re.search(r"\b(?:simulate|rollout|run\s+world|stochastic|wind\s+enabled|with\s+wind)\b", lower)
        or slip_probability is not None
        or enable_rival
    )

    plan_args: dict[str, Any] = {
        "algorithm": algorithm,
        "heuristic": heuristic,
        "strict_order": strict_order,
    }
    if stops_arg is not None:
        plan_args["stops"] = stops_arg
    if avoid_terrains:
        plan_args["avoid_terrains"] = avoid_terrains
    if toll_budget is not None:
        plan_args["toll_budget"] = toll_budget
    if third_twist_enabled is not None:
        plan_args["third_twist_enabled"] = third_twist_enabled

    calls: list[dict[str, Any]] = []
    if wants_inspect and not re.search(r"\b(?:plan|deliver|route|simulate)\b", lower):
        inspect_args: dict[str, Any] = {}
        if stops_arg is not None:
            inspect_args["stops"] = stops_arg
        if toll_budget is not None:
            inspect_args["toll_budget"] = toll_budget
        if third_twist_enabled is not None:
            inspect_args["third_twist_enabled"] = third_twist_enabled
        calls.append(
            {
                "tool": "inspect_tolls_and_jammers",
                "args": inspect_args,
                "reason": "Inspect toll gates, minimum toll vs budget, wind, and jammer zones on the city grid.",
            }
        )
        return calls

    if wants_inspect:
        inspect_args = {}
        if stops_arg is not None:
            inspect_args["stops"] = stops_arg
        if toll_budget is not None:
            inspect_args["toll_budget"] = toll_budget
        if third_twist_enabled is not None:
            inspect_args["third_twist_enabled"] = third_twist_enabled
        calls.append(
            {
                "tool": "inspect_tolls_and_jammers",
                "args": inspect_args,
                "reason": "Sense twist hazards (tolls, wind, and Signal Jammer zones) prior to routing.",
            }
        )

    calls.append(
        {
            "tool": "plan_route",
            "args": plan_args,
            "reason": (
                f"Compute Part B route using {algorithm} ({heuristic})"
                + (f" strictly in stop order {stops_arg}" if strict_order else "")
                + (f" avoiding {avoid_terrains}" if avoid_terrains else "")
                + "."
            ),
        }
    )

    if wants_sim:
        sim_args = dict(plan_args)
        if wind_enabled is not None:
            sim_args["wind_enabled"] = wind_enabled
        if slip_probability is not None:
            sim_args["slip_probability"] = slip_probability
        if enable_rival:
            sim_args["enable_rival"] = True
            sim_args["use_hybrid_policy"] = True
        calls.append(
            {
                "tool": "simulate",
                "args": sim_args,
                "reason": "Execute stochastic rollout under active wind/slip/twist conditions and collect telemetry.",
            }
        )

    return calls


def _run_offline_mock_dispatcher(
    *,
    prompt: str,
    instance: Instance,
    use_validator: bool,
) -> DispatcherResult:
    """Deterministic offline Sense-Reason-Act execution when ``GEMINI_API_KEY`` is unset."""
    t0 = time.perf_counter()
    artifacts = ToolExecutionArtifacts()
    proposals = _parse_offline_tool_plan(prompt, instance)
    trace: list[SRAStep] = []
    exec_errors: list[str] = []
    tool_calls_count = 0
    validation_failures = 0
    last_obs: str | None = None

    for prop in proposals:
        step_t0 = time.perf_counter()
        sense_text = _build_sense_summary(instance, last_obs)
        tool_name = str(prop["tool"])
        raw_args = dict(prop["args"])
        reason = str(prop["reason"])
        tool_calls_count += 1

        v_status, v_errs, obs_json, exec_err = _execute_tool_with_gate(
            tool_name=tool_name,
            raw_args=raw_args,
            instance=instance,
            use_validator=use_validator,
            artifacts=artifacts,
        )
        if v_status == "FAILED":
            validation_failures += 1
        if exec_err is not None:
            exec_errors.append(exec_err)
        last_obs = obs_json

        trace.append(
            SRAStep(
                step_index=len(trace) + 1,
                sense=sense_text,
                reason=reason,
                action_tool=tool_name,
                action_args=raw_args,
                validator_status=v_status,
                validator_errors=v_errs,
                observation=obs_json,
                elapsed_ms=(time.perf_counter() - step_t0) * 1000.0,
            )
        )

        # If validation failed on the initial tool proposal, stop before downstream dependent tools
        # unless it's a recoverable budget query, returning an explicit diagnostic final answer.
        if v_status == "FAILED":
            break

    # Final Act / Synthesis step
    synth_t0 = time.perf_counter()
    if validation_failures > 0:
        err_detail = "; ".join(trace[-1].validator_errors)
        final_answer = (
            f"Pre-execution validator blocked unsafe/invalid tool call: {err_detail}"
        )
        success = False
    elif exec_errors:
        final_answer = f"Unvalidated tool execution failed: {'; '.join(exec_errors)}"
        success = False
    else:
        summary_parts: list[str] = []
        if artifacts.last_search_result is not None:
            sr = artifacts.last_search_result
            if sr.success:
                summary_parts.append(
                    f"Planned route via {sr.algorithm}: cost={sr.total_cost}, "
                    f"steps={sr.path_length}, toll_used={sr.budget_used}, "
                    f"expanded={sr.nodes_expanded}."
                )
            else:
                summary_parts.append(f"Route planning failed: {sr.failure_reason}.")
        if artifacts.last_simulation_result is not None:
            sim = artifacts.last_simulation_result
            outcome = (
                "Delivered Safely"
                if (sim.success and not sim.captured)
                else (sim.failure_reason or "Stopped")
            )
            summary_parts.append(
                f"Stochastic simulation ({outcome}): steps={sim.steps_taken}, "
                f"slips={sim.slip_count}, wind_drifts={sim.wind_push_count}, "
                f"tolls_paid={sim.tolls_paid}."
            )
        if artifacts.last_inspection is not None and not summary_parts:
            insp = artifacts.last_inspection
            summary_parts.append(
                f"Inspected {insp['toll_gate_count']} toll gates (min_toll={insp['minimum_required_toll']}, "
                f"budget={insp['toll_budget']}, feasible={insp['budget_feasible']}) and "
                f"{len(insp['jammers']['towers'])} jammer towers."
            )
        final_answer = " ".join(summary_parts) or "Dispatch finished."
        search_ok = artifacts.last_search_result is None or artifacts.last_search_result.success
        success = search_ok

    trace.append(
        SRAStep(
            step_index=len(trace) + 1,
            sense=_build_sense_summary(instance, last_obs),
            reason="Synthesize validated tool observations into final dispatcher report.",
            action_tool=None,
            action_args={},
            validator_status="N/A",
            validator_errors=(),
            observation=final_answer,
            elapsed_ms=(time.perf_counter() - synth_t0) * 1000.0,
        )
    )

    return DispatcherResult(
        prompt=prompt,
        mode="offline-mock",
        use_validator=use_validator,
        success=success,
        final_answer=final_answer,
        tool_calls_count=tool_calls_count,
        validation_failures=validation_failures,
        execution_errors=tuple(exec_errors),
        sra_trace=tuple(trace),
        last_search_result=artifacts.last_search_result,
        last_simulation_result=artifacts.last_simulation_result,
        last_inspection=artifacts.last_inspection,
        effective_tolls_enabled=artifacts.effective_tolls_enabled,
        effective_wind_enabled=artifacts.effective_wind_enabled,
        effective_third_twist_enabled=artifacts.effective_third_twist_enabled,
        total_runtime_ms=(time.perf_counter() - t0) * 1000.0,
    )


def dispatch_command(
    prompt: str,
    instance: Instance,
    *,
    use_validator: bool = True,
    max_iterations: int = 6,
    llm_client: Any = None,
    force_offline: bool = False,
    model_name: str | None = None,
) -> DispatcherResult:
    """Dispatch a natural-language delivery command through Gemini or offline fallback.

    Args:
        prompt: Natural-language dispatcher instruction.
        instance: Active ``Instance`` on which tools operate and validate.
        use_validator: When True, validate every LLM tool call via ``validate_tool_call``
            prior to execution; when False, pass raw tool args directly into execution.
        max_iterations: Maximum Sense-Reason-Act loop rounds for live/injected LLMs.
        llm_client: Optional LangChain-compatible chat model (for testing without network).
        force_offline: Force deterministic offline parser even if an API key exists.
        model_name: Optional Gemini model name override (defaults to ``GEMINI_MODEL``
            env var or ``gemini-3.1-flash-lite``).

    Returns:
        ``DispatcherResult`` containing final answer, full Lab-3 SRA trace, and 3D artifacts.
    """
    if llm_client is not None:
        tools = build_langchain_tools()
        bound = llm_client.bind_tools(tools) if hasattr(llm_client, "bind_tools") else llm_client
        return _run_tool_calling_agent(
            prompt=prompt,
            instance=instance,
            use_validator=use_validator,
            llm_with_tools=bound,
            mode_label="injected-llm",
            max_iterations=max_iterations,
        )

    env_force_offline = (os.getenv("OEL_LLM_FORCE_OFFLINE") or "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    api_key = get_gemini_api_key()
    if not force_offline and not env_force_offline and api_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        resolved_model = get_gemini_model_name(model_name)
        llm = ChatGoogleGenerativeAI(
            model=resolved_model,
            temperature=0.0,
            google_api_key=api_key,
            timeout=45.0,
            max_retries=2,
        )
        bound = llm.bind_tools(build_langchain_tools())
        return _run_tool_calling_agent(
            prompt=prompt,
            instance=instance,
            use_validator=use_validator,
            llm_with_tools=bound,
            mode_label=resolved_model,
            max_iterations=max_iterations,
        )

    return _run_offline_mock_dispatcher(
        prompt=prompt,
        instance=instance,
        use_validator=use_validator,
    )
