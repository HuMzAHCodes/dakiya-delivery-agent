"""Pydantic tool schemas and instance-aware pre-execution validator (Part D)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from oel_instance import TERRAINS
from world.instance import BLOCKED_CELL, Instance
from world.twists import minimum_toll_for_all_stops

SUPPORTED_TOOLS: tuple[str, ...] = (
    "plan_route",
    "simulate",
    "inspect_tolls_and_jammers",
)

SUPPORTED_ALGORITHMS: tuple[str, ...] = (
    "BFS",
    "UCS",
    "DLS",
    "IDS",
    "Greedy Best-First",
    "A*",
    "Weighted A*",
)

_ALGORITHM_ALIASES: dict[str, str] = {
    "bfs": "BFS",
    "breadth-first": "BFS",
    "breadth_first": "BFS",
    "ucs": "UCS",
    "uniform-cost": "UCS",
    "uniform_cost": "UCS",
    "dls": "DLS",
    "depth-limited": "DLS",
    "depth_limited": "DLS",
    "ids": "IDS",
    "iterative-deepening": "IDS",
    "iterative_deepening": "IDS",
    "greedy": "Greedy Best-First",
    "greedy best-first": "Greedy Best-First",
    "greedy_best_first": "Greedy Best-First",
    "greedy best-first search": "Greedy Best-First",
    "gbfs": "Greedy Best-First",
    "a*": "A*",
    "astar": "A*",
    "a_star": "A*",
    "weighted a*": "Weighted A*",
    "weighted_a*": "Weighted A*",
    "weighted_astar": "Weighted A*",
    "wastar": "Weighted A*",
    "wa*": "Weighted A*",
}

SUPPORTED_HEURISTICS: tuple[str, ...] = ("h_manhattan", "h_farthest", "h_dakiya")

_HEURISTIC_ALIASES: dict[str, str] = {
    "h_manhattan": "h_manhattan",
    "manhattan": "h_manhattan",
    "h_farthest": "h_farthest",
    "farthest": "h_farthest",
    "h_dakiya": "h_dakiya",
    "dakiya": "h_dakiya",
    "mst": "h_dakiya",
}

SUPPORTED_TERRAINS: tuple[str, ...] = tuple(TERRAINS)


def normalize_algorithm(name: str) -> str | None:
    """Return canonical Part B algorithm name, or None if unsupported."""
    return _ALGORITHM_ALIASES.get(name.strip().lower())


def normalize_heuristic(name: str) -> str | None:
    """Return canonical Part B heuristic name, or None if unsupported."""
    return _HEURISTIC_ALIASES.get(name.strip().lower())


def _coerce_cell(raw: Any) -> tuple[int, int] | None:
    """Try parsing a ``[r, c]`` or ``(r, c)`` pair of ints without bools."""
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        r, c = raw
        if isinstance(r, bool) or isinstance(c, bool):
            return None
        if isinstance(r, int) and isinstance(c, int):
            return (int(r), int(c))
    return None


class _StrictBaseArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PlanRouteArgs(_StrictBaseArgs):
    """Validated arguments for the ``plan_route`` dispatcher tool."""

    algorithm: str = Field(
        default="A*",
        description="Search algorithm: one of BFS, UCS, DLS, IDS, Greedy Best-First, A*, Weighted A*.",
    )
    heuristic: str = Field(
        default="h_dakiya",
        description="Heuristic for Greedy Best-First/A*/Weighted A*: h_manhattan, h_farthest, or h_dakiya.",
    )
    wa_weight: float = Field(
        default=1.5,
        description="Weight >= 1.0 used when algorithm is Weighted A*.",
    )
    dls_depth_limit: int = Field(
        default=25,
        description="Depth limit >= 1 used when algorithm is DLS.",
    )
    stops: list[list[int] | int] | None = Field(
        default=None,
        description=(
            "Stops to deliver: prefer 1-based integers like [1, 2, 3] or [2, 1, 3], "
            "or omit (None) for all stops. Only use [[row, col], ...] nested pairs for explicit grid coordinates."
        ),
    )
    strict_order: bool = Field(
        default=False,
        description="Set True when user requires delivering stops strictly in the listed sequence.",
    )
    avoid_terrains: list[str] = Field(
        default_factory=list,
        description="Terrains to avoid, chosen strictly from: road, grass, mud, ford.",
    )
    toll_budget: int | None = Field(
        default=None,
        description="Optional non-negative integer toll gate budget cap.",
    )
    tolls_enabled: bool | None = Field(
        default=None,
        description="Override whether toll gates are active.",
    )
    third_twist_enabled: bool | None = Field(
        default=None,
        description="Override whether Signal Jammer Towers are active.",
    )

    @field_validator("algorithm")
    @classmethod
    def _check_algorithm(cls, value: str) -> str:
        canonical = normalize_algorithm(value)
        if canonical is None:
            raise ValueError(
                f"Unknown algorithm {value!r}. Supported algorithms: {', '.join(SUPPORTED_ALGORITHMS)}."
            )
        return canonical

    @field_validator("heuristic")
    @classmethod
    def _check_heuristic(cls, value: str) -> str:
        canonical = normalize_heuristic(value)
        if canonical is None:
            raise ValueError(
                f"Unknown heuristic {value!r}. Supported heuristics: {', '.join(SUPPORTED_HEURISTICS)}."
            )
        return canonical

    @field_validator("wa_weight")
    @classmethod
    def _check_wa_weight(cls, value: float) -> float:
        if not math.isfinite(value) or value < 1.0:
            raise ValueError(f"wa_weight must be a finite float >= 1.0 (got {value!r}).")
        return float(value)

    @field_validator("dls_depth_limit")
    @classmethod
    def _check_dls_limit(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"dls_depth_limit must be >= 1 (got {value!r}).")
        return int(value)

    @field_validator("avoid_terrains")
    @classmethod
    def _check_avoid_terrains(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for item in values:
            key = item.strip().lower()
            if key not in SUPPORTED_TERRAINS:
                raise ValueError(
                    f"Unknown terrain {item!r}. Valid terrains: {', '.join(SUPPORTED_TERRAINS)}."
                )
            if key not in seen:
                seen.add(key)
                normalized.append(key)
        return normalized

    @field_validator("toll_budget")
    @classmethod
    def _check_toll_budget(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError(f"toll_budget must be >= 0 (got {value!r}).")
        return value


class SimulateArgs(_StrictBaseArgs):
    """Validated arguments for the ``simulate`` dispatcher tool."""

    algorithm: str = Field(
        default="A*",
        description="Planner algorithm used inside closed-loop replanning.",
    )
    heuristic: str = Field(
        default="h_dakiya",
        description="Heuristic: h_manhattan, h_farthest, or h_dakiya.",
    )
    wa_weight: float = Field(default=1.5, description="Weighted A* weight >= 1.0.")
    dls_depth_limit: int = Field(default=25, description="DLS depth limit >= 1.")
    stops: list[list[int] | int] | None = Field(
        default=None,
        description="1-based stop indices like [2, 1, 3], or None for all instance stops.",
    )
    strict_order: bool = Field(
        default=False,
        description="Set True when stop sequence must follow listed order strictly.",
    )
    avoid_terrains: list[str] = Field(
        default_factory=list,
        description="Terrains to avoid from: road, grass, mud, ford.",
    )
    toll_budget: int | None = Field(default=None, description="Non-negative toll budget cap.")
    slip_probability: float | None = Field(
        default=None,
        description="Optional slip probability in [0.0, 1.0].",
    )
    wind_enabled: bool | None = Field(default=None, description="Enable/disable wind drift twist.")
    tolls_enabled: bool | None = Field(default=None, description="Enable/disable toll gates twist.")
    third_twist_enabled: bool | None = Field(
        default=None,
        description="Enable/disable Signal Jammer Towers twist.",
    )
    enable_rival: bool = Field(default=False, description="Enable Interceptor rival agent.")
    use_hybrid_policy: bool = Field(
        default=False,
        description="Set True to use hybrid A* + Alpha-Beta rival-aware safety policy.",
    )
    max_steps: int = Field(default=155, description="Simulation step horizon (1..1000).")
    seed: int = Field(default=42, description="Deterministic simulation RNG seed.")
    route_cells: list[list[int]] | None = Field(
        default=None,
        description="Leave as None unless overriding with an explicit valid 4-neighbor path.",
    )

    @field_validator("algorithm")
    @classmethod
    def _check_algorithm(cls, value: str) -> str:
        canonical = normalize_algorithm(value)
        if canonical is None:
            raise ValueError(
                f"Unknown algorithm {value!r}. Supported algorithms: {', '.join(SUPPORTED_ALGORITHMS)}."
            )
        return canonical

    @field_validator("heuristic")
    @classmethod
    def _check_heuristic(cls, value: str) -> str:
        canonical = normalize_heuristic(value)
        if canonical is None:
            raise ValueError(
                f"Unknown heuristic {value!r}. Supported heuristics: {', '.join(SUPPORTED_HEURISTICS)}."
            )
        return canonical

    @field_validator("wa_weight")
    @classmethod
    def _check_wa_weight(cls, value: float) -> float:
        if not math.isfinite(value) or value < 1.0:
            raise ValueError(f"wa_weight must be a finite float >= 1.0 (got {value!r}).")
        return float(value)

    @field_validator("dls_depth_limit")
    @classmethod
    def _check_dls_limit(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"dls_depth_limit must be >= 1 (got {value!r}).")
        return int(value)

    @field_validator("avoid_terrains")
    @classmethod
    def _check_avoid_terrains(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for item in values:
            key = item.strip().lower()
            if key not in SUPPORTED_TERRAINS:
                raise ValueError(
                    f"Unknown terrain {item!r}. Valid terrains: {', '.join(SUPPORTED_TERRAINS)}."
                )
            if key not in seen:
                seen.add(key)
                normalized.append(key)
        return normalized

    @field_validator("toll_budget")
    @classmethod
    def _check_toll_budget(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError(f"toll_budget must be >= 0 (got {value!r}).")
        return value

    @field_validator("slip_probability")
    @classmethod
    def _check_slip(cls, value: float | None) -> float | None:
        if value is not None and (not math.isfinite(value) or value < 0.0 or value > 1.0):
            raise ValueError(
                f"slip_probability must lie in [0.0, 1.0] (got {value!r})."
            )
        return float(value) if value is not None else None

    @field_validator("max_steps")
    @classmethod
    def _check_max_steps(cls, value: int) -> int:
        if value < 1 or value > 1000:
            raise ValueError(f"max_steps must lie in [1, 1000] (got {value!r}).")
        return int(value)


class InspectTollsAndJammersArgs(_StrictBaseArgs):
    """Validated arguments for the ``inspect_tolls_and_jammers`` twist tool."""

    stops: list[list[int] | int] | None = Field(
        default=None,
        description="Optional 1-based stop indices like [1, 2, 3], or None for all stops.",
    )
    toll_budget: int | None = Field(default=None, description="Optional non-negative toll budget.")
    tolls_enabled: bool | None = Field(default=None, description="Enable/disable tolls inspection.")
    wind_enabled: bool | None = Field(default=None, description="Enable/disable wind inspection.")
    third_twist_enabled: bool | None = Field(
        default=None,
        description="Enable/disable jammer tower inspection.",
    )
    route_cells: list[list[int]] | None = Field(
        default=None,
        description="Optional explicit path coordinates; leave None unless inspecting a given path.",
    )
    include_all_gates: bool = True
    include_jammer_cells: bool = True

    @field_validator("toll_budget")
    @classmethod
    def _check_toll_budget(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError(f"toll_budget must be >= 0 (got {value!r}).")
        return value


TOOL_SCHEMAS: dict[str, type[_StrictBaseArgs]] = {
    "plan_route": PlanRouteArgs,
    "simulate": SimulateArgs,
    "inspect_tolls_and_jammers": InspectTollsAndJammersArgs,
}


@dataclass(frozen=True)
class ValidationResult:
    """Structured pre-execution validation result for an LLM tool invocation."""

    valid: bool
    tool_name: str
    sanitized_args: dict[str, Any]
    errors: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    def format_error_message(self) -> str:
        """Return an actionable diagnostic summary suitable for LLM tool feedback."""
        if self.valid:
            return "VALID"
        joined = "; ".join(self.errors)
        return f"Validation FAILED for tool '{self.tool_name}': {joined}"


def _resolve_stops_against_instance(
    raw_stops: list[tuple[int, int] | int] | None,
    instance: Instance,
) -> tuple[list[tuple[int, int]] | None, list[str]]:
    """Resolve and validate 1-based stop numbers or ``(row, col)`` pairs."""
    if raw_stops is None:
        return list(instance.delivery_stops), []

    errors: list[str] = []
    if len(raw_stops) == 0:
        errors.append(
            f"stops list cannot be empty. Instance delivery_stops are {list(instance.delivery_stops)}."
        )
        return None, errors

    resolved: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    size = instance.grid_size
    n_stops = len(instance.delivery_stops)

    for idx, entry in enumerate(raw_stops):
        if isinstance(entry, int) and not isinstance(entry, bool):
            if not (1 <= entry <= n_stops):
                errors.append(
                    f"Stop index {entry} at stops[{idx}] is out of range 1..{n_stops}."
                )
                continue
            cell = instance.delivery_stops[entry - 1]
        else:
            cell = _coerce_cell(entry)
            if cell is None:
                errors.append(
                    f"Malformed stop {entry!r} at stops[{idx}]; expected (row, col) tuple or 1-based stop index 1..{n_stops}."
                )
                continue

        r, c = cell
        if not (0 <= r < size and 0 <= c < size):
            errors.append(
                f"Stop coordinate {(r, c)} is outside the {size}x{size} grid bounds (0..{size - 1})."
            )
            continue
        if int(instance.grid[r, c]) == BLOCKED_CELL:
            errors.append(
                f"Stop coordinate {(r, c)} is a blocked obstacle cell. "
                f"Valid delivery stops are {list(instance.delivery_stops)}."
            )
            continue
        if cell in seen:
            errors.append(f"Duplicate stop coordinate {cell} in stops={raw_stops!r}.")
            continue
        seen.add(cell)
        resolved.append(cell)

    if errors:
        return None, errors
    return resolved, []


def _validate_avoid_terrains_and_budget(
    *,
    instance: Instance,
    stops: list[tuple[int, int]],
    avoid_terrains: list[str],
    toll_budget: int | None,
    tolls_enabled: bool | None,
) -> tuple[list[str], list[str]]:
    """Check terrain masking conflicts and exact minimum-toll budget feasibility."""
    errors: list[str] = []
    warnings: list[str] = []

    grid = instance.grid.copy()
    if avoid_terrains:
        avoid_indices = {
            TERRAINS.index(name) for name in avoid_terrains if name in TERRAINS
        }
        sr, sc = instance.start
        start_terrain = TERRAINS[int(instance.grid[sr, sc])]
        if int(instance.grid[sr, sc]) in avoid_indices:
            errors.append(
                f"Cannot avoid terrain '{start_terrain}': depot start {instance.start} sits on {start_terrain}."
            )
        for stop in stops:
            t_idx = int(instance.grid[stop[0], stop[1]])
            if t_idx in avoid_indices:
                errors.append(
                    f"Cannot avoid terrain '{TERRAINS[t_idx]}': target stop {stop} sits on {TERRAINS[t_idx]}."
                )
        if not errors:
            for t_idx in avoid_indices:
                grid[grid == t_idx] = BLOCKED_CELL

    if errors:
        return errors, warnings

    use_tolls = bool(instance.toll_gates) if tolls_enabled is None else bool(tolls_enabled)
    effective_gates = instance.toll_gates if use_tolls else {}
    effective_budget = (
        int(instance.toll_budget) if toll_budget is None else int(toll_budget)
    )

    min_toll = minimum_toll_for_all_stops(
        grid=grid,
        start=instance.start,
        delivery_stops=tuple(stops),
        toll_gates=effective_gates,
    )
    if min_toll is None:
        errors.append(
            "Target delivery stops are unreachable from depot under the requested terrain avoidance constraints."
        )
    elif use_tolls and effective_budget < min_toll:
        errors.append(
            f"Infeasible toll_budget={effective_budget}: minimum required toll to reach stops {stops} "
            f"is {min_toll} (instance default toll_budget={instance.toll_budget})."
        )
    elif use_tolls and toll_budget is not None and toll_budget > instance.toll_budget:
        warnings.append(
            f"Requested toll_budget={toll_budget} exceeds official instance toll_budget={instance.toll_budget}."
        )

    return errors, warnings


def _validate_route_cells(
    route_cells: list[Any],
    instance: Instance,
) -> list[str]:
    """Validate bounds, traversability, and 4-neighbor contiguity for explicit routes."""
    errors: list[str] = []
    if len(route_cells) < 1:
        return ["route_cells cannot be empty when supplied."]
    size = instance.grid_size
    prev: tuple[int, int] | None = None
    for idx, pair in enumerate(route_cells):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            errors.append(
                f"route_cells[{idx}]={pair!r} must be a 2-element [row, col] coordinate pair."
            )
            break
        r, c = int(pair[0]), int(pair[1])
        if not (0 <= r < size and 0 <= c < size):
            errors.append(
                f"route_cells[{idx}]={(r, c)} is outside the {size}x{size} grid bounds."
            )
            break
        if int(instance.grid[r, c]) == BLOCKED_CELL:
            errors.append(f"route_cells[{idx}]={(r, c)} hits a blocked obstacle cell.")
            break
        if prev is not None:
            pr, pc = prev
            if abs(r - pr) + abs(c - pc) > 1:
                errors.append(
                    f"route_cells[{idx - 1}]={(pr, pc)} -> route_cells[{idx}]={(r, c)} is not adjacent "
                    "(diagonal or teleport move not allowed)."
                )
                break
        prev = (r, c)
    return errors


def validate_tool_call(
    tool_name: str,
    args: dict[str, Any] | None,
    instance: Instance,
) -> ValidationResult:
    """Validate an LLM tool call's name, schema, and instance feasibility before execution.

    Args:
        tool_name: Requested tool identifier.
        args: Raw keyword arguments dictionary produced by the LLM.
        instance: Active ``Instance`` containing grid, stops, tolls, and twists.

    Returns:
        ``ValidationResult`` with canonical ``sanitized_args`` when valid, or
        structured actionable diagnostics in ``errors`` when invalid.
    """
    raw_args = dict(args or {})
    if tool_name not in TOOL_SCHEMAS:
        return ValidationResult(
            valid=False,
            tool_name=tool_name,
            sanitized_args={},
            errors=(
                f"Unknown tool {tool_name!r}. Available tools: {', '.join(SUPPORTED_TOOLS)}.",
            ),
        )

    schema_cls = TOOL_SCHEMAS[tool_name]
    try:
        model = schema_cls(**raw_args)
    except ValidationError as exc:
        err_msgs: list[str] = []
        for item in exc.errors():
            loc = ".".join(str(part) for part in item.get("loc", ()))
            msg = item.get("msg", "invalid value")
            err_msgs.append(f"{loc}: {msg}" if loc else msg)
        return ValidationResult(
            valid=False,
            tool_name=tool_name,
            sanitized_args={},
            errors=tuple(err_msgs),
        )

    data = model.model_dump()
    errors: list[str] = []
    warnings: list[str] = []

    resolved_stops, stop_errors = _resolve_stops_against_instance(
        data.get("stops"), instance
    )
    errors.extend(stop_errors)

    if resolved_stops is not None and not errors:
        if tool_name in ("plan_route", "simulate"):
            avoid = list(data.get("avoid_terrains") or [])
            c_errors, c_warnings = _validate_avoid_terrains_and_budget(
                instance=instance,
                stops=resolved_stops,
                avoid_terrains=avoid,
                toll_budget=data.get("toll_budget"),
                tolls_enabled=data.get("tolls_enabled"),
            )
            errors.extend(c_errors)
            warnings.extend(c_warnings)
        elif tool_name == "inspect_tolls_and_jammers":
            c_errors, c_warnings = _validate_avoid_terrains_and_budget(
                instance=instance,
                stops=resolved_stops,
                avoid_terrains=[],
                toll_budget=data.get("toll_budget"),
                tolls_enabled=data.get("tolls_enabled"),
            )
            # Budget deficits during inspection are surfaced cleanly as warnings rather than fatal errors
            # so inspect_tolls_and_jammers can still diagnose how short a proposed budget is.
            warnings.extend(c_errors)
            warnings.extend(c_warnings)

    if data.get("route_cells") is not None:
        errors.extend(_validate_route_cells(data["route_cells"], instance))

    if resolved_stops is not None:
        data["resolved_stops"] = [tuple(s) for s in resolved_stops]

    if errors:
        return ValidationResult(
            valid=False,
            tool_name=tool_name,
            sanitized_args={},
            errors=tuple(errors),
            warnings=tuple(warnings),
        )

    return ValidationResult(
        valid=True,
        tool_name=tool_name,
        sanitized_args=data,
        errors=(),
        warnings=tuple(warnings),
    )
