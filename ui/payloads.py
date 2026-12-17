"""Pure-Python JSON payload serializer for the 3D Three.js diorama.

Keeps all AI/simulation logic decoupled from the WebGL renderer by converting
``Instance`` data, search traces, and rival timelines into a versioned JSON
contract consumed by ``ui/static/js/main.js``.
"""

from collections import deque
from typing import Any

import config
from search import (
    INFORMED_ALGORITHMS,
    UNINFORMED_ALGORITHMS,
    DeliverySearchProblem,
    SearchResult,
    solve_informed,
    solve_uninformed,
)
from world import (
    Instance,
    ProjectExtension,
    SimulationResult,
    StochasticSimulator,
    generate_twists,
    load_project_extension,
)

SCHEMA_VERSION: str = "1.0"
UI_TREE_SEARCH_MAX_EXPANSIONS: int = 20_000


def _compute_preview_bfs_trace(instance: Instance) -> tuple[list[list[int]], list[list[int]]]:
    """Compute a lightweight BFS preview wave and path for UI bootstrapping.

    Used only when Part B planners are not yet wired into the UI. Visits stops
    sequentially so the 3D diorama demonstrates search-wave and path animations
    immediately on the real ``33x33`` city grid.
    """
    grid = instance.grid
    size = instance.grid_size
    start = instance.start
    if not instance.delivery_stops:
        return [[start[0], start[1]]], [[start[0], start[1]]]

    expanded: list[list[int]] = []
    full_path: list[list[int]] = [[start[0], start[1]]]
    current = start

    for target in instance.delivery_stops:
        queue: deque[tuple[int, int]] = deque([current])
        parent: dict[tuple[int, int], tuple[int, int] | None] = {current: None}
        found = False
        while queue:
            cell = queue.popleft()
            expanded.append([cell[0], cell[1]])
            if cell == target:
                found = True
                break
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cell[0] + dr, cell[1] + dc
                nxt = (nr, nc)
                if 0 <= nr < size and 0 <= nc < size and int(grid[nr, nc]) >= 0 and nxt not in parent:
                    parent[nxt] = cell
                    queue.append(nxt)
        if found:
            segment: list[list[int]] = []
            node: tuple[int, int] | None = target
            while node is not None and node != current:
                segment.append([node[0], node[1]])
                node = parent[node]
            segment.reverse()
            full_path.extend(segment)
            current = target

    return expanded, full_path


def _build_preview_timeline(
    path: list[list[int]],
    instance: Instance,
) -> list[dict[str, Any]]:
    """Build a deterministic preview simulation timeline from a planned path."""
    stops_set = {tuple(stop) for stop in instance.delivery_stops}
    delivered: list[list[int]] = []

    # Place preview rival near the center-east free cell until Part C is connected.
    rival_pos = [max(0, instance.grid_size // 2), max(0, instance.grid_size // 2)]
    if not instance.is_free((rival_pos[0], rival_pos[1])):
        rival_pos = [path[-1][0], path[-1][1]] if path else [instance.start[0], instance.start[1]]

    timeline: list[dict[str, Any]] = []
    frames_source = path if path else [[instance.start[0], instance.start[1]]]
    for step_idx, cell in enumerate(frames_source):
        pos_tuple = (cell[0], cell[1])
        if pos_tuple in stops_set and cell not in delivered:
            delivered.append([cell[0], cell[1]])
        timeline.append(
            {
                "step": step_idx,
                "agent": [cell[0], cell[1]],
                "rival": [rival_pos[0], rival_pos[1]],
                "slipped": False,
                "wind_pushed": False,
                "replanned": False,
                "toll_paid": int(instance.toll_gates.get(pos_tuple, 0)) if step_idx > 0 else 0,
                "delivered": [list(d) for d in delivered],
            }
        )
    return timeline


def run_live_planner(
    instance: Instance,
    algorithm: str,
    dls_depth_limit: int = 25,
    heuristic: str = "h_dakiya",
    wa_weight: float = 1.5,
    max_expansions: int = UI_TREE_SEARCH_MAX_EXPANSIONS,
) -> SearchResult | None:
    """Execute the selected Part B planner if implemented, else return None for preview."""
    if algorithm in UNINFORMED_ALGORITHMS:
        problem = DeliverySearchProblem(instance)
        tree_cap = max_expansions if algorithm in ("DLS", "IDS") else None
        return solve_uninformed(
            algorithm=algorithm,
            problem=problem,
            depth_limit=int(dls_depth_limit),
            max_depth=60,
            max_expansions=tree_cap,
        )
    if algorithm in INFORMED_ALGORITHMS:
        problem = DeliverySearchProblem(instance)
        return solve_informed(
            problem=problem,
            algorithm=algorithm,
            heuristic=heuristic,
            weight=float(wa_weight),
        )
    return None


def run_live_simulation(
    instance: Instance,
    seed: int = 42,
    initial_plan: SearchResult | None = None,
    *,
    enable_rival: bool = True,
) -> SimulationResult:
    """Execute closed-loop stochastic rollout using ``StochasticSimulator``."""
    simulator = StochasticSimulator(instance, enable_rival=enable_rival)
    return simulator.run(rng=int(seed), initial_plan=initial_plan)


def build_scene_payload(
    instance: Instance,
    algorithm: str = "A*",
    tolls_enabled: bool = True,
    wind_enabled: bool = True,
    third_twist_enabled: bool = False,
    show_search_wave: bool = True,
    show_rival_lookahead: bool = True,
    expanded_order: list[tuple[int, int]] | None = None,
    planned_path: list[tuple[int, int]] | None = None,
    timeline: list[dict[str, Any]] | None = None,
    rival_lookahead: list[tuple[int, int]] | None = None,
    search_result: SearchResult | None = None,
    simulation_result: SimulationResult | None = None,
    dls_depth_limit: int = 25,
    heuristic: str = "h_dakiya",
    wa_weight: float = 1.5,
    project_mode: bool = False,
    project_extension: ProjectExtension | None = None,
    project_parcels: list[dict[str, Any]] | None = None,
    project_vehicle_routes: list[dict[str, Any]] | None = None,
    project_risk_overlay: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize the city, twists, search trace, and timeline for Three.js.

    Args:
        instance: Loaded ``Instance`` object.
        algorithm: Active planner name shown in the 3D HUD.
        tolls_enabled: Whether toll gate visuals are active.
        wind_enabled: Whether wind drift particles are active.
        third_twist_enabled: Whether the 3rd twist overlay is active.
        show_search_wave: Whether to animate the search frontier wave.
        show_rival_lookahead: Whether to render the rival lookahead ghost path.
        expanded_order: Optional ordered list of expanded ``(row, col)`` cells.
        planned_path: Optional planned ``(row, col)`` route.
        timeline: Optional simulation step frames.
        rival_lookahead: Optional rival predicted ``(row, col)`` path.
        search_result: Optional completed ``SearchResult`` from ``search/``.
        dls_depth_limit: Depth limit used when running live ``DLS``.
        heuristic: Heuristic identifier used by informed search planners.
        wa_weight: Weight multiplier used by ``Weighted A*``.

    Returns:
        JSON-serializable dictionary matching ``schema_version == "1.0"``.
    """
    if search_result is not None:
        is_preview = False
        expanded_cells = [[r, c] for r, c in search_result.expanded_order]
        path_cells = [[r, c] for r, c in search_result.path]
    elif expanded_order is not None and planned_path is not None:
        is_preview = False
        expanded_cells = [[r, c] for r, c in expanded_order]
        path_cells = [[r, c] for r, c in planned_path]
    elif algorithm in UNINFORMED_ALGORITHMS or algorithm in INFORMED_ALGORITHMS:
        live_result = run_live_planner(
            instance=instance,
            algorithm=algorithm,
            dls_depth_limit=dls_depth_limit,
            heuristic=heuristic,
            wa_weight=wa_weight,
        )
        assert live_result is not None
        is_preview = False
        expanded_cells = [[r, c] for r, c in live_result.expanded_order]
        path_cells = [[r, c] for r, c in live_result.path]
    else:
        is_preview = True
        preview_expanded, preview_path = _compute_preview_bfs_trace(instance)
        expanded_cells = preview_expanded
        path_cells = preview_path

    if timeline is not None:
        sim_timeline = timeline
    elif simulation_result is not None:
        sim_timeline = simulation_result.to_timeline()
    else:
        sim_timeline = _build_preview_timeline(path_cells, instance)

    effective_lookahead = (
        rival_lookahead
        if rival_lookahead is not None
        else (simulation_result.rival_lookahead if simulation_result is not None else ())
    )
    lookahead_cells = [[r, c] for r, c in effective_lookahead] if effective_lookahead else []

    toll_gates_list = [
        {"row": r, "col": c, "toll": int(fee)}
        for (r, c), fee in instance.toll_gates.items()
    ]

    custom_overlays: list[dict[str, Any]] = []
    jammer_shield_cost = int(instance.jammer_shield_cost)
    if third_twist_enabled:
        if instance.jammer_towers and instance.jammer_radius > 0:
            jammer_towers = instance.jammer_towers
            jammer_radius = instance.jammer_radius
            rival_jammer_radius = instance.rival_jammer_radius or config.RIVAL_JAMMER_RADIUS
            jammer_shield_cost = instance.jammer_shield_cost or config.JAMMER_COST
        else:
            fallback_twists = generate_twists(instance, third_twist_enabled=True)
            jammer_towers = fallback_twists.jammer_towers
            jammer_radius = fallback_twists.jammer_radius
            rival_jammer_radius = fallback_twists.rival_jammer_radius
            jammer_shield_cost = fallback_twists.jammer_shield_cost

        for tower_r, tower_c in jammer_towers:
            custom_overlays.append(
                {
                    "type": "jammer_tower",
                    "row": int(tower_r),
                    "col": int(tower_c),
                    "radius": int(jammer_radius),
                }
            )
        if rival_jammer_radius > 0:
            custom_overlays.append(
                {
                    "type": "rival_jammer",
                    "radius": int(rival_jammer_radius),
                }
            )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "stamp": config.STAMP,
        "instance": {
            "id": instance.instance_id,
            "grid_size": instance.grid_size,
            "grid": instance.grid.tolist(),
            "terrain_names": instance.terrain_names,
            "terrain_cost": dict(instance.terrain_cost),
            "start": [instance.start[0], instance.start[1]],
            "delivery_stops": [[r, c] for r, c in instance.delivery_stops],
            "adversary": instance.adversary,
            "slip_probability": instance.slip_probability,
            "adversary_search_depth": instance.adversary_search_depth,
            "assigned_twists": list(instance.assigned_twists),
            "is_official": instance.is_official,
            "overrides_applied": list(instance.overrides_applied),
        },
        "twists": {
            "tolls_enabled": tolls_enabled,
            "toll_gates": toll_gates_list,
            "toll_budget": int(instance.toll_budget),
            "wind_enabled": wind_enabled,
            "wind_direction": [instance.wind_direction[0], instance.wind_direction[1]],
            "wind_probability": float(instance.wind_probability),
            "third_twist_enabled": third_twist_enabled,
            "jammer_shield_cost": int(jammer_shield_cost) if third_twist_enabled else 0,
            "custom_overlays": custom_overlays,
        },
        "search": {
            "algorithm": algorithm,
            "heuristic": heuristic if algorithm in INFORMED_ALGORITHMS else None,
            "weight": float(wa_weight) if algorithm == "Weighted A*" else None,
            "is_preview": is_preview,
            "show_wave": show_search_wave,
            "expanded_order": expanded_cells,
            "planned_path": path_cells,
        },
        "simulation": {
            "mode": "live_stochastic" if simulation_result is not None else "preview",
            "show_rival_lookahead": show_rival_lookahead,
            "rival_lookahead": lookahead_cells,
            "timeline": sim_timeline,
        },
    }
    if project_mode or project_extension is not None:
        ext = project_extension if project_extension is not None else load_project_extension()
        payload["project_mode"] = {
            "enabled": bool(project_mode),
            "fleet_size": int(ext.fleet_size),
            "vehicle_capacity": int(ext.vehicle_capacity),
            "vehicle_capabilities": [list(c) for c in ext.vehicle_capabilities],
            "charging_bays": int(ext.charging_bays),
            "parcels_per_day": int(ext.parcels_per_day),
            "stress_test_parcels": int(ext.stress_test_parcels),
            "horizon_slots": int(ext.horizon_slots),
            "risk_lambda": float(ext.risk_lambda),
            "disruptions": [
                {"slot": d.slot, "type": d.event_type, "target": d.target}
                for d in ext.disruptions
            ],
            "parcels": list(project_parcels) if project_parcels is not None else [],
            "vehicle_routes": list(project_vehicle_routes) if project_vehicle_routes is not None else [],
            "risk_overlay": dict(project_risk_overlay) if project_risk_overlay is not None else None,
        }
    return payload
