"""Tests for Part B single-search formulation and from-scratch uninformed planners."""

import ast
from pathlib import Path

import numpy as np

from search import DeliverySearchProblem, DeliveryState, bfs, dls, ids, solve_uninformed, ucs
from world import Instance, load_instance


def _make_synthetic_instance(
    grid_rows: list[list[int]],
    start: tuple[int, int],
    stops: tuple[tuple[int, int], ...],
    toll_gates: dict[tuple[int, int], int] | None = None,
    toll_budget: int = 0,
    jammer_towers: tuple[tuple[int, int], ...] = (),
    jammer_radius: int = 0,
    jammer_shield_cost: int = 0,
) -> Instance:
    arr = np.asarray(grid_rows, dtype=np.int64)
    arr.flags.writeable = False
    return Instance(
        instance_id="synthetic",
        grid=arr,
        terrain_cost={"road": 1, "grass": 3, "mud": 4, "ford": 5},
        obstacle_density=0.0,
        start=start,
        delivery_stops=stops,
        adversary="interceptor",
        slip_probability=0.0,
        adversary_search_depth=3,
        assigned_twists=("toll_gates_budget", "wind_drift"),
        toll_gates=toll_gates or {},
        toll_budget=toll_budget,
        wind_direction=(0, 0),
        wind_probability=0.0,
        jammer_towers=jammer_towers,
        jammer_radius=jammer_radius,
        rival_jammer_radius=0,
        jammer_shield_cost=jammer_shield_cost,
    )


def _assert_valid_tour(problem: DeliverySearchProblem, path: tuple[tuple[int, int], ...]) -> None:
    inst = problem.instance
    assert path, "Expected non-empty path"
    assert path[0] == inst.start
    for i in range(len(path) - 1):
        r1, c1 = path[i]
        r2, c2 = path[i + 1]
        assert abs(r1 - r2) + abs(c1 - c2) == 1, f"Non-cardinal step {(r1, c1)} -> {(r2, c2)}"
        assert inst.is_free((r2, c2)), f"Stepped onto blocked/invalid cell {(r2, c2)}"
    visited = set(path)
    for stop in inst.delivery_stops:
        assert stop in visited, f"Missed delivery stop {stop}"


def test_zero_external_shortest_path_imports():
    forbidden = {"networkx", "scipy", "ortools", "igraph", "pathfinding"}
    search_dir = Path(__file__).resolve().parent.parent / "search"
    py_files = list(search_dir.glob("*.py"))
    assert py_files, "Expected Python modules in search/"

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden


def test_problem_transitions_respect_toll_budget_and_jammer_cost():
    # 3x3 all roads; toll gate at (0, 1) fee=2, jammer tower at (1, 1) radius=1 cost=3
    inst = _make_synthetic_instance(
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        start=(0, 0),
        stops=((0, 2), (2, 2)),
        toll_gates={(0, 1): 2},
        toll_budget=2,
        jammer_towers=((1, 1),),
        jammer_radius=1,
        jammer_shield_cost=3,
    )
    problem = DeliverySearchProblem(inst)
    s0 = problem.initial_state
    assert s0 == DeliveryState(row=0, col=0, delivered_mask=0, budget_left=2)

    succ = {action: (nxt, cost) for action, nxt, cost in problem.successors(s0)}
    # Moving East to (0, 1): road (1) + toll (2) + jammer (3, since dist((0,1),(1,1)) == 1 <= 1) = 6
    nxt_east, cost_east = succ["E"]
    assert nxt_east == DeliveryState(row=0, col=1, delivered_mask=0, budget_left=0)
    assert cost_east == 6

    # Re-entering (0, 1) from (0, 2) with budget_left=0 must be blocked by toll gate fee=2.
    after_stop0 = DeliveryState(row=0, col=2, delivered_mask=1, budget_left=0)
    after_succ_cells = {(nxt.row, nxt.col) for _, nxt, _ in problem.successors(after_stop0)}
    assert (0, 1) not in after_succ_cells


def test_bfs_vs_ucs_vs_dls_vs_ids_on_cost_vs_hop_grid():
    # Direct top row is 3 steps (ford + ford + road = 11);
    # Detour along bottom road loop is 5 steps (5 * road = 5).
    # 0=road(1), 3=ford(5), -1=wall (square 4x4 grid)
    grid = [
        [0, 3, 3, 0],
        [0, 0, 0, 0],
        [-1, -1, -1, -1],
        [-1, -1, -1, -1],
    ]
    inst = _make_synthetic_instance(grid, start=(0, 0), stops=((0, 3),))
    problem = DeliverySearchProblem(inst)

    res_bfs = bfs(problem)
    res_ucs = ucs(problem)
    res_dls = dls(problem, depth_limit=8)
    res_ids = ids(problem, max_depth=8)

    for res in (res_bfs, res_ucs, res_dls, res_ids):
        assert res.success is True
        _assert_valid_tour(problem, res.path)
        assert res.total_cost == problem.path_cost(res.states_path)

    # BFS minimizes hop count (through fords), UCS minimizes total terrain cost (along road loop).
    assert res_bfs.path_length == 3
    assert res_bfs.total_cost == 11
    assert res_ucs.path_length == 5
    assert res_ucs.total_cost == 5
    assert res_ids.path_length == res_bfs.path_length


def test_dls_ids_cycle_prevention_cutoff_and_memory_budget():
    # Open 3x3 grid with unreachable isolated stop -> tests cycle avoidance + clean failure
    grid = [
        [0, 0, -1],
        [0, 0, -1],
        [-1, -1, 0],
    ]
    inst_unreachable = _make_synthetic_instance(grid, start=(0, 0), stops=((2, 2),))
    prob_unreachable = DeliverySearchProblem(inst_unreachable)

    for fn in (bfs, ucs, lambda p: dls(p, depth_limit=10), lambda p: ids(p, max_depth=10)):
        res = fn(prob_unreachable)
        assert res.success is False
        assert res.failure_reason == "no_solution"

    # Reachable square 4x4 grid with short depth limit triggers depth_limit_reached
    open_grid = [[0, 0, 0, 0] for _ in range(4)]
    inst_open = _make_synthetic_instance(open_grid, start=(0, 0), stops=((3, 3),))
    prob_open = DeliverySearchProblem(inst_open)

    short_dls = dls(prob_open, depth_limit=2)
    assert short_dls.success is False
    assert short_dls.failure_reason == "depth_limit_reached"

    capped_ids = ids(prob_open, max_depth=20, max_expansions=5)
    assert capped_ids.success is False
    assert capped_ids.failure_reason == "node_budget_exceeded"

    mem_capped = ucs(prob_open, memory_limit_kb=0.0001)
    assert mem_capped.success is False
    assert mem_capped.failure_reason == "memory_limit_exceeded"


def test_uninformed_planners_on_official_instance_de0537b9():
    inst = load_instance()
    problem = DeliverySearchProblem(inst)

    res_bfs = bfs(problem)
    res_ucs = ucs(problem)

    assert res_bfs.success is True
    assert res_ucs.success is True
    _assert_valid_tour(problem, res_bfs.path)
    _assert_valid_tour(problem, res_ucs.path)

    assert res_bfs.path_length <= res_ucs.path_length
    assert res_ucs.total_cost <= res_bfs.total_cost
    assert res_ucs.budget_used <= inst.toll_budget
    assert res_bfs.budget_used <= inst.toll_budget
    assert res_ucs.nodes_expanded > 0
    assert res_ucs.peak_memory_kb > 0.0
    assert res_ucs.runtime_ms > 0.0

    # Enabling 3rd custom twist (Jammer Zones) must keep UCS valid with cost >= base cost
    inst_jammers = load_instance(third_twist_enabled=True)
    prob_jammers = DeliverySearchProblem(inst_jammers)
    res_ucs_jammers = solve_uninformed("UCS", prob_jammers)
    assert res_ucs_jammers.success is True
    _assert_valid_tour(prob_jammers, res_ucs_jammers.path)
    assert res_ucs_jammers.total_cost >= res_ucs.total_cost

    # DLS / IDS terminate cleanly under bounded expansions on 33x33 without hanging
    res_dls_cap = dls(problem, depth_limit=20, max_expansions=2000)
    res_ids_cap = ids(problem, max_depth=45, max_expansions=2000)
    assert res_dls_cap.nodes_expanded <= 2000
    assert res_ids_cap.nodes_expanded <= 2000
    assert len(res_dls_cap.expanded_order) > 0
    assert len(res_ids_cap.expanded_order) > 0
