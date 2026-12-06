"""Comprehensive tests for Sprint 05 informed search, heuristics, and Part B experiment."""

import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from experiments.exp_part_b import run_part_b
from search import (
    HEURISTICS,
    DeliverySearchProblem,
    astar,
    check_admissibility_empirical,
    check_consistency_empirical,
    greedy_best_first,
    h_dakiya,
    h_farthest,
    h_manhattan,
    ids,
    solve_informed,
    ucs,
    weighted_astar,
)
from world import Instance, load_instance


def _make_synthetic_instance(
    size: int = 8,
    grid: np.ndarray | None = None,
    start: tuple[int, int] = (0, 0),
    stops: tuple[tuple[int, int], ...] = ((0, 5), (5, 5)),
    toll_gates: dict[tuple[int, int], int] | None = None,
    toll_budget: int = 10,
    jammer_towers: tuple[tuple[int, int], ...] = (),
    jammer_radius: int = 1,
    jammer_shield_cost: int = 0,
) -> Instance:
    """Create a minimal valid deterministic square Instance for unit testing."""
    arr = np.zeros((size, size), dtype=np.int64) if grid is None else grid.copy()
    arr.flags.writeable = False
    return Instance(
        instance_id="synthetic_informed",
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


def test_informed_modules_have_zero_external_pathfinding_imports():
    search_dir = Path(__file__).resolve().parent.parent / "search"
    banned = ("networkx", "simpleai", "aima", "gym", "pathfinding", "igraph")
    for fname in ("heuristics.py", "informed.py", "_common.py"):
        tree = ast.parse((search_dir / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert all(b not in alias.name for b in banned)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert all(b not in node.module for b in banned)


def test_heuristics_dominance_consistency_and_admissibility_synthetic():
    grid = np.zeros((8, 8), dtype=np.int64)
    grid[2, 2] = 2  # mud on stop (2, 2)
    grid[5, 6] = 1  # grass on stop (5, 6)
    grid[1:4, 4] = -1  # obstacle wall forcing detour
    inst = _make_synthetic_instance(
        size=8,
        grid=grid,
        start=(0, 0),
        stops=((2, 2), (5, 6), (6, 1)),
        toll_gates={(5, 6): 3, (1, 1): 2},
        toll_budget=8,
        jammer_towers=((5, 6),),
        jammer_radius=0,
        jammer_shield_cost=2,
    )
    prob = DeliverySearchProblem(inst)
    ucs_res = ucs(prob)
    assert ucs_res.success

    start = prob.initial_state
    assert 0 <= h_manhattan(start, prob) <= h_farthest(start, prob) <= h_dakiya(start, prob) <= ucs_res.total_cost

    for name, h_fn in HEURISTICS.items():
        c_report = check_consistency_empirical(prob, h_fn, max_states=3000)
        assert c_report["consistent"] is True, f"{name} consistency failed: {c_report['violations'][:2]}"
        a_report = check_admissibility_empirical(prob, h_fn, ucs_res.states_path, ucs_res.total_cost)
        assert a_report["admissible"] is True, f"{name} admissibility failed: {a_report['violations'][:2]}"
        astar_res = astar(prob, heuristic=name)
        assert astar_res.success
        assert astar_res.total_cost == ucs_res.total_cost


def test_official_instance_astar_optimality_and_heuristic_dominance():
    inst = load_instance()
    prob = DeliverySearchProblem(inst)
    ucs_res = ucs(prob)
    assert ucs_res.success

    res_man = astar(prob, heuristic="h_manhattan")
    res_far = astar(prob, heuristic="h_farthest")
    res_dak = astar(prob, heuristic="h_dakiya")

    for res in (res_man, res_far, res_dak):
        assert res.success
        assert res.total_cost == ucs_res.total_cost
        assert set(inst.delivery_stops).issubset(set(res.path))

    assert res_dak.nodes_expanded < res_far.nodes_expanded < res_man.nodes_expanded < ucs_res.nodes_expanded

    c_dak = check_consistency_empirical(prob, h_dakiya, max_states=15_000)
    a_dak = check_admissibility_empirical(prob, h_dakiya, ucs_res.states_path, ucs_res.total_cost)
    assert c_dak["consistent"] is True
    assert a_dak["admissible"] is True


def test_weighted_astar_suboptimality_gap_and_greedy_behavior():
    inst = load_instance()
    prob = DeliverySearchProblem(inst)
    opt = astar(prob, heuristic="h_dakiya")
    wa_mid = weighted_astar(prob, heuristic="h_dakiya", weight=1.5)
    wa_heavy = weighted_astar(prob, heuristic="h_dakiya", weight=3.0)
    greedy = greedy_best_first(prob, heuristic="h_dakiya")

    assert wa_mid.success and wa_heavy.success and greedy.success
    assert wa_mid.nodes_expanded < opt.nodes_expanded
    assert wa_heavy.nodes_expanded < wa_mid.nodes_expanded
    assert wa_heavy.total_cost > opt.total_cost
    assert wa_heavy.total_cost <= int(3.0 * opt.total_cost)
    assert greedy.total_cost > opt.total_cost
    assert greedy.nodes_expanded < opt.nodes_expanded


def test_solve_informed_dispatch_and_unreachable_failure():
    grid = np.zeros((6, 6), dtype=np.int64)
    grid[2, :] = -1
    inst = _make_synthetic_instance(size=6, grid=grid, start=(0, 0), stops=((5, 5),))
    prob = DeliverySearchProblem(inst)

    for algo in ("Greedy Best-First", "A*", "Weighted A*"):
        res = solve_informed(prob, algorithm=algo, heuristic="h_dakiya", weight=1.5)
        assert res.success is False
        assert res.failure_reason == "no_solution"

    with pytest.raises(ValueError, match="Unsupported informed"):
        solve_informed(prob, algorithm="UCS")


def test_ids_succeeds_under_tight_memory_where_astar_ooms():
    inst = load_instance()
    sub_inst = replace(inst, delivery_stops=(inst.delivery_stops[2],))
    prob = DeliverySearchProblem(sub_inst)

    res_astar = astar(prob, heuristic="h_manhattan", memory_limit_kb=20.0)
    res_ids = ids(prob, max_depth=16, memory_limit_kb=20.0)

    assert res_astar.success is False
    assert res_astar.failure_reason == "memory_limit_exceeded"
    assert res_ids.success is True
    assert res_ids.peak_memory_kb <= 20.0


def test_exp_part_b_generates_stamped_artifacts(tmp_path: Path):
    grid = np.zeros((8, 8), dtype=np.int64)
    grid[3, 1:6] = -1
    # Ensure at least one subproblem with 3 stops including (0, 2) for IDS tight-memory test
    inst = _make_synthetic_instance(
        size=8,
        grid=grid,
        start=(0, 0),
        stops=((0, 6), (7, 6), (5, 2)),
        toll_gates={(2, 0): 2},
        toll_budget=6,
    )
    out = run_part_b(instance=inst, output_dir=tmp_path, tree_max_expansions=500, memory_cap_kb=25.0)
    assert len(out["comparison_df"]) == 12
    assert len(out["memory_df"]) == 3
    for path in out["artifacts"].values():
        assert Path(path).exists()
