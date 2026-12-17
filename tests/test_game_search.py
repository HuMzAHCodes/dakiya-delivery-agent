"""Tests for Sprint 07 11x11 reduced game, Minimax/Alpha-Beta, and Interceptor rival."""

import math

import numpy as np
import pytest

from game import (
    CAPTURE_UTILITY,
    DELIVERY_UTILITY,
    MAX_PLAYER,
    MIN_PLAYER,
    ReducedGameContext,
    ReducedGameState,
    alpha_beta_decision,
    benchmark_minimax_vs_alphabeta,
    chebyshev_distance,
    compute_tactical_window,
    make_interceptor_policy,
    minimax_decision,
    order_moves,
)
from world import StochasticSimulator, load_instance
from world.instance import BLOCKED_CELL, Instance


def _make_open_arena(
    size: int = 11,
    *,
    start: tuple[int, int] = (2, 2),
    stops: tuple[tuple[int, int], ...] = ((2, 8),),
    obstacles: tuple[tuple[int, int], ...] = (),
) -> Instance:
    grid = np.zeros((size, size), dtype=np.int64)
    for r, c in obstacles:
        grid[r, c] = BLOCKED_CELL
    grid.flags.writeable = False
    return Instance(
        instance_id="test_arena",
        grid=grid,
        terrain_cost={"road": 1, "grass": 3, "mud": 4, "ford": 5},
        obstacle_density=0.0,
        start=start,
        delivery_stops=stops,
        adversary="interceptor",
        slip_probability=0.0,
        adversary_search_depth=3,
        assigned_twists=("toll_gates_budget", "wind_drift"),
        toll_gates={},
        toll_budget=0,
        wind_direction=(0, 0),
        wind_probability=0.0,
        overrides_applied=("synthetic_arena",),
    )


def test_reduced_window_bounds_and_inclusion():
    # Close positions near corners and interior must both sit inside the 11x11 bounds.
    pairs = [
        ((0, 0), (8, 9), 33),
        ((32, 31), (24, 22), 33),
        ((15, 16), (12, 19), 33),
        ((9, 4), (16, 12), 33),
    ]
    for agent_pos, rival_pos, n in pairs:
        assert chebyshev_distance(agent_pos, rival_pos) <= 10
        win = compute_tactical_window(agent_pos, rival_pos, n, window_size=11)
        assert win.height == 11
        assert win.width == 11
        assert 0 <= win.row_min and win.row_max < n
        assert 0 <= win.col_min and win.col_max < n
        assert win.contains(agent_pos)
        assert win.contains(rival_pos)

    # Distant pair (>10 cols apart) still produces a valid clamped 11x11 box.
    far_win = compute_tactical_window((9, 4), (16, 16), 33, window_size=11)
    assert far_win.height == 11 and far_win.width == 11
    assert 0 <= far_win.row_min and far_win.row_max < 33
    assert 0 <= far_win.col_min and far_win.col_max < 33


@pytest.mark.parametrize("depth", [2, 3])
@pytest.mark.parametrize("root_turn", [MIN_PLAYER, MAX_PLAYER])
def test_minimax_and_alphabeta_identical_values_and_pruning(depth: int, root_turn: str):
    arena = _make_open_arena(
        size=13,
        start=(5, 3),
        stops=((5, 10),),
        obstacles=((4, 6), (5, 6), (7, 6)),
    )
    context = ReducedGameContext.from_positions(arena, (5, 3), (6, 7))
    state = ReducedGameState(
        agent_pos=(5, 3),
        rival_pos=(6, 7),
        delivered_mask=0,
        turn=root_turn,  # type: ignore[arg-type]
        ply=0,
        budget_left=0,
    )

    mm = minimax_decision(state, context, depth=depth)
    ab_ordered = alpha_beta_decision(state, context, depth=depth, use_move_ordering=True)
    ab_unordered = alpha_beta_decision(state, context, depth=depth, use_move_ordering=False)

    assert math.isclose(mm.score, ab_ordered.score, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(mm.score, ab_unordered.score, rel_tol=1e-9, abs_tol=1e-9)
    assert ab_ordered.nodes_evaluated < mm.nodes_evaluated
    assert ab_ordered.nodes_evaluated <= ab_unordered.nodes_evaluated
    assert ab_ordered.pruned_branches > 0
    assert len(ab_ordered.rival_lookahead) >= 2


def test_move_ordering_prioritizes_capture_and_delivery():
    arena = _make_open_arena(size=11, start=(5, 5), stops=((5, 6),))
    context = ReducedGameContext.from_positions(arena, (5, 5), (5, 4))

    # Rival adjacent to agent -> immediate capture cell (5, 5) must be ordered first.
    rival_turn = ReducedGameState(
        agent_pos=(5, 5),
        rival_pos=(5, 4),
        delivered_mask=0,
        turn=MIN_PLAYER,
    )
    rival_moves = context.legal_moves(rival_turn)
    ordered_rival = order_moves(rival_turn, rival_moves, context)
    assert ordered_rival[0] == (5, 5)

    ab_capture = alpha_beta_decision(rival_turn, context, depth=3)
    assert ab_capture.best_move == (5, 5)
    assert ab_capture.score == -CAPTURE_UTILITY + 1.0

    # Agent adjacent to undelivered stop -> stop (5, 6) must be ordered first.
    agent_turn = ReducedGameState(
        agent_pos=(5, 5),
        rival_pos=(2, 2),
        delivered_mask=0,
        turn=MAX_PLAYER,
    )
    ordered_agent = order_moves(agent_turn, context.legal_moves(agent_turn), context)
    assert ordered_agent[0] == (5, 6)

    ab_deliver = alpha_beta_decision(agent_turn, context, depth=2)
    assert ab_deliver.best_move == (5, 6)
    assert ab_deliver.score == DELIVERY_UTILITY - 1.0


def test_interceptor_policy_bfs_close_in_and_simulator_duel():
    inst = load_instance()
    policy = make_interceptor_policy(inst, depth=inst.adversary_search_depth)

    # Initially on de0537b9, start=(9,4) and spawn=(16,16) have col diff 12 > 10.
    sim_tmp = StochasticSimulator(inst)
    init_rival = sim_tmp.initial_rival_pos
    assert chebyshev_distance(inst.start, init_rival) > 10
    nxt_pos, pv = policy(inst.start, init_rival, inst, 0, inst.toll_budget)
    assert inst.is_free(nxt_pos)
    assert len(pv) >= 2
    assert chebyshev_distance(inst.start, nxt_pos) <= chebyshev_distance(inst.start, init_rival)

    # Synthetic close-quarters capture duel where rival intercepts predictable agent.
    corridor = _make_open_arena(size=11, start=(5, 1), stops=((5, 9),))
    duel_sim = StochasticSimulator(corridor, initial_rival_pos=(4, 5), enable_rival=True)
    duel_res = duel_sim.run(rng=42)
    assert duel_res.captured is True
    assert duel_res.success is False
    assert len(duel_res.rival_lookahead) >= 2


def test_official_instance_interceptor_rollout_and_benchmark():
    inst = load_instance()
    sim = StochasticSimulator(inst, enable_rival=True)
    res_a = sim.run(rng=42)
    res_b = sim.run(rng=42)

    # Reproducibility check
    assert res_a.executed_path == res_b.executed_path
    assert res_a.captured == res_b.captured
    assert res_a.rival_lookahead == res_b.rival_lookahead
    assert any(f.rival != sim.initial_rival_pos for f in res_a.frames)
    assert len(res_a.rival_lookahead) >= 2

    # Pick a frame inside 11x11 tactical range for Minimax vs Alpha-Beta pruning benchmark.
    tactical = next(
        (f for f in res_a.frames if chebyshev_distance(f.agent, f.rival) <= 10),
        None,
    )
    assert tactical is not None

    rows = benchmark_minimax_vs_alphabeta(
        inst,
        agent_pos=tactical.agent,
        rival_pos=tactical.rival,
        depths=[2, inst.adversary_search_depth],
    )
    assert len(rows) == 2
    for row in rows:
        assert row["scores_match"] is True
        assert int(row["alphabeta_nodes"]) < int(row["minimax_nodes"])
        assert float(row["pruning_pct"]) > 0.0
