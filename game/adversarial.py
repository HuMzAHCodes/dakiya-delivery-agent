"""From-scratch Minimax and Alpha-Beta search with custom move ordering (Part C).

Implements deterministic two-player zero-sum game-tree search over
``ReducedGameState`` with Principal Variation (PV) extraction, exact node and
branch-cutoff accounting, and domain-tailored move ordering for Dakiya
(``MAX``) and Interceptor (``MIN``).
"""

from dataclasses import dataclass
import math
import time
from typing import TYPE_CHECKING, Callable

from game.reduced_game import (
    DEFAULT_WINDOW_SIZE,
    MAX_PLAYER,
    MIN_PLAYER,
    PlayerRole,
    ReducedGameContext,
    ReducedGameState,
    bfs_distance_map,
    bfs_next_step,
    chebyshev_distance,
    default_evaluate_state,
    manhattan_distance,
)

if TYPE_CHECKING:
    from world.instance import Instance

EvalFn = Callable[[ReducedGameState, ReducedGameContext], float]


@dataclass(frozen=True)
class AdversarialResult:
    """Structured output returned by ``minimax_decision`` and ``alpha_beta_decision``."""

    algorithm: str
    best_move: tuple[int, int]
    score: float
    depth: int
    nodes_evaluated: int
    leaf_evaluations: int
    pruned_branches: int
    pv_actions: tuple[tuple[PlayerRole, tuple[int, int]], ...]
    rival_lookahead: tuple[tuple[int, int], ...]


def order_moves(
    state: ReducedGameState,
    moves: list[tuple[int, int]],
    context: ReducedGameContext,
) -> list[tuple[int, int]]:
    """Order legal moves to maximize Alpha-Beta cutoff efficiency.

    - ``MAX`` (Dakiya): prioritizes immediate parcel delivery, obstacle-aware
      progress toward the active target stop, wider separation from the
      Interceptor, lower terrain cost, and prefers motion over staying put.
    - ``MIN`` (Interceptor): prioritizes immediate capture, Manhattan closure on
      Dakiya, corridor-cutting toward Dakiya's target stop, and motion over stay.
    """
    if len(moves) <= 1:
        return list(moves)

    target = context.next_target_stop(state.agent_pos, state.delivered_mask)
    dmap = context.stop_dist_maps.get(target) if target is not None else None

    if state.turn == MAX_PLAYER:
        def max_key(cand: tuple[int, int]) -> tuple[int, int, int, int, int, tuple[int, int]]:
            delivers_now = 0 if (
                cand in context.stop_to_bit and not (state.delivered_mask & context.stop_to_bit[cand])
            ) else 1
            is_stay = 1 if cand == state.agent_pos else 0
            target_d = int(dmap[cand[0], cand[1]]) if dmap is not None else 0
            sep = -manhattan_distance(cand, state.rival_pos)
            terrain_cost = int(context.cost_map[cand[0], cand[1]])
            return (delivers_now, is_stay, target_d, sep, terrain_cost, cand)

        return sorted(moves, key=max_key)

    def min_key(cand: tuple[int, int]) -> tuple[int, int, int, int, tuple[int, int]]:
        captures_now = 0 if cand == state.agent_pos else 1
        agent_dist = manhattan_distance(cand, state.agent_pos)
        corridor_dist = int(dmap[cand[0], cand[1]]) if dmap is not None else 0
        is_stay = 1 if cand == state.rival_pos else 0
        return (captures_now, agent_dist, corridor_dist, is_stay, cand)

    return sorted(moves, key=min_key)


def _extract_rival_lookahead(
    root_state: ReducedGameState,
    pv_actions: tuple[tuple[PlayerRole, tuple[int, int]], ...],
) -> tuple[tuple[int, int], ...]:
    """Collect the Interceptor positions traversed along the Principal Variation."""
    positions: list[tuple[int, int]] = [root_state.rival_pos]
    for role, pos in pv_actions:
        if role == MIN_PLAYER:
            positions.append(pos)
    return tuple(positions)


def _validate_search_inputs(
    state: ReducedGameState,
    context: ReducedGameContext,
    depth: int,
) -> list[tuple[int, int]]:
    if depth < 1:
        raise ValueError(f"Adversarial search depth must be >= 1, got {depth}.")
    moves = context.legal_moves(state)
    if not moves:
        return [state.active_pos()]
    return moves


def minimax_decision(
    state: ReducedGameState,
    context: ReducedGameContext,
    depth: int,
    eval_fn: EvalFn = default_evaluate_state,
    *,
    use_move_ordering: bool = True,
) -> AdversarialResult:
    """Compute exact Minimax decision over the bounded ``11x11`` tactical game."""
    root_moves = _validate_search_inputs(state, context, depth)
    if use_move_ordering:
        root_moves = order_moves(state, root_moves, context)

    nodes_evaluated = 0
    leaf_evaluations = 0

    def search(
        cur_state: ReducedGameState,
        remaining_depth: int,
    ) -> tuple[float, list[tuple[PlayerRole, tuple[int, int]]]]:
        nonlocal nodes_evaluated, leaf_evaluations
        nodes_evaluated += 1

        if remaining_depth == 0 or context.is_terminal(cur_state):
            leaf_evaluations += 1
            return float(eval_fn(cur_state, context)), []

        moves = context.legal_moves(cur_state)
        if not moves:
            leaf_evaluations += 1
            return float(eval_fn(cur_state, context)), []
        if use_move_ordering:
            moves = order_moves(cur_state, moves, context)

        maximizing = cur_state.turn == MAX_PLAYER
        best_val = float("-inf") if maximizing else float("inf")
        best_pv: list[tuple[PlayerRole, tuple[int, int]]] = []

        for move in moves:
            nxt_state = context.apply_move(cur_state, move)
            val, child_pv = search(nxt_state, remaining_depth - 1)
            if (maximizing and val > best_val) or (not maximizing and val < best_val):
                best_val = val
                best_pv = [(cur_state.turn, move), *child_pv]

        return best_val, best_pv

    nodes_evaluated += 1
    if context.is_terminal(state):
        leaf_evaluations += 1
        val = float(eval_fn(state, context))
        fallback_move = state.active_pos()
        return AdversarialResult(
            algorithm="Minimax",
            best_move=fallback_move,
            score=val,
            depth=depth,
            nodes_evaluated=nodes_evaluated,
            leaf_evaluations=leaf_evaluations,
            pruned_branches=0,
            pv_actions=(),
            rival_lookahead=(state.rival_pos,),
        )

    maximizing_root = state.turn == MAX_PLAYER
    best_score = float("-inf") if maximizing_root else float("inf")
    best_move = root_moves[0]
    best_pv: list[tuple[PlayerRole, tuple[int, int]]] = []

    for move in root_moves:
        nxt = context.apply_move(state, move)
        score, child_pv = search(nxt, depth - 1)
        if (maximizing_root and score > best_score) or (not maximizing_root and score < best_score):
            best_score = score
            best_move = move
            best_pv = [(state.turn, move), *child_pv]

    pv_tuple = tuple(best_pv)
    return AdversarialResult(
        algorithm="Minimax",
        best_move=best_move,
        score=float(best_score),
        depth=depth,
        nodes_evaluated=nodes_evaluated,
        leaf_evaluations=leaf_evaluations,
        pruned_branches=0,
        pv_actions=pv_tuple,
        rival_lookahead=_extract_rival_lookahead(state, pv_tuple),
    )


def alpha_beta_decision(
    state: ReducedGameState,
    context: ReducedGameContext,
    depth: int,
    eval_fn: EvalFn = default_evaluate_state,
    *,
    use_move_ordering: bool = True,
) -> AdversarialResult:
    """Compute exact Alpha-Beta pruning decision over the bounded ``11x11`` game."""
    root_moves = _validate_search_inputs(state, context, depth)
    if use_move_ordering:
        root_moves = order_moves(state, root_moves, context)

    nodes_evaluated = 0
    leaf_evaluations = 0
    pruned_branches = 0

    def search(
        cur_state: ReducedGameState,
        remaining_depth: int,
        alpha: float,
        beta: float,
    ) -> tuple[float, list[tuple[PlayerRole, tuple[int, int]]]]:
        nonlocal nodes_evaluated, leaf_evaluations, pruned_branches
        nodes_evaluated += 1

        if remaining_depth == 0 or context.is_terminal(cur_state):
            leaf_evaluations += 1
            return float(eval_fn(cur_state, context)), []

        moves = context.legal_moves(cur_state)
        if not moves:
            leaf_evaluations += 1
            return float(eval_fn(cur_state, context)), []
        if use_move_ordering:
            moves = order_moves(cur_state, moves, context)

        best_pv: list[tuple[PlayerRole, tuple[int, int]]] = []
        if cur_state.turn == MAX_PLAYER:
            value = float("-inf")
            for idx, move in enumerate(moves):
                nxt_state = context.apply_move(cur_state, move)
                child_val, child_pv = search(nxt_state, remaining_depth - 1, alpha, beta)
                if child_val > value:
                    value = child_val
                    best_pv = [(cur_state.turn, move), *child_pv]
                if value > alpha:
                    alpha = value
                if alpha >= beta:
                    pruned_branches += len(moves) - idx - 1
                    break
            return value, best_pv

        value = float("inf")
        for idx, move in enumerate(moves):
            nxt_state = context.apply_move(cur_state, move)
            child_val, child_pv = search(nxt_state, remaining_depth - 1, alpha, beta)
            if child_val < value:
                value = child_val
                best_pv = [(cur_state.turn, move), *child_pv]
            if value < beta:
                beta = value
            if beta <= alpha:
                pruned_branches += len(moves) - idx - 1
                break
        return value, best_pv

    nodes_evaluated += 1
    if context.is_terminal(state):
        leaf_evaluations += 1
        val = float(eval_fn(state, context))
        return AdversarialResult(
            algorithm="Alpha-Beta",
            best_move=state.active_pos(),
            score=val,
            depth=depth,
            nodes_evaluated=nodes_evaluated,
            leaf_evaluations=leaf_evaluations,
            pruned_branches=0,
            pv_actions=(),
            rival_lookahead=(state.rival_pos,),
        )

    maximizing_root = state.turn == MAX_PLAYER
    alpha = float("-inf")
    beta = float("inf")
    best_score = float("-inf") if maximizing_root else float("inf")
    best_move = root_moves[0]
    best_pv: list[tuple[PlayerRole, tuple[int, int]]] = []

    for idx, move in enumerate(root_moves):
        nxt = context.apply_move(state, move)
        score, child_pv = search(nxt, depth - 1, alpha, beta)
        if maximizing_root:
            if score > best_score:
                best_score = score
                best_move = move
                best_pv = [(state.turn, move), *child_pv]
            if best_score > alpha:
                alpha = best_score
        else:
            if score < best_score:
                best_score = score
                best_move = move
                best_pv = [(state.turn, move), *child_pv]
            if best_score < beta:
                beta = best_score

        if alpha >= beta:
            pruned_branches += len(root_moves) - idx - 1
            break

    pv_tuple = tuple(best_pv)
    return AdversarialResult(
        algorithm="Alpha-Beta",
        best_move=best_move,
        score=float(best_score),
        depth=depth,
        nodes_evaluated=nodes_evaluated,
        leaf_evaluations=leaf_evaluations,
        pruned_branches=pruned_branches,
        pv_actions=pv_tuple,
        rival_lookahead=_extract_rival_lookahead(state, pv_tuple),
    )


def make_interceptor_policy(
    instance: "Instance",
    *,
    depth: int | None = None,
    eval_fn: EvalFn = default_evaluate_state,
    window_size: int = DEFAULT_WINDOW_SIZE,
    use_move_ordering: bool = True,
):
    """Build a stateful cached ``RivalPolicyFn`` powered by Alpha-Beta search.

    Reuses precomputed terrain cost and stop BFS distance maps across rollouts.
    When Dakiya and Interceptor are farther apart than ``window_size - 1``
    (Chebyshev), Interceptor closes 1 step along the shortest obstacle-aware
    BFS corridor and returns a preview lookahead; once inside the ``11x11``
    tactical window, it executes full ``alpha_beta_decision``.
    """
    from world.cost_map import build_cost_map_vectorized

    search_depth = max(1, int(depth if depth is not None else instance.adversary_search_depth))
    cached_cost_map = build_cost_map_vectorized(instance)
    cached_stop_maps = {
        stop: bfs_distance_map(instance, stop) for stop in instance.delivery_stops
    }

    def policy(
        agent_pos: tuple[int, int],
        rival_pos: tuple[int, int],
        inst: "Instance",
        delivered_mask: int,
        budget_left: int,
    ) -> tuple[tuple[int, int], tuple[tuple[int, int], ...]]:
        if agent_pos == rival_pos:
            return rival_pos, (rival_pos,)

        if chebyshev_distance(agent_pos, rival_pos) > window_size - 1:
            dmap_to_agent = bfs_distance_map(inst, agent_pos)
            lookahead: list[tuple[int, int]] = [rival_pos]
            cursor = rival_pos
            preview_steps = max(1, (search_depth + 1) // 2 + 1)
            for _ in range(preview_steps):
                nxt = bfs_next_step(inst, cursor, agent_pos, dist_map_to_goal=dmap_to_agent)
                if nxt == cursor:
                    break
                lookahead.append(nxt)
                cursor = nxt
                if cursor == agent_pos:
                    break
            next_move = lookahead[1] if len(lookahead) >= 2 else rival_pos
            return next_move, tuple(lookahead)

        context = ReducedGameContext.from_positions(
            inst,
            agent_pos=agent_pos,
            rival_pos=rival_pos,
            window_size=window_size,
            cached_stop_maps=cached_stop_maps,
            cached_cost_map=cached_cost_map,
        )
        root_state = ReducedGameState(
            agent_pos=agent_pos,
            rival_pos=rival_pos,
            delivered_mask=delivered_mask,
            turn=MIN_PLAYER,
            ply=0,
            budget_left=budget_left,
        )
        ab_res = alpha_beta_decision(
            root_state,
            context,
            depth=search_depth,
            eval_fn=eval_fn,
            use_move_ordering=use_move_ordering,
        )
        return ab_res.best_move, ab_res.rival_lookahead

    return policy


def benchmark_minimax_vs_alphabeta(
    instance: "Instance",
    agent_pos: tuple[int, int],
    rival_pos: tuple[int, int],
    *,
    delivered_mask: int = 0,
    budget_left: int | None = None,
    depths: tuple[int, ...] | list[int] | None = None,
    eval_fn: EvalFn = default_evaluate_state,
    window_size: int = DEFAULT_WINDOW_SIZE,
) -> list[dict[str, float | int | bool]]:
    """Benchmark Minimax vs move-ordered Alpha-Beta across search depths."""
    max_d = max(2, int(instance.adversary_search_depth))
    depth_list = list(depths) if depths is not None else list(range(2, max_d + 1))
    eff_budget = int(instance.toll_budget) if budget_left is None else int(budget_left)

    context = ReducedGameContext.from_positions(
        instance,
        agent_pos=agent_pos,
        rival_pos=rival_pos,
        window_size=window_size,
    )
    root_state = ReducedGameState(
        agent_pos=agent_pos,
        rival_pos=rival_pos,
        delivered_mask=delivered_mask,
        turn=MIN_PLAYER,
        ply=0,
        budget_left=eff_budget,
    )

    rows: list[dict[str, float | int | bool]] = []
    for d in depth_list:
        t0 = time.perf_counter()
        mm = minimax_decision(root_state, context, depth=int(d), eval_fn=eval_fn, use_move_ordering=True)
        mm_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        ab = alpha_beta_decision(root_state, context, depth=int(d), eval_fn=eval_fn, use_move_ordering=True)
        ab_ms = (time.perf_counter() - t1) * 1000.0

        nodes_saved = mm.nodes_evaluated - ab.nodes_evaluated
        pruning_pct = (100.0 * nodes_saved / mm.nodes_evaluated) if mm.nodes_evaluated > 0 else 0.0
        rows.append(
            {
                "depth": int(d),
                "minimax_score": float(mm.score),
                "alphabeta_score": float(ab.score),
                "scores_match": bool(math.isclose(mm.score, ab.score, rel_tol=1e-9, abs_tol=1e-9)),
                "minimax_nodes": int(mm.nodes_evaluated),
                "alphabeta_nodes": int(ab.nodes_evaluated),
                "nodes_saved": int(nodes_saved),
                "pruning_pct": round(float(pruning_pct), 2),
                "cutoffs": int(ab.pruned_branches),
                "minimax_ms": round(float(mm_ms), 3),
                "alphabeta_ms": round(float(ab_ms), 3),
            }
        )
    return rows
