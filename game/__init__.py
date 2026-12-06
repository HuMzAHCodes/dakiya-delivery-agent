"""Adversarial two-player reduced game and game-tree search (Part C).

Exports the ``11x11`` local tactical arena (``ReducedGameState``,
``ReducedGameContext``, ``ReducedWindow``) and from-scratch zero-sum search
algorithms (``minimax_decision``, ``alpha_beta_decision``).
"""

from game.adversarial import (
    AdversarialResult,
    EvalFn,
    alpha_beta_decision,
    benchmark_minimax_vs_alphabeta,
    make_interceptor_policy,
    minimax_decision,
    order_moves,
)
from game.reduced_game import (
    CAPTURE_UTILITY,
    DEFAULT_WINDOW_SIZE,
    DELIVERY_UTILITY,
    MAX_PLAYER,
    MIN_PLAYER,
    ReducedGameContext,
    ReducedGameState,
    ReducedWindow,
    bfs_distance_map,
    bfs_next_step,
    chebyshev_distance,
    compute_tactical_window,
    default_evaluate_state,
    manhattan_distance,
)

__all__ = [
    "AdversarialResult",
    "CAPTURE_UTILITY",
    "DEFAULT_WINDOW_SIZE",
    "DELIVERY_UTILITY",
    "EvalFn",
    "MAX_PLAYER",
    "MIN_PLAYER",
    "ReducedGameContext",
    "ReducedGameState",
    "ReducedWindow",
    "alpha_beta_decision",
    "benchmark_minimax_vs_alphabeta",
    "bfs_distance_map",
    "bfs_next_step",
    "chebyshev_distance",
    "compute_tactical_window",
    "default_evaluate_state",
    "make_interceptor_policy",
    "manhattan_distance",
    "minimax_decision",
    "order_moves",
]
