"""Vectorized and loop-based terrain cost maps and microbenchmarks (Part A)."""

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

import config
from oel_instance import TERRAINS
from world.instance import BLOCKED_CELL, Instance


@dataclass(frozen=True)
class CostMapBenchmarkResult:
    """Timing comparison between vectorized NumPy and pure-Python nested loops."""

    grid_size: int
    num_cells: int
    repeats: int
    vectorized_mean_ms: float
    vectorized_std_ms: float
    loop_mean_ms: float
    loop_std_ms: float
    speedup: float
    outputs_identical: bool


def _validate_grid_codes(grid: np.ndarray) -> None:
    """Ensure every cell code is either BLOCKED_CELL (-1) or a valid terrain index."""
    if grid.ndim != 2 or grid.shape[0] != grid.shape[1]:
        raise ValueError(f"Expected square 2D grid, got shape {grid.shape}.")
    min_code = int(grid.min())
    max_code = int(grid.max())
    if min_code < BLOCKED_CELL or max_code >= len(TERRAINS):
        raise ValueError(
            f"Grid contains invalid terrain code outside [{BLOCKED_CELL}, {len(TERRAINS) - 1}]."
        )


def build_cost_lookup(instance: Instance) -> np.ndarray:
    """Build a 5-entry float64 lookup vector ordered [road, grass, mud, ford, inf].

    Because BLOCKED_CELL is -1, indexing ``lookup[grid]`` naturally maps -1 to the
    final ``np.inf`` entry while mapping 0..3 to each terrain traversal cost.
    """
    ordered_costs = [float(instance.terrain_cost[name]) for name in TERRAINS]
    ordered_costs.append(float(np.inf))
    return np.asarray(ordered_costs, dtype=np.float64)


def build_cost_map_vectorized(instance: Instance) -> np.ndarray:
    """Build the float64 traversal cost map using NumPy fancy indexing.

    Args:
        instance: Loaded city ``Instance``.

    Returns:
        2D float64 NumPy array of shape ``(N, N)`` where blocked cells equal ``np.inf``.
    """
    _validate_grid_codes(instance.grid)
    lookup = build_cost_lookup(instance)
    return lookup[instance.grid]


def build_cost_map_loop(instance: Instance) -> np.ndarray:
    """Build the float64 traversal cost map using explicit nested Python loops.

    Args:
        instance: Loaded city ``Instance``.

    Returns:
        2D float64 NumPy array bit-for-bit identical to ``build_cost_map_vectorized``.
    """
    _validate_grid_codes(instance.grid)
    grid_list: list[list[int]] = instance.grid.tolist()
    n = len(grid_list)
    costs_by_code = {idx: float(instance.terrain_cost[name]) for idx, name in enumerate(TERRAINS)}
    out = np.empty((n, n), dtype=np.float64)

    for r in range(n):
        row_codes = grid_list[r]
        for c in range(n):
            code = row_codes[c]
            out[r, c] = float(np.inf) if code == BLOCKED_CELL else costs_by_code[code]
    return out


def summarize_terrain_distribution(instance: Instance) -> list[dict[str, Any]]:
    """Summarize cell counts, percentage share, unit cost, and traction risk."""
    total_cells = instance.grid_size * instance.grid_size
    codes, counts = np.unique(instance.grid, return_counts=True)
    count_map = {int(code): int(cnt) for code, cnt in zip(codes, counts)}

    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(TERRAINS):
        cnt = count_map.get(idx, 0)
        risk = "High Resistance / Slick" if name in ("mud", "ford") else "Standard Traction"
        rows.append(
            {
                "code": idx,
                "terrain": name,
                "unit_cost": float(instance.terrain_cost[name]),
                "cells": cnt,
                "share_pct": round((cnt / total_cells) * 100.0, 2),
                "surface_note": risk,
            }
        )

    blocked_cnt = count_map.get(BLOCKED_CELL, 0)
    rows.append(
        {
            "code": BLOCKED_CELL,
            "terrain": "blocked",
            "unit_cost": float(np.inf),
            "cells": blocked_cnt,
            "share_pct": round((blocked_cnt / total_cells) * 100.0, 2),
            "surface_note": "Impassable Building",
        }
    )
    return rows


def _time_builder(builder_fn, instance: Instance, repeats: int, warmup: int) -> tuple[float, float]:
    """Measure mean and standard deviation runtime in milliseconds across repeats."""
    for _ in range(warmup):
        builder_fn(instance)

    samples_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        builder_fn(instance)
        t1 = time.perf_counter()
        samples_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(samples_ms, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if repeats > 1 else 0.0


def benchmark_cost_map(
    instance: Instance,
    repeats: int = 200,
    warmup: int = 10,
) -> CostMapBenchmarkResult:
    """Benchmark vectorized fancy indexing vs pure-Python nested loop cost mapping."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1.")

    vec_map = build_cost_map_vectorized(instance)
    loop_map = build_cost_map_loop(instance)
    identical = bool(np.array_equal(vec_map, loop_map))

    vec_mean, vec_std = _time_builder(build_cost_map_vectorized, instance, repeats, warmup)
    loop_mean, loop_std = _time_builder(build_cost_map_loop, instance, repeats, warmup)
    speedup = loop_mean / max(vec_mean, 1e-9)

    return CostMapBenchmarkResult(
        grid_size=instance.grid_size,
        num_cells=instance.grid_size * instance.grid_size,
        repeats=repeats,
        vectorized_mean_ms=vec_mean,
        vectorized_std_ms=vec_std,
        loop_mean_ms=loop_mean,
        loop_std_ms=loop_std,
        speedup=speedup,
        outputs_identical=identical,
    )


def benchmark_scaling(
    instance: Instance,
    sizes: tuple[int, ...] = (20, 33, 64, 128, 256),
    repeats: int = 80,
) -> list[CostMapBenchmarkResult]:
    """Benchmark vectorized speedup across synthetic grid scales alongside official 33x33."""
    rng = np.random.default_rng(config.seed_for("cost_map_scaling"))
    results: list[CostMapBenchmarkResult] = []

    for n in sizes:
        if n == instance.grid_size:
            target = instance
        else:
            synth_grid = rng.choice(4, size=(n, n), p=[0.4, 0.3, 0.2, 0.1])
            synth_grid[rng.random((n, n)) < instance.obstacle_density] = BLOCKED_CELL
            synth_grid.setflags(write=False)
            target = Instance(
                instance_id=f"synth_{n}",
                grid=synth_grid,
                terrain_cost=dict(instance.terrain_cost),
                obstacle_density=instance.obstacle_density,
                start=(0, 0),
                delivery_stops=((n - 1, n - 1),),
                adversary=instance.adversary,
                slip_probability=instance.slip_probability,
                adversary_search_depth=instance.adversary_search_depth,
                assigned_twists=instance.assigned_twists,
            )
        results.append(benchmark_cost_map(target, repeats=repeats, warmup=5))

    return results
