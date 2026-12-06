"""Unit and integration tests for Part A vectorized cost maps and experiment runner."""

import numpy as np
import pytest

import config
from experiments.exp_part_a import run_part_a
from world import (
    BLOCKED_CELL,
    Instance,
    benchmark_cost_map,
    benchmark_scaling,
    build_cost_map_loop,
    build_cost_map_vectorized,
    load_instance,
    summarize_terrain_distribution,
)


def test_vectorized_equals_loop_on_official_instance():
    inst = load_instance()
    vec = build_cost_map_vectorized(inst)
    loop = build_cost_map_loop(inst)

    assert vec.shape == (33, 33)
    assert vec.dtype == np.float64
    assert np.array_equal(vec, loop)

    blocked_count = int(np.isinf(vec).sum())
    finite_vals = vec[np.isfinite(vec)]
    assert blocked_count == 286
    assert finite_vals.size == 803
    assert float(finite_vals.min()) == float(inst.terrain_cost["road"]) == 1.0
    assert float(finite_vals.max()) == float(inst.terrain_cost["ford"]) == 5.0

    sr, sc = inst.start
    assert np.isfinite(vec[sr, sc])
    for r, c in inst.delivery_stops:
        assert np.isfinite(vec[r, c])


def test_terrain_distribution_counts_official_instance():
    inst = load_instance()
    rows = summarize_terrain_distribution(inst)
    by_name = {row["terrain"]: row for row in rows}

    assert sum(row["cells"] for row in rows) == 1089
    assert by_name["road"]["cells"] == 324
    assert by_name["grass"]["cells"] == 239
    assert by_name["mud"]["cells"] == 166
    assert by_name["ford"]["cells"] == 74
    assert by_name["blocked"]["cells"] == 286
    assert np.isinf(by_name["blocked"]["unit_cost"])


def test_invalid_terrain_code_rejected():
    bad_grid = np.array([[0, 4], [BLOCKED_CELL, 1]], dtype=np.int64)
    bad_grid.setflags(write=False)
    bad_inst = Instance(
        instance_id="bad_grid",
        grid=bad_grid,
        terrain_cost={"road": 1, "grass": 2, "mud": 3, "ford": 4},
        obstacle_density=0.25,
        start=(0, 0),
        delivery_stops=((1, 1),),
        adversary="interceptor",
        slip_probability=0.1,
        adversary_search_depth=3,
        assigned_twists=(),
    )

    with pytest.raises(ValueError, match="invalid terrain code"):
        build_cost_map_vectorized(bad_inst)
    with pytest.raises(ValueError, match="invalid terrain code"):
        build_cost_map_loop(bad_inst)


def test_benchmark_cost_map_and_scaling():
    inst = load_instance()
    res = benchmark_cost_map(inst, repeats=30)
    assert res.grid_size == 33
    assert res.num_cells == 1089
    assert res.outputs_identical is True
    assert res.vectorized_mean_ms > 0.0
    assert res.loop_mean_ms > 0.0
    assert res.speedup > 1.0

    scaling = benchmark_scaling(inst, sizes=(20, 33, 64), repeats=15)
    assert [s.grid_size for s in scaling] == [20, 33, 64]
    assert all(s.outputs_identical for s in scaling)


def test_exp_part_a_generates_stamped_artifacts(tmp_path):
    result = run_part_a(output_dir=tmp_path, repeats=20)
    artifacts = result["artifacts"]

    for path in artifacts.values():
        assert path.exists()
        assert path.stat().st_size > 0

    csv_first_line = artifacts["benchmark_csv"].read_text(encoding="utf-8").splitlines()[0]
    assert csv_first_line == f"# {config.STAMP}"

    md_text = artifacts["benchmark_md"].read_text(encoding="utf-8")
    assert config.STAMP in md_text
    assert "33x33" in md_text
