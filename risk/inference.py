"""Task 3 Part 2: pgmpy exact inference, explaining away, from-scratch rejection sampling,
and spatial ``P(delay)`` risk-map construction.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

try:
    from pgmpy.models import DiscreteBayesianNetwork as _PgmpyBN
except ImportError:  # pragma: no cover - fallback for older pgmpy versions
    from pgmpy.models import BayesianNetwork as _PgmpyBN  # type: ignore[no-redef]

from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

from risk.bayesian_network import NODE_ORDER, NODE_STATES, DeliveryRiskBN
from world import Instance
from world.twists import is_in_jammer_zone


@dataclass(frozen=True)
class RejectionSamplingResult:
    """Outcome of from-scratch ancestral rejection sampling on ``DeliveryRiskBN``."""

    query_var: str
    evidence: dict[str, str]
    num_samples: int
    accepted_samples: int
    acceptance_rate: float
    probs: dict[str, float]
    runtime_ms: float


def build_pgmpy_model(bn: DeliveryRiskBN) -> _PgmpyBN:
    """Construct and validate a ``pgmpy`` DiscreteBayesianNetwork from ``DeliveryRiskBN``."""
    model = _PgmpyBN(list(bn.edges))
    cpds: list[TabularCPD] = []

    for node in bn.nodes:
        cpt = bn.cpts[node]
        states = list(cpt.states)
        parents = list(cpt.parents)
        state_names: dict[str, list[str]] = {node: states}

        if not parents:
            p_dict = cpt.probs[()]
            probs = np.asarray([float(p_dict[s]) for s in states], dtype=float).reshape(len(states), 1)
            cpd = TabularCPD(
                variable=node,
                variable_card=len(states),
                values=probs.tolist(),
                state_names=state_names,
            )
        else:
            parent_cards = [len(NODE_STATES[p]) for p in parents]
            for p in parents:
                state_names[p] = list(NODE_STATES[p])

            # pgmpy expects columns ordered by Cartesian product of parent states
            # where the last parent varies fastest (standard C-order).
            import itertools

            parent_combos = list(itertools.product(*(NODE_STATES[p] for p in parents)))
            cols = np.column_stack(
                [
                    np.asarray([float(cpt.probs[combo][s]) for s in states], dtype=float)
                    for combo in parent_combos
                ]
            )
            cpd = TabularCPD(
                variable=node,
                variable_card=len(states),
                values=cols.tolist(),
                evidence=parents,
                evidence_card=parent_cards,
                state_names=state_names,
            )
        cpds.append(cpd)

    model.add_cpds(*cpds)
    model.check_model()
    return model


def _ensure_pgmpy_model(model_or_bn: _PgmpyBN | DeliveryRiskBN) -> _PgmpyBN:
    if isinstance(model_or_bn, DeliveryRiskBN):
        return build_pgmpy_model(model_or_bn)
    return model_or_bn


def exact_query(
    model_or_bn: _PgmpyBN | DeliveryRiskBN,
    query_var: str,
    evidence: Mapping[str, str] | None = None,
) -> dict[str, float]:
    """Run exact ``VariableElimination`` on the Delivery Risk Bayesian Network."""
    model = _ensure_pgmpy_model(model_or_bn)
    ev = {str(k): str(v) for k, v in (evidence or {}).items() if k != query_var}
    infer = VariableElimination(model)
    factor = infer.query(variables=[query_var], evidence=ev, show_progress=False)
    states = list(factor.state_names[query_var])
    vals = np.asarray(factor.values, dtype=float)
    total = float(vals.sum())
    if total > 0.0:
        vals = vals / total
    return {state: float(vals[idx]) for idx, state in enumerate(states)}


def explaining_away_analysis(model_or_bn: _PgmpyBN | DeliveryRiskBN) -> dict[str, Any]:
    """Verify the collider explaining-away property:
    ``P(weather=Rain | delay=Delayed, roadworks=Active) < P(weather=Rain | delay=Delayed)``.
    """
    model = _ensure_pgmpy_model(model_or_bn)
    q_base = exact_query(model, "weather", {"delay": "Delayed"})
    q_explained = exact_query(model, "weather", {"delay": "Delayed", "roadworks": "Active"})
    p_base = float(q_base["Rain"])
    p_explained = float(q_explained["Rain"])
    return {
        "p_rain_given_delay": p_base,
        "p_rain_given_delay_and_roadworks": p_explained,
        "delta": p_explained - p_base,
        "explained_away": bool(p_explained < p_base),
    }


def _sample_ancestral_batch(
    bn: DeliveryRiskBN,
    num_samples: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Sample ``num_samples`` joint assignments topologically using NumPy only."""
    samples: dict[str, np.ndarray] = {}
    state_to_idx = {node: {s: i for i, s in enumerate(NODE_STATES[node])} for node in NODE_ORDER}

    for node in NODE_ORDER:
        cpt = bn.cpts[node]
        parents = cpt.parents
        u = rng.random(num_samples)

        if not parents:
            p_dict = cpt.probs[()]
            p_vec = np.asarray([float(p_dict[s]) for s in cpt.states], dtype=float)
            cdf = np.cumsum(p_vec)
            cdf[-1] = 1.0
            # Binary search / threshold works for any binary or multi-state node
            chosen = np.searchsorted(cdf, u, side="right")
            chosen = np.clip(chosen, 0, len(cpt.states) - 1)
            samples[node] = chosen.astype(np.int8)
            continue

        # Build integer index into parent combinations
        chosen = np.zeros(num_samples, dtype=np.int8)
        for combo, p_dict in cpt.probs.items():
            mask = np.ones(num_samples, dtype=bool)
            for p_name, p_state in zip(parents, combo):
                mask &= samples[p_name] == state_to_idx[p_name][p_state]
            if not np.any(mask):
                continue
            p_vec = np.asarray([float(p_dict[s]) for s in cpt.states], dtype=float)
            cdf = np.cumsum(p_vec)
            cdf[-1] = 1.0
            sub_u = u[mask]
            sub_chosen = np.searchsorted(cdf, sub_u, side="right")
            chosen[mask] = np.clip(sub_chosen, 0, len(cpt.states) - 1).astype(np.int8)
        samples[node] = chosen

    return samples


def rejection_sampling(
    bn: DeliveryRiskBN,
    query_var: str,
    evidence: Mapping[str, str] | None = None,
    *,
    num_samples: int = 1000,
    seed: int = 42,
) -> RejectionSamplingResult:
    """From-scratch Rejection Sampling using NumPy ancestral sampling (no ``pgmpy.sampling``)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    ev = {str(k): str(v) for k, v in (evidence or {}).items()}
    samples = _sample_ancestral_batch(bn, int(num_samples), rng)

    accept_mask = np.ones(int(num_samples), dtype=bool)
    for var, state in ev.items():
        idx = NODE_STATES[var].index(state)
        accept_mask &= samples[var] == idx

    accepted = int(np.sum(accept_mask))
    q_states = NODE_STATES[query_var]
    if accepted == 0:
        probs = {s: 1.0 / len(q_states) for s in q_states}
    else:
        accepted_q = samples[query_var][accept_mask]
        probs = {
            s: float(np.sum(accepted_q == idx) / accepted)
            for idx, s in enumerate(q_states)
        }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return RejectionSamplingResult(
        query_var=query_var,
        evidence=ev,
        num_samples=int(num_samples),
        accepted_samples=accepted,
        acceptance_rate=float(accepted / max(1, int(num_samples))),
        probs=probs,
        runtime_ms=float(elapsed_ms),
    )


def benchmark_rejection_vs_exact(
    bn: DeliveryRiskBN,
    query_var: str,
    evidence: Mapping[str, str] | None = None,
    *,
    sample_counts: tuple[int, ...] = (1000, 100000),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compare exact ``pgmpy`` inference against from-scratch rejection sampling."""
    exact_probs = exact_query(bn, query_var, evidence)
    rows: list[dict[str, Any]] = []
    for n_samples in sample_counts:
        rej = rejection_sampling(
            bn,
            query_var,
            evidence,
            num_samples=int(n_samples),
            seed=seed,
        )
        diffs = [abs(rej.probs[s] - exact_probs[s]) for s in NODE_STATES[query_var]]
        rows.append(
            {
                "num_samples": int(n_samples),
                "accepted_samples": rej.accepted_samples,
                "acceptance_rate": rej.acceptance_rate,
                "runtime_ms": rej.runtime_ms,
                "exact_probs": dict(exact_probs),
                "approx_probs": dict(rej.probs),
                "max_abs_error": float(max(diffs)),
                "l1_error": float(sum(diffs)),
                "mae": float(sum(diffs) / len(diffs)),
            }
        )
    return rows


def build_risk_multiplier_map(
    bn: DeliveryRiskBN,
    instance: Instance,
    *,
    evidence: Mapping[str, str] | None = None,
    risk_lambda: float = 1.73,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-cell ``P(delay=Delayed)`` and ``1 + risk_lambda * P(delay)`` grids.

    Local cell evidence derives ``roadworks`` from toll gates / rough terrain
    (``terrain_cost >= 2``) and ``sensor_outage`` from jammer zones, combined
    with any global ``evidence`` overrides (e.g., ``weather``, ``rush_hour``).
    """
    model = build_pgmpy_model(bn)
    infer = VariableElimination(model)
    base_ev = {str(k): str(v) for k, v in (evidence or {}).items() if k != "delay"}
    delayed_idx = list(NODE_STATES["delay"]).index("Delayed")

    size = instance.grid_size
    p_delay_grid = np.zeros((size, size), dtype=float)
    multiplier_grid = np.ones((size, size), dtype=float)

    cache: dict[tuple[tuple[str, str], ...], float] = {}

    for r in range(size):
        for c in range(size):
            if int(instance.grid[r, c]) < 0:
                continue
            cell_ev = dict(base_ev)
            if "roadworks" not in cell_ev:
                is_rough_or_toll = (r, c) in instance.toll_gates or int(instance.terrain_cost.get((r, c), 1)) >= 2
                cell_ev["roadworks"] = "Active" if is_rough_or_toll else "Inactive"
            if "sensor_outage" not in cell_ev:
                in_jammer = is_in_jammer_zone(
                    (r, c),
                    instance.jammer_towers,
                    jammer_radius=instance.jammer_radius,
                )
                cell_ev["sensor_outage"] = "Outage" if in_jammer else "Ok"

            key = tuple(sorted(cell_ev.items()))
            if key not in cache:
                factor = infer.query(variables=["delay"], evidence=cell_ev, show_progress=False)
                vals = np.asarray(factor.values, dtype=float)
                total = float(vals.sum())
                cache[key] = float(vals[delayed_idx] / total) if total > 0.0 else 0.0

            p_delay = cache[key]
            p_delay_grid[r, c] = p_delay
            multiplier_grid[r, c] = 1.0 + float(risk_lambda) * p_delay

    return p_delay_grid, multiplier_grid
