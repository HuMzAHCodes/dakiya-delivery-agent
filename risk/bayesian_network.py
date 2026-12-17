"""6-Node Delivery Risk Bayesian Network & 2,500-run Simulator CPT Estimator.

Task 3 Part 1 (Sprint P05):
    - 6-node DAG:
        weather, rush_hour, roadworks -> congestion
        congestion, sensor_outage     -> delay
    - Grounded stochastic corridor simulator (`run_risk_simulator`) using real
      OEL grid terrains, toll gates, jammer zones, wind gusts, and slip probabilities.
    - Empirical CPT estimation by counting with optional Laplace smoothing.
    - Stamped DAG figure and CPT table exporters for reports and Streamlit UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

import config
from oel_instance import TERRAINS
from utils.stamping import save_stamped_figure, save_stamped_table
from world.twists import effective_slip_probability, is_in_jammer_zone, jammer_step_cost

if TYPE_CHECKING:
    from world.instance import Instance
    from world.project_instance import ProjectExtension

NODE_ORDER: tuple[str, ...] = (
    "weather",
    "rush_hour",
    "roadworks",
    "sensor_outage",
    "congestion",
    "delay",
)

NODE_STATES: dict[str, tuple[str, ...]] = {
    "weather": ("Clear", "Rain"),
    "rush_hour": ("OffPeak", "Peak"),
    "roadworks": ("Inactive", "Active"),
    "sensor_outage": ("Ok", "Outage"),
    "congestion": ("Low", "High"),
    "delay": ("OnTime", "Delayed"),
}

DAG_PARENTS: dict[str, tuple[str, ...]] = {
    "weather": (),
    "rush_hour": (),
    "roadworks": (),
    "sensor_outage": (),
    "congestion": ("weather", "rush_hour", "roadworks"),
    "delay": ("congestion", "sensor_outage"),
}

DAG_EDGES: tuple[tuple[str, str], ...] = (
    ("weather", "congestion"),
    ("rush_hour", "congestion"),
    ("roadworks", "congestion"),
    ("congestion", "delay"),
    ("sensor_outage", "delay"),
)

_CARDINAL_MOVES: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass(frozen=True)
class RiskSimulationResult:
    """Output of running the stochastic corridor simulator ``num_runs`` times."""

    trials: tuple[dict[str, str], ...]
    num_runs: int
    seed: int
    mean_corridor_cost: float
    delay_rate: float


@dataclass(frozen=True)
class CPTTable:
    """Conditional probability table for a single BN node."""

    node: str
    parents: tuple[str, ...]
    states: tuple[str, ...]
    probs: dict[tuple[str, ...], dict[str, float]]
    counts: dict[tuple[str, ...], dict[str, int]]
    alpha: float

    def prob(self, state: str, parent_values: tuple[str, ...] = ()) -> float:
        """Return P(node = state | parents = parent_values)."""
        return float(self.probs[parent_values][state])

    def to_dataframe(self) -> pd.DataFrame:
        """Convert this CPT into a human-readable DataFrame with sum checks."""
        rows: list[dict[str, Any]] = []
        parent_combos = (
            list(product(*(NODE_STATES[p] for p in self.parents)))
            if self.parents
            else [()]
        )
        for combo in parent_combos:
            row: dict[str, Any] = {}
            for pname, pval in zip(self.parents, combo):
                row[pname] = pval
            c_dict = self.counts[combo]
            p_dict = self.probs[combo]
            for s in self.states:
                row[f"P({self.node}={s})"] = round(p_dict[s], 6)
            row["RawTrials"] = int(sum(c_dict.values()))
            row["RowSum"] = round(sum(p_dict.values()), 9)
            rows.append(row)
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class DeliveryRiskBN:
    """Complete 6-node Delivery Risk Bayesian Network with simulator-estimated CPTs."""

    nodes: tuple[str, ...]
    parents: dict[str, tuple[str, ...]]
    edges: tuple[tuple[str, str], ...]
    states: dict[str, tuple[str, ...]]
    cpts: dict[str, CPTTable]
    num_runs: int
    alpha: float
    seed: int
    mean_corridor_cost: float
    delay_rate: float


def _build_passable_adjacency(
    instance: "Instance",
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], list[tuple[int, int]]]]:
    """Collect passable cells and their 4-neighbor passable cells."""
    n = instance.grid_size
    grid = instance.grid
    cells: list[tuple[int, int]] = []
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for r in range(n):
        for c in range(n):
            if int(grid[r, c]) >= 0:
                pos = (r, c)
                cells.append(pos)
                nbrs: list[tuple[int, int]] = []
                for dr, dc in _CARDINAL_MOVES:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < n and 0 <= nc < n and int(grid[nr, nc]) >= 0:
                        nbrs.append((nr, nc))
                adj[pos] = nbrs
    return cells, adj


def run_risk_simulator(
    instance: "Instance",
    ext: "ProjectExtension | None" = None,
    *,
    num_runs: int = 2500,
    seed: int = 42,
    corridor_steps: int = 8,
) -> RiskSimulationResult:
    """Run ``num_runs`` stochastic corridor traversals grounded in ``instance`` twists.

    Each trial samples the four root causes (``weather``, ``rush_hour``,
    ``roadworks``, ``sensor_outage``), traverses an ``corridor_steps``-step
    corridor across ``instance.grid`` with real terrain costs, toll gates,
    Signal Jammer interference, wind gusts, and slip probabilities, and records
    the resulting ``congestion`` and ``delay`` outcomes.
    """
    if num_runs < 1:
        raise ValueError(f"num_runs must be >= 1, got {num_runs}")
    if ext is not None:
        missing = [c for c in ext.bn_extra_causes if c not in NODE_STATES]
        if missing:
            raise ValueError(f"ProjectExtension bn_extra_causes missing from BN: {missing}")

    rng = np.random.default_rng(seed)
    cells, adj = _build_passable_adjacency(instance)
    if not cells:
        raise ValueError("Instance grid has no passable cells for corridor simulation")

    grid = instance.grid
    terrain_costs = [int(instance.terrain_cost[t]) for t in TERRAINS]
    n_cells = len(cells)

    # Prior probabilities for root causes
    p_rain = 0.28
    p_peak = 0.35
    p_roadworks = 0.22
    p_outage = 0.18

    trials: list[dict[str, str]] = []
    total_cost_acc = 0.0
    delay_count = 0

    # Baseline on-time corridor budget calibrated to average road traversal
    on_time_budget = float(corridor_steps) * 2.65

    for _ in range(num_runs):
        weather = "Rain" if rng.random() < p_rain else "Clear"
        rush_hour = "Peak" if rng.random() < p_peak else "OffPeak"
        roadworks = "Active" if rng.random() < p_roadworks else "Inactive"
        sensor_outage = "Outage" if rng.random() < p_outage else "Ok"

        pos = cells[int(rng.integers(0, n_cells))]
        corridor_cost = 0.0
        corridor_friction = 0.0
        slips = 0

        for _step in range(corridor_steps):
            nbrs = adj[pos]
            if nbrs:
                nxt = nbrs[int(rng.integers(0, len(nbrs)))]
            else:
                nxt = pos

            in_jammer = is_in_jammer_zone(
                pos,
                instance.jammer_towers,
                jammer_radius=instance.jammer_radius,
                rival_jammer_radius=0,
            )
            base_slip = effective_slip_probability(
                instance.slip_probability,
                in_jammer or sensor_outage == "Outage",
            )
            rain_slip_boost = 0.12 if weather == "Rain" else 0.0
            eff_slip = min(0.75, base_slip + rain_slip_boost)

            if rng.random() < eff_slip:
                slips += 1
                # Slip perturbs to a random valid neighbor (or holds position)
                actual_pos = nbrs[int(rng.integers(0, len(nbrs)))] if nbrs else pos
            else:
                actual_pos = nxt

            # Wind gust twist penalty
            if instance.wind_probability > 0.0 and rng.random() < instance.wind_probability:
                wdr, wdc = instance.wind_direction
                wr, wc = actual_pos[0] + wdr, actual_pos[1] + wdc
                if 0 <= wr < instance.grid_size and 0 <= wc < instance.grid_size and int(grid[wr, wc]) >= 0:
                    actual_pos = (wr, wc)
                corridor_friction += 0.35

            t_idx = int(grid[actual_pos[0], actual_pos[1]])
            t_cost = float(terrain_costs[t_idx])
            toll = float(instance.toll_gates.get(actual_pos, 0))
            jam_cost = float(jammer_step_cost(actual_pos, instance, rival_pos=None))

            corridor_cost += t_cost + (0.25 * toll) + (0.25 * jam_cost)
            corridor_friction += 0.25 * max(0.0, t_cost - 1.0)
            pos = actual_pos

        # Congestion emerges from weather, rush_hour, roadworks + corridor friction
        congestion_score = (
            (1.35 if weather == "Rain" else 0.0)
            + (1.55 if rush_hour == "Peak" else 0.0)
            + (1.75 if roadworks == "Active" else 0.0)
            + 0.30 * corridor_friction
            + float(rng.normal(0.0, 0.75))
        )
        congestion = "High" if congestion_score >= 2.15 else "Low"

        # Delay emerges from corridor traversal cost, congestion queue, sensor_outage rerouting, and slips
        congestion_penalty = 6.2 if congestion == "High" else 0.0
        outage_penalty = 5.4 if sensor_outage == "Outage" else 0.0
        slip_penalty = 1.15 * float(slips)
        effective_corridor_time = (
            corridor_cost
            + congestion_penalty
            + outage_penalty
            + slip_penalty
            + float(rng.normal(0.0, 1.4))
        )
        delay = "Delayed" if effective_corridor_time > on_time_budget else "OnTime"

        total_cost_acc += effective_corridor_time
        if delay == "Delayed":
            delay_count += 1

        trials.append(
            {
                "weather": weather,
                "rush_hour": rush_hour,
                "roadworks": roadworks,
                "sensor_outage": sensor_outage,
                "congestion": congestion,
                "delay": delay,
            }
        )

    return RiskSimulationResult(
        trials=tuple(trials),
        num_runs=num_runs,
        seed=seed,
        mean_corridor_cost=total_cost_acc / float(num_runs),
        delay_rate=float(delay_count) / float(num_runs),
    )


def estimate_cpts_by_counting(
    trials: tuple[dict[str, str], ...] | list[dict[str, str]],
    *,
    alpha: float = 1.0,
) -> dict[str, CPTTable]:
    """Estimate all 6 CPTs by counting empirical occurrences in ``trials``."""
    if alpha < 0.0:
        raise ValueError(f"Laplace smoothing alpha must be >= 0.0, got {alpha}")
    if not trials:
        raise ValueError("Cannot estimate CPTs from empty trial list")

    cpts: dict[str, CPTTable] = {}
    for node in NODE_ORDER:
        parents = DAG_PARENTS[node]
        states = NODE_STATES[node]
        parent_combos = (
            list(product(*(NODE_STATES[p] for p in parents))) if parents else [()]
        )

        counts: dict[tuple[str, ...], dict[str, int]] = {
            combo: {s: 0 for s in states} for combo in parent_combos
        }
        for row in trials:
            combo = tuple(row[p] for p in parents) if parents else ()
            val = row[node]
            counts[combo][val] += 1

        probs: dict[tuple[str, ...], dict[str, float]] = {}
        k = float(len(states))
        for combo in parent_combos:
            total = float(sum(counts[combo].values()))
            denom = total + alpha * k
            if denom <= 0.0:
                probs[combo] = {s: 1.0 / k for s in states}
            else:
                probs[combo] = {
                    s: (float(counts[combo][s]) + alpha) / denom for s in states
                }

        cpts[node] = CPTTable(
            node=node,
            parents=parents,
            states=states,
            probs=probs,
            counts=counts,
            alpha=float(alpha),
        )
    return cpts


def build_delivery_risk_bn(
    instance: "Instance",
    ext: "ProjectExtension | None" = None,
    *,
    num_runs: int = 2500,
    alpha: float = 1.0,
    seed: int = 42,
) -> DeliveryRiskBN:
    """Run the corridor simulator and return the estimated 6-node ``DeliveryRiskBN``."""
    sim = run_risk_simulator(instance, ext, num_runs=num_runs, seed=seed)
    cpts = estimate_cpts_by_counting(sim.trials, alpha=alpha)
    return DeliveryRiskBN(
        nodes=NODE_ORDER,
        parents=dict(DAG_PARENTS),
        edges=DAG_EDGES,
        states=dict(NODE_STATES),
        cpts=cpts,
        num_runs=sim.num_runs,
        alpha=float(alpha),
        seed=seed,
        mean_corridor_cost=sim.mean_corridor_cost,
        delay_rate=sim.delay_rate,
    )


def render_bn_dag_figure(bn: DeliveryRiskBN) -> plt.Figure:
    """Render the 6-node Delivery Risk DAG with empirical summary annotations."""
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=140)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 6.5)
    ax.axis("off")

    positions: dict[str, tuple[float, float]] = {
        "weather": (1.6, 5.1),
        "rush_hour": (4.2, 5.1),
        "roadworks": (6.8, 5.1),
        "sensor_outage": (8.6, 3.1),
        "congestion": (4.2, 3.1),
        "delay": (6.4, 1.15),
    }

    node_colors: dict[str, str] = {
        "weather": "#DBEAFE",
        "rush_hour": "#DBEAFE",
        "roadworks": "#FEF3C7",
        "sensor_outage": "#FEF3C7",
        "congestion": "#FDE68A",
        "delay": "#FECACA",
    }

    edge_colors: dict[str, str] = {
        "weather": "#2563EB",
        "rush_hour": "#2563EB",
        "roadworks": "#D97706",
        "sensor_outage": "#D97706",
        "congestion": "#B45309",
        "delay": "#DC2626",
    }

    for src, dst in bn.edges:
        x1, y1 = positions[src]
        x2, y2 = positions[dst]
        ax.annotate(
            "",
            xy=(x2, y2 + 0.42),
            xytext=(x1, y1 - 0.42),
            arrowprops={
                "arrowstyle": "-|>,head_width=0.28,head_length=0.45",
                "color": "#475569",
                "lw": 1.8,
                "shrinkA": 4,
                "shrinkB": 4,
            },
            zorder=1,
        )

    for node in bn.nodes:
        x, y = positions[node]
        box = FancyBboxPatch(
            (x - 1.12, y - 0.42),
            2.24,
            0.84,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=node_colors[node],
            edgecolor=edge_colors[node],
            linewidth=2.0,
            zorder=2,
        )
        ax.add_patch(box)

        if not bn.parents[node]:
            pos_state = bn.states[node][1]
            p_pos = bn.cpts[node].prob(pos_state)
            subtitle = f"P({pos_state}) = {p_pos:.3f}"
        elif node == "congestion":
            p_hi = bn.cpts[node].prob("High", ("Rain", "Peak", "Active"))
            subtitle = f"P(High|R,P,A) = {p_hi:.3f}"
        else:
            p_del = bn.cpts[node].prob("Delayed", ("High", "Outage"))
            subtitle = f"P(Del|Hi,Out) = {p_del:.3f}"

        ax.text(
            x,
            y + 0.12,
            node,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="#0F172A",
            zorder=3,
        )
        ax.text(
            x,
            y - 0.18,
            subtitle,
            ha="center",
            va="center",
            fontsize=8.5,
            color="#334155",
            zorder=3,
        )

    ax.set_title(
        f"6-Node Delivery Risk Bayesian Network (N = {bn.num_runs:,} Simulator Runs, Laplace α = {bn.alpha:g})",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    return fig


def export_bn_artifacts(
    bn: DeliveryRiskBN,
    output_dir: Path | str | None = None,
) -> dict[str, Path]:
    """Save stamped DAG figure and CPT tables to ``outputs/project/task3/``."""
    out_dir = Path(output_dir) if output_dir is not None else (config.OUTPUT_DIR / "project" / "task3")
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = render_bn_dag_figure(bn)
    dag_path = out_dir / "task3_bn_dag.png"
    save_stamped_figure(fig, dag_path)
    plt.close(fig)

    flat_rows: list[dict[str, Any]] = []
    for node in bn.nodes:
        df = bn.cpts[node].to_dataframe()
        parent_cols = list(bn.parents[node])
        for _, row in df.iterrows():
            cond = (
                ", ".join(f"{p}={row[p]}" for p in parent_cols)
                if parent_cols
                else "(prior)"
            )
            for s in bn.states[node]:
                flat_rows.append(
                    {
                        "Node": node,
                        "Parents": cond,
                        "State": s,
                        "Probability": row[f"P({node}={s})"],
                        "RawTrials": int(row["RawTrials"]),
                        "RowSum": row["RowSum"],
                    }
                )
    cpt_df = pd.DataFrame(flat_rows)
    csv_path = out_dir / "task3_bn_cpts.csv"
    md_path = out_dir / "task3_bn_cpts.md"
    save_stamped_table(cpt_df, csv_path, title="Task 3: 6-Node Delivery Risk CPTs")
    save_stamped_table(cpt_df, md_path, title="Task 3: 6-Node Delivery Risk CPTs")

    return {"dag_png": dag_path, "cpts_csv": csv_path, "cpts_md": md_path}
