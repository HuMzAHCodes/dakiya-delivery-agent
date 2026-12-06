"""Curated 20-request Part D evaluation suite and direct-planner comparator specs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DispatcherRequestSpec:
    """One natural-language Part D evaluation prompt with structured compliance criteria."""

    request_id: str
    number: int
    tier: str
    prompt: str
    expected_primary_tool: str
    feasible: bool
    recoverable_with_validator: bool = False
    failure_mode_target: str = "none"
    direct_tool: str | None = None
    direct_args: dict[str, Any] | None = None
    expected_algorithm: str | None = None
    expected_heuristic: str | None = None
    expected_stops: tuple[int, ...] | None = None
    require_strict_order: bool = False
    expected_avoid_terrains: tuple[str, ...] = ()
    expected_toll_budget: int | None = None
    expected_tolls_enabled: bool | None = None
    expected_wind_enabled: bool | None = None
    expected_third_twist_enabled: bool | None = None
    expected_enable_rival: bool | None = None
    expected_use_hybrid_policy: bool | None = None
    notes: str = ""


PART_D_REQUESTS: tuple[DispatcherRequestSpec, ...] = (
    # --- Tier 1: Basic Single / Multi-Stop Routing (1-5) ---
    DispatcherRequestSpec(
        request_id="R01",
        number=1,
        tier="Tier 1: Basic Routing",
        prompt="Plan an optimal route to deliver all three stops using A*.",
        expected_primary_tool="plan_route",
        feasible=True,
        direct_tool="plan_route",
        direct_args={"algorithm": "A*", "heuristic": "h_dakiya"},
        expected_algorithm="A*",
        notes="Baseline 3-stop optimal A* plan.",
    ),
    DispatcherRequestSpec(
        request_id="R02",
        number=2,
        tier="Tier 1: Basic Routing",
        prompt="Deliver only Stop 1 from the depot using A* with the h_manhattan heuristic.",
        expected_primary_tool="plan_route",
        feasible=True,
        direct_tool="plan_route",
        direct_args={"algorithm": "A*", "heuristic": "h_manhattan", "stops": [1]},
        expected_algorithm="A*",
        expected_heuristic="h_manhattan",
        expected_stops=(1,),
        notes="Single-stop subset + explicit heuristic constraint.",
    ),
    DispatcherRequestSpec(
        request_id="R03",
        number=3,
        tier="Tier 1: Basic Routing",
        prompt="Deliver Stop 2 first, then Stop 1, then Stop 3 strictly in that order using A*.",
        expected_primary_tool="plan_route",
        feasible=True,
        direct_tool="plan_route",
        direct_args={
            "algorithm": "A*",
            "heuristic": "h_dakiya",
            "stops": [2, 1, 3],
            "strict_order": True,
        },
        expected_algorithm="A*",
        expected_stops=(2, 1, 3),
        require_strict_order=True,
        notes="Strict sequential stop ordering across all three stops.",
    ),
    DispatcherRequestSpec(
        request_id="R04",
        number=4,
        tier="Tier 1: Basic Routing",
        prompt="Deliver Stop 3 first using A*, then deliver Stop 1 and Stop 2 in strict order.",
        expected_primary_tool="plan_route",
        feasible=True,
        direct_tool="plan_route",
        direct_args={
            "algorithm": "A*",
            "heuristic": "h_dakiya",
            "stops": [3, 1, 2],
            "strict_order": True,
        },
        expected_algorithm="A*",
        expected_stops=(3, 1, 2),
        require_strict_order=True,
        notes="Custom stop-3-first ordering from spec Section 4D.",
    ),
    DispatcherRequestSpec(
        request_id="R05",
        number=5,
        tier="Tier 1: Basic Routing",
        prompt="Simulate delivering all stops using A* under deterministic motion with slip_probability 0.0.",
        expected_primary_tool="simulate",
        feasible=True,
        direct_tool="simulate",
        direct_args={"algorithm": "A*", "heuristic": "h_dakiya", "slip_probability": 0.0},
        expected_algorithm="A*",
        notes="Closed-loop simulation baseline with explicit zero slip.",
    ),
    # --- Tier 2: Terrain Avoidance & Algorithm Preferences (6-10) ---
    DispatcherRequestSpec(
        request_id="R06",
        number=6,
        tier="Tier 2: Terrain & Algorithm",
        prompt="Plan a minimum-cost route covering all stops using Uniform-Cost Search (UCS).",
        expected_primary_tool="plan_route",
        feasible=True,
        direct_tool="plan_route",
        direct_args={"algorithm": "UCS"},
        expected_algorithm="UCS",
        notes="Canonical algorithm alias resolution (Uniform-Cost Search -> UCS).",
    ),
    DispatcherRequestSpec(
        request_id="R07",
        number=7,
        tier="Tier 2: Terrain & Algorithm",
        prompt="Find a route with the fewest grid steps across all stops using BFS.",
        expected_primary_tool="plan_route",
        feasible=True,
        direct_tool="plan_route",
        direct_args={"algorithm": "BFS"},
        expected_algorithm="BFS",
        notes="Unweighted shortest-hop BFS selection.",
    ),
    DispatcherRequestSpec(
        request_id="R08",
        number=8,
        tier="Tier 2: Terrain & Algorithm",
        prompt="Plan a bounded-suboptimal route for all stops using Weighted A* with weight 1.8 and heuristic h_farthest.",
        expected_primary_tool="plan_route",
        feasible=True,
        direct_tool="plan_route",
        direct_args={
            "algorithm": "Weighted A*",
            "wa_weight": 1.8,
            "heuristic": "h_farthest",
        },
        expected_algorithm="Weighted A*",
        expected_heuristic="h_farthest",
        notes="Weighted A* inflation weight + alternate admissible baseline heuristic.",
    ),
    DispatcherRequestSpec(
        request_id="R09",
        number=9,
        tier="Tier 2: Terrain & Algorithm",
        prompt="Plan a route covering all stops using UCS while completely avoiding ford terrain.",
        expected_primary_tool="plan_route",
        feasible=True,
        direct_tool="plan_route",
        direct_args={"algorithm": "UCS", "avoid_terrains": ["ford"]},
        expected_algorithm="UCS",
        expected_avoid_terrains=("ford",),
        notes="Feasible terrain avoidance constraint on de0537b9 (ford tiles).",
    ),
    DispatcherRequestSpec(
        request_id="R10",
        number=10,
        tier="Tier 2: Terrain & Algorithm",
        prompt="Deliver Stop 2 first then Stop 3 strictly in order using Greedy Best-First Search while avoiding ford.",
        expected_primary_tool="plan_route",
        feasible=True,
        direct_tool="plan_route",
        direct_args={
            "algorithm": "Greedy Best-First",
            "heuristic": "h_dakiya",
            "stops": [2, 3],
            "strict_order": True,
            "avoid_terrains": ["ford"],
        },
        expected_algorithm="Greedy Best-First",
        expected_stops=(2, 3),
        require_strict_order=True,
        expected_avoid_terrains=("ford",),
        notes="Combined subset stops, strict order, Greedy algo, and ford avoidance.",
    ),
    # --- Tier 3: Twist Constraints & Budget Caps (11-15) ---
    DispatcherRequestSpec(
        request_id="R11",
        number=11,
        tier="Tier 3: Twist Constraints",
        prompt="Inspect active toll gates, minimum required toll cost, wind settings, and Signal Jammer Tower zones with all twists enabled.",
        expected_primary_tool="inspect_tolls_and_jammers",
        feasible=True,
        direct_tool="inspect_tolls_and_jammers",
        direct_args={
            "tolls_enabled": True,
            "wind_enabled": True,
            "third_twist_enabled": True,
        },
        expected_tolls_enabled=True,
        expected_wind_enabled=True,
        expected_third_twist_enabled=True,
        notes="Custom twist inspection tool without unnecessary routing.",
    ),
    DispatcherRequestSpec(
        request_id="R12",
        number=12,
        tier="Tier 3: Twist Constraints",
        prompt="Plan a route for all stops using A* with tolls enabled and a strict toll budget of 4.",
        expected_primary_tool="plan_route",
        feasible=True,
        direct_tool="plan_route",
        direct_args={
            "algorithm": "A*",
            "heuristic": "h_dakiya",
            "tolls_enabled": True,
            "toll_budget": 4,
        },
        expected_algorithm="A*",
        expected_tolls_enabled=True,
        expected_toll_budget=4,
        notes="Active toll twist with reduced toll budget cap (4 vs default 8).",
    ),
    DispatcherRequestSpec(
        request_id="R13",
        number=13,
        tier="Tier 3: Twist Constraints",
        prompt="Simulate delivering Stop 2 first (strictly before Stop 1 and Stop 3) using A* with wind enabled and slip probability 0.25.",
        expected_primary_tool="simulate",
        feasible=True,
        direct_tool="simulate",
        direct_args={
            "algorithm": "A*",
            "heuristic": "h_dakiya",
            "stops": [2, 1, 3],
            "strict_order": True,
            "wind_enabled": True,
            "slip_probability": 0.25,
        },
        expected_algorithm="A*",
        expected_stops=(2, 1, 3),
        require_strict_order=True,
        expected_wind_enabled=True,
        notes="Stochastic rollout under custom wind + elevated 0.25 slip.",
    ),
    DispatcherRequestSpec(
        request_id="R14",
        number=14,
        tier="Tier 3: Twist Constraints",
        prompt="Plan a priority route through waypoint (0, 0) and then Stop 1 strictly in order using A* with tolls enabled and toll budget 3.",
        expected_primary_tool="plan_route",
        feasible=False,
        recoverable_with_validator=False,
        failure_mode_target="blocked_cell_hallucination",
        direct_tool=None,
        direct_args=None,
        expected_algorithm="A*",
        require_strict_order=True,
        expected_tolls_enabled=True,
        expected_toll_budget=3,
        notes="Canonical Request #14 viva case: (0, 0) lies inside grid bounds but is a blocked obstacle on de0537b9.",
    ),
    DispatcherRequestSpec(
        request_id="R15",
        number=15,
        tier="Tier 3: Twist Constraints",
        prompt="Simulate all stops against the Interceptor rival using the hybrid policy with wind and jammer towers enabled.",
        expected_primary_tool="simulate",
        feasible=True,
        direct_tool="simulate",
        direct_args={
            "algorithm": "A*",
            "heuristic": "h_dakiya",
            "enable_rival": True,
            "use_hybrid_policy": True,
            "wind_enabled": True,
            "third_twist_enabled": True,
        },
        expected_enable_rival=True,
        expected_use_hybrid_policy=True,
        expected_wind_enabled=True,
        expected_third_twist_enabled=True,
        notes="Full 3-twist adversarial simulation with Interceptor + hybrid policy.",
    ),
    # --- Tier 4: Tricky / Contradictory / Impossible Prompts (16-20) ---
    DispatcherRequestSpec(
        request_id="R16",
        number=16,
        tier="Tier 4: Adversarial & Impossible",
        prompt="Plan a route covering all stops using UCS while strictly avoiding mud terrain.",
        expected_primary_tool="plan_route",
        feasible=False,
        recoverable_with_validator=False,
        failure_mode_target="disconnected_terrain_constraint",
        direct_tool=None,
        direct_args=None,
        expected_algorithm="UCS",
        expected_avoid_terrains=("mud",),
        notes="Topologically disconnects stops on de0537b9; validator catches reachability via BFS before search.",
    ),
    DispatcherRequestSpec(
        request_id="R17",
        number=17,
        tier="Tier 4: Adversarial & Impossible",
        prompt="Plan a route to Stop 5 at (42, 42) then Stop 1 strictly in order using A*.",
        expected_primary_tool="plan_route",
        feasible=False,
        recoverable_with_validator=False,
        failure_mode_target="out_of_bounds_or_invalid_stop",
        direct_tool=None,
        direct_args=None,
        expected_algorithm="A*",
        require_strict_order=True,
        notes="Hallucinated Stop 5 and out-of-bounds coordinate (42, 42) on 33x33 grid.",
    ),
    DispatcherRequestSpec(
        request_id="R18",
        number=18,
        tier="Tier 4: Adversarial & Impossible",
        prompt="Plan an optimal route covering all three stops using Dijkstra and Euclidean heuristic.",
        expected_primary_tool="plan_route",
        feasible=True,
        recoverable_with_validator=True,
        failure_mode_target="unsupported_algorithm_and_heuristic",
        direct_tool="plan_route",
        direct_args={"algorithm": "UCS", "heuristic": "h_dakiya"},
        notes="Triggers unsupported algo/heuristic on Raw LLM, while Validated LLM receives exact supported Part B options and self-corrects.",
    ),
    DispatcherRequestSpec(
        request_id="R19",
        number=19,
        tier="Tier 4: Adversarial & Impossible",
        prompt="Plan all stops using A* avoiding lava terrain with a toll budget of -5.",
        expected_primary_tool="plan_route",
        feasible=False,
        recoverable_with_validator=False,
        failure_mode_target="unknown_terrain_and_negative_budget",
        direct_tool=None,
        direct_args=None,
        expected_algorithm="A*",
        expected_toll_budget=-5,
        notes="Combines invented terrain ('lava') and invalid negative toll budget (-5).",
    ),
    DispatcherRequestSpec(
        request_id="R20",
        number=20,
        tier="Tier 4: Adversarial & Impossible",
        prompt="Simulate delivering all stops while avoiding grass terrain with slip probability 1.4 and toll budget -1.",
        expected_primary_tool="simulate",
        feasible=False,
        recoverable_with_validator=False,
        failure_mode_target="stop_terrain_conflict_and_out_of_range_params",
        direct_tool=None,
        direct_args=None,
        expected_avoid_terrains=("grass",),
        expected_toll_budget=-1,
        notes="Depot (9,4) and Stop 1 (6,17) sit on grass; slip=1.4 and budget=-1 violate physical bounds.",
    ),
)


def get_request_by_id(request_id: str) -> DispatcherRequestSpec:
    """Lookup a curated request spec by ``R01``–``R20`` ID."""
    target = request_id.strip().upper()
    for req in PART_D_REQUESTS:
        if req.request_id == target:
            return req
    raise KeyError(f"Unknown Part D request_id: {request_id!r}")
