"""Task 2 Fleet Scheduling CSP package."""

from scheduling.csp_model import (
    DEFAULT_SLOT_COST_BUDGET,
    RULE_LABELS,
    ConstraintViolation,
    FleetSchedulingProblem,
    ParcelTask,
    ScheduleVerification,
    VehicleSpec,
    generate_daily_parcels,
    generate_stress_test_parcels,
)
from scheduling.solvers import (
    CSPSolveResult,
    build_slot_routes,
    solve_backtracking_mrv_fc,
    solve_min_conflicts,
)

__all__ = [
    "CSPSolveResult",
    "ConstraintViolation",
    "DEFAULT_SLOT_COST_BUDGET",
    "FleetSchedulingProblem",
    "ParcelTask",
    "RULE_LABELS",
    "ScheduleVerification",
    "VehicleSpec",
    "build_slot_routes",
    "generate_daily_parcels",
    "generate_stress_test_parcels",
    "solve_backtracking_mrv_fc",
    "solve_min_conflicts",
]
