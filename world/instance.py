"""Loading our OEL instance into a NumPy-backed Instance object.

The instance is regenerated in memory from the CMS IDs with the instructor's
make_instance(), so no .npy file is needed. Overrides from config.py (slip,
start, stops) are applied on top and recorded, so any output can say whether
it was made on the official instance or a modified one.
"""

from dataclasses import dataclass, field

import numpy as np

import config
from oel_instance import TERRAINS, make_instance, reachable
from world.twists import generate_twists_for_grid

BLOCKED_CELL: int = -1


class InstanceMismatchError(RuntimeError):
    """Raised when the generated instance is not the one our report is based on."""


class InvalidOverrideError(ValueError):
    """Raised when a config override puts the start or a stop somewhere impossible."""


@dataclass(frozen=True, eq=False)
class Instance:
    """Everything the agent needs to know about our city.

    Attributes:
        instance_id: First 8 hex characters of the hash of the CMS IDs.
        grid: Read-only int array, -1 blocked, 0..3 index into TERRAINS.
        terrain_cost: Travel cost per terrain name, e.g. {"road": 1, ...}.
        obstacle_density: Fraction of cells the generator tried to block.
        start: Depot cell (row, column).
        delivery_stops: Cells that must each receive a parcel.
        adversary: Rival type, "interceptor" for us.
        slip_probability: Chance that a move slips (after any override).
        adversary_search_depth: Depth limit for the rival's game search.
        assigned_twists: The two twists the script assigned.
        toll_gates: Toll gate cell -> toll. Populated deterministically when TOLLS_ENABLED.
        toll_budget: Starting toll budget guaranteed feasible for all stops.
        wind_direction: (row step, column step) the wind pushes. (0, 0) when disabled.
        wind_probability: Chance of drifting downwind per step. 0.0 when disabled.
        jammer_towers: Coordinates of fixed Signal Jammer Towers (radius 2).
        jammer_radius: Active radius around fixed Signal Jammer Towers.
        rival_jammer_radius: Active radius around the moving Interceptor.
        jammer_shield_cost: Extra stabilization cost per step inside a jammer zone.
        overrides_applied: Names of config overrides in use; empty = official instance.
    """

    instance_id: str
    grid: np.ndarray
    terrain_cost: dict[str, int]
    obstacle_density: float
    start: tuple[int, int]
    delivery_stops: tuple[tuple[int, int], ...]
    adversary: str
    slip_probability: float
    adversary_search_depth: int
    assigned_twists: tuple[str, ...]
    toll_gates: dict[tuple[int, int], int] = field(default_factory=dict)
    toll_budget: int = 0
    wind_direction: tuple[int, int] = (0, 0)
    wind_probability: float = 0.0
    jammer_towers: tuple[tuple[int, int], ...] = ()
    jammer_radius: int = 0
    rival_jammer_radius: int = 0
    jammer_shield_cost: int = 0
    overrides_applied: tuple[str, ...] = ()

    @property
    def grid_size(self) -> int:
        """Number of rows (and columns) of the square grid."""
        return int(self.grid.shape[0])

    @property
    def terrain_names(self) -> list[str]:
        """Terrain names in grid-index order: index 0 is road, 3 is ford."""
        return list(TERRAINS)

    @property
    def is_official(self) -> bool:
        """True when no config override changed the generated instance."""
        return not self.overrides_applied

    def is_free(self, cell: tuple[int, int]) -> bool:
        """Check that a cell is inside the grid and not blocked.

        Args:
            cell: (row, column).

        Returns:
            True if the agent may stand on the cell.
        """
        row, column = cell
        inside_grid = 0 <= row < self.grid_size and 0 <= column < self.grid_size
        return inside_grid and int(self.grid[row, column]) != BLOCKED_CELL


def _validate_cells(grid: np.ndarray, start: tuple[int, int],
                    stops: list[tuple[int, int]]) -> None:
    """Make sure the start and every stop are free and reachable from the start.

    Args:
        grid: The instance grid.
        start: Depot cell.
        stops: Delivery stop cells.

    Raises:
        InvalidOverrideError: If any cell is outside the grid, blocked, or unreachable.
    """
    grid_size = grid.shape[0]
    for cell in [start, *stops]:
        row, column = cell
        if not (0 <= row < grid_size and 0 <= column < grid_size):
            raise InvalidOverrideError(f"Cell {cell} is outside the {grid_size}x{grid_size} grid.")
        if int(grid[row, column]) == BLOCKED_CELL:
            raise InvalidOverrideError(f"Cell {cell} is blocked.")
    if len(set(stops)) != len(stops):
        raise InvalidOverrideError("Delivery stops contain duplicates.")
    if not reachable(grid.tolist(), start, stops):
        raise InvalidOverrideError("At least one delivery stop is unreachable from the start.")


def load_instance(
    cms_ids: list[str] | None = None,
    slip_probability_override: float | None = None,
    start_override: tuple[int, int] | None = None,
    delivery_stops_override: list[tuple[int, int]] | None = None,
    check_instance_id: bool = True,
    tolls_enabled: bool | None = None,
    wind_enabled: bool | None = None,
    third_twist_enabled: bool | None = None,
) -> Instance:
    """Generate our instance and apply any overrides.

    Arguments left as None fall back to the values in config.py, so normal code
    calls load_instance() with no arguments and the viva live change is done by
    editing config.py.

    Args:
        cms_ids: CMS IDs to generate from. Defaults to config.CMS_IDS.
        slip_probability_override: Replaces the generated slip probability.
        start_override: Replaces the generated start cell.
        delivery_stops_override: Replaces the generated delivery stops.
        check_instance_id: Compare the generated ID with config.EXPECTED_INSTANCE_ID.
            Turn off only when generating instances for other CMS IDs.

    Returns:
        The Instance, with a read-only grid.

    Raises:
        InstanceMismatchError: If the generated ID differs from the expected one
            (usually a different numpy version or a mistyped CMS ID).
        InvalidOverrideError: If an override is out of range, blocked or unreachable.
    """
    cms_ids = cms_ids if cms_ids is not None else config.CMS_IDS
    slip_probability_override = (slip_probability_override if slip_probability_override is not None
                                 else config.SLIP_PROBABILITY_OVERRIDE)
    start_override = start_override if start_override is not None else config.START_OVERRIDE
    delivery_stops_override = (delivery_stops_override if delivery_stops_override is not None
                               else config.DELIVERY_STOPS_OVERRIDE)

    generated, grid = make_instance(cms_ids)

    if check_instance_id and generated["instance_id"] != config.EXPECTED_INSTANCE_ID:
        raise InstanceMismatchError(
            f"Generated instance {generated['instance_id']}, expected {config.EXPECTED_INSTANCE_ID}. "
            f"Check the numpy version (installed {np.__version__}, expected >=2.3,<3.0) and the CMS IDs."
        )

    overrides_applied: list[str] = []

    slip_probability = float(generated["slip_probability"])
    if slip_probability_override is not None:
        if not 0.0 <= slip_probability_override <= 1.0:
            raise InvalidOverrideError("Slip probability must be between 0 and 1.")
        slip_probability = float(slip_probability_override)
        overrides_applied.append("slip_probability")

    start = tuple(generated["start"])
    if start_override is not None:
        start = tuple(start_override)
        overrides_applied.append("start")

    delivery_stops = [tuple(stop) for stop in generated["delivery_stops"]]
    if delivery_stops_override is not None:
        delivery_stops = [tuple(stop) for stop in delivery_stops_override]
        overrides_applied.append("delivery_stops")

    if start_override is not None or delivery_stops_override is not None:
        _validate_cells(grid, start, delivery_stops)

    # A read-only grid stops any module from silently editing the city.
    grid = np.asarray(grid, dtype=np.int64)
    grid.flags.writeable = False

    if tolls_enabled is not None and bool(tolls_enabled) != config.TOLLS_ENABLED:
        overrides_applied.append("tolls_enabled")
    if wind_enabled is not None and bool(wind_enabled) != config.WIND_ENABLED:
        overrides_applied.append("wind_enabled")
    if third_twist_enabled is not None and bool(third_twist_enabled) != config.THIRD_TWIST_ENABLED:
        overrides_applied.append("third_twist_enabled")

    stops_tuple = tuple(delivery_stops)
    twists = generate_twists_for_grid(
        grid=grid,
        start=start,
        delivery_stops=stops_tuple,
        tolls_enabled=tolls_enabled,
        wind_enabled=wind_enabled,
        third_twist_enabled=third_twist_enabled,
    )

    return Instance(
        instance_id=generated["instance_id"],
        grid=grid,
        terrain_cost=dict(generated["terrain_cost"]),
        obstacle_density=float(generated["obstacle_density"]),
        start=start,
        delivery_stops=stops_tuple,
        adversary=generated["adversary"],
        slip_probability=slip_probability,
        adversary_search_depth=int(generated["adversary_search_depth"]),
        assigned_twists=tuple(generated["twists"]),
        toll_gates=twists.toll_gates,
        toll_budget=twists.toll_budget,
        wind_direction=twists.wind_direction,
        wind_probability=twists.wind_probability,
        jammer_towers=twists.jammer_towers,
        jammer_radius=twists.jammer_radius,
        rival_jammer_radius=twists.rival_jammer_radius,
        jammer_shield_cost=twists.jammer_shield_cost,
        overrides_applied=tuple(overrides_applied),
    )
