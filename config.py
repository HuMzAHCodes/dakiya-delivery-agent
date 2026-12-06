"""Project configuration for Dakiya (CS-370 OEL).

Holds the group members, the stamp printed on every output, the seeds derived
from the CMS IDs, and every tunable parameter. Any value the instructor may
change live at the viva (slip probability, a stop location, a twist flag) is
changed here and nowhere else.
"""

import hashlib

from oel_instance import stamp

# ---------------------------------------------------------------------------
# Group
# ---------------------------------------------------------------------------

MEMBERS: list[tuple[str, str]] = [
    ("Muhammad Hamza Haider", "454989"),
    ("Muhammad Azfar", "467959"),
    ("Abdullah Saeed", "465115"),
]

CMS_IDS: list[str] = [cms_id for _, cms_id in MEMBERS]

# Printed on every plot, table, console log and UI screen (required by the OEL).
STAMP: str = stamp(MEMBERS)

# The instance ID the instructor's script gives for our CMS IDs with numpy 2.5.3.
# load_instance() refuses to continue if the generated instance does not match.
EXPECTED_INSTANCE_ID: str = "de0537b9"

# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------


def _seed_from_text(text: str) -> int:
    """Turn any text into a stable 64-bit integer seed using SHA-256.

    Args:
        text: Any string, e.g. the joined CMS IDs or a purpose label.

    Returns:
        An integer usable with numpy.random.default_rng.
    """
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


# Root of all randomness in the project. Sorted so the order of IDs never matters,
# matching how the instructor's script builds its key.
BASE_SEED: int = _seed_from_text("|".join(sorted(cms_id.strip().upper() for cms_id in CMS_IDS)))


def seed_for(purpose: str) -> int:
    """Give a separate, reproducible seed for one purpose.

    Separate seeds per purpose mean that adding randomness in one place (say,
    the tournament) never shifts the random numbers used somewhere else (say,
    the toll gate placement).

    Args:
        purpose: A short label such as "twists", "experiments" or "tournament".

    Returns:
        An integer seed derived from BASE_SEED and the purpose.
    """
    return _seed_from_text(f"{BASE_SEED}:{purpose}")


# ---------------------------------------------------------------------------
# Overrides of the generated instance (None = use the generated value)
# ---------------------------------------------------------------------------

# Viva live change examples: set SLIP_PROBABILITY_OVERRIDE = 0.5, or replace a stop.
SLIP_PROBABILITY_OVERRIDE: float | None = None
START_OVERRIDE: tuple[int, int] | None = None
DELIVERY_STOPS_OVERRIDE: list[tuple[int, int]] | None = None

# ---------------------------------------------------------------------------
# Twist flags and parameters
# ---------------------------------------------------------------------------

TOLLS_ENABLED: bool = True          # assigned twist: toll gates with a budget (D-6)
WIND_ENABLED: bool = True           # assigned twist: wind drift (D-7)
THIRD_TWIST_ENABLED: bool = False   # our own twist, off until the instructor approves it (D-8)

WIND_PROBABILITY: float = 0.15      # probability of a downwind 1-cell drift per move
JAMMER_RADIUS: int = 2              # Euclidean radius around fixed Signal Jammer towers
RIVAL_JAMMER_RADIUS: int = 3        # Euclidean radius around the moving Interceptor
JAMMER_COST: int = 2                # extra stabilization cost per step inside a jammer zone
JAMMER_SLIP_MULTIPLIER: float = 2.0 # local slip multiplier inside jammer zones
JAMMER_MAX_SLIP: float = 0.60       # upper cap on effective jammer slip probability

# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

NUM_SCENARIOS: int = 30         # scenarios per configuration (R-E3)
NUM_GAMES: int = 30             # games against the rival (R-C5)
CONFIDENCE_LEVEL: float = 0.95  # for every reported confidence interval

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

OUTPUT_DIR: str = "outputs"     # generated figures and tables (git-ignored)
