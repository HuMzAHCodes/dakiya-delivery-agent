"""Project extension loader wrapping ``oel_instance.make_project_extension``."""

from dataclasses import dataclass, field
from typing import Any, Sequence

import config
import oel_instance
from world.instance import Instance, InvalidOverrideError, load_instance


@dataclass(frozen=True)
class DisruptionEvent:
    """Scheduled daily control-tower disruption event."""

    slot: int
    event_type: str
    target: int


@dataclass(frozen=True)
class ProjectExtension:
    """Verified deterministic Smart City Control Tower extension parameters."""

    fleet_size: int
    vehicle_capacity: int
    vehicle_capabilities: tuple[tuple[str, ...], ...]
    special_parcel_classes: tuple[str, ...]
    parcels_per_day: int
    stress_test_parcels: int
    horizon_slots: int
    time_window_width_slots: int
    charging_bays: int
    bn_extra_causes: tuple[str, ...]
    risk_lambda: float
    disruptions: tuple[DisruptionEvent, ...]
    overrides_applied: dict[str, Any] = field(default_factory=dict)


def _validate_positive_int(name: str, value: int) -> int:
    ival = int(value)
    if ival <= 0:
        raise InvalidOverrideError(f"{name} must be > 0, got {value}")
    return ival


def load_project_extension(
    cms_ids: Sequence[str] | None = None,
    *,
    fleet_size: int | None = None,
    vehicle_capacity: int | None = None,
    parcels_per_day: int | None = None,
    stress_test_parcels: int | None = None,
    horizon_slots: int | None = None,
    charging_bays: int | None = None,
    risk_lambda: float | None = None,
) -> ProjectExtension:
    """Load the official ``--project`` extension with optional viva overrides."""
    ids = list(cms_ids) if cms_ids is not None else list(config.CMS_IDS)
    raw = oel_instance.make_project_extension(ids)

    overrides: dict[str, Any] = {}
    resolved_fleet = int(raw["fleet_size"])
    if fleet_size is not None:
        resolved_fleet = _validate_positive_int("fleet_size", fleet_size)
        overrides["fleet_size"] = resolved_fleet

    resolved_cap = int(raw["vehicle_capacity"])
    if vehicle_capacity is not None:
        resolved_cap = _validate_positive_int("vehicle_capacity", vehicle_capacity)
        overrides["vehicle_capacity"] = resolved_cap

    resolved_daily = int(raw["parcels_per_day"])
    if parcels_per_day is not None:
        resolved_daily = _validate_positive_int("parcels_per_day", parcels_per_day)
        overrides["parcels_per_day"] = resolved_daily

    resolved_stress = int(raw["stress_test_parcels"])
    if stress_test_parcels is not None:
        resolved_stress = _validate_positive_int("stress_test_parcels", stress_test_parcels)
        overrides["stress_test_parcels"] = resolved_stress

    resolved_horizon = int(raw["horizon_slots"])
    if horizon_slots is not None:
        resolved_horizon = _validate_positive_int("horizon_slots", horizon_slots)
        overrides["horizon_slots"] = resolved_horizon

    resolved_bays = int(raw["charging_bays"])
    if charging_bays is not None:
        resolved_bays = _validate_positive_int("charging_bays", charging_bays)
        overrides["charging_bays"] = resolved_bays

    resolved_lambda = float(raw["risk_lambda"])
    if risk_lambda is not None:
        resolved_lambda = float(risk_lambda)
        if resolved_lambda < 0.0:
            raise InvalidOverrideError(f"risk_lambda must be >= 0.0, got {risk_lambda}")
        overrides["risk_lambda"] = resolved_lambda

    base_caps = [tuple(str(c) for c in caps) for caps in raw["vehicle_capabilities"]]
    if resolved_fleet <= len(base_caps):
        caps_tuple = tuple(base_caps[:resolved_fleet])
    else:
        extra = [base_caps[i % len(base_caps)] for i in range(len(base_caps), resolved_fleet)]
        caps_tuple = tuple(base_caps + extra)

    disruptions = tuple(
        DisruptionEvent(
            slot=int(item["slot"]),
            event_type=str(item["type"]),
            target=int(item["target"]),
        )
        for item in raw["disruptions"]
    )

    return ProjectExtension(
        fleet_size=resolved_fleet,
        vehicle_capacity=resolved_cap,
        vehicle_capabilities=caps_tuple,
        special_parcel_classes=tuple(str(c) for c in raw["special_parcel_classes"]),
        parcels_per_day=resolved_daily,
        stress_test_parcels=resolved_stress,
        horizon_slots=resolved_horizon,
        time_window_width_slots=int(raw["time_window_width_slots"]),
        charging_bays=resolved_bays,
        bn_extra_causes=tuple(str(c) for c in raw["bn_extra_causes"]),
        risk_lambda=resolved_lambda,
        disruptions=disruptions,
        overrides_applied=overrides,
    )


def load_project_instance(
    cms_ids: Sequence[str] | None = None,
    *,
    tolls_enabled: bool | None = None,
    wind_enabled: bool | None = None,
    third_twist_enabled: bool | None = None,
    slip_probability: float | None = None,
    fleet_size: int | None = None,
    vehicle_capacity: int | None = None,
    parcels_per_day: int | None = None,
    stress_test_parcels: int | None = None,
    horizon_slots: int | None = None,
    charging_bays: int | None = None,
    risk_lambda: float | None = None,
) -> tuple[Instance, ProjectExtension]:
    """Load both the OEL ``Instance`` and the Control Tower ``ProjectExtension``."""
    base = load_instance(
        cms_ids=cms_ids,
        tolls_enabled=tolls_enabled,
        wind_enabled=wind_enabled,
        third_twist_enabled=third_twist_enabled,
        slip_probability_override=slip_probability,
    )
    ext = load_project_extension(
        cms_ids=cms_ids,
        fleet_size=fleet_size,
        vehicle_capacity=vehicle_capacity,
        parcels_per_day=parcels_per_day,
        stress_test_parcels=stress_test_parcels,
        horizon_slots=horizon_slots,
        charging_bays=charging_bays,
        risk_lambda=risk_lambda,
    )
    return base, ext
