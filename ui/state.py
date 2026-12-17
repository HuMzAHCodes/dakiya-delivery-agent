"""Session state and live viva override management for the Mission Control UI."""

from dataclasses import dataclass
from typing import Any

import config
from world import Instance, load_instance


@dataclass
class UIControlsState:
    """Current user-selected parameters in the Streamlit sidebar."""

    algorithm: str = "A*"
    heuristic: str = "h_dakiya"
    wa_weight: float = 1.5
    dls_depth_limit: int = 25
    slip_probability: float = 0.22
    tolls_enabled: bool = config.TOLLS_ENABLED
    wind_enabled: bool = config.WIND_ENABLED
    third_twist_enabled: bool = config.THIRD_TWIST_ENABLED
    show_search_wave: bool = False
    show_rival_lookahead: bool = True
    live_simulation: bool = True
    enable_rival: bool = True
    sim_seed: int = 42
    use_official_defaults: bool = True


def init_session_state(session_state: Any, base_instance: Instance) -> None:
    """Initialize Streamlit session state keys once per session.

    Args:
        session_state: ``st.session_state`` mapping.
        base_instance: The default instance loaded from ``config.py``.
    """
    defaults: dict[str, Any] = {
        "ui_algorithm": "A*",
        "ui_heuristic": "h_dakiya",
        "ui_wa_weight": 1.5,
        "ui_dls_depth_limit": 25,
        "ui_slip_probability": float(base_instance.slip_probability),
        "ui_tolls_enabled": bool(config.TOLLS_ENABLED),
        "ui_wind_enabled": bool(config.WIND_ENABLED),
        "ui_third_twist_enabled": bool(config.THIRD_TWIST_ENABLED),
        "ui_show_search_wave": False,
        "ui_show_rival_lookahead": True,
        "ui_live_simulation": True,
        "ui_enable_rival": True,
        "ui_sim_seed": 42,
        "ui_part_c_replay_game": None,
        "ui_part_c_replay_seed": None,
        "ui_part_c_replay_strategy": "Tuned Hybrid",
        "ui_part_c_replay_weights": None,
        "ui_part_c_run_live": False,
        "ui_part_c_live_nonce": 0,
        "ui_llm_prompt": "Deliver stop 2 first using A* with wind enabled",
        "ui_llm_validate": True,
        "ui_llm_auto_send_3d": True,
        "ui_llm_result": None,
        "ui_llm_viewport_active": False,
        "ui_llm_selected_req_id": "R14",
        "ui_part_d_run_live": False,
        "ui_app_mode": "Control Tower Mode",
        "ui_csp_dataset": "Daily (35)",
        "ui_csp_solver": "Min-Conflicts",
        "ui_csp_selected_slot": 0,
    }
    for key, value in defaults.items():
        if key not in session_state:
            session_state[key] = value


def reset_to_official_defaults(session_state: Any, base_instance: Instance) -> None:
    """Restore sidebar overrides back to the official ``config.py`` values."""
    session_state["ui_wa_weight"] = 1.5
    session_state["ui_dls_depth_limit"] = 25
    session_state["ui_slip_probability"] = float(base_instance.slip_probability)
    session_state["ui_tolls_enabled"] = bool(config.TOLLS_ENABLED)
    session_state["ui_wind_enabled"] = bool(config.WIND_ENABLED)
    session_state["ui_third_twist_enabled"] = bool(config.THIRD_TWIST_ENABLED)
    session_state["ui_live_simulation"] = True
    session_state["ui_enable_rival"] = True
    session_state["ui_sim_seed"] = 42
    session_state["ui_part_c_replay_game"] = None
    session_state["ui_part_c_replay_seed"] = None
    session_state["ui_part_c_replay_weights"] = None
    session_state["ui_part_c_run_live"] = False
    session_state["ui_llm_result"] = None
    session_state["ui_llm_viewport_active"] = False
    session_state["ui_llm_selected_req_id"] = "R14"
    session_state["ui_part_d_run_live"] = False


def load_active_instance(session_state: Any) -> Instance:
    """Load the instance applying any live viva sidebar overrides.

    Args:
        session_state: ``st.session_state`` mapping.

    Returns:
        An ``Instance`` reflecting either official defaults or live overrides.
    """
    base = load_instance()
    slip_val = session_state.get("ui_slip_probability")
    slip_override = (
        float(slip_val)
        if slip_val is not None and abs(float(slip_val) - base.slip_probability) > 1e-9
        else None
    )
    return load_instance(
        slip_probability_override=slip_override,
        tolls_enabled=session_state.get("ui_tolls_enabled"),
        wind_enabled=session_state.get("ui_wind_enabled"),
        third_twist_enabled=session_state.get("ui_third_twist_enabled"),
    )
