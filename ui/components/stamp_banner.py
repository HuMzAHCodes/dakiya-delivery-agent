"""Mandatory group stamp and instance-status banner component."""

import streamlit as st

import config
from world import Instance


def render_stamp_banner(instance: Instance) -> None:
    """Display every member's full name, CMS ID, and official/override badge.

    Args:
        instance: Active ``Instance`` object.
    """
    status_badge = (
        "Official Instance"
        if instance.is_official
        else f"Modified ({', '.join(instance.overrides_applied)})"
    )
    badge_bg = "#dcfce7" if instance.is_official else "#fef3c7"
    badge_fg = "#166534" if instance.is_official else "#92400e"
    badge_border = "#86efac" if instance.is_official else "#fcd34d"

    st.markdown(
        f"""
        <div style="
            display:flex;
            flex-wrap:wrap;
            justify-content:space-between;
            align-items:center;
            gap:12px;
            padding:14px 18px;
            margin-bottom:12px;
            border-radius:12px;
            background:#ffffff;
            border:1px solid #e2e8f0;
            box-shadow:0 1px 3px rgba(15,23,42,0.06);
            color:#0f172a;
            font-family:system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
        ">
            <div>
                <div style="font-size:1.12rem;font-weight:700;letter-spacing:-0.01em;color:#0f172a;">
                    Dakiya — Autonomous Delivery Agent 3D Mission Control
                </div>
                <div style="font-size:0.84rem;color:#475569;margin-top:3px;">
                    {config.STAMP}
                </div>
            </div>
            <div style="display:flex;align-items:center;gap:8px;font-size:0.8rem;">
                <span style="padding:4px 11px;border-radius:999px;background:#f1f5f9;border:1px solid #cbd5e1;color:#334155;font-variant-numeric:tabular-nums;">
                    ID: <b>{instance.instance_id}</b> &bull; {instance.grid_size}x{instance.grid_size} &bull; {instance.adversary.title()} (d={instance.adversary_search_depth})
                </span>
                <span style="padding:4px 11px;border-radius:999px;background:{badge_bg};border:1px solid {badge_border};color:{badge_fg};font-weight:600;">
                    {status_badge}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
