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
    badge_color = "#16a34a" if instance.is_official else "#d97706"

    st.markdown(
        f"""
        <div style="
            display:flex;
            flex-wrap:wrap;
            justify-content:space-between;
            align-items:center;
            gap:12px;
            padding:10px 16px;
            margin-bottom:10px;
            border-radius:10px;
            background:linear-gradient(135deg,#0f172a 0%,#1e293b 100%);
            border:1px solid #334155;
            color:#f8fafc;
            font-family:system-ui,-apple-system,sans-serif;
        ">
            <div>
                <div style="font-size:1.1rem;font-weight:700;letter-spacing:0.02em;">
                    Dakiya — Autonomous Delivery Agent 3D Mission Control
                </div>
                <div style="font-size:0.84rem;color:#cbd5e1;margin-top:2px;">
                    {config.STAMP}
                </div>
            </div>
            <div style="display:flex;align-items:center;gap:8px;font-size:0.8rem;">
                <span style="padding:4px 10px;border-radius:999px;background:#334155;color:#e2e8f0;">
                    ID: <b>{instance.instance_id}</b> | {instance.grid_size}x{instance.grid_size} | {instance.adversary.title()} (d={instance.adversary_search_depth})
                </span>
                <span style="padding:4px 10px;border-radius:999px;background:{badge_color};color:#ffffff;font-weight:600;">
                    {status_badge}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
