"""Page 5 (Diagnostics): System Health — Active checks for Modules A-D, SQLite DB, Drone Link, Storage & Logs."""

from __future__ import annotations

import streamlit as st

from views.state_manager import get_cached_health, invalidate_health_cache
from views.ui_components import render_system_health_panel


def render_system_health_page() -> None:
    health = st.session_state.get("_ctx_health") or get_cached_health(
        int(st.session_state.get("health_refresh_nonce", 0))
    )
    render_system_health_panel(
        health=health,
        on_refresh=invalidate_health_cache,
        key_prefix="health_page",
    )
