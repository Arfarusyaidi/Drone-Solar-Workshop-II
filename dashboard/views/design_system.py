"""
design_system.py — Daylight Engineering Design System & Operating Mode Tokens
=============================================================================
Centralizes color tokens, operating mode definitions, typography utilities, and
minimal selective precision CSS (tabular numerals + outdoor 44px touch targets)
while delegating colors, surfaces, fonts, radii, and spacing to .streamlit/config.toml.
"""

from __future__ import annotations

from typing import Dict, Tuple

import streamlit as st

# Daylight Engineering palette (matches .streamlit/config.toml [theme.light])
DAYLIGHT_PALETTE: Dict[str, str] = {
    "canvas": "#F5F7FA",
    "surface": "#FFFFFF",
    "text_primary": "#172B45",
    "text_secondary": "#526174",
    "primary_action": "#F59E0B",
    "primary_action_accessible": "#D97706",
    "status_normal": "#16A34A",
    "status_warning": "#EAB308",
    "status_critical": "#DC2626",
    "flight_route": "#2563EB",
    "border": "#E2E8F0",
}

DARK_PALETTE: Dict[str, str] = {
    "canvas": "#0F172A",
    "surface": "#1E293B",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "primary_action": "#F59E0B",
    "primary_action_accessible": "#D97706",
    "status_normal": "#22C55E",
    "status_warning": "#EAB308",
    "status_critical": "#EF4444",
    "flight_route": "#3B82F6",
    "border": "#334155",
}

# Canonical data source values (kept backwards-compatible with existing tests & session_state)
MODE_REAL = "Real pipeline output"
MODE_LIVE = "Live image inference"
MODE_LIVE_TELEMETRY = "Live drone telemetry (real-time)"
MODE_LEGACY = "Legacy CSV replay (simulated)"

# Operating Mode badge definitions: (Display Tag, Badge Color, Material Icon, Short Explanation)
OPERATING_MODES: Dict[str, Tuple[str, str, str, str]] = {
    MODE_REAL: (
        "REAL PIPELINE",
        "green",
        ":material/verified:",
        "Verified Module A → Module B batch output from outputs/",
    ),
    MODE_LIVE: (
        "LIVE INFERENCE",
        "blue",
        ":material/photo_camera:",
        "Live uploaded aerial imagery processed via YOLO26n → Module B",
    ),
    MODE_LIVE_TELEMETRY: (
        "LIVE TELEMETRY",
        "green",
        ":material/sensors:",
        "Real-time MAVLink / HTTP vehicle telemetry & live breadcrumb map (no dataset replay)",
    ),
    MODE_LEGACY: (
        "SIMULATION",
        "orange",
        ":material/science:",
        "Simulated / legacy CSV replay dataset — not live flight telemetry",
    ),
    "RECORDED REPLAY": (
        "RECORDED REPLAY",
        "blue",
        ":material/history:",
        "Recorded drone flight telemetry replay stream",
    ),
}

# Page navigation definitions (existing keys preserved for backward compatibility with tests & session_state)
PAGE_OVERVIEW = "Site Overview"
PAGE_CONTROL = "Mission Control"
PAGE_PLAN = "Plan Mission"
PAGE_FINDINGS = "Inspection Findings"
PAGE_HISTORY = "Mission History"
PAGE_HEALTH = "System Health"
PAGE_SETTINGS = "Settings"

NAV_PAGES = [
    PAGE_OVERVIEW,
    PAGE_CONTROL,
    PAGE_PLAN,
    PAGE_FINDINGS,
    PAGE_HISTORY,
    PAGE_HEALTH,
    PAGE_SETTINGS,
]

# Engineering triage & maintenance taxonomy (strictly separate from AI detection confidence)
SEVERITY_OPTIONS = [
    "Not Assessed",
    "P1 — Critical (Safety / Outage)",
    "P2 — High (Damaged Module)",
    "P3 — Medium (Soiling / Output Loss)",
    "P4 — Low (Monitor)",
]

MAINTENANCE_ACTION_OPTIONS = [
    "None",
    "Physical & IR Verification",
    "Dispatch Wash Crew",
    "Module Replacement",
    "Electrical String Test",
    "Cleared / No Action",
]

WORK_ORDER_STATUS_OPTIONS = [
    "None",
    "Open",
    "Scheduled",
    "In Progress",
    "Closed",
]


def severity_badge_color(severity: str) -> str:
    s = str(severity or "").strip().lower()
    if s.startswith("p1") or "critical" in s:
        return "red"
    if s.startswith("p2") or "high" in s:
        return "orange"
    if s.startswith("p3") or "medium" in s:
        return "yellow"
    if s.startswith("p4") or "low" in s:
        return "blue"
    return "gray"


PAGE_META: Dict[str, Dict[str, str]] = {
    PAGE_OVERVIEW: {
        "title": "Site Overview",
        "short_label": "Site Overview",
        "icon": ":material/solar_power:",
        "subtitle": "Engineer site status, asset inspection map, coverage, priority triage queue, and inverter inventory.",
    },
    PAGE_CONTROL: {
        "title": "Live Drone Operations",
        "short_label": "Live Drone Operations",
        "icon": ":material/flight_takeoff:",
        "subtitle": "Real-time / replay UAV flight map, telemetry, mission progress, and operational alerts.",
    },
    PAGE_PLAN: {
        "title": "Mission Planning",
        "short_label": "Mission Planning",
        "icon": ":material/edit_location_alt:",
        "subtitle": "Interactive satellite mission planner backed by Module B survey constraints.",
    },
    PAGE_FINDINGS: {
        "title": "Inspection Review",
        "short_label": "Inspection Review",
        "icon": ":material/fact_check:",
        "subtitle": "Evidence-first anomaly verification, engineering severity assessment, work orders, and historical recurrence.",
    },
    PAGE_HISTORY: {
        "title": "Historical Reporting",
        "short_label": "Historical Reporting",
        "icon": ":material/history:",
        "subtitle": "Saved mission plans, generated inspection reports, and Module C / D archives.",
    },
    PAGE_HEALTH: {
        "title": "System Health",
        "short_label": "System Health",
        "icon": ":material/monitor_heart:",
        "subtitle": "Component health diagnostics, SQLite backups, and operational audit logs.",
    },
    PAGE_SETTINGS: {
        "title": "Technical Configuration",
        "short_label": "Technical Configuration",
        "icon": ":material/settings:",
        "subtitle": "Data sources, drone/camera/AI configuration, map defaults, and system preferences.",
    },
}


def active_theme_type() -> str:
    """Return 'dark' or 'light' from Streamlit runtime context safely."""
    try:
        t = getattr(getattr(st.context, "theme", None), "type", None)
        if str(t).lower() == "dark":
            return "dark"
    except Exception:
        pass
    return "light"


def operating_mode_meta(mode: str, *, playing: bool = False, real: bool = True) -> Tuple[str, str, str, str]:
    """Return (label, badge_color, icon, explanation) for the active data source & playback state."""
    if mode == MODE_LIVE:
        return OPERATING_MODES[MODE_LIVE]
    if mode == MODE_LEGACY:
        return OPERATING_MODES[MODE_LEGACY]
    if playing:
        return OPERATING_MODES["RECORDED REPLAY"]
    return OPERATING_MODES[MODE_REAL]


def inject_precision_styles() -> None:
    """Inject minimal, theme-safe CSS for tabular numerals and 44px outdoor touch targets.

    All theme colors, surfaces, fonts, radii, and page padding are managed natively
    via .streamlit/config.toml rather than fragile internal CSS overrides.
    """
    st.html(
        """
        <style>
        /* Tabular numerals for telemetry values, coordinates, counters, and metrics */
        [data-testid="stMetricValue"],
        [data-testid="stMetricDelta"],
        .sf-tabular {
            font-variant-numeric: tabular-nums;
            font-feature-settings: "tnum" 1;
        }
        /* Outdoor field-readability: ensure primary and secondary action buttons meet ~44px touch targets */
        .stButton > button,
        .stDownloadButton > button,
        .stFormSubmitButton > button {
            min-height: 44px;
            font-weight: 600;
        }
        /* Crisp subtle elevation on top global header container */
        .st-key-global_app_header {
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        }
        </style>
        """
    )
