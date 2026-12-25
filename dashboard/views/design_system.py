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
    "canvas": "#F8FAFC",
    "surface": "#FFFFFF",
    "text_primary": "#0B192C",
    "text_secondary": "#475569",
    "primary_action": "#F59E0B",
    "primary_action_accessible": "#D97706",
    "status_normal": "#16A34A",
    "status_warning": "#EAB308",
    "status_critical": "#DC2626",
    "flight_route": "#2563EB",
    "border": "#CBD5E1",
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

# Friendly operator-facing labels mapped from canonical MODE_* values (used via format_func)
OPERATOR_MODE_LABELS: Dict[str, str] = {
    MODE_REAL: "Field Survey (Verified)",
    MODE_LIVE_TELEMETRY: "Live Drone Operations",
    MODE_LIVE: "Single-Image AI Lab",
    MODE_LEGACY: "Offline Demo Replay",
}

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
    if mode == MODE_LIVE_TELEMETRY:
        return OPERATING_MODES[MODE_LIVE_TELEMETRY]
    if mode == MODE_LEGACY:
        return OPERATING_MODES[MODE_LEGACY]
    if playing:
        return OPERATING_MODES["RECORDED REPLAY"]
    return OPERATING_MODES[MODE_REAL]


def inject_precision_styles() -> None:
    """Inject minimal, theme-safe CSS for tabular numerals, focus rings, outdoor 44px touch targets,
    and PV-silicon architectural instrument utilities.

    All theme colors, surfaces, fonts, radii, and page padding are managed natively
    via .streamlit/config.toml rather than fragile internal CSS overrides.
    """
    is_dark = active_theme_type() == "dark"
    surface_bg = "#1E293B" if is_dark else "#FFFFFF"
    subtle_bg = "#0F172A" if is_dark else "#F8FAFC"
    text_primary = "#F1F5F9" if is_dark else "#0B192C"
    text_muted = "#94A3B8" if is_dark else "#475569"
    hairline = "#334155" if is_dark else "#CBD5E1"
    reticle_border = "#94A3B8" if is_dark else "#0B192C"
    rail_shadow = "0 1px 2px rgba(2, 6, 23, 0.35)" if is_dark else "0 1px 2px rgba(11, 25, 44, 0.06)"

    v_damaged_fg = "#FCA5A5" if is_dark else "#B91C1C"
    v_damaged_bg = "rgba(220, 38, 38, 0.18)" if is_dark else "#FEF2F2"
    v_damaged_bd = "#EF4444" if is_dark else "#DC2626"

    v_dirty_fg = "#FCD34D" if is_dark else "#B45309"
    v_dirty_bg = "rgba(217, 119, 6, 0.18)" if is_dark else "#FFFBEB"
    v_dirty_bd = "#F59E0B" if is_dark else "#D97706"

    v_normal_fg = "#86EFAC" if is_dark else "#15803D"
    v_normal_bg = "rgba(22, 163, 74, 0.18)" if is_dark else "#F0FDF4"
    v_normal_bd = "#22C55E" if is_dark else "#16A34A"

    v_idle_fg = "#CBD5E1" if is_dark else "#334155"
    v_idle_bg = "rgba(51, 65, 85, 0.45)" if is_dark else "#F1F5F9"
    v_idle_bd = "#64748B" if is_dark else "#64748B"

    st.html(
        f"""
        <style>
        /* Tabular numerals for telemetry values, coordinates, counters, and metrics */
        [data-testid="stMetricValue"],
        [data-testid="stMetricDelta"],
        .sf-tabular,
        .sf-verdict-hero,
        .sf-mono-strip,
        .sf-cam-verdict,
        .st-key-global_app_header button,
        .st-key-operator_workflow_bar button {{
            font-variant-numeric: tabular-nums;
            font-feature-settings: "tnum" 1;
        }}
        /* Outdoor field-readability: ensure primary and secondary action buttons meet 44px touch targets */
        .stButton > button,
        .stDownloadButton > button,
        .stFormSubmitButton > button,
        [data-testid="stPopover"] > button {{
            min-height: 44px;
            font-weight: 600;
        }}
        /* Modern Web Guidance accessibility: unmistakable high-contrast keyboard focus ring */
        button:focus-visible,
        [role="button"]:focus-visible,
        [role="tab"]:focus-visible,
        [role="radio"]:focus-visible,
        a:focus-visible,
        input:focus-visible,
        select:focus-visible,
        textarea:focus-visible,
        summary:focus-visible,
        [tabindex]:focus-visible {{
            outline: 3px solid #D97706 !important;
            outline-offset: 2px !important;
        }}
        /* Crisp 1px PV-silicon hairline Instrument Rail container */
        .st-key-global_app_header,
        .sf-rail {{
            border: 1px solid {hairline};
            border-radius: 2px;
            background: {surface_bg};
            box-shadow: {rail_shadow};
        }}
        .sf-rail {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 0.4rem 0.75rem;
            color: {text_primary};
        }}
        /* Poster-scale Array Verdict Hero strip */
        .sf-verdict-hero {{
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            justify-content: space-between;
            gap: 0.75rem 1.25rem;
            padding: 0.65rem 0.9rem;
            background: {surface_bg};
            border: 1px solid {hairline};
            border-radius: 2px;
            color: {text_primary};
        }}
        .sf-verdict-hero .sf-verdict-primary {{
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            gap: 0.4rem 1.1rem;
            font-size: 2.1rem;
            font-weight: 800;
            line-height: 1.1;
            letter-spacing: -0.015em;
        }}
        .sf-verdict-hero .sf-verdict-mono {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            line-height: 1.4;
            color: {text_muted};
            letter-spacing: 0.02em;
        }}
        /* Crisp 1-line monospaced telemetry / indoor 0-GPS status bar (~36px tall) */
        .sf-mono-strip {{
            min-height: 36px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem 1rem;
            padding: 0.35rem 0.75rem;
            background: {subtle_bg};
            border: 1px solid {reticle_border};
            border-radius: 2px;
            color: {text_primary};
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.8rem;
            font-weight: 500;
            line-height: 1.25;
            letter-spacing: 0.02em;
        }}
        /* Poster-scale Live Camera Verdict bar */
        .sf-cam-verdict {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem 1rem;
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            line-height: 1.15;
            padding: 0.5rem 0.75rem;
            border: 1px solid {hairline};
            border-left-width: 4px;
            border-radius: 2px;
            color: {text_primary};
            background: {surface_bg};
        }}
        .sf-cam-verdict.sf-v-damaged {{
            color: {v_damaged_fg};
            background: {v_damaged_bg};
            border-color: {v_damaged_bd};
        }}
        .sf-cam-verdict.sf-v-dirty {{
            color: {v_dirty_fg};
            background: {v_dirty_bg};
            border-color: {v_dirty_bd};
        }}
        .sf-cam-verdict.sf-v-normal {{
            color: {v_normal_fg};
            background: {v_normal_bg};
            border-color: {v_normal_bd};
        }}
        .sf-cam-verdict.sf-v-idle {{
            color: {v_idle_fg};
            background: {v_idle_bg};
            border-color: {v_idle_bd};
        }}
        /* Crisp 1px optical-reticle framing around live vision viewport */
        .sf-reticle-wrap {{
            border: 1px solid {reticle_border};
            border-radius: 2px;
            padding: 2px;
            background: {subtle_bg};
            position: relative;
        }}
        </style>
        """
    )
