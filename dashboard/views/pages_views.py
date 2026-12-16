"""
pages_views.py - Backwards-compatible facade re-exporting dashboard/views/
==========================================================================
Each page lives in its own focused file inside dashboard/views/:
  * mission_control.py       -> render_mission_control_page()
  * plan_mission.py          -> render_plan_mission_page()
  * inspection_findings.py   -> render_findings_page()
  * mission_history.py       -> render_history_page()
  * system_health.py         -> render_system_health_page()
  * settings.py              -> render_settings_page()
"""

from views import (
    render_findings_page,
    render_history_page,
    render_mission_control_page,
    render_plan_mission_page,
    render_settings_page,
    render_site_overview_page,
    render_system_health_page,
)

__all__ = [
    "render_site_overview_page",
    "render_mission_control_page",
    "render_plan_mission_page",
    "render_findings_page",
    "render_history_page",
    "render_system_health_page",
    "render_settings_page",
]
