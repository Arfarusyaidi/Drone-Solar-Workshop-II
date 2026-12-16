"""Modular 7-page dashboard views for Solar Farm Mission Control."""

from views.inspection_findings import render_findings_page
from views.mission_control import render_mission_control_page
from views.mission_history import render_history_page
from views.plan_mission import render_plan_mission_page
from views.settings import render_settings_page
from views.site_overview import render_site_overview_page
from views.system_health import render_system_health_page

__all__ = [
    "render_site_overview_page",
    "render_mission_control_page",
    "render_plan_mission_page",
    "render_findings_page",
    "render_history_page",
    "render_system_health_page",
    "render_settings_page",
]
