#!/usr/bin/env python3
"""
tests/test_exhibition_dashboard_e2e.py - Exhibition Guided UX & Live Ops AppTest E2E Suite
==========================================================================================
Run:  python tests/test_exhibition_dashboard_e2e.py

Verifies the exhibition-ready guided operator workflow across `dashboard/dashboard.py`:
  1. Clean boot on `Site Overview` with zero exceptions/errors and all 4 workflow bar
     buttons (`wf_step_0`..`wf_step_3`) rendered.
  2. Closed-loop Module D Risk handoff: clicking `ov_plan_targeted_btn` on `Site Overview`
     navigates to `Plan Mission` with `plan_mission_pattern == "stop_and_scan_targets"`.
  3. Mission Plan -> Live Ops handoff: generating a route (`plan_generate_route_btn`) and
     clicking `plan_launch_live_ops_btn` navigates to `Mission Control` in
     `Live drone telemetry (real-time)` mode.
  4. Live Drone Operations renders cleanly with `mc_live_show_camera=True` and
     `mc_live_indoor_bench=True`, zero exceptions/errors, ZERO active live vision
     background threads on initial render, and clean `live_vision_service.stop_live_vision()`
     teardown in `finally`.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(tempfile.gettempdir()) / "ultralytics_cfg"),
)

ROOT = Path(__file__).resolve().parent.parent
for _p in (
    ROOT,
    ROOT / "pipeline",
    ROOT / "module_a",
    ROOT / "module_b",
    ROOT / "module_c",
    ROOT / "module_d",
    ROOT / "dashboard",
    ROOT / "dashboard" / "components",
    ROOT / "dashboard" / "services",
    ROOT / "dashboard" / "views",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from streamlit.testing.v1 import AppTest

import live_vision_service as LVS

DASHBOARD_FILE = str(ROOT / "dashboard" / "dashboard.py")


def _assert_clean_run(at: AppTest, context: str) -> None:
    assert not at.exception, f"Unexpected exception during {context}: {at.exception}"
    assert not at.error, f"Unexpected st.error during {context}: {[e.value for e in at.error]}"


def test_exhibition_boot_and_workflow_bar() -> None:
    print("[E2E-1] Boot dashboard & verify 4-step workflow bar (wf_step_0..wf_step_3)...")
    LVS.stop_live_vision()
    try:
        at = AppTest.from_file(DASHBOARD_FILE, default_timeout=45).run()
        _assert_clean_run(at, "initial boot")
        assert at.session_state["nav_page"] == "Site Overview", at.session_state["nav_page"]

        for step_idx in range(4):
            btn = at.button(key=f"wf_step_{step_idx}")
            assert btn is not None, f"Missing workflow bar button wf_step_{step_idx}"

        # Clicking step 2 navigates directly to Mission Control, step 0 returns to Site Overview
        at.button(key="wf_step_2").click().run()
        _assert_clean_run(at, "wf_step_2 click")
        assert at.session_state["nav_page"] == "Mission Control", at.session_state["nav_page"]

        at.button(key="wf_step_0").click().run()
        _assert_clean_run(at, "wf_step_0 click")
        assert at.session_state["nav_page"] == "Site Overview", at.session_state["nav_page"]
    finally:
        LVS.stop_live_vision()
    print("        PASS")


def test_exhibition_guided_handoffs_and_live_ops_idle_threads() -> None:
    print("[E2E-2] Site Overview -> Plan Targeted -> Generate Route -> Launch Live Ops -> Indoor 0-GPS...")
    LVS.stop_live_vision()
    try:
        at = AppTest.from_file(DASHBOARD_FILE, default_timeout=45).run()
        _assert_clean_run(at, "boot for handoff chain")
        assert at.session_state["nav_page"] == "Site Overview"

        # 1. Click Module D Risk 1-Click Targeted Inspection button on Site Overview
        at.button(key="ov_plan_targeted_btn").click().run()
        _assert_clean_run(at, "ov_plan_targeted_btn click")
        assert at.session_state["nav_page"] == "Plan Mission", at.session_state["nav_page"]
        assert (
            at.session_state["plan_mission_pattern"] == "stop_and_scan_targets"
        ), at.session_state["plan_mission_pattern"]

        # 2. Generate route on Plan Mission
        at.button(key="plan_generate_route_btn").click().run()
        _assert_clean_run(at, "plan_generate_route_btn click")
        assert at.session_state["plan_result"]["ok"] is True, at.session_state["plan_result"]

        # 3. Click 1-Click Launch in Live Drone Operations
        at.button(key="plan_launch_live_ops_btn").click().run()
        _assert_clean_run(at, "plan_launch_live_ops_btn click")
        assert at.session_state["nav_page"] == "Mission Control", at.session_state["nav_page"]
        assert (
            at.session_state["data_source_mode"] == "Live drone telemetry (real-time)"
        ), at.session_state["data_source_mode"]

        # 4. Verify zero active live vision background threads on initial render
        snap_initial = LVS.get_vision_snapshot()
        assert (
            snap_initial["active"] is False
        ), f"Expected ZERO active live vision threads on initial render, got: {snap_initial}"

        # 5. Ensure mc_live_show_camera=True & mc_live_indoor_bench=True render cleanly
        cam_toggle = at.toggle(key="mc_live_show_camera")
        if not cam_toggle.value:
            cam_toggle.set_value(True).run()
            _assert_clean_run(at, "enable mc_live_show_camera")

        at.toggle(key="mc_live_indoor_bench").set_value(True).run()
        _assert_clean_run(at, "enable mc_live_indoor_bench")

        assert at.session_state["mc_live_show_camera"] is True
        assert at.session_state["mc_live_indoor_bench"] is True

        # Still zero active background live vision threads until operator clicks Start
        snap_after_toggle = LVS.get_vision_snapshot()
        assert (
            snap_after_toggle["active"] is False
        ), f"Live vision thread started without operator clicking Start: {snap_after_toggle}"
    finally:
        LVS.stop_live_vision()
        assert LVS.get_vision_snapshot()["active"] is False
    print("        PASS")


if __name__ == "__main__":
    test_exhibition_boot_and_workflow_bar()
    test_exhibition_guided_handoffs_and_live_ops_idle_threads()
    print("\nEXHIBITION_DASHBOARD_E2E_TESTS_PASSED")
