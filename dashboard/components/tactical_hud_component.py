"""
tactical_hud_component.py — Toggleable Light/Dark 3D Tactical UAV HUD (Streamlit CCv2)
======================================================================================
Renders a cinematic aerospace ground-control HUD over MapLibre GL JS (v5.2, Esri World Imagery
+ AWS Terrarium 3D terrain) and a Three.js (v0.170 ESM) custom 3D WebGL layer displaying:
  * Procedural 3D UAV mesh oriented by live yaw, vertical glowing drop-line, and translucent
    solar-orange ground sensor footprint wedge.
  * Exact Module B geolocated solar panel footprints & centroids (clickable -> target_select),
    AOI boundary, restricted no-fly zones, completed/remaining/planned routes, and glowing
    3D-projected waypoint beacons.
  * 5 floating glassmorphic HUD zones (Top-Left 2D/3D + scale + Dark/Light + Mode badge,
    Top-Right utility stack, Floating UAV callout card, Artificial Horizon + Interactive
    Waypoint Progress Rail + Compass Rose, and Bottom 3-Card Tactical Dock with Mission
    Status ring, Flight Mode switches, and real Altitude Profile sparkline).
  * Instant Toggleable Tactical Dark & Daylight Light themes.
  * Full HTML5 2D/Isometric Canvas fallback if WebGL or CDNs are unavailable offline.

Zero backend logic or coordinate reprojection is performed in JS; all geospatial data comes
directly from Module B / telemetry outputs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Dict, Mapping, Optional

import streamlit as st

_HTML = """
<div class="thud-root" data-theme="dark">
  <div class="thud-viewport">
    <div class="thud-map-host"></div>
    <canvas class="thud-fallback-canvas" style="display:none;"></canvas>
    <div class="thud-vignette"></div>
    <div class="thud-loading">
      <div class="thud-spinner"></div>
      <span class="thud-loading-txt">Initializing 3D Tactical Terrain &amp; HUD…</span>
    </div>

    <!-- Zone 1: Top-Left Control Bar -->
    <div class="thud-top-left">
      <div class="thud-seg-group" role="group" aria-label="Projection mode">
        <button type="button" class="thud-seg-btn thud-btn-2d" title="Switch to top-down 2D map">2D</button>
        <button type="button" class="thud-seg-btn thud-btn-3d thud-active" title="Switch to 3D terrain perspective">3D</button>
      </div>
      <div class="thud-scale-box" title="Approximate ground scale at current zoom">
        <span class="thud-scale-label">100m</span>
        <div class="thud-scale-bar"><span class="thud-scale-fill"></span></div>
      </div>
      <div class="thud-seg-group" role="group" aria-label="HUD color theme">
        <button type="button" class="thud-seg-btn thud-btn-dark thud-active" title="Tactical Dark HUD theme">Dark</button>
        <button type="button" class="thud-seg-btn thud-btn-light" title="Daylight Outdoor HUD theme">Light</button>
      </div>
      <div class="thud-mode-pill" data-tone="green">
        <span class="thud-dot"></span>
        <span class="thud-mode-text">REAL PIPELINE</span>
      </div>
      <div class="thud-offline-pill" style="display:none;" title="CDNs or WebGL unavailable; using interactive Canvas fallback">
        OFFLINE CANVAS
      </div>
    </div>

    <!-- Zone 2: Top-Right Utility Stack -->
    <div class="thud-top-right">
      <button type="button" class="thud-icon-btn thud-act-zoom-in" title="Zoom in" aria-label="Zoom in">
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>
      </button>
      <button type="button" class="thud-icon-btn thud-act-zoom-out" title="Zoom out" aria-label="Zoom out">
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><line x1="5" y1="12" x2="19" y2="12"/></svg>
      </button>
      <button type="button" class="thud-icon-btn thud-act-center" title="Center camera on UAV" aria-label="Center on UAV">
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="5"/><line x1="12" y1="2" x2="12" y2="5"/><line x1="12" y1="19" x2="12" y2="22"/><line x1="2" y1="12" x2="5" y2="12"/><line x1="19" y1="12" x2="22" y2="12"/></svg>
      </button>
      <button type="button" class="thud-icon-btn thud-act-fit" title="Fit solar farm mission site" aria-label="Fit solar site">
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/></svg>
      </button>
      <button type="button" class="thud-icon-btn thud-act-layer" title="Toggle Satellite / Street Map basemap" aria-label="Switch map layer">
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 12 12 17 22 12"/><polyline points="2 17 12 22 22 17"/></svg>
      </button>
      <button type="button" class="thud-icon-btn thud-act-play" title="Play / Pause mission replay" aria-label="Play or pause replay">
        <svg class="thud-ic-play" viewBox="0 0 24 24" width="18" height="18" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>
        <svg class="thud-ic-pause" viewBox="0 0 24 24" width="18" height="18" fill="currentColor" style="display:none;"><rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/></svg>
      </button>
      <button type="button" class="thud-icon-btn thud-act-fs" title="Toggle fullscreen HUD" aria-label="Toggle fullscreen">
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3"/></svg>
      </button>
    </div>

    <!-- Hover Tooltip for Solar Panels -->
    <div class="thud-hover-tip" style="display:none;"></div>

    <!-- Zone 3: Floating UAV Callout Card -->
    <div class="thud-uav-card">
      <div class="thud-uav-head">
        <span class="thud-uav-id">SCOUT-01</span>
        <span class="thud-uav-status"><span class="thud-uav-sdot"></span><span class="thud-uav-stxt">ON SURVEY</span></span>
      </div>
      <div class="thud-uav-rows">
        <div class="thud-uav-row">
          <svg class="thud-row-ic" viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15 14"/></svg>
          <div>
            <div class="thud-uav-lbl">Last Telemetry</div>
            <div class="thud-uav-val thud-uav-ts">t=0.0s</div>
          </div>
        </div>
        <div class="thud-uav-row">
          <svg class="thud-row-ic thud-sig-ic" viewBox="0 0 24 24" width="14" height="14" fill="currentColor"><rect x="3" y="16" width="3" height="5" rx="0.8"/><rect x="8" y="12" width="3" height="9" rx="0.8"/><rect x="13" y="8" width="3" height="13" rx="0.8"/><rect x="18" y="4" width="3" height="17" rx="0.8"/></svg>
          <div>
            <div class="thud-uav-lbl">RF Link</div>
            <div class="thud-uav-val thud-uav-link">OFFLINE</div>
          </div>
        </div>
        <div class="thud-uav-row thud-uav-row-targets">
          <svg class="thud-row-ic" viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="14" rx="2"/><line x1="3" y1="11" x2="21" y2="11"/><line x1="12" y1="4" x2="12" y2="18"/></svg>
          <div>
            <div class="thud-uav-lbl">Detections</div>
            <div class="thud-uav-val thud-uav-targets">0 panels · 0 anomalies</div>
          </div>
        </div>
      </div>
    </div>

    <!-- Zone 4: Mid-Lower Floating Instruments Row -->
    <div class="thud-instruments">
      <!-- Artificial Horizon -->
      <div class="thud-dial-wrap thud-horizon-wrap" title="Artificial Horizon — pitch driven by Gimbal_Pitch_deg">
        <svg class="thud-horizon-svg" viewBox="0 0 120 120">
          <defs>
            <clipPath class="thud-hor-clip" id="thudHorClip">
              <circle cx="60" cy="60" r="48"/>
            </clipPath>
          </defs>
          <circle cx="60" cy="60" r="54" class="thud-dial-bg"/>
          <g class="thud-hor-clip-group">
            <g class="thud-hor-rot" transform="translate(60,60)">
              <rect x="-80" y="-90" width="160" height="90" class="thud-hor-sky"/>
              <rect x="-80" y="0" width="160" height="90" class="thud-hor-gnd"/>
              <line x1="-80" y1="0" x2="80" y2="0" class="thud-hor-line"/>
              <!-- Pitch ladder -->
              <line x1="-18" y1="-14" x2="18" y2="-14" class="thud-hor-tick"/>
              <line x1="-10" y1="-28" x2="10" y2="-28" class="thud-hor-tick"/>
              <line x1="-18" y1="14" x2="18" y2="14" class="thud-hor-tick"/>
              <line x1="-10" y1="28" x2="10" y2="28" class="thud-hor-tick"/>
              <text x="-28" y="-11" class="thud-hor-num">10</text>
              <text x="21" y="-11" class="thud-hor-num">10</text>
              <text x="-28" y="17" class="thud-hor-num">10</text>
              <text x="21" y="17" class="thud-hor-num">10</text>
            </g>
          </g>
          <!-- Center aircraft boresight -->
          <path d="M36 60 L51 60 L54 64 M84 60 L69 60 L66 64" class="thud-hor-reticle" fill="none"/>
          <circle cx="60" cy="60" r="2.5" class="thud-hor-dot"/>
          <polygon points="60,12 56,18 64,18" class="thud-hor-ptr"/>
          <circle cx="60" cy="60" r="48" class="thud-dial-ring"/>
        </svg>
        <div class="thud-dial-caption thud-hor-cap">PITCH -45° · ROLL N/A</div>
      </div>

      <!-- Interactive Waypoint Progress Rail -->
      <div class="thud-rail-wrap">
        <div class="thud-rail-bracket thud-rail-l"></div>
        <div class="thud-rail-track"></div>
        <div class="thud-rail-bracket thud-rail-r"></div>
      </div>

      <!-- Compass Rose -->
      <div class="thud-dial-wrap thud-compass-wrap" title="Heading Compass Rose — driven by Drone_Yaw_deg">
        <svg class="thud-compass-svg" viewBox="0 0 120 120">
          <circle cx="60" cy="60" r="54" class="thud-dial-bg"/>
          <g class="thud-comp-rot" transform="rotate(0 60 60)">
            <circle cx="60" cy="60" r="46" class="thud-comp-ticks"/>
            <text x="60" y="25" text-anchor="middle" class="thud-comp-card thud-comp-n">N</text>
            <text x="97" y="64" text-anchor="middle" class="thud-comp-card">E</text>
            <text x="60" y="102" text-anchor="middle" class="thud-comp-card">S</text>
            <text x="23" y="64" text-anchor="middle" class="thud-comp-card">W</text>
          </g>
          <!-- Fixed center heading pointer -->
          <polygon points="60,34 66,60 60,55 54,60" class="thud-comp-needle-n"/>
          <polygon points="60,86 65,60 60,65 55,60" class="thud-comp-needle-s"/>
          <circle cx="60" cy="60" r="3.2" class="thud-comp-hub"/>
          <circle cx="60" cy="60" r="48" class="thud-dial-ring"/>
        </svg>
        <div class="thud-dial-caption thud-comp-cap">HDG 000°</div>
      </div>
    </div>

    <!-- Zone 5: Bottom 3-Card Translucent Tactical HUD Dock -->
    <div class="thud-dock">
      <!-- Card 1: Mission Status -->
      <div class="thud-card thud-card-status">
        <div class="thud-card-title">
          <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12 2 15 9 22 12 15 15 12 22 9 15 2 12 9 9 12 2"/></svg>
          <span>MISSION STATUS</span>
        </div>
        <div class="thud-status-body">
          <div class="thud-ring-wrap">
            <svg viewBox="0 0 110 110" class="thud-ring-svg">
              <circle cx="55" cy="55" r="44" class="thud-ring-track"/>
              <circle cx="55" cy="55" r="44" class="thud-ring-fill" stroke-dasharray="276.46" stroke-dashoffset="276.46" transform="rotate(-90 55 55)"/>
            </svg>
            <div class="thud-ring-center">
              <div class="thud-ring-pct">0%</div>
              <div class="thud-ring-sub">COMPLETE</div>
            </div>
          </div>
          <div class="thud-kv-list">
            <div class="thud-kv"><span>State</span><strong class="thud-ms-state">PAUSED</strong></div>
            <div class="thud-kv"><span>Phase</span><strong class="thud-ms-phase">SURVEY</strong></div>
            <div class="thud-kv"><span>Next Waypoint</span><strong class="thud-ms-nextwp">WP1</strong></div>
            <div class="thud-kv"><span>Battery</span><strong class="thud-ms-batt">N/A</strong></div>
            <div class="thud-kv"><span>Remaining</span><strong class="thud-ms-rem">0.0 m</strong></div>
          </div>
        </div>
      </div>

      <!-- Card 2: Flight Mode -->
      <div class="thud-card thud-card-mode">
        <div class="thud-card-title">
          <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><polyline points="12 8 16 12 12 16"/><line x1="8" y1="12" x2="16" y2="12"/></svg>
          <span>FLIGHT MODE</span>
        </div>
        <div class="thud-fm-rows">
          <div class="thud-fm-row">
            <span class="thud-fm-lbl">RC Override</span>
            <span class="thud-fm-pill thud-fm-rc"><span class="thud-fm-rc-txt">LOCKED</span><span class="thud-led"></span></span>
          </div>
          <div class="thud-fm-row">
            <span class="thud-fm-lbl">Control Mode</span>
            <span class="thud-fm-pill thud-fm-ctrl"><span class="thud-fm-ctrl-txt">REPLAY</span><span class="thud-led"></span></span>
          </div>
        </div>
        <div class="thud-switches">
          <div class="thud-sw" data-sw="NAV"><span class="thud-sw-lbl">NAV</span><span class="thud-sw-ring"><span class="thud-sw-dot"></span></span></div>
          <div class="thud-sw" data-sw="ALT"><span class="thud-sw-lbl">ALT</span><span class="thud-sw-ring"><span class="thud-sw-dot"></span></span></div>
          <div class="thud-sw" data-sw="SPD"><span class="thud-sw-lbl">SPD</span><span class="thud-sw-ring"><span class="thud-sw-dot"></span></span></div>
          <div class="thud-sw" data-sw="HDG"><span class="thud-sw-lbl">HDG</span><span class="thud-sw-ring"><span class="thud-sw-dot"></span></span></div>
          <div class="thud-sw" data-sw="RTL"><span class="thud-sw-lbl">RTL</span><span class="thud-sw-ring"><span class="thud-sw-dot"></span></span></div>
        </div>
      </div>

      <!-- Card 3: Navigation -->
      <div class="thud-card thud-card-nav">
        <div class="thud-card-title">
          <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12 3 21 20 12 16 3 20 12 3"/></svg>
          <span>NAVIGATION</span>
        </div>
        <div class="thud-nav-kpis">
          <div>
            <div class="thud-nav-lbl">Distance</div>
            <div class="thud-nav-val thud-nav-dist">0.0 m</div>
          </div>
          <div>
            <div class="thud-nav-lbl">Bearing</div>
            <div class="thud-nav-val thud-nav-brg">0°</div>
          </div>
          <div>
            <div class="thud-nav-lbl">Elapsed</div>
            <div class="thud-nav-val thud-nav-eta">00:00</div>
          </div>
        </div>
        <div class="thud-spark-head">
          <span>ALTITUDE PROFILE (AGL)</span>
          <span class="thud-spark-alt">0.0 m</span>
        </div>
        <div class="thud-spark-wrap">
          <svg class="thud-spark-svg" viewBox="0 0 280 56" preserveAspectRatio="none">
            <path class="thud-spark-area" d=""/>
            <path class="thud-spark-line" d=""/>
            <circle class="thud-spark-dot" cx="0" cy="28" r="4"/>
          </svg>
          <div class="thud-spark-labels"></div>
        </div>
      </div>
    </div>
  </div>
</div>
"""

_CSS = """
.thud-root {
  --thud-glass: rgba(15, 18, 22, 0.84);
  --thud-glass-strong: rgba(12, 15, 20, 0.92);
  --thud-border: rgba(255, 255, 255, 0.11);
  --thud-border-hi: rgba(255, 255, 255, 0.22);
  --thud-text: #F1F5F9;
  --thud-muted: #94A3B8;
  --thud-accent: #F97316;
  --thud-accent-soft: rgba(249, 115, 22, 0.22);
  --thud-green: #22C55E;
  --thud-green-soft: rgba(34, 197, 94, 0.20);
  --thud-red: #EF4444;
  --thud-blue: #38BDF8;
  --thud-sw-bg: rgba(255, 255, 255, 0.045);
  --thud-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
  --thud-canvas-bg: #0B1017;
  --thud-vignette-edge: rgba(7, 10, 15, 0.62);
  --thud-hor-sky: rgba(30, 58, 95, 0.65);
  --thud-hor-gnd: rgba(120, 53, 15, 0.62);
  position: relative;
  width: 100%;
  font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: var(--thud-text);
  font-variant-numeric: tabular-nums;
  user-select: none;
}

.thud-root[data-theme="light"] {
  --thud-glass: #FFFFFF;
  --thud-glass-strong: #F8FAFC;
  --thud-border: #CBD5E1;
  --thud-border-hi: #94A3B8;
  --thud-text: #172B45;
  --thud-muted: #475569;
  --thud-accent: #D97706;
  --thud-accent-soft: #FEF3C7;
  --thud-green: #16A34A;
  --thud-green-soft: #DCFCE7;
  --thud-red: #DC2626;
  --thud-blue: #2563EB;
  --thud-sw-bg: #F1F5F9;
  --thud-shadow: 0 2px 10px rgba(15, 23, 42, 0.10);
  --thud-canvas-bg: #DCE6F2;
  --thud-vignette-edge: transparent;
  --thud-hor-sky: rgba(59, 130, 246, 0.35);
  --thud-hor-gnd: rgba(180, 83, 9, 0.32);
}

.thud-root[data-theme="light"] .thud-pill-group,
.thud-root[data-theme="light"] .thud-scale-box,
.thud-root[data-theme="light"] .thud-mode-badge,
.thud-root[data-theme="light"] .thud-icon-btn,
.thud-root[data-theme="light"] .thud-callout,
.thud-root[data-theme="light"] .thud-dial-box,
.thud-root[data-theme="light"] .thud-rail-wrap,
.thud-root[data-theme="light"] .thud-card {
  backdrop-filter: none;
  -webkit-backdrop-filter: none;
}

.thud-root[data-theme="light"] .thud-vignette {
  display: none;
}

.thud-viewport {
  position: relative;
  width: 100%;
  height: 760px;
  border-radius: 12px;
  overflow: hidden;
  background: var(--thud-canvas-bg);
  border: 1px solid var(--thud-border-hi);
  box-shadow: var(--thud-shadow);
}
.thud-viewport:fullscreen {
  border-radius: 0;
  height: 100vh !important;
}

.thud-map-host,
.thud-fallback-canvas {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  z-index: 1;
}

.thud-vignette {
  position: absolute;
  inset: 0;
  z-index: 2;
  pointer-events: none;
  background: radial-gradient(ellipse at 50% 42%, transparent 48%, var(--thud-vignette-edge) 100%);
}

.thud-loading {
  position: absolute;
  inset: 0;
  z-index: 25;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 10px;
  background: rgba(11, 16, 23, 0.78);
  color: #F1F5F9;
  font-size: 13px;
  font-weight: 600;
  letter-spacing: 0.02em;
  transition: opacity 0.25s ease;
}
.thud-loading.thud-hidden { opacity: 0; pointer-events: none; }
.thud-spinner {
  width: 28px;
  height: 28px;
  border-radius: 50%;
  border: 3px solid rgba(255, 255, 255, 0.2);
  border-top-color: #F97316;
  animation: thudSpin 0.8s linear infinite;
}
@keyframes thudSpin { to { transform: rotate(360deg); } }

/* Shared Glassmorphic Surface */
.thud-seg-group,
.thud-scale-box,
.thud-mode-pill,
.thud-offline-pill,
.thud-icon-btn,
.thud-uav-card,
.thud-card,
.thud-hover-tip {
  background: var(--thud-glass);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--thud-border);
  box-shadow: var(--thud-shadow);
  color: var(--thud-text);
}

/* Zone 1: Top-Left Control Bar */
.thud-top-left {
  position: absolute;
  top: 14px;
  left: 14px;
  z-index: 10;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  max-width: calc(100% - 86px);
}
.thud-seg-group {
  display: inline-flex;
  padding: 3px;
  border-radius: 8px;
  gap: 2px;
}
.thud-seg-btn {
  appearance: none;
  border: 1px solid transparent;
  background: transparent;
  color: var(--thud-muted);
  font-family: inherit;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.04em;
  padding: 7px 12px;
  min-height: 34px;
  border-radius: 6px;
  cursor: pointer;
  transition: all 0.15s ease;
}
.thud-seg-btn:hover { color: var(--thud-text); background: var(--thud-sw-bg); }
.thud-seg-btn.thud-active {
  background: var(--thud-accent-soft);
  border-color: var(--thud-accent);
  color: var(--thud-accent);
}
.thud-scale-box {
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 4px;
  padding: 6px 12px;
  min-height: 40px;
  border-radius: 8px;
  min-width: 96px;
}
.thud-scale-label {
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px;
  font-weight: 600;
  color: var(--thud-text);
  line-height: 1;
}
.thud-scale-bar {
  position: relative;
  height: 5px;
  width: 72px;
  border-bottom: 1.5px solid var(--thud-muted);
  border-left: 1.5px solid var(--thud-muted);
  border-right: 1.5px solid var(--thud-muted);
}
.thud-mode-pill,
.thud-offline-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 0 12px;
  min-height: 40px;
  border-radius: 8px;
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.06em;
}
.thud-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--thud-green);
  box-shadow: 0 0 8px var(--thud-green);
}
.thud-mode-pill[data-tone="orange"] .thud-dot { background: var(--thud-accent); box-shadow: 0 0 8px var(--thud-accent); }
.thud-mode-pill[data-tone="blue"] .thud-dot { background: var(--thud-blue); box-shadow: 0 0 8px var(--thud-blue); }
.thud-mode-pill[data-tone="gray"] .thud-dot { background: var(--thud-muted); box-shadow: none; }
.thud-offline-pill {
  border-color: var(--thud-accent);
  color: var(--thud-accent);
}

/* Zone 2: Top-Right Utility Stack */
.thud-top-right {
  position: absolute;
  top: 14px;
  right: 14px;
  z-index: 10;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.thud-icon-btn {
  appearance: none;
  width: 42px;
  height: 42px;
  border-radius: 9px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: transform 0.12s ease, border-color 0.15s ease, color 0.15s ease;
}
.thud-icon-btn:hover {
  border-color: var(--thud-accent);
  color: var(--thud-accent);
  transform: translateY(-1px);
}
.thud-icon-btn.thud-btn-playing {
  border-color: var(--thud-accent);
  background: var(--thud-accent-soft);
  color: var(--thud-accent);
}

/* Hover Tooltip */
.thud-hover-tip {
  position: absolute;
  z-index: 16;
  pointer-events: none;
  padding: 6px 10px;
  border-radius: 8px;
  font-size: 12px;
  line-height: 1.35;
  white-space: nowrap;
}

/* Zone 3: Floating UAV Callout Card */
.thud-uav-card {
  position: absolute;
  top: 76px;
  left: 34%;
  z-index: 9;
  width: 214px;
  padding: 12px 14px;
  border-radius: 10px;
  pointer-events: auto;
  transition: left 0.14s linear, top 0.14s linear;
}
.thud-uav-head {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 6px;
  padding-bottom: 9px;
  margin-bottom: 9px;
  border-bottom: 1px solid var(--thud-border);
}
.thud-uav-id {
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 15px;
  font-weight: 700;
  letter-spacing: 0.04em;
}
.thud-uav-status {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 8px;
  border-radius: 5px;
  background: var(--thud-sw-bg);
  border: 1px solid var(--thud-border);
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: var(--thud-text);
}
.thud-uav-sdot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--thud-accent);
  box-shadow: 0 0 8px var(--thud-accent);
}
.thud-uav-rows {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.thud-uav-row {
  display: flex;
  align-items: center;
  gap: 9px;
}
.thud-row-ic { color: var(--thud-muted); flex-shrink: 0; }
.thud-uav-lbl { font-size: 10.5px; color: var(--thud-muted); line-height: 1.1; }
.thud-uav-val {
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px;
  font-weight: 600;
  line-height: 1.25;
}
.thud-uav-link[data-state="ok"] { color: var(--thud-green); }
.thud-uav-link[data-state="warn"] { color: var(--thud-accent); }
.thud-uav-link[data-state="off"] { color: var(--thud-muted); }

/* Zone 4: Instruments Row */
.thud-instruments {
  position: absolute;
  left: 16px;
  right: 16px;
  bottom: 196px;
  z-index: 10;
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 14px;
  pointer-events: none;
}
.thud-dial-wrap {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 4px;
  pointer-events: auto;
}
.thud-horizon-svg,
.thud-compass-svg {
  width: 106px;
  height: 106px;
  filter: drop-shadow(0 6px 16px rgba(0, 0, 0, 0.45));
}
.thud-dial-bg {
  fill: var(--thud-glass-strong);
  stroke: var(--thud-border-hi);
  stroke-width: 1.2;
}
.thud-dial-ring {
  fill: none;
  stroke: var(--thud-border-hi);
  stroke-width: 1.6;
}
.thud-hor-sky { fill: var(--thud-hor-sky); }
.thud-hor-gnd { fill: var(--thud-hor-gnd); }
.thud-hor-line { stroke: var(--thud-accent); stroke-width: 1.8; }
.thud-hor-tick { stroke: rgba(241, 245, 249, 0.72); stroke-width: 1.1; }
.thud-root[data-theme="light"] .thud-hor-tick { stroke: rgba(23, 43, 69, 0.7); }
.thud-hor-num {
  fill: var(--thud-muted);
  font-size: 7.5px;
  font-family: "JetBrains Mono", monospace;
  font-weight: 600;
}
.thud-hor-reticle { stroke: var(--thud-accent); stroke-width: 2; stroke-linecap: round; }
.thud-hor-dot,
.thud-hor-ptr { fill: var(--thud-accent); }
.thud-comp-ticks {
  fill: none;
  stroke: var(--thud-muted);
  stroke-width: 4;
  stroke-dasharray: 1.4 6.62;
  opacity: 0.75;
}
.thud-comp-card {
  fill: var(--thud-muted);
  font-size: 11px;
  font-weight: 700;
  font-family: "JetBrains Mono", monospace;
}
.thud-comp-n { fill: var(--thud-accent); }
.thud-comp-needle-n { fill: var(--thud-accent); }
.thud-comp-needle-s { fill: var(--thud-muted); opacity: 0.55; }
.thud-comp-hub { fill: var(--thud-text); }
.thud-dial-caption {
  padding: 2px 8px;
  border-radius: 5px;
  background: var(--thud-glass);
  border: 1px solid var(--thud-border);
  font-family: "JetBrains Mono", ui-monospace, monospace;
  font-size: 10px;
  font-weight: 700;
  color: var(--thud-text);
  letter-spacing: 0.04em;
  white-space: nowrap;
}

/* Waypoint Progress Rail */
.thud-rail-wrap {
  flex: 1;
  max-width: 580px;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 8px 14px;
  border-radius: 10px;
  background: var(--thud-glass);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid var(--thud-border);
  box-shadow: var(--thud-shadow);
  pointer-events: auto;
  margin-bottom: 10px;
}
.thud-rail-bracket {
  width: 6px;
  height: 24px;
  border-top: 1.5px solid var(--thud-muted);
  border-bottom: 1.5px solid var(--thud-muted);
  opacity: 0.65;
  flex-shrink: 0;
}
.thud-rail-l { border-left: 1.5px solid var(--thud-muted); margin-right: 10px; }
.thud-rail-r { border-right: 1.5px solid var(--thud-muted); margin-left: 10px; }
.thud-rail-track {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: space-between;
  position: relative;
}
.thud-rail-node {
  appearance: none;
  border: none;
  background: transparent;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 5px;
  cursor: pointer;
  padding: 2px 4px;
  position: relative;
  z-index: 2;
  color: var(--thud-muted);
  font-family: "JetBrains Mono", ui-monospace, monospace;
  font-size: 10px;
  font-weight: 700;
  transition: transform 0.14s ease, color 0.14s ease;
}
.thud-rail-node:hover { transform: translateY(-2px); color: var(--thud-text); }
.thud-rail-circle {
  width: 14px;
  height: 14px;
  border-radius: 50%;
  border: 2px solid var(--thud-muted);
  background: var(--thud-canvas-bg);
  display: flex;
  align-items: center;
  justify-content: center;
}
.thud-rail-circle::after {
  content: "";
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: var(--thud-muted);
}
.thud-rail-node[data-state="done"] { color: var(--thud-green); }
.thud-rail-node[data-state="done"] .thud-rail-circle {
  border-color: var(--thud-green);
  box-shadow: 0 0 8px var(--thud-green-soft);
}
.thud-rail-node[data-state="done"] .thud-rail-circle::after { background: var(--thud-green); }
.thud-rail-node[data-state="active"] { color: var(--thud-accent); }
.thud-rail-node[data-state="active"] .thud-rail-circle {
  width: 18px;
  height: 18px;
  border-color: var(--thud-accent);
  box-shadow: 0 0 0 4px var(--thud-accent-soft), 0 0 12px var(--thud-accent);
}
.thud-rail-node[data-state="active"] .thud-rail-circle::after {
  width: 7px;
  height: 7px;
  background: var(--thud-accent);
}
.thud-rail-seg {
  flex: 1;
  height: 2px;
  margin-bottom: 16px;
  border-top: 2px dashed var(--thud-border-hi);
  z-index: 1;
}
.thud-rail-seg.thud-seg-done {
  border-top-style: solid;
  border-top-color: var(--thud-green);
}

/* Zone 5: Bottom 3-Card Translucent Dock */
.thud-dock {
  position: absolute;
  left: 14px;
  right: 14px;
  bottom: 14px;
  z-index: 11;
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
}
.thud-card {
  border-radius: 11px;
  padding: 13px 15px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  min-height: 168px;
}
.thud-card-title {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: var(--thud-muted);
  margin-bottom: 10px;
}
.thud-card-title svg { color: var(--thud-accent); }

/* Card 1: Status Ring + KV */
.thud-status-body {
  display: flex;
  align-items: center;
  gap: 14px;
  flex: 1;
}
.thud-ring-wrap {
  position: relative;
  width: 96px;
  height: 96px;
  flex-shrink: 0;
}
.thud-ring-svg { width: 100%; height: 100%; }
.thud-ring-track { fill: none; stroke: var(--thud-sw-bg); stroke-width: 8; }
.thud-ring-fill {
  fill: none;
  stroke: var(--thud-accent);
  stroke-width: 8;
  stroke-linecap: round;
  transition: stroke-dashoffset 0.35s ease;
  filter: drop-shadow(0 0 6px var(--thud-accent-soft));
}
.thud-ring-center {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
}
.thud-ring-pct {
  font-family: "JetBrains Mono", ui-monospace, monospace;
  font-size: 20px;
  font-weight: 700;
  line-height: 1;
}
.thud-ring-sub {
  font-size: 8.5px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: var(--thud-muted);
  margin-top: 3px;
}
.thud-kv-list {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 5px;
  min-width: 0;
}
.thud-kv {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 11.5px;
  line-height: 1.2;
}
.thud-kv span { color: var(--thud-muted); white-space: nowrap; }
.thud-kv strong {
  font-family: "JetBrains Mono", ui-monospace, monospace;
  font-size: 11.5px;
  font-weight: 600;
  text-align: right;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

/* Card 2: Flight Mode */
.thud-fm-rows {
  display: flex;
  flex-direction: column;
  gap: 7px;
  margin-bottom: 10px;
}
.thud-fm-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 12px;
}
.thud-fm-lbl { color: var(--thud-muted); }
.thud-fm-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 3px 9px;
  border-radius: 6px;
  border: 1px solid var(--thud-border-hi);
  background: var(--thud-sw-bg);
  font-family: "JetBrains Mono", ui-monospace, monospace;
  font-size: 11px;
  font-weight: 700;
}
.thud-fm-pill[data-active="true"] {
  border-color: var(--thud-green);
  color: var(--thud-green);
  background: var(--thud-green-soft);
}
.thud-led {
  width: 7px;
  height: 7px;
  border-radius: 2px;
  background: var(--thud-muted);
}
.thud-fm-pill[data-active="true"] .thud-led {
  background: var(--thud-green);
  box-shadow: 0 0 6px var(--thud-green);
}
.thud-switches {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 6px;
}
.thud-sw {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 7px;
  padding: 8px 4px;
  border-radius: 8px;
  background: var(--thud-sw-bg);
  border: 1px solid var(--thud-border);
  cursor: default;
}
.thud-sw-lbl {
  font-family: "JetBrains Mono", ui-monospace, monospace;
  font-size: 10.5px;
  font-weight: 700;
  color: var(--thud-muted);
}
.thud-sw-ring {
  width: 16px;
  height: 16px;
  border-radius: 50%;
  border: 1.8px solid var(--thud-muted);
  display: flex;
  align-items: center;
  justify-content: center;
  opacity: 0.65;
}
.thud-sw-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--thud-muted);
}
.thud-sw[data-lit="true"] {
  border-color: rgba(34, 197, 94, 0.45);
}
.thud-sw[data-lit="true"] .thud-sw-lbl { color: var(--thud-text); }
.thud-sw[data-lit="true"] .thud-sw-ring {
  opacity: 1;
  border-color: var(--thud-green);
  box-shadow: 0 0 8px var(--thud-green-soft);
}
.thud-sw[data-lit="true"] .thud-sw-dot {
  background: var(--thud-green);
  box-shadow: 0 0 6px var(--thud-green);
}

/* Card 3: Navigation & Altitude Sparkline */
.thud-nav-kpis {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
  margin-bottom: 10px;
}
.thud-nav-lbl { font-size: 10.5px; color: var(--thud-muted); margin-bottom: 2px; }
.thud-nav-val {
  font-family: "JetBrains Mono", ui-monospace, monospace;
  font-size: 14px;
  font-weight: 700;
  white-space: nowrap;
}
.thud-spark-head {
  display: flex;
  justify-content: space-between;
  font-size: 9.5px;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: var(--thud-muted);
  margin-bottom: 3px;
}
.thud-spark-alt {
  font-family: "JetBrains Mono", ui-monospace, monospace;
  color: var(--thud-accent);
}
.thud-spark-wrap { display: flex; flex-direction: column; gap: 3px; }
.thud-spark-svg { width: 100%; height: 48px; overflow: visible; }
.thud-spark-area { fill: var(--thud-accent-soft); }
.thud-spark-line { fill: none; stroke: var(--thud-accent); stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.thud-spark-dot { fill: var(--thud-accent); stroke: #FFFFFF; stroke-width: 1.5; }
.thud-spark-labels {
  display: flex;
  justify-content: space-between;
  font-family: "JetBrains Mono", ui-monospace, monospace;
  font-size: 9px;
  color: var(--thud-muted);
}

/* 3D MapLibre Waypoint Beacons */
.thud-wp-beacon {
  display: flex;
  flex-direction: column;
  align-items: center;
  cursor: pointer;
  transform: translateY(-50%);
}
.thud-wp-tag {
  padding: 2px 7px;
  border-radius: 5px;
  font-family: "JetBrains Mono", ui-monospace, monospace;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.05em;
  background: rgba(15, 18, 22, 0.88);
  color: #E2E8F0;
  border: 1px solid rgba(255, 255, 255, 0.16);
  margin-bottom: 4px;
  white-space: nowrap;
  box-shadow: 0 3px 10px rgba(0, 0, 0, 0.45);
}
.thud-wp-ring {
  width: 22px;
  height: 11px;
  border-radius: 50%;
  border: 2px solid #94A3B8;
  background: rgba(148, 163, 184, 0.18);
  display: flex;
  align-items: center;
  justify-content: center;
}
.thud-wp-ring::after {
  content: "";
  width: 6px;
  height: 3px;
  border-radius: 50%;
  background: #E2E8F0;
}
.thud-wp-beacon[data-state="done"] .thud-wp-tag { color: #86EFAC; border-color: rgba(34, 197, 94, 0.55); }
.thud-wp-beacon[data-state="done"] .thud-wp-ring { border-color: #22C55E; background: rgba(34, 197, 94, 0.25); box-shadow: 0 0 10px rgba(34, 197, 94, 0.55); }
.thud-wp-beacon[data-state="done"] .thud-wp-ring::after { background: #22C55E; }
.thud-wp-beacon[data-state="active"] .thud-wp-tag { color: #FDBA74; border-color: rgba(249, 115, 22, 0.85); }
.thud-wp-beacon[data-state="active"] .thud-wp-ring {
  width: 26px;
  height: 13px;
  border-color: #F97316;
  background: rgba(249, 115, 22, 0.30);
  box-shadow: 0 0 14px rgba(249, 115, 22, 0.85);
}
.thud-wp-beacon[data-state="active"] .thud-wp-ring::after { background: #F97316; }

/* Hide MapLibre attribution clutter cleanly while keeping legal compact attribution */
.thud-root .maplibregl-ctrl-attrib {
  font-size: 9px !important;
  opacity: 0.55;
  background: transparent !important;
  color: var(--thud-muted) !important;
}
.thud-root .maplibregl-ctrl-bottom-right { bottom: 184px; right: 12px; }

/* Responsive adjustments for landscape tablets (<= 1120px) */
@media (max-width: 1120px) {
  .thud-horizon-svg, .thud-compass-svg { width: 88px; height: 88px; }
  .thud-instruments { bottom: 188px; }
  .thud-card { padding: 10px 11px; min-height: 158px; }
  .thud-ring-wrap { width: 78px; height: 78px; }
  .thud-ring-pct { font-size: 16px; }
  .thud-nav-val { font-size: 12.5px; }
  .thud-uav-row-targets { display: none; }
}
"""

_JS = r"""
const INSTANCES = new WeakMap();
const MAPLIBRE_VER = "5.2.0";
const THREE_VER = "0.170.0";

function loadCssOnce(id, urls) {
  return new Promise((resolve) => {
    if (document.getElementById(id)) { resolve(true); return; }
    let idx = 0;
    const tryNext = () => {
      if (idx >= urls.length) { resolve(false); return; }
      const link = document.createElement("link");
      link.id = id;
      link.rel = "stylesheet";
      link.href = urls[idx++];
      link.onload = () => resolve(true);
      link.onerror = () => { link.remove(); tryNext(); };
      document.head.appendChild(link);
    };
    tryNext();
  });
}

function loadScriptOnce(id, urls, checkFn) {
  return new Promise((resolve) => {
    if (checkFn()) { resolve(true); return; }
    let idx = 0;
    const tryNext = () => {
      if (idx >= urls.length) { resolve(false); return; }
      const old = document.getElementById(id);
      if (old) old.remove();
      const s = document.createElement("script");
      s.id = id;
      s.src = urls[idx++];
      s.async = true;
      s.onload = () => resolve(Boolean(checkFn()));
      s.onerror = () => { s.remove(); tryNext(); };
      document.head.appendChild(s);
    };
    tryNext();
  });
}

async function loadThreeEsm() {
  const urls = [
    `https://unpkg.com/three@${THREE_VER}/build/three.module.js`,
    `https://cdn.jsdelivr.net/npm/three@${THREE_VER}/build/three.module.js`,
  ];
  for (const u of urls) {
    try {
      const mod = await import(/* @vite-ignore */ u);
      if (mod && mod.Scene && mod.WebGLRenderer) return mod;
    } catch (_e) {
      // try fallback CDN
    }
  }
  return null;
}

function hasWebGL() {
  try {
    const c = document.createElement("canvas");
    return Boolean(c.getContext("webgl2") || c.getContext("webgl") || c.getContext("experimental-webgl"));
  } catch (_e) {
    return false;
  }
}

function loadEngines() {
  if (window.__SF_TACTICAL_HUD_ENGINES__) return window.__SF_TACTICAL_HUD_ENGINES__;
  const p = (async () => {
    if (!hasWebGL()) return { maplibregl: null, THREE: null, reason: "no_webgl" };
    const timeout = new Promise((res) => setTimeout(() => res("timeout"), 9500));
    const mlPromise = (async () => {
      await loadCssOnce("sf-maplibre-css", [
        `https://unpkg.com/maplibre-gl@${MAPLIBRE_VER}/dist/maplibre-gl.css`,
        `https://cdn.jsdelivr.net/npm/maplibre-gl@${MAPLIBRE_VER}/dist/maplibre-gl.css`,
      ]);
      const ok = await loadScriptOnce(
        "sf-maplibre-js",
        [
          `https://unpkg.com/maplibre-gl@${MAPLIBRE_VER}/dist/maplibre-gl.js`,
          `https://cdn.jsdelivr.net/npm/maplibre-gl@${MAPLIBRE_VER}/dist/maplibre-gl.js`,
        ],
        () => Boolean(window.maplibregl && window.maplibregl.Map)
      );
      return ok ? window.maplibregl : null;
    })();
    const threePromise = loadThreeEsm();
    const res = await Promise.race([Promise.all([mlPromise, threePromise]), timeout]);
    if (res === "timeout" || !Array.isArray(res)) {
      return { maplibregl: window.maplibregl || null, THREE: null, reason: "timeout" };
    }
    return { maplibregl: res[0], THREE: res[1], reason: res[0] ? "ok" : "cdn_failed" };
  })();
  window.__SF_TACTICAL_HUD_ENGINES__ = p;
  return p;
}

function condColor(cond) {
  const c = String(cond || "").toLowerCase();
  if (c.includes("damag")) return "#EF4444";
  if (c.includes("dirt") || c.includes("soil")) return "#F59E0B";
  return "#22C55E";
}

function buildGeoJsonLine(coords) {
  if (!Array.isArray(coords) || coords.length < 2) {
    return { type: "FeatureCollection", features: [] };
  }
  return {
    type: "FeatureCollection",
    features: [{ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: coords } }],
  };
}

function buildGeoJsonPolygon(ring) {
  if (!Array.isArray(ring) || ring.length < 3) {
    return { type: "FeatureCollection", features: [] };
  }
  const closed = ring.slice();
  const a = closed[0], b = closed[closed.length - 1];
  if (a[0] !== b[0] || a[1] !== b[1]) closed.push(a);
  return {
    type: "FeatureCollection",
    features: [{ type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [closed] } }],
  };
}

function buildGeoJsonMultiPolygons(rings) {
  const features = [];
  if (Array.isArray(rings)) {
    for (const r of rings) {
      if (!Array.isArray(r) || r.length < 3) continue;
      const closed = r.slice();
      const a = closed[0], b = closed[closed.length - 1];
      if (a[0] !== b[0] || a[1] !== b[1]) closed.push(a);
      features.push({ type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [closed] } });
    }
  }
  return { type: "FeatureCollection", features };
}

function buildTargetsGeoJson(targets, selectedId) {
  const polyFeatures = [];
  const ptFeatures = [];
  if (Array.isArray(targets)) {
    for (const t of targets) {
      const col = condColor(t.condition);
      const isSel = selectedId != null && String(t.catalog_id) === String(selectedId);
      const props = {
        catalog_id: t.catalog_id,
        condition: t.condition || "Normal",
        class_name: t.class_name || "",
        confidence: t.confidence != null ? Math.round(t.confidence * 100) + "%" : "N/A",
        color: col,
        selected: isSel ? 1 : 0,
      };
      ptFeatures.push({
        type: "Feature",
        properties: props,
        geometry: { type: "Point", coordinates: [Number(t.lon), Number(t.lat)] },
      });
      if (Array.isArray(t.polygon_lonlat) && t.polygon_lonlat.length >= 3) {
        const ring = t.polygon_lonlat.slice();
        const f = ring[0], l = ring[ring.length - 1];
        if (f[0] !== l[0] || f[1] !== l[1]) ring.push(f);
        polyFeatures.push({
          type: "Feature",
          properties: props,
          geometry: { type: "Polygon", coordinates: [ring] },
        });
      }
    }
  }
  return {
    polys: { type: "FeatureCollection", features: polyFeatures },
    points: { type: "FeatureCollection", features: ptFeatures },
  };
}

function buildThreeUavLayer(maplibregl, THREE, getDroneState) {
  let camera, scene, renderer, uavGroup, dropLineGroup, wedgeGroup, beaconMat;

  return {
    id: "thud-uav-3d-layer",
    type: "custom",
    renderingMode: "3d",

    onAdd(map, gl) {
      camera = new THREE.Camera();
      scene = new THREE.Scene();

      const amb = new THREE.AmbientLight(0xffffff, 0.85);
      scene.add(amb);
      const dir1 = new THREE.DirectionalLight(0xfff4e6, 0.95);
      dir1.position.set(30, 80, 40);
      scene.add(dir1);
      const dir2 = new THREE.DirectionalLight(0x93c5fd, 0.45);
      dir2.position.set(-40, 30, -30);
      scene.add(dir2);

      // 1. Procedural Sleek Fixed-Wing / Inspection UAV Mesh (local -Z = forward, +Y = up)
      uavGroup = new THREE.Group();
      const bodyMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, metalness: 0.45, roughness: 0.35 });
      const darkMat = new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.5, roughness: 0.4 });
      beaconMat = new THREE.MeshBasicMaterial({ color: 0xf97316 });

      // Fuselage
      const fuse = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.42, 3.6, 10), bodyMat);
      fuse.rotation.x = Math.PI / 2;
      uavGroup.add(fuse);

      // Nose cone pointing -Z
      const nose = new THREE.Mesh(new THREE.ConeGeometry(0.28, 1.0, 10), darkMat);
      nose.rotation.x = -Math.PI / 2;
      nose.position.set(0, 0, -2.3);
      uavGroup.add(nose);

      // Swept main wings
      const wing = new THREE.Mesh(new THREE.BoxGeometry(6.4, 0.10, 0.92), bodyMat);
      wing.position.set(0, 0.05, -0.15);
      uavGroup.add(wing);

      // Wingtip accent pods
      const podGeo = new THREE.BoxGeometry(0.18, 0.22, 0.72);
      const podL = new THREE.Mesh(podGeo, new THREE.MeshBasicMaterial({ color: 0xef4444 }));
      podL.position.set(-3.2, 0.08, -0.15);
      uavGroup.add(podL);
      const podR = new THREE.Mesh(podGeo, new THREE.MeshBasicMaterial({ color: 0x22c55e }));
      podR.position.set(3.2, 0.08, -0.15);
      uavGroup.add(podR);

      // V-tail stabilizers
      const tailL = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.08, 0.55), darkMat);
      tailL.position.set(-0.6, 0.42, 1.65);
      tailL.rotation.z = 0.55;
      uavGroup.add(tailL);
      const tailR = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.08, 0.55), darkMat);
      tailR.position.set(0.6, 0.42, 1.65);
      tailR.rotation.z = -0.55;
      uavGroup.add(tailR);

      // Gimbal camera pod + top amber nav beacon
      const gimbal = new THREE.Mesh(new THREE.SphereGeometry(0.26, 10, 10), darkMat);
      gimbal.position.set(0, -0.35, -1.0);
      uavGroup.add(gimbal);
      const beacon = new THREE.Mesh(new THREE.SphereGeometry(0.22, 10, 10), beaconMat);
      beacon.position.set(0, 0.42, 0.0);
      uavGroup.add(beacon);

      scene.add(uavGroup);

      // 2. Vertical Dashed Drop-Line (10 glowing segments scaled by altitude)
      dropLineGroup = new THREE.Group();
      const dashMat = new THREE.MeshBasicMaterial({ color: 0xf97316, transparent: true, opacity: 0.78 });
      const dashGeo = new THREE.CylinderGeometry(0.08, 0.08, 0.055, 6);
      for (let i = 0; i < 12; i++) {
        const seg = new THREE.Mesh(dashGeo, dashMat);
        seg.position.y = (i + 0.5) / 12;
        dropLineGroup.add(seg);
      }
      scene.add(dropLineGroup);

      // 3. Ground Solar-Orange Sensor Footprint Wedge (unit radius = 1, scaled by alt)
      wedgeGroup = new THREE.Group();
      const sweepRad = (255 * Math.PI) / 180;
      const startAngle = -Math.PI / 2 - sweepRad / 2;
      const wedgeGeo = new THREE.CircleGeometry(1.0, 48, startAngle, sweepRad);
      const wedgeMat = new THREE.MeshBasicMaterial({
        color: 0xf97316,
        transparent: true,
        opacity: 0.38,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const wedgeMesh = new THREE.Mesh(wedgeGeo, wedgeMat);
      wedgeMesh.rotation.x = -Math.PI / 2;
      wedgeMesh.position.y = 0.25;
      wedgeGroup.add(wedgeMesh);

      // Crisp outer arc rim
      const arcPts = [];
      for (let i = 0; i <= 48; i++) {
        const a = startAngle + (sweepRad * i) / 48;
        arcPts.push(new THREE.Vector3(Math.cos(a), 0.30, -Math.sin(a)));
      }
      const arcGeo = new THREE.BufferGeometry().setFromPoints(arcPts);
      const arcLine = new THREE.Line(
        arcGeo,
        new THREE.LineBasicMaterial({ color: 0xfb923c, transparent: true, opacity: 0.88 })
      );
      wedgeGroup.add(arcLine);

      // Outer subtle full radar ring (1.28x radius)
      const ringGeo = new THREE.RingGeometry(1.24, 1.28, 64);
      const ringMesh = new THREE.Mesh(
        ringGeo,
        new THREE.MeshBasicMaterial({
          color: 0xf97316,
          transparent: true,
          opacity: 0.42,
          side: THREE.DoubleSide,
          depthWrite: false,
        })
      );
      ringMesh.rotation.x = -Math.PI / 2;
      ringMesh.position.y = 0.20;
      wedgeGroup.add(ringMesh);

      // Center ground contact glow disc
      const hubMesh = new THREE.Mesh(
        new THREE.CircleGeometry(0.11, 20),
        new THREE.MeshBasicMaterial({ color: 0xf97316, transparent: true, opacity: 0.92, side: THREE.DoubleSide, depthWrite: false })
      );
      hubMesh.rotation.x = -Math.PI / 2;
      hubMesh.position.y = 0.32;
      wedgeGroup.add(hubMesh);

      scene.add(wedgeGroup);

      renderer = new THREE.WebGLRenderer({ canvas: map.getCanvas(), context: gl, antialias: true });
      renderer.autoClear = false;
    },

    render(gl, args) {
      const d = getDroneState();
      if (!d || !Number.isFinite(d.lat) || !Number.isFinite(d.lon)) return;

      const projectionMatrix =
        args && args.defaultProjectionData && args.defaultProjectionData.mainMatrix
          ? args.defaultProjectionData.mainMatrix
          : args;
      if (!projectionMatrix) return;

      const groundElev = (this._map && this._map.queryTerrainElevation && this._map.queryTerrainElevation([d.lon, d.lat])) || 0;
      const altAgl = Math.max(5.0, Number(d.alt || 25.0));
      const mc = maplibregl.MercatorCoordinate.fromLngLat([d.lon, d.lat], groundElev);
      const scale = mc.meterInMercatorCoordinateUnits();

      const yawRad = (Number(d.yaw || 0) * Math.PI) / 180;
      const rollRad = (Number(d.roll || 0) * Math.PI) / 180;

      // Position UAV at altAgl above ground; orient by yaw (-yawRad around +Y in Three.js Y-up)
      uavGroup.position.set(0, altAgl, 0);
      uavGroup.rotation.set(0, -yawRad, rollRad);

      // Vertical drop-line from ground (0) to UAV (altAgl)
      dropLineGroup.scale.set(1, altAgl, 1);

      // Ground sensor footprint wedge scaled by altitude (clamped to crisp tactical proportions)
      const wedgeRadius = Math.max(8.5, Math.min(26.0, altAgl * 0.58));
      wedgeGroup.scale.set(wedgeRadius, 1, wedgeRadius);
      wedgeGroup.rotation.set(0, -yawRad, 0);

      // Local Three.js (X=East, Y=Up, Z=South) -> MapLibre Mercator (X=East, Y=South, Z=Up)
      const rotX = new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(1, 0, 0), Math.PI / 2);
      const m = new THREE.Matrix4().fromArray(projectionMatrix);
      const l = new THREE.Matrix4()
        .makeTranslation(mc.x, mc.y, mc.z)
        .scale(new THREE.Vector3(scale, -scale, scale))
        .multiply(rotX);

      camera.projectionMatrix = m.multiply(l);
      renderer.resetState();
      renderer.render(scene, camera);
    },

    onRemove() {
      if (renderer) {
        renderer.dispose();
        renderer = null;
      }
    },
  };
}

function createFallbackRenderer(canvas, rootEl, getState, onTargetClick) {
  const ctx = canvas.getContext("2d");
  let panX = 0, panY = 0, zoomMul = 1.0;
  let dragging = false, lastX = 0, lastY = 0;
  let screenTargets = [];

  function projectAll(st) {
    const pts = [];
    if (st.drone) pts.push([st.drone.lon, st.drone.lat]);
    for (const p of st.completed_path || []) pts.push(p);
    for (const p of st.remaining_path || []) pts.push(p);
    for (const p of st.aoi || []) pts.push(p);
    for (const t of st.targets || []) pts.push([t.lon, t.lat]);
    if (!pts.length) return null;
    let minLon = Infinity, maxLon = -Infinity, minLat = Infinity, maxLat = -Infinity;
    for (const [lo, la] of pts) {
      if (!Number.isFinite(lo) || !Number.isFinite(la)) continue;
      if (lo < minLon) minLon = lo;
      if (lo > maxLon) maxLon = lo;
      if (la < minLat) minLat = la;
      if (la > maxLat) maxLat = la;
    }
    const padLon = Math.max(0.00025, (maxLon - minLon) * 0.25);
    const padLat = Math.max(0.00025, (maxLat - minLat) * 0.25);
    return { minLon: minLon - padLon, maxLon: maxLon + padLon, minLat: minLat - padLat, maxLat: maxLat + padLat };
  }

  function toScreen(lon, lat, bbox, w, h, is3d) {
    const cx = w * 0.5 + panX;
    const cy = h * 0.43 + panY;
    const nx = ((lon - bbox.minLon) / Math.max(1e-9, bbox.maxLon - bbox.minLon) - 0.5);
    const ny = (0.5 - (lat - bbox.minLat) / Math.max(1e-9, bbox.maxLat - bbox.minLat));
    const span = Math.min(w * 0.68, h * 0.52) * zoomMul;
    let sx = cx + nx * span;
    let sy = cy + ny * span;
    if (is3d) {
      // Subtle isometric perspective tilt
      const dy = sy - cy;
      sy = cy + dy * 0.62;
      sx = cx + (sx - cx) * (1 + dy / (h * 2.2));
    }
    return [sx, sy];
  }

  function draw() {
    const st = getState();
    if (!st) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(320, Math.round(rect.width));
    const h = Math.max(320, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.save();
    ctx.scale(dpr, dpr);

    const isLight = st.theme === "light";
    // Background terrain gradient
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    if (isLight) {
      grad.addColorStop(0, "#CBD5E1");
      grad.addColorStop(1, "#E2E8F0");
    } else {
      grad.addColorStop(0, "#101720");
      grad.addColorStop(0.55, "#19222C");
      grad.addColorStop(1, "#0B1016");
    }
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    // Subtle tactical grid
    ctx.strokeStyle = isLight ? "rgba(23,43,69,0.08)" : "rgba(148,163,184,0.09)";
    ctx.lineWidth = 1;
    const step = 44;
    for (let x = (panX % step); x < w; x += step) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }
    for (let y = (panY % step); y < h; y += step) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }

    const bbox = projectAll(st);
    if (!bbox) { ctx.restore(); return; }
    const is3d = Boolean(st.view3d);

    // AOI polygon
    if (st.aoi && st.aoi.length >= 3) {
      ctx.beginPath();
      st.aoi.forEach((p, idx) => {
        const [x, y] = toScreen(p[0], p[1], bbox, w, h, is3d);
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.closePath();
      ctx.fillStyle = "rgba(245,158,11,0.10)";
      ctx.fill();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = "#F59E0B";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Remaining route
    if (st.remaining_path && st.remaining_path.length >= 2) {
      ctx.beginPath();
      st.remaining_path.forEach((p, idx) => {
        const [x, y] = toScreen(p[0], p[1], bbox, w, h, is3d);
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.setLineDash([6, 5]);
      ctx.strokeStyle = isLight ? "#2563EB" : "rgba(226,232,240,0.65)";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Completed route
    if (st.completed_path && st.completed_path.length >= 2) {
      ctx.beginPath();
      st.completed_path.forEach((p, idx) => {
        const [x, y] = toScreen(p[0], p[1], bbox, w, h, is3d);
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = "#22C55E";
      ctx.lineWidth = 3;
      ctx.stroke();
    }

    // Solar panels (with automatic LOD when rendering >800 targets zoomed out)
    screenTargets = [];
    const tList = st.targets || [];
    const drawPolys = tList.length <= 800 || zoomMul >= 1.35;
    const dotRadius = tList.length > 800 ? 3.2 : 5.5;
    for (const t of tList) {
      const col = condColor(t.condition);
      if (drawPolys && Array.isArray(t.polygon_lonlat) && t.polygon_lonlat.length >= 3) {
        ctx.beginPath();
        t.polygon_lonlat.forEach((p, idx) => {
          const [x, y] = toScreen(p[0], p[1], bbox, w, h, is3d);
          if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.closePath();
        ctx.fillStyle = col + "55";
        ctx.fill();
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }
      const [tx, ty] = toScreen(t.lon, t.lat, bbox, w, h, is3d);
      ctx.beginPath();
      ctx.arc(tx, ty, dotRadius, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.fill();
      if (tList.length <= 800) {
        ctx.strokeStyle = isLight ? "#FFFFFF" : "#0F172A";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      screenTargets.push({ x: tx, y: ty, catalog_id: t.catalog_id });
    }

    // Drone + ground wedge + drop-line (suppressed when drone.valid === false)
    if (st.drone && st.drone.valid !== false) {
      const [dx, dy] = toScreen(st.drone.lon, st.drone.lat, bbox, w, h, is3d);
      const lift = is3d ? Math.min(72, Math.max(24, Number(st.drone.alt || 25) * 1.4)) : 0;
      const yawRad = ((Number(st.drone.yaw || 0) - 90) * Math.PI) / 180;

      // Ground orange sensor wedge
      ctx.save();
      ctx.translate(dx, dy);
      if (is3d) ctx.scale(1, 0.56);
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.arc(0, 0, 56, yawRad - 2.1, yawRad + 2.1);
      ctx.closePath();
      ctx.fillStyle = "rgba(249,115,22,0.34)";
      ctx.fill();
      ctx.strokeStyle = "rgba(251,146,60,0.85)";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();

      // Drop line
      if (lift > 0) {
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "#F97316";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(dx, dy);
        ctx.lineTo(dx, dy - lift);
        ctx.stroke();
        ctx.restore();
      }

      // UAV glyph
      ctx.save();
      ctx.translate(dx, dy - lift);
      ctx.rotate((Number(st.drone.yaw || 0) * Math.PI) / 180);
      ctx.fillStyle = "#F8FAFC";
      ctx.strokeStyle = "#0F172A";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(0, -14);
      ctx.lineTo(14, 7);
      ctx.lineTo(4, 4);
      ctx.lineTo(0, 12);
      ctx.lineTo(-4, 4);
      ctx.lineTo(-14, 7);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      // Position UAV callout card relative to projected point
      positionCallout(rootEl, dx, dy - lift, w, h);
    }

    ctx.restore();
  }

  canvas.addEventListener("mousedown", (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
  window.addEventListener("mouseup", () => { dragging = false; });
  canvas.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    panX += e.clientX - lastX;
    panY += e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    draw();
  });
  canvas.addEventListener("click", (e) => {
    const r = canvas.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    for (const t of screenTargets) {
      if (Math.hypot(t.x - mx, t.y - my) <= 12) {
        onTargetClick(t.catalog_id);
        break;
      }
    }
  });

  return {
    draw,
    zoomIn() { zoomMul = Math.min(4.0, zoomMul * 1.25); draw(); },
    zoomOut() { zoomMul = Math.max(0.45, zoomMul / 1.25); draw(); },
    resetView() { panX = 0; panY = 0; zoomMul = 1.0; draw(); },
  };
}

function positionCallout(rootEl, px, py, vw, vh) {
  const card = rootEl.querySelector(".thud-uav-card");
  if (!card) return;
  const cw = card.offsetWidth || 214;
  const ch = card.offsetHeight || 165;
  // Offset up-left from UAV, clamped inside safe zone away from top bar and bottom instruments/dock
  let left = px - cw - 24;
  if (left < 16) left = Math.min(vw - cw - 72, px + 26);
  left = Math.max(16, Math.min(vw - cw - 72, left));
  let top = py - ch * 0.72;
  top = Math.max(68, Math.min(vh - ch - 315, top));
  card.style.left = Math.round(left) + "px";
  card.style.top = Math.round(top) + "px";
}

function updateScaleBar(rootEl, zoom, lat) {
  const lbl = rootEl.querySelector(".thud-scale-label");
  const bar = rootEl.querySelector(".thud-scale-bar");
  if (!lbl || !bar) return;
  const mPerPx = (156543.03392 * Math.cos((Number(lat || 0) * Math.PI) / 180)) / Math.pow(2, Number(zoom || 18));
  const targetM = mPerPx * 72;
  const nice = [10, 20, 25, 50, 100, 200, 250, 500, 1000];
  let chosen = nice[nice.length - 1];
  for (const n of nice) {
    if (n >= targetM * 0.7) { chosen = n; break; }
  }
  const px = Math.max(44, Math.min(108, Math.round(chosen / Math.max(1e-6, mPerPx))));
  lbl.textContent = chosen >= 1000 ? (chosen / 1000).toFixed(0) + "km" : chosen + "m";
  bar.style.width = px + "px";
}

function updateHudDom(inst, payload) {
  const root = inst.root;
  if (!payload) return;

  // Theme
  const theme = inst.localTheme || payload.theme || "dark";
  root.setAttribute("data-theme", theme);
  root.querySelector(".thud-btn-dark").classList.toggle("thud-active", theme === "dark");
  root.querySelector(".thud-btn-light").classList.toggle("thud-active", theme === "light");

  // 2D / 3D toggle button state
  root.querySelector(".thud-btn-2d").classList.toggle("thud-active", !inst.view3d);
  root.querySelector(".thud-btn-3d").classList.toggle("thud-active", inst.view3d);

  // Mode badge
  const mb = payload.mode_badge || { label: "REAL PIPELINE", tone: "green" };
  const modeEl = root.querySelector(".thud-mode-pill");
  modeEl.setAttribute("data-tone", mb.tone || "green");
  root.querySelector(".thud-mode-text").textContent = mb.label || "REAL PIPELINE";

  // Play / Pause icon
  const playBtn = root.querySelector(".thud-act-play");
  const playing = Boolean(payload.playing);
  playBtn.classList.toggle("thud-btn-playing", playing);
  playBtn.querySelector(".thud-ic-play").style.display = playing ? "none" : "block";
  playBtn.querySelector(".thud-ic-pause").style.display = playing ? "block" : "none";

  // Floating UAV Callout Card
  const co = payload.callout || {};
  root.querySelector(".thud-uav-id").textContent = co.aircraft_id || "SCOUT-01";
  root.querySelector(".thud-uav-stxt").textContent = co.status || "ON SURVEY";
  root.querySelector(".thud-uav-ts").textContent = co.last_telemetry || "t=0.0s";
  const linkEl = root.querySelector(".thud-uav-link");
  linkEl.textContent = co.rf_link || "OFFLINE";
  linkEl.setAttribute("data-state", co.rf_state || "off");
  root.querySelector(".thud-uav-targets").textContent = co.targets_summary || "0 panels · 0 anomalies";

  // Artificial Horizon
  const d = payload.drone || {};
  const av = payload.avionics || {};
  const pitch = Number(d.pitch ?? -45);
  const roll = Number(av.roll_deg || 0);
  // Visual pitch offset centered around survey gimbal angle (-45° nominal -> subtle readable displacement)
  const pitchOffset = Math.max(-24, Math.min(24, (pitch + 45) * 0.45));
  const horRot = root.querySelector(".thud-hor-rot");
  if (horRot) {
    horRot.setAttribute("transform", `translate(60, ${60 + pitchOffset}) rotate(${roll.toFixed(1)})`);
  }
  root.querySelector(".thud-hor-cap").textContent = av.horizon_caption || `PITCH ${pitch.toFixed(0)}° · ROLL N/A`;

  // Compass Rose
  const yaw = ((Number(d.yaw || 0) % 360) + 360) % 360;
  const compRot = root.querySelector(".thud-comp-rot");
  if (compRot) {
    compRot.setAttribute("transform", `rotate(${(-yaw).toFixed(1)} 60 60)`);
  }
  root.querySelector(".thud-comp-cap").textContent = `HDG ${String(Math.round(yaw)).padStart(3, "0")}°`;

  // Interactive Waypoint Progress Rail
  const track = root.querySelector(".thud-rail-track");
  const miles = Array.isArray(payload.milestones) ? payload.milestones : [];
  if (track) {
    track.innerHTML = "";
    miles.forEach((m, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "thud-rail-node";
      btn.setAttribute("data-state", m.state || "upcoming");
      btn.title = `${m.label} — Frame ${m.frame_index} (click to jump)`;
      btn.innerHTML = `<span class="thud-rail-circle"></span><span>${m.label}</span>`;
      btn.addEventListener("click", () => {
        inst.emit("frame_jump", { frame_index: Number(m.frame_index), label: m.label, ts: Date.now() });
      });
      track.appendChild(btn);
      if (idx < miles.length - 1) {
        const seg = document.createElement("span");
        seg.className = "thud-rail-seg" + (m.state === "done" ? " thud-seg-done" : "");
        track.appendChild(seg);
      }
    });
  }

  // Card 1: Mission Status
  const ms = payload.mission || {};
  const pct = Math.max(0, Math.min(100, Number(ms.progress_pct || 0)));
  const circ = 276.46;
  root.querySelector(".thud-ring-fill").setAttribute("stroke-dashoffset", (circ * (1 - pct / 100)).toFixed(2));
  root.querySelector(".thud-ring-pct").textContent = Math.round(pct) + "%";
  root.querySelector(".thud-ms-state").textContent = ms.state || "PAUSED";
  root.querySelector(".thud-ms-phase").textContent = ms.phase || "SURVEY";
  root.querySelector(".thud-ms-nextwp").textContent = ms.next_wp || "—";
  root.querySelector(".thud-ms-batt").textContent = av.battery || "N/A";
  root.querySelector(".thud-ms-rem").textContent = ms.remaining_text || "0.0 m";

  // Card 2: Flight Mode
  const rcEl = root.querySelector(".thud-fm-rc");
  const ctrlEl = root.querySelector(".thud-fm-ctrl");
  rcEl.querySelector(".thud-fm-rc-txt").textContent = av.rc_override || "LOCKED";
  rcEl.setAttribute("data-active", String(Boolean(av.rc_active)));
  ctrlEl.querySelector(".thud-fm-ctrl-txt").textContent = av.control_mode || "REPLAY";
  ctrlEl.setAttribute("data-active", String(Boolean(av.ctrl_active)));

  const switches = av.switches || {};
  const swTip = av.switch_tooltip || "Module C autopilot disconnected — read-only telemetry";
  root.querySelectorAll(".thud-sw").forEach((el) => {
    const k = el.getAttribute("data-sw");
    el.setAttribute("data-lit", String(Boolean(switches[k])));
    el.title = `${k}: ${swTip}`;
  });

  // Card 3: Navigation & Altitude Sparkline
  root.querySelector(".thud-nav-dist").textContent = ms.distance_text || "0.0 m";
  root.querySelector(".thud-nav-brg").textContent = `${Math.round(Number(ms.bearing_deg ?? yaw))}°`;
  root.querySelector(".thud-nav-eta").textContent = ms.elapsed_text || "00:00";

  const altProf = payload.altitude_profile || {};
  const vals = Array.isArray(altProf.values) ? altProf.values : [];
  root.querySelector(".thud-spark-alt").textContent = `${Number(d.alt || 0).toFixed(1)} m AGL`;
  const sparkLine = root.querySelector(".thud-spark-line");
  const sparkArea = root.querySelector(".thud-spark-area");
  const sparkDot = root.querySelector(".thud-spark-dot");
  if (vals.length >= 2) {
    const vmin = Math.min(...vals);
    const vmax = Math.max(...vals);
    const span = Math.max(1.0, vmax - vmin);
    const w = 280, h = 48, padY = 6;
    const pts = vals.map((v, i) => {
      const x = (i / (vals.length - 1)) * w;
      const y = h - padY - ((v - vmin) / span) * (h - padY * 2);
      return [x, y];
    });
    const dLine = pts.map((p, i) => (i === 0 ? "M" : "L") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(" ");
    const dArea = dLine + ` L ${w} ${h} L 0 ${h} Z`;
    sparkLine.setAttribute("d", dLine);
    sparkArea.setAttribute("d", dArea);
    const ci = Math.max(0, Math.min(pts.length - 1, Number(altProf.cursor_idx || 0)));
    sparkDot.setAttribute("cx", pts[ci][0].toFixed(1));
    sparkDot.setAttribute("cy", pts[ci][1].toFixed(1));
    sparkDot.style.display = "block";
  } else {
    sparkLine.setAttribute("d", "M 0 28 L 280 28");
    sparkArea.setAttribute("d", "");
    sparkDot.style.display = "none";
  }

  const labelsEl = root.querySelector(".thud-spark-labels");
  if (labelsEl) {
    const lbls = miles.length ? miles.map((m) => m.label) : ["START", "END"];
    labelsEl.innerHTML = lbls.slice(0, 6).map((l) => `<span>${l}</span>`).join("");
  }
}

function updateMapData(inst, payload) {
  if (!inst.map || !inst.mapReady || !payload) return;
  const map = inst.map;

  const setSrc = (id, data) => {
    const s = map.getSource(id);
    if (s) s.setData(data);
  };

  setSrc("thud-aoi", buildGeoJsonPolygon(payload.aoi));
  setSrc("thud-rz", buildGeoJsonMultiPolygons(payload.restricted_zones));
  setSrc("thud-envelope", buildGeoJsonPolygon(payload.safety_envelope_lonlat || []));
  const obs3d = Array.isArray(payload.obstacles_3d) ? payload.obstacles_3d : [];
  setSrc("thud-obstacle-rings", buildGeoJsonMultiPolygons(obs3d.map((o) => o.ring_lonlat).filter((r) => Array.isArray(r) && r.length >= 3)));
  setSrc("thud-obstacles", {
    type: "FeatureCollection",
    features: obs3d
      .filter((o) => Number.isFinite(Number(o.lon)) && Number.isFinite(Number(o.lat)))
      .map((o) => ({
        type: "Feature",
        geometry: { type: "Point", coordinates: [Number(o.lon), Number(o.lat)] },
        properties: { color: o.kind === "pole" ? "#EF4444" : "#F97316", radius: o.kind === "pole" ? 7 : 5 },
      })),
  });
  setSrc("thud-planned", buildGeoJsonLine(payload.planned_route));
  setSrc("thud-remaining", buildGeoJsonLine(payload.remaining_path));
  setSrc("thud-completed", buildGeoJsonLine(payload.completed_path));

  const tg = buildTargetsGeoJson(payload.targets, payload.selected_target_id);
  setSrc("thud-panels", tg.polys);
  setSrc("thud-centroids", tg.points);

  // Sync theme-dependent route color
  const isLight = (inst.localTheme || payload.theme) === "light";
  const remColor = isLight ? "#2563EB" : "rgba(241, 245, 249, 0.72)";
  const planColor = isLight ? "#1D4ED8" : "rgba(226, 232, 240, 0.48)";
  if (map.getLayer("thud-remaining-line")) map.setPaintProperty("thud-remaining-line", "line-color", remColor);
  if (map.getLayer("thud-planned-line")) map.setPaintProperty("thud-planned-line", "line-color", planColor);

  // Rebuild waypoint HTML beacons
  if (inst.wpMarkers) {
    for (const mk of inst.wpMarkers) mk.remove();
  }
  inst.wpMarkers = [];
  const ml = inst.maplibregl;
  if (ml && Array.isArray(payload.milestones)) {
    for (const m of payload.milestones) {
      if (!Number.isFinite(m.lat) || !Number.isFinite(m.lon)) continue;
      const el = document.createElement("div");
      el.className = "thud-wp-beacon";
      el.setAttribute("data-state", m.state || "upcoming");
      el.title = `${m.label} (Frame ${m.frame_index}) — Click to jump`;
      el.innerHTML = `<div class="thud-wp-tag">${m.label}</div><div class="thud-wp-ring"></div>`;
      el.addEventListener("click", (e) => {
        e.stopPropagation();
        inst.emit("frame_jump", { frame_index: Number(m.frame_index), label: m.label, ts: Date.now() });
      });
      const mk = new ml.Marker({ element: el, anchor: "bottom" }).setLngLat([m.lon, m.lat]).addTo(map);
      inst.wpMarkers.push(mk);
    }
  }

  // Fallback 2D HTML UAV marker if Three.js failed to load
  if (!inst.hasThree && ml) {
    if (payload.drone && payload.drone.valid !== false && Number.isFinite(payload.drone.lon) && Number.isFinite(payload.drone.lat)) {
      const col = payload.drone.stale ? "#D97706" : "#F97316";
      if (!inst.uavFallbackMarker) {
        const el = document.createElement("div");
        el.style.cssText = `width:22px;height:22px;border-radius:50%;background:${col};border:3px solid #fff;box-shadow:0 0 14px ${col};`;
        inst.uavFallbackMarker = new ml.Marker({ element: el }).setLngLat([payload.drone.lon, payload.drone.lat]).addTo(map);
      } else {
        inst.uavFallbackMarker.setLngLat([payload.drone.lon, payload.drone.lat]);
      }
    } else if (inst.uavFallbackMarker) {
      inst.uavFallbackMarker.remove();
      inst.uavFallbackMarker = null;
    }
  }

  // Position UAV callout card + repaint custom Three.js layer
  syncCalloutOnMap(inst);
  map.triggerRepaint();
}

function syncCalloutOnMap(inst) {
  if (!inst.map || !inst.payload || !inst.payload.drone) return;
  const d = inst.payload.drone;
  if (d.valid === false || !Number.isFinite(d.lon) || !Number.isFinite(d.lat)) return;
  const pt = inst.map.project([d.lon, d.lat]);
  const rect = inst.viewport.getBoundingClientRect();
  positionCallout(inst.root, pt.x, pt.y - (inst.view3d ? 38 : 0), rect.width || 1100, rect.height || 760);
  updateScaleBar(inst.root, inst.map.getZoom(), d.lat);
}

function applyTerrainMode(inst, use3d, animate = true) {
  inst.view3d = Boolean(use3d);
  inst.root.querySelector(".thud-btn-2d").classList.toggle("thud-active", !inst.view3d);
  inst.root.querySelector(".thud-btn-3d").classList.toggle("thud-active", inst.view3d);
  if (inst.fallback) {
    inst.fallback.draw();
    return;
  }
  if (!inst.map || !inst.mapReady) return;
  const ex = Number((inst.payload && inst.payload.exaggeration) || 1.3);
  if (inst.view3d) {
    try { inst.map.setTerrain({ source: "terrainSource", exaggeration: ex }); } catch (_e) {}
    if (animate) inst.map.easeTo({ pitch: 62, duration: 500 });
    else inst.map.setPitch(62);
  } else {
    try { inst.map.setTerrain(null); } catch (_e) {}
    if (animate) inst.map.easeTo({ pitch: 0, bearing: 0, duration: 500 });
    else { inst.map.setPitch(0); inst.map.setBearing(0); }
  }
}

function fitMissionSite(inst) {
  if (inst.fallback) { inst.fallback.resetView(); return; }
  if (!inst.map || !inst.maplibregl || !inst.payload) return;
  const b = new inst.maplibregl.LngLatBounds();
  let count = 0;
  const add = (lo, la) => {
    if (Number.isFinite(lo) && Number.isFinite(la)) { b.extend([lo, la]); count++; }
  };
  for (const p of inst.payload.aoi || []) add(p[0], p[1]);
  for (const p of inst.payload.completed_path || []) add(p[0], p[1]);
  for (const p of inst.payload.remaining_path || []) add(p[0], p[1]);
  for (const t of inst.payload.targets || []) add(t.lon, t.lat);
  if (count >= 2) {
    inst.map.fitBounds(b, { padding: { top: 90, bottom: 260, left: 70, right: 80 }, maxZoom: 19.5, duration: 600 });
  } else if (inst.payload.drone) {
    inst.map.easeTo({ center: [inst.payload.drone.lon, inst.payload.drone.lat], zoom: 18.5, duration: 500 });
  }
}

function initMapLibre(inst, maplibregl, THREE) {
  inst.maplibregl = maplibregl;
  const d = (inst.payload && inst.payload.drone) || { lat: 2.2, lon: 102.25 };
  const zoom = Number((inst.payload && inst.payload.zoom) || 18.5);
  const defaultLayer = (inst.payload && inst.payload.default_layer) === "osm" ? "osm" : "satellite";
  inst.activeBasemap = defaultLayer;

  const style = {
    version: 8,
    sources: {
      satellite: {
        type: "raster",
        tiles: ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"],
        tileSize: 256,
        maxzoom: 19,
        attribution: "Tiles © Esri",
      },
      osm: {
        type: "raster",
        tiles: ["https://tile.openstreetmap.org/{z}/{y}/{x}.png"],
        tileSize: 256,
        maxzoom: 19,
        attribution: "© OpenStreetMap",
      },
      terrainSource: {
        type: "raster-dem",
        tiles: ["https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{y}/{x}.png"],
        tileSize: 256,
        encoding: "terrarium",
        maxzoom: 15,
      },
    },
    layers: [
      { id: "base-sat", type: "raster", source: "satellite", layout: { visibility: defaultLayer === "satellite" ? "visible" : "none" } },
      { id: "base-osm", type: "raster", source: "osm", layout: { visibility: defaultLayer === "osm" ? "visible" : "none" } },
    ],
  };

  const map = new maplibregl.Map({
    container: inst.mapHost,
    style,
    center: [Number(d.lon || 102.25), Number(d.lat || 2.2)],
    zoom,
    pitch: inst.view3d ? 62 : 0,
    bearing: -12,
    maxPitch: 75,
    antialias: true,
    attributionControl: true,
  });
  inst.map = map;

  map.on("load", () => {
    inst.mapReady = true;
    const empty = { type: "FeatureCollection", features: [] };
    map.addSource("thud-aoi", { type: "geojson", data: empty });
    map.addSource("thud-rz", { type: "geojson", data: empty });
    map.addSource("thud-envelope", { type: "geojson", data: empty });
    map.addSource("thud-obstacle-rings", { type: "geojson", data: empty });
    map.addSource("thud-obstacles", { type: "geojson", data: empty });
    map.addSource("thud-planned", { type: "geojson", data: empty });
    map.addSource("thud-remaining", { type: "geojson", data: empty });
    map.addSource("thud-completed", { type: "geojson", data: empty });
    map.addSource("thud-panels", { type: "geojson", data: empty });
    map.addSource("thud-centroids", { type: "geojson", data: empty });

    map.addLayer({ id: "thud-aoi-fill", type: "fill", source: "thud-aoi", paint: { "fill-color": "#F59E0B", "fill-opacity": 0.08 } });
    map.addLayer({ id: "thud-aoi-line", type: "line", source: "thud-aoi", paint: { "line-color": "#F59E0B", "line-width": 2.2, "line-dasharray": [4, 3] } });

    map.addLayer({ id: "thud-rz-fill", type: "fill", source: "thud-rz", paint: { "fill-color": "#DC2626", "fill-opacity": 0.22 } });
    map.addLayer({ id: "thud-rz-line", type: "line", source: "thud-rz", paint: { "line-color": "#DC2626", "line-width": 2 } });

    map.addLayer({ id: "thud-envelope-fill", type: "fill", source: "thud-envelope", paint: { "fill-color": "#06B6D4", "fill-opacity": 0.16 } });
    map.addLayer({ id: "thud-envelope-line", type: "line", source: "thud-envelope", paint: { "line-color": "#06B6D4", "line-width": 2.2, "line-dasharray": [4, 3] } });

    map.addLayer({ id: "thud-obs-rings-fill", type: "fill", source: "thud-obstacle-rings", paint: { "fill-color": "#EF4444", "fill-opacity": 0.18 } });
    map.addLayer({ id: "thud-obs-rings-line", type: "line", source: "thud-obstacle-rings", paint: { "line-color": "#EF4444", "line-width": 1.8, "line-dasharray": [3, 3] } });
    map.addLayer({
      id: "thud-obstacles-dot",
      type: "circle",
      source: "thud-obstacles",
      paint: {
        "circle-radius": ["get", "radius"],
        "circle-color": ["get", "color"],
        "circle-stroke-width": 2.0,
        "circle-stroke-color": "#FFFFFF",
      },
    });

    map.addLayer({ id: "thud-planned-line", type: "line", source: "thud-planned", paint: { "line-color": "rgba(226,232,240,0.48)", "line-width": 2.0, "line-dasharray": [5, 4] } });
    map.addLayer({ id: "thud-remaining-line", type: "line", source: "thud-remaining", paint: { "line-color": "rgba(241,245,249,0.72)", "line-width": 2.4, "line-dasharray": [4, 4] } });
    map.addLayer({ id: "thud-completed-glow", type: "line", source: "thud-completed", paint: { "line-color": "#22C55E", "line-width": 8, "line-opacity": 0.28, "line-blur": 4 } });
    map.addLayer({ id: "thud-completed-line", type: "line", source: "thud-completed", paint: { "line-color": "#22C55E", "line-width": 3 } });

    map.addLayer({
      id: "thud-panels-fill",
      type: "fill",
      source: "thud-panels",
      paint: {
        "fill-color": ["get", "color"],
        "fill-opacity": ["case", ["==", ["get", "selected"], 1], 0.65, 0.36],
      },
    });
    map.addLayer({
      id: "thud-panels-outline",
      type: "line",
      source: "thud-panels",
      paint: {
        "line-color": ["case", ["==", ["get", "selected"], 1], "#FFFFFF", ["get", "color"]],
        "line-width": ["case", ["==", ["get", "selected"], 1], 3.0, 1.6],
      },
    });
    map.addLayer({
      id: "thud-centroids-dot",
      type: "circle",
      source: "thud-centroids",
      paint: {
        "circle-radius": ["case", ["==", ["get", "selected"], 1], 8, 5.5],
        "circle-color": ["get", "color"],
        "circle-stroke-width": 1.8,
        "circle-stroke-color": "#FFFFFF",
      },
    });

    // Three.js custom 3D UAV + drop-line + sensor wedge layer
    if (THREE) {
      try {
        const layer = buildThreeUavLayer(maplibregl, THREE, () => {
          const p = inst.payload;
          if (!p || !p.drone || p.drone.valid === false) return null;
          return {
            lat: p.drone.lat,
            lon: p.drone.lon,
            alt: p.drone.alt,
            yaw: p.drone.yaw,
            roll: (p.avionics && p.avionics.roll_deg) || 0,
          };
        });
        layer._map = map;
        map.addLayer(layer);
        inst.hasThree = true;
      } catch (_e) {
        inst.hasThree = false;
      }
    }

    // Hover & click interactivity on panels and centroids
    const hoverTip = inst.root.querySelector(".thud-hover-tip");
    const onEnter = (e) => {
      map.getCanvas().style.cursor = "pointer";
      const feat = e.features && e.features[0];
      if (feat && hoverTip) {
        const pr = feat.properties;
        hoverTip.innerHTML = `<strong>Panel #${pr.catalog_id}</strong> · ${pr.condition} (${pr.confidence})`;
        hoverTip.style.display = "block";
        hoverTip.style.left = Math.min((inst.viewport.offsetWidth || 900) - 210, e.point.x + 14) + "px";
        hoverTip.style.top = Math.max(60, e.point.y - 34) + "px";
      }
    };
    const onLeave = () => {
      map.getCanvas().style.cursor = "";
      if (hoverTip) hoverTip.style.display = "none";
    };
    const onClick = (e) => {
      const feat = e.features && e.features[0];
      if (!feat) return;
      inst.emit("target_select", { catalog_id: feat.properties.catalog_id, ts: Date.now() });
    };

    for (const lid of ["thud-panels-fill", "thud-centroids-dot"]) {
      map.on("mousemove", lid, onEnter);
      map.on("mouseleave", lid, onLeave);
      map.on("click", lid, onClick);
    }

    applyTerrainMode(inst, inst.view3d, false);
    updateMapData(inst, inst.payload);
    inst.root.querySelector(".thud-loading").classList.add("thud-hidden");
  });

  map.on("dragstart", () => { inst.userPanned = true; });
  map.on("move", () => syncCalloutOnMap(inst));
  map.on("zoom", () => syncCalloutOnMap(inst));
  map.on("pitch", () => syncCalloutOnMap(inst));
  map.on("error", () => {
    // Keep UI responsive even if individual elevation/imagery tiles fail transiently
    inst.root.querySelector(".thud-loading").classList.add("thud-hidden");
  });
}

function activateFallback(inst) {
  inst.mapHost.style.display = "none";
  inst.fallbackCanvas.style.display = "block";
  inst.root.querySelector(".thud-offline-pill").style.display = "inline-flex";
  inst.root.querySelector(".thud-loading").classList.add("thud-hidden");
  inst.fallback = createFallbackRenderer(
    inst.fallbackCanvas,
    inst.root,
    () => ({
      ...(inst.payload || {}),
      theme: inst.localTheme || (inst.payload && inst.payload.theme) || "dark",
      view3d: inst.view3d,
    }),
    (cid) => inst.emit("target_select", { catalog_id: cid, ts: Date.now() })
  );
  inst.fallback.draw();
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const payload = (data && data.payload) || {};
  const height = Number((data && data.height) || 760);

  let inst = INSTANCES.get(parentElement);
  if (!inst) {
    const root = parentElement.querySelector(".thud-root");
    const viewport = root.querySelector(".thud-viewport");
    const mapHost = root.querySelector(".thud-map-host");
    const fallbackCanvas = root.querySelector(".thud-fallback-canvas");

    // Ensure unique clipPath id per component instance
    const uid = "thudHorClip_" + Math.random().toString(36).slice(2, 9);
    const clipEl = root.querySelector(".thud-hor-clip");
    const clipGrp = root.querySelector(".thud-hor-clip-group");
    if (clipEl && clipGrp) {
      clipEl.setAttribute("id", uid);
      clipGrp.setAttribute("clip-path", `url(#${uid})`);
    }

    inst = {
      root,
      viewport,
      mapHost,
      fallbackCanvas,
      payload,
      view3d: payload.view3d !== false,
      localTheme: payload.theme || "dark",
      lastServerTheme: payload.theme || "dark",
      map: null,
      mapReady: false,
      maplibregl: null,
      hasThree: false,
      wpMarkers: [],
      uavFallbackMarker: null,
      fallback: null,
      activeBasemap: "satellite",
      userPanned: false,
      lastFollowDrone: Boolean(payload.follow_drone),
      setTriggerValue,
      emit(name, val) {
        if (typeof inst.setTriggerValue === "function") inst.setTriggerValue(name, val);
      },
    };
    INSTANCES.set(parentElement, inst);

    // Wire Zone 1 controls
    root.querySelector(".thud-btn-2d").addEventListener("click", () => applyTerrainMode(inst, false, true));
    root.querySelector(".thud-btn-3d").addEventListener("click", () => applyTerrainMode(inst, true, true));
    root.querySelector(".thud-btn-dark").addEventListener("click", () => {
      inst.localTheme = "dark";
      updateHudDom(inst, inst.payload);
      updateMapData(inst, inst.payload);
      if (inst.fallback) inst.fallback.draw();
      inst.emit("hud_theme_change", { theme: "dark", ts: Date.now() });
    });
    root.querySelector(".thud-btn-light").addEventListener("click", () => {
      inst.localTheme = "light";
      updateHudDom(inst, inst.payload);
      updateMapData(inst, inst.payload);
      if (inst.fallback) inst.fallback.draw();
      inst.emit("hud_theme_change", { theme: "light", ts: Date.now() });
    });

    // Wire Zone 2 utility buttons
    root.querySelector(".thud-act-zoom-in").addEventListener("click", () => {
      if (inst.fallback) inst.fallback.zoomIn();
      else if (inst.map) inst.map.zoomIn({ duration: 250 });
    });
    root.querySelector(".thud-act-zoom-out").addEventListener("click", () => {
      if (inst.fallback) inst.fallback.zoomOut();
      else if (inst.map) inst.map.zoomOut({ duration: 250 });
    });
    root.querySelector(".thud-act-center").addEventListener("click", () => {
      inst.userPanned = false;
      if (inst.fallback) inst.fallback.resetView();
      else if (inst.map && inst.payload && inst.payload.drone && inst.payload.drone.valid !== false) {
        inst.map.easeTo({
          center: [inst.payload.drone.lon, inst.payload.drone.lat],
          duration: 450,
        });
      }
    });
    root.querySelector(".thud-act-fit").addEventListener("click", () => fitMissionSite(inst));
    root.querySelector(".thud-act-layer").addEventListener("click", () => {
      if (!inst.map || !inst.mapReady) return;
      inst.activeBasemap = inst.activeBasemap === "satellite" ? "osm" : "satellite";
      inst.map.setLayoutProperty("base-sat", "visibility", inst.activeBasemap === "satellite" ? "visible" : "none");
      inst.map.setLayoutProperty("base-osm", "visibility", inst.activeBasemap === "osm" ? "visible" : "none");
    });
    root.querySelector(".thud-act-play").addEventListener("click", () => {
      inst.emit("play_toggle", { ts: Date.now() });
    });
    root.querySelector(".thud-act-fs").addEventListener("click", () => {
      if (!document.fullscreenElement) {
        viewport.requestFullscreen && viewport.requestFullscreen().catch(() => {});
      } else {
        document.exitFullscreen && document.exitFullscreen().catch(() => {});
      }
    });

    // ResizeObserver for crisp layout & MapLibre resize
    const ro = new ResizeObserver(() => {
      if (inst.map) inst.map.resize();
      if (inst.fallback) inst.fallback.draw();
      syncCalloutOnMap(inst);
    });
    ro.observe(viewport);
    inst.resizeObserver = ro;

    viewport.style.height = height + "px";
    updateHudDom(inst, payload);

    loadEngines().then(({ maplibregl, THREE }) => {
      if (inst.destroyed) return;
      if (maplibregl) {
        try {
          initMapLibre(inst, maplibregl, THREE);
        } catch (_e) {
          activateFallback(inst);
        }
      } else {
        activateFallback(inst);
      }
    });
  } else {
    inst.payload = payload;
    inst.setTriggerValue = setTriggerValue;
    inst.viewport.style.height = height + "px";
    // Sync server theme change (e.g., modified from Settings page)
    if (payload.theme && payload.theme !== inst.lastServerTheme) {
      inst.lastServerTheme = payload.theme;
      inst.localTheme = payload.theme;
    }
    // Sync terrain exaggeration updates if in 3D mode
    if (inst.map && inst.mapReady && inst.view3d && payload.exaggeration) {
      try { inst.map.setTerrain({ source: "terrainSource", exaggeration: Number(payload.exaggeration) }); } catch (_e) {}
    }
    // Follow drone smoothly when requested (respecting manual pan override)
    const nextFollow = Boolean(payload.follow_drone);
    if (nextFollow && !inst.lastFollowDrone) {
      inst.userPanned = false;
    }
    inst.lastFollowDrone = nextFollow;
    if (inst.map && inst.mapReady && nextFollow && !inst.userPanned && payload.drone && payload.drone.valid !== false) {
      if (Number.isFinite(payload.drone.lon) && Number.isFinite(payload.drone.lat)) {
        inst.map.easeTo({ center: [payload.drone.lon, payload.drone.lat], duration: 350 });
      }
    }
    updateHudDom(inst, payload);
    if (inst.map && inst.mapReady) {
      updateMapData(inst, payload);
    } else if (inst.fallback) {
      inst.fallback.draw();
    }
  }

  return () => {
    const cur = INSTANCES.get(parentElement);
    if (!cur) return;
    cur.destroyed = true;
    if (cur.resizeObserver) cur.resizeObserver.disconnect();
    if (cur.wpMarkers) cur.wpMarkers.forEach((m) => m.remove());
    if (cur.uavFallbackMarker) cur.uavFallbackMarker.remove();
    if (cur.map) {
      cur.map.remove();
      cur.map = null;
    }
    INSTANCES.delete(parentElement);
  };
}
"""

_TACTICAL_HUD = st.components.v2.component(
    "solar_farm_tactical_3d_hud",
    html=_HTML,
    css=_CSS,
    js=_JS,
    isolate_styles=False,
)


def render_tactical_hud(
    *,
    payload: Mapping[str, Any],
    height: int = 760,
    key: str = "mission_control_hud",
    on_target_select_change: Optional[Callable[[], None]] = None,
    on_frame_jump_change: Optional[Callable[[], None]] = None,
    on_play_toggle_change: Optional[Callable[[], None]] = None,
    on_hud_theme_change_change: Optional[Callable[[], None]] = None,
):
    """Mount the toggleable Light/Dark 3D Tactical UAV HUD custom component (CCv2)."""
    return _TACTICAL_HUD(
        data={
            "payload": dict(payload),
            "height": int(height),
        },
        key=key,
        on_target_select_change=on_target_select_change or (lambda: None),
        on_frame_jump_change=on_frame_jump_change or (lambda: None),
        on_play_toggle_change=on_play_toggle_change or (lambda: None),
        on_hud_theme_change_change=on_hud_theme_change_change or (lambda: None),
    )
