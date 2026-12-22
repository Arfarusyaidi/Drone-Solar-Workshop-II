"""
geo_map_component.py - Bi-directional Interactive Satellite Map (Streamlit Custom Component v2)
=============================================================================================
Provides a real geographical satellite map (Esri World Imagery + OpenStreetMap layer toggle,
powered by Leaflet 1.9.4 with a clean offline grid fallback) using ONLY Streamlit Components v2
(st.components.v2.component, setTriggerValue).

Capabilities
  * Displays Module B's exact GeoJSON footprints & centroids (zero coordinates recalculated in JS).
  * Displays drone live position + heading arrow, completed flight path (#2563EB), remaining path,
    planned survey flight route, numbered waypoints, takeoff (H) / landing (L) markers, AOI polygon,
    and optional restricted zones.
  * Outdoor daylight controls: Satellite/Standard toggle, Zoom +/-, Center on Drone, Fit Site, Fullscreen.
  * Click any detected solar panel / defect to inspect it in Python (trigger: target_select).
  * Waze-style Plan Mission tools (mode="plan"): Draw Area polygon by clicking on the map, drag
    vertices, right-click vertex to remove, Undo / Redo / Clear / Save Boundary, Draw Restricted Zone,
    drag waypoints, click to add waypoints, right-click waypoint to delete.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Dict, List, Mapping, Optional, Sequence

import streamlit as st

_HTML = """
<div class="sf-map-root">
  <div class="sf-map-canvas"></div>
  <div class="sf-bar-tl">
    <button type="button" class="sf-btn sf-layer-sat sf-active" title="Satellite imagery">Satellite</button>
    <button type="button" class="sf-btn sf-layer-osm" title="Standard street map">Map</button>
    <button type="button" class="sf-btn sf-layer-ter" title="Topographic terrain layer">Terrain</button>
    <span class="sf-sep"></span>
    <button type="button" class="sf-btn sf-btn-icon sf-zoom-in" title="Zoom in">+</button>
    <button type="button" class="sf-btn sf-btn-icon sf-zoom-out" title="Zoom out">&minus;</button>
    <button type="button" class="sf-btn sf-fit" title="Fit mission area">Fit site</button>
    <button type="button" class="sf-btn sf-drone" title="Center map on drone">Drone</button>
    <button type="button" class="sf-btn sf-fs" title="Toggle fullscreen">Fullscreen</button>
  </div>
  <div class="sf-bar-tr" style="display:none;">
    <button type="button" class="sf-btn sf-draw-aoi" title="Click points on map to draw inspection boundary">Draw area</button>
    <button type="button" class="sf-btn sf-draw-rz" title="Click points to draw a no-fly restricted zone">Restricted zone</button>
    <button type="button" class="sf-btn sf-add-wp" title="Click on map to append a waypoint">Add waypoint</button>
    <button type="button" class="sf-btn sf-del-wp" title="Tap any waypoint on the map to remove it">Remove waypoint</button>
    <span class="sf-sep"></span>
    <button type="button" class="sf-btn sf-undo" title="Undo last boundary edit">Undo</button>
    <button type="button" class="sf-btn sf-redo" title="Redo boundary edit">Redo</button>
    <button type="button" class="sf-btn sf-clear" title="Clear boundary and restricted zones">Clear</button>
    <button type="button" class="sf-btn sf-primary sf-save" title="Save boundary to mission planner">Save boundary</button>
  </div>
  <div class="sf-hint" style="display:none;"></div>
  <div class="sf-legend"></div>
  <div class="sf-coords">WGS84 · Move cursor over map</div>
</div>
"""

_CSS = """
.sf-map-root {
  position: relative;
  width: 100%;
  border-radius: 12px;
  overflow: hidden;
  border: 1px solid #cbd5e1;
  background: #e2e8f0;
  font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.08);
}
.sf-map-root .sf-map-canvas {
  width: 100%;
  height: 100%;
  z-index: 1;
}
.sf-map-root .sf-bar-tl,
.sf-map-root .sf-bar-tr {
  position: absolute;
  top: 12px;
  z-index: 900;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  background: rgba(255, 255, 255, 0.96);
  border: 1px solid #cbd5e1;
  border-radius: 10px;
  padding: 6px 8px;
  box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
}
.sf-map-root .sf-bar-tl { left: 12px; }
.sf-map-root .sf-bar-tr { right: 12px; max-width: 56%; justify-content: flex-end; }
.sf-map-root .sf-btn {
  appearance: none;
  border: 1px solid #cbd5e1;
  background: #ffffff;
  color: #172b45;
  font-size: 13px;
  font-weight: 600;
  line-height: 1;
  padding: 9px 12px;
  min-height: 40px;
  border-radius: 8px;
  cursor: pointer;
  transition: background 0.12s, border-color 0.12s, color 0.12s;
}
.sf-map-root .sf-btn:hover { background: #f1f5f9; border-color: #94a3b8; }
.sf-map-root .sf-btn.sf-btn-icon { width: 40px; padding: 8px 0; font-size: 17px; }
.sf-map-root .sf-btn.sf-active {
  background: #172b45;
  color: #ffffff;
  border-color: #172b45;
}
.sf-map-root .sf-btn.sf-primary {
  background: #d97706;
  color: #ffffff;
  border-color: #b45309;
}
.sf-map-root .sf-btn.sf-primary:hover { background: #b45309; }
.sf-map-root .sf-sep {
  width: 1px;
  height: 20px;
  background: #cbd5e1;
  margin: 0 2px;
}
.sf-map-root .sf-hint {
  position: absolute;
  bottom: 14px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 900;
  background: rgba(23, 43, 69, 0.94);
  color: #ffffff;
  padding: 8px 14px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 600;
  pointer-events: none;
  box-shadow: 0 4px 12px rgba(15, 23, 42, 0.22);
}
.sf-map-root .sf-legend {
  position: absolute;
  bottom: 12px;
  left: 12px;
  z-index: 850;
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  background: rgba(255, 255, 255, 0.95);
  border: 1px solid #cbd5e1;
  border-radius: 10px;
  padding: 6px 12px;
  font-size: 12px;
  font-weight: 600;
  color: #172b45;
  box-shadow: 0 4px 12px rgba(15, 23, 42, 0.12);
}
.sf-map-root .sf-leg-item { display: inline-flex; align-items: center; gap: 6px; }
.sf-map-root .sf-dot {
  width: 11px;
  height: 11px;
  border-radius: 50%;
  display: inline-block;
  border: 1.5px solid #ffffff;
  box-shadow: 0 0 0 1px rgba(15, 23, 42, 0.25);
}
.sf-map-root .sf-wp-badge {
  background: #2563eb;
  color: #ffffff;
  border: 2px solid #ffffff;
  border-radius: 50%;
  width: 24px;
  height: 24px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 11px;
  font-weight: 700;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.35);
}
.sf-map-root .sf-wp-badge.sf-wp-home { background: #16a34a; }
.sf-map-root .sf-wp-badge.sf-wp-land { background: #dc2626; }
.sf-map-root .sf-vtx-handle {
  width: 14px;
  height: 14px;
  background: #f59e0b;
  border: 2.5px solid #ffffff;
  border-radius: 50%;
  box-shadow: 0 1px 5px rgba(15, 23, 42, 0.45);
  cursor: move;
}
.sf-map-root .sf-coords {
  position: absolute;
  bottom: 12px;
  right: 12px;
  z-index: 850;
  background: rgba(255, 255, 255, 0.95);
  border: 1px solid #cbd5e1;
  border-radius: 8px;
  padding: 5px 10px;
  font-size: 12px;
  font-weight: 600;
  font-family: "JetBrains Mono", ui-monospace, monospace;
  color: #172b45;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.12);
}
.sf-map-root .sf-arrow {
  color: #1d4ed8;
  font-size: 13px;
  font-weight: 900;
  text-shadow: 0 0 3px #ffffff, 0 0 3px #ffffff;
  pointer-events: none;
}
.sf-map-root .sf-wp-badge.sf-wp-active {
  background: #f59e0b;
  color: #172b45;
  transform: scale(1.18);
  box-shadow: 0 0 0 4px rgba(245, 158, 11, 0.35);
}
.sf-map-root .sf-block-lbl {
  background: rgba(255, 255, 255, 0.95);
  color: #0F766E;
  border: 1.5px solid #0F766E;
  border-radius: 6px;
  padding: 2px 7px;
  font-size: 11px;
  font-weight: 700;
  white-space: nowrap;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.18);
  pointer-events: none;
}
.sf-map-root .sf-offline-note {
  display: flex;
  align-items: center;
  justify-content: center;
  height: 100%;
  color: #172b45;
  font-weight: 600;
  padding: 24px;
  text-align: center;
}
.sf-map-root.sf-dark {
  border-color: #334155;
  background: #0f172a;
}
.sf-map-root.sf-dark .sf-bar-tl,
.sf-map-root.sf-dark .sf-bar-tr,
.sf-map-root.sf-dark .sf-legend,
.sf-map-root.sf-dark .sf-coords {
  background: rgba(15, 23, 42, 0.94);
  border-color: #334155;
  color: #f1f5f9;
}
.sf-map-root.sf-dark .sf-btn {
  background: #1e293b;
  border-color: #475569;
  color: #f1f5f9;
}
.sf-map-root.sf-dark .sf-btn:hover {
  background: #334155;
  border-color: #64748b;
}
.sf-map-root.sf-dark .sf-btn.sf-active {
  background: #f59e0b;
  color: #0f172a;
  border-color: #f59e0b;
}
.sf-map-root.sf-dark .sf-sep { background: #475569; }
.sf-map-root.sf-dark .sf-offline-note { color: #e2e8f0; }
"""

_JS = """
const INSTANCES = new WeakMap();
let LEAFLET_PROMISE = null;

function loadLeaflet() {
  if (window.L && typeof window.L.map === "function") {
    return Promise.resolve(window.L);
  }
  if (LEAFLET_PROMISE) return LEAFLET_PROMISE;
  LEAFLET_PROMISE = new Promise((resolve, reject) => {
    const cssUrls = [
      "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css",
      "https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css"
    ];
    if (!document.getElementById("sf-leaflet-css")) {
      const link = document.createElement("link");
      link.id = "sf-leaflet-css";
      link.rel = "stylesheet";
      link.href = cssUrls[0];
      link.onerror = () => { link.href = cssUrls[1]; };
      document.head.appendChild(link);
    }
    const jsUrls = [
      "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js",
      "https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js"
    ];
    const tryScript = (idx) => {
      if (idx >= jsUrls.length) {
        reject(new Error("Leaflet CDN unreachable (offline mode)"));
        return;
      }
      const s = document.createElement("script");
      s.src = jsUrls[idx];
      s.async = true;
      s.onload = () => {
        if (window.L) resolve(window.L);
        else tryScript(idx + 1);
      };
      s.onerror = () => tryScript(idx + 1);
      document.head.appendChild(s);
    };
    tryScript(0);
  });
  return LEAFLET_PROMISE;
}

function clonePts(arr) {
  return (arr || []).map((p) => [Number(p[0]), Number(p[1])]);
}

function makeDroneIcon(L, yawDeg, isStale) {
  const fill = isStale ? "#D97706" : "#2563EB";
  const halo = isStale ? "rgba(217,119,6,0.20)" : "rgba(37,99,235,0.18)";
  const html = `
    <div style="width:36px;height:36px;display:flex;align-items:center;justify-content:center;transform:rotate(${yawDeg}deg);opacity:${isStale ? 0.72 : 1};">
      <svg width="32" height="32" viewBox="-18 -18 36 36">
        <circle r="15" fill="${halo}" stroke="${fill}" stroke-width="1.5"/>
        <polygon points="0,-13 9,10 0,5 -9,10" fill="${fill}" stroke="#FFFFFF" stroke-width="2" stroke-linejoin="round"/>
      </svg>
    </div>`;
  return L.divIcon({ className: "", html, iconSize: [36, 36], iconAnchor: [18, 18] });
}

function makeWpIcon(L, label, kind, isActive) {
  let cls = kind === "TAKEOFF" ? "sf-wp-badge sf-wp-home" : (kind === "RTH_LAND" ? "sf-wp-badge sf-wp-land" : "sf-wp-badge");
  if (isActive) cls += " sf-wp-active";
  return L.divIcon({ className: "", html: `<div class="${cls}">${label}</div>`, iconSize: [24, 24], iconAnchor: [12, 12] });
}

function makeArrowIcon(L, bearingDeg) {
  const html = `<div class="sf-arrow" style="transform:rotate(${bearingDeg - 90}deg);">&#9654;</div>`;
  return L.divIcon({ className: "", html, iconSize: [14, 14], iconAnchor: [7, 7] });
}

function segmentBearingDeg(a, b) {
  const lat1 = a[0] * Math.PI / 180, lat2 = b[0] * Math.PI / 180;
  const dLon = (b[1] - a[1]) * Math.PI / 180;
  const y = Math.sin(dLon) * Math.cos(lat2);
  const x = Math.cos(lat1) * Math.sin(lat2) - Math.sin(lat1) * Math.cos(lat2) * Math.cos(dLon);
  return (Math.atan2(y, x) * 180 / Math.PI + 360) % 360;
}

function makeVertexIcon(L) {
  return L.divIcon({ className: "", html: `<div class="sf-vtx-handle"></div>`, iconSize: [14, 14], iconAnchor: [7, 7] });
}

function condColor(cond, cls) {
  const c = String(cond || cls || "").toLowerCase();
  if (c.includes("damag") || c.includes("hot") || c.includes("crack")) return "#DC2626";
  if (c.includes("dirty") || c.includes("soil") || c.includes("dust")) return "#F59E0B";
  if (c.includes("normal") || c.includes("panel") || c.includes("clean")) return "#16A34A";
  return "#64748B";
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"]/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[m]));
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const root = parentElement.querySelector(".sf-map-root");
  const canvas = parentElement.querySelector(".sf-map-canvas");
  if (!root || !canvas || !data) return;

  const heightPx = Number(data.height || 560);
  root.style.height = heightPx + "px";
  root.classList.toggle("sf-dark", String(data.theme_type || "light") === "dark");

  let state = INSTANCES.get(parentElement);
  if (!state) {
    state = {
      map: null,
      L: null,
      baseSat: null,
      baseOsm: null,
      baseTer: null,
      activeBase: "satellite",
      layerGroup: null,
      editGroup: null,
      tool: "pan",
      aoiPts: [],
      rzPolys: [],
      activeRz: [],
      undoStack: [],
      redoStack: [],
      waypoints: [],
      lastDataSig: "",
      lastFocusSeq: Number(data.focus_seq || 0),
      didInitialFit: false,
      userPanned: false,
      lastFollowDrone: Boolean(data.follow_drone),
      setTriggerValue,
      latestData: data,
    };
    INSTANCES.set(parentElement, state);
  }
  const nextFollow = Boolean(data.follow_drone);
  if (nextFollow && !state.lastFollowDrone) {
    state.userPanned = false;
  }
  state.lastFollowDrone = nextFollow;
  state.setTriggerValue = setTriggerValue;
  state.latestData = data;

  const isPlan = data.mode === "plan";
  const barTr = parentElement.querySelector(".sf-bar-tr");
  const hintEl = parentElement.querySelector(".sf-hint");
  const legendEl = parentElement.querySelector(".sf-legend");
  if (barTr) barTr.style.display = isPlan ? "flex" : "none";

  const setHint = (msg) => {
    if (!hintEl) return;
    if (!msg) { hintEl.style.display = "none"; hintEl.textContent = ""; }
    else { hintEl.style.display = "block"; hintEl.textContent = msg; }
  };

  const updateLegend = () => {
    if (!legendEl) return;
    const parts = [
      `<span class="sf-leg-item"><span class="sf-dot" style="background:#2563EB"></span>Drone / Path</span>`,
      `<span class="sf-leg-item"><span class="sf-dot" style="background:#F59E0B"></span>Boundary / Dirty</span>`,
      `<span class="sf-leg-item"><span class="sf-dot" style="background:#16A34A"></span>Normal / Takeoff</span>`,
      `<span class="sf-leg-item"><span class="sf-dot" style="background:#DC2626"></span>Damaged / Restricted</span>`,
    ];
    legendEl.innerHTML = parts.join("");
  };
  updateLegend();

  const updateToolButtons = () => {
    const bAoi = parentElement.querySelector(".sf-draw-aoi");
    const bRz = parentElement.querySelector(".sf-draw-rz");
    const bWp = parentElement.querySelector(".sf-add-wp");
    const bDelWp = parentElement.querySelector(".sf-del-wp");
    if (bAoi) bAoi.classList.toggle("sf-active", state.tool === "draw_aoi");
    if (bRz) bRz.classList.toggle("sf-active", state.tool === "draw_rz");
    if (bWp) bWp.classList.toggle("sf-active", state.tool === "add_wp");
    if (bDelWp) bDelWp.classList.toggle("sf-active", state.tool === "del_wp");
    if (state.tool === "draw_aoi") setHint("Draw Area active: click points on map. Drag yellow corners to adjust, right-click a corner to remove.");
    else if (state.tool === "draw_rz") setHint("Restricted Zone active: click 3+ points on map, then click Restricted Zone again to finish.");
    else if (state.tool === "add_wp") setHint("Add Waypoint active: click on the map to append a waypoint. Drag or right-click waypoints to edit.");
    else if (state.tool === "del_wp") setHint("Remove Waypoint active: click or tap any numbered waypoint marker to delete it.");
    else setHint("");
  };

  const pushUndo = () => {
    state.undoStack.push(clonePts(state.aoiPts));
    if (state.undoStack.length > 40) state.undoStack.shift();
    state.redoStack = [];
  };

  const emitBoundary = (action) => {
    state.setTriggerValue("boundary", {
      polygon: clonePts(state.aoiPts),
      restricted: state.rzPolys.map(clonePts),
      action,
      ts: Date.now(),
    });
  };

  const emitWaypoints = () => {
    state.setTriggerValue("waypoints", {
      waypoints: state.waypoints.map((w, idx) => ({
        wp_index: idx + 1,
        lat: Number(w.lat),
        lon: Number(w.lon),
        altitude_m: Number(w.altitude_m || 25),
        action: idx === 0 ? "TAKEOFF" : (idx === state.waypoints.length - 1 ? "RTH_LAND" : "WAYPOINT"),
      })),
      ts: Date.now(),
    });
  };

  const redrawLayers = () => {
    const L = state.L;
    const map = state.map;
    if (!L || !map) return;
    const d = state.latestData;
    state.layerGroup.clearLayers();
    state.editGroup.clearLayers();

    const boundsPts = [];

    // 1. AOI Polygon (from Module B or active drawn polygon in plan mode)
    const aoiCoords = isPlan ? state.aoiPts : (d.aoi_polygon || []);
    if (aoiCoords.length >= 3) {
      L.polygon(aoiCoords, {
        color: "#F59E0B",
        weight: 3,
        fillColor: "#F59E0B",
        fillOpacity: isPlan ? 0.16 : 0.08,
        dashArray: isPlan ? null : "6 5",
      }).addTo(state.layerGroup);
      aoiCoords.forEach((p) => boundsPts.push(p));
    } else if (aoiCoords.length === 2) {
      L.polyline(aoiCoords, { color: "#F59E0B", weight: 3, dashArray: "5 5" }).addTo(state.layerGroup);
      aoiCoords.forEach((p) => boundsPts.push(p));
    }

    // Draggable vertices in plan mode
    if (isPlan && aoiCoords.length > 0) {
      aoiCoords.forEach((pt, idx) => {
        const vm = L.marker(pt, { icon: makeVertexIcon(L), draggable: true });
        vm.bindTooltip(`Corner ${idx + 1} (drag to move, right-click to delete)`, { direction: "top" });
        vm.on("dragstart", () => pushUndo());
        vm.on("dragend", (ev) => {
          const ll = ev.target.getLatLng();
          state.aoiPts[idx] = [Number(ll.lat.toFixed(7)), Number(ll.lng.toFixed(7))];
          redrawLayers();
        });
        vm.on("contextmenu", () => {
          pushUndo();
          state.aoiPts.splice(idx, 1);
          redrawLayers();
        });
        vm.addTo(state.editGroup);
      });
    }

    // 1b. Inspection Coverage Footprints (Module B projected camera ground footprints)
    (d.coverage_polygons || []).forEach((fp) => {
      if (Array.isArray(fp) && fp.length >= 3) {
        L.polygon(fp, {
          color: "#0EA5E9",
          weight: 1,
          opacity: 0.45,
          fillColor: "#0EA5E9",
          fillOpacity: 0.14,
          interactive: false,
        }).addTo(state.layerGroup);
      }
    });

    // 1c. Engineer-Mapped Site Asset Blocks & Inverter Groupings (SQLite asset_blocks)
    (d.asset_blocks || []).forEach((blk) => {
      const poly = blk && blk.polygon ? blk.polygon : [];
      if (poly.length >= 3) {
        const bp = L.polygon(poly, {
          color: "#0F766E",
          weight: 2.5,
          dashArray: "6 4",
          fillColor: "#0F766E",
          fillOpacity: 0.09,
        });
        const tagText = [blk.block_name, blk.inverter_id || blk.cluster_id].filter(Boolean).join(" · ");
        bp.bindTooltip(tagText || "Asset Block", { sticky: true });
        bp.addTo(state.layerGroup);
        const cLat = poly.reduce((s, p) => s + Number(p[0]), 0) / poly.length;
        const cLon = poly.reduce((s, p) => s + Number(p[1]), 0) / poly.length;
        if (tagText) {
          L.marker([cLat, cLon], {
            icon: L.divIcon({
              className: "",
              html: `<div class="sf-block-lbl">${escapeHtml(tagText)}</div>`,
              iconSize: [0, 0],
            }),
            interactive: false,
          }).addTo(state.layerGroup);
        }
        poly.forEach((p) => boundsPts.push(p));
      }
    });

    // 2. Restricted Zones
    const rzs = isPlan ? state.rzPolys : (d.restricted_zones || []);
    rzs.forEach((poly, ridx) => {
      if (poly.length >= 3) {
        const rp = L.polygon(poly, { color: "#DC2626", weight: 2.5, fillColor: "#DC2626", fillOpacity: 0.25, dashArray: "4 4" });
        rp.bindTooltip(`Restricted zone ${ridx + 1}`, { sticky: true });
        rp.addTo(state.layerGroup);
      }
    });
    if (isPlan && state.activeRz.length >= 2) {
      L.polyline(state.activeRz, { color: "#DC2626", weight: 2.5, dashArray: "4 4" }).addTo(state.editGroup);
    }

    // 3. Completed & Remaining Flight Paths (Mission Control / Telemetry Replay)
    const completed = d.completed_path || [];
    const remaining = d.remaining_path || [];
    if (remaining.length >= 2) {
      L.polyline(remaining, { color: "#64748B", weight: 2.5, opacity: 0.75, dashArray: "7 7" }).addTo(state.layerGroup);
      remaining.forEach((p) => boundsPts.push(p));
    }
    if (completed.length >= 2) {
      L.polyline(completed, { color: "#2563EB", weight: 4, opacity: 0.95 }).addTo(state.layerGroup);
      completed.forEach((p) => boundsPts.push(p));
      const startPt = completed[0];
      L.marker(startPt, { icon: makeWpIcon(L, "H", "TAKEOFF") })
        .bindTooltip("Takeoff / Start", { direction: "top" })
        .addTo(state.layerGroup);
    }
    if (remaining.length >= 1) {
      const endPt = remaining[remaining.length - 1];
      L.marker(endPt, { icon: makeWpIcon(L, "L", "RTH_LAND") })
        .bindTooltip("Flight End / Landing", { direction: "top" })
        .addTo(state.layerGroup);
    }

    // 4. Planned Survey Route, Direction Arrows & Numbered Waypoints
    const wps = isPlan ? state.waypoints : (d.waypoints || []);
    const activeWpIdx = Number.isInteger(d.active_wp_index) ? d.active_wp_index : -1;
    if (wps.length >= 2) {
      const wCoords = wps.map((w) => [w.lat, w.lon]);
      L.polyline(wCoords, { color: "#2563EB", weight: 3.2, opacity: 0.9 }).addTo(state.layerGroup);
      wCoords.forEach((p) => boundsPts.push(p));
      for (let i = 0; i < wCoords.length - 1; i++) {
        const a = wCoords[i], b = wCoords[i + 1];
        const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
        const brg = segmentBearingDeg(a, b);
        L.marker(mid, { icon: makeArrowIcon(L, brg), interactive: false }).addTo(state.layerGroup);
      }
    }
    wps.forEach((w, idx) => {
      const lbl = idx === 0 ? "H" : (idx === wps.length - 1 ? "L" : String(idx + 1));
      const kind = idx === 0 ? "TAKEOFF" : (idx === wps.length - 1 ? "RTH_LAND" : "WAYPOINT");
      const wm = L.marker([w.lat, w.lon], { icon: makeWpIcon(L, lbl, kind, idx === activeWpIdx), draggable: isPlan });
      wm.bindTooltip(
        `WP ${idx + 1} (${kind}) · Alt ${Number(w.altitude_m || 25).toFixed(1)} m` +
        (isPlan ? " · Drag to move, right-click to delete" : ""),
        { direction: "top" }
      );
      if (isPlan) {
        wm.on("click", () => {
          if (state.tool === "del_wp") {
            state.waypoints.splice(idx, 1);
            redrawLayers();
            emitWaypoints();
          }
        });
        wm.on("dragend", (ev) => {
          const ll = ev.target.getLatLng();
          state.waypoints[idx].lat = Number(ll.lat.toFixed(7));
          state.waypoints[idx].lon = Number(ll.lng.toFixed(7));
          redrawLayers();
          emitWaypoints();
        });
        wm.on("contextmenu", () => {
          state.waypoints.splice(idx, 1);
          redrawLayers();
          emitWaypoints();
        });
      }
      wm.addTo(isPlan ? state.editGroup : state.layerGroup);
    });

    // 5. Module B Geolocated Solar Panels & Defect Detections (exact coordinates from Module B)
    const selectedId = d.selected_target_id !== undefined && d.selected_target_id !== null ? String(d.selected_target_id) : null;
    const buildPopupHtml = (t) => `
      <div style="min-width:190px;font-family:Inter,sans-serif;color:#172B45;">
        <div style="font-weight:700;font-size:14px;margin-bottom:4px;">Target #${escapeHtml(t.catalog_id)} · ${escapeHtml(t.condition || t.class_name)}</div>
        <div style="font-size:12px;line-height:1.45;">
          <b>Verification:</b> ${escapeHtml(t.verification || "n/a")}<br/>
          <b>Confidence:</b> ${t.confidence !== null && t.confidence !== undefined ? (Number(t.confidence) * 100).toFixed(0) + "%" : "n/a"}<br/>
          <b>Coordinates:</b> ${Number(t.lat).toFixed(6)}, ${Number(t.lon).toFixed(6)}<br/>
          ${t.size_text ? `<b>Dimensions:</b> ${escapeHtml(t.size_text)}<br/>` : ""}
          ${t.sigma_cm !== null && t.sigma_cm !== undefined ? `<b>Pos. uncertainty (1σ):</b> ±${Number(t.sigma_cm).toFixed(1)} cm` : ""}
        </div>
      </div>`;
    (d.targets || []).forEach((t) => {
      const col = condColor(t.condition, t.class_name);
      const isSel = selectedId !== null && String(t.catalog_id) === selectedId;
      let layer;
      if (t.polygon && t.polygon.length >= 3) {
        layer = L.polygon(t.polygon, {
          color: isSel ? "#172B45" : col,
          weight: isSel ? 3.5 : 1.5,
          fillColor: col,
          fillOpacity: isSel ? 0.65 : 0.42,
        });
      } else {
        layer = L.circleMarker([t.lat, t.lon], {
          radius: isSel ? 9 : 6,
          color: isSel ? "#172B45" : "#FFFFFF",
          weight: isSel ? 3 : 1.5,
          fillColor: col,
          fillOpacity: 0.92,
        });
      }
      layer.bindPopup(() => buildPopupHtml(t));
      layer.on("click", () => {
        state.setTriggerValue("target_select", { catalog_id: t.catalog_id, ts: Date.now() });
      });
      layer.addTo(state.layerGroup);
      boundsPts.push([t.lat, t.lon]);
    });

    // 5b. Explicit Live Launch / Home Marker (H) when provided without a >=2-pt path yet
    if (
      Array.isArray(d.home_point) &&
      d.home_point.length >= 2 &&
      Number.isFinite(Number(d.home_point[0])) &&
      Number.isFinite(Number(d.home_point[1])) &&
      completed.length < 2
    ) {
      const hp = [Number(d.home_point[0]), Number(d.home_point[1])];
      L.marker(hp, { icon: makeWpIcon(L, "H", "TAKEOFF") })
        .bindTooltip("Launch / Home (H)", { direction: "top" })
        .addTo(state.layerGroup);
      boundsPts.push(hp);
    }

    // 5c. 3D XYZ Safety Envelope Polygon (exact Module B LocalFrame WGS84 coordinates)
    if (Array.isArray(d.safety_envelope_poly) && d.safety_envelope_poly.length >= 3) {
      const envMeta = d.safety_envelope_meta || {};
      const ep = L.polygon(d.safety_envelope_poly, {
        color: "#06B6D4",
        weight: 2.2,
        dashArray: "5 4",
        fillColor: "#06B6D4",
        fillOpacity: 0.14,
      });
      ep.bindTooltip(
        `3D XYZ Safety Envelope · Fwd ${Number(envMeta.rx_fwd_m || 1.2).toFixed(1)}m × Lat ${Number(envMeta.ry_m || 1.2).toFixed(1)}m · Z +${Number(envMeta.rz_up_m || 0.6).toFixed(1)}m / -${Number(envMeta.rz_down_m || 1.0).toFixed(1)}m`,
        { sticky: true }
      );
      ep.addTo(state.layerGroup);
    }

    // 5d. Detected 3D Obstacles (Tall Thin Poles & Small Unknown Objects)
    (d.obstacles_3d || []).forEach((ob) => {
      if (!Number.isFinite(Number(ob.lat)) || !Number.isFinite(Number(ob.lon))) return;
      const isPole = String(ob.kind || "") === "pole";
      const col = isPole ? "#EF4444" : "#F97316";
      // Inflated keepout ring (exact WGS84 polygon if supplied)
      if (Array.isArray(ob.ring_latlon) && ob.ring_latlon.length >= 3) {
        L.polygon(ob.ring_latlon, {
          color: col,
          weight: 1.8,
          dashArray: "4 4",
          fillColor: col,
          fillOpacity: isPole ? 0.16 : 0.12,
          interactive: false,
        }).addTo(state.layerGroup);
      }
      const mk = L.circleMarker([Number(ob.lat), Number(ob.lon)], {
        radius: isPole ? 7 : 5,
        color: "#FFFFFF",
        weight: 2,
        fillColor: col,
        fillOpacity: 0.96,
      });
      const topTag = ob.top_unknown ? " (top unbounded)" : "";
      mk.bindTooltip(
        `${isPole ? "Tall Thin Pole" : "Small 3D Obstacle"} (${escapeHtml(ob.id || "obs")}) · r=${Number(ob.radius_m || 0.08).toFixed(2)}m · z=${Number(ob.z_min || 0).toFixed(1)}..${Number(ob.z_max || 0).toFixed(1)}m${topTag}`,
        { direction: "top" }
      );
      mk.addTo(state.layerGroup);
      boundsPts.push([Number(ob.lat), Number(ob.lon)]);
    });

    // 6. Drone Position & Heading Arrow (suppressed when d.drone is null / no 3D GPS fix)
    if (d.drone && Number.isFinite(d.drone.lat) && Number.isFinite(d.drone.lon)) {
      const isStale = Boolean(d.drone.stale);
      const dm = L.marker([d.drone.lat, d.drone.lon], {
        icon: makeDroneIcon(L, Number(d.drone.yaw || 0), isStale),
        zIndexOffset: 1000,
      });
      dm.bindTooltip(
        `${isStale ? "Drone (STALE)" : "Drone"} · Alt ${Number(d.drone.alt || 0).toFixed(1)} m · Heading ${Number(d.drone.yaw || 0).toFixed(0)}°`,
        { direction: "top" }
      );
      dm.addTo(state.layerGroup);
      boundsPts.push([d.drone.lat, d.drone.lon]);
      if (d.follow_drone && !state.userPanned) {
        map.panTo([d.drone.lat, d.drone.lon], { animate: false });
      }
    }

    // Fit bounds on initial mount or explicit focus_seq site jump only (never hijack manual pan on 1 Hz ticks)
    const curFocusSeq = Number(d.focus_seq || 0);
    if (!state.didInitialFit) {
      if (d.focus_point && Number.isFinite(d.focus_point[0])) {
        map.setView(d.focus_point, Number(d.zoom || 19));
      } else if (boundsPts.length >= 2) {
        map.fitBounds(L.latLngBounds(boundsPts), { padding: [36, 36], maxZoom: 20 });
      } else if (d.drone && Number.isFinite(d.drone.lat) && Number.isFinite(d.drone.lon)) {
        map.setView([Number(d.drone.lat), Number(d.drone.lon)], Number(d.zoom || 19));
      } else {
        map.setView([Number(d.center_lat || 2.2), Number(d.center_lon || 102.25)], Number(d.zoom || 18));
      }
      state.didInitialFit = true;
      state.lastFocusSeq = curFocusSeq;
    } else if (curFocusSeq !== state.lastFocusSeq) {
      state.lastFocusSeq = curFocusSeq;
      state.userPanned = false;
      if (d.focus_point && Number.isFinite(d.focus_point[0])) {
        map.setView(d.focus_point, Number(d.zoom || 19));
      } else {
        map.setView([Number(d.center_lat || 2.2), Number(d.center_lon || 102.25)], Number(d.zoom || 18));
      }
    }
  };

  // Sync Python -> JS polygon / waypoint seeds when Python changes them
  const dataSig = JSON.stringify({ aoi: data.aoi_polygon || [], wps: data.waypoints || [], rz: data.restricted_zones || [], rev: data.sync_rev || 0 });
  if (dataSig !== state.lastDataSig) {
    state.lastDataSig = dataSig;
    if (isPlan) {
      state.aoiPts = clonePts(data.aoi_polygon || []);
      state.rzPolys = (data.restricted_zones || []).map(clonePts);
      state.waypoints = (data.waypoints || []).map((w) => ({ ...w }));
    }
  }

  // Bind toolbar buttons (idempotent assignment)
  const bindButtons = () => {
    const bSat = parentElement.querySelector(".sf-layer-sat");
    const bOsm = parentElement.querySelector(".sf-layer-osm");
    const bTer = parentElement.querySelector(".sf-layer-ter");
    const bZin = parentElement.querySelector(".sf-zoom-in");
    const bZout = parentElement.querySelector(".sf-zoom-out");
    const bFit = parentElement.querySelector(".sf-fit");
    const bDrone = parentElement.querySelector(".sf-drone");
    const bFs = parentElement.querySelector(".sf-fs");
    const bDraw = parentElement.querySelector(".sf-draw-aoi");
    const bRz = parentElement.querySelector(".sf-draw-rz");
    const bWp = parentElement.querySelector(".sf-add-wp");
    const bDelWp = parentElement.querySelector(".sf-del-wp");
    const bUndo = parentElement.querySelector(".sf-undo");
    const bRedo = parentElement.querySelector(".sf-redo");
    const bClear = parentElement.querySelector(".sf-clear");
    const bSave = parentElement.querySelector(".sf-save");

    if (bSat && bOsm && bTer) {
      const switchBase = (targetName) => {
        if (!state.map || state.activeBase === targetName) return;
        [state.baseSat, state.baseOsm, state.baseTer].forEach((lyr) => {
          if (lyr && state.map.hasLayer(lyr)) state.map.removeLayer(lyr);
        });
        const nextLayer = targetName === "satellite" ? state.baseSat : (targetName === "osm" ? state.baseOsm : state.baseTer);
        if (nextLayer) nextLayer.addTo(state.map);
        state.activeBase = targetName;
        bSat.classList.toggle("sf-active", targetName === "satellite");
        bOsm.classList.toggle("sf-active", targetName === "osm");
        bTer.classList.toggle("sf-active", targetName === "terrain");
      };
      bSat.onclick = () => switchBase("satellite");
      bOsm.onclick = () => switchBase("osm");
      bTer.onclick = () => switchBase("terrain");
    }
    if (bZin) bZin.onclick = () => state.map && state.map.zoomIn();
    if (bZout) bZout.onclick = () => state.map && state.map.zoomOut();
    if (bFit) {
      bFit.onclick = () => {
        if (!state.map || !state.L) return;
        const pts = [];
        const d = state.latestData;
        (isPlan ? state.aoiPts : (d.aoi_polygon || [])).forEach((p) => pts.push(p));
        (d.completed_path || []).forEach((p) => pts.push(p));
        (d.remaining_path || []).forEach((p) => pts.push(p));
        (d.targets || []).forEach((t) => pts.push([t.lat, t.lon]));
        if (pts.length >= 2) state.map.fitBounds(state.L.latLngBounds(pts), { padding: [36, 36], maxZoom: 20 });
        else state.map.setView([Number(d.center_lat || 2.2), Number(d.center_lon || 102.25)], Number(d.zoom || 18));
      };
    }
    if (bDrone) {
      bDrone.onclick = () => {
        state.userPanned = false;
        const dr = state.latestData.drone;
        if (state.map && dr && Number.isFinite(dr.lat)) state.map.setView([dr.lat, dr.lon], Math.max(state.map.getZoom(), 19));
      };
    }
    if (bFs) {
      bFs.onclick = () => {
        if (!document.fullscreenElement) root.requestFullscreen && root.requestFullscreen();
        else document.exitFullscreen && document.exitFullscreen();
        setTimeout(() => state.map && state.map.invalidateSize(), 250);
      };
    }
    if (bDraw) {
      bDraw.onclick = () => {
        if (state.tool === "draw_rz" && state.activeRz.length >= 3) {
          state.rzPolys.push(clonePts(state.activeRz));
          state.activeRz = [];
        }
        state.tool = state.tool === "draw_aoi" ? "pan" : "draw_aoi";
        updateToolButtons();
        redrawLayers();
      };
    }
    if (bRz) {
      bRz.onclick = () => {
        if (state.tool === "draw_rz") {
          if (state.activeRz.length >= 3) {
            state.rzPolys.push(clonePts(state.activeRz));
          }
          state.activeRz = [];
          state.tool = "pan";
        } else {
          state.activeRz = [];
          state.tool = "draw_rz";
        }
        updateToolButtons();
        redrawLayers();
      };
    }
    if (bWp) {
      bWp.onclick = () => {
        state.tool = state.tool === "add_wp" ? "pan" : "add_wp";
        updateToolButtons();
      };
    }
    if (bDelWp) {
      bDelWp.onclick = () => {
        state.tool = state.tool === "del_wp" ? "pan" : "del_wp";
        updateToolButtons();
      };
    }
    if (bUndo) {
      bUndo.onclick = () => {
        if (!state.undoStack.length) return;
        state.redoStack.push(clonePts(state.aoiPts));
        state.aoiPts = state.undoStack.pop();
        redrawLayers();
      };
    }
    if (bRedo) {
      bRedo.onclick = () => {
        if (!state.redoStack.length) return;
        state.undoStack.push(clonePts(state.aoiPts));
        state.aoiPts = state.redoStack.pop();
        redrawLayers();
      };
    }
    if (bClear) {
      bClear.onclick = () => {
        pushUndo();
        state.aoiPts = [];
        state.rzPolys = [];
        state.activeRz = [];
        redrawLayers();
        emitBoundary("clear");
      };
    }
    if (bSave) {
      bSave.onclick = () => {
        if (state.activeRz.length >= 3) {
          state.rzPolys.push(clonePts(state.activeRz));
          state.activeRz = [];
        }
        state.tool = "pan";
        updateToolButtons();
        redrawLayers();
        emitBoundary("save");
      };
    }
  };
  bindButtons();
  updateToolButtons();

  loadLeaflet()
    .then((L) => {
      state.L = L;
      if (!state.map) {
        const map = L.map(canvas, { zoomControl: false, maxZoom: 21, preferCanvas: true });
        state.baseSat = L.tileLayer(
          "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
          { attribution: "Tiles © Esri — World Imagery", maxNativeZoom: 19, maxZoom: 21 }
        );
        state.baseOsm = L.tileLayer(
          "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
          { attribution: "© OpenStreetMap contributors", maxNativeZoom: 19, maxZoom: 21 }
        );
        state.baseTer = L.tileLayer(
          "https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
          { attribution: "© OpenTopoMap (CC-BY-SA)", maxNativeZoom: 17, maxZoom: 21 }
        );
        const initLayer = String(data.default_layer || "satellite");
        state.activeBase = initLayer === "osm" || initLayer === "terrain" ? initLayer : "satellite";
        const initTile = state.activeBase === "osm" ? state.baseOsm : (state.activeBase === "terrain" ? state.baseTer : state.baseSat);
        initTile.addTo(map);
        const bSatEl = parentElement.querySelector(".sf-layer-sat");
        const bOsmEl = parentElement.querySelector(".sf-layer-osm");
        const bTerEl = parentElement.querySelector(".sf-layer-ter");
        if (bSatEl) bSatEl.classList.toggle("sf-active", state.activeBase === "satellite");
        if (bOsmEl) bOsmEl.classList.toggle("sf-active", state.activeBase === "osm");
        if (bTerEl) bTerEl.classList.toggle("sf-active", state.activeBase === "terrain");
        L.control.scale({ metric: true, imperial: false, position: "bottomleft" }).addTo(map);
        const coordsEl = parentElement.querySelector(".sf-coords");
        if (coordsEl) {
          map.on("mousemove", (ev) => {
            coordsEl.textContent = `WGS84 · ${ev.latlng.lat.toFixed(6)}, ${ev.latlng.lng.toFixed(6)}`;
          });
        }
        state.layerGroup = L.layerGroup().addTo(map);
        state.editGroup = L.layerGroup().addTo(map);
        map.on("dragstart", () => {
          state.userPanned = true;
        });
        map.on("click", (ev) => {
          const lat = Number(ev.latlng.lat.toFixed(7));
          const lon = Number(ev.latlng.lng.toFixed(7));
          if (state.tool === "draw_aoi") {
            pushUndo();
            state.aoiPts.push([lat, lon]);
            redrawLayers();
          } else if (state.tool === "draw_rz") {
            state.activeRz.push([lat, lon]);
            redrawLayers();
          } else if (state.tool === "add_wp") {
            const alt = Number(state.latestData.default_alt_m || 25);
            state.waypoints.push({ wp_index: state.waypoints.length + 1, lat, lon, altitude_m: alt, action: "WAYPOINT" });
            redrawLayers();
            emitWaypoints();
          }
        });
        state.map = map;
      }
      redrawLayers();
      setTimeout(() => state.map && state.map.invalidateSize(), 60);
    })
    .catch(() => {
      canvas.innerHTML = `<div class="sf-offline-note">Satellite map tiles require internet access to load Leaflet &amp; Esri World Imagery. Coordinates, mission validation, and tables remain fully operational.</div>`;
    });

  return () => {
    const inst = INSTANCES.get(parentElement);
    if (inst && inst.map) {
      inst.map.remove();
      inst.map = null;
    }
    INSTANCES.delete(parentElement);
  };
}
"""

_SOLAR_GEO_MAP = st.components.v2.component(
    "solar_farm_geographical_map",
    html=_HTML,
    css=_CSS,
    js=_JS,
    isolate_styles=False,
)


def render_geographical_map(
    *,
    mode: str = "monitor",
    height: int = 560,
    center_lat: float = 2.2000,
    center_lon: float = 102.2500,
    zoom: int = 18,
    drone: Optional[Mapping[str, Any]] = None,
    home_point: Optional[Sequence[float]] = None,
    safety_envelope_poly: Optional[Sequence[Sequence[float]]] = None,
    safety_envelope_meta: Optional[Mapping[str, Any]] = None,
    obstacles_3d: Optional[Sequence[Mapping[str, Any]]] = None,
    completed_path: Optional[Sequence[Sequence[float]]] = None,
    remaining_path: Optional[Sequence[Sequence[float]]] = None,
    aoi_polygon: Optional[Sequence[Sequence[float]]] = None,
    restricted_zones: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    coverage_polygons: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    asset_blocks: Optional[Sequence[Mapping[str, Any]]] = None,
    waypoints: Optional[Sequence[Mapping[str, Any]]] = None,
    targets: Optional[Sequence[Mapping[str, Any]]] = None,
    selected_target_id: Any = None,
    focus_point: Optional[Sequence[float]] = None,
    focus_seq: int = 0,
    sync_rev: int = 0,
    follow_drone: bool = False,
    default_alt_m: float = 25.0,
    active_wp_index: int = -1,
    theme_type: str = "light",
    default_layer: str = "satellite",
    key: str = "solar_geo_map",
    on_target_select_change: Optional[Callable[[], None]] = None,
    on_boundary_change: Optional[Callable[[], None]] = None,
    on_waypoints_change: Optional[Callable[[], None]] = None,
):
    """Mount the bi-directional interactive Leaflet satellite map component (CCv2)."""
    payload: Dict[str, Any] = {
        "mode": mode,
        "height": int(height),
        "center_lat": float(center_lat),
        "center_lon": float(center_lon),
        "zoom": int(zoom),
        "drone": dict(drone) if drone else None,
        "home_point": [float(home_point[0]), float(home_point[1])] if (home_point and len(home_point) >= 2) else None,
        "safety_envelope_poly": list(safety_envelope_poly or []),
        "safety_envelope_meta": dict(safety_envelope_meta) if safety_envelope_meta else None,
        "obstacles_3d": list(obstacles_3d or []),
        "completed_path": list(completed_path or []),
        "remaining_path": list(remaining_path or []),
        "aoi_polygon": list(aoi_polygon or []),
        "restricted_zones": list(restricted_zones or []),
        "coverage_polygons": list(coverage_polygons or []),
        "asset_blocks": list(asset_blocks or []),
        "waypoints": list(waypoints or []),
        "targets": list(targets or []),
        "selected_target_id": selected_target_id,
        "focus_point": list(focus_point) if focus_point else None,
        "focus_seq": int(focus_seq),
        "sync_rev": int(sync_rev),
        "follow_drone": bool(follow_drone),
        "default_alt_m": float(default_alt_m),
        "active_wp_index": int(active_wp_index),
        "theme_type": str(theme_type or "light"),
        "default_layer": str(default_layer or "satellite"),
    }
    return _SOLAR_GEO_MAP(
        data=payload,
        key=key,
        on_target_select_change=on_target_select_change or (lambda: None),
        on_boundary_change=on_boundary_change or (lambda: None),
        on_waypoints_change=on_waypoints_change or (lambda: None),
    )
