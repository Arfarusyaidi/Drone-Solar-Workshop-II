"""
Solar Farm Mission Monitor - mission-control dashboard (Module D view)

Layout follows the reference image: a dark, map-centred "command centre" with floating cards,
an orange accent colour, a compass, a mission timeline and three status cards underneath.

Files expected next to this script (unchanged from before):
    1_ground_truth_targets.csv   2_drone_telemetry_per_frame.csv
    3_raw_detections_per_frame.csv   4_master_inventory_catalog.csv
    module_a_view.py  module_b_view.py  module_c_view.py  module_d_backup.py
Also put .streamlit/config.toml next to this file (dark theme, orange accent).

Run:  streamlit run dashboard.py
"""

import html
import json
import math
import re
import time

import pandas as pd
import streamlit as st

from module_a_view import render_module_a_section
from module_b_view import render_module_b_section
from module_c_view import render_module_c_section
from module_d_backup import render_backup_data_section

st.set_page_config(
    page_title="Solar Farm Mission Monitor",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Settings you may want to edit
# --------------------------------------------------------------------------- #
DATA_FILES = {
    "ground_truth": "1_ground_truth_targets.csv",
    "telemetry": "2_drone_telemetry_per_frame.csv",
    "detections": "3_raw_detections_per_frame.csv",
    "catalog": "4_master_inventory_catalog.csv",
}
DRONE_NAME = "UAV-01"
CAMERA_HALF_FOV_DEG = 38.0      # used only to draw the approximate camera view on the map
MAP_HEIGHT_PX = 560
# If auto-detection picks the wrong column, put the exact column name here, e.g. {"tel_lat": "Telemetry_Lat_deg"}
COLUMN_OVERRIDES = {}

# --------------------------------------------------------------------------- #
# Look and feel
# --------------------------------------------------------------------------- #
ACCENT = "#ff7a2f"
OK = "#4ade80"
WARN = "#fbbf24"
BAD = "#f87171"
INK = "#ece8e4"
MUTED = "#9a9189"

CLASS_STYLE = {            # bucket -> (label, colour)
    "panel": ("Normal panel", "#7f8c97"),
    "dirty": ("Dirty / soiled", WARN),
    "damaged": ("Damaged", BAD),
    "hotspot": ("Hotspot", ACCENT),
}

GLOBAL_CSS = f"""
<style>
:root {{ --accent:{ACCENT}; --ok:{OK}; --warn:{WARN}; --bad:{BAD}; --ink:{INK}; --muted:{MUTED};
        --card:rgba(26,24,23,.78); --line:rgba(255,255,255,.08); }}
.stApp {{ background: radial-gradient(1400px 800px at 15% -10%, #2b1e16 0%, #15110f 45%, #0c0b0a 100%); color:var(--ink); }}
header[data-testid="stHeader"] {{ background:transparent; }}
#MainMenu, footer {{ visibility:hidden; }}
.block-container {{ padding-top:1.4rem; padding-bottom:2rem; max-width:1500px; }}
section[data-testid="stSidebar"] {{ background:#110f0e; border-right:1px solid var(--line); }}
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {{ font-size:.78rem; letter-spacing:.12em; text-transform:uppercase; color:var(--muted); font-weight:600; }}
.stButton > button {{ border-radius:10px; border:1px solid var(--line); background:#1b1816; color:var(--ink); }}
.stButton > button:hover {{ border-color:var(--accent); color:#fff; }}
button[data-baseweb="tab"] {{ font-weight:600; letter-spacing:.02em; }}
div[data-testid="stTabs"] button[aria-selected="true"] {{ color:var(--accent); }}
div[data-testid="stDataFrame"], div[data-testid="stPlotlyChart"], div[data-testid="stVegaLiteChart"] {{ border-radius:14px; overflow:hidden; }}

.topbar {{ display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; margin-bottom:14px; }}
.brand {{ display:flex; align-items:center; gap:14px; }}
.brand .logo {{ width:44px; height:44px; border-radius:12px; display:flex; align-items:center; justify-content:center; font-size:24px;
               background:linear-gradient(135deg,#ff9a55,#e2561a); box-shadow:0 6px 24px rgba(255,122,47,.35); }}
.brand h1 {{ font-size:1.35rem; margin:0; line-height:1.15; font-weight:700; letter-spacing:.01em; }}
.brand p {{ margin:2px 0 0; color:var(--muted); font-size:.85rem; }}
.chips {{ display:flex; gap:8px; flex-wrap:wrap; }}
.chip {{ display:inline-flex; align-items:center; gap:7px; padding:6px 12px; border-radius:999px; font-size:.78rem; font-weight:600;
        background:rgba(255,255,255,.05); border:1px solid var(--line); color:var(--ink); }}
.chip .dot {{ width:8px; height:8px; border-radius:50%; background:var(--muted); }}
.chip.live .dot {{ background:var(--ok); box-shadow:0 0 0 0 rgba(74,222,128,.6); animation:ping 1.6s infinite; }}
.chip.paused .dot {{ background:var(--warn); }}
@keyframes ping {{ 70% {{ box-shadow:0 0 0 8px rgba(74,222,128,0); }} 100% {{ box-shadow:0 0 0 0 rgba(74,222,128,0); }} }}

.timeline {{ display:flex; align-items:center; justify-content:space-between; position:relative; margin:18px 28px 22px; }}
.timeline:before {{ content:""; position:absolute; left:0; right:0; top:11px; height:2px; background:rgba(255,255,255,.12); }}
.timeline .fill {{ position:absolute; left:0; top:11px; height:2px; background:var(--accent); box-shadow:0 0 10px rgba(255,122,47,.6); }}
.step {{ position:relative; z-index:1; display:flex; flex-direction:column; align-items:center; gap:7px; min-width:70px; }}
.step .node {{ width:24px; height:24px; border-radius:50%; border:2px solid rgba(255,255,255,.25); background:#15110f; }}
.step.done .node {{ border-color:var(--ok); background:radial-gradient(circle,var(--ok) 0 35%, #15110f 40%); }}
.step.now .node {{ border-color:var(--accent); background:radial-gradient(circle,var(--accent) 0 40%, #15110f 45%); box-shadow:0 0 14px rgba(255,122,47,.7); }}
.step span {{ font-size:.72rem; color:var(--muted); letter-spacing:.06em; text-transform:uppercase; }}
.step.now span, .step.done span {{ color:var(--ink); }}

.panel {{ background:var(--card); border:1px solid var(--line); border-radius:16px; padding:16px 18px; min-height:236px;
         box-shadow:0 10px 30px rgba(0,0,0,.35); }}
.panel h4 {{ margin:0 0 14px; font-size:.78rem; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); font-weight:600; }}
.panel h4 b {{ color:var(--accent); margin-right:6px; }}
.ring-row {{ display:flex; gap:18px; align-items:center; }}
.ring {{ position:relative; width:128px; height:128px; border-radius:50%; flex:none; }}
.ring .inner {{ position:absolute; left:13px; top:13px; right:13px; bottom:13px; border-radius:50%; background:#17130f; display:flex;
               flex-direction:column; align-items:center; justify-content:center; }}
.ring .inner b {{ font-size:1.9rem; line-height:1; }}
.ring .inner small {{ color:var(--muted); letter-spacing:.14em; font-size:.62rem; margin-top:4px; }}
.kv {{ flex:1; }}
.kv div {{ display:flex; justify-content:space-between; gap:10px; padding:5px 0; border-bottom:1px solid rgba(255,255,255,.05); font-size:.86rem; }}
.kv div:last-child {{ border-bottom:none; }}
.kv span {{ color:var(--muted); }}
.kv b {{ font-weight:600; text-align:right; }}
.tiles {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; }}
.tile {{ background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.06); border-radius:12px; padding:10px 12px; }}
.tile small {{ display:block; color:var(--muted); font-size:.68rem; letter-spacing:.1em; text-transform:uppercase; margin-bottom:4px; }}
.tile b {{ font-size:1.25rem; }}
.tile em {{ display:block; font-style:normal; font-size:.74rem; color:var(--muted); margin-top:2px; }}
.good {{ color:var(--ok); }} .warnc {{ color:var(--warn); }} .badc {{ color:var(--bad); }}
.stack {{ display:flex; height:12px; border-radius:99px; overflow:hidden; background:rgba(255,255,255,.06); margin:6px 0 10px; }}
.legend {{ display:flex; flex-wrap:wrap; gap:6px 14px; font-size:.78rem; color:var(--muted); }}
.legend i {{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; }}
.spark-title {{ display:flex; justify-content:space-between; color:var(--muted); font-size:.68rem; letter-spacing:.1em; text-transform:uppercase; margin:12px 0 4px; }}
.notice {{ background:rgba(251,191,36,.08); border:1px solid rgba(251,191,36,.3); border-radius:14px; padding:14px 16px; color:#f3deaa; font-size:.9rem; }}
.help {{ color:var(--muted); font-size:.85rem; line-height:1.55; }}
.help b {{ color:var(--ink); }}
</style>
"""

# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #


@st.cache_data
def load_mission_data():
    gt = pd.read_csv(DATA_FILES["ground_truth"])
    tel = pd.read_csv(DATA_FILES["telemetry"]).sort_values("Frame_Index").reset_index(drop=True)
    det = pd.read_csv(DATA_FILES["detections"]).sort_values(["Frame_Index", "Detection_Index"]).reset_index(drop=True)
    cat = pd.read_csv(DATA_FILES["catalog"]).sort_values("Catalog_ID").reset_index(drop=True)
    return gt, tel, det, cat


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
LAT_TOKENS, LON_TOKENS = {"lat", "latitude"}, {"lon", "lng", "long", "longitude"}


def _tokens(name):
    return [t for t in re.split(r"[^a-z0-9]+", str(name).lower()) if t]


def pick_column(df, want, prefer=(), avoid=("true", "gt", "truth", "error", "err")):
    """Best matching column whose name contains one of the `want` words (None if nothing fits)."""
    best, best_score = None, 0
    for col in df.columns:
        toks = set(_tokens(col))
        if not (toks & want):
            continue
        score = 1 + 2 * len(toks & set(prefer)) - 3 * len(toks & set(avoid))
        if best is None or score > best_score:
            best, best_score = col, score
    return best


def col(df, key, want, prefer=(), avoid=("true", "gt", "truth", "error", "err")):
    name = COLUMN_OVERRIDES.get(key)
    if name and name in df.columns:
        return name
    return pick_column(df, want, prefer, avoid)


def bucket(class_name):
    n = str(class_name).lower()
    if "hot" in n:
        return "hotspot"
    if any(k in n for k in ("damag", "crack", "broken", "burn")):
        return "damaged"
    if any(k in n for k in ("dirt", "soil", "dust", "bird")):
        return "dirty"
    return "panel"


def esc(x):
    return html.escape(str(x))


def one_line(s):
    return re.sub(r"\n\s*", "", s)


def fmt_time(seconds):
    seconds = max(0.0, float(seconds))
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def compass_word(deg):
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((deg % 360) + 22.5) // 45) % 8]


def local_xy(lat, lon, lat0, lon0):
    """Equirectangular metres (east, north) around a reference point; fine for a solar farm."""
    kn = 111_132.0
    ke = 111_320.0 * math.cos(math.radians(lat0))
    return (lon - lon0) * ke, (lat - lat0) * kn


# --------------------------------------------------------------------------- #
# Map data (built once per data change)
# --------------------------------------------------------------------------- #


@st.cache_data
def build_geo(_signature, _tel, _cat):
    """Drone path, ground speed and catalog targets in local metres. Returns None if no lat/lon found."""
    tlat = col(_tel, "tel_lat", LAT_TOKENS, prefer=("telemetry", "drone"))
    tlon = col(_tel, "tel_lon", LON_TOKENS, prefer=("telemetry", "drone"))
    clat = col(_cat, "cat_lat", LAT_TOKENS, prefer=("est", "estimated", "catalog", "final"))
    clon = col(_cat, "cat_lon", LON_TOKENS, prefer=("est", "estimated", "catalog", "final"))
    if not (tlat and tlon):
        return {"error": "telemetry", "columns": list(_tel.columns)}
    tel = _tel[[tlat, tlon]].apply(pd.to_numeric, errors="coerce")
    ok = tel.notna().all(axis=1)
    if not ok.any():
        return {"error": "telemetry", "columns": list(_tel.columns)}
    lat0, lon0 = float(tel.loc[ok, tlat].mean()), float(tel.loc[ok, tlon].mean())
    path = [local_xy(r[tlat], r[tlon], lat0, lon0) if good else None for (_, r), good in zip(tel.iterrows(), ok)]
    last = next((p for p in path if p), (0.0, 0.0))
    for i, p in enumerate(path):                       # fill gaps so the path index always matches the frame index
        if p is None:
            path[i] = last
        last = path[i]
    t = pd.to_numeric(_tel["Timestamp_s"], errors="coerce").ffill().fillna(0).tolist() if "Timestamp_s" in _tel else list(range(len(path)))
    speed = []
    for i in range(len(path)):
        j = max(0, i - 2)
        dt = t[i] - t[j]
        speed.append(math.hypot(path[i][0] - path[j][0], path[i][1] - path[j][1]) / dt if dt > 0 else 0.0)
    targets = []
    if clat and clon:
        ff = next((c for c in _cat.columns if {"first", "frame"} <= set(_tokens(c))), None)
        cls = "Class_Name" if "Class_Name" in _cat.columns else None
        err = "Position_Error_cm" if "Position_Error_cm" in _cat.columns else None
        for _, r in _cat.iterrows():
            la, lo = pd.to_numeric(r[clat], errors="coerce"), pd.to_numeric(r[clon], errors="coerce")
            if pd.isna(la) or pd.isna(lo):
                continue
            x, y = local_xy(la, lo, lat0, lon0)
            targets.append({
                "id": int(r["Catalog_ID"]) if "Catalog_ID" in _cat.columns and pd.notna(r["Catalog_ID"]) else len(targets) + 1,
                "x": round(x, 2), "y": round(y, 2),
                "b": bucket(r[cls]) if cls else "panel", "n": str(r[cls]) if cls else "target",
                "e": None if err is None or pd.isna(pd.to_numeric(r[err], errors="coerce")) else round(float(r[err]), 2),
                "f": int(r[ff]) if ff and pd.notna(pd.to_numeric(r[ff], errors="coerce")) else None,
            })
    return {"path": [[round(x, 2), round(y, 2)] for x, y in path], "speed": speed, "targets": targets,
            "cols": {"lat": tlat, "lon": tlon, "cat": [clat, clon]}}


MAP_TEMPLATE = r"""
<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}html,body{margin:0;height:100%;background:transparent;font-family:Inter,"Segoe UI",Roboto,system-ui,sans-serif;color:#ece8e4;overflow:hidden}
#wrap{position:relative;width:100%;height:100%;border-radius:18px;overflow:hidden;border:1px solid rgba(255,255,255,.08);
 background:radial-gradient(900px 520px at 30% 25%,#3a271b 0%,#1d1511 55%,#0d0b0a 100%)}
svg{width:100%;height:100%;display:block;cursor:grab;touch-action:none}svg:active{cursor:grabbing}
.glass{position:absolute;background:rgba(22,20,19,.78);border:1px solid rgba(255,255,255,.09);border-radius:14px;padding:12px 14px;
 -webkit-backdrop-filter:blur(8px);backdrop-filter:blur(8px)}
#info{left:16px;top:16px;min-width:210px}
#info h3{margin:0 0 8px;font-size:1.05rem}
.pill{display:inline-block;padding:3px 9px;border-radius:8px;font-size:.66rem;letter-spacing:.1em;font-weight:700;background:rgba(255,255,255,.08);color:#cfc9c3}
.pill.play{background:rgba(74,222,128,.16);color:#4ade80}.pill.pause{background:rgba(251,191,36,.16);color:#fbbf24}
.row{display:flex;justify-content:space-between;gap:16px;font-size:.8rem;padding:4px 0;border-top:1px solid rgba(255,255,255,.06)}
.row span{color:#9a9189}.row b{font-weight:600}
#zoom{right:16px;top:16px;padding:6px;display:flex;flex-direction:column;gap:6px}
#zoom button{width:34px;height:34px;border-radius:9px;border:1px solid rgba(255,255,255,.1);background:rgba(255,255,255,.05);color:#ece8e4;font-size:1.05rem;cursor:pointer}
#zoom button:hover{border-color:#ff7a2f;color:#fff}
#legend{left:16px;bottom:16px;font-size:.78rem;display:flex;flex-direction:column;gap:6px}
#legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px}
#legend span{color:#9a9189;margin-left:8px}
#compass{right:16px;bottom:16px;width:116px;height:116px;border-radius:50%;padding:0}
#scale{left:50%;bottom:16px;transform:translateX(-50%);padding:6px 12px;font-size:.74rem;color:#cfc9c3;display:flex;align-items:center;gap:8px}
#bar{height:6px;border:2px solid #cfc9c3;border-top:none}
#tip{position:absolute;pointer-events:none;display:none;background:rgba(10,9,9,.92);border:1px solid rgba(255,255,255,.14);border-radius:10px;padding:8px 10px;font-size:.78rem;z-index:5}
#tip b{color:#ff7a2f}
.pulse{animation:pulse 1.8s ease-out infinite;transform-origin:center;transform-box:fill-box}
@keyframes pulse{0%{opacity:.7;transform:scale(.6)}100%{opacity:0;transform:scale(2.4)}}
</style></head><body><div id="wrap">
<svg id="svg"></svg><div id="tip"></div>
<div class="glass" id="info"><h3 id="name"></h3><div style="margin-bottom:8px"><span class="pill" id="state"></span></div>
 <div class="row"><span>Frame</span><b id="frame"></b></div><div class="row"><span>Mission time</span><b id="time"></b></div>
 <div class="row"><span>Altitude</span><b id="alt"></b></div></div>
<div class="glass" id="zoom"><button id="zin" title="Zoom in">+</button><button id="zout" title="Zoom out">&minus;</button>
 <button id="zfit" title="Fit all">&#9737;</button><button id="zme" title="Centre on drone">&#9678;</button></div>
<div class="glass" id="legend"></div>
<div class="glass" id="scale"><div id="bar"></div><b id="scalet"></b></div>
<div class="glass" id="compass"><svg viewBox="-60 -60 120 120" style="cursor:default">
 <circle r="52" fill="none" stroke="rgba(255,255,255,.15)"/><g id="ticks"></g>
 <text y="-40" text-anchor="middle" font-size="10" fill="#ff7a2f" font-weight="700">N</text>
 <text x="42" y="4" text-anchor="middle" font-size="9" fill="#9a9189">E</text><text y="48" text-anchor="middle" font-size="9" fill="#9a9189">S</text>
 <text x="-42" y="4" text-anchor="middle" font-size="9" fill="#9a9189">W</text>
 <g id="needle"><polygon points="0,-30 6,6 0,0 -6,6" fill="#ff7a2f"/></g><circle r="3" fill="#17130f" stroke="#ff7a2f"/></svg></div>
</div>
<script>
const D=__DATA__;
const svg=document.getElementById('svg'),tip=document.getElementById('tip');
const NS='http://www.w3.org/2000/svg';
let k=1,tx=0,ty=0,W=0,H=0;
const bounds=(()=>{let xs=[],ys=[];D.path.forEach(p=>{xs.push(p[0]);ys.push(p[1])});D.targets.forEach(t=>{xs.push(t.x);ys.push(t.y)});
 if(!xs.length){xs=[-10,10];ys=[-10,10]}return{x0:Math.min(...xs),x1:Math.max(...xs),y0:Math.min(...ys),y1:Math.max(...ys)}})();
const sig=[Math.round(bounds.x0),Math.round(bounds.x1),Math.round(bounds.y0),Math.round(bounds.y1)].join(',');
function fit(){W=svg.clientWidth;H=svg.clientHeight;const w=Math.max(bounds.x1-bounds.x0,20),h=Math.max(bounds.y1-bounds.y0,20);
 k=Math.min((W-340)/w,(H-170)/h);if(!(k>0))k=1;tx=W/2-k*(bounds.x0+bounds.x1)/2+60;ty=H/2+k*(bounds.y0+bounds.y1)/2-10}
function centreDrone(){const p=D.path[D.cur]||[0,0];tx=W/2-k*p[0];ty=H/2+k*p[1]}
function save(){try{sessionStorage.setItem('mv',JSON.stringify({sig,k,tx,ty}))}catch(e){}}
function load(){try{const s=JSON.parse(sessionStorage.getItem('mv'));if(s&&s.sig===sig){k=s.k;tx=s.tx;ty=s.ty;return true}}catch(e){}return false}
const X=x=>x*k+tx,Y=y=>-y*k+ty;
function nice(v){const p=Math.pow(10,Math.floor(Math.log10(v)));const m=v/p;return(m<1.5?1:m<3.5?2:m<7.5?5:10)*p}
function render(){W=svg.clientWidth;H=svg.clientHeight;let s='';
 // grid
 const step=nice(70/k);const x0=Math.floor((-tx/k)/step)*step,x1=(W-tx)/k,y1=ty/k,y0=(ty-H)/k;
 for(let x=x0;x<=x1;x+=step){s+=`<line x1="${X(x)}" y1="0" x2="${X(x)}" y2="${H}" stroke="rgba(255,255,255,.045)"/>`}
 for(let y=Math.floor(y0/step)*step;y<=y1;y+=step){s+=`<line x1="0" y1="${Y(y)}" x2="${W}" y2="${Y(y)}" stroke="rgba(255,255,255,.045)"/>`}
 const P=D.path.map(p=>[X(p[0]),Y(p[1])]);const cur=Math.min(D.cur,P.length-1);
 if(P.length>1){s+=`<polyline points="${P.slice(cur).map(p=>p.join(',')).join(' ')}" fill="none" stroke="rgba(255,255,255,.28)" stroke-width="2" stroke-dasharray="6 7"/>`;
  s+=`<polyline points="${P.slice(0,cur+1).map(p=>p.join(',')).join(' ')}" fill="none" stroke="#ff7a2f" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>`;
  s+=`<circle cx="${P[0][0]}" cy="${P[0][1]}" r="6" fill="#0d0b0a" stroke="#4ade80" stroke-width="2"/><text x="${P[0][0]+11}" y="${P[0][1]+4}" font-size="11" fill="#4ade80" font-weight="700">START</text>`;
  const e=P[P.length-1];s+=`<circle cx="${e[0]}" cy="${e[1]}" r="6" fill="#0d0b0a" stroke="#9a9189" stroke-width="2"/><text x="${e[0]+11}" y="${e[1]+4}" font-size="11" fill="#9a9189" font-weight="700">END</text>`}
 // targets
 D.targets.forEach((t,i)=>{const c=D.colors[t.b]||'#7f8c97';const r=t.b==='hotspot'?7:t.b==='panel'?4:6;const x=X(t.x),y=Y(t.y);
  if(x<-20||y<-20||x>W+20||y>H+20)return;
  if(t.b==='hotspot')s+=`<circle cx="${x}" cy="${y}" r="15" fill="${c}" opacity=".18"/>`;
  s+=`<circle data-i="${i}" cx="${x}" cy="${y}" r="${r}" fill="${c}" stroke="#0d0b0a" stroke-width="1.5" style="cursor:pointer"/>`});
 // camera view + drone
 const me=P[cur]||[W/2,H/2];
 if(D.footprint>0)s+=`<circle cx="${me[0]}" cy="${me[1]}" r="${D.footprint*k}" fill="rgba(255,122,47,.07)" stroke="rgba(255,122,47,.45)" stroke-width="1.5" stroke-dasharray="3 5"/>`;
 s+=`<circle class="pulse" cx="${me[0]}" cy="${me[1]}" r="14" fill="none" stroke="#ff7a2f" stroke-width="2"/>`;
 s+=`<g transform="translate(${me[0]},${me[1]}) rotate(${D.yaw})"><polygon points="0,-15 10,11 0,6 -10,11" fill="#fff" stroke="#ff7a2f" stroke-width="2.5" stroke-linejoin="round"/></g>`;
 svg.innerHTML=s;
 const L=nice(110/k);document.getElementById('bar').style.width=(L*k)+'px';document.getElementById('scalet').textContent=L>=1000?(L/1000)+' km':L+' m'}
svg.addEventListener('wheel',e=>{e.preventDefault();const f=e.deltaY<0?1.2:1/1.2;const r=svg.getBoundingClientRect();const mx=e.clientX-r.left,my=e.clientY-r.top;
 tx=mx-(mx-tx)*f;ty=my-(my-ty)*f;k*=f;save();render()},{passive:false});
let drag=null;svg.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,tx,ty};svg.setPointerCapture(e.pointerId)});
svg.addEventListener('pointermove',e=>{if(drag){tx=drag.tx+e.clientX-drag.x;ty=drag.ty+e.clientY-drag.y;render()}
 else{const t=e.target.dataset&&e.target.dataset.i;if(t!==undefined){const d=D.targets[+t];const r=document.getElementById('wrap').getBoundingClientRect();
  tip.innerHTML=`<b>#${d.id}</b> ${d.n}<br>${d.e===null?'':'Position error: '+d.e+' cm'}`;tip.style.display='block';tip.style.left=Math.min(e.clientX-r.left+14,W-190)+'px';tip.style.top=(e.clientY-r.top+14)+'px'}else tip.style.display='none'}});
svg.addEventListener('pointerup',()=>{drag=null;save()});svg.addEventListener('pointerleave',()=>{tip.style.display='none'});
function zoom(f){tx=W/2-(W/2-tx)*f;ty=H/2-(H/2-ty)*f;k*=f;save();render()}
document.getElementById('zin').onclick=()=>zoom(1.4);document.getElementById('zout').onclick=()=>zoom(1/1.4);
document.getElementById('zfit').onclick=()=>{fit();save();render()};document.getElementById('zme').onclick=()=>{centreDrone();save();render()};
// overlays
document.getElementById('name').textContent=D.name;
const st=document.getElementById('state');st.textContent=D.state;st.className='pill '+(D.state==='PLAYING'?'play':D.state==='PAUSED'?'pause':'');
document.getElementById('frame').textContent=D.frame+' / '+D.frames;document.getElementById('time').textContent=D.time;document.getElementById('alt').textContent=D.alt;
document.getElementById('legend').innerHTML=D.legend.map(l=>`<div><i style="background:${l[1]}"></i>${l[0]}<span>${l[2]}</span></div>`).join('')+
 `<div style="margin-top:2px;color:#9a9189"><i style="background:rgba(255,122,47,.5);border-radius:3px"></i>Camera view (approx.)</div>`;
document.getElementById('needle').setAttribute('transform','rotate('+D.yaw+')');
let tk='';for(let a=0;a<360;a+=30){tk+=`<line x1="0" y1="-52" x2="0" y2="-47" transform="rotate(${a})" stroke="rgba(255,255,255,.3)"/>`}document.getElementById('ticks').innerHTML=tk;
window.addEventListener('resize',()=>{render()});
fit();if(!load()&&D.follow){centreDrone()}else if(D.follow){centreDrone()}render();
</script></body></html>
"""


def show_html(doc, height):
    """Embed a self-contained HTML page. st.iframe replaces components.html in current Streamlit versions."""
    if hasattr(st, "iframe"):
        st.iframe(doc.strip(), height=height)
    else:
        import streamlit.components.v1 as components
        components.html(doc, height=height)


def render_map(geo, frame_idx, min_frame, tel_row, state_label, layer, follow):
    """Map card: drone path, catalog targets and the drone itself."""
    pos = max(0, min(len(geo["path"]) - 1, frame_idx - min_frame))
    alt = float(tel_row.get("Telemetry_Alt_AGL_m", 0) or 0)
    targets = []
    for t in geo["targets"]:
        if t["f"] is not None and t["f"] > frame_idx:
            continue                                  # not discovered yet at this point of the replay
        if layer == "Hotspots / Anomalies Only" and t["b"] == "panel":
            continue
        if layer == "Panels Only" and t["b"] != "panel":
            continue
        targets.append(t)
    counts = {}
    for t in targets:
        counts[t["b"]] = counts.get(t["b"], 0) + 1
    legend = [[CLASS_STYLE[b][0], CLASS_STYLE[b][1], str(counts.get(b, 0))] for b in CLASS_STYLE if counts.get(b, 0) or b == "hotspot"]
    data = {
        "path": geo["path"], "cur": pos, "targets": targets, "yaw": float(tel_row.get("Drone_Yaw_deg", 0) or 0) % 360,
        "colors": {b: c for b, (_, c) in CLASS_STYLE.items()}, "name": DRONE_NAME, "state": state_label,
        "frame": int(frame_idx), "frames": int(tel_row["_max_frame"]), "time": fmt_time(tel_row.get("Timestamp_s", 0)),
        "alt": f"{alt:.1f} m", "legend": legend, "follow": bool(follow),
        "footprint": round(alt * math.tan(math.radians(CAMERA_HALF_FOV_DEG)), 2) if alt > 0 else 0,
    }
    show_html(MAP_TEMPLATE.replace("__DATA__", json.dumps(data)), MAP_HEIGHT_PX)


# --------------------------------------------------------------------------- #
# Cards
# --------------------------------------------------------------------------- #


def sparkline(values, cursor, color=ACCENT, height=58):
    vals = [float(v) for v in values if pd.notna(v)]
    if len(vals) < 2:
        return ""
    step = max(1, len(vals) // 160)
    pts = vals[::step]
    lo, hi = min(pts), max(pts)
    span = (hi - lo) or 1.0
    w = 300.0
    xy = [(i * w / (len(pts) - 1), height - 6 - (v - lo) / span * (height - 14)) for i, v in enumerate(pts)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in xy)
    cx = max(0.0, min(1.0, cursor)) * w
    return one_line(f"""
    <svg viewBox="0 0 {w:.0f} {height}" width="100%" height="{height}" preserveAspectRatio="none">
      <defs><linearGradient id="sg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{color}" stop-opacity=".35"/>
      <stop offset="1" stop-color="{color}" stop-opacity="0"/></linearGradient></defs>
      <polygon points="0,{height} {line} {w:.0f},{height}" fill="url(#sg)"/>
      <polyline points="{line}" fill="none" stroke="{color}" stroke-width="1.8"/>
      <line x1="{cx:.1f}" y1="0" x2="{cx:.1f}" y2="{height}" stroke="#fff" stroke-opacity=".55" stroke-dasharray="3 3"/>
    </svg>""")


def status_card(progress, frame_idx, max_frame, tel_row, remaining_s, state_word):
    deg = progress * 3.6
    return one_line(f"""
    <div class="panel"><h4><b>◔</b>Mission status</h4>
      <div class="ring-row">
        <div class="ring" style="background:conic-gradient({ACCENT} {deg:.1f}deg, rgba(255,255,255,.09) 0)">
          <div class="inner"><b>{progress:.0f}%</b><small>COMPLETE</small></div></div>
        <div class="kv">
          <div><span>State</span><b>{esc(state_word)}</b></div>
          <div><span>Frame</span><b>{frame_idx} / {max_frame}</b></div>
          <div><span>Mission time</span><b>{fmt_time(tel_row['Timestamp_s'])}</b></div>
          <div><span>Time remaining</span><b>{fmt_time(remaining_s)}</b></div>
        </div></div></div>""")


def telemetry_card(tel_row, speed, alt_series, cursor):
    alt = float(tel_row["Telemetry_Alt_AGL_m"])
    true_alt = float(tel_row["True_Alt_AGL_m"])
    diff = alt - true_alt
    cls = "good" if abs(diff) < 0.5 else "warnc" if abs(diff) < 1.5 else "badc"
    yaw = float(tel_row["Drone_Yaw_deg"]) % 360
    speed_txt = f"{speed:.1f} m/s" if speed is not None else "n/a"
    return one_line(f"""
    <div class="panel"><h4><b>✈</b>Drone telemetry</h4>
      <div class="tiles">
        <div class="tile"><small>Altitude (AGL)</small><b>{alt:.1f} m</b>
          <em title="Reported altitude minus true altitude">vs true: <span class="{cls}">{diff:+.2f} m</span></em></div>
        <div class="tile"><small>Heading</small><b>{yaw:.0f}° {compass_word(yaw)}</b><em>Yaw from north</em></div>
        <div class="tile"><small>Ground speed</small><b>{speed_txt}</b><em>From position change</em></div>
        <div class="tile"><small>True altitude</small><b>{true_alt:.1f} m</b><em>Reference value</em></div>
      </div>
      <div class="spark-title"><span>Altitude over the mission</span><span>{alt:.1f} m now</span></div>
      {sparkline(alt_series, cursor)}</div>""")


def catalog_card(cat_df, frame_dets, cum_dets):
    total = len(cat_df)
    counts = {b: 0 for b in CLASS_STYLE}
    if "Class_Name" in cat_df.columns:
        for name in cat_df["Class_Name"]:
            counts[bucket(name)] += 1
    err = pd.to_numeric(cat_df.get("Position_Error_cm"), errors="coerce") if "Position_Error_cm" in cat_df.columns else pd.Series(dtype=float)
    mean_err = float(err.mean()) if len(err.dropna()) else float("nan")
    max_err = float(err.max()) if len(err.dropna()) else float("nan")
    err_cls = "good" if mean_err < 5 else "warnc" if mean_err < 15 else "badc"
    mean_txt = "n/a" if math.isnan(mean_err) else f"{mean_err:.2f} cm"
    max_txt = "" if math.isnan(max_err) else f"worst {max_err:.1f} cm"
    bar = "".join(
        f'<div style="width:{100 * n / total:.2f}%;background:{CLASS_STYLE[b][1]}"></div>' for b, n in counts.items() if n and total
    )
    legend = "".join(
        f'<span><i style="background:{CLASS_STYLE[b][1]}"></i>{CLASS_STYLE[b][0]} <b style="color:{INK}">{n}</b></span>'
        for b, n in counts.items() if n
    )
    return one_line(f"""
    <div class="panel"><h4><b>◎</b>Catalog &amp; detections</h4>
      <div class="tiles">
        <div class="tile"><small>Cataloged assets</small><b>{total}</b><em>Unique panels and defects</em></div>
        <div class="tile"><small>Hotspots</small><b style="color:{ACCENT}">{counts['hotspot']}</b><em>Need a closer look</em></div>
        <div class="tile"><small>Seen in this frame</small><b>{len(frame_dets)}</b><em>{len(cum_dets)} detections so far</em></div>
        <div class="tile"><small>Mean position error</small><b class="{err_cls}">{mean_txt}</b><em>{max_txt}</em></div>
      </div>
      <div class="spark-title"><span>What the catalog contains</span><span></span></div>
      <div class="stack">{bar}</div><div class="legend">{legend}</div></div>""")


def timeline(progress):
    marks = [(0, "Start"), (25, "25%"), (50, "Halfway"), (75, "75%"), (100, "Finish")]
    nodes = "".join(
        f'<div class="step {"now" if (i < len(marks) - 1 and p <= progress < marks[i + 1][0]) or (p == 100 and progress >= 100) else "done" if progress > p else ""}">'
        f'<div class="node"></div><span>{label}</span></div>'
        for i, (p, label) in enumerate(marks)
    )
    return one_line(f'<div class="timeline"><div class="fill" style="width:{min(progress, 100):.1f}%"></div>{nodes}</div>')


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

try:
    gt_df, tel_df, det_df, cat_df = load_mission_data()
except FileNotFoundError as exc:
    st.error(f"Missing CSV file in project folder: {exc.filename}. Place all 4 CSV files next to dashboard.py.")
    st.stop()

min_frame, max_frame = int(tel_df["Frame_Index"].min()), int(tel_df["Frame_Index"].max())

# ---- replay state (the slider key is the single source of truth) ----
if "frame_slider" not in st.session_state:
    st.session_state.frame_slider = min_frame
if "playing" not in st.session_state:
    st.session_state.playing = False
if st.session_state.pop("_advance", False):        # autoplay step, applied BEFORE the slider is created
    st.session_state.frame_slider = min(max_frame, int(st.session_state.frame_slider) + 1)
st.session_state.frame_slider = max(min_frame, min(max_frame, int(st.session_state.frame_slider)))


def _go(delta=None, to=None):
    cur = int(st.session_state.frame_slider)
    new = to if to is not None else cur + delta
    st.session_state.frame_slider = max(min_frame, min(max_frame, new))
    if to is not None or (delta and new <= min_frame):
        st.session_state.playing = False


def _toggle_play():
    if st.session_state.frame_slider >= max_frame:
        st.session_state.frame_slider = min_frame
    st.session_state.playing = not st.session_state.playing


# ---- sidebar ----
st.sidebar.markdown("### Replay")
b1, b2, b3, b4 = st.sidebar.columns(4)
b1.button("⏮", help="Back to the start", on_click=_go, kwargs={"to": min_frame}, use_container_width=True)
b2.button("◀", help="One frame back", on_click=_go, kwargs={"delta": -1}, use_container_width=True)
b3.button("⏸" if st.session_state.playing else "▶", help="Play / pause", on_click=_toggle_play, use_container_width=True)
b4.button("▶|", help="One frame forward", on_click=_go, kwargs={"delta": 1}, use_container_width=True)
st.sidebar.slider("Frame", min_value=min_frame, max_value=max_frame, key="frame_slider")
step_delay = st.sidebar.slider("Seconds per frame", 0.2, 2.0, 0.5, 0.1, help="Lower is faster")
st.sidebar.markdown("### Map")
map_filter = st.sidebar.radio("Show on map", ["All Catalog Targets", "Hotspots / Anomalies Only", "Panels Only"], label_visibility="collapsed")
follow_drone = st.sidebar.toggle("Keep the drone centred", value=False)

frame_idx = int(st.session_state.frame_slider)
st.session_state.frame_idx = frame_idx            # kept for any code that still reads it

# ---- current frame data ----
row_idx = (tel_df["Frame_Index"] - frame_idx).abs().idxmin()
current_tel = tel_df.loc[row_idx].copy()
current_tel["_max_frame"] = max_frame
frame_dets = det_df[det_df["Frame_Index"] == frame_idx]
cum_dets = det_df[det_df["Frame_Index"] <= frame_idx]
total_frames = max(1, max_frame - min_frame + 1)
progress = 100.0 * (frame_idx - min_frame + 1) / total_frames
t_now = float(current_tel["Timestamp_s"])
t_end = float(pd.to_numeric(tel_df["Timestamp_s"], errors="coerce").max())
playing = bool(st.session_state.playing)
state_label = "PLAYING" if playing else ("FINISHED" if frame_idx >= max_frame else "PAUSED")

# ---- header ----
st.markdown(one_line(f"""
<div class="topbar">
  <div class="brand"><div class="logo">☀️</div>
    <div><h1>Solar Farm Mission Monitor</h1><p>Real-time mission control · replay of recorded mission data</p></div></div>
  <div class="chips">
    <div class="chip {'live' if playing else 'paused'}"><span class="dot"></span>{state_label.title()}</div>
    <div class="chip">🛸 {esc(DRONE_NAME)}</div>
    <div class="chip">⏱ {fmt_time(t_now)} / {fmt_time(t_end)}</div>
    <div class="chip">🎞 Frame {frame_idx}/{max_frame}</div>
  </div>
</div>"""), unsafe_allow_html=True)

tab0, tab1, tab2, tab3, tab4 = st.tabs([
    "🗺️ Overview",
    "🤖 Module A · Detections",
    "🧭 Module B · Geolocation",
    "🛸 Module C · Scanner & Telemetry",
    "🗄️ Backup & Analytics",
])

with tab0:
    try:
        geo = build_geo(
            tuple((c, len(tel_df), len(cat_df)) for c in (tel_df.columns.tolist() + cat_df.columns.tolist())),
            tel_df, cat_df,
        )
        if geo.get("error"):
            st.markdown(one_line(f"""<div class="notice"><b>The map needs latitude and longitude columns.</b><br>
              I could not find them in the telemetry CSV. Columns found: {esc(', '.join(geo['columns']))}.<br>
              Set <code>COLUMN_OVERRIDES = {{"tel_lat": "...", "tel_lon": "..."}}</code> near the top of dashboard.py.</div>"""),
                        unsafe_allow_html=True)
            speed = None
        else:
            render_map(geo, frame_idx, min_frame, current_tel, state_label, map_filter, follow_drone)
            speed = geo["speed"][max(0, min(len(geo["speed"]) - 1, frame_idx - min_frame))]
            if not geo["targets"]:
                st.caption("No latitude/longitude columns were found in the catalog CSV, so catalog targets are not drawn on the map. "
                           "Set COLUMN_OVERRIDES {'cat_lat': ..., 'cat_lon': ...} in dashboard.py if they exist under another name.")
    except Exception as e:  # keep the rest of the page alive
        st.error(f"Map unavailable: {e}")
        speed = None

    st.markdown(timeline(progress), unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(status_card(progress, frame_idx, max_frame, current_tel, max(0.0, t_end - t_now), state_label.title()), unsafe_allow_html=True)
    with c2:
        st.markdown(telemetry_card(current_tel, speed, tel_df["Telemetry_Alt_AGL_m"].tolist(),
                                   (frame_idx - min_frame) / max(1, max_frame - min_frame)), unsafe_allow_html=True)
    with c3:
        st.markdown(catalog_card(cat_df, frame_dets, cum_dets), unsafe_allow_html=True)
    with st.expander("How to read this page"):
        st.markdown(one_line("""<div class="help">
        <b>Map</b> – the orange line is where the drone has flown, the dashed line is what is left. The white arrow is the drone and points the way it faces.
        The faint orange circle is roughly what the camera sees. Dots are the panels and defects found so far; hover a dot for details.
        Scroll to zoom, drag to move, ◎ centres on the drone.<br>
        <b>Altitude vs true</b> – how far the drone's own altitude reading is from the real altitude. Green is under 0.5 m.<br>
        <b>Position error</b> – how far a catalog entry is from where the target really is. Smaller is better.<br>
        <b>Hotspot</b> – a panel area that is much hotter than its neighbours and should be checked on site.</div>"""), unsafe_allow_html=True)

with tab1:
    try:
        render_module_a_section(frame_dets=frame_dets, cum_dets=cum_dets, frame_idx=frame_idx)
    except Exception as e:
        st.error(f"Module A unavailable: {e}")
        st.warning("Please refer to the Backup Data & Analytics tab.")

with tab2:
    try:
        render_module_b_section(cat_df=cat_df, gt_df=gt_df, tel_df=tel_df, frame_idx=frame_idx, map_filter=map_filter)
    except Exception as e:
        st.error(f"Module B unavailable: {e}")
        st.warning("Please refer to the Backup Data & Analytics tab.")

with tab3:
    try:
        render_module_c_section(tel_df=tel_df, frame_idx=frame_idx)
    except Exception as e:
        st.error(f"Module C unavailable: {e}")
        st.warning("Please refer to the Backup Data & Analytics tab.")

with tab4:
    render_backup_data_section()

# ---- autoplay: advance one frame, then rerun ----
if st.session_state.playing:
    if frame_idx < max_frame:
        time.sleep(step_delay)
        st.session_state["_advance"] = True
        st.rerun()
    else:
        st.session_state.playing = False
        st.rerun()
