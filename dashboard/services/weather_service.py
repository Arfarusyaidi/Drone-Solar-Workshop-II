"""
weather_service.py - Offline-Safe Keyless Pre-Flight Weather Service
====================================================================
100% pure Python 3.10+ standard library (verified by AST purity tests).

Queries Open-Meteo's keyless forecast API for site wind, gusts, precipitation,
cloud cover, shortwave solar irradiance, and ambient temperature with an
in-memory TTL cache and strict timeout degradation to `OFFLINE` so exhibition
or field Wi-Fi drops never block or crash the GCS dashboard.
"""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Mapping, Optional, Tuple


OPEN_METEO_ENDPOINT = "https://api.open-meteo.com/v1/forecast"
WEATHER_SOURCE = "open-meteo"

# UAV pre-flight weather limits (m/s and mm/h)
WIND_CAUTION_MPS = 8.0
WIND_NOGO_MPS = 11.0
GUST_CAUTION_MPS = 11.0
GUST_NOGO_MPS = 14.0
PRECIP_CAUTION_MM = 0.0
PRECIP_NOGO_MM = 0.2

_CACHE_LOCK = threading.Lock()
_WEATHER_CACHE: Dict[Tuple[float, float], Tuple[float, Dict[str, Any]]] = {}


def clear_weather_cache() -> None:
    """Clear the process-local site weather TTL cache."""
    with _CACHE_LOCK:
        _WEATHER_CACHE.clear()


def _to_finite_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def classify_flight_weather(
    wind_mps: Optional[float],
    gust_mps: Optional[float],
    precip_mm: Optional[float],
) -> Tuple[str, str]:
    """
    Classify UAV flight weather into (status, reason):
      - OFFLINE : all inputs are None / non-finite
      - NO-GO   : wind > 11 m/s OR gust > 14 m/s OR precip > 0.2 mm
      - CAUTION : wind in (8, 11] m/s OR gust in (11, 14] m/s OR precip in (0, 0.2] mm
      - GO      : wind <= 8 m/s, gust <= 11 m/s, precip <= 0.0 mm
    """
    wind = _to_finite_float(wind_mps)
    gust = _to_finite_float(gust_mps)
    precip = _to_finite_float(precip_mm)

    if wind is None and gust is None and precip is None:
        return "OFFLINE", "Weather telemetry unavailable (offline)."

    nogo_reasons = []
    if precip is not None and precip > PRECIP_NOGO_MM:
        nogo_reasons.append(f"precipitation {precip:.2f} mm exceeds {PRECIP_NOGO_MM:.1f} mm limit")
    if wind is not None and wind > WIND_NOGO_MPS:
        nogo_reasons.append(f"wind {wind:.1f} m/s exceeds {WIND_NOGO_MPS:.1f} m/s limit")
    if gust is not None and gust > GUST_NOGO_MPS:
        nogo_reasons.append(f"gust {gust:.1f} m/s exceeds {GUST_NOGO_MPS:.1f} m/s limit")
    if nogo_reasons:
        return "NO-GO", "NO-GO: " + "; ".join(nogo_reasons) + "."

    caution_reasons = []
    if precip is not None and precip > PRECIP_CAUTION_MM:
        caution_reasons.append(f"light precipitation {precip:.2f} mm")
    if wind is not None and wind > WIND_CAUTION_MPS:
        caution_reasons.append(f"elevated wind {wind:.1f} m/s")
    if gust is not None and gust > GUST_CAUTION_MPS:
        caution_reasons.append(f"elevated gusts {gust:.1f} m/s")
    if caution_reasons:
        return "CAUTION", "CAUTION: " + "; ".join(caution_reasons) + "."

    parts = []
    if wind is not None:
        parts.append(f"wind {wind:.1f} m/s")
    if gust is not None:
        parts.append(f"gust {gust:.1f} m/s")
    if precip is not None:
        parts.append(f"precip {precip:.1f} mm")
    detail = ", ".join(parts) if parts else "nominal"
    return "GO", f"Flight weather nominal ({detail})."


def _default_http_getter(url: str, timeout_s: float) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "SolarScoutAI-GCS/1.0",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=max(0.2, float(timeout_s))) as resp:
        return resp.read()


def _offline_result(reason: str, *, fetched_at: float) -> Dict[str, Any]:
    return {
        "ok": False,
        "status": "OFFLINE",
        "reason": str(reason),
        "wind_speed_mps": None,
        "wind_gust_mps": None,
        "precipitation_mm": None,
        "cloud_cover_pct": None,
        "shortwave_radiation_wm2": None,
        "temperature_c": None,
        "fetched_at": float(fetched_at),
        "cached": False,
        "source": WEATHER_SOURCE,
    }


def _pick_metric(container: Mapping[str, Any], *keys: str) -> Optional[float]:
    for key in keys:
        if key in container:
            val = _to_finite_float(container.get(key))
            if val is not None:
                return val
    return None


def _build_open_meteo_url(lat: float, lon: float) -> str:
    params = urllib.parse.urlencode(
        {
            "latitude": f"{lat:.5f}",
            "longitude": f"{lon:.5f}",
            "current": (
                "temperature_2m,precipitation,cloud_cover,"
                "wind_speed_10m,wind_gusts_10m,shortwave_radiation"
            ),
            "wind_speed_unit": "ms",
            "timezone": "auto",
        }
    )
    return f"{OPEN_METEO_ENDPOINT}?{params}"


def fetch_site_weather(
    lat: float,
    lon: float,
    *,
    timeout_s: float = 2.5,
    ttl_s: float = 600.0,
    force_refresh: bool = False,
    http_getter: Optional[Callable[[str, float], bytes]] = None,
) -> Dict[str, Any]:
    """
    Fetch current site weather from Open-Meteo with TTL caching and offline safety.

    Never raises on network, timeout, or malformed JSON errors; degrades cleanly to
    `{"ok": False, "status": "OFFLINE", ...}`.
    """
    now = time.time()
    lat_f = _to_finite_float(lat)
    lon_f = _to_finite_float(lon)
    if lat_f is None or lon_f is None or not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
        return _offline_result(f"Invalid site coordinates: ({lat}, {lon}).", fetched_at=now)

    cache_key = (round(lat_f, 3), round(lon_f, 3))
    ttl_f = max(0.0, float(ttl_s))
    if not force_refresh and ttl_f > 0.0:
        with _CACHE_LOCK:
            cached_entry = _WEATHER_CACHE.get(cache_key)
            if cached_entry is not None:
                cached_ts, cached_payload = cached_entry
                if (now - cached_ts) <= ttl_f:
                    out = dict(cached_payload)
                    out["cached"] = True
                    return out

    url = _build_open_meteo_url(lat_f, lon_f)
    getter = http_getter or _default_http_getter
    try:
        raw_bytes = getter(url, float(timeout_s))
        if isinstance(raw_bytes, str):
            raw_text = raw_bytes
        else:
            raw_text = bytes(raw_bytes).decode("utf-8")
        payload = json.loads(raw_text)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, TypeError, UnicodeDecodeError) as exc:
        return _offline_result(f"Open-Meteo unavailable: {exc}", fetched_at=now)
    except Exception as exc:
        return _offline_result(f"Weather fetch failed: {exc}", fetched_at=now)

    if not isinstance(payload, Mapping):
        return _offline_result("Malformed Open-Meteo response (expected JSON object).", fetched_at=now)

    current = payload.get("current")
    if not isinstance(current, Mapping):
        current = payload.get("current_weather")
    if not isinstance(current, Mapping):
        return _offline_result("Open-Meteo response missing 'current' weather block.", fetched_at=now)

    wind_mps = _pick_metric(current, "wind_speed_10m", "windspeed_10m", "windspeed", "wind_speed_mps")
    gust_mps = _pick_metric(current, "wind_gusts_10m", "windgusts_10m", "wind_gust_mps")
    precip_mm = _pick_metric(current, "precipitation", "precipitation_mm")
    cloud_pct = _pick_metric(current, "cloud_cover", "cloudcover", "cloud_cover_pct")
    irradiance_wm2 = _pick_metric(current, "shortwave_radiation", "shortwave_radiation_wm2")
    temp_c = _pick_metric(current, "temperature_2m", "temperature", "temperature_c")

    status, reason = classify_flight_weather(wind_mps, gust_mps, precip_mm)
    if status == "OFFLINE":
        return _offline_result("Open-Meteo payload contained no usable wind/precip metrics.", fetched_at=now)

    result: Dict[str, Any] = {
        "ok": True,
        "status": status,
        "reason": reason,
        "wind_speed_mps": round(wind_mps, 2) if wind_mps is not None else None,
        "wind_gust_mps": round(gust_mps, 2) if gust_mps is not None else None,
        "precipitation_mm": round(precip_mm, 2) if precip_mm is not None else None,
        "cloud_cover_pct": round(cloud_pct, 1) if cloud_pct is not None else None,
        "shortwave_radiation_wm2": round(irradiance_wm2, 1) if irradiance_wm2 is not None else None,
        "temperature_c": round(temp_c, 1) if temp_c is not None else None,
        "fetched_at": float(now),
        "cached": False,
        "source": WEATHER_SOURCE,
    }

    if ttl_f > 0.0:
        with _CACHE_LOCK:
            _WEATHER_CACHE[cache_key] = (now, dict(result))

    return result
