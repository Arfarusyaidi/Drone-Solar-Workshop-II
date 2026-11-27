"""
module_b_georeference.py — Module B: Video Tracking & Geospatial Target Projection
====================================================================================
Integrates with REOLA's localization output to perform:
  1. Camera intrinsic model & lens undistortion.
  2. Direct georeferencing via ray–ground-plane intersection
     (Pixel → Camera → Gimbal/Body → NED → Lat/Lon).
  3. Real-world dimension estimation (GSD-based & oblique-corrected).
  4. Multi-object tracking integration (BoT-SORT / ByteTrack via BoxMOT).
  5. Spatial deduplication via cKDTree.
  6. GIS export (GeoJSON, KML).

Reference: Module B of "Autonomous Drone-based System for Solar Farm
Inspection and Geolocation" — UTeM Workshop 2.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

logger = logging.getLogger("module_b")


# ══════════════════════════════════════════════════════════════════════
# 1. Camera Intrinsic Model
# ══════════════════════════════════════════════════════════════════════

@dataclass
class CameraIntrinsics:
    """
    Pinhole camera intrinsic parameters.

    Attributes:
        fx, fy:   Focal length in pixels.
        cx, cy:   Principal point (image center).
        dist:     Distortion coefficients [k1, k2, p1, p2, k3].
        sensor_width_mm:  Physical sensor width (for GSD calculation).
        focal_length_mm:  Physical focal length (for GSD calculation).
        image_w:  Image width in pixels.
        image_h:  Image height in pixels.
    """
    fx: float
    fy: float
    cx: float
    cy: float
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))
    sensor_width_mm: float = 13.2    # DJI Mini 3 Pro default
    focal_length_mm: float = 6.72    # DJI Mini 3 Pro default
    image_w: int = 4032
    image_h: int = 3024

    @property
    def K(self) -> np.ndarray:
        """3×3 intrinsic matrix."""
        return np.array([
            [self.fx, 0.0,     self.cx],
            [0.0,     self.fy, self.cy],
            [0.0,     0.0,     1.0    ],
        ], dtype=np.float64)

    @classmethod
    def from_json(cls, path: str | Path) -> "CameraIntrinsics":
        """Load calibration from a JSON file."""
        with open(path) as f:
            d = json.load(f)
        return cls(
            fx=d["fx"], fy=d["fy"], cx=d["cx"], cy=d["cy"],
            dist=np.array(d.get("dist", [0, 0, 0, 0, 0]), dtype=np.float64),
            sensor_width_mm=d.get("sensor_width_mm", 13.2),
            focal_length_mm=d.get("focal_length_mm", 6.72),
            image_w=d.get("image_w", 4032),
            image_h=d.get("image_h", 3024),
        )

    def save_json(self, path: str | Path) -> None:
        """Save calibration to a JSON file."""
        d = {
            "fx": self.fx, "fy": self.fy,
            "cx": self.cx, "cy": self.cy,
            "dist": self.dist.tolist(),
            "sensor_width_mm": self.sensor_width_mm,
            "focal_length_mm": self.focal_length_mm,
            "image_w": self.image_w,
            "image_h": self.image_h,
        }
        with open(path, "w") as f:
            json.dump(d, f, indent=2)

    @classmethod
    def from_physical(
        cls,
        focal_length_mm: float,
        sensor_width_mm: float,
        image_w: int,
        image_h: int,
        dist: np.ndarray | None = None,
    ) -> "CameraIntrinsics":
        """
        Compute intrinsics from physical camera specs.
        fx = focal_length_mm / (sensor_width_mm / image_w)
        """
        pixel_size_mm = sensor_width_mm / image_w
        fx = fy = focal_length_mm / pixel_size_mm
        cx = image_w / 2.0
        cy = image_h / 2.0
        return cls(
            fx=fx, fy=fy, cx=cx, cy=cy,
            dist=dist if dist is not None else np.zeros(5),
            sensor_width_mm=sensor_width_mm,
            focal_length_mm=focal_length_mm,
            image_w=image_w, image_h=image_h,
        )


# ══════════════════════════════════════════════════════════════════════
# 2. Direct Georeferencer (Pixel → GPS)
# ══════════════════════════════════════════════════════════════════════

@dataclass
class DronePose:
    """
    Full drone pose — either from REOLA or from GPS/IMU telemetry.

    Attributes:
        lat, lon:           Drone GPS position (degrees).
        altitude_m:         Altitude above ground level (metres).
        heading_deg:        Drone yaw / heading (clockwise from North).
        pitch_deg:          Drone body pitch (positive = nose up).
        roll_deg:           Drone body roll (positive = right wing down).
        gimbal_yaw_deg:     Gimbal yaw relative to body.
        gimbal_pitch_deg:   Gimbal pitch relative to body (−90 = nadir).
        gimbal_roll_deg:    Gimbal roll relative to body.
    """
    lat: float
    lon: float
    altitude_m: float
    heading_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    gimbal_yaw_deg: float = 0.0
    gimbal_pitch_deg: float = -90.0   # Default nadir
    gimbal_roll_deg: float = 0.0


class DirectGeoreferencer:
    """
    Full 5-step pixel-to-GPS transformation pipeline:

    Step 1: Pixel (u, v) → undistorted → camera-frame ray d_cam
    Step 2: d_cam → gimbal rotation → d_body
    Step 3: d_body → drone attitude rotation → d_NED
    Step 4: Ray–ground-plane intersection → (N, E) offset
    Step 5: NED offset → geodetic (lat, lon)
    """

    R_EARTH: float = 6_371_000.0   # metres

    def __init__(self, camera: CameraIntrinsics):
        self.cam = camera

    # ── Step 1: Pixel → Camera Ray ────────────────────────────────────

    def _pixel_to_camera_ray(self, u: float, v: float) -> np.ndarray:
        """
        Undistort pixel (u, v) and compute normalised ray in camera frame.
        Camera convention: +Z = optical axis (forward), +X = right, +Y = down.
        """
        # Undistort the pixel using OpenCV
        pts = np.array([[[u, v]]], dtype=np.float64)
        undist = cv2.undistortPoints(pts, self.cam.K, self.cam.dist, P=self.cam.K)
        u_c, v_c = undist[0, 0]

        # Ray direction in camera frame
        d_cam = np.linalg.inv(self.cam.K) @ np.array([u_c, v_c, 1.0])
        d_cam /= np.linalg.norm(d_cam)
        return d_cam

    # ── Step 2: Camera → Body (gimbal rotation) ──────────────────────

    @staticmethod
    def _camera_to_body(
        d_cam: np.ndarray,
        gimbal_yaw: float,
        gimbal_pitch: float,
        gimbal_roll: float,
    ) -> np.ndarray:
        """Apply gimbal rotation (ZYX Euler convention)."""
        R_gimbal = R.from_euler(
            "ZYX", [gimbal_yaw, gimbal_pitch, gimbal_roll], degrees=True,
        )
        return R_gimbal.apply(d_cam)

    # ── Step 3: Body → NED (drone attitude) ──────────────────────────

    @staticmethod
    def _body_to_ned(
        d_body: np.ndarray,
        heading: float,
        pitch: float,
        roll: float,
    ) -> np.ndarray:
        """Apply drone body → NED rotation (ZYX Euler)."""
        R_body2ned = R.from_euler(
            "ZYX", [heading, pitch, roll], degrees=True,
        )
        return R_body2ned.apply(d_body)

    # ── Step 4: Ray–ground intersection ──────────────────────────────

    @staticmethod
    def _ray_ground_intersection(
        d_ned: np.ndarray, altitude_m: float,
    ) -> Optional[tuple[float, float]]:
        """
        Intersect the ray with the flat ground plane (Down = 0).
        Drone is at NED origin with D = -altitude.

        Returns (N, E) offset in metres, or None if ray doesn't hit ground.
        """
        # In NED, drone position is (0, 0, -altitude)
        # Ground plane is D = 0
        # Ray: P = (0, 0, -alt) + t * d_ned
        # Ground: P_D = 0  →  t = altitude / d_ned[2]
        if d_ned[2] < 1e-6:
            return None   # ray points upward or parallel to ground

        t = altitude_m / d_ned[2]
        N = t * d_ned[0]
        E = t * d_ned[1]
        return N, E

    # ── Step 5: NED offset → Geodetic ────────────────────────────────

    def _ned_to_latlon(
        self, N: float, E: float, lat0: float, lon0: float,
    ) -> tuple[float, float]:
        """Convert local NED offset to geodetic coordinates."""
        lat = lat0 + math.degrees(N / self.R_EARTH)
        lon = lon0 + math.degrees(
            E / (self.R_EARTH * math.cos(math.radians(lat0)))
        )
        return lat, lon

    # ── Full pipeline ─────────────────────────────────────────────────

    def pixel_to_gps(
        self, u: float, v: float, pose: DronePose,
    ) -> Optional[tuple[float, float]]:
        """
        Convert pixel (u, v) to GPS (lat, lon) using the full 5-step pipeline.

        Args:
            u, v:  Pixel coordinates in the image.
            pose:  DronePose with GPS, altitude, attitude, and gimbal angles.

        Returns:
            (latitude, longitude) in degrees, or None if ray misses ground.
        """
        # Step 1
        d_cam = self._pixel_to_camera_ray(u, v)

        # Step 2
        d_body = self._camera_to_body(
            d_cam, pose.gimbal_yaw_deg, pose.gimbal_pitch_deg, pose.gimbal_roll_deg,
        )

        # Step 3
        d_ned = self._body_to_ned(
            d_body, pose.heading_deg, pose.pitch_deg, pose.roll_deg,
        )

        # Step 4
        result = self._ray_ground_intersection(d_ned, pose.altitude_m)
        if result is None:
            return None
        N, E = result

        # Step 5
        lat, lon = self._ned_to_latlon(N, E, pose.lat, pose.lon)
        return lat, lon

    def bbox_corners_to_gps(
        self,
        x1: float, y1: float, x2: float, y2: float,
        pose: DronePose,
    ) -> Optional[list[tuple[float, float]]]:
        """
        Project all 4 bounding box corners to GPS.
        Returns list of (lat, lon) for [TL, TR, BR, BL], or None on failure.
        """
        corners_px = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        gps_corners = []
        for u, v in corners_px:
            result = self.pixel_to_gps(u, v, pose)
            if result is None:
                return None
            gps_corners.append(result)
        return gps_corners


# ══════════════════════════════════════════════════════════════════════
# 3. Dimension Estimator
# ══════════════════════════════════════════════════════════════════════

class DimensionEstimator:
    """
    Estimates real-world dimensions of detected objects from bounding
    boxes, using either GSD-based (nadir) or oblique-corrected methods.
    """

    def __init__(self, camera: CameraIntrinsics, georef: DirectGeoreferencer):
        self.cam = camera
        self.georef = georef

    def estimate_nadir(
        self,
        bbox_w_px: float,
        bbox_h_px: float,
        altitude_m: float,
    ) -> tuple[float, float, float]:
        """
        Fast GSD-based estimation (accurate only for nadir / near-nadir).

        GSD = (H × sensor_width) / (focal_length × image_width)

        Returns:
            (width_m, height_m, gsd_m_per_px)
        """
        gsd = (
            (altitude_m * self.cam.sensor_width_mm)
            / (self.cam.focal_length_mm * self.cam.image_w)
        )
        return bbox_w_px * gsd, bbox_h_px * gsd, gsd

    def estimate_oblique(
        self,
        x1: float, y1: float, x2: float, y2: float,
        pose: DronePose,
    ) -> Optional[tuple[float, float]]:
        """
        Oblique-corrected estimation by projecting all 4 bbox corners
        to GPS and computing haversine distances.

        Returns:
            (width_m, height_m) or None if projection fails.
        """
        corners = self.georef.bbox_corners_to_gps(x1, y1, x2, y2, pose)
        if corners is None:
            return None

        tl, tr, br, bl = corners
        width_m = _haversine(tl[0], tl[1], tr[0], tr[1])
        height_m = _haversine(tl[0], tl[1], bl[0], bl[1])
        return width_m, height_m

    def estimate(
        self,
        x1: float, y1: float, x2: float, y2: float,
        pose: DronePose,
    ) -> tuple[float, float]:
        """
        Auto-select method: use oblique-corrected if gimbal pitch > -80°,
        otherwise use fast GSD-based.
        """
        if pose.gimbal_pitch_deg > -80.0:
            result = self.estimate_oblique(x1, y1, x2, y2, pose)
            if result is not None:
                return result

        w, h, _ = self.estimate_nadir(
            x2 - x1, y2 - y1, pose.altitude_m,
        )
        return w, h


# ══════════════════════════════════════════════════════════════════════
# 4. Tracked Object Data Model
# ══════════════════════════════════════════════════════════════════════

@dataclass
class GeoTrackedObject:
    """A single geolocated tracked object."""
    track_id: int
    class_name: str
    confidence: float
    latitude: float
    longitude: float
    width_m: float
    height_m: float
    frame_idx: int
    timestamp: str = ""
    bbox: tuple[float, float, float, float] = (0, 0, 0, 0)
    defect_status: str = "normal"


# ══════════════════════════════════════════════════════════════════════
# 5. Multi-Object Tracker Integration
# ══════════════════════════════════════════════════════════════════════

class TrackerBridge:
    """
    Bridges Module A detections → BoT-SORT / ByteTrack tracking →
    Module B georeferencing.

    This class wraps BoxMOT's BoT-SORT tracker and produces
    GeoTrackedObject instances with GPS coordinates.
    """

    CLASS_MAP: dict[int, str] = {
        0: "solar_panel",
        1: "defect_hotspot",
        2: "equipment",
        3: "damage",
        4: "inverter",
        5: "transformer",
    }

    def __init__(
        self,
        camera: CameraIntrinsics,
        tracker_type: str = "botsort",
    ):
        """
        Args:
            camera:        Camera intrinsic parameters.
            tracker_type:  "botsort" or "bytetrack".
        """
        self.camera = camera
        self.georef = DirectGeoreferencer(camera)
        self.dim_est = DimensionEstimator(camera, self.georef)
        self.tracker_type = tracker_type
        self._tracker = None
        self._init_tracker()

    def _init_tracker(self) -> None:
        """Initialize the BoxMOT tracker."""
        try:
            if self.tracker_type == "botsort":
                from boxmot import BoTSORT
                self._tracker = BoTSORT(
                    reid_weights=None,
                    device="cpu",
                    track_high_thresh=0.5,
                    track_low_thresh=0.1,
                    new_track_thresh=0.6,
                    track_buffer=60,
                    match_thresh=0.7,
                    cmc_method="orb",
                    fp16=False,
                )
            elif self.tracker_type == "bytetrack":
                from boxmot import BYTETracker
                self._tracker = BYTETracker(
                    track_high_thresh=0.5,
                    track_low_thresh=0.1,
                    new_track_thresh=0.6,
                    track_buffer=60,
                    match_thresh=0.7,
                )
            else:
                raise ValueError(f"Unknown tracker type: {self.tracker_type}")

            logger.info("Tracker initialized: %s", self.tracker_type)
        except ImportError:
            logger.warning(
                "BoxMOT not installed — tracker disabled. "
                "Install with: pip install boxmot"
            )
            self._tracker = None

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        detections: np.ndarray,
        pose: DronePose,
        frame_idx: int = 0,
        timestamp: str = "",
    ) -> list[GeoTrackedObject]:
        """
        Process a single frame:
          1. Feed detections to tracker → get tracked bounding boxes with IDs.
          2. For each tracked object, compute GPS and dimensions.

        Args:
            frame_bgr:   BGR image (for tracker CMC).
            detections:  (N, 6) array: [x1, y1, x2, y2, conf, class_id].
            pose:        DronePose for this frame.
            frame_idx:   Frame index in the video.
            timestamp:   ISO timestamp string.

        Returns:
            List of GeoTrackedObject with GPS coordinates.
        """
        geo_objects: list[GeoTrackedObject] = []

        if self._tracker is None or len(detections) == 0:
            return geo_objects

        # ── Tracking ──────────────────────────────────────────────────
        tracked = self._tracker.update(detections, frame_bgr)
        # tracked: (M, 8+) → [x1, y1, x2, y2, track_id, conf, cls, ...]

        for t in tracked:
            x1, y1, x2, y2 = float(t[0]), float(t[1]), float(t[2]), float(t[3])
            track_id = int(t[4])
            conf = float(t[5])
            cls_id = int(t[6])

            # ── Georeferencing (bbox center → GPS) ────────────────────
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            gps = self.georef.pixel_to_gps(cx, cy, pose)

            if gps is None:
                continue

            lat, lon = gps

            # ── Dimension estimation ──────────────────────────────────
            w_m, h_m = self.dim_est.estimate(x1, y1, x2, y2, pose)

            geo_objects.append(GeoTrackedObject(
                track_id=track_id,
                class_name=self.CLASS_MAP.get(cls_id, f"class_{cls_id}"),
                confidence=conf,
                latitude=lat,
                longitude=lon,
                width_m=w_m,
                height_m=h_m,
                frame_idx=frame_idx,
                timestamp=timestamp,
                bbox=(x1, y1, x2, y2),
            ))

        return geo_objects


# ══════════════════════════════════════════════════════════════════════
# 6. Spatial Deduplicator
# ══════════════════════════════════════════════════════════════════════

class SpatialDeduplicator:
    """
    Deduplicates geolocated objects that appear in multiple overlapping
    frames using cKDTree spatial clustering.

    Objects within `distance_threshold` metres of each other and sharing
    the same class are merged, keeping the highest-confidence detection.
    """

    def __init__(self, distance_threshold_m: float = 2.0):
        self.threshold = distance_threshold_m

        # Approximate degrees per metre (refined per-call using actual lat)
        self._deg_per_m_lat = 1.0 / 111_320.0

    def deduplicate(
        self, objects: list[GeoTrackedObject],
    ) -> list[GeoTrackedObject]:
        """
        Cluster nearby same-class objects and return unique representatives.

        Args:
            objects: All accumulated GeoTrackedObject from the video.

        Returns:
            Deduplicated list of GeoTrackedObject.
        """
        if len(objects) < 2:
            return objects

        # Group by class
        by_class: dict[str, list[GeoTrackedObject]] = {}
        for obj in objects:
            by_class.setdefault(obj.class_name, []).append(obj)

        unique: list[GeoTrackedObject] = []

        for cls_name, cls_objects in by_class.items():
            # Convert GPS to approximate metres for KD-Tree
            ref_lat = cls_objects[0].latitude
            m_per_deg_lon = 111_320.0 * math.cos(math.radians(ref_lat))

            coords = np.array([
                [
                    obj.latitude / self._deg_per_m_lat,
                    obj.longitude * m_per_deg_lon / 111_320.0 / self._deg_per_m_lat,
                ]
                for obj in cls_objects
            ])

            # Actually, convert to metres properly
            coords_m = np.array([
                [
                    (obj.latitude - ref_lat) * 111_320.0,
                    (obj.longitude - cls_objects[0].longitude) * m_per_deg_lon,
                ]
                for obj in cls_objects
            ])

            tree = cKDTree(coords_m)
            clusters = tree.query_ball_tree(tree, r=self.threshold)

            visited: set[int] = set()
            for i, cluster in enumerate(clusters):
                if i in visited:
                    continue
                # Pick highest confidence in cluster
                best_idx = max(
                    cluster, key=lambda j: cls_objects[j].confidence,
                )
                unique.append(cls_objects[best_idx])
                visited.update(cluster)

        logger.info(
            "Spatial deduplication: %d → %d unique objects (threshold=%.1f m)",
            len(objects), len(unique), self.threshold,
        )
        return unique


# ══════════════════════════════════════════════════════════════════════
# 7. GIS Exporters
# ══════════════════════════════════════════════════════════════════════

class GeoJSONExporter:
    """Export GeoTrackedObjects as a GeoJSON FeatureCollection."""

    @staticmethod
    def export(
        objects: list[GeoTrackedObject],
        output_path: str | Path,
    ) -> Path:
        """
        Write objects to a .geojson file.

        Returns:
            Path to the written file.
        """
        features = []
        for obj in objects:
            feature = {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [obj.longitude, obj.latitude],
                },
                "properties": {
                    "track_id": obj.track_id,
                    "class": obj.class_name,
                    "confidence": round(obj.confidence, 4),
                    "width_m": round(obj.width_m, 3),
                    "height_m": round(obj.height_m, 3),
                    "frame_idx": obj.frame_idx,
                    "timestamp": obj.timestamp,
                    "status": obj.defect_status,
                },
            }
            features.append(feature)

        geojson = {
            "type": "FeatureCollection",
            "features": features,
        }

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(geojson, f, indent=2)

        logger.info("GeoJSON exported: %d features → %s", len(features), out)
        return out


class KMLExporter:
    """Export GeoTrackedObjects as a KML file for Google Earth."""

    @staticmethod
    def export(
        objects: list[GeoTrackedObject],
        output_path: str | Path,
        document_name: str = "Solar Farm Inspection",
    ) -> Path:
        """
        Write objects to a .kml file.

        Returns:
            Path to the written file.
        """
        # Style colors by class
        style_map = {
            "solar_panel": "ff00ff00",      # Green
            "defect_hotspot": "ff0000ff",   # Red
            "equipment": "ffffff00",         # Cyan
            "damage": "ff0080ff",            # Orange
        }

        placemarks = []
        for obj in objects:
            color = style_map.get(obj.class_name, "ffffffff")
            placemark = f"""
    <Placemark>
      <name>Track #{obj.track_id} — {obj.class_name}</name>
      <description><![CDATA[
        Class: {obj.class_name}<br/>
        Confidence: {obj.confidence:.3f}<br/>
        Dimensions: {obj.width_m:.2f}m × {obj.height_m:.2f}m<br/>
        Frame: {obj.frame_idx}<br/>
        Status: {obj.defect_status}
      ]]></description>
      <Style>
        <IconStyle>
          <color>{color}</color>
          <scale>0.8</scale>
        </IconStyle>
      </Style>
      <Point>
        <coordinates>{obj.longitude},{obj.latitude},0</coordinates>
      </Point>
    </Placemark>"""
            placemarks.append(placemark)

        kml = f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
<Document>
  <name>{document_name}</name>
  {"".join(placemarks)}
</Document>
</kml>"""

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(kml, encoding="utf-8")

        logger.info("KML exported: %d placemarks → %s", len(placemarks), out)
        return out


# ══════════════════════════════════════════════════════════════════════
# 8. Utility Functions
# ══════════════════════════════════════════════════════════════════════

def _haversine(
    lat1: float, lon1: float, lat2: float, lon2: float,
) -> float:
    """
    Haversine distance between two GPS points in metres.

    d = 2R × arcsin(√(sin²(Δφ/2) + cosφ₁·cosφ₂·sin²(Δλ/2)))
    """
    R = 6_371_000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2) ** 2 + (
        math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    )
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def parse_dji_srt(srt_path: str | Path) -> list[dict]:
    """
    Parse a DJI .SRT subtitle file to extract per-frame telemetry.

    Returns list of dicts with keys:
        timestamp, latitude, longitude, altitude,
        gimbal_yaw, gimbal_pitch, gimbal_roll
    """
    import re

    content = Path(srt_path).read_text(encoding="utf-8", errors="ignore")

    telemetry = []
    gps_pat = r"GPS\(LNG,LAT,ALT\)\s*:\s*([\d.]+),([\d.]+),([\d.]+)"
    gimbal_pat = r"Yaw:([\d.-]+),Pitch:([\d.-]+),Roll:([\d.-]+)"
    time_pat = r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->"

    for block in content.split("\n\n"):
        gps_m = re.search(gps_pat, block)
        gim_m = re.search(gimbal_pat, block)
        tim_m = re.search(time_pat, block)

        if gps_m and gim_m and tim_m:
            telemetry.append({
                "timestamp": tim_m.group(1),
                "longitude": float(gps_m.group(1)),
                "latitude": float(gps_m.group(2)),
                "altitude": float(gps_m.group(3)),
                "gimbal_yaw": float(gim_m.group(1)),
                "gimbal_pitch": float(gim_m.group(2)),
                "gimbal_roll": float(gim_m.group(3)),
            })

    logger.info("Parsed %d telemetry entries from %s", len(telemetry), srt_path)
    return telemetry


def telemetry_to_pose(entry: dict) -> DronePose:
    """Convert a parsed SRT telemetry dict to a DronePose."""
    return DronePose(
        lat=entry["latitude"],
        lon=entry["longitude"],
        altitude_m=entry["altitude"],
        heading_deg=entry.get("gimbal_yaw", 0.0),  # Approximate
        gimbal_yaw_deg=0.0,      # Relative to body (usually 0 for DJI)
        gimbal_pitch_deg=entry.get("gimbal_pitch", -90.0),
        gimbal_roll_deg=entry.get("gimbal_roll", 0.0),
    )
