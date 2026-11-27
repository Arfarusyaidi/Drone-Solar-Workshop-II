# Module B: Video Tracking & Dimensional Map Projection — Technical Proposal

> **Project:** Autonomous Drone-based System for Solar Farm Inspection and Geolocation
> **Focus:** Module B — Video Tracking, Dimension Estimation, and Geospatial Map Projection
> **Level:** UTeM Final Year Project (Workshop 2)

---

## Table of Contents

1. [Recommended Methodologies & Algorithms](#1-recommended-methodologies--algorithms)
2. [Recommended Programming Language, Frameworks & Libraries](#2-recommended-programming-language-frameworks--libraries)
3. [Step-by-Step Learning Roadmap](#3-step-by-step-learning-roadmap)
4. [Implementation Milestones](#4-implementation-milestones)
5. [Practical Engineering Challenges & Mitigation Strategies](#5-practical-engineering-challenges--mitigation-strategies)

---

## 1. Recommended Methodologies & Algorithms

### 1.1 Multi-Object Tracking (MOT)

#### Comparative Analysis of Tracking Algorithms

| Algorithm | Core Method | Strengths for Solar Farm | Weaknesses for Solar Farm | Speed (FPS) | Recommendation |
|-----------|-------------|--------------------------|---------------------------|-------------|----------------|
| **DeepSORT** | Kalman Filter + Deep Re-ID CNN | Strong re-identification via appearance features | Slower due to Re-ID network; struggles with identical-looking panels | ~15-20 | ❌ Not recommended |
| **ByteTrack** | Kalman Filter + IoU-only association (two-stage: high/low confidence) | Very fast; no Re-ID network overhead; excellent at retaining low-confidence detections | No appearance features — relies purely on motion; may confuse panels under erratic drone motion | ~30-40 | ✅ Good baseline |
| **BoT-SORT** | Kalman Filter + Camera Motion Compensation (CMC) + optional Re-ID | **Built-in camera motion compensation** using frame-to-frame homography; handles drone vibration natively | Slightly slower than ByteTrack due to CMC computation | ~25-35 | ✅✅ **Strongly Recommended** |
| **Norfair** | Customizable Kalman Filter + flexible distance functions | Lightweight; highly customizable distance metrics; easy integration | Requires manual tuning; less battle-tested at scale | ~30+ | ✅ Good alternative |

#### ✅ Primary Recommendation: **BoT-SORT**

**Justification:**

Solar farm drone footage presents a unique nightmare for trackers: **thousands of visually identical panels arranged in grids, captured by a constantly moving camera**. This causes:

1. **Global camera motion** — every object's bounding box shifts between frames due to drone movement, not object movement.
2. **Severe ID switching** — nearby identical panels swap IDs when the Kalman Filter's motion prediction fails to account for camera ego-motion.

BoT-SORT solves this with its **Camera Motion Compensation (CMC)** module:

```
┌─────────────────────────────────────────────────────────┐
│                   BoT-SORT Pipeline                      │
│                                                          │
│  Frame(t-1)  ──┐                                        │
│                ├── Feature Matching ── Homography H ──┐ │
│  Frame(t)    ──┘   (ORB / SIFT)       (RANSAC)       │ │
│                                                        │ │
│  Kalman Predicted Boxes ── Apply H ── Compensated     │ │
│                              Boxes ───────────────────┘ │
│                                 │                        │
│                    IoU/Appearance Matching                │
│                                 │                        │
│                        Tracked Objects                   │
└─────────────────────────────────────────────────────────┘
```

The CMC step computes a **homography matrix** $\mathbf{H}$ between consecutive frames using sparse feature matching (ORB keypoints + RANSAC), then warps the Kalman Filter's predicted bounding boxes to align with the new camera pose *before* performing IoU association. This dramatically reduces ID switches on drone footage.

#### Tracking Pipeline Architecture

```
Module A Output          Module B Tracking Core              Output
┌──────────────┐    ┌─────────────────────────────────┐    ┌──────────────┐
│ Per-frame     │    │  1. Camera Motion Compensation  │    │ Tracked IDs  │
│ Detections    │───>│  2. Kalman Filter Prediction    │───>│ + Bounding   │
│ [class, bbox, │    │  3. Two-stage IoU Association   │    │   Boxes      │
│  confidence]  │    │  4. Track Lifecycle Management  │    │ + Trajectories│
└──────────────┘    └─────────────────────────────────┘    └──────────────┘
```

#### Key Tracking Parameters to Tune

| Parameter | Description | Recommended Value | Rationale |
|-----------|-------------|-------------------|-----------|
| `track_high_thresh` | High confidence detection threshold | 0.5 | Accept confident panel detections |
| `track_low_thresh` | Low confidence threshold (ByteTrack's 2nd stage) | 0.1 | Recover partially occluded panels |
| `match_thresh` | IoU threshold for matching | 0.7 | High overlap needed due to grid layout |
| `track_buffer` | Frames to keep lost tracks alive | 60 (≈2 sec at 30fps) | Allow re-association after brief occlusion |
| `CMC method` | Camera motion compensation method | `sparseOptFlow` or `orb` | ORB is faster; optical flow is more accurate |

---

### 1.2 Georeferencing & Map Projection — The Mathematical Pipeline

This is the mathematical core of Module B. The goal is to convert a **pixel coordinate** $(u, v)$ from a drone camera image into a **geographic coordinate** $(\phi, \lambda)$ (latitude, longitude).

#### Complete Transformation Chain

```
   Pixel (u,v)
       │
       ▼ [Step 1: Intrinsic Matrix Inverse]
   Camera Ray (Xc, Yc, Zc)
       │
       ▼ [Step 2: Gimbal Rotation Matrix]
   Drone Body Ray (Xb, Yb, Zb)
       │
       ▼ [Step 3: Drone Attitude Rotation + GPS Translation]
   World Frame (North, East, Down) — NED
       │
       ▼ [Step 4: Ray-Ground Plane Intersection]
   Ground Point (N, E, D=0)
       │
       ▼ [Step 5: NED → Geodetic Conversion]
   Geographic Coordinates (Lat, Lon, Alt)
```

---

#### **Step 1: Pixel → Camera Coordinates (Intrinsic Matrix Inverse)**

The **pinhole camera model** relates 3D camera-frame coordinates to 2D pixel coordinates via the intrinsic matrix $\mathbf{K}$:

$$
\begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \mathbf{K} \begin{bmatrix} X_c / Z_c \\ Y_c / Z_c \\ 1 \end{bmatrix}, \quad \mathbf{K} = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}
$$

Where:
- $f_x, f_y$ — focal length in pixels = $\frac{\text{focal length (mm)}}{\text{sensor pixel size (mm/px)}}$
- $c_x, c_y$ — principal point (usually image center)

**To invert** (pixel → ray direction in camera frame):

$$
\mathbf{d}_{\text{cam}} = \mathbf{K}^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \begin{bmatrix} (u - c_x) / f_x \\ (v - c_y) / f_y \\ 1 \end{bmatrix}
$$

This gives a **ray direction vector** $\mathbf{d}_{\text{cam}}$ in the camera coordinate frame (Z-axis pointing forward along the optical axis).

> [!IMPORTANT]
> Before applying $\mathbf{K}^{-1}$, you must **undistort** the pixel coordinates using the lens distortion coefficients $(k_1, k_2, p_1, p_2, k_3)$ obtained from camera calibration. Use `cv2.undistortPoints()`.

```python
import numpy as np
import cv2

# Camera intrinsic matrix (from calibration)
K = np.array([
    [2800, 0,    1920],   # fx, 0, cx
    [0,    2800, 1080],   # 0, fy, cy
    [0,    0,    1   ]
])

# Distortion coefficients (from calibration)
dist_coeffs = np.array([k1, k2, p1, p2, k3])

# Undistort pixel coordinates
pixel = np.array([[[u, v]]], dtype=np.float64)
undistorted = cv2.undistortPoints(pixel, K, dist_coeffs, P=K)
u_corr, v_corr = undistorted[0, 0]

# Compute ray direction in camera frame
d_cam = np.linalg.inv(K) @ np.array([u_corr, v_corr, 1.0])
d_cam = d_cam / np.linalg.norm(d_cam)  # Normalize
```

---

#### **Step 2: Camera → Drone Body Frame (Gimbal Rotation)**

The gimbal rotates the camera relative to the drone body. Given gimbal angles:
- $\alpha$ = pitch (tilt down from horizontal, negative = looking down)
- $\beta$ = roll
- $\gamma$ = yaw (pan)

The rotation matrix $\mathbf{R}_{\text{gimbal}}$ follows the **ZYX Euler convention** (yaw → pitch → roll):

$$
\mathbf{R}_{\text{gimbal}} = \mathbf{R}_z(\gamma) \cdot \mathbf{R}_y(\alpha) \cdot \mathbf{R}_x(\beta)
$$

Where:

$$
\mathbf{R}_z(\gamma) = \begin{bmatrix} \cos\gamma & -\sin\gamma & 0 \\ \sin\gamma & \cos\gamma & 0 \\ 0 & 0 & 1 \end{bmatrix}
$$

$$
\mathbf{R}_y(\alpha) = \begin{bmatrix} \cos\alpha & 0 & \sin\alpha \\ 0 & 1 & 0 \\ -\sin\alpha & 0 & \cos\alpha \end{bmatrix}
$$

$$
\mathbf{R}_x(\beta) = \begin{bmatrix} 1 & 0 & 0 \\ 0 & \cos\beta & -\sin\beta \\ 0 & \sin\beta & \cos\beta \end{bmatrix}
$$

> [!NOTE]
> Many DJI drones use a camera convention where the **optical axis is +Z** and the **image Y-axis is +Y (downward in image)**. You may need an additional fixed rotation $\mathbf{R}_{\text{cam2body}}$ to align the camera frame with the gimbal frame. Check your drone's documentation.

Transform the ray:

$$
\mathbf{d}_{\text{body}} = \mathbf{R}_{\text{gimbal}} \cdot \mathbf{d}_{\text{cam}}
$$

```python
from scipy.spatial.transform import Rotation as R

# Gimbal angles in degrees (from telemetry)
gimbal_pitch = -90.0   # Nadir (straight down)
gimbal_roll  = 0.0
gimbal_yaw   = 0.0

# Camera-to-body alignment (camera optical axis = +Z, body NED = +X forward)
R_cam2body = R.from_euler('xyz', [0, 0, 0], degrees=True)  # Adjust per drone model

# Gimbal rotation (ZYX convention)
R_gimbal = R.from_euler('ZYX', [gimbal_yaw, gimbal_pitch, gimbal_roll], degrees=True)

# Combined rotation
d_body = R_gimbal.apply(R_cam2body.apply(d_cam))
```

---

#### **Step 3: Drone Body → World Frame (NED)**

The drone's attitude (from IMU/AHRS) gives its orientation in the **NED (North-East-Down)** world frame:
- $\psi$ = heading/yaw (clockwise from North)
- $\theta$ = pitch
- $\phi$ = roll

$$
\mathbf{d}_{\text{NED}} = \mathbf{R}_{\text{body2NED}} \cdot \mathbf{d}_{\text{body}}
$$

```python
# Drone attitude from flight log / MAVLink / SRT
drone_yaw   = 45.0    # Heading in degrees from North
drone_pitch = 2.0     # Slight nose-up
drone_roll  = -1.0    # Slight left roll

R_body2ned = R.from_euler('ZYX', [drone_yaw, drone_pitch, drone_roll], degrees=True)

d_ned = R_body2ned.apply(d_body)
```

---

#### **Step 4: Ray-Ground Plane Intersection**

The drone is at position $\mathbf{P}_{\text{drone}} = (N_0, E_0, D_0)$ in NED, where $D_0 = -\text{altitude}$ (Down is positive in NED, so altitude is negative-D).

Assuming a **flat ground plane** at $D = 0$ (sea level or a known ground elevation):

$$
t = \frac{0 - D_0}{d_{\text{NED},z}}
$$

$$
\mathbf{P}_{\text{ground}} = \mathbf{P}_{\text{drone}} + t \cdot \mathbf{d}_{\text{NED}}
$$

This gives us:

$$
N_{\text{ground}} = N_0 + t \cdot d_{\text{NED},x}
$$

$$
E_{\text{ground}} = E_0 + t \cdot d_{\text{NED},y}
$$

> [!WARNING]
> This intersection only works if $d_{\text{NED},z} > 0$ (ray points downward). If the ray points upward or is parallel to the ground, there is no intersection — discard that pixel.

```python
# Drone GPS position (converted to local NED relative to a reference point)
altitude = 50.0  # meters AGL
P_drone_ned = np.array([0.0, 0.0, -altitude])  # NED: Down = -altitude

# Ray-ground intersection
if d_ned[2] > 1e-6:  # Ray must point downward
    t = (0.0 - P_drone_ned[2]) / d_ned[2]
    P_ground_ned = P_drone_ned + t * d_ned
    N_ground = P_ground_ned[0]
    E_ground = P_ground_ned[1]
else:
    print("Ray does not intersect ground plane")
```

---

#### **Step 5: NED → Geographic Coordinates (Lat, Lon)**

Convert the local NED offset back to geodetic coordinates:

$$
\Delta\phi = \frac{N_{\text{ground}}}{R_{\text{earth}}} \cdot \frac{180}{\pi}
$$

$$
\Delta\lambda = \frac{E_{\text{ground}}}{R_{\text{earth}} \cdot \cos(\phi_0)} \cdot \frac{180}{\pi}
$$

$$
\text{Lat}_{\text{target}} = \phi_0 + \Delta\phi, \quad \text{Lon}_{\text{target}} = \lambda_0 + \Delta\lambda
$$

Where $\phi_0, \lambda_0$ is the drone's GPS position and $R_{\text{earth}} \approx 6{,}371{,}000$ m.

```python
import math

# Drone GPS position
lat0 = 2.3121   # degrees (example: Melaka, Malaysia)
lon0 = 102.3188 # degrees

R_earth = 6_371_000  # meters

lat_target = lat0 + math.degrees(N_ground / R_earth)
lon_target = lon0 + math.degrees(E_ground / (R_earth * math.cos(math.radians(lat0))))

print(f"Target GPS: ({lat_target:.7f}, {lon_target:.7f})")
```

> [!TIP]
> For higher accuracy, use `pyproj.Transformer` instead of the flat-Earth approximation. Use `EPSG:4326` (WGS84) ↔ `EPSG:326XX` (UTM zone) for metric-to-geodetic conversions.

---

#### **Complete Pipeline — Single Function**

```python
import numpy as np
from scipy.spatial.transform import Rotation as R
import math
import cv2

def pixel_to_gps(u, v, K, dist_coeffs, gimbal_angles, drone_attitude, drone_gps, altitude):
    """
    Convert pixel coordinate (u,v) to GPS (lat, lon).
    
    Parameters:
        u, v           : pixel coordinates
        K              : 3x3 intrinsic matrix
        dist_coeffs    : distortion coefficients [k1, k2, p1, p2, k3]
        gimbal_angles  : (yaw, pitch, roll) in degrees
        drone_attitude : (yaw, pitch, roll) in degrees
        drone_gps      : (latitude, longitude) in degrees
        altitude       : altitude AGL in meters
    
    Returns:
        (latitude, longitude) in degrees
    """
    # Step 1: Undistort and get camera ray
    pixel = np.array([[[u, v]]], dtype=np.float64)
    undist = cv2.undistortPoints(pixel, K, dist_coeffs, P=K)
    u_c, v_c = undist[0, 0]
    d_cam = np.linalg.inv(K) @ np.array([u_c, v_c, 1.0])
    d_cam = d_cam / np.linalg.norm(d_cam)
    
    # Step 2: Gimbal rotation (camera → body)
    R_gimbal = R.from_euler('ZYX', gimbal_angles, degrees=True)
    d_body = R_gimbal.apply(d_cam)
    
    # Step 3: Body → NED
    R_body2ned = R.from_euler('ZYX', drone_attitude, degrees=True)
    d_ned = R_body2ned.apply(d_body)
    
    # Step 4: Ray-ground intersection
    if d_ned[2] < 1e-6:
        return None  # Ray doesn't hit ground
    
    t = altitude / d_ned[2]   # altitude is positive, d_ned[2] should be positive (downward)
    N = t * d_ned[0]
    E = t * d_ned[1]
    
    # Step 5: NED → Geodetic
    R_EARTH = 6_371_000
    lat0, lon0 = drone_gps
    lat = lat0 + math.degrees(N / R_EARTH)
    lon = lon0 + math.degrees(E / (R_EARTH * math.cos(math.radians(lat0))))
    
    return (lat, lon)
```

---

### 1.3 Object Dimension Estimation

#### Ground Sampling Distance (GSD)

The **GSD** tells you how many meters each pixel represents on the ground:

$$
\text{GSD} = \frac{H \times S_w}{f \times I_w}
$$

Where:
- $H$ = altitude AGL (meters)
- $S_w$ = sensor width (mm)
- $f$ = focal length (mm)
- $I_w$ = image width (pixels)

#### Panel Dimension Calculation

Given a bounding box of width $w_{\text{px}}$ and height $h_{\text{px}}$ pixels:

$$
W_{\text{real}} = w_{\text{px}} \times \text{GSD} \quad (\text{meters})
$$

$$
H_{\text{real}} = h_{\text{px}} \times \text{GSD} \quad (\text{meters})
$$

> [!WARNING]
> This GSD-based method assumes **nadir (straight-down)** camera orientation. For oblique angles, the GSD varies across the image. In that case, you should compute the ground footprint of each bounding box corner using the full ray-plane intersection method from Section 1.2 and measure the real-world distances between the projected corners.

```python
def estimate_dimensions(bbox_width_px, bbox_height_px, altitude_m, 
                         sensor_width_mm, focal_length_mm, image_width_px):
    """Estimate real-world object dimensions from bounding box."""
    GSD = (altitude_m * sensor_width_mm) / (focal_length_mm * image_width_px)
    
    width_m  = bbox_width_px * GSD
    height_m = bbox_height_px * GSD
    
    return width_m, height_m, GSD

# Example: DJI Mavic 3 at 50m altitude
# Sensor: 17.3mm width, Focal length: 12.29mm, Image: 5280px wide
w, h, gsd = estimate_dimensions(150, 80, 50.0, 17.3, 12.29, 5280)
print(f"Panel dimensions: {w:.2f}m × {h:.2f}m (GSD: {gsd*100:.2f} cm/px)")
# Output: Panel dimensions: ~1.99m × ~1.06m (GSD: ~1.33 cm/px)
```

---

## 2. Recommended Programming Language, Frameworks & Libraries

### 2.1 Primary Language: **Python 3.10+**

| Criterion | Python | C++ |
|-----------|--------|-----|
| Development Speed | ✅ Very fast prototyping | ❌ Slow, verbose |
| AI/CV Ecosystem | ✅ Best-in-class (PyTorch, OpenCV) | ⚠️ Good but less convenient |
| Geospatial Libraries | ✅ Excellent (pyproj, geopandas) | ❌ Limited, fragmented |
| Academic Suitability | ✅ Standard in research | ⚠️ Overkill for FYP |
| Real-time Performance | ⚠️ Adequate with GPU + NumPy | ✅ Superior |
| Community/Resources | ✅ Massive | ⚠️ Smaller for CV/GIS |

**Verdict:** Use **Python** for the entire Module B pipeline. For a final year project, development speed, code readability, and ecosystem richness far outweigh the marginal performance gains of C++. Python with NumPy vectorization and GPU-accelerated inference (via PyTorch/ONNX) provides more than sufficient performance for processing drone video at 10-30 FPS.

### 2.2 Essential Libraries & Frameworks

#### Computer Vision & Video Processing

| Library | Purpose | Install |
|---------|---------|---------|
| **OpenCV** (`cv2`) | Video I/O, image processing, feature matching, undistortion, homography | `pip install opencv-python` |
| **NumPy** | Matrix operations, linear algebra | `pip install numpy` |
| **SciPy** | Rotation matrices (`spatial.transform.Rotation`), interpolation | `pip install scipy` |

#### Object Tracking

| Library | Purpose | Install |
|---------|---------|---------|
| **BoxMOT** | Plug-and-play MOT (BoT-SORT, ByteTrack, DeepSORT, etc.) with YOLO integration | `pip install boxmot` |
| **Supervision** (`sv`) | High-level tracking, annotation, counting zones, and utilities by Roboflow | `pip install supervision` |

> [!TIP]
> **BoxMOT** is recommended as the primary tracking library because it wraps BoT-SORT natively and integrates directly with Ultralytics YOLO. **Supervision** is excellent for visualization (drawing annotated bounding boxes, tracking trails) and post-processing.

#### Geospatial & GIS Processing

| Library | Purpose | Install |
|---------|---------|---------|
| **pyproj** | Coordinate system transformations (WGS84 ↔ UTM ↔ ECEF) | `pip install pyproj` |
| **GeoPandas** | Geospatial DataFrames (store tracked objects with geometry) | `pip install geopandas` |
| **Shapely** | Geometric operations (points, polygons, distance calculations) | `pip install shapely` |

#### Map Visualization / Output

| Library | Purpose | Install |
|---------|---------|---------|
| **Folium** | Interactive Leaflet-based maps in Python (easy GeoJSON overlay) | `pip install folium` |
| **GeoJSON** (built-in `json`) | Export targets as `.geojson` for dashboard (Module D) | built-in |
| **KML** (`simplekml`) | Export as `.kml` for Google Earth visualization | `pip install simplekml` |

#### Telemetry Extraction

| Library | Purpose | Install |
|---------|---------|---------|
| **pysrt** or custom SRT parser | Parse DJI `.SRT` subtitle files (GPS, altitude, gimbal angles per frame) | `pip install pysrt` or custom regex |
| **pymavlink** | Parse MAVLink telemetry logs (`.tlog`, `.bin`) for PX4/ArduPilot drones | `pip install pymavlink` |
| **exiftool** (via `pyexiftool`) | Extract EXIF/XMP GPS metadata from individual images | `pip install pyexiftool` |

### 2.3 Recommended Development Stack Diagram

```
┌────────────────────────────────────────────────────────────────┐
│                    DEVELOPMENT ENVIRONMENT                      │
│                                                                  │
│  Python 3.10+ │ VS Code │ Jupyter Notebook (for experiments)    │
├────────────────────────────────────────────────────────────────┤
│                          MODULE B                                │
│                                                                  │
│  ┌─────────────────┐  ┌───────────────┐  ┌──────────────────┐ │
│  │  VIDEO TRACKING  │  │  GEOREFERENCING│  │  MAP PROJECTION  │ │
│  │                  │  │               │  │                  │ │
│  │  BoxMOT          │  │  NumPy/SciPy  │  │  Folium          │ │
│  │  (BoT-SORT)      │  │  pyproj       │  │  GeoPandas       │ │
│  │  Supervision     │  │  OpenCV       │  │  GeoJSON/KML     │ │
│  └────────┬─────────┘  └───────┬───────┘  └────────┬─────────┘ │
│           │                    │                    │            │
│           └────────────────────┼────────────────────┘            │
│                                │                                 │
│                    ┌───────────┴───────────┐                     │
│                    │  CORE DEPENDENCIES    │                     │
│                    │  OpenCV │ NumPy │ SciPy│                    │
│                    └──────────────────────┘                      │
├────────────────────────────────────────────────────────────────┤
│  INPUT: Module A detections + Drone Video + Telemetry (SRT/LOG) │
│  OUTPUT: GeoJSON / KML with tracked object IDs + GPS + dimensions│
└────────────────────────────────────────────────────────────────┘
```

---

## 3. Step-by-Step Learning Roadmap ("What to Learn")

### Phase 1: Foundations (Weeks 1–3)

> **Goal:** Understand how a camera captures the world and how GPS/coordinate systems work.

#### 1.1 Pinhole Camera Model & Calibration

| Topic | What to Study | Resources |
|-------|---------------|-----------|
| Pinhole camera model | How 3D points project to 2D pixels; focal length, principal point | OpenCV docs: Camera Calibration |
| Intrinsic matrix $\mathbf{K}$ | What $f_x, f_y, c_x, c_y$ mean physically | YouTube: "Camera Calibration" by First Principles of CV |
| Lens distortion | Radial ($k_1, k_2, k_3$) and tangential ($p_1, p_2$) distortion | OpenCV `calibrateCamera()` tutorial |
| Camera calibration (practical) | Print a chessboard, capture 20+ images at various angles, run calibration | **Hands-on exercise:** calibrate your phone camera |

**Practical Exercise:**
```python
# Calibrate a camera using a chessboard pattern
import cv2
import numpy as np
import glob

CHESSBOARD = (9, 6)  # inner corners
objp = np.zeros((CHESSBOARD[0]*CHESSBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD[0], 0:CHESSBOARD[1]].T.reshape(-1, 2)

obj_points, img_points = [], []

for fname in glob.glob('calibration_images/*.jpg'):
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, CHESSBOARD, None)
    if ret:
        obj_points.append(objp)
        img_points.append(corners)

ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    obj_points, img_points, gray.shape[::-1], None, None
)
print(f"Intrinsic Matrix K:\n{K}")
print(f"Distortion Coefficients: {dist}")
```

#### 1.2 GPS & Coordinate Systems

| Topic | What to Study | Key Concepts |
|-------|---------------|--------------|
| WGS84 | The standard GPS coordinate system (latitude, longitude, altitude) | Earth as an ellipsoid, geodetic vs. geocentric coordinates |
| UTM | Universal Transverse Mercator — projects lat/lon to flat metric grid | Zone numbers (e.g., Malaysia ≈ Zone 47N–48N); units in meters |
| NED / ENU | Local tangent plane coordinate systems | NED = North-East-Down; used in aviation/drones |
| ECEF | Earth-Centered Earth-Fixed Cartesian frame | Used as intermediate for WGS84 ↔ NED conversion |

**Key Insight:** You need to understand that GPS gives you *latitude/longitude* (curved Earth surface), but all your math (ray intersection) happens in a *flat local frame* (NED). `pyproj` handles the conversion:

```python
from pyproj import Transformer

# WGS84 (lat/lon) → UTM Zone 47N (meters)
transformer = Transformer.from_crs("EPSG:4326", "EPSG:32647", always_xy=True)
x_utm, y_utm = transformer.transform(102.3188, 2.3121)  # (lon, lat)
```

---

### Phase 2: Multi-Object Tracking (Weeks 3–5)

> **Goal:** Understand how tracking algorithms associate detections across frames and handle identity persistence.

| Topic | What to Study | Resources |
|-------|---------------|-----------|
| Kalman Filter | State prediction + measurement update; constant velocity model; state vector $[x, y, a, h, \dot{x}, \dot{y}, \dot{a}, \dot{h}]$ | YouTube: "Kalman Filter" by Michel van Biezen |
| Hungarian Algorithm | Optimal assignment between predicted tracks and new detections | Wikipedia: Hungarian algorithm; `scipy.optimize.linear_sum_assignment` |
| IoU (Intersection over Union) | Measuring bounding box overlap for association | Calculate manually on paper first |
| Camera Motion Compensation | Estimating inter-frame homography to compensate for drone ego-motion | OpenCV: `findHomography()`, `estimateAffinePartial2D()` |
| ByteTrack algorithm | Two-stage association (high + low confidence) | Read the ByteTrack paper (Zhang et al., 2022) |
| BoT-SORT algorithm | ByteTrack + CMC + optional Re-ID | Read the BoT-SORT paper (Aharon et al., 2022) |

**Practical Exercise:**

```python
# Simple IoU calculation
def iou(box1, box2):
    """box = [x1, y1, x2, y2]"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2-x1) * max(0, y2-y1)
    area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
    area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0
```

---

### Phase 3: Photogrammetry & Geospatial Math (Weeks 5–7)

> **Goal:** Master the full pixel-to-GPS transformation pipeline.

| Topic | What to Study | Key Formulas |
|-------|---------------|--------------|
| GSD calculation | Convert between pixel dimensions and real-world dimensions | $\text{GSD} = \frac{H \times S_w}{f \times I_w}$ |
| Rotation matrices | 3D rotations using Euler angles (ZYX convention) | $\mathbf{R} = \mathbf{R}_z \cdot \mathbf{R}_y \cdot \mathbf{R}_x$ |
| Ray-plane intersection | Parametric ray equation intersected with $z=0$ plane | $t = -D_0 / d_z$; $\mathbf{P} = \mathbf{O} + t\mathbf{d}$ |
| Homography | Planar projective transformation between views | Used in CMC and for flat-scene rectification |
| Coordinate transforms | WGS84 ↔ ECEF ↔ NED conversions | Use `pyproj` or manual formulas |

**Practical Exercise:** Implement the complete `pixel_to_gps()` function from Section 1.2, test it with synthetic data (known camera position/orientation and known ground target), and verify the output matches expected GPS coordinates.

---

### Phase 4: Telemetry-Video Synchronization (Weeks 7–8)

> **Goal:** Extract drone GPS, altitude, and gimbal angles for every video frame.

#### DJI SRT File Format

DJI drones embed telemetry in `.SRT` subtitle files alongside the `.MP4` video:

```
1
00:00:00,000 --> 00:00:00,033
<font size="36">SrtCnt : 1, DiffTime : 33ms
2024-01-15 10:30:15.123
[iso : 100] [shutter : 1/1000.0] [fnum : 280] [ev : 0]
[GPS(LNG,LAT,ALT) : 102.318800,2.312100,50.200] [distance : 0.0m]
[gimbal_dir : Yaw:45.2,Pitch:-89.5,Roll:0.3]
</font>
```

```python
import re

def parse_dji_srt(srt_path):
    """Parse DJI SRT file to extract per-frame telemetry."""
    with open(srt_path, 'r') as f:
        content = f.read()
    
    telemetry = []
    
    # Extract GPS
    gps_pattern = r'GPS\(LNG,LAT,ALT\)\s*:\s*([\d.]+),([\d.]+),([\d.]+)'
    gimbal_pattern = r'Yaw:([\d.-]+),Pitch:([\d.-]+),Roll:([\d.-]+)'
    time_pattern = r'(\d{2}:\d{2}:\d{2},\d{3})\s*-->'
    
    blocks = content.split('\n\n')
    for block in blocks:
        gps_match = re.search(gps_pattern, block)
        gimbal_match = re.search(gimbal_pattern, block)
        time_match = re.search(time_pattern, block)
        
        if gps_match and gimbal_match and time_match:
            telemetry.append({
                'timestamp': time_match.group(1),
                'longitude': float(gps_match.group(1)),
                'latitude':  float(gps_match.group(2)),
                'altitude':  float(gps_match.group(3)),
                'gimbal_yaw':   float(gimbal_match.group(1)),
                'gimbal_pitch': float(gimbal_match.group(2)),
                'gimbal_roll':  float(gimbal_match.group(3)),
            })
    
    return telemetry
```

#### Synchronization Strategy

```
Video Frame Index ──────── Timestamp ──────── SRT Entry
    Frame 0         →    00:00:00.000    →    GPS₀, Gimbal₀
    Frame 1         →    00:00:00.033    →    GPS₁, Gimbal₁
    Frame 30        →    00:00:01.000    →    GPS₃₀, Gimbal₃₀
    ...
```

Match by timestamp. If SRT frequency differs from video FPS, use **linear interpolation** between adjacent SRT entries:

```python
import numpy as np

def interpolate_telemetry(frame_idx, fps, telemetry_list):
    """Interpolate telemetry for a specific video frame."""
    frame_time = frame_idx / fps  # seconds
    
    # Find surrounding telemetry entries
    for i in range(len(telemetry_list) - 1):
        t0 = telemetry_list[i]['time_sec']
        t1 = telemetry_list[i+1]['time_sec']
        if t0 <= frame_time <= t1:
            alpha = (frame_time - t0) / (t1 - t0)
            interp = {}
            for key in ['latitude', 'longitude', 'altitude', 
                        'gimbal_yaw', 'gimbal_pitch', 'gimbal_roll']:
                v0 = telemetry_list[i][key]
                v1 = telemetry_list[i+1][key]
                interp[key] = v0 + alpha * (v1 - v0)
            return interp
    return None
```

---

## 4. Implementation Milestones ("What to Achieve")

### Milestone 1: Camera Calibration & Telemetry Pipeline (Week 1–2)

**Deliverables:**
- [ ] Calibrated camera intrinsic matrix $\mathbf{K}$ and distortion coefficients saved to `calibration.json`
- [ ] SRT/telemetry parser producing a DataFrame with columns: `[frame_idx, timestamp, lat, lon, alt, gimbal_yaw, gimbal_pitch, gimbal_roll]`
- [ ] Synchronized telemetry-to-video-frame mapping verified (overlay GPS text on video frames)

**Verification Test:**
```python
# Overlay GPS on each video frame to verify sync
cap = cv2.VideoCapture('drone_video.mp4')
telemetry = parse_dji_srt('drone_video.SRT')

for i, tel in enumerate(telemetry):
    ret, frame = cap.read()
    text = f"Frame {i}: ({tel['latitude']:.6f}, {tel['longitude']:.6f}) Alt:{tel['altitude']:.1f}m"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    cv2.imshow('Telemetry Verify', frame)
    if cv2.waitKey(33) & 0xFF == ord('q'):
        break
```

---

### Milestone 2: Video Tracking Pipeline (Week 3–5)

**Deliverables:**
- [ ] BoT-SORT tracker integrated with Module A YOLO detections
- [ ] Stable track IDs maintained across 1000+ frames without excessive ID switching
- [ ] Track lifecycle management (birth, active, lost, dead)
- [ ] Tracking results saved as: `[frame_idx, track_id, class, x1, y1, x2, y2, confidence]`

**Implementation:**
```python
from ultralytics import YOLO
from boxmot import BoTSORT
import cv2
import numpy as np

# Initialize
model = YOLO('module_a_solar_panel.pt')  # Module A model
tracker = BoTSORT(
    reid_weights=None,          # No Re-ID for identical panels
    track_high_thresh=0.5,
    track_low_thresh=0.1,
    new_track_thresh=0.6,
    track_buffer=60,
    match_thresh=0.7,
    cmc_method='orb',           # Camera motion compensation
)

cap = cv2.VideoCapture('solar_farm_flight.mp4')
all_tracks = []

frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Module A: Detection
    results = model(frame, verbose=False)[0]
    dets = results.boxes.data.cpu().numpy()  # [x1, y1, x2, y2, conf, cls]
    
    # Module B: Tracking
    if len(dets) > 0:
        tracked = tracker.update(dets, frame)
        # tracked: [x1, y1, x2, y2, track_id, conf, cls, ...]
        for t in tracked:
            all_tracks.append({
                'frame': frame_idx,
                'track_id': int(t[4]),
                'class': int(t[6]),
                'bbox': t[:4].tolist(),
                'confidence': float(t[5])
            })
    
    frame_idx += 1

print(f"Total tracks: {len(set(t['track_id'] for t in all_tracks))}")
```

**Evaluation Metrics:**
- **MOTA** (Multi-Object Tracking Accuracy): Measures FP, FN, and ID switches
- **IDF1** (ID F1 Score): Measures how well track IDs are preserved
- Target: **IDF1 > 0.80** for solar panel tracking

---

### Milestone 3: Pixel-to-GPS Conversion & Accuracy Benchmarking (Week 5–8)

**Deliverables:**
- [ ] Working `pixel_to_gps()` function (see Section 1.2)
- [ ] GPS coordinates computed for every tracked object's bounding box center
- [ ] Accuracy benchmark: Mean GPS error < 2–5 meters (at 50m altitude, consumer GPS)

**Benchmarking Strategy:**

Place **Ground Control Points (GCPs)** — brightly colored markers at known GPS positions — in the solar farm. Detect them in the drone imagery, compute their GPS via `pixel_to_gps()`, and compare against their surveyed GPS coordinates.

```python
# Benchmarking: Compare computed GPS vs. ground truth
errors = []
for gcp in ground_control_points:
    computed = pixel_to_gps(
        gcp['pixel_u'], gcp['pixel_v'], 
        K, dist_coeffs,
        gimbal_angles=[gcp['gimbal_yaw'], gcp['gimbal_pitch'], gcp['gimbal_roll']],
        drone_attitude=[gcp['drone_yaw'], gcp['drone_pitch'], gcp['drone_roll']],
        drone_gps=(gcp['drone_lat'], gcp['drone_lon']),
        altitude=gcp['drone_alt']
    )
    
    # Haversine distance
    error_m = haversine_distance(computed[0], computed[1], gcp['true_lat'], gcp['true_lon'])
    errors.append(error_m)

print(f"Mean GPS Error: {np.mean(errors):.2f}m")
print(f"Max GPS Error:  {np.max(errors):.2f}m")
print(f"Std GPS Error:  {np.std(errors):.2f}m")
```

**Expected Accuracy Table:**

| Altitude | GPS Source | Expected Error |
|----------|-----------|----------------|
| 30m | Consumer GPS (±3m) | 3–7 meters |
| 50m | Consumer GPS (±3m) | 4–8 meters |
| 50m | RTK GPS (±2cm) | 0.5–2 meters |
| 100m | Consumer GPS (±3m) | 5–12 meters |

---

### Milestone 4: GIS Export & Module D Integration (Week 8–10)

**Deliverables:**
- [ ] All tracked objects exported as **GeoJSON** with properties: `track_id`, `class`, `confidence`, `dimensions_m`, `timestamp`
- [ ] Optional **KML** export for Google Earth visualization
- [ ] **Folium** interactive map showing all detected panels/defects with color-coded markers
- [ ] API-ready data format for Module D dashboard consumption

**GeoJSON Export:**
```python
import json
import geopandas as gpd
from shapely.geometry import Point

def export_geojson(tracked_objects, output_path):
    """Export tracked objects to GeoJSON."""
    features = []
    for obj in tracked_objects:
        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [obj['longitude'], obj['latitude']]
            },
            "properties": {
                "track_id": obj['track_id'],
                "class": obj['class_name'],
                "confidence": round(obj['confidence'], 3),
                "width_m": round(obj['width_m'], 2),
                "height_m": round(obj['height_m'], 2),
                "timestamp": obj['timestamp'],
                "frame_idx": obj['frame_idx'],
                "status": obj.get('defect_status', 'normal')
            }
        }
        features.append(feature)
    
    geojson = {
        "type": "FeatureCollection",
        "features": features
    }
    
    with open(output_path, 'w') as f:
        json.dump(geojson, f, indent=2)
    
    print(f"Exported {len(features)} objects to {output_path}")

# Example usage
export_geojson(final_tracked_objects, 'solar_farm_inspection.geojson')
```

**Folium Map Visualization:**
```python
import folium

def create_inspection_map(geojson_path, center_lat, center_lon):
    """Create interactive inspection map."""
    m = folium.Map(location=[center_lat, center_lon], zoom_start=18, 
                   tiles='Esri.WorldImagery')
    
    # Color by class
    color_map = {
        'solar_panel': 'blue',
        'defect_hotspot': 'red',
        'equipment': 'green',
        'damage': 'orange'
    }
    
    with open(geojson_path) as f:
        data = json.load(f)
    
    for feature in data['features']:
        props = feature['properties']
        coords = feature['geometry']['coordinates']
        
        popup = f"""
        <b>Track ID:</b> {props['track_id']}<br>
        <b>Class:</b> {props['class']}<br>
        <b>Dimensions:</b> {props['width_m']}m × {props['height_m']}m<br>
        <b>Confidence:</b> {props['confidence']}<br>
        <b>Status:</b> {props['status']}
        """
        
        folium.CircleMarker(
            location=[coords[1], coords[0]],
            radius=5,
            color=color_map.get(props['class'], 'gray'),
            fill=True,
            popup=folium.Popup(popup, max_width=300)
        ).add_to(m)
    
    m.save('solar_farm_inspection_map.html')
    return m
```

---

## 5. Practical Engineering Challenges & Mitigation Strategies

### Challenge 1: Repetitive Visual Patterns (Identical Panels)

**Problem:** Solar farms contain thousands of visually identical panels in regular grids. Appearance-based Re-ID features are useless because every panel looks the same. IoU-based tracking can fail when grid spacing is close to bounding box dimensions.

**Mitigation Strategies:**

| Strategy | Implementation | Effectiveness |
|----------|----------------|---------------|
| **Camera Motion Compensation (CMC)** | BoT-SORT's built-in homography estimation (ORB + RANSAC) | ⭐⭐⭐⭐⭐ Most critical |
| **Smaller IoU threshold** | Increase `match_thresh` to 0.7+ to avoid cross-panel matching | ⭐⭐⭐⭐ |
| **Grid-aware position encoding** | Encode each track's relative grid position (row, column) as an additional matching feature | ⭐⭐⭐ |
| **Flight path constraints** | Fly systematic scan patterns (lawn-mowing) to ensure consistent panel entry/exit direction | ⭐⭐⭐⭐ |
| **GPS-anchored tracking** | Use computed GPS position as an additional distance metric during track-detection association | ⭐⭐⭐⭐ Advanced |

```python
# GPS-anchored distance metric (hybrid IoU + GPS distance)
def hybrid_distance(track, detection, frame_telemetry, K, dist_coeffs):
    """Combine IoU distance with GPS distance for robust matching."""
    # Standard IoU distance
    iou_dist = 1.0 - iou(track.bbox, detection.bbox)
    
    # GPS distance between track's last known GPS and detection's computed GPS
    track_gps = track.last_gps  # (lat, lon)
    det_gps = pixel_to_gps(detection.center_x, detection.center_y, 
                           K, dist_coeffs, frame_telemetry)
    gps_dist = haversine_distance(*track_gps, *det_gps)
    
    # Normalize GPS distance (e.g., 5m ≈ 1.0 distance)
    gps_dist_norm = min(gps_dist / 5.0, 1.0)
    
    # Weighted combination
    alpha = 0.7  # Weight for IoU
    return alpha * iou_dist + (1 - alpha) * gps_dist_norm
```

---

### Challenge 2: Drone Drift, Wind Gusts & GPS/IMU Lag

**Problem:** Wind causes the drone to drift from its planned path. GPS updates at 1–10 Hz but video runs at 30 FPS. IMU (gyroscope/accelerometer) has faster updates but accumulates drift over time.

**Mitigation Strategies:**

| Strategy | Implementation |
|----------|----------------|
| **Temporal interpolation** | Interpolate GPS between SRT entries using timestamps (see Phase 4) |
| **Kalman Filter smoothing** | Apply a Kalman Filter on the GPS/IMU telemetry stream to smooth out noise |
| **Optical flow-based refinement** | Use frame-to-frame optical flow (Lucas-Kanade) to estimate sub-GPS-update camera motion |
| **RTK GPS** | If available, use RTK-corrected GPS for centimeter-level accuracy |

```python
# Kalman Filter for GPS smoothing
from filterpy.kalman import KalmanFilter

def create_gps_smoother():
    """Create a Kalman Filter for smoothing GPS telemetry."""
    kf = KalmanFilter(dim_x=4, dim_z=2)  # State: [lat, lon, d_lat, d_lon]
    
    dt = 0.1  # 10 Hz GPS update
    kf.F = np.array([  # State transition
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1,  0],
        [0, 0, 0,  1]
    ])
    kf.H = np.array([  # Measurement matrix
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ])
    kf.R *= 0.00001   # Measurement noise (GPS noise in degrees)
    kf.Q *= 0.000001  # Process noise
    
    return kf
```

---

### Challenge 3: Parallax & Perspective Distortion at Oblique Angles

**Problem:** When the camera is not pointing straight down (non-nadir), the GSD varies across the image — objects at the top of the image are farther away and appear smaller than objects at the bottom. Simple GSD-based dimension estimation breaks down.

**Mitigation Strategies:**

| Strategy | Implementation |
|----------|----------------|
| **Per-pixel GSD via ray-casting** | Compute the ground intersection for each bounding box corner (not just center) to get true footprint |
| **Restrict camera to near-nadir** | Set gimbal pitch to -80° to -90° during inspection flights |
| **Perspective-corrected dimensions** | Use all 4 bounding box corners through `pixel_to_gps()` and measure real-world distances |

```python
def estimate_dimensions_oblique(bbox, K, dist_coeffs, gimbal_angles, 
                                 drone_attitude, drone_gps, altitude):
    """
    Accurate dimension estimation for oblique camera angles.
    Projects all 4 bounding box corners to GPS and measures ground distances.
    """
    x1, y1, x2, y2 = bbox
    corners = [(x1,y1), (x2,y1), (x2,y2), (x1,y2)]
    
    gps_corners = []
    for u, v in corners:
        gps = pixel_to_gps(u, v, K, dist_coeffs, gimbal_angles,
                           drone_attitude, drone_gps, altitude)
        if gps:
            gps_corners.append(gps)
    
    if len(gps_corners) == 4:
        # Width = distance between top-left and top-right
        width_m = haversine_distance(*gps_corners[0], *gps_corners[1])
        # Height = distance between top-left and bottom-left
        height_m = haversine_distance(*gps_corners[0], *gps_corners[3])
        return width_m, height_m
    
    return None, None

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate distance between two GPS points in meters."""
    R = 6_371_000
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat/2)**2 + 
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * 
         math.sin(dlon/2)**2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
```

---

### Challenge 4: Handling Duplicate Detections Across Overlapping Frames

**Problem:** As the drone scans an area, overlapping frames will detect the same panels multiple times. Without deduplication, the output map will show 5–10× more objects than actually exist.

**Mitigation Strategy: GPS-Based Spatial Deduplication**

```python
from scipy.spatial import cKDTree

def deduplicate_by_gps(tracked_objects, distance_threshold=2.0):
    """
    Merge tracked objects that are within distance_threshold meters of each other.
    Keeps the detection with highest confidence.
    """
    if not tracked_objects:
        return []
    
    # Convert GPS to UTM for metric distance computation
    from pyproj import Transformer
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32647", always_xy=True)
    
    coords = []
    for obj in tracked_objects:
        x, y = transformer.transform(obj['longitude'], obj['latitude'])
        coords.append([x, y])
    
    coords = np.array(coords)
    tree = cKDTree(coords)
    
    # Find clusters of nearby points
    clusters = tree.query_ball_tree(tree, r=distance_threshold)
    
    visited = set()
    unique_objects = []
    
    for i, cluster in enumerate(clusters):
        if i in visited:
            continue
        # Pick highest confidence detection in cluster
        best = max(cluster, key=lambda j: tracked_objects[j]['confidence'])
        unique_objects.append(tracked_objects[best])
        visited.update(cluster)
    
    print(f"Deduplicated: {len(tracked_objects)} → {len(unique_objects)} unique objects")
    return unique_objects
```

---

## Summary: Complete Module B Data Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         MODULE B: COMPLETE PIPELINE                          │
│                                                                              │
│  INPUTS:                                                                     │
│  ├── Drone Video (.MP4)          from Module C                              │
│  ├── Telemetry (.SRT / .log)     from Module C                              │
│  ├── Per-frame Detections        from Module A                              │
│  └── Camera Calibration (.json)  from Milestone 1                           │
│                                                                              │
│  PROCESSING:                                                                 │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐              │
│  │ Telemetry│    │  BoT-SORT│    │ Pixel-to │    │ Spatial  │              │
│  │ Sync &   │───>│ Multi-Obj│───>│ GPS      │───>│ Dedup &  │              │
│  │ Interp.  │    │ Tracking │    │ Projection│   │ Dimension│              │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘              │
│                                                                              │
│  OUTPUTS:                                                                    │
│  ├── tracked_objects.geojson     → Module D Dashboard                       │
│  ├── inspection_map.html         → Folium interactive map                   │
│  ├── tracking_video.mp4          → Annotated video with track IDs           │
│  └── inspection_report.csv       → Tabular data for analysis               │
│                                                                              │
│  KEY METRICS:                                                                │
│  ├── Tracking IDF1 > 0.80                                                   │
│  ├── GPS Error < 5m (consumer GPS) / < 2m (RTK)                            │
│  └── Processing Speed > 10 FPS                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Appendix: Quick Reference — Key Formulas

| Formula | Expression | Use |
|---------|-----------|-----|
| **Pixel → Ray** | $\mathbf{d} = \mathbf{K}^{-1} [u, v, 1]^T$ | Image to camera frame |
| **GSD** | $\frac{H \cdot S_w}{f \cdot I_w}$ | Meters per pixel |
| **Ray-Plane Intersection** | $t = \frac{-D_0}{d_z}$; $\mathbf{P} = \mathbf{O} + t\mathbf{d}$ | Find ground point |
| **NED → Lat offset** | $\Delta\phi = \frac{N}{R_\oplus} \cdot \frac{180}{\pi}$ | Meters to degrees |
| **NED → Lon offset** | $\Delta\lambda = \frac{E}{R_\oplus \cos\phi_0} \cdot \frac{180}{\pi}$ | Meters to degrees |
| **Haversine Distance** | $2R\arcsin\sqrt{\sin^2\frac{\Delta\phi}{2} + \cos\phi_1\cos\phi_2\sin^2\frac{\Delta\lambda}{2}}$ | GPS point distance |
| **IoU** | $\frac{\|A \cap B\|}{\|A \cup B\|}$ | Tracking association |

---

> **Document Version:** 1.0
> **Last Updated:** October 2026
> **Module:** B — Video Tracking & Dimensional Map Projection
