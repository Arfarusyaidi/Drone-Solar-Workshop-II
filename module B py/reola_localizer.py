"""
reola_localizer.py — REOLA Real-Time Visual Localization Engine
================================================================
Implements the online (per-frame) phase of REOLA:
  1. Multi-scale query embedding extraction via MobileNet-V3 Large.
  2. FAISS top-k retrieval at each scale.
  3. Entropy-based autonomous scale selection (Eq. 3, Algorithm 1).
  4. Heading estimation with 8-angle correlation + sub-45° refinement (Eq. 7).
  5. Adaptive temporal smoothing (Eq. 17 & 18).
  6. Health / degradation monitoring.

Reference: Fares et al., MDPI Drones, 2026.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import faiss
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models, transforms

from reola_indexer import (
    ROTATION_ANGLES_DEG,
    SCALES,
    FAISSIndexBuilder,
    ScaleConfig,
)

logger = logging.getLogger("reola.localizer")


# ──────────────────────────────────────────────────────────────────────
# Data Structures
# ──────────────────────────────────────────────────────────────────────

@dataclass
class LocalizationResult:
    """Output of a single-frame localization step."""
    latitude: float
    longitude: float
    heading_deg: float              # Clockwise from North
    altitude_est_m: float           # Estimated from best-match scale
    confidence: float               # Aggregate confidence [0, 1]
    best_scale: str                 # Which scale won (e.g. "S3")
    is_degraded: bool               # True if confidence below threshold
    raw_lat: float = 0.0            # Pre-smoothing latitude
    raw_lon: float = 0.0            # Pre-smoothing longitude
    raw_heading_deg: float = 0.0    # Pre-smoothing heading
    processing_ms: float = 0.0     # Inference latency


@dataclass
class _TrackState:
    """Internal temporal smoothing state."""
    prev_lat: float = 0.0
    prev_lon: float = 0.0
    prev_heading: float = 0.0
    prev_confidence: float = 0.0
    is_initialized: bool = False
    frame_count: int = 0


# ──────────────────────────────────────────────────────────────────────
# Localizer
# ──────────────────────────────────────────────────────────────────────

class REOLALocalizer:
    """
    Real-time visual localization engine.

    Usage:
        loc = REOLALocalizer.from_index("./reola_index")
        for frame in video_stream:
            result = loc.localize(frame)
            print(result.latitude, result.longitude, result.heading_deg)
    """

    # ── Constants from the paper ──────────────────────────────────────
    TOP_K: int = 25                          # §3.3
    TAU: float = 0.1                         # Temperature for softmax (§3.4)
    ALPHA_BASE: float = 0.3                  # Base smoothing factor (§3.6)
    BETA: float = 0.4                        # Motion adaptation gain (§3.6)
    DELTA_AMB: float = 0.05                  # Heading ambiguity threshold (§3.5)
    CONFIDENCE_DEGRADE_THRESH: float = 0.25  # Health monitor threshold
    HEADING_SMOOTH_WINDOW: int = 5           # Circular smoothing buffer size

    # ImageNet normalization
    _TRANSFORM = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    def __init__(
        self,
        faiss_index: faiss.IndexFlatIP,
        metadata: list[dict],
        device: str | None = None,
        scales: list[ScaleConfig] | None = None,
    ):
        self.index = faiss_index
        self.metadata = metadata
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.scales = scales or SCALES

        # Build MobileNet-V3 backbone (same arch as indexer)
        base = models.mobilenet_v3_large(
            weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2,
        )
        self.backbone = torch.nn.Sequential(
            base.features,
            base.avgpool,
            torch.nn.Flatten(),
            base.classifier[0],
        ).to(self.device).eval()

        # Internal state for temporal smoothing
        self._state = _TrackState()
        self._heading_buffer: list[float] = []

        # Pre-group metadata indices by scale_id for fast filtering
        self._scale_indices: dict[str, np.ndarray] = {}
        for sc in self.scales:
            idxs = [
                i for i, m in enumerate(metadata)
                if m["scale_id"] == sc.scale_id
            ]
            self._scale_indices[sc.scale_id] = np.array(idxs, dtype=np.int64)

        logger.info(
            "REOLALocalizer ready  |  %d index vectors  |  device=%s",
            faiss_index.ntotal, self.device,
        )

    # ── Factory ───────────────────────────────────────────────────────

    @classmethod
    def from_index(
        cls,
        index_dir: str | Path,
        device: str | None = None,
    ) -> "REOLALocalizer":
        """Load a saved REOLA index and construct the localizer."""
        builder = FAISSIndexBuilder.load(index_dir)
        return cls(builder.index, builder.metadata, device=device)

    # ── Feature extraction (single frame) ─────────────────────────────

    @torch.inference_mode()
    def _extract_embedding(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Extract a single 1280-d L2-normalized embedding."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = self._TRANSFORM(rgb).unsqueeze(0).to(self.device)
        emb = self.backbone(tensor)
        emb = F.normalize(emb, p=2, dim=1)
        return emb.cpu().numpy().squeeze(0)  # (1280,)

    # ── Scale-aware resizing ──────────────────────────────────────────

    @staticmethod
    def _resize_to_scale(frame: np.ndarray, target_px: int) -> np.ndarray:
        """
        Center-crop the frame to a square and resize to target_px × target_px.
        This simulates what the reference tiles look like at that scale.
        """
        h, w = frame.shape[:2]
        side = min(h, w)
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        cropped = frame[y0 : y0 + side, x0 : x0 + side]
        resized = cv2.resize(
            cropped, (target_px, target_px), interpolation=cv2.INTER_AREA,
        )
        return resized

    # ── Core FAISS query ──────────────────────────────────────────────

    def _query_scale(
        self, embedding: np.ndarray, scale_id: str,
    ) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        """
        Query FAISS for top-k matches within a specific scale.

        Returns:
            similarities: (k,) cosine similarities.
            indices:       (k,) FAISS vector indices.
            matched_meta:  List of metadata dicts for the top-k matches.
        """
        # Full index search (IndexFlatIP searches all vectors)
        query = embedding.reshape(1, -1).astype(np.float32)
        sims_all, ids_all = self.index.search(query, self.index.ntotal)
        sims_all = sims_all.squeeze(0)
        ids_all = ids_all.squeeze(0)

        # Filter to only this scale's indices
        scale_mask = np.isin(ids_all, self._scale_indices.get(scale_id, []))
        scale_sims = sims_all[scale_mask]
        scale_ids = ids_all[scale_mask]

        # Take top-k
        k = min(self.TOP_K, len(scale_sims))
        if k == 0:
            return np.array([]), np.array([]), []

        top_k_sims = scale_sims[:k]
        top_k_ids = scale_ids[:k]

        matched_meta = [self.metadata[int(i)] for i in top_k_ids]
        return top_k_sims, top_k_ids, matched_meta

    # ── Entropy-based confidence (Eq. 3, Algorithm 1) ─────────────────

    def _compute_confidence(self, similarities: np.ndarray) -> float:
        """
        Compute confidence score for a scale's retrieval results.

        C_s = max(S_s) * (1 - H(S_s) / log(k))

        where H(S_s) = -Σ S̃_i * log(S̃_i)
        and   S̃ = softmax(S_s / τ)
        """
        if len(similarities) < 2:
            return 0.0

        k = len(similarities)

        # Softmax with temperature τ
        s_shifted = (similarities - similarities.max()) / self.TAU
        exp_s = np.exp(s_shifted)
        s_tilde = exp_s / (exp_s.sum() + 1e-12)

        # Shannon entropy
        s_tilde_safe = np.clip(s_tilde, 1e-12, 1.0)
        entropy = -np.sum(s_tilde_safe * np.log(s_tilde_safe))

        # Normalized confidence
        max_entropy = math.log(k) if k > 1 else 1.0
        confidence = float(similarities.max()) * (1.0 - entropy / max_entropy)

        return max(0.0, confidence)

    # ── Position estimation ───────────────────────────────────────────

    @staticmethod
    def _weighted_position(
        matched_meta: list[dict],
        similarities: np.ndarray,
    ) -> tuple[float, float]:
        """
        Similarity-weighted mean position from top-k matches.

        p = Σ (s_i / Σs) * p_i
        """
        if len(matched_meta) == 0:
            return 0.0, 0.0

        weights = np.clip(similarities, 0.0, None)
        w_sum = weights.sum() + 1e-12
        w_norm = weights / w_sum

        lat = sum(w * m["center_lat"] for w, m in zip(w_norm, matched_meta))
        lon = sum(w * m["center_lon"] for w, m in zip(w_norm, matched_meta))
        return float(lat), float(lon)

    # ── Heading estimation (Eq. 7 + sub-45° refinement) ───────────────

    def _estimate_heading(
        self,
        matched_meta: list[dict],
        similarities: np.ndarray,
    ) -> float:
        """
        Estimate drone heading via rotation-correlation analysis.

        1. Group matches by rotation angle.
        2. Find the dominant rotation angle (highest mean similarity).
        3. Sub-45° refinement using top-3 similarity-weighted interpolation:
            θ_refined = Σ S(θ_i) * θ_i / Σ S(θ_i)
        4. Ambiguity detection and circular smoothing with prior heading.
        """
        if not matched_meta:
            return self._state.prev_heading

        # Group similarities by rotation angle
        angle_sims: dict[float, list[float]] = {}
        for meta, sim in zip(matched_meta, similarities):
            angle = meta["rotation_deg"]
            angle_sims.setdefault(angle, []).append(float(sim))

        # Mean similarity per angle
        angle_scores: dict[float, float] = {
            angle: np.mean(sims) for angle, sims in angle_sims.items()
        }

        if not angle_scores:
            return self._state.prev_heading

        # Sort by score descending
        sorted_angles = sorted(
            angle_scores.items(), key=lambda x: x[1], reverse=True,
        )

        # Top-3 similarity-weighted interpolation (Eq. 7)
        top_n = min(3, len(sorted_angles))
        top_angles = sorted_angles[:top_n]

        # Convert to radians for circular mean
        thetas = [math.radians(a) for a, _ in top_angles]
        weights = [s for _, s in top_angles]
        w_sum = sum(weights) + 1e-12

        # Circular weighted mean using atan2(Σw*sin, Σw*cos)
        sin_sum = sum(w * math.sin(t) for w, t in zip(weights, thetas))
        cos_sum = sum(w * math.cos(t) for w, t in zip(weights, thetas))
        theta_refined = math.degrees(math.atan2(sin_sum, cos_sum)) % 360.0

        # Ambiguity detection (§3.5)
        if len(sorted_angles) >= 2:
            s1 = sorted_angles[0][1]
            s2 = sorted_angles[1][1]
            if abs(s1 - s2) < self.DELTA_AMB and self._state.is_initialized:
                # Ambiguous: use circular smoothing with prior heading
                theta_refined = self._circular_smooth(
                    theta_refined, self._state.prev_heading, alpha=0.7,
                )

        return theta_refined

    @staticmethod
    def _circular_smooth(
        new_deg: float, prev_deg: float, alpha: float,
    ) -> float:
        """Exponential smoothing on circular (angular) values."""
        diff = (new_deg - prev_deg + 180) % 360 - 180
        smoothed = prev_deg + (1 - alpha) * diff
        return smoothed % 360.0

    # ── Altitude estimation from matched scale ────────────────────────

    def _estimate_altitude(self, best_scale_id: str) -> float:
        """Return the midpoint altitude for the matched scale."""
        for sc in self.scales:
            if sc.scale_id == best_scale_id:
                return (sc.alt_min_m + sc.alt_max_m) / 2.0
        return 50.0  # fallback

    # ── Temporal smoothing (Eq. 17 & 18) ──────────────────────────────

    def _temporal_smooth(
        self,
        raw_lat: float,
        raw_lon: float,
        raw_heading: float,
        confidence: float,
    ) -> tuple[float, float, float]:
        """
        Adaptive exponential temporal smoothing.

        Motion Score = haversine(p_t, p_{t-1})
        α_adaptive = α_base * (1 - β * MotionScore)  [clamped 0.05–0.95]
        p_t = (1 - α_adaptive) * p_raw + α_adaptive * p_{t-1}
        """
        if not self._state.is_initialized:
            self._state.prev_lat = raw_lat
            self._state.prev_lon = raw_lon
            self._state.prev_heading = raw_heading
            self._state.prev_confidence = confidence
            self._state.is_initialized = True
            return raw_lat, raw_lon, raw_heading

        # Motion score (approximate meters)
        dlat = (raw_lat - self._state.prev_lat) * 111_320.0
        dlon = (
            (raw_lon - self._state.prev_lon)
            * 111_320.0
            * math.cos(math.radians(raw_lat))
        )
        motion_m = math.sqrt(dlat ** 2 + dlon ** 2)

        # Normalize motion score to [0, 1] (5m ≈ 1.0)
        motion_score = min(motion_m / 5.0, 1.0)

        # Adaptive alpha (Eq. 18)
        alpha_adaptive = self.ALPHA_BASE * (1.0 - self.BETA * motion_score)
        alpha_adaptive = max(0.05, min(0.95, alpha_adaptive))

        # Smooth position
        smooth_lat = (1.0 - alpha_adaptive) * raw_lat + alpha_adaptive * self._state.prev_lat
        smooth_lon = (1.0 - alpha_adaptive) * raw_lon + alpha_adaptive * self._state.prev_lon

        # Smooth heading (circular)
        smooth_heading = self._circular_smooth(
            raw_heading, self._state.prev_heading, alpha_adaptive,
        )

        # Update state
        self._state.prev_lat = smooth_lat
        self._state.prev_lon = smooth_lon
        self._state.prev_heading = smooth_heading
        self._state.prev_confidence = confidence
        self._state.frame_count += 1

        return smooth_lat, smooth_lon, smooth_heading

    # ── Main localization entry point ─────────────────────────────────

    def localize(self, frame_bgr: np.ndarray) -> LocalizationResult:
        """
        Localize the drone from a single downward-facing camera frame.

        Algorithm 1 (§3.4):
          For each scale:
            1. Resize frame to scale's window size.
            2. Extract MobileNet-V3 embedding.
            3. FAISS top-k retrieval within that scale.
            4. Compute entropy-based confidence C_s.
          Select s* = argmax(C_s).
          Blend position: p = Σ (C_s / ΣC) * p_s.
          Estimate heading from rotation angles.
          Apply temporal smoothing.

        Args:
            frame_bgr: Drone camera frame (BGR, any resolution).

        Returns:
            LocalizationResult with estimated lat, lon, heading, etc.
        """
        t0 = time.perf_counter()

        # ── Per-scale evaluation ──────────────────────────────────────
        scale_results: list[dict] = []

        for sc in self.scales:
            # Resize frame to this scale's reference tile size
            resized = self._resize_to_scale(frame_bgr, sc.window_px)
            embedding = self._extract_embedding(resized)

            # FAISS query
            sims, ids, matched_meta = self._query_scale(
                embedding, sc.scale_id,
            )

            if len(sims) == 0:
                scale_results.append({
                    "scale": sc,
                    "confidence": 0.0,
                    "lat": 0.0,
                    "lon": 0.0,
                    "sims": np.array([]),
                    "meta": [],
                })
                continue

            confidence = self._compute_confidence(sims)
            lat, lon = self._weighted_position(matched_meta, sims)

            scale_results.append({
                "scale": sc,
                "confidence": confidence,
                "lat": lat,
                "lon": lon,
                "sims": sims,
                "meta": matched_meta,
            })

        # ── Autonomous scale selection ────────────────────────────────
        best = max(scale_results, key=lambda r: r["confidence"])
        best_scale_id = best["scale"].scale_id

        # ── Confidence-weighted position blend (Algorithm 1, line 12) ─
        total_conf = sum(r["confidence"] for r in scale_results) + 1e-12
        raw_lat = sum(
            (r["confidence"] / total_conf) * r["lat"] for r in scale_results
        )
        raw_lon = sum(
            (r["confidence"] / total_conf) * r["lon"] for r in scale_results
        )

        # ── Heading estimation ────────────────────────────────────────
        # Use the best scale's matches for heading
        raw_heading = self._estimate_heading(best["meta"], best["sims"])

        # ── Altitude estimation ───────────────────────────────────────
        altitude_est = self._estimate_altitude(best_scale_id)

        # ── Temporal smoothing ────────────────────────────────────────
        agg_confidence = best["confidence"]
        smooth_lat, smooth_lon, smooth_heading = self._temporal_smooth(
            raw_lat, raw_lon, raw_heading, agg_confidence,
        )

        # ── Health / degradation check ────────────────────────────────
        is_degraded = agg_confidence < self.CONFIDENCE_DEGRADE_THRESH

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return LocalizationResult(
            latitude=smooth_lat,
            longitude=smooth_lon,
            heading_deg=smooth_heading,
            altitude_est_m=altitude_est,
            confidence=agg_confidence,
            best_scale=best_scale_id,
            is_degraded=is_degraded,
            raw_lat=raw_lat,
            raw_lon=raw_lon,
            raw_heading_deg=raw_heading,
            processing_ms=elapsed_ms,
        )

    # ── Reset state ───────────────────────────────────────────────────

    def reset(self) -> None:
        """Reset temporal smoothing state (e.g. for a new flight)."""
        self._state = _TrackState()
        self._heading_buffer.clear()
        logger.info("Localizer state reset")


# ──────────────────────────────────────────────────────────────────────
# Convenience: GSD calculation (used by Module B)
# ──────────────────────────────────────────────────────────────────────

def compute_drone_gsd(
    altitude_m: float,
    sensor_width_mm: float,
    focal_length_mm: float,
    image_width_px: int,
) -> float:
    """
    GSD_drone(h) = (h × sensor_width) / (focal_length × image_width)

    Args:
        altitude_m:       Drone altitude AGL in metres.
        sensor_width_mm:  Camera sensor width in mm.
        focal_length_mm:  Lens focal length in mm.
        image_width_px:   Image width in pixels.

    Returns:
        Ground Sampling Distance in m/px.
    """
    return (altitude_m * sensor_width_mm) / (focal_length_mm * image_width_px)
