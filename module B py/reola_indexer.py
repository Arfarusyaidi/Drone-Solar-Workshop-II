"""
reola_indexer.py — REOLA Offline Reference Map Indexing Pipeline
================================================================
Implements the offline phase of the REOLA architecture:
  1. Multi-scale sliding window extraction from a georeferenced satellite map.
  2. 8-angle rotation augmentation (0°–315° in 45° steps).
  3. MobileNet-V3 Large feature extraction (1280-d, L2-normalized).
  4. INT8 symmetric quantization for memory-efficient storage.
  5. FAISS IndexFlatIP construction with spatial metadata serialization.

Reference: Fares et al., "Real-Time Elevation and Orientation-Aware Visual
Localization for GNSS-Denied Drone Navigation," MDPI Drones, 2026.
"""

from __future__ import annotations

import json
import logging
import math
import pickle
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("reola.indexer")


# ──────────────────────────────────────────────────────────────────────
# 1. Scale Configuration
# ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ScaleConfig:
    """
    Multi-scale window specification from REOLA Table 1.

    Attributes:
        scale_id:   Human-readable label (S1–S5).
        window_px:  Tile edge length in pixels on the reference map.
        alt_min_m:  Minimum drone altitude this scale covers (meters).
        alt_max_m:  Maximum drone altitude this scale covers (meters).
        stride_px:  Sliding-window stride (50 % overlap → stride = window_px // 2).
    """
    scale_id: str
    window_px: int
    alt_min_m: float
    alt_max_m: float
    stride_px: int = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "stride_px", self.window_px // 2)


# Paper §3.1 — Five canonical scales
SCALES: list[ScaleConfig] = [
    ScaleConfig("S1",  64,   5,  25),
    ScaleConfig("S2",  96,  15,  35),
    ScaleConfig("S3", 128,  25,  50),
    ScaleConfig("S4", 192,  40,  80),
    ScaleConfig("S5", 256,  60, 150),
]

# 8 precomputed rotation angles (§3.2)
ROTATION_ANGLES_DEG: list[float] = [
    0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0,
]


# ──────────────────────────────────────────────────────────────────────
# 2. Reference Map Slicer
# ──────────────────────────────────────────────────────────────────────

@dataclass
class TileMetadata:
    """Spatial metadata for a single reference tile."""
    tile_id: int
    scale_id: str
    rotation_deg: float
    center_lat: float
    center_lon: float
    row: int
    col: int


class ReferenceMapSlicer:
    """
    Extracts multi-scale sliding-window tiles from a georeferenced
    satellite image.  The map is assumed to have a known origin
    (top-left corner lat/lon) and a uniform GSD (meters/pixel).

    Reference GSD = 1.0 m/px (§3.1).
    """

    def __init__(
        self,
        map_image: np.ndarray,
        origin_lat: float,
        origin_lon: float,
        reference_gsd: float = 1.0,
        scales: list[ScaleConfig] | None = None,
    ):
        """
        Args:
            map_image:     BGR satellite image (H × W × 3).
            origin_lat:    Latitude of the top-left pixel.
            origin_lon:    Longitude of the top-left pixel.
            reference_gsd: Ground Sampling Distance of the map (m/px).
            scales:        Scale configs; defaults to the 5 REOLA scales.
        """
        self.map_image = map_image
        self.map_h, self.map_w = map_image.shape[:2]
        self.origin_lat = origin_lat
        self.origin_lon = origin_lon
        self.gsd = reference_gsd
        self.scales = scales or SCALES

        # Approximate metres-per-degree at this latitude
        self._m_per_deg_lat = 111_320.0
        self._m_per_deg_lon = 111_320.0 * math.cos(math.radians(origin_lat))

    # ── pixel ↔ geodetic helpers ──────────────────────────────────────

    def _pixel_to_latlon(self, row: int, col: int) -> tuple[float, float]:
        """Convert pixel (row, col) to (lat, lon)."""
        north_m = row * self.gsd          # positive south (row increases downward)
        east_m = col * self.gsd
        lat = self.origin_lat - north_m / self._m_per_deg_lat
        lon = self.origin_lon + east_m / self._m_per_deg_lon
        return lat, lon

    # ── main extraction ───────────────────────────────────────────────

    def extract_tiles(self) -> tuple[list[np.ndarray], list[TileMetadata]]:
        """
        Slide each scale window across the map and yield cropped tiles
        (before rotation — rotations are added by RotationAugmentor).

        Returns:
            tiles:    List of BGR tile images.
            metadata: Corresponding TileMetadata per tile.
        """
        tiles: list[np.ndarray] = []
        metadata: list[TileMetadata] = []
        tile_id = 0

        for sc in self.scales:
            w = sc.window_px
            s = sc.stride_px
            n_rows = (self.map_h - w) // s + 1
            n_cols = (self.map_w - w) // s + 1

            logger.info(
                "Scale %s  window=%dpx  stride=%dpx  grid=%d×%d  tiles=%d",
                sc.scale_id, w, s, n_rows, n_cols, n_rows * n_cols,
            )

            for r in range(n_rows):
                for c in range(n_cols):
                    y0 = r * s
                    x0 = c * s
                    crop = self.map_image[y0 : y0 + w, x0 : x0 + w].copy()

                    center_row = y0 + w // 2
                    center_col = x0 + w // 2
                    lat, lon = self._pixel_to_latlon(center_row, center_col)

                    meta = TileMetadata(
                        tile_id=tile_id,
                        scale_id=sc.scale_id,
                        rotation_deg=0.0,   # base rotation
                        center_lat=lat,
                        center_lon=lon,
                        row=r,
                        col=c,
                    )
                    tiles.append(crop)
                    metadata.append(meta)
                    tile_id += 1

        logger.info("Total base tiles extracted: %d", len(tiles))
        return tiles, metadata


# ──────────────────────────────────────────────────────────────────────
# 3. Rotation Augmentor
# ──────────────────────────────────────────────────────────────────────

class RotationAugmentor:
    """
    Generates 8 orientation-augmented copies of each tile using
    anti-aliased bilinear interpolation (§3.2).
    """

    def __init__(
        self,
        angles_deg: list[float] | None = None,
    ):
        self.angles = angles_deg or ROTATION_ANGLES_DEG

    def augment(
        self,
        tiles: list[np.ndarray],
        metadata: list[TileMetadata],
    ) -> tuple[list[np.ndarray], list[TileMetadata]]:
        """
        For each tile, produce len(self.angles) rotated variants.

        Returns:
            aug_tiles:    Rotated tile images.
            aug_metadata: Updated metadata (rotation_deg set per variant).
        """
        aug_tiles: list[np.ndarray] = []
        aug_metadata: list[TileMetadata] = []
        new_id = 0

        for tile, meta in zip(tiles, metadata):
            h, w = tile.shape[:2]
            center = (w / 2.0, h / 2.0)

            for angle in self.angles:
                if angle == 0.0:
                    rotated = tile.copy()
                else:
                    M = cv2.getRotationMatrix2D(center, -angle, 1.0)
                    rotated = cv2.warpAffine(
                        tile,
                        M,
                        (w, h),
                        flags=cv2.INTER_LINEAR | cv2.WARP_FILL_OUTLIERS,
                        borderMode=cv2.BORDER_REFLECT_101,
                    )

                new_meta = TileMetadata(
                    tile_id=new_id,
                    scale_id=meta.scale_id,
                    rotation_deg=angle,
                    center_lat=meta.center_lat,
                    center_lon=meta.center_lon,
                    row=meta.row,
                    col=meta.col,
                )
                aug_tiles.append(rotated)
                aug_metadata.append(new_meta)
                new_id += 1

        logger.info(
            "Rotation augmentation: %d base → %d augmented tiles (%d angles)",
            len(tiles), len(aug_tiles), len(self.angles),
        )
        return aug_tiles, aug_metadata


# ──────────────────────────────────────────────────────────────────────
# 4. MobileNet-V3 Feature Extractor
# ──────────────────────────────────────────────────────────────────────

class MobileNetV3Extractor:
    """
    Extracts 1280-dimensional L2-normalized embeddings from image tiles
    using MobileNet-V3 Large (§3.2).

    The final classification head is removed; the penultimate projection
    layer output is used directly.
    """

    # ImageNet normalization (required by torchvision pretrained weights)
    _TRANSFORM = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    def __init__(self, device: str | None = None, batch_size: int = 64):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch_size = batch_size

        # Load MobileNet-V3 Large and strip the classifier head
        base = models.mobilenet_v3_large(
            weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2,
        )
        # features → avgpool → classifier[0] (Linear 960→1280)
        # We keep up to the first linear projection (1280-d)
        self.backbone = torch.nn.Sequential(
            base.features,
            base.avgpool,
            torch.nn.Flatten(),
            base.classifier[0],   # Linear(960, 1280)
        ).to(self.device).eval()

        logger.info(
            "MobileNet-V3 Large loaded on %s  (embedding dim = 1280)",
            self.device,
        )

    @torch.inference_mode()
    def extract(self, tiles: list[np.ndarray]) -> np.ndarray:
        """
        Extract L2-normalized 1280-d embeddings for a list of BGR tiles.

        Args:
            tiles: List of BGR numpy images (any size).

        Returns:
            embeddings: (N, 1280) float32 numpy array, L2-normalized.
        """
        all_embeddings: list[np.ndarray] = []
        n = len(tiles)

        for start in range(0, n, self.batch_size):
            batch_imgs = tiles[start : start + self.batch_size]
            tensors = torch.stack([
                self._TRANSFORM(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                for img in batch_imgs
            ]).to(self.device)

            emb = self.backbone(tensors)                     # (B, 1280)
            emb = F.normalize(emb, p=2, dim=1)              # L2 normalize
            all_embeddings.append(emb.cpu().numpy())

            if (start // self.batch_size) % 50 == 0:
                logger.info("  extracted %d / %d", start + len(batch_imgs), n)

        embeddings = np.concatenate(all_embeddings, axis=0)  # (N, 1280)
        logger.info("Feature extraction complete: shape %s", embeddings.shape)
        return embeddings


# ──────────────────────────────────────────────────────────────────────
# 5. INT8 Symmetric Quantization
# ──────────────────────────────────────────────────────────────────────

def quantize_int8(embeddings_fp32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    INT8 symmetric quantization (§3.2):
        scale = max(|e_fp32|) / 127
        e_int8 = round(e_fp32 / scale)

    Args:
        embeddings_fp32: (N, D) float32 embeddings.

    Returns:
        embeddings_int8: (N, D) int8 array.
        scales:          (N,) float32 per-vector scale factors.
    """
    abs_max = np.abs(embeddings_fp32).max(axis=1, keepdims=True)  # (N, 1)
    abs_max = np.maximum(abs_max, 1e-8)  # avoid division by zero
    scales = (abs_max / 127.0).squeeze(1)  # (N,)

    embeddings_int8 = np.clip(
        np.round(embeddings_fp32 / abs_max * 127.0), -127, 127
    ).astype(np.int8)

    logger.info(
        "INT8 quantization: %s fp32 → %s int8  (%.1f MB → %.1f MB)",
        embeddings_fp32.shape,
        embeddings_int8.shape,
        embeddings_fp32.nbytes / 1e6,
        embeddings_int8.nbytes / 1e6,
    )
    return embeddings_int8, scales


def dequantize_int8(
    embeddings_int8: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    """Reconstruct float32 embeddings from INT8 + scale factors."""
    return embeddings_int8.astype(np.float32) * scales[:, np.newaxis] / 127.0


# ──────────────────────────────────────────────────────────────────────
# 6. FAISS Index Builder
# ──────────────────────────────────────────────────────────────────────

class FAISSIndexBuilder:
    """
    Builds a FAISS IndexFlatIP (Inner Product ≡ Cosine Similarity on
    L2-normalized vectors) and a parallel metadata store (§3.3).
    """

    def __init__(self, embedding_dim: int = 1280):
        self.dim = embedding_dim
        self.index: faiss.IndexFlatIP | None = None
        self.metadata: list[dict] = []

    def build(
        self,
        embeddings_fp32: np.ndarray,
        tile_metadata: list[TileMetadata],
    ) -> None:
        """
        Populate the FAISS index and metadata store.

        Args:
            embeddings_fp32: (N, 1280) L2-normalized float32 vectors.
            tile_metadata:   Corresponding TileMetadata list (len = N).
        """
        assert embeddings_fp32.shape[0] == len(tile_metadata), (
            f"Embedding count {embeddings_fp32.shape[0]} != metadata count "
            f"{len(tile_metadata)}"
        )
        assert embeddings_fp32.shape[1] == self.dim

        # Ensure contiguous C-order float32 for FAISS
        vecs = np.ascontiguousarray(embeddings_fp32, dtype=np.float32)

        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(vecs)

        self.metadata = [
            {
                "tile_id": m.tile_id,
                "scale_id": m.scale_id,
                "rotation_deg": m.rotation_deg,
                "center_lat": m.center_lat,
                "center_lon": m.center_lon,
                "row": m.row,
                "col": m.col,
            }
            for m in tile_metadata
        ]

        logger.info(
            "FAISS IndexFlatIP built: %d vectors × %d dims",
            self.index.ntotal, self.dim,
        )

    def save(self, output_dir: str | Path) -> None:
        """Persist index + metadata + quantized embeddings to disk."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(out / "reola_index.faiss"))
        with open(out / "reola_metadata.json", "w") as f:
            json.dump(self.metadata, f)

        logger.info("Index saved to %s", out)

    @classmethod
    def load(cls, index_dir: str | Path) -> "FAISSIndexBuilder":
        """Load a previously saved index from disk."""
        d = Path(index_dir)
        builder = cls()
        builder.index = faiss.read_index(str(d / "reola_index.faiss"))
        builder.dim = builder.index.d

        with open(d / "reola_metadata.json") as f:
            builder.metadata = json.load(f)

        logger.info(
            "Index loaded: %d vectors × %d dims",
            builder.index.ntotal, builder.dim,
        )
        return builder


# ──────────────────────────────────────────────────────────────────────
# 7. Full Indexing Pipeline
# ──────────────────────────────────────────────────────────────────────

def build_reola_index(
    satellite_map_path: str | Path,
    origin_lat: float,
    origin_lon: float,
    output_dir: str | Path,
    reference_gsd: float = 1.0,
    device: str | None = None,
    batch_size: int = 64,
    scales: list[ScaleConfig] | None = None,
) -> FAISSIndexBuilder:
    """
    End-to-end offline indexing:
      satellite map → tiles → rotations → embeddings → FAISS index.

    Args:
        satellite_map_path: Path to satellite image (PNG/JPG/TIFF).
        origin_lat:         Latitude of the top-left pixel.
        origin_lon:         Longitude of the top-left pixel.
        output_dir:         Directory to save index artifacts.
        reference_gsd:      Map GSD in m/px (default 1.0).
        device:             Torch device string (default: auto).
        batch_size:         Inference batch size.
        scales:             Custom scale configs (default: REOLA 5-scale).

    Returns:
        Populated FAISSIndexBuilder instance.
    """
    t0 = time.perf_counter()

    # ── Load satellite map ────────────────────────────────────────────
    logger.info("Loading satellite map: %s", satellite_map_path)
    sat_map = cv2.imread(str(satellite_map_path))
    if sat_map is None:
        raise FileNotFoundError(f"Cannot read image: {satellite_map_path}")
    logger.info("Map size: %d × %d px", sat_map.shape[1], sat_map.shape[0])

    # ── Step 1: Multi-scale tile extraction ───────────────────────────
    slicer = ReferenceMapSlicer(
        sat_map, origin_lat, origin_lon, reference_gsd, scales,
    )
    base_tiles, base_meta = slicer.extract_tiles()

    # ── Step 2: 8-angle rotation augmentation ─────────────────────────
    augmentor = RotationAugmentor()
    aug_tiles, aug_meta = augmentor.augment(base_tiles, base_meta)

    # ── Step 3: Feature extraction ────────────────────────────────────
    extractor = MobileNetV3Extractor(device=device, batch_size=batch_size)
    embeddings = extractor.extract(aug_tiles)

    # ── Step 4: INT8 quantization (for archival; FAISS uses fp32) ─────
    emb_int8, scales_arr = quantize_int8(embeddings)

    # Save quantized embeddings for edge deployment
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings_int8.npy", emb_int8)
    np.save(out / "quantization_scales.npy", scales_arr)

    # ── Step 5: FAISS index construction ──────────────────────────────
    builder = FAISSIndexBuilder(embedding_dim=embeddings.shape[1])
    builder.build(embeddings, aug_meta)
    builder.save(output_dir)

    elapsed = time.perf_counter() - t0
    logger.info(
        "REOLA index built in %.1f s  |  %d total vectors",
        elapsed, builder.index.ntotal,
    )
    return builder


# ──────────────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="REOLA Offline Indexer — build reference FAISS index",
    )
    parser.add_argument("--map", required=True, help="Path to satellite map image")
    parser.add_argument("--lat", type=float, required=True, help="Top-left latitude")
    parser.add_argument("--lon", type=float, required=True, help="Top-left longitude")
    parser.add_argument("--output", default="./reola_index", help="Output directory")
    parser.add_argument("--gsd", type=float, default=1.0, help="Map GSD (m/px)")
    parser.add_argument("--device", default=None, help="Torch device")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    build_reola_index(
        satellite_map_path=args.map,
        origin_lat=args.lat,
        origin_lon=args.lon,
        output_dir=args.output,
        reference_gsd=args.gsd,
        device=args.device,
        batch_size=args.batch_size,
    )
