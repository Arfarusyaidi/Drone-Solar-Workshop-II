#!/usr/bin/env python3
"""
monocular_depth_model.py — Depth-Anything-V2-Small (Apache-2.0) Edge Adapter & Scale Anchoring
===============================================================================================
Hardware-agnostic neural depth module feeding `pipeline/obstacle_perception_3d.py`:

  1. Runs `Depth-Anything-V2-Small` (24.8M, Apache-2.0 — the only commercially permissive
     size in Depth Anything V2) via ONNX Runtime (TensorRT / CUDA / CPU) at edge-friendly
     ViT-S/14 resolutions (`308x308` or `392x392`, ~15-25 ms TRT FP16 on Jetson Orin Nano).
  2. Solves monocular aerial scale drift via **Online Metric Scale Anchoring** against:
     - Sparse metric stereo / 3D LiDAR depth returns (robust Huber / median affine fit), OR
     - Downward `DISTANCE_SENSOR` AGL ground-plane slant range.
  3. Provides **Stereo-Hole Thin-Pole Fusion** (`fuse_stereo_with_neural_depth`) so thin
     poles & cables that cause stereo invalid-depth holes are filled cleanly using
     scale-anchored neural depth before entering `LocalObstacleMap3D`.

Lazy dependency design: `onnxruntime` is imported lazily so offline/headless environments
can use scale-anchoring, stereo-hole fusion, and mock backends without breaking CI.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ONNX_PATH = ROOT / "module_c" / "models" / "depth_anything_v2_small.onnx"
DEFAULT_PTH_PATH = ROOT / "module_c" / "models" / "depth_anything_v2_vits.pth"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _robust_affine_fit(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """Robust least-squares with MAD outlier rejection: y ≈ scale * x + shift.
    Returns `(scale, shift, residual_median_m)`."""
    xf = np.asarray(x, dtype=np.float64).reshape(-1)
    yf = np.asarray(y, dtype=np.float64).reshape(-1)
    valid = np.isfinite(xf) & np.isfinite(yf)
    xf, yf = xf[valid], yf[valid]
    if xf.size < 4:
        return 1.0, 0.0, float("inf")

    # Initial OLS fit
    A = np.stack([xf, np.ones_like(xf)], axis=1)
    coef, _, _, _ = np.linalg.lstsq(A, yf, rcond=None)
    scale, shift = float(coef[0]), float(coef[1])

    # Two IRLS / MAD-clipped refinement rounds to reject sky & foreground outliers
    for _ in range(2):
        pred = scale * xf + shift
        resid = np.abs(yf - pred)
        mad = float(np.median(resid))
        thr = max(0.35, 2.5 * 1.4826 * mad)
        inliers = resid <= thr
        if int(np.sum(inliers)) >= 4:
            Ai = np.stack([xf[inliers], np.ones(int(np.sum(inliers)), dtype=np.float64)], axis=1)
            coef, _, _, _ = np.linalg.lstsq(Ai, yf[inliers], rcond=None)
            scale, shift = float(coef[0]), float(coef[1])

    final_resid = float(np.median(np.abs(yf - (scale * xf + shift))))
    return scale, shift, final_resid


def anchor_monocular_depth_to_metric(
    rel_output: np.ndarray,
    *,
    output_mode: str = "inverse",
    sparse_metric_depth: Optional[np.ndarray] = None,
    alt_agl_m: Optional[float] = None,
    fy: float = 520.0,
    cy: Optional[float] = None,
    pitch_deg: float = 0.0,
    min_range_m: float = 0.35,
    max_range_m: float = 20.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Convert relative/inverse monocular neural depth into metric metres using live sensors.

    - `output_mode="inverse"`: Larger raw values mean closer objects (standard Depth-Anything-V2
      relative disparity output; `depth_m ≈ 1 / (a * raw + b)` or affine in `1 / (raw + eps)`).
    - `output_mode="direct"`: Larger raw values mean farther objects (metric-head fine-tune).
    """
    raw = np.asarray(rel_output, dtype=np.float32)
    h, w = raw.shape[:2]
    cy_val = (0.5 * h) if cy is None else float(cy)

    # Convert inverse disparity to positive depth-proportional proxy
    if output_mode == "inverse":
        pos_raw = np.maximum(raw, 1e-4)
        # Normalize proxy to median ~1.0 for numerical conditioning
        med_r = float(np.nanmedian(pos_raw[np.isfinite(pos_raw)])) if np.any(np.isfinite(pos_raw)) else 1.0
        proxy = (max(med_r, 1e-4) / pos_raw).astype(np.float64)
    else:
        proxy = np.maximum(raw.astype(np.float64), 1e-4)

    # Mode 1 (Best): Anchor against sparse metric stereo or 3D LiDAR pixels
    if sparse_metric_depth is not None and sparse_metric_depth.shape == raw.shape:
        sm = np.asarray(sparse_metric_depth, dtype=np.float64)
        mask = np.isfinite(sm) & (sm >= min_range_m) & (sm <= max_range_m) & np.isfinite(proxy)
        if int(np.sum(mask)) >= 12:
            scale, shift, med_err = _robust_affine_fit(proxy[mask], sm[mask])
            if scale > 0.05 and math.isfinite(scale) and math.isfinite(shift):
                metric = np.clip(scale * proxy + shift, min_range_m, max_range_m).astype(np.float32)
                return metric, {
                    "anchor_mode": "sparse_metric_sensor",
                    "anchor_points": int(np.sum(mask)),
                    "scale": round(scale, 4),
                    "shift_m": round(shift, 4),
                    "median_fit_err_m": round(med_err, 3),
                }

    # Mode 2: Anchor bottom ground-plane rows against downward DISTANCE_SENSOR AGL
    if alt_agl_m is not None and math.isfinite(float(alt_agl_m)) and float(alt_agl_m) >= 0.4:
        agl = float(alt_agl_m)
        row_start = int(0.75 * h)
        vs = np.arange(row_start, h, dtype=np.float64)
        # Depression angle below horizon for each bottom image row
        dep_rad = np.arctan2(vs - cy_val, max(1.0, float(fy))) - math.radians(float(pitch_deg))
        valid_rows = dep_rad > math.radians(4.0)
        if np.any(valid_rows):
            vs_v = vs[valid_rows]
            exp_slant_z = np.clip(agl / np.sin(dep_rad[valid_rows]), min_range_m, max_range_m)
            band_proxy = np.nanmedian(proxy[vs_v.astype(int), :], axis=1)
            good = np.isfinite(band_proxy) & (band_proxy > 1e-4)
            if int(np.sum(good)) >= 4:
                # Pure ratio scale keeps zero-crossing impossible for ground anchoring
                ratios = exp_slant_z[good] / band_proxy[good]
                scale = float(np.median(ratios))
                metric = np.clip(scale * proxy, min_range_m, max_range_m).astype(np.float32)
                med_err = float(np.median(np.abs(scale * band_proxy[good] - exp_slant_z[good])))
                return metric, {
                    "anchor_mode": "agl_ground_plane",
                    "anchor_rows": int(np.sum(good)),
                    "scale": round(scale, 4),
                    "shift_m": 0.0,
                    "median_fit_err_m": round(med_err, 3),
                }

    # Mode 3 (Fallback): Conservative unanchored scaling with wide uncertainty margin
    p_lo = float(np.nanpercentile(proxy, 5)) if np.any(np.isfinite(proxy)) else 1.0
    p_hi = float(np.nanpercentile(proxy, 95)) if np.any(np.isfinite(proxy)) else 2.0
    span = max(1e-4, p_hi - p_lo)
    norm = np.clip((proxy - p_lo) / span, 0.0, 1.0)
    metric = (min_range_m + norm * (min(max_range_m, 12.0) - min_range_m)).astype(np.float32)
    return metric, {"anchor_mode": "unanchored_conservative", "scale": None, "shift_m": None, "median_fit_err_m": None}


def fuse_stereo_with_neural_depth(
    stereo_depth_m: np.ndarray,
    neural_raw_depth: np.ndarray,
    *,
    output_mode: str = "inverse",
    alt_agl_m: Optional[float] = None,
    fy: float = 520.0,
    cy: Optional[float] = None,
    min_range_m: float = 0.35,
    max_range_m: float = 15.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Hybrid Stereo + Depth-Anything-V2 Fusion:
      1. Anchors neural depth to metric metres using valid stereo pixels.
      2. Preserves metric stereo pixels wherever valid.
      3. Fills stereo invalid-depth holes (`NaN` / `<= 0.05 m`, e.g., thin poles & wires)
         using the scale-anchored neural depth!
    """
    st_arr = np.asarray(stereo_depth_m, dtype=np.float32)
    neural_metric, anchor_info = anchor_monocular_depth_to_metric(
        neural_raw_depth,
        output_mode=output_mode,
        sparse_metric_depth=st_arr,
        alt_agl_m=alt_agl_m,
        fy=fy,
        cy=cy,
        min_range_m=min_range_m,
        max_range_m=max_range_m,
    )
    stereo_valid = np.isfinite(st_arr) & (st_arr >= min_range_m) & (st_arr <= max_range_m)
    holes = ~stereo_valid
    fused = np.where(stereo_valid, st_arr, neural_metric).astype(np.float32)
    info = dict(anchor_info)
    info["stereo_valid_pct"] = round(100.0 * float(np.mean(stereo_valid)), 1)
    info["neural_holes_filled_pct"] = round(100.0 * float(np.mean(holes)), 1)
    return fused, info


def _build_depth_anything_v2_vits_torch():
    """
    Minimal self-contained PyTorch implementation of official Depth-Anything-V2-Small
    (DINOv2 ViT-S/14 backbone + DPTHead, 24.8M params, Apache-2.0) requiring ONLY `torch`
    (no `timm`, `transformers`, or external repo clone). Matches official
    `depth_anything_v2_vits.pth` state_dict keys 1:1 with `strict=True`.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _PatchEmbed(nn.Module):
        def __init__(self, embed_dim: int = 384, patch_size: int = 14) -> None:
            super().__init__()
            self.patch_size = patch_size
            self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x).flatten(2).transpose(1, 2)

    class _Attention(nn.Module):
        def __init__(self, dim: int = 384, num_heads: int = 6) -> None:
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.qkv = nn.Linear(dim, dim * 3, bias=True)
            self.proj = nn.Linear(dim, dim, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, n, c = x.shape
            qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            out = F.scaled_dot_product_attention(q, k, v)
            return self.proj(out.transpose(1, 2).reshape(b, n, c))

    class _LayerScale(nn.Module):
        def __init__(self, dim: int = 384) -> None:
            super().__init__()
            self.gamma = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.gamma

    class _Mlp(nn.Module):
        def __init__(self, dim: int = 384, hidden_dim: int = 1536) -> None:
            super().__init__()
            self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
            self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(F.gelu(self.fc1(x)))

    class _Block(nn.Module):
        def __init__(self, dim: int = 384, num_heads: int = 6) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(dim, eps=1e-6)
            self.attn = _Attention(dim, num_heads)
            self.ls1 = _LayerScale(dim)
            self.norm2 = nn.LayerNorm(dim, eps=1e-6)
            self.mlp = _Mlp(dim, dim * 4)
            self.ls2 = _LayerScale(dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.ls1(self.attn(self.norm1(x)))
            x = x + self.ls2(self.mlp(self.norm2(x)))
            return x

    class _DinoV2ViTS(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch_size = 14
            self.embed_dim = 384
            self.cls_token = nn.Parameter(torch.zeros(1, 1, 384))
            self.pos_embed = nn.Parameter(torch.zeros(1, 1370, 384))
            self.mask_token = nn.Parameter(torch.zeros(1, 384))
            self.patch_embed = _PatchEmbed(384, 14)
            self.blocks = nn.ModuleList([_Block(384, 6) for _ in range(12)])
            self.norm = nn.LayerNorm(384, eps=1e-6)

        def _interpolate_pos_encoding(self, x: torch.Tensor, w: int, h: int) -> torch.Tensor:
            npatch = x.shape[1] - 1
            n_ref = self.pos_embed.shape[1] - 1
            if npatch == n_ref and w == h:
                return self.pos_embed
            class_pos = self.pos_embed[:, :1]
            patch_pos = self.pos_embed[:, 1:]
            dim = x.shape[-1]
            w0 = w // self.patch_size
            h0 = h // self.patch_size
            side = int(math.isqrt(n_ref))
            patch_pos = patch_pos.reshape(1, side, side, dim).permute(0, 3, 1, 2)
            patch_pos = F.interpolate(
                patch_pos.float(),
                size=(h0, w0),
                mode="bicubic",
                align_corners=False,
            ).to(x.dtype)
            patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, dim)
            return torch.cat((class_pos, patch_pos), dim=1)

        def get_intermediate_layers(self, x: torch.Tensor, layer_ids: Tuple[int, ...] = (2, 5, 8, 11)) -> List[torch.Tensor]:
            b, _, h, w = x.shape
            tokens = self.patch_embed(x)
            cls_tok = self.cls_token.expand(b, -1, -1)
            tokens = torch.cat((cls_tok, tokens), dim=1)
            tokens = tokens + self._interpolate_pos_encoding(tokens, w, h)
            wanted = set(layer_ids)
            outs: List[torch.Tensor] = []
            for idx, blk in enumerate(self.blocks):
                tokens = blk(tokens)
                if idx in wanted:
                    normed = self.norm(tokens)
                    outs.append(normed[:, 1:])
            return outs

    class _ResidualConvUnit(nn.Module):
        def __init__(self, features: int = 64) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
            self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = F.relu(x, inplace=False)
            out = self.conv1(out)
            out = F.relu(out, inplace=False)
            out = self.conv2(out)
            return out + x

    class _FeatureFusionBlock(nn.Module):
        def __init__(self, features: int = 64) -> None:
            super().__init__()
            self.resConfUnit1 = _ResidualConvUnit(features)
            self.resConfUnit2 = _ResidualConvUnit(features)
            self.out_conv = nn.Conv2d(features, features, kernel_size=1, stride=1, padding=0, bias=True)

        def forward(self, *xs: torch.Tensor, size: Optional[Tuple[int, int]] = None) -> torch.Tensor:
            out = xs[0]
            if len(xs) == 2:
                out = out + self.resConfUnit1(xs[1])
            out = self.resConfUnit2(out)
            if size is not None:
                out = F.interpolate(out, size=size, mode="bilinear", align_corners=True)
            else:
                out = F.interpolate(out, scale_factor=2.0, mode="bilinear", align_corners=True)
            return self.out_conv(out)

    class _Scratch(nn.Module):
        def __init__(self, features: int = 64, out_channels: Tuple[int, ...] = (48, 96, 192, 384)) -> None:
            super().__init__()
            self.layer1_rn = nn.Conv2d(out_channels[0], features, 3, stride=1, padding=1, bias=False)
            self.layer2_rn = nn.Conv2d(out_channels[1], features, 3, stride=1, padding=1, bias=False)
            self.layer3_rn = nn.Conv2d(out_channels[2], features, 3, stride=1, padding=1, bias=False)
            self.layer4_rn = nn.Conv2d(out_channels[3], features, 3, stride=1, padding=1, bias=False)
            self.refinenet1 = _FeatureFusionBlock(features)
            self.refinenet2 = _FeatureFusionBlock(features)
            self.refinenet3 = _FeatureFusionBlock(features)
            self.refinenet4 = _FeatureFusionBlock(features)
            self.output_conv1 = nn.Conv2d(features, features // 2, kernel_size=3, stride=1, padding=1)
            self.output_conv2 = nn.Sequential(
                nn.Conv2d(features // 2, 32, kernel_size=3, stride=1, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 1, kernel_size=1, stride=1, padding=0),
                nn.ReLU(inplace=True),
            )

    class _DPTHead(nn.Module):
        def __init__(self, in_channels: int = 384, features: int = 64, out_channels: Tuple[int, ...] = (48, 96, 192, 384)) -> None:
            super().__init__()
            self.projects = nn.ModuleList([nn.Conv2d(in_channels, oc, kernel_size=1, stride=1, padding=0) for oc in out_channels])
            self.resize_layers = nn.ModuleList([
                nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0),
                nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0),
                nn.Identity(),
                nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),
            ])
            self.scratch = _Scratch(features=features, out_channels=out_channels)

        def forward(self, out_features: List[torch.Tensor], patch_h: int, patch_w: int) -> torch.Tensor:
            layers: List[torch.Tensor] = []
            for i, feat in enumerate(out_features):
                x = feat.permute(0, 2, 1).reshape(feat.shape[0], feat.shape[-1], patch_h, patch_w)
                x = self.projects[i](x)
                x = self.resize_layers[i](x)
                layers.append(x)
            l1 = self.scratch.layer1_rn(layers[0])
            l2 = self.scratch.layer2_rn(layers[1])
            l3 = self.scratch.layer3_rn(layers[2])
            l4 = self.scratch.layer4_rn(layers[3])
            p4 = self.scratch.refinenet4(l4, size=l3.shape[2:])
            p3 = self.scratch.refinenet3(p4, l3, size=l2.shape[2:])
            p2 = self.scratch.refinenet2(p3, l2, size=l1.shape[2:])
            p1 = self.scratch.refinenet1(p2, l1)
            out = self.scratch.output_conv1(p1)
            out = F.interpolate(out, size=(patch_h * 14, patch_w * 14), mode="bilinear", align_corners=True)
            out = self.scratch.output_conv2(out)
            return out.squeeze(1)

    class _DepthAnythingV2ViTS(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pretrained = _DinoV2ViTS()
            self.depth_head = _DPTHead(384, 64, (48, 96, 192, 384))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            patch_h, patch_w = x.shape[-2] // 14, x.shape[-1] // 14
            feats = self.pretrained.get_intermediate_layers(x, (2, 5, 8, 11))
            return self.depth_head(feats, patch_h, patch_w)

    return _DepthAnythingV2ViTS()


class DepthAnythingV2Adapter:
    """
    Edge inference wrapper for `Depth-Anything-V2-Small` (24.8M, Apache-2.0) supporting:
      - ONNX Runtime / TensorRT (`depth_anything_v2_small.onnx`) for lowest edge latency, AND
      - Native PyTorch ViT-S/14 (`depth_anything_v2_vits.pth`) with zero extra dependencies.

    Default input resolution `308x308` (22x22 ViT-S/14 patches) balances thin-pole detail
    with Jetson Orin Nano 8 GB memory alongside Module A YOLO26n.
    """

    def __init__(
        self,
        onnx_path: Path = DEFAULT_ONNX_PATH,
        *,
        pth_path: Path = DEFAULT_PTH_PATH,
        input_size: int = 308,
        output_mode: str = "inverse",
        providers: Optional[List[str]] = None,
        device: Optional[str] = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.pth_path = Path(pth_path)
        # ViT-S/14 requires dimensions divisible by 14
        self.input_size = max(140, (int(input_size) // 14) * 14)
        self.output_mode = output_mode
        self._session: Any = None
        self._torch_model: Any = None
        self._torch_device: str = "cpu"
        self._backend: str = "not_loaded"
        self._provider: str = "not_loaded"
        self._load_error: Optional[str] = None
        self._requested_providers = providers
        self._requested_device = device

        if self.onnx_path.is_file():
            self._init_onnx_session()
        if self._session is None and self.pth_path.is_file():
            self._init_torch_model()

    def _init_onnx_session(self) -> None:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            avail = list(ort.get_available_providers())
            wanted = self._requested_providers or [
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ]
            chosen = [p for p in wanted if p in avail] or ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(str(self.onnx_path), providers=chosen)
            self._backend = "onnxruntime"
            self._provider = str(self._session.get_providers()[0])
            self._load_error = None
        except Exception as exc:
            self._session = None
            self._load_error = str(exc)

    def _init_torch_model(self) -> None:
        try:
            import torch

            dev = self._requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
            model = _build_depth_anything_v2_vits_torch()
            sd = torch.load(str(self.pth_path), map_location="cpu", weights_only=True)
            model.load_state_dict(sd, strict=True)
            model.eval().to(dev)
            self._torch_model = model
            self._torch_device = dev
            self._backend = "pytorch"
            self._provider = f"PyTorch ({dev})"
            self._load_error = None
        except Exception as exc:
            self._torch_model = None
            self._load_error = str(exc)

    @property
    def is_ready(self) -> bool:
        return self._session is not None or self._torch_model is not None

    def status(self) -> Dict[str, Any]:
        return {
            "model": "Depth-Anything-V2-Small (24.8M)",
            "license": "Apache-2.0",
            "backend": self._backend,
            "onnx_path": str(self.onnx_path),
            "onnx_present": self.onnx_path.is_file(),
            "pth_path": str(self.pth_path),
            "pth_present": self.pth_path.is_file(),
            "ready": self.is_ready,
            "provider": self._provider,
            "input_size": self.input_size,
            "load_error": self._load_error,
        }

    def export_to_onnx(self, out_path: Optional[Path] = None, opset: int = 17) -> Path:
        """Export the loaded PyTorch `.pth` checkpoint to ONNX for TensorRT/Jetson deployment."""
        if self._torch_model is None:
            raise RuntimeError("PyTorch Depth-Anything-V2-Small model must be loaded to export ONNX.")
        import torch

        target = Path(out_path) if out_path is not None else self.onnx_path
        target.parent.mkdir(parents=True, exist_ok=True)
        dummy = torch.randn(1, 3, self.input_size, self.input_size, device=self._torch_device)
        torch.onnx.export(
            self._torch_model,
            dummy,
            str(target),
            opset_version=opset,
            input_names=["image"],
            output_names=["depth"],
        )
        return target

    def preprocess(self, bgr_frame: np.ndarray) -> np.ndarray:
        import cv2

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_CUBIC)
        chw = resized.astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0
        return ((chw - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)

    def predict_raw(self, bgr_frame: np.ndarray) -> np.ndarray:
        if not self.is_ready:
            raise RuntimeError(
                f"Depth-Anything-V2-Small runtime not ready ({self._load_error or 'weights not found at ' + str(self.pth_path) + ' or ' + str(self.onnx_path)})."
            )
        import cv2

        h, w = bgr_frame.shape[:2]
        inp = self.preprocess(bgr_frame)
        if self._session is not None:
            inp_name = self._session.get_inputs()[0].name
            raw_out = self._session.run(None, {inp_name: inp})[0]
            depth_2d = np.squeeze(raw_out).astype(np.float32)
        else:
            import torch

            with torch.inference_mode():
                t_in = torch.from_numpy(inp).to(self._torch_device)
                t_out = self._torch_model(t_in)
                depth_2d = np.squeeze(t_out.detach().cpu().numpy()).astype(np.float32)
        return cv2.resize(depth_2d, (w, h), interpolation=cv2.INTER_LINEAR)

    def predict_metric_depth(
        self,
        bgr_frame: np.ndarray,
        *,
        sparse_metric_depth: Optional[np.ndarray] = None,
        alt_agl_m: Optional[float] = None,
        fy: float = 520.0,
        cy: Optional[float] = None,
        pitch_deg: float = 0.0,
        min_range_m: float = 0.35,
        max_range_m: float = 15.0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        raw = self.predict_raw(bgr_frame)
        if sparse_metric_depth is not None:
            return fuse_stereo_with_neural_depth(
                sparse_metric_depth,
                raw,
                output_mode=self.output_mode,
                alt_agl_m=alt_agl_m,
                fy=fy,
                cy=cy,
                min_range_m=min_range_m,
                max_range_m=max_range_m,
            )
        return anchor_monocular_depth_to_metric(
            raw,
            output_mode=self.output_mode,
            alt_agl_m=alt_agl_m,
            fy=fy,
            cy=cy,
            pitch_deg=pitch_deg,
            min_range_m=min_range_m,
            max_range_m=max_range_m,
        )
