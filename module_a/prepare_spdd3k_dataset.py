#!/usr/bin/env python3
"""
prepare_spdd3k_dataset.py — Leak-Free Hybrid SPDD-3K Dataset Builder for Module A Stage-2
=========================================================================================
Single source of truth for:
  1. Downloading or extracting Mendeley SPDD-3K v1 (DOI 10.17632/8x7wjsr94v.1), including
     nested `datasets.zip` archives.
  2. Partitioning `train` (2,400), `val` (300), and `test` (300) strictly via tracked
     Zenodo split manifests (`module_a/manifests/spdd3k/`) with zero-leakage enforcement.
  3. Remapping SPDD-3K 4-class labels (`0: bird_drop`, `1: cracked`, `2: dusty`, `3: panel`)
     into the 7-class `solar_defect_model_best.pt` schema (`0..6`).
  4. Generating a hybrid `train` set combining full SPDD-3K frames and dual-scale padded
     panel crops (`pad_per_side` sampled in `[0.06, 0.12]`), plus zero-copy `train.txt`
     oversampling for underrepresented `Dusty` and `Defective` (`cracked`) classes.

CLI Usage (Colab or Local):
  python module_a/prepare_spdd3k_dataset.py --download-mendeley --cache-dir /content/drive/MyDrive/SolarScoutAI/datasets/spdd3k --output-dir /content/spdd3k_hybrid
  python module_a/prepare_spdd3k_dataset.py --source-zip /path/to/mendeley.zip --output-dir /content/spdd3k_hybrid
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    from module_a_pipeline import DEFAULT_MIN_CROP_PX
except Exception:
    DEFAULT_MIN_CROP_PX = 24

DEFAULT_MANIFESTS_DIR = HERE / "manifests" / "spdd3k"
FALLBACK_MANIFESTS_DIR = HERE / "validation_data" / "spdd3k" / "zenodo_manifests" / "splits"

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

SPDD3K_7CLS_NAMES: Dict[int, str] = {
    0: "Bird Drop",
    1: "Defective",
    2: "Dusty",
    3: "Electrical Damage",
    4: "Non Defective",
    5: "Physical Damage",
    6: "Snow",
}


def resolve_manifests_dir(manifests_dir: Optional[Path] = None) -> Path:
    """Resolve SPDD-3K split manifest directory (tracked `module_a/manifests/spdd3k/` first)."""
    if manifests_dir is not None:
        return Path(manifests_dir)
    if (DEFAULT_MANIFESTS_DIR / "train_manifest.txt").is_file():
        return DEFAULT_MANIFESTS_DIR
    return FALLBACK_MANIFESTS_DIR


def load_split_manifests(manifests_dir: Optional[Path] = None) -> Dict[str, List[str]]:
    """Load `train`, `val`, and `test` stem manifests and assert strict pairwise disjointness."""
    mdir = resolve_manifests_dir(manifests_dir)
    splits: Dict[str, List[str]] = {}
    for split in ("train", "val", "test"):
        fp = mdir / f"{split}_manifest.txt"
        if not fp.is_file():
            raise FileNotFoundError(f"Missing SPDD-3K split manifest: {fp}")
        stems: List[str] = []
        seen = set()
        for line in fp.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and s not in seen:
                seen.add(s)
                stems.append(s)
        splits[split] = stems

    s_train, s_val, s_test = set(splits["train"]), set(splits["val"]), set(splits["test"])
    ov_tv = s_train & s_val
    ov_tt = s_train & s_test
    ov_vt = s_val & s_test
    if ov_tv or ov_tt or ov_vt:
        raise ValueError(
            f"Split manifest overlap detected: train&val={len(ov_tv)}, train&test={len(ov_tt)}, val&test={len(ov_vt)}"
        )
    return splits


def parse_yolo_boxes(label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    """Parse standard YOLO `cls cx cy bw bh` label lines from disk."""
    if not label_path.is_file():
        return []
    boxes: List[Tuple[int, float, float, float, float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            boxes.append((int(float(parts[0])), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
    return boxes


def format_yolo_boxes(boxes: Sequence[Tuple[int, float, float, float, float]]) -> str:
    """Format YOLO `(cls, cx, cy, bw, bh)` tuples back to text."""
    if not boxes:
        return ""
    return "\n".join(f"{int(c)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for c, cx, cy, bw, bh in boxes) + "\n"


def remap_spdd3k_boxes_to_7cls(
    raw_boxes: Sequence[Tuple[int, float, float, float, float]],
) -> List[Tuple[int, float, float, float, float]]:
    """
    Remap SPDD-3K 4-class YOLO boxes into the 7-class `solar_defect_model_best.pt` schema:
      - `0 (bird_drop)` -> `0 (Bird Drop)`
      - `1 (cracked)`   -> `1 (Defective)`
      - `2 (dusty)`     -> `2 (Dusty)`
      - `3 (panel)`     -> `4 (Non Defective)` ONLY when no defect box center falls inside that panel box.
    """
    defects = [b for b in raw_boxes if b[0] in (0, 1, 2)]
    remapped: List[Tuple[int, float, float, float, float]] = []
    for cls_id, cx, cy, bw, bh in raw_boxes:
        if cls_id in (0, 1, 2):
            remapped.append((cls_id, cx, cy, bw, bh))
        elif cls_id == 3:
            x1, y1, x2, y2 = cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh
            has_defect = any((x1 <= dcx <= x2) and (y1 <= dcy <= y2) for _, dcx, dcy, _, _ in defects)
            if not has_defect:
                remapped.append((4, cx, cy, bw, bh))
    return remapped


def extract_panel_crop_samples(
    image: Any,
    raw_boxes: Sequence[Tuple[int, float, float, float, float]],
    *,
    stem: str,
    rng: random.Random,
    pad_range: Tuple[float, float] = (0.06, 0.12),
    min_crop_px: int = DEFAULT_MIN_CROP_PX,
    min_box_px: int = 2,
) -> List[Tuple[str, Any, List[Tuple[int, float, float, float, float]]]]:
    """
    Extract padded panel crops from a single SPDD-3K training image and project contained defects
    into crop-normalized 7-class YOLO coordinates.
    Samples per-side padding deterministically across `pad_range` (`[0.06, 0.12]`) so Stage-2
    generalizes across both `evaluate_module_a.py` (`0.06`/side) and `module_a_pipeline.py` (`0.12`/side).
    """
    h, w = image.shape[:2]
    panels = [b for b in raw_boxes if b[0] == 3]
    defects = [b for b in raw_boxes if b[0] in (0, 1, 2)]
    if not panels:
        return []

    pad_lo, pad_hi = float(min(pad_range)), float(max(pad_range))
    samples: List[Tuple[str, Any, List[Tuple[int, float, float, float, float]]]] = []

    for idx, (_, pcx, pcy, pbw, pbh) in enumerate(panels):
        px1_n, py1_n = pcx - 0.5 * pbw, pcy - 0.5 * pbh
        px2_n, py2_n = pcx + 0.5 * pbw, pcy + 0.5 * pbh

        pad = rng.uniform(pad_lo, pad_hi) if pad_hi > pad_lo else pad_lo
        cx1 = max(0, int(round((px1_n - pad * pbw) * w)))
        cy1 = max(0, int(round((py1_n - pad * pbh) * h)))
        cx2 = min(w, int(round((px2_n + pad * pbw) * w)))
        cy2 = min(h, int(round((py2_n + pad * pbh) * h)))

        cw, ch = cx2 - cx1, cy2 - cy1
        if cw < min_crop_px or ch < min_crop_px:
            continue

        crop = image[cy1:cy2, cx1:cx2]
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < min_crop_px:
            continue

        contained_defects = [
            d for d in defects if (px1_n <= d[1] <= px2_n) and (py1_n <= d[2] <= py2_n)
        ]

        crop_boxes: List[Tuple[int, float, float, float, float]] = []
        if contained_defects:
            for d_cls, dcx, dcy, dbw, dbh in contained_defects:
                dx1 = max(float(cx1), (dcx - 0.5 * dbw) * w)
                dy1 = max(float(cy1), (dcy - 0.5 * dbh) * h)
                dx2 = min(float(cx2), (dcx + 0.5 * dbw) * w)
                dy2 = min(float(cy2), (dcy + 0.5 * dbh) * h)
                bw_px = dx2 - dx1
                bh_px = dy2 - dy1
                if bw_px < min_box_px or bh_px < min_box_px:
                    continue
                ncx = max(0.0, min(1.0, ((dx1 + dx2) * 0.5 - cx1) / cw))
                ncy = max(0.0, min(1.0, ((dy1 + dy2) * 0.5 - cy1) / ch))
                nbw = max(0.0, min(1.0, bw_px / cw))
                nbh = max(0.0, min(1.0, bh_px / ch))
                # Ensure box edges remain strictly within [0.0, 1.0] after clamping
                nbw = min(nbw, 2.0 * min(ncx, 1.0 - ncx))
                nbh = min(nbh, 2.0 * min(ncy, 1.0 - ncy))
                if nbw * cw < min_box_px or nbh * ch < min_box_px:
                    continue
                crop_boxes.append((d_cls, ncx, ncy, nbw, nbh))
        else:
            # Clean panel inside padded crop -> class 4 (Non Defective)
            lx1 = max(float(cx1), px1_n * w)
            ly1 = max(float(cy1), py1_n * h)
            lx2 = min(float(cx2), px2_n * w)
            ly2 = min(float(cy2), py2_n * h)
            if (lx2 - lx1) >= min_box_px and (ly2 - ly1) >= min_box_px:
                ncx = max(0.0, min(1.0, ((lx1 + lx2) * 0.5 - cx1) / cw))
                ncy = max(0.0, min(1.0, ((ly1 + ly2) * 0.5 - cy1) / ch))
                nbw = max(0.0, min(1.0, (lx2 - lx1) / cw))
                nbh = max(0.0, min(1.0, (ly2 - ly1) / ch))
                nbw = min(nbw, 2.0 * min(ncx, 1.0 - ncx))
                nbh = min(nbh, 2.0 * min(ncy, 1.0 - ncy))
                if nbw > 0.0 and nbh > 0.0:
                    crop_boxes.append((4, ncx, ncy, nbw, nbh))

        if crop_boxes:
            samples.append((f"{stem}__panel_{idx}", crop, crop_boxes))

    return samples


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Safely extract zip archive preventing ZipSlip (including sibling-prefix) directory traversal."""
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_resolved / member.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe zip member path detected: {member.filename}")
            zf.extract(member, dest_resolved)


def extract_mendeley_archive(source_zip: Path, raw_dir: Path, *, force: bool = False) -> Path:
    """
    Extract Mendeley SPDD-3K zip archive, automatically unwrapping nested `datasets.zip`
    (e.g. `Solar panel anomaly dataset/datasets.zip`) if present.
    Writes `.extract_complete.flag` only after successful extraction so interrupted unzips
    never poison cached directories.
    """
    source_zip = Path(source_zip)
    if not source_zip.is_file():
        raise FileNotFoundError(f"SPDD-3K archive not found: {source_zip}")

    raw_dir = Path(raw_dir)
    outer_dir = raw_dir / "_outer"
    nested_target = raw_dir / "extracted"
    sentinel = raw_dir / ".extract_complete.flag"

    if sentinel.is_file() and not force:
        return nested_target if nested_target.is_dir() else outer_dir

    # Clean partial/stale extractions before unpacking
    if sentinel.exists():
        sentinel.unlink(missing_ok=True)
    for stale_dir in (outer_dir, nested_target):
        if stale_dir.exists():
            shutil.rmtree(stale_dir)

    _safe_extract_zip(source_zip, outer_dir)

    nested_zips = [p for p in outer_dir.rglob("*.zip") if p.is_file()]
    if nested_zips:
        for nz in sorted(nested_zips):
            _safe_extract_zip(nz, nested_target)
        result_dir = nested_target
    else:
        result_dir = outer_dir

    sentinel.write_text(f"source={source_zip.name}\ntarget={result_dir.name}\n", encoding="utf-8")
    return result_dir


def mendeley_api_candidates(dataset_id: str, *, version: int = 1) -> List[str]:
    """Return ordered Mendeley Data public API endpoints (`folder_id=root` + dataset metadata fallback)."""
    return [
        f"https://data.mendeley.com/public-api/datasets/{dataset_id}/files?folder_id=root&version={version}",
        f"https://data.mendeley.com/public-api/datasets/{dataset_id}",
    ]


def parse_mendeley_zip_entry(payload: Any, *, default_name: str = "datasets.zip") -> Optional[Tuple[str, str, Optional[int]]]:
    """
    Extract `(filename, download_url, size_bytes)` from a Mendeley public API JSON payload.
    Handles list responses, `{"files": [...]}` metadata dicts, and single-file dicts.
    Returns `None` for error payloads such as `{"error": 400}`.
    """
    if isinstance(payload, dict) and "error" in payload:
        return None
    if isinstance(payload, list):
        files = payload
    elif isinstance(payload, dict):
        if isinstance(payload.get("files"), list):
            files = payload["files"]
        elif payload.get("content_details") or payload.get("download_url"):
            files = [payload]
        else:
            files = []
    else:
        return None

    zip_entry: Optional[Tuple[str, str, Optional[int]]] = None
    for entry in files:
        if not isinstance(entry, dict):
            continue
        fname = str(entry.get("filename") or entry.get("name") or default_name)
        cd = entry.get("content_details") or {}
        dl_url = cd.get("download_url") or entry.get("download_url")
        size_val = cd.get("size") or entry.get("size")
        size_bytes = int(size_val) if isinstance(size_val, (int, float)) and size_val > 0 else None
        if dl_url and (fname.lower().endswith(".zip") or zip_entry is None):
            zip_entry = (fname, str(dl_url), size_bytes)
            if fname.lower().endswith(".zip"):
                break
    return zip_entry


def download_mendeley_spdd3k(
    cache_dir: Path,
    *,
    dataset_id: str = "8x7wjsr94v",
    version: int = 1,
    timeout_s: int = 120,
) -> Path:
    """
    Download Mendeley SPDD-3K v1 archive once into `cache_dir` via Mendeley public API.
    Returns path to the cached archive zip.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_zip = cache_dir / f"mendeley_{dataset_id}_v{version}.zip"
    if cached_zip.is_file() and cached_zip.stat().st_size > 1_000_000 and zipfile.is_zipfile(cached_zip):
        print(f"[prepare_spdd3k] Reusing cached archive: {cached_zip}", flush=True)
        return cached_zip

    zip_entry: Optional[Tuple[str, str, Optional[int]]] = None
    errors: List[str] = []
    for api_url in mendeley_api_candidates(dataset_id, version=version):
        req = urllib.request.Request(
            api_url,
            headers={"User-Agent": "SolarScoutAI/1.0", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            zip_entry = parse_mendeley_zip_entry(payload, default_name=cached_zip.name)
            if zip_entry is not None:
                break
            errors.append(f"{api_url} -> unexpected payload keys={list(payload.keys()) if isinstance(payload, dict) else type(payload).__name__}")
        except Exception as exc:
            errors.append(f"{api_url} -> {exc}")

    if zip_entry is None:
        raise RuntimeError(
            f"No downloadable archive found in Mendeley API response for {dataset_id} v{version} "
            f"(tried: {'; '.join(errors)}). Pass --source-zip with a manually uploaded archive."
        )

    fname, dl_url, expected_size = zip_entry
    size_label = f"{expected_size / (1024 * 1024):.1f} MB" if expected_size else "unknown size"
    print(f"[prepare_spdd3k] Downloading {fname} ({size_label}) -> {cached_zip}", flush=True)

    tmp_zip = cached_zip.with_suffix(".zip.part")
    dl_req = urllib.request.Request(dl_url, headers={"User-Agent": "SolarScoutAI/1.0"})
    try:
        downloaded = 0
        next_report = 100 * 1024 * 1024
        with urllib.request.urlopen(dl_req, timeout=timeout_s) as resp, open(tmp_zip, "wb") as out_f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    if expected_size:
                        pct = min(100.0, downloaded * 100.0 / expected_size)
                        print(f"[prepare_spdd3k]   {downloaded / (1024 * 1024):.1f} / {expected_size / (1024 * 1024):.1f} MB ({pct:.1f}%)", flush=True)
                    else:
                        print(f"[prepare_spdd3k]   {downloaded / (1024 * 1024):.1f} MB downloaded", flush=True)
                    next_report += 100 * 1024 * 1024
        tmp_zip.replace(cached_zip)
        print(f"[prepare_spdd3k] Download complete: {cached_zip} ({downloaded / (1024 * 1024):.1f} MB)", flush=True)
    except Exception as exc:
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed downloading Mendeley SPDD-3K archive from {dl_url}: {exc}. "
            "Upload the dataset zip to Drive and re-run with --source-zip."
        ) from exc
    return cached_zip


def _index_raw_media(raw_dir: Path) -> Tuple[Dict[str, Path], Dict[str, Path]]:
    """Index all image and YOLO label files under `raw_dir` by stem consistently."""
    images: Dict[str, Path] = {}
    labels: Dict[str, Path] = {}
    for p in sorted(raw_dir.rglob("*")):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        parts_lower = {part.lower() for part in p.parts}
        if suf in IMAGE_EXTS:
            if p.stem not in images or ("images" in parts_lower and "images" not in {x.lower() for x in images[p.stem].parts}):
                images[p.stem] = p
        elif suf == ".txt" and p.name.lower() != "classes.txt":
            if p.stem not in labels or ("labels" in parts_lower and "labels" not in {x.lower() for x in labels[p.stem].parts}):
                labels[p.stem] = p
    return images, labels


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.is_file():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare_hybrid_spdd3k_dataset(
    *,
    raw_dir: Path,
    output_dir: Path,
    manifests_dir: Optional[Path] = None,
    include_panel_crops: bool = True,
    oversample_dusty: int = 2,
    oversample_cracked: int = 2,
    seed: int = 42,
    allow_missing: bool = False,
) -> Dict[str, Any]:
    """
    Build a leak-free 7-class hybrid SPDD-3K YOLO dataset from extracted raw images/labels.
    - `val` and `test` stay strictly full-frame (zero crops, zero oversampling).
    - `train` includes full frames + optional dual-scale padded panel crops (`[0.06, 0.12]` per side),
      referenced via `train.txt` with deterministic oversampling for `Dusty` (class 2) and `Defective` (class 1).
    """
    import cv2

    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    splits = load_split_manifests(manifests_dir)
    raw_images, raw_labels = _index_raw_media(raw_dir)

    missing: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    for split, stems in splits.items():
        for st in stems:
            if st not in raw_images:
                missing[split].append(st)

    total_missing = sum(len(v) for v in missing.values())
    if total_missing > 0 and not allow_missing:
        sample_missing = {k: v[:5] for k, v in missing.items() if v}
        raise FileNotFoundError(
            f"Missing {total_missing} manifest image stems in {raw_dir}: {sample_missing}"
        )

    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            split_dir = output_dir / kind / split
            if split_dir.exists():
                shutil.rmtree(split_dir)
            split_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(int(seed))
    train_entries: List[str] = []
    class_box_counts: Dict[str, Dict[int, int]] = {
        s: {cid: 0 for cid in SPDD3K_7CLS_NAMES} for s in ("train", "val", "test")
    }
    split_stats: Dict[str, Dict[str, int]] = {}
    written_stems: Dict[str, set] = {"train": set(), "val": set(), "test": set()}

    for split in ("train", "val", "test"):
        full_count = 0
        crop_count = 0
        oversampled_extra = 0
        missing_label_count = 0

        for stem in splits[split]:
            src_img = raw_images.get(stem)
            if src_img is None:
                continue
            src_lbl = raw_labels.get(stem)
            if src_lbl is None:
                missing_label_count += 1
            raw_boxes = parse_yolo_boxes(src_lbl) if src_lbl is not None else []
            remapped = remap_spdd3k_boxes_to_7cls(raw_boxes)

            dst_img = output_dir / "images" / split / f"{stem}{src_img.suffix.lower()}"
            dst_lbl = output_dir / "labels" / split / f"{stem}.txt"
            _link_or_copy(src_img, dst_img)
            dst_lbl.write_text(format_yolo_boxes(remapped), encoding="utf-8")
            written_stems[split].add(stem)
            full_count += 1
            for b in remapped:
                class_box_counts[split][b[0]] = class_box_counts[split].get(b[0], 0) + 1

            if split == "train":
                rel_img = f"./images/train/{dst_img.name}"
                cls_present = {b[0] for b in remapped}
                mult = 1
                if 2 in cls_present:
                    mult = max(mult, int(oversample_dusty))
                if 1 in cls_present:
                    mult = max(mult, int(oversample_cracked))
                for _ in range(mult):
                    train_entries.append(rel_img)
                oversampled_extra += max(0, mult - 1)

                if include_panel_crops and any(b[0] == 3 for b in raw_boxes):
                    img_arr = cv2.imread(str(src_img))
                    if img_arr is not None:
                        crops = extract_panel_crop_samples(
                            img_arr,
                            raw_boxes,
                            stem=stem,
                            rng=rng,
                            pad_range=(0.06, 0.12),
                            min_crop_px=DEFAULT_MIN_CROP_PX,
                            min_box_px=2,
                        )
                        for crop_name, crop_img, crop_boxes in crops:
                            c_img_p = output_dir / "images" / "train" / f"{crop_name}.jpg"
                            c_lbl_p = output_dir / "labels" / "train" / f"{crop_name}.txt"
                            if not cv2.imwrite(str(c_img_p), crop_img):
                                raise IOError(f"Failed to write panel crop image: {c_img_p}")
                            c_lbl_p.write_text(format_yolo_boxes(crop_boxes), encoding="utf-8")
                            crop_count += 1
                            for cb in crop_boxes:
                                class_box_counts["train"][cb[0]] = class_box_counts["train"].get(cb[0], 0) + 1

                            c_cls = {cb[0] for cb in crop_boxes}
                            c_mult = 1
                            if 2 in c_cls:
                                c_mult = max(c_mult, int(oversample_dusty))
                            if 1 in c_cls:
                                c_mult = max(c_mult, int(oversample_cracked))
                            c_rel = f"./images/train/{c_img_p.name}"
                            for _ in range(c_mult):
                                train_entries.append(c_rel)
                            oversampled_extra += max(0, c_mult - 1)

        if split == "train":
            split_stats[split] = {
                "full_images": full_count,
                "panel_crops": crop_count,
                "unique_images": full_count + crop_count,
                "train_txt_entries": len(train_entries),
                "oversampled_extra_entries": oversampled_extra,
                "missing_stems": len(missing[split]),
                "missing_label_files": missing_label_count,
            }
        else:
            split_stats[split] = {
                "images": full_count,
                "missing_stems": len(missing[split]),
                "missing_label_files": missing_label_count,
            }

    leakage_ok = (
        len(written_stems["train"] & written_stems["val"]) == 0
        and len(written_stems["train"] & written_stems["test"]) == 0
        and len(written_stems["val"] & written_stems["test"]) == 0
    )
    if not leakage_ok:
        raise ValueError("Data leakage detected between written train/val/test stems!")

    train_txt = output_dir / "train.txt"
    train_txt.write_text("\n".join(train_entries) + ("\n" if train_entries else ""), encoding="utf-8")

    yaml_lines = [
        f"path: {output_dir.resolve().as_posix()}",
        "train: train.txt",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    for cid, cname in SPDD3K_7CLS_NAMES.items():
        yaml_lines.append(f"  {cid}: {cname}")
    data_yaml = output_dir / "data.yaml"
    data_yaml.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    manifest_hash = hashlib.sha256(
        json.dumps(splits, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    audit: Dict[str, Any] = {
        "schema_version": "1.0",
        "dataset": "SPDD-3K Hybrid 7-Class",
        "manifests_dir": str(resolve_manifests_dir(manifests_dir)),
        "manifest_sha256_16": manifest_hash,
        "include_panel_crops": bool(include_panel_crops),
        "crop_pad_per_side_range": [0.06, 0.12],
        "oversample_dusty": int(oversample_dusty),
        "oversample_cracked": int(oversample_cracked),
        "seed": int(seed),
        "leakage_check_passed": leakage_ok,
        "data_yaml": str(data_yaml.resolve()),
        "splits": split_stats,
        "class_box_counts": {
            split: {SPDD3K_7CLS_NAMES[k]: v for k, v in counts.items()}
            for split, counts in class_box_counts.items()
        },
    }
    audit_path = output_dir / "dataset_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare leak-free hybrid 7-class SPDD-3K dataset for Module A Stage-2")
    ap.add_argument("--download-mendeley", action="store_true", help="Download Mendeley SPDD-3K v1 into --cache-dir")
    ap.add_argument("--source-zip", default=None, help="Path to local/Drive Mendeley SPDD-3K zip archive")
    ap.add_argument("--raw-dir", default=None, help="Path to already-extracted SPDD-3K raw images/labels directory")
    ap.add_argument("--cache-dir", default="/content/drive/MyDrive/SolarScoutAI/datasets/spdd3k", help="Persistent cache dir for downloaded zip archive")
    ap.add_argument("--extract-dir", default=None, help="Fast local SSD directory for unzipping raw images/labels (avoids Drive FUSE overhead)")
    ap.add_argument("--output-dir", required=True, help="Target directory for hybrid 7-class YOLO dataset")
    ap.add_argument("--manifests-dir", default=None, help="Directory containing {train,val,test}_manifest.txt")
    ap.add_argument("--no-panel-crops", action="store_true", help="Disable hybrid panel-crop extraction for train split")
    ap.add_argument("--oversample-dusty", type=int, default=2, help="Train.txt repeat factor for Dusty samples")
    ap.add_argument("--oversample-cracked", type=int, default=2, help="Train.txt repeat factor for Defective/cracked samples")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-missing", action="store_true", help="Allow missing manifest stems instead of raising")
    ap.add_argument("--force", action="store_true", help="Rebuild output even if valid dataset_audit.json exists")
    args = ap.parse_args(argv)

    output_dir = Path(args.output_dir)
    audit_path = output_dir / "dataset_audit.json"
    if (
        not args.force
        and audit_path.is_file()
        and (output_dir / "data.yaml").is_file()
        and (output_dir / "train.txt").is_file()
        and (output_dir / "images" / "val").is_dir()
        and (output_dir / "images" / "test").is_dir()
    ):
        existing = json.loads(audit_path.read_text(encoding="utf-8"))
        if (
            existing.get("leakage_check_passed") is True
            and existing.get("include_panel_crops") == (not args.no_panel_crops)
            and existing.get("oversample_dusty") == int(args.oversample_dusty)
            and existing.get("oversample_cracked") == int(args.oversample_cracked)
            and existing.get("seed") == int(args.seed)
        ):
            print(f"[prepare_spdd3k] Reusing verified dataset at {output_dir} (use --force to rebuild).")
            print(json.dumps(existing["splits"], indent=2))
            return 0

    cache_dir = Path(args.cache_dir)
    raw_dir: Optional[Path] = Path(args.raw_dir) if args.raw_dir else None

    if raw_dir is None:
        source_zip: Optional[Path] = Path(args.source_zip) if args.source_zip else None
        if source_zip is None and args.download_mendeley:
            source_zip = download_mendeley_spdd3k(cache_dir)
        if source_zip is None:
            raise SystemExit("Provide one of --raw-dir, --source-zip, or --download-mendeley.")
        extracted_cache = Path(args.extract_dir) if args.extract_dir else (cache_dir / "raw_extracted")
        raw_dir = extract_mendeley_archive(source_zip, extracted_cache, force=bool(args.force))

    audit = prepare_hybrid_spdd3k_dataset(
        raw_dir=raw_dir,
        output_dir=output_dir,
        manifests_dir=Path(args.manifests_dir) if args.manifests_dir else None,
        include_panel_crops=not args.no_panel_crops,
        oversample_dusty=args.oversample_dusty,
        oversample_cracked=args.oversample_cracked,
        seed=args.seed,
        allow_missing=args.allow_missing,
    )
    print(f"[prepare_spdd3k] Built hybrid dataset -> {audit['data_yaml']}")
    print(json.dumps(audit["splits"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
