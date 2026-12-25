#!/usr/bin/env python3
"""
build_colab_archive.py — Package Solar Scout AI code, manifests & warm-start weights for Google Colab
=====================================================================================================
Includes `module_a..d` + `colab/` (including tracked `module_a/manifests/spdd3k/` and
`module_a/solar_defect_model_best.pt`) while excluding heavy local validation datasets, backups,
and `depth_anything_v2_vits.pth`.

CLI Usage:
  python colab/scripts/build_colab_archive.py
  python colab/scripts/build_colab_archive.py --dry-run
  python colab/scripts/build_colab_archive.py --output /path/to/solar_scout_training.zip
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

DEFAULT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUTPUT = DEFAULT_ROOT / "solar_scout_training.zip"

EXCLUDE_PARTS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    ".pytest_cache",
    ".mypy_cache",
}

EXCLUDE_FILES = {
    "module_c/models/depth_anything_v2_vits.pth",
}

EXCLUDE_PREFIXES = (
    "module_a/validation_data/",
    "module_a/models/backup_",
    "module_d/models/backup_",
    "module_d/colab_staging/",
)


def build_archive(
    root: Path = DEFAULT_ROOT,
    output: Path = DEFAULT_OUTPUT,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Build (or dry-run inspect) the Colab training archive zip."""
    root = Path(root).resolve()
    output = Path(output)
    included_files: List[str] = []
    excluded_files: List[str] = []

    for folder in ("module_a", "module_b", "module_c", "module_d", "colab"):
        base = root / folder
        if not base.exists():
            continue
        for file in sorted(base.rglob("*")):
            if not file.is_file():
                continue
            relative = file.relative_to(root).as_posix()
            parts = set(file.relative_to(base).parts)

            if parts & EXCLUDE_PARTS:
                excluded_files.append(relative)
                continue
            if relative in EXCLUDE_FILES or any(relative.startswith(prefix) for prefix in EXCLUDE_PREFIXES):
                excluded_files.append(relative)
                continue
            included_files.append(relative)

    size_mb = 0.0
    if not dry_run:
        output.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            for relative in included_files:
                archive.write(root / relative, relative)
        size_mb = round(output.stat().st_size / 1_048_576, 2)

    return {
        "root": str(root),
        "output": str(output),
        "dry_run": bool(dry_run),
        "included_count": len(included_files),
        "excluded_count": len(excluded_files),
        "size_mb": size_mb,
        "included_files": included_files,
        "excluded_files": excluded_files,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build Solar Scout AI training archive for Google Colab")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="Project root directory")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output zip path")
    ap.add_argument("--dry-run", action="store_true", help="List archive summary without writing zip file")
    args = ap.parse_args(argv)

    summary = build_archive(Path(args.root), Path(args.output), dry_run=bool(args.dry_run))
    mode = "DRY-RUN" if summary["dry_run"] else f"Created: {summary['output']} ({summary['size_mb']:.2f} MB)"
    print(mode)
    print(f"Included files: {summary['included_count']}")
    print(f"Excluded files: {summary['excluded_count']}")
    manifests = [p for p in summary["included_files"] if p.startswith("module_a/manifests/")]
    print(f"Included SPDD-3K manifests ({len(manifests)}): {manifests}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
