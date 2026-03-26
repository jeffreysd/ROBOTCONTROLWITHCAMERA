#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from common import MANIFEST_FIELDS, save_manifest


def extract_key(path: Path) -> Optional[str]:
    matches = re.findall(r"(\d{6,})", path.stem)
    if not matches:
        return None
    return matches[-1]


def build_pairs_by_timestamp(rgb_files: List[Path], pose_files: List[Path]) -> List[Tuple[Path, Path, str]]:
    pose_map: Dict[str, Path] = {}
    for p in pose_files:
        key = extract_key(p)
        if key:
            pose_map[key] = p

    pairs: List[Tuple[Path, Path, str]] = []
    for rgb in rgb_files:
        key = extract_key(rgb)
        if not key:
            continue
        if key in pose_map:
            pairs.append((rgb, pose_map[key], key))
    return pairs


def build_pairs_by_index(rgb_files: List[Path], pose_files: List[Path]) -> List[Tuple[Path, Path, str]]:
    n = min(len(rgb_files), len(pose_files))
    pairs: List[Tuple[Path, Path, str]] = []
    for i in range(n):
        sid = f"{i + 1:03d}"
        pairs.append((rgb_files[i], pose_files[i], sid))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build hand-eye manifest CSV from RGB and pose-photo lists.")
    parser.add_argument("--rgb-glob", required=True, help="Glob for RGB images, e.g. 'camera_test/captures/rgb_*.png'")
    parser.add_argument("--pose-glob", required=True, help="Glob for pose photos, e.g. 'data/pose_photos/*.jpg'")
    parser.add_argument("--mode", choices=["timestamp", "index"], default="index", help="Pairing mode")
    parser.add_argument("--output", required=True, help="Output manifest CSV path")
    args = parser.parse_args()

    rgb_files = sorted(Path(p).resolve() for p in glob.glob(args.rgb_glob))
    pose_files = sorted(Path(p).resolve() for p in glob.glob(args.pose_glob))

    if not rgb_files:
        raise SystemExit(f"No RGB files matched: {args.rgb_glob}")
    if not pose_files:
        raise SystemExit(f"No pose photos matched: {args.pose_glob}")

    if args.mode == "timestamp":
        pairs = build_pairs_by_timestamp(rgb_files, pose_files)
        if not pairs:
            raise SystemExit("No pairs matched by timestamp. Try --mode index.")
    else:
        pairs = build_pairs_by_index(rgb_files, pose_files)

    rows = []
    for rgb, pose, sid in pairs:
        row = {k: "" for k in MANIFEST_FIELDS}
        row["sample_id"] = sid
        row["enabled"] = "1"
        row["rgb_path"] = str(rgb.resolve())
        row["pose_photo_path"] = str(pose.resolve())
        rows.append(row)

    out_path = Path(args.output).resolve()
    save_manifest(out_path, rows)
    print(f"Manifest written: {out_path}")
    print(f"Pairs: {len(rows)}")


if __name__ == "__main__":
    main()
