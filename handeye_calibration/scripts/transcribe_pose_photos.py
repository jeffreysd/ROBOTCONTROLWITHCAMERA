#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List

import cv2

from common import load_manifest, parse_float, save_manifest


def has_pose_values(row: dict) -> bool:
    keys = ["x_mm", "y_mm", "z_mm", "w_deg", "p_deg", "r_deg"]
    return all(parse_float(row.get(k)) is not None for k in keys)


def main() -> None:
    parser = argparse.ArgumentParser(description="Manually transcribe robot XYZWPR values from pose photos into manifest CSV.")
    parser.add_argument("--manifest", required=True, help="Input manifest CSV")
    parser.add_argument("--output", default="", help="Output manifest CSV (default: overwrite input)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing numeric values")
    parser.add_argument("--no-gui", action="store_true", help="Disable image preview window")
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    output_path = Path(args.output).resolve() if args.output else manifest_path

    rows = load_manifest(manifest_path)
    if not rows:
        raise SystemExit("Manifest is empty.")

    can_show = (not args.no_gui) and (os.environ.get("DISPLAY") is not None)
    if can_show:
        cv2.namedWindow("pose_photo", cv2.WINDOW_NORMAL)

    total = len(rows)
    changed = 0

    for idx, row in enumerate(rows, start=1):
        enabled = str(row.get("enabled", "1")).strip() not in ("0", "false", "False")
        if not enabled:
            continue

        if (not args.overwrite) and has_pose_values(row):
            continue

        pose_path = Path(str(row.get("pose_photo_path", ""))).resolve()
        if not pose_path.exists():
            print(f"[{idx}/{total}] pose photo missing: {pose_path}")
            continue

        print("=" * 80)
        print(f"[{idx}/{total}] sample_id={row.get('sample_id', '')}")
        print(f"pose photo: {pose_path}")

        if can_show:
            img = cv2.imread(str(pose_path), cv2.IMREAD_COLOR)
            if img is not None:
                show = img.copy()
                h, w = show.shape[:2]
                scale = min(1600.0 / max(w, 1), 900.0 / max(h, 1), 1.0)
                if scale < 1.0:
                    show = cv2.resize(show, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                cv2.imshow("pose_photo", show)
                cv2.waitKey(1)

        print("Input format: x y z w p r  (unit: mm mm mm deg deg deg)")
        print("Commands: s=skip, d=disable row, q=save and quit")

        while True:
            text = input("Enter XYZWPR: ").strip()
            if text.lower() == "s":
                break
            if text.lower() == "d":
                row["enabled"] = "0"
                changed += 1
                break
            if text.lower() == "q":
                save_manifest(output_path, rows)
                print(f"Saved: {output_path}")
                print("Quit by user.")
                if can_show:
                    cv2.destroyAllWindows()
                return

            parts = text.replace(",", " ").split()
            if len(parts) != 6:
                print("Need exactly 6 values.")
                continue

            try:
                x, y, z, w, p, r = [float(v) for v in parts]
            except ValueError:
                print("Invalid number, retry.")
                continue

            row["x_mm"] = f"{x:.6f}"
            row["y_mm"] = f"{y:.6f}"
            row["z_mm"] = f"{z:.6f}"
            row["w_deg"] = f"{w:.6f}"
            row["p_deg"] = f"{p:.6f}"
            row["r_deg"] = f"{r:.6f}"
            row["enabled"] = "1"
            changed += 1
            break

        save_manifest(output_path, rows)

    if can_show:
        cv2.destroyAllWindows()

    print(f"Saved: {output_path}")
    print(f"Rows changed: {changed}")


if __name__ == "__main__":
    main()
