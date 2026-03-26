#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np

from common import load_manifest, parse_int, save_json


def find_chessboard_corners_multiscale(gray: np.ndarray, board_pattern: tuple[int, int]) -> np.ndarray | None:
    expected = board_pattern[0] * board_pattern[1]
    sb_flags_exhacc = cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY
    sb_flags_exhacc_norm = cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY + cv2.CALIB_CB_NORMALIZE_IMAGE
    classic_flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE

    eq = cv2.equalizeHist(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    attempts = [
        (gray, 1.0, sb_flags_exhacc),
        (gray, 1.0, sb_flags_exhacc_norm),
        (eq, 1.0, sb_flags_exhacc),
        (eq, 1.0, sb_flags_exhacc_norm),
        (gray, 3.0, sb_flags_exhacc),
        (eq, 3.0, sb_flags_exhacc),
        (clahe, 1.0, sb_flags_exhacc),
        (clahe, 3.0, sb_flags_exhacc),
    ]

    for variant, scale, flags in attempts:
        if scale == 1.0:
            work = variant
        else:
            work = cv2.resize(variant, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        ok, corners = cv2.findChessboardCornersSB(work, board_pattern, flags=flags)
        if ok and corners is not None and len(corners) == expected:
            corners = corners.astype(np.float32)
            if scale != 1.0:
                corners /= float(scale)
            return corners

    ok2, corners2 = cv2.findChessboardCorners(gray, board_pattern, flags=classic_flags)
    if ok2 and corners2 is not None and len(corners2) == expected:
        term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
        corners2 = cv2.cornerSubPix(gray, corners2, (7, 7), (-1, -1), term)
        return corners2.astype(np.float32)
    return None


def build_object_points(cols: int, rows: int, square_size_mm: float) -> np.ndarray:
    obj = np.zeros((rows * cols, 3), dtype=np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj[:, :2] = grid * float(square_size_mm)
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate camera intrinsics from manifest RGB chessboard images.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cols", type=int, default=9, help="Inner corners per row (columns)")
    parser.add_argument("--rows", type=int, default=6, help="Inner corners per column (rows)")
    parser.add_argument("--square-mm", type=float, required=True, help="Chessboard square size in mm")
    parser.add_argument("--output", required=True, help="Output intrinsics JSON")
    parser.add_argument("--max-images", type=int, default=0, help="0 means all")
    parser.add_argument("--debug-dir", default="", help="Optional directory to save detection overlays")
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    rows = load_manifest(manifest_path)

    pattern = (args.cols, args.rows)
    objp = build_object_points(args.cols, args.rows, args.square_mm)

    obj_points: List[np.ndarray] = []
    img_points: List[np.ndarray] = []
    used_paths: List[str] = []
    image_size = None

    debug_dir = Path(args.debug_dir).resolve() if args.debug_dir else None
    if debug_dir:
        debug_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for row in rows:
        enabled = parse_int(row.get("enabled", "1"), 1) != 0
        if not enabled:
            continue

        rgb_path = Path(str(row.get("rgb_path", ""))).resolve()
        if not rgb_path.exists():
            continue

        img = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        image_size = (gray.shape[1], gray.shape[0])

        corners = find_chessboard_corners_multiscale(gray, pattern)
        if corners is not None and len(corners) == args.cols * args.rows:
            obj_points.append(objp.copy())
            img_points.append(corners.astype(np.float32))
            used_paths.append(str(rgb_path))
            count += 1

            if debug_dir:
                vis = img.copy()
                cv2.drawChessboardCorners(vis, pattern, corners, True)
                out = debug_dir / f"det_{count:03d}.png"
                cv2.imwrite(str(out), vis)

            if args.max_images > 0 and count >= args.max_images:
                break

    if len(obj_points) < 5:
        raise SystemExit(f"Need at least 5 valid chessboard images, got {len(obj_points)}")

    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points,
        img_points,
        image_size,
        None,
        None,
    )

    # Mean reprojection RMSE
    errors = []
    for i in range(len(obj_points)):
        proj, _ = cv2.projectPoints(obj_points[i], rvecs[i], tvecs[i], K, dist)
        e = cv2.norm(img_points[i], proj, cv2.NORM_L2) / len(proj)
        errors.append(float(e))

    out = {
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist.reshape(-1).tolist(),
        "image_width": int(image_size[0]),
        "image_height": int(image_size[1]),
        "rms": float(ret),
        "mean_reprojection_error_px": float(np.mean(errors)),
        "num_images": len(obj_points),
        "board": {
            "inner_corners_cols": args.cols,
            "inner_corners_rows": args.rows,
            "square_size_mm": args.square_mm,
        },
        "used_rgb_paths": used_paths,
    }

    out_path = Path(args.output).resolve()
    save_json(out_path, out)
    print(f"Saved intrinsics: {out_path}")
    print(f"Valid images: {len(obj_points)}")
    print(f"OpenCV RMS: {ret:.6f}")
    print(f"Mean reprojection error: {np.mean(errors):.4f} px")


if __name__ == "__main__":
    main()
