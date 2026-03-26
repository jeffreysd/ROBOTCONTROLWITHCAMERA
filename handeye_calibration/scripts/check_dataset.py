#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from common import load_manifest, parse_float, parse_int, save_manifest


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Check hand-eye dataset quality from manifest.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cols", type=int, default=9)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--max-reproj", type=float, default=5.0)
    parser.add_argument("--intrinsics", default="", help="Optional intrinsics json to estimate reprojection error")
    parser.add_argument("--auto-disable-failed", action="store_true")
    parser.add_argument("--debug-dir", default="", help="Save detection overlays")
    args = parser.parse_args()

    board = (args.cols, args.rows)
    manifest_path = Path(args.manifest).resolve()
    rows = load_manifest(manifest_path)
    if not rows:
        raise SystemExit("Empty manifest.")

    K = None
    dist = None
    if args.intrinsics:
        import json
        intr_path = Path(args.intrinsics).resolve()
        data = json.loads(intr_path.read_text(encoding="utf-8"))
        K = np.asarray(data["camera_matrix"], dtype=np.float64)
        dist = np.asarray(data.get("dist_coeffs", []), dtype=np.float64).reshape(-1, 1)

    dbg = Path(args.debug_dir).resolve() if args.debug_dir else None
    if dbg:
        dbg.mkdir(parents=True, exist_ok=True)

    total_enabled = 0
    ok_count = 0
    fail_detect = 0
    fail_pose = 0
    fail_reproj = 0

    for i, row in enumerate(rows, start=1):
        enabled = parse_int(row.get("enabled", "1"), 1) != 0
        if not enabled:
            continue
        total_enabled += 1

        rgb_path = Path(str(row.get("rgb_path", ""))).resolve()
        if not rgb_path.exists():
            row["note"] = (row.get("note", "") + " | rgb missing").strip(" |")
            if args.auto_disable_failed:
                row["enabled"] = "0"
            fail_detect += 1
            continue

        x = parse_float(row.get("x_mm"))
        y = parse_float(row.get("y_mm"))
        z = parse_float(row.get("z_mm"))
        w = parse_float(row.get("w_deg"))
        p = parse_float(row.get("p_deg"))
        r = parse_float(row.get("r_deg"))
        if None in (x, y, z, w, p, r):
            fail_pose += 1
            row["note"] = (row.get("note", "") + " | missing XYZWPR").strip(" |")
            if args.auto_disable_failed:
                row["enabled"] = "0"
            continue

        img = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if img is None:
            fail_detect += 1
            row["note"] = (row.get("note", "") + " | image load fail").strip(" |")
            if args.auto_disable_failed:
                row["enabled"] = "0"
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners = find_chessboard_corners_multiscale(gray, board)
        if corners is None or len(corners) != args.cols * args.rows:
            fail_detect += 1
            row["note"] = (row.get("note", "") + " | chessboard detect fail").strip(" |")
            if args.auto_disable_failed:
                row["enabled"] = "0"
            continue

        reproj = None
        if K is not None:
            obj = np.zeros((args.rows * args.cols, 3), dtype=np.float32)
            grid = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2)
            obj[:, :2] = grid

            flag = cv2.SOLVEPNP_IPPE if hasattr(cv2, "SOLVEPNP_IPPE") else cv2.SOLVEPNP_ITERATIVE
            ok_pnp, rvec, tvec = cv2.solvePnP(obj, corners, K, dist, flags=flag)
            if ok_pnp:
                proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
                reproj = cv2.norm(corners, proj, cv2.NORM_L2) / len(proj)
                if reproj > args.max_reproj:
                    fail_reproj += 1
                    row["note"] = (row.get("note", "") + f" | reproj={reproj:.3f}px").strip(" |")
                    if args.auto_disable_failed:
                        row["enabled"] = "0"
                    continue

        ok_count += 1
        if dbg:
            vis = img.copy()
            cv2.drawChessboardCorners(vis, board, corners, True)
            if reproj is not None:
                cv2.putText(vis, f"reproj={reproj:.3f}px", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
            out = dbg / f"check_{i:03d}_{rgb_path.stem}.png"
            cv2.imwrite(str(out), vis)

    if args.auto_disable_failed:
        save_manifest(manifest_path, rows)
        print(f"Updated manifest: {manifest_path}")

    print(f"Enabled samples: {total_enabled}")
    print(f"Pass: {ok_count}")
    print(f"Fail chessboard: {fail_detect}")
    print(f"Fail pose values: {fail_pose}")
    print(f"Fail reprojection: {fail_reproj}")


if __name__ == "__main__":
    main()
