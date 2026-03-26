#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from common import (
    consistency_score_of_static_target,
    load_json,
    load_manifest,
    make_T,
    parse_float,
    parse_int,
    pose_wpr_mm_to_T_base_gripper,
    save_json,
)


HAND_EYE_METHODS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def find_chessboard_corners_multiscale(gray: np.ndarray, board_pattern: Tuple[int, int]) -> Optional[np.ndarray]:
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


def build_board_object_points(cols: int, rows: int, square_mm: float) -> np.ndarray:
    obj = np.zeros((rows * cols, 3), dtype=np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj[:, :2] = grid * (square_mm / 1000.0)
    return obj


def average_rotation_matrix(rotations: List[np.ndarray]) -> np.ndarray:
    M = np.zeros((3, 3), dtype=np.float64)
    for R in rotations:
        M += R
    U, _, Vt = np.linalg.svd(M)
    Rm = U @ Vt
    if np.linalg.det(Rm) < 0:
        U[:, -1] *= -1
        Rm = U @ Vt
    return Rm


def to_vec3_col(v: np.ndarray) -> np.ndarray:
    return np.asarray(v, dtype=np.float64).reshape(3, 1)


def detect_target_pose(
    rgb_path: Path,
    K: np.ndarray,
    dist: np.ndarray,
    board_pattern: Tuple[int, int],
    board_obj_pts_m: np.ndarray,
    debug_dir: Optional[Path] = None,
) -> Optional[Dict]:
    img = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners = find_chessboard_corners_multiscale(gray, board_pattern)
    if corners is None or len(corners) != board_obj_pts_m.shape[0]:
        return None

    pnp_flag = cv2.SOLVEPNP_IPPE if hasattr(cv2, "SOLVEPNP_IPPE") else cv2.SOLVEPNP_ITERATIVE
    ok_pnp, rvec, tvec = cv2.solvePnP(
        board_obj_pts_m,
        corners,
        K,
        dist,
        flags=pnp_flag,
    )
    if not ok_pnp:
        return None

    if hasattr(cv2, "solvePnPRefineLM"):
        cv2.solvePnPRefineLM(board_obj_pts_m, corners, K, dist, rvec, tvec)

    R_target2cam, _ = cv2.Rodrigues(rvec)
    t_target2cam = tvec.reshape(3)

    proj, _ = cv2.projectPoints(board_obj_pts_m, rvec, tvec, K, dist)
    reproj = cv2.norm(corners, proj, cv2.NORM_L2) / len(proj)

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        vis = img.copy()
        cv2.drawChessboardCorners(vis, board_pattern, corners, True)

        axis_len = float(np.max(board_obj_pts_m[:, :2])) * 0.25
        axis = np.array(
            [
                [0.0, 0.0, 0.0],
                [axis_len, 0.0, 0.0],
                [0.0, axis_len, 0.0],
                [0.0, 0.0, axis_len],
            ],
            dtype=np.float32,
        )
        proj_axis, _ = cv2.projectPoints(axis, rvec, tvec, K, dist)
        p0 = tuple(np.int32(proj_axis[0].ravel()))
        px = tuple(np.int32(proj_axis[1].ravel()))
        py = tuple(np.int32(proj_axis[2].ravel()))
        pz = tuple(np.int32(proj_axis[3].ravel()))
        cv2.line(vis, p0, px, (0, 0, 255), 2)
        cv2.line(vis, p0, py, (0, 255, 0), 2)
        cv2.line(vis, p0, pz, (255, 0, 0), 2)

        txt = f"reproj={reproj:.3f}px"
        cv2.putText(vis, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(debug_dir / f"{rgb_path.stem}_det.png"), vis)

    return {
        "R_target2cam": R_target2cam,
        "t_target2cam": t_target2cam,
        "reprojection_error_px": float(reproj),
    }


def matrix_to_list(T: np.ndarray) -> List[List[float]]:
    return [[float(v) for v in row] for row in T.tolist()]


def resolve_cfg_path(cfg_dir: Path, path_text: str, must_exist: bool) -> Path:
    p = Path(path_text)
    if p.is_absolute():
        return p.resolve()

    by_cfg = (cfg_dir / p).resolve()
    if not must_exist:
        return by_cfg

    if by_cfg.exists():
        return by_cfg

    by_cwd = (Path.cwd() / p).resolve()
    if by_cwd.exists():
        return by_cwd

    return by_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Run eye-in-hand hand-eye calibration from RGB chessboard images + robot XYZWPR poses.")
    parser.add_argument("--config", required=True, help="Config JSON path")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg = load_json(config_path)
    cfg_dir = config_path.parent

    manifest_path = resolve_cfg_path(cfg_dir, str(cfg["manifest_csv"]), must_exist=True)
    intr_path = resolve_cfg_path(cfg_dir, str(cfg["intrinsics_json"]), must_exist=True)
    output_dir = resolve_cfg_path(cfg_dir, str(cfg["output_dir"]), must_exist=False)
    output_dir.mkdir(parents=True, exist_ok=True)

    intr = load_json(intr_path)
    K = np.asarray(intr["camera_matrix"], dtype=np.float64)
    dist = np.asarray(intr.get("dist_coeffs", []), dtype=np.float64).reshape(-1, 1)

    board_cfg = cfg["board"]
    cols = int(board_cfg["inner_corners_cols"])
    rows = int(board_cfg["inner_corners_rows"])
    square_mm = float(board_cfg["square_size_mm"])
    board_pattern = (cols, rows)
    board_obj_pts_m = build_board_object_points(cols, rows, square_mm)

    pnp_cfg = cfg.get("pnp", {})
    max_reproj = float(pnp_cfg.get("max_reprojection_error_px", 5.0))
    save_detection_debug = bool(pnp_cfg.get("save_detection_debug", True))
    detection_debug_dir = output_dir / "detection_debug" if save_detection_debug else None

    robot_cfg = cfg["robot_pose"]
    candidate_sequences = [str(s) for s in robot_cfg.get("candidate_euler_sequences", ["xyz"])]
    candidate_signs = robot_cfg.get("candidate_angle_signs", [[1, 1, 1]])

    sel_cfg = cfg.get("selection", {})
    min_samples = int(sel_cfg.get("minimum_samples", 8))

    rows_data = load_manifest(manifest_path)

    observations = []
    dropped = []

    for row in rows_data:
        enabled = parse_int(row.get("enabled", "1"), 1) != 0
        if not enabled:
            continue

        sample_id = str(row.get("sample_id", ""))
        rgb_path = Path(str(row.get("rgb_path", ""))).resolve()
        if not rgb_path.exists():
            dropped.append({"sample_id": sample_id, "reason": f"rgb missing: {rgb_path}"})
            continue

        x = parse_float(row.get("x_mm"))
        y = parse_float(row.get("y_mm"))
        z = parse_float(row.get("z_mm"))
        w = parse_float(row.get("w_deg"))
        p = parse_float(row.get("p_deg"))
        r = parse_float(row.get("r_deg"))
        if None in (x, y, z, w, p, r):
            dropped.append({"sample_id": sample_id, "reason": "missing XYZWPR"})
            continue

        det = detect_target_pose(rgb_path, K, dist, board_pattern, board_obj_pts_m, detection_debug_dir)
        if det is None:
            dropped.append({"sample_id": sample_id, "reason": "chessboard detect / PnP failed"})
            continue

        if det["reprojection_error_px"] > max_reproj:
            dropped.append(
                {
                    "sample_id": sample_id,
                    "reason": f"reprojection too high: {det['reprojection_error_px']:.3f}px > {max_reproj:.3f}px",
                }
            )
            continue

        observations.append(
            {
                "sample_id": sample_id,
                "rgb_path": str(rgb_path),
                "pose_photo_path": str(Path(str(row.get("pose_photo_path", ""))).resolve()),
                "x_mm": float(x),
                "y_mm": float(y),
                "z_mm": float(z),
                "w_deg": float(w),
                "p_deg": float(p),
                "r_deg": float(r),
                "R_target2cam": det["R_target2cam"],
                "t_target2cam": det["t_target2cam"],
                "reprojection_error_px": det["reprojection_error_px"],
            }
        )

    if len(observations) < min_samples:
        raise SystemExit(
            f"Not enough valid samples: {len(observations)} < {min_samples}. "
            f"(detected rows: {len(observations)}, dropped rows: {len(dropped)})"
        )

    R_target2cam = [obs["R_target2cam"] for obs in observations]
    t_target2cam = [to_vec3_col(obs["t_target2cam"]) for obs in observations]

    candidate_results = []

    for seq in candidate_sequences:
        if len(seq) != 3:
            continue

        for sign_triplet in candidate_signs:
            if len(sign_triplet) != 3:
                continue
            signs = (float(sign_triplet[0]), float(sign_triplet[1]), float(sign_triplet[2]))

            try:
                T_base_gripper = [
                    pose_wpr_mm_to_T_base_gripper(
                        obs["x_mm"],
                        obs["y_mm"],
                        obs["z_mm"],
                        obs["w_deg"],
                        obs["p_deg"],
                        obs["r_deg"],
                        seq,
                        signs,
                    )
                    for obs in observations
                ]
            except Exception:
                continue

            R_gripper2base = [T[:3, :3] for T in T_base_gripper]
            t_gripper2base = [to_vec3_col(T[:3, 3]) for T in T_base_gripper]

            for method_name, method_id in HAND_EYE_METHODS.items():
                try:
                    R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
                        R_gripper2base,
                        t_gripper2base,
                        R_target2cam,
                        t_target2cam,
                        method=method_id,
                    )
                except cv2.error:
                    continue

                if R_cam2gripper is None or t_cam2gripper is None:
                    continue

                R_cam2gripper = np.asarray(R_cam2gripper, dtype=np.float64).reshape(3, 3)
                t_cam2gripper = np.asarray(t_cam2gripper, dtype=np.float64).reshape(3)

                if not np.isfinite(R_cam2gripper).all() or not np.isfinite(t_cam2gripper).all():
                    continue

                T_gripper_camera = make_T(R_cam2gripper, t_cam2gripper)

                T_base_target_list = []
                for i in range(len(observations)):
                    T_ct = make_T(R_target2cam[i], t_target2cam[i])
                    T_bt = T_base_gripper[i] @ T_gripper_camera @ T_ct
                    T_base_target_list.append(T_bt)

                metrics = consistency_score_of_static_target(T_base_target_list)

                t_bt = np.array([T[:3, 3] for T in T_base_target_list], dtype=np.float64)
                t_bt_mean = np.mean(t_bt, axis=0)
                R_bt_mean = average_rotation_matrix([T[:3, :3] for T in T_base_target_list])
                T_base_target_mean = make_T(R_bt_mean, t_bt_mean)

                T_camera_gripper = np.linalg.inv(T_gripper_camera)

                candidate_results.append(
                    {
                        "euler_sequence": seq,
                        "angle_signs": [signs[0], signs[1], signs[2]],
                        "method": method_name,
                        "translation_rmse_mm": metrics["translation_rmse_mm"],
                        "rotation_rmse_deg": metrics["rotation_rmse_deg"],
                        "composite_score": metrics["composite_score"],
                        "T_gripper_camera": matrix_to_list(T_gripper_camera),
                        "T_camera_gripper": matrix_to_list(T_camera_gripper),
                        "T_base_target_mean": matrix_to_list(T_base_target_mean),
                    }
                )

    if not candidate_results:
        raise SystemExit("No valid hand-eye solution found. Check robot angle convention and data quality.")

    candidate_results.sort(key=lambda x: x["composite_score"])
    best = candidate_results[0]

    reproj_errors = [obs["reprojection_error_px"] for obs in observations]

    summary = {
        "config_path": str(config_path),
        "manifest_path": str(manifest_path),
        "intrinsics_path": str(intr_path),
        "num_manifest_rows": len(rows_data),
        "num_valid_samples": len(observations),
        "num_dropped_samples": len(dropped),
        "board": {
            "inner_corners_cols": cols,
            "inner_corners_rows": rows,
            "square_size_mm": square_mm,
        },
        "reprojection_stats_px": {
            "mean": float(np.mean(reproj_errors)),
            "median": float(np.median(reproj_errors)),
            "max": float(np.max(reproj_errors)),
        },
        "best_solution": best,
        "all_solutions_sorted": candidate_results,
        "used_samples": [
            {
                "sample_id": obs["sample_id"],
                "rgb_path": obs["rgb_path"],
                "pose_photo_path": obs["pose_photo_path"],
                "reprojection_error_px": obs["reprojection_error_px"],
            }
            for obs in observations
        ],
        "dropped_samples": dropped,
    }

    out_json = output_dir / "handeye_result.json"
    save_json(out_json, summary)

    best_txt = output_dir / "handeye_best.txt"
    with best_txt.open("w", encoding="utf-8") as f:
        f.write("Best eye-in-hand hand-eye result\n")
        f.write(f"method: {best['method']}\n")
        f.write(f"euler_sequence: {best['euler_sequence']}\n")
        f.write(f"angle_signs: {best['angle_signs']}\n")
        f.write(f"translation_rmse_mm: {best['translation_rmse_mm']:.6f}\n")
        f.write(f"rotation_rmse_deg: {best['rotation_rmse_deg']:.6f}\n")
        f.write(f"composite_score: {best['composite_score']:.6f}\n\n")
        f.write("T_gripper_camera (camera expressed in gripper frame):\n")
        Tgc = np.asarray(best["T_gripper_camera"])
        for row in Tgc:
            f.write(" ".join(f"{v: .9f}" for v in row) + "\n")

    print(f"Saved: {out_json}")
    print(f"Saved: {best_txt}")
    print(f"Valid samples: {len(observations)}")
    print(
        "Best -> "
        f"method={best['method']}, seq={best['euler_sequence']}, signs={best['angle_signs']}, "
        f"t_rmse={best['translation_rmse_mm']:.3f} mm, "
        f"r_rmse={best['rotation_rmse_deg']:.3f} deg"
    )


if __name__ == "__main__":
    main()
