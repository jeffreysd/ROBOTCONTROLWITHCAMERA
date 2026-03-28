#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

K_HAND_EYE_REQUIRED_SAMPLES = 20

HAND_EYE_METHODS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


@dataclass
class Detection:
    ok: bool = False
    rvec: Optional[np.ndarray] = None
    tvec: Optional[np.ndarray] = None
    reproj_rmse: float = float("nan")
    marker_count: int = 0
    charuco_count: int = 0


@dataclass
class Sample:
    row_index: int
    sample_idx: int
    accepted: bool
    image_path: Path
    tool_pose: np.ndarray  # [x,y,z,rx,ry,rz], m/rad
    rvec_csv: Optional[np.ndarray]
    tvec_csv: Optional[np.ndarray]


@dataclass
class Metrics:
    valid: bool = False
    accepted_samples: int = 0
    translation_rmse_mm: float = float("inf")
    rotation_rmse_deg: float = float("inf")


@dataclass
class OutlierRecord:
    row_index: int
    sample_idx: int
    translation_err_mm: float
    rotation_err_deg: float
    severity: float
    outlier: bool


@dataclass
class OutlierReport:
    valid: bool = False
    total_samples: int = 0
    inlier_samples: int = 0
    outlier_samples: int = 0
    median_t_mm: float = float("nan")
    median_r_deg: float = float("nan")
    mad_t_mm: float = float("nan")
    mad_r_deg: float = float("nan")
    threshold_t_mm: float = float("nan")
    threshold_r_deg: float = float("nan")
    records: List[OutlierRecord] = field(default_factory=list)


@dataclass
class SolveResult:
    ok: bool = False
    tag: str = ""
    method_name: str = ""
    metrics_subset: Metrics = field(default_factory=Metrics)
    metrics_all: Metrics = field(default_factory=Metrics)
    T_cam2tool: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    score: float = float("inf")
    pair_count: int = 0
    report: str = ""


def pose_to_matrix_fixed_xyz(pose: np.ndarray) -> np.ndarray:
    x, y, z, rx, ry, rz = [float(v) for v in pose]
    cx = math.cos(rx)
    sx = math.sin(rx)
    cy = math.cos(ry)
    sy = math.sin(ry)
    cz = math.cos(rz)
    sz = math.sin(rz)
    T = np.array(
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx, x],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx, y],
            [-sy, cy * sx, cy * cx, z],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return T


def median_of(values: Sequence[float]) -> float:
    if len(values) == 0:
        return float("nan")
    a = np.array(values, dtype=np.float64)
    return float(np.median(a))


def parse_float_or_none(text: str) -> Optional[float]:
    t = (text or "").strip()
    if t == "":
        return None
    try:
        v = float(t)
    except Exception:
        return None
    return v if math.isfinite(v) else None


def load_samples(csv_path: Path, dataset_dir: Path) -> List[Sample]:
    out: List[Sample] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_index, row in enumerate(reader):
            accepted = int((row.get("accepted") or "0").strip() or "0") != 0
            sample_idx = int((row.get("sample_idx") or str(row_index)).strip() or str(row_index))
            image_rel = (row.get("image_path") or "").strip()
            image_path = (dataset_dir / image_rel).resolve() if not os.path.isabs(image_rel) else Path(image_rel).resolve()

            tool_vals: List[float] = []
            tool_ok = True
            for i in range(6):
                v = parse_float_or_none(row.get(f"tool_pose{i}", ""))
                if v is None:
                    tool_ok = False
                    break
                tool_vals.append(v)
            if not tool_ok:
                continue

            rvec_vals: List[float] = []
            tvec_vals: List[float] = []
            has_csv_pose = True
            for i in range(3):
                rv = parse_float_or_none(row.get(f"rvec{i}", ""))
                tv = parse_float_or_none(row.get(f"tvec{i}", ""))
                if rv is None or tv is None:
                    has_csv_pose = False
                    break
                rvec_vals.append(rv)
                tvec_vals.append(tv)

            rvec_csv = np.array(rvec_vals, dtype=np.float64).reshape(3, 1) if has_csv_pose else None
            tvec_csv = np.array(tvec_vals, dtype=np.float64).reshape(3, 1) if has_csv_pose else None

            out.append(
                Sample(
                    row_index=row_index,
                    sample_idx=sample_idx,
                    accepted=accepted,
                    image_path=image_path,
                    tool_pose=np.array(tool_vals, dtype=np.float64),
                    rvec_csv=rvec_csv,
                    tvec_csv=tvec_csv,
                )
            )
    return out


def compute_charuco_reproj_rmse(
    board,
    charuco_corners: np.ndarray,
    charuco_ids: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
) -> float:
    if charuco_corners is None or charuco_ids is None:
        return float("nan")
    object_points: List[np.ndarray] = []
    image_points: List[np.ndarray] = []
    chessboard_corners = board.chessboardCorners
    for i in range(int(charuco_ids.shape[0])):
        cid = int(charuco_ids[i, 0] if charuco_ids.ndim > 1 else charuco_ids[i])
        if cid < 0 or cid >= len(chessboard_corners):
            continue
        object_points.append(chessboard_corners[cid])
        image_points.append(charuco_corners[i, 0] if charuco_corners.ndim == 3 else charuco_corners[i])
    if len(object_points) < 4:
        return float("nan")
    obj = np.asarray(object_points, dtype=np.float32)
    img = np.asarray(image_points, dtype=np.float32).reshape(-1, 2)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    err = np.linalg.norm(proj - img, axis=1)
    return float(np.sqrt(np.mean(err * err)))


def interpolate_charuco_compat(corners, ids, gray, board, K, dist):
    ret = cv2.aruco.interpolateCornersCharuco(
        corners,
        ids,
        gray,
        board,
        cameraMatrix=K,
        distCoeffs=dist,
    )
    if isinstance(ret, tuple) and len(ret) == 3:
        return ret[1], ret[2]
    if isinstance(ret, tuple) and len(ret) == 4:
        return ret[1], ret[2]
    return None, None


def detect_handeye_with_gray(
    gray: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    dictionary,
    board,
) -> Detection:
    det = Detection()
    corners, ids, rejected = cv2.aruco.detectMarkers(gray, dictionary)
    if ids is None:
        return det

    det.marker_count = int(len(ids))
    cv2.aruco.refineDetectedMarkers(gray, board, corners, ids, rejected, K, dist)
    charuco_corners, charuco_ids = interpolate_charuco_compat(corners, ids, gray, board, K, dist)
    det.charuco_count = 0 if charuco_ids is None else int(charuco_ids.shape[0])
    if det.charuco_count < 6:
        return det

    ok, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(charuco_corners, charuco_ids, board, K, dist, None, None)
    if not ok:
        return det

    det.rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
    det.tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    det.reproj_rmse = compute_charuco_reproj_rmse(board, charuco_corners, charuco_ids, det.rvec, det.tvec, K, dist)
    det.ok = True
    return det


def prefer_detection(a: Detection, b: Detection) -> Detection:
    if a.ok != b.ok:
        return a if a.ok else b
    if a.charuco_count != b.charuco_count:
        return a if a.charuco_count > b.charuco_count else b
    if a.marker_count != b.marker_count:
        return a if a.marker_count > b.marker_count else b
    a_rmse_ok = math.isfinite(a.reproj_rmse)
    b_rmse_ok = math.isfinite(b.reproj_rmse)
    if a_rmse_ok != b_rmse_ok:
        return a if a_rmse_ok else b
    if a_rmse_ok and b_rmse_ok and abs(a.reproj_rmse - b.reproj_rmse) > 1e-12:
        return a if a.reproj_rmse < b.reproj_rmse else b
    return a


def detect_handeye_board(img_bgr: np.ndarray, K: np.ndarray, dist: np.ndarray, dictionary, board) -> Detection:
    gray_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_RGB2GRAY)
    gray_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    det_rgb = detect_handeye_with_gray(gray_rgb, K, dist, dictionary, board)
    det_bgr = detect_handeye_with_gray(gray_bgr, K, dist, dictionary, board)
    return prefer_detection(det_rgb, det_bgr)


def laplacian_variance(img_bgr: np.ndarray) -> float:
    gray_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_RGB2GRAY)
    gray_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap1 = cv2.Laplacian(gray_rgb, cv2.CV_64F)
    lap2 = cv2.Laplacian(gray_bgr, cv2.CV_64F)
    var1 = float(np.var(lap1))
    var2 = float(np.var(lap2))
    vals = [v for v in (var1, var2) if math.isfinite(v)]
    return float(max(vals)) if vals else float("nan")


def check_detection_quality(det: Detection, sharpness_lap_var: float) -> Tuple[bool, str]:
    min_markers = 8
    min_charuco = 14
    max_reproj_rmse_px = 2.5
    min_sharpness_lap_var = 25.0

    if not det.ok:
        return False, "board pose solve failed"
    if det.marker_count < min_markers:
        return False, f"marker_count too low: {det.marker_count} < {min_markers}"
    if det.charuco_count < min_charuco:
        return False, f"charuco_count too low: {det.charuco_count} < {min_charuco}"
    if not math.isfinite(det.reproj_rmse):
        return False, "reproj_rmse invalid"
    if det.reproj_rmse > max_reproj_rmse_px:
        return False, f"reproj_rmse too high: {det.reproj_rmse:.6f} > {max_reproj_rmse_px:.6f}"
    if not math.isfinite(sharpness_lap_var):
        return False, "sharpness invalid"
    if sharpness_lap_var < min_sharpness_lap_var:
        return False, f"image blur too high: sharpness_lap_var={sharpness_lap_var:.6f} < {min_sharpness_lap_var:.6f}"
    return True, ""


def matrix_to_list(T: np.ndarray) -> List[List[float]]:
    return [[float(v) for v in row] for row in T.tolist()]


def metric_score(m: Metrics) -> float:
    if not m.valid:
        return float("inf")
    return float(m.translation_rmse_mm + 10.0 * m.rotation_rmse_deg)


def build_target_in_base(
    samples: Sequence[Sample],
    T_camera_to_tool: np.ndarray,
    row_subset: Optional[Sequence[int]],
    rvec_override: Optional[Dict[int, np.ndarray]],
    tvec_override: Optional[Dict[int, np.ndarray]],
) -> Tuple[List[int], List[int], List[np.ndarray]]:
    rows: List[int] = []
    sample_indices: List[int] = []
    target_in_base: List[np.ndarray] = []

    if row_subset and len(row_subset) > 0:
        indices = list(row_subset)
    else:
        indices = list(range(len(samples)))

    for row in indices:
        if row < 0 or row >= len(samples):
            continue
        s = samples[row]
        if not s.accepted:
            continue
        if not np.all(np.isfinite(s.tool_pose)):
            continue

        rvec = None
        tvec = None
        if rvec_override is not None and tvec_override is not None and row in rvec_override and row in tvec_override:
            rvec = rvec_override[row]
            tvec = tvec_override[row]
        elif s.rvec_csv is not None and s.tvec_csv is not None:
            rvec = s.rvec_csv
            tvec = s.tvec_csv
        if rvec is None or tvec is None:
            continue

        Rt, _ = cv2.Rodrigues(rvec)
        T_target_to_camera = np.eye(4, dtype=np.float64)
        T_target_to_camera[:3, :3] = np.asarray(Rt, dtype=np.float64)
        T_target_to_camera[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)

        T_gripper_to_base = pose_to_matrix_fixed_xyz(s.tool_pose)
        rows.append(row)
        sample_indices.append(s.sample_idx)
        target_in_base.append(T_gripper_to_base @ T_camera_to_tool @ T_target_to_camera)

    return rows, sample_indices, target_in_base


def evaluate_target_in_base_consistency(target_in_base: Sequence[np.ndarray]) -> Metrics:
    m = Metrics()
    m.accepted_samples = int(len(target_in_base))
    if len(target_in_base) < 3:
        return m

    ps = np.array([T[:3, 3] for T in target_in_base], dtype=np.float64)
    p_mean = np.mean(ps, axis=0)
    d = np.linalg.norm(ps - p_mean, axis=1)
    m.translation_rmse_mm = float(np.sqrt(np.mean(d * d)) * 1000.0)

    R_ref = target_in_base[0][:3, :3]
    rot_sq: List[float] = []
    for T in target_in_base:
        R_rel = R_ref.T @ T[:3, :3]
        c = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
        theta = math.acos(c)
        rot_sq.append(theta * theta)
    m.rotation_rmse_deg = float(math.sqrt(float(np.mean(np.array(rot_sq)))) * (180.0 / math.pi))
    m.valid = math.isfinite(m.translation_rmse_mm) and math.isfinite(m.rotation_rmse_deg)
    return m


def analyze_outliers(row_indices: Sequence[int], sample_indices: Sequence[int], target_in_base: Sequence[np.ndarray]) -> OutlierReport:
    report = OutlierReport(records=[])
    n = len(target_in_base)
    if len(row_indices) != n or len(sample_indices) != n or n < 3:
        return report

    ps = np.array([T[:3, 3] for T in target_in_base], dtype=np.float64)
    p_med = np.array([median_of(ps[:, 0]), median_of(ps[:, 1]), median_of(ps[:, 2])], dtype=np.float64)

    dists_to_med = np.linalg.norm(ps - p_med.reshape(1, 3), axis=1)
    ref_idx = int(np.argmin(dists_to_med))
    R_ref = target_in_base[ref_idx][:3, :3]

    terrs_mm: List[float] = []
    rerrs_deg: List[float] = []
    for i in range(n):
        terr_mm = float(np.linalg.norm(ps[i] - p_med) * 1000.0)
        R_rel = R_ref.T @ target_in_base[i][:3, :3]
        c = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
        rerr_deg = float(math.acos(c) * (180.0 / math.pi))
        terrs_mm.append(terr_mm)
        rerrs_deg.append(rerr_deg)
        report.records.append(
            OutlierRecord(
                row_index=int(row_indices[i]),
                sample_idx=int(sample_indices[i]),
                translation_err_mm=terr_mm,
                rotation_err_deg=rerr_deg,
                severity=float("inf"),
                outlier=False,
            )
        )

    report.median_t_mm = median_of(terrs_mm)
    report.median_r_deg = median_of(rerrs_deg)
    tdev = [abs(v - report.median_t_mm) for v in terrs_mm]
    rdev = [abs(v - report.median_r_deg) for v in rerrs_deg]
    report.mad_t_mm = median_of(tdev)
    report.mad_r_deg = median_of(rdev)

    mad_k = 3.0
    min_t_mm = 12.0
    min_r_deg = 1.2
    hard_t_mm = 80.0
    hard_r_deg = 6.0

    sigma_t = max(1e-9, 1.4826 * report.mad_t_mm)
    sigma_r = max(1e-9, 1.4826 * report.mad_r_deg)
    report.threshold_t_mm = max(min_t_mm, report.median_t_mm + mad_k * sigma_t)
    report.threshold_r_deg = max(min_r_deg, report.median_r_deg + mad_k * sigma_r)

    inliers = 0
    outliers = 0
    for rec in report.records:
        outlier = (
            rec.translation_err_mm > report.threshold_t_mm
            or rec.rotation_err_deg > report.threshold_r_deg
            or rec.translation_err_mm > hard_t_mm
            or rec.rotation_err_deg > hard_r_deg
        )
        rec.outlier = outlier
        rec.severity = float(
            max(
                rec.translation_err_mm / max(1e-9, report.threshold_t_mm),
                rec.rotation_err_deg / max(1e-9, report.threshold_r_deg),
            )
        )
        if outlier:
            outliers += 1
        else:
            inliers += 1

    report.records.sort(key=lambda r: (not r.outlier, -r.severity))
    report.total_samples = n
    report.inlier_samples = inliers
    report.outlier_samples = outliers
    report.valid = True
    return report


def evaluate_handeye_consistency(
    samples: Sequence[Sample],
    T_camera_to_tool: np.ndarray,
    rvec_override: Optional[Dict[int, np.ndarray]],
    tvec_override: Optional[Dict[int, np.ndarray]],
) -> Metrics:
    rows, sample_indices, target_in_base = build_target_in_base(
        samples,
        T_camera_to_tool,
        row_subset=None,
        rvec_override=rvec_override,
        tvec_override=tvec_override,
    )
    _ = rows, sample_indices
    return evaluate_target_in_base_consistency(target_in_base)


def solve_with_rows(
    samples: Sequence[Sample],
    row_subset: Optional[Sequence[int]],
    min_pairs_required: int,
    tag: str,
    methods_to_try: Sequence[Tuple[str, int]],
    rvec_override: Optional[Dict[int, np.ndarray]],
    tvec_override: Optional[Dict[int, np.ndarray]],
) -> SolveResult:
    out = SolveResult(tag=tag)

    rows = list(row_subset) if row_subset and len(row_subset) > 0 else list(range(len(samples)))
    R_gripper2base: List[np.ndarray] = []
    t_gripper2base: List[np.ndarray] = []
    R_target2cam: List[np.ndarray] = []
    t_target2cam: List[np.ndarray] = []

    for row in rows:
        if row < 0 or row >= len(samples):
            continue
        s = samples[row]
        if not s.accepted or not np.all(np.isfinite(s.tool_pose)):
            continue

        rvec = None
        tvec = None
        if rvec_override is not None and tvec_override is not None and row in rvec_override and row in tvec_override:
            rvec = rvec_override[row]
            tvec = tvec_override[row]
        elif s.rvec_csv is not None and s.tvec_csv is not None:
            rvec = s.rvec_csv
            tvec = s.tvec_csv
        if rvec is None or tvec is None:
            continue

        T_gripper2base = pose_to_matrix_fixed_xyz(s.tool_pose)
        Rg = T_gripper2base[:3, :3].astype(np.float64)
        tg = T_gripper2base[:3, 3].reshape(3, 1).astype(np.float64)
        Rt, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
        tt = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        R_gripper2base.append(Rg)
        t_gripper2base.append(tg)
        R_target2cam.append(Rt.astype(np.float64))
        t_target2cam.append(tt)

    out.pair_count = len(R_gripper2base)
    if out.pair_count < min_pairs_required:
        out.report = f"{tag}: pair_count={out.pair_count} < required={min_pairs_required}"
        return out

    have_best = False
    best_method_name = ""
    best_metrics_subset = Metrics()
    best_T_cam2tool = np.eye(4, dtype=np.float64)
    best_score = float("inf")
    report_tokens: List[str] = [f"pairs={out.pair_count}"]

    for method_name, method_flag in methods_to_try:
        try:
            R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
                R_gripper2base,
                t_gripper2base,
                R_target2cam,
                t_target2cam,
                method=method_flag,
            )
            R_cam2gripper = np.asarray(R_cam2gripper, dtype=np.float64)
            t_cam2gripper = np.asarray(t_cam2gripper, dtype=np.float64).reshape(3, 1)

            if R_cam2gripper.shape != (3, 3) or t_cam2gripper.shape != (3, 1):
                report_tokens.append(f"{method_name}:invalid_output")
                continue
            if not np.isfinite(R_cam2gripper).all() or not np.isfinite(t_cam2gripper).all():
                report_tokens.append(f"{method_name}:non_finite")
                continue

            T_cam2tool = np.eye(4, dtype=np.float64)
            T_cam2tool[:3, :3] = R_cam2gripper
            T_cam2tool[:3, 3] = t_cam2gripper.reshape(3)

            eval_rows, eval_sample_indices, target_in_base = build_target_in_base(
                samples,
                T_cam2tool,
                row_subset=row_subset,
                rvec_override=rvec_override,
                tvec_override=tvec_override,
            )
            _ = eval_rows, eval_sample_indices
            metrics_subset = evaluate_target_in_base_consistency(target_in_base)
            if not metrics_subset.valid:
                report_tokens.append(f"{method_name}:metric_invalid")
                continue

            score = metric_score(metrics_subset)
            report_tokens.append(
                f"{method_name}(t={metrics_subset.translation_rmse_mm:.3f}mm,"
                f"r={metrics_subset.rotation_rmse_deg:.3f}deg,score={score:.3f})"
            )

            better = (
                (not have_best)
                or (metrics_subset.translation_rmse_mm < best_metrics_subset.translation_rmse_mm - 1e-9)
                or (
                    abs(metrics_subset.translation_rmse_mm - best_metrics_subset.translation_rmse_mm) <= 1e-9
                    and metrics_subset.rotation_rmse_deg < best_metrics_subset.rotation_rmse_deg - 1e-9
                )
                or (
                    abs(metrics_subset.translation_rmse_mm - best_metrics_subset.translation_rmse_mm) <= 1e-9
                    and abs(metrics_subset.rotation_rmse_deg - best_metrics_subset.rotation_rmse_deg) <= 1e-9
                    and score < best_score - 1e-9
                )
            )
            if better:
                have_best = True
                best_method_name = method_name
                best_metrics_subset = metrics_subset
                best_T_cam2tool = T_cam2tool
                best_score = score
        except Exception as e:
            report_tokens.append(f"{method_name}:exception({e})")

    out.report = " ".join(report_tokens)
    if not have_best:
        return out

    out.ok = True
    out.method_name = best_method_name
    out.metrics_subset = best_metrics_subset
    out.T_cam2tool = best_T_cam2tool
    out.score = best_score
    out.metrics_all = evaluate_handeye_consistency(samples, out.T_cam2tool, rvec_override, tvec_override)
    return out


def load_intrinsics(intr_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = json.loads(intr_path.read_text(encoding="utf-8"))
    K = np.asarray(data["camera_matrix"], dtype=np.float64)
    dist = np.asarray(data.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float64).reshape(-1, 1)
    return K, dist


def run(args: argparse.Namespace) -> int:
    dataset_dir = Path(args.dataset_dir).resolve()
    samples_csv = Path(args.samples_csv).resolve() if args.samples_csv else (dataset_dir / "samples.csv").resolve()
    intr_path = Path(args.intrinsics_json).resolve()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (Path("handeye_calibration/output") / f"case400_offline_verify_{ts}").resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    if not samples_csv.exists():
        raise FileNotFoundError(f"samples.csv not found: {samples_csv}")
    if not intr_path.exists():
        raise FileNotFoundError(f"intrinsics json not found: {intr_path}")

    K, dist = load_intrinsics(intr_path)
    samples = load_samples(samples_csv, dataset_dir)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard_create(5, 7, 0.047, 0.047 * (42.0 / 58.0), dictionary)

    accepted_rows_all = [i for i, s in enumerate(samples) if s.accepted]

    rvec_override: Dict[int, np.ndarray] = {}
    tvec_override: Dict[int, np.ndarray] = {}
    detection_stats = []
    rejections = []

    if args.pose_source == "csv":
        for row in accepted_rows_all:
            s = samples[row]
            if s.rvec_csv is None or s.tvec_csv is None:
                rejections.append({"row_index": row, "sample_idx": s.sample_idx, "reason": "missing csv rvec/tvec"})
                continue
            rvec_override[row] = s.rvec_csv
            tvec_override[row] = s.tvec_csv
    else:
        for row in accepted_rows_all:
            s = samples[row]
            if not s.image_path.exists():
                rejections.append({"row_index": row, "sample_idx": s.sample_idx, "reason": f"image missing: {s.image_path}"})
                continue
            img = cv2.imread(str(s.image_path), cv2.IMREAD_COLOR)
            if img is None:
                rejections.append({"row_index": row, "sample_idx": s.sample_idx, "reason": "image decode failed"})
                continue
            det = detect_handeye_board(img, K, dist, dictionary, board)
            sharp = laplacian_variance(img)
            ok_quality, reason = check_detection_quality(det, sharp)
            detection_stats.append(
                {
                    "row_index": row,
                    "sample_idx": s.sample_idx,
                    "marker_count": det.marker_count,
                    "charuco_count": det.charuco_count,
                    "reproj_rmse": det.reproj_rmse,
                    "sharpness_lap_var": sharp,
                    "quality_ok": ok_quality,
                    "quality_reason": reason,
                }
            )
            if not ok_quality:
                rejections.append({"row_index": row, "sample_idx": s.sample_idx, "reason": reason})
                continue
            rvec_override[row] = det.rvec
            tvec_override[row] = det.tvec

    usable_rows = sorted(rvec_override.keys())

    methods_to_try = list(HAND_EYE_METHODS.items())

    baseline_min_pairs = max(K_HAND_EYE_REQUIRED_SAMPLES, 6)
    baseline = solve_with_rows(
        samples,
        row_subset=usable_rows,
        min_pairs_required=baseline_min_pairs,
        tag="baseline",
        methods_to_try=methods_to_try,
        rvec_override=rvec_override,
        tvec_override=tvec_override,
    )

    if not baseline.ok:
        result = {
            "dataset": str(dataset_dir),
            "samples_csv": str(samples_csv),
            "intrinsics_json": str(intr_path),
            "pose_source": args.pose_source,
            "accepted_rows_total": len(accepted_rows_all),
            "accepted_rows_used": len(usable_rows),
            "kHandEyeRequiredSamples_in_runtime": K_HAND_EYE_REQUIRED_SAMPLES,
            "runtime_gate_will_fail_if_less_than_20": len(usable_rows) < K_HAND_EYE_REQUIRED_SAMPLES,
            "error": f"baseline hand-eye solve failed; details: {baseline.report}",
            "rejections": rejections,
        }
        (output_dir / "offline_verify_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        (output_dir / "offline_verify_summary.txt").write_text(
            "\n".join(
                [
                    f"dataset={dataset_dir}",
                    f"samples_csv={samples_csv}",
                    f"intrinsics_json={intr_path}",
                    f"pose_source={args.pose_source}",
                    f"accepted_rows_total={len(accepted_rows_all)}",
                    f"accepted_rows_used={len(usable_rows)}",
                    f"kHandEyeRequiredSamples_in_runtime={K_HAND_EYE_REQUIRED_SAMPLES}",
                    f"runtime_gate_will_fail_if_less_than_20={(len(usable_rows) < K_HAND_EYE_REQUIRED_SAMPLES)}",
                    f"error={result['error']}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (output_dir / "rejection_stats.json").write_text(json.dumps(rejections, indent=2, ensure_ascii=False), encoding="utf-8")
        if detection_stats:
            (output_dir / "detection_stats.json").write_text(
                json.dumps(detection_stats, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        print(result["error"])
        print(f"output_dir={output_dir}")
        return 2

    accepted_rows_eval = usable_rows
    outlier_rows, outlier_sample_indices, outlier_target_in_base = build_target_in_base(
        samples,
        baseline.T_cam2tool,
        row_subset=accepted_rows_eval,
        rvec_override=rvec_override,
        tvec_override=tvec_override,
    )
    outlier_report = analyze_outliers(outlier_rows, outlier_sample_indices, outlier_target_in_base)

    strict_refit_enable = True
    strict_min_inliers = 20
    strict_max_outlier_ratio = 0.45
    strict_refit_attempted = False
    strict_refit_applied = False
    refined = SolveResult()
    selected = baseline

    if strict_refit_enable and outlier_report.valid and outlier_report.outlier_samples > 0:
        strict_refit_attempted = True
        outlier_ratio = (
            float(outlier_report.outlier_samples) / float(outlier_report.total_samples)
            if outlier_report.total_samples > 0
            else 1.0
        )
        if outlier_report.inlier_samples >= strict_min_inliers and outlier_ratio <= strict_max_outlier_ratio:
            inlier_rows = [rec.row_index for rec in outlier_report.records if not rec.outlier]
            refined = solve_with_rows(
                samples,
                row_subset=inlier_rows,
                min_pairs_required=strict_min_inliers,
                tag="inlier_refit",
                methods_to_try=methods_to_try,
                rvec_override=rvec_override,
                tvec_override=tvec_override,
            )
            if refined.ok:
                baseline_all_score = metric_score(baseline.metrics_all)
                refined_all_score = metric_score(refined.metrics_all)
                if ((not math.isfinite(baseline_all_score)) and math.isfinite(refined_all_score)) or (
                    math.isfinite(refined_all_score) and refined_all_score < baseline_all_score - 1e-9
                ):
                    selected = refined
                    strict_refit_applied = True

    final_outlier_rows, final_outlier_sample_indices, final_target_in_base = build_target_in_base(
        samples,
        selected.T_cam2tool,
        row_subset=accepted_rows_eval,
        rvec_override=rvec_override,
        tvec_override=tvec_override,
    )
    final_outlier_report = analyze_outliers(final_outlier_rows, final_outlier_sample_indices, final_target_in_base)

    final_metrics = selected.metrics_all if selected.metrics_all.valid else selected.metrics_subset

    final_gate_enable = True
    final_gate_max_t_mm = 8.0
    final_gate_max_r_deg = 1.0
    final_gate_min_inliers = K_HAND_EYE_REQUIRED_SAMPLES
    final_gate_max_outlier_ratio = 0.35
    final_outlier_ratio = (
        float(final_outlier_report.outlier_samples) / float(final_outlier_report.total_samples)
        if (final_outlier_report.valid and final_outlier_report.total_samples > 0)
        else 0.0
    )
    final_metric_gate_ok = (
        final_metrics.valid
        and final_metrics.accepted_samples >= K_HAND_EYE_REQUIRED_SAMPLES
        and final_metrics.translation_rmse_mm <= final_gate_max_t_mm
        and final_metrics.rotation_rmse_deg <= final_gate_max_r_deg
    )
    final_outlier_gate_ok = (
        (not final_outlier_report.valid)
        or (
            final_outlier_report.inlier_samples >= final_gate_min_inliers
            and final_outlier_ratio <= final_gate_max_outlier_ratio
        )
    )
    final_quality_ok = (not final_gate_enable) or (final_metric_gate_ok and final_outlier_gate_ok)

    T_cam2tool = selected.T_cam2tool
    T_tool2cam = np.linalg.inv(T_cam2tool)

    result = {
        "dataset": str(dataset_dir),
        "samples_csv": str(samples_csv),
        "intrinsics_json": str(intr_path),
        "pose_source": args.pose_source,
        "accepted_rows_total": len(accepted_rows_all),
        "accepted_rows_used": len(usable_rows),
        "kHandEyeRequiredSamples_in_runtime": K_HAND_EYE_REQUIRED_SAMPLES,
        "runtime_gate_will_fail_if_less_than_20": len(usable_rows) < K_HAND_EYE_REQUIRED_SAMPLES,
        "selected": {
            "method": selected.method_name,
            "tag": selected.tag,
            "score": selected.score,
            "metrics_subset": {
                "valid": selected.metrics_subset.valid,
                "accepted_samples": selected.metrics_subset.accepted_samples,
                "translation_rmse_mm": selected.metrics_subset.translation_rmse_mm,
                "rotation_rmse_deg": selected.metrics_subset.rotation_rmse_deg,
            },
            "metrics_all": {
                "valid": final_metrics.valid,
                "accepted_samples": final_metrics.accepted_samples,
                "translation_rmse_mm": final_metrics.translation_rmse_mm,
                "rotation_rmse_deg": final_metrics.rotation_rmse_deg,
            },
            "method_report": selected.report,
            "T_camera_to_tool": matrix_to_list(T_cam2tool),
            "T_tool_to_camera": matrix_to_list(T_tool2cam),
        },
        "baseline": {
            "method": baseline.method_name,
            "tag": baseline.tag,
            "score": baseline.score,
            "metrics_subset": {
                "valid": baseline.metrics_subset.valid,
                "accepted_samples": baseline.metrics_subset.accepted_samples,
                "translation_rmse_mm": baseline.metrics_subset.translation_rmse_mm,
                "rotation_rmse_deg": baseline.metrics_subset.rotation_rmse_deg,
            },
            "metrics_all": {
                "valid": baseline.metrics_all.valid,
                "accepted_samples": baseline.metrics_all.accepted_samples,
                "translation_rmse_mm": baseline.metrics_all.translation_rmse_mm,
                "rotation_rmse_deg": baseline.metrics_all.rotation_rmse_deg,
            },
            "method_report": baseline.report,
        },
        "strict_refit": {
            "attempted": strict_refit_attempted,
            "applied": strict_refit_applied,
            "strict_min_inliers": strict_min_inliers,
            "strict_max_outlier_ratio": strict_max_outlier_ratio,
            "refined_ok": refined.ok,
            "refined_method": refined.method_name,
            "refined_tag": refined.tag,
            "refined_score": refined.score,
            "refined_report": refined.report,
        },
        "outlier": {
            "valid": final_outlier_report.valid,
            "total_samples": final_outlier_report.total_samples,
            "inlier_samples": final_outlier_report.inlier_samples,
            "outlier_samples": final_outlier_report.outlier_samples,
            "median_t_mm": final_outlier_report.median_t_mm,
            "median_r_deg": final_outlier_report.median_r_deg,
            "mad_t_mm": final_outlier_report.mad_t_mm,
            "mad_r_deg": final_outlier_report.mad_r_deg,
            "threshold_t_mm": final_outlier_report.threshold_t_mm,
            "threshold_r_deg": final_outlier_report.threshold_r_deg,
            "outlier_ratio": final_outlier_ratio,
            "records": [
                {
                    "row_index": r.row_index,
                    "sample_idx": r.sample_idx,
                    "translation_err_mm": r.translation_err_mm,
                    "rotation_err_deg": r.rotation_err_deg,
                    "severity": r.severity,
                    "outlier": r.outlier,
                }
                for r in final_outlier_report.records
            ],
        },
        "final_gate": {
            "enable": final_gate_enable,
            "max_t_mm": final_gate_max_t_mm,
            "max_r_deg": final_gate_max_r_deg,
            "min_inliers": final_gate_min_inliers,
            "max_outlier_ratio": final_gate_max_outlier_ratio,
            "metric_gate_ok": final_metric_gate_ok,
            "outlier_gate_ok": final_outlier_gate_ok,
            "final_quality_ok": final_quality_ok,
        },
        "rejections": rejections,
    }

    (output_dir / "offline_verify_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    summary_lines = [
        f"dataset={dataset_dir}",
        f"samples_csv={samples_csv}",
        f"intrinsics_json={intr_path}",
        f"pose_source={args.pose_source}",
        f"accepted_rows_total={len(accepted_rows_all)}",
        f"accepted_rows_used={len(usable_rows)}",
        f"kHandEyeRequiredSamples_in_runtime={K_HAND_EYE_REQUIRED_SAMPLES}",
        f"runtime_gate_will_fail_if_less_than_20={(len(usable_rows) < K_HAND_EYE_REQUIRED_SAMPLES)}",
        f"selected_method={selected.method_name}",
        f"selected_tag={selected.tag}",
        f"consistency_translation_rmse_mm={final_metrics.translation_rmse_mm:.6f}",
        f"consistency_rotation_rmse_deg={final_metrics.rotation_rmse_deg:.6f}",
        f"outlier_inliers={final_outlier_report.inlier_samples}/{final_outlier_report.total_samples}",
        f"outlier_ratio={final_outlier_ratio:.6f}",
        f"final_quality_ok={1 if final_quality_ok else 0}",
    ]
    (output_dir / "offline_verify_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    (output_dir / "rejection_stats.json").write_text(json.dumps(rejections, indent=2, ensure_ascii=False), encoding="utf-8")
    if detection_stats:
        (output_dir / "detection_stats.json").write_text(json.dumps(detection_stats, indent=2, ensure_ascii=False), encoding="utf-8")

    fs = cv2.FileStorage(str(output_dir / "handeye_result.yml"), cv2.FILE_STORAGE_WRITE)
    if fs.isOpened():
        fs.write("method", f"CALIB_HAND_EYE_{selected.method_name}")
        fs.write("solve_tag", selected.tag)
        fs.write("accepted_samples", int(len(usable_rows)))
        fs.write("consistency_translation_rmse_mm", float(final_metrics.translation_rmse_mm))
        fs.write("consistency_rotation_rmse_deg", float(final_metrics.rotation_rmse_deg))
        fs.write("final_quality_ok", int(1 if final_quality_ok else 0))
        fs.write("T_camera_to_tool", T_cam2tool.astype(np.float64))
        fs.write("T_tool_to_camera", T_tool2cam.astype(np.float64))
        fs.release()

    print(f"output_dir={output_dir}")
    print(f"selected_method={selected.method_name}")
    print(f"translation_rmse_mm={final_metrics.translation_rmse_mm:.6f}")
    print(f"rotation_rmse_deg={final_metrics.rotation_rmse_deg:.6f}")
    print(f"inliers={final_outlier_report.inlier_samples}/{final_outlier_report.total_samples}")
    print(f"outlier_ratio={final_outlier_ratio:.6f}")
    print(f"final_quality_ok={1 if final_quality_ok else 0}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline CASE400 hand-eye calibration + verification.")
    parser.add_argument("--dataset-dir", required=True, help="Dataset directory containing samples.csv and rgb/.")
    parser.add_argument("--samples-csv", default="", help="Override samples.csv path.")
    parser.add_argument(
        "--intrinsics-json",
        default="handeye_calibration/output/user10/camera_intrinsics.json",
        help="Camera intrinsics JSON.",
    )
    parser.add_argument(
        "--pose-source",
        choices=["redetect", "csv"],
        default="redetect",
        help="Use redetected rvec/tvec from images, or existing CSV rvec/tvec.",
    )
    parser.add_argument("--output-dir", default="", help="Output directory.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
