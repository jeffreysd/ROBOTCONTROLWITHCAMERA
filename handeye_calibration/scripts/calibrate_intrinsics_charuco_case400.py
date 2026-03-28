#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from common import save_json


def parse_bool(value: str) -> bool:
    v = str(value).strip().lower()
    return v in ("1", "true", "yes", "y", "on")


def parse_int(value: object, default: int = 0) -> int:
    if value is None:
        return default
    text = str(value).strip()
    if text == "":
        return default
    try:
        return int(float(text))
    except Exception:
        return default


def resolve_image_path(dataset_dir: Path, row: Dict[str, str]) -> Optional[Path]:
    # New CASE400 format
    image_path = str(row.get("image_path", "")).strip()
    if image_path:
        p = Path(image_path)
        if not p.is_absolute():
            p = (dataset_dir / p).resolve()
        if p.exists():
            return p

    # Fallback for legacy manifest-like rows
    rgb_path = str(row.get("rgb_path", "")).strip()
    if rgb_path:
        p = Path(rgb_path)
        if not p.is_absolute():
            p = (dataset_dir / p).resolve()
        if p.exists():
            return p
    return None


def iter_samples_csv(dataset_dir: Path, accepted_only: bool) -> List[Path]:
    samples_csv = dataset_dir / "samples.csv"
    if not samples_csv.exists():
        return []
    images: List[Path] = []
    with samples_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if accepted_only and parse_int(row.get("accepted", "0"), 0) == 0:
                continue
            p = resolve_image_path(dataset_dir, row)
            if p is not None:
                images.append(p)
    return images


def get_aruco_dict(dict_name: str):
    name = dict_name.strip()
    if not hasattr(cv2.aruco, name):
        raise ValueError(f"Unsupported aruco dictionary name: {name}")
    dict_id = getattr(cv2.aruco, name)
    return cv2.aruco.getPredefinedDictionary(dict_id)


def detect_charuco(
    image_bgr: np.ndarray,
    dictionary,
    board,
    min_charuco: int,
):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    detector_params = cv2.aruco.DetectorParameters_create()
    corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=detector_params)
    if ids is None or len(ids) == 0:
        return None

    # OpenCV 4.5.4 signature: retval, charucoCorners, charucoIds
    retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        corners, ids, gray, board
    )
    if retval is None or retval < float(min_charuco):
        return None
    if charuco_corners is None or charuco_ids is None:
        return None
    if len(charuco_ids) < min_charuco:
        return None
    return corners, ids, charuco_corners, charuco_ids


def save_debug_image(
    out_path: Path,
    image_bgr: np.ndarray,
    corners,
    ids,
    charuco_corners,
    charuco_ids,
) -> None:
    vis = image_bgr.copy()
    cv2.aruco.drawDetectedMarkers(vis, corners, ids)
    cv2.aruco.drawDetectedCornersCharuco(vis, charuco_corners, charuco_ids)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recalibrate camera intrinsics from CASE400 Charuco samples."
    )
    parser.add_argument(
        "--datasets-glob",
        default="handeye_calibration/data/case400_auto_dataset_*",
        help="Glob expression for dataset directories.",
    )
    parser.add_argument("--accepted-only", default="true", help="Use only accepted=1 rows.")
    parser.add_argument("--max-per-dataset", type=int, default=0, help="0 means no limit.")
    parser.add_argument("--board-squares-x", type=int, default=5)
    parser.add_argument("--board-squares-y", type=int, default=7)
    parser.add_argument("--square-mm", type=float, default=47.0)
    parser.add_argument("--marker-ratio", type=float, default=(42.0 / 58.0))
    parser.add_argument("--aruco-dict", default="DICT_4X4_50")
    parser.add_argument("--min-charuco", type=int, default=12)
    parser.add_argument("--min-images", type=int, default=15)
    parser.add_argument("--debug-dir", default="")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    accepted_only = parse_bool(args.accepted_only)
    board_squares_x = int(args.board_squares_x)
    board_squares_y = int(args.board_squares_y)
    square_m = float(args.square_mm) / 1000.0
    marker_m = square_m * float(args.marker_ratio)

    dictionary = get_aruco_dict(args.aruco_dict)
    board = cv2.aruco.CharucoBoard_create(
        board_squares_x,
        board_squares_y,
        float(square_m),
        float(marker_m),
        dictionary,
    )

    dataset_dirs = sorted(Path(".").glob(args.datasets_glob))
    if not dataset_dirs:
        raise SystemExit(f"No dataset matched glob: {args.datasets_glob}")

    dataset_stats: List[Dict[str, object]] = []
    image_paths: List[Path] = []
    for ds in dataset_dirs:
        if not ds.is_dir():
            continue
        imgs = iter_samples_csv(ds, accepted_only=accepted_only)
        if args.max_per_dataset > 0:
            imgs = imgs[: args.max_per_dataset]
        dataset_stats.append(
            {
                "dataset": str(ds.resolve()),
                "candidate_images": len(imgs),
            }
        )
        image_paths.extend(imgs)

    # Deduplicate while preserving order
    dedup: List[Path] = []
    seen = set()
    for p in image_paths:
        s = str(p.resolve())
        if s in seen:
            continue
        seen.add(s)
        dedup.append(p.resolve())
    image_paths = dedup

    if not image_paths:
        raise SystemExit("No input images found in selected datasets.")

    debug_dir = Path(args.debug_dir).resolve() if args.debug_dir else None

    all_charuco_corners: List[np.ndarray] = []
    all_charuco_ids: List[np.ndarray] = []
    used_images: List[str] = []
    image_size: Optional[Tuple[int, int]] = None
    per_image_charuco_counts: List[int] = []
    failed_images: List[str] = []

    for idx, image_path in enumerate(image_paths, start=1):
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            failed_images.append(str(image_path))
            continue

        if image_size is None:
            image_size = (img.shape[1], img.shape[0])
        elif image_size != (img.shape[1], img.shape[0]):
            failed_images.append(f"{image_path} (size mismatch)")
            continue

        det = detect_charuco(img, dictionary, board, min_charuco=args.min_charuco)
        if det is None:
            failed_images.append(str(image_path))
            continue

        corners, ids, charuco_corners, charuco_ids = det
        all_charuco_corners.append(charuco_corners)
        all_charuco_ids.append(charuco_ids)
        used_images.append(str(image_path))
        per_image_charuco_counts.append(int(len(charuco_ids)))

        if debug_dir is not None:
            dbg_name = f"charuco_det_{idx:04d}_{Path(image_path).stem}.png"
            save_debug_image(
                debug_dir / dbg_name,
                img,
                corners,
                ids,
                charuco_corners,
                charuco_ids,
            )

    if image_size is None:
        raise SystemExit("No readable images.")

    if len(all_charuco_corners) < args.min_images:
        raise SystemExit(
            f"Not enough valid Charuco images: {len(all_charuco_corners)} < {args.min_images}"
        )

    (
        rms,
        camera_matrix,
        dist_coeffs,
        rvecs,
        tvecs,
        std_deviations_intrinsics,
        std_deviations_extrinsics,
        per_view_errors,
    ) = cv2.aruco.calibrateCameraCharucoExtended(
        charucoCorners=all_charuco_corners,
        charucoIds=all_charuco_ids,
        board=board,
        imageSize=image_size,
        cameraMatrix=None,
        distCoeffs=None,
        flags=0,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 200, 1e-9),
    )

    per_view_errors = np.asarray(per_view_errors, dtype=np.float64).reshape(-1)
    dist_flat = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)

    out = {
        "camera_matrix": np.asarray(camera_matrix, dtype=np.float64).tolist(),
        "dist_coeffs": dist_flat.tolist(),
        "image_width": int(image_size[0]),
        "image_height": int(image_size[1]),
        "rms": float(rms),
        "mean_per_view_error_px": float(np.mean(per_view_errors)) if per_view_errors.size else float("nan"),
        "max_per_view_error_px": float(np.max(per_view_errors)) if per_view_errors.size else float("nan"),
        "num_images": int(len(used_images)),
        "num_failed_images": int(len(failed_images)),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "board": {
            "type": "charuco",
            "squares_x": board_squares_x,
            "squares_y": board_squares_y,
            "square_size_mm": float(args.square_mm),
            "marker_size_mm": float(marker_m * 1000.0),
            "aruco_dict": args.aruco_dict,
        },
        "min_charuco": int(args.min_charuco),
        "accepted_only": bool(accepted_only),
        "datasets_glob": args.datasets_glob,
        "dataset_stats": dataset_stats,
        "per_image_charuco_count_mean": float(np.mean(per_image_charuco_counts)),
        "per_image_charuco_count_min": int(np.min(per_image_charuco_counts)),
        "per_image_charuco_count_max": int(np.max(per_image_charuco_counts)),
        "used_rgb_paths": used_images,
        "failed_rgb_paths": failed_images,
    }

    out_path = Path(args.output).resolve()
    save_json(out_path, out)

    print(f"Saved intrinsics: {out_path}")
    print(f"Valid images: {len(used_images)}")
    print(f"Failed images: {len(failed_images)}")
    print(f"OpenCV RMS: {float(rms):.6f}")
    if per_view_errors.size:
        print(
            "Per-view error(px): "
            f"mean={float(np.mean(per_view_errors)):.4f}, "
            f"max={float(np.max(per_view_errors)):.4f}"
        )
    print("Camera matrix:")
    print(np.asarray(camera_matrix))
    print("Dist coeffs:")
    print(dist_flat)


if __name__ == "__main__":
    main()

