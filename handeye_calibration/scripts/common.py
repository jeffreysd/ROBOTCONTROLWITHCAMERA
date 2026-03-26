#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


MANIFEST_FIELDS = [
    "sample_id",
    "enabled",
    "rgb_path",
    "pose_photo_path",
    "x_mm",
    "y_mm",
    "z_mm",
    "w_deg",
    "p_deg",
    "r_deg",
    "note",
]


def parse_float(value: object) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_int(value: object, default: int = 0) -> int:
    if value is None:
        return default
    text = str(value).strip()
    if text == "":
        return default
    try:
        return int(float(text))
    except ValueError:
        return default


def resolve_path(path_text: str, base_dir: Path) -> Path:
    p = Path(path_text)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def load_manifest(csv_path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            normalized = {k: (v if v is not None else "") for k, v in row.items()}
            for key in MANIFEST_FIELDS:
                normalized.setdefault(key, "")
            rows.append(normalized)
    return rows


def save_manifest(csv_path: Path, rows: Sequence[Dict[str, object]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows:
            out = {k: row.get(k, "") for k in MANIFEST_FIELDS}
            writer.writerow(out)


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def pose_wpr_mm_to_T_base_gripper(
    x_mm: float,
    y_mm: float,
    z_mm: float,
    w_deg: float,
    p_deg: float,
    r_deg: float,
    euler_sequence: str,
    angle_signs: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    angles = np.array([w_deg, p_deg, r_deg], dtype=np.float64)
    signs = np.array(angle_signs, dtype=np.float64)
    if signs.shape != (3,):
        raise ValueError("angle_signs must be 3 values")
    angles = angles * signs

    R_bg = Rotation.from_euler(euler_sequence, angles, degrees=True).as_matrix()

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_bg
    T[:3, 3] = np.array([x_mm, y_mm, z_mm], dtype=np.float64) / 1000.0
    return T


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t.reshape(3)
    return T


def rotation_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    R_rel = R_a.T @ R_b
    cos_theta = (np.trace(R_rel) - 1.0) * 0.5
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def consistency_score_of_static_target(T_base_target_list: Sequence[np.ndarray]) -> Dict[str, float]:
    if len(T_base_target_list) == 0:
        return {
            "translation_rmse_mm": float("inf"),
            "rotation_rmse_deg": float("inf"),
            "composite_score": float("inf"),
        }

    t = np.array([T[:3, 3] for T in T_base_target_list], dtype=np.float64)
    t_mean = np.mean(t, axis=0)
    t_dist = np.linalg.norm(t - t_mean, axis=1)
    t_rmse_mm = float(np.sqrt(np.mean(t_dist * t_dist)) * 1000.0)

    R_ref = T_base_target_list[0][:3, :3]
    rot_errors = np.array([rotation_angle_deg(R_ref, T[:3, :3]) for T in T_base_target_list], dtype=np.float64)
    rot_rmse_deg = float(np.sqrt(np.mean(rot_errors * rot_errors)))

    composite = t_rmse_mm + 10.0 * rot_rmse_deg
    return {
        "translation_rmse_mm": t_rmse_mm,
        "rotation_rmse_deg": rot_rmse_deg,
        "composite_score": float(composite),
    }
