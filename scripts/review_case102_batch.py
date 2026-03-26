#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass
class TraceMetrics:
    file: str
    samples: int
    active_samples: int
    req_dist_m: float
    meas_disp_m: float
    end_progress_m: float
    max_line_dev_m: float
    mean_line_dev_m: float
    end_offaxis_m: float
    end_pos_err_m: float
    end_rot_err_rad: float
    tcp_v_peak: float
    tcp_a_peak: float
    tcp_j_peak: float
    tcp_v_mid_mean: float
    tcp_v_mid_cv: float
    tcp_stopgo_troughs: float
    joint_v_peak: float
    joint_a_peak: float
    joint_j_peak: float
    success: int


def _load_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError(f"empty csv: {path}")
    out: dict[str, np.ndarray] = {}
    for key in reader.fieldnames or []:
        out[key] = np.asarray([float(r[key]) for r in rows], dtype=float)
    return out


def _regularize_t(t: np.ndarray) -> np.ndarray:
    if len(t) <= 1:
        return t.copy()
    dt = np.diff(t)
    pos = dt[dt > 1e-9]
    if len(pos) == 0:
        return t.copy()
    dt_med = float(np.median(pos))
    dt_floor = max(1e-4, 0.25 * dt_med)
    out = np.empty_like(t)
    out[0] = t[0]
    for i in range(1, len(t)):
        out[i] = out[i - 1] + max(t[i] - t[i - 1], dt_floor)
    return out


def _derivative_magnitudes(p: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(t) < 3:
        z = np.zeros(len(t), dtype=float)
        return z, z, z
    tr = _regularize_t(t)
    v = np.gradient(p, tr, axis=0, edge_order=1)
    a = np.gradient(v, tr, axis=0, edge_order=1)
    j = np.gradient(a, tr, axis=0, edge_order=1)
    return np.linalg.norm(v, axis=1), np.linalg.norm(a, axis=1), np.linalg.norm(j, axis=1)


def _stopgo_metrics(speed: np.ndarray) -> tuple[float, float, int]:
    n = len(speed)
    if n < 8:
        return float("nan"), float("nan"), 0
    lo = int(0.10 * n)
    hi = int(0.90 * n)
    if hi - lo < 6:
        lo = 1
        hi = n - 1
    s = speed[lo:hi]
    if len(s) < 6:
        return float("nan"), float("nan"), 0
    med = float(np.median(s))
    mean = float(np.mean(s))
    cv = float(np.std(s)) / max(1e-9, mean)
    trough_thr = 0.35 * med
    neigh_thr = 0.75 * med
    trough = 0
    for i in range(1, len(s) - 1):
        if s[i] < trough_thr and s[i - 1] > neigh_thr and s[i + 1] > neigh_thr:
            trough += 1
    return mean, cv, trough


def _is_valid_rt_trace(path: Path) -> bool:
    name = path.name
    return (
        name.startswith("rt_trajectory_")
        and name.endswith(".csv")
        and not name.endswith("_fk.csv")
        and "__" not in name
    )


def _success_flag(req_dist_m: float, end_progress_m: float, end_pos_err_m: float, active_samples: int) -> int:
    if req_dist_m < 1e-4:
        return 0
    progressed = end_progress_m >= 0.75 * req_dist_m
    return int(progressed and active_samples >= 5 and end_pos_err_m <= 0.02)


def _analyze_one(path: Path) -> TraceMetrics:
    cols = _load_csv(path)
    m = cols.get("motion_active", np.ones(len(next(iter(cols.values()))), dtype=float)) > 0.5
    if not np.any(m):
        m = np.ones_like(m, dtype=bool)

    t = cols["t"][m]
    q_meas = np.column_stack([cols[f"q_meas{i}"][m] for i in range(6)])
    pose_meas = np.column_stack([cols[f"pose_meas{i}"][m] for i in range(6)])
    pose_send = np.column_stack([cols[f"pose_send{i}"][m] for i in range(6)])

    p0 = pose_send[0, :3]
    p1 = pose_send[-1, :3]
    req = p1 - p0
    req_dist = float(np.linalg.norm(req))

    meas_path = pose_meas[:, :3]
    meas_end = meas_path[-1]
    meas_disp = meas_end - meas_path[0]
    meas_disp_norm = float(np.linalg.norm(meas_disp))

    if req_dist > 1e-12:
        d = req / req_dist
        rel = meas_path - p0[None, :]
        proj = rel @ d
        closest = p0[None, :] + np.outer(proj, d)
        dev = np.linalg.norm(meas_path - closest, axis=1)
        max_line_dev = float(np.max(dev))
        mean_line_dev = float(np.mean(dev))
        end_progress = float((meas_end - p0) @ d)
        end_offaxis = float(np.linalg.norm((meas_end - p0) - end_progress * d))
    else:
        max_line_dev = 0.0
        mean_line_dev = 0.0
        end_progress = 0.0
        end_offaxis = 0.0

    end_pos_err = float(np.linalg.norm(meas_end - p1))
    end_rot_err = float(np.linalg.norm(pose_meas[-1, 3:] - pose_send[-1, 3:]))

    t0 = t - t[0]
    tcp_v, tcp_a, tcp_j = _derivative_magnitudes(meas_path, t0)
    v_mean, v_cv, troughs = _stopgo_metrics(tcp_v)

    if len(t0) >= 3:
        tr = _regularize_t(t0)
        dq = np.gradient(q_meas, tr, axis=0, edge_order=1)
        ddq = np.gradient(dq, tr, axis=0, edge_order=1)
        dddq = np.gradient(ddq, tr, axis=0, edge_order=1)
        joint_v_peak = float(np.max(np.linalg.norm(dq, axis=1)))
        joint_a_peak = float(np.max(np.linalg.norm(ddq, axis=1)))
        joint_j_peak = float(np.max(np.linalg.norm(dddq, axis=1)))
    else:
        joint_v_peak = 0.0
        joint_a_peak = 0.0
        joint_j_peak = 0.0

    active_samples = int(np.sum(cols.get("motion_active", np.zeros(len(t), dtype=float)) > 0.5))
    success = _success_flag(req_dist, end_progress, end_pos_err, active_samples)

    return TraceMetrics(
        file=path.name,
        samples=int(len(next(iter(cols.values())))),
        active_samples=active_samples,
        req_dist_m=req_dist,
        meas_disp_m=meas_disp_norm,
        end_progress_m=end_progress,
        max_line_dev_m=max_line_dev,
        mean_line_dev_m=mean_line_dev,
        end_offaxis_m=end_offaxis,
        end_pos_err_m=end_pos_err,
        end_rot_err_rad=end_rot_err,
        tcp_v_peak=float(np.max(tcp_v)) if len(tcp_v) else 0.0,
        tcp_a_peak=float(np.max(tcp_a)) if len(tcp_a) else 0.0,
        tcp_j_peak=float(np.max(tcp_j)) if len(tcp_j) else 0.0,
        tcp_v_mid_mean=v_mean,
        tcp_v_mid_cv=v_cv,
        tcp_stopgo_troughs=float(troughs),
        joint_v_peak=joint_v_peak,
        joint_a_peak=joint_a_peak,
        joint_j_peak=joint_j_peak,
        success=success,
    )


def _aggregate(rows: list[TraceMetrics]) -> dict[str, float]:
    if not rows:
        return {}
    success = np.asarray([r.success for r in rows], dtype=float)
    req_rows = [r for r in rows if r.req_dist_m >= 1e-4]
    line = np.asarray([r.max_line_dev_m for r in req_rows], dtype=float)
    end = np.asarray([r.end_pos_err_m for r in req_rows], dtype=float)
    rot = np.asarray([r.end_rot_err_rad for r in req_rows], dtype=float)
    cv = np.asarray([r.tcp_v_mid_cv for r in req_rows if math.isfinite(r.tcp_v_mid_cv)], dtype=float)
    trough = np.asarray([r.tcp_stopgo_troughs for r in req_rows], dtype=float)
    return {
        "count": float(len(rows)),
        "success_rate": float(np.mean(success)),
        "line_dev_p95_mm": float(np.percentile(line, 95) * 1000.0) if len(line) else float("nan"),
        "line_dev_max_mm": float(np.max(line) * 1000.0) if len(line) else float("nan"),
        "end_pos_p95_mm": float(np.percentile(end, 95) * 1000.0) if len(end) else float("nan"),
        "end_pos_max_mm": float(np.max(end) * 1000.0) if len(end) else float("nan"),
        "end_rot_p95_deg": float(np.percentile(rot, 95) * 180.0 / math.pi) if len(rot) else float("nan"),
        "speed_cv_median": float(np.median(cv)) if len(cv) else float("nan"),
        "stopgo_trough_mean": float(np.mean(trough)) if len(trough) else float("nan"),
    }


def _write_metrics_csv(path: Path, rows: list[TraceMetrics]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].__dataclass_fields__.keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r.__dict__)


def _iter_input_files(glob_patterns: Iterable[str]) -> list[Path]:
    out: list[Path] = []
    for p in glob_patterns:
        out.extend(sorted(Path(".").glob(p)))
    out = [x for x in out if _is_valid_rt_trace(x)]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch review case102 RT traces (success/accuracy/smoothness).")
    ap.add_argument("--input-glob", action="append",
                    default=["runtime_records/test_outputs/rt_trajectory_*.csv"])
    ap.add_argument("--day-prefix", default="20260322",
                    help="only keep files containing this timestamp prefix (e.g. 20260322)")
    ap.add_argument("--fk-export-bin", default="build/rt_csv_fk_export")
    ap.add_argument("--out-dir", default="analysis/review_case102_batch")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    tcp_dir = out_dir / "tcp_exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    tcp_dir.mkdir(parents=True, exist_ok=True)

    files = _iter_input_files(args.input_glob)
    if args.day_prefix:
        files = [f for f in files if args.day_prefix in f.name]
    if not files:
        raise SystemExit("no input trace files matched")

    fk_bin = Path(args.fk_export_bin)
    if not fk_bin.exists():
        raise SystemExit(f"fk exporter not found: {fk_bin}")

    tcp_files: list[Path] = []
    skipped: list[tuple[str, str]] = []
    for f in files:
        out = tcp_dir / f"{f.stem}__tcp.csv"
        try:
            subprocess.run([str(fk_bin), "--input", str(f), "--output", str(out)], check=True)
        except subprocess.CalledProcessError as e:
            skipped.append((f.name, f"fk_export_failed:{e.returncode}"))
            continue
        tcp_files.append(out)

    metrics: list[TraceMetrics] = []
    for p in tcp_files:
        try:
            metrics.append(_analyze_one(p))
        except ValueError as e:
            skipped.append((p.name, str(e)))
            continue
    metrics.sort(key=lambda x: x.file)
    _write_metrics_csv(out_dir / "batch_metrics.csv", metrics)

    all_agg = _aggregate(metrics)
    latest = [m for m in metrics if "rt_trajectory_20260322_193" <= m.file]
    latest_agg = _aggregate(latest) if latest else {}

    with (out_dir / "batch_summary.txt").open("w") as f:
        f.write("ALL\n")
        for k, v in all_agg.items():
            f.write(f"{k}={v}\n")
        if latest_agg:
            f.write("\nLATEST\n")
            for k, v in latest_agg.items():
                f.write(f"{k}={v}\n")
        if skipped:
            f.write("\nSKIPPED\n")
            f.write(f"count={len(skipped)}\n")
            for file_name, reason in skipped:
                f.write(f"{file_name},{reason}\n")

    print(out_dir / "batch_metrics.csv")
    print(out_dir / "batch_summary.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
