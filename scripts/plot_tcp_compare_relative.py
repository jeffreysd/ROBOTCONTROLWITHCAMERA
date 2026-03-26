#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class CaseSpec:
    name: str
    actual_csv: Path
    sim_csv: Path
    delta: np.ndarray


def load_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError(f"empty csv: {path}")
    out: dict[str, np.ndarray] = {}
    for key in reader.fieldnames or []:
        out[key] = np.asarray([float(r[key]) for r in rows], dtype=float)
    return out


def active_mask(cols: dict[str, np.ndarray]) -> np.ndarray:
    if "motion_active" in cols:
        mask = cols["motion_active"] > 0.5
        if np.any(mask):
            return mask
    n = len(next(iter(cols.values())))
    return np.ones(n, dtype=bool)


def pose_xyz(cols: dict[str, np.ndarray]) -> np.ndarray:
    for prefix in ("pose_meas", "tcp_pose"):
        names = [f"{prefix}{i}" for i in range(3)]
        if all(name in cols for name in names):
            return np.column_stack([cols[name] for name in names])
    raise KeyError("pose columns not found (expected pose_meas* or tcp_pose*)")


def regularize_time(t: np.ndarray) -> np.ndarray:
    if len(t) <= 1:
        return t.copy()
    dt = np.diff(t)
    positive = dt[dt > 1e-9]
    if len(positive) == 0:
        return t.copy()
    dt_med = float(np.median(positive))
    dt_floor = max(1e-4, 0.25 * dt_med)
    out = np.empty_like(t)
    out[0] = t[0]
    for i in range(1, len(t)):
        out[i] = out[i - 1] + max(t[i] - t[i - 1], dt_floor)
    return out


def speed_from_xyz_t(xyz: np.ndarray, t: np.ndarray) -> np.ndarray:
    if len(t) < 3:
        return np.zeros_like(t)
    t_reg = regularize_time(t)
    v = np.gradient(xyz, t_reg, axis=0, edge_order=1)
    return np.linalg.norm(v, axis=1)


def interp_on_progress(progress: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    p = np.clip(progress, 0.0, 1.0)
    order = np.argsort(p)
    p = p[order]
    v = values[order]
    p_u, idx = np.unique(p, return_index=True)
    v_u = v[idx]
    if len(p_u) < 2:
        return np.full_like(grid, np.nan)
    return np.interp(grid, p_u, v_u)


def progress_along_delta(xyz_rel: np.ndarray, delta: np.ndarray) -> np.ndarray:
    dist = float(np.linalg.norm(delta))
    if dist < 1e-12:
        return np.zeros(xyz_rel.shape[0], dtype=float)
    direction = delta / dist
    return (xyz_rel @ direction) / dist


def parse_case(raw: str) -> CaseSpec:
    parts = [x.strip() for x in raw.split(",")]
    if len(parts) != 6:
        raise ValueError(f"bad --case: {raw}")
    return CaseSpec(
        name=parts[0],
        actual_csv=Path(parts[1]),
        sim_csv=Path(parts[2]),
        delta=np.asarray([float(parts[3]), float(parts[4]), float(parts[5])], dtype=float),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare actual vs simulation TCP in relative frame.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--case", action="append", required=True,
                        help="name,actual_csv,sim_csv,dx,dy,dz")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [parse_case(s) for s in args.case]
    summary_rows: list[dict[str, object]] = []

    for spec in specs:
        act_cols = load_csv(spec.actual_csv)
        sim_cols = load_csv(spec.sim_csv)

        act_m = active_mask(act_cols)
        sim_m = active_mask(sim_cols)

        act_t = act_cols["t"][act_m]
        sim_t = sim_cols["t"][sim_m]
        act_t = act_t - act_t[0]
        sim_t = sim_t - sim_t[0]

        act_xyz = pose_xyz(act_cols)[act_m]
        sim_xyz = pose_xyz(sim_cols)[sim_m]
        act_rel = act_xyz - act_xyz[0]
        sim_rel = sim_xyz - sim_xyz[0]

        act_speed = speed_from_xyz_t(act_rel, act_t)
        sim_speed = speed_from_xyz_t(sim_rel, sim_t)

        act_prog = progress_along_delta(act_rel, spec.delta)
        sim_prog = progress_along_delta(sim_rel, spec.delta)
        grid = np.linspace(0.0, 1.0, 240)
        act_speed_prog = interp_on_progress(act_prog, act_speed, grid)
        sim_speed_prog = interp_on_progress(sim_prog, sim_speed, grid)

        # 3D relative trajectory
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        req = np.vstack([np.zeros(3), spec.delta])
        ax.plot(req[:, 0], req[:, 1], req[:, 2], "k--", linewidth=2.0, label="request")
        ax.plot(act_rel[:, 0], act_rel[:, 1], act_rel[:, 2], color="#1f77b4", linewidth=1.5, label="actual")
        ax.plot(sim_rel[:, 0], sim_rel[:, 1], sim_rel[:, 2], color="#d62728", linewidth=1.3, label="simulation")
        ax.scatter([0.0], [0.0], [0.0], c="green", s=28, label="start")
        ax.scatter([spec.delta[0]], [spec.delta[1]], [spec.delta[2]], c="black", s=28, marker="x", label="target")
        ax.set_xlabel("dX [m]")
        ax.set_ylabel("dY [m]")
        ax.set_zlabel("dZ [m]")
        ax.set_title(f"{spec.name} | TCP Trajectory (relative)")
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(out_dir / f"{spec.name}__tcp_3d_relative.png", dpi=180)
        plt.close(fig)

        # speed compare
        fig, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
        axes[0].plot(act_t, act_speed, color="#1f77b4", linewidth=1.5, label="actual")
        axes[0].plot(sim_t, sim_speed, color="#d62728", linewidth=1.3, label="simulation")
        axes[0].set_xlabel("t [s]")
        axes[0].set_ylabel("|v_tcp| [m/s]")
        axes[0].set_title("speed vs time")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="upper right")

        axes[1].plot(grid, act_speed_prog, color="#1f77b4", linewidth=1.5, label="actual")
        axes[1].plot(grid, sim_speed_prog, color="#d62728", linewidth=1.3, label="simulation")
        axes[1].set_xlabel("normalized progress")
        axes[1].set_ylabel("|v_tcp| [m/s]")
        axes[1].set_title("speed vs normalized progress")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="upper right")
        fig.suptitle(f"{spec.name} | TCP Speed Compare")
        fig.savefig(out_dir / f"{spec.name}__tcp_speed_compare.png", dpi=180)
        plt.close(fig)

        summary_rows.append({
            "case": spec.name,
            "req_dx_m": spec.delta[0],
            "req_dy_m": spec.delta[1],
            "req_dz_m": spec.delta[2],
            "act_end_dx_m": act_rel[-1, 0],
            "act_end_dy_m": act_rel[-1, 1],
            "act_end_dz_m": act_rel[-1, 2],
            "sim_end_dx_m": sim_rel[-1, 0],
            "sim_end_dy_m": sim_rel[-1, 1],
            "sim_end_dz_m": sim_rel[-1, 2],
            "act_v_max_mps": float(np.max(act_speed)),
            "sim_v_max_mps": float(np.max(sim_speed)),
            "act_total_time_s": float(act_t[-1] if len(act_t) else 0.0),
            "sim_total_time_s": float(sim_t[-1] if len(sim_t) else 0.0),
        })

    summary_csv = out_dir / "tcp_compare_relative_summary.csv"
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(summary_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
