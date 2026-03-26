#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def find_prefix(fieldnames: list[str], candidates: list[str], dims: int = 6) -> str:
    for prefix in candidates:
        names = [f"{prefix}{i}" for i in range(dims)]
        if all(name in fieldnames for name in names):
            return prefix
    raise KeyError(f"none of prefixes found: {candidates}")


def load_replay_csv(csv_path: Path) -> dict[str, np.ndarray]:
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames or []
    if not rows:
        raise ValueError(f"empty csv: {csv_path}")

    q_prefix = find_prefix(fieldnames, ["q_model", "q_meas", "q"])
    dq_prefix = find_prefix(fieldnames, ["dq_model", "dq_out", "dq"])
    ddq_prefix = find_prefix(fieldnames, ["ddq_model", "ddq_out", "ddq"])
    pose_prefix = find_prefix(fieldnames, ["tcp_pose", "pose_meas", "pose_send"], dims=3)

    t = np.asarray([float(r["t"]) for r in rows], dtype=float)
    q = np.column_stack([np.asarray([float(r[f"{q_prefix}{i}"]) for r in rows], dtype=float) for i in range(6)])
    dq = np.column_stack([np.asarray([float(r[f"{dq_prefix}{i}"]) for r in rows], dtype=float) for i in range(6)])
    ddq = np.column_stack([np.asarray([float(r[f"{ddq_prefix}{i}"]) for r in rows], dtype=float) for i in range(6)])
    tcp_xyz = np.column_stack([np.asarray([float(r[f"{pose_prefix}{i}"]) for r in rows], dtype=float) for i in range(3)])

    tcp_v_lin = None
    if "tcp_v_lin" in fieldnames:
        tcp_v_lin = np.asarray([float(r["tcp_v_lin"]) for r in rows], dtype=float)

    return {
        "t": t,
        "q": q,
        "dq": dq,
        "ddq": ddq,
        "tcp_xyz": tcp_xyz,
        "tcp_v_lin": tcp_v_lin,
    }


def regularize_time(t: np.ndarray) -> np.ndarray:
    if len(t) <= 1:
        return t.copy()
    dt = np.diff(t)
    dt_pos = dt[dt > 1e-9]
    if len(dt_pos) == 0:
        return np.linspace(0.0, 1e-3 * (len(t) - 1), len(t))
    dt_floor = max(1e-4, 0.2 * float(np.median(dt_pos)))
    tr = np.empty_like(t)
    tr[0] = t[0]
    for i in range(1, len(t)):
        tr[i] = tr[i - 1] + max(t[i] - t[i - 1], dt_floor)
    return tr


def compute_dddq(ddq: np.ndarray, t: np.ndarray) -> np.ndarray:
    if len(t) < 3:
        return np.zeros_like(ddq)
    tr = regularize_time(t)
    return np.gradient(ddq, tr, axis=0, edge_order=1)


def compute_tcp_speed_from_xyz(xyz: np.ndarray, t: np.ndarray) -> np.ndarray:
    if len(t) < 3:
        return np.zeros(len(t), dtype=float)
    tr = regularize_time(t)
    vel = np.gradient(xyz, tr, axis=0, edge_order=1)
    return np.linalg.norm(vel, axis=1)


def plot_joint_metric(
    t: np.ndarray,
    data: np.ndarray,
    ylabel: str,
    title: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex=True, constrained_layout=True)
    axes = axes.flatten()
    for j in range(6):
        ax = axes[j]
        ax.plot(t, data[:, j], linewidth=1.2, color=f"C{j}")
        ax.set_title(f"J{j + 1}")
        ax.grid(True, alpha=0.3)
        if j >= 4:
            ax.set_xlabel("t [s]")
    axes[0].set_ylabel(ylabel)
    axes[2].set_ylabel(ylabel)
    axes[4].set_ylabel(ylabel)
    fig.suptitle(title)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_tcp_3d(xyz: np.ndarray, title: str, out_path: Path) -> None:
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], color="#1f77b4", linewidth=1.6, label="TCP path")
    ax.scatter(xyz[0, 0], xyz[0, 1], xyz[0, 2], c="green", s=30, label="start")
    ax.scatter(xyz[-1, 0], xyz[-1, 1], xyz[-1, 2], c="red", s=30, label="end")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title(title)
    ax.legend(loc="best")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_tcp_speed(t: np.ndarray, v_csv: np.ndarray | None, v_fk: np.ndarray, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    if v_csv is not None:
        ax.plot(t, v_csv, linewidth=1.5, color="#ff7f0e", label="tcp_v_lin (csv)")
    ax.plot(t, v_fk, linewidth=1.2, color="#1f77b4", label="|d(tcp_xyz)/dt|")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("TCP speed [m/s]")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def case_tag(csv_path: Path) -> str:
    if csv_path.parent.name == "traces" and csv_path.parent.parent.name:
        return csv_path.parent.parent.name
    return csv_path.parent.name or "case"


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot case102 replay evaluation figures.")
    parser.add_argument("--glob", default="analysis/perf_eval_fix_20260323/*/traces/case102_replay__MoveL_replay__*.csv")
    parser.add_argument("--out-dir", default="analysis/perf_eval_fix_20260323/replay_eval_plots")
    args = parser.parse_args()

    csv_paths = sorted(
        p for p in Path().glob(args.glob)
        if "__knots" not in p.stem and "__segment_shape" not in p.stem
    )
    if not csv_paths:
        raise SystemExit(f"no replay csv found by glob: {args.glob}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    for csv_path in csv_paths:
        payload = load_replay_csv(csv_path)
        t = payload["t"]
        q = payload["q"]
        dq = payload["dq"]
        ddq = payload["ddq"]
        dddq = compute_dddq(ddq, t)
        xyz = payload["tcp_xyz"]
        v_fk = compute_tcp_speed_from_xyz(xyz, t)
        v_csv = payload["tcp_v_lin"]

        tag = case_tag(csv_path)
        base = f"{tag}__{csv_path.stem}"

        q_png = out_dir / f"{base}__joint_q.png"
        dq_png = out_dir / f"{base}__joint_dq.png"
        ddq_png = out_dir / f"{base}__joint_ddq.png"
        dddq_png = out_dir / f"{base}__joint_dddq.png"
        tcp3d_png = out_dir / f"{base}__tcp_3d.png"
        tcps_png = out_dir / f"{base}__tcp_speed.png"

        plot_joint_metric(t, q, "q [rad]", f"{tag} | Joint Position", q_png)
        plot_joint_metric(t, dq, "dq [rad/s]", f"{tag} | Joint Velocity", dq_png)
        plot_joint_metric(t, ddq, "ddq [rad/s^2]", f"{tag} | Joint Acceleration", ddq_png)
        plot_joint_metric(t, dddq, "dddq [rad/s^3]", f"{tag} | Joint Jerk", dddq_png)
        plot_tcp_3d(xyz, f"{tag} | TCP 3D Trajectory", tcp3d_png)
        plot_tcp_speed(t, v_csv, v_fk, f"{tag} | TCP Speed", tcps_png)

        generated.extend([q_png, dq_png, ddq_png, dddq_png, tcp3d_png, tcps_png])

    for png in generated:
        print(png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
