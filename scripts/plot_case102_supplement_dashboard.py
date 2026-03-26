#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_summary(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def to_float(v: str, default: float = float("nan")) -> float:
    try:
        return float(v)
    except Exception:
        return default


def load_trace(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t, xyz, v_lin = [], [], []
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        for req in ("t", "tcp_pose0", "tcp_pose1", "tcp_pose2"):
            if req not in cols:
                raise RuntimeError(f"{path} missing {req}")
        has_v_lin = "tcp_v_lin" in cols
        for row in reader:
            t.append(float(row["t"]))
            xyz.append(
                [
                    float(row["tcp_pose0"]),
                    float(row["tcp_pose1"]),
                    float(row["tcp_pose2"]),
                ]
            )
            v_lin.append(float(row["tcp_v_lin"]) if has_v_lin else float("nan"))
    return np.asarray(t, dtype=float), np.asarray(xyz, dtype=float), np.asarray(v_lin, dtype=float)


def deriv_speed(t: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    if len(t) < 2:
        return np.zeros_like(t)
    dt = np.diff(t)
    dt[dt <= 1e-9] = np.nan
    vel = np.diff(xyz, axis=0) / dt[:, None]
    spd = np.linalg.norm(vel, axis=1)
    return np.concatenate(([spd[0]], spd))


def offaxis_error(xyz: np.ndarray) -> np.ndarray:
    if len(xyz) < 2:
        return np.zeros((len(xyz),), dtype=float)
    p0 = xyz[0]
    p1 = xyz[-1]
    d = p1 - p0
    n = float(np.linalg.norm(d))
    if n < 1e-12:
        return np.linalg.norm(xyz - p0, axis=1)
    u = d / n
    s = (xyz - p0) @ u
    proj = p0[None, :] + s[:, None] * u[None, :]
    return np.linalg.norm(xyz - proj, axis=1)


def plot_summary_bars(rows: list[dict[str, str]], out: Path) -> None:
    labels = [r["case"] for r in rows]
    x = np.arange(len(labels))
    max_dev_mm = np.asarray([to_float(r.get("cmd_max_dev_m", "nan")) * 1000.0 for r in rows], dtype=float)
    end_err_mm = np.asarray([to_float(r.get("cmd_end_err_m", "nan")) * 1000.0 for r in rows], dtype=float)
    v_cv = np.asarray([to_float(r.get("cmd_v_cv_mid", "nan")) for r in rows], dtype=float)
    j_p95 = np.asarray([to_float(r.get("cmd_j_p95", "nan")) for r in rows], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    data = [
        (max_dev_mm, "cmd_max_dev [mm]"),
        (end_err_mm, "cmd_end_err [mm]"),
        (v_cv, "cmd_v_cv_mid"),
        (j_p95, "cmd_j_p95 [rad/s^3]"),
    ]
    for ax, (vals, title) in zip(axes.flat, data):
        ax.bar(x, vals, color="#4c72b0")
        ax.set_title(title)
        ax.set_xticks(x, labels, rotation=35, ha="right")
        ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle("Case102 Supplement Metrics")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_speed_grid(rows: list[dict[str, str]], out: Path) -> None:
    n = len(rows)
    cols = 2
    r = int(np.ceil(n / cols))
    fig, axes = plt.subplots(r, cols, figsize=(14, 2.8 * r), constrained_layout=True)
    axes = np.asarray(axes).reshape(-1)
    for i, row in enumerate(rows):
        ax = axes[i]
        trace_path = Path(row["actual_csv"])
        t, xyz, v_lin = load_trace(trace_path)
        v_fk = deriv_speed(t, xyz)
        ax.plot(t, v_fk, color="#1f77b4", linewidth=1.2, label="|d(tcp)/dt|")
        if np.isfinite(v_lin).any():
            ax.plot(t, v_lin, color="#ff7f0e", linewidth=1.0, alpha=0.9, label="tcp_v_lin")
        ax.set_title(row["case"])
        ax.set_xlabel("t [s]")
        ax.set_ylabel("speed [m/s]")
        ax.grid(True, alpha=0.25)
        if i == 0:
            ax.legend(loc="upper right", fontsize=8)
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle("TCP Speed Profiles")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_offaxis_grid(rows: list[dict[str, str]], out: Path) -> None:
    n = len(rows)
    cols = 2
    r = int(np.ceil(n / cols))
    fig, axes = plt.subplots(r, cols, figsize=(14, 2.8 * r), constrained_layout=True)
    axes = np.asarray(axes).reshape(-1)
    for i, row in enumerate(rows):
        ax = axes[i]
        trace_path = Path(row["actual_csv"])
        t, xyz, _ = load_trace(trace_path)
        off = offaxis_error(xyz) * 1000.0
        ax.plot(t, off, color="#d62728", linewidth=1.2)
        ax.set_title(row["case"])
        ax.set_xlabel("t [s]")
        ax.set_ylabel("off-axis [mm]")
        ax.grid(True, alpha=0.25)
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle("TCP Off-axis Error (w.r.t start-end line)")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_3d_overlay(rows: list[dict[str, str]], out: Path) -> None:
    fig = plt.figure(figsize=(9, 7), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    for row in rows:
        trace_path = Path(row["actual_csv"])
        _, xyz, _ = load_trace(trace_path)
        ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], linewidth=1.2, label=row["case"])
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title("TCP 3D Overlay (all cases)")
    ax.legend(loc="best", fontsize=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate supplemental case102 validation dashboard plots.")
    ap.add_argument("--summary-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    summary_csv = Path(args.summary_csv)
    out_dir = Path(args.out_dir)
    rows = read_summary(summary_csv)
    if not rows:
        raise SystemExit(f"empty summary: {summary_csv}")

    plot_summary_bars(rows, out_dir / "case102_metrics_dashboard.png")
    plot_speed_grid(rows, out_dir / "case102_tcp_speed_grid.png")
    plot_offaxis_grid(rows, out_dir / "case102_tcp_offaxis_grid.png")
    plot_3d_overlay(rows, out_dir / "case102_tcp_3d_overlay.png")

    manifest = out_dir / "manifest.txt"
    files = [
        "case102_metrics_dashboard.png",
        "case102_tcp_speed_grid.png",
        "case102_tcp_offaxis_grid.png",
        "case102_tcp_3d_overlay.png",
    ]
    with manifest.open("w") as f:
        for name in files:
            f.write(f"{(out_dir / name).resolve()}\n")
    print(manifest.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
