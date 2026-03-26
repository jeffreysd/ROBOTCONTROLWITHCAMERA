#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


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


def stack_series(columns: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    names = [f"{prefix}{i}" for i in range(6)]
    return np.vstack([columns[name] for name in names])


def numeric_gradient(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    if y.ndim == 1:
        return np.gradient(y, t, edge_order=1)
    return np.vstack([np.gradient(row, t, edge_order=1) for row in y])


def plot_joint_family(t: np.ndarray,
                      meas: np.ndarray,
                      ref: np.ndarray,
                      ylabel: str,
                      title: str,
                      out_path: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(15, 10), sharex=True, constrained_layout=True)
    axes = axes.flatten()
    for i in range(6):
        ax = axes[i]
        ax.plot(t, meas[i], label="meas", color="#1f77b4", linewidth=1.4)
        ax.plot(t, ref[i], label="ref", color="#d62728", linewidth=1.2, alpha=0.9)
        ax.set_title(f"J{i + 1}")
        ax.grid(True, alpha=0.25)
        if i >= 4:
            ax.set_xlabel("t [s]")
    axes[0].set_ylabel(ylabel)
    axes[2].set_ylabel(ylabel)
    axes[4].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=True)
    fig.suptitle(title)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_composite(t: np.ndarray,
                   q_meas: np.ndarray,
                   q_ref: np.ndarray,
                   dq_meas: np.ndarray,
                   dq_ref: np.ndarray,
                   out_path: Path,
                   title: str) -> None:
    q0 = q_meas[:, 0]
    comp_pos_meas = np.linalg.norm(q_meas - q0[:, None], axis=0)
    comp_pos_ref = np.linalg.norm(q_ref - q0[:, None], axis=0)
    comp_vel_meas = np.linalg.norm(dq_meas, axis=0)
    comp_vel_ref = np.linalg.norm(dq_ref, axis=0)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, constrained_layout=True)
    axes[0].plot(t, comp_pos_meas, label="meas", color="#1f77b4", linewidth=1.5)
    axes[0].plot(t, comp_pos_ref, label="ref", color="#d62728", linewidth=1.3, alpha=0.9)
    axes[0].set_ylabel("composite position [rad]")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="upper left")

    axes[1].plot(t, comp_vel_meas, label="meas", color="#1f77b4", linewidth=1.5)
    axes[1].plot(t, comp_vel_ref, label="ref", color="#d62728", linewidth=1.3, alpha=0.9)
    axes[1].set_ylabel("composite speed [rad/s]")
    axes[1].set_xlabel("t [s]")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="upper left")
    fig.suptitle(title)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot RT trajectory q/dq/ddq/composite curves.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("csv_path")
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    out_dir = Path(args.out_dir)
    cols = load_csv(csv_path)

    t = cols["t"] - cols["t"][0]
    q_meas = stack_series(cols, "q_meas")
    q_ref = stack_series(cols, "q_send")
    dq_meas = stack_series(cols, "dq_meas")
    dq_ref = stack_series(cols, "dq_out")
    ddq_meas = numeric_gradient(dq_meas, t)
    ddq_ref = numeric_gradient(dq_ref, t)

    stem = csv_path.stem
    plot_joint_family(t, q_meas, q_ref, "q [rad]", f"{stem} | Position", out_dir / f"{stem}__q.png")
    plot_joint_family(t, dq_meas, dq_ref, "dq [rad/s]", f"{stem} | Velocity", out_dir / f"{stem}__dq.png")
    plot_joint_family(t, ddq_meas, ddq_ref, "ddq [rad/s^2]", f"{stem} | Acceleration", out_dir / f"{stem}__ddq.png")
    plot_composite(t, q_meas, q_ref, dq_meas, dq_ref, out_dir / f"{stem}__composite.png", f"{stem} | Composite")

    for suffix in ("q", "dq", "ddq", "composite"):
        print(out_dir / f"{stem}__{suffix}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
