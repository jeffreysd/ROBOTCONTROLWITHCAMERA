#!/usr/bin/env python3

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_robot")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_rows(path: Path):
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def to_float(row, key, default=0.0):
    value = row.get(key, "")
    if value in ("", None):
        return default
    try:
        return float(value)
    except ValueError:
        return default


def collect_distance_labels(rows):
    dist_map = {}
    for row in rows:
        label = row.get("distance_label", "")
        if not label:
            continue
        dist_map[label] = to_float(row, "distance_m", np.nan)
    if not dist_map:
        return ["10cm", "100cm", "200cm"]
    return sorted(
        dist_map.keys(),
        key=lambda label: (
            np.inf if not np.isfinite(dist_map[label]) else dist_map[label],
            label,
        ),
    )


def collect_matrix(rows, metric, distances):
    motions = ["PTP", "MoveJ", "MoveL"]
    mat = np.full((len(motions), len(distances)), np.nan, dtype=float)
    for i, motion in enumerate(motions):
        for j, dist in enumerate(distances):
            for row in rows:
                if row.get("motion_type") == motion and row.get("distance_label") == dist:
                    mat[i, j] = to_float(row, metric, np.nan)
                    break
    return motions, distances, mat


def plot_grouped(rows, metrics, titles, ylabels, out_path):
    distances = collect_distance_labels(rows)
    motions, _, _ = collect_matrix(rows, metrics[0], distances)
    x = np.arange(len(distances))
    width = 0.22
    colors = ["#4c72b0", "#dd8452", "#55a868"]

    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5), constrained_layout=True)
    if len(metrics) == 1:
        axes = [axes]

    for ax, metric, title, ylabel in zip(axes, metrics, titles, ylabels):
        _, _, mat = collect_matrix(rows, metric, distances)
        for i, motion in enumerate(motions):
            ax.bar(x + (i - 1) * width, mat[i], width=width, label=motion, color=colors[i], alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(distances)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.25)
    axes[0].legend(frameon=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot random-direction benchmark summary.")
    parser.add_argument("summary_csv")
    parser.add_argument("--out-dir", default="runtime_records/test_outputs/simdiag_randdir_plots")
    args = parser.parse_args()

    rows = load_rows(Path(args.summary_csv))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_grouped(
        rows,
        ["pass", "mean_total_time_s", "p95_total_time_s"],
        ["Pass Count", "Mean Trajectory Time", "P95 Trajectory Time"],
        ["count", "s", "s"],
        out_dir / "randdir_pass_and_time.png",
    )
    plot_grouped(
        rows,
        ["p99_abs_dq", "p99_abs_ddq", "p99_abs_jerk_proxy"],
        ["P99 Joint Speed", "P99 Joint Acceleration", "P99 Jerk Proxy"],
        ["rad/s", "rad/s^2", "arb."],
        out_dir / "randdir_joint_dynamics.png",
    )
    plot_grouped(
        rows,
        ["p99_ddq_peak_density", "p99_jerk_flip_density", "p99_critical_joint_reverse_density"],
        ["P99 ddq Peak Density", "P99 Jerk Flip Density", "P99 Critical Joint Reverse Density"],
        ["1/s", "1/s", "1/s"],
        out_dir / "randdir_trajectory_quality.png",
    )
    plot_grouped(
        rows,
        ["p99_tcp_v_lin_cv_mid", "p05_tcp_v_lin_plateau_ratio_mid"],
        ["P99 TCP Linear Speed CV", "P05 TCP Plateau Ratio"],
        ["ratio", "ratio"],
        out_dir / "randdir_tcp_quality.png",
    )

    for path in sorted(out_dir.glob("*.png")):
        print(path)


if __name__ == "__main__":
    main()
