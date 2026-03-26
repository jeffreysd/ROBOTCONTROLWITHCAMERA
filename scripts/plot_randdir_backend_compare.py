#!/usr/bin/env python3
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_summary(path: Path) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows[row["motion_type"]] = {k: _to_float(v) for k, v in row.items() if k not in ("motion_type", "distance_label")}
    return rows


def _to_float(value: str) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: plot_randdir_backend_compare.py <septic_summary.csv> <ruckig_summary.csv> <out_dir>")
        return 1

    septic_path = Path(sys.argv[1])
    ruckig_path = Path(sys.argv[2])
    out_dir = Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)

    septic = load_summary(septic_path)
    ruckig = load_summary(ruckig_path)
    motions = [m for m in ("PTP", "MoveJ", "MoveL") if m in septic and m in ruckig]

    metrics = [
        ("mean_total_time_s", "Mean Time (s)"),
        ("p99_total_time_s", "P99 Time (s)"),
        ("p99_abs_ddq", "P99 |ddq|"),
        ("p99_abs_jerk_proxy", "P99 |jerk proxy|"),
        ("p99_ddq_peak_density", "P99 ddq Peak Density"),
        ("p99_jerk_flip_density", "P99 jerk Flip Density"),
        ("p99_tcp_v_lin_cv_mid", "P99 TCP v CV(mid)"),
        ("p05_tcp_v_lin_plateau_ratio_mid", "P05 TCP Plateau Ratio(mid)"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes = axes.ravel()
    x = np.arange(len(motions))
    width = 0.36

    for ax, (metric, title) in zip(axes, metrics):
        septic_vals = [septic[m].get(metric, np.nan) for m in motions]
        ruckig_vals = [ruckig[m].get(metric, np.nan) for m in motions]
        ax.bar(x - width / 2, septic_vals, width, label="Septic", color="#5b8ff9")
        ax.bar(x + width / 2, ruckig_vals, width, label="Ruckig", color="#f08c2e")
        ax.set_title(title)
        ax.set_xticks(x, motions)
        ax.grid(axis="y", alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle("Random Direction Benchmark: Septic vs Ruckig (10cm)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "randdir_backend_compare.png", dpi=160)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
