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


def load_csv(path: Path):
    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [[float(cell) for cell in row] for row in reader]
    data = np.asarray(rows, dtype=float)
    return {name: data[:, idx] for idx, name in enumerate(header)}


def plot_position_family(name: str, columns: dict, out_path: Path):
    fig, axes = plt.subplots(3, 2, figsize=(15, 10), sharex=True, constrained_layout=True)
    axes = axes.flatten()

    for i in range(6):
        ax = axes[i]
        t = columns["t"]
        ax.plot(t, columns[f"q_meas{i}"], label="q_meas", color="#1f77b4", linewidth=1.6)
        ax.plot(t, columns[f"q_plan{i}"], label="q_plan", color="#ff7f0e", linewidth=1.2, alpha=0.95)
        ax.plot(t, columns[f"q_send{i}"], label="q_send", color="#2ca02c", linewidth=1.4, alpha=0.95)
        ax.set_title(f"Joint {i + 1}")
        ax.grid(True, alpha=0.3)
        if i >= 4:
            ax.set_xlabel("Time [s]")
    axes[0].set_ylabel("Position [rad]")
    axes[2].set_ylabel("Position [rad]")
    axes[4].set_ylabel("Position [rad]")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=True)
    fig.suptitle(f"{name} | Position Tracking", fontsize=14)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_vaj_family(name: str, columns: dict, out_path: Path):
    fig, axes = plt.subplots(3, 2, figsize=(15, 10), sharex=True, constrained_layout=True)
    axes = axes.flatten()

    for i in range(6):
        ax = axes[i]
        t = columns["t"]
        ax.plot(t, columns[f"dq_out{i}"], label="dq_out", color="#1f77b4", linewidth=1.4)
        ax.plot(t, columns[f"ddq_out{i}"], label="ddq_out", color="#d62728", linewidth=1.2)
        ax.plot(t, columns[f"jerk_out{i}"], label="jerk_out", color="#9467bd", linewidth=1.0, alpha=0.9)
        ax.set_title(f"Joint {i + 1}")
        ax.grid(True, alpha=0.3)
        if i >= 4:
            ax.set_xlabel("Time [s]")
    axes[0].set_ylabel("VAJ")
    axes[2].set_ylabel("VAJ")
    axes[4].set_ylabel("VAJ")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=True)
    fig.suptitle(f"{name} | Output VAJ", fontsize=14)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot RT replay CSV files.")
    parser.add_argument("--trace-dir", default="runtime_records/test_outputs/simdiag_rt_replay")
    parser.add_argument("--out-dir", default="runtime_records/test_outputs/simdiag_rt_replay_plots")
    args = parser.parse_args()

    trace_dir = Path(args.trace_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_paths = sorted(trace_dir.glob("*.csv"))
    if not csv_paths:
        raise SystemExit(f"No RT replay CSVs found in {trace_dir}")

    generated = []
    for csv_path in csv_paths:
        columns = load_csv(csv_path)
        stem = csv_path.stem
        pos_path = out_dir / f"{stem}__position.png"
        vaj_path = out_dir / f"{stem}__vaj.png"
        plot_position_family(stem, columns, pos_path)
        plot_vaj_family(stem, columns, vaj_path)
        generated.extend([pos_path, vaj_path])

    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
