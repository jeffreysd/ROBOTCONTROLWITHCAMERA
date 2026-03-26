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


def load_trace_csv(path: Path):
    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [[float(cell) for cell in row] for row in reader]

    data = np.asarray(rows, dtype=float)
    columns = {name: data[:, idx] for idx, name in enumerate(header)}
    return columns


def collect_tests(trace_dir: Path):
    tests = {}
    for path in sorted(trace_dir.glob("*.csv")):
        stem = path.stem
        if "__" not in stem:
            continue
        parts = stem.split("__")
        if len(parts) < 3:
            continue
        case_name = parts[0]
        backend = parts[-1]
        test_name = "__".join(parts[1:-1])
        tests.setdefault((case_name, test_name), {})[backend] = path
    return tests


def plot_quantity(case_name: str, test_name: str, traces: dict, quantity_prefix: str, out_path: Path):
    fig, axes = plt.subplots(3, 2, figsize=(14, 11), sharex=True, constrained_layout=True)
    axes = axes.flatten()

    colors = {"quintic": "#1f77b4", "ruckig": "#d62728"}
    linestyles = {"quintic": "-", "ruckig": "--"}

    for joint_idx in range(6):
        ax = axes[joint_idx]
        for backend, path in sorted(traces.items()):
            columns = load_trace_csv(path)
            t = columns["t"]
            y = columns[f"{quantity_prefix}{joint_idx}"]
            ax.plot(
                t,
                y,
                label=backend,
                color=colors.get(backend, None),
                linestyle=linestyles.get(backend, "-"),
                linewidth=1.5,
            )
        ax.set_title(f"Joint {joint_idx + 1}")
        ax.grid(True, alpha=0.3)
        if joint_idx >= 4:
            ax.set_xlabel("Time [s]")

    ylabel = {
        "q_model": "Position [rad]",
        "dq_model": "Velocity [rad/s]",
        "ddq_model": "Acceleration [rad/s^2]",
    }[quantity_prefix]
    for row_start in (0, 2, 4):
        axes[row_start].set_ylabel(ylabel)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", frameon=True)

    fig.suptitle(f"{case_name} | {test_name} | {quantity_prefix}", fontsize=14)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot SimDiag trajectory trace CSVs.")
    parser.add_argument("--trace-dir", default="runtime_records/test_outputs/simdiag_traces")
    parser.add_argument("--out-dir", default="runtime_records/test_outputs/simdiag_plots")
    args = parser.parse_args()

    trace_dir = Path(args.trace_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tests = collect_tests(trace_dir)
    if not tests:
        raise SystemExit(f"No trace CSVs found in {trace_dir}")

    generated = []
    for (case_name, test_name), traces in sorted(tests.items()):
        safe_stem = f"{case_name}__{test_name}"
        for quantity_prefix in ("q_model", "dq_model", "ddq_model"):
            out_path = out_dir / f"{safe_stem}__{quantity_prefix}.png"
            plot_quantity(case_name, test_name, traces, quantity_prefix, out_path)
            generated.append(out_path)

    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
