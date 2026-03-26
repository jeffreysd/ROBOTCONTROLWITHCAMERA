#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_trace(csv_path: Path) -> dict[str, list[float]]:
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        required = ["t"]
        required += [f"q{i}" for i in range(6)]
        required += [f"dq{i}" for i in range(6)]
        required += [f"ddq{i}" for i in range(6)]
        required += [f"jerk{i}" for i in range(6)]
        missing = [name for name in required if name not in cols]
        if missing:
            raise ValueError(f"{csv_path} missing columns: {missing}")

        out = {name: [] for name in required}
        for row in reader:
            for name in required:
                out[name].append(float(row[name]))
    return out


def load_boundaries(csv_path: Path) -> list[float]:
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        out: list[float] = []
        for row in reader:
            out.append(float(row["start_t"]))
            out.append(float(row["end_t"]))
    out = sorted(set(out))
    return out


def add_boundaries(ax: plt.Axes, boundaries: list[float]) -> None:
    for t in boundaries[1:-1]:
        ax.axvline(t, color="#888888", linewidth=0.8, alpha=0.30)


def plot_bundle(trace_csv: Path, segments_csv: Path, out_path: Path, title: str) -> None:
    data = load_trace(trace_csv)
    boundaries = load_boundaries(segments_csv)
    t = data["t"]
    metrics = [
        ("q", "q (rad)"),
        ("dq", "dq (rad/s)"),
        ("ddq", "ddq (rad/s^2)"),
        ("jerk", "jerk (rad/s^3)"),
    ]

    fig, axes = plt.subplots(6, 4, figsize=(20, 18), sharex="col", constrained_layout=True)
    color_map = {
        "q": "#1f77b4",
        "dq": "#2ca02c",
        "ddq": "#ff7f0e",
        "jerk": "#d62728",
    }

    for joint in range(6):
        for col, (metric, ylabel) in enumerate(metrics):
            ax = axes[joint][col]
            ax.plot(t, data[f"{metric}{joint}"], color=color_map[metric], linewidth=1.2)
            add_boundaries(ax, boundaries)
            if joint == 0:
                ax.set_title(metric)
            if col == 0:
                ax.set_ylabel(f"J{joint + 1}\n{ylabel}")
            else:
                ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.22)
            if joint == 5:
                ax.set_xlabel("t (s)")

    fig.suptitle(title)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot per-sample q/dq/ddq/jerk bundles with segment boundaries.")
    parser.add_argument("--trace", required=True)
    parser.add_argument("--segments", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", required=True)
    args = parser.parse_args()

    plot_bundle(Path(args.trace), Path(args.segments), Path(args.out), args.title)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
