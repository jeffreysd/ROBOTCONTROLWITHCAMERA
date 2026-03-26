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
        required = ["t"] + [f"dq{i}" for i in range(6)] + [f"ddq{i}" for i in range(6)] + [f"jerk{i}" for i in range(6)]
        missing = [name for name in required if name not in cols]
        if missing:
            raise ValueError(f"{csv_path} missing columns: {missing}")

        out = {name: [] for name in required}
        for row in reader:
            for name in required:
                out[name].append(float(row[name]))
    return out


def plot_metric(best: dict[str, list[float]],
                worst: dict[str, list[float]],
                metric: str,
                ylabel: str,
                title: str,
                out_path: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(15, 10), sharex=True, constrained_layout=True)
    axes = axes.flatten()

    for joint in range(6):
        ax = axes[joint]
        ax.plot(best["t"], best[f"{metric}{joint}"], color="#1f77b4", linewidth=1.6, label="Best")
        ax.plot(worst["t"], worst[f"{metric}{joint}"], color="#d62728", linewidth=1.4, linestyle="--", label="Worst")
        ax.set_title(f"J{joint + 1}")
        ax.grid(True, alpha=0.25)
        if joint >= 4:
            ax.set_xlabel("t (s)")
        if joint % 2 == 0:
            ax.set_ylabel(ylabel)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", frameon=True)
    fig.suptitle(title)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot MoveL best/worst comparison for dq/ddq/jerk.")
    parser.add_argument("--best-trace", required=True)
    parser.add_argument("--worst-trace", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tag", default="movel_best_worst")
    args = parser.parse_args()

    best = load_trace(Path(args.best_trace))
    worst = load_trace(Path(args.worst_trace))
    out_dir = Path(args.out_dir)

    plot_metric(best, worst, "dq", "dq (rad/s)", f"{args.tag} | Joint Velocity", out_dir / f"{args.tag}__dq_compare.png")
    plot_metric(best, worst, "ddq", "ddq (rad/s^2)", f"{args.tag} | Joint Acceleration", out_dir / f"{args.tag}__ddq_compare.png")
    plot_metric(best, worst, "jerk", "jerk (rad/s^3)", f"{args.tag} | Joint Jerk", out_dir / f"{args.tag}__jerk_compare.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
