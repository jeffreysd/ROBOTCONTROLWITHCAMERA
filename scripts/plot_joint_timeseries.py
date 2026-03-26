#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def find_series_columns(fieldnames: list[str], prefixes: list[str]) -> list[str]:
    for prefix in prefixes:
        cols = [name for name in fieldnames if name.startswith(prefix)]
        if cols:
            return sorted(cols, key=lambda name: int("".join(ch for ch in name if ch.isdigit()) or "0"))
    return []


def load_trace(csv_path: Path) -> tuple[list[float], dict[str, list[list[float]]]]:
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        t_col = "t"
        q_cols = find_series_columns(fieldnames, ["q_model", "q"])
        dq_cols = find_series_columns(fieldnames, ["dq_model", "dq"])
        ddq_cols = find_series_columns(fieldnames, ["ddq_model", "ddq"])
        if not q_cols or not dq_cols or not ddq_cols or t_col not in fieldnames:
            raise ValueError(f"unsupported trace schema: {csv_path}")

        t: list[float] = []
        series = {"q": [[] for _ in q_cols], "dq": [[] for _ in dq_cols], "ddq": [[] for _ in ddq_cols]}
        for row in reader:
            t.append(float(row[t_col]))
            for i, col in enumerate(q_cols):
                series["q"][i].append(float(row[col]))
            for i, col in enumerate(dq_cols):
                series["dq"][i].append(float(row[col]))
            for i, col in enumerate(ddq_cols):
                series["ddq"][i].append(float(row[col]))
    return t, series


def plot_trace(csv_path: Path, out_path: Path, title: str) -> None:
    t, series = load_trace(csv_path)
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    colors = [f"C{i}" for i in range(10)]
    labels = [f"J{i + 1}" for i in range(len(series["q"]))]
    specs = [("q", "q (rad)"), ("dq", "dq (rad/s)"), ("ddq", "ddq (rad/s^2)")]

    for ax, (key, ylabel) in zip(axes, specs):
        for i, values in enumerate(series[key]):
            ax.plot(t, values, linewidth=1.2, color=colors[i % len(colors)], label=labels[i])
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
    axes[0].legend(ncol=min(6, len(labels)), loc="upper right")
    axes[-1].set_xlabel("t (s)")
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot q/dq/ddq time series for joint traces.")
    parser.add_argument("--out-dir", required=True, help="Output directory for PNG files.")
    parser.add_argument("inputs", nargs="+", help="CSV trace paths.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    for csv_name in args.inputs:
        csv_path = Path(csv_name)
        title = csv_path.stem.replace("__", " | ")
        out_path = out_dir / f"{csv_path.stem}.png"
        plot_trace(csv_path, out_path, title)
        print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
