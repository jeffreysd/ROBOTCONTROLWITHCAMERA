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


def collect_tests(input_dir: Path):
    tests = {}
    for path in sorted(input_dir.glob("*__*_Audit_*.csv")):
        stem = path.stem
        if stem.endswith("_buckets"):
            test_name = stem.split("__", 1)[1][:-len("_buckets")]
            tests.setdefault(test_name, {})["buckets"] = path
        elif stem.endswith("_worst"):
            test_name = stem.split("__", 1)[1][:-len("_worst")]
            tests.setdefault(test_name, {})["worst"] = path
    return tests


def plot_bucket_bars(test_name: str, rows: list[dict], out_path: Path):
    if not rows:
        return

    bucket_names = [row["bucket_name"] for row in rows]
    p99_ddq = np.asarray([to_float(row, "p99_abs_ddq") for row in rows], dtype=float)
    p99_jerk = np.asarray([to_float(row, "p99_abs_jerk_proxy") for row in rows], dtype=float)
    p99_peak = np.asarray([to_float(row, "p99_ddq_peak_density") for row in rows], dtype=float)
    p99_flip = np.asarray([to_float(row, "p99_jerk_flip_density") for row in rows], dtype=float)
    fail = np.asarray([to_float(row, "fail") for row in rows], dtype=float)

    y = np.arange(len(bucket_names))
    fig, axes = plt.subplots(1, 2, figsize=(16, max(4.5, 1.2 * len(bucket_names))), constrained_layout=True)

    ax = axes[0]
    h = 0.18
    ax.barh(y - 1.5 * h, p99_ddq, height=h, color="#c44e52", label="p99 abs ddq")
    ax.barh(y - 0.5 * h, p99_jerk, height=h, color="#8172b2", label="p99 jerk proxy")
    ax.barh(y + 0.5 * h, p99_peak, height=h, color="#dd8452", label="p99 ddq peak density")
    ax.barh(y + 1.5 * h, p99_flip, height=h, color="#55a868", label="p99 jerk flip density")
    ax.set_yticks(y)
    ax.set_yticklabels(bucket_names, fontsize=9)
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.25)
    ax.set_title(f"{test_name} | Bucket Smoothness")
    ax.legend(frameon=True, fontsize=9)

    ax = axes[1]
    ax.barh(y, fail, color="#e15759", label="fail count")
    ax.set_yticks(y)
    ax.set_yticklabels(bucket_names, fontsize=9)
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.25)
    ax.set_title(f"{test_name} | Bucket Failures")
    ax.legend(frameon=True, fontsize=9)

    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_worst_scatter(test_name: str, rows: list[dict], out_path: Path):
    if not rows:
        return

    severity = np.asarray([to_float(row, "severity") for row in rows], dtype=float)
    peak = np.asarray([to_float(row, "ddq_peak_density") for row in rows], dtype=float)
    flip = np.asarray([to_float(row, "jerk_sign_flip_density") for row in rows], dtype=float)
    ddq = np.asarray([to_float(row, "max_abs_ddq") for row in rows], dtype=float)
    span = np.asarray([to_float(row, "motion_span") for row in rows], dtype=float)
    labels = [f'#{row["sample_idx"]} {row["bucket_name"]}' for row in rows]

    order = np.argsort(severity)[::-1]
    severity = severity[order]
    peak = peak[order]
    flip = flip[order]
    ddq = ddq[order]
    span = span[order]
    labels = [labels[i] for i in order]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)

    ax = axes[0]
    sc = ax.scatter(peak, flip, s=40 + 25 * np.clip(ddq, 0, None), c=severity, cmap="magma", alpha=0.9)
    ax.set_xlabel("ddq peak density")
    ax.set_ylabel("jerk flip density")
    ax.set_title(f"{test_name} | Worst Samples Density Map")
    ax.grid(True, alpha=0.25)
    for i in range(min(6, len(labels))):
        ax.annotate(labels[i], (peak[i], flip[i]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    fig.colorbar(sc, ax=ax, label="severity")

    ax = axes[1]
    x = np.arange(len(labels))
    ax.bar(x, severity, color="#4c72b0", alpha=0.85, label="severity")
    ax.plot(x, ddq, color="#c44e52", marker="o", linewidth=1.4, label="max abs ddq")
    ax.plot(x, span, color="#55a868", marker="s", linewidth=1.2, label="motion span")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=50, ha="right", fontsize=8)
    ax.set_title(f"{test_name} | Worst Sample Ranking")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=True, fontsize=9)

    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot global audit bucket and worst-sample CSVs.")
    parser.add_argument("--input-dir", default="runtime_records/test_outputs")
    parser.add_argument("--out-dir", default="runtime_records/test_outputs/simdiag_global_audit_plots")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tests = collect_tests(input_dir)
    if not tests:
        raise SystemExit(f"No global audit detail CSVs found in {input_dir}")

    generated = []
    for test_name, paths in sorted(tests.items()):
        if "buckets" in paths:
            bucket_rows = load_rows(paths["buckets"])
            out_path = out_dir / f"{test_name}__buckets.png"
            plot_bucket_bars(test_name, bucket_rows, out_path)
            generated.append(out_path)
        if "worst" in paths:
            worst_rows = load_rows(paths["worst"])
            out_path = out_dir / f"{test_name}__worst.png"
            plot_worst_scatter(test_name, worst_rows, out_path)
            generated.append(out_path)

    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
