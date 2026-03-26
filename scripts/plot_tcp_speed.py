#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def load_trace(csv_path: Path):
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    t = [float(r["t"]) for r in rows]
    v_lin = [float(r["tcp_v_lin"]) for r in rows]
    v_rot = [float(r["tcp_v_rot"]) for r in rows]
    return t, v_lin, v_rot


def plot_speed(csv_path: Path, out_path: Path):
    t, v_lin, v_rot = load_trace(csv_path)
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax[0].plot(t, v_lin, color="C3", linewidth=1.5)
    ax[0].set_ylabel("TCP linear speed (m/s)")
    ax[0].grid(True, alpha=0.25)
    ax[1].plot(t, v_rot, color="C0", linewidth=1.5)
    ax[1].set_ylabel("TCP angular speed (rad/s)")
    ax[1].set_xlabel("t (s)")
    ax[1].grid(True, alpha=0.25)
    fig.suptitle(csv_path.stem.replace("__", " | "))
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("inputs", nargs="+")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    for p in args.inputs:
        csv_path = Path(p)
        out_path = out_dir / f"{csv_path.stem}__tcp_speed.png"
        plot_speed(csv_path, out_path)
        print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
