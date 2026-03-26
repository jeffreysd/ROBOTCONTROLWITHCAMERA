#!/usr/bin/env python3
import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RE_CASE101_Q = re.compile(r"\[main:case 101\] The Robot Joints Angle Are:=\s*(.*)")
RE_ENQUEUE = re.compile(
    r"\[case101\] Enqueue_Joint_PTP ok=(?P<ok>\d+)\s+preplanned=(?P<preplanned>\d+)\s+"
    r"segmented=(?P<segmented>\d+)\s+plan_total_s=(?P<plan>[0-9eE+\-.]+)\s+"
    r"reason=(?P<reason>.*?)\s+q_target=(?P<target>.*)$"
)
RE_CSV = re.compile(r"\[rtlog\] CSV saved: (?P<csv>\S+) \(rows=(?P<rows>\d+), raw=(?P<raw>\d+)\)")


@dataclass
class Event:
    idx: int
    line_no: int
    q_start: np.ndarray
    q_target: np.ndarray
    ok: int
    preplanned: int
    segmented: int
    plan_total_s: float
    reason: str
    csv_name: Optional[str] = None
    csv_rows: int = 0
    csv_raw: int = 0


def parse_vec6(text: str) -> Optional[np.ndarray]:
    vals = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    if len(vals) < 6:
        return None
    arr = np.array([float(v) for v in vals[:6]], dtype=float)
    if not np.all(np.isfinite(arr)):
        return None
    return arr


def parse_log_events(log_path: Path) -> List[Event]:
    last_q = None
    pending: List[Event] = []
    events: List[Event] = []

    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for ln, line in enumerate(f, 1):
            line = line.rstrip("\n")

            m_q = RE_CASE101_Q.search(line)
            if m_q:
                q = parse_vec6(m_q.group(1))
                if q is not None:
                    last_q = q
                continue

            m_e = RE_ENQUEUE.search(line)
            if m_e:
                q_tgt = parse_vec6(m_e.group("target"))
                if q_tgt is None or last_q is None:
                    continue
                ev = Event(
                    idx=len(events),
                    line_no=ln,
                    q_start=last_q.copy(),
                    q_target=q_tgt,
                    ok=int(m_e.group("ok")),
                    preplanned=int(m_e.group("preplanned")),
                    segmented=int(m_e.group("segmented")),
                    plan_total_s=float(m_e.group("plan")),
                    reason=m_e.group("reason").strip(),
                )
                pending.append(ev)
                events.append(ev)
                continue

            m_c = RE_CSV.search(line)
            if m_c and pending:
                ev = pending.pop(0)
                ev.csv_name = m_c.group("csv")
                ev.csv_rows = int(m_c.group("rows"))
                ev.csv_raw = int(m_c.group("raw"))

    return events


def load_csv_columns(csv_path: Path) -> Optional[Dict[str, np.ndarray]]:
    try:
        with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    except Exception:
        return None
    if not rows:
        return None

    cols: Dict[str, List[float]] = {}
    for k in rows[0].keys():
        cols[k] = []

    for r in rows:
        for k, v in r.items():
            try:
                cols[k].append(float(v))
            except Exception:
                cols[k].append(float("nan"))

    out = {k: np.asarray(v, dtype=float) for k, v in cols.items()}
    return out


def finite_max_abs(x: np.ndarray) -> float:
    if x.size == 0:
        return float("nan")
    m = np.isfinite(x)
    if not np.any(m):
        return float("nan")
    return float(np.max(np.abs(x[m])))


def safe_gradient(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    if y.size < 2 or t.size < 2:
        return np.zeros_like(y)
    return np.gradient(y, t, edge_order=1)


def evaluate_event(ev: Event, root: Path) -> Optional[Dict[str, float]]:
    if not ev.csv_name:
        return None
    csv_path = root / ev.csv_name
    if not csv_path.exists():
        return None
    data = load_csv_columns(csv_path)
    if data is None:
        return None

    required = [f"q_cmd{i}" for i in range(6)]
    if not all(k in data for k in required):
        return None

    t = data.get("t", None)
    if t is None:
        return None
    m = np.isfinite(t)
    if np.sum(m) < 2:
        return None

    # keep only finite-time samples
    idx = np.where(m)[0]
    lo, hi = int(idx[0]), int(idx[-1]) + 1
    t = t[lo:hi]
    q_cmd = np.vstack([data[f"q_cmd{i}"][lo:hi] for i in range(6)]).T

    if q_cmd.shape[0] < 2:
        return None

    q0 = q_cmd[0, :]
    q1 = q_cmd[-1, :]
    cmd_delta = q1 - q0
    goal_delta = ev.q_target - ev.q_start

    goal_norm = float(np.linalg.norm(goal_delta))
    goal_inf = float(np.max(np.abs(goal_delta)))

    if goal_norm > 1e-9:
        progress_proj = float(np.dot(cmd_delta, goal_delta) / (goal_norm * goal_norm))
    else:
        progress_proj = 1.0

    dom = int(np.argmax(np.abs(goal_delta))) if goal_inf > 1e-12 else 0
    denom_dom = max(abs(goal_delta[dom]), 1e-12)
    progress_dom = float(cmd_delta[dom] / denom_dom)

    goal_err_inf_cmd = float(np.max(np.abs(ev.q_target - q1)))
    duration_s = float(t[-1] - t[0])
    duration_ratio = duration_s / ev.plan_total_s if ev.plan_total_s > 1e-9 else float("nan")

    q_dom = q_cmd[:, dom]
    dq_dom = safe_gradient(q_dom, t)
    ddq_dom = safe_gradient(dq_dom, t)
    jerk_dom = safe_gradient(ddq_dom, t)

    vel_thresh = 0.01
    sig = np.sign(dq_dom)
    sig[np.abs(dq_dom) < vel_thresh] = 0
    nz = sig[sig != 0]
    if nz.size > 1:
        flip_count = int(np.sum(nz[1:] * nz[:-1] < 0))
    else:
        flip_count = 0

    tv = float(np.sum(np.abs(np.diff(q_dom))))
    net = float(abs(q_dom[-1] - q_dom[0]))
    tv_ratio = tv / max(net, 1e-12)

    jerk_rms = float(np.sqrt(np.nanmean(np.square(jerk_dom)))) if jerk_dom.size else 0.0
    dq_peak = finite_max_abs(dq_dom)

    motion_active = data.get("motion_active", np.full_like(t, np.nan))
    active_fraction = float(np.nanmean(motion_active > 0.5)) if motion_active.size == t.size else float("nan")

    # Benchmark-like pass criteria (solver quality + task completion)
    pass_progress = progress_proj >= 0.90
    pass_goal_err = goal_err_inf_cmd <= 0.05
    pass_osc = tv_ratio <= 1.25 and flip_count <= 2
    pass_quality = pass_progress and pass_goal_err and pass_osc

    score = 100.0
    score -= max(0.0, 0.90 - progress_proj) * 120.0
    score -= max(0.0, goal_err_inf_cmd - 0.03) * 260.0
    score -= max(0.0, tv_ratio - 1.10) * 35.0
    score -= max(0.0, flip_count - 1) * 4.0
    score = float(np.clip(score, 0.0, 100.0))

    return {
        "idx": float(ev.idx),
        "line_no": float(ev.line_no),
        "ok": float(ev.ok),
        "preplanned": float(ev.preplanned),
        "segmented": float(ev.segmented),
        "plan_total_s": float(ev.plan_total_s),
        "csv_rows": float(ev.csv_rows),
        "csv_raw": float(ev.csv_raw),
        "duration_s": duration_s,
        "duration_ratio": duration_ratio,
        "goal_inf": goal_inf,
        "progress_proj": progress_proj,
        "progress_dom": progress_dom,
        "goal_err_inf_cmd": goal_err_inf_cmd,
        "dominant_joint": float(dom),
        "flip_count": float(flip_count),
        "tv_ratio": tv_ratio,
        "dq_peak_dom": dq_peak,
        "jerk_rms_dom": jerk_rms,
        "active_fraction": active_fraction,
        "pass_quality": 1.0 if pass_quality else 0.0,
        "score": score,
        "csv_name": ev.csv_name,
        "reason": ev.reason,
    }


def write_metrics_csv(metrics: List[Dict[str, float]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not metrics:
        out_csv.write_text("", encoding="utf-8")
        return

    keys = [
        "idx", "line_no", "csv_name", "ok", "preplanned", "segmented", "plan_total_s",
        "duration_s", "duration_ratio", "goal_inf", "progress_proj", "progress_dom",
        "goal_err_inf_cmd", "dominant_joint", "flip_count", "tv_ratio", "dq_peak_dom",
        "jerk_rms_dom", "active_fraction", "csv_rows", "csv_raw", "pass_quality", "score", "reason"
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for m in metrics:
            row = []
            for k in keys:
                v = m.get(k, "")
                if isinstance(v, float):
                    row.append(f"{v:.9g}")
                else:
                    row.append(v)
            w.writerow(row)


def plot_overview(metrics: List[Dict[str, float]], out_png: Path) -> None:
    x = np.array([m["plan_total_s"] for m in metrics], dtype=float)
    y = np.array([m["duration_s"] for m in metrics], dtype=float)
    c = np.array([m["progress_proj"] for m in metrics], dtype=float)

    plt.figure(figsize=(8.2, 6.2), dpi=140)
    sc = plt.scatter(x, y, c=c, cmap="viridis", s=28, alpha=0.9, edgecolors="none")
    maxv = float(max(np.nanmax(x), np.nanmax(y), 1.0))
    plt.plot([0.0, maxv], [0.0, maxv], "k--", linewidth=1.0, label="y=x")
    plt.xlabel("Planned Total Time (s)")
    plt.ylabel("Captured Duration (s)")
    plt.title("newlog0314: Planned vs Captured Duration")
    cb = plt.colorbar(sc)
    cb.set_label("Progress Ratio (projection)")
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.grid(alpha=0.25)
    plt.legend(loc="best")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close()


def plot_hist(metrics: List[Dict[str, float]], out_png: Path) -> None:
    prog = np.array([m["progress_proj"] for m in metrics], dtype=float)
    err = np.array([m["goal_err_inf_cmd"] for m in metrics], dtype=float)
    tvr = np.array([m["tv_ratio"] for m in metrics], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=140)

    axes[0].hist(prog, bins=20, color="#336699", alpha=0.9)
    axes[0].axvline(0.90, color="crimson", linestyle="--", linewidth=1.0)
    axes[0].set_title("Progress Ratio")
    axes[0].set_xlabel("projection ratio")
    axes[0].grid(alpha=0.2)

    axes[1].hist(err, bins=20, color="#2e8b57", alpha=0.9)
    axes[1].axvline(0.05, color="crimson", linestyle="--", linewidth=1.0)
    axes[1].set_title("Terminal Goal Error")
    axes[1].set_xlabel("|q_target-q_cmd_end|_inf (rad)")
    axes[1].grid(alpha=0.2)

    axes[2].hist(tvr, bins=20, color="#9a5f2e", alpha=0.9)
    axes[2].axvline(1.25, color="crimson", linestyle="--", linewidth=1.0)
    axes[2].set_title("Oscillation (TV Ratio)")
    axes[2].set_xlabel("sum|dq|/|q_end-q_start|")
    axes[2].grid(alpha=0.2)

    fig.suptitle("newlog0314: Solver Quality Distributions")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def plot_worst_traces(metrics: List[Dict[str, float]], root: Path, out_png: Path, k: int = 6) -> None:
    ranked = sorted(metrics, key=lambda m: (m["score"], -m["goal_err_inf_cmd"]))
    worst = ranked[: min(k, len(ranked))]
    if not worst:
        return

    rows = len(worst)
    fig, axes = plt.subplots(rows, 1, figsize=(10.5, 2.3 * rows), dpi=140, sharex=False)
    if rows == 1:
        axes = [axes]

    for ax, m in zip(axes, worst):
        csv_path = root / m["csv_name"]
        data = load_csv_columns(csv_path)
        if data is None:
            ax.set_title(f"{m['csv_name']} (load failed)")
            continue
        t = data.get("t", np.array([]))
        dom = int(m["dominant_joint"])
        q = data.get(f"q_cmd{dom}", np.array([]))
        if t.size < 2 or q.size != t.size:
            ax.set_title(f"{m['csv_name']} (invalid curve)")
            continue

        q0 = float(q[0])
        q1 = float(q[-1])
        goal = q1 + (m["goal_err_inf_cmd"] if m["progress_dom"] >= 0 else -m["goal_err_inf_cmd"])

        ax.plot(t - t[0], q, linewidth=1.1, color="#114477")
        ax.axhline(q0, color="#888888", linestyle=":", linewidth=0.9)
        ax.axhline(goal, color="#bb3333", linestyle="--", linewidth=0.9)
        ax.set_ylabel(f"J{dom + 1} (rad)")
        ax.grid(alpha=0.25)
        ax.set_title(
            f"{m['csv_name']} | score={m['score']:.1f} | prog={m['progress_proj']:.2f} | "
            f"err={m['goal_err_inf_cmd']:.3f} | flips={int(m['flip_count'])}"
        )
        ax.set_xlabel("time (s)")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def write_summary(metrics: List[Dict[str, float]], out_txt: Path) -> None:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    if not metrics:
        out_txt.write_text("No valid metrics.\n", encoding="utf-8")
        return

    arr_score = np.array([m["score"] for m in metrics], dtype=float)
    arr_prog = np.array([m["progress_proj"] for m in metrics], dtype=float)
    arr_err = np.array([m["goal_err_inf_cmd"] for m in metrics], dtype=float)
    arr_pass = np.array([m["pass_quality"] for m in metrics], dtype=float)

    worst = sorted(metrics, key=lambda m: m["score"])[:10]

    lines = []
    lines.append("Benchmark Criteria:")
    lines.append("  1) progress_proj >= 0.90")
    lines.append("  2) goal_err_inf_cmd <= 0.05 rad")
    lines.append("  3) tv_ratio <= 1.25 and flip_count <= 2")
    lines.append("")
    lines.append(f"Total evaluated runs: {len(metrics)}")
    lines.append(f"Pass count: {int(np.sum(arr_pass))}")
    lines.append(f"Pass rate: {100.0 * float(np.mean(arr_pass)):.2f}%")
    lines.append(f"Score mean/median/min: {np.mean(arr_score):.2f} / {np.median(arr_score):.2f} / {np.min(arr_score):.2f}")
    lines.append(f"Progress mean/min: {np.mean(arr_prog):.4f} / {np.min(arr_prog):.4f}")
    lines.append(f"Terminal error median/max (rad): {np.median(arr_err):.5f} / {np.max(arr_err):.5f}")
    lines.append("")
    lines.append("Worst 10 runs:")
    for m in worst:
        lines.append(
            f"  - {m['csv_name']}: score={m['score']:.2f}, progress={m['progress_proj']:.3f}, "
            f"goal_err={m['goal_err_inf_cmd']:.4f}, flips={int(m['flip_count'])}, tv={m['tv_ratio']:.3f}"
        )

    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate case101 solver quality from newlog0314 + rt CSVs")
    parser.add_argument("--root", type=Path, default=Path("."), help="project root that contains log/csv")
    parser.add_argument("--log", type=Path, default=Path("newlog0314"), help="log file path (relative to root unless absolute)")
    parser.add_argument("--outdir", type=Path, default=Path("analysis/newlog0314_eval"), help="output directory")
    args = parser.parse_args()

    root = args.root.resolve()
    log_path = args.log if args.log.is_absolute() else (root / args.log)
    outdir = args.outdir if args.outdir.is_absolute() else (root / args.outdir)

    events = parse_log_events(log_path)
    metrics: List[Dict[str, float]] = []
    for ev in events:
        m = evaluate_event(ev, root)
        if m is not None:
            metrics.append(m)

    metrics_csv = outdir / "case101_metrics.csv"
    summary_txt = outdir / "summary.txt"
    fig_overview = outdir / "fig_plan_vs_duration.png"
    fig_hist = outdir / "fig_quality_hist.png"
    fig_worst = outdir / "fig_worst_traces.png"

    write_metrics_csv(metrics, metrics_csv)
    write_summary(metrics, summary_txt)
    if metrics:
        plot_overview(metrics, fig_overview)
        plot_hist(metrics, fig_hist)
        plot_worst_traces(metrics, root, fig_worst, k=6)

    print(f"[eval] log={log_path}")
    print(f"[eval] events_total={len(events)} metrics_valid={len(metrics)}")
    print(f"[eval] metrics_csv={metrics_csv}")
    print(f"[eval] summary={summary_txt}")
    if metrics:
        print(f"[eval] fig={fig_overview}")
        print(f"[eval] fig={fig_hist}")
        print(f"[eval] fig={fig_worst}")


if __name__ == "__main__":
    main()
