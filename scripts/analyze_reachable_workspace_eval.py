#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_robot")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROFILE_RE = re.compile(
    r"planner\.profile escape_ms=(?P<escape>[-+0-9.eE]+) "
    r"condition_ms=(?P<condition>[-+0-9.eE]+) "
    r"time_ms=(?P<time>[-+0-9.eE]+) total_ms=(?P<total>[-+0-9.eE]+)"
)
VSCALE_RE = re.compile(r"\[MoveLDiag\]\[Time\] total_ms=[-+0-9.eE]+ selected_velocity_scale=(?P<vscale>[-+0-9.eE]+)")
PROGRESS_RE = re.compile(
    r"\[SimDiag\]\[MoveL_Global_Audit\]\[PROGRESS\].*?"
    r"attempted=(?P<attempted>\d+) total=(?P<total>\d+) pass=(?P<pass>\d+) fail=(?P<fail>\d+) "
    r"skipped=(?P<skipped>\d+) elapsed_s=(?P<elapsed>[-+0-9.eE]+)"
)


def read_dict_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    text = value.strip()
    if text == "":
        return default
    try:
        return float(text)
    except ValueError:
        return default


def to_int(value: str | None, default: int = 0) -> int:
    if value is None:
        return default
    text = value.strip()
    if text == "":
        return default
    try:
        return int(float(text))
    except ValueError:
        return default


def read_trace(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        required = ["t"]
        required += [f"q{i}" for i in range(6)]
        required += [f"dq{i}" for i in range(6)]
        required += [f"ddq{i}" for i in range(6)]
        required += [f"jerk{i}" for i in range(6)]
        missing = [name for name in required if name not in cols]
        if missing:
            raise ValueError(f"{path} missing columns: {missing}")

        data: dict[str, list[float]] = {name: [] for name in required}
        for row in reader:
            for name in required:
                data[name].append(float(row[name]))

    return {k: np.asarray(v, dtype=float) for k, v in data.items()}


def parse_log(log_path: Path) -> dict[str, object]:
    in_global = False
    profiles: list[dict[str, float]] = []
    vscales: list[float] = []
    progress_rows: list[dict[str, float]] = []

    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if "[SimDiag][MoveL_Global_Audit] samples=" in line:
                in_global = True
                continue
            if in_global and "[SimDiag] Stage: batch_checks_end" in line:
                in_global = False
                continue
            if not in_global:
                continue

            match_profile = PROFILE_RE.search(line)
            if match_profile:
                profiles.append(
                    {
                        "escape_ms": float(match_profile.group("escape")),
                        "condition_ms": float(match_profile.group("condition")),
                        "time_ms": float(match_profile.group("time")),
                        "total_ms": float(match_profile.group("total")),
                    }
                )
                continue

            match_vscale = VSCALE_RE.search(line)
            if match_vscale:
                vscales.append(float(match_vscale.group("vscale")))
                continue

            match_progress = PROGRESS_RE.search(line)
            if match_progress:
                progress_rows.append(
                    {
                        "attempted": float(match_progress.group("attempted")),
                        "total": float(match_progress.group("total")),
                        "pass": float(match_progress.group("pass")),
                        "fail": float(match_progress.group("fail")),
                        "skipped": float(match_progress.group("skipped")),
                        "elapsed_s": float(match_progress.group("elapsed")),
                    }
                )

    return {
        "profiles": profiles,
        "vscales": vscales,
        "progress_rows": progress_rows,
    }


def quantiles(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "min": 0.0}
    return {
        "mean": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
        "min": float(np.min(values)),
    }


def joint_metrics(trace: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    t = trace["t"]
    result: dict[str, np.ndarray] = {}

    integ_abs_dq = np.zeros(6, dtype=float)
    total_variation = np.zeros(6, dtype=float)
    net_motion = np.zeros(6, dtype=float)
    peak_dq = np.zeros(6, dtype=float)
    peak_ddq = np.zeros(6, dtype=float)
    peak_jerk = np.zeros(6, dtype=float)
    rms_ddq = np.zeros(6, dtype=float)
    rms_jerk = np.zeros(6, dtype=float)

    for j in range(6):
        q = trace[f"q{j}"]
        dq = trace[f"dq{j}"]
        ddq = trace[f"ddq{j}"]
        jerk = trace[f"jerk{j}"]
        integ_abs_dq[j] = float(np.trapz(np.abs(dq), x=t))
        total_variation[j] = float(np.sum(np.abs(np.diff(q))))
        net_motion[j] = float(np.abs(q[-1] - q[0]))
        peak_dq[j] = float(np.max(np.abs(dq)))
        peak_ddq[j] = float(np.max(np.abs(ddq)))
        peak_jerk[j] = float(np.max(np.abs(jerk)))
        rms_ddq[j] = float(np.sqrt(np.mean(np.square(ddq))))
        rms_jerk[j] = float(np.sqrt(np.mean(np.square(jerk))))

    with np.errstate(divide="ignore", invalid="ignore"):
        tv_over_net = np.divide(total_variation, net_motion, out=np.full_like(total_variation, np.inf), where=net_motion > 1e-12)

    result["integ_abs_dq"] = integ_abs_dq
    result["total_variation"] = total_variation
    result["net_motion"] = net_motion
    result["tv_over_net"] = tv_over_net
    result["peak_dq"] = peak_dq
    result["peak_ddq"] = peak_ddq
    result["peak_jerk"] = peak_jerk
    result["rms_ddq"] = rms_ddq
    result["rms_jerk"] = rms_jerk
    return result


def trace_scalar_summary(trace: dict[str, np.ndarray], metrics: dict[str, np.ndarray]) -> dict[str, float]:
    t = trace["t"]
    if t.size >= 2:
        duration_s = float(t[-1] - t[0])
    else:
        duration_s = 0.0

    q0 = np.asarray([trace[f"q{j}"][0] for j in range(6)], dtype=float)
    q1 = np.asarray([trace[f"q{j}"][-1] for j in range(6)], dtype=float)
    joint_span_norm = float(np.linalg.norm(q1 - q0))

    dq_stack = np.stack([trace[f"dq{j}"] for j in range(6)], axis=1)
    integ_dq_l2 = float(np.trapz(np.linalg.norm(dq_stack, axis=1), x=t))

    peak_dq_all = float(np.max(metrics["peak_dq"]))
    peak_ddq_all = float(np.max(metrics["peak_ddq"]))
    peak_jerk_all = float(np.max(metrics["peak_jerk"]))

    span_guard = max(1e-9, joint_span_norm)
    return {
        "duration_s": duration_s,
        "joint_span_norm": joint_span_norm,
        "integ_dq_l2": integ_dq_l2,
        "peak_dq_all": peak_dq_all,
        "peak_ddq_all": peak_ddq_all,
        "peak_jerk_all": peak_jerk_all,
        "peak_ddq_per_span": peak_ddq_all / span_guard,
        "peak_jerk_per_span": peak_jerk_all / span_guard,
    }


def save_solve_time_plot(profiles: list[dict[str, float]], vscales: list[float], out_path: Path) -> None:
    if not profiles:
        return

    total = np.asarray([p["total_ms"] for p in profiles], dtype=float)
    escape = np.asarray([p["escape_ms"] for p in profiles], dtype=float)
    time_ms = np.asarray([p["time_ms"] for p in profiles], dtype=float)
    condition = np.asarray([p["condition_ms"] for p in profiles], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

    ax = axes[0]
    bins = min(20, max(8, int(math.sqrt(total.size))))
    ax.hist(total, bins=bins, color="#4c72b0", alpha=0.78, edgecolor="white", linewidth=0.7)
    ax.axvline(float(np.mean(total)), color="#dd8452", linestyle="--", linewidth=1.5, label=f"mean={np.mean(total):.1f} ms")
    ax.axvline(float(np.percentile(total, 95)), color="#c44e52", linestyle=":", linewidth=1.8, label=f"p95={np.percentile(total, 95):.1f} ms")
    ax.set_title("Solver Total Time Distribution")
    ax.set_xlabel("total_ms")
    ax.set_ylabel("count")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=True, fontsize=9)

    ax = axes[1]
    data = [escape, time_ms, condition, total]
    labels = ["escape_ms", "time_ms", "condition_ms", "total_ms"]
    bp = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=True)
    colors = ["#55a868", "#4c72b0", "#dd8452", "#c44e52"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    ax.set_title("Solver Time Components")
    ax.set_ylabel("ms")
    ax.grid(True, axis="y", alpha=0.25)

    if vscales:
        unique, counts = np.unique(np.asarray(vscales, dtype=float), return_counts=True)
        text = ", ".join(f"{u:.2f}:{c}" for u, c in zip(unique, counts))
        ax.text(0.02, 0.96, f"selected_velocity_scale counts -> {text}", transform=ax.transAxes, va="top", fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_joint_allocation_plot(best_m: dict[str, np.ndarray], worst_m: dict[str, np.ndarray], out_path: Path) -> None:
    joints = np.arange(1, 7)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

    width = 0.36
    ax = axes[0]
    ax.bar(joints - width / 2.0, best_m["integ_abs_dq"], width, label="Best", color="#4c72b0", alpha=0.85)
    ax.bar(joints + width / 2.0, worst_m["integ_abs_dq"], width, label="Worst", color="#c44e52", alpha=0.85)
    ax.set_title("Joint Motion Allocation (Integral |dq|)")
    ax.set_xlabel("Joint")
    ax.set_ylabel("rad")
    ax.set_xticks(joints)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=True, fontsize=9)

    ax = axes[1]
    ax.plot(joints, best_m["tv_over_net"], marker="o", color="#4c72b0", linewidth=1.6, label="Best TV/Net")
    ax.plot(joints, worst_m["tv_over_net"], marker="s", color="#c44e52", linewidth=1.6, label="Worst TV/Net")
    ax.set_title("Joint Path Redundancy (TV / |q_end-q_start|)")
    ax.set_xlabel("Joint")
    ax.set_ylabel("ratio")
    ax.set_xticks(joints)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_joint_peak_plot(best_m: dict[str, np.ndarray], worst_m: dict[str, np.ndarray], out_path: Path) -> None:
    joints = np.arange(1, 7)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    metrics = [
        ("peak_dq", "Peak |dq| (rad/s)", "#4c72b0", "#c44e52"),
        ("peak_ddq", "Peak |ddq| (rad/s^2)", "#55a868", "#dd8452"),
        ("peak_jerk", "Peak |jerk| (rad/s^3)", "#8172b2", "#c44e52"),
    ]
    width = 0.36

    for ax, (key, title, c_best, c_worst) in zip(axes, metrics):
        ax.bar(joints - width / 2.0, best_m[key], width, label="Best", color=c_best, alpha=0.85)
        ax.bar(joints + width / 2.0, worst_m[key], width, label="Worst", color=c_worst, alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel("Joint")
        ax.set_xticks(joints)
        ax.grid(True, axis="y", alpha=0.25)

    axes[0].legend(frameon=True, fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_worst_top_plot(worst_rows: list[dict[str, str]], out_path: Path) -> None:
    usable = [row for row in worst_rows if to_int(row.get("ok"), 0) == 1]
    if not usable:
        return

    usable.sort(key=lambda row: to_float(row.get("severity"), 0.0), reverse=True)
    top = usable[:10]
    labels = [f'#{to_int(r.get("sample_idx"), 0)}' for r in top]
    severity = np.asarray([to_float(r.get("severity"), 0.0) for r in top], dtype=float)
    ddq = np.asarray([to_float(r.get("max_abs_ddq"), 0.0) for r in top], dtype=float)
    jerk = np.asarray([to_float(r.get("max_abs_jerk_proxy"), 0.0) for r in top], dtype=float)

    x = np.arange(len(top))
    fig, ax1 = plt.subplots(figsize=(11, 5), constrained_layout=True)
    ax1.bar(x, severity, color="#4c72b0", alpha=0.85, label="severity")
    ax1.set_ylabel("severity")
    ax1.set_xlabel("sample_idx")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.grid(True, axis="y", alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(x, ddq, marker="o", color="#dd8452", linewidth=1.6, label="max_abs_ddq")
    ax2.plot(x, jerk, marker="s", color="#c44e52", linewidth=1.6, label="max_abs_jerk_proxy")
    ax2.set_ylabel("dynamic peak")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper right", frameon=True, fontsize=9)
    ax1.set_title("Top-10 Severity Samples in Reachable Workspace")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_baseline_compare_plot(current_row: dict[str, str], baseline_row: dict[str, str], out_path: Path) -> None:
    keys = [
        ("max_abs_dq", "max|dq|"),
        ("max_abs_ddq", "max|ddq|"),
        ("max_abs_jerk_proxy", "max|jerk|"),
        ("max_abs_ddq_p99", "p99|ddq|"),
        ("max_abs_jerk_proxy_p99", "p99|jerk|"),
        ("rms_ddq_p99", "p99 rms ddq"),
        ("rms_jerk_proxy_p99", "p99 rms jerk"),
    ]
    labels = [label for _, label in keys]
    cur = np.asarray([to_float(current_row.get(k), 0.0) for k, _ in keys], dtype=float)
    base = np.asarray([to_float(baseline_row.get(k), 0.0) for k, _ in keys], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.divide(cur, base, out=np.full_like(cur, np.nan), where=np.abs(base) > 1e-12)

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), constrained_layout=True)

    ax = axes[0]
    width = 0.36
    ax.bar(x - width / 2.0, base, width, color="#7f7f7f", alpha=0.75, label="Baseline")
    ax.bar(x + width / 2.0, cur, width, color="#4c72b0", alpha=0.85, label="Current")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("value (log scale)")
    ax.set_title("Current vs Baseline (Raw Metrics)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=True, fontsize=9)

    ax = axes[1]
    colors = ["#55a868" if (not np.isnan(v) and v <= 1.0) else "#c44e52" for v in ratio]
    ax.bar(x, ratio, color=colors, alpha=0.9)
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("current / baseline")
    ax.set_title("Relative Change (<=1 better)")
    ax.grid(True, axis="y", alpha=0.25)
    for i, v in enumerate(ratio):
        if np.isnan(v):
            continue
        ax.text(i, v, f"{v:.2f}x", ha="center", va="bottom", fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_report(
    report_path: Path,
    summary_row: dict[str, str],
    bucket_rows: list[dict[str, str]],
    worst_rows: list[dict[str, str]],
    profiles: list[dict[str, float]],
    vscales: list[float],
    best_m: dict[str, np.ndarray],
    worst_m: dict[str, np.ndarray],
    best_trace_summary: dict[str, float],
    worst_trace_summary: dict[str, float],
    figure_paths: dict[str, Path],
    source_paths: dict[str, Path],
    baseline_row: dict[str, str] | None,
) -> None:
    attempted = to_int(summary_row.get("attempted"), 0)
    total = to_int(summary_row.get("total"), 0)
    passed = to_int(summary_row.get("pass"), 0)
    failed = to_int(summary_row.get("fail"), 0)
    skipped = to_int(summary_row.get("skipped"), max(0, attempted - total))

    success_rate_attempted = (passed / attempted * 100.0) if attempted > 0 else 0.0
    coverage_rate = (total / attempted * 100.0) if attempted > 0 else 0.0

    total_ms = np.asarray([p["total_ms"] for p in profiles], dtype=float)
    escape_ms = np.asarray([p["escape_ms"] for p in profiles], dtype=float)
    time_ms = np.asarray([p["time_ms"] for p in profiles], dtype=float)
    condition_ms = np.asarray([p["condition_ms"] for p in profiles], dtype=float)

    q_total = quantiles(total_ms)
    q_escape = quantiles(escape_ms)
    q_time = quantiles(time_ms)
    q_condition = quantiles(condition_ms)

    if total_ms.size > 0:
        escape_share = float(np.mean(np.divide(escape_ms, total_ms, out=np.zeros_like(escape_ms), where=total_ms > 1e-9)))
        time_share = float(np.mean(np.divide(time_ms, total_ms, out=np.zeros_like(time_ms), where=total_ms > 1e-9)))
    else:
        escape_share = 0.0
        time_share = 0.0

    vscale_summary = "N/A"
    if vscales:
        uniq, counts = np.unique(np.asarray(vscales, dtype=float), return_counts=True)
        vscale_summary = ", ".join(f"{u:.2f}x:{int(c)}" for u, c in zip(uniq, counts))

    top_joint_best = int(np.argmax(best_m["integ_abs_dq"])) + 1
    top_joint_worst = int(np.argmax(worst_m["integ_abs_dq"])) + 1
    top_jerk_joint_worst = int(np.argmax(worst_m["peak_jerk"])) + 1

    usable = [row for row in worst_rows if to_int(row.get("ok"), 0) == 1]
    usable.sort(key=lambda row: to_float(row.get("severity"), 0.0), reverse=True)
    top = usable[:5]

    lines: list[str] = []
    lines.append("# 可达工作空间测试分析报告（修改后）")
    lines.append("")
    lines.append("## 1. 数据来源")
    lines.append(f"- 汇总CSV：`{source_paths['summary_csv']}`")
    lines.append(f"- 运行日志：`{source_paths['log']}`")
    lines.append(f"- 最差样本明细：`{source_paths['worst_csv']}`")
    lines.append(f"- 最佳轨迹：`{source_paths['best_trace']}`")
    lines.append(f"- 最差轨迹：`{source_paths['worst_trace']}`")
    lines.append("")
    lines.append("## 2. 总体结论（可达工作空间）")
    lines.append(f"- 采样总数 `{attempted}`，有效评估 `{total}`，通过 `{passed}`，失败 `{failed}`，筛除 `{skipped}`。")
    lines.append(f"- 相对总采样通过率：`{success_rate_attempted:.2f}%`；有效覆盖率（可构造局部MoveL目标）：`{coverage_rate:.2f}%`。")
    if failed == 0:
        lines.append("- 当前版本在“可构造局部对”的可达工作空间内稳定通过。")
    else:
        lines.append(f"- 当前版本仍有 `{failed}` 个失败样本，主要集中在笛卡尔线规划超时/姿态闭合约束。")
    lines.append("- `best_trace`/`worst_trace` 按综合 `severity` 选取，不按位移大小选取。")
    lines.append("- 因此会出现：`worst_trace` 的位移与速度积分更小，但峰值 jerk/密度指标更差。")
    if baseline_row is not None:
        lines.append(
            f"- 对比基线（backend={baseline_row.get('time_backend', '')}, attempted={to_int(baseline_row.get('attempted'))}）："
            f" 当前 `max_abs_ddq` {to_float(summary_row.get('max_abs_ddq')):.3f} vs 基线 {to_float(baseline_row.get('max_abs_ddq')):.3f}；"
            f" 当前 `max_abs_jerk_proxy` {to_float(summary_row.get('max_abs_jerk_proxy')):.3f} vs 基线 {to_float(baseline_row.get('max_abs_jerk_proxy')):.3f}。"
        )
    lines.append("")
    lines.append("### Best/Worst 可比性说明")
    lines.append("| Trace | duration(s) | joint_span_norm(rad) | ∫||dq||dt | max|dq| | max|ddq| | max|jerk| | max|ddq|/span | max|jerk|/span |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| best_trace (low severity) | {best_trace_summary['duration_s']:.3f} | {best_trace_summary['joint_span_norm']:.4f} | "
        f"{best_trace_summary['integ_dq_l2']:.4f} | {best_trace_summary['peak_dq_all']:.4f} | "
        f"{best_trace_summary['peak_ddq_all']:.4f} | {best_trace_summary['peak_jerk_all']:.4f} | "
        f"{best_trace_summary['peak_ddq_per_span']:.4f} | {best_trace_summary['peak_jerk_per_span']:.4f} |"
    )
    lines.append(
        f"| worst_trace (high severity) | {worst_trace_summary['duration_s']:.3f} | {worst_trace_summary['joint_span_norm']:.4f} | "
        f"{worst_trace_summary['integ_dq_l2']:.4f} | {worst_trace_summary['peak_dq_all']:.4f} | "
        f"{worst_trace_summary['peak_ddq_all']:.4f} | {worst_trace_summary['peak_jerk_all']:.4f} | "
        f"{worst_trace_summary['peak_ddq_per_span']:.4f} | {worst_trace_summary['peak_jerk_per_span']:.4f} |"
    )
    lines.append("")
    lines.append("## 3. 求解时间分析")
    lines.append(f"- 全局审计中捕获到 `{len(profiles)}` 条有效求解耗时记录。")
    lines.append(
        f"- `total_ms`：mean `{q_total['mean']:.1f}` / p50 `{q_total['p50']:.1f}` / p95 `{q_total['p95']:.1f}` / p99 `{q_total['p99']:.1f}` / max `{q_total['max']:.1f}`。"
    )
    lines.append(
        f"- `escape_ms`：mean `{q_escape['mean']:.1f}`；`time_ms`：mean `{q_time['mean']:.1f}`；`condition_ms`：mean `{q_condition['mean']:.3f}`。"
    )
    lines.append(f"- 平均耗时构成占比：`escape` `{escape_share * 100.0:.1f}%`，`time` `{time_share * 100.0:.1f}%`。")
    lines.append(f"- 速度缩放选择频次：{vscale_summary}。")
    lines.append("")
    lines.append("## 4. 各关节运动分配")
    lines.append(f"- 按轨迹积分 `∫|dq|dt`，最佳样本主导关节为 `J{top_joint_best}`，最差样本主导关节为 `J{top_joint_worst}`。")
    lines.append(
        f"- 最差样本中 `|jerk|` 峰值最高关节为 `J{top_jerk_joint_worst}`，与高 severity 的样本特征一致。"
    )
    lines.append("- `TV/Net`（总变差/净位移）用于衡量折返与冗余运动，数值越高表示轨迹局部往返越明显。")
    lines.append("")
    lines.append("| Joint | Best ∫|dq|dt | Worst ∫|dq|dt | Worst/Best | Best TV/Net | Worst TV/Net |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for j in range(6):
        best_int = float(best_m["integ_abs_dq"][j])
        worst_int = float(worst_m["integ_abs_dq"][j])
        ratio = worst_int / best_int if best_int > 1e-12 else float("inf")
        best_tv_ratio = float(best_m["tv_over_net"][j])
        worst_tv_ratio = float(worst_m["tv_over_net"][j])
        lines.append(
            f"| J{j + 1} | {best_int:.4f} | {worst_int:.4f} | {ratio:.2f} | {best_tv_ratio:.2f} | {worst_tv_ratio:.2f} |"
        )
    lines.append("")
    lines.append("## 5. 速度/加速度/加加速度特性")
    lines.append(
        "- 汇总统计（MoveL_Global_Audit）："
        f" `max_abs_dq={to_float(summary_row.get('max_abs_dq')):.3f}`，"
        f" `max_abs_ddq={to_float(summary_row.get('max_abs_ddq')):.3f}`，"
        f" `max_abs_jerk_proxy={to_float(summary_row.get('max_abs_jerk_proxy')):.3f}`。"
    )
    lines.append(
        "- 高频分位（p99）："
        f" `abs_dq={to_float(summary_row.get('max_abs_dq_p99')):.3f}`，"
        f" `abs_ddq={to_float(summary_row.get('max_abs_ddq_p99')):.3f}`，"
        f" `abs_jerk_proxy={to_float(summary_row.get('max_abs_jerk_proxy_p99')):.3f}`。"
    )
    lines.append("- 从最差样本轨迹看，加加速度峰值更集中于个别关节和段落，是当前平滑性的主要瓶颈。")
    lines.append("")
    lines.append("| Joint | Best peak|dq| | Worst peak|dq| | Best peak|ddq| | Worst peak|ddq| | Best peak|jerk| | Worst peak|jerk| |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for j in range(6):
        lines.append(
            f"| J{j + 1} | "
            f"{float(best_m['peak_dq'][j]):.4f} | {float(worst_m['peak_dq'][j]):.4f} | "
            f"{float(best_m['peak_ddq'][j]):.4f} | {float(worst_m['peak_ddq'][j]):.4f} | "
            f"{float(best_m['peak_jerk'][j]):.4f} | {float(worst_m['peak_jerk'][j]):.4f} |"
        )
    lines.append("")
    lines.append("## 6. 最差样本（Severity）")
    lines.append("- Top-5 严重样本：")
    if top:
        for row in top:
            lines.append(
                f"  - sample #{to_int(row.get('sample_idx'))}: severity={to_float(row.get('severity')):.3f}, "
                f"max_abs_ddq={to_float(row.get('max_abs_ddq')):.3f}, "
                f"max_abs_jerk_proxy={to_float(row.get('max_abs_jerk_proxy')):.3f}, "
                f"bucket={row.get('bucket_name', '')}"
            )
    else:
        lines.append("  - 无可用成功样本记录。")
    lines.append("")
    lines.append("## 7. 图表索引")
    lines.append(f"- 求解时间分布与构成：`{figure_paths['solve_time']}`")
    lines.append(f"- 关节运动分配：`{figure_paths['joint_allocation']}`")
    lines.append(f"- 关节峰值动力学：`{figure_paths['joint_peaks']}`")
    lines.append(f"- 最差样本Top10：`{figure_paths['worst_top']}`")
    lines.append(f"- 最佳/最差轨迹速度对比：`{figure_paths['dq_compare']}`")
    lines.append(f"- 最佳/最差轨迹加速度对比：`{figure_paths['ddq_compare']}`")
    lines.append(f"- 最佳/最差轨迹加加速度对比：`{figure_paths['jerk_compare']}`")
    lines.append("")
    lines.append("## 8. 桶统计（可达工作空间分层）")
    for row in bucket_rows:
        lines.append(
            f"- `{row.get('bucket_name', '')}`: attempted={to_int(row.get('attempted'))}, "
            f"pass={to_int(row.get('pass'))}, fail={to_int(row.get('fail'))}, "
            f"p99_abs_ddq={to_float(row.get('p99_abs_ddq')):.3f}, "
            f"p99_abs_jerk_proxy={to_float(row.get('p99_abs_jerk_proxy')):.3f}"
        )
    if baseline_row is not None and "baseline_compare" in figure_paths:
        lines.append("")
        lines.append("## 9. 修改前后对比说明")
        lines.append(
            "- 对比图中 `<=1` 代表当前版本优于基线；`>1` 代表当前版本该项更高。"
        )
        lines.append(
            f"- 注意：当前与基线在时间后端/样本量存在差异（当前 `{summary_row.get('time_backend', '')}` + attempted={attempted}；"
            f"基线 `{baseline_row.get('time_backend', '')}` + attempted={to_int(baseline_row.get('attempted'))}），因此该对比用于趋势参考，不作为严格 A/B。"
        )
        lines.append(f"- 指标对比图：`{figure_paths['baseline_compare']}`")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze reachable workspace MoveL global audit and generate report/plots.")
    parser.add_argument("--summary-csv", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--bucket-csv", required=True)
    parser.add_argument("--worst-csv", required=True)
    parser.add_argument("--best-trace", required=True)
    parser.add_argument("--worst-trace", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--report-md", required=True)
    parser.add_argument("--tag", default="reachable_eval")
    parser.add_argument("--baseline-csv", default="")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = read_dict_rows(Path(args.summary_csv))
    summary_row = None
    for row in summary_rows:
        if row.get("test_name") == "MoveL_Global_Audit":
            summary_row = row
            break
    if summary_row is None:
        raise SystemExit("MoveL_Global_Audit row not found in summary csv.")

    bucket_rows = read_dict_rows(Path(args.bucket_csv))
    worst_rows = read_dict_rows(Path(args.worst_csv))
    best_trace = read_trace(Path(args.best_trace))
    worst_trace = read_trace(Path(args.worst_trace))

    baseline_row: dict[str, str] | None = None
    if args.baseline_csv:
        baseline_rows = read_dict_rows(Path(args.baseline_csv))
        for row in baseline_rows:
            if row.get("test_name") == "MoveL_Global_Audit":
                baseline_row = row
                break

    log_metrics = parse_log(Path(args.log))
    profiles = log_metrics["profiles"]  # type: ignore[assignment]
    vscales = log_metrics["vscales"]  # type: ignore[assignment]

    best_m = joint_metrics(best_trace)
    worst_m = joint_metrics(worst_trace)
    best_trace_summary = trace_scalar_summary(best_trace, best_m)
    worst_trace_summary = trace_scalar_summary(worst_trace, worst_m)

    solve_time_path = out_dir / f"{args.tag}__solve_time_distribution.png"
    joint_allocation_path = out_dir / f"{args.tag}__joint_motion_allocation.png"
    joint_peaks_path = out_dir / f"{args.tag}__joint_peak_dynamics.png"
    worst_top_path = out_dir / f"{args.tag}__worst_top10.png"

    save_solve_time_plot(profiles, vscales, solve_time_path)
    save_joint_allocation_plot(best_m, worst_m, joint_allocation_path)
    save_joint_peak_plot(best_m, worst_m, joint_peaks_path)
    save_worst_top_plot(worst_rows, worst_top_path)

    figure_paths = {
        "solve_time": solve_time_path,
        "joint_allocation": joint_allocation_path,
        "joint_peaks": joint_peaks_path,
        "worst_top": worst_top_path,
        "dq_compare": out_dir / f"{args.tag}__dq_compare.png",
        "ddq_compare": out_dir / f"{args.tag}__ddq_compare.png",
        "jerk_compare": out_dir / f"{args.tag}__jerk_compare.png",
    }
    if baseline_row is not None:
        baseline_compare_path = out_dir / f"{args.tag}__baseline_compare.png"
        save_baseline_compare_plot(summary_row, baseline_row, baseline_compare_path)
        figure_paths["baseline_compare"] = baseline_compare_path
    source_paths = {
        "summary_csv": Path(args.summary_csv),
        "log": Path(args.log),
        "worst_csv": Path(args.worst_csv),
        "best_trace": Path(args.best_trace),
        "worst_trace": Path(args.worst_trace),
    }

    write_report(
        report_path=Path(args.report_md),
        summary_row=summary_row,
        bucket_rows=bucket_rows,
        worst_rows=worst_rows,
        profiles=profiles,
        vscales=vscales,
        best_m=best_m,
        worst_m=worst_m,
        best_trace_summary=best_trace_summary,
        worst_trace_summary=worst_trace_summary,
        figure_paths=figure_paths,
        source_paths=source_paths,
        baseline_row=baseline_row,
    )

    print(solve_time_path)
    print(joint_allocation_path)
    print(joint_peaks_path)
    print(worst_top_path)
    print(Path(args.report_md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
