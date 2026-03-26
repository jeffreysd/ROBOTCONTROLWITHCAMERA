#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ReplayCase:
    name: str
    dx: float
    dy: float
    dz: float


DEFAULT_CASES: tuple[ReplayCase, ...] = (
    ReplayCase("X_p0p1", 0.1, 0.0, 0.0),
    ReplayCase("X_n0p1", -0.1, 0.0, 0.0),
    ReplayCase("Y_p0p1", 0.0, 0.1, 0.0),
    ReplayCase("Y_n0p1", 0.0, -0.1, 0.0),
    ReplayCase("Z_p0p1", 0.0, 0.0, 0.1),
    ReplayCase("Z_n0p1", 0.0, 0.0, -0.1),
    ReplayCase("XY_p0p1", 0.1, 0.1, 0.0),
    ReplayCase("XZ_p0p1", 0.1, 0.0, 0.1),
)

# Fixed start point used by the recent strict replay evaluations.
DEFAULT_Q_START_HW = (0.0933263, 1.35022, -0.609785, -4.6994, 1.2971, 1.366)
DEFAULT_POSE_NOW = (1.6017, 0.0449442, 2.0059, -1.87489, -1.52849, -2.42015)


def vec6_to_env(v: Iterable[float]) -> str:
    vals = list(v)
    if len(vals) != 6:
        raise ValueError(f"expected 6 values, got {len(vals)}")
    return " ".join(f"{x:.10g}" for x in vals)


def parse_vec6(raw: str) -> tuple[float, float, float, float, float, float]:
    parts = [p for p in re.split(r"[,\s]+", raw.strip()) if p]
    if len(parts) != 6:
        raise ValueError(f"need 6 numbers, got {len(parts)} from: {raw!r}")
    vals = tuple(float(p) for p in parts)
    return vals  # type: ignore[return-value]


def parse_case(raw: str) -> ReplayCase:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"bad --case: {raw!r}; expected name,dx,dy,dz")
    return ReplayCase(parts[0], float(parts[1]), float(parts[2]), float(parts[3]))


def run_cmd(cmd: list[str], env: dict[str, str], log_path: Path, timeout_s: float) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=max(1.0, float(timeout_s)),
            )
        except subprocess.TimeoutExpired:
            f.write(
                f"\n[run_case102_fixed_validation] timeout after {float(timeout_s):.3f}s "
                f"for command: {' '.join(cmd)}\n"
            )
            raise RuntimeError(
                f"command timeout ({float(timeout_s):.3f}s): {' '.join(cmd)} | log={log_path}"
            )
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)} | log={log_path}")


def find_replay_csv(trace_dir: Path) -> Path:
    cands = sorted(
        p for p in trace_dir.glob("case102_replay__MoveL_replay__*.csv")
        if "__knots" not in p.stem and "__segment_shape" not in p.stem
    )
    if cands:
        return max(cands, key=lambda p: p.stat().st_mtime)
    # Strict validation should rely on replay-exported trajectory only.
    # If unavailable, treat this case as missing analysis data.
    legacy = sorted(
        p for p in trace_dir.glob("early_simdiag__MoveL_10cm__*.csv")
        if "__knots" not in p.stem and "__segment_shape" not in p.stem
    )
    if legacy:
        raise FileNotFoundError(
            f"replay csv missing in {trace_dir} (legacy early_simdiag exists but is excluded in strict mode)"
        )
    raise FileNotFoundError(f"no replay csv in {trace_dir}")


def parse_replay_ok(log_path: Path) -> tuple[bool, str]:
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    m = re.findall(r"\[SimDiag\]\[case102_replay\]\s+ok=(\d)\s+path=([^\s]+)", text)
    if not m:
        return False, "no_replay_summary"
    ok = m[-1][0] == "1"
    path = m[-1][1]
    return ok, path


def analyze_cases(out_root: Path, cases: list[ReplayCase], csv_map: dict[str, Path]) -> None:
    analyze_script = Path("scripts/analyze_case102_traces.py")
    if not analyze_script.exists():
        raise FileNotFoundError(str(analyze_script))
    plot_script = Path("scripts/plot_case102_replay_eval.py")
    if not plot_script.exists():
        raise FileNotFoundError(str(plot_script))

    cmd = [sys.executable, str(analyze_script), "--out-dir", str(out_root / "plots")]
    cmd += [
        "--gate-offaxis-max-m", "0.001",
        "--gate-end-err-max-m", "0.0002",
        "--gate-backtrack-max-m", "0.0005",
        "--gate-sign-flips-max", "0",
        "--gate-jerk-p95-max", "20.0",
        "--gate-v-ripple-max", "0.005",
        "--gate-v-cv-max", "0.25",
        "--gate-trough-density-max", "0.02",
        "--gate-offaxis-v-p95-max", "0.02",
        "--gate-offaxis-a-p95-max", "1.0",
    ]
    used_cases = [c for c in cases if c.name in csv_map]
    if not used_cases:
        plots_dir = out_root / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        with (plots_dir / "case102_summary.csv").open("w", encoding="utf-8") as f:
            f.write("case\n")
        return
    for c in used_cases:
        csv_path = csv_map[c.name]
        cmd += ["--case", f"{c.name},{csv_path},-,{c.dx},{c.dy},{c.dz}"]
    subprocess.run(cmd, check=True)

    subprocess.run(
        [
            sys.executable,
            str(plot_script),
            "--glob",
            str(out_root / "*" / "traces" / "case102_replay__MoveL_replay__*.csv"),
            "--out-dir",
            str(out_root / "plots_joint"),
        ],
        check=True,
    )


def write_report(out_root: Path,
                 cases: list[ReplayCase],
                 ok_map: dict[str, bool],
                 path_map: dict[str, str],
                 csv_map: dict[str, Path]) -> None:
    summary_csv = out_root / "plots" / "case102_summary.csv"
    if not summary_csv.exists():
        raise FileNotFoundError(str(summary_csv))

    rows: list[dict[str, str]] = []
    with summary_csv.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_case = {r["case"]: r for r in rows}

    def fval(row: dict[str, str], key: str) -> float:
        try:
            return float(row.get(key, "nan"))
        except Exception:
            return float("nan")

    def mean(keys: list[float]) -> float:
        vals = [v for v in keys if v == v]
        if not vals:
            return float("nan")
        return sum(vals) / float(len(vals))

    max_dev_mm = mean([fval(by_case[c.name], "cmd_max_dev_m") * 1000.0 for c in cases if c.name in by_case])
    end_err_mm = mean([fval(by_case[c.name], "cmd_end_err_m") * 1000.0 for c in cases if c.name in by_case])
    vripple = mean([fval(by_case[c.name], "cmd_v_ripple_mid") for c in cases if c.name in by_case])
    vripple_raw = mean([fval(by_case[c.name], "cmd_v_ripple_mid_raw") for c in cases if c.name in by_case])
    vsteady = mean([fval(by_case[c.name], "cmd_v_steady_ratio_mid") for c in cases if c.name in by_case])
    vsteady_raw = mean([fval(by_case[c.name], "cmd_v_steady_ratio_mid_raw") for c in cases if c.name in by_case])
    vcv = mean([fval(by_case[c.name], "cmd_v_cv_mid") for c in cases if c.name in by_case])
    vcv_raw = mean([fval(by_case[c.name], "cmd_v_cv_mid_raw") for c in cases if c.name in by_case])
    jerk_p95 = mean([fval(by_case[c.name], "cmd_j_p95") for c in cases if c.name in by_case])
    jerk_p95_raw = mean([fval(by_case[c.name], "cmd_j_raw_p95") for c in cases if c.name in by_case])
    success = sum(1 for c in cases if ok_map.get(c.name, False))

    lines: list[str] = []
    lines.append("# Case102 Fixed Validation Report")
    lines.append("")
    lines.append("## Run Config")
    lines.append(f"- output_root: `{out_root}`")
    lines.append("- protocol: strict replay + main planner")
    lines.append("- constraints: line<=1mm, end<=0.2mm, jerk_p95<=20, ripple<=0.5%, speed_cv<=0.25, steady_ratio(dynamic)>=rule")
    lines.append("")
    lines.append("## Success")
    lines.append(f"- replay success: **{success}/{len(cases)}**")
    lines.append("")
    lines.append("## Aggregate Metrics (Planner Path)")
    lines.append(f"- mean `cmd_max_dev`: **{max_dev_mm:.3f} mm**")
    lines.append(f"- mean `cmd_end_err`: **{end_err_mm:.3f} mm**")
    lines.append(f"- mean `cmd_v_ripple_mid` (filtered): **{vripple:.4f}**")
    lines.append(f"- mean `cmd_v_ripple_mid_raw`: **{vripple_raw:.4f}**")
    lines.append(f"- mean `cmd_v_steady_ratio_mid` (filtered): **{vsteady:.4f}**")
    lines.append(f"- mean `cmd_v_steady_ratio_mid_raw`: **{vsteady_raw:.4f}**")
    lines.append(f"- mean `cmd_v_cv_mid` (filtered): **{vcv:.4f}**")
    lines.append(f"- mean `cmd_v_cv_mid_raw`: **{vcv_raw:.4f}**")
    lines.append(f"- mean `cmd_j_p95` (filtered): **{jerk_p95:.3f}**")
    lines.append(f"- mean `cmd_j_raw_p95`: **{jerk_p95_raw:.3f}**")
    lines.append("")
    lines.append("## Per Case")
    lines.append("| case | ok | path | max_dev(mm) | end_err(mm) | v_ripple_mid(f) | v_ripple_mid(raw) | v_steady_ratio_mid(f) | v_steady_ratio_mid(raw) | v_cv_mid(f) | v_cv_mid(raw) | jerk_p95(f) | jerk_p95(raw) |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in cases:
        row = by_case.get(c.name, {})
        has_csv = c.name in csv_map
        max_dev_mm = fval(row, "cmd_max_dev_m") * 1000.0 if has_csv else float("nan")
        end_err_mm = fval(row, "cmd_end_err_m") * 1000.0 if has_csv else float("nan")
        v_ripple_mid = fval(row, "cmd_v_ripple_mid") if has_csv else float("nan")
        v_ripple_mid_raw = fval(row, "cmd_v_ripple_mid_raw") if has_csv else float("nan")
        v_steady_ratio_mid = fval(row, "cmd_v_steady_ratio_mid") if has_csv else float("nan")
        v_steady_ratio_mid_raw = fval(row, "cmd_v_steady_ratio_mid_raw") if has_csv else float("nan")
        v_cv_mid = fval(row, "cmd_v_cv_mid") if has_csv else float("nan")
        v_cv_mid_raw = fval(row, "cmd_v_cv_mid_raw") if has_csv else float("nan")
        j_p95 = fval(row, "cmd_j_p95") if has_csv else float("nan")
        j_raw_p95 = fval(row, "cmd_j_raw_p95") if has_csv else float("nan")
        lines.append(
            f"| {c.name} | {1 if ok_map.get(c.name, False) else 0} | "
            f"{path_map.get(c.name, 'none')} | "
            f"{max_dev_mm:.3f} | "
            f"{end_err_mm:.3f} | "
            f"{v_ripple_mid:.4f} | "
            f"{v_ripple_mid_raw:.4f} | "
            f"{v_steady_ratio_mid:.4f} | "
            f"{v_steady_ratio_mid_raw:.4f} | "
            f"{v_cv_mid:.4f} | "
            f"{v_cv_mid_raw:.4f} | "
            f"{j_p95:.3f} | "
            f"{j_raw_p95:.3f} |"
        )
    lines.append("")
    lines.append("## Artifacts")
    lines.append(f"- summary csv: `{summary_csv}`")
    lines.append(f"- tcp/vaj plots: `{out_root / 'plots'}`")
    lines.append(f"- joint/tcp plots: `{out_root / 'plots_joint'}`")
    lines.append("")
    lines.append("## Note")
    lines.append("- This report is produced by a fixed pipeline script; rerun the same command after each code change for strict A/B.")

    (out_root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run fixed case102 replay validation and generate consistent plots/reports."
    )
    parser.add_argument("--robot-bin", default="build/Robot")
    parser.add_argument("--out-root", default="analysis/fixed_case102_validation")
    parser.add_argument("--speed-scale", type=float, default=0.2)
    parser.add_argument("--strict-cart-backend", default="septic", choices=["septic", "ruckig", "quintic"])
    parser.add_argument(
        "--case-timeout-s",
        type=float,
        default=120.0,
        help="Timeout for each Robot replay run (seconds).",
    )
    parser.add_argument(
        "--target-from-qstart",
        type=int,
        default=1,
        choices=[0, 1],
        help="1: build replay target from FK(q_start)+base_delta (recommended); 0: use pose_now+base_delta.",
    )
    parser.add_argument(
        "--disallow-approach-fallback",
        type=int,
        default=0,
        choices=[0, 1],
        help="0: allow approach fallback when final cart audit still passes (default); 1: forbid it.",
    )
    parser.add_argument(
        "--q-start-hw",
        default=" ".join(str(v) for v in DEFAULT_Q_START_HW),
        help="6 values, rad, separated by comma or spaces",
    )
    parser.add_argument(
        "--pose-now",
        default=" ".join(str(v) for v in DEFAULT_POSE_NOW),
        help="6 values, xyz+rpy(rad), separated by comma or spaces",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="name,dx,dy,dz (default runs built-in 8-case suite)",
    )
    args = parser.parse_args()

    robot_bin = Path(args.robot_bin)
    if not robot_bin.exists():
        raise FileNotFoundError(str(robot_bin))
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    q_start_hw = parse_vec6(args.q_start_hw)
    pose_now = parse_vec6(args.pose_now)
    cases = [parse_case(c) for c in args.case] if args.case else list(DEFAULT_CASES)

    common_env = os.environ.copy()
    common_env.update(
        {
            "RUN_SIMDIAG": "1",
            "SIMDIAG_SKIP_GOLDEN": "1",
            "SIMDIAG_REPLAY_CASE102": "1",
            "CASE102_REPLAY_USE_MAIN_PLANNER": "1",
            "CASE102_REPLAY_STRICT_PROTOCOL": "1",
            "CASE102_REPLAY_STRICT_LINE_ONLY": "1",
            # Enforce single-shot replay planning for strict A/B.
            # Multi-segment accumulation can hide stop-go issues at segment boundaries.
            "CASE102_ACCUM_ENABLE": "0",
            "CASE102_REPLAY_DISALLOW_APPROACH_FALLBACK": str(int(args.disallow_approach_fallback)),
            "CASE102_REPLAY_ALLOW_MOVEJ_FALLBACK": "0",
            "CASE102_REPLAY_TARGET_FROM_QSTART": str(int(args.target_from_qstart)),
            "CASE102_REPLAY_SPEED_SCALE": f"{float(args.speed_scale):.6g}",
            "CASE102_REPLAY_PLAN_BUDGET_S": "6.0",
            "CASE102_REPLAY_PLAN_BUDGET_SINGULAR_S": "6.0",
            "CASE102_REPLAY_STRICT_BUDGET_CAP_S": "8.0",
            "CASE102_REPLAY_CART_SPEED_CV_MID_MAX": "0.45",
            "SIMDIAG_CART_STRICT_DENSE_LINE": "1",
            "HMI_CASE102_STRICT_CART_BACKEND": args.strict_cart_backend,
            "SIMDIAG_REPLAY_Q_START_HW": vec6_to_env(q_start_hw),
            "SIMDIAG_REPLAY_POSE_NOW": vec6_to_env(pose_now),
        }
    )

    csv_map: dict[str, Path] = {}
    ok_map: dict[str, bool] = {}
    path_map: dict[str, str] = {}
    for c in cases:
        case_dir = out_root / c.name
        trace_dir = case_dir / "traces"
        trace_dir.mkdir(parents=True, exist_ok=True)
        env = common_env.copy()
        env["SIMDIAG_TRACE_DIR"] = str(trace_dir)
        env["SIMDIAG_REPLAY_BASE_DELTA"] = vec6_to_env((c.dx, c.dy, c.dz, 0.0, 0.0, 0.0))
        run_log = case_dir / "run.log"
        run_cmd([str(robot_bin)], env, run_log, timeout_s=args.case_timeout_s)
        ok, path = parse_replay_ok(run_log)
        ok_map[c.name] = ok
        path_map[c.name] = path
        if ok:
            try:
                csv_map[c.name] = find_replay_csv(trace_dir)
            except FileNotFoundError:
                # Keep failed case in report; analysis will run on successful cases only.
                pass

    analyze_cases(out_root, cases, csv_map)
    write_report(out_root, cases, ok_map, path_map, csv_map)
    print(out_root / "report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
