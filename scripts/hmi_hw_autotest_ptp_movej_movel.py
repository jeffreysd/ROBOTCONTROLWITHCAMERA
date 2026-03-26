#!/usr/bin/env python3
import argparse
import csv
import json
import math
import statistics
import time
import urllib.parse
import urllib.request
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple


def build_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def now_ts() -> float:
    return time.time()


def vec_l2(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def vec_max_abs_err(a: List[float], b: List[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


def fmt_csv6(vals: List[float]) -> str:
    return ",".join(f"{v:.9f}" for v in vals)


@dataclass
class RtCsvMetrics:
    path: str = ""
    rows: int = 0
    q_plan_send_max_abs: float = float("nan")
    dq_plan_out_max_abs: float = float("nan")
    dq_out_peak_abs: float = float("nan")
    ddq_out_peak_abs: float = float("nan")
    dddq_out_peak_abs: float = float("nan")
    dddq_out_rms: float = float("nan")


class RobotApi:
    def __init__(self, base_url: str):
        self.base = base_url.rstrip("/")
        self.op = build_opener()

    def get_json(self, path: str, timeout: float = 2.0):
        data = self.op.open(self.base + path, timeout=timeout).read().decode("utf-8", "ignore")
        return json.loads(data)

    def post_text(self, path: str, timeout: float = 2.0):
        req = urllib.request.Request(self.base + path, data=b"", method="POST")
        return self.op.open(req, timeout=timeout).read().decode("utf-8", "ignore").strip()


def recover_controller_ready(api: RobotApi,
                             settle_timeout_s: float = 6.0,
                             poll_s: float = 0.1) -> Tuple[bool, str]:
    st0 = {}
    try:
        st0 = api.get_json("/api/state", timeout=1.5)
    except Exception:
        st0 = {}
    need_clear_fault = (
        bool(st0.get("e_stop_latched", False)) or
        (int(st0.get("last_errno", 0)) != 0) or
        (not bool(st0.get("motion_ready", True)))
    )
    if need_clear_fault:
        try:
            api.post_text("/api/clear_fault", timeout=1.5)
        except Exception as ex:
            return False, f"clear_fault_exception={ex}"

    t0 = now_ts()
    last = {}
    while now_ts() - t0 < settle_timeout_s:
        try:
            last = api.get_json("/api/state", timeout=1.5)
        except Exception as ex:
            return False, f"state_exception={ex}"
        estop = bool(last.get("e_stop_latched", False))
        motion_ready = bool(last.get("motion_ready", False))
        last_errno = int(last.get("last_errno", 0))
        if (not estop) and motion_ready and (last_errno == 0):
            break
        time.sleep(poll_s)
    else:
        return False, (
            "recover_timeout"
            f" estop={int(bool(last.get('e_stop_latched', False)))}"
            f" motion_ready={int(bool(last.get('motion_ready', False)))}"
            f" last_errno={int(last.get('last_errno', 0))}"
        )

    try:
        api.post_text("/api/src?m=hmi", timeout=1.5)
    except Exception:
        pass
    ok_arm, arm_reason = ensure_hmi_armed(api, timeout_s=max(1.0, settle_timeout_s * 0.5))
    if not ok_arm:
        return False, arm_reason
    return True, ("clear_fault_applied" if need_clear_fault else "clear_fault_skipped")


def ensure_hmi_armed(api: RobotApi, timeout_s: float = 2.0, poll_s: float = 0.1) -> Tuple[bool, str]:
    t0 = now_ts()
    last = {}
    while now_ts() - t0 < timeout_s:
        try:
            last = api.get_json("/api/state", timeout=1.5)
        except Exception as ex:
            return False, f"state_exception={ex}"
        estop = bool(last.get("e_stop_latched", False))
        motion_ready = bool(last.get("motion_ready", False))
        hmi_enabled = bool(last.get("hmi_motion_enabled", False))
        src = str(last.get("src", ""))
        if (not estop) and motion_ready and (src == "hmi") and hmi_enabled:
            return True, ""
        if (not estop) and motion_ready and (src == "hmi"):
            try:
                api.post_text("/api/start", timeout=1.0)
            except urllib.error.HTTPError as e:
                if e.code != 409:
                    pass
            except Exception:
                pass
        time.sleep(poll_s)
    return False, (
        "arm_timeout"
        f" estop={int(bool(last.get('e_stop_latched', False)))}"
        f" motion_ready={int(bool(last.get('motion_ready', False)))}"
        f" src={last.get('src', '')}"
        f" hmi_motion_enabled={int(bool(last.get('hmi_motion_enabled', False)))}"
        f" last_errno={int(last.get('last_errno', 0))}"
    )


def state_q_tcp(st: Dict) -> Tuple[List[float], List[float], bool]:
    q = [float(x) for x in st.get("q", [0.0] * 6)]
    tcp = [float(x) for x in st.get("tcp", [0.0] * 6)]
    running = bool(st.get("running", False))
    return q, tcp, running


def wait_idle_stable(api: RobotApi, timeout_s: float, stable_s: float = 0.25) -> Tuple[bool, Dict]:
    t0 = now_ts()
    idle_since = None
    last = api.get_json("/api/state")
    while now_ts() - t0 < timeout_s:
        st = api.get_json("/api/state")
        last = st
        _, _, running = state_q_tcp(st)
        now = now_ts()
        if not running:
            if idle_since is None:
                idle_since = now
            if now - idle_since >= stable_s:
                return True, st
        else:
            idle_since = None
        time.sleep(0.05)
    return False, last


def wait_motion_done(api: RobotApi,
                     before_q: List[float],
                     before_tcp: List[float],
                     timeout_s: float,
                     stable_s: float = 0.2) -> Tuple[bool, bool, Dict, str]:
    t0 = now_ts()
    saw_running = False
    saw_change = False
    idle_since = None
    last = api.get_json("/api/state")
    while now_ts() - t0 < timeout_s:
        st = api.get_json("/api/state")
        last = st
        q, tcp, running = state_q_tcp(st)
        if running:
            saw_running = True
        if (vec_max_abs_err(q, before_q) > 2e-4) or (vec_max_abs_err(tcp, before_tcp) > 2e-4):
            saw_change = True
        now = now_ts()
        if not running and (saw_running or saw_change):
            if idle_since is None:
                idle_since = now
            if now - idle_since >= stable_s:
                return True, saw_running, st, ""
        else:
            idle_since = None
        time.sleep(0.05)
    reason = "timeout"
    if not saw_running and not saw_change:
        reason = "timeout_no_motion"
    elif saw_change and not saw_running:
        reason = "timeout_changed_no_running_edge"
    elif saw_running:
        reason = "timeout_running_or_unstable"
    return False, saw_running, last, reason


def list_rt_csv_candidates(scan_dirs: List[Path]) -> List[Path]:
    out = []
    for d in scan_dirs:
        if not d.exists() or not d.is_dir():
            continue
        out.extend(sorted(d.glob("rt_trajectory_*.csv")))
    return out


def latest_rt_csv_after(scan_dirs: List[Path], t_after: float) -> Optional[Path]:
    cand = list_rt_csv_candidates(scan_dirs)
    if not cand:
        return None
    keep = [p for p in cand if p.stat().st_mtime >= t_after - 0.5]
    if not keep:
        return None
    keep.sort(key=lambda p: p.stat().st_mtime)
    return keep[-1]


def safe_float(v: str, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def derive_acc_and_jerk(dq_rows: List[List[float]], dt_rows: List[float]) -> Tuple[List[List[float]], List[List[float]]]:
    if len(dq_rows) < 2:
        return [], []
    ddq_rows = []
    for i in range(1, len(dq_rows)):
        dt = dt_rows[i] if i < len(dt_rows) else 0.0
        if dt <= 1e-9:
            dt = 0.002
        ddq_rows.append([(dq_rows[i][k] - dq_rows[i - 1][k]) / dt for k in range(6)])
    if len(ddq_rows) < 2:
        return ddq_rows, []
    dddq_rows = []
    for i in range(1, len(ddq_rows)):
        dt = dt_rows[i + 1] if (i + 1) < len(dt_rows) else 0.0
        if dt <= 1e-9:
            dt = 0.002
        dddq_rows.append([(ddq_rows[i][k] - ddq_rows[i - 1][k]) / dt for k in range(6)])
    return ddq_rows, dddq_rows


def peak_abs(rows: List[List[float]]) -> float:
    if not rows:
        return float("nan")
    return max(abs(v) for r in rows for v in r)


def rms(rows: List[List[float]]) -> float:
    if not rows:
        return float("nan")
    vals = [v for r in rows for v in r]
    if not vals:
        return float("nan")
    return math.sqrt(sum(v * v for v in vals) / float(len(vals)))


def analyze_rt_csv(path: Optional[Path]) -> RtCsvMetrics:
    if path is None or not path.exists():
        return RtCsvMetrics()
    q_plan_send_max = 0.0
    dq_plan_out_max = 0.0
    dq_out_rows: List[List[float]] = []
    dt_rows: List[float] = []
    n = 0
    try:
        with path.open("r", newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            for row in rd:
                n += 1
                dt_rows.append(safe_float(row.get("dt", "0"), 0.0))
                qps = []
                dpo = []
                dq_out = []
                for i in range(6):
                    q_plan = safe_float(row.get(f"q_plan{i}", "nan"), float("nan"))
                    q_send = safe_float(row.get(f"q_send{i}", "nan"), float("nan"))
                    dq_plan = safe_float(row.get(f"dq_plan{i}", "nan"), float("nan"))
                    dq_out_i = safe_float(row.get(f"dq_out{i}", "nan"), float("nan"))
                    if math.isfinite(q_plan) and math.isfinite(q_send):
                        qps.append(abs(q_plan - q_send))
                    if math.isfinite(dq_plan) and math.isfinite(dq_out_i):
                        dpo.append(abs(dq_plan - dq_out_i))
                    if math.isfinite(dq_out_i):
                        dq_out.append(dq_out_i)
                    else:
                        dq_out.append(0.0)
                if qps:
                    q_plan_send_max = max(q_plan_send_max, max(qps))
                if dpo:
                    dq_plan_out_max = max(dq_plan_out_max, max(dpo))
                dq_out_rows.append(dq_out)
    except Exception:
        return RtCsvMetrics(path=str(path), rows=0)

    ddq_rows, dddq_rows = derive_acc_and_jerk(dq_out_rows, dt_rows)
    return RtCsvMetrics(
        path=str(path),
        rows=n,
        q_plan_send_max_abs=q_plan_send_max if n > 0 else float("nan"),
        dq_plan_out_max_abs=dq_plan_out_max if n > 0 else float("nan"),
        dq_out_peak_abs=peak_abs(dq_out_rows),
        ddq_out_peak_abs=peak_abs(ddq_rows),
        dddq_out_peak_abs=peak_abs(dddq_rows),
        dddq_out_rms=rms(dddq_rows),
    )


def run_motion(api: RobotApi,
               label: str,
               send_fn: Callable[[], str],
               target_q: Optional[List[float]],
               target_tcp: Optional[List[float]],
               q_pass_tol_rad: float,
               tcp_pos_pass_tol_m: float,
               tcp_rot_pass_tol_rad: float,
               timeout_s: float,
               scan_dirs: List[Path]) -> Dict:
    st0 = api.get_json("/api/state")
    q0, tcp0, _ = state_q_tcp(st0)
    t_cmd = now_ts()
    send_resp = ""
    send_ok = True
    reason = ""

    def send_once() -> Tuple[bool, str, str]:
        try:
            resp = send_fn()
            ok_local = (resp.strip().lower() == "ok")
            if ok_local:
                return True, resp, ""
            return False, resp, f"send_resp={resp}"
        except Exception as ex_local:
            return False, "", f"send_exception={ex_local}"

    arm_ok, arm_reason = ensure_hmi_armed(api, timeout_s=2.0)
    if not arm_ok:
        send_ok = False
        send_resp = ""
        reason = f"arm_not_ready:{arm_reason}"
    else:
        send_ok, send_resp, reason = send_once()
    if not send_ok:
        # Typical transient in HW autotest: motion command rejected with 409 while controller is latched in -9001.
        # Try one explicit recovery + one resend to avoid cascading full-case failures.
        recover_needed = ("409" in reason) or ("-9001" in reason)
        st_try = None
        if recover_needed:
            try:
                st_try = api.get_json("/api/state", timeout=1.0)
            except Exception:
                st_try = None
            if st_try is not None:
                if int(st_try.get("last_errno", 0)) != 0 or bool(st_try.get("e_stop_latched", False)):
                    ok_recover, recover_reason = recover_controller_ready(api)
                    if ok_recover:
                        send_ok, send_resp, reason2 = send_once()
                        if send_ok:
                            reason = ""
                        else:
                            reason = reason + " | retry_" + reason2
                    else:
                        reason = reason + " | recover_" + recover_reason

    done_ok = False
    saw_running = False
    st1 = st0
    if send_ok:
        done_ok, saw_running, st1, wait_reason = wait_motion_done(api, q0, tcp0, timeout_s=timeout_s)
        if not done_ok:
            reason = wait_reason

    q1, tcp1, running1 = state_q_tcp(st1)
    elapsed = now_ts() - t_cmd
    rt_csv = latest_rt_csv_after(scan_dirs, t_cmd)
    rt_metrics = analyze_rt_csv(rt_csv)

    row = {
        "label": label,
        "send_ok": int(send_ok),
        "ok": int(send_ok and done_ok),
        "saw_running": int(saw_running),
        "still_running": int(running1),
        "elapsed_s": elapsed,
        "reason": reason,
        "last_errno": int(st1.get("last_errno", 0)),
        "q0": q0,
        "q1": q1,
        "tcp0": tcp0,
        "tcp1": tcp1,
        "rt_csv": rt_metrics.path,
        "rt_rows": rt_metrics.rows,
        "q_plan_send_max_abs": rt_metrics.q_plan_send_max_abs,
        "dq_plan_out_max_abs": rt_metrics.dq_plan_out_max_abs,
        "dq_out_peak_abs": rt_metrics.dq_out_peak_abs,
        "ddq_out_peak_abs": rt_metrics.ddq_out_peak_abs,
        "dddq_out_peak_abs": rt_metrics.dddq_out_peak_abs,
        "dddq_out_rms": rt_metrics.dddq_out_rms,
    }

    if target_q is not None:
        row["target_q"] = target_q
        row["q_err_l2"] = vec_l2(q1, target_q)
        row["q_err_max"] = vec_max_abs_err(q1, target_q)
    else:
        row["target_q"] = [float("nan")] * 6
        row["q_err_l2"] = float("nan")
        row["q_err_max"] = float("nan")

    if target_tcp is not None:
        row["target_tcp"] = target_tcp
        row["tcp_pos_err_m"] = vec_l2(tcp1[:3], target_tcp[:3])
        row["tcp_rot_err_rad"] = vec_l2(tcp1[3:6], target_tcp[3:6])
    else:
        row["target_tcp"] = [float("nan")] * 6
        row["tcp_pos_err_m"] = float("nan")
        row["tcp_rot_err_rad"] = float("nan")

    # Quality gate: command is counted successful only when terminal error is acceptable.
    quality_ok = True
    quality_reasons = []
    if row["last_errno"] != 0:
        quality_ok = False
        quality_reasons.append(f"last_errno={row['last_errno']}")
    if target_q is not None and math.isfinite(float(row["q_err_max"])):
        if float(row["q_err_max"]) > q_pass_tol_rad:
            quality_ok = False
            quality_reasons.append(
                f"q_err_max={float(row['q_err_max']):.6f}>tol={q_pass_tol_rad:.6f}"
            )
    if target_tcp is not None and math.isfinite(float(row["tcp_pos_err_m"])):
        if float(row["tcp_pos_err_m"]) > tcp_pos_pass_tol_m:
            quality_ok = False
            quality_reasons.append(
                f"tcp_pos_err={float(row['tcp_pos_err_m']):.6f}>tol={tcp_pos_pass_tol_m:.6f}"
            )
    if target_tcp is not None and math.isfinite(float(row["tcp_rot_err_rad"])):
        if float(row["tcp_rot_err_rad"]) > tcp_rot_pass_tol_rad:
            quality_ok = False
            quality_reasons.append(
                f"tcp_rot_err={float(row['tcp_rot_err_rad']):.6f}>tol={tcp_rot_pass_tol_rad:.6f}"
            )
    if not quality_ok:
        row["ok"] = 0
        if row["reason"]:
            row["reason"] = row["reason"] + " | " + ";".join(quality_reasons)
        else:
            row["reason"] = ";".join(quality_reasons)
    return row


def summarize_mode(rows: List[Dict], mode: str) -> Dict:
    m = [r for r in rows if r["mode"] == mode]
    if not m:
        return {"mode": mode, "attempts": 0, "success": 0}
    success = [r for r in m if r["ok"] == 1]
    def mean_or_nan(key: str) -> float:
        vals = [float(r[key]) for r in success if math.isfinite(float(r[key]))]
        return float("nan") if not vals else statistics.fmean(vals)
    return {
        "mode": mode,
        "attempts": len(m),
        "success": len(success),
        "success_rate_pct": 100.0 * len(success) / float(len(m)),
        "elapsed_s_mean": mean_or_nan("elapsed_s"),
        "q_err_max_mean": mean_or_nan("q_err_max"),
        "tcp_pos_err_m_mean": mean_or_nan("tcp_pos_err_m"),
        "q_plan_send_max_abs_mean": mean_or_nan("q_plan_send_max_abs"),
        "dq_plan_out_max_abs_mean": mean_or_nan("dq_plan_out_max_abs"),
        "dddq_out_peak_abs_mean": mean_or_nan("dddq_out_peak_abs"),
    }


def save_attempts_csv(rows: List[Dict], out_csv: Path):
    fields = [
        "idx", "mode", "joint", "sign", "step_deg",
        "ok", "send_ok", "saw_running", "still_running",
        "elapsed_s", "reason",
        "q_err_l2", "q_err_max",
        "tcp_pos_err_m", "tcp_rot_err_rad",
        "q_plan_send_max_abs", "dq_plan_out_max_abs",
        "dq_out_peak_abs", "ddq_out_peak_abs", "dddq_out_peak_abs", "dddq_out_rms",
        "rt_rows", "rt_csv",
        "target_q0", "target_q1", "target_q2", "target_q3", "target_q4", "target_q5",
        "target_tcp0", "target_tcp1", "target_tcp2", "target_tcp3", "target_tcp4", "target_tcp5",
        "final_q0", "final_q1", "final_q2", "final_q3", "final_q4", "final_q5",
        "final_tcp0", "final_tcp1", "final_tcp2", "final_tcp3", "final_tcp4", "final_tcp5",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            rec = {k: r.get(k, "") for k in fields}
            tq = r.get("target_q", [float("nan")] * 6)
            tp = r.get("target_tcp", [float("nan")] * 6)
            q1 = r.get("q1", [float("nan")] * 6)
            p1 = r.get("tcp1", [float("nan")] * 6)
            for i in range(6):
                rec[f"target_q{i}"] = tq[i]
                rec[f"target_tcp{i}"] = tp[i]
                rec[f"final_q{i}"] = q1[i]
                rec[f"final_tcp{i}"] = p1[i]
            w.writerow(rec)


def save_markdown_report(rows: List[Dict], summaries: List[Dict], out_md: Path, q_base: List[float], step_deg: float):
    lines = []
    lines.append("# HMI 实机自动测试报告（PTP / MoveJ / MoveL）")
    lines.append("")
    lines.append(f"- 测试时间: `{time.strftime('%Y-%m-%d %H:%M:%S')}`")
    lines.append(f"- 基准关节（rad）: `{', '.join(f'{v:.6f}' for v in q_base)}`")
    lines.append(f"- 扫描范围: 每关节 `±{step_deg:.1f} deg`")
    lines.append(f"- 总样本: `{len(rows)}`")
    lines.append("")
    lines.append("## 模式汇总")
    lines.append("")
    lines.append("| Mode | Attempts | Success | Success Rate | Mean Time(s) | Mean q_err_max(rad) | Mean tcp_pos_err(m) | Mean |q_plan-q_send| | Mean |dq_plan-dq_out| | Mean dddq_peak |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in summaries:
        lines.append(
            f"| {s['mode']} | {s['attempts']} | {s['success']} | "
            f"{s.get('success_rate_pct', float('nan')):.2f}% | "
            f"{s.get('elapsed_s_mean', float('nan')):.4f} | "
            f"{s.get('q_err_max_mean', float('nan')):.6f} | "
            f"{s.get('tcp_pos_err_m_mean', float('nan')):.6f} | "
            f"{s.get('q_plan_send_max_abs_mean', float('nan')):.6f} | "
            f"{s.get('dq_plan_out_max_abs_mean', float('nan')):.6f} | "
            f"{s.get('dddq_out_peak_abs_mean', float('nan')):.6f} |"
        )
    lines.append("")
    lines.append("## 失败明细")
    lines.append("")
    fail = [r for r in rows if r.get("ok", 0) != 1]
    if not fail:
        lines.append("- 无失败样本。")
    else:
        lines.append("| idx | mode | joint | sign | reason |")
        lines.append("|---:|---|---:|---:|---|")
        for r in fail:
            lines.append(f"| {r.get('idx')} | {r.get('mode')} | {r.get('joint')} | {r.get('sign')} | {r.get('reason','')} |")
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def try_plot(rows: List[Dict], out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    modes = ["PTP", "MoveJ", "MoveL"]
    attempts = [sum(1 for r in rows if r["mode"] == m) for m in modes]
    success = [sum(1 for r in rows if r["mode"] == m and r["ok"] == 1) for m in modes]
    success_rate = [(100.0 * s / a) if a > 0 else 0.0 for s, a in zip(success, attempts)]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(modes, success_rate, color=["#1f77b4", "#2ca02c", "#d62728"])
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0.0, 100.0)
    ax.set_title("PTP / MoveJ / MoveL Success Rate")
    for i, v in enumerate(success_rate):
        ax.text(i, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "success_rate_by_mode.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for m, c in zip(modes, ["#1f77b4", "#2ca02c", "#d62728"]):
        subset = [r for r in rows if r["mode"] == m and r["ok"] == 1 and math.isfinite(float(r["q_plan_send_max_abs"]))]
        x = [r["idx"] for r in subset]
        y1 = [r["q_plan_send_max_abs"] for r in subset]
        y2 = [r["dq_plan_out_max_abs"] for r in subset]
        axes[0].plot(x, y1, marker="o", linestyle="-", linewidth=1.1, markersize=3, color=c, label=m)
        axes[1].plot(x, y2, marker="o", linestyle="-", linewidth=1.1, markersize=3, color=c, label=m)
    axes[0].set_title("|q_plan - q_send| max")
    axes[1].set_title("|dq_plan - dq_out| max")
    axes[0].set_xlabel("Sample idx")
    axes[1].set_xlabel("Sample idx")
    axes[0].set_ylabel("rad")
    axes[1].set_ylabel("rad/s")
    axes[0].legend(loc="best", fontsize=9)
    axes[1].legend(loc="best", fontsize=9)
    fig.savefig(out_dir / "plan_send_consistency.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for m, c in zip(modes, ["#1f77b4", "#2ca02c", "#d62728"]):
        subset = [r for r in rows if r["mode"] == m and r["ok"] == 1 and math.isfinite(float(r["dddq_out_peak_abs"]))]
        x = [r["idx"] for r in subset]
        y = [r["dddq_out_peak_abs"] for r in subset]
        ax.plot(x, y, marker="o", linestyle="-", linewidth=1.1, markersize=3, color=c, label=m)
    ax.set_xlabel("Sample idx")
    ax.set_ylabel("peak |dddq_out|")
    ax.set_title("Jerk Proxy (from dq_out finite difference)")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "jerk_proxy_by_sample.png", dpi=150)
    plt.close(fig)


def q_with_joint_step(q_base: List[float], joint_idx: int, sign: int, step_deg: float) -> List[float]:
    q = list(q_base)
    q[joint_idx] += sign * math.radians(step_deg)
    return q


def main():
    ap = argparse.ArgumentParser(description="实机自动测试：在当前关节附近做 ±30deg 的 PTP / MoveJ / MoveL 测试并输出评估报告。")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--out-dir", default="runtime_records/test_outputs/hw_autotest_ptp_movej_movel")
    ap.add_argument("--step-deg", type=float, default=30.0)
    ap.add_argument("--timeout-s", type=float, default=25.0)
    ap.add_argument("--idle-timeout-s", type=float, default=8.0)
    ap.add_argument("--speed-pct", type=int, default=20, help="HMI speed percent [10,100], default=20")
    ap.add_argument("--q-pass-tol-rad", type=float, default=0.03, help="Joint mode pass tolerance on max abs joint error.")
    ap.add_argument("--tcp-pos-pass-tol-m", type=float, default=0.02, help="MoveL pass tolerance on TCP position error.")
    ap.add_argument("--tcp-rot-pass-tol-rad", type=float, default=0.20, help="MoveL pass tolerance on TCP orientation error.")
    ap.add_argument("--joints", default="1,2,3,4,5,6", help="1-based joint list, e.g. 1,2,3")
    ap.add_argument("--skip-movel", action="store_true")
    ap.add_argument("--skip-ptp", action="store_true")
    ap.add_argument("--skip-movej", action="store_true")
    ap.add_argument("--stop-on-fail", action="store_true", help="Stop whole test immediately on any failed motion.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scan_dirs = [
        Path("runtime_records/test_outputs"),
        Path("."),
        Path("build"),
        Path("src/robot/build"),
    ]

    api = RobotApi(args.base_url)

    # Ensure HMI source and run gate are enabled.
    print("POST /api/src?m=hmi ->", api.post_text("/api/src?m=hmi"))
    ok_recover_boot, recover_boot_reason = recover_controller_ready(api)
    if ok_recover_boot:
        print("RECOVER -> ready")
    else:
        print(f"RECOVER -> skip ({recover_boot_reason})")
    try:
        print("POST /api/start ->", api.post_text("/api/start"))
    except urllib.error.HTTPError as e:
        if e.code == 409:
            print("POST /api/start -> already running (409), continue")
        else:
            raise
    arm_boot_ok, arm_boot_reason = ensure_hmi_armed(api, timeout_s=2.5)
    if not arm_boot_ok:
        raise SystemExit(f"controller not armed for HMI motion: {arm_boot_reason}")
    speed_pct = max(10, min(100, int(args.speed_pct)))
    print(f"POST /api/speed_pct?v={speed_pct} ->", api.post_text(f"/api/speed_pct?v={speed_pct}"))
    idle_ok, st = wait_idle_stable(api, args.idle_timeout_s)
    if not idle_ok:
        raise SystemExit("controller is not idle-stable before test")

    q_base, tcp_base, _ = state_q_tcp(st)
    print("base q(rad):", ", ".join(f"{v:.6f}" for v in q_base))
    print("base tcp:", ", ".join(f"{v:.6f}" for v in tcp_base))

    joints_1b = []
    for tok in args.joints.split(","):
        tok = tok.strip()
        if not tok:
            continue
        j = int(tok)
        if j < 1 or j > 6:
            raise SystemExit(f"invalid joint index: {j}")
        if j not in joints_1b:
            joints_1b.append(j)
    joints_1b.sort()

    cases = []
    for j1 in joints_1b:
        for sign in (-1, 1):
            q_tgt = q_with_joint_step(q_base, j1 - 1, sign, args.step_deg)
            cases.append({"joint": j1, "sign": sign, "q_target": q_tgt})

    rows: List[Dict] = []
    idx = 0

    def send_movej(q: List[float]) -> str:
        return api.post_text("/api/movej?q=" + urllib.parse.quote(fmt_csv6(q), safe=",.-+eE"))

    def send_case101(q: List[float]) -> str:
        r1 = api.post_text("/api/debug_target?fmt=joint&q=" + urllib.parse.quote(fmt_csv6(q), safe=",.-+eE"))
        if r1.strip().lower() != "ok":
            return f"debug_target_fail:{r1}"
        return api.post_text("/api/plc?cmd=101")

    def send_movel(p: List[float]) -> str:
        return api.post_text("/api/movel?p=" + urllib.parse.quote(fmt_csv6(p), safe=",.-+eE"))

    movel_targets: Dict[Tuple[int, int], Optional[List[float]]] = {}
    if not args.skip_movel:
        # Build MoveL targets by actual robot pose at q_target
        # (MoveJ to target -> read tcp -> back to base).
        for c in cases:
            key = (c["joint"], c["sign"])
            print(f"[PREP] J{c['joint']} sign={c['sign']} -> capturing MoveL target pose")
            prep_go = run_motion(api, "PREP_MOVEJ_TO_TARGET",
                                 send_fn=lambda q=c["q_target"]: send_movej(q),
                                 target_q=c["q_target"], target_tcp=None,
                                 q_pass_tol_rad=args.q_pass_tol_rad,
                                 tcp_pos_pass_tol_m=args.tcp_pos_pass_tol_m,
                                 tcp_rot_pass_tol_rad=args.tcp_rot_pass_tol_rad,
                                 timeout_s=args.timeout_s, scan_dirs=scan_dirs)
            if prep_go["ok"] != 1:
                movel_targets[key] = None
                print(f"[PREP] failed to reach q_target, reason={prep_go['reason']}")
                _ = run_motion(api, "PREP_RETURN_BASE_AFTER_FAIL",
                               send_fn=lambda q=q_base: send_movej(q),
                               target_q=q_base, target_tcp=None,
                               q_pass_tol_rad=args.q_pass_tol_rad,
                               tcp_pos_pass_tol_m=args.tcp_pos_pass_tol_m,
                               tcp_rot_pass_tol_rad=args.tcp_rot_pass_tol_rad,
                               timeout_s=args.timeout_s, scan_dirs=scan_dirs)
                continue
            st_mid = api.get_json("/api/state")
            _, tcp_mid, _ = state_q_tcp(st_mid)
            movel_targets[key] = tcp_mid
            prep_back = run_motion(api, "PREP_RETURN_BASE",
                                   send_fn=lambda q=q_base: send_movej(q),
                                   target_q=q_base, target_tcp=None,
                                   q_pass_tol_rad=args.q_pass_tol_rad,
                                   tcp_pos_pass_tol_m=args.tcp_pos_pass_tol_m,
                                   tcp_rot_pass_tol_rad=args.tcp_rot_pass_tol_rad,
                                   timeout_s=args.timeout_s, scan_dirs=scan_dirs)
            if prep_back["ok"] != 1:
                print(f"[PREP] return base failed, reason={prep_back['reason']}")
                raise SystemExit("failed to return base during MoveL target capture")
            time.sleep(0.15)

    # Main test loop
    for c in cases:
        joint = c["joint"]
        sign = c["sign"]
        q_tgt = c["q_target"]
        sgn_txt = "+" if sign > 0 else "-"
        print(f"[CASE] J{joint} {sgn_txt}{args.step_deg:.1f}deg")

        # PTP (case 101)
        if not args.skip_ptp:
            idx += 1
            r = run_motion(api, "PTP_case101",
                           send_fn=lambda q=q_tgt: send_case101(q),
                           target_q=q_tgt, target_tcp=None,
                           q_pass_tol_rad=args.q_pass_tol_rad,
                           tcp_pos_pass_tol_m=args.tcp_pos_pass_tol_m,
                           tcp_rot_pass_tol_rad=args.tcp_rot_pass_tol_rad,
                           timeout_s=args.timeout_s, scan_dirs=scan_dirs)
            r.update({"idx": idx, "mode": "PTP", "joint": joint, "sign": sign, "step_deg": args.step_deg})
            rows.append(r)
            print(f"  [PTP] ok={r['ok']} elapsed={r['elapsed_s']:.3f}s q_err_max={r['q_err_max']:.6f} reason={r['reason']}")
            if args.stop_on_fail and r["ok"] != 1:
                raise SystemExit("PTP failed and --stop-on-fail is set.")
            rb = run_motion(api, "RETURN_BASE_AFTER_PTP",
                            send_fn=lambda q=q_base: send_movej(q),
                            target_q=q_base, target_tcp=None,
                            q_pass_tol_rad=args.q_pass_tol_rad,
                            tcp_pos_pass_tol_m=args.tcp_pos_pass_tol_m,
                            tcp_rot_pass_tol_rad=args.tcp_rot_pass_tol_rad,
                            timeout_s=args.timeout_s, scan_dirs=scan_dirs)
            if rb["ok"] != 1:
                raise SystemExit(f"failed to return base after PTP: {rb['reason']}")
            time.sleep(0.15)

        # MoveJ (/api/movej)
        if not args.skip_movej:
            idx += 1
            r = run_motion(api, "MoveJ_hmi",
                           send_fn=lambda q=q_tgt: send_movej(q),
                           target_q=q_tgt, target_tcp=None,
                           q_pass_tol_rad=args.q_pass_tol_rad,
                           tcp_pos_pass_tol_m=args.tcp_pos_pass_tol_m,
                           tcp_rot_pass_tol_rad=args.tcp_rot_pass_tol_rad,
                           timeout_s=args.timeout_s, scan_dirs=scan_dirs)
            r.update({"idx": idx, "mode": "MoveJ", "joint": joint, "sign": sign, "step_deg": args.step_deg})
            rows.append(r)
            print(f"  [MoveJ] ok={r['ok']} elapsed={r['elapsed_s']:.3f}s q_err_max={r['q_err_max']:.6f} reason={r['reason']}")
            if args.stop_on_fail and r["ok"] != 1:
                raise SystemExit("MoveJ failed and --stop-on-fail is set.")
            rb = run_motion(api, "RETURN_BASE_AFTER_MOVEJ",
                            send_fn=lambda q=q_base: send_movej(q),
                            target_q=q_base, target_tcp=None,
                            q_pass_tol_rad=args.q_pass_tol_rad,
                            tcp_pos_pass_tol_m=args.tcp_pos_pass_tol_m,
                            tcp_rot_pass_tol_rad=args.tcp_rot_pass_tol_rad,
                            timeout_s=args.timeout_s, scan_dirs=scan_dirs)
            if rb["ok"] != 1:
                raise SystemExit(f"failed to return base after MoveJ: {rb['reason']}")
            time.sleep(0.15)

        # MoveL (/api/movel) to pose captured from q_target
        if not args.skip_movel:
            idx += 1
            p_tgt = movel_targets.get((joint, sign))
            if p_tgt is None:
                r = {
                    "idx": idx, "mode": "MoveL", "joint": joint, "sign": sign, "step_deg": args.step_deg,
                    "label": "MoveL_hmi", "send_ok": 0, "ok": 0, "saw_running": 0, "still_running": 0,
                    "elapsed_s": 0.0, "reason": "skip_no_reachable_pose_target",
                    "target_q": [float("nan")] * 6, "target_tcp": [float("nan")] * 6,
                    "q1": api.get_json("/api/state").get("q", [float("nan")] * 6),
                    "tcp1": api.get_json("/api/state").get("tcp", [float("nan")] * 6),
                    "q_err_l2": float("nan"), "q_err_max": float("nan"),
                    "tcp_pos_err_m": float("nan"), "tcp_rot_err_rad": float("nan"),
                    "rt_csv": "", "rt_rows": 0,
                    "q_plan_send_max_abs": float("nan"), "dq_plan_out_max_abs": float("nan"),
                    "dq_out_peak_abs": float("nan"), "ddq_out_peak_abs": float("nan"),
                    "dddq_out_peak_abs": float("nan"), "dddq_out_rms": float("nan"),
                }
                rows.append(r)
                print("  [MoveL] skipped (no reachable pose target from prep)")
            else:
                r = run_motion(api, "MoveL_hmi",
                               send_fn=lambda p=p_tgt: send_movel(p),
                               target_q=None, target_tcp=p_tgt,
                               q_pass_tol_rad=args.q_pass_tol_rad,
                               tcp_pos_pass_tol_m=args.tcp_pos_pass_tol_m,
                               tcp_rot_pass_tol_rad=args.tcp_rot_pass_tol_rad,
                               timeout_s=args.timeout_s, scan_dirs=scan_dirs)
                r.update({"idx": idx, "mode": "MoveL", "joint": joint, "sign": sign, "step_deg": args.step_deg})
                rows.append(r)
                print(f"  [MoveL] ok={r['ok']} elapsed={r['elapsed_s']:.3f}s tcp_pos_err={r['tcp_pos_err_m']:.6f} reason={r['reason']}")
                if args.stop_on_fail and r["ok"] != 1:
                    raise SystemExit("MoveL failed and --stop-on-fail is set.")
            rb = run_motion(api, "RETURN_BASE_AFTER_MOVEL",
                            send_fn=lambda q=q_base: send_movej(q),
                            target_q=q_base, target_tcp=None,
                            q_pass_tol_rad=args.q_pass_tol_rad,
                            tcp_pos_pass_tol_m=args.tcp_pos_pass_tol_m,
                            tcp_rot_pass_tol_rad=args.tcp_rot_pass_tol_rad,
                            timeout_s=args.timeout_s, scan_dirs=scan_dirs)
            if rb["ok"] != 1:
                raise SystemExit(f"failed to return base after MoveL: {rb['reason']}")
            time.sleep(0.15)

    # Final stop gate (does not power down drives; just matches HMI stop semantics).
    try:
        print("POST /api/stop ->", api.post_text("/api/stop"))
    except Exception:
        pass

    out_csv = out_dir / "hw_autotest_ptp_movej_movel_results.csv"
    save_attempts_csv(rows, out_csv)
    summaries = [summarize_mode(rows, m) for m in ("PTP", "MoveJ", "MoveL")]

    out_json = out_dir / "hw_autotest_ptp_movej_movel_summary.json"
    out_json.write_text(json.dumps({"summaries": summaries}, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md = out_dir / "hw_autotest_ptp_movej_movel_report.md"
    save_markdown_report(rows, summaries, out_md, q_base, args.step_deg)
    try_plot(rows, out_dir)

    print("")
    print("=== SUMMARY ===")
    for s in summaries:
        if s["attempts"] == 0:
            print(f"{s['mode']}: no attempts")
            continue
        print(
            f"{s['mode']}: attempts={s['attempts']} success={s['success']} "
            f"success_rate={s['success_rate_pct']:.2f}% "
            f"mean_time={s['elapsed_s_mean']:.3f}s "
            f"mean_q_err_max={s['q_err_max_mean']:.6f} "
            f"mean_tcp_pos_err={s['tcp_pos_err_m_mean']:.6f}"
        )
    print("results csv:", out_csv)
    print("report md:", out_md)
    print("summary json:", out_json)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted by user.")
