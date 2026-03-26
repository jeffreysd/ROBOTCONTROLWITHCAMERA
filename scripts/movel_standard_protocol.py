#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def build_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def now_s() -> float:
    return time.time()


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def norm3(v: Sequence[float]) -> float:
    return float(math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))


def vec_sub(a: Sequence[float], b: Sequence[float]) -> List[float]:
    return [float(x - y) for x, y in zip(a, b)]


def vec_add(a: Sequence[float], b: Sequence[float]) -> List[float]:
    return [float(x + y) for x, y in zip(a, b)]


def vec_scale(a: Sequence[float], s: float) -> List[float]:
    return [float(s * x) for x in a]


def unit(v: Sequence[float]) -> List[float]:
    n = norm3(v)
    if n <= 1e-12:
        return [1.0, 0.0, 0.0]
    return [float(v[0] / n), float(v[1] / n), float(v[2] / n)]


def parse_csv_header(path: Path) -> List[str]:
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        return next(reader)


def load_csv_columns(path: Path) -> Dict[str, np.ndarray]:
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError(f"empty csv: {path}")
    out: Dict[str, np.ndarray] = {}
    for k in reader.fieldnames or []:
        out[k] = np.asarray([float(r[k]) for r in rows], dtype=float)
    return out


def regularize_t(t: np.ndarray) -> np.ndarray:
    if t.size <= 1:
        return t.copy()
    dt = np.diff(t)
    pos = dt[dt > 1e-9]
    if pos.size == 0:
        return t.copy()
    dt_med = float(np.median(pos))
    dt_floor = max(1e-4, 0.25 * dt_med)
    out = np.empty_like(t)
    out[0] = t[0]
    for i in range(1, t.size):
        out[i] = out[i - 1] + max(t[i] - t[i - 1], dt_floor)
    return out


def speed_metrics(speed: np.ndarray) -> Dict[str, float]:
    if speed.size < 8:
        return {
            "speed_mean_mid": float("nan"),
            "speed_cv_mid": float("nan"),
            "speed_ripple_mid": float("nan"),
            "steady_ratio_mid": float("nan"),
        }
    n = speed.size
    lo = int(0.10 * n)
    hi = int(0.90 * n)
    if hi - lo < 6:
        lo, hi = 1, n - 1
    s = speed[lo:hi]
    if s.size < 6:
        return {
            "speed_mean_mid": float("nan"),
            "speed_cv_mid": float("nan"),
            "speed_ripple_mid": float("nan"),
            "steady_ratio_mid": float("nan"),
        }
    mean = float(np.mean(s))
    med = float(np.median(s))
    if not np.isfinite(mean) or not np.isfinite(med) or med <= 1e-9:
        return {
            "speed_mean_mid": mean,
            "speed_cv_mid": float("nan"),
            "speed_ripple_mid": float("nan"),
            "steady_ratio_mid": float("nan"),
        }
    q80 = float(np.quantile(s, 0.80))
    cruise_ref = max(1e-9, max(med, q80))
    band = 0.06 * cruise_ref
    in_band = (s >= (cruise_ref - band)) & (s <= (cruise_ref + band))
    best = 0
    run = 0
    for x in in_band:
        if x:
            run += 1
            if run > best:
                best = run
        else:
            run = 0
    steady_ratio = float(best) / max(1.0, float(s.size))
    cv = float(np.std(s)) / max(1e-9, mean)
    p05 = float(np.quantile(s, 0.05))
    p95 = float(np.quantile(s, 0.95))
    ripple = max(0.0, 0.5 * (p95 - p05) / max(1e-9, med))
    return {
        "speed_mean_mid": mean,
        "speed_cv_mid": cv,
        "speed_ripple_mid": ripple,
        "steady_ratio_mid": steady_ratio,
    }


def line_metrics(path_xyz: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> Dict[str, float]:
    line = p1 - p0
    line_len = float(np.linalg.norm(line))
    if line_len < 1e-12:
        return {
            "line_len_m": line_len,
            "path_len_m": 0.0,
            "max_line_dev_m": 0.0,
            "mean_line_dev_m": 0.0,
            "end_pos_err_m": float(np.linalg.norm(path_xyz[-1] - p1)),
            "path_ratio": 0.0,
            "progress_m": 0.0,
        }
    d = line / line_len
    rel = path_xyz - p0[None, :]
    proj = rel @ d
    closest = p0[None, :] + np.outer(proj, d)
    dev = np.linalg.norm(path_xyz - closest, axis=1)
    seg = np.diff(path_xyz, axis=0)
    path_len = float(np.sum(np.linalg.norm(seg, axis=1)))
    progress = float((path_xyz[-1] - p0) @ d)
    return {
        "line_len_m": line_len,
        "path_len_m": path_len,
        "max_line_dev_m": float(np.max(dev)),
        "mean_line_dev_m": float(np.mean(dev)),
        "end_pos_err_m": float(np.linalg.norm(path_xyz[-1] - p1)),
        "path_ratio": path_len / max(1e-9, line_len),
        "progress_m": progress,
    }


def analyze_trace(tcp_csv: Path, p0: Sequence[float], p1: Sequence[float]) -> Dict[str, float]:
    cols = load_csv_columns(tcp_csv)
    t = cols["t"]
    m = cols["motion_active"] > 0.5 if "motion_active" in cols else np.ones_like(t, dtype=bool)
    if np.sum(m) < 3:
        m = np.ones_like(t, dtype=bool)
    t = t[m]
    t = t - t[0]
    t_reg = regularize_t(t)
    xyz = np.column_stack([cols[f"pose_meas{i}"][m] for i in range(3)])
    rpy = np.column_stack([cols[f"pose_meas{i}"][m] for i in range(3, 6)])
    v = np.gradient(xyz, t_reg, axis=0, edge_order=1)
    a = np.gradient(v, t_reg, axis=0, edge_order=1)
    j = np.gradient(a, t_reg, axis=0, edge_order=1)
    speed = np.linalg.norm(v, axis=1)
    accel = np.linalg.norm(a, axis=1)
    jerk = np.linalg.norm(j, axis=1)
    lm = line_metrics(xyz, np.asarray(p0, dtype=float), np.asarray(p1, dtype=float))
    sm = speed_metrics(speed)
    return {
        **lm,
        **sm,
        "duration_s": float(t[-1]) if t.size else 0.0,
        "speed_peak_m_s": float(np.max(speed)) if speed.size else 0.0,
        "acc_peak_m_s2": float(np.max(accel)) if accel.size else 0.0,
        "jerk_peak_m_s3": float(np.max(jerk)) if jerk.size else 0.0,
        "end_rot_err_deg": float(np.linalg.norm(rpy[-1] - np.asarray([0, 0, 0])) * 180.0 / math.pi)
        if rpy.size
        else float("nan"),
    }


def latest_trace_after(root: Path, t_after: float) -> Optional[Path]:
    cands = [p for p in root.glob("rt_trajectory_*.csv") if p.is_file() and p.stat().st_mtime >= t_after - 0.5]
    if not cands:
        return None
    cands.sort(key=lambda p: p.stat().st_mtime)
    return cands[-1]


@dataclass
class Thresholds:
    line_dev_mm: float = 1.0
    end_pos_mm: float = 0.2
    speed_cv_mid: float = 0.005
    speed_ripple_mid: float = 0.005
    steady_ratio_mid: float = 0.30
    progress_ratio_min: float = 0.90
    tcp_speed_cap_m_s: float = 0.015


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


def state_ready(st: Dict) -> bool:
    return bool(st.get("feedback_ready", False)) and bool(st.get("motion_ready", False)) and not bool(st.get("e_stop_latched", False))


def wait_ready(api: RobotApi, timeout_s: float) -> Tuple[bool, Dict]:
    t0 = now_s()
    last = api.get_json("/api/state")
    while now_s() - t0 <= timeout_s:
        st = api.get_json("/api/state")
        last = st
        if state_ready(st):
            return True, st
        time.sleep(0.05)
    return False, last


def wait_idle_stable(api: RobotApi, timeout_s: float, stable_s: float = 0.25) -> Tuple[bool, Dict]:
    t0 = now_s()
    idle_since = None
    last = api.get_json("/api/state")
    while now_s() - t0 <= timeout_s:
        st = api.get_json("/api/state")
        last = st
        # Align completion judgment with actual executor state, not only UI running flag.
        running = (
            bool(st.get("running", False))
            or bool(st.get("motion_active", False))
            or bool(st.get("motion_pending", False))
        )
        jog = bool(st.get("jog_active", False))
        now = now_s()
        if (not running) and (not jog):
            if idle_since is None:
                idle_since = now
            if now - idle_since >= stable_s:
                return True, st
        else:
            idle_since = None
        time.sleep(0.05)
    return False, last


def wait_motion_done(api: RobotApi,
                     timeout_s: float,
                     center_xyz: Sequence[float],
                     workspace_half_span_m: float) -> Tuple[bool, bool, Optional[float], Dict, str]:
    t0 = now_s()
    saw_running = False
    run_start = None
    idle_since = None
    last = api.get_json("/api/state")
    while now_s() - t0 <= timeout_s:
        st = api.get_json("/api/state")
        last = st
        tcp = st.get("tcp", [0.0] * 6)
        off = [float(tcp[i]) - float(center_xyz[i]) for i in range(3)]
        if max(abs(x) for x in off) > workspace_half_span_m + 1e-3:
            try:
                api.post_text("/api/hmi_stop")
            except Exception:
                pass
            return False, saw_running, run_start, st, "workspace_violation_stop"
        running = bool(st.get("running", False))
        if running:
            if not saw_running:
                run_start = now_s()
            saw_running = True
            idle_since = None
        else:
            if saw_running:
                if idle_since is None:
                    idle_since = now_s()
                if now_s() - idle_since >= 0.25:
                    return True, True, run_start, st, ""
        time.sleep(0.05)
    if not saw_running:
        return False, False, run_start, last, "timeout_no_running_edge"
    return False, True, run_start, last, "timeout_not_stable_idle"


def generate_targets(center_xyz: Sequence[float],
                     n: int,
                     step_m: float,
                     half_span_m: float,
                     seed: int) -> List[List[float]]:
    random.seed(seed)
    dirs = [
        [1, 0, 0], [-1, 0, 0],
        [0, 1, 0], [0, -1, 0],
        [0, 0, 1], [0, 0, -1],
        [1, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0],
        [1, 0, 1], [1, 0, -1], [-1, 0, 1], [-1, 0, -1],
        [0, 1, 1], [0, 1, -1], [0, -1, 1], [0, -1, -1],
    ]
    off = [0.0, 0.0, 0.0]
    out: List[List[float]] = []
    for i in range(n):
        if i < len(dirs):
            d = unit(dirs[i])
            amp = step_m
        else:
            d = unit([random.uniform(-1.0, 1.0) for _ in range(3)])
            amp = random.uniform(0.6 * step_m, step_m)
        cand = vec_add(off, vec_scale(d, amp))
        cand = [clamp(v, -half_span_m, half_span_m) for v in cand]
        # Keep small oscillatory moves away from numeric dead-zone.
        if norm3(vec_sub(cand, off)) < 0.015:
            d2 = unit([random.uniform(-1.0, 1.0) for _ in range(3)])
            cand = vec_add(off, vec_scale(d2, step_m))
            cand = [clamp(v, -half_span_m, half_span_m) for v in cand]
        off = cand
        out.append(vec_add(center_xyz, off))
    return out


def write_rows_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    if not rows:
        return
    keys: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def safe_float(v: float) -> float:
    try:
        x = float(v)
    except Exception:
        return float("nan")
    return x if np.isfinite(x) else float("nan")


def summarize(rows: List[Dict[str, float]], thr: Thresholds) -> Dict[str, float]:
    if not rows:
        return {}
    ok = np.asarray([float(r["ok"]) for r in rows], dtype=float)
    success_rate = float(np.mean(ok))
    line = np.asarray([safe_float(r["max_line_dev_m"]) for r in rows], dtype=float)
    endp = np.asarray([safe_float(r["end_pos_err_m"]) for r in rows], dtype=float)
    cv = np.asarray([safe_float(r["speed_cv_mid"]) for r in rows], dtype=float)
    ripple = np.asarray([safe_float(r["speed_ripple_mid"]) for r in rows], dtype=float)
    steady = np.asarray([safe_float(r["steady_ratio_mid"]) for r in rows], dtype=float)
    vpk = np.asarray([safe_float(r["speed_peak_m_s"]) for r in rows], dtype=float)
    lat = np.asarray([safe_float(r["plan_latency_s"]) for r in rows], dtype=float)
    dur = np.asarray([safe_float(r["motion_duration_s"]) for r in rows], dtype=float)

    def p95(a: np.ndarray) -> float:
        a = a[np.isfinite(a)]
        return float(np.percentile(a, 95)) if a.size else float("nan")

    def p50(a: np.ndarray) -> float:
        a = a[np.isfinite(a)]
        return float(np.percentile(a, 50)) if a.size else float("nan")

    quality_pass = 0
    speed_cap_viol = 0
    for r in rows:
        if float(r["speed_peak_m_s"]) > thr.tcp_speed_cap_m_s + 1e-6:
            speed_cap_viol += 1
        if (
            r["ok"] == 1
            and 1000.0 * float(r["max_line_dev_m"]) <= thr.line_dev_mm
            and 1000.0 * float(r["end_pos_err_m"]) <= thr.end_pos_mm
            and float(r["speed_cv_mid"]) <= thr.speed_cv_mid
            and float(r["speed_ripple_mid"]) <= thr.speed_ripple_mid
            and float(r["steady_ratio_mid"]) >= thr.steady_ratio_mid
            and float(r["progress_ratio"]) >= thr.progress_ratio_min
            and float(r["speed_peak_m_s"]) <= thr.tcp_speed_cap_m_s + 1e-6
        ):
            quality_pass += 1

    return {
        "count": float(len(rows)),
        "success_rate": success_rate,
        "quality_pass_rate": float(quality_pass) / max(1.0, float(len(rows))),
        "line_dev_mm_p95": p95(line) * 1000.0,
        "end_pos_mm_p95": p95(endp) * 1000.0,
        "speed_cv_mid_p95": p95(cv),
        "speed_ripple_mid_p95": p95(ripple),
        "steady_ratio_mid_p50": p50(steady),
        "tcp_speed_peak_m_s_p95": p95(vpk),
        "tcp_speed_cap_violation_rate": float(speed_cap_viol) / max(1.0, float(len(rows))),
        "plan_latency_ms_p95": p95(lat) * 1000.0,
        "motion_duration_s_p95": p95(dur),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Standardized bounded MoveL validation protocol via /api/hmi_base (case102)."
    )
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--out-root", default="analysis/movel_standard_protocol")
    ap.add_argument("--workspace-half-span-m", type=float, default=0.5)
    ap.add_argument("--step-m", type=float, default=0.05)
    ap.add_argument("--num-cases", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20260325)
    ap.add_argument("--speed-pct", type=int, default=20)
    ap.add_argument("--tcp-speed-cap-m-s", type=float, default=0.015)
    ap.add_argument("--timeout-s", type=float, default=25.0)
    ap.add_argument("--rt-dir", default="runtime_records/test_outputs")
    ap.add_argument("--fk-export-bin", default="build/rt_csv_fk_export")
    args = ap.parse_args()

    half_span = clamp(float(args.workspace_half_span_m), 0.05, 0.5)
    step_m = clamp(float(args.step_m), 0.01, 0.10)
    num_cases = max(1, int(args.num_cases))
    speed_pct = int(clamp(float(args.speed_pct), 10, 100))
    if speed_pct > 20:
        print(f"[ERR] speed_pct={speed_pct} exceeds required 20%", file=sys.stderr)
        return 2
    timeout_s = max(5.0, float(args.timeout_s))
    fk_bin = Path(args.fk_export_bin)
    if not fk_bin.exists():
        print(f"[ERR] fk exporter not found: {fk_bin}", file=sys.stderr)
        return 2

    run_id = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_root) / f"run_{run_id}"
    trace_export_dir = out_dir / "trace_exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_export_dir.mkdir(parents=True, exist_ok=True)
    rt_dir = Path(args.rt_dir)

    api = RobotApi(args.base_url)
    try:
        print("[setup] src=hmi:", api.post_text("/api/src?m=hmi"))
        print("[setup] speed_pct:", api.post_text(f"/api/speed_pct?v={speed_pct}"))
        print("[setup] start:", api.post_text("/api/start"))
    except Exception as ex:
        print(f"[ERR] setup api failed: {ex}", file=sys.stderr)
        return 2

    ready_ok, st0 = wait_ready(api, timeout_s=8.0)
    if not ready_ok:
        print(f"[ERR] controller not ready: feedback_ready={st0.get('feedback_ready')} motion_ready={st0.get('motion_ready')} e_stop={st0.get('e_stop_latched')}", file=sys.stderr)
        return 2

    center_tcp = [float(x) for x in st0.get("tcp", [0.0] * 6)]
    center_xyz = center_tcp[:3]
    print(f"[setup] center_tcp_xyz={center_xyz} half_span={half_span:.3f} step_m={step_m:.3f} cases={num_cases}")

    targets_xyz = generate_targets(center_xyz, num_cases, step_m, half_span, int(args.seed))
    rows: List[Dict[str, float]] = []
    thresholds = Thresholds(
        tcp_speed_cap_m_s=max(1e-4, float(args.tcp_speed_cap_m_s)),
    )

    for i, target_xyz in enumerate(targets_xyz, start=1):
        idle_ok, st_idle = wait_idle_stable(api, timeout_s=max(2.0, 0.25 * timeout_s))
        if not idle_ok:
            rows.append({
                "idx": i,
                "ok": 0,
                "reason": "controller_not_idle",
                "cmd_dx": 0.0,
                "cmd_dy": 0.0,
                "cmd_dz": 0.0,
                "cmd_move_m": 0.0,
                "progress_ratio": 0.0,
                "max_line_dev_m": float("nan"),
                "end_pos_err_m": float("nan"),
                "speed_cv_mid": float("nan"),
                "speed_ripple_mid": float("nan"),
                "steady_ratio_mid": float("nan"),
                "speed_peak_m_s": float("nan"),
                "plan_latency_s": float("nan"),
                "motion_duration_s": float("nan"),
                "rt_csv": "",
                "tcp_csv": "",
            })
            print(f"[{i:03d}] fail controller_not_idle")
            continue

        tcp_before = [float(x) for x in st_idle.get("tcp", [0.0] * 6)]
        before_xyz = tcp_before[:3]
        off_now = [before_xyz[k] - center_xyz[k] for k in range(3)]
        if max(abs(v) for v in off_now) > half_span + 1e-3:
            try:
                api.post_text("/api/hmi_stop")
            except Exception:
                pass
            print(f"[{i:03d}] abort workspace violation before command off={off_now}")
            break

        delta_xyz = vec_sub(target_xyz, before_xyz)
        d_norm = norm3(delta_xyz)
        if d_norm > step_m + 1e-9:
            # Keep command envelope conservative: split implicitly by clipping per command.
            delta_xyz = vec_scale(unit(delta_xyz), step_m)
            d_norm = step_m
            target_xyz = vec_add(before_xyz, delta_xyz)

        cmd = [delta_xyz[0], delta_xyz[1], delta_xyz[2], 0.0, 0.0, 0.0]
        cmd_csv = ",".join(f"{v:.9f}" for v in cmd)
        t_send = now_s()
        try:
            resp = api.post_text(f"/api/hmi_base?p={urllib.parse.quote(cmd_csv, safe=',.-+eE')}")
        except Exception as ex:
            resp = f"api_exception:{ex}"

        if resp != "ok":
            rows.append({
                "idx": i,
                "ok": 0,
                "reason": f"send_failed:{resp}",
                "cmd_dx": cmd[0],
                "cmd_dy": cmd[1],
                "cmd_dz": cmd[2],
                "cmd_move_m": d_norm,
                "progress_ratio": 0.0,
                "max_line_dev_m": float("nan"),
                "end_pos_err_m": float("nan"),
                "speed_cv_mid": float("nan"),
                "speed_ripple_mid": float("nan"),
                "steady_ratio_mid": float("nan"),
                "speed_peak_m_s": float("nan"),
                "plan_latency_s": float("nan"),
                "motion_duration_s": float("nan"),
                "rt_csv": "",
                "tcp_csv": "",
            })
            print(f"[{i:03d}] fail send_failed resp={resp}")
            continue

        done_ok, saw_running, run_start, st_end, reason = wait_motion_done(
            api, timeout_s=timeout_s, center_xyz=center_xyz, workspace_half_span_m=half_span
        )
        t_done = now_s()
        tcp_after = [float(x) for x in st_end.get("tcp", [0.0] * 6)]
        after_xyz = tcp_after[:3]
        exec_xyz = vec_sub(after_xyz, before_xyz)
        exec_norm = norm3(exec_xyz)
        progress = exec_norm / max(1e-9, d_norm)
        plan_latency = (run_start - t_send) if (run_start is not None) else float("nan")
        motion_dur = t_done - t_send
        last_errno = int(st_end.get("last_errno", 0))

        rt_csv = latest_trace_after(rt_dir, t_send)
        tcp_csv = None
        metrics = {
            "max_line_dev_m": float("nan"),
            "end_pos_err_m": float("nan"),
            "speed_cv_mid": float("nan"),
            "speed_ripple_mid": float("nan"),
            "steady_ratio_mid": float("nan"),
        }
        if rt_csv is not None:
            tcp_csv = trace_export_dir / f"{rt_csv.stem}__tcp.csv"
            try:
                subprocess.run(
                    [str(fk_bin), "--input", str(rt_csv), "--output", str(tcp_csv)],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                metrics = analyze_trace(tcp_csv, before_xyz, target_xyz)
            except Exception as ex:
                reason = f"{reason}|fk_or_analyze_failed:{ex}" if reason else f"fk_or_analyze_failed:{ex}"

        speed_peak = float(metrics.get("speed_peak_m_s", float("nan")))
        ok = (
            done_ok
            and saw_running
            and last_errno == 0
            and progress >= thresholds.progress_ratio_min
            and np.isfinite(speed_peak)
            and speed_peak <= thresholds.tcp_speed_cap_m_s + 1e-6
        )
        if not done_ok and not reason:
            reason = "wait_motion_failed"
        if last_errno != 0:
            reason = f"{reason}|last_errno={last_errno}" if reason else f"last_errno={last_errno}"
        if progress < thresholds.progress_ratio_min:
            reason = f"{reason}|low_progress={progress:.3f}" if reason else f"low_progress={progress:.3f}"
        if np.isfinite(speed_peak) and speed_peak > thresholds.tcp_speed_cap_m_s + 1e-6:
            reason = (
                f"{reason}|speed_cap_exceeded={speed_peak:.6f}>{thresholds.tcp_speed_cap_m_s:.6f}"
                if reason
                else f"speed_cap_exceeded={speed_peak:.6f}>{thresholds.tcp_speed_cap_m_s:.6f}"
            )
        if not saw_running:
            reason = f"{reason}|no_running_edge" if reason else "no_running_edge"

        row = {
            "idx": i,
            "ok": int(ok),
            "reason": reason or "",
            "cmd_dx": cmd[0],
            "cmd_dy": cmd[1],
            "cmd_dz": cmd[2],
            "cmd_move_m": d_norm,
            "exec_dx": exec_xyz[0],
            "exec_dy": exec_xyz[1],
            "exec_dz": exec_xyz[2],
            "exec_move_m": exec_norm,
            "progress_ratio": progress,
            "plan_latency_s": plan_latency,
            "motion_duration_s": motion_dur,
            "max_line_dev_m": float(metrics.get("max_line_dev_m", float("nan"))),
            "end_pos_err_m": float(metrics.get("end_pos_err_m", float("nan"))),
            "speed_cv_mid": float(metrics.get("speed_cv_mid", float("nan"))),
            "speed_ripple_mid": float(metrics.get("speed_ripple_mid", float("nan"))),
            "steady_ratio_mid": float(metrics.get("steady_ratio_mid", float("nan"))),
            "speed_peak_m_s": speed_peak,
            "rt_csv": str(rt_csv) if rt_csv is not None else "",
            "tcp_csv": str(tcp_csv) if tcp_csv is not None else "",
        }
        rows.append(row)
        print(
            f"[{i:03d}] ok={row['ok']} "
            f"cmd=({cmd[0]:+.3f},{cmd[1]:+.3f},{cmd[2]:+.3f}) "
            f"exec=({exec_xyz[0]:+.3f},{exec_xyz[1]:+.3f},{exec_xyz[2]:+.3f}) "
            f"prog={progress:.3f} line_dev_mm={1000.0*row['max_line_dev_m'] if np.isfinite(row['max_line_dev_m']) else float('nan'):.3f} "
            f"cv={row['speed_cv_mid']:.4f} ripple={row['speed_ripple_mid']:.4f} "
            f"vpk={row['speed_peak_m_s']:.5f}"
        )

    rows_csv = out_dir / "rows.csv"
    write_rows_csv(rows_csv, rows)
    summary = summarize(rows, thresholds)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    protocol = {
        "name": "movel_standard_protocol_v1",
        "timestamp": run_id,
        "base_url": args.base_url,
        "workspace_half_span_m": half_span,
        "step_m": step_m,
        "num_cases": num_cases,
        "seed": int(args.seed),
        "speed_pct": speed_pct,
        "timeout_s": timeout_s,
        "thresholds": thresholds.__dict__,
    }
    (out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = []
    lines.append("# MoveL Standard Protocol Report")
    lines.append("")
    lines.append(f"- Run: `{run_id}`")
    lines.append(f"- Rows CSV: `{rows_csv}`")
    lines.append(f"- Summary JSON: `{summary_path}`")
    lines.append(f"- Cases: `{num_cases}`")
    lines.append(f"- Workspace bound: `center ± {half_span:.3f} m`")
    lines.append(f"- Per-command bound: `<= {step_m:.3f} m`")
    lines.append("")
    if summary:
        lines.append("## Metrics")
        for k, v in summary.items():
            lines.append(f"- {k}: {v}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[done] out_dir={out_dir}")
    print(f"[done] rows={rows_csv}")
    print(f"[done] summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
