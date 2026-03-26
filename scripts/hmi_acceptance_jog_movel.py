#!/usr/bin/env python3
import argparse
import csv
import json
import math
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from jog_acceptance_report import analyze_joint_file


def build_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def now_s() -> float:
    return time.time()


def parse_csv6(text: str) -> str:
    vals = [float(v) for v in text.split(",")]
    if len(vals) != 6:
        raise ValueError("expected 6 values")
    return ",".join(f"{v:.9f}" for v in vals)


def vec_sub(a: List[float], b: List[float]) -> List[float]:
    return [x - y for x, y in zip(a, b)]


def vec_norm(a: List[float]) -> float:
    return math.sqrt(sum(v * v for v in a))


def vec_dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class RobotApi:
    base_url: str

    def __post_init__(self):
        self.base = self.base_url.rstrip("/")
        self.opener = build_opener()

    def get_json(self, path: str, timeout: float = 2.0) -> Dict:
        data = self.opener.open(self.base + path, timeout=timeout).read().decode("utf-8", "ignore")
        return json.loads(data)

    def post_text(self, path: str, timeout: float = 2.0) -> str:
        req = urllib.request.Request(self.base + path, data=b"", method="POST")
        return self.opener.open(req, timeout=timeout).read().decode("utf-8", "ignore").strip()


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


def recover_motion_ready(api: RobotApi, rounds: int, wait_each_s: float, log: List[str]) -> Tuple[bool, Dict]:
    last = api.get_json("/api/state")
    for i in range(rounds):
        if state_ready(last):
            return True, last
        if bool(last.get("e_stop_latched", False)):
            ret = api.post_text("/api/e_stop_reset")
            log.append(f"recover[{i}]: /api/e_stop_reset -> {ret}")
            time.sleep(0.05)
        ret = api.post_text("/api/clear_fault")
        log.append(f"recover[{i}]: /api/clear_fault -> {ret}")
        time.sleep(0.05)
        ret = api.post_text("/api/src?m=hmi")
        log.append(f"recover[{i}]: /api/src?m=hmi -> {ret}")
        ret = api.post_text("/api/start")
        log.append(f"recover[{i}]: /api/start -> {ret}")
        ok, last = wait_ready(api, wait_each_s)
        if ok:
            return True, last
    return state_ready(last), last


def wait_not_running(api: RobotApi, timeout_s: float, stable_s: float = 0.20) -> Tuple[bool, Dict]:
    t0 = now_s()
    idle_since: Optional[float] = None
    last = api.get_json("/api/state")
    while now_s() - t0 <= timeout_s:
        st = api.get_json("/api/state")
        last = st
        running = bool(st.get("running", False))
        jog_active = bool(st.get("jog_active", False))
        if (not running) and (not jog_active):
            if idle_since is None:
                idle_since = now_s()
            if now_s() - idle_since >= stable_s:
                return True, st
        else:
            idle_since = None
        time.sleep(0.05)
    return False, last


def wait_motion_edge_done(api: RobotApi, q0: List[float], tcp0: List[float], timeout_s: float) -> Tuple[bool, Dict, str]:
    t0 = now_s()
    saw_running = False
    saw_change = False
    idle_since: Optional[float] = None
    last = api.get_json("/api/state")
    while now_s() - t0 <= timeout_s:
        st = api.get_json("/api/state")
        last = st
        q = [float(x) for x in st.get("q", [0.0] * 6)]
        tcp = [float(x) for x in st.get("tcp", [0.0] * 6)]
        running = bool(st.get("running", False))
        if running:
            saw_running = True
        if max(abs(a - b) for a, b in zip(q, q0)) > 2e-4 or max(abs(a - b) for a, b in zip(tcp, tcp0)) > 2e-4:
            saw_change = True
        if (not running) and (saw_running or saw_change):
            if idle_since is None:
                idle_since = now_s()
            if now_s() - idle_since >= 0.20:
                return True, st, ""
        else:
            idle_since = None
        time.sleep(0.05)
    if not saw_running and not saw_change:
        return False, last, "timeout_no_motion"
    if saw_change and not saw_running:
        return False, last, "timeout_changed_no_running_edge"
    return False, last, "timeout_running_or_unstable"


def latest_file_after(root: Path, pattern: str, t_after: float) -> Optional[Path]:
    cands = [p for p in root.glob(pattern) if p.is_file() and p.stat().st_mtime >= t_after - 0.5]
    if not cands:
        return None
    cands.sort(key=lambda p: p.stat().st_mtime)
    return cands[-1]


def detect_rt_output_dir_from_state(st: Dict) -> Path:
    rtlog_path = str(st.get("rtlog_path", "")).strip()
    if rtlog_path:
        p = Path(rtlog_path)
        parent = p.parent if p.parent != Path("") else Path(".")
        if parent.exists() and parent.is_dir():
            return parent
    return Path("runtime_records/test_outputs")


def run_joint_jog_case(api: RobotApi,
                       output_dir: Path,
                       speed_pct: int,
                       joint: int,
                       sign: int,
                       vel_model: float,
                       hold_s: float,
                       sid_seed: int,
                       timeout_s: float) -> Tuple[Dict, int]:
    sid = sid_seed + 1
    sign_tag = "p" if sign > 0 else "n"
    vec = [0.0] * 6
    vec[joint - 1] = sign * vel_model
    v_csv = parse_csv6(",".join(str(v) for v in vec))
    t0 = now_s()
    reason = ""
    ok = True

    try:
        ret = api.post_text(f"/api/jog_joint_start?space=model&sid={sid}&v={urllib.parse.quote(v_csv, safe=',.-+eE')}")
    except Exception as ex:
        ret = f"exception:{ex}"
    if ret != "ok":
        ok = False
        reason = f"start={ret}"
    else:
        t_end = now_s() + hold_s
        while now_s() < t_end:
            time.sleep(0.08)
            try:
                hb = api.post_text(f"/api/jog_joint_start?space=model&sid={sid}&v={urllib.parse.quote(v_csv, safe=',.-+eE')}", timeout=0.8)
            except Exception as ex:
                hb = f"exception:{ex}"
            if hb != "ok":
                ok = False
                reason = f"heartbeat={hb}"
                break

    try:
        api.post_text(f"/api/jog_stop?sid={sid}")
    except Exception:
        pass
    idle_ok, st_end = wait_not_running(api, timeout_s)
    if not idle_ok and ok:
        ok = False
        reason = "stop_timeout"

    csv_name_pat = f"rt_hmi_jog_joint_J{joint}{sign_tag}_*.csv"
    csv_path = latest_file_after(output_dir, csv_name_pat, t0)
    metrics = {
        "rows": 0,
        "duration_s": 0.0,
        "opp_ratio": float("nan"),
        "sign_flips": float("nan"),
        "near_zero_ratio": float("nan"),
        "err_abs_max": float("nan"),
        "vavg": float("nan"),
        "pass": 0,
    }
    if csv_path is not None and csv_path.exists():
        try:
            m = analyze_joint_file(csv_path)
            metrics = m
        except Exception as ex:
            ok = False
            reason = f"{reason} | analyze={ex}" if reason else f"analyze={ex}"
    else:
        ok = False
        reason = f"{reason} | csv_missing" if reason else "csv_missing"

    state_err = int(st_end.get("last_errno", 0))
    if state_err != 0:
        ok = False
        reason = f"{reason} | last_errno={state_err}" if reason else f"last_errno={state_err}"
    if bool(st_end.get("e_stop_latched", False)):
        ok = False
        reason = f"{reason} | e_stop_latched" if reason else "e_stop_latched"
    if int(metrics.get("pass", 0)) != 1:
        ok = False
        reason = f"{reason} | jog_gate_fail" if reason else "jog_gate_fail"

    row = {
        "kind": "jog_joint",
        "speed_pct": speed_pct,
        "joint": joint,
        "sign": sign,
        "cmd_vel_model": sign * vel_model,
        "hold_s": hold_s,
        "sid": sid,
        "ok": int(ok),
        "reason": reason,
        "csv_path": str(csv_path) if csv_path else "",
        "rows": int(metrics.get("rows", 0)),
        "duration_s": float(metrics.get("duration_s", 0.0)),
        "opp_ratio": float(metrics.get("opp_ratio", float("nan"))),
        "sign_flips": int(metrics.get("sign_flips", 0)) if isinstance(metrics.get("sign_flips", 0), (int, float)) else 0,
        "near_zero_ratio": float(metrics.get("near_zero_ratio", float("nan"))),
        "err_abs_max": float(metrics.get("err_abs_max", float("nan"))),
        "vavg": float(metrics.get("vavg", float("nan"))),
        "last_errno": state_err,
        "e_stop_latched": int(bool(st_end.get("e_stop_latched", False))),
        "motion_ready": int(bool(st_end.get("motion_ready", False))),
    }
    return row, sid


def run_base_increment_case(api: RobotApi,
                            output_dir: Path,
                            speed_pct: int,
                            axis_name: str,
                            sign: int,
                            step_m: float,
                            timeout_s: float) -> Dict:
    axis_map = {"X": 0, "Y": 1, "Z": 2}
    aidx = axis_map[axis_name]
    delta = [0.0] * 6
    delta[aidx] = sign * step_m
    p_csv = parse_csv6(",".join(str(v) for v in delta))

    st0 = api.get_json("/api/state")
    q0 = [float(x) for x in st0.get("q", [0.0] * 6)]
    tcp0 = [float(x) for x in st0.get("tcp", [0.0] * 6)]

    t0 = now_s()
    reason = ""
    ok = True
    try:
        ret = api.post_text(f"/api/hmi_base?p={urllib.parse.quote(p_csv, safe=',.-+eE')}")
    except Exception as ex:
        ret = f"exception:{ex}"
    if ret != "ok":
        ok = False
        reason = f"send={ret}"

    st1 = st0
    if ok:
        done, st1, wait_reason = wait_motion_edge_done(api, q0, tcp0, timeout_s)
        if not done:
            ok = False
            reason = wait_reason
    q1 = [float(x) for x in st1.get("q", [0.0] * 6)]
    tcp1 = [float(x) for x in st1.get("tcp", [0.0] * 6)]

    # Translation increment quality gate.
    d_tcp = vec_sub(tcp1[:3], tcp0[:3])
    cmd = delta[:3]
    cmd_norm = max(1e-9, vec_norm(cmd))
    cmd_dir = [v / cmd_norm for v in cmd]
    along = vec_dot(d_tcp, cmd_dir)
    orth = vec_norm([d_tcp[i] - along * cmd_dir[i] for i in range(3)])
    ratio = along / cmd_norm
    rot_drift = vec_norm(vec_sub(tcp1[3:6], tcp0[3:6]))

    if ratio < 0.55 or ratio > 1.45:
        ok = False
        reason = f"{reason} | ratio={ratio:.3f}" if reason else f"ratio={ratio:.3f}"
    if orth > max(0.008, 0.40 * step_m):
        ok = False
        reason = f"{reason} | orth={orth:.4f}" if reason else f"orth={orth:.4f}"
    if rot_drift > 0.10:
        ok = False
        reason = f"{reason} | rot_drift={rot_drift:.4f}" if reason else f"rot_drift={rot_drift:.4f}"

    state_err = int(st1.get("last_errno", 0))
    if state_err != 0:
        ok = False
        reason = f"{reason} | last_errno={state_err}" if reason else f"last_errno={state_err}"
    if bool(st1.get("e_stop_latched", False)):
        ok = False
        reason = f"{reason} | e_stop_latched" if reason else "e_stop_latched"

    rt_csv = latest_file_after(output_dir, "rt_trajectory_*.csv", t0)
    row = {
        "kind": "base_increment",
        "speed_pct": speed_pct,
        "axis": axis_name,
        "sign": sign,
        "step_m": step_m,
        "ok": int(ok),
        "reason": reason,
        "ratio_along": ratio,
        "orth_drift_m": orth,
        "rot_drift_rad": rot_drift,
        "tcp_dx": d_tcp[0],
        "tcp_dy": d_tcp[1],
        "tcp_dz": d_tcp[2],
        "csv_path": str(rt_csv) if rt_csv else "",
        "q_step_inf": max(abs(a - b) for a, b in zip(q1, q0)),
        "last_errno": state_err,
        "e_stop_latched": int(bool(st1.get("e_stop_latched", False))),
        "motion_ready": int(bool(st1.get("motion_ready", False))),
    }
    return row


def parse_int_list(text: str) -> List[int]:
    vals: List[int] = []
    for tok in text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = int(tok)
        vals.append(v)
    return vals


def parse_axis_list(text: str) -> List[str]:
    vals: List[str] = []
    for tok in text.split(","):
        t = tok.strip().upper()
        if t in ("X", "Y", "Z") and t not in vals:
            vals.append(t)
    return vals


def write_rows_csv(rows: List[Dict], path: Path) -> None:
    keys = set()
    for r in rows:
        keys.update(r.keys())
    fieldnames = sorted(keys)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def summarize(rows: List[Dict], kind: str) -> Dict:
    rs = [r for r in rows if r.get("kind") == kind]
    if not rs:
        return {"kind": kind, "attempts": 0, "pass": 0, "pass_rate_pct": float("nan")}
    p = sum(int(r.get("ok", 0)) for r in rs)
    return {"kind": kind, "attempts": len(rs), "pass": p, "pass_rate_pct": 100.0 * p / len(rs)}


def write_report_md(rows: List[Dict], out_md: Path, speed_stages: List[int]) -> None:
    s_j = summarize(rows, "jog_joint")
    s_b = summarize(rows, "base_increment")
    lines = []
    lines.append("# HMI Acceptance Report (JOG + BASE Increment)")
    lines.append("")
    lines.append(f"- time: `{time.strftime('%Y-%m-%d %H:%M:%S')}`")
    lines.append(f"- speed_stages: `{','.join(str(v) for v in speed_stages)}`")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| kind | attempts | pass | pass_rate |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| jog_joint | {s_j['attempts']} | {s_j['pass']} | {s_j['pass_rate_pct']:.2f}% |")
    lines.append(f"| base_increment | {s_b['attempts']} | {s_b['pass']} | {s_b['pass_rate_pct']:.2f}% |")
    lines.append("")
    fails = [r for r in rows if int(r.get("ok", 0)) != 1]
    lines.append("## Failures")
    lines.append("")
    if not fails:
        lines.append("- none")
    else:
        lines.append("| kind | speed | item | reason |")
        lines.append("|---|---:|---|---|")
        for r in fails:
            if r.get("kind") == "jog_joint":
                item = f"J{r.get('joint')}{'+' if int(r.get('sign', 1)) > 0 else '-'}"
            else:
                item = f"{r.get('axis')}{'+' if int(r.get('sign', 1)) > 0 else '-'}"
            lines.append(f"| {r.get('kind')} | {r.get('speed_pct')} | {item} | {r.get('reason','')} |")
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Industrial on-machine acceptance: staged-speed JOG + BASE increment verification.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--out-dir", default="runtime_records/test_outputs/hmi_acceptance_jog_movel")
    ap.add_argument("--speed-stages", default="10,15,20")
    ap.add_argument("--joints", default="1,2,3,4,5,6")
    ap.add_argument("--base-axes", default="X,Y,Z")
    ap.add_argument("--joint-jog-vel-model", type=float, default=0.08)
    ap.add_argument("--joint-jog-hold-s", type=float, default=1.20)
    ap.add_argument("--base-step-m", type=float, default=0.02)
    ap.add_argument("--motion-timeout-s", type=float, default=20.0)
    ap.add_argument("--recover-rounds", type=int, default=3)
    ap.add_argument("--recover-wait-s", type=float, default=2.5)
    ap.add_argument("--skip-jog", action="store_true")
    ap.add_argument("--skip-base", action="store_true")
    ap.add_argument("--stop-on-fail", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    speeds = [max(10, min(100, v)) for v in parse_int_list(args.speed_stages)]
    joints = [j for j in parse_int_list(args.joints) if 1 <= j <= 6]
    axes = parse_axis_list(args.base_axes)
    if not speeds:
        raise SystemExit("empty --speed-stages")
    if not joints and not args.skip_jog:
        raise SystemExit("empty --joints")
    if not axes and not args.skip_base:
        raise SystemExit("empty --base-axes")

    api = RobotApi(args.base_url)
    logs: List[str] = []
    rows: List[Dict] = []
    sid_seed = 100

    # Preflight: force HMI source and recover to motion-ready.
    logs.append(f"/api/src?m=hmi -> {api.post_text('/api/src?m=hmi')}")
    ok_ready, st = recover_motion_ready(api, rounds=args.recover_rounds, wait_each_s=args.recover_wait_s, log=logs)
    if not ok_ready:
        (out_dir / "acceptance.log").write_text("\n".join(logs), encoding="utf-8")
        raise SystemExit(f"controller not motion-ready: last_errno={st.get('last_errno')} e_stop={st.get('e_stop_latched')}")

    rt_output_dir = detect_rt_output_dir_from_state(st)
    logs.append(f"detected_rt_output_dir={rt_output_dir}")

    for spd in speeds:
        ret = api.post_text(f"/api/speed_pct?v={spd}")
        logs.append(f"/api/speed_pct?v={spd} -> {ret}")
        ok_ready, st = recover_motion_ready(api, rounds=args.recover_rounds, wait_each_s=args.recover_wait_s, log=logs)
        if not ok_ready:
            logs.append(f"speed={spd}: not ready, skip stage")
            continue

        if not args.skip_jog:
            for joint in joints:
                for sign in (-1, 1):
                    r, sid_seed = run_joint_jog_case(api,
                                                     output_dir=rt_output_dir,
                                                     speed_pct=spd,
                                                     joint=joint,
                                                     sign=sign,
                                                     vel_model=args.joint_jog_vel_model,
                                                     hold_s=args.joint_jog_hold_s,
                                                     sid_seed=sid_seed,
                                                     timeout_s=args.motion_timeout_s)
                    rows.append(r)
                    if args.stop_on_fail and int(r.get("ok", 0)) != 1:
                        write_rows_csv(rows, out_dir / "acceptance_results.csv")
                        write_report_md(rows, out_dir / "acceptance_report.md", speeds)
                        (out_dir / "acceptance.log").write_text("\n".join(logs), encoding="utf-8")
                        return 2
                    if int(r.get("ok", 0)) != 1:
                        ok_ready, _ = recover_motion_ready(api, rounds=args.recover_rounds, wait_each_s=args.recover_wait_s, log=logs)
                        if not ok_ready:
                            logs.append("recover failed after jog failure")
                            break

        if not args.skip_base:
            for axis in axes:
                for sign in (-1, 1):
                    r = run_base_increment_case(api,
                                                output_dir=rt_output_dir,
                                                speed_pct=spd,
                                                axis_name=axis,
                                                sign=sign,
                                                step_m=args.base_step_m,
                                                timeout_s=args.motion_timeout_s)
                    rows.append(r)
                    if args.stop_on_fail and int(r.get("ok", 0)) != 1:
                        write_rows_csv(rows, out_dir / "acceptance_results.csv")
                        write_report_md(rows, out_dir / "acceptance_report.md", speeds)
                        (out_dir / "acceptance.log").write_text("\n".join(logs), encoding="utf-8")
                        return 2
                    if int(r.get("ok", 0)) != 1:
                        ok_ready, _ = recover_motion_ready(api, rounds=args.recover_rounds, wait_each_s=args.recover_wait_s, log=logs)
                        if not ok_ready:
                            logs.append("recover failed after base increment failure")
                            break

    write_rows_csv(rows, out_dir / "acceptance_results.csv")
    write_report_md(rows, out_dir / "acceptance_report.md", speeds)
    summary = {
        "speed_stages": speeds,
        "jog_joint": summarize(rows, "jog_joint"),
        "base_increment": summarize(rows, "base_increment"),
    }
    (out_dir / "acceptance_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "acceptance.log").write_text("\n".join(logs), encoding="utf-8")

    all_ok = all(int(r.get("ok", 0)) == 1 for r in rows) if rows else False
    print("summary:", json.dumps(summary, ensure_ascii=False))
    print("results:", out_dir / "acceptance_results.csv")
    print("report :", out_dir / "acceptance_report.md")
    print("log    :", out_dir / "acceptance.log")
    return 0 if all_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
