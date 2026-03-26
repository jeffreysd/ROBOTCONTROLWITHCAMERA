#!/usr/bin/env python3
import argparse
import csv
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple


JOINT_RE = re.compile(r"rt_hmi_jog_joint_J([1-6])([pn])_(\d{8}_\d{6})\.csv$")
CART_RE = re.compile(r"rt_hmi_jog_cart_([A-Z]+)([pn])_(\d{8}_\d{6})\.csv$")


def sign_eps(v: float, eps: float) -> int:
    if v > eps:
        return 1
    if v < -eps:
        return -1
    return 0


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def col_name(row: Dict[str, str], base: str, axis: int) -> Optional[str]:
    c1 = f"{base}{axis}"
    c2 = f"{base}[{axis}]"
    if c1 in row:
        return c1
    if c2 in row:
        return c2
    return None


def parse_float(row: Dict[str, str], k: str, default: float = 0.0) -> float:
    try:
        return float(row.get(k, default))
    except Exception:
        return default


def analyze_joint_file(path: Path) -> Dict[str, float]:
    m = JOINT_RE.search(path.name)
    if not m:
        raise ValueError(f"not a joint jog file: {path}")
    axis = int(m.group(1)) - 1
    desired_sign = 1 if m.group(2) == "p" else -1

    rows = read_csv_rows(path)
    if not rows:
        return {
            "rows": 0,
            "duration_s": 0.0,
            "axis": axis + 1,
            "desired_sign": desired_sign,
            "vavg": 0.0,
            "cmd_mean": 0.0,
            "cmd_min": 0.0,
            "cmd_max": 0.0,
            "opp_ratio": 0.0,
            "sign_flips": 0,
            "near_zero_ratio": 1.0,
            "err_abs_max": 0.0,
            "q_delta": 0.0,
            "pass": 0,
        }

    r0 = rows[0]
    dqk = col_name(r0, "dq_cmd", axis)
    qk = col_name(r0, "q_meas", axis)
    ek = col_name(r0, "err", axis)
    if not dqk or not qk or not ek or "t" not in r0:
        raise RuntimeError(f"missing required columns in {path.name}")

    dqs = [parse_float(r, dqk, 0.0) for r in rows]
    qs = [parse_float(r, qk, 0.0) for r in rows]
    es = [parse_float(r, ek, 0.0) for r in rows]
    ts = [parse_float(r, "t", float("nan")) for r in rows]

    duration_s = max(0.0, ts[-1] - ts[0]) if len(ts) >= 2 and math.isfinite(ts[0]) and math.isfinite(ts[-1]) else 0.0
    vavg = (qs[-1] - qs[0]) / duration_s if duration_s > 1e-9 else 0.0
    q_delta = qs[-1] - qs[0]

    eps_nz = 1e-4
    eps_zero = 1e-3
    nonzero = [v for v in dqs if abs(v) > eps_nz]
    opp = sum(1 for v in nonzero if v * desired_sign < 0.0)
    opp_ratio = opp / max(1, len(nonzero))

    flips = 0
    last = 0
    for v in dqs:
        s = sign_eps(v, eps_nz)
        if s == 0:
            continue
        if last != 0 and s != last:
            flips += 1
        last = s

    near_zero_ratio = sum(1 for v in dqs if abs(v) < eps_zero) / max(1, len(dqs))
    err_abs_max = max(abs(v) for v in es) if es else 0.0

    # Industrial jog acceptance for a single hold segment.
    ok = True
    ok &= duration_s >= 0.30
    ok &= opp_ratio <= 0.01
    ok &= flips <= 2
    ok &= near_zero_ratio <= 0.15
    ok &= err_abs_max <= 0.02

    return {
        "rows": len(rows),
        "duration_s": duration_s,
        "axis": axis + 1,
        "desired_sign": desired_sign,
        "vavg": vavg,
        "cmd_mean": (sum(dqs) / len(dqs)) if dqs else 0.0,
        "cmd_min": min(dqs) if dqs else 0.0,
        "cmd_max": max(dqs) if dqs else 0.0,
        "opp_ratio": opp_ratio,
        "sign_flips": flips,
        "near_zero_ratio": near_zero_ratio,
        "err_abs_max": err_abs_max,
        "q_delta": q_delta,
        "pass": 1 if ok else 0,
    }


def analyze_cart_file(path: Path) -> Dict[str, float]:
    rows = read_csv_rows(path)
    if not rows:
        return {
            "rows": 0,
            "duration_s": 0.0,
            "err_inf_max": 0.0,
            "err_inf_p99": 0.0,
            "dom_axis": 0,
            "dom_sign_flips": 0,
            "dom_near_zero_ratio": 1.0,
            "pass": 0,
        }

    r0 = rows[0]
    if "t" not in r0 or "err_inf" not in r0:
        raise RuntimeError(f"missing required columns in {path.name}")

    ts = [parse_float(r, "t", float("nan")) for r in rows]
    duration_s = max(0.0, ts[-1] - ts[0]) if len(ts) >= 2 and math.isfinite(ts[0]) and math.isfinite(ts[-1]) else 0.0
    err_inf = [parse_float(r, "err_inf", 0.0) for r in rows]
    err_sorted = sorted(err_inf)
    p99_idx = max(0, min(len(err_sorted) - 1, int(0.99 * len(err_sorted)) - 1))
    err_inf_p99 = err_sorted[p99_idx] if err_sorted else 0.0

    dom_axis = 0
    dom_sum = -1.0
    for a in range(6):
        k = col_name(r0, "dq_cmd", a)
        if not k:
            continue
        s = sum(abs(parse_float(r, k, 0.0)) for r in rows)
        if s > dom_sum:
            dom_sum = s
            dom_axis = a

    kdom = col_name(r0, "dq_cmd", dom_axis)
    vals = [parse_float(r, kdom, 0.0) for r in rows] if kdom else []
    flips = 0
    last = 0
    for v in vals:
        s = sign_eps(v, 1e-4)
        if s == 0:
            continue
        if last != 0 and s != last:
            flips += 1
        last = s
    near_zero_ratio = sum(1 for v in vals if abs(v) < 1e-3) / max(1, len(vals))

    ok = True
    ok &= duration_s >= 0.30
    ok &= max(err_inf) <= 0.010
    ok &= err_inf_p99 <= 0.008
    ok &= flips <= 30

    return {
        "rows": len(rows),
        "duration_s": duration_s,
        "err_inf_max": max(err_inf) if err_inf else 0.0,
        "err_inf_p99": err_inf_p99,
        "dom_axis": dom_axis + 1,
        "dom_sign_flips": flips,
        "dom_near_zero_ratio": near_zero_ratio,
        "pass": 1 if ok else 0,
    }


def newest(paths: List[Path]) -> Optional[Path]:
    if not paths:
        return None
    return max(paths, key=lambda p: p.stat().st_mtime)


def main() -> None:
    ap = argparse.ArgumentParser(description="Industrial acceptance report for HMI jog csv files.")
    ap.add_argument("--dir", default="runtime_records/test_outputs", help="CSV directory")
    ap.add_argument("--all", action="store_true", help="report all matching files instead of newest per tag")
    args = ap.parse_args()

    root = Path(args.dir).resolve()
    if not root.exists():
        raise SystemExit(f"dir not found: {root}")

    joint_files = sorted(root.glob("rt_hmi_jog_joint_*.csv"))
    cart_files = sorted(root.glob("rt_hmi_jog_cart_*.csv"))

    if not joint_files and not cart_files:
        raise SystemExit(f"no hmi jog csv files under: {root}")

    print(f"scan_dir={root}")
    print()

    if joint_files:
        print("[joint]")
        targets: List[Path]
        if args.all:
            targets = joint_files
        else:
            grouped: Dict[str, List[Path]] = {}
            for p in joint_files:
                m = JOINT_RE.search(p.name)
                if not m:
                    continue
                key = f"J{m.group(1)}{m.group(2)}"
                grouped.setdefault(key, []).append(p)
            targets = []
            for k in sorted(grouped.keys()):
                p = newest(grouped[k])
                if p:
                    targets.append(p)
        pass_n = 0
        for p in targets:
            try:
                r = analyze_joint_file(p)
            except Exception as e:
                print(f"{p.name}: error: {e}")
                continue
            pass_n += int(r["pass"])
            sign_chr = "+" if r["desired_sign"] > 0 else "-"
            print(
                f"{p.name}: pass={int(r['pass'])} axis=J{int(r['axis'])}{sign_chr} "
                f"dur={r['duration_s']:.2f}s rows={int(r['rows'])} "
                f"opp={r['opp_ratio']:.3f} flips={int(r['sign_flips'])} "
                f"near0={r['near_zero_ratio']:.3f} err_max={r['err_abs_max']:.4f} "
                f"vavg={r['vavg']:.5f}"
            )
        print(f"joint_pass={pass_n}/{len(targets)}")
        print()

    if cart_files:
        print("[cart]")
        targets = cart_files if args.all else [newest(cart_files)]
        pass_n = 0
        n = 0
        for p in targets:
            if p is None:
                continue
            n += 1
            try:
                r = analyze_cart_file(p)
            except Exception as e:
                print(f"{p.name}: error: {e}")
                continue
            pass_n += int(r["pass"])
            print(
                f"{p.name}: pass={int(r['pass'])} dur={r['duration_s']:.2f}s rows={int(r['rows'])} "
                f"err_inf_max={r['err_inf_max']:.5f} err_inf_p99={r['err_inf_p99']:.5f} "
                f"dom=J{int(r['dom_axis'])} flips={int(r['dom_sign_flips'])} "
                f"near0={r['dom_near_zero_ratio']:.3f}"
            )
        if n > 0:
            print(f"cart_pass={pass_n}/{n}")


if __name__ == "__main__":
    main()
