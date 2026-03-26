#!/usr/bin/env python3
import argparse
import csv
import json
import math
import random
import time
import urllib.request
from pathlib import Path


def build_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


class RobotApi:
    def __init__(self, base_url: str):
        self.base = base_url.rstrip("/")
        self.op = build_opener()

    def get_json(self, path: str):
        data = self.op.open(self.base + path, timeout=2).read().decode("utf-8", "ignore")
        return json.loads(data)

    def post_text(self, path: str):
        req = urllib.request.Request(self.base + path, data=b"", method="POST")
        return self.op.open(req, timeout=2).read().decode("utf-8", "ignore").strip()


def wait_motion_done(api: RobotApi, timeout_s: float):
    t0 = time.time()
    saw_running = False
    last = api.get_json("/api/state")
    while time.time() - t0 < timeout_s:
        st = api.get_json("/api/state")
        last = st
        running = bool(st.get("running", False))
        if running:
            saw_running = True
        if saw_running and (not running):
            return True, saw_running, st
        time.sleep(0.10)
    return False, saw_running, last


def wait_idle_stable(api: RobotApi, timeout_s: float, stable_s: float = 0.25):
    t0 = time.time()
    idle_since = None
    last = api.get_json("/api/state")
    while time.time() - t0 < timeout_s:
        st = api.get_json("/api/state")
        last = st
        running = bool(st.get("running", False))
        now = time.time()
        if not running:
            if idle_since is None:
                idle_since = now
            if now - idle_since >= stable_s:
                return True, st
        else:
            idle_since = None
        time.sleep(0.05)
    return False, last


def vec_norm3(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def make_cases(trans_limit_m: float,
               min_trans_m: float,
               rot_limit_rad: float,
               n_random: int,
               seed: int,
               translation_only: bool):
    cases = []
    t = min(0.03, trans_limit_m)
    r = min(math.radians(10.0), rot_limit_rad)
    axes = [
        [t, 0, 0, 0, 0, 0],
        [-t, 0, 0, 0, 0, 0],
        [0, t, 0, 0, 0, 0],
        [0, -t, 0, 0, 0, 0],
        [0, 0, t, 0, 0, 0],
        [0, 0, -t, 0, 0, 0],
        [t, t, 0, 0, 0, 0],
        [t, 0, t, 0, 0, 0],
        [0, t, t, 0, 0, 0],
        [t, -t, t, 0, 0, 0],
    ]
    if not translation_only:
        axes.extend([
            [0, 0, 0, r, 0, 0],
            [0, 0, 0, -r, 0, 0],
            [0, 0, 0, 0, r, 0],
            [0, 0, 0, 0, -r, 0],
            [0, 0, 0, 0, 0, r],
            [0, 0, 0, 0, 0, -r],
        ])
    cases.extend(axes)

    random.seed(seed)
    for _ in range(max(0, n_random)):
        dx = 0.0
        dy = 0.0
        dz = 0.0
        if min_trans_m > 0.0:
            # Rejection sampling to enforce minimum translation magnitude.
            for _k in range(256):
                tx = random.uniform(-trans_limit_m, trans_limit_m)
                ty = random.uniform(-trans_limit_m, trans_limit_m)
                tz = random.uniform(-trans_limit_m, trans_limit_m)
                if vec_norm3([tx, ty, tz]) >= min_trans_m:
                    dx, dy, dz = tx, ty, tz
                    break
        else:
            dx = random.uniform(-trans_limit_m, trans_limit_m)
            dy = random.uniform(-trans_limit_m, trans_limit_m)
            dz = random.uniform(-trans_limit_m, trans_limit_m)
        rx = 0.0 if translation_only else random.uniform(-rot_limit_rad, rot_limit_rad)
        ry = 0.0 if translation_only else random.uniform(-rot_limit_rad, rot_limit_rad)
        rz = 0.0 if translation_only else random.uniform(-rot_limit_rad, rot_limit_rad)
        cases.append([dx, dy, dz, rx, ry, rz])
    return cases


def save_csv(rows, path: Path):
    fields = [
        "idx",
        "ok",
        "saw_running",
        "cmd_dx",
        "cmd_dy",
        "cmd_dz",
        "cmd_rx",
        "cmd_ry",
        "cmd_rz",
        "cmd_move_m",
        "exec_dx",
        "exec_dy",
        "exec_dz",
        "exec_dr",
        "exec_move_m",
        "progress_ratio",
        "before_x",
        "before_y",
        "before_z",
        "after_x",
        "after_y",
        "after_z",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def try_plot(rows, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    idx = [r["idx"] for r in rows]
    cmd = [[r["cmd_dx"], r["cmd_dy"], r["cmd_dz"]] for r in rows]
    exe = [[r["exec_dx"], r["exec_dy"], r["exec_dz"]] for r in rows]
    pr = [r["progress_ratio"] for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    labels = ["X", "Y", "Z"]
    colors = ["#1f77b4", "#2ca02c", "#d62728"]
    for i in range(3):
        axes[0, 0].plot(idx, [v[i] for v in cmd], color=colors[i], label=f"cmd {labels[i]}", linewidth=1.4)
        axes[0, 1].plot(idx, [v[i] for v in exe], color=colors[i], label=f"exec {labels[i]}", linewidth=1.4)
    axes[0, 0].set_title("Commanded Delta XYZ [m]")
    axes[0, 1].set_title("Executed Delta XYZ [m]")
    axes[0, 0].legend(loc="best", fontsize=9)
    axes[0, 1].legend(loc="best", fontsize=9)
    axes[1, 0].plot(idx, pr, color="#9467bd", linewidth=1.5)
    axes[1, 0].set_title("Progress Ratio (|exec_xyz| / |cmd_xyz|)")
    axes[1, 0].set_ylim(0.0, max(1.05, max(pr) if pr else 1.05))
    axes[1, 1].axis("off")
    fig.savefig(out_dir / "hmi_bounded_autotest_xyz_progress.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Bounded HMI MoveL autotest (case102) with summary CSV/plots.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--out-dir", default="runtime_records/test_outputs/hmi_bounded_autotest")
    ap.add_argument("--trans-limit-m", type=float, default=0.05)
    ap.add_argument("--rot-limit-deg", type=float, default=30.0)
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20260314)
    ap.add_argument("--timeout-s", type=float, default=18.0)
    ap.add_argument("--stop-on-fail", action="store_true")
    ap.add_argument("--translation-only", action="store_true")
    ap.add_argument("--min-trans-m", type=float, default=0.0)
    args = ap.parse_args()

    trans_limit_m = max(1e-4, min(0.20, args.trans_limit_m))
    min_trans_m = max(0.0, min(trans_limit_m, args.min_trans_m))
    rot_limit_rad = math.radians(max(0.1, min(180.0, args.rot_limit_deg)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    api = RobotApi(args.base_url)
    print("set src:", api.post_text("/api/src?m=hmi"))

    cases = make_cases(trans_limit_m,
                       min_trans_m,
                       rot_limit_rad,
                       args.n_random,
                       args.seed,
                       args.translation_only)
    rows = []
    fail_count = 0

    for idx, cmd in enumerate(cases, start=1):
        idle_ok, _ = wait_idle_stable(api, timeout_s=max(2.0, 0.2 * args.timeout_s), stable_s=0.25)
        if not idle_ok:
            fail_count += 1
            print(f"[{idx}] skip: controller not idle-stable before send")
            if args.stop_on_fail:
                break
            continue

        cmd = [
            clamp(cmd[0], -trans_limit_m, trans_limit_m),
            clamp(cmd[1], -trans_limit_m, trans_limit_m),
            clamp(cmd[2], -trans_limit_m, trans_limit_m),
            clamp(cmd[3], -rot_limit_rad, rot_limit_rad),
            clamp(cmd[4], -rot_limit_rad, rot_limit_rad),
            clamp(cmd[5], -rot_limit_rad, rot_limit_rad),
        ]
        st0 = api.get_json("/api/state")
        tcp0 = st0.get("tcp", [0, 0, 0, 0, 0, 0])

        cmd_csv = ",".join(f"{v:.9f}" for v in cmd)
        resp = api.post_text(f"/api/hmi_base?p={cmd_csv}")
        if resp != "ok":
            fail_count += 1
            print(f"[{idx}] send failed: {resp}")
            if args.stop_on_fail:
                break
            continue

        ok, saw_running, st1 = wait_motion_done(api, args.timeout_s)
        tcp1 = st1.get("tcp", [0, 0, 0, 0, 0, 0])
        exec_xyz = [tcp1[i] - tcp0[i] for i in range(3)]
        exec_rot = [tcp1[i] - tcp0[i] for i in range(3, 6)]
        cmd_move_m = vec_norm3(cmd[:3])
        exec_move_m = vec_norm3(exec_xyz)
        progress_ratio = exec_move_m / cmd_move_m if cmd_move_m > 1e-9 else 1.0

        row = {
            "idx": idx,
            "ok": int(ok),
            "saw_running": int(saw_running),
            "cmd_dx": cmd[0],
            "cmd_dy": cmd[1],
            "cmd_dz": cmd[2],
            "cmd_rx": cmd[3],
            "cmd_ry": cmd[4],
            "cmd_rz": cmd[5],
            "cmd_move_m": cmd_move_m,
            "exec_dx": exec_xyz[0],
            "exec_dy": exec_xyz[1],
            "exec_dz": exec_xyz[2],
            "exec_dr": math.sqrt(exec_rot[0] ** 2 + exec_rot[1] ** 2 + exec_rot[2] ** 2),
            "exec_move_m": exec_move_m,
            "progress_ratio": progress_ratio,
            "before_x": tcp0[0],
            "before_y": tcp0[1],
            "before_z": tcp0[2],
            "after_x": tcp1[0],
            "after_y": tcp1[1],
            "after_z": tcp1[2],
        }
        rows.append(row)
        if not ok:
            fail_count += 1
        print(
            f"[{idx:03d}] ok={int(ok)} run={int(saw_running)} "
            f"cmd_xyz=({cmd[0]:+.3f},{cmd[1]:+.3f},{cmd[2]:+.3f}) "
            f"exec_xyz=({exec_xyz[0]:+.3f},{exec_xyz[1]:+.3f},{exec_xyz[2]:+.3f}) "
            f"progress={progress_ratio:.3f}"
        )
        if (not ok) and args.stop_on_fail:
            break
        time.sleep(0.05)

    csv_path = out_dir / "hmi_bounded_autotest_summary.csv"
    save_csv(rows, csv_path)
    try_plot(rows, out_dir)

    total = len(rows)
    success = sum(1 for r in rows if r["ok"] == 1)
    print(f"summary: total={total} success={success} fail={fail_count} csv={csv_path}")


if __name__ == "__main__":
    main()
