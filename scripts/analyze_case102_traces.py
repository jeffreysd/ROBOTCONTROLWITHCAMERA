#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class CaseSpec:
    name: str
    actual_csv: Path
    sim_csv: Optional[Path]
    delta_xyz: np.ndarray


def load_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError(f"empty csv: {path}")
    out: dict[str, np.ndarray] = {}
    for key in reader.fieldnames or []:
        out[key] = np.asarray([float(r[key]) for r in rows], dtype=float)
    return out


def stack_pose_xyz(cols: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    return np.column_stack([cols[f"{prefix}{i}"] for i in range(3)])


def stack_pose_xyz_any(cols: dict[str, np.ndarray], prefixes: list[str]) -> np.ndarray:
    for prefix in prefixes:
        names = [f"{prefix}{i}" for i in range(3)]
        if all(name in cols for name in names):
            return np.column_stack([cols[name] for name in names])
    raise KeyError(f"none of pose prefixes found: {prefixes}")


def active_slice(cols: dict[str, np.ndarray]) -> np.ndarray:
    if "motion_active" not in cols:
        return np.ones_like(next(iter(cols.values())), dtype=bool)
    return cols["motion_active"] > 0.5


def normalize_t(t: np.ndarray) -> np.ndarray:
    return t - t[0]


def regularize_time_for_derivative(t: np.ndarray) -> tuple[np.ndarray, float, float]:
    if len(t) <= 1:
        return t.copy(), 0.0, 0.0
    dt = np.diff(t)
    dt_pos = dt[dt > 1e-9]
    if len(dt_pos) == 0:
        return t.copy(), 0.0, 0.0
    dt_med = float(np.median(dt_pos))
    dt_floor = max(1e-4, 0.25 * dt_med)
    t_reg = np.empty_like(t)
    t_reg[0] = t[0]
    for i in range(1, len(t)):
        step = t[i] - t[i - 1]
        t_reg[i] = t_reg[i - 1] + max(step, dt_floor)
    return t_reg, dt_med, dt_floor


def lowpass_1d(y: np.ndarray, window: int, passes: int) -> np.ndarray:
    if y.size == 0:
        return y.copy()
    w = int(max(1, window))
    if w % 2 == 0:
        w += 1
    if w <= 1:
        return y.copy()
    k = np.ones(w, dtype=float) / float(w)
    out = y.astype(float, copy=True)
    n_pass = int(max(1, passes))
    pad = w // 2
    for _ in range(n_pass):
        out = np.convolve(np.pad(out, (pad, pad), mode="edge"), k, mode="valid")
    return out


def lowpass_xyz(p: np.ndarray, window: int, passes: int) -> np.ndarray:
    if p.size == 0:
        return p.copy()
    out = np.empty_like(p, dtype=float)
    for i in range(p.shape[1]):
        out[:, i] = lowpass_1d(p[:, i], window=window, passes=passes)
    return out


def derivative_vectors(p: np.ndarray, t_reg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = np.gradient(p, t_reg, axis=0, edge_order=1)
    a = np.gradient(v, t_reg, axis=0, edge_order=1)
    j = np.gradient(a, t_reg, axis=0, edge_order=1)
    return v, a, j


def derivative_magnitudes_dual(p: np.ndarray,
                               t: np.ndarray,
                               filter_window: int = 9,
                               filter_passes: int = 2) -> dict[str, np.ndarray | float]:
    if len(t) < 3:
        z = np.zeros_like(t, dtype=float)
        return {
            "v_raw": z,
            "a_raw": z,
            "j_raw": z,
            "v_filt": z,
            "a_filt": z,
            "j_filt": z,
            "dt_med": 0.0,
            "dt_floor": 0.0,
        }
    t_reg, dt_med, dt_floor = regularize_time_for_derivative(t)
    v_raw_vec, a_raw_vec, j_raw_vec = derivative_vectors(p, t_reg)
    p_f = lowpass_xyz(p, window=filter_window, passes=filter_passes)
    v_f_vec, a_f_vec, j_f_vec = derivative_vectors(p_f, t_reg)
    return {
        "v_raw": np.linalg.norm(v_raw_vec, axis=1),
        "a_raw": np.linalg.norm(a_raw_vec, axis=1),
        "j_raw": np.linalg.norm(j_raw_vec, axis=1),
        "v_filt": np.linalg.norm(v_f_vec, axis=1),
        "a_filt": np.linalg.norm(a_f_vec, axis=1),
        "j_filt": np.linalg.norm(j_f_vec, axis=1),
        "dt_med": dt_med,
        "dt_floor": dt_floor,
    }


def speed_stopgo_metrics(speed: np.ndarray) -> dict[str, float]:
    if speed.size < 8:
        return {
            "v_mean_mid": float("nan"),
            "v_cv_mid": float("nan"),
            "v_ripple_mid": float("nan"),
            "v_steady_ratio_mid": float("nan"),
            "v_plateau_ratio_mid": float("nan"),
            "v_trough_count_mid": 0.0,
            "v_trough_density_mid": 0.0,
        }

    n = speed.size
    lo = int(0.1 * n)
    hi = int(0.9 * n)
    if hi - lo < 6:
        lo = 1
        hi = n - 1
    s_mid = speed[lo:hi]
    if s_mid.size < 6:
        return {
            "v_mean_mid": float("nan"),
            "v_cv_mid": float("nan"),
            "v_ripple_mid": float("nan"),
            "v_steady_ratio_mid": float("nan"),
            "v_plateau_ratio_mid": float("nan"),
            "v_trough_count_mid": 0.0,
            "v_trough_density_mid": 0.0,
        }

    med = float(np.median(s_mid))
    if not np.isfinite(med) or med <= 1e-9:
        return {
            "v_mean_mid": float(np.mean(s_mid)) if np.all(np.isfinite(s_mid)) else float("nan"),
            "v_cv_mid": float("nan"),
            "v_ripple_mid": float("nan"),
            "v_steady_ratio_mid": float("nan"),
            "v_plateau_ratio_mid": float("nan"),
            "v_trough_count_mid": 0.0,
            "v_trough_density_mid": 0.0,
        }

    mean = float(np.mean(s_mid))
    q50 = float(np.quantile(s_mid, 0.50))
    q80 = float(np.quantile(s_mid, 0.80))
    cruise_ref = max(1e-9, max(q50, q80))
    cruise_band = max(1e-9, 0.06 * cruise_ref)
    cruise_lo = cruise_ref - cruise_band
    cruise_hi = cruise_ref + cruise_band
    run_lo = 0
    run_len = 0
    best_lo = 0
    best_len = 0
    for i, v in enumerate(s_mid):
        in_cruise = (v >= cruise_lo) and (v <= cruise_hi)
        if in_cruise:
            if run_len == 0:
                run_lo = i
            run_len += 1
        elif run_len > 0:
            if run_len > best_len:
                best_len = run_len
                best_lo = run_lo
            run_len = 0
    if run_len > best_len:
        best_len = run_len
        best_lo = run_lo
    steady_ratio_mid = float(best_len) / max(1.0, float(s_mid.size))
    min_steady_len = max(12, int(0.20 * s_mid.size))
    if best_len >= min_steady_len:
        steady = s_mid[best_lo : best_lo + best_len]
        steady_mean = float(np.mean(steady))
        steady_std = float(np.std(steady))
        cv = steady_std / max(1e-9, steady_mean)
        ripple_mid = float(np.quantile(np.abs(steady - cruise_ref), 0.95) / cruise_ref)
    else:
        std = float(np.std(s_mid))
        cv = std / max(1e-9, mean)
        p05 = float(np.quantile(s_mid, 0.05))
        p95 = float(np.quantile(s_mid, 0.95))
        ripple_mid = max(0.0, 0.5 * (p95 - p05) / max(1e-9, q50))
    plateau = float(np.mean((s_mid >= 0.85 * med) & (s_mid <= 1.15 * med)))

    trough_thr = 0.90 * cruise_ref
    neigh_thr = 1.02 * cruise_ref
    trough_count = 0
    for i in range(1, s_mid.size - 1):
        if s_mid[i] < trough_thr and s_mid[i - 1] > neigh_thr and s_mid[i + 1] > neigh_thr:
            trough_count += 1
    trough_density = trough_count / max(1.0, float(s_mid.size))

    return {
        "v_mean_mid": mean,
        "v_cv_mid": cv,
        "v_ripple_mid": ripple_mid,
        "v_steady_ratio_mid": steady_ratio_mid,
        "v_plateau_ratio_mid": plateau,
        "v_trough_count_mid": float(trough_count),
        "v_trough_density_mid": trough_density,
    }


def line_metrics(path_xyz: np.ndarray, line_start: np.ndarray, line_end: np.ndarray) -> dict[str, float]:
    line_vec = line_end - line_start
    line_len = float(np.linalg.norm(line_vec))
    if line_len < 1e-12:
        return {
            "line_len_m": line_len,
            "path_len_m": 0.0,
            "end_err_m": float(np.linalg.norm(path_xyz[-1] - line_end)),
            "max_dev_m": 0.0,
            "mean_dev_m": 0.0,
            "dir_err_deg": 0.0,
        }

    line_dir = line_vec / line_len
    rel = path_xyz - line_start[None, :]
    proj = rel @ line_dir
    closest = line_start[None, :] + np.outer(proj, line_dir)
    dev = np.linalg.norm(path_xyz - closest, axis=1)

    seg = np.diff(path_xyz, axis=0)
    path_len = float(np.sum(np.linalg.norm(seg, axis=1)))
    disp = path_xyz[-1] - path_xyz[0]
    disp_len = float(np.linalg.norm(disp))
    if disp_len < 1e-12:
        dir_err = 0.0
    else:
        c = float(np.clip(np.dot(disp / disp_len, line_dir), -1.0, 1.0))
        dir_err = float(np.degrees(np.arccos(c)))

    return {
        "line_len_m": line_len,
        "path_len_m": path_len,
        "end_err_m": float(np.linalg.norm(path_xyz[-1] - line_end)),
        "max_dev_m": float(np.max(dev)),
        "mean_dev_m": float(np.mean(dev)),
        "dir_err_deg": dir_err,
    }


def projection_and_offaxis(path_xyz: np.ndarray,
                           line_start: np.ndarray,
                           line_end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    line_vec = line_end - line_start
    line_len = float(np.linalg.norm(line_vec))
    if line_len < 1e-12:
        return np.zeros(path_xyz.shape[0], dtype=float), np.zeros(path_xyz.shape[0], dtype=float)
    line_dir = line_vec / line_len
    rel = path_xyz - line_start[None, :]
    proj_m = rel @ line_dir
    closest = line_start[None, :] + np.outer(proj_m, line_dir)
    offaxis_m = np.linalg.norm(path_xyz - closest, axis=1)
    return proj_m, offaxis_m


def count_sign_flips(x: np.ndarray, eps: float) -> int:
    if x.size <= 1:
        return 0
    s = np.zeros_like(x, dtype=int)
    s[x > eps] = 1
    s[x < -eps] = -1
    nz = s[s != 0]
    if nz.size <= 1:
        return 0
    return int(np.sum(nz[1:] * nz[:-1] < 0))


def progress_metrics(path_xyz: np.ndarray,
                     line_start: np.ndarray,
                     line_end: np.ndarray,
                     t: np.ndarray) -> dict[str, float]:
    proj_m, _ = projection_and_offaxis(path_xyz, line_start, line_end)
    line_len = float(max(1e-12, np.linalg.norm(line_end - line_start)))
    prog = proj_m / line_len
    dp = np.diff(proj_m)
    if t.size >= 2:
        dt = np.diff(t)
        dt_pos = dt[dt > 1e-9]
        dt_floor = max(1e-4, 0.25 * float(np.median(dt_pos))) if dt_pos.size else 1e-4
        dt_safe = np.maximum(dt, dt_floor)
        pv = dp / dt_safe
    else:
        pv = np.zeros(0, dtype=float)
    neg_dp = dp[dp < -1e-6]
    backtrack_m = float(-np.sum(neg_dp)) if neg_dp.size else 0.0
    nonmono_ratio = float(np.mean(dp < -1e-6)) if dp.size else 0.0
    return {
        "progress_end": float(prog[-1]) if prog.size else 0.0,
        "progress_min": float(np.min(prog)) if prog.size else 0.0,
        "progress_max": float(np.max(prog)) if prog.size else 0.0,
        "progress_backtrack_m": backtrack_m,
        "progress_nonmono_ratio": nonmono_ratio,
        "progress_sign_flips": float(count_sign_flips(pv, eps=1e-4)),
        "progress_v_p95": float(np.quantile(np.abs(pv), 0.95)) if pv.size else 0.0,
        "progress_v_max": float(np.max(np.abs(pv))) if pv.size else 0.0,
    }


def offaxis_dyn_metrics(path_xyz: np.ndarray,
                        line_start: np.ndarray,
                        line_end: np.ndarray,
                        t: np.ndarray) -> dict[str, float]:
    _, offaxis_m = projection_and_offaxis(path_xyz, line_start, line_end)
    if offaxis_m.size < 3 or t.size < 3:
        return {
            "offaxis_max_m": float(np.max(offaxis_m)) if offaxis_m.size else 0.0,
            "offaxis_rms_m": float(np.sqrt(np.mean(np.square(offaxis_m)))) if offaxis_m.size else 0.0,
            "offaxis_v_p95": 0.0,
            "offaxis_a_p95": 0.0,
        }
    t_reg, _, _ = regularize_time_for_derivative(t)
    off_v = np.gradient(offaxis_m, t_reg, edge_order=1)
    off_a = np.gradient(off_v, t_reg, edge_order=1)
    return {
        "offaxis_max_m": float(np.max(offaxis_m)),
        "offaxis_rms_m": float(np.sqrt(np.mean(np.square(offaxis_m)))),
        "offaxis_v_p95": float(np.quantile(np.abs(off_v), 0.95)),
        "offaxis_a_p95": float(np.quantile(np.abs(off_a), 0.95)),
    }


def maybe_quantile(x: np.ndarray, q: float) -> float:
    if x.size == 0:
        return float("nan")
    return float(np.quantile(x, q))


def required_steady_ratio_mid(req_dist_m: float) -> float:
    if not np.isfinite(req_dist_m) or req_dist_m < 0.06:
        return 0.18
    if req_dist_m >= 0.10:
        return 0.38
    return 0.30


def quality_gate(prefix: str,
                 line_m: dict[str, float],
                 smooth_m: dict[str, float],
                 prog_m: dict[str, float],
                 offdyn_m: dict[str, float],
                 jerk_mag: np.ndarray,
                 gate_offaxis_max_m: float,
                 gate_end_err_max_m: float,
                 gate_backtrack_max_m: float,
                 gate_sign_flips_max: int,
                 gate_jerk_p95_max: float,
                 gate_v_ripple_max: float,
                 gate_v_cv_max: float,
                 gate_trough_density_max: float,
                 gate_offaxis_v_p95_max: float,
                 gate_offaxis_a_p95_max: float) -> tuple[bool, str]:
    reasons: list[str] = []
    if line_m["max_dev_m"] > gate_offaxis_max_m:
        reasons.append(f"{prefix}_max_dev={line_m['max_dev_m']:.6g}>{gate_offaxis_max_m:.6g}")
    if line_m["end_err_m"] > gate_end_err_max_m:
        reasons.append(f"{prefix}_end_err={line_m['end_err_m']:.6g}>{gate_end_err_max_m:.6g}")
    if prog_m["progress_backtrack_m"] > gate_backtrack_max_m:
        reasons.append(f"{prefix}_backtrack={prog_m['progress_backtrack_m']:.6g}>{gate_backtrack_max_m:.6g}")
    if int(round(prog_m["progress_sign_flips"])) > gate_sign_flips_max:
        reasons.append(f"{prefix}_sign_flips={int(round(prog_m['progress_sign_flips']))}>{gate_sign_flips_max}")

    jerk_p95 = maybe_quantile(np.abs(jerk_mag), 0.95)
    if np.isfinite(jerk_p95) and jerk_p95 > gate_jerk_p95_max:
        reasons.append(f"{prefix}_jerk_p95={jerk_p95:.6g}>{gate_jerk_p95_max:.6g}")
    req_dist_m = float(line_m.get("line_len_m", float("nan")))
    steady_req = required_steady_ratio_mid(req_dist_m)
    steady_ratio_mid = smooth_m.get("v_steady_ratio_mid", float("nan"))
    if (
        np.isfinite(req_dist_m)
        and req_dist_m >= 0.06
        and (not np.isfinite(steady_ratio_mid) or steady_ratio_mid < steady_req)
    ):
        reasons.append(
            f"{prefix}_v_steady_ratio_mid={steady_ratio_mid:.6g}<{steady_req:.6g}"
        )
    if np.isfinite(smooth_m.get("v_ripple_mid", float("nan"))) and smooth_m["v_ripple_mid"] > gate_v_ripple_max:
        reasons.append(f"{prefix}_v_ripple_mid={smooth_m['v_ripple_mid']:.6g}>{gate_v_ripple_max:.6g}")
    if np.isfinite(smooth_m.get("v_cv_mid", float("nan"))) and smooth_m["v_cv_mid"] > gate_v_cv_max:
        reasons.append(f"{prefix}_v_cv_mid={smooth_m['v_cv_mid']:.6g}>{gate_v_cv_max:.6g}")
    if np.isfinite(smooth_m.get("v_trough_density_mid", float("nan"))) and smooth_m["v_trough_density_mid"] > gate_trough_density_max:
        reasons.append(f"{prefix}_trough_density={smooth_m['v_trough_density_mid']:.6g}>{gate_trough_density_max:.6g}")
    if offdyn_m["offaxis_v_p95"] > gate_offaxis_v_p95_max:
        reasons.append(f"{prefix}_offaxis_v_p95={offdyn_m['offaxis_v_p95']:.6g}>{gate_offaxis_v_p95_max:.6g}")
    if offdyn_m["offaxis_a_p95"] > gate_offaxis_a_p95_max:
        reasons.append(f"{prefix}_offaxis_a_p95={offdyn_m['offaxis_a_p95']:.6g}>{gate_offaxis_a_p95_max:.6g}")
    ok = len(reasons) == 0
    return ok, "ok" if ok else ";".join(reasons)


def set_equal_axes_3d(ax, xyz_stack: np.ndarray) -> None:
    if xyz_stack.size == 0:
        return
    mins = np.min(xyz_stack, axis=0)
    maxs = np.max(xyz_stack, axis=0)
    center = 0.5 * (mins + maxs)
    span = np.max(maxs - mins)
    if not np.isfinite(span) or span < 1e-9:
        span = 1e-3
    half = 0.5 * span
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    try:
        ax.set_box_aspect((1.0, 1.0, 1.0))
    except Exception:
        pass
    # avoid huge scientific offset text that visually exaggerates tiny quantization
    try:
        ax.xaxis.get_major_formatter().set_useOffset(False)
        ax.yaxis.get_major_formatter().set_useOffset(False)
        ax.zaxis.get_major_formatter().set_useOffset(False)
    except Exception:
        pass


def plot_trajectory(case_name: str,
                    out_path: Path,
                    req_line: np.ndarray,
                    cmd_xyz: np.ndarray,
                    act_xyz: np.ndarray,
                    sim_xyz: Optional[np.ndarray]) -> None:
    origin = req_line[0].copy()
    req_local = req_line - origin[None, :]
    cmd_local = cmd_xyz - origin[None, :]
    act_local = act_xyz - origin[None, :]
    sim_local = None if sim_xyz is None else (sim_xyz - origin[None, :])

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(req_local[:, 0], req_local[:, 1], req_local[:, 2], "k--", linewidth=2.0, label="Requested line")
    ax.plot(cmd_local[:, 0], cmd_local[:, 1], cmd_local[:, 2], color="#ff7f0e", linewidth=1.8, label="Planner path (q_send)")
    ax.plot(act_local[:, 0], act_local[:, 1], act_local[:, 2], color="#1f77b4", linewidth=1.8, label="Actual path (q_meas)")
    if sim_local is not None:
        ax.plot(sim_local[:, 0], sim_local[:, 1], sim_local[:, 2], color="#2ca02c", linewidth=1.6, label="Simulation path")

    ax.scatter(req_local[0, 0], req_local[0, 1], req_local[0, 2], c="k", s=26, marker="o")
    ax.scatter(req_local[-1, 0], req_local[-1, 1], req_local[-1, 2], c="k", s=26, marker="x")
    stack_list = [req_local, cmd_local, act_local]
    if sim_local is not None:
        stack_list.append(sim_local)
    set_equal_axes_3d(ax, np.vstack(stack_list))
    ax.set_xlabel("X_local [m]")
    ax.set_ylabel("Y_local [m]")
    ax.set_zlabel("Z_local [m]")
    ax.set_title(f"{case_name} | TCP Trajectory (Local Frame)")
    ax.legend(loc="best")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def interp_on_progress(progress: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    p = np.clip(progress, 0.0, 1.0)
    order = np.argsort(p)
    p_sorted = p[order]
    v_sorted = values[order]
    p_unique, idx = np.unique(p_sorted, return_index=True)
    v_unique = v_sorted[idx]
    if len(p_unique) < 2:
        return np.full_like(grid, np.nan)
    return np.interp(grid, p_unique, v_unique)


def plot_vaj(case_name: str,
             out_path: Path,
             t_act: np.ndarray,
             act_raw: tuple[np.ndarray, np.ndarray, np.ndarray],
             act_filt: tuple[np.ndarray, np.ndarray, np.ndarray],
             t_cmd: np.ndarray,
             cmd_raw: tuple[np.ndarray, np.ndarray, np.ndarray],
             cmd_filt: tuple[np.ndarray, np.ndarray, np.ndarray],
             sim_triplet: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None) -> None:
    act_v_raw, act_a_raw, act_j_raw = act_raw
    act_v_f, act_a_f, act_j_f = act_filt
    cmd_v_raw, cmd_a_raw, cmd_j_raw = cmd_raw
    cmd_v_f, cmd_a_f, cmd_j_f = cmd_filt
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    axes[0].plot(t_act, act_v_raw, color="#1f77b4", linewidth=0.7, alpha=0.30, label="Actual raw")
    axes[0].plot(t_cmd, cmd_v_raw, color="#ff7f0e", linewidth=0.7, alpha=0.30, label="Planner raw")
    axes[0].plot(t_act, act_v_f, color="#1f77b4", linewidth=1.8, label="Actual filtered")
    axes[0].plot(t_cmd, cmd_v_f, color="#ff7f0e", linewidth=1.6, label="Planner filtered")
    axes[1].plot(t_act, act_a_raw, color="#1f77b4", linewidth=0.7, alpha=0.30, label="Actual raw")
    axes[1].plot(t_cmd, cmd_a_raw, color="#ff7f0e", linewidth=0.7, alpha=0.30, label="Planner raw")
    axes[1].plot(t_act, act_a_f, color="#1f77b4", linewidth=1.8, label="Actual filtered")
    axes[1].plot(t_cmd, cmd_a_f, color="#ff7f0e", linewidth=1.6, label="Planner filtered")
    axes[2].plot(t_act, act_j_raw, color="#1f77b4", linewidth=0.7, alpha=0.30, label="Actual raw")
    axes[2].plot(t_cmd, cmd_j_raw, color="#ff7f0e", linewidth=0.7, alpha=0.30, label="Planner raw")
    axes[2].plot(t_act, act_j_f, color="#1f77b4", linewidth=1.8, label="Actual filtered")
    axes[2].plot(t_cmd, cmd_j_f, color="#ff7f0e", linewidth=1.6, label="Planner filtered")

    if sim_triplet is not None:
        t_sim, sim_v_raw, sim_a_raw, sim_j_raw, sim_v_f, sim_a_f, sim_j_f = sim_triplet
        axes[0].plot(t_sim, sim_v_raw, color="#2ca02c", linewidth=0.7, alpha=0.25, label="Simulation raw")
        axes[1].plot(t_sim, sim_a_raw, color="#2ca02c", linewidth=0.7, alpha=0.25, label="Simulation raw")
        axes[2].plot(t_sim, sim_j_raw, color="#2ca02c", linewidth=0.7, alpha=0.25, label="Simulation raw")
        axes[0].plot(t_sim, sim_v_f, color="#2ca02c", linewidth=1.3, label="Simulation filtered")
        axes[1].plot(t_sim, sim_a_f, color="#2ca02c", linewidth=1.3, label="Simulation filtered")
        axes[2].plot(t_sim, sim_j_f, color="#2ca02c", linewidth=1.3, label="Simulation filtered")

    axes[0].set_ylabel("|v| [m/s]")
    axes[1].set_ylabel("|a| [m/s^2]")
    axes[2].set_ylabel("|j| [m/s^3]")
    axes[2].set_xlabel("t [s]")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")
    fig.suptitle(f"{case_name} | TCP Speed/Accel/Jerk (raw + filtered)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_progress_compare(case_name: str,
                          out_path: Path,
                          prog_act: np.ndarray,
                          act_triplet: tuple[np.ndarray, np.ndarray, np.ndarray],
                          prog_sim: Optional[np.ndarray],
                          sim_triplet: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
    if prog_sim is None or sim_triplet is None:
        return
    grid = np.linspace(0.0, 1.0, 240)
    av, aa, aj = act_triplet
    sv, sa, sj = sim_triplet
    av_i = interp_on_progress(prog_act, av, grid)
    aa_i = interp_on_progress(prog_act, aa, grid)
    aj_i = interp_on_progress(prog_act, aj, grid)
    sv_i = interp_on_progress(prog_sim, sv, grid)
    sa_i = interp_on_progress(prog_sim, sa, grid)
    sj_i = interp_on_progress(prog_sim, sj, grid)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    axes[0].plot(grid, av_i, color="#1f77b4", linewidth=1.6, label="Actual")
    axes[0].plot(grid, sv_i, color="#2ca02c", linewidth=1.4, label="Simulation")
    axes[1].plot(grid, aa_i, color="#1f77b4", linewidth=1.6, label="Actual")
    axes[1].plot(grid, sa_i, color="#2ca02c", linewidth=1.4, label="Simulation")
    axes[2].plot(grid, aj_i, color="#1f77b4", linewidth=1.6, label="Actual")
    axes[2].plot(grid, sj_i, color="#2ca02c", linewidth=1.4, label="Simulation")

    axes[0].set_ylabel("|v| [m/s]")
    axes[1].set_ylabel("|a| [m/s^2]")
    axes[2].set_ylabel("|j| [m/s^3]")
    axes[2].set_xlabel("normalized progress")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")
    fig.suptitle(f"{case_name} | Actual vs Simulation (Progress-Normalized)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def parse_case_spec(raw: str) -> CaseSpec:
    # name,actual_csv,sim_csv_or_dash,dx,dy,dz
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 6:
        raise ValueError(f"bad --case spec: {raw}")
    name = parts[0]
    actual_csv = Path(parts[1])
    sim_csv = None if parts[2] in {"", "-", "none", "NONE"} else Path(parts[2])
    delta_xyz = np.asarray([float(parts[3]), float(parts[4]), float(parts[5])], dtype=float)
    return CaseSpec(name=name, actual_csv=actual_csv, sim_csv=sim_csv, delta_xyz=delta_xyz)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze case102 TCP linearity and VAJ.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--case", action="append", required=True,
                        help="name,actual_tcp_csv,sim_tcp_csv_or_dash,dx,dy,dz")
    parser.add_argument("--gate-offaxis-max-m", type=float, default=0.002)
    parser.add_argument("--gate-end-err-max-m", type=float, default=0.002)
    parser.add_argument("--gate-backtrack-max-m", type=float, default=0.0005)
    parser.add_argument("--gate-sign-flips-max", type=int, default=0)
    parser.add_argument("--gate-jerk-p95-max", type=float, default=20.0)
    parser.add_argument("--gate-v-ripple-max", type=float, default=0.005)
    parser.add_argument("--gate-v-cv-max", type=float, default=0.25)
    parser.add_argument("--gate-trough-density-max", type=float, default=0.02)
    parser.add_argument("--gate-offaxis-v-p95-max", type=float, default=0.02)
    parser.add_argument("--gate-offaxis-a-p95-max", type=float, default=1.0)
    parser.add_argument("--deriv-filter-window", type=int, default=9)
    parser.add_argument("--deriv-filter-passes", type=int, default=2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [parse_case_spec(s) for s in args.case]
    summary_rows: list[dict[str, object]] = []

    for spec in specs:
        act_cols = load_csv(spec.actual_csv)
        act_mask = active_slice(act_cols)
        if not np.any(act_mask):
            raise ValueError(f"{spec.name}: no active segment in {spec.actual_csv}")
        act_t = normalize_t(act_cols["t"][act_mask])
        act_xyz = stack_pose_xyz_any(act_cols, ["pose_meas", "tcp_pose"])[act_mask]
        cmd_xyz = stack_pose_xyz_any(act_cols, ["pose_send", "tcp_pose"])[act_mask]

        line_start = cmd_xyz[0]
        line_end = line_start + spec.delta_xyz
        req_line = np.vstack([line_start, line_end])

        m_cmd = line_metrics(cmd_xyz, line_start, line_end)
        m_act = line_metrics(act_xyz, line_start, line_end)
        prog_cmd = progress_metrics(cmd_xyz, line_start, line_end, act_t)
        prog_act = progress_metrics(act_xyz, line_start, line_end, act_t)
        off_cmd = offaxis_dyn_metrics(cmd_xyz, line_start, line_end, act_t)
        off_act = offaxis_dyn_metrics(act_xyz, line_start, line_end, act_t)

        cmd_der = derivative_magnitudes_dual(
            cmd_xyz, act_t, filter_window=args.deriv_filter_window, filter_passes=args.deriv_filter_passes)
        act_der = derivative_magnitudes_dual(
            act_xyz, act_t, filter_window=args.deriv_filter_window, filter_passes=args.deriv_filter_passes)
        cmd_v_raw = np.asarray(cmd_der["v_raw"], dtype=float)
        cmd_a_raw = np.asarray(cmd_der["a_raw"], dtype=float)
        cmd_j_raw = np.asarray(cmd_der["j_raw"], dtype=float)
        cmd_v = np.asarray(cmd_der["v_filt"], dtype=float)
        cmd_a = np.asarray(cmd_der["a_filt"], dtype=float)
        cmd_j = np.asarray(cmd_der["j_filt"], dtype=float)
        cmd_dt_med = float(cmd_der["dt_med"])
        cmd_dt_floor = float(cmd_der["dt_floor"])
        act_v_raw = np.asarray(act_der["v_raw"], dtype=float)
        act_a_raw = np.asarray(act_der["a_raw"], dtype=float)
        act_j_raw = np.asarray(act_der["j_raw"], dtype=float)
        act_v = np.asarray(act_der["v_filt"], dtype=float)
        act_a = np.asarray(act_der["a_filt"], dtype=float)
        act_j = np.asarray(act_der["j_filt"], dtype=float)
        act_dt_med = float(act_der["dt_med"])
        act_dt_floor = float(act_der["dt_floor"])
        cmd_smooth_raw = speed_stopgo_metrics(cmd_v_raw)
        cmd_smooth = speed_stopgo_metrics(cmd_v)
        act_smooth_raw = speed_stopgo_metrics(act_v_raw)
        act_smooth = speed_stopgo_metrics(act_v)

        sim_xyz = None
        sim_triplet = None
        sim_prog = None
        sim_metrics = None
        sim_smooth = {
            "v_mean_mid": float("nan"),
            "v_cv_mid": float("nan"),
            "v_ripple_mid": float("nan"),
            "v_steady_ratio_mid": float("nan"),
            "v_plateau_ratio_mid": float("nan"),
            "v_trough_count_mid": float("nan"),
            "v_trough_density_mid": float("nan"),
        }
        sim_smooth_raw = {
            "v_mean_mid": float("nan"),
            "v_cv_mid": float("nan"),
            "v_ripple_mid": float("nan"),
            "v_steady_ratio_mid": float("nan"),
            "v_plateau_ratio_mid": float("nan"),
            "v_trough_count_mid": float("nan"),
            "v_trough_density_mid": float("nan"),
        }
        sim_v_max = float("nan")
        sim_a_max = float("nan")
        sim_j_max = float("nan")
        sim_dt_med = float("nan")
        sim_dt_floor = float("nan")
        sim_prog = {
            "progress_end": float("nan"),
            "progress_min": float("nan"),
            "progress_max": float("nan"),
            "progress_backtrack_m": float("nan"),
            "progress_nonmono_ratio": float("nan"),
            "progress_sign_flips": float("nan"),
            "progress_v_p95": float("nan"),
            "progress_v_max": float("nan"),
        }
        sim_off = {
            "offaxis_max_m": float("nan"),
            "offaxis_rms_m": float("nan"),
            "offaxis_v_p95": float("nan"),
            "offaxis_a_p95": float("nan"),
        }
        if spec.sim_csv is not None:
            sim_cols = load_csv(spec.sim_csv)
            sim_mask = active_slice(sim_cols)
            if np.any(sim_mask):
                sim_t = normalize_t(sim_cols["t"][sim_mask])
                sim_xyz = stack_pose_xyz_any(sim_cols, ["pose_meas", "tcp_pose"])[sim_mask]
                sim_metrics = line_metrics(sim_xyz, line_start, line_end)
                sim_der = derivative_magnitudes_dual(
                    sim_xyz, sim_t, filter_window=args.deriv_filter_window, filter_passes=args.deriv_filter_passes)
                sim_v_raw = np.asarray(sim_der["v_raw"], dtype=float)
                sim_a_raw = np.asarray(sim_der["a_raw"], dtype=float)
                sim_j_raw = np.asarray(sim_der["j_raw"], dtype=float)
                sim_v = np.asarray(sim_der["v_filt"], dtype=float)
                sim_a = np.asarray(sim_der["a_filt"], dtype=float)
                sim_j = np.asarray(sim_der["j_filt"], dtype=float)
                sim_dt_med = float(sim_der["dt_med"])
                sim_dt_floor = float(sim_der["dt_floor"])
                sim_smooth_raw = speed_stopgo_metrics(sim_v_raw)
                sim_smooth = speed_stopgo_metrics(sim_v)
                sim_prog = progress_metrics(sim_xyz, line_start, line_end, sim_t)
                sim_off = offaxis_dyn_metrics(sim_xyz, line_start, line_end, sim_t)
                sim_v_max = float(np.max(sim_v))
                sim_a_max = float(np.max(sim_a))
                sim_j_max = float(np.max(sim_j))
                sim_triplet = (sim_t, sim_v_raw, sim_a_raw, sim_j_raw, sim_v, sim_a, sim_j)

                line_vec = line_end - line_start
                line_len = max(1e-12, float(np.linalg.norm(line_vec)))
                line_dir = line_vec / line_len
                sim_prog_line = np.clip(((sim_xyz - line_start[None, :]) @ line_dir) / line_len, 0.0, 1.0)
            else:
                sim_prog_line = None
        else:
            sim_prog_line = None

        line_vec = line_end - line_start
        line_len = max(1e-12, float(np.linalg.norm(line_vec)))
        line_dir = line_vec / line_len
        act_prog = np.clip(((act_xyz - line_start[None, :]) @ line_dir) / line_len, 0.0, 1.0)

        plot_trajectory(spec.name, out_dir / f"{spec.name}__trajectory_3d.png", req_line, cmd_xyz, act_xyz, sim_xyz)
        plot_vaj(spec.name,
                 out_dir / f"{spec.name}__vaj.png",
                 act_t, (act_v_raw, act_a_raw, act_j_raw), (act_v, act_a, act_j),
                 act_t, (cmd_v_raw, cmd_a_raw, cmd_j_raw), (cmd_v, cmd_a, cmd_j),
                 sim_triplet=sim_triplet)
        if sim_triplet is not None and sim_prog is not None:
            plot_progress_compare(spec.name,
                                  out_dir / f"{spec.name}__vaj_progress_compare.png",
                                  act_prog,
                                  (act_v, act_a, act_j),
                                  sim_prog_line,
                                  (sim_triplet[4], sim_triplet[5], sim_triplet[6]))

        act_ok, act_reason = quality_gate(
            "act", m_act, act_smooth, prog_act, off_act, act_j,
            args.gate_offaxis_max_m,
            args.gate_end_err_max_m,
            args.gate_backtrack_max_m,
            args.gate_sign_flips_max,
            args.gate_jerk_p95_max,
            args.gate_v_ripple_max,
            args.gate_v_cv_max,
            args.gate_trough_density_max,
            args.gate_offaxis_v_p95_max,
            args.gate_offaxis_a_p95_max,
        )
        cmd_ok, cmd_reason = quality_gate(
            "cmd", m_cmd, cmd_smooth, prog_cmd, off_cmd, cmd_j,
            args.gate_offaxis_max_m,
            args.gate_end_err_max_m,
            args.gate_backtrack_max_m,
            args.gate_sign_flips_max,
            args.gate_jerk_p95_max,
            args.gate_v_ripple_max,
            args.gate_v_cv_max,
            args.gate_trough_density_max,
            args.gate_offaxis_v_p95_max,
            args.gate_offaxis_a_p95_max,
        )
        if sim_metrics is None or sim_triplet is None:
            sim_ok = False
            sim_reason = "sim_missing"
        else:
            sim_ok, sim_reason = quality_gate(
                "sim", sim_metrics, sim_smooth, sim_prog, sim_off, sim_triplet[6],
                args.gate_offaxis_max_m,
                args.gate_end_err_max_m,
                args.gate_backtrack_max_m,
                args.gate_sign_flips_max,
                args.gate_jerk_p95_max,
                args.gate_v_ripple_max,
                args.gate_v_cv_max,
                args.gate_trough_density_max,
                args.gate_offaxis_v_p95_max,
                args.gate_offaxis_a_p95_max,
            )

        summary_rows.append({
            "case": spec.name,
            "actual_csv": str(spec.actual_csv),
            "sim_csv": "" if spec.sim_csv is None else str(spec.sim_csv),
            "req_dx_m": spec.delta_xyz[0],
            "req_dy_m": spec.delta_xyz[1],
            "req_dz_m": spec.delta_xyz[2],
            "cmd_line_len_m": m_cmd["line_len_m"],
            "cmd_path_len_m": m_cmd["path_len_m"],
            "cmd_max_dev_m": m_cmd["max_dev_m"],
            "cmd_mean_dev_m": m_cmd["mean_dev_m"],
            "cmd_end_err_m": m_cmd["end_err_m"],
            "cmd_dir_err_deg": m_cmd["dir_err_deg"],
            "act_line_len_m": m_act["line_len_m"],
            "act_path_len_m": m_act["path_len_m"],
            "act_max_dev_m": m_act["max_dev_m"],
            "act_mean_dev_m": m_act["mean_dev_m"],
            "act_end_err_m": m_act["end_err_m"],
            "act_dir_err_deg": m_act["dir_err_deg"],
            "act_v_max": float(np.max(act_v)),
            "act_a_max": float(np.max(act_a)),
            "act_j_max": float(np.max(act_j)),
            "act_j_p95": maybe_quantile(np.abs(act_j), 0.95),
            "act_j_p99": maybe_quantile(np.abs(act_j), 0.99),
            "act_j_raw_p95": maybe_quantile(np.abs(act_j_raw), 0.95),
            "act_j_raw_p99": maybe_quantile(np.abs(act_j_raw), 0.99),
            "cmd_v_max": float(np.max(cmd_v)),
            "cmd_a_max": float(np.max(cmd_a)),
            "cmd_j_max": float(np.max(cmd_j)),
            "cmd_j_p95": maybe_quantile(np.abs(cmd_j), 0.95),
            "cmd_j_p99": maybe_quantile(np.abs(cmd_j), 0.99),
            "cmd_j_raw_p95": maybe_quantile(np.abs(cmd_j_raw), 0.95),
            "cmd_j_raw_p99": maybe_quantile(np.abs(cmd_j_raw), 0.99),
            "sim_line_len_m": float("nan") if sim_metrics is None else sim_metrics["line_len_m"],
            "sim_path_len_m": float("nan") if sim_metrics is None else sim_metrics["path_len_m"],
            "sim_max_dev_m": float("nan") if sim_metrics is None else sim_metrics["max_dev_m"],
            "sim_mean_dev_m": float("nan") if sim_metrics is None else sim_metrics["mean_dev_m"],
            "sim_end_err_m": float("nan") if sim_metrics is None else sim_metrics["end_err_m"],
            "sim_dir_err_deg": float("nan") if sim_metrics is None else sim_metrics["dir_err_deg"],
            "sim_v_max": sim_v_max,
            "sim_a_max": sim_a_max,
            "sim_j_max": sim_j_max,
            "sim_j_p95": float("nan") if sim_triplet is None else maybe_quantile(np.abs(sim_triplet[6]), 0.95),
            "sim_j_p99": float("nan") if sim_triplet is None else maybe_quantile(np.abs(sim_triplet[6]), 0.99),
            "sim_j_raw_p95": float("nan") if sim_triplet is None else maybe_quantile(np.abs(sim_triplet[3]), 0.95),
            "sim_j_raw_p99": float("nan") if sim_triplet is None else maybe_quantile(np.abs(sim_triplet[3]), 0.99),
            "sim_j_filt_p95": float("nan") if sim_triplet is None else maybe_quantile(np.abs(sim_triplet[6]), 0.95),
            "sim_j_filt_p99": float("nan") if sim_triplet is None else maybe_quantile(np.abs(sim_triplet[6]), 0.99),
            "act_progress_end": prog_act["progress_end"],
            "act_progress_backtrack_m": prog_act["progress_backtrack_m"],
            "act_progress_nonmono_ratio": prog_act["progress_nonmono_ratio"],
            "act_progress_sign_flips": prog_act["progress_sign_flips"],
            "cmd_progress_end": prog_cmd["progress_end"],
            "cmd_progress_backtrack_m": prog_cmd["progress_backtrack_m"],
            "cmd_progress_nonmono_ratio": prog_cmd["progress_nonmono_ratio"],
            "cmd_progress_sign_flips": prog_cmd["progress_sign_flips"],
            "sim_progress_end": sim_prog["progress_end"],
            "sim_progress_backtrack_m": sim_prog["progress_backtrack_m"],
            "sim_progress_nonmono_ratio": sim_prog["progress_nonmono_ratio"],
            "sim_progress_sign_flips": sim_prog["progress_sign_flips"],
            "act_offaxis_max_m": off_act["offaxis_max_m"],
            "act_offaxis_rms_m": off_act["offaxis_rms_m"],
            "act_offaxis_v_p95": off_act["offaxis_v_p95"],
            "act_offaxis_a_p95": off_act["offaxis_a_p95"],
            "cmd_offaxis_max_m": off_cmd["offaxis_max_m"],
            "cmd_offaxis_rms_m": off_cmd["offaxis_rms_m"],
            "cmd_offaxis_v_p95": off_cmd["offaxis_v_p95"],
            "cmd_offaxis_a_p95": off_cmd["offaxis_a_p95"],
            "sim_offaxis_max_m": sim_off["offaxis_max_m"],
            "sim_offaxis_rms_m": sim_off["offaxis_rms_m"],
            "sim_offaxis_v_p95": sim_off["offaxis_v_p95"],
            "sim_offaxis_a_p95": sim_off["offaxis_a_p95"],
            "act_v_mean_mid": act_smooth["v_mean_mid"],
            "act_v_cv_mid": act_smooth["v_cv_mid"],
            "act_v_ripple_mid": act_smooth["v_ripple_mid"],
            "act_v_steady_ratio_mid": act_smooth["v_steady_ratio_mid"],
            "act_v_plateau_ratio_mid": act_smooth["v_plateau_ratio_mid"],
            "act_v_trough_count_mid": act_smooth["v_trough_count_mid"],
            "act_v_trough_density_mid": act_smooth["v_trough_density_mid"],
            "act_v_mean_mid_raw": act_smooth_raw["v_mean_mid"],
            "act_v_cv_mid_raw": act_smooth_raw["v_cv_mid"],
            "act_v_ripple_mid_raw": act_smooth_raw["v_ripple_mid"],
            "act_v_steady_ratio_mid_raw": act_smooth_raw["v_steady_ratio_mid"],
            "act_v_plateau_ratio_mid_raw": act_smooth_raw["v_plateau_ratio_mid"],
            "act_v_trough_count_mid_raw": act_smooth_raw["v_trough_count_mid"],
            "act_v_trough_density_mid_raw": act_smooth_raw["v_trough_density_mid"],
            "cmd_v_mean_mid": cmd_smooth["v_mean_mid"],
            "cmd_v_cv_mid": cmd_smooth["v_cv_mid"],
            "cmd_v_ripple_mid": cmd_smooth["v_ripple_mid"],
            "cmd_v_steady_ratio_mid": cmd_smooth["v_steady_ratio_mid"],
            "cmd_v_plateau_ratio_mid": cmd_smooth["v_plateau_ratio_mid"],
            "cmd_v_trough_count_mid": cmd_smooth["v_trough_count_mid"],
            "cmd_v_trough_density_mid": cmd_smooth["v_trough_density_mid"],
            "cmd_v_mean_mid_raw": cmd_smooth_raw["v_mean_mid"],
            "cmd_v_cv_mid_raw": cmd_smooth_raw["v_cv_mid"],
            "cmd_v_ripple_mid_raw": cmd_smooth_raw["v_ripple_mid"],
            "cmd_v_steady_ratio_mid_raw": cmd_smooth_raw["v_steady_ratio_mid"],
            "cmd_v_plateau_ratio_mid_raw": cmd_smooth_raw["v_plateau_ratio_mid"],
            "cmd_v_trough_count_mid_raw": cmd_smooth_raw["v_trough_count_mid"],
            "cmd_v_trough_density_mid_raw": cmd_smooth_raw["v_trough_density_mid"],
            "sim_v_mean_mid": float("nan") if spec.sim_csv is None else sim_smooth["v_mean_mid"],
            "sim_v_cv_mid": float("nan") if spec.sim_csv is None else sim_smooth["v_cv_mid"],
            "sim_v_ripple_mid": float("nan") if spec.sim_csv is None else sim_smooth["v_ripple_mid"],
            "sim_v_steady_ratio_mid": float("nan") if spec.sim_csv is None else sim_smooth["v_steady_ratio_mid"],
            "sim_v_plateau_ratio_mid": float("nan") if spec.sim_csv is None else sim_smooth["v_plateau_ratio_mid"],
            "sim_v_trough_count_mid": float("nan") if spec.sim_csv is None else sim_smooth["v_trough_count_mid"],
            "sim_v_trough_density_mid": float("nan") if spec.sim_csv is None else sim_smooth["v_trough_density_mid"],
            "sim_v_mean_mid_raw": float("nan") if spec.sim_csv is None else sim_smooth_raw["v_mean_mid"],
            "sim_v_cv_mid_raw": float("nan") if spec.sim_csv is None else sim_smooth_raw["v_cv_mid"],
            "sim_v_ripple_mid_raw": float("nan") if spec.sim_csv is None else sim_smooth_raw["v_ripple_mid"],
            "sim_v_steady_ratio_mid_raw": float("nan") if spec.sim_csv is None else sim_smooth_raw["v_steady_ratio_mid"],
            "sim_v_plateau_ratio_mid_raw": float("nan") if spec.sim_csv is None else sim_smooth_raw["v_plateau_ratio_mid"],
            "sim_v_trough_count_mid_raw": float("nan") if spec.sim_csv is None else sim_smooth_raw["v_trough_count_mid"],
            "sim_v_trough_density_mid_raw": float("nan") if spec.sim_csv is None else sim_smooth_raw["v_trough_density_mid"],
            "act_dt_med_s": act_dt_med,
            "act_dt_floor_s": act_dt_floor,
            "cmd_dt_med_s": cmd_dt_med,
            "cmd_dt_floor_s": cmd_dt_floor,
            "sim_dt_med_s": sim_dt_med,
            "sim_dt_floor_s": sim_dt_floor,
            "cmd_quality_ok": int(cmd_ok),
            "cmd_quality_reason": cmd_reason,
            "act_quality_ok": int(act_ok),
            "act_quality_reason": act_reason,
            "sim_quality_ok": int(sim_ok),
            "sim_quality_reason": sim_reason,
        })

    summary_path = out_dir / "case102_summary.csv"
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
