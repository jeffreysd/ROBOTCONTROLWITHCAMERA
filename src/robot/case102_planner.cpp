#include "robot/case102_planner.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include <pinocchio/spatial/se3.hpp>

namespace robot {

namespace {

constexpr const char* kCase102PlannerRevision = "case102_rev_20260325_r32_quality_recover";
constexpr const char* kCase102PlannerBuildStamp = __DATE__ " " __TIME__;
// Treat tiny residual rotation command as translation-only to avoid accidental
// mode switches caused by float noise from UI/API serialization.
constexpr double kTranslationOnlyRotEpsRad = 2e-4;
// Time-gate should still use translation envelope for near-translation requests.
constexpr double kTranslationLikeRotEpsRad = 5e-4;

inline Eigen::Matrix4d PoseVecToMatrix(const Eigen::VectorXd& pose) {
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    if (pose.size() != 6 || !pose.allFinite()) {
        return T;
    }
    const double x = pose[0];
    const double y = pose[1];
    const double z = pose[2];
    const double rx = pose[3];
    const double ry = pose[4];
    const double rz = pose[5];

    const Eigen::AngleAxisd Rz(rz, Eigen::Vector3d::UnitZ());
    const Eigen::AngleAxisd Ry(ry, Eigen::Vector3d::UnitY());
    const Eigen::AngleAxisd Rx(rx, Eigen::Vector3d::UnitX());
    const Eigen::Matrix3d R = (Rz * Ry * Rx).toRotationMatrix();
    T.block<3, 3>(0, 0) = R;
    T.block<3, 1>(0, 3) = Eigen::Vector3d(x, y, z);
    return T;
}

inline pinocchio::SE3 BuildTcpTarget(const Eigen::VectorXd& pose_try) {
    const Eigen::Matrix4d T_try = PoseVecToMatrix(pose_try);
    return pinocchio::SE3(T_try.block<3, 3>(0, 0), T_try.block<3, 1>(0, 3));
}

inline void PrintPlanReport(const std::string& tag, const RobotAppMotionFacade::PlanReport& r) {
    std::cout << "[selftest][" << tag << "] ok=" << (r.ok ? 1 : 0)
              << " reason=" << (r.reason.empty() ? "(none)" : r.reason)
              << " backend=" << (r.time_backend.empty() ? "unknown" : r.time_backend)
              << " max_v_ratio=" << r.max_v_ratio
              << " max_a_ratio=" << r.max_a_ratio
              << " max_j_ratio=" << r.max_j_ratio
              << " min_sigma=" << r.min_sigma
              << " min_q_margin(rad)=" << r.min_q_margin
              << " max_line_dev(m)=" << r.max_line_dev_m
              << " max_rot_err(rad)=" << r.max_rot_err_rad
              << " N=" << r.N
              << " dt=" << r.dt
              << std::endl;
}

inline bool EnvBoolDefault(const char* key, bool default_value) {
    if (key == nullptr || key[0] == '\0') {
        return default_value;
    }
    const char* raw = std::getenv(key);
    if (raw == nullptr || raw[0] == '\0') {
        return default_value;
    }
    std::string v(raw);
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (v == "1" || v == "true" || v == "yes" || v == "on") {
        return true;
    }
    if (v == "0" || v == "false" || v == "no" || v == "off") {
        return false;
    }
    return default_value;
}

inline double RequiredSteadyRatioMid(double req_dist_m) {
    // Keep this requirement conservative for short 20%-speed MoveL.
    // Over-aggressive steady-ratio gating can reject valid trajectories and trigger
    // repeated fallback retries (which then amplifies reshaping).
    if (!std::isfinite(req_dist_m) || req_dist_m < 0.06) {
        return 0.0;
    }
    if (req_dist_m < 0.10) {
        return 0.03;
    }
    if (req_dist_m < 0.20) {
        return 0.05;
    }
    return 0.08;
}

struct HwTrajectoryDiagnostics {
    Eigen::VectorXd q_goal_hw;
    Eigen::Array<double, 6, 1> max_abs_delta_hw{Eigen::Array<double, 6, 1>::Zero()};
    Eigen::Array<double, 6, 1> total_variation_hw{Eigen::Array<double, 6, 1>::Zero()};
    Eigen::Array<double, 6, 1> flip_variation_hw{Eigen::Array<double, 6, 1>::Zero()};
    Eigen::Array<int, 6, 1> sign_flips{Eigen::Array<int, 6, 1>::Zero()};
    double worst_tv_over_net{1.0};
    double worst_flip_over_net{0.0};
    int worst_tv_joint{-1};
    int worst_flip_joint{-1};
    int max_sign_flips{0};
};

struct CartesianTranslationAudit {
    bool valid{false};
    int samples{0};
    double req_dist_m{0.0};
    double max_line_dev_m{std::numeric_limits<double>::infinity()};
    double path_len_m{std::numeric_limits<double>::infinity()};
    double path_ratio{std::numeric_limits<double>::infinity()};
    double end_offaxis_m{std::numeric_limits<double>::infinity()};
    double end_err_m{std::numeric_limits<double>::infinity()};
    double end_progress_m{0.0};
    double progress_backtrack_m{0.0};
    int progress_sign_flips{0};
    double speed_cv_mid{0.0};
    double speed_ripple_mid{0.0};
    double speed_steady_ratio_mid{0.0};
    double speed_trough_density_mid{0.0};
    double jerk_p95_m_s3{0.0};
    double jerk_jump_p95_m_s3{0.0};
    double offaxis_v_p95_m_s{0.0};
    double offaxis_a_p95_m_s2{0.0};
    Eigen::Vector3d start_xyz{Eigen::Vector3d::Zero()};
    Eigen::Vector3d end_xyz{Eigen::Vector3d::Zero()};
};

struct ScopedEnvOverride {
    std::string key;
    std::string old_value;
    bool had_old{false};

    ScopedEnvOverride(const char* k, const char* v) : key(k ? k : "") {
        if (key.empty()) {
            return;
        }
        if (const char* old = std::getenv(key.c_str())) {
            had_old = true;
            old_value = old;
        }
        ::setenv(key.c_str(), (v ? v : ""), 1);
    }

    ~ScopedEnvOverride() {
        if (key.empty()) {
            return;
        }
        if (had_old) {
            ::setenv(key.c_str(), old_value.c_str(), 1);
        } else {
            ::unsetenv(key.c_str());
        }
    }
};

struct LocalScopedEnvOverride {
    std::string key;
    bool had_old{false};
    std::string old_value;

    LocalScopedEnvOverride(const std::string& k, const char* v) : key(k) {
        if (key.empty()) {
            return;
        }
        if (const char* old = ::getenv(key.c_str())) {
            had_old = true;
            old_value = old;
        }
        ::setenv(key.c_str(), (v ? v : ""), 1);
    }

    ~LocalScopedEnvOverride() {
        if (key.empty()) {
            return;
        }
        if (had_old) {
            ::setenv(key.c_str(), old_value.c_str(), 1);
        } else {
            ::unsetenv(key.c_str());
        }
    }
};

}  // namespace

Case102Planner::Case102Planner(RobotAppMotionFacade* arm, const Case102PlannerConfig& cfg)
    : arm_(arm), cfg_(cfg) {}

const char* Case102Planner::Revision() { return kCase102PlannerRevision; }
const char* Case102Planner::BuildStamp() { return kCase102PlannerBuildStamp; }

bool Case102Planner::PlanReachPriority(const Eigen::VectorXd& q_current,
                                       const Eigen::VectorXd& pose_current,
                                       const Eigen::VectorXd& p_delta,
                                       bool allow_joint_fallback,
                                       bool hmi_stable_policy,
                                       double speed_scale,
                                       bool runtime_guard_stressed,
                                       bool enqueue_result,
                                       Case102PlanResult* out) {
    if (!out || arm_ == nullptr) {
        return false;
    }
    *out = Case102PlanResult();
    out->pose_target_req = pose_current + p_delta;
    out->pose_target_exec = pose_current;
    out->q_goal_hw = q_current;
    if (q_current.size() != 6 || pose_current.size() != 6 || p_delta.size() != 6 ||
        !q_current.allFinite() || !pose_current.allFinite() || !p_delta.allFinite()) {
        std::cout << "[planner:reach_priority] invalid_input\n";
        return false;
    }
    const double effective_speed_scale = std::clamp(speed_scale, 0.10, 1.0);
    // Keep uniform-progress retime as explicit opt-in. In strict replay/hardware
    // it can over-reshape already-feasible dense MoveL results and introduce
    // artificial speed ripple/stop-go artifacts.
    const bool enable_uniform_progress_retime =
        EnvBoolDefault("HMI_CASE102_ENABLE_UNIFORM_PROGRESS_RETIME", true);
    const bool enable_sparse_global_retime =
        EnvBoolDefault("HMI_CASE102_ENABLE_SPARSE_GLOBAL_RETIME", false);

    auto analyze_hw_trajectory = [&](const TimeParameterizationResult& tr,
                                     const Eigen::VectorXd& q_start_hw,
                                     HwTrajectoryDiagnostics* diag) {
        if (!diag) {
            return false;
        }
        *diag = HwTrajectoryDiagnostics();
        diag->q_goal_hw = q_start_hw;
        diag->max_abs_delta_hw.setZero();
        diag->total_variation_hw.setZero();
        diag->flip_variation_hw.setZero();
        diag->sign_flips.setZero();
        diag->worst_tv_over_net = 1.0;
        diag->worst_flip_over_net = 0.0;
        diag->worst_tv_joint = -1;
        diag->worst_flip_joint = -1;
        diag->max_sign_flips = 0;

        if (q_start_hw.size() != 6 || !q_start_hw.allFinite()) {
            return false;
        }
        if (tr.trajectory.points.empty()) {
            return false;
        }

        std::vector<TimedJointTrajectoryPoint> sampled_points;
        const std::vector<TimedJointTrajectoryPoint>* points = &tr.trajectory.points;
        if (tr.ok && tr.trajectory.total_time_s > 0.0) {
            std::string sample_error;
            constexpr double kAuditSampleDtS = 0.004;  // 250Hz dense audit
            if (arm_->SampleTrajectory(tr.trajectory,
                                       kAuditSampleDtS,
                                       &sampled_points,
                                       &sample_error) &&
                !sampled_points.empty()) {
                points = &sampled_points;
            }
        }

        Eigen::VectorXd q_prev = q_start_hw;
        Eigen::Array<double, 6, 1> prev_step = Eigen::Array<double, 6, 1>::Zero();
        Eigen::Array<int, 6, 1> has_prev_step = Eigen::Array<int, 6, 1>::Zero();

        for (const auto& pt : *points) {
            if (pt.q_model.v.size() != 6 || !pt.q_model.v.allFinite()) {
                return false;
            }
            Eigen::VectorXd q_hw;
            try {
                q_hw = arm_->ModelToHw(pt.q_model.v);
            } catch (...) {
                return false;
            }
            if (q_hw.size() != 6 || !q_hw.allFinite()) {
                return false;
            }

            for (int i = 0; i < 6; ++i) {
                const double step = q_hw[i] - q_prev[i];
                const double abs_step = std::abs(step);
                diag->total_variation_hw[i] += abs_step;
                diag->max_abs_delta_hw[i] =
                    std::max(diag->max_abs_delta_hw[i], std::abs(q_hw[i] - q_start_hw[i]));
                constexpr double kFlipStepEpsRad = 2e-5;
                if (abs_step > kFlipStepEpsRad) {
                    if (has_prev_step[i] && prev_step[i] * step < 0.0) {
                        diag->sign_flips[i] += 1;
                        diag->flip_variation_hw[i] +=
                            std::min(std::abs(prev_step[i]), abs_step);
                    }
                    prev_step[i] = step;
                    has_prev_step[i] = 1;
                }
            }
            q_prev = q_hw;
        }

        diag->q_goal_hw = q_prev;
        for (int i = 0; i < 6; ++i) {
            const double abs_net = std::abs(diag->q_goal_hw[i] - q_start_hw[i]);
            double tv_over_net = 1.0;
            if (abs_net > 2e-3) {
                tv_over_net = diag->total_variation_hw[i] / abs_net;
            } else {
                tv_over_net = 1.0 + diag->total_variation_hw[i] / 2e-3;
            }
            tv_over_net = std::min(200.0, tv_over_net);
            if (tv_over_net > diag->worst_tv_over_net) {
                diag->worst_tv_over_net = tv_over_net;
                diag->worst_tv_joint = i;
            }
            double flip_over_net = 0.0;
            if (abs_net > 2e-3) {
                flip_over_net = diag->flip_variation_hw[i] / abs_net;
            } else {
                flip_over_net = diag->flip_variation_hw[i] / 2e-3;
            }
            if (flip_over_net > diag->worst_flip_over_net) {
                diag->worst_flip_over_net = flip_over_net;
                diag->worst_flip_joint = i;
            }
            diag->max_sign_flips = std::max(diag->max_sign_flips, diag->sign_flips[i]);
        }
        return true;
    };

    auto translation_joint_oscillation_bad = [&](const HwTrajectoryDiagnostics& diag,
                                                 std::string* reason) {
        // Reject only when directional reversals are substantial; avoid false reject from tiny
        // numerical sign changes on dense sampling.
        const bool severe_tv = (diag.worst_tv_over_net > 2.2) && (diag.max_sign_flips >= 1);
        const bool flip_heavy = (diag.max_sign_flips >= 3) && (diag.worst_flip_over_net > 0.25);
        const bool flip_medium = (diag.max_sign_flips >= 2) &&
                                 (diag.worst_tv_over_net > 1.15) &&
                                 (diag.worst_flip_over_net > 0.10);
        const bool bad = severe_tv || flip_heavy || flip_medium;
        if (bad && reason) {
            const int joint =
                (diag.worst_flip_joint >= 0) ? diag.worst_flip_joint : diag.worst_tv_joint;
            std::ostringstream oss;
            oss << "joint_guard oscillation=J" << (joint + 1)
                << " tv_over_net=" << diag.worst_tv_over_net
                << " sign_flips=" << diag.max_sign_flips
                << " flip_over_net=" << diag.worst_flip_over_net;
            *reason = oss.str();
        }
        return bad;
    };

    auto audit_translation_cartesian_time_result =
        [&](const TimeParameterizationResult& tr,
            const Eigen::VectorXd& pose_start,
            const Eigen::VectorXd& pose_target,
            CartesianTranslationAudit* out_audit) {
            if (!out_audit) {
                return false;
            }
            *out_audit = CartesianTranslationAudit();
            if (pose_start.size() != 6 || pose_target.size() != 6 || !pose_start.allFinite() ||
                !pose_target.allFinite()) {
                return false;
            }
            if (tr.trajectory.points.empty()) {
                return false;
            }

            const Eigen::Vector3d p0 = pose_start.head<3>();
            const Eigen::Vector3d p1 = pose_target.head<3>();
            const Eigen::Vector3d req_delta = p1 - p0;
            const double req_dist = req_delta.norm();
            if (!(req_dist > 1e-9) || !std::isfinite(req_dist)) {
                return false;
            }

            const Eigen::Vector3d dir = req_delta / req_dist;
            std::vector<TimedJointTrajectoryPoint> sampled_points;
            const std::vector<TimedJointTrajectoryPoint>* points = &tr.trajectory.points;
            if (tr.ok && tr.trajectory.total_time_s > 0.0) {
                std::string sample_error;
                constexpr double kAuditSampleDtS = 0.004;  // 250Hz dense audit
                if (arm_->SampleTrajectory(tr.trajectory,
                                           kAuditSampleDtS,
                                           &sampled_points,
                                           &sample_error) &&
                    !sampled_points.empty()) {
                    points = &sampled_points;
                }
            }

            double max_line_dev = 0.0;
            Eigen::Vector3d p_last = p0;
            std::vector<double> t_hist;
            std::vector<Eigen::Vector3d> p_hist;
            t_hist.reserve(points->size() + 1);
            p_hist.reserve(points->size() + 1);
            t_hist.push_back(0.0);
            p_hist.push_back(p0);

            for (const auto& pt : *points) {
                if (pt.q_model.v.size() != 6 || !pt.q_model.v.allFinite()) {
                    return false;
                }
                Eigen::VectorXd q_hw;
                try {
                    q_hw = arm_->ModelToHw(pt.q_model.v);
                } catch (...) {
                    return false;
                }
                if (q_hw.size() != 6 || !q_hw.allFinite()) {
                    return false;
                }
                Eigen::VectorXd pose_hw;
                try {
                    pose_hw = arm_->Where_Is_Tool(q_hw);
                } catch (...) {
                    return false;
                }
                if (pose_hw.size() != 6 || !pose_hw.allFinite()) {
                    return false;
                }

                const Eigen::Vector3d p = pose_hw.head<3>();
                const Eigen::Vector3d rel = p - p0;
                const double s = rel.dot(dir);
                const Eigen::Vector3d p_line = p0 + s * dir;
                const double line_dev = (p - p_line).norm();
                max_line_dev = std::max(max_line_dev, line_dev);
                p_last = p;
                double t_sample = std::isfinite(pt.time_from_start_s) ? pt.time_from_start_s
                                                                      : (t_hist.back() + 0.004);
                if (t_sample <= t_hist.back()) {
                    t_sample = t_hist.back() + 1e-4;
                }
                t_hist.push_back(t_sample);
                p_hist.push_back(p);
            }

            const Eigen::Vector3d end_delta = p_last - p0;
            const double end_progress = end_delta.dot(dir);
            const Eigen::Vector3d end_offaxis_vec = end_delta - end_progress * dir;
            const double step_noise_m = std::max(1e-6, req_dist * 1e-4);
            const double progress_noise_m = std::max(5e-7, req_dist * 5e-5);
            double path_len_m = 0.0;
            std::vector<double> progress_hist;
            std::vector<double> offaxis_hist;
            progress_hist.reserve(p_hist.size());
            offaxis_hist.reserve(p_hist.size());
            progress_hist.push_back(0.0);
            offaxis_hist.push_back(0.0);
            for (std::size_t i = 1; i < p_hist.size(); ++i) {
                const double step_norm = (p_hist[i] - p_hist[i - 1]).norm();
                if (step_norm >= step_noise_m) {
                    path_len_m += step_norm;
                }
                const Eigen::Vector3d rel = p_hist[i] - p0;
                const double s = rel.dot(dir);
                const Eigen::Vector3d p_line = p0 + s * dir;
                progress_hist.push_back(s);
                offaxis_hist.push_back((p_hist[i] - p_line).norm());
            }
            const double path_ratio = (req_dist > 1e-9) ? (path_len_m / req_dist) : 1.0;

            auto quantile = [&](std::vector<double> values, double q) {
                if (values.empty()) {
                    return 0.0;
                }
                q = std::clamp(q, 0.0, 1.0);
                std::sort(values.begin(), values.end());
                const double idx = q * static_cast<double>(values.size() - 1);
                const std::size_t i0 = static_cast<std::size_t>(std::floor(idx));
                const std::size_t i1 = std::min(values.size() - 1, i0 + 1);
                const double w = idx - static_cast<double>(i0);
                return (1.0 - w) * values[i0] + w * values[i1];
            };

            auto speed_stopgo = [&](const std::vector<double>& speed,
                                    double* cv_mid_out,
                                    double* ripple_mid_out,
                                    double* steady_ratio_mid_out,
                                    double* trough_density_mid_out) {
                if (!cv_mid_out || !ripple_mid_out || !steady_ratio_mid_out ||
                    !trough_density_mid_out) {
                    return;
                }
                *cv_mid_out = 0.0;
                *ripple_mid_out = 0.0;
                *steady_ratio_mid_out = 0.0;
                *trough_density_mid_out = 0.0;
                if (speed.size() < 8) {
                    return;
                }
                const std::size_t n = speed.size();
                std::size_t lo = static_cast<std::size_t>(0.1 * static_cast<double>(n));
                std::size_t hi = static_cast<std::size_t>(0.9 * static_cast<double>(n));
                if (hi <= lo + 5) {
                    lo = 1;
                    hi = n - 1;
                }
                if (hi <= lo + 5 || hi > n) {
                    return;
                }
                std::vector<double> mid(speed.begin() + static_cast<std::ptrdiff_t>(lo),
                                        speed.begin() + static_cast<std::ptrdiff_t>(hi));
                if (mid.empty()) {
                    return;
                }
                const double mean_mid =
                    std::accumulate(mid.begin(), mid.end(), 0.0) / static_cast<double>(mid.size());
                if (mean_mid <= 1e-9) {
                    return;
                }
                const double q50 = quantile(mid, 0.50);
                const double q80 = quantile(mid, 0.80);
                const double cruise_ref = std::max(1e-9, std::max(q50, q80));
                const double cruise_band = std::max(1e-9, 0.06 * cruise_ref);
                const double cruise_lo = cruise_ref - cruise_band;
                const double cruise_hi = cruise_ref + cruise_band;

                std::size_t run_lo = 0;
                std::size_t run_len = 0;
                std::size_t best_lo = 0;
                std::size_t best_len = 0;
                for (std::size_t i = 0; i < mid.size(); ++i) {
                    const bool in_cruise = (mid[i] >= cruise_lo) && (mid[i] <= cruise_hi);
                    if (in_cruise) {
                        if (run_len == 0) {
                            run_lo = i;
                        }
                        ++run_len;
                    } else if (run_len > 0) {
                        if (run_len > best_len) {
                            best_len = run_len;
                            best_lo = run_lo;
                        }
                        run_len = 0;
                    }
                }
                if (run_len > best_len) {
                    best_len = run_len;
                    best_lo = run_lo;
                }
                *steady_ratio_mid_out =
                    static_cast<double>(best_len) /
                    std::max(1.0, static_cast<double>(mid.size()));

                const std::size_t min_steady_len =
                    std::max<std::size_t>(12, static_cast<std::size_t>(0.20 * mid.size()));
                if (best_len >= min_steady_len && best_lo + best_len <= mid.size()) {
                    std::vector<double> steady(mid.begin() + static_cast<std::ptrdiff_t>(best_lo),
                                               mid.begin() + static_cast<std::ptrdiff_t>(best_lo + best_len));
                    const double steady_mean = std::accumulate(steady.begin(), steady.end(), 0.0) /
                                               static_cast<double>(steady.size());
                    double steady_var = 0.0;
                    for (double v : steady) {
                        const double dv = v - steady_mean;
                        steady_var += dv * dv;
                    }
                    steady_var /= static_cast<double>(steady.size());
                    *cv_mid_out = std::sqrt(std::max(0.0, steady_var)) /
                                  std::max(1e-9, steady_mean);

                    std::vector<double> abs_dev;
                    abs_dev.reserve(steady.size());
                    for (double v : steady) {
                        abs_dev.push_back(std::abs(v - cruise_ref));
                    }
                    *ripple_mid_out = quantile(abs_dev, 0.95) / cruise_ref;
                } else {
                    // No usable cruise plateau found: keep non-zero fallback metrics so
                    // the quality gate can reject stop-go/sinusoidal speed shapes.
                    double var_mid = 0.0;
                    for (double v : mid) {
                        const double dv = v - mean_mid;
                        var_mid += dv * dv;
                    }
                    var_mid /= static_cast<double>(mid.size());
                    *cv_mid_out = std::sqrt(std::max(0.0, var_mid)) / std::max(1e-9, mean_mid);
                    const double p05 = quantile(mid, 0.05);
                    const double p95 = quantile(mid, 0.95);
                    *ripple_mid_out = std::max(0.0, 0.5 * (p95 - p05) / std::max(1e-9, q50));
                }

                const double trough_thr = 0.90 * cruise_ref;
                const double neigh_thr = 1.02 * cruise_ref;
                int trough_count = 0;
                for (std::size_t i = 1; i + 1 < mid.size(); ++i) {
                    if (mid[i] < trough_thr && mid[i - 1] > neigh_thr &&
                        mid[i + 1] > neigh_thr) {
                        ++trough_count;
                    }
                }
                *trough_density_mid_out =
                    static_cast<double>(trough_count) / std::max(1.0, static_cast<double>(mid.size()));
            };

            auto count_sign_flips = [&](const std::vector<double>& x, double eps) {
                int prev = 0;
                int flips = 0;
                for (double v : x) {
                    int s = 0;
                    if (v > eps) {
                        s = 1;
                    } else if (v < -eps) {
                        s = -1;
                    }
                    if (s == 0) {
                        continue;
                    }
                    if (prev != 0 && s != prev) {
                        ++flips;
                    }
                    prev = s;
                }
                return flips;
            };

            std::vector<double> speed_hist;
            std::vector<double> progress_vel;
            std::vector<double> offaxis_vel;
            std::vector<double> offaxis_acc;
            std::vector<double> jerk_mag;
            std::vector<double> jerk_jump_mag;
            speed_hist.reserve(std::max<std::size_t>(1, p_hist.size() - 1));
            progress_vel.reserve(std::max<std::size_t>(1, p_hist.size() - 1));
            offaxis_vel.reserve(std::max<std::size_t>(1, p_hist.size() - 1));
            offaxis_acc.reserve(std::max<std::size_t>(1, p_hist.size() - 2));
            jerk_mag.reserve(std::max<std::size_t>(1, p_hist.size() - 3));
            jerk_jump_mag.reserve(std::max<std::size_t>(1, p_hist.size() - 4));
            std::vector<Eigen::Vector3d> vel_vec;
            std::vector<Eigen::Vector3d> acc_vec;
            std::vector<Eigen::Vector3d> jerk_vec;
            vel_vec.reserve(std::max<std::size_t>(1, p_hist.size() - 1));
            acc_vec.reserve(std::max<std::size_t>(1, p_hist.size() - 2));
            jerk_vec.reserve(std::max<std::size_t>(1, p_hist.size() - 3));

            double progress_backtrack_m = 0.0;
            for (std::size_t i = 1; i < p_hist.size(); ++i) {
                const double dt = std::max(1e-4, t_hist[i] - t_hist[i - 1]);
                const Eigen::Vector3d dp = p_hist[i] - p_hist[i - 1];
                const double dp_norm = dp.norm();
                if (dp_norm < step_noise_m) {
                    continue;
                }
                const Eigen::Vector3d v = dp / dt;
                vel_vec.push_back(v);
                speed_hist.push_back(dp_norm / dt);
                const double ds = progress_hist[i] - progress_hist[i - 1];
                const double ds_use = (std::abs(ds) >= progress_noise_m) ? ds : 0.0;
                progress_vel.push_back(ds_use / dt);
                if (ds_use < 0.0) {
                    progress_backtrack_m += -ds_use;
                }
                const double doff = offaxis_hist[i] - offaxis_hist[i - 1];
                offaxis_vel.push_back(doff / dt);
            }
            for (std::size_t i = 1; i < vel_vec.size(); ++i) {
                const double dt = std::max(1e-4, t_hist[i + 1] - t_hist[i]);
                const Eigen::Vector3d a = (vel_vec[i] - vel_vec[i - 1]) / dt;
                acc_vec.push_back(a);
                if (i < offaxis_vel.size()) {
                    const double da = offaxis_vel[i] - offaxis_vel[i - 1];
                    offaxis_acc.push_back(da / dt);
                }
            }
            for (std::size_t i = 1; i < acc_vec.size(); ++i) {
                const double dt = std::max(1e-4, t_hist[i + 2] - t_hist[i + 1]);
                const Eigen::Vector3d j = (acc_vec[i] - acc_vec[i - 1]) / dt;
                jerk_vec.push_back(j);
                jerk_mag.push_back(j.norm());
            }
            for (std::size_t i = 1; i < jerk_vec.size(); ++i) {
                jerk_jump_mag.push_back((jerk_vec[i] - jerk_vec[i - 1]).norm());
            }
            double speed_cv_mid = 0.0;
            double speed_ripple_mid = 0.0;
            double speed_steady_ratio_mid = 0.0;
            double speed_trough_density_mid = 0.0;
            speed_stopgo(speed_hist,
                         &speed_cv_mid,
                         &speed_ripple_mid,
                         &speed_steady_ratio_mid,
                         &speed_trough_density_mid);
            const int progress_sign_flips = count_sign_flips(progress_vel, 1e-4);

            out_audit->valid = true;
            out_audit->samples = static_cast<int>(p_hist.size());
            out_audit->req_dist_m = req_dist;
            out_audit->max_line_dev_m = max_line_dev;
            out_audit->path_len_m = path_len_m;
            out_audit->path_ratio = path_ratio;
            out_audit->end_offaxis_m = end_offaxis_vec.norm();
            out_audit->end_err_m = (end_delta - req_delta).norm();
            out_audit->end_progress_m = end_progress;
            out_audit->progress_backtrack_m = progress_backtrack_m;
            out_audit->progress_sign_flips = progress_sign_flips;
            out_audit->speed_cv_mid = speed_cv_mid;
            out_audit->speed_ripple_mid = speed_ripple_mid;
            out_audit->speed_steady_ratio_mid = speed_steady_ratio_mid;
            out_audit->speed_trough_density_mid = speed_trough_density_mid;
            out_audit->jerk_p95_m_s3 = quantile(jerk_mag, 0.95);
            out_audit->jerk_jump_p95_m_s3 = quantile(jerk_jump_mag, 0.95);
            for (double& v : offaxis_vel) {
                v = std::abs(v);
            }
            for (double& a : offaxis_acc) {
                a = std::abs(a);
            }
            out_audit->offaxis_v_p95_m_s = quantile(offaxis_vel, 0.95);
            out_audit->offaxis_a_p95_m_s2 = quantile(offaxis_acc, 0.95);
            out_audit->start_xyz = p0;
            out_audit->end_xyz = p_last;
            return true;
        };

    auto check_movel_joint_guard = [&](const Eigen::Array<double, 6, 1>& max_abs_delta_hw,
                                       double move_dist_m,
                                       double rot_req_rad,
                                       std::string* reason,
                                       bool enable_coupling_guard = true) {
        Eigen::Array<double, 6, 1> limits;
        if (move_dist_m <= 0.08 && rot_req_rad <= 0.20) {
            limits << 0.60, 0.60, 0.60, 0.65, 0.35, 0.65;
        } else if (move_dist_m <= 0.15 && rot_req_rad <= 0.30) {
            limits << 0.50, 0.55, 0.55, 0.55, 0.24, 0.55;
        } else if (move_dist_m <= 0.25 && rot_req_rad <= 0.35) {
            limits << 0.65, 0.70, 0.70, 0.75, 0.32, 0.75;
        } else {
            limits << 1.10, 1.10, 1.10, 1.35, 0.70, 1.35;
        }

        for (int i = 0; i < 6; ++i) {
            if (max_abs_delta_hw[i] > limits[i] + 1e-6) {
                if (reason) {
                    std::ostringstream oss;
                    oss << "joint_guard J" << (i + 1) << " delta=" << max_abs_delta_hw[i]
                        << " > " << limits[i];
                    *reason = oss.str();
                }
                return false;
            }
        }

        if (enable_coupling_guard && move_dist_m <= 0.25 && rot_req_rad <= 0.35) {
            std::array<double, 6> sorted_delta{};
            for (int i = 0; i < 6; ++i) {
                sorted_delta[static_cast<std::size_t>(i)] = std::abs(max_abs_delta_hw[i]);
            }
            std::sort(sorted_delta.begin(), sorted_delta.end(), std::greater<double>());

            const double dom = sorted_delta[0];
            const double second = sorted_delta[1];
            const double third = sorted_delta[2];
            if (dom > 1e-6) {
                const double coupling2 = second / dom;
                const double coupling3 = third / dom;
                double coupling2_limit = 0.85;
                double coupling3_limit = 0.50;
                double dom_abs_min = 0.14;
                double second_abs_min = 0.07;
                if (move_dist_m <= 0.08) {
                    coupling2_limit = 0.55;
                    coupling3_limit = 0.28;
                    dom_abs_min = 0.06;
                    second_abs_min = 0.03;
                } else if (move_dist_m <= 0.15) {
                    coupling2_limit = 0.70;
                    coupling3_limit = 0.40;
                    dom_abs_min = 0.09;
                    second_abs_min = 0.045;
                }
                const bool strong_coupling =
                    (coupling2 > coupling2_limit && coupling3 > coupling3_limit);
                const bool meaningful_amplitude =
                    (dom >= dom_abs_min && second >= second_abs_min);
                if (strong_coupling && meaningful_amplitude) {
                    if (reason) {
                        std::ostringstream oss;
                        oss << "joint_guard coupling2=" << coupling2
                            << " > " << coupling2_limit
                            << " coupling3=" << coupling3
                            << " > " << coupling3_limit
                            << " dom=" << dom
                            << " second=" << second
                            << " third=" << third
                            << " abs_min(dom,second)=(" << dom_abs_min
                            << "," << second_abs_min << ")";
                        *reason = oss.str();
                    }
                    return false;
                }
            }
        }
        return true;
    };

    const Eigen::Vector3d delta_xyz = p_delta.head<3>();
    const double abs_dx = std::abs(delta_xyz.x());
    const double abs_dy = std::abs(delta_xyz.y());
    const double abs_dz = std::abs(delta_xyz.z());
    const int active_translation_axes =
        (abs_dx > 1e-9 ? 1 : 0) +
        (abs_dy > 1e-9 ? 1 : 0) +
        (abs_dz > 1e-9 ? 1 : 0);
    const bool multi_axis_translation = (active_translation_axes >= 2);
    const double request_rot_norm = p_delta.tail<3>().norm();
    out->translation_only_request = request_rot_norm <= kTranslationOnlyRotEpsRad;
    out->requested_move_m = delta_xyz.norm();
    out->min_exec_step_m = (out->requested_move_m > 0.03) ? 0.03 : out->requested_move_m;
    if (hmi_stable_policy && out->translation_only_request && out->requested_move_m > 1e-9) {
        const double adaptive_min_step =
            std::clamp(out->requested_move_m * 0.25, 0.005, 0.03);
        out->min_exec_step_m = std::min(out->min_exec_step_m, adaptive_min_step);
    }
    out->min_scale = 1.0;
    if (out->requested_move_m > 1e-9 && out->requested_move_m > out->min_exec_step_m + 1e-9) {
        out->min_scale =
            std::clamp(out->min_exec_step_m / out->requested_move_m, 0.05, 1.0);
    }
    const bool case102_translation_deterministic =
        (hmi_stable_policy && out->translation_only_request);
    const bool strict_protocol_mode =
        case102_translation_deterministic && cfg_.strict_protocol_enable;
    const bool strict_translation_mode =
        case102_translation_deterministic && cfg_.strict_line_mode;
    const bool global_lookahead_mode =
        case102_translation_deterministic && cfg_.strict_require_global_lookahead;
    const int dominant_axis = [&]() {
        int idx = 0;
        const Eigen::Vector3d abs_delta = delta_xyz.cwiseAbs();
        abs_delta.maxCoeff(&idx);
        return idx;
    }();
    const bool xy_translation = (dominant_axis == 0 || dominant_axis == 1);
    const bool z_translation = (dominant_axis == 2);
    const double x_dom_ref = std::max(abs_dy, abs_dz);
    // X-only damping should only be selected when X is clearly dominant.
    // For XY/XZ combined translations, use generic profiles to avoid oscillatory
    // behavior caused by over-specialized X tuning.
    const bool x_dominant_translation =
        (abs_dx > 1e-9) &&
        (!multi_axis_translation || abs_dx >= 1.15 * x_dom_ref);
    const double abs_q5 = (q_current.size() == 6 && std::isfinite(q_current[4]))
                              ? std::abs(q_current[4])
                              : std::numeric_limits<double>::infinity();
    const bool near_wrist_singularity =
        case102_translation_deterministic && std::isfinite(abs_q5) &&
        (abs_q5 <= cfg_.singular_q5_abs_rad);
    const bool near_wrist_sigma_zone =
        case102_translation_deterministic && std::isfinite(abs_q5) &&
        (abs_q5 <= std::max(cfg_.singular_q5_abs_rad, cfg_.singular_q5_sigma_zone_abs_rad));
    const bool allow_singular_translation_movej_fallback =
        case102_translation_deterministic && out->translation_only_request &&
        near_wrist_singularity && cfg_.singular_allow_movej_fallback;
    // Strict protocol should not blanket-ban approach fallback.
    // We keep the final strict cartesian audit as the hard gate.
    const bool reject_approach_fallback =
        case102_translation_deterministic && cfg_.disable_approach_fallback;
    const bool near_singular_xy_strict =
        strict_translation_mode && near_wrist_singularity && xy_translation;
    const bool near_singular_xy_failfast_effective =
        near_singular_xy_strict && cfg_.strict_near_singular_xy_failfast;
    if (near_singular_xy_failfast_effective) {
        static const char* kAxisName[3] = {"X", "Y", "Z"};
        std::cout << "[planner:reach_priority] reject near_singular_xy_failfast"
                  << " axis=" << kAxisName[dominant_axis]
                  << " |q5|=" << abs_q5
                  << " threshold=" << cfg_.singular_q5_abs_rad
                  << " req_move_m=" << out->requested_move_m
                  << " strict_line_mode=1\n";
        out->enqueue_ok = false;
        out->selected_path = "none";
        out->selected_scale = 0.0;
        out->selected_plan_total_s = 0.0;
        out->pose_target_exec = pose_current;
        out->q_goal_hw = q_current;
        return false;
    }
    if (near_singular_xy_strict && !runtime_guard_stressed) {
        static const char* kAxisName[3] = {"X", "Y", "Z"};
        const double adaptive_min_step_xy =
            std::clamp(out->requested_move_m * 0.10, 0.003, 0.0125);
        out->min_exec_step_m = std::min(out->min_exec_step_m, adaptive_min_step_xy);
        if (out->requested_move_m > 1e-9 &&
            out->requested_move_m > out->min_exec_step_m + 1e-9) {
            out->min_scale =
                std::clamp(out->min_exec_step_m / out->requested_move_m, 0.05, 1.0);
        }
        std::cout << "[planner:reach_priority] warn near_singular_xy_degrade"
                  << " axis=" << kAxisName[dominant_axis]
                  << " |q5|=" << abs_q5
                  << " threshold=" << cfg_.singular_q5_abs_rad
                  << " min_exec_step_m=" << out->min_exec_step_m
                  << " min_scale=" << out->min_scale
                  << " strict_line_mode=1\n";
    }

    scale_hint_ = std::clamp(scale_hint_, out->min_scale, 1.0);
    std::cout << "[planner:reach_priority] requested_move_m=" << out->requested_move_m
              << " min_exec_step_m=" << out->min_exec_step_m
              << " min_scale=" << out->min_scale
              << " scale_hint=" << scale_hint_
              << " speed_scale=" << effective_speed_scale
              << " rot_req_rad=" << request_rot_norm
              << " translation_only=" << (out->translation_only_request ? 1 : 0)
              << " near_singular_q5=" << (near_wrist_singularity ? 1 : 0)
              << " strict_protocol_mode=" << (strict_protocol_mode ? 1 : 0)
              << " strict_line_mode=" << (strict_translation_mode ? 1 : 0)
              << "\n";
    if (runtime_guard_stressed && case102_translation_deterministic) {
        std::cout << "[planner:reach_priority] warn runtime_guard_stressed"
                  << " -> disable aggressive knot velocity / small-scale probing"
                  << "\n";
    }

    std::vector<double> scale_candidates;
    auto append_scale = [&](double s) {
        s = std::clamp(s, 0.05, 1.0);
        if (s + 1e-9 < out->min_scale) {
            return;
        }
        for (double v : scale_candidates) {
            if (std::abs(v - s) <= 1e-6) {
                return;
            }
        }
        scale_candidates.push_back(s);
    };
    // Full-scale semantics should follow planner policy, not enqueue mode.
    // In strict replay / strict protocol, PlanOnly must use the same scale policy as runtime.
    const bool deterministic_require_full_scale =
        case102_translation_deterministic &&
        (cfg_.require_full_scale || strict_translation_mode || strict_protocol_mode);
    if (case102_translation_deterministic) {
        std::cout << "[planner:reach_priority] deterministic_policy"
                  << " require_full_scale=" << (cfg_.require_full_scale ? 1 : 0)
                  << " effective_full_scale=" << (deterministic_require_full_scale ? 1 : 0)
                  << " strict_protocol_mode=" << (strict_protocol_mode ? 1 : 0)
                  << " strict_line_mode=" << (strict_translation_mode ? 1 : 0)
                  << "\n";
    }
    if (case102_translation_deterministic) {
        if (deterministic_require_full_scale) {
            append_scale(1.0);
        } else {
            if (near_wrist_singularity) {
                const double near_singular_hint =
                    std::clamp(std::min(scale_hint_, cfg_.singular_scale_hint_cap), out->min_scale, 1.0);
                if (near_singular_xy_strict || runtime_guard_stressed) {
                    append_scale(1.0);
                    append_scale(0.85);
                    append_scale(0.70);
                    append_scale(near_singular_hint);
                    append_scale(out->min_scale);
                } else {
                    append_scale(1.0);
                    append_scale(0.70);
                    append_scale(0.55);
                    append_scale(0.40);
                    append_scale(0.30);
                    append_scale(0.25);
                    if (scale_hint_ < 0.999) {
                        append_scale(near_singular_hint);
                    }
                }
            } else {
                append_scale(1.0);
                // For non-X translation, prioritize medium/small scales early.
                // This avoids exhausting budget on repeatedly too-slow large scales.
                const bool low_speed_mode = (effective_speed_scale < 0.45);
                if (!x_dominant_translation) {
                    append_scale(0.55);
                    append_scale(0.40);
                    if (scale_hint_ < 0.999) {
                        append_scale(scale_hint_);
                    }
                    append_scale(0.30);
                    append_scale(0.25);
                    append_scale(0.70);
                } else {
                    if (low_speed_mode) {
                        if (scale_hint_ < 0.999) {
                            append_scale(scale_hint_);
                        }
                        append_scale(0.55);
                        append_scale(0.40);
                        append_scale(0.30);
                        append_scale(0.25);
                        append_scale(0.70);
                    } else {
                        if (scale_hint_ < 0.999) {
                            append_scale(scale_hint_);
                        }
                        append_scale(0.70);
                        append_scale(0.55);
                        append_scale(0.40);
                        append_scale(0.30);
                        append_scale(0.25);
                    }
                }
            }
            append_scale(out->min_scale);
        }
    } else {
        append_scale(1.0);
        append_scale(scale_hint_);
        append_scale(0.85);
        append_scale(0.70);
        append_scale(0.60);
        append_scale(0.50);
        append_scale(0.35);
        append_scale(0.25);
        append_scale(out->min_scale);
    }
    if (scale_candidates.empty()) {
        append_scale(out->min_scale);
    }
    if (strict_protocol_mode && case102_translation_deterministic) {
        if (deterministic_require_full_scale) {
            // Strict protocol + full-scale semantics: trying partial scales first only wastes
            // planning budget and causes false failures before the required full-scale attempt.
            scale_candidates.clear();
            scale_candidates.push_back(1.0);
        } else {
            // In strict protocol without full-scale lock, search smoother medium scales first.
            std::vector<double> strict_ordered;
            auto append_strict = [&](double s) {
                s = std::clamp(s, 0.05, 1.0);
                if (s + 1e-9 < out->min_scale) return;
                for (double v : strict_ordered) {
                    if (std::abs(v - s) <= 1e-6) return;
                }
                strict_ordered.push_back(s);
            };
            append_strict(0.70);
            append_strict(0.55);
            append_strict(0.40);
            append_strict(0.85);
            append_strict(1.00);
            append_strict(0.30);
            append_strict(0.25);
            append_strict(out->min_scale);
            for (double s : scale_candidates) {
                append_strict(s);
            }
            if (!strict_ordered.empty()) {
                scale_candidates.swap(strict_ordered);
            }
        }
    }

    const auto plan_begin = std::chrono::steady_clock::now();
    double kPlanBudgetMs = case102_translation_deterministic
                               ? (near_wrist_singularity ? cfg_.plan_budget_singular_ms
                                                         : cfg_.plan_budget_ms)
                               : 3000.0;
    if (strict_translation_mode) {
        kPlanBudgetMs = std::min(kPlanBudgetMs, cfg_.strict_budget_cap_ms);
    }
    out->planning_budget_ms = kPlanBudgetMs;
    const bool allow_movej_fallback_any =
        ((allow_joint_fallback && !out->translation_only_request) ||
         allow_singular_translation_movej_fallback);
    const double kFallbackReserveMs = allow_movej_fallback_any ? 900.0 : 0.0;
    constexpr double kMaxPlanTotalS = 60.0;
    const double max_plan_total_s = [&]() {
        if (!out->translation_only_request) {
            return kMaxPlanTotalS;
        }
        const double req_m = std::max(0.0, out->requested_move_m);
        // Dynamic cap for translation-only mode:
        // - keep pathological very long plans rejected;
        // - avoid over-strict rejection for valid non-X / near-singular plans.
        double base_s = near_wrist_singularity ? 5.5 : 3.8;
        double per_meter_s = near_wrist_singularity ? 60.0 : 45.0;
        double cap_hi_s = near_wrist_singularity ? 24.0 : 18.0;
        if (z_translation) {
            base_s += 1.0;
            per_meter_s += 8.0;
            cap_hi_s += 3.0;
        }
        if (runtime_guard_stressed) {
            cap_hi_s *= 0.90;
        }
        const double speed_inv = std::clamp(1.0 / effective_speed_scale, 1.0, 6.0);
        const double cap = (base_s + per_meter_s * req_m) * speed_inv;
        const double cap_lo = 2.0 * speed_inv;
        const double cap_hi = cap_hi_s * speed_inv;
        return std::clamp(cap, cap_lo, cap_hi);
    }();
    const double max_plan_total_hard_s = [&]() {
        const bool translation_like_for_gate =
            (out->requested_move_m > 1e-6) &&
            (request_rot_norm <= kTranslationLikeRotEpsRad);
        if (out->translation_only_request || translation_like_for_gate) {
            // Keep a generous hard envelope for translation-like requests to avoid
            // rejecting physically feasible but conservative plans.
            return std::max(600.0, 20.0 * max_plan_total_s);
        }
        return std::max(kMaxPlanTotalS, 4.0 * max_plan_total_s);
    }();
    const double kTranslationRotErrHardLimit = cfg_.trans_rot_err_hard_limit;
    const double kTranslationRotErrRelaxedLimit = cfg_.trans_rot_err_relaxed_limit;
    const double kTranslationRotErrRelaxLineDevMax = cfg_.trans_rot_err_relax_line_dev_m;
    const bool translation_like_request =
        (out->requested_move_m > 1e-6) && (request_rot_norm <= kTranslationLikeRotEpsRad);
    std::cout << "[planner:reach_priority] duration_gate"
              << " soft_s=" << max_plan_total_s
              << " hard_s=" << max_plan_total_hard_s
              << " translation_only=" << (out->translation_only_request ? 1 : 0)
              << " translation_like=" << (translation_like_request ? 1 : 0)
              << " speed_scale=" << effective_speed_scale
              << "\n";
    auto classify_plan_total_gate = [&](double total_s, double* hard_limit_out) {
        if (!std::isfinite(total_s)) {
            if (hard_limit_out) *hard_limit_out = 0.0;
            return 2;  // hard reject
        }
        if (out->translation_only_request || translation_like_request) {
            // Translation-only case102 should prioritize contour/endpoint quality gates.
            // Treat duration exceedance as warning unless it is pathologically large.
            const double hard_limit = max_plan_total_hard_s;
            if (hard_limit_out) *hard_limit_out = hard_limit;
            if (total_s <= max_plan_total_s) {
                return 0;
            }
            return (total_s > hard_limit) ? 2 : 1;
        }
        if (total_s <= max_plan_total_s) {
            if (hard_limit_out) *hard_limit_out = max_plan_total_s;
            return 0;  // pass
        }
        // Keep this as a soft warning in normal operation.
        // Hard reject only truly pathological trajectories.
        const double hard_limit = max_plan_total_hard_s;
        if (hard_limit_out) *hard_limit_out = hard_limit;
        return (total_s > hard_limit) ? 2 : 1;  // 1=soft warn, 2=hard reject
    };

    auto effective_translation_rot_limit = [&](const RobotAppMotionFacade::PlanReport& rep) {
        double limit = kTranslationRotErrHardLimit;
        if (out->translation_only_request && case102_translation_deterministic &&
            !x_dominant_translation && !strict_translation_mode) {
            const bool low_sigma_band =
                std::isfinite(rep.min_sigma) && rep.min_sigma < cfg_.min_sigma;
            const bool tiny_line_dev =
                std::isfinite(rep.max_line_dev_m) &&
                rep.max_line_dev_m <= kTranslationRotErrRelaxLineDevMax;
            const bool trans_dynamic_ok =
                (!std::isfinite(rep.max_v_ratio) || rep.max_v_ratio <= cfg_.trans_max_v_ratio) &&
                (!std::isfinite(rep.max_a_ratio) || rep.max_a_ratio <= cfg_.trans_max_a_ratio) &&
                (!std::isfinite(rep.max_j_ratio) || rep.max_j_ratio <= cfg_.trans_max_j_ratio);
            if (low_sigma_band && tiny_line_dev && trans_dynamic_ok) {
                limit = kTranslationRotErrRelaxedLimit;
            }
        }
        return limit;
    };

    auto required_steady_ratio_mid = [&](double req_dist_m) {
        return RequiredSteadyRatioMid(req_dist_m);
    };

    auto cart_shape_score = [&](const CartesianTranslationAudit& audit) {
        auto nz = [](double v, double fallback) {
            return (std::isfinite(v) && v >= 0.0) ? v : fallback;
        };
        const double cv_n =
            nz(audit.speed_cv_mid, cfg_.cart_speed_cv_mid_max) /
            std::max(1e-3, cfg_.cart_speed_cv_mid_max);
        const double ripple_n =
            nz(audit.speed_ripple_mid, cfg_.cart_speed_ripple_mid_max) /
            std::max(1e-4, cfg_.cart_speed_ripple_mid_max);
        const double steady_req = required_steady_ratio_mid(audit.req_dist_m);
        const double steady_ratio = nz(audit.speed_steady_ratio_mid, 0.0);
        const double steady_norm =
            std::clamp(steady_ratio / std::max(1e-3, steady_req), 0.0, 1.0);
        // Always keep ripple in score; do not mute it when steady ratio is low.
        // Low steady-ratio cases are often exactly where ripple control matters.
        const double ripple_weight = 0.35 + 0.65 * steady_norm;
        const double trough_n =
            nz(audit.speed_trough_density_mid, cfg_.cart_speed_trough_density_mid_max) /
            std::max(1e-4, cfg_.cart_speed_trough_density_mid_max);
        const double jerk_n =
            nz(audit.jerk_p95_m_s3, cfg_.cart_jerk_p95_limit_m_s3) /
            std::max(1.0, cfg_.cart_jerk_p95_limit_m_s3);
        const double jerk_jump_n =
            nz(audit.jerk_jump_p95_m_s3, cfg_.cart_jerk_jump_p95_limit_m_s3) /
            std::max(1.0, cfg_.cart_jerk_jump_p95_limit_m_s3);
        const double path_excess =
            std::max(0.0, nz(audit.path_ratio, 1.0) - 1.0);
        const double backtrack_n =
            nz(audit.progress_backtrack_m, 0.0) /
            std::max(1e-6, cfg_.cart_progress_backtrack_limit_m);
        const double flip_n =
            static_cast<double>(std::max(0, audit.progress_sign_flips)) /
            std::max(1, cfg_.cart_progress_sign_flips_max);
        const double offaxis_v_n =
            nz(audit.offaxis_v_p95_m_s, cfg_.cart_offaxis_v_p95_limit_m_s) /
            std::max(1e-4, cfg_.cart_offaxis_v_p95_limit_m_s);
        const double offaxis_a_n =
            nz(audit.offaxis_a_p95_m_s2, cfg_.cart_offaxis_a_p95_limit_m_s2) /
            std::max(1e-3, cfg_.cart_offaxis_a_p95_limit_m_s2);
        return 3.8 * ripple_n * ripple_weight + 2.6 * cv_n + 1.5 * trough_n +
               2.0 * jerk_n + 1.2 * jerk_jump_n +
               0.8 * offaxis_v_n + 0.5 * offaxis_a_n + 2.5 * path_excess +
               0.6 * backtrack_n + 0.4 * flip_n;
    };

    auto compute_end_rot_err_rad = [&](const TimeParameterizationResult& tr,
                                       const Eigen::VectorXd& pose_target,
                                       double* out_err_rad) {
        if (!out_err_rad) {
            return false;
        }
        *out_err_rad = std::numeric_limits<double>::infinity();
        if (pose_target.size() != 6 || !pose_target.allFinite()) {
            return false;
        }
        if (tr.trajectory.points.empty()) {
            return false;
        }
        const auto& pt_last = tr.trajectory.points.back();
        if (pt_last.q_model.v.size() != 6 || !pt_last.q_model.v.allFinite()) {
            return false;
        }
        Eigen::VectorXd q_hw_end;
        try {
            q_hw_end = arm_->ModelToHw(pt_last.q_model.v);
        } catch (...) {
            return false;
        }
        if (q_hw_end.size() != 6 || !q_hw_end.allFinite()) {
            return false;
        }
        Eigen::VectorXd pose_end;
        try {
            pose_end = arm_->Where_Is_Tool(q_hw_end);
        } catch (...) {
            return false;
        }
        if (pose_end.size() != 6 || !pose_end.allFinite()) {
            return false;
        }
        const Eigen::Matrix3d R_end = PoseVecToMatrix(pose_end).block<3, 3>(0, 0);
        const Eigen::Matrix3d R_tgt = PoseVecToMatrix(pose_target).block<3, 3>(0, 0);
        const Eigen::Matrix3d R_err = R_tgt.transpose() * R_end;
        const double cos_theta = std::clamp((R_err.trace() - 1.0) * 0.5, -1.0, 1.0);
        *out_err_rad = std::acos(cos_theta);
        return std::isfinite(*out_err_rad);
    };

    auto translation_rot_quality_bad = [&](const char* tag,
                                           const RobotAppMotionFacade::PlanReport& rep,
                                           const TimeParameterizationResult& tr,
                                           const Eigen::VectorXd& pose_target,
                                           double scale) {
        if (!out->translation_only_request) {
            return false;
        }
        if (!std::isfinite(rep.max_rot_err_rad)) {
            std::cout << "[planner:reach_priority] reject " << tag
                      << " quality: translation-only rot_err is non-finite"
                      << " scale=" << scale << "\n";
            return true;
        }
        const double rot_limit = effective_translation_rot_limit(rep);
        if (rep.max_rot_err_rad > kTranslationRotErrHardLimit) {
            std::cout << "[planner:reach_priority] warn " << tag
                      << ": translation-only rot_err=" << rep.max_rot_err_rad
                      << " > " << kTranslationRotErrHardLimit
                      << " (effective_limit=" << rot_limit
                      << ", scale=" << scale << ")\n";
        }
        if (rep.max_rot_err_rad > rot_limit) {
            double end_rot_err_rad = std::numeric_limits<double>::infinity();
            const bool end_rot_ok =
                compute_end_rot_err_rad(tr, pose_target, &end_rot_err_rad);
            const bool tiny_line_dev =
                std::isfinite(rep.max_line_dev_m) &&
                rep.max_line_dev_m <= std::max(cfg_.cart_line_dev_limit_m, 2.0e-3);
            const bool mild_dynamic =
                (!std::isfinite(rep.max_v_ratio) || rep.max_v_ratio <= std::max(cfg_.trans_max_v_ratio, 0.55)) &&
                (!std::isfinite(rep.max_a_ratio) || rep.max_a_ratio <= std::max(cfg_.trans_max_a_ratio, 0.45)) &&
                (!std::isfinite(rep.max_j_ratio) || rep.max_j_ratio <= std::max(cfg_.trans_max_j_ratio, 0.55));
            const double relaxed_path_rot_cap =
                strict_protocol_mode ? std::max(rot_limit * 1.8, 0.055)
                                     : std::max(rot_limit * 2.0, 0.065);
            const bool endpoint_guard_accept =
                case102_translation_deterministic &&
                end_rot_ok &&
                (end_rot_err_rad <= rot_limit) &&
                tiny_line_dev &&
                mild_dynamic &&
                (rep.max_rot_err_rad <= relaxed_path_rot_cap);
            if (endpoint_guard_accept) {
                std::cout << "[planner:reach_priority] warn " << tag
                          << ": translation-only path rot_err relaxed by endpoint guard"
                          << " max_rot_err=" << rep.max_rot_err_rad
                          << " end_rot_err=" << end_rot_err_rad
                          << " limit=" << rot_limit
                          << " path_cap=" << relaxed_path_rot_cap
                          << " scale=" << scale << "\n";
                return false;
            }
            std::cout << "[planner:reach_priority] reject " << tag
                      << " quality: translation-only rot_err="
                      << rep.max_rot_err_rad << " > " << rot_limit
                      << " (effective_limit)"
                      << (end_rot_ok ? (" end_rot_err=" + std::to_string(end_rot_err_rad))
                                     : " end_rot_err=unavailable")
                      << "\n";
            return true;
        }
        return false;
    };

    auto translation_cartesian_quality_bad = [&](const char* tag,
                                                 const TimeParameterizationResult& tr,
                                                 const Eigen::VectorXd& pose_start,
                                                 const Eigen::VectorXd& pose_target,
                                                 double scale,
                                                 bool enable_check,
                                                 bool near_singular_xy_relax,
                                                 bool sparse_retime_relax = false) {
        if (!enable_check) {
            return false;
        }
        CartesianTranslationAudit audit;
        if (!audit_translation_cartesian_time_result(tr, pose_start, pose_target, &audit) ||
            !audit.valid) {
            std::cout << "[planner:reach_priority] reject " << tag
                      << " quality: cart_audit_failed scale=" << scale << "\n";
            return true;
        }

        double line_dev_limit = cfg_.cart_line_dev_limit_m;
        double end_offaxis_limit = cfg_.cart_end_offaxis_limit_m;
        double end_err_limit = cfg_.cart_end_err_limit_m;
        if (near_singular_xy_relax) {
            const double req = std::max(0.0, audit.req_dist_m);
            // Enforce contour hard-limit uniformly: near-singular mode cannot relax contour
            // beyond the configured line/off-axis caps.
            line_dev_limit = std::max(1e-5, line_dev_limit);
            end_offaxis_limit = std::max(1e-5, end_offaxis_limit);
            if (!strict_protocol_mode) {
                // Legacy non-strict mode may keep end-point tolerance slightly looser than contour.
                end_err_limit = std::clamp(
                    std::max(end_err_limit, std::clamp(0.02 * req, 2e-4, 1.2e-3)),
                    2e-4, 1.2e-3);
            } else {
                // Strict protocol keeps configured endpoint accuracy unchanged.
                end_err_limit = std::max(1e-5, end_err_limit);
            }
        }

        const double geom_slack_m =
            strict_protocol_mode ? 2.0e-5 : 5.0e-5;
        const bool bad_line_dev =
            audit.max_line_dev_m > (line_dev_limit + 0.25 * geom_slack_m);
        const bool bad_end_offaxis =
            audit.end_offaxis_m > (end_offaxis_limit + 0.25 * geom_slack_m);
        const bool bad_end_err =
            audit.end_err_m > (end_err_limit + geom_slack_m);
        // For very short residual segments, path-shape smoothness statistics become
        // numerically unstable and can falsely reject valid completion segments.
        // Keep contour/endpoint limits strict, but soften stop-go shape gates here.
        const bool short_segment_relax = (audit.req_dist_m < 0.03);
        double path_ratio_limit =
            short_segment_relax ? std::max(cfg_.cart_path_ratio_max, 1.20)
                                : cfg_.cart_path_ratio_max;
        if (sparse_retime_relax && out->translation_only_request) {
            path_ratio_limit = std::max(path_ratio_limit, 1.12);
        }
        const bool bad_path_ratio = audit.path_ratio > path_ratio_limit;
        const bool bad_backtrack =
            !short_segment_relax &&
            (audit.progress_backtrack_m > cfg_.cart_progress_backtrack_limit_m);
        const double sign_flip_backtrack_per_flip =
            (audit.progress_sign_flips > 0 &&
             std::isfinite(audit.progress_backtrack_m))
                ? (audit.progress_backtrack_m /
                   static_cast<double>(audit.progress_sign_flips))
                : 0.0;
        const bool tiny_flip_amplitude =
            std::isfinite(sign_flip_backtrack_per_flip) &&
            (sign_flip_backtrack_per_flip <=
             std::max(1e-4, 0.35 * cfg_.cart_progress_backtrack_limit_m));
        const bool sign_flip_relax =
            !short_segment_relax &&
            out->translation_only_request &&
            (audit.req_dist_m >= 0.08) &&
            tiny_flip_amplitude;
        const bool bad_sign_flips =
            !short_segment_relax &&
            !sign_flip_relax &&
            (audit.progress_sign_flips > cfg_.cart_progress_sign_flips_max);
        const double steady_ratio_req = required_steady_ratio_mid(audit.req_dist_m);
        const bool bad_steady_ratio =
            !short_segment_relax &&
            (audit.req_dist_m >= 0.06) &&
            (!std::isfinite(audit.speed_steady_ratio_mid) ||
             audit.speed_steady_ratio_mid < steady_ratio_req);
        const bool ripple_gate_active =
            std::isfinite(audit.speed_steady_ratio_mid) &&
            (audit.speed_steady_ratio_mid >= steady_ratio_req);
        const bool bad_speed_cv =
            !short_segment_relax &&
            std::isfinite(audit.speed_cv_mid) &&
            audit.speed_cv_mid > cfg_.cart_speed_cv_mid_max;
        const bool bad_speed_ripple =
            !short_segment_relax &&
            ripple_gate_active &&
            std::isfinite(audit.speed_ripple_mid) &&
            audit.speed_ripple_mid > cfg_.cart_speed_ripple_mid_max;
        const bool bad_trough_density =
            !short_segment_relax &&
            std::isfinite(audit.speed_trough_density_mid) &&
            audit.speed_trough_density_mid > cfg_.cart_speed_trough_density_mid_max;
        const bool bad_jerk_p95 =
            !short_segment_relax &&
            std::isfinite(audit.jerk_p95_m_s3) &&
            audit.jerk_p95_m_s3 > cfg_.cart_jerk_p95_limit_m_s3;
        const bool bad_jerk_jump_p95 =
            !short_segment_relax &&
            std::isfinite(audit.jerk_jump_p95_m_s3) &&
            audit.jerk_jump_p95_m_s3 > cfg_.cart_jerk_jump_p95_limit_m_s3;
        const bool bad_offaxis_v_p95 =
            !short_segment_relax &&
            std::isfinite(audit.offaxis_v_p95_m_s) &&
            audit.offaxis_v_p95_m_s > cfg_.cart_offaxis_v_p95_limit_m_s;
        const bool bad_offaxis_a_p95 =
            !short_segment_relax &&
            std::isfinite(audit.offaxis_a_p95_m_s2) &&
            audit.offaxis_a_p95_m_s2 > cfg_.cart_offaxis_a_p95_limit_m_s2;

        // Keep contour/endpoint as hard safety gates.
        // Treat shape smoothness indicators as soft gates first, and reject only when
        // they exceed a wider hard-fail envelope. This prevents unnecessary "no motion"
        // outcomes that previously triggered segmented fallback and obvious detours.
        double path_ratio_hard_limit =
            short_segment_relax
                ? std::max(path_ratio_limit, 1.35)
                : std::max(path_ratio_limit + (strict_protocol_mode ? 0.03 : 0.06),
                           path_ratio_limit *
                               (strict_protocol_mode ? 1.06 : 1.12));
        if (sparse_retime_relax && out->translation_only_request) {
            const bool contour_tight =
                audit.max_line_dev_m <= 0.85 * line_dev_limit &&
                audit.end_offaxis_m <= 0.85 * end_offaxis_limit &&
                audit.end_err_m <= std::max(end_err_limit, 3e-4);
            if (contour_tight) {
                path_ratio_hard_limit = std::max(path_ratio_hard_limit, 1.20);
            }
        }
        const double backtrack_hard_limit = std::max(
            cfg_.cart_progress_backtrack_limit_m * 3.0,
            cfg_.cart_progress_backtrack_limit_m + (strict_protocol_mode ? 8e-4 : 1.2e-3));
        const int sign_flip_hard_limit = std::max(cfg_.cart_progress_sign_flips_max + 2, 3);
        const double speed_cv_hard_limit = std::max(
            cfg_.cart_speed_cv_mid_max * 2.6,
            cfg_.cart_speed_cv_mid_max + (strict_protocol_mode ? 0.45 : 0.60));
        const double speed_ripple_hard_limit = std::max(
            cfg_.cart_speed_ripple_mid_max * 3.0,
            cfg_.cart_speed_ripple_mid_max + (strict_protocol_mode ? 0.010 : 0.020));
        const double steady_ratio_hard_min =
            std::max(0.05, steady_ratio_req - (strict_protocol_mode ? 0.04 : 0.08));
        const double trough_hard_limit = std::max(
            cfg_.cart_speed_trough_density_mid_max * 2.5,
            cfg_.cart_speed_trough_density_mid_max + (strict_protocol_mode ? 0.08 : 0.12));
        const double jerk_p95_hard_limit =
            std::max(cfg_.cart_jerk_p95_limit_m_s3 * 2.0, cfg_.cart_jerk_p95_limit_m_s3 + 35.0);
        const double jerk_jump_hard_limit =
            std::max(cfg_.cart_jerk_jump_p95_limit_m_s3 * 2.0,
                     cfg_.cart_jerk_jump_p95_limit_m_s3 + 80.0);
        const double offaxis_v_hard_limit = std::max(
            cfg_.cart_offaxis_v_p95_limit_m_s * 2.0,
            cfg_.cart_offaxis_v_p95_limit_m_s + (strict_protocol_mode ? 0.02 : 0.04));
        const double offaxis_a_hard_limit = std::max(
            cfg_.cart_offaxis_a_p95_limit_m_s2 * 2.0,
            cfg_.cart_offaxis_a_p95_limit_m_s2 + (strict_protocol_mode ? 1.2 : 2.5));

        const bool hard_path_ratio =
            std::isfinite(audit.path_ratio) && audit.path_ratio > path_ratio_hard_limit;
        const bool hard_backtrack =
            !short_segment_relax &&
            std::isfinite(audit.progress_backtrack_m) &&
            audit.progress_backtrack_m > backtrack_hard_limit;
        const bool hard_sign_flips =
            !short_segment_relax &&
            !sign_flip_relax &&
            audit.progress_sign_flips > sign_flip_hard_limit;
        const bool hard_speed_cv =
            !short_segment_relax &&
            std::isfinite(audit.speed_cv_mid) &&
            audit.speed_cv_mid > speed_cv_hard_limit;
        const bool hard_speed_ripple =
            !short_segment_relax &&
            ripple_gate_active &&
            std::isfinite(audit.speed_ripple_mid) &&
            audit.speed_ripple_mid > speed_ripple_hard_limit;
        const bool hard_trough_density =
            !short_segment_relax &&
            std::isfinite(audit.speed_trough_density_mid) &&
            audit.speed_trough_density_mid > trough_hard_limit;
        const bool hard_jerk_p95 =
            !short_segment_relax &&
            std::isfinite(audit.jerk_p95_m_s3) &&
            audit.jerk_p95_m_s3 > jerk_p95_hard_limit;
        const bool hard_jerk_jump_p95 =
            !short_segment_relax &&
            std::isfinite(audit.jerk_jump_p95_m_s3) &&
            audit.jerk_jump_p95_m_s3 > jerk_jump_hard_limit;
        const bool hard_offaxis_v_p95 =
            !short_segment_relax &&
            std::isfinite(audit.offaxis_v_p95_m_s) &&
            audit.offaxis_v_p95_m_s > offaxis_v_hard_limit;
        const bool hard_offaxis_a_p95 =
            !short_segment_relax &&
            std::isfinite(audit.offaxis_a_p95_m_s2) &&
            audit.offaxis_a_p95_m_s2 > offaxis_a_hard_limit;

        const bool hard_fail =
            bad_line_dev || bad_end_offaxis || bad_end_err || hard_path_ratio ||
            hard_backtrack || hard_sign_flips ||
            hard_speed_cv || hard_speed_ripple ||
            hard_trough_density ||
            hard_jerk_p95 || hard_jerk_jump_p95 || hard_offaxis_v_p95 || hard_offaxis_a_p95;
        const bool soft_fail =
            bad_path_ratio || bad_backtrack || bad_sign_flips || bad_steady_ratio ||
            bad_speed_cv ||
            bad_speed_ripple ||
            bad_trough_density || bad_jerk_p95 || bad_jerk_jump_p95 ||
            bad_offaxis_v_p95 || bad_offaxis_a_p95;
        const int soft_fail_count =
            (bad_path_ratio ? 1 : 0) +
            (bad_backtrack ? 1 : 0) +
            (bad_sign_flips ? 1 : 0) +
            (bad_steady_ratio ? 1 : 0) +
            (bad_speed_cv ? 1 : 0) +
            (bad_speed_ripple ? 1 : 0) +
            (bad_trough_density ? 1 : 0) +
            (bad_jerk_p95 ? 1 : 0) +
            (bad_jerk_jump_p95 ? 1 : 0) +
            (bad_offaxis_v_p95 ? 1 : 0) +
            (bad_offaxis_a_p95 ? 1 : 0);
        const int soft_combo_limit =
            strict_protocol_mode ? 3 : (case102_translation_deterministic ? 4 : 5);
        const bool strict_soft_combo_reject =
            (strict_protocol_mode || case102_translation_deterministic) &&
            !short_segment_relax && soft_fail_count >= soft_combo_limit;
        const bool continuity_direct_reject =
            !sparse_retime_relax &&
            !short_segment_relax &&
            out->translation_only_request &&
            (strict_protocol_mode || case102_translation_deterministic) &&
            ((bad_speed_cv &&
             std::isfinite(audit.speed_cv_mid) &&
             audit.speed_cv_mid >
                  std::max(0.85, cfg_.cart_speed_cv_mid_max * 1.80)) ||
             (bad_speed_ripple &&
              std::isfinite(audit.speed_ripple_mid) &&
              audit.speed_ripple_mid >
                  std::max(0.012, cfg_.cart_speed_ripple_mid_max * 2.20)) ||
             (bad_trough_density &&
              std::isfinite(audit.speed_trough_density_mid) &&
              audit.speed_trough_density_mid >
                  std::max(0.20, cfg_.cart_speed_trough_density_mid_max * 2.50)));

        if (hard_fail || strict_soft_combo_reject || continuity_direct_reject) {
            std::cout << "[planner:reach_priority] reject " << tag
                      << " quality: cart_audit"
                      << " gate=" << (hard_fail ? "hard"
                                                : (continuity_direct_reject
                                                       ? "continuity_direct"
                                                       : "strict_soft_combo"))
                      << " scale=" << scale
                      << " req_dist_m=" << audit.req_dist_m
                      << " max_line_dev_m=" << audit.max_line_dev_m
                      << " path_ratio=" << audit.path_ratio
                      << " end_offaxis_m=" << audit.end_offaxis_m
                      << " end_err_m=" << audit.end_err_m
                      << " backtrack_m=" << audit.progress_backtrack_m
                      << " sign_flips=" << audit.progress_sign_flips
                      << " speed_cv_mid=" << audit.speed_cv_mid
                      << " speed_ripple_mid=" << audit.speed_ripple_mid
                      << " speed_steady_ratio_mid=" << audit.speed_steady_ratio_mid
                      << " speed_steady_ratio_req=" << steady_ratio_req
                      << " speed_trough_density_mid=" << audit.speed_trough_density_mid
                      << " jerk_p95_m_s3=" << audit.jerk_p95_m_s3
                      << " jerk_jump_p95_m_s3=" << audit.jerk_jump_p95_m_s3
                      << " offaxis_v_p95_m_s=" << audit.offaxis_v_p95_m_s
                      << " offaxis_a_p95_m_s2=" << audit.offaxis_a_p95_m_s2
                      << " limits=(" << line_dev_limit << ","
                      << end_offaxis_limit << "," << end_err_limit
                      << ") shape_limits=(" << path_ratio_limit
                      << "," << cfg_.cart_progress_backtrack_limit_m
                      << "," << cfg_.cart_progress_sign_flips_max
                      << "," << cfg_.cart_speed_cv_mid_max
                      << "," << steady_ratio_req
                      << "," << cfg_.cart_speed_ripple_mid_max
                      << "," << cfg_.cart_speed_trough_density_mid_max
                      << "," << cfg_.cart_jerk_p95_limit_m_s3
                      << "," << cfg_.cart_jerk_jump_p95_limit_m_s3
                      << "," << cfg_.cart_offaxis_v_p95_limit_m_s
                      << "," << cfg_.cart_offaxis_a_p95_limit_m_s2
                      << ") hard_shape_limits=(" << path_ratio_hard_limit
                      << "," << backtrack_hard_limit
                      << "," << sign_flip_hard_limit
                      << "," << speed_cv_hard_limit
                      << "," << steady_ratio_hard_min
                      << "," << speed_ripple_hard_limit
                      << "," << trough_hard_limit
                      << "," << jerk_p95_hard_limit
                      << "," << jerk_jump_hard_limit
                      << "," << offaxis_v_hard_limit
                      << "," << offaxis_a_hard_limit
                      << ") short_segment_relax=" << (short_segment_relax ? 1 : 0)
                      << " start_xyz=" << audit.start_xyz.transpose()
                      << " end_xyz=" << audit.end_xyz.transpose()
                      << " end_progress_m=" << audit.end_progress_m
                      << "\n";
            return true;
        }
        if (soft_fail) {
            std::cout << "[planner:reach_priority] warn " << tag
                      << ": cart_audit_soft_degrade"
                      << " scale=" << scale
                      << " soft_fail_count=" << soft_fail_count
                      << " soft_combo_limit=" << soft_combo_limit
                      << " req_dist_m=" << audit.req_dist_m
                      << " path_ratio=" << audit.path_ratio
                      << " speed_cv_mid=" << audit.speed_cv_mid
                      << " speed_ripple_mid=" << audit.speed_ripple_mid
                      << " speed_steady_ratio_mid=" << audit.speed_steady_ratio_mid
                      << " speed_steady_ratio_req=" << steady_ratio_req
                      << " trough_density=" << audit.speed_trough_density_mid
                      << " backtrack_m=" << audit.progress_backtrack_m
                      << " sign_flips=" << audit.progress_sign_flips
                      << " jerk_p95=" << audit.jerk_p95_m_s3
                      << " jerk_jump_p95=" << audit.jerk_jump_p95_m_s3
                      << " offaxis_v_p95=" << audit.offaxis_v_p95_m_s
                      << " offaxis_a_p95=" << audit.offaxis_a_p95_m_s2
                      << "\n";
        }
        return false;
    };

    auto try_retime_uniform_progress = [&](const char* tag,
                                           const RobotAppMotionFacade::PlanReport& rep_in,
                                           const TimeParameterizationResult& tr_in,
                                           const Eigen::VectorXd& pose_start,
                                           const Eigen::VectorXd& pose_target,
                                           double scale,
                                           RobotAppMotionFacade::PlanReport* rep_out,
                                           TimeParameterizationResult* tr_out) {
        if (!rep_out || !tr_out) {
            return false;
        }
        if (!enable_uniform_progress_retime) {
            return false;
        }
        (void)rep_in;
        if (!case102_translation_deterministic || !out->translation_only_request) {
            return false;
        }
        if (!tr_in.ok || tr_in.trajectory.points.size() < 3 || tr_in.trajectory.total_time_s <= 0.0) {
            return false;
        }

        CartesianTranslationAudit audit_in;
        if (!audit_translation_cartesian_time_result(tr_in, pose_start, pose_target, &audit_in) ||
            !audit_in.valid) {
            return false;
        }
        const double steady_ratio_req = required_steady_ratio_mid(audit_in.req_dist_m);
        const bool steady_missing =
            (audit_in.req_dist_m >= 0.06) &&
            (!std::isfinite(audit_in.speed_steady_ratio_mid) ||
             audit_in.speed_steady_ratio_mid < steady_ratio_req);
        const bool need_uniform_retime =
            steady_missing ||
            (std::isfinite(audit_in.speed_cv_mid) &&
             audit_in.speed_cv_mid > std::max(0.06, 0.35 * cfg_.cart_speed_cv_mid_max)) ||
            (std::isfinite(audit_in.speed_ripple_mid) &&
             audit_in.speed_ripple_mid > std::max(0.005, cfg_.cart_speed_ripple_mid_max)) ||
            (std::isfinite(audit_in.speed_trough_density_mid) &&
             audit_in.speed_trough_density_mid >
                 std::max(0.01, 0.30 * cfg_.cart_speed_trough_density_mid_max));
        if (!need_uniform_retime) {
            return false;
        }

        const Eigen::Vector3d p0 = pose_start.head<3>();
        const Eigen::Vector3d p1 = pose_target.head<3>();
        const Eigen::Vector3d req_delta = p1 - p0;
        const double req_dist = req_delta.norm();
        if (!(req_dist > 1e-9) || !std::isfinite(req_dist)) {
            return false;
        }
        const Eigen::Vector3d dir = req_delta / req_dist;

        constexpr double kMinSampleDt = 0.004;
        constexpr double kMaxSampleDt = 0.020;
        const double sample_dt =
            std::clamp(tr_in.trajectory.total_time_s / 40.0, kMinSampleDt, kMaxSampleDt);
        std::vector<TimedJointTrajectoryPoint> sampled_points;
        std::string sample_error;
        if (!arm_->SampleTrajectory(tr_in.trajectory, sample_dt, &sampled_points, &sample_error) ||
            sampled_points.size() < 6) {
            return false;
        }

        std::vector<Eigen::VectorXd> seq_hw;
        std::vector<double> seq_progress_m;
        std::vector<double> seq_time_s;
        seq_hw.reserve(sampled_points.size());
        seq_progress_m.reserve(sampled_points.size());
        seq_time_s.reserve(sampled_points.size());
        for (const auto& pt : sampled_points) {
            if (pt.q_model.v.size() != 6 || !pt.q_model.v.allFinite()) {
                continue;
            }
            Eigen::VectorXd q_hw;
            try {
                q_hw = arm_->ModelToHw(pt.q_model.v);
            } catch (...) {
                continue;
            }
            if (q_hw.size() != 6 || !q_hw.allFinite()) {
                continue;
            }
            if (!seq_hw.empty()) {
                const double step_inf = (q_hw - seq_hw.back()).cwiseAbs().maxCoeff();
                if (step_inf < 2e-4) {
                    continue;
                }
            }
            Eigen::VectorXd pose_hw;
            try {
                pose_hw = arm_->Where_Is_Tool(q_hw);
            } catch (...) {
                continue;
            }
            if (pose_hw.size() != 6 || !pose_hw.allFinite()) {
                continue;
            }
            const double s = std::clamp((pose_hw.head<3>() - p0).dot(dir), 0.0, req_dist);
            double ts = std::isfinite(pt.time_from_start_s) ? pt.time_from_start_s
                                                            : (seq_time_s.empty() ? 0.0
                                                                                  : (seq_time_s.back() + sample_dt));
            if (!seq_time_s.empty() && ts <= seq_time_s.back()) {
                ts = seq_time_s.back() + 1e-4;
            }
            seq_hw.push_back(q_hw);
            seq_progress_m.push_back(s);
            seq_time_s.push_back(ts);
        }
        if (seq_hw.size() < 6 || seq_progress_m.size() != seq_hw.size() ||
            seq_time_s.size() != seq_hw.size()) {
            return false;
        }
        seq_hw.front() = q_current;
        seq_progress_m.front() = 0.0;

        const int target_knots = std::clamp(
            static_cast<int>(std::lround(req_dist / 0.0025)) + 1,
            24,
            72);
        if (static_cast<int>(seq_hw.size()) > target_knots) {
            std::vector<Eigen::VectorXd> down_hw;
            std::vector<double> down_prog;
            std::vector<double> down_time;
            down_hw.reserve(target_knots);
            down_prog.reserve(target_knots);
            down_time.reserve(target_knots);
            down_hw.push_back(seq_hw.front());
            down_prog.push_back(seq_progress_m.front());
            down_time.push_back(seq_time_s.front());
            std::size_t last_idx = 0;
            const int interior = target_knots - 2;
            for (int k = 0; k < interior; ++k) {
                const double target_s =
                    req_dist * (static_cast<double>(k + 1) /
                                static_cast<double>(interior + 1));
                std::size_t i = std::min<std::size_t>(seq_progress_m.size() - 2, last_idx + 1);
                while (i + 1 < seq_progress_m.size() - 1 &&
                       seq_progress_m[i] < target_s) {
                    ++i;
                }
                std::size_t pick = i;
                if (i > last_idx + 1) {
                    const std::size_t prev = i - 1;
                    if (std::abs(seq_progress_m[prev] - target_s) <
                        std::abs(seq_progress_m[i] - target_s)) {
                        pick = prev;
                    }
                }
                pick = std::clamp<std::size_t>(pick, last_idx + 1, seq_progress_m.size() - 2);
                down_hw.push_back(seq_hw[pick]);
                down_prog.push_back(seq_progress_m[pick]);
                down_time.push_back(seq_time_s[pick]);
                last_idx = pick;
            }
            down_hw.push_back(seq_hw.back());
            down_prog.push_back(seq_progress_m.back());
            down_time.push_back(seq_time_s.back());
            seq_hw.swap(down_hw);
            seq_progress_m.swap(down_prog);
            seq_time_s.swap(down_time);
        }
        if (seq_hw.size() < 6 || seq_time_s.size() != seq_hw.size()) {
            return false;
        }

        std::vector<double> seg_ds;
        seg_ds.reserve(seq_progress_m.size() - 1);
        for (std::size_t i = 1; i < seq_progress_m.size(); ++i) {
            seg_ds.push_back(std::max(1e-6, seq_progress_m[i] - seq_progress_m[i - 1]));
        }
        if (seg_ds.empty()) {
            return false;
        }
        auto make_pref_dt_for_total = [&](double target_total_s, bool aggressive_profile) {
            std::vector<double> pref_dt;
            pref_dt.reserve(seg_ds.size());
            // Build preferred speed envelope. Keep legacy profile as default and
            // probe one aggressive profile for cases where legacy remains too wavy.
            const double ramp_frac = aggressive_profile
                                         ? std::clamp(0.08 + 0.02 * std::exp(-req_dist / 0.12),
                                                      0.06, 0.12)
                                         : std::clamp(0.10 + 0.03 * std::exp(-req_dist / 0.08),
                                                      0.08, 0.14);
            const double edge_speed_floor =
                aggressive_profile ? ((req_dist >= 0.08) ? 0.18 : 0.22) : 0.08;
            const double speed_gain_floor = aggressive_profile ? 0.12 : 0.08;
            std::vector<double> weights;
            weights.reserve(seg_ds.size());
            for (std::size_t i = 0; i < seg_ds.size(); ++i) {
                const double s_mid = 0.5 * (seq_progress_m[i] + seq_progress_m[i + 1]);
                const double u = std::clamp(s_mid / std::max(1e-6, req_dist), 0.0, 1.0);
                const double left = std::clamp(u / std::max(1e-6, ramp_frac), 0.0, 1.0);
                const double right = std::clamp((1.0 - u) / std::max(1e-6, ramp_frac), 0.0, 1.0);
                const double blend = std::min(left, right);
                const double speed_gain = edge_speed_floor + (1.0 - edge_speed_floor) * blend;
                weights.push_back(seg_ds[i] / std::max(speed_gain_floor, speed_gain));
            }
            double w_sum = std::accumulate(weights.begin(), weights.end(), 0.0);
            if (!(w_sum > 1e-9) || !(target_total_s > 1e-6)) {
                return pref_dt;
            }
            const double v_scale = w_sum / target_total_s;
            for (double w : weights) {
                pref_dt.push_back(std::clamp(w / std::max(1e-9, v_scale), 0.004, 0.120));
            }
            // Smooth preferred dt to avoid knot-to-knot jitter while preserving total time.
            for (int pass = 0; pass < 2; ++pass) {
                const double sum_before =
                    std::accumulate(pref_dt.begin(), pref_dt.end(), 0.0);
                std::vector<double> sm(pref_dt.size());
                for (std::size_t i = 0; i < pref_dt.size(); ++i) {
                    const double a = pref_dt[(i == 0) ? i : i - 1];
                    const double b = pref_dt[i];
                    const double c = pref_dt[(i + 1 < pref_dt.size()) ? i + 1 : i];
                    sm[i] = std::clamp(0.20 * a + 0.60 * b + 0.20 * c, 0.004, 0.120);
                }
                const double sum_after = std::accumulate(sm.begin(), sm.end(), 0.0);
                if (sum_before > 1e-6 && sum_after > 1e-9) {
                    const double renorm = sum_before / sum_after;
                    for (double& v : sm) {
                        v = std::clamp(v * renorm, 0.004, 0.120);
                    }
                }
                pref_dt.swap(sm);
            }
            return pref_dt;
        };

        Eigen::MatrixXd seq_hw_mat(6, static_cast<int>(seq_hw.size()));
        for (std::size_t i = 0; i < seq_hw.size(); ++i) {
            seq_hw_mat.col(static_cast<int>(i)) = seq_hw[i];
        }

        std::string backend = "ruckig";
        if (const char* v = std::getenv("HMI_CASE102_STRICT_CART_BACKEND")) {
            std::string s(v);
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            if (s == "ruckig" || s == "septic" || s == "quintic") {
                backend = s;
            }
        }
        const bool uniform_retime_extra_shaping =
            EnvBoolDefault("HMI_CASE102_UNIFORM_RETIME_EXTRA_SHAPING", false);
        std::vector<std::unique_ptr<LocalScopedEnvOverride>> env_overrides;
        env_overrides.emplace_back(
            std::make_unique<LocalScopedEnvOverride>("SIMDIAG_JOINT_TIME_BACKEND", backend.c_str()));
        env_overrides.emplace_back(
            std::make_unique<LocalScopedEnvOverride>("SIMDIAG_JOINT_TIME_BACKEND_RECOVERY_ENABLE", "0"));
        if (uniform_retime_extra_shaping) {
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_UNIFIED_SMOOTH_ENABLE", "1"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_UNIFIED_SMOOTH_VEL_ITERS", "3"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_UNIFIED_SMOOTH_ACC_ITERS", "5"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_UNIFIED_SMOOTH_JERK_ITERS", "5"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_RUCKIG_PREFERRED_SEED_BLEND", "0.82"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_RUCKIG_LOOKAHEAD_FLOOR_RATIO", "0.84"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_RUCKIG_GLOBAL_LOOKAHEAD_FLOOR_RATIO", "0.90"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_RUCKIG_STOP_FLOOR_RATIO", "0.74"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_RUCKIG_SPEED_FLOOR_TARGET_RATIO", "0.92"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_CART_CONTINUITY_STOP_FLOOR_RATIO", "0.42"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_CART_CONTINUITY_LOW_SCALE_WEIGHT", "6.50"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_RUCKIG_PATH_LOOKAHEAD_ENABLE", "1"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_RUCKIG_PATH_LOOKAHEAD_SPEED_FLOOR_RATIO", "0.66"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_RUCKIG_PATH_LOOKAHEAD_SPEED_CAP_RATIO", "0.94"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_RUCKIG_PATH_LOOKAHEAD_BLEND", "0.76"));
        }

        bool have_best_retry = false;
        double best_retry_score = std::numeric_limits<double>::infinity();
        RobotAppMotionFacade::PlanReport rep_retry;
        TimeParameterizationResult tr_retry;
        CartesianTranslationAudit audit_retry;
        const double base_total_s = std::max(0.05, tr_in.trajectory.total_time_s);
        for (int strategy = 0; strategy < 2; ++strategy) {
            const bool aggressive_profile = (strategy == 1);
            const std::vector<double> stretches = aggressive_profile
                                                      ? std::vector<double>{0.74, 0.82, 0.92, 1.00, 1.08}
                                                      : std::vector<double>{0.82, 0.92, 1.00};
            const double max_stretch = aggressive_profile ? 1.35 : 1.25;
            const double ripple_regress_w = aggressive_profile ? 4.00 : 2.00;
            const double cv_regress_w = aggressive_profile ? 2.00 : 1.00;
            for (double stretch : stretches) {
                const double target_total_s = std::clamp(stretch * base_total_s,
                                                         0.80 * base_total_s,
                                                         max_stretch * base_total_s);
                std::vector<double> pref_try =
                    make_pref_dt_for_total(target_total_s, aggressive_profile);
                if (pref_try.size() + 1 != seq_hw.size()) {
                    continue;
                }
                RobotAppMotionFacade::PlanReport rep_try;
                TimeParameterizationResult tr_try;
                const bool ok_try =
                    arm_->SelfTest_MoveJSequence(
                        seq_hw_mat, nullptr, &rep_try, &tr_try, &pref_try);
                PrintPlanReport(std::string(tag) + "_uniform_progress_retime", rep_try);
                if (!ok_try || !tr_try.ok) {
                    continue;
                }
                const double total_try_s =
                    (std::isfinite(tr_try.report.total_time_s) && tr_try.report.total_time_s > 0.0)
                        ? tr_try.report.total_time_s
                        : tr_try.trajectory.total_time_s;
                if (!(total_try_s > 0.0) ||
                    total_try_s > std::max(240.0, 8.0 * tr_in.trajectory.total_time_s)) {
                    continue;
                }
                CartesianTranslationAudit audit_try;
                if (!audit_translation_cartesian_time_result(
                        tr_try, pose_start, pose_target, &audit_try) ||
                    !audit_try.valid) {
                    continue;
                }
                const double line_cap =
                    std::max(cfg_.cart_line_dev_limit_m,
                             audit_in.max_line_dev_m * 1.50 + 2.0e-5);
                const double offaxis_cap =
                    std::max(cfg_.cart_end_offaxis_limit_m,
                             audit_in.end_offaxis_m * 1.50 + 2.0e-5);
                const double end_err_cap =
                    std::max(cfg_.cart_end_err_limit_m,
                             audit_in.end_err_m * 1.50 + 5.0e-5);
                const bool geometry_ok =
                    audit_try.max_line_dev_m <= line_cap &&
                    audit_try.end_offaxis_m <= offaxis_cap &&
                    audit_try.end_err_m <= end_err_cap;
                if (!geometry_ok) {
                    continue;
                }
                if (strict_protocol_mode && out->translation_only_request) {
                    const double path_ratio_guard = 1.03;
                    const double offaxis_v_guard =
                        std::max(0.006, 1.20 * cfg_.cart_offaxis_v_p95_limit_m_s);
                    if (std::isfinite(audit_try.path_ratio) &&
                        audit_try.path_ratio > path_ratio_guard) {
                        continue;
                    }
                    if (std::isfinite(audit_try.offaxis_v_p95_m_s) &&
                        audit_try.offaxis_v_p95_m_s > offaxis_v_guard) {
                        continue;
                    }
                }
                const double shape_score =
                    cart_shape_score(audit_try) +
                    0.08 * std::max(0.0, total_try_s / std::max(1e-6, tr_in.trajectory.total_time_s) - 1.0) +
                    ripple_regress_w * std::max(0.0, audit_try.speed_ripple_mid - audit_in.speed_ripple_mid) +
                    cv_regress_w * std::max(0.0, audit_try.speed_cv_mid - audit_in.speed_cv_mid) +
                    (aggressive_profile ? 0.01 : 0.0);
                if (!have_best_retry || shape_score < best_retry_score) {
                    have_best_retry = true;
                    best_retry_score = shape_score;
                    rep_retry = rep_try;
                    tr_retry = std::move(tr_try);
                    audit_retry = audit_try;
                }
            }
        }
        if (!have_best_retry) {
            return false;
        }
        const bool cv_improved =
            std::isfinite(audit_in.speed_cv_mid) &&
            std::isfinite(audit_retry.speed_cv_mid) &&
            (audit_retry.speed_cv_mid <= 0.90 * audit_in.speed_cv_mid);
        const bool steady_improved =
            (audit_in.req_dist_m >= 0.06) &&
            std::isfinite(audit_retry.speed_steady_ratio_mid) &&
            (audit_retry.speed_steady_ratio_mid >= steady_ratio_req) &&
            (!std::isfinite(audit_in.speed_steady_ratio_mid) ||
             audit_retry.speed_steady_ratio_mid >
                 (audit_in.speed_steady_ratio_mid + 0.005));
        const bool ripple_improved =
            std::isfinite(audit_retry.speed_ripple_mid) &&
            ((audit_retry.speed_ripple_mid <= cfg_.cart_speed_ripple_mid_max &&
              (audit_retry.speed_steady_ratio_mid >= steady_ratio_req ||
               audit_in.req_dist_m < 0.06)) ||
             (audit_retry.speed_ripple_mid <= 0.95 * audit_in.speed_ripple_mid));
        const bool ripple_not_worse =
            (!std::isfinite(audit_in.speed_ripple_mid) ||
             !std::isfinite(audit_retry.speed_ripple_mid) ||
             audit_retry.speed_ripple_mid <= (audit_in.speed_ripple_mid + 0.01));
        const bool score_improved =
            cart_shape_score(audit_retry) <= 0.95 * cart_shape_score(audit_in);
        const bool jerk_not_regressed =
            (!std::isfinite(audit_in.jerk_p95_m_s3) ||
             !std::isfinite(audit_retry.jerk_p95_m_s3) ||
             audit_retry.jerk_p95_m_s3 <=
                 std::max(audit_in.jerk_p95_m_s3 * 1.08 + 1.0,
                          cfg_.cart_jerk_p95_limit_m_s3 * 1.05));
        const bool jerk_jump_not_regressed =
            (!std::isfinite(audit_in.jerk_jump_p95_m_s3) ||
             !std::isfinite(audit_retry.jerk_jump_p95_m_s3) ||
             audit_retry.jerk_jump_p95_m_s3 <=
                 std::max(audit_in.jerk_jump_p95_m_s3 * 1.10 + 4.0,
                          cfg_.cart_jerk_jump_p95_limit_m_s3 * 1.05));
        const bool path_ratio_not_regressed =
            (!std::isfinite(audit_in.path_ratio) ||
             !std::isfinite(audit_retry.path_ratio) ||
             audit_retry.path_ratio <=
                 std::max(1.03, audit_in.path_ratio + 0.02));
        const bool endpoint_not_regressed =
            (!std::isfinite(audit_in.end_err_m) ||
             !std::isfinite(audit_retry.end_err_m) ||
             audit_retry.end_err_m <=
                 std::max(cfg_.cart_end_err_limit_m,
                          audit_in.end_err_m * 1.20 + 5.0e-5));
        const bool offaxis_v_not_regressed =
            (!std::isfinite(audit_in.offaxis_v_p95_m_s) ||
             !std::isfinite(audit_retry.offaxis_v_p95_m_s) ||
             audit_retry.offaxis_v_p95_m_s <=
                 std::max(1.20 * cfg_.cart_offaxis_v_p95_limit_m_s,
                          audit_in.offaxis_v_p95_m_s + 0.002));
        if (!(cv_improved || steady_improved || ripple_improved || score_improved) ||
            !ripple_not_worse ||
            !jerk_not_regressed ||
            !jerk_jump_not_regressed ||
            !endpoint_not_regressed ||
            !path_ratio_not_regressed ||
            !offaxis_v_not_regressed) {
            return false;
        }

        std::cout << "[planner:reach_priority] info " << tag
                  << ": uniform_progress_retime_promoted"
                  << " scale=" << scale
                  << " cv_mid " << audit_in.speed_cv_mid << "->" << audit_retry.speed_cv_mid
                  << " ripple_mid " << audit_in.speed_ripple_mid << "->" << audit_retry.speed_ripple_mid
                  << " steady_ratio " << audit_in.speed_steady_ratio_mid << "->"
                  << audit_retry.speed_steady_ratio_mid
                  << " steady_req=" << steady_ratio_req
                  << " total_s " << tr_in.trajectory.total_time_s << "->" << tr_retry.trajectory.total_time_s
                  << "\n";
        *rep_out = rep_retry;
        *tr_out = tr_retry;
        return true;
    };

    auto report_within_policy = [&](const char* tag,
                                    const RobotAppMotionFacade::PlanReport& rep,
                                    double scale) {
        if (!hmi_stable_policy) {
            return true;
        }
        bool ok = true;
        if (case102_translation_deterministic) {
            double effective_min_sigma_hard = cfg_.min_sigma_hard;
            double effective_min_sigma_soft = cfg_.min_sigma;
            const bool approach_fallback_used =
                (rep.reason.find("ok_via_approach_pose") != std::string::npos);
            const bool near_singular_translation_mode =
                near_wrist_sigma_zone && case102_translation_deterministic &&
                out->translation_only_request;
            if (near_wrist_sigma_zone) {
                effective_min_sigma_hard =
                    std::min(effective_min_sigma_hard, cfg_.singular_min_sigma_hard);
                effective_min_sigma_soft =
                    std::min(effective_min_sigma_soft, cfg_.singular_min_sigma_soft);
            }
            if (near_singular_translation_mode) {
                constexpr double kNearSingularHardCap = 5e-4;
                constexpr double kNearSingularSoftCap = 6e-3;
                effective_min_sigma_hard =
                    std::min(effective_min_sigma_hard, kNearSingularHardCap);
                effective_min_sigma_soft =
                    std::min(effective_min_sigma_soft, kNearSingularSoftCap);
            }
            if (strict_translation_mode && near_wrist_singularity && xy_translation) {
                effective_min_sigma_hard =
                    std::min(effective_min_sigma_hard, cfg_.strict_near_singular_xy_min_sigma_hard);
                effective_min_sigma_soft =
                    std::min(effective_min_sigma_soft, cfg_.strict_near_singular_xy_min_sigma_soft);
            }
            const bool relax_sigma_hard_near_singular =
                strict_translation_mode && near_singular_translation_mode &&
                !runtime_guard_stressed;
            const bool relax_sigma_hard_approach =
                strict_translation_mode && out->translation_only_request && approach_fallback_used;
            const double relaxed_hard_floor_by_approach =
                std::max(cfg_.singular_min_sigma_hard,
                         std::clamp(cfg_.approach_sigma_hard_relax_ratio, 0.10, 1.00) *
                             effective_min_sigma_hard);
            if (std::isfinite(rep.min_sigma) && rep.min_sigma < effective_min_sigma_hard) {
                if (relax_sigma_hard_near_singular) {
                    std::cout << "[planner:reach_priority] warn " << tag
                              << ": hard_sigma_relaxed_near_singular"
                              << " min_sigma=" << rep.min_sigma
                              << " hard_floor=" << effective_min_sigma_hard
                              << " scale=" << scale << "\n";
                } else if (relax_sigma_hard_approach &&
                           rep.min_sigma >= relaxed_hard_floor_by_approach) {
                    std::cout << "[planner:reach_priority] warn " << tag
                              << ": hard_sigma_relaxed_approach"
                              << " min_sigma=" << rep.min_sigma
                              << " hard_floor=" << effective_min_sigma_hard
                              << " relaxed_floor=" << relaxed_hard_floor_by_approach
                              << " scale=" << scale << "\n";
                } else {
                    std::cout << "[planner:reach_priority] reject " << tag
                              << " quality: min_sigma=" << rep.min_sigma
                              << " < hard " << effective_min_sigma_hard
                              << " scale=" << scale << "\n";
                    ok = false;
                }
            }
            const double trans_v_cap = cfg_.trans_max_v_ratio;
            const double trans_a_cap = cfg_.trans_max_a_ratio;
            const double trans_j_cap = cfg_.trans_max_j_ratio;
            if (std::isfinite(rep.max_v_ratio) && rep.max_v_ratio > trans_v_cap) {
                std::cout << "[planner:reach_priority] reject " << tag
                          << " quality: max_v_ratio=" << rep.max_v_ratio
                          << " > trans_cap " << trans_v_cap
                          << " scale=" << scale << "\n";
                ok = false;
            }
            if (std::isfinite(rep.max_a_ratio) && rep.max_a_ratio > trans_a_cap) {
                std::cout << "[planner:reach_priority] reject " << tag
                          << " quality: max_a_ratio=" << rep.max_a_ratio
                          << " > trans_cap " << trans_a_cap
                          << " scale=" << scale << "\n";
                ok = false;
            }
            if (std::isfinite(rep.max_j_ratio) && rep.max_j_ratio > trans_j_cap) {
                std::cout << "[planner:reach_priority] reject " << tag
                          << " quality: max_j_ratio=" << rep.max_j_ratio
                          << " > trans_cap " << trans_j_cap
                          << " scale=" << scale << "\n";
                ok = false;
            }
            const bool enforce_strict_soft_sigma =
                strict_translation_mode && out->translation_only_request &&
                !near_wrist_sigma_zone && !approach_fallback_used;
            if (std::isfinite(rep.min_sigma) && rep.min_sigma < effective_min_sigma_soft) {
                const bool low_dynamic_ok =
                    (!std::isfinite(rep.max_v_ratio) || rep.max_v_ratio <= cfg_.low_sigma_max_v_ratio) &&
                    (!std::isfinite(rep.max_a_ratio) || rep.max_a_ratio <= cfg_.low_sigma_max_a_ratio) &&
                    (!std::isfinite(rep.max_j_ratio) || rep.max_j_ratio <= cfg_.low_sigma_max_j_ratio);
                const bool adaptive_ok = (!x_dominant_translation) &&
                                         (!std::isfinite(rep.max_v_ratio) ||
                                          rep.max_v_ratio <= cfg_.adaptive_max_v_ratio) &&
                                         (!std::isfinite(rep.max_a_ratio) ||
                                          rep.max_a_ratio <= cfg_.adaptive_max_a_ratio) &&
                                         (!std::isfinite(rep.max_j_ratio) ||
                                          rep.max_j_ratio <= cfg_.adaptive_max_j_ratio);
                if (enforce_strict_soft_sigma || (!low_dynamic_ok && !adaptive_ok)) {
                    std::cout << "[planner:reach_priority] reject " << tag
                              << " quality: min_sigma=" << rep.min_sigma
                              << " < soft " << cfg_.min_sigma
                              << " and dynamic ratios exceed low-sigma limits"
                              << " scale=" << scale << "\n";
                    ok = false;
                } else {
                    std::cout << "[planner:reach_priority] warn " << tag
                              << ": low_sigma=" << rep.min_sigma
                              << " accepted under low dynamic ratios"
                              << " scale=" << scale << "\n";
                }
            }
        }
        const double global_v_cap = cfg_.max_v_ratio;
        const double global_a_cap = cfg_.max_a_ratio;
        const double global_j_cap = cfg_.max_j_ratio;
        if (std::isfinite(rep.max_v_ratio) && rep.max_v_ratio > global_v_cap) {
            std::cout << "[planner:reach_priority] reject " << tag
                      << " quality: max_v_ratio=" << rep.max_v_ratio
                      << " > " << global_v_cap
                      << " scale=" << scale << "\n";
            ok = false;
        }
        if (std::isfinite(rep.max_a_ratio) && rep.max_a_ratio > global_a_cap) {
            std::cout << "[planner:reach_priority] reject " << tag
                      << " quality: max_a_ratio=" << rep.max_a_ratio
                      << " > " << global_a_cap
                      << " scale=" << scale << "\n";
            ok = false;
        }
        if (std::isfinite(rep.max_j_ratio) && rep.max_j_ratio > global_j_cap) {
            std::cout << "[planner:reach_priority] reject " << tag
                      << " quality: max_j_ratio=" << rep.max_j_ratio
                      << " > " << global_j_cap
                      << " scale=" << scale << "\n";
            ok = false;
        }
        return ok;
    };

    auto approach_fallback_quality_bad = [&](const char* tag,
                                             const RobotAppMotionFacade::PlanReport& rep,
                                             bool approach_fallback_used,
                                             double scale) {
        if (!approach_fallback_used || !out->translation_only_request) {
            return false;
        }
        // If the RT guard is already stressed, avoid accepting approach-fallback paths:
        // these paths are usually more sensitive to tracking lag and can amplify clamp distortion.
        if (runtime_guard_stressed) {
            std::cout << "[planner:reach_priority] reject " << tag
                      << " quality: approach_fallback_runtime_guard_stressed"
                      << " scale=" << scale << "\n";
            return true;
        }
        // In non-singular translation, keep approach-fallback acceptance conservative.
        // This avoids low-conditioning trajectories that look valid in plan but vibrate on hardware.
        if (!near_wrist_singularity && multi_axis_translation) {
            std::cout << "[planner:reach_priority] reject " << tag
                      << " quality: approach_fallback_multi_axis_translation"
                      << " scale=" << scale << "\n";
            return true;
        }
        if (!near_wrist_singularity) {
            const double sigma_floor =
                xy_translation ? std::max(cfg_.min_sigma_hard, 0.008)
                               : std::max(cfg_.min_sigma_hard * 0.90, 0.006);
            if (std::isfinite(rep.min_sigma) && rep.min_sigma < sigma_floor) {
                std::cout << "[planner:reach_priority] reject " << tag
                          << " quality: approach_fallback_low_sigma min_sigma="
                          << rep.min_sigma << " < " << sigma_floor
                          << " scale=" << scale << "\n";
                return true;
            }
        }
        return false;
    };

    auto try_retime_sparse_approach = [&](const char* tag,
                                          const RobotAppMotionFacade::PlanReport& rep_in,
                                          const TimeParameterizationResult& tr_in,
                                          const Eigen::VectorXd& q_start_hw,
                                          const Eigen::VectorXd& pose_start,
                                          const Eigen::VectorXd& pose_target,
                                          double scale,
                                          RobotAppMotionFacade::PlanReport* rep_out,
                                          TimeParameterizationResult* tr_out) {
        if (!rep_out || !tr_out) {
            return false;
        }
        if (!enable_sparse_global_retime) {
            return false;
        }
        if (!out->translation_only_request) {
            return false;
        }
        if (rep_in.reason.find("ok_via_approach_pose") == std::string::npos) {
            return false;
        }
        if (!tr_in.ok || tr_in.trajectory.points.size() < 2 || tr_in.trajectory.total_time_s <= 0.0) {
            return false;
        }
        const bool sparse_fallback =
            (static_cast<int>(tr_in.trajectory.points.size()) < 5 || rep_in.N < 5);
        if (!sparse_fallback) {
            return false;
        }

        constexpr double kMinSampleDt = 0.004;
        constexpr double kMaxSampleDt = 0.012;
        // Sparse-approach rescue should preserve Cartesian geometry first.
        // Use denser sampling so subsequent time-retime does not bow the line.
        const double sample_dt =
            std::clamp(tr_in.trajectory.total_time_s / 80.0, kMinSampleDt, kMaxSampleDt);
        std::vector<TimedJointTrajectoryPoint> sampled_points;
        std::string sample_error;
        if (!arm_->SampleTrajectory(tr_in.trajectory, sample_dt, &sampled_points, &sample_error) ||
            sampled_points.size() < 4) {
            std::cout << "[planner:reach_priority] warn " << tag
                      << ": sparse_approach_retime_skip sample_failed reason="
                      << (sample_error.empty() ? "unknown" : sample_error)
                      << " n=" << sampled_points.size() << "\n";
            return false;
        }

        std::vector<Eigen::VectorXd> seq_hw;
        std::vector<double> seq_pref_dt_s;
        seq_hw.reserve(sampled_points.size());
        seq_pref_dt_s.reserve(sampled_points.size() > 1 ? sampled_points.size() - 1 : 0);
        double prev_t = 0.0;
        bool have_prev = false;
        for (const auto& pt : sampled_points) {
            if (pt.q_model.v.size() != 6 || !pt.q_model.v.allFinite()) {
                continue;
            }
            Eigen::VectorXd q_hw_pt;
            try {
                q_hw_pt = arm_->ModelToHw(pt.q_model.v);
            } catch (...) {
                continue;
            }
            if (q_hw_pt.size() != 6 || !q_hw_pt.allFinite()) {
                continue;
            }
            double step_inf = std::numeric_limits<double>::infinity();
            if (!seq_hw.empty()) {
                step_inf = (q_hw_pt - seq_hw.back()).cwiseAbs().maxCoeff();
            }
            constexpr double kMinKnotStepRad = 5e-5;
            if (seq_hw.empty() || step_inf > kMinKnotStepRad) {
                seq_hw.push_back(q_hw_pt);
                if (seq_hw.size() >= 2) {
                    double dt_hint = 0.0;
                    if (have_prev && std::isfinite(pt.time_from_start_s) && std::isfinite(prev_t)) {
                        dt_hint = pt.time_from_start_s - prev_t;
                    }
                    if (!(dt_hint > 1e-6)) {
                        dt_hint = sample_dt;
                    }
                    seq_pref_dt_s.push_back(dt_hint);
                }
            }
            prev_t = pt.time_from_start_s;
            have_prev = std::isfinite(prev_t);
        }
        // Preserve exact trajectory endpoints after sparse filtering so retime
        // does not drift endpoint closure on tight translation audits.
        auto try_model_to_hw = [&](const Eigen::VectorXd& q_model,
                                   Eigen::VectorXd* q_hw_out) -> bool {
            if (q_hw_out == nullptr) {
                return false;
            }
            if (q_model.size() != 6 || !q_model.allFinite()) {
                return false;
            }
            try {
                *q_hw_out = arm_->ModelToHw(q_model);
            } catch (...) {
                return false;
            }
            return q_hw_out->size() == 6 && q_hw_out->allFinite();
        };
        if (!seq_hw.empty() && !sampled_points.empty()) {
            Eigen::VectorXd q_hw_start_expected;
            if (try_model_to_hw(sampled_points.front().q_model.v, &q_hw_start_expected)) {
                seq_hw.front() = q_hw_start_expected;
            }
            Eigen::VectorXd q_hw_end_expected;
            if (try_model_to_hw(sampled_points.back().q_model.v, &q_hw_end_expected)) {
                seq_hw.back() = q_hw_end_expected;
            }
        }
        if (seq_hw.size() < 4) {
            return false;
        }

        // Optional collinear-knot merge for sparse fallback sequences. Keep disabled
        // by default: excessive merge can over-flatten profile shape and raise speed CV.
        const bool enable_sparse_collinear_merge = [&]() {
            const char* raw = std::getenv("HMI_CASE102_SPARSE_COLLINEAR_MERGE");
            if (raw == nullptr || raw[0] == '\0') {
                return false;
            }
            const char c = static_cast<char>(std::tolower(raw[0]));
            return !(c == '0' || c == 'f' || c == 'n');
        }();
        if (enable_sparse_collinear_merge && seq_hw.size() >= 6) {
            const bool have_pref_dt = (seq_pref_dt_s.size() + 1 == seq_hw.size());
            constexpr double kMergeInfErrRad = 1.2e-3;
            constexpr double kMergeL2ErrRad = 2.5e-3;
            constexpr double kMergeStepRadMax = 0.10;
            bool changed = true;
            while (changed && seq_hw.size() >= 6) {
                changed = false;
                for (std::size_t i = 1; i + 1 < seq_hw.size(); ++i) {
                    const Eigen::VectorXd& q_prev = seq_hw[i - 1];
                    const Eigen::VectorXd& q_curr = seq_hw[i];
                    const Eigen::VectorXd& q_next = seq_hw[i + 1];
                    if (q_prev.size() != 6 || q_curr.size() != 6 || q_next.size() != 6) {
                        continue;
                    }
                    const Eigen::VectorXd d = q_next - q_prev;
                    const double denom = d.squaredNorm();
                    if (!(denom > 1e-12)) {
                        continue;
                    }
                    const double alpha =
                        std::clamp((q_curr - q_prev).dot(d) / denom, 0.0, 1.0);
                    const Eigen::VectorXd q_lin = q_prev + alpha * d;
                    const Eigen::VectorXd e = q_curr - q_lin;
                    const double step_prev = (q_curr - q_prev).norm();
                    const double step_next = (q_next - q_curr).norm();
                    if (step_prev > kMergeStepRadMax || step_next > kMergeStepRadMax) {
                        continue;
                    }
                    if (e.lpNorm<Eigen::Infinity>() > kMergeInfErrRad ||
                        e.norm() > kMergeL2ErrRad) {
                        continue;
                    }
                    if (have_pref_dt && i < seq_pref_dt_s.size()) {
                        seq_pref_dt_s[i - 1] += seq_pref_dt_s[i];
                        seq_pref_dt_s.erase(seq_pref_dt_s.begin() +
                                            static_cast<std::ptrdiff_t>(i));
                    }
                    seq_hw.erase(seq_hw.begin() + static_cast<std::ptrdiff_t>(i));
                    changed = true;
                    break;
                }
            }
        }
        if (seq_hw.size() < 4) {
            return false;
        }

        const int kMaxRetimeKnots = std::clamp(
            static_cast<int>(std::lround(tr_in.trajectory.total_time_s / 0.020)) + 2,
            24,
            64);
        if (static_cast<int>(seq_hw.size()) > kMaxRetimeKnots) {
            std::vector<Eigen::VectorXd> down;
            std::vector<double> down_dt;
            down.reserve(kMaxRetimeKnots);
            down_dt.reserve(kMaxRetimeKnots - 1);
            std::vector<int> keep_idx;
            keep_idx.reserve(kMaxRetimeKnots);
            keep_idx.push_back(0);
            const int src_n = static_cast<int>(seq_hw.size());
            const int interior = kMaxRetimeKnots - 2;
            for (int k = 0; k < interior; ++k) {
                const double alpha =
                    static_cast<double>(k + 1) / static_cast<double>(interior + 1);
                int idx = static_cast<int>(
                    std::round(alpha * static_cast<double>(src_n - 1)));
                idx = std::clamp(idx, 1, src_n - 2);
                keep_idx.push_back(idx);
            }
            keep_idx.push_back(src_n - 1);
            std::sort(keep_idx.begin(), keep_idx.end());
            keep_idx.erase(std::unique(keep_idx.begin(), keep_idx.end()), keep_idx.end());
            for (int idx : keep_idx) {
                down.push_back(seq_hw[static_cast<std::size_t>(idx)]);
            }
            if (seq_pref_dt_s.size() + 1 == seq_hw.size() && keep_idx.size() >= 2) {
                for (std::size_t i = 1; i < keep_idx.size(); ++i) {
                    const int prev_idx = keep_idx[i - 1];
                    const int curr_idx = keep_idx[i];
                    double dt_sum = 0.0;
                    for (int j = prev_idx; j < curr_idx; ++j) {
                        dt_sum += seq_pref_dt_s[static_cast<std::size_t>(j)];
                    }
                    if (!(dt_sum > 1e-6)) {
                        dt_sum = sample_dt * static_cast<double>(std::max(1, curr_idx - prev_idx));
                    }
                    down_dt.push_back(dt_sum);
                }
            }
            seq_hw.swap(down);
            if (!down_dt.empty()) {
                seq_pref_dt_s.swap(down_dt);
            } else {
                seq_pref_dt_s.clear();
            }
        }

        Eigen::MatrixXd seq_hw_mat(6, static_cast<int>(seq_hw.size()));
        for (std::size_t i = 0; i < seq_hw.size(); ++i) {
            seq_hw_mat.col(static_cast<int>(i)) = seq_hw[i];
        }

        // Sparse-approach retime backend is independent from strict cart backend.
        // Default septic (C3) for sparse-path rescue; opt-in override via dedicated env.
        std::string seq_backend = "septic";
        if (const char* v = std::getenv("HMI_CASE102_SPARSE_RETIME_BACKEND")) {
            std::string s(v);
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            if (s == "ruckig" || s == "septic" || s == "quintic") {
                seq_backend = s;
            }
        }
        const bool sparse_retime_extra_shaping =
            EnvBoolDefault("HMI_CASE102_SPARSE_RETIME_EXTRA_SHAPING", false);
        std::vector<std::unique_ptr<LocalScopedEnvOverride>> env_overrides;
        env_overrides.emplace_back(
            std::make_unique<LocalScopedEnvOverride>("SIMDIAG_JOINT_TIME_BACKEND", seq_backend.c_str()));
        env_overrides.emplace_back(
            std::make_unique<LocalScopedEnvOverride>("SIMDIAG_JOINT_TIME_BACKEND_RECOVERY_ENABLE", "0"));
        if (sparse_retime_extra_shaping) {
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_UNIFIED_SMOOTH_ENABLE", "1"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_UNIFIED_SMOOTH_VEL_ITERS", "4"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_UNIFIED_SMOOTH_ACC_ITERS", "6"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_UNIFIED_SMOOTH_JERK_ITERS", "6"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_UNIFIED_SMOOTH_VEL_SMOOTH_W", "0.35"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_UNIFIED_SMOOTH_ACC_SMOOTH_W", "0.50"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_UNIFIED_SMOOTH_JERK_SMOOTH_W", "0.70"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_UNIFIED_SMOOTH_MONO_FLOOR", "0.42"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_UNIFIED_SMOOTH_MONO_CAP", "1.08"));
        }
        if (seq_backend == "ruckig") {
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_JOINT_RUCKIG_KNOT_VELOCITY", "1"));
            env_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_JOINT_RUCKIG_KNOT_MAX_SCALE", "0.22"));
        }
        RobotAppMotionFacade::PlanReport rep_seq;
        TimeParameterizationResult tr_seq;
        const std::vector<double>* pref_ptr =
            (seq_pref_dt_s.size() + 1 == seq_hw.size()) ? &seq_pref_dt_s : nullptr;
        const bool seq_ok =
            arm_->SelfTest_MoveJSequence(seq_hw_mat, nullptr, &rep_seq, &tr_seq, pref_ptr);
        PrintPlanReport(std::string(tag) + "_sparse_global_retime", rep_seq);
        if (!seq_ok || !tr_seq.ok) {
            return false;
        }

        CartesianTranslationAudit audit_in;
        CartesianTranslationAudit audit_seq;
        const bool audit_in_ok =
            audit_translation_cartesian_time_result(tr_in, pose_start, pose_target, &audit_in) &&
            audit_in.valid;
        const bool audit_seq_ok =
            audit_translation_cartesian_time_result(tr_seq, pose_start, pose_target, &audit_seq) &&
            audit_seq.valid;
        if (!audit_in_ok || !audit_seq_ok) {
            std::cout << "[planner:reach_priority] reject " << tag
                      << " sparse_global_retime quality: cart_audit_unavailable"
                      << " audit_in_ok=" << (audit_in_ok ? 1 : 0)
                      << " audit_seq_ok=" << (audit_seq_ok ? 1 : 0) << "\n";
            return false;
        }

        const double old_total_s =
            (std::isfinite(tr_in.report.total_time_s) && tr_in.report.total_time_s > 0.0)
                ? tr_in.report.total_time_s
                : tr_in.trajectory.total_time_s;
        const double new_total_s =
            (std::isfinite(tr_seq.report.total_time_s) && tr_seq.report.total_time_s > 0.0)
                ? tr_seq.report.total_time_s
                : tr_seq.trajectory.total_time_s;
        const double retime_total_soft_cap_s =
            std::max(std::max(old_total_s * 2.4, old_total_s + 1.2), max_plan_total_s);
        const double retime_total_hard_cap_s =
            std::max(retime_total_soft_cap_s, max_plan_total_s * 1.2);
        if (!(new_total_s > 0.0) || new_total_s > retime_total_hard_cap_s) {
            std::cout << "[planner:reach_priority] reject " << tag
                      << " sparse_global_retime quality: excessive_total_time"
                      << " old_total_s=" << old_total_s
                      << " new_total_s=" << new_total_s
                      << " cap_s=" << retime_total_hard_cap_s << "\n";
            return false;
        }
        if (new_total_s > retime_total_soft_cap_s) {
            std::cout << "[planner:reach_priority] warn " << tag
                      << ": sparse_global_retime long_total_time"
                      << " old_total_s=" << old_total_s
                      << " new_total_s=" << new_total_s
                      << " soft_cap_s=" << retime_total_soft_cap_s
                      << " hard_cap_s=" << retime_total_hard_cap_s << "\n";
        }

        // If sparse retime still shows high stop-go variation, stretch preferred
        // segment durations and re-solve once/twice to reduce CV/jerk without
        // changing geometric knots.
        auto extract_pref_from_result = [&](const TimeParameterizationResult& tr_src) {
            std::vector<double> pref;
            if (tr_src.trajectory.points.size() < 2) {
                return pref;
            }
            pref.reserve(tr_src.trajectory.points.size() - 1);
            for (std::size_t i = 1; i < tr_src.trajectory.points.size(); ++i) {
                const double dt =
                    tr_src.trajectory.points[i].time_from_start_s -
                    tr_src.trajectory.points[i - 1].time_from_start_s;
                pref.push_back(std::max(1e-4, dt));
            }
            return pref;
        };

        std::vector<double> smooth_pref_dt =
            (seq_pref_dt_s.size() + 1 == seq_hw.size()) ? seq_pref_dt_s
                                                        : extract_pref_from_result(tr_seq);
        double best_shape_score = cart_shape_score(audit_seq);
        for (int smooth_iter = 0; smooth_iter < 4; ++smooth_iter) {
            if (!(smooth_pref_dt.size() + 1 == seq_hw.size())) {
                break;
            }
            const double cv_limit = std::max(1e-3, cfg_.cart_speed_cv_mid_max);
            const double ripple_limit = std::max(1e-4, cfg_.cart_speed_ripple_mid_max);
            const double jerk_limit = std::max(1.0, cfg_.cart_jerk_p95_limit_m_s3);
            const double jerk_jump_limit = std::max(1.0, cfg_.cart_jerk_jump_p95_limit_m_s3);
            const bool cv_high =
                std::isfinite(audit_seq.speed_cv_mid) &&
                (audit_seq.speed_cv_mid > cv_limit * 1.01);
            const bool ripple_high =
                std::isfinite(audit_seq.speed_ripple_mid) &&
                std::isfinite(audit_seq.speed_steady_ratio_mid) &&
                (audit_seq.speed_steady_ratio_mid >=
                 required_steady_ratio_mid(audit_seq.req_dist_m)) &&
                (audit_seq.speed_ripple_mid > ripple_limit * 1.01);
            const bool jerk_high =
                std::isfinite(audit_seq.jerk_p95_m_s3) &&
                (audit_seq.jerk_p95_m_s3 > std::max(8.0, 0.45 * jerk_limit));
            const bool jerk_jump_high =
                std::isfinite(audit_seq.jerk_jump_p95_m_s3) &&
                (audit_seq.jerk_jump_p95_m_s3 > std::max(16.0, 0.45 * jerk_jump_limit));
            if (!cv_high && !ripple_high && !jerk_high && !jerk_jump_high) {
                break;
            }
            const double cv_ratio =
                cv_high ? (audit_seq.speed_cv_mid / cv_limit) : 1.0;
            const double ripple_ratio =
                ripple_high ? (audit_seq.speed_ripple_mid / ripple_limit) : 1.0;
            const double jerk_ratio =
                jerk_high ? std::sqrt(audit_seq.jerk_p95_m_s3 / std::max(8.0, 0.45 * jerk_limit)) : 1.0;
            const double jerk_jump_ratio =
                jerk_jump_high ? std::sqrt(audit_seq.jerk_jump_p95_m_s3 /
                                           std::max(16.0, 0.45 * jerk_jump_limit))
                               : 1.0;
            const double stretch =
                std::clamp(1.02 * std::max({cv_ratio, ripple_ratio, jerk_ratio, jerk_jump_ratio}),
                           1.04,
                           1.80);
            for (double& dt_hint : smooth_pref_dt) {
                dt_hint = std::max(1e-4, dt_hint * stretch);
            }

            RobotAppMotionFacade::PlanReport rep_smooth_retry;
            TimeParameterizationResult tr_smooth_retry;
            const bool smooth_retry_ok =
                arm_->SelfTest_MoveJSequence(
                    seq_hw_mat, nullptr, &rep_smooth_retry, &tr_smooth_retry, &smooth_pref_dt);
            PrintPlanReport(std::string(tag) + "_sparse_global_retime_smooth_retry",
                            rep_smooth_retry);
            if (!smooth_retry_ok || !tr_smooth_retry.ok) {
                break;
            }
            const double retry_total_s =
                (std::isfinite(tr_smooth_retry.report.total_time_s) &&
                 tr_smooth_retry.report.total_time_s > 0.0)
                    ? tr_smooth_retry.report.total_time_s
                    : tr_smooth_retry.trajectory.total_time_s;
            if (!(retry_total_s > 0.0) || retry_total_s > retime_total_hard_cap_s) {
                break;
            }
            CartesianTranslationAudit audit_retry;
            if (!audit_translation_cartesian_time_result(
                    tr_smooth_retry, pose_start, pose_target, &audit_retry) ||
                !audit_retry.valid) {
                break;
            }
            const bool geometry_ok =
                (audit_retry.max_line_dev_m <= std::max(cfg_.cart_line_dev_limit_m, 2.0e-3)) &&
                (audit_retry.end_offaxis_m <= std::max(cfg_.cart_end_offaxis_limit_m, 2.0e-3)) &&
                (audit_retry.end_err_m <= std::max(cfg_.cart_end_err_limit_m, 5.0e-4));
            if (!geometry_ok) {
                break;
            }
            const bool jerk_hard_regress =
                std::isfinite(audit_seq.jerk_p95_m_s3) &&
                std::isfinite(audit_retry.jerk_p95_m_s3) &&
                (audit_retry.jerk_p95_m_s3 >
                 std::max(audit_seq.jerk_p95_m_s3 * 1.10 + 0.5,
                          cfg_.cart_jerk_p95_limit_m_s3 * 1.20));
            const bool jerk_jump_hard_regress =
                std::isfinite(audit_seq.jerk_jump_p95_m_s3) &&
                std::isfinite(audit_retry.jerk_jump_p95_m_s3) &&
                (audit_retry.jerk_jump_p95_m_s3 >
                 std::max(audit_seq.jerk_jump_p95_m_s3 * 1.12 + 4.0,
                          cfg_.cart_jerk_jump_p95_limit_m_s3 * 1.20));
            const bool cv_hard_regress =
                std::isfinite(audit_seq.speed_cv_mid) &&
                std::isfinite(audit_retry.speed_cv_mid) &&
                (audit_retry.speed_cv_mid >
                 std::max(audit_seq.speed_cv_mid * 1.12 + 0.02,
                          cfg_.cart_speed_cv_mid_max * 1.45));
            const bool ripple_hard_regress =
                std::isfinite(audit_seq.speed_ripple_mid) &&
                std::isfinite(audit_retry.speed_ripple_mid) &&
                std::isfinite(audit_seq.speed_steady_ratio_mid) &&
                std::isfinite(audit_retry.speed_steady_ratio_mid) &&
                (audit_seq.speed_steady_ratio_mid >=
                 required_steady_ratio_mid(audit_seq.req_dist_m)) &&
                (audit_retry.speed_steady_ratio_mid >=
                 required_steady_ratio_mid(audit_retry.req_dist_m)) &&
                (audit_retry.speed_ripple_mid >
                 std::max(audit_seq.speed_ripple_mid * 1.15 + 0.002,
                          cfg_.cart_speed_ripple_mid_max * 1.80));
            if (jerk_hard_regress || jerk_jump_hard_regress || cv_hard_regress ||
                ripple_hard_regress) {
                break;
            }
            const double retry_shape_score = cart_shape_score(audit_retry);
            const bool score_better =
                retry_shape_score + 1e-6 < best_shape_score * 0.995;
            const bool jerk_better_with_cv_guard =
                std::isfinite(audit_seq.jerk_p95_m_s3) &&
                std::isfinite(audit_retry.jerk_p95_m_s3) &&
                (audit_retry.jerk_p95_m_s3 < 0.94 * audit_seq.jerk_p95_m_s3) &&
                std::isfinite(audit_seq.speed_cv_mid) &&
                std::isfinite(audit_retry.speed_cv_mid) &&
                (audit_retry.speed_cv_mid <=
                 std::max(audit_seq.speed_cv_mid * 1.08 + 0.01,
                          cfg_.cart_speed_cv_mid_max * 1.25));
            const bool ripple_better_with_cv_guard =
                std::isfinite(audit_seq.speed_ripple_mid) &&
                std::isfinite(audit_retry.speed_ripple_mid) &&
                std::isfinite(audit_seq.speed_steady_ratio_mid) &&
                std::isfinite(audit_retry.speed_steady_ratio_mid) &&
                (audit_seq.speed_steady_ratio_mid >=
                 required_steady_ratio_mid(audit_seq.req_dist_m)) &&
                (audit_retry.speed_steady_ratio_mid >=
                 required_steady_ratio_mid(audit_retry.req_dist_m)) &&
                (audit_retry.speed_ripple_mid < 0.92 * audit_seq.speed_ripple_mid) &&
                std::isfinite(audit_seq.speed_cv_mid) &&
                std::isfinite(audit_retry.speed_cv_mid) &&
                (audit_retry.speed_cv_mid <=
                 std::max(audit_seq.speed_cv_mid * 1.08 + 0.01,
                          cfg_.cart_speed_cv_mid_max * 1.25));
            if (score_better || jerk_better_with_cv_guard || ripple_better_with_cv_guard) {
                rep_seq = rep_smooth_retry;
                tr_seq = std::move(tr_smooth_retry);
                audit_seq = audit_retry;
                best_shape_score = retry_shape_score;
            }
        }

        const bool baseline_speed_bad =
            std::isfinite(audit_in.speed_cv_mid) &&
            audit_in.speed_cv_mid > cfg_.cart_speed_cv_mid_max;
        const bool baseline_ripple_bad =
            std::isfinite(audit_in.speed_ripple_mid) &&
            std::isfinite(audit_in.speed_steady_ratio_mid) &&
            (audit_in.speed_steady_ratio_mid >=
             required_steady_ratio_mid(audit_in.req_dist_m)) &&
            audit_in.speed_ripple_mid > cfg_.cart_speed_ripple_mid_max;
        const bool baseline_trough_bad =
            std::isfinite(audit_in.speed_trough_density_mid) &&
            audit_in.speed_trough_density_mid > cfg_.cart_speed_trough_density_mid_max;
        const bool baseline_jerk_bad =
            std::isfinite(audit_in.jerk_p95_m_s3) &&
            audit_in.jerk_p95_m_s3 > cfg_.cart_jerk_p95_limit_m_s3;
        const bool baseline_jerk_jump_bad =
            std::isfinite(audit_in.jerk_jump_p95_m_s3) &&
            audit_in.jerk_jump_p95_m_s3 > cfg_.cart_jerk_jump_p95_limit_m_s3;
        const bool baseline_shape_bad =
            baseline_speed_bad || baseline_ripple_bad || baseline_trough_bad || baseline_jerk_bad ||
            baseline_jerk_jump_bad;

        const auto finite_metric = [](double v) {
            return std::isfinite(v) && v >= 0.0;
        };
        int required_improve = 0;
        int improve_count = 0;
        int degrade_count = 0;
        if (baseline_speed_bad && finite_metric(audit_in.speed_cv_mid) &&
            finite_metric(audit_seq.speed_cv_mid)) {
            required_improve += 1;
            if (audit_seq.speed_cv_mid <= std::max(0.04, 0.92 * audit_in.speed_cv_mid)) {
                improve_count += 1;
            }
        }
        if (finite_metric(audit_in.speed_cv_mid) && finite_metric(audit_seq.speed_cv_mid)) {
            if (audit_seq.speed_cv_mid >
                std::max(cfg_.cart_speed_cv_mid_max,
                         audit_in.speed_cv_mid * 1.25 + 0.05)) {
                degrade_count += 1;
            }
        }
        if (baseline_ripple_bad && finite_metric(audit_in.speed_ripple_mid) &&
            finite_metric(audit_seq.speed_ripple_mid) &&
            std::isfinite(audit_seq.speed_steady_ratio_mid) &&
            (audit_seq.speed_steady_ratio_mid >=
             required_steady_ratio_mid(audit_seq.req_dist_m))) {
            required_improve += 1;
            if (audit_seq.speed_ripple_mid <=
                std::max(0.002, 0.90 * audit_in.speed_ripple_mid)) {
                improve_count += 1;
            }
        }
        if (finite_metric(audit_in.speed_ripple_mid) &&
            finite_metric(audit_seq.speed_ripple_mid) &&
            std::isfinite(audit_in.speed_steady_ratio_mid) &&
            std::isfinite(audit_seq.speed_steady_ratio_mid) &&
            (audit_in.speed_steady_ratio_mid >=
             required_steady_ratio_mid(audit_in.req_dist_m)) &&
            (audit_seq.speed_steady_ratio_mid >=
             required_steady_ratio_mid(audit_seq.req_dist_m))) {
            if (audit_seq.speed_ripple_mid >
                std::max(cfg_.cart_speed_ripple_mid_max * 1.20,
                         audit_in.speed_ripple_mid * 1.35 + 0.005)) {
                degrade_count += 1;
            }
        }
        if (baseline_trough_bad && finite_metric(audit_in.speed_trough_density_mid) &&
            finite_metric(audit_seq.speed_trough_density_mid)) {
            required_improve += 1;
            if (audit_seq.speed_trough_density_mid <= 0.85 * audit_in.speed_trough_density_mid) {
                improve_count += 1;
            }
        }
        if (finite_metric(audit_in.speed_trough_density_mid) &&
            finite_metric(audit_seq.speed_trough_density_mid)) {
            if (audit_seq.speed_trough_density_mid >
                std::max(cfg_.cart_speed_trough_density_mid_max,
                         audit_in.speed_trough_density_mid * 1.35 + 0.03)) {
                degrade_count += 1;
            }
        }
        if (baseline_jerk_bad && finite_metric(audit_in.jerk_p95_m_s3) &&
            finite_metric(audit_seq.jerk_p95_m_s3)) {
            required_improve += 1;
            if (audit_seq.jerk_p95_m_s3 <= std::max(5.0, 0.92 * audit_in.jerk_p95_m_s3)) {
                improve_count += 1;
            }
        }
        if (finite_metric(audit_in.jerk_p95_m_s3) &&
            finite_metric(audit_seq.jerk_p95_m_s3)) {
            if (audit_seq.jerk_p95_m_s3 >
                std::max(cfg_.cart_jerk_p95_limit_m_s3 * 1.10,
                         audit_in.jerk_p95_m_s3 * 1.20 + 2.0)) {
                degrade_count += 1;
            }
        }
        if (baseline_jerk_jump_bad && finite_metric(audit_in.jerk_jump_p95_m_s3) &&
            finite_metric(audit_seq.jerk_jump_p95_m_s3)) {
            required_improve += 1;
            if (audit_seq.jerk_jump_p95_m_s3 <=
                std::max(12.0, 0.92 * audit_in.jerk_jump_p95_m_s3)) {
                improve_count += 1;
            }
        }
        if (finite_metric(audit_in.jerk_jump_p95_m_s3) &&
            finite_metric(audit_seq.jerk_jump_p95_m_s3)) {
            if (audit_seq.jerk_jump_p95_m_s3 >
                std::max(cfg_.cart_jerk_jump_p95_limit_m_s3 * 1.10,
                         audit_in.jerk_jump_p95_m_s3 * 1.22 + 10.0)) {
                degrade_count += 1;
            }
        }
        if (baseline_shape_bad && improve_count < std::max(1, required_improve)) {
            std::cout << "[planner:reach_priority] reject " << tag
                      << " sparse_global_retime quality: shape_not_improved_enough"
                      << " improve_count=" << improve_count
                      << " required_improve=" << required_improve
                      << " baseline(speed_cv=" << audit_in.speed_cv_mid
                      << ",ripple=" << audit_in.speed_ripple_mid
                      << ",trough=" << audit_in.speed_trough_density_mid
                      << ",jerk_p95=" << audit_in.jerk_p95_m_s3
                      << ",jerk_jump_p95=" << audit_in.jerk_jump_p95_m_s3 << ")"
                      << " retimed(speed_cv=" << audit_seq.speed_cv_mid
                      << ",ripple=" << audit_seq.speed_ripple_mid
                      << ",trough=" << audit_seq.speed_trough_density_mid
                      << ",jerk_p95=" << audit_seq.jerk_p95_m_s3
                      << ",jerk_jump_p95=" << audit_seq.jerk_jump_p95_m_s3 << ")\n";
            return false;
        }
        if (!baseline_shape_bad && degrade_count >= 1) {
            std::cout << "[planner:reach_priority] reject " << tag
                      << " sparse_global_retime quality: shape_degraded"
                      << " degrade_count=" << degrade_count
                      << " baseline(speed_cv=" << audit_in.speed_cv_mid
                      << ",ripple=" << audit_in.speed_ripple_mid
                      << ",trough=" << audit_in.speed_trough_density_mid
                      << ",jerk_p95=" << audit_in.jerk_p95_m_s3
                      << ",jerk_jump_p95=" << audit_in.jerk_jump_p95_m_s3 << ")"
                      << " retimed(speed_cv=" << audit_seq.speed_cv_mid
                      << ",ripple=" << audit_seq.speed_ripple_mid
                      << ",trough=" << audit_seq.speed_trough_density_mid
                      << ",jerk_p95=" << audit_seq.jerk_p95_m_s3
                      << ",jerk_jump_p95=" << audit_seq.jerk_jump_p95_m_s3 << ")\n";
            return false;
        }

        const double line_dev_growth_cap =
            std::max(2.0e-4, audit_in.max_line_dev_m * 1.35 + 8.0e-6);
        const double path_ratio_growth_cap =
            std::max(1.20, audit_in.path_ratio + 0.20);
        if (audit_seq.max_line_dev_m > line_dev_growth_cap ||
            audit_seq.path_ratio > path_ratio_growth_cap ||
            audit_seq.end_offaxis_m >
                std::max(cfg_.cart_end_offaxis_limit_m, audit_in.end_offaxis_m * 1.4 + 2e-4)) {
            std::cout << "[planner:reach_priority] reject " << tag
                      << " sparse_global_retime quality: geometry_degraded"
                      << " baseline(line_dev=" << audit_in.max_line_dev_m
                      << ",path_ratio=" << audit_in.path_ratio
                      << ",end_offaxis=" << audit_in.end_offaxis_m << ")"
                      << " retimed(line_dev=" << audit_seq.max_line_dev_m
                      << ",path_ratio=" << audit_seq.path_ratio
                      << ",end_offaxis=" << audit_seq.end_offaxis_m << ")"
                      << " caps(line_dev=" << line_dev_growth_cap
                      << ",path_ratio=" << path_ratio_growth_cap
                      << ",end_offaxis="
                      << std::max(cfg_.cart_end_offaxis_limit_m,
                                  audit_in.end_offaxis_m * 1.4 + 2e-4)
                      << ")\n";
            return false;
        }

        const bool cart_quality_bad =
            translation_cartesian_quality_bad(tag,
                                              tr_seq,
                                              pose_start,
                                              pose_target,
                                              scale,
                                              true,
                                              near_singular_xy_strict,
                                              true);
        if (cart_quality_bad) {
            return false;
        }
        HwTrajectoryDiagnostics diag_hw;
        const bool span_ok = analyze_hw_trajectory(tr_seq, q_start_hw, &diag_hw);
        if (!span_ok) {
            return false;
        }
        std::string guard_reason;
        const bool oscillation_bad =
            out->translation_only_request &&
            translation_joint_oscillation_bad(diag_hw, &guard_reason);
        if (oscillation_bad) {
            std::cout << "[planner:reach_priority] reject " << tag
                      << " sparse_global_retime quality: " << guard_reason << "\n";
            return false;
        }

        *tr_out = tr_seq;
        *rep_out = rep_seq;
        if (rep_out->reason.empty()) {
            rep_out->reason = rep_in.reason;
        } else {
            rep_out->reason = rep_in.reason + "|" + rep_out->reason;
        }
        rep_out->ok = tr_out->ok;
        return true;
    };

    auto elapsed_ms = [&]() {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - plan_begin)
            .count();
    };

    std::vector<std::unique_ptr<ScopedEnvOverride>> case102_env_overrides;
    if (case102_translation_deterministic) {
        const bool long_translation = out->requested_move_m >= 0.08;
        const bool sigma_zone_damped = near_wrist_sigma_zone;
        const bool z_terminal_damped =
            z_translation && long_translation && (near_wrist_sigma_zone || runtime_guard_stressed);
        const bool smooth_nonx_translation =
            (!x_dominant_translation) && near_wrist_sigma_zone;
        const bool x_sigma_damped = x_dominant_translation && sigma_zone_damped;
        const bool x_long_damped =
            x_dominant_translation && long_translation && !x_sigma_damped &&
            runtime_guard_stressed && (effective_speed_scale > 0.30);
        double safety_scale_v = x_sigma_damped
                                    ? 2.35
                                    : (x_long_damped
                                           ? 1.95
                                    : (x_dominant_translation
                                           ? 2.10
                                           : (z_terminal_damped
                                                  ? 2.00
                                                  : (smooth_nonx_translation ? 1.85 : 1.70))));
        double vel_scale_v = x_sigma_damped
                                 ? 0.58
                                 : (x_long_damped
                                        ? 0.88
                                 : (x_dominant_translation
                                        ? 0.70
                                        : (z_terminal_damped
                                               ? 0.72
                                               : (smooth_nonx_translation ? 0.74 : 0.78))));
        double acc_scale_v = x_sigma_damped
                                 ? 0.34
                                 : (x_long_damped
                                        ? 0.62
                                 : (x_dominant_translation
                                        ? 0.45
                                        : (z_terminal_damped
                                               ? 0.52
                                               : (smooth_nonx_translation ? 0.50 : 0.54))));
        double jerk_scale_v = x_sigma_damped
                                  ? 0.16
                                  : (x_long_damped
                                         ? 0.44
                                  : (x_dominant_translation
                                         ? 0.22
                                         : (z_terminal_damped
                                                ? 0.30
                                                : (smooth_nonx_translation ? 0.28 : 0.30))));
        double min_seg_s_v = x_sigma_damped
                                 ? 0.036
                                 : (x_long_damped
                                        ? 0.022
                                 : (x_dominant_translation
                                        ? 0.030
                                        : (z_terminal_damped
                                               ? 0.024
                                               : (smooth_nonx_translation ? 0.022 : 0.020))));
        if (case102_translation_deterministic) {
            // Keep operator speed responsive but avoid double-scaling collapse at low speed.
            // Earlier mappings over-flattened dynamics near 20% and caused repeated
            // slow-plan rejection / segmented fallback.
            const double op_speed = std::clamp(effective_speed_scale, 0.10, 1.0);
            const double speed_shape_v = std::pow(op_speed, 0.45);
            const double speed_shape_a = std::pow(op_speed, 0.55);
            const double speed_shape_j = std::pow(op_speed, 0.60);
            // Keep low-speed commands from becoming "all-ramp/no-cruise".
            // Preserve more acceleration/jerk authority at low operator speed so
            // 0.1m-class MoveL can still form a meaningful steady-velocity section.
            const double vel_gain = std::clamp(0.88 + 0.12 * speed_shape_v, 0.88, 1.0);
            const double acc_gain = std::clamp(0.90 + 0.10 * speed_shape_a, 0.90, 1.0);
            const double jerk_gain = std::clamp(0.90 + 0.10 * speed_shape_j, 0.90, 1.0);
            vel_scale_v *= vel_gain;
            acc_scale_v *= acc_gain;
            jerk_scale_v *= jerk_gain;
            if (op_speed <= 0.25) {
                // Low-speed rescue: reduce secondary conservatism so a real cruise zone can form.
                vel_scale_v *= 1.12;
                acc_scale_v *= 1.32;
                jerk_scale_v *= 1.55;
                safety_scale_v *= 0.92;
                min_seg_s_v *= 0.80;
            }
        }
        if (runtime_guard_stressed) {
            // When RT guard reports repeated clamps, reduce aggressiveness for the next plan.
            safety_scale_v = std::max(safety_scale_v, 2.20);
            vel_scale_v *= 0.96;
            acc_scale_v *= 0.94;
            jerk_scale_v *= 0.92;
            min_seg_s_v = std::max(min_seg_s_v, 0.028);
        }
        if (strict_protocol_mode) {
            // Strict protocol prioritizes contour/smoothness over raw pace.
            safety_scale_v = std::max(safety_scale_v, 2.20);
            vel_scale_v *= 1.04;
            acc_scale_v *= 1.00;
            jerk_scale_v *= 0.98;
            if (effective_speed_scale <= 0.25) {
                // Avoid low-speed double-scaling collapse (visual stop-go).
                vel_scale_v *= 1.12;
                acc_scale_v *= 1.24;
                jerk_scale_v *= 1.42;
            }
            const double strict_min_seg_floor =
                (effective_speed_scale <= 0.25) ? 0.018 : 0.026;
            min_seg_s_v = std::max(min_seg_s_v, strict_min_seg_floor);
        }
        safety_scale_v = std::clamp(safety_scale_v, 1.35, 2.60);
        vel_scale_v = std::clamp(vel_scale_v, 0.30, 1.00);
        acc_scale_v = std::clamp(acc_scale_v, 0.20, 1.00);
        jerk_scale_v = std::clamp(jerk_scale_v, 0.12, 1.00);
        min_seg_s_v = std::clamp(min_seg_s_v, 0.016, 0.060);
        const std::string safety_scale = [&]() {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << safety_scale_v;
            return oss.str();
        }();
        const std::string vel_scale = [&]() {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << vel_scale_v;
            return oss.str();
        }();
        const std::string acc_scale = [&]() {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << acc_scale_v;
            return oss.str();
        }();
        const std::string jerk_scale = [&]() {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << jerk_scale_v;
            return oss.str();
        }();
        const std::string min_seg_s = [&]() {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << min_seg_s_v;
            return oss.str();
        }();
        const bool case102_knot_velocity_opt_in =
            EnvBoolDefault("HMI_CASE102_ENABLE_KNOT_VELOCITY", false);
        bool enable_knot_velocity =
            case102_knot_velocity_opt_in &&
            cfg_.knot_vel_enable &&
            (out->requested_move_m >= cfg_.knot_enable_min_move_m) &&
            !(runtime_guard_stressed && cfg_.guard_feedback_disable_knot_velocity);
        bool strict_knot_velocity_mode = false;
        const bool low_speed_translation =
            case102_translation_deterministic &&
            out->translation_only_request &&
            (effective_speed_scale <= 0.25);
        const bool smooth_backend_preferred =
            case102_translation_deterministic &&
            out->translation_only_request &&
            (x_long_damped || z_terminal_damped || smooth_nonx_translation ||
             low_speed_translation);
        const bool case102_knot_lookahead_opt_in =
            EnvBoolDefault("HMI_CASE102_ENABLE_KNOT_LOOKAHEAD", false);
        if (enable_knot_velocity &&
            case102_knot_lookahead_opt_in &&
            strict_protocol_mode &&
            cfg_.strict_require_global_lookahead) {
            // Keep through-knot velocity enabled in strict/global mode and rely on
            // path-consistent lookahead + strict cartesian audit to avoid contour drift.
            strict_knot_velocity_mode = true;
        } else if (enable_knot_velocity && case102_knot_lookahead_opt_in && global_lookahead_mode) {
            // Global lookahead should be driven by a continuous knot-velocity profile,
            // otherwise discrete segments tend to fall back to stop-go behavior.
            strict_knot_velocity_mode = true;
        } else if (enable_knot_velocity && case102_knot_lookahead_opt_in && smooth_backend_preferred) {
            // Low-speed translation benefits from constrained through-knot velocity:
            // this preserves a usable cruise region and reduces low-frequency waviness.
            strict_knot_velocity_mode = true;
        }
        if (runtime_guard_stressed && cfg_.guard_feedback_disable_knot_velocity) {
            enable_knot_velocity = false;
        }
        const bool disable_approach_fallback_effective =
            (cfg_.disable_approach_fallback || runtime_guard_stressed) && !near_wrist_singularity;
        double knot_max_scale =
            x_dominant_translation ? cfg_.knot_max_scale_x : cfg_.knot_max_scale_nonx;
        if (x_sigma_damped) {
            knot_max_scale = std::min(knot_max_scale, 0.60);
        }
        if (x_long_damped) {
            knot_max_scale = std::min(knot_max_scale, 0.65);
        }
        if (smooth_nonx_translation) {
            knot_max_scale = std::min(knot_max_scale, 0.55);
        }
        if (z_terminal_damped) {
            knot_max_scale = std::min(knot_max_scale, 0.40);
        }
        if (strict_knot_velocity_mode) {
            double knot_min = low_speed_translation ? 0.26 : 0.25;
            double knot_max = low_speed_translation ? 0.72 : 0.68;
            if (strict_protocol_mode && cfg_.strict_require_global_lookahead) {
                knot_max = std::min(knot_max, 0.65);
            } else if (global_lookahead_mode) {
                knot_max = std::min(knot_max, 0.68);
            }
            knot_max_scale = std::clamp(knot_max_scale, knot_min, knot_max);
        }
        if (x_sigma_damped) {
            std::cout << "[planner:reach_priority] case102 profile: x_sigma_damped"
                      << " safety=" << safety_scale
                      << " vel=" << vel_scale
                      << " acc=" << acc_scale
                      << " jerk=" << jerk_scale
                      << " min_seg_s=" << min_seg_s
                      << " knot_vel=" << (enable_knot_velocity ? 1 : 0)
                      << " knot_max_scale=" << knot_max_scale << "\n";
        } else if (x_long_damped) {
            std::cout << "[planner:reach_priority] case102 profile: x_long_damped"
                      << " safety=" << safety_scale
                      << " vel=" << vel_scale
                      << " acc=" << acc_scale
                      << " jerk=" << jerk_scale
                      << " min_seg_s=" << min_seg_s
                      << " knot_vel=" << (enable_knot_velocity ? 1 : 0)
                      << " knot_max_scale=" << knot_max_scale << "\n";
        } else if (x_dominant_translation) {
            std::cout << "[planner:reach_priority] case102 profile: x_dominant_softening"
                      << " safety=" << safety_scale
                      << " vel=" << vel_scale
                      << " acc=" << acc_scale
                      << " jerk=" << jerk_scale
                      << " min_seg_s=" << min_seg_s
                      << " knot_vel=" << (enable_knot_velocity ? 1 : 0)
                      << " knot_max_scale=" << knot_max_scale << "\n";
        } else if (z_terminal_damped) {
            std::cout << "[planner:reach_priority] case102 profile: z_terminal_damped"
                      << " safety=" << safety_scale
                      << " vel=" << vel_scale
                      << " acc=" << acc_scale
                      << " jerk=" << jerk_scale
                      << " min_seg_s=" << min_seg_s
                      << " knot_vel=" << (enable_knot_velocity ? 1 : 0)
                      << " knot_max_scale=" << knot_max_scale
                      << " req_move_m=" << out->requested_move_m << "\n";
        } else if (smooth_nonx_translation) {
            std::cout << "[planner:reach_priority] case102 profile: nonx_smoothing"
                      << " safety=" << safety_scale
                      << " vel=" << vel_scale
                      << " acc=" << acc_scale
                      << " jerk=" << jerk_scale
                      << " min_seg_s=" << min_seg_s
                      << " knot_vel=" << (enable_knot_velocity ? 1 : 0)
                      << " knot_max_scale=" << knot_max_scale
                      << " near_sigma_zone=" << (near_wrist_sigma_zone ? 1 : 0)
                      << " long_move=" << (long_translation ? 1 : 0) << "\n";
        }
        // Default to septic in case102 translation pipeline:
        // dense cartesian replay shows lower cruise ripple/CV under strict audit
        // while still preserving line geometry. Keep env override available.
        std::string strict_cart_backend = "septic";
        if (const char* strict_backend_env = std::getenv("HMI_CASE102_STRICT_CART_BACKEND")) {
            std::string v = strict_backend_env;
            std::transform(v.begin(), v.end(), v.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (v == "septic" || v == "quintic" || v == "ruckig") {
                strict_cart_backend = v;
            }
        }
        const bool prefer_strict_backend_for_translation =
            case102_translation_deterministic && out->translation_only_request;
        const char* cart_backend =
            (strict_protocol_mode || global_lookahead_mode || smooth_backend_preferred ||
             prefer_strict_backend_for_translation)
                ? strict_cart_backend.c_str()
                : "ruckig";
        std::cout << "[planner:reach_priority] cart_time_backend=" << cart_backend << "\n";
        case102_env_overrides.emplace_back(
            std::make_unique<ScopedEnvOverride>("SIMDIAG_CART_TIME_BACKEND", cart_backend));
        case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
            "SIMDIAG_CART_TIME_BACKEND_RECOVERY_ENABLE", "0"));
        case102_env_overrides.emplace_back(
            std::make_unique<ScopedEnvOverride>("SIMDIAG_CART_RUCKIG_SAFETY_SCALE", safety_scale.c_str()));
        case102_env_overrides.emplace_back(
            std::make_unique<ScopedEnvOverride>("SIMDIAG_CART_RUCKIG_VEL_SCALE", vel_scale.c_str()));
        case102_env_overrides.emplace_back(
            std::make_unique<ScopedEnvOverride>("SIMDIAG_CART_RUCKIG_ACC_SCALE", acc_scale.c_str()));
        case102_env_overrides.emplace_back(
            std::make_unique<ScopedEnvOverride>("SIMDIAG_CART_RUCKIG_JERK_SCALE", jerk_scale.c_str()));
        case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
            "SIMDIAG_CART_RUCKIG_MIN_SEGMENT_S", min_seg_s.c_str()));
        case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
            "SIMDIAG_CART_DISABLE_PREP_FALLBACK",
            disable_approach_fallback_effective ? "1" : "0"));
        // Case102 strategy path keeps its own explicit opt-ins for MoveL shaping.
        // Global defaults stay pass-through, while strategy mode can still request
        // extra terminal handling to satisfy strict line-semantics audits.
        const bool case102_shape_opt_in =
            EnvBoolDefault("HMI_CASE102_EXTRA_SHAPING_ENABLE", false) &&
            case102_translation_deterministic &&
            out->translation_only_request;
        case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
            "SIMDIAG_CART_TERMINAL_SHAPING_ENABLE", case102_shape_opt_in ? "1" : "0"));
        case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
            "SIMDIAG_CART_ENABLE_PREFERRED_DURATIONS", case102_shape_opt_in ? "1" : "0"));
        if (case102_translation_deterministic && strict_protocol_mode) {
            // Keep case102 deterministic behavior stable:
            // disable OnlineV1 post-time-parameterization retime so backend/shape do not
            // drift away from the explicit strict MoveL configuration.
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_MOVEL_ONLINE_V1_ENABLE", "0"));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_MOVEL_ONLINE_V1_BACKEND_SWITCH_ENABLE", "0"));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "ROBOT_MOVEL_STRICT_ENABLE", "1"));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "ROBOT_MOVEL_STRICT_DISABLE_ONLINE_RETIME", "1"));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "ROBOT_MOVEL_STRICT_DISABLE_FAST", "1"));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_CART_STRICT_DENSE_LINE", "1"));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "ROBOT_MOVEL_STRICT_DISABLE_PREP_FALLBACK",
                disable_approach_fallback_effective ? "1" : "0"));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "ROBOT_MOVEL_STRICT_REJECT_APPROACH_RESULT",
                reject_approach_fallback ? "1" : "0"));
            const std::string strict_sigma_hard_s = std::to_string(std::max(1e-6, cfg_.min_sigma_hard));
            const std::string strict_line_dev_s =
                std::to_string(std::max(1e-5, cfg_.cart_line_dev_limit_m));
            const std::string strict_end_pos_err_s =
                std::to_string(std::max(1e-5, cfg_.cart_end_err_limit_m));
            const std::string strict_end_offaxis_s =
                std::to_string(std::max(1e-5, cfg_.cart_end_offaxis_limit_m));
            const std::string strict_end_rot_err_s =
                std::to_string(std::max(1e-5, cfg_.trans_rot_err_hard_limit));
            const std::string strict_near_singular_q5_s =
                std::to_string(std::max(1e-4, cfg_.singular_q5_abs_rad));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "ROBOT_MOVEL_STRICT_MIN_SIGMA_HARD", strict_sigma_hard_s.c_str()));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "ROBOT_MOVEL_STRICT_MAX_LINE_DEV_M", strict_line_dev_s.c_str()));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "ROBOT_MOVEL_STRICT_MAX_END_POS_ERR_M", strict_end_pos_err_s.c_str()));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "ROBOT_MOVEL_STRICT_MAX_END_OFFAXIS_M", strict_end_offaxis_s.c_str()));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "ROBOT_MOVEL_STRICT_MAX_END_ROT_ERR_RAD", strict_end_rot_err_s.c_str()));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "ROBOT_MOVEL_STRICT_NEAR_SINGULAR_Q5_RAD", strict_near_singular_q5_s.c_str()));
        }
        const bool case102_ruckig_floor_shaping_opt_in =
            EnvBoolDefault("HMI_CASE102_ENABLE_RUCKIG_FLOOR_SHAPING", false);
        if (case102_ruckig_floor_shaping_opt_in) {
            const double lookahead_floor_ratio =
                strict_protocol_mode ? 0.90 : (runtime_guard_stressed ? 0.70 : 0.66);
            const double global_lookahead_floor_ratio =
                strict_protocol_mode ? 0.93 : (runtime_guard_stressed ? 0.76 : 0.72);
            const double stop_floor_ratio =
                strict_protocol_mode ? 0.74 : (runtime_guard_stressed ? 0.66 : 0.62);
            const double speed_floor_target_ratio =
                strict_protocol_mode ? 0.95 : (runtime_guard_stressed ? 0.84 : 0.82);
            const double preferred_seed_blend =
                strict_protocol_mode ? 0.72 : 0.50;
            const double continuity_stop_floor_ratio =
                strict_protocol_mode ? 0.48 : 0.32;
            const double continuity_low_scale_weight =
                strict_protocol_mode ? 8.0 : 4.5;
            const std::string lookahead_floor_ratio_s = std::to_string(lookahead_floor_ratio);
            const std::string global_lookahead_floor_ratio_s =
                std::to_string(global_lookahead_floor_ratio);
            const std::string stop_floor_ratio_s = std::to_string(stop_floor_ratio);
            const std::string speed_floor_target_ratio_s =
                std::to_string(speed_floor_target_ratio);
            const std::string preferred_seed_blend_s =
                std::to_string(preferred_seed_blend);
            const std::string continuity_stop_floor_ratio_s =
                std::to_string(continuity_stop_floor_ratio);
            const std::string continuity_low_scale_weight_s =
                std::to_string(continuity_low_scale_weight);
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_RUCKIG_LOOKAHEAD_FLOOR_RATIO",
                lookahead_floor_ratio_s.c_str()));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_RUCKIG_GLOBAL_LOOKAHEAD_FLOOR_RATIO",
                global_lookahead_floor_ratio_s.c_str()));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_RUCKIG_STOP_FLOOR_RATIO",
                stop_floor_ratio_s.c_str()));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_RUCKIG_SPEED_FLOOR_TARGET_RATIO",
                speed_floor_target_ratio_s.c_str()));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_RUCKIG_PREFERRED_SEED_BLEND",
                preferred_seed_blend_s.c_str()));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_CART_CONTINUITY_STOP_FLOOR_RATIO",
                continuity_stop_floor_ratio_s.c_str()));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_CART_CONTINUITY_LOW_SCALE_WEIGHT",
                continuity_low_scale_weight_s.c_str()));
        }
        if (strict_knot_velocity_mode) {
            const std::string path_floor_ratio_s =
                std::to_string(low_speed_translation ? 0.74 : 0.68);
            const std::string path_cap_ratio_s =
                std::to_string(low_speed_translation ? 0.92 : 0.95);
            const std::string path_blend_s =
                std::to_string(low_speed_translation ? 0.78 : 0.74);
            const std::string path_accel_margin_s =
                std::to_string(low_speed_translation ? 0.88 : 0.90);
            const std::string continuity_min_knot_scale_s =
                std::to_string(low_speed_translation ? 0.40 : 0.45);
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_RUCKIG_PATH_LOOKAHEAD_ENABLE", "1"));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_RUCKIG_PATH_LOOKAHEAD_SPEED_FLOOR_RATIO", path_floor_ratio_s.c_str()));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_RUCKIG_PATH_LOOKAHEAD_SPEED_CAP_RATIO", path_cap_ratio_s.c_str()));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_RUCKIG_PATH_LOOKAHEAD_BLEND", path_blend_s.c_str()));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_RUCKIG_PATH_LOOKAHEAD_ACCEL_MARGIN", path_accel_margin_s.c_str()));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_CART_CONTINUITY_MIN_KNOT_SCALE", continuity_min_knot_scale_s.c_str()));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_RUCKIG_ALLOW_ZERO_KNOT_SCALE", "0"));
        }
        if (out->translation_only_request) {
            // Default to a larger solve budget for deterministic MoveL so the planner
            // can finish dense line IK instead of falling back to sparse approach pose.
            // Keep env override available for A/B tuning.
            double cart_plan_budget_s = near_wrist_singularity ? cfg_.singular_plan_budget_s : 5.0;
            if (const char* raw_budget = std::getenv("HMI_CASE102_CART_PLAN_BUDGET_S")) {
                try {
                    cart_plan_budget_s = std::stod(std::string(raw_budget));
                } catch (...) {
                }
            }
            cart_plan_budget_s = std::clamp(cart_plan_budget_s, 0.30, 12.0);
            const std::string cart_plan_budget_s_text = std::to_string(cart_plan_budget_s);
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_CART_PLAN_BUDGET_S", cart_plan_budget_s_text.c_str()));
        }
        if (enable_knot_velocity) {
            const std::string knot_max_scale_s = std::to_string(knot_max_scale);
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_CART_RUCKIG_KNOT_VELOCITY", "1"));
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_CART_RUCKIG_KNOT_MAX_SCALE", knot_max_scale_s.c_str()));
        } else {
            case102_env_overrides.emplace_back(std::make_unique<ScopedEnvOverride>(
                "SIMDIAG_CART_RUCKIG_KNOT_VELOCITY", "0"));
        }
    }

    bool fast_path_known_disabled = false;
    for (double scale : scale_candidates) {
        if (elapsed_ms() > (kPlanBudgetMs - kFallbackReserveMs)) {
            break;
        }
        const Eigen::VectorXd pose_try = pose_current + scale * p_delta;

        std::cout << "[planner:reach_priority] try MoveL scale=" << scale
                  << " pose_try=" << pose_try.transpose() << "\n";
        RobotAppMotionFacade::PlanReport rep_movel;
        TimeParameterizationResult tr_movel;
        const bool movel_ok =
            arm_->SelfTest_MoveL(q_current, q_current, pose_try, nullptr, &rep_movel, &tr_movel);
        PrintPlanReport("reach_priority_MoveL", rep_movel);
        if (movel_ok && tr_movel.ok &&
            case102_translation_deterministic &&
            out->translation_only_request &&
            rep_movel.time_backend == "septic" &&
            std::isfinite(rep_movel.max_j_ratio) &&
            rep_movel.max_j_ratio > std::max(cfg_.trans_max_j_ratio, 0.95)) {
            std::vector<std::unique_ptr<LocalScopedEnvOverride>> ruckig_retry_overrides;
            ruckig_retry_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_CART_TIME_BACKEND", "ruckig"));
            ruckig_retry_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>(
                    "SIMDIAG_CART_TIME_BACKEND_RECOVERY_ENABLE", "0"));
            ruckig_retry_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_CART_RUCKIG_KNOT_VELOCITY", "0"));
            ruckig_retry_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_CART_RUCKIG_MIN_SEGMENT_S", "0.024"));
            RobotAppMotionFacade::PlanReport rep_retry_ruckig;
            TimeParameterizationResult tr_retry_ruckig;
            const bool retry_ok =
                arm_->SelfTest_MoveL(q_current,
                                     q_current,
                                     pose_try,
                                     nullptr,
                                     &rep_retry_ruckig,
                                     &tr_retry_ruckig);
            PrintPlanReport("reach_priority_MoveL_retry_ruckig", rep_retry_ruckig);
            if (retry_ok && tr_retry_ruckig.ok) {
                const bool retry_dynamic_ok =
                    (!std::isfinite(rep_retry_ruckig.max_j_ratio) ||
                     rep_retry_ruckig.max_j_ratio <=
                         std::max(cfg_.trans_max_j_ratio * 1.20, 1.20));
                const bool retry_better =
                    (!std::isfinite(rep_retry_ruckig.max_j_ratio) ||
                     !std::isfinite(rep_movel.max_j_ratio) ||
                     rep_retry_ruckig.max_j_ratio <
                         (rep_movel.max_j_ratio - 0.05));
                if (retry_dynamic_ok && retry_better) {
                    std::cout << "[planner:reach_priority] info MoveL: ruckig_retry_promoted"
                              << " max_j_ratio " << rep_movel.max_j_ratio
                              << "->" << rep_retry_ruckig.max_j_ratio
                              << " scale=" << scale << "\n";
                    rep_movel = rep_retry_ruckig;
                    tr_movel = std::move(tr_retry_ruckig);
                }
            }
        }
        bool skip_fast_this_scale = false;
        bool movel_too_slow_this_scale = false;
        bool movel_soft_slow_this_scale = false;
        if (movel_ok && tr_movel.ok) {
            double hard_limit_s = max_plan_total_s;
            const int plan_total_gate =
                classify_plan_total_gate(tr_movel.report.total_time_s, &hard_limit_s);
            if (plan_total_gate == 2) {
                movel_too_slow_this_scale = true;
            }
            if (plan_total_gate == 1) {
                movel_soft_slow_this_scale = true;
            }
            std::cout << "[planner:reach_priority] MoveL duration_gate"
                      << " gate=" << plan_total_gate
                      << " total_s=" << tr_movel.report.total_time_s
                      << " soft_s=" << max_plan_total_s
                      << " hard_s=" << hard_limit_s
                      << " scale=" << scale
                      << "\n";
            if (plan_total_gate == 2) {
                std::cout << "[planner:reach_priority] reject MoveL quality: plan_total_too_long="
                          << tr_movel.report.total_time_s << "s > " << max_plan_total_s
                          << "s (hard_limit=" << hard_limit_s
                          << "s, speed_scale=" << effective_speed_scale << ")\n";
            } else {
                if (plan_total_gate == 1) {
                    std::cout << "[planner:reach_priority] warn MoveL: plan_total_above_soft_budget="
                              << tr_movel.report.total_time_s << "s > " << max_plan_total_s
                              << "s (hard_limit=" << hard_limit_s
                              << "s, speed_scale=" << effective_speed_scale << ")\n";
                }
                const bool policy_ok = report_within_policy("MoveL", rep_movel, scale);
                if (!policy_ok) {
                    skip_fast_this_scale = true;
                } else {
                    bool approach_fallback_used =
                        (rep_movel.reason.find("ok_via_approach_pose") != std::string::npos);
                    if (approach_fallback_used && reject_approach_fallback) {
                        std::cout << "[planner:reach_priority] reject MoveL quality: approach_fallback_used"
                                  << " scale=" << scale
                                  << " near_singular=" << (near_wrist_singularity ? 1 : 0)
                                  << " policy=disable_approach_fallback\n";
                        skip_fast_this_scale = true;
                    } else {
                        bool approach_sparse =
                            approach_fallback_used &&
                            out->translation_only_request &&
                            (static_cast<int>(tr_movel.trajectory.points.size()) < 5 ||
                             rep_movel.N < 5);
                        if (approach_sparse) {
                            if (case102_translation_deterministic) {
                                // First retry without prep fallback to recover a dense direct
                                // line solution before accepting sparse approach output.
                                if (!near_wrist_singularity) {
                                    std::vector<std::unique_ptr<LocalScopedEnvOverride>>
                                        no_prep_overrides;
                                    no_prep_overrides.emplace_back(
                                        std::make_unique<LocalScopedEnvOverride>(
                                            "SIMDIAG_CART_DISABLE_PREP_FALLBACK", "1"));
                                    no_prep_overrides.emplace_back(
                                        std::make_unique<LocalScopedEnvOverride>(
                                            "ROBOT_MOVEL_STRICT_DISABLE_PREP_FALLBACK", "1"));
                                    RobotAppMotionFacade::PlanReport rep_retry_dense;
                                    TimeParameterizationResult tr_retry_dense;
                                    const bool retry_dense_ok =
                                        arm_->SelfTest_MoveL(q_current,
                                                             q_current,
                                                             pose_try,
                                                             nullptr,
                                                             &rep_retry_dense,
                                                             &tr_retry_dense);
                                    PrintPlanReport("reach_priority_MoveL_retry_no_prep",
                                                    rep_retry_dense);
                                    if (retry_dense_ok && tr_retry_dense.ok) {
                                        const bool retry_approach_used =
                                            (rep_retry_dense.reason.find("ok_via_approach_pose") !=
                                             std::string::npos);
                                        const bool retry_sparse =
                                            retry_approach_used &&
                                            (static_cast<int>(tr_retry_dense.trajectory.points.size()) < 5 ||
                                             rep_retry_dense.N < 5);
                                        const bool retry_dynamic_ok =
                                            (!std::isfinite(rep_retry_dense.max_v_ratio) ||
                                             rep_retry_dense.max_v_ratio <=
                                                 std::min(cfg_.trans_max_v_ratio, 0.40)) &&
                                            (!std::isfinite(rep_retry_dense.max_a_ratio) ||
                                             rep_retry_dense.max_a_ratio <=
                                                 std::min(cfg_.trans_max_a_ratio, 0.30)) &&
                                            (!std::isfinite(rep_retry_dense.max_j_ratio) ||
                                             rep_retry_dense.max_j_ratio <=
                                                 std::min(cfg_.trans_max_j_ratio, 0.35));
                                        bool retry_shape_ok = true;
                                        double base_shape_score = std::numeric_limits<double>::quiet_NaN();
                                        double retry_shape_score = std::numeric_limits<double>::quiet_NaN();
                                        std::string retry_shape_reason;
                                        if (!retry_sparse && out->translation_only_request) {
                                            CartesianTranslationAudit audit_base;
                                            CartesianTranslationAudit audit_retry;
                                            const bool audit_base_ok =
                                                audit_translation_cartesian_time_result(
                                                    tr_movel, pose_current, pose_try, &audit_base) &&
                                                audit_base.valid;
                                            const bool audit_retry_ok =
                                                audit_translation_cartesian_time_result(
                                                    tr_retry_dense, pose_current, pose_try, &audit_retry) &&
                                                audit_retry.valid;
                                            if (audit_base_ok && audit_retry_ok) {
                                                base_shape_score = cart_shape_score(audit_base);
                                                retry_shape_score = cart_shape_score(audit_retry);
                                                const bool score_regressed =
                                                    retry_shape_score >
                                                    (base_shape_score * 1.03 + 0.05);
                                                const bool cv_regressed =
                                                    std::isfinite(audit_base.speed_cv_mid) &&
                                                    std::isfinite(audit_retry.speed_cv_mid) &&
                                                    (audit_retry.speed_cv_mid >
                                                     std::max(audit_base.speed_cv_mid * 1.10 + 0.02,
                                                              cfg_.cart_speed_cv_mid_max * 1.35));
                                                const bool jerk_regressed =
                                                    std::isfinite(audit_base.jerk_p95_m_s3) &&
                                                    std::isfinite(audit_retry.jerk_p95_m_s3) &&
                                                    (audit_retry.jerk_p95_m_s3 >
                                                     std::max(audit_base.jerk_p95_m_s3 * 1.10 + 1.5,
                                                              cfg_.cart_jerk_p95_limit_m_s3 * 1.20));
                                                const bool jerk_jump_regressed =
                                                    std::isfinite(audit_base.jerk_jump_p95_m_s3) &&
                                                    std::isfinite(audit_retry.jerk_jump_p95_m_s3) &&
                                                    (audit_retry.jerk_jump_p95_m_s3 >
                                                     std::max(audit_base.jerk_jump_p95_m_s3 * 1.12 + 6.0,
                                                              cfg_.cart_jerk_jump_p95_limit_m_s3 * 1.20));
                                                if (score_regressed || cv_regressed ||
                                                    jerk_regressed || jerk_jump_regressed) {
                                                    retry_shape_ok = false;
                                                    std::ostringstream oss;
                                                    oss << "shape_regressed(score "
                                                        << base_shape_score << "->"
                                                        << retry_shape_score << ")";
                                                    retry_shape_reason = oss.str();
                                                }
                                            } else if (strict_protocol_mode) {
                                                retry_shape_ok = false;
                                                retry_shape_reason = "shape_audit_unavailable";
                                            }
                                        }
                                        if (!retry_sparse && retry_dynamic_ok && retry_shape_ok) {
                                            rep_movel = rep_retry_dense;
                                            tr_movel = std::move(tr_retry_dense);
                                            approach_fallback_used = retry_approach_used;
                                            approach_sparse = false;
                                            std::cout << "[planner:reach_priority] info MoveL: retry_no_prep_promoted"
                                                      << " points=" << tr_movel.trajectory.points.size()
                                                      << " N=" << rep_movel.N
                                                      << " scale=" << scale << "\n";
                                        } else if (!retry_sparse) {
                                            std::cout << "[planner:reach_priority] info MoveL: retry_no_prep_not_promoted"
                                                      << " max(v,a,j)=(" << rep_retry_dense.max_v_ratio
                                                      << "," << rep_retry_dense.max_a_ratio
                                                      << "," << rep_retry_dense.max_j_ratio << ")"
                                                      << " caps=(0.40,0.30,0.35)"
                                                      << " shape_ok=" << (retry_shape_ok ? 1 : 0)
                                                      << " shape_score(base,retry)=("
                                                      << base_shape_score << ","
                                                      << retry_shape_score << ")"
                                                      << (retry_shape_reason.empty()
                                                              ? ""
                                                              : (" reason=" + retry_shape_reason))
                                                      << " scale=" << scale << "\n";
                                        }
                                    }
                                }
                            }
                            if (approach_sparse) {
                                std::cout << "[planner:reach_priority] warn MoveL: approach_fallback_sparse"
                                          << " points=" << tr_movel.trajectory.points.size()
                                          << " N=" << rep_movel.N
                                          << " scale=" << scale
                                          << " strict_protocol=" << (strict_protocol_mode ? 1 : 0)
                                          << "\n";
                                const bool allow_sparse_retime =
                                    near_wrist_singularity ||
                                    runtime_guard_stressed ||
                                    xy_translation ||
                                    (out->requested_move_m <= 0.12);
                                bool retimed_ok = false;
                                if (allow_sparse_retime) {
                                    RobotAppMotionFacade::PlanReport rep_retimed;
                                    TimeParameterizationResult tr_retimed;
                                    retimed_ok =
                                        try_retime_sparse_approach("MoveL",
                                                                   rep_movel,
                                                                   tr_movel,
                                                                   q_current,
                                                                   pose_current,
                                                                   pose_try,
                                                                   scale,
                                                                   &rep_retimed,
                                                                   &tr_retimed);
                                    if (retimed_ok) {
                                        const std::size_t old_points =
                                            tr_movel.trajectory.points.size();
                                        const double old_total_s =
                                            tr_movel.report.total_time_s;
                                        rep_movel = rep_retimed;
                                        tr_movel = std::move(tr_retimed);
                                        std::cout << "[planner:reach_priority] info MoveL: sparse_approach_retimed"
                                                  << " points " << old_points << "->"
                                                  << tr_movel.trajectory.points.size()
                                                  << " total_s " << old_total_s << "->"
                                                  << tr_movel.report.total_time_s << "\n";
                                    } else {
                                        std::cout << "[planner:reach_priority] warn MoveL: sparse_approach_retime_unavailable"
                                                  << " scale=" << scale << "\n";
                                    }
                                } else {
                                    std::cout << "[planner:reach_priority] info MoveL: sparse_approach_retime_gated"
                                              << " scale=" << scale << "\n";
                                }
                                if (!retimed_ok) {
                                    const bool allow_sparse_strict_near_singular =
                                        strict_protocol_mode &&
                                        near_wrist_singularity &&
                                        out->translation_only_request;
                                    if (strict_protocol_mode && !allow_sparse_strict_near_singular) {
                                        std::cout << "[planner:reach_priority] reject MoveL quality: approach_fallback_sparse_unfixed"
                                                  << " points=" << tr_movel.trajectory.points.size()
                                                  << " N=" << rep_movel.N
                                                  << " scale=" << scale << "\n";
                                        skip_fast_this_scale = true;
                                        continue;
                                    }
                                    if (allow_sparse_strict_near_singular) {
                                        std::cout << "[planner:reach_priority] warn MoveL: strict_near_singular_keep_sparse_approach"
                                                  << " points=" << tr_movel.trajectory.points.size()
                                                  << " N=" << rep_movel.N
                                                  << " scale=" << scale << "\n";
                                    }
                                    std::cout << "[planner:reach_priority] warn MoveL: keep_sparse_approach_native_non_strict"
                                              << " points=" << tr_movel.trajectory.points.size()
                                              << " N=" << rep_movel.N
                                              << " scale=" << scale << "\n";
                                }
                            }
                        }
                        if (approach_fallback_used && case102_translation_deterministic &&
                            near_wrist_singularity) {
                            std::cout << "[planner:reach_priority] warn MoveL: approach_fallback_used accepted"
                                      << " scale=" << scale
                                      << " near_singular=1\n";
                        }
                        if (approach_fallback_used && case102_translation_deterministic &&
                            out->translation_only_request && !near_wrist_singularity) {
                            const bool low_knot_count =
                                (rep_movel.N > 0) && (rep_movel.N < 8) &&
                                (out->requested_move_m >= 0.04);
                            const bool high_rot_drift =
                                std::isfinite(rep_movel.max_rot_err_rad) &&
                                (rep_movel.max_rot_err_rad >
                                 std::max(0.012, 0.50 * kTranslationRotErrHardLimit));
                            if (high_rot_drift) {
                                std::cout << "[planner:reach_priority] reject MoveL quality: approach_fallback_unstable"
                                          << " low_knot_count=" << (low_knot_count ? 1 : 0)
                                          << " N=" << rep_movel.N
                                          << " high_rot_drift=" << (high_rot_drift ? 1 : 0)
                                          << " max_rot_err=" << rep_movel.max_rot_err_rad
                                          << " scale=" << scale << "\n";
                                skip_fast_this_scale = true;
                                continue;
                            }
                            if (low_knot_count) {
                                std::cout << "[planner:reach_priority] warn MoveL: approach_fallback_low_knots"
                                          << " N=" << rep_movel.N
                                          << " scale=" << scale
                                          << " (defer decision to cart_audit)\n";
                            }
                        }
                        const bool approach_bad =
                            approach_fallback_quality_bad("MoveL",
                                                          rep_movel,
                                                          approach_fallback_used,
                                                          scale);
                        if (approach_bad) {
                            skip_fast_this_scale = true;
                        } else if (case102_translation_deterministic &&
                            deterministic_require_full_scale && scale < 0.999) {
                            std::cout << "[planner:reach_priority] reject MoveL quality: partial_scale_not_allowed"
                                      << " scale=" << scale << "\n";
                            skip_fast_this_scale = true;
                        } else {
                        if (case102_translation_deterministic && out->translation_only_request) {
                            RobotAppMotionFacade::PlanReport rep_uniform;
                            TimeParameterizationResult tr_uniform;
                            const bool uniform_retimed =
                                try_retime_uniform_progress("MoveL",
                                                            rep_movel,
                                                            tr_movel,
                                                            pose_current,
                                                            pose_try,
                                                            scale,
                                                            &rep_uniform,
                                                            &tr_uniform);
                            if (uniform_retimed) {
                                rep_movel = rep_uniform;
                                tr_movel = std::move(tr_uniform);
                            }
                        }
                        const bool cart_quality_bad =
                            translation_cartesian_quality_bad("MoveL", tr_movel, pose_current, pose_try,
                                                              scale,
                                                              (case102_translation_deterministic &&
                                                               out->translation_only_request),
                                                              near_singular_xy_strict);
                        const bool rot_quality_bad =
                            translation_rot_quality_bad("MoveL", rep_movel, tr_movel, pose_try, scale);
                        HwTrajectoryDiagnostics diag_hw;
                        const bool span_ok = analyze_hw_trajectory(tr_movel, q_current, &diag_hw);
                        const Eigen::VectorXd q_goal_try_hw = diag_hw.q_goal_hw;
                        const Eigen::Array<double, 6, 1> max_abs_delta_hw = diag_hw.max_abs_delta_hw;
                        std::string guard_reason;
                        bool oscillation_bad = false;
                        if (span_ok && out->translation_only_request) {
                            oscillation_bad =
                                translation_joint_oscillation_bad(diag_hw, &guard_reason);
                        }
                        const bool relax_oscillation_guard =
                            case102_translation_deterministic &&
                            out->translation_only_request &&
                            (((!x_dominant_translation) && cfg_.relax_osc_guard_nonx) ||
                             (near_wrist_singularity &&
                              out->requested_move_m <= 0.02)) &&
                            !strict_translation_mode;
                        const bool oscillation_guard_block =
                            oscillation_bad && !relax_oscillation_guard;
                        if (oscillation_bad && relax_oscillation_guard) {
                            std::cout << "[planner:reach_priority] warn MoveL: relax oscillation guard for non-X translation: "
                                      << guard_reason << " scale=" << scale << "\n";
                        }
                        const bool prefer_low_coupling =
                            (hmi_stable_policy && out->translation_only_request &&
                             !case102_translation_deterministic);
                        std::string guard_reason_abs;
                        const bool guard_abs_ok =
                            span_ok && !oscillation_guard_block &&
                            check_movel_joint_guard(
                                max_abs_delta_hw,
                                (pose_try.head<3>() - pose_current.head<3>()).norm(),
                                request_rot_norm,
                                &guard_reason_abs,
                                false);
                        std::string guard_reason_coupling;
                        const bool guard_coupling_ok =
                            (!prefer_low_coupling) ||
                            check_movel_joint_guard(
                                max_abs_delta_hw,
                                (pose_try.head<3>() - pose_current.head<3>()).norm(),
                                request_rot_norm,
                                &guard_reason_coupling,
                                true);
                        if (!span_ok) {
                            std::cout << "[planner:reach_priority] reject MoveL quality: extract_hw_span_failed\n";
                        } else if (cart_quality_bad || rot_quality_bad || !guard_abs_ok) {
                            if (!cart_quality_bad && !rot_quality_bad) {
                                const std::string reason =
                                    !guard_reason_abs.empty() ? guard_reason_abs
                                                              : (!guard_reason.empty() ? guard_reason
                                                                                       : std::string("unknown_guard_reject"));
                                std::cout << "[planner:reach_priority] reject MoveL quality: "
                                          << reason << "\n";
                            }
                            skip_fast_this_scale = true;
                        } else if (prefer_low_coupling && !guard_coupling_ok) {
                            if (scale > out->min_scale + 1e-6) {
                                std::cout << "[planner:reach_priority] prefer lower coupling: "
                                          << guard_reason_coupling
                                          << " -> try smaller scale\n";
                                skip_fast_this_scale = true;
                            } else {
                                std::cout << "[planner:reach_priority] warn MoveL: coupling remains high at min_scale, accept"
                                          << " scale=" << scale << "\n";
                            }
                        } else if (!enqueue_result ||
                                   arm_->Enqueue_Preplanned_TimeResult(tr_movel, "reach_priority_MoveL")) {
                            out->enqueue_ok = true;
                            out->preplanned_enqueued = enqueue_result;
                            out->has_preplanned_time_result = true;
                            out->preplanned_time_result = tr_movel;
                            out->selected_path = "MoveL";
                            out->selected_scale = scale;
                            out->selected_plan_total_s = tr_movel.report.total_time_s;
                            out->pose_target_exec = pose_try;
                            out->q_goal_hw = q_goal_try_hw;
                            break;
                        } else {
                            if (!enqueue_result) {
                                continue;
                            }
                            if (out->translation_only_request || !allow_joint_fallback) {
                                std::cout << "[planner:reach_priority] MoveL preplanned enqueue failed, keep searching smaller safe scale\n";
                            } else if (arm_->Enqueue_Joint_PTP(q_goal_try_hw)) {
                                out->enqueue_ok = true;
                                out->preplanned_enqueued = false;
                                out->selected_path = "MoveL->MoveJ(end_fallback)";
                                out->selected_scale = scale;
                                out->selected_plan_total_s = 0.0;
                                out->pose_target_exec = pose_try;
                                out->q_goal_hw = q_goal_try_hw;
                                break;
                            }
                        }
                    }
                }
            }
        }
        }

        if (skip_fast_this_scale) {
            continue;
        }
        if (strict_translation_mode && out->translation_only_request) {
            continue;
        }
        const bool allow_fast_translation_rescue =
            out->translation_only_request &&
            (movel_too_slow_this_scale ||
             (movel_soft_slow_this_scale &&
              tr_movel.report.total_time_s > std::max(1.35 * max_plan_total_s,
                                                      max_plan_total_s + 1.5))) &&
            !strict_translation_mode &&
            !strict_protocol_mode &&
            !global_lookahead_mode;
        if (out->translation_only_request && !allow_fast_translation_rescue) {
            continue;
        }
        if (fast_path_known_disabled) {
            continue;
        }
        if (hmi_stable_policy && cfg_.disable_fast && !allow_fast_translation_rescue) {
            std::cout << "[planner:reach_priority] skip MoveLFast by policy (HMI_CASE102_DISABLE_FAST=1)\n";
            continue;
        }
        if (hmi_stable_policy && cfg_.disable_fast && allow_fast_translation_rescue) {
            std::cout << "[planner:reach_priority] warn MoveLFast: policy override for slow translation rescue\n";
        }
        if (elapsed_ms() > (kPlanBudgetMs - kFallbackReserveMs)) {
            break;
        }
        std::cout << "[planner:reach_priority] try MoveLFast scale=" << scale
                  << " pose_try=" << pose_try.transpose() << "\n";
        RobotAppMotionFacade::PlanReport rep_fast;
        TimeParameterizationResult tr_fast;
        const bool fast_ok =
            arm_->SelfTest_MoveL_IndustrialFast(q_current, pose_try, nullptr, &rep_fast, &tr_fast);
        PrintPlanReport("reach_priority_MoveL_IndustrialFast", rep_fast);
        if (fast_ok && tr_fast.ok &&
            case102_translation_deterministic &&
            out->translation_only_request &&
            rep_fast.time_backend == "septic" &&
            std::isfinite(rep_fast.max_j_ratio) &&
            rep_fast.max_j_ratio > std::max(cfg_.trans_max_j_ratio, 0.95)) {
            std::vector<std::unique_ptr<LocalScopedEnvOverride>> ruckig_retry_overrides;
            ruckig_retry_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_CART_TIME_BACKEND", "ruckig"));
            ruckig_retry_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>(
                    "SIMDIAG_CART_TIME_BACKEND_RECOVERY_ENABLE", "0"));
            ruckig_retry_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_CART_RUCKIG_KNOT_VELOCITY", "0"));
            ruckig_retry_overrides.emplace_back(
                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_CART_RUCKIG_MIN_SEGMENT_S", "0.024"));
            RobotAppMotionFacade::PlanReport rep_retry_ruckig;
            TimeParameterizationResult tr_retry_ruckig;
            const bool retry_ok =
                arm_->SelfTest_MoveL_IndustrialFast(
                    q_current, pose_try, nullptr, &rep_retry_ruckig, &tr_retry_ruckig);
            PrintPlanReport("reach_priority_MoveLFast_retry_ruckig", rep_retry_ruckig);
            if (retry_ok && tr_retry_ruckig.ok) {
                const bool retry_dynamic_ok =
                    (!std::isfinite(rep_retry_ruckig.max_j_ratio) ||
                     rep_retry_ruckig.max_j_ratio <=
                         std::max(cfg_.trans_max_j_ratio * 1.20, 1.20));
                const bool retry_better =
                    (!std::isfinite(rep_retry_ruckig.max_j_ratio) ||
                     !std::isfinite(rep_fast.max_j_ratio) ||
                     rep_retry_ruckig.max_j_ratio <
                         (rep_fast.max_j_ratio - 0.05));
                if (retry_dynamic_ok && retry_better) {
                    std::cout << "[planner:reach_priority] info MoveLFast: ruckig_retry_promoted"
                              << " max_j_ratio " << rep_fast.max_j_ratio
                              << "->" << rep_retry_ruckig.max_j_ratio
                              << " scale=" << scale << "\n";
                    rep_fast = rep_retry_ruckig;
                    tr_fast = std::move(tr_retry_ruckig);
                }
            }
        }
        if (!fast_ok &&
            (rep_fast.reason.find("industrial_fast_disabled") != std::string::npos)) {
            fast_path_known_disabled = true;
            std::cout << "[planner:reach_priority] disable MoveLFast for remaining scales: "
                      << rep_fast.reason << "\n";
            continue;
        }
        if (fast_ok && tr_fast.ok) {
            double hard_limit_s = max_plan_total_s;
            const int plan_total_gate =
                classify_plan_total_gate(tr_fast.report.total_time_s, &hard_limit_s);
            std::cout << "[planner:reach_priority] MoveLFast duration_gate"
                      << " gate=" << plan_total_gate
                      << " total_s=" << tr_fast.report.total_time_s
                      << " soft_s=" << max_plan_total_s
                      << " hard_s=" << hard_limit_s
                      << " scale=" << scale
                      << "\n";
            if (plan_total_gate == 2) {
                std::cout << "[planner:reach_priority] reject MoveLFast quality: plan_total_too_long="
                          << tr_fast.report.total_time_s << "s > " << max_plan_total_s
                          << "s (hard_limit=" << hard_limit_s
                          << "s, speed_scale=" << effective_speed_scale << ")\n";
            } else {
                if (plan_total_gate == 1) {
                    std::cout << "[planner:reach_priority] warn MoveLFast: plan_total_above_soft_budget="
                              << tr_fast.report.total_time_s << "s > " << max_plan_total_s
                              << "s (hard_limit=" << hard_limit_s
                              << "s, speed_scale=" << effective_speed_scale << ")\n";
                }
                const bool policy_ok = report_within_policy("MoveLFast", rep_fast, scale);
                if (!policy_ok) {
                } else {
                    const bool approach_fallback_used =
                        (rep_fast.reason.find("ok_via_approach_pose") != std::string::npos);
                    const bool approach_sparse =
                        approach_fallback_used &&
                        out->translation_only_request &&
                        (static_cast<int>(tr_fast.trajectory.points.size()) < 5 ||
                         rep_fast.N < 5);
                    if (approach_sparse) {
                        if (strict_protocol_mode) {
                            std::cout << "[planner:reach_priority] warn MoveLFast: approach_fallback_sparse"
                                      << " points=" << tr_fast.trajectory.points.size()
                                      << " N=" << rep_fast.N
                                      << " scale=" << scale
                                      << " strict_protocol=1 (defer to cartesian_audit)\n";
                        } else {
                            std::cout << "[planner:reach_priority] reject MoveLFast quality: approach_fallback_sparse"
                                      << " points=" << tr_fast.trajectory.points.size()
                                      << " N=" << rep_fast.N
                                      << " scale=" << scale << "\n";
                            continue;
                        }
                    }
                    if (approach_fallback_quality_bad("MoveLFast",
                                                      rep_fast,
                                                      approach_fallback_used,
                                                      scale)) {
                        continue;
                    }
                    if (case102_translation_deterministic && out->translation_only_request) {
                        RobotAppMotionFacade::PlanReport rep_uniform;
                        TimeParameterizationResult tr_uniform;
                        const bool uniform_retimed =
                            try_retime_uniform_progress("MoveLFast",
                                                        rep_fast,
                                                        tr_fast,
                                                        pose_current,
                                                        pose_try,
                                                        scale,
                                                        &rep_uniform,
                                                        &tr_uniform);
                        if (uniform_retimed) {
                            rep_fast = rep_uniform;
                            tr_fast = std::move(tr_uniform);
                        }
                    }
                    const bool cart_quality_bad =
                        translation_cartesian_quality_bad("MoveLFast", tr_fast, pose_current, pose_try,
                                                          scale,
                                                          (case102_translation_deterministic &&
                                                           out->translation_only_request),
                                                          near_singular_xy_strict);
                    const bool rot_quality_bad =
                        translation_rot_quality_bad("MoveLFast", rep_fast, tr_fast, pose_try, scale);
                    HwTrajectoryDiagnostics diag_hw;
                    const bool span_ok = analyze_hw_trajectory(tr_fast, q_current, &diag_hw);
                    const Eigen::VectorXd q_goal_try_hw = diag_hw.q_goal_hw;
                    const Eigen::Array<double, 6, 1> max_abs_delta_hw = diag_hw.max_abs_delta_hw;
                    std::string guard_reason;
                    bool oscillation_bad = false;
                    if (span_ok && out->translation_only_request) {
                        oscillation_bad =
                            translation_joint_oscillation_bad(diag_hw, &guard_reason);
                    }
                    const bool relax_oscillation_guard =
                        case102_translation_deterministic &&
                        out->translation_only_request &&
                        !x_dominant_translation &&
                        cfg_.relax_osc_guard_nonx &&
                        !strict_translation_mode;
                    const bool oscillation_guard_block =
                        oscillation_bad && !relax_oscillation_guard;
                    if (oscillation_bad && relax_oscillation_guard) {
                        std::cout << "[planner:reach_priority] warn MoveLFast: relax oscillation guard for non-X translation: "
                                  << guard_reason << " scale=" << scale << "\n";
                    }
                    const bool prefer_low_coupling =
                        (hmi_stable_policy && out->translation_only_request &&
                         !case102_translation_deterministic);
                    std::string guard_reason_abs;
                    const bool guard_abs_ok =
                        span_ok && !oscillation_guard_block &&
                        check_movel_joint_guard(
                            max_abs_delta_hw,
                            (pose_try.head<3>() - pose_current.head<3>()).norm(),
                            request_rot_norm,
                            &guard_reason_abs,
                            false);
                    std::string guard_reason_coupling;
                    const bool guard_coupling_ok =
                        (!prefer_low_coupling) ||
                        check_movel_joint_guard(
                            max_abs_delta_hw,
                            (pose_try.head<3>() - pose_current.head<3>()).norm(),
                            request_rot_norm,
                            &guard_reason_coupling,
                            true);
                    if (!span_ok) {
                        std::cout << "[planner:reach_priority] reject MoveLFast quality: extract_hw_span_failed\n";
                    } else if (cart_quality_bad || rot_quality_bad || !guard_abs_ok) {
                        if (!cart_quality_bad && !rot_quality_bad) {
                            const std::string reason =
                                !guard_reason_abs.empty() ? guard_reason_abs
                                                          : (!guard_reason.empty() ? guard_reason
                                                                                   : std::string("unknown_guard_reject"));
                            std::cout << "[planner:reach_priority] reject MoveLFast quality: "
                                      << reason << "\n";
                        }
                    } else if (prefer_low_coupling && !guard_coupling_ok) {
                        std::cout << "[planner:reach_priority] prefer lower coupling (fast): "
                                  << guard_reason_coupling << " -> skip this scale\n";
                    } else if (!enqueue_result ||
                               arm_->Enqueue_Preplanned_TimeResult(tr_fast,
                                                                   "reach_priority_MoveLFast")) {
                        out->enqueue_ok = true;
                        out->preplanned_enqueued = enqueue_result;
                        out->has_preplanned_time_result = true;
                        out->preplanned_time_result = tr_fast;
                        out->selected_path = "MoveL_IndustrialFast";
                        out->selected_scale = scale;
                        out->selected_plan_total_s = tr_fast.report.total_time_s;
                        out->pose_target_exec = pose_try;
                        out->q_goal_hw = q_goal_try_hw;
                        break;
                    } else {
                        if (!enqueue_result) {
                            continue;
                        }
                        if (out->translation_only_request || !allow_joint_fallback) {
                            std::cout << "[planner:reach_priority] MoveLFast preplanned enqueue failed, keep searching smaller safe scale\n";
                        } else if (arm_->Enqueue_Joint_PTP(q_goal_try_hw)) {
                            out->enqueue_ok = true;
                            out->preplanned_enqueued = false;
                            out->selected_path = "MoveLFast->MoveJ(end_fallback)";
                            out->selected_scale = scale;
                            out->selected_plan_total_s = 0.0;
                            out->pose_target_exec = pose_try;
                            out->q_goal_hw = q_goal_try_hw;
                            break;
                        }
                    }
                }
            }
        }
    }

    if (!out->enqueue_ok && allow_movej_fallback_any) {
        bool forced_fallback_attempt = false;
        for (double scale : scale_candidates) {
            if (elapsed_ms() > kPlanBudgetMs) {
                if (forced_fallback_attempt) {
                    break;
                }
                std::cout << "[planner:reach_priority] budget exhausted, force one IK+MoveJ attempt\n";
            }
            forced_fallback_attempt = true;
            const Eigen::VectorXd pose_try = pose_current + scale * p_delta;
            RobotAppMotionFacade::PlanReport ik_rep;
            const bool ik_ok = arm_->Debug_SolveIK_TcpSE3(
                q_current, BuildTcpTarget(pose_try), &out->q_goal_hw, &ik_rep);
            PrintPlanReport("reach_priority_IK_Fallback", ik_rep);
            if (!ik_ok || out->q_goal_hw.size() != 6 || !out->q_goal_hw.allFinite()) {
                continue;
            }

            RobotAppMotionFacade::PlanReport rep_movej;
            TimeParameterizationResult tr_movej;
            const bool movej_ok =
                arm_->SelfTest_MoveJ(q_current, out->q_goal_hw, nullptr, &rep_movej, &tr_movej);
            PrintPlanReport("reach_priority_MoveJ_Fallback", rep_movej);
            if (!movej_ok) {
                continue;
            }

            if (out->translation_only_request) {
                const Eigen::Array<double, 6, 1> abs_delta =
                    (out->q_goal_hw - q_current).cwiseAbs().array();
                const double move_try_m =
                    (pose_try.head<3>() - pose_current.head<3>()).norm();
                double j5_limit = 0.45;
                double max_limit = 0.75;
                if (move_try_m <= 0.08) {
                    j5_limit = 0.20;
                    max_limit = 0.35;
                } else if (move_try_m <= 0.15) {
                    j5_limit = 0.25;
                    max_limit = 0.45;
                } else if (move_try_m <= 0.25) {
                    j5_limit = 0.30;
                    max_limit = 0.55;
                }
                if (allow_singular_translation_movej_fallback) {
                    j5_limit = std::max(j5_limit, 0.35);
                    max_limit = std::max(max_limit, 0.60);
                }
                if (abs_delta[4] > j5_limit || abs_delta.maxCoeff() > max_limit) {
                    std::cout << "[planner:reach_priority] reject IK+MoveJ fallback: excessive_joint_delta="
                              << abs_delta.transpose()
                              << " limits(j5,max)=(" << j5_limit << "," << max_limit << ")\n";
                    continue;
                }

                if (allow_singular_translation_movej_fallback) {
                    Eigen::VectorXd pose_goal_hw;
                    try {
                        pose_goal_hw = arm_->Where_Is_Tool(out->q_goal_hw);
                    } catch (...) {
                        pose_goal_hw.resize(0);
                    }
                    if (pose_goal_hw.size() != 6 || !pose_goal_hw.allFinite()) {
                        std::cout << "[planner:reach_priority] reject IK+MoveJ fallback: fk_goal_invalid\n";
                        continue;
                    }
                    const Eigen::Vector3d req_delta_xyz = pose_try.head<3>() - pose_current.head<3>();
                    const Eigen::Vector3d goal_delta_xyz = pose_goal_hw.head<3>() - pose_current.head<3>();
                    const double req_norm = req_delta_xyz.norm();
                    Eigen::Vector3d req_dir = Eigen::Vector3d::UnitX();
                    if (req_norm > 1e-9) {
                        req_dir = req_delta_xyz / req_norm;
                    }
                    const double progress = goal_delta_xyz.dot(req_dir);
                    const Eigen::Vector3d offaxis_vec = goal_delta_xyz - progress * req_dir;
                    const double offaxis = offaxis_vec.norm();
                    const double end_err = (pose_goal_hw.head<3>() - pose_try.head<3>()).norm();
                    if (offaxis > cfg_.singular_fallback_offaxis_limit_m ||
                        end_err > cfg_.singular_fallback_end_err_limit_m) {
                        std::cout << "[planner:reach_priority] reject IK+MoveJ fallback: cart_end_mismatch"
                                  << " offaxis=" << offaxis
                                  << " end_err=" << end_err
                                  << " limits=("
                                  << cfg_.singular_fallback_offaxis_limit_m << ","
                                  << cfg_.singular_fallback_end_err_limit_m << ")\n";
                        continue;
                    }
                }

                HwTrajectoryDiagnostics movej_diag;
                if (tr_movej.ok && analyze_hw_trajectory(tr_movej, q_current, &movej_diag)) {
                    std::string movej_guard_reason;
                    const bool oscillation_bad =
                        translation_joint_oscillation_bad(movej_diag, &movej_guard_reason);
                    if (oscillation_bad) {
                        std::cout << "[planner:reach_priority] reject IK+MoveJ fallback: "
                                  << movej_guard_reason << "\n";
                        continue;
                    }
                } else if (!tr_movej.ok) {
                    std::cout << "[planner:reach_priority] reject IK+MoveJ fallback: invalid_movej_trajectory\n";
                    continue;
                }
            }

            bool enqueue_ok_local = false;
            if (tr_movej.ok && tr_movej.report.total_time_s <= 3.0) {
                if (!enqueue_result) {
                    enqueue_ok_local = true;
                    out->preplanned_enqueued = false;
                } else {
                    enqueue_ok_local =
                        arm_->Enqueue_Preplanned_TimeResult(tr_movej, "reach_priority_IK_MoveJ");
                    out->preplanned_enqueued = enqueue_ok_local;
                }
                if (enqueue_ok_local) {
                    out->selected_plan_total_s = tr_movej.report.total_time_s;
                    out->has_preplanned_time_result = true;
                    out->preplanned_time_result = tr_movej;
                }
            }
            if (!enqueue_ok_local && enqueue_result) {
                enqueue_ok_local = arm_->Enqueue_Joint_PTP(out->q_goal_hw);
            }
            if (enqueue_ok_local) {
                out->enqueue_ok = true;
                out->selected_path = allow_singular_translation_movej_fallback
                                         ? "IK+MoveJ(singular_fallback)"
                                         : "IK+MoveJ(fallback)";
                out->selected_scale = scale;
                out->pose_target_exec = pose_try;
                break;
            }
        }
    } else if (!out->enqueue_ok && !allow_movej_fallback_any) {
        std::cout << "[planner:reach_priority] MoveJ fallback disabled for this request (line semantics only)\n";
    } else if (!out->enqueue_ok && out->translation_only_request) {
        std::cout << "[planner:reach_priority] translation-only request: skip IK+MoveJ fallback to preserve line semantics\n";
    }

    out->planning_budget_exhausted = (!out->enqueue_ok && elapsed_ms() > kPlanBudgetMs);
    if (out->enqueue_ok) {
        scale_hint_ = std::clamp(out->selected_scale, out->min_scale, 1.0);
    } else {
        scale_hint_ = std::max(out->min_scale, std::min(1.0, scale_hint_ * 0.85));
    }
    return out->enqueue_ok;
}

bool Case102Planner::PlanAndEnqueue(const Case102PlanRequest& req, Case102PlanResult* out) {
    if (!out || arm_ == nullptr) {
        return false;
    }
    *out = Case102PlanResult();
    const Eigen::VectorXd& q_current = req.q_current_hw;
    const Eigen::VectorXd& pose = req.pose_current;
    const Eigen::VectorXd& p_delta = req.base_delta;
    if (q_current.size() != 6 || pose.size() != 6 || p_delta.size() != 6 ||
        !q_current.allFinite() || !pose.allFinite() || !p_delta.allFinite()) {
        return false;
    }
    // Do not carry degraded scale_hint across independent HMI increments.
    // Each command should start from full-scale intent and only adapt within
    // this planning call, otherwise repeated commands drift into slow multi-round
    // probing behavior.
    scale_hint_ = 1.0;

    const bool hmi_stable_policy = req.hmi_stable_policy;
    const bool allow_joint_fallback = req.allow_joint_fallback;
    const double req_speed_scale = std::clamp(req.speed_scale, 0.10, 1.0);
    const bool translation_only_req = (p_delta.tail<3>().norm() <= kTranslationOnlyRotEpsRad);
    const bool near_wrist_singular_case102 =
        hmi_stable_policy && translation_only_req && q_current.size() == 6 &&
        std::isfinite(q_current[4]) &&
        (std::abs(q_current[4]) <= cfg_.singular_q5_abs_rad);
    const bool strict_translation_mode_case102 =
        hmi_stable_policy && translation_only_req && cfg_.strict_line_mode;
    const bool strict_protocol_mode_case102 =
        hmi_stable_policy && translation_only_req && cfg_.strict_protocol_enable;
    std::cout << "[main:case 102] planner_revision=" << kCase102PlannerRevision
              << " build_stamp=\"" << kCase102PlannerBuildStamp << "\""
              << " strict_line_mode=" << (strict_translation_mode_case102 ? 1 : 0)
              << " strict_protocol=" << (strict_protocol_mode_case102 ? 1 : 0)
              << " hmi_stable_policy=" << (hmi_stable_policy ? 1 : 0)
              << " translation_only=" << (translation_only_req ? 1 : 0)
              << " speed_scale_req=" << req_speed_scale
              << " guard_evt_thr=" << cfg_.guard_feedback_event_threshold
              << " guard_lead_thr=" << cfg_.guard_feedback_lead_threshold
              << "\n";
    const double req_trans_norm_case102 = p_delta.head<3>().norm();
    const int active_translation_axes_case102 =
        (std::abs(p_delta[0]) > 1e-9 ? 1 : 0) +
        (std::abs(p_delta[1]) > 1e-9 ? 1 : 0) +
        (std::abs(p_delta[2]) > 1e-9 ? 1 : 0);
    const bool multi_axis_translation_case102 =
        translation_only_req && (active_translation_axes_case102 >= 2);
    const bool x_dominant_translation_case102 =
        translation_only_req &&
        (std::abs(p_delta[0]) >= std::abs(p_delta[1])) &&
        (std::abs(p_delta[0]) >= std::abs(p_delta[2])) &&
        (std::abs(p_delta[0]) > 1e-9);
    auto required_steady_ratio_mid_case102 = [&](double req_dist_m) {
        return RequiredSteadyRatioMid(req_dist_m);
    };
    int runtime_guard_clamp_events = 0;
    double runtime_guard_worst_lead = 0.0;
    arm_->Consume_Runtime_Planner_Guard_Stats(&runtime_guard_clamp_events,
                                              &runtime_guard_worst_lead);
    const bool runtime_guard_stressed_case102 =
        hmi_stable_policy &&
        translation_only_req &&
        runtime_guard_clamp_events >= std::max(1, cfg_.guard_feedback_event_threshold) &&
        std::isfinite(runtime_guard_worst_lead) &&
        runtime_guard_worst_lead >= cfg_.guard_feedback_lead_threshold;
    if (runtime_guard_stressed_case102) {
        std::cout << "[main:case 102] warn runtime_guard_feedback"
                  << " clamp_events=" << runtime_guard_clamp_events
                  << " worst_lead=" << runtime_guard_worst_lead
                  << " thresholds=(" << cfg_.guard_feedback_event_threshold
                  << "," << cfg_.guard_feedback_lead_threshold << ")\n";
    }
    bool segmented_completion_enabled =
        cfg_.segmented_completion_enable &&
        hmi_stable_policy &&
        translation_only_req &&
        !(strict_translation_mode_case102 && cfg_.strict_disable_segmented) &&
        (req_trans_norm_case102 > cfg_.segmented_completion_pos_eps_m) &&
        (cfg_.segmented_always_enable ||
         near_wrist_singular_case102 ||
         req_trans_norm_case102 >= cfg_.segmented_trigger_move_m);
    if (cfg_.force_segmented_near_singular &&
        hmi_stable_policy && translation_only_req && near_wrist_singular_case102 &&
        !segmented_completion_enabled &&
        !(strict_translation_mode_case102 && cfg_.strict_force_disable_segmented) &&
        !(runtime_guard_stressed_case102 && cfg_.guard_feedback_disable_segmented)) {
        segmented_completion_enabled = true;
        std::cout << "[main:case 102] warn segmented_completion_forced_near_singular\n";
    }
    if (segmented_completion_enabled &&
        strict_translation_mode_case102 &&
        (cfg_.strict_force_disable_segmented || cfg_.strict_disable_segmented)) {
        segmented_completion_enabled = false;
        std::cout << "[main:case 102] strict_line: segmented_completion disabled\n";
    }
    if (segmented_completion_enabled &&
        hmi_stable_policy &&
        translation_only_req &&
        cfg_.strict_require_global_lookahead) {
        segmented_completion_enabled = false;
        std::cout << "[main:case 102] global_lookahead: segmented_completion disabled\n";
    }
    if (segmented_completion_enabled &&
        runtime_guard_stressed_case102 &&
        cfg_.guard_feedback_disable_segmented) {
        segmented_completion_enabled = false;
        std::cout << "[main:case 102] runtime_guard: segmented_completion disabled\n";
    }
    if (segmented_completion_enabled && multi_axis_translation_case102) {
        segmented_completion_enabled = false;
        std::cout << "[main:case 102] segmented_completion disabled (multi-axis translation)\n";
    }
    if (segmented_completion_enabled &&
        !near_wrist_singular_case102) {
        segmented_completion_enabled = false;
        std::cout << "[main:case 102] segmented_completion disabled (non-singular)\n";
    }

    Case102PlanResult plan_out;
    PlanReachPriority(q_current,
                      pose,
                      p_delta,
                      allow_joint_fallback,
                      hmi_stable_policy,
                      req_speed_scale,
                      runtime_guard_stressed_case102,
                      true,
                      &plan_out);
    if (plan_out.planning_budget_exhausted) {
        std::cout << "[main:case 102] planning budget exhausted ("
                  << plan_out.planning_budget_ms << "ms)\n";
    }

    // Primary policy is single-shot deterministic MoveL. Segmented completion is
    // a strict fallback path when the direct planner cannot enqueue.
    const Case102PlanResult direct_plan_out = plan_out;
    if (!plan_out.enqueue_ok && segmented_completion_enabled) {
        std::cout << "[main:case 102] segmented_completion fallback: primary_plan_failed\n";
        auto analyze_hw_trajectory = [&](const TimeParameterizationResult& tr,
                                         const Eigen::VectorXd& q_start_hw,
                                         HwTrajectoryDiagnostics* diag) {
            if (!diag) {
                return false;
            }
            *diag = HwTrajectoryDiagnostics();
            diag->q_goal_hw = q_start_hw;
            diag->max_abs_delta_hw.setZero();
            diag->total_variation_hw.setZero();
            diag->flip_variation_hw.setZero();
            diag->sign_flips.setZero();
            diag->worst_tv_over_net = 1.0;
            diag->worst_flip_over_net = 0.0;
            diag->worst_tv_joint = -1;
            diag->worst_flip_joint = -1;
            diag->max_sign_flips = 0;

            if (q_start_hw.size() != 6 || !q_start_hw.allFinite()) {
                return false;
            }
            if (tr.trajectory.points.empty()) {
                return false;
            }

            std::vector<TimedJointTrajectoryPoint> sampled_points;
            const std::vector<TimedJointTrajectoryPoint>* points = &tr.trajectory.points;
            if (tr.ok && tr.trajectory.total_time_s > 0.0) {
                std::string sample_error;
                constexpr double kAuditSampleDtS = 0.004;  // 250Hz dense audit
                if (arm_->SampleTrajectory(tr.trajectory,
                                           kAuditSampleDtS,
                                           &sampled_points,
                                           &sample_error) &&
                    !sampled_points.empty()) {
                    points = &sampled_points;
                }
            }

            Eigen::VectorXd q_prev = q_start_hw;
            Eigen::Array<double, 6, 1> prev_step = Eigen::Array<double, 6, 1>::Zero();
            Eigen::Array<int, 6, 1> has_prev_step = Eigen::Array<int, 6, 1>::Zero();

            for (const auto& pt : *points) {
                if (pt.q_model.v.size() != 6 || !pt.q_model.v.allFinite()) {
                    return false;
                }
                Eigen::VectorXd q_hw;
                try {
                    q_hw = arm_->ModelToHw(pt.q_model.v);
                } catch (...) {
                    return false;
                }
                if (q_hw.size() != 6 || !q_hw.allFinite()) {
                    return false;
                }

                for (int i = 0; i < 6; ++i) {
                    const double step = q_hw[i] - q_prev[i];
                    const double abs_step = std::abs(step);
                    diag->total_variation_hw[i] += abs_step;
                    diag->max_abs_delta_hw[i] =
                        std::max(diag->max_abs_delta_hw[i], std::abs(q_hw[i] - q_start_hw[i]));
                    constexpr double kFlipStepEpsRad = 2e-5;
                    if (abs_step > kFlipStepEpsRad) {
                        if (has_prev_step[i] && prev_step[i] * step < 0.0) {
                            diag->sign_flips[i] += 1;
                            diag->flip_variation_hw[i] +=
                                std::min(std::abs(prev_step[i]), abs_step);
                        }
                        prev_step[i] = step;
                        has_prev_step[i] = 1;
                    }
                }
                q_prev = q_hw;
            }

            diag->q_goal_hw = q_prev;
            for (int i = 0; i < 6; ++i) {
                const double abs_net = std::abs(diag->q_goal_hw[i] - q_start_hw[i]);
                double tv_over_net = 1.0;
                if (abs_net > 2e-3) {
                    tv_over_net = diag->total_variation_hw[i] / abs_net;
                } else {
                    tv_over_net = 1.0 + diag->total_variation_hw[i] / 2e-3;
                }
                tv_over_net = std::min(200.0, tv_over_net);
                if (tv_over_net > diag->worst_tv_over_net) {
                    diag->worst_tv_over_net = tv_over_net;
                    diag->worst_tv_joint = i;
                }
                double flip_over_net = 0.0;
                if (abs_net > 2e-3) {
                    flip_over_net = diag->flip_variation_hw[i] / abs_net;
                } else {
                    flip_over_net = diag->flip_variation_hw[i] / 2e-3;
                }
                if (flip_over_net > diag->worst_flip_over_net) {
                    diag->worst_flip_over_net = flip_over_net;
                    diag->worst_flip_joint = i;
                }
                diag->max_sign_flips = std::max(diag->max_sign_flips, diag->sign_flips[i]);
            }
            return true;
        };
        auto audit_translation_cartesian_time_result =
            [&](const TimeParameterizationResult& tr,
                const Eigen::VectorXd& pose_start,
                const Eigen::VectorXd& pose_target,
                CartesianTranslationAudit* out_audit) {
                if (!out_audit) {
                    return false;
                }
                *out_audit = CartesianTranslationAudit();
                if (pose_start.size() != 6 || pose_target.size() != 6 || !pose_start.allFinite() ||
                    !pose_target.allFinite()) {
                    return false;
                }
                if (tr.trajectory.points.empty()) {
                    return false;
                }

                const Eigen::Vector3d p0 = pose_start.head<3>();
                const Eigen::Vector3d p1 = pose_target.head<3>();
                const Eigen::Vector3d req_delta = p1 - p0;
                const double req_dist = req_delta.norm();
                if (!(req_dist > 1e-9) || !std::isfinite(req_dist)) {
                    return false;
                }

                const Eigen::Vector3d dir = req_delta / req_dist;
                std::vector<TimedJointTrajectoryPoint> sampled_points;
                const std::vector<TimedJointTrajectoryPoint>* points = &tr.trajectory.points;
                if (tr.ok && tr.trajectory.total_time_s > 0.0) {
                    std::string sample_error;
                    constexpr double kAuditSampleDtS = 0.004;  // 250Hz dense audit
                    if (arm_->SampleTrajectory(tr.trajectory,
                                               kAuditSampleDtS,
                                               &sampled_points,
                                               &sample_error) &&
                        !sampled_points.empty()) {
                        points = &sampled_points;
                    }
                }

                double max_line_dev = 0.0;
                Eigen::Vector3d p_last = p0;
                int samples = 1;

                for (const auto& pt : *points) {
                    if (pt.q_model.v.size() != 6 || !pt.q_model.v.allFinite()) {
                        return false;
                    }
                    Eigen::VectorXd q_hw;
                    try {
                        q_hw = arm_->ModelToHw(pt.q_model.v);
                    } catch (...) {
                        return false;
                    }
                    if (q_hw.size() != 6 || !q_hw.allFinite()) {
                        return false;
                    }
                    Eigen::VectorXd pose_hw;
                    try {
                        pose_hw = arm_->Where_Is_Tool(q_hw);
                    } catch (...) {
                        return false;
                    }
                    if (pose_hw.size() != 6 || !pose_hw.allFinite()) {
                        return false;
                    }

                    const Eigen::Vector3d p = pose_hw.head<3>();
                    const Eigen::Vector3d rel = p - p0;
                    const double s = rel.dot(dir);
                    const Eigen::Vector3d p_line = p0 + s * dir;
                    const double line_dev = (p - p_line).norm();
                    max_line_dev = std::max(max_line_dev, line_dev);
                    p_last = p;
                    ++samples;
                }

                const Eigen::Vector3d end_delta = p_last - p0;
                const double end_progress = end_delta.dot(dir);
                const Eigen::Vector3d end_offaxis_vec = end_delta - end_progress * dir;
                out_audit->valid = true;
                out_audit->samples = samples;
                out_audit->req_dist_m = req_dist;
                out_audit->max_line_dev_m = max_line_dev;
                out_audit->end_offaxis_m = end_offaxis_vec.norm();
                out_audit->end_err_m = (end_delta - req_delta).norm();
                out_audit->end_progress_m = end_progress;
                out_audit->start_xyz = p0;
                out_audit->end_xyz = p_last;
                return true;
            };

        const Eigen::VectorXd pose_req = pose + p_delta;
        Eigen::VectorXd pose_step = pose;
        Eigen::VectorXd q_step = q_current;
        Eigen::VectorXd delta_remain = p_delta;
        Case102PlanResult last_ok_step;
        std::vector<Case102PlanResult> segmented_steps;
        std::vector<Eigen::VectorXd> segmented_q_waypoints_hw;
        std::vector<Eigen::VectorXd> segmented_dense_q_waypoints_hw;
        std::vector<double> segmented_dense_pref_durations_s;
        std::vector<double> segmented_step_pref_durations_s;
        segmented_q_waypoints_hw.push_back(q_current);
        segmented_dense_q_waypoints_hw.push_back(q_current);
        int seg_ok = 0;
        bool step_failed = false;

        for (int seg = 0; seg < cfg_.segmented_completion_max_segments; ++seg) {
            if (delta_remain.size() != 6 || !delta_remain.allFinite()) {
                break;
            }
            const double remain_m = delta_remain.head<3>().norm();
            if (remain_m <= cfg_.segmented_completion_pos_eps_m) {
                break;
            }
            Case102PlanResult step_out;
            PlanReachPriority(q_step,
                              pose_step,
                              delta_remain,
                              allow_joint_fallback,
                              hmi_stable_policy,
                              req_speed_scale,
                              runtime_guard_stressed_case102,
                              false,
                              &step_out);
            if (step_out.planning_budget_exhausted) {
                std::cout << "[main:case 102] planning budget exhausted ("
                          << step_out.planning_budget_ms << "ms) seg=" << seg << "\n";
            }
            if (!step_out.enqueue_ok || !step_out.has_preplanned_time_result ||
                step_out.q_goal_hw.size() != 6 || !step_out.q_goal_hw.allFinite()) {
                step_failed = true;
                plan_out = (seg_ok == 0) ? step_out : last_ok_step;
                break;
            }
            last_ok_step = step_out;
            segmented_steps.push_back(step_out);
            segmented_q_waypoints_hw.push_back(step_out.q_goal_hw);
            double step_dt_hint = step_out.selected_plan_total_s;
            if (!(step_dt_hint > 1e-6) &&
                step_out.has_preplanned_time_result &&
                std::isfinite(step_out.preplanned_time_result.report.total_time_s) &&
                step_out.preplanned_time_result.report.total_time_s > 1e-6) {
                step_dt_hint = step_out.preplanned_time_result.report.total_time_s;
            }
            if (!(step_dt_hint > 1e-6)) {
                step_dt_hint = 0.008;
            }
            step_dt_hint *= std::max(1.0, cfg_.segmented_pref_duration_scale);
            segmented_step_pref_durations_s.push_back(step_dt_hint);
            if (step_out.has_preplanned_time_result &&
                !step_out.preplanned_time_result.trajectory.points.empty()) {
                const auto& pts = step_out.preplanned_time_result.trajectory.points;
                double last_t = 0.0;
                bool have_last_t = false;
                for (std::size_t pi = 0; pi < pts.size(); ++pi) {
                    const double this_t = pts[pi].time_from_start_s;
                    if (pi == 0) {
                        last_t = this_t;
                        have_last_t = std::isfinite(last_t);
                        if (!segmented_dense_q_waypoints_hw.empty()) {
                            continue;
                        }
                    }
                    const Eigen::VectorXd q_model_pt = pts[pi].q_model.v;
                    if (q_model_pt.size() != 6 || !q_model_pt.allFinite()) {
                        continue;
                    }
                    Eigen::VectorXd q_hw_pt;
                    try {
                        q_hw_pt = arm_->ModelToHw(q_model_pt);
                    } catch (...) {
                        continue;
                    }
                    if (q_hw_pt.size() != 6 || !q_hw_pt.allFinite()) {
                        continue;
                    }
                    const double jump_inf =
                        segmented_dense_q_waypoints_hw.empty()
                            ? std::numeric_limits<double>::infinity()
                            : (q_hw_pt - segmented_dense_q_waypoints_hw.back())
                                  .cwiseAbs()
                                  .maxCoeff();
                    if (segmented_dense_q_waypoints_hw.empty() || jump_inf > 1e-8) {
                        segmented_dense_q_waypoints_hw.push_back(q_hw_pt);
                        if (segmented_dense_q_waypoints_hw.size() >= 2) {
                            double dt_hint = 0.0;
                            if (have_last_t && std::isfinite(this_t) && std::isfinite(last_t)) {
                                dt_hint = this_t - last_t;
                            }
                            if (!(dt_hint > 1e-6)) {
                                dt_hint = 0.008;
                            }
                            dt_hint *= std::max(1.0, cfg_.segmented_pref_duration_scale);
                            segmented_dense_pref_durations_s.push_back(dt_hint);
                        }
                    }
                    last_t = this_t;
                    have_last_t = std::isfinite(last_t);
                }
            }
            ++seg_ok;
            q_step = step_out.q_goal_hw;
            pose_step = step_out.pose_target_exec;
            delta_remain = pose_req - pose_step;
            delta_remain.tail<3>().setZero();
        }

        if (seg_ok > 0) {
            const double remain_m = delta_remain.head<3>().norm();
            const bool segmented_completed = remain_m <= cfg_.segmented_completion_pos_eps_m;
            const bool require_full_completion =
                strict_translation_mode_case102 ||
                (hmi_stable_policy && translation_only_req);
            if (require_full_completion && !segmented_completed) {
                plan_out = direct_plan_out;
                std::cout << "[main:case 102] segmented_completion reject partial_result"
                          << " seg_ok=" << seg_ok
                          << " remain_m=" << remain_m
                          << " eps_m=" << cfg_.segmented_completion_pos_eps_m
                          << " strict_line=" << (strict_translation_mode_case102 ? 1 : 0)
                          << "\n";
                *out = plan_out;
                return out->enqueue_ok;
            }
            if (step_failed) {
                std::cout << "[main:case 102] segmented_completion failed: seg_ok=" << seg_ok
                          << " remain_m=" << delta_remain.head<3>().norm()
                          << " reason=step_planning_failed\n";
            }
            bool enqueue_ok = false;
            bool used_global_seq = false;
            double enqueue_total_s = 0.0;

            if (segmented_q_waypoints_hw.size() >= 2) {
                std::vector<Eigen::VectorXd> q_seq_src = segmented_q_waypoints_hw;
                std::vector<double> q_seq_pref_durations_s;
                if (cfg_.segmented_use_dense &&
                    segmented_dense_q_waypoints_hw.size() >= 2) {
                    q_seq_src = segmented_dense_q_waypoints_hw;
                    if (cfg_.segmented_use_pref_durations &&
                        segmented_dense_pref_durations_s.size() + 1 == q_seq_src.size()) {
                        q_seq_pref_durations_s = segmented_dense_pref_durations_s;
                    }
                } else if (cfg_.segmented_use_pref_durations &&
                           segmented_step_pref_durations_s.size() + 1 == q_seq_src.size()) {
                    q_seq_pref_durations_s = segmented_step_pref_durations_s;
                }
                constexpr int kMaxSeqKnots = 420;
                if (static_cast<int>(q_seq_src.size()) > kMaxSeqKnots) {
                    std::vector<int> keep_idx;
                    keep_idx.reserve(kMaxSeqKnots);
                    keep_idx.push_back(0);
                    const int interior = kMaxSeqKnots - 2;
                    const int src_n = static_cast<int>(q_seq_src.size());
                    for (int k = 0; k < interior; ++k) {
                        const double alpha =
                            static_cast<double>(k + 1) /
                            static_cast<double>(interior + 1);
                        int idx = static_cast<int>(
                            std::round(alpha * static_cast<double>(src_n - 1)));
                        idx = std::clamp(idx, 1, src_n - 2);
                        keep_idx.push_back(idx);
                    }
                    keep_idx.push_back(src_n - 1);
                    std::sort(keep_idx.begin(), keep_idx.end());
                    keep_idx.erase(std::unique(keep_idx.begin(), keep_idx.end()),
                                   keep_idx.end());

                        std::vector<Eigen::VectorXd> down;
                        down.reserve(kMaxSeqKnots);
                        for (int idx : keep_idx) {
                            down.push_back(q_seq_src[static_cast<std::size_t>(idx)]);
                        }

                        std::vector<double> down_pref_durations_s;
                        if (!q_seq_pref_durations_s.empty() &&
                            q_seq_pref_durations_s.size() + 1 == q_seq_src.size() &&
                            keep_idx.size() >= 2) {
                            down_pref_durations_s.reserve(keep_idx.size() - 1);
                            for (std::size_t ki = 1; ki < keep_idx.size(); ++ki) {
                                const int prev_idx = keep_idx[ki - 1];
                                const int curr_idx = keep_idx[ki];
                                double dt_sum = 0.0;
                                for (int di = prev_idx; di < curr_idx; ++di) {
                                    dt_sum += q_seq_pref_durations_s[static_cast<std::size_t>(di)];
                                }
                                if (!(dt_sum > 1e-6)) {
                                    dt_sum = 0.008 * static_cast<double>(std::max(1, curr_idx - prev_idx));
                                }
                                down_pref_durations_s.push_back(dt_sum);
                            }
                        }
                        q_seq_src.swap(down);
                        if (!q_seq_pref_durations_s.empty()) {
                            q_seq_pref_durations_s.swap(down_pref_durations_s);
                        }
                    }

                    Eigen::MatrixXd q_seq_hw(6, static_cast<int>(q_seq_src.size()));
                    for (std::size_t i = 0; i < q_seq_src.size(); ++i) {
                        q_seq_hw.col(static_cast<int>(i)) = q_seq_src[i];
                    }

                    RobotAppMotionFacade::PlanReport rep_seq;
                    TimeParameterizationResult tr_seq;
                    std::vector<std::unique_ptr<LocalScopedEnvOverride>> seq_env_overrides;
                    std::string seq_backend = "ruckig";
                    if (strict_protocol_mode_case102) {
                        seq_backend = "septic";
                    }
                    if (const char* v = std::getenv("HMI_CASE102_STRICT_CART_BACKEND")) {
                        std::string vv(v);
                        std::transform(vv.begin(), vv.end(), vv.begin(), [](unsigned char c) {
                            return static_cast<char>(std::tolower(c));
                        });
                        if (vv == "septic" || vv == "ruckig" || vv == "quintic") {
                            seq_backend = vv;
                        }
                    }
                    if (hmi_stable_policy && translation_only_req) {
                        const bool seq_enable_knot_velocity =
                            !runtime_guard_stressed_case102;
                        seq_env_overrides.emplace_back(
                            std::make_unique<LocalScopedEnvOverride>("SIMDIAG_JOINT_TIME_BACKEND", seq_backend.c_str()));
                        seq_env_overrides.emplace_back(
                            std::make_unique<LocalScopedEnvOverride>("SIMDIAG_JOINT_TIME_BACKEND_RECOVERY_ENABLE", "0"));
                        if (seq_backend == "ruckig") {
                            seq_env_overrides.emplace_back(
                                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_JOINT_RUCKIG_KNOT_VELOCITY",
                                                                         seq_enable_knot_velocity ? "1" : "0"));
                            seq_env_overrides.emplace_back(
                                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_RUCKIG_ALLOW_ZERO_KNOT_SCALE", "0"));
                            const std::string seq_knot_scale =
                                std::to_string(std::max(cfg_.knot_max_scale_x, cfg_.knot_max_scale_nonx));
                            seq_env_overrides.emplace_back(
                                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_JOINT_RUCKIG_KNOT_MAX_SCALE",
                                                                         seq_knot_scale.c_str()));
                            seq_env_overrides.emplace_back(
                                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_RUCKIG_LOOKAHEAD_FLOOR_RATIO", "0.72"));
                            seq_env_overrides.emplace_back(
                                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_RUCKIG_STOP_FLOOR_RATIO", "0.70"));
                            seq_env_overrides.emplace_back(
                                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_RUCKIG_SPEED_FLOOR_TARGET_RATIO", "0.85"));
                            seq_env_overrides.emplace_back(
                                std::make_unique<LocalScopedEnvOverride>("SIMDIAG_RUCKIG_PREFERRED_SEED_BLEND", "0.35"));
                        }
                        seq_env_overrides.emplace_back(
                            std::make_unique<LocalScopedEnvOverride>("SIMDIAG_CART_CONTINUITY_MIN_KNOT_SCALE", "0.45"));
                    }

                    const auto run_seq_solver =
                        [&](const std::vector<double>* pref_dt,
                            const char* tag,
                            RobotAppMotionFacade::PlanReport* rep_out,
                            TimeParameterizationResult* tr_out) {
                            if (!rep_out || !tr_out) {
                                return false;
                            }
                            const bool ok = arm_->SelfTest_MoveJSequence(
                                q_seq_hw, nullptr, rep_out, tr_out, pref_dt);
                            PrintPlanReport(tag, *rep_out);
                            return ok && tr_out->ok;
                        };

                    const std::vector<double>* seq_pref_durations_ptr =
                        (q_seq_pref_durations_s.size() + 1 == q_seq_src.size())
                            ? &q_seq_pref_durations_s
                            : nullptr;
                    bool seq_ok = run_seq_solver(
                        seq_pref_durations_ptr, "case102_segmented_MoveJSeq", &rep_seq, &tr_seq);
                    bool seq_quality_ok = true;
                    if (seq_ok && tr_seq.ok && translation_only_req) {
                        const bool robust_seq_caps = hmi_stable_policy || translation_only_req;
                        const double seq_cap_v = robust_seq_caps
                                                     ? std::max(cfg_.seq_max_v_ratio, 0.95)
                                                     : cfg_.seq_max_v_ratio;
                        const double seq_cap_a = robust_seq_caps
                                                     ? std::max(cfg_.seq_max_a_ratio, 0.95)
                                                     : cfg_.seq_max_a_ratio;
                        const double seq_cap_j = robust_seq_caps
                                                     ? std::max(cfg_.seq_max_j_ratio, 0.98)
                                                     : cfg_.seq_max_j_ratio;
                        bool seq_dynamic_bad =
                            (std::isfinite(rep_seq.max_v_ratio) &&
                             rep_seq.max_v_ratio > seq_cap_v) ||
                            (std::isfinite(rep_seq.max_a_ratio) &&
                             rep_seq.max_a_ratio > seq_cap_a) ||
                            (std::isfinite(rep_seq.max_j_ratio) &&
                             rep_seq.max_j_ratio > seq_cap_j);
                        if (seq_dynamic_bad && robust_seq_caps) {
                            std::vector<double> stretched_pref_durations_s;
                            const std::size_t seg_count =
                                q_seq_src.size() > 1 ? q_seq_src.size() - 1 : 0;
                            if (seg_count > 0) {
                                const double mean_dt =
                                    (tr_seq.report.total_time_s > 1e-6)
                                        ? (tr_seq.report.total_time_s / static_cast<double>(seg_count))
                                        : 0.008;
                                if (q_seq_pref_durations_s.size() + 1 == q_seq_src.size()) {
                                    stretched_pref_durations_s = q_seq_pref_durations_s;
                                } else {
                                    stretched_pref_durations_s.assign(
                                        seg_count, std::max(0.004, mean_dt));
                                }

                                const double sv =
                                    (std::isfinite(rep_seq.max_v_ratio) && seq_cap_v > 1e-6)
                                        ? (rep_seq.max_v_ratio / seq_cap_v)
                                        : 1.0;
                                const double sa =
                                    (std::isfinite(rep_seq.max_a_ratio) && seq_cap_a > 1e-6)
                                        ? std::sqrt(rep_seq.max_a_ratio / seq_cap_a)
                                        : 1.0;
                                const double sj =
                                    (std::isfinite(rep_seq.max_j_ratio) && seq_cap_j > 1e-6)
                                        ? std::cbrt(rep_seq.max_j_ratio / seq_cap_j)
                                        : 1.0;
                                const double stretch = std::clamp(
                                    1.05 * std::max({sv, sa, sj}), 1.02, 2.50);
                                if (stretch > 1.01) {
                                    for (double& dt_hint : stretched_pref_durations_s) {
                                        dt_hint *= stretch;
                                    }
                                    std::cout << "[main:case 102] segmented_completion global_seq: retry_with_time_stretch"
                                              << " stretch=" << stretch
                                              << " max(v,a,j)=(" << rep_seq.max_v_ratio
                                              << "," << rep_seq.max_a_ratio
                                              << "," << rep_seq.max_j_ratio << ")\n";
                                    RobotAppMotionFacade::PlanReport rep_seq_retry;
                                    TimeParameterizationResult tr_seq_retry;
                                    const bool retry_ok = run_seq_solver(
                                        &stretched_pref_durations_s,
                                        "case102_segmented_MoveJSeq_retry",
                                        &rep_seq_retry,
                                        &tr_seq_retry);
                                    if (retry_ok) {
                                        rep_seq = rep_seq_retry;
                                        tr_seq = std::move(tr_seq_retry);
                                        seq_dynamic_bad =
                                            (std::isfinite(rep_seq.max_v_ratio) &&
                                             rep_seq.max_v_ratio > seq_cap_v) ||
                                            (std::isfinite(rep_seq.max_a_ratio) &&
                                             rep_seq.max_a_ratio > seq_cap_a) ||
                                            (std::isfinite(rep_seq.max_j_ratio) &&
                                             rep_seq.max_j_ratio > seq_cap_j);
                                    }
                                }
                            }
                        }
                        if (seq_dynamic_bad) {
                            seq_quality_ok = false;
                            std::cout << "[main:case 102] segmented_completion reject global_seq: dynamic_ratio"
                                      << " max_v=" << rep_seq.max_v_ratio
                                      << " max_a=" << rep_seq.max_a_ratio
                                      << " max_j=" << rep_seq.max_j_ratio
                                      << " caps=(" << seq_cap_v
                                      << "," << seq_cap_a
                                      << "," << seq_cap_j << ")\n";
                        }
                    }
                    if (seq_ok && tr_seq.ok && translation_only_req && seq_quality_ok) {
                        HwTrajectoryDiagnostics seq_diag;
                        if (analyze_hw_trajectory(tr_seq, q_current, &seq_diag)) {
                            const bool seq_oscillation_bad =
                                ((seq_diag.worst_tv_over_net > cfg_.seq_max_tv_over_net) &&
                                 (seq_diag.max_sign_flips >= cfg_.seq_max_sign_flips) &&
                                 (seq_diag.worst_flip_over_net > 0.10)) ||
                                ((seq_diag.max_sign_flips > (cfg_.seq_max_sign_flips + 1)) &&
                                 (seq_diag.worst_flip_over_net > 0.20));
                            if (seq_oscillation_bad) {
                                seq_quality_ok = false;
                                std::cout << "[main:case 102] segmented_completion reject global_seq: oscillation"
                                          << " worst_tv_over_net=" << seq_diag.worst_tv_over_net
                                          << " max_sign_flips=" << seq_diag.max_sign_flips
                                          << " worst_flip_over_net=" << seq_diag.worst_flip_over_net
                                          << " limits=(" << cfg_.seq_max_tv_over_net
                                          << "," << cfg_.seq_max_sign_flips << ")"
                                          << " worst_joint=J"
                                          << ((seq_diag.worst_tv_joint >= 0)
                                                  ? (seq_diag.worst_tv_joint + 1)
                                                  : 0)
                                          << "\n";
                            }
                        } else {
                            seq_quality_ok = false;
                            std::cout << "[main:case 102] segmented_completion reject global_seq: analyze_hw_trajectory_failed\n";
                        }
                    }
                    if (seq_ok && tr_seq.ok && translation_only_req && seq_quality_ok) {
                        CartesianTranslationAudit seq_cart_audit;
                        const bool audit_ok = audit_translation_cartesian_time_result(
                            tr_seq, pose, pose_step, &seq_cart_audit);
                        if (!audit_ok || !seq_cart_audit.valid) {
                            seq_quality_ok = false;
                            std::cout << "[main:case 102] segmented_completion reject global_seq: cart_audit_failed\n";
                        } else {
                            const double line_dev_limit = cfg_.cart_line_dev_limit_m;
                            const double offaxis_limit = cfg_.cart_end_offaxis_limit_m;
                            const double end_err_limit = cfg_.cart_end_err_limit_m;
                            const double speed_ripple_limit = cfg_.cart_speed_ripple_mid_max;
                            const double speed_ripple_hard_limit =
                                std::max(speed_ripple_limit * 2.5,
                                         speed_ripple_limit + 0.010);
                            const double seq_steady_ratio_req =
                                required_steady_ratio_mid_case102(seq_cart_audit.req_dist_m);
                            const bool seq_ripple_gate_active =
                                std::isfinite(seq_cart_audit.speed_steady_ratio_mid) &&
                                (seq_cart_audit.speed_steady_ratio_mid >= seq_steady_ratio_req);
                            if (seq_ripple_gate_active &&
                                std::isfinite(seq_cart_audit.speed_ripple_mid) &&
                                seq_cart_audit.speed_ripple_mid > speed_ripple_limit) {
                                std::vector<double> ripple_pref_dt_s;
                                if (q_seq_pref_durations_s.size() + 1 == q_seq_src.size()) {
                                    ripple_pref_dt_s = q_seq_pref_durations_s;
                                } else if (tr_seq.trajectory.points.size() >= 2) {
                                    ripple_pref_dt_s.reserve(tr_seq.trajectory.points.size() - 1);
                                    for (std::size_t k = 1; k < tr_seq.trajectory.points.size(); ++k) {
                                        const double dt_hint =
                                            tr_seq.trajectory.points[k].time_from_start_s -
                                            tr_seq.trajectory.points[k - 1].time_from_start_s;
                                        ripple_pref_dt_s.push_back(std::max(1e-4, dt_hint));
                                    }
                                }
                                if (ripple_pref_dt_s.size() + 1 == q_seq_src.size()) {
                                    const double ratio =
                                        seq_cart_audit.speed_ripple_mid /
                                        std::max(1e-4, speed_ripple_limit);
                                    const double stretch =
                                        std::clamp(1.03 * std::sqrt(std::max(1.0, ratio)),
                                                   1.04,
                                                   1.60);
                                    for (double& dt_hint : ripple_pref_dt_s) {
                                        dt_hint = std::max(1e-4, dt_hint * stretch);
                                    }
                                    RobotAppMotionFacade::PlanReport rep_seq_ripple;
                                    TimeParameterizationResult tr_seq_ripple;
                                    const bool ripple_retry_ok = run_seq_solver(
                                        &ripple_pref_dt_s,
                                        "case102_segmented_MoveJSeq_ripple_retry",
                                        &rep_seq_ripple,
                                        &tr_seq_ripple);
                                    if (ripple_retry_ok) {
                                        CartesianTranslationAudit audit_ripple;
                                        const bool audit_ripple_ok =
                                            audit_translation_cartesian_time_result(
                                                tr_seq_ripple,
                                                pose,
                                                pose_step,
                                                &audit_ripple) &&
                                            audit_ripple.valid;
                                        if (audit_ripple_ok) {
                                            const bool geometry_ok =
                                                audit_ripple.max_line_dev_m <= line_dev_limit &&
                                                audit_ripple.end_offaxis_m <= offaxis_limit &&
                                                audit_ripple.end_err_m <= end_err_limit;
                                            const bool ripple_improved =
                                                std::isfinite(audit_ripple.speed_ripple_mid) &&
                                                (audit_ripple.speed_ripple_mid <= speed_ripple_limit ||
                                                 audit_ripple.speed_ripple_mid <=
                                                     0.90 * seq_cart_audit.speed_ripple_mid);
                                            const bool cv_not_worse =
                                                (!std::isfinite(seq_cart_audit.speed_cv_mid) ||
                                                 !std::isfinite(audit_ripple.speed_cv_mid) ||
                                                 (audit_ripple.speed_cv_mid <=
                                                  std::max(seq_cart_audit.speed_cv_mid * 1.10 + 0.01,
                                                           cfg_.cart_speed_cv_mid_max * 1.35)));
                                            if (geometry_ok && ripple_improved && cv_not_worse) {
                                                rep_seq = rep_seq_ripple;
                                                tr_seq = std::move(tr_seq_ripple);
                                                seq_cart_audit = audit_ripple;
                                                std::cout
                                                    << "[main:case 102] segmented_completion info global_seq: ripple_retry_promoted"
                                                    << " ripple_mid=" << seq_cart_audit.speed_ripple_mid
                                                    << " stretch=" << stretch << "\n";
                                            }
                                        }
                                    }
                                }
                            }
                            const bool bad_line =
                                seq_cart_audit.max_line_dev_m > line_dev_limit;
                            const bool bad_offaxis =
                                seq_cart_audit.end_offaxis_m > offaxis_limit;
                            const bool bad_end =
                                seq_cart_audit.end_err_m > end_err_limit;
                            const bool bad_ripple_hard =
                                seq_ripple_gate_active &&
                                std::isfinite(seq_cart_audit.speed_ripple_mid) &&
                                seq_cart_audit.speed_ripple_mid > speed_ripple_hard_limit;
                            const bool bad_steady_ratio =
                                (seq_cart_audit.req_dist_m >= 0.06) &&
                                (!std::isfinite(seq_cart_audit.speed_steady_ratio_mid) ||
                                 seq_cart_audit.speed_steady_ratio_mid < seq_steady_ratio_req);
                            if (bad_line || bad_offaxis || bad_end || bad_steady_ratio ||
                                bad_ripple_hard) {
                                seq_quality_ok = false;
                                std::cout
                                    << "[main:case 102] segmented_completion reject global_seq: cart_audit"
                                    << " req_dist_m=" << seq_cart_audit.req_dist_m
                                    << " max_line_dev_m=" << seq_cart_audit.max_line_dev_m
                                    << " end_offaxis_m=" << seq_cart_audit.end_offaxis_m
                                    << " end_err_m=" << seq_cart_audit.end_err_m
                                    << " speed_ripple_mid=" << seq_cart_audit.speed_ripple_mid
                                    << " speed_steady_ratio_mid=" << seq_cart_audit.speed_steady_ratio_mid
                                    << " speed_steady_ratio_req=" << seq_steady_ratio_req
                                    << " limits=(" << line_dev_limit << "," << offaxis_limit
                                    << "," << end_err_limit << ","
                                    << speed_ripple_hard_limit << ")\n";
                            } else if (seq_ripple_gate_active &&
                                       std::isfinite(seq_cart_audit.speed_ripple_mid) &&
                                       seq_cart_audit.speed_ripple_mid > speed_ripple_limit) {
                                std::cout
                                    << "[main:case 102] segmented_completion warn global_seq: speed_ripple_mid="
                                    << seq_cart_audit.speed_ripple_mid
                                    << " > " << speed_ripple_limit << "\n";
                            }
                        }
                    }

                    if (seq_ok && tr_seq.ok && seq_quality_ok &&
                        arm_->Enqueue_Preplanned_TimeResult(tr_seq, "case102_segmented_MoveJSeq")) {
                    enqueue_ok = true;
                    used_global_seq = true;
                    enqueue_total_s = tr_seq.report.total_time_s;
                }
            }

            const bool segmented_step_fallback_enabled =
                cfg_.segmented_step_fallback &&
                !translation_only_req &&
                !(strict_protocol_mode_case102 && translation_only_req) &&
                !(cfg_.strict_require_global_lookahead && translation_only_req);
            if (cfg_.segmented_step_fallback && !segmented_step_fallback_enabled) {
                std::cout << "[main:case 102] translation_only/strict_protocol/global_lookahead:"
                          << " segmented step_fallback disabled\n";
            }
            if (!enqueue_ok && segmented_step_fallback_enabled) {
                bool all_seg_enqueued = true;
                double seg_total_s = 0.0;
                for (std::size_t i = 0; i < segmented_steps.size(); ++i) {
                    const auto& step = segmented_steps[i];
                    if (!step.has_preplanned_time_result) {
                        all_seg_enqueued = false;
                        break;
                    }
                    const std::string label =
                        "case102_segmented_step_" + std::to_string(i);
                    if (!arm_->Enqueue_Preplanned_TimeResult(step.preplanned_time_result,
                                                             label)) {
                        all_seg_enqueued = false;
                        break;
                    }
                    if (step.selected_plan_total_s > 0.0 &&
                        std::isfinite(step.selected_plan_total_s)) {
                        seg_total_s += step.selected_plan_total_s;
                    }
                }
                if (all_seg_enqueued) {
                    enqueue_ok = true;
                    enqueue_total_s = seg_total_s;
                } else {
                    arm_->Stop_Motion();
                    arm_->SyncToFeedbackIdle(q_current, true);
                }
            } else if (!enqueue_ok) {
                std::cout << "[main:case 102] segmented_completion global_seq_required: "
                          << "step_fallback_disabled\n";
            }

            if (enqueue_ok) {
                plan_out = last_ok_step;
                plan_out.enqueue_ok = true;
                plan_out.preplanned_enqueued = true;
                plan_out.has_preplanned_time_result = false;
                plan_out.pose_target_req = pose_req;
                plan_out.pose_target_exec = pose_step;
                plan_out.q_goal_hw = segmented_q_waypoints_hw.back();
                if (enqueue_total_s > 0.0) {
                    plan_out.selected_plan_total_s = enqueue_total_s;
                }
                if (seg_ok > 1) {
                    plan_out.selected_path =
                        used_global_seq
                            ? ("MoveL_segx" + std::to_string(seg_ok) + "_global_seq")
                            : ("MoveL_segx" + std::to_string(seg_ok) +
                               "_step_fallback");
                }
                std::cout << "[main:case 102] segmented_completion seg_ok=" << seg_ok
                          << " seg_max=" << cfg_.segmented_completion_max_segments
                          << " remain_m=" << delta_remain.head<3>().norm()
                          << " mode=" << (used_global_seq ? "global_seq"
                                                          : "step_fallback")
                          << " target_req=" << pose_req.transpose()
                          << " target_exec=" << pose_step.transpose() << "\n";
            } else {
                plan_out = direct_plan_out;
                std::cout << "[main:case 102] segmented_completion enqueue_failed: seg_ok="
                          << seg_ok
                          << " remain_m=" << delta_remain.head<3>().norm() << "\n";
            }
        }
    }

    *out = plan_out;
    return out->enqueue_ok;
}

bool Case102Planner::PlanOnly(const Case102PlanRequest& req,
                              bool runtime_guard_stressed,
                              Case102PlanResult* out) {
    if (!out || arm_ == nullptr) {
        return false;
    }
    *out = Case102PlanResult();
    if (req.q_current_hw.size() != 6 || req.pose_current.size() != 6 ||
        req.base_delta.size() != 6 || !req.q_current_hw.allFinite() ||
        !req.pose_current.allFinite() || !req.base_delta.allFinite()) {
        return false;
    }
    scale_hint_ = 1.0;
    return PlanReachPriority(req.q_current_hw,
                             req.pose_current,
                             req.base_delta,
                             req.allow_joint_fallback,
                             req.hmi_stable_policy,
                             req.speed_scale,
                             runtime_guard_stressed,
                             false,
                             out);
}

}  // namespace robot
