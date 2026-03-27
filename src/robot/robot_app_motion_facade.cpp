#include "robot/robot_app_motion_facade.hpp"

#include <pinocchio/spatial/log.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace robot {
namespace {

constexpr int kDof = 6;

double Clamp(double x, double lo, double hi) {
    return std::max(lo, std::min(hi, x));
}

double ClampControlDt(double dt_input, double dt_nominal) {
    const double dt_nom = (dt_nominal > 1e-6 && std::isfinite(dt_nominal)) ? dt_nominal : 0.008;
    const double dt_raw = (dt_input > 0.0 && std::isfinite(dt_input)) ? dt_input : dt_nom;
    return Clamp(dt_raw, 0.5 * dt_nom, 2.5 * dt_nom);
}

std::string DefaultLabel(const std::string& prefix) {
    return prefix;
}

double GetEnvDoubleOrDefault(const char* key, double default_value) {
    const char* value = std::getenv(key);
    if (value == nullptr || *value == '\0') {
        return default_value;
    }
    try {
        return std::stod(std::string(value));
    } catch (...) {
        return default_value;
    }
}

int GetEnvIntOrDefault(const char* key, int default_value) {
    const char* value = std::getenv(key);
    if (value == nullptr || *value == '\0') {
        return default_value;
    }
    try {
        return std::stoi(std::string(value));
    } catch (...) {
        return default_value;
    }
}

bool GetEnvBoolOrDefault(const char* key, bool default_value) {
    const char* value = std::getenv(key);
    if (value == nullptr || *value == '\0') {
        return default_value;
    }
    if (!std::strcmp(value, "1") ||
        !std::strcmp(value, "true") ||
        !std::strcmp(value, "TRUE") ||
        !std::strcmp(value, "yes") ||
        !std::strcmp(value, "YES")) {
        return true;
    }
    if (!std::strcmp(value, "0") ||
        !std::strcmp(value, "false") ||
        !std::strcmp(value, "FALSE") ||
        !std::strcmp(value, "no") ||
        !std::strcmp(value, "NO")) {
        return false;
    }
    return default_value;
}

const char* TimeBackendName(TimeParameterizationBackend backend) {
    switch (backend) {
        case TimeParameterizationBackend::Quintic:
            return "quintic";
        case TimeParameterizationBackend::Septic:
            return "septic";
        case TimeParameterizationBackend::Ruckig:
            return "ruckig";
    }
    return "unknown";
}

bool TryGetDiagnosticCartesianTimeBackend(TimeParameterizationBackend* backend) {
    if (backend == nullptr) {
        return false;
    }
    const char* raw = std::getenv("SIMDIAG_CART_TIME_BACKEND");
    if (raw == nullptr || raw[0] == '\0') {
        raw = std::getenv("SIMDIAG_TIME_BACKEND");
    }
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }

    std::string name(raw);
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (name == "quintic") {
        *backend = TimeParameterizationBackend::Quintic;
        return true;
    }
    if (name == "septic") {
        *backend = TimeParameterizationBackend::Septic;
        return true;
    }
    if (name == "ruckig") {
        *backend = TimeParameterizationBackend::Ruckig;
        return true;
    }
    return false;
}

bool GetDiagnosticRuckigDurationSeedEnabled() {
    const char* raw = std::getenv("SIMDIAG_RUCKIG_DURATION_SEED");
    if (raw == nullptr || raw[0] == '\0') {
        return true;
    }
    return raw[0] != '0';
}

TimeParameterizerConfig MakeMultiKnotJointSmoothTimeConfig(const TimeParameterizerConfig& base,
                                                           std::size_t knot_count) {
    TimeParameterizerConfig cfg = base;
    if (knot_count == 2) {
        // For single-step PTP (2 knots), prefer an S-curve profile by default to
        // reduce start/stop vibration on real hardware.
        cfg.backend = TimeParameterizationBackend::Septic;
        cfg.ruckig_enable_knot_velocity = false;
        cfg.septic_use_ruckig_duration_seed = true;
        cfg.segment_safety_scale = std::max(cfg.segment_safety_scale, 1.22);
        cfg.min_segment_duration_s = std::max(cfg.min_segment_duration_s, 0.016);
        cfg.ruckig_velocity_limit_scale = std::min(cfg.ruckig_velocity_limit_scale, 0.90);
        cfg.ruckig_acceleration_limit_scale = std::min(cfg.ruckig_acceleration_limit_scale, 0.65);
        cfg.ruckig_jerk_limit_scale = std::min(cfg.ruckig_jerk_limit_scale, 0.45);
    }
    if (knot_count > 2) {
        auto parse_backend = [](const std::string& raw, TimeParameterizationBackend* out) {
            if (out == nullptr) return false;
            std::string name = raw;
            std::transform(name.begin(), name.end(), name.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (name == "quintic") {
                *out = TimeParameterizationBackend::Quintic;
                return true;
            }
            if (name == "septic") {
                *out = TimeParameterizationBackend::Septic;
                return true;
            }
            if (name == "ruckig") {
                *out = TimeParameterizationBackend::Ruckig;
                return true;
            }
            return false;
        };
        TimeParameterizationBackend joint_backend = TimeParameterizationBackend::Ruckig;
        const char* joint_backend_env = std::getenv("SIMDIAG_JOINT_TIME_BACKEND");
        if (joint_backend_env != nullptr && joint_backend_env[0] != '\0') {
            TimeParameterizationBackend parsed = joint_backend;
            if (parse_backend(std::string(joint_backend_env), &parsed)) {
                joint_backend = parsed;
            }
        } else {
            TimeParameterizationBackend diag_backend = TimeParameterizationBackend::Ruckig;
            if (TryGetDiagnosticCartesianTimeBackend(&diag_backend)) {
                joint_backend = diag_backend;
            }
        }
        cfg.backend = joint_backend;
        cfg.ruckig_enable_knot_velocity = (cfg.backend == TimeParameterizationBackend::Ruckig);
        cfg.septic_use_ruckig_duration_seed = GetDiagnosticRuckigDurationSeedEnabled();
        cfg.segment_safety_scale = std::max(cfg.segment_safety_scale, 1.10);
        cfg.min_segment_duration_s = std::max(cfg.min_segment_duration_s, 0.006);
        cfg.ruckig_velocity_limit_scale = std::min(cfg.ruckig_velocity_limit_scale, 0.95);
        cfg.ruckig_acceleration_limit_scale = std::min(cfg.ruckig_acceleration_limit_scale, 0.88);
        cfg.ruckig_jerk_limit_scale = std::min(cfg.ruckig_jerk_limit_scale, 0.82);
        cfg.ruckig_knot_velocity_max_scale = std::min(cfg.ruckig_knot_velocity_max_scale, 0.85);
        cfg.ruckig_enable_knot_velocity =
            GetEnvBoolOrDefault("SIMDIAG_JOINT_RUCKIG_KNOT_VELOCITY", cfg.ruckig_enable_knot_velocity);
        cfg.ruckig_knot_velocity_max_scale = Clamp(
            GetEnvDoubleOrDefault("SIMDIAG_JOINT_RUCKIG_KNOT_MAX_SCALE", cfg.ruckig_knot_velocity_max_scale),
            0.0, 1.0);
    }
    return cfg;
}

TimeParameterizerConfig BuildAlternateBackendTimeConfig(const TimeParameterizerConfig& base_cfg) {
    TimeParameterizerConfig alt = base_cfg;
    if (base_cfg.backend == TimeParameterizationBackend::Ruckig) {
        alt.backend = TimeParameterizationBackend::Septic;
        alt.ruckig_enable_knot_velocity = false;
        alt.septic_use_ruckig_duration_seed = true;
    } else {
        alt.backend = TimeParameterizationBackend::Ruckig;
        alt.ruckig_enable_knot_velocity = true;
        alt.ruckig_knot_velocity_max_scale =
            std::clamp(std::max(base_cfg.ruckig_knot_velocity_max_scale, 0.15), 0.0, 1.0);
    }
    return alt;
}

void LogCartPlanMessage(bool enabled, int level, int threshold, const std::string& msg) {
    if (!enabled || level < threshold) {
        return;
    }
    std::cerr << msg << std::endl;
}

bool IsRunning(const MotionExecutorSnapshot& snapshot) {
    return snapshot.state == MotionExecutorState::Running && snapshot.active_motion_id != 0;
}

struct ArcGeometry {
    Eigen::Vector3d center{Eigen::Vector3d::Zero()};
    Eigen::Vector3d normal{Eigen::Vector3d::UnitZ()};
    Eigen::Vector3d radial0{Eigen::Vector3d::UnitX()};
    double radius{0.0};
    double sweep_rad{0.0};
};

bool BuildArcGeometry(const Eigen::Vector3d& p0,
                      const Eigen::Vector3d& p1,
                      const Eigen::Vector3d& p2,
                      ArcGeometry* out,
                      std::string* error) {
    if (out == nullptr) {
        if (error) *error = "BuildArcGeometry output pointer is null.";
        return false;
    }

    const Eigen::Vector3d a = p1 - p0;
    const Eigen::Vector3d b = p2 - p0;
    const Eigen::Vector3d n = a.cross(b);
    const double n_norm2 = n.squaredNorm();
    if (!(n_norm2 > 1e-12)) {
        if (error) *error = "Arc points are collinear or too close.";
        return false;
    }

    const double a2 = a.squaredNorm();
    const double b2 = b.squaredNorm();
    const Eigen::Vector3d center =
        p0 + (b2 * (n.cross(a)) + a2 * (b.cross(n))) / (2.0 * n_norm2);

    const Eigen::Vector3d r0 = p0 - center;
    const Eigen::Vector3d r1 = p1 - center;
    const Eigen::Vector3d r2 = p2 - center;
    const double radius = r0.norm();
    if (!(radius > 1e-9) || std::abs(r1.norm() - radius) > 1e-4 || std::abs(r2.norm() - radius) > 1e-4) {
        if (error) *error = "Arc points do not define a stable common radius.";
        return false;
    }

    const Eigen::Vector3d normal = n.normalized();
    const auto signed_angle = [&](const Eigen::Vector3d& u, const Eigen::Vector3d& v) {
        const double s = normal.dot(u.cross(v));
        const double c = u.dot(v);
        return std::atan2(s, c);
    };

    double a01 = signed_angle(r0, r1);
    double a02 = signed_angle(r0, r2);
    if (a01 >= 0.0 && a02 < a01) a02 += 2.0 * M_PI;
    if (a01 < 0.0 && a02 > a01) a02 -= 2.0 * M_PI;

    out->center = center;
    out->normal = normal;
    out->radial0 = r0;
    out->radius = radius;
    out->sweep_rad = a02;
    return true;
}

pinocchio::SE3 InterpolateArcPose(const ArcGeometry& arc,
                                  const pinocchio::SE3& T0,
                                  const pinocchio::SE3& T2,
                                  double s) {
    Eigen::AngleAxisd aa(s * arc.sweep_rad, arc.normal);
    const Eigen::Vector3d p = arc.center + aa.toRotationMatrix() * arc.radial0;
    const Eigen::Vector3d rot_vec = pinocchio::log3(T0.rotation().transpose() * T2.rotation());
    const Eigen::Matrix3d R = T0.rotation() * pinocchio::exp3(s * rot_vec);
    return pinocchio::SE3(R, p);
}

void RegularizeMonotonicJointPath(JointPath* path) {
    if (path == nullptr || path->q_knots.size() < 5) {
        return;
    }

    const int dof = path->q_knots.front().size();
    const int knot_count = static_cast<int>(path->q_knots.size());
    for (int j = 0; j < dof; ++j) {
        double total_variation = 0.0;
        int sign_flips = 0;
        double max_step = 0.0;
        double prev_step = path->q_knots[1].v[j] - path->q_knots[0].v[j];
        total_variation += std::abs(prev_step);
        max_step = std::abs(prev_step);
        for (int i = 2; i < knot_count; ++i) {
            const double step = path->q_knots[i].v[j] - path->q_knots[i - 1].v[j];
            total_variation += std::abs(step);
            max_step = std::max(max_step, std::abs(step));
            if (std::abs(prev_step) > 1e-9 && std::abs(step) > 1e-9 && prev_step * step < 0.0) {
                ++sign_flips;
            }
            prev_step = step;
        }

        const double start = path->q_knots.front().v[j];
        const double end = path->q_knots.back().v[j];
        const double net_motion = end - start;
        const double abs_net = std::abs(net_motion);
        const double tv_over_net = total_variation / std::max(1e-9, abs_net);

        const bool smooth =
            sign_flips <= 1 &&
            abs_net >= 5e-3 &&
            total_variation >= 5e-3 &&
            tv_over_net <= 1.2 &&
            max_step >= 5e-4;
        if (!smooth) {
            continue;
        }

        std::vector<double> original(static_cast<std::size_t>(knot_count));
        std::vector<double> filtered(static_cast<std::size_t>(knot_count));
        for (int i = 0; i < knot_count; ++i) {
            original[static_cast<std::size_t>(i)] = path->q_knots[i].v[j];
            filtered[static_cast<std::size_t>(i)] = original[static_cast<std::size_t>(i)];
        }

        constexpr double kAlpha = 0.35;
        for (int iter = 0; iter < 4; ++iter) {
            std::vector<double> next = filtered;
            for (int i = 1; i < knot_count - 1; ++i) {
                const double local_avg =
                    0.5 * (filtered[static_cast<std::size_t>(i - 1)] + filtered[static_cast<std::size_t>(i + 1)]);
                double candidate =
                    filtered[static_cast<std::size_t>(i)] + kAlpha * (local_avg - filtered[static_cast<std::size_t>(i)]);
                const double lo = std::min(filtered[static_cast<std::size_t>(i - 1)],
                                           filtered[static_cast<std::size_t>(i + 1)]);
                const double hi = std::max(filtered[static_cast<std::size_t>(i - 1)],
                                           filtered[static_cast<std::size_t>(i + 1)]);
                candidate = Clamp(candidate, lo, hi);
                next[static_cast<std::size_t>(i)] = candidate;
            }
            filtered.swap(next);
        }

        const double max_allowed_offset = std::max(3e-4, 0.08 * abs_net);
        for (int i = 1; i < knot_count - 1; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double adjusted =
                original[idx] + Clamp(filtered[idx] - original[idx], -max_allowed_offset, max_allowed_offset);
            const double lo = std::min(path->q_knots[i - 1].v[j], path->q_knots[i + 1].v[j]);
            const double hi = std::max(path->q_knots[i - 1].v[j], path->q_knots[i + 1].v[j]);
            path->q_knots[i].v[j] = Clamp(adjusted, lo, hi);
        }
        path->q_knots.front().v[j] = start;
        path->q_knots.back().v[j] = end;
    }
}

void SimplifyJointPathByInterpolationError(const ForwardKinematicsService& fk,
                                           const std::vector<pinocchio::SE3>& reference_poses,
                                           JointPath* path,
                                           double max_interp_error_rad,
                                           double max_tcp_pos_error_m,
                                           double max_tcp_rot_error_rad,
                                           std::size_t min_points_to_keep) {
    if (path == nullptr || path->q_knots.size() < 3) {
        return;
    }

    const int dof = path->q_knots.front().size();
    if (!(max_interp_error_rad > 0.0) || !(max_tcp_pos_error_m > 0.0) || !(max_tcp_rot_error_rad > 0.0)) {
        return;
    }
    if (reference_poses.size() != path->q_knots.size()) {
        return;
    }

    std::vector<QModel> simplified;
    simplified.reserve(path->q_knots.size());
    simplified.push_back(path->q_knots.front());

    std::size_t anchor = 0;
    while (anchor + 1 < path->q_knots.size()) {
        std::size_t best_next = anchor + 1;
        for (std::size_t candidate = anchor + 2; candidate < path->q_knots.size(); ++candidate) {
            bool within_tol = true;
            const double denom = static_cast<double>(candidate - anchor);
            for (std::size_t mid = anchor + 1; mid < candidate && within_tol; ++mid) {
                const double alpha = static_cast<double>(mid - anchor) / denom;
                Eigen::VectorXd q_interp(dof);
                for (int j = 0; j < dof; ++j) {
                    q_interp[j] =
                        (1.0 - alpha) * path->q_knots[anchor].v[j] + alpha * path->q_knots[candidate].v[j];
                    const double err = std::abs(path->q_knots[mid].v[j] - q_interp[j]);
                    if (err > max_interp_error_rad) {
                        within_tol = false;
                        break;
                    }
                }
                if (!within_tol) {
                    break;
                }

                pinocchio::SE3 T_interp;
                std::string fk_error;
                if (!fk.ComputeTcpPose(QModel(q_interp), &T_interp, &fk_error)) {
                    within_tol = false;
                    break;
                }
                const pinocchio::SE3& T_ref = reference_poses[mid];
                const double pos_err = (T_ref.translation() - T_interp.translation()).norm();
                const double rot_err = pinocchio::log3(T_ref.rotation().transpose() * T_interp.rotation()).norm();
                if (pos_err > max_tcp_pos_error_m || rot_err > max_tcp_rot_error_rad) {
                    within_tol = false;
                    break;
                }
            }
            if (!within_tol) {
                break;
            }
            best_next = candidate;
        }
        const std::size_t remaining_source = path->q_knots.size() - (best_next + 1);
        const std::size_t remaining_required =
            (min_points_to_keep > simplified.size()) ? (min_points_to_keep - simplified.size()) : 0u;
        if (remaining_required > 0 && remaining_source + 1 < remaining_required) {
            best_next = anchor + 1;
        }

        simplified.push_back(path->q_knots[best_next]);
        anchor = best_next;
    }

    path->q_knots.swap(simplified);
}

}  // namespace

RobotAppMotionFacade::RobotAppMotionFacade(RobotArmType type,
                                           RotationRepresentationType rot_type,
                                           double control_cycle_s,
                                           const Eigen::VectorXd&,
                                           const Eigen::VectorXd&,
                                           const Eigen::VectorXd&,
                                           const Eigen::VectorXd& qmax_in,
                                           const Eigen::VectorXd& qmin_in,
                                           const Eigen::VectorXd& vmax_in,
                                           const Eigen::Matrix4d&,
                                           const Eigen::Matrix4d& tool_to_wrist)
    : system_(kDof),
      type_(type),
      dt_(control_cycle_s) {
    cfg_ = MakeDefaultRobotControlSystemConfig(std::string());
    cfg_.rotation_representation = rot_type;
    if (qmax_in.size() == kDof) cfg_.joint_limits.q_max = qmax_in;
    if (qmin_in.size() == kDof) cfg_.joint_limits.q_min = qmin_in;
    if (vmax_in.size() == kDof) cfg_.joint_limits.v_max = vmax_in;
    cfg_.time_cfg.min_segment_duration_s = std::max(1e-4, dt_);
    cfg_.line_cfg.interpolation.max_step_pos_m = 1e-3;
    cfg_.line_cfg.interpolation.max_step_rot_rad = 2e-2;
    cfg_.line_cfg.mode = CartesianLineTaskMode::Rigid6D;
    cfg_.line_cfg.max_subdivide_depth = std::max(cfg_.line_cfg.max_subdivide_depth, 6);
    cfg_.line_cfg.max_seed_candidates = std::max(cfg_.line_cfg.max_seed_candidates, 10);
    cfg_.line_cfg.seed_perturbation_rad = std::max(cfg_.line_cfg.seed_perturbation_rad, 0.12);
    cfg_.line_cfg.path_pos_tolerance_m = 2e-3;
    cfg_.line_cfg.path_rot_tolerance_rad = 2e-3;
    cfg_.line_cfg.ik.eps_pos = 5e-4;
    cfg_.line_cfg.ik.eps_rot = 2e-3;
    cfg_.line_cfg.ik.eps_pos_soft = cfg_.line_cfg.ik.eps_pos;
    cfg_.line_cfg.ik.eps_rot_soft = cfg_.line_cfg.ik.eps_rot;
    cfg_.line_cfg.ik.max_iters = std::max(cfg_.line_cfg.ik.max_iters, 400);
    cfg_.line_cfg.ik.gain = 0.6;
    cfg_.tcp_v_lin_limit_m_s = tcp_v_lin_limit_;
    cfg_.tcp_w_ang_limit_rad_s = tcp_w_ang_limit_;
    cfg_.tcp_a_lin_limit_m_s2 = tcp_a_lin_limit_;
    cfg_.tcp_j_lin_limit_m_s3 = tcp_j_lin_limit_;

    // Constructor input is tool->wrist; internal config stores wrist(tool0)->tool.
    pinocchio::SE3 T_tool_to_wrist = pinocchio::SE3::Identity();
    Eigen::VectorXd pose(6);
    pose.setZero();
    if (tool_to_wrist.rows() == 4 && tool_to_wrist.cols() == 4) {
        T_tool_to_wrist = pinocchio::SE3(tool_to_wrist.block<3,3>(0,0), tool_to_wrist.block<3,1>(0,3));
        cfg_.robot_model.tool0_to_tcp = T_tool_to_wrist.inverse();
    }

    last_feedback_hw_ = Eigen::VectorXd::Zero(kDof);
    last_planned_hw_ = Eigen::VectorXd::Zero(kDof);
    last_dq_plan_hw_ = Eigen::VectorXd::Zero(kDof);
    last_send_hw_ = Eigen::VectorXd::Zero(kDof);
    last_dq_out_hw_ = Eigen::VectorXd::Zero(kDof);
    post_vaj_q_hw_ = Eigen::VectorXd::Zero(kDof);
    post_vaj_dq_hw_ = Eigen::VectorXd::Zero(kDof);
    post_vaj_ddq_hw_ = Eigen::VectorXd::Zero(kDof);
    post_vaj_vel_scale_ = Clamp(GetEnvDoubleOrDefault("ROBOT_POST_VAJ_VEL_SCALE", post_vaj_vel_scale_), 0.05, 1.0);
    post_vaj_accel_scale_ = Clamp(GetEnvDoubleOrDefault("ROBOT_POST_VAJ_ACCEL_SCALE", post_vaj_accel_scale_), 0.05, 1.0);
    post_vaj_jerk_scale_ = Clamp(GetEnvDoubleOrDefault("ROBOT_POST_VAJ_JERK_SCALE", post_vaj_jerk_scale_), 0.02, 1.0);
    post_vaj_snap_tol_rad_ = Clamp(GetEnvDoubleOrDefault("ROBOT_POST_VAJ_SNAP_RAD", post_vaj_snap_tol_rad_), 1e-5, 5e-3);
    post_vaj_pos_blend_span_rad_ =
        Clamp(GetEnvDoubleOrDefault("ROBOT_POST_VAJ_BLEND_SPAN_RAD", post_vaj_pos_blend_span_rad_), 2e-4, 5e-2);
    post_vaj_run_shaping_ = GetEnvBoolOrDefault("ROBOT_POST_VAJ_RUN_SHAPING", post_vaj_run_shaping_);
    post_vaj_run_path_weight_ =
        Clamp(GetEnvDoubleOrDefault("ROBOT_POST_VAJ_RUN_PATH_WEIGHT", post_vaj_run_path_weight_), 0.50, 1.00);
    post_vaj_run_blend_span_scale_ =
        Clamp(GetEnvDoubleOrDefault("ROBOT_POST_VAJ_RUN_BLEND_SPAN_SCALE", post_vaj_run_blend_span_scale_), 1.0, 12.0);
    post_vaj_run_dq_damping_ =
        Clamp(GetEnvDoubleOrDefault("ROBOT_POST_VAJ_RUN_DQ_DAMPING", post_vaj_run_dq_damping_), 0.70, 1.00);
    post_vaj_run_ddq_damping_ =
        Clamp(GetEnvDoubleOrDefault("ROBOT_POST_VAJ_RUN_DDQ_DAMPING", post_vaj_run_ddq_damping_), 0.60, 1.00);

    global_motion_stabilizer_enable_ =
        GetEnvBoolOrDefault("ROBOT_GLOBAL_MOTION_STABILIZER_ENABLE", global_motion_stabilizer_enable_);
    global_micro_motion_drop_enable_ =
        GetEnvBoolOrDefault("ROBOT_GLOBAL_MICRO_MOTION_DROP_ENABLE", global_micro_motion_drop_enable_);
    global_stabilizer_max_knots_ =
        std::clamp(GetEnvIntOrDefault("ROBOT_GLOBAL_STABILIZER_MAX_KNOTS", global_stabilizer_max_knots_), 2, 2000);
    global_micro_motion_max_delta_rad_ =
        Clamp(GetEnvDoubleOrDefault("ROBOT_GLOBAL_MICRO_MOTION_MAX_DELTA_RAD",
                                    global_micro_motion_max_delta_rad_),
              1e-6,
              0.02);
    global_micro_motion_max_time_s_ =
        Clamp(GetEnvDoubleOrDefault("ROBOT_GLOBAL_MICRO_MOTION_MAX_TIME_S",
                                    global_micro_motion_max_time_s_),
              0.0,
              2.0);
    global_stabilizer_only_shorter_than_s_ =
        Clamp(GetEnvDoubleOrDefault("ROBOT_GLOBAL_STABILIZER_ONLY_SHORTER_THAN_S",
                                    global_stabilizer_only_shorter_than_s_),
              0.1,
              30.0);
    global_stabilizer_v_ratio_trigger_ =
        Clamp(GetEnvDoubleOrDefault("ROBOT_GLOBAL_STABILIZER_V_RATIO_TRIGGER",
                                    global_stabilizer_v_ratio_trigger_),
              0.5,
              1.2);
    global_stabilizer_a_ratio_trigger_ =
        Clamp(GetEnvDoubleOrDefault("ROBOT_GLOBAL_STABILIZER_A_RATIO_TRIGGER",
                                    global_stabilizer_a_ratio_trigger_),
              0.05,
              1.2);
    global_stabilizer_j_ratio_trigger_ =
        Clamp(GetEnvDoubleOrDefault("ROBOT_GLOBAL_STABILIZER_J_RATIO_TRIGGER",
                                    global_stabilizer_j_ratio_trigger_),
              0.05,
              1.2);
    global_stabilizer_v_ratio_target_ =
        Clamp(GetEnvDoubleOrDefault("ROBOT_GLOBAL_STABILIZER_V_RATIO_TARGET",
                                    global_stabilizer_v_ratio_target_),
              0.30,
              global_stabilizer_v_ratio_trigger_);
    global_stabilizer_a_ratio_target_ =
        Clamp(GetEnvDoubleOrDefault("ROBOT_GLOBAL_STABILIZER_A_RATIO_TARGET",
                                    global_stabilizer_a_ratio_target_),
              0.03,
              global_stabilizer_a_ratio_trigger_);
    global_stabilizer_j_ratio_target_ =
        Clamp(GetEnvDoubleOrDefault("ROBOT_GLOBAL_STABILIZER_J_RATIO_TARGET",
                                    global_stabilizer_j_ratio_target_),
              0.03,
              global_stabilizer_j_ratio_trigger_);
    global_stabilizer_max_stretch_ =
        Clamp(GetEnvDoubleOrDefault("ROBOT_GLOBAL_STABILIZER_MAX_STRETCH",
                                    global_stabilizer_max_stretch_),
              1.0,
              8.0);
    global_stabilizer_max_total_scale_ =
        Clamp(GetEnvDoubleOrDefault("ROBOT_GLOBAL_STABILIZER_MAX_TOTAL_SCALE",
                                    global_stabilizer_max_total_scale_),
              1.1,
              10.0);
    global_stabilizer_log_ =
        GetEnvBoolOrDefault("ROBOT_GLOBAL_STABILIZER_LOG", global_stabilizer_log_);
}

bool RobotAppMotionFacade::PoseFromVec(RotationRepresentationType rep,
                                       const Eigen::VectorXd& pose6,
                                       pinocchio::SE3* out,
                                       std::string* error) {
    PoseConverter converter(rep);
    return converter.PoseVecToSE3(pose6, out, error);
}

Eigen::VectorXd RobotAppMotionFacade::PoseToVec(RotationRepresentationType rep,
                                                const pinocchio::SE3& T) {
    PoseConverter converter(rep);
    Eigen::VectorXd pose;
    std::string error;
    if (!converter.SE3ToPoseVec(T, &pose, &error)) {
        throw std::runtime_error(error);
    }
    return pose;
}

Eigen::MatrixXd RobotAppMotionFacade::KnotsToMatrix(const std::vector<QModel>& knots) {
    if (knots.empty()) {
        return Eigen::MatrixXd();
    }
    Eigen::MatrixXd out(knots.front().size(), static_cast<int>(knots.size()));
    for (int i = 0; i < static_cast<int>(knots.size()); ++i) {
        out.col(i) = knots[i].v;
    }
    return out;
}

void RobotAppMotionFacade::FillPlanReportFromTimeAndCartesian(const TimeParameterizationResult& time_result,
                                                              const CartesianLinePlanResult& line_result,
                                                              PlanReport* rep) {
    if (rep == nullptr) return;
    rep->ok = time_result.ok && line_result.ok;
    rep->reason = rep->ok ? std::string("ok") : (!line_result.report.reason.empty() ? line_result.report.reason : time_result.report.reason);
    rep->time_backend = TimeBackendName(time_result.trajectory.backend);
    rep->max_v_ratio = time_result.report.max_v_ratio;
    rep->max_a_ratio = time_result.report.max_a_ratio;
    rep->max_j_ratio = time_result.report.max_j_ratio;
    rep->min_sigma = std::min(line_result.report.min_sigma_full, line_result.report.min_sigma_pos);
    rep->min_q_margin = line_result.report.min_q_margin_rad;
    rep->max_line_dev_m = line_result.report.max_line_dev_m;
    rep->max_rot_err_rad = line_result.report.max_rot_err_rad;
    rep->N = time_result.report.num_output_points;
    rep->dt = (time_result.trajectory.points.size() >= 2)
                  ? (time_result.trajectory.points[1].time_from_start_s - time_result.trajectory.points[0].time_from_start_s)
                  : 0.0;
    rep->T_total = time_result.report.total_time_s;
}

bool RobotAppMotionFacade::EnsureInitialized(std::string* error) const {
    if (!initialized_) {
        if (error) *error = "RobotAppMotionFacade is not initialized. Call Load_URDF first.";
        return false;
    }
    return true;
}

void RobotAppMotionFacade::ApplyLiveConfigLocked() {
    if (!initialized_) {
        return;
    }
    system_.pose_converter().SetRotationRepresentation(cfg_.rotation_representation);
    std::string ignore;
    system_.mapper().SetJointLimits(cfg_.joint_limits, &ignore);
    system_.mapper().SetJointOffset(cfg_.joint_offset_rad, &ignore);
    system_.mapper().SetJointSign(cfg_.joint_sign, &ignore);
    system_.robot_model().SetTool0ToTcp(cfg_.robot_model.tool0_to_tcp);
    system_.SetDefaultPlannerConfigs(cfg_.escape_cfg, cfg_.line_cfg, cfg_.time_cfg);
    system_.SetCartesianTcpLimits(cfg_.tcp_v_lin_limit_m_s,
                                  cfg_.tcp_w_ang_limit_rad_s,
                                  cfg_.tcp_a_lin_limit_m_s2,
                                  cfg_.tcp_j_lin_limit_m_s3);
    system_.SetExecutorConfig(cfg_.executor_cfg);
}

void RobotAppMotionFacade::ResetPostVAJLimiterLocked(const Eigen::VectorXd& q_hw) {
    if (q_hw.size() != kDof || !q_hw.allFinite()) {
        post_vaj_state_valid_ = false;
        return;
    }
    post_vaj_q_hw_ = q_hw;
    post_vaj_dq_hw_ = Eigen::VectorXd::Zero(kDof);
    post_vaj_ddq_hw_ = Eigen::VectorXd::Zero(kDof);
    post_vaj_state_valid_ = true;
}

bool RobotAppMotionFacade::ApplyPostVAJLimiterLocked(const MotionExecutorOutput& out,
                                                     double dt_s,
                                                     Eigen::VectorXd* q_cmd,
                                                     std::string* error) {
    if (q_cmd == nullptr) {
        if (error) *error = "ApplyPostVAJLimiterLocked output pointer is null.";
        return false;
    }
    if (!out.command_valid || out.q_hw_cmd.size() != kDof || !out.q_hw_cmd.allFinite()) {
        if (error) *error = "ApplyPostVAJLimiterLocked received invalid command.";
        return false;
    }

    const double dt_safe = std::max(1e-6, ClampControlDt(dt_s, dt_));
    const bool motion_running = (out.state == MotionExecutorState::Running);
    const bool finishing_now = out.finished_motion;
    const Eigen::VectorXd& q_des = out.q_hw_cmd.v;
    const Eigen::VectorXd dq_des =
        (out.dq_hw_cmd.size() == kDof && out.dq_hw_cmd.allFinite()) ? out.dq_hw_cmd : Eigen::VectorXd::Zero(kDof);
    const Eigen::VectorXd ddq_des =
        (out.ddq_hw_cmd.size() == kDof && out.ddq_hw_cmd.allFinite()) ? out.ddq_hw_cmd : Eigen::VectorXd::Zero(kDof);

    if (!post_vaj_state_valid_ || post_vaj_q_hw_.size() != kDof) {
        const Eigen::VectorXd q_seed =
            (last_send_hw_.size() == kDof && last_send_hw_.allFinite()) ? last_send_hw_ : q_des;
        ResetPostVAJLimiterLocked(q_seed);
    }

    Eigen::VectorXd q_next(kDof);
    Eigen::VectorXd dq_next(kDof);
    Eigen::VectorXd ddq_next(kDof);
    if (motion_running && !finishing_now && !post_vaj_run_shaping_) {
        // Do not reshape while trajectory is running. Keep planner playback faithful:
        // q_send ~= q_plan and dq_out ~= dq_plan.
        for (int i = 0; i < kDof; ++i) {
            q_next[i] = q_des[i];
            dq_next[i] = std::isfinite(dq_des[i]) ? dq_des[i] : 0.0;
            ddq_next[i] = std::isfinite(ddq_des[i]) ? ddq_des[i] : 0.0;
        }
        post_vaj_q_hw_ = q_next;
        post_vaj_dq_hw_ = dq_next;
        post_vaj_ddq_hw_ = ddq_next;
        *q_cmd = q_next;
        return true;
    }

    const bool run_shaping = motion_running && !finishing_now;
    const double run_blend_span =
        std::max(post_vaj_pos_blend_span_rad_,
                 post_vaj_run_blend_span_scale_ * post_vaj_pos_blend_span_rad_);
    const double run_snap_tol = std::max(post_vaj_snap_tol_rad_, 2.0 * post_vaj_snap_tol_rad_);

    for (int i = 0; i < kDof; ++i) {
        double q = post_vaj_q_hw_[i];
        double dq = post_vaj_dq_hw_[i];
        double ddq = post_vaj_ddq_hw_[i];

        const double vmax_raw = (cfg_.joint_limits.v_max.size() == kDof && std::isfinite(cfg_.joint_limits.v_max[i]))
                                    ? cfg_.joint_limits.v_max[i]
                                    : 1e9;
        const double amax_raw = (cfg_.joint_limits.a_max.size() == kDof && std::isfinite(cfg_.joint_limits.a_max[i]))
                                    ? cfg_.joint_limits.a_max[i]
                                    : 1e9;
        const double jmax_raw = (cfg_.joint_limits.j_max.size() == kDof && std::isfinite(cfg_.joint_limits.j_max[i]))
                                    ? cfg_.joint_limits.j_max[i]
                                    : 1e9;
        const double vmax = std::max(1e-4, post_vaj_vel_scale_ * vmax_raw);
        const double amax = std::max(1e-4, post_vaj_accel_scale_ * amax_raw);
        const double jmax = std::max(1e-3, post_vaj_jerk_scale_ * jmax_raw);

        const double err = q_des[i] - q;
        const double dq_path = Clamp(dq_des[i], -vmax, vmax);
        const double dq_catch = Clamp(err / dt_safe, -vmax, vmax);
        const double blend_span = run_shaping ? run_blend_span : post_vaj_pos_blend_span_rad_;
        const double catch_weight = Clamp(std::abs(err) / std::max(1e-9, blend_span), 0.0, 1.0);
        double dq_tgt = Clamp((1.0 - catch_weight) * dq_path + catch_weight * dq_catch, -vmax, vmax);
        if (run_shaping) {
            dq_tgt = Clamp(post_vaj_run_path_weight_ * dq_path +
                               (1.0 - post_vaj_run_path_weight_) * dq_tgt,
                           -vmax,
                           vmax);
        }
        if (err * dq_tgt < 0.0 && std::abs(err) > post_vaj_snap_tol_rad_) {
            dq_tgt = 0.0;
        }

        double ddq_tgt = Clamp((dq_tgt - dq) / dt_safe, -amax, amax);
        const double ddq_blend = run_shaping ? 0.45 : 0.35;
        ddq_tgt = Clamp((1.0 - ddq_blend) * ddq_tgt + ddq_blend * Clamp(ddq_des[i], -amax, amax), -amax, amax);

        const double max_ddq_step = jmax * dt_safe;
        ddq += Clamp(ddq_tgt - ddq, -max_ddq_step, max_ddq_step);
        ddq = Clamp(ddq, -amax, amax);

        dq += ddq * dt_safe;
        dq = Clamp(dq, -vmax, vmax);

        double q_candidate = q + dq * dt_safe;
        const double next_err = q_des[i] - q_candidate;
        if (run_shaping) {
            // Running stage: keep monotonic progress towards planner command and
            // avoid micro backtracking that can excite hardware oscillation.
            double desired_sign = 0.0;
            if (std::abs(err) > run_snap_tol) {
                desired_sign = (err > 0.0) ? 1.0 : -1.0;
            } else if (std::abs(dq_path) > 1e-9) {
                desired_sign = (dq_path > 0.0) ? 1.0 : -1.0;
            }
            if (desired_sign != 0.0) {
                const double lo = (desired_sign > 0.0) ? q : q_des[i];
                const double hi = (desired_sign > 0.0) ? q_des[i] : q;
                q_candidate = Clamp(q_candidate, std::min(lo, hi), std::max(lo, hi));
                const double dq_before_proj = dq;
                const double dq_projected = Clamp((q_candidate - q) / dt_safe, -vmax, vmax);
                const double ddq_projected = Clamp((dq_projected - dq_before_proj) / dt_safe, -amax, amax);
                dq = dq_projected;
                ddq = ddq_projected;
            }

            const bool run_settled =
                std::abs(q_des[i] - q_candidate) <= run_snap_tol &&
                std::abs(dq_path) <= 0.04 * vmax &&
                std::abs(dq) <= 0.08 * vmax;
            if (run_settled) {
                q_candidate = q_des[i];
                dq = 0.0;
                ddq = 0.0;
            }

            dq *= post_vaj_run_dq_damping_;
            ddq *= post_vaj_run_ddq_damping_;
        } else {
            const bool crossed_target =
                (err > 0.0 && next_err < 0.0) || (err < 0.0 && next_err > 0.0);
            const bool settled =
                std::abs(next_err) <= post_vaj_snap_tol_rad_ &&
                std::abs(dq_path) <= 0.10 * vmax &&
                std::abs(dq) <= 0.15 * vmax;
            if (crossed_target) {
                q_candidate = q_des[i];
                dq = 0.0;
                ddq = 0.0;
            } else if (settled) {
                q_candidate = q_des[i];
                dq = 0.0;
                ddq = 0.0;
            }

            // During hold/alignment stage, force a smooth decay to rest so the
            // robot does not exhibit a hard start-stop transition at segment end.
            dq *= 0.82;
            ddq *= 0.75;
            const bool close_enough =
                std::abs(q_des[i] - q_candidate) <= 4.0 * post_vaj_snap_tol_rad_ &&
                std::abs(dq) <= 0.08 * vmax;
            if (close_enough) {
                q_candidate = q_des[i];
                dq = 0.0;
                ddq = 0.0;
            }
        }

        q_next[i] = q_candidate;
        dq_next[i] = dq;
        ddq_next[i] = ddq;
    }

    post_vaj_q_hw_ = q_next;
    post_vaj_dq_hw_ = dq_next;
    post_vaj_ddq_hw_ = ddq_next;
    *q_cmd = q_next;
    return true;
}

bool RobotAppMotionFacade::Load_URDF(const std::string& urdf_path,
                                     const std::string& tool_frame,
                                     const std::string& tcp_frame) {
    std::lock_guard<std::mutex> lk(mtx_);
    cfg_.robot_model.urdf_path = urdf_path;
    cfg_.robot_model.tool_frame = tool_frame;
    cfg_.robot_model.tcp_frame = tcp_frame;
    std::string error;
    initialized_ = system_.Initialize(cfg_, &error);
    if (!initialized_) {
        std::cerr << "[RobotAppMotionFacade] Load_URDF failed: " << error << std::endl;
        return false;
    }
    ApplyLiveConfigLocked();
    return true;
}

void RobotAppMotionFacade::SyncToFeedbackIdle(const Eigen::VectorXd& q_meas, bool clear_queue) {
    std::lock_guard<std::mutex> lk(mtx_);
    last_feedback_hw_ = q_meas;
    has_feedback_ = (q_meas.size() == kDof && q_meas.allFinite());
    if (!initialized_ || !has_feedback_) return;

    FeedbackSyncRequest req;
    req.q_feedback_hw = QHw(q_meas);
    req.mode = clear_queue ? FeedbackSyncMode::ClearQueueAbortActiveAndAlignHold
                           : FeedbackSyncMode::AlignExecutorHoldOnly;
    FeedbackSyncResult res;
    std::string error;
    if (!system_.SyncRuntimeToFeedback(req, &res, &error) || !res.ok) {
        std::cerr << "[RobotAppMotionFacade] SyncToFeedbackIdle failed: "
                  << (error.empty() ? res.reason : error) << std::endl;
        return;
    }
    last_planned_hw_ = q_meas;
    last_dq_plan_hw_ = Eigen::VectorXd::Zero(kDof);
    last_send_hw_ = q_meas;
    last_dq_out_hw_ = Eigen::VectorXd::Zero(kDof);
    ResetPostVAJLimiterLocked(q_meas);
    motion_active_atomic_.store(false, std::memory_order_relaxed);
    stop_requested_.store(false, std::memory_order_relaxed);
}

void RobotAppMotionFacade::Reset_Position_Control(const Eigen::VectorXd& q_meas) {
    SyncToFeedbackIdle(q_meas, true);
}

void RobotAppMotionFacade::Reset_Position_Control() {
    std::lock_guard<std::mutex> lk(mtx_);
    if (has_feedback_) {
        FeedbackSyncRequest req;
        req.q_feedback_hw = QHw(last_feedback_hw_);
        req.mode = FeedbackSyncMode::ClearQueueAbortActiveAndAlignHold;
        FeedbackSyncResult res;
        std::string error;
        if (!system_.SyncRuntimeToFeedback(req, &res, &error) || !res.ok) {
            std::cerr << "[RobotAppMotionFacade] Reset_Position_Control sync failed: "
                      << (error.empty() ? res.reason : error) << std::endl;
            return;
        }
        last_planned_hw_ = last_feedback_hw_;
        last_dq_plan_hw_ = Eigen::VectorXd::Zero(kDof);
        last_send_hw_ = last_feedback_hw_;
        last_dq_out_hw_ = Eigen::VectorXd::Zero(kDof);
        ResetPostVAJLimiterLocked(last_feedback_hw_);
        motion_active_atomic_.store(false, std::memory_order_relaxed);
        stop_requested_.store(false, std::memory_order_relaxed);
    }
}

void RobotAppMotionFacade::Update_Feedback(const Eigen::VectorXd& q_meas, double dt_meas) {
    if (q_meas.size() != kDof || !q_meas.allFinite()) return;
    std::lock_guard<std::mutex> lk(mtx_);
    last_feedback_hw_ = q_meas;
    has_feedback_ = true;
    last_feedback_dt_ = dt_meas;
    fb_pending_us_.store(0, std::memory_order_relaxed);
}

Eigen::VectorXd RobotAppMotionFacade::HwToModel(const Eigen::VectorXd& q_hw) const {
    return system_.mapper().HwToModel(q_hw);
}

Eigen::VectorXd RobotAppMotionFacade::ModelToHw(const Eigen::VectorXd& q_model) const {
    return system_.mapper().ModelToHw(q_model);
}

void RobotAppMotionFacade::Request_Stop_RT() {
    stop_requested_.store(true, std::memory_order_relaxed);
}

bool RobotAppMotionFacade::Is_Motion_Active() const {
    if (!initialized_) return false;
    if (stop_requested_.load(std::memory_order_relaxed)) return false;
    return IsRunning(system_.GetSnapshot().executor);
}

bool RobotAppMotionFacade::Is_Motion_Active_Atomic() const {
    return motion_active_atomic_.load(std::memory_order_relaxed);
}

bool RobotAppMotionFacade::Has_Pending_Motion() const {
    if (!initialized_) return false;
    if (stop_requested_.load(std::memory_order_relaxed)) return false;
    const RobotControlSystemSnapshot snapshot = system_.GetSnapshot();
    const bool running =
        snapshot.executor.state == MotionExecutorState::Running &&
        snapshot.executor.active_motion_id != 0;
    return running || snapshot.queue.pending_count > 0 || snapshot.executor.pending_queue_size > 0;
}

void RobotAppMotionFacade::Stop_Motion() {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!initialized_) return;
    const Eigen::VectorXd q_hold = has_feedback_ ? last_feedback_hw_ : last_send_hw_;
    if (q_hold.size() == kDof && q_hold.allFinite()) {
        FeedbackSyncRequest req;
        req.q_feedback_hw = QHw(q_hold);
        req.mode = FeedbackSyncMode::ClearQueueAbortActiveAndAlignHold;
        FeedbackSyncResult res;
        std::string error;
        if (!system_.SyncRuntimeToFeedback(req, &res, &error) || !res.ok) {
            std::cerr << "[RobotAppMotionFacade] Stop_Motion sync failed: "
                      << (error.empty() ? res.reason : error) << std::endl;
            return;
        }
        last_planned_hw_ = q_hold;
        last_dq_plan_hw_.setZero(kDof);
        last_send_hw_ = q_hold;
        last_dq_out_hw_.setZero(kDof);
        ResetPostVAJLimiterLocked(q_hold);
    }
    stop_requested_.store(false, std::memory_order_relaxed);
    motion_active_atomic_.store(false, std::memory_order_relaxed);
}

void RobotAppMotionFacade::Check_FK_Pose_SE3_Roundtrip(const Eigen::VectorXd& q_hw) {
    if (!initialized_) return;
    try {
        const Eigen::VectorXd q_model = system_.mapper().HwToModel(q_hw);
        const pinocchio::SE3 T_fk = system_.fk().ComputeTcpPose(QModel(q_model));
        const Eigen::VectorXd pose = PoseToVec(cfg_.rotation_representation, T_fk);
        pinocchio::SE3 T_rt = pinocchio::SE3::Identity();
        std::string error;
        if (!PoseFromVec(cfg_.rotation_representation, pose, &T_rt, &error)) {
            std::cerr << "[RoundTrip] pose conversion failed: " << error << std::endl;
            return;
        }
        const double pos_err = (T_rt.translation() - T_fk.translation()).norm();
        const double rot_err = pinocchio::log3(T_fk.rotation().transpose() * T_rt.rotation()).norm();
        std::cout << "[RoundTrip] pos_err=" << pos_err << " rot_err=" << rot_err << "\n";
    } catch (const std::exception& ex) {
        std::cerr << "[RoundTrip] exception: " << ex.what() << std::endl;
    }
}

Eigen::VectorXd RobotAppMotionFacade::Where_Is_Tool(const Eigen::VectorXd& theta_) {
    Eigen::VectorXd pose;
    std::string error;
    if (!EnsureInitialized(&error)) {
        throw std::runtime_error(error);
    }
    if (!system_.ComputeTcpPoseVectorFromHw(QHw(theta_), &pose, &error)) {
        throw std::runtime_error(error);
    }
    return pose;
}

void RobotAppMotionFacade::Set_tool_to_wrist_pose(const Eigen::VectorXd& pose_tool_to_wrist) {
    if (pose_tool_to_wrist.size() != 6 || !pose_tool_to_wrist.allFinite()) return;
    pinocchio::SE3 T_tool_to_wrist = pinocchio::SE3::Identity();
    std::string error;
    if (!PoseFromVec(cfg_.rotation_representation, pose_tool_to_wrist, &T_tool_to_wrist, &error)) return;
    Eigen::VectorXd q_sync;
    bool need_sync = false;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        cfg_.robot_model.tool0_to_tcp = T_tool_to_wrist.inverse();
        ApplyLiveConfigLocked();
        need_sync = has_feedback_;
        q_sync = last_feedback_hw_;
    }
    if (need_sync) SyncToFeedbackIdle(q_sync, true);
}

void RobotAppMotionFacade::Set_wrist_to_tool_pose(const Eigen::VectorXd& pose_wrist_to_tool) {
    if (pose_wrist_to_tool.size() != 6 || !pose_wrist_to_tool.allFinite()) return;
    pinocchio::SE3 T_wrist_to_tool = pinocchio::SE3::Identity();
    std::string error;
    if (!PoseFromVec(cfg_.rotation_representation, pose_wrist_to_tool, &T_wrist_to_tool, &error)) return;
    Eigen::VectorXd q_sync;
    bool need_sync = false;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        cfg_.robot_model.tool0_to_tcp = T_wrist_to_tool;
        ApplyLiveConfigLocked();
        need_sync = has_feedback_;
        q_sync = last_feedback_hw_;
    }
    if (need_sync) SyncToFeedbackIdle(q_sync, true);
}

void RobotAppMotionFacade::Set_Joint_Angle_Offset(const Eigen::VectorXd& offset_rad) {
    if (offset_rad.size() != kDof || !offset_rad.allFinite()) return;
    std::lock_guard<std::mutex> lk(mtx_);
    Eigen::VectorXd prev_offset = cfg_.joint_offset_rad;
    if (prev_offset.size() != kDof || !prev_offset.allFinite()) {
        prev_offset = Eigen::VectorXd::Zero(kDof);
    }

    // Joint limits are defined in teach-pendant (HW) space.
    // Keep the same HW envelope after offset changes by translating model-space q limits with delta offset.
    if (cfg_.joint_limits.q_min.size() == kDof &&
        cfg_.joint_limits.q_max.size() == kDof &&
        cfg_.joint_limits.q_min.allFinite() &&
        cfg_.joint_limits.q_max.allFinite()) {
        const Eigen::VectorXd delta = offset_rad - prev_offset;
        cfg_.joint_limits.q_min += delta;
        cfg_.joint_limits.q_max += delta;
    }

    cfg_.joint_offset_rad = offset_rad;
    ApplyLiveConfigLocked();
}

void RobotAppMotionFacade::Set_Joint_Angle_Sign(const Eigen::VectorXd& sign) {
    if (sign.size() != kDof || !sign.allFinite()) return;
    Eigen::VectorXd sign_norm = Eigen::VectorXd::Ones(kDof);
    for (int i = 0; i < kDof; ++i) {
        if (std::abs(sign[i]) < 0.5) return;
        sign_norm[i] = (sign[i] >= 0.0) ? 1.0 : -1.0;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    Eigen::VectorXd prev_sign = cfg_.joint_sign;
    if (prev_sign.size() != kDof || !prev_sign.allFinite()) {
        prev_sign = Eigen::VectorXd::Ones(kDof);
    }
    const Eigen::VectorXd offset =
        (cfg_.joint_offset_rad.size() == kDof && cfg_.joint_offset_rad.allFinite())
            ? cfg_.joint_offset_rad
            : Eigen::VectorXd::Zero(kDof);

    // Joint limits are maintained in model space.
    // Preserve the same HW envelope when sign changes by remapping both bounds
    // through old sign -> HW -> new sign.
    if (cfg_.joint_limits.q_min.size() == kDof &&
        cfg_.joint_limits.q_max.size() == kDof &&
        cfg_.joint_limits.q_min.allFinite() &&
        cfg_.joint_limits.q_max.allFinite()) {
        for (int i = 0; i < kDof; ++i) {
            const double hw_a = prev_sign[i] * (cfg_.joint_limits.q_min[i] - offset[i]);
            const double hw_b = prev_sign[i] * (cfg_.joint_limits.q_max[i] - offset[i]);
            const double hw_min = std::min(hw_a, hw_b);
            const double hw_max = std::max(hw_a, hw_b);
            const double q_a_new = sign_norm[i] * hw_min + offset[i];
            const double q_b_new = sign_norm[i] * hw_max + offset[i];
            cfg_.joint_limits.q_min[i] = std::min(q_a_new, q_b_new);
            cfg_.joint_limits.q_max[i] = std::max(q_a_new, q_b_new);
        }
    }
    cfg_.joint_sign = sign_norm;
    ApplyLiveConfigLocked();
}

void RobotAppMotionFacade::Set_Joint_Speed_Limit(const Eigen::VectorXd& vmax_rad_s) {
    if (vmax_rad_s.size() != kDof || !vmax_rad_s.allFinite()) return;
    std::lock_guard<std::mutex> lk(mtx_);
    cfg_.joint_limits.v_max = vmax_rad_s;
    ApplyLiveConfigLocked();
}

void RobotAppMotionFacade::Set_Joint_Accel_Limit(const Eigen::VectorXd& amax_rad_s2) {
    if (amax_rad_s2.size() != kDof || !amax_rad_s2.allFinite()) return;
    std::lock_guard<std::mutex> lk(mtx_);
    cfg_.joint_limits.a_max = amax_rad_s2;
    ApplyLiveConfigLocked();
}

void RobotAppMotionFacade::Set_Joint_Jerk_Limit(const Eigen::VectorXd& jmax_rad_s3) {
    if (jmax_rad_s3.size() != kDof || !jmax_rad_s3.allFinite()) return;
    std::lock_guard<std::mutex> lk(mtx_);
    cfg_.joint_limits.j_max = jmax_rad_s3;
    ApplyLiveConfigLocked();
}

void RobotAppMotionFacade::Set_Time_Parameterization_Backend(TimeParameterizationBackend backend) {
    std::lock_guard<std::mutex> lk(mtx_);
    cfg_.time_cfg.backend = backend;
    ApplyLiveConfigLocked();
}

void RobotAppMotionFacade::Set_Ruckig_Knot_Velocity_Experiment(bool enable) {
    std::lock_guard<std::mutex> lk(mtx_);
    cfg_.time_cfg.ruckig_enable_knot_velocity = enable;
    ApplyLiveConfigLocked();
}

TimeParameterizationBackend RobotAppMotionFacade::Get_Time_Parameterization_Backend() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return cfg_.time_cfg.backend;
}

std::string RobotAppMotionFacade::Get_Time_Parameterization_Backend_Name() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return TimeBackendName(cfg_.time_cfg.backend);
}

void RobotAppMotionFacade::Enable_Post_VAJ_Limiter(bool enable) {
    std::lock_guard<std::mutex> lk(mtx_);
    post_vaj_limiter_ = enable;
    if (enable) {
        const Eigen::VectorXd q_seed =
            (last_send_hw_.size() == kDof && last_send_hw_.allFinite())
                ? last_send_hw_
                : ((has_feedback_ && last_feedback_hw_.size() == kDof && last_feedback_hw_.allFinite())
                       ? last_feedback_hw_
                       : Eigen::VectorXd::Zero(kDof));
        ResetPostVAJLimiterLocked(q_seed);
    } else {
        post_vaj_state_valid_ = false;
    }
}
void RobotAppMotionFacade::Set_Cartesian_TCP_Speed_Limits(double v_lin_m_s, double w_ang_rad_s) {
    tcp_v_lin_limit_ = v_lin_m_s;
    tcp_w_ang_limit_ = w_ang_rad_s;
    cfg_.tcp_v_lin_limit_m_s = v_lin_m_s;
    cfg_.tcp_w_ang_limit_rad_s = w_ang_rad_s;
    if (initialized_) {
        system_.SetCartesianTcpLimits(cfg_.tcp_v_lin_limit_m_s,
                                      cfg_.tcp_w_ang_limit_rad_s,
                                      cfg_.tcp_a_lin_limit_m_s2,
                                      cfg_.tcp_j_lin_limit_m_s3);
    }
}
void RobotAppMotionFacade::Set_Cartesian_TCP_Limits(double v_lin_m_s, double a_lin_m_s2, double j_lin_m_s3) {
    tcp_v_lin_limit_ = v_lin_m_s;
    tcp_a_lin_limit_ = a_lin_m_s2;
    tcp_j_lin_limit_ = j_lin_m_s3;
    cfg_.tcp_v_lin_limit_m_s = v_lin_m_s;
    cfg_.tcp_a_lin_limit_m_s2 = a_lin_m_s2;
    cfg_.tcp_j_lin_limit_m_s3 = j_lin_m_s3;
    if (initialized_) {
        system_.SetCartesianTcpLimits(cfg_.tcp_v_lin_limit_m_s,
                                      cfg_.tcp_w_ang_limit_rad_s,
                                      cfg_.tcp_a_lin_limit_m_s2,
                                      cfg_.tcp_j_lin_limit_m_s3);
    }
}

bool RobotAppMotionFacade::ComputeJointVelocityFromBaseTwist(const Eigen::VectorXd& q_hw,
                                                             const Eigen::VectorXd& twist_base_posrot,
                                                             Eigen::VectorXd* dq_hw_out,
                                                             double* sigma_pos_out,
                                                             std::string* error) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (dq_hw_out == nullptr) {
        if (error) *error = "ComputeJointVelocityFromBaseTwist output pointer is null.";
        return false;
    }
    if (!initialized_) {
        if (error) *error = "RobotAppMotionFacade is not initialized.";
        return false;
    }
    if (q_hw.size() != kDof || !q_hw.allFinite()) {
        if (error) *error = "q_hw must be 6D finite.";
        return false;
    }
    if (twist_base_posrot.size() != 6 || !twist_base_posrot.allFinite()) {
        if (error) *error = "twist_base_posrot must be 6D finite.";
        return false;
    }

    QModel q_model;
    std::string local_error;
    if (!system_.mapper().TryHwToModel(QHw(q_hw), &q_model, &local_error)) {
        if (error) *error = local_error;
        return false;
    }

    pinocchio::SE3 T_tcp = pinocchio::SE3::Identity();
    if (!system_.diff_kin().ComputeTcpPose(q_model, &T_tcp, &local_error)) {
        if (error) *error = local_error;
        return false;
    }

    DifferentialKinematicsState state;
    if (!system_.diff_kin().ComputeTaskStateLocal(q_model, T_tcp, &state, &local_error)) {
        if (error) *error = local_error;
        return false;
    }
    if (state.J_tcp_local.rows() != 6 || state.J_tcp_local.cols() != kDof) {
        if (error) *error = "TCP Jacobian has invalid size.";
        return false;
    }

    const Eigen::Matrix3d R_base_tcp = T_tcp.rotation().transpose();
    Eigen::VectorXd twist_local(6);
    twist_local.head<3>() = R_base_tcp * twist_base_posrot.head<3>();
    twist_local.tail<3>() = R_base_tcp * twist_base_posrot.tail<3>();
    const Eigen::VectorXd rhs = twist_local;
    const Eigen::MatrixXd& J = state.J_tcp_local;
    const Eigen::MatrixXd J_pos = J.topRows(3);
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd_pos(J_pos, Eigen::ComputeThinU | Eigen::ComputeThinV);
    double sigma_min_pos = std::numeric_limits<double>::infinity();
    if (svd_pos.singularValues().size() > 0)
        sigma_min_pos = svd_pos.singularValues().tail(1)[0];
    if (sigma_pos_out)
        *sigma_pos_out = sigma_min_pos;

    const double base_lambda = std::clamp(cfg_.line_cfg.ik.lambda_min, 1e-6, 0.20);
    const double sigma_soft = 0.12;
    const double sigma_hard = 0.04;
    double sigma_alpha = 0.0;
    if (std::isfinite(sigma_min_pos) && sigma_min_pos < sigma_soft) {
        sigma_alpha = std::clamp((sigma_soft - sigma_min_pos) /
                                     std::max(1e-6, sigma_soft - sigma_hard),
                                 0.0,
                                 1.0);
    }
    const double lambda = base_lambda + sigma_alpha * 0.12;

    Eigen::MatrixXd A = J * J.transpose();
    A.diagonal().array() += lambda * lambda;
    const Eigen::VectorXd y = A.ldlt().solve(rhs);
    Eigen::VectorXd dq_model = J.transpose() * y;
    if (dq_model.size() != kDof || !dq_model.allFinite()) {
        if (error) *error = "DLS solve produced non-finite dq.";
        return false;
    }

    *dq_hw_out = dq_model; // hw/model velocity are equivalent under constant joint offset.
    return true;
}

void RobotAppMotionFacade::Set_Singularity_SigmaMin_Threshold(double thr) {
    std::lock_guard<std::mutex> lk(mtx_);
    cfg_.escape_cfg.sigma_full_trigger = thr;
    cfg_.escape_cfg.sigma_pos_trigger = thr;
    cfg_.escape_cfg.sigma_full_target = std::max(cfg_.escape_cfg.sigma_full_target, thr);
    cfg_.line_cfg.ik.sigma_thr = thr;
    ApplyLiveConfigLocked();
}
void RobotAppMotionFacade::Set_DLS_Lambda_Range(double lambda_min, double lambda_max) {
    std::lock_guard<std::mutex> lk(mtx_);
    cfg_.line_cfg.ik.lambda_min = lambda_min;
    cfg_.line_cfg.ik.lambda_max = lambda_max;
    ApplyLiveConfigLocked();
}
void RobotAppMotionFacade::Set_DLS_Lambda_Cap(double lambda_cap) {
    std::lock_guard<std::mutex> lk(mtx_);
    cfg_.line_cfg.ik.lambda_max = lambda_cap;
    ApplyLiveConfigLocked();
}
void RobotAppMotionFacade::Set_Cartesian_IK_Gain(double gain) {
    std::lock_guard<std::mutex> lk(mtx_);
    cfg_.line_cfg.ik.gain = gain;
    ApplyLiveConfigLocked();
}
void RobotAppMotionFacade::Set_Cartesian_IK_Solver_Params(int max_iters, double eps_pos_m, double eps_rot_rad) {
    std::lock_guard<std::mutex> lk(mtx_);
    cfg_.line_cfg.ik.max_iters = max_iters;
    cfg_.line_cfg.ik.eps_pos = eps_pos_m;
    cfg_.line_cfg.ik.eps_rot = eps_rot_rad;
    cfg_.line_cfg.ik.eps_pos_soft = eps_pos_m;
    cfg_.line_cfg.ik.eps_rot_soft = eps_rot_rad;
    ApplyLiveConfigLocked();
}
void RobotAppMotionFacade::Set_Cartesian_Tolerances(double tol_pos_m, double tol_rot_rad) {
    std::lock_guard<std::mutex> lk(mtx_);
    cfg_.line_cfg.path_pos_tolerance_m = tol_pos_m;
    cfg_.line_cfg.path_rot_tolerance_rad = tol_rot_rad;
    cfg_.line_cfg.ik.eps_pos = std::min(cfg_.line_cfg.ik.eps_pos, tol_pos_m);
    cfg_.line_cfg.ik.eps_rot = std::min(cfg_.line_cfg.ik.eps_rot, tol_rot_rad);
    cfg_.line_cfg.ik.eps_pos_soft = cfg_.line_cfg.ik.eps_pos;
    cfg_.line_cfg.ik.eps_rot_soft = cfg_.line_cfg.ik.eps_rot;
    ApplyLiveConfigLocked();
}

double RobotAppMotionFacade::Get_IK_Eps_Pos() const { return cfg_.line_cfg.ik.eps_pos; }
double RobotAppMotionFacade::Get_IK_Eps_Rot() const { return cfg_.line_cfg.ik.eps_rot; }
void RobotAppMotionFacade::Set_IK_Refine_Params(int iters, double eps_pos_m, double eps_rot_rad) {
    ik_refine_iters_ = iters;
    ik_refine_eps_pos_ = eps_pos_m;
    ik_refine_eps_rot_ = eps_rot_rad;
}
void RobotAppMotionFacade::Enable_Cartesian_TCP_Speed_Limit(bool enable) { cart_speed_limit_enabled_ = enable; }
void RobotAppMotionFacade::Set_CartPlan_Log(bool enable, int level) {
    cart_plan_log_ = enable;
    cart_plan_log_level_ = level;
}

bool RobotAppMotionFacade::TryGetCurrentStartHwLocked(QHw* q_hw, std::string* error) const {
    if (q_hw == nullptr) {
        if (error) *error = "TryGetCurrentStartHwLocked output pointer is null.";
        return false;
    }
    if (has_feedback_ && last_feedback_hw_.size() == kDof && last_feedback_hw_.allFinite()) {
        *q_hw = QHw(last_feedback_hw_);
        return true;
    }
    const MotionExecutorSnapshot snap = system_.runtime().executor().GetSnapshot();
    if (snap.last_command_valid && snap.last_q_hw.size() == kDof) {
        *q_hw = snap.last_q_hw;
        return true;
    }
    if (snap.hold_valid && snap.hold_q_model.size() == kDof) {
        *q_hw = system_.mapper().ModelToHw(snap.hold_q_model);
        return true;
    }
    if (error) *error = "No valid current start joint state is available.";
    return false;
}

bool RobotAppMotionFacade::BuildJointPathFromHwSequenceLocked(const std::vector<Eigen::VectorXd>& hw_knots,
                                                              JointPath* out,
                                                              std::string* error) const {
    if (out == nullptr) {
        if (error) *error = "BuildJointPathFromHwSequenceLocked output pointer is null.";
        return false;
    }
    out->q_knots.clear();
    for (const Eigen::VectorXd& q_hw : hw_knots) {
        QModel q_model;
        std::string mapper_error;
        if (!system_.mapper().TryHwToModel(QHw(q_hw), &q_model, &mapper_error)) {
            if (error) *error = mapper_error;
            return false;
        }
        out->q_knots.push_back(q_model);
    }
    return true;
}

bool RobotAppMotionFacade::PlanJointPathLocked(const JointPath& joint_path,
                                               const std::string& label,
                                               PlanReport* rep,
                                               TimeParameterizationResult* out,
                                               const TimeParameterizerConfig* cfg_override,
                                               const std::vector<double>* preferred_segment_durations_s,
                                               std::string* error) const {
    if (out == nullptr) {
        if (error) *error = "PlanJointPathLocked output pointer is null.";
        return false;
    }
    *out = TimeParameterizationResult();
    TimeParameterizationRequest req;
    req.joint_path = joint_path;
    if (preferred_segment_durations_s != nullptr) {
        req.preferred_segment_durations_s = *preferred_segment_durations_s;
    } else {
        const bool auto_preferred_durations =
            GetEnvBoolOrDefault("SIMDIAG_JOINT_AUTO_PREFERRED_DURATIONS", true);
        if (auto_preferred_durations && req.joint_path.q_knots.size() > 2) {
            req.preferred_segment_durations_s.reserve(req.joint_path.q_knots.size() - 1);
            for (std::size_t i = 1; i < req.joint_path.q_knots.size(); ++i) {
                const double arc = (req.joint_path.q_knots[i].v - req.joint_path.q_knots[i - 1].v).norm();
                req.preferred_segment_durations_s.push_back(std::max(1e-4, arc));
            }
        }
    }
    req.cfg = MakeMultiKnotJointSmoothTimeConfig(cfg_override ? *cfg_override : cfg_.time_cfg,
                                                 req.joint_path.q_knots.size());
    if (req.cfg.backend == TimeParameterizationBackend::Ruckig &&
        req.joint_path.q_knots.size() > 2) {
        req.cfg.ruckig_enable_knot_velocity = true;
    }
    const bool allow_joint_backend_recovery =
        GetEnvBoolOrDefault("SIMDIAG_JOINT_TIME_BACKEND_RECOVERY_ENABLE", true);
    const TimeParameterizerConfig primary_cfg = req.cfg;
    if (!system_.time_parameterizer().Parameterize(req, out, error)) {
        const std::string primary_error = (error != nullptr) ? *error : std::string();
        TimeParameterizationRequest alt_req = req;
        alt_req.cfg = BuildAlternateBackendTimeConfig(primary_cfg);
        if (allow_joint_backend_recovery && alt_req.cfg.backend != primary_cfg.backend) {
            std::string alt_error;
            if (system_.time_parameterizer().Parameterize(alt_req, out, &alt_error)) {
                if (error) {
                    error->clear();
                }
                std::cerr << "[RobotAppMotionFacade] joint time fallback backend "
                          << TimeBackendName(primary_cfg.backend)
                          << " -> " << TimeBackendName(alt_req.cfg.backend)
                          << " for label=" << label
                          << " reason=" << primary_error << std::endl;
            } else {
                if (error) {
                    *error = primary_error;
                    if (!alt_error.empty()) {
                        *error += std::string(" | alt_backend(") +
                                  TimeBackendName(alt_req.cfg.backend) + ")=" + alt_error;
                    }
                }
            }
        } else if (!allow_joint_backend_recovery && error) {
            *error = primary_error;
        }
    }
    if (!out->ok || out->trajectory.points.empty()) {
        if (rep) {
            rep->ok = false;
            rep->time_backend = TimeBackendName(primary_cfg.backend);
            rep->reason = error ? *error : out->report.reason;
        }
        return false;
    }
    if (rep) {
        rep->ok = true;
        rep->reason = "ok";
        rep->time_backend = TimeBackendName(out->trajectory.backend);
        rep->max_v_ratio = out->report.max_v_ratio;
        rep->max_a_ratio = out->report.max_a_ratio;
        rep->max_j_ratio = out->report.max_j_ratio;
        rep->N = out->report.num_output_points;
        rep->T_total = out->report.total_time_s;
        rep->dt = (out->trajectory.points.size() >= 2)
                      ? (out->trajectory.points[1].time_from_start_s - out->trajectory.points[0].time_from_start_s)
                      : 0.0;
        rep->min_sigma = std::numeric_limits<double>::infinity();
        rep->min_q_margin = std::numeric_limits<double>::infinity();
    }
    return true;
}

bool RobotAppMotionFacade::ShouldDropMicroTrajectoryLocked(const TimeParameterizationResult& time_result,
                                                           const std::string&,
                                                           std::string* detail) const {
    if (!global_micro_motion_drop_enable_) {
        return false;
    }
    if (!time_result.ok || time_result.trajectory.points.size() < 2) {
        return false;
    }
    if (!(time_result.trajectory.total_time_s >= 0.0) ||
        !std::isfinite(time_result.trajectory.total_time_s) ||
        time_result.trajectory.total_time_s > global_micro_motion_max_time_s_) {
        return false;
    }
    const Eigen::VectorXd& q0 = time_result.trajectory.points.front().q_model.v;
    const Eigen::VectorXd& q1 = time_result.trajectory.points.back().q_model.v;
    if (q0.size() != q1.size() || q0.size() <= 0 || !q0.allFinite() || !q1.allFinite()) {
        return false;
    }
    const double q_delta_inf = (q1 - q0).cwiseAbs().maxCoeff();
    if (!(q_delta_inf <= global_micro_motion_max_delta_rad_ + 1e-12)) {
        return false;
    }
    if (detail) {
        *detail = "micro_motion_drop"
                  " q_delta_inf=" + std::to_string(q_delta_inf) +
                  " total_s=" + std::to_string(time_result.trajectory.total_time_s);
    }
    return true;
}

bool RobotAppMotionFacade::TryRetimedStabilizedTrajectoryLocked(const TimeParameterizationResult& in_time_result,
                                                                const std::string& label,
                                                                TimeParameterizationResult* out_time_result,
                                                                std::string* detail) const {
    if (out_time_result == nullptr) {
        if (detail) *detail = "stabilizer output pointer is null";
        return false;
    }
    if (!global_motion_stabilizer_enable_) {
        return false;
    }
    if (!in_time_result.ok || in_time_result.trajectory.points.size() < 2) {
        return false;
    }
    if (!std::isfinite(in_time_result.trajectory.total_time_s) ||
        in_time_result.trajectory.total_time_s <= 0.0 ||
        in_time_result.trajectory.total_time_s > global_stabilizer_only_shorter_than_s_) {
        return false;
    }
    if (static_cast<int>(in_time_result.trajectory.points.size()) > global_stabilizer_max_knots_) {
        if (detail) {
            *detail = "stabilizer skip: too many knots=" +
                      std::to_string(in_time_result.trajectory.points.size());
        }
        return false;
    }

    const double v_ratio =
        std::isfinite(in_time_result.report.max_v_ratio) ? in_time_result.report.max_v_ratio : 0.0;
    const double a_ratio =
        std::isfinite(in_time_result.report.max_a_ratio) ? in_time_result.report.max_a_ratio : 0.0;
    const double j_ratio =
        std::isfinite(in_time_result.report.max_j_ratio) ? in_time_result.report.max_j_ratio : 0.0;

    const bool over_trigger =
        (v_ratio > global_stabilizer_v_ratio_trigger_ + 1e-9) ||
        (a_ratio > global_stabilizer_a_ratio_trigger_ + 1e-9) ||
        (j_ratio > global_stabilizer_j_ratio_trigger_ + 1e-9);
    if (!over_trigger) {
        return false;
    }

    double stretch = 1.0;
    if (global_stabilizer_v_ratio_target_ > 1e-9) {
        stretch = std::max(stretch, v_ratio / global_stabilizer_v_ratio_target_);
    }
    if (global_stabilizer_a_ratio_target_ > 1e-9) {
        stretch = std::max(stretch, std::sqrt(a_ratio / global_stabilizer_a_ratio_target_));
    }
    if (global_stabilizer_j_ratio_target_ > 1e-9) {
        stretch = std::max(stretch, std::cbrt(j_ratio / global_stabilizer_j_ratio_target_));
    }
    stretch = Clamp(stretch, 1.0, global_stabilizer_max_stretch_);
    if (!(stretch > 1.01)) {
        return false;
    }

    TimeParameterizationRequest req;
    req.joint_path.q_knots.reserve(in_time_result.trajectory.points.size());
    req.preferred_segment_durations_s.reserve(in_time_result.trajectory.points.size() - 1);
    req.cfg = MakeMultiKnotJointSmoothTimeConfig(cfg_.time_cfg, in_time_result.trajectory.points.size());
    req.cfg.backend = in_time_result.trajectory.backend;
    req.cfg.allow_backend_recovery = true;
    if (req.cfg.backend == TimeParameterizationBackend::Ruckig &&
        in_time_result.trajectory.points.size() > 2) {
        req.cfg.ruckig_enable_knot_velocity = true;
    }

    req.joint_path.q_knots.push_back(in_time_result.trajectory.points.front().q_model);
    double prev_t = in_time_result.trajectory.points.front().time_from_start_s;
    for (std::size_t i = 1; i < in_time_result.trajectory.points.size(); ++i) {
        const auto& pt = in_time_result.trajectory.points[i];
        req.joint_path.q_knots.push_back(pt.q_model);
        const double dt_seg = pt.time_from_start_s - prev_t;
        if (!(dt_seg > 0.0) || !std::isfinite(dt_seg)) {
            if (detail) *detail = "stabilizer invalid source timing";
            return false;
        }
        req.preferred_segment_durations_s.push_back(std::max(1e-4, dt_seg * stretch));
        prev_t = pt.time_from_start_s;
    }

    TimeParameterizationResult retimed;
    std::string retime_error;
    if (!system_.time_parameterizer().Parameterize(req, &retimed, &retime_error) ||
        !retimed.ok || retimed.trajectory.points.empty()) {
        if (detail) {
            *detail = "stabilizer retime failed: " + retime_error;
        }
        return false;
    }

    const double max_total_s =
        std::max(1e-3, global_stabilizer_max_total_scale_ * in_time_result.trajectory.total_time_s);
    if (!(retimed.trajectory.total_time_s <= max_total_s + 1e-9)) {
        if (detail) {
            *detail = "stabilizer reject: stretched too long total_s=" +
                      std::to_string(retimed.trajectory.total_time_s) +
                      " limit_s=" + std::to_string(max_total_s);
        }
        return false;
    }

    const double v_new = std::isfinite(retimed.report.max_v_ratio) ? retimed.report.max_v_ratio : v_ratio;
    const double a_new = std::isfinite(retimed.report.max_a_ratio) ? retimed.report.max_a_ratio : a_ratio;
    const double j_new = std::isfinite(retimed.report.max_j_ratio) ? retimed.report.max_j_ratio : j_ratio;
    const bool improved = (v_new <= v_ratio + 1e-9) &&
                          (a_new <= a_ratio + 1e-9) &&
                          (j_new <= j_ratio + 1e-9);
    if (!improved) {
        if (detail) {
            *detail = "stabilizer reject: quality not improved"
                      " old(v,a,j)=(" + std::to_string(v_ratio) + "," +
                      std::to_string(a_ratio) + "," + std::to_string(j_ratio) + ")" +
                      " new(v,a,j)=(" + std::to_string(v_new) + "," +
                      std::to_string(a_new) + "," + std::to_string(j_new) + ")";
        }
        return false;
    }

    *out_time_result = std::move(retimed);
    if (detail) {
        *detail = "stabilizer applied"
                  " label=" + label +
                  " stretch=" + std::to_string(stretch) +
                  " old(v,a,j)=(" + std::to_string(v_ratio) + "," +
                  std::to_string(a_ratio) + "," + std::to_string(j_ratio) + ")" +
                  " new(v,a,j)=(" +
                  std::to_string(out_time_result->report.max_v_ratio) + "," +
                  std::to_string(out_time_result->report.max_a_ratio) + "," +
                  std::to_string(out_time_result->report.max_j_ratio) + ")" +
                  " total_s=" + std::to_string(in_time_result.trajectory.total_time_s) +
                  "->" + std::to_string(out_time_result->trajectory.total_time_s);
    }
    return true;
}

bool RobotAppMotionFacade::EnqueueTimedResultLocked(const TimeParameterizationResult& time_result,
                                                    const std::string& label,
                                                    PlanReport* rep,
                                                    std::string* error) {
    if (ShouldDropMicroTrajectoryLocked(time_result, label, error)) {
        if (global_stabilizer_log_) {
            std::cout << "[planner:global] " << (error ? *error : std::string("micro_motion_drop"))
                      << " label=" << label << "\n";
        }
        if (rep) {
            rep->ok = true;
            rep->reason = "dropped_micro_motion";
            rep->time_backend = TimeBackendName(time_result.trajectory.backend);
            rep->max_v_ratio = time_result.report.max_v_ratio;
            rep->max_a_ratio = time_result.report.max_a_ratio;
            rep->max_j_ratio = time_result.report.max_j_ratio;
            rep->N = time_result.report.num_output_points;
            rep->T_total = time_result.report.total_time_s;
            rep->dt = (time_result.trajectory.points.size() >= 2)
                          ? (time_result.trajectory.points[1].time_from_start_s -
                             time_result.trajectory.points[0].time_from_start_s)
                          : 0.0;
        }
        return true;
    }

    TimeParameterizationResult enqueue_time_result = time_result;
    std::string stabilize_detail;
    if (TryRetimedStabilizedTrajectoryLocked(time_result, label, &enqueue_time_result, &stabilize_detail) &&
        global_stabilizer_log_) {
        std::cout << "[planner:global] " << stabilize_detail << "\n";
    }

    MotionQueueEnqueueResult enqueue_result;
    if (!system_.runtime().EnqueueTimeResult(enqueue_time_result, label, &enqueue_result, error)) {
        if (rep) {
            rep->ok = false;
            rep->reason = enqueue_result.reason.empty() ? (error ? *error : std::string("enqueue failed")) : enqueue_result.reason;
        }
        return false;
    }
    if (!enqueue_time_result.trajectory.points.empty()) {
        last_planned_hw_ = system_.mapper().ModelToHw(enqueue_time_result.trajectory.points.back().q_model).v;
        last_dq_plan_hw_ = Eigen::VectorXd::Zero(kDof);
    }
    return true;
}

bool RobotAppMotionFacade::Enqueue_Joint_PTP(const Eigen::VectorXd& q_target) {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    if (!EnsureInitialized(&error)) return false;
    QHw q_start_hw;
    if (!TryGetCurrentStartHwLocked(&q_start_hw, &error)) return false;
    JointPath joint_path;
    if (!BuildJointPathFromHwSequenceLocked({q_start_hw.v, q_target}, &joint_path, &error)) return false;
    TimeParameterizationResult time_result;
    if (!PlanJointPathLocked(joint_path, DefaultLabel("MoveJ"), nullptr, &time_result, nullptr, nullptr, &error)) return false;
    return EnqueueTimedResultLocked(time_result, DefaultLabel("MoveJ"), nullptr, &error);
}

bool RobotAppMotionFacade::Enqueue_Joint_Sequence(const Eigen::MatrixXd& joint_sequence) {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    if (!EnsureInitialized(&error)) return false;
    QHw q_start_hw;
    if (!TryGetCurrentStartHwLocked(&q_start_hw, &error)) return false;

    std::vector<Eigen::VectorXd> hw_knots;
    hw_knots.push_back(q_start_hw.v);
    if (joint_sequence.rows() == kDof) {
        for (int c = 0; c < joint_sequence.cols(); ++c) hw_knots.push_back(joint_sequence.col(c));
    } else if (joint_sequence.cols() == kDof) {
        for (int r = 0; r < joint_sequence.rows(); ++r) hw_knots.push_back(joint_sequence.row(r).transpose());
    } else {
        return false;
    }

    JointPath joint_path;
    if (!BuildJointPathFromHwSequenceLocked(hw_knots, &joint_path, &error)) return false;
    TimeParameterizationResult time_result;
    if (!PlanJointPathLocked(joint_path, DefaultLabel("MoveJSeq"), nullptr, &time_result, nullptr, nullptr, &error)) return false;
    return EnqueueTimedResultLocked(time_result, DefaultLabel("MoveJSeq"), nullptr, &error);
}

bool RobotAppMotionFacade::Enqueue_Preplanned_TimeResult(const TimeParameterizationResult& time_result,
                                                         const std::string& label) {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    if (!EnsureInitialized(&error)) return false;
    const std::string used_label = label.empty() ? DefaultLabel("Preplanned") : label;
    const bool ok = EnqueueTimedResultLocked(time_result, used_label, nullptr, &error);
    if (!ok) {
        std::cerr << "[RobotAppMotionFacade] Enqueue_Preplanned_TimeResult failed"
                  << " label=" << used_label
                  << " reason=" << error << "\n";
    }
    return ok;
}

bool RobotAppMotionFacade::Enqueue_Cartesian_Line(const Eigen::VectorXd& tool_pose_target) {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    if (!EnsureInitialized(&error)) {
        LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 1,
                           "[RobotAppMotionFacade][MoveL] not initialized: " + error);
        return false;
    }
    QHw q_start_hw;
    if (!TryGetCurrentStartHwLocked(&q_start_hw, &error)) {
        LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 1,
                           "[RobotAppMotionFacade][MoveL] no valid start state: " + error);
        return false;
    }
    CartesianMotionPlanResult plan;
    if (!system_.PlanCartesianMotionPose6FromHw(q_start_hw, tool_pose_target, &plan, &error)) {
        LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 1,
                           "[RobotAppMotionFacade][MoveL] planning failed: " + error +
                           " q_start_hw=" + std::to_string(q_start_hw.v[0]) + "," +
                           std::to_string(q_start_hw.v[1]) + "," +
                           std::to_string(q_start_hw.v[2]) + "," +
                           std::to_string(q_start_hw.v[3]) + "," +
                           std::to_string(q_start_hw.v[4]) + "," +
                           std::to_string(q_start_hw.v[5]));
        return false;
    }
    if (!EnqueueTimedResultLocked(plan.time_result, DefaultLabel("MoveL"), nullptr, &error)) {
        LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 1,
                           "[RobotAppMotionFacade][MoveL] enqueue failed: " + error);
        return false;
    }
    LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 2,
                       "[RobotAppMotionFacade][MoveL] ok total_t=" +
                           std::to_string(plan.time_result.report.total_time_s) +
                           " points=" + std::to_string(plan.time_result.report.num_output_points) +
                           " min_sigma_full=" + std::to_string(plan.line_result.report.min_sigma_full) +
                           " min_sigma_pos=" + std::to_string(plan.line_result.report.min_sigma_pos) +
                           " escape_applied=" + std::to_string(plan.escape_result.report.escape_applied ? 1 : 0));
    return true;
}

bool RobotAppMotionFacade::Enqueue_Cartesian_Line_IndustrialFast(const Eigen::VectorXd& tool_pose_target) {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    if (!EnsureInitialized(&error)) {
        LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 1,
                           "[RobotAppMotionFacade][MoveLFast] not initialized: " + error);
        return false;
    }
    QHw q_start_hw;
    if (!TryGetCurrentStartHwLocked(&q_start_hw, &error)) {
        LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 1,
                           "[RobotAppMotionFacade][MoveLFast] no valid start state: " + error);
        return false;
    }
    CartesianMotionPlanResult plan;
    if (!system_.PlanCartesianMotionIndustrialFastPose6FromHw(q_start_hw, tool_pose_target, &plan, &error)) {
        LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 1,
                           "[RobotAppMotionFacade][MoveLFast] planning failed: " + error);
        return false;
    }
    if (!EnqueueTimedResultLocked(plan.time_result, DefaultLabel("MoveLFast"), nullptr, &error)) {
        LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 1,
                           "[RobotAppMotionFacade][MoveLFast] enqueue failed: " + error);
        return false;
    }
    LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 1,
                       "[RobotAppMotionFacade][MoveLFast] ok reason=" + plan.reason +
                       " total_t=" + std::to_string(plan.time_result.report.total_time_s));
    return true;
}

bool RobotAppMotionFacade::Enqueue_Cartesian_Line_ToolRelative(const Eigen::VectorXd& delta_pose_tool) {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    if (!EnsureInitialized(&error)) {
        LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 1,
                           "[RobotAppMotionFacade][MoveLToolRel] not initialized: " + error);
        return false;
    }
    QHw q_start_hw;
    if (!TryGetCurrentStartHwLocked(&q_start_hw, &error)) {
        LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 1,
                           "[RobotAppMotionFacade][MoveLToolRel] no valid start state: " + error);
        return false;
    }
    pinocchio::SE3 T_start = pinocchio::SE3::Identity();
    if (!system_.ComputeTcpPoseFromHw(q_start_hw, &T_start, &error)) {
        LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 1,
                           "[RobotAppMotionFacade][MoveLToolRel] start FK failed: " + error);
        return false;
    }
    pinocchio::SE3 T_delta = pinocchio::SE3::Identity();
    if (!system_.pose_converter().PoseVecToSE3(delta_pose_tool, &T_delta, &error)) {
        LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 1,
                           "[RobotAppMotionFacade][MoveLToolRel] delta pose conversion failed: " + error);
        return false;
    }
    const pinocchio::SE3 T_target = T_start * T_delta;
    CartesianMotionPlanResult plan;
    if (!system_.PlanCartesianMotionFromHw(q_start_hw, T_target, &plan, &error)) {
        LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 1,
                           "[RobotAppMotionFacade][MoveLToolRel] planning failed: " + error);
        return false;
    }
    if (!EnqueueTimedResultLocked(plan.time_result, DefaultLabel("MoveLToolRel"), nullptr, &error)) {
        LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 1,
                           "[RobotAppMotionFacade][MoveLToolRel] enqueue failed: " + error);
        return false;
    }
    LogCartPlanMessage(cart_plan_log_, cart_plan_log_level_, 2,
                       "[RobotAppMotionFacade][MoveLToolRel] ok total_t=" +
                           std::to_string(plan.time_result.report.total_time_s) +
                           " points=" + std::to_string(plan.time_result.report.num_output_points));
    return true;
}

bool RobotAppMotionFacade::Enqueue_Cartesian_Arc(const Eigen::VectorXd& via_pose_target,
                                                 const Eigen::VectorXd& tool_pose_target) {
    QHw q_start_hw;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        std::string error;
        if (!EnsureInitialized(&error)) return false;
        if (!TryGetCurrentStartHwLocked(&q_start_hw, &error)) return false;
    }

    Eigen::MatrixXd q_traj;
    PlanReport rep;
    if (!SelfTest_MoveC(q_start_hw.v, via_pose_target, tool_pose_target, &q_traj, &rep)) {
        return false;
    }

    JointPath joint_path;
    if (q_traj.cols() <= 0) return false;
    for (int c = 0; c < q_traj.cols(); ++c) {
        joint_path.q_knots.push_back(QModel(q_traj.col(c)));
    }

    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    TimeParameterizationResult time_result;
    TimeParameterizerConfig move_c_time_cfg = cfg_.time_cfg;
    move_c_time_cfg.ruckig_enable_knot_velocity =
        move_c_time_cfg.backend == TimeParameterizationBackend::Ruckig;
    if (!PlanJointPathLocked(joint_path, DefaultLabel("MoveC"), nullptr, &time_result, &move_c_time_cfg, nullptr, &error)) return false;
    return EnqueueTimedResultLocked(time_result, DefaultLabel("MoveC"), nullptr, &error);
}

void RobotAppMotionFacade::UpdateLastOutputsLocked(const MotionExecutorOutput& out) {
    if (!out.command_valid) return;
    last_planned_hw_ = out.q_hw_cmd.v;
    last_dq_plan_hw_ = out.dq_hw_cmd;
    last_send_hw_ = out.q_hw_cmd.v;
    last_dq_out_hw_ = out.dq_hw_cmd;
    motion_active_atomic_.store(out.state == MotionExecutorState::Running, std::memory_order_relaxed);
}

bool RobotAppMotionFacade::Step_Position_Control(Eigen::VectorXd& q_cmd) {
    return Step_Position_Control(q_cmd, dt_);
}

bool RobotAppMotionFacade::Step_Position_Control(Eigen::VectorXd& q_cmd, double dt_meas) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!initialized_) {
        q_cmd = has_feedback_ ? last_feedback_hw_ : Eigen::VectorXd::Zero(kDof);
        return false;
    }
    if (stop_requested_.load(std::memory_order_relaxed)) {
        q_cmd = has_feedback_ ? last_feedback_hw_ : last_send_hw_;
        last_dq_plan_hw_.setZero(kDof);
        last_dq_out_hw_.setZero(kDof);
        motion_active_atomic_.store(false, std::memory_order_relaxed);
        return false;
    }

    MotionExecutorOutput out;
    std::string error;
    const double dt_tick = ClampControlDt(dt_meas, dt_);
    const bool ok = system_.TickRuntime(dt_tick, &out, &error);
    last_lock_wait_us_.store(0, std::memory_order_relaxed);
    if (ok && out.command_valid) {
        last_planned_hw_ = out.q_hw_cmd.v;
        last_dq_plan_hw_ = out.dq_hw_cmd;
        if (post_vaj_limiter_) {
            Eigen::VectorXd filtered_q;
            std::string limit_error;
            if (ApplyPostVAJLimiterLocked(out, dt_tick, &filtered_q, &limit_error)) {
                q_cmd = filtered_q;
                last_send_hw_ = filtered_q;
                last_dq_out_hw_ = post_vaj_dq_hw_;
                motion_active_atomic_.store(out.state == MotionExecutorState::Running, std::memory_order_relaxed);
                return true;
            }
            std::cerr << "[RobotAppMotionFacade] post-VAJ limiter fallback: " << limit_error << std::endl;
            post_vaj_state_valid_ = false;
        }
        q_cmd = out.q_hw_cmd.v;
        UpdateLastOutputsLocked(out);
        return true;
    }
    if (last_send_hw_.size() == kDof && last_send_hw_.allFinite()) {
        q_cmd = last_send_hw_;
    } else if (has_feedback_) {
        q_cmd = last_feedback_hw_;
    } else {
        q_cmd = Eigen::VectorXd::Zero(kDof);
    }
    motion_active_atomic_.store(false, std::memory_order_relaxed);
    return false;
}

long long RobotAppMotionFacade::Consume_Feedback_Pending_Us() {
    return fb_pending_us_.exchange(0, std::memory_order_relaxed);
}

long long RobotAppMotionFacade::Consume_Last_Lock_Wait_Us() {
    return last_lock_wait_us_.exchange(0, std::memory_order_relaxed);
}

void RobotAppMotionFacade::Report_Runtime_Planner_Guard_Clamp(int clamp_axes, double worst_lead) {
    if (clamp_axes <= 0 || !std::isfinite(worst_lead) || worst_lead <= 0.0) {
        return;
    }
    rt_planner_guard_clamp_events_.fetch_add(clamp_axes, std::memory_order_relaxed);
    double prev = rt_planner_guard_worst_lead_.load(std::memory_order_relaxed);
    while (worst_lead > prev &&
           !rt_planner_guard_worst_lead_.compare_exchange_weak(
               prev, worst_lead, std::memory_order_relaxed, std::memory_order_relaxed)) {
    }
}

void RobotAppMotionFacade::Consume_Runtime_Planner_Guard_Stats(int* clamp_events,
                                                               double* worst_lead) {
    if (clamp_events) {
        *clamp_events = rt_planner_guard_clamp_events_.exchange(0, std::memory_order_relaxed);
    }
    if (worst_lead) {
        *worst_lead = rt_planner_guard_worst_lead_.exchange(0.0, std::memory_order_relaxed);
    }
}

bool RobotAppMotionFacade::TryGet_Last_Planned_Hw(Eigen::VectorXd& q_plan_hw) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (last_planned_hw_.size() != kDof) return false;
    q_plan_hw = last_planned_hw_;
    return true;
}

bool RobotAppMotionFacade::TryGet_Last_Planned_Dq_Hw(Eigen::VectorXd& dq_plan_hw) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (last_dq_plan_hw_.size() != kDof) return false;
    dq_plan_hw = last_dq_plan_hw_;
    return true;
}

bool RobotAppMotionFacade::TryGet_Last_Send_Hw(Eigen::VectorXd& q_send_hw) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (last_send_hw_.size() != kDof) return false;
    q_send_hw = last_send_hw_;
    return true;
}

bool RobotAppMotionFacade::TryGet_Last_Dq_Out_Hw(Eigen::VectorXd& dq_out_hw) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (last_dq_out_hw_.size() != kDof) return false;
    dq_out_hw = last_dq_out_hw_;
    return true;
}

bool RobotAppMotionFacade::SelfTest_MoveJ(const Eigen::VectorXd& q_start_hw,
                                          const Eigen::VectorXd& q_goal_hw,
                                          Eigen::MatrixXd* q_traj_out,
                                          PlanReport* rep,
                                          TimeParameterizationResult* time_result_out) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    if (!EnsureInitialized(&error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }
    JointPath joint_path;
    if (!BuildJointPathFromHwSequenceLocked({q_start_hw, q_goal_hw}, &joint_path, &error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }
    TimeParameterizationResult time_result;
    const bool ok = PlanJointPathLocked(joint_path, DefaultLabel("SelfTestMoveJ"), rep, &time_result, nullptr, nullptr, &error);
    if (time_result_out) {
        *time_result_out = time_result;
    }
    if (q_traj_out) {
        *q_traj_out = KnotsToMatrix(joint_path.q_knots);
    }
    if (rep && ok) {
        double min_margin = std::numeric_limits<double>::infinity();
        for (const QModel& q : joint_path.q_knots) {
            min_margin = std::min(min_margin, system_.mapper().MinMarginToJointLimit(q.v));
        }
        rep->min_q_margin = min_margin;
    }
    return ok;
}

bool RobotAppMotionFacade::SelfTest_MoveJSequence(const Eigen::MatrixXd& joint_sequence_hw,
                                                  Eigen::MatrixXd* q_traj_out,
                                                  PlanReport* rep,
                                                  TimeParameterizationResult* time_result_out,
                                                  const std::vector<double>* preferred_segment_durations_s) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    if (!EnsureInitialized(&error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }

    std::vector<Eigen::VectorXd> hw_knots;
    if (joint_sequence_hw.rows() == kDof) {
        for (int c = 0; c < joint_sequence_hw.cols(); ++c) {
            hw_knots.push_back(joint_sequence_hw.col(c));
        }
    } else if (joint_sequence_hw.cols() == kDof) {
        for (int r = 0; r < joint_sequence_hw.rows(); ++r) {
            hw_knots.push_back(joint_sequence_hw.row(r).transpose());
        }
    } else {
        if (rep) {
            rep->ok = false;
            rep->reason = "joint_sequence_hw must be shaped 6xN or Nx6";
        }
        return false;
    }

    if (hw_knots.size() < 2) {
        if (rep) {
            rep->ok = false;
            rep->reason = "joint_sequence_hw must contain at least 2 knots";
        }
        return false;
    }

    JointPath joint_path;
    if (!BuildJointPathFromHwSequenceLocked(hw_knots, &joint_path, &error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }

    TimeParameterizationResult time_result;
    const bool ok = PlanJointPathLocked(joint_path,
                                        DefaultLabel("SelfTestMoveJSeq"),
                                        rep,
                                        &time_result,
                                        nullptr,
                                        preferred_segment_durations_s,
                                        &error);
    if (time_result_out) {
        *time_result_out = time_result;
    }
    if (q_traj_out) {
        *q_traj_out = KnotsToMatrix(joint_path.q_knots);
    }
    if (rep && ok) {
        double min_margin = std::numeric_limits<double>::infinity();
        for (const QModel& q : joint_path.q_knots) {
            min_margin = std::min(min_margin, system_.mapper().MinMarginToJointLimit(q.v));
        }
        rep->min_q_margin = min_margin;
    }
    return ok;
}

bool RobotAppMotionFacade::SelfTest_MoveL(const Eigen::VectorXd& q_start_hw,
                                          const Eigen::VectorXd& tool_pose_target,
                                          Eigen::MatrixXd* q_traj_out,
                                          PlanReport* rep,
                                          TimeParameterizationResult* time_result_out) const {
    return SelfTest_MoveL(q_start_hw, Eigen::VectorXd(), tool_pose_target, q_traj_out, rep, time_result_out);
}

bool RobotAppMotionFacade::SelfTest_MoveL(const Eigen::VectorXd& q_start_hw,
                                          const Eigen::VectorXd& q_ref_hw,
                                          const Eigen::VectorXd& tool_pose_target,
                                          Eigen::MatrixXd* q_traj_out,
                                          PlanReport* rep,
                                          TimeParameterizationResult* time_result_out) const {
    std::lock_guard<std::mutex> lk(mtx_);
    const bool diag_log = std::getenv("SIMDIAG_MOVEL_DIAG_LOG") != nullptr;
    std::string error;
    if (!EnsureInitialized(&error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }
    if (diag_log) {
        std::cout << "[MoveLDiag][Facade] SelfTest_MoveL begin q_start_hw="
                  << q_start_hw.transpose()
                  << " q_ref_hw=";
        if (q_ref_hw.size() == q_start_hw.size()) {
            std::cout << q_ref_hw.transpose();
        } else {
            std::cout << "na";
        }
        std::cout
                  << " pose_target=" << tool_pose_target.transpose() << "\n" << std::flush;
    }
    CartesianMotionPlanResult result;
    const bool ok =
        (q_ref_hw.size() == q_start_hw.size())
            ? system_.PlanCartesianMotionPose6FromHw(QHw(q_start_hw), QHw(q_ref_hw), tool_pose_target, &result, &error)
            : system_.PlanCartesianMotionPose6FromHw(QHw(q_start_hw), tool_pose_target, &result, &error);
    if (!ok) {
        if (diag_log) {
            std::cout << "[MoveLDiag][Facade] SelfTest_MoveL fail reason="
                      << error << "\n" << std::flush;
        }
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }
    if (diag_log) {
        std::cout << "[MoveLDiag][Facade] SelfTest_MoveL ok total_t="
                  << result.time_result.report.total_time_s
                  << " line_knots=" << result.combined_joint_path.q_knots.size()
                  << "\n" << std::flush;
    }
    if (q_traj_out) {
        *q_traj_out = KnotsToMatrix(result.combined_joint_path.q_knots);
    }
    if (time_result_out) {
        *time_result_out = result.time_result;
    }
    if (rep) {
        FillPlanReportFromTimeAndCartesian(result.time_result, result.line_result, rep);
        // Preserve planner stage detail (e.g. reach_priority_scale=...) for runtime diagnostics.
        if (!result.reason.empty()) {
            rep->reason = result.reason;
        }
    }
    return result.ok;
}

bool RobotAppMotionFacade::SelfTest_MoveL_SE3(const Eigen::VectorXd& q_start_hw,
                                              const pinocchio::SE3& target_tcp,
                                              Eigen::MatrixXd* q_traj_out,
                                              PlanReport* rep,
                                              TimeParameterizationResult* time_result_out) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    if (!EnsureInitialized(&error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }
    CartesianMotionPlanResult result;
    if (!system_.PlanCartesianMotionFromHw(QHw(q_start_hw), target_tcp, &result, &error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }
    if (q_traj_out) {
        *q_traj_out = KnotsToMatrix(result.combined_joint_path.q_knots);
    }
    if (time_result_out) {
        *time_result_out = result.time_result;
    }
    if (rep) {
        FillPlanReportFromTimeAndCartesian(result.time_result, result.line_result, rep);
        if (!result.reason.empty()) {
            rep->reason = result.reason;
        }
    }
    return result.ok;
}

bool RobotAppMotionFacade::SelfTest_MoveL_IndustrialFast(const Eigen::VectorXd& q_start_hw,
                                                         const Eigen::VectorXd& tool_pose_target,
                                                         Eigen::MatrixXd* q_traj_out,
                                                         PlanReport* rep,
                                                         TimeParameterizationResult* time_result_out) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    if (!EnsureInitialized(&error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }
    CartesianMotionPlanResult result;
    if (!system_.PlanCartesianMotionIndustrialFastPose6FromHw(QHw(q_start_hw), tool_pose_target, &result, &error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }
    if (q_traj_out) {
        *q_traj_out = KnotsToMatrix(result.combined_joint_path.q_knots);
    }
    if (time_result_out) {
        *time_result_out = result.time_result;
    }
    if (rep) {
        FillPlanReportFromTimeAndCartesian(result.time_result, result.line_result, rep);
        rep->reason = result.reason;
    }
    return result.ok;
}

bool RobotAppMotionFacade::SelfTest_MoveL_IndustrialFast_SE3(const Eigen::VectorXd& q_start_hw,
                                                             const pinocchio::SE3& target_tcp,
                                                             Eigen::MatrixXd* q_traj_out,
                                                             PlanReport* rep,
                                                             TimeParameterizationResult* time_result_out) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    if (!EnsureInitialized(&error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }
    QModel q_start_model;
    if (!system_.mapper().TryHwToModel(QHw(q_start_hw), &q_start_model, &error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }
    CartesianMotionPlanResult result;
    if (!system_.PlanCartesianMotionIndustrialFast(q_start_model, target_tcp, &result, &error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }
    if (q_traj_out) {
        *q_traj_out = KnotsToMatrix(result.combined_joint_path.q_knots);
    }
    if (time_result_out) {
        *time_result_out = result.time_result;
    }
    if (rep) {
        FillPlanReportFromTimeAndCartesian(result.time_result, result.line_result, rep);
        rep->reason = result.reason;
    }
    return result.ok;
}

bool RobotAppMotionFacade::SelfTest_MoveC(const Eigen::VectorXd& q_start_hw,
                                          const Eigen::VectorXd& via_pose_target,
                                          const Eigen::VectorXd& tool_pose_target,
                                          Eigen::MatrixXd* q_traj_out,
                                          PlanReport* rep,
                                          TimeParameterizationResult* time_result_out,
                                          bool override_ik_mode,
                                          IkTaskMode ik_mode_override) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    if (!EnsureInitialized(&error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }

    pinocchio::SE3 T0, T1, T2;
    if (!system_.ComputeTcpPoseFromHw(QHw(q_start_hw), &T0, &error) ||
        !system_.pose_converter().PoseVecToSE3(via_pose_target, &T1, &error) ||
        !system_.pose_converter().PoseVecToSE3(tool_pose_target, &T2, &error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }

    ArcGeometry arc;
    if (!BuildArcGeometry(T0.translation(), T1.translation(), T2.translation(), &arc, &error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }

    const double arc_len = std::abs(arc.sweep_rad) * arc.radius;
    const double rot_len = pinocchio::log3(T0.rotation().transpose() * T2.rotation()).norm();
    const double move_c_pos_step = std::max(2.5e-4, 0.5 * cfg_.line_cfg.interpolation.max_step_pos_m);
    const double move_c_rot_step = std::max(5e-3, 0.5 * cfg_.line_cfg.interpolation.max_step_rot_rad);
    const int n_pos = static_cast<int>(std::ceil(arc_len / move_c_pos_step));
    const int n_rot = static_cast<int>(std::ceil(rot_len / move_c_rot_step));
    const int segments =
        std::max(cfg_.line_cfg.interpolation.min_segments, std::max(16, std::max(n_pos, n_rot)));

    JointPath joint_path;
    std::vector<pinocchio::SE3> reference_poses;
    const Eigen::VectorXd q_start_model = system_.mapper().HwToModel(QHw(q_start_hw)).v;
    joint_path.q_knots.push_back(QModel(q_start_model));
    reference_poses.push_back(T0);

    Eigen::VectorXd q_prev = q_start_model;
    for (int i = 1; i <= segments; ++i) {
        const double s = static_cast<double>(i) / static_cast<double>(segments);
        const pinocchio::SE3 T_ref = InterpolateArcPose(arc, T0, T2, s);

        IkRequest req;
        req.q_seed_model = QModel(q_prev);
        req.q_ref_model = q_start_model;
        req.target_tcp = T_ref;
        req.mode = override_ik_mode
                       ? ik_mode_override
                       : IkTaskMode::Full6D;
        req.cfg = cfg_.line_cfg.ik;
        req.cfg.allow_soft_success = true;
        req.cfg.max_iters = std::max(req.cfg.max_iters, 400);

        IkResult ik_res;
        if (!system_.ik_solver().Solve(req, &ik_res, &error) || !ik_res.ok) {
            if (rep) {
                rep->ok = false;
                rep->reason = ik_res.reason.empty() ? error : ik_res.reason;
            }
            return false;
        }
        q_prev = ik_res.q_solution_model.v;
        joint_path.q_knots.push_back(ik_res.q_solution_model);
        reference_poses.push_back(T_ref);
    }

    RegularizeMonotonicJointPath(&joint_path);
    const double base_q_err = GetEnvDoubleOrDefault("SIMDIAG_MOVEC_SIMPLIFY_QERR_BASE", 2e-4);
    const double base_pos_err = GetEnvDoubleOrDefault("SIMDIAG_MOVEC_SIMPLIFY_POSERR_BASE", 2e-4);
    const double base_rot_err = GetEnvDoubleOrDefault("SIMDIAG_MOVEC_SIMPLIFY_ROTERR_BASE", 2e-3);
    const double max_q_err = GetEnvDoubleOrDefault("SIMDIAG_MOVEC_SIMPLIFY_QERR_MAX", 3.5e-4);
    const double max_pos_err = GetEnvDoubleOrDefault("SIMDIAG_MOVEC_SIMPLIFY_POSERR_MAX", 3.5e-4);
    const double max_rot_err = GetEnvDoubleOrDefault("SIMDIAG_MOVEC_SIMPLIFY_ROTERR_MAX", 3.5e-3);
    const double adaptive_pos_scale = GetEnvDoubleOrDefault("SIMDIAG_MOVEC_SIMPLIFY_POS_ARCLEN", 0.10);
    const double adaptive_rot_scale = GetEnvDoubleOrDefault("SIMDIAG_MOVEC_SIMPLIFY_ROT_ARCLEN", 0.50);
    const double pos_alpha = std::min(1.0, std::max(0.0, arc_len / std::max(1e-6, adaptive_pos_scale)));
    const double rot_alpha = std::min(1.0, std::max(0.0, rot_len / std::max(1e-6, adaptive_rot_scale)));
    const double adaptive_alpha = std::max(pos_alpha, rot_alpha);
    const double simplify_q_err = base_q_err + adaptive_alpha * (max_q_err - base_q_err);
    const double simplify_pos_err = base_pos_err + adaptive_alpha * (max_pos_err - base_pos_err);
    const double simplify_rot_err = base_rot_err + adaptive_alpha * (max_rot_err - base_rot_err);
    const int min_keep_points_env = GetEnvIntOrDefault("SIMDIAG_MOVEC_SIMPLIFY_MIN_POINTS", 0);
    const std::size_t min_keep_points = (min_keep_points_env > 0)
                                            ? static_cast<std::size_t>(min_keep_points_env)
                                            : static_cast<std::size_t>(std::max(6, segments / 8));
    SimplifyJointPathByInterpolationError(system_.fk(),
                                          reference_poses,
                                          &joint_path,
                                          simplify_q_err,
                                          simplify_pos_err,
                                          simplify_rot_err,
                                          min_keep_points);

    TimeParameterizationResult time_result;
    TimeParameterizerConfig move_c_time_cfg = cfg_.time_cfg;
    move_c_time_cfg.ruckig_enable_knot_velocity =
        move_c_time_cfg.backend == TimeParameterizationBackend::Ruckig;
    const bool ok = PlanJointPathLocked(joint_path,
                                        DefaultLabel("SelfTestMoveC"),
                                        rep,
                                        &time_result,
                                        &move_c_time_cfg,
                                        nullptr,
                                        &error);
    if (time_result_out) {
        *time_result_out = time_result;
    }
    if (q_traj_out) {
        *q_traj_out = KnotsToMatrix(joint_path.q_knots);
    }
    if (rep && ok) {
        double min_margin = std::numeric_limits<double>::infinity();
        for (const QModel& q : joint_path.q_knots) {
            min_margin = std::min(min_margin, system_.mapper().MinMarginToJointLimit(q.v));
        }
        rep->min_q_margin = min_margin;
    }
    return ok;
}

bool RobotAppMotionFacade::SampleTrajectory(const TimedJointTrajectory& trajectory,
                                            double sample_dt_s,
                                            std::vector<TimedJointTrajectoryPoint>* samples_out,
                                            std::string* error) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (samples_out == nullptr) {
        if (error) *error = "SampleTrajectory output pointer is null.";
        return false;
    }
    samples_out->clear();
    if (!initialized_) {
        if (error) *error = "RobotAppMotionFacade is not initialized.";
        return false;
    }
    if (trajectory.points.empty()) {
        if (error) *error = "Trajectory is empty.";
        return false;
    }

    const double dt = std::max(1e-4, sample_dt_s);
    const int steps = std::max(1, static_cast<int>(std::ceil(trajectory.total_time_s / dt)));
    samples_out->reserve(static_cast<std::size_t>(steps) + 1);
    for (int i = 0; i <= steps; ++i) {
        const double t = (i == steps) ? trajectory.total_time_s : std::min(trajectory.total_time_s, i * dt);
        TimedJointTrajectoryPoint point;
        std::string local_error;
        if (!system_.time_parameterizer().EvaluateAt(trajectory, t, &point, &local_error)) {
            if (error) *error = local_error;
            samples_out->clear();
            return false;
        }
        samples_out->push_back(std::move(point));
    }
    return true;
}

bool RobotAppMotionFacade::Debug_EvaluateTrajectoryAt(const TimedJointTrajectory& trajectory,
                                                      double time_s,
                                                      TimedJointTrajectoryPoint* point_out,
                                                      std::string* error) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (point_out == nullptr) {
        if (error) *error = "Debug_EvaluateTrajectoryAt output pointer is null.";
        return false;
    }
    if (!initialized_) {
        if (error) *error = "RobotAppMotionFacade is not initialized.";
        return false;
    }
    return system_.time_parameterizer().EvaluateAt(trajectory, time_s, point_out, error);
}

bool RobotAppMotionFacade::SelfTest_JacobianTcpConsistency(const Eigen::VectorXd& q_hw,
                                                           int,
                                                           double dq_eps,
                                                           double* max_err_out,
                                                           PlanReport* rep) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    if (!EnsureInitialized(&error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }
    QModel q_model;
    if (!system_.mapper().TryHwToModel(QHw(q_hw), &q_model, &error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }

    Eigen::MatrixXd J_analytic;
    if (!system_.diff_kin().ComputeTcpJacobianLocal(q_model, &J_analytic, &error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }
    pinocchio::SE3 T0;
    if (!system_.diff_kin().ComputeTcpPose(q_model, &T0, &error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }

    Eigen::MatrixXd J_num(6, q_model.size());
    for (int i = 0; i < q_model.size(); ++i) {
        Eigen::VectorXd qp = q_model.v;
        Eigen::VectorXd qm = q_model.v;
        qp[i] += dq_eps;
        qm[i] -= dq_eps;
        pinocchio::SE3 Tp, Tm;
        if (!system_.diff_kin().ComputeTcpPose(QModel(qp), &Tp, &error) ||
            !system_.diff_kin().ComputeTcpPose(QModel(qm), &Tm, &error)) {
            if (rep) { rep->ok = false; rep->reason = error; }
            return false;
        }
        const Eigen::Matrix<double, 6, 1> ep = pinocchio::log6(T0.inverse() * Tp).toVector();
        const Eigen::Matrix<double, 6, 1> em = pinocchio::log6(T0.inverse() * Tm).toVector();
        J_num.col(i) = (ep - em) / (2.0 * dq_eps);
    }
    const double max_err = (J_analytic - J_num).cwiseAbs().maxCoeff();
    if (max_err_out) *max_err_out = max_err;
    if (rep) {
        rep->ok = std::isfinite(max_err);
        rep->reason = rep->ok ? "ok" : "non_finite_jacobian_error";
    }
    return std::isfinite(max_err);
}

pinocchio::SE3 RobotAppMotionFacade::Debug_GetTcpSE3_FromHw(const Eigen::VectorXd& q_hw) const {
    pinocchio::SE3 out = pinocchio::SE3::Identity();
    std::string error;
    if (!EnsureInitialized(&error) || !system_.ComputeTcpPoseFromHw(QHw(q_hw), &out, &error)) {
        throw std::runtime_error(error);
    }
    return out;
}

bool RobotAppMotionFacade::Debug_SolveIK_TcpSE3(const Eigen::VectorXd& q_seed_hw,
                                                const pinocchio::SE3& T_tcp_target,
                                                Eigen::VectorXd* q_sol_hw,
                                                PlanReport* rep) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    if (!EnsureInitialized(&error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }
    QModel q_seed_model;
    if (!system_.mapper().TryHwToModel(QHw(q_seed_hw), &q_seed_model, &error)) {
        if (rep) { rep->ok = false; rep->reason = error; }
        return false;
    }
    IkRequest req;
    req.q_seed_model = q_seed_model;
    req.q_ref_model = q_seed_model.v;
    req.target_tcp = T_tcp_target;
    req.mode = IkTaskMode::Full6D;
    req.cfg = cfg_.line_cfg.ik;
    IkResult result;
    if (!system_.ik_solver().Solve(req, &result, &error)) {
        if (q_sol_hw) {
            *q_sol_hw = system_.mapper().ModelToHw(result.q_solution_model).v;
        }
        if (rep) {
            rep->ok = false;
            rep->reason = result.reason.empty() ? error : result.reason;
            rep->max_line_dev_m = result.best_metrics.pos_err_m;
            rep->max_rot_err_rad = result.best_metrics.rot_err_rad;
            rep->min_sigma = std::min(result.best_condition.sigma_min_full, result.best_condition.sigma_min_pos);
            rep->min_q_margin = system_.mapper().MinMarginToJointLimit(result.q_solution_model.v);
        }
        return false;
    }
    if (q_sol_hw) {
        *q_sol_hw = system_.mapper().ModelToHw(result.q_solution_model).v;
    }
    if (rep) {
        rep->ok = result.ok;
        rep->reason = result.reason.empty() ? std::string("ok") : result.reason;
        rep->max_line_dev_m = result.final_metrics.pos_err_m;
        rep->max_rot_err_rad = result.final_metrics.rot_err_rad;
        rep->min_sigma = std::min(result.final_condition.sigma_min_full, result.final_condition.sigma_min_pos);
        rep->min_q_margin = system_.mapper().MinMarginToJointLimit(result.q_solution_model.v);
    }
    return result.ok;
}

pinocchio::SE3 RobotAppMotionFacade::fkTool(const Eigen::VectorXd& q_model) const {
    return system_.fk().ComputeTcpPose(QModel(q_model));
}

bool RobotAppMotionFacade::ikDLS(const pinocchio::SE3& T_target,
                                 Eigen::VectorXd& q_io,
                                 const Eigen::VectorXd& q_ref,
                                 double* out_best_pos,
                                 double* out_best_rot) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    if (!EnsureInitialized(&error)) return false;
    IkRequest req;
    req.q_seed_model = QModel(q_io);
    req.q_ref_model = q_ref;
    req.target_tcp = T_target;
    req.mode = IkTaskMode::Full6D;
    req.cfg = cfg_.line_cfg.ik;
    IkResult result;
    if (!system_.ik_solver().Solve(req, &result, &error)) {
        q_io = result.q_solution_model.v;
        if (out_best_pos) *out_best_pos = result.best_metrics.pos_err_m;
        if (out_best_rot) *out_best_rot = result.best_metrics.rot_err_rad;
        return false;
    }
    q_io = result.q_solution_model.v;
    if (out_best_pos) *out_best_pos = result.best_metrics.pos_err_m;
    if (out_best_rot) *out_best_rot = result.best_metrics.rot_err_rad;
    return result.ok;
}

bool RobotAppMotionFacade::planMoveL(const Eigen::VectorXd& q_start_model,
                                     const pinocchio::SE3& T_target,
                                     Segment& out) const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::string error;
    if (!EnsureInitialized(&error)) return false;
    CartesianMotionPlanRequest req;
    req.q_start_model = QModel(q_start_model);
    req.q_ref_model = q_start_model;
    req.target_tcp = T_target;
    req.escape_cfg = cfg_.escape_cfg;
    req.line_cfg = cfg_.line_cfg;
    req.time_cfg = cfg_.time_cfg;
    CartesianMotionPlanResult result;
    if (!system_.motion_planner().Plan(req, &result, &error)) {
        return false;
    }
    out = Segment();
    out.valid = result.ok;
    out.q_model = KnotsToMatrix(result.combined_joint_path.q_knots);
    if (result.time_result.ok) {
        for (const auto& pt : result.time_result.trajectory.points) {
            QHw q_hw = system_.mapper().ModelToHw(pt.q_model);
            std::array<double, 6> sample{};
            for (int i = 0; i < 6; ++i) sample[i] = q_hw.v[i];
            out.samples_hw.push_back(sample);
        }
        out.dt = (result.time_result.trajectory.points.size() >= 2)
                     ? (result.time_result.trajectory.points[1].time_from_start_s - result.time_result.trajectory.points[0].time_from_start_s)
                     : 0.0;
        out.max_v_ratio = result.time_result.report.max_v_ratio;
        out.max_a_ratio = result.time_result.report.max_a_ratio;
        out.max_j_ratio = result.time_result.report.max_j_ratio;
    }
    if (result.line_result.ok) {
        out.min_sigma = std::min(result.line_result.report.min_sigma_full, result.line_result.report.min_sigma_pos);
        out.min_q_margin = result.line_result.report.min_q_margin_rad;
        out.max_line_dev_m = result.line_result.report.max_line_dev_m;
        out.max_rot_err_rad = result.line_result.report.max_rot_err_rad;
    }
    return result.ok;
}

}  // namespace robot
