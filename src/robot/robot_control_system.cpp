#include "robot/robot_control_system.hpp"

#include "robot/application_defaults.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <sstream>

namespace robot {
namespace {

bool TryGetDiagnosticCartesianTimeBackend(TimeParameterizationBackend* backend) {
    if (backend == nullptr) {
        return false;
    }
    const char* raw = std::getenv("SIMDIAG_CART_TIME_BACKEND");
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
        // Default on for Cartesian septic: ruckig-derived duration seeds improve
        // robustness while preserving septic continuity.
        return true;
    }
    return raw[0] != '0';
}

double GetEnvDoubleOrDefault(const char* key, double defv) {
    const char* raw = std::getenv(key);
    if (raw == nullptr || raw[0] == '\0') {
        return defv;
    }
    try {
        return std::stod(std::string(raw));
    } catch (...) {
        return defv;
    }
}

bool GetEnvBoolOrDefault(const char* key, bool defv) {
    const char* raw = std::getenv(key);
    if (raw == nullptr || raw[0] == '\0') {
        return defv;
    }
    if (!std::strcmp(raw, "1") || !std::strcmp(raw, "true") || !std::strcmp(raw, "TRUE") || !std::strcmp(raw, "yes")) {
        return true;
    }
    if (!std::strcmp(raw, "0") || !std::strcmp(raw, "false") || !std::strcmp(raw, "FALSE") || !std::strcmp(raw, "no")) {
        return false;
    }
    return defv;
}

int GetEnvIntOrDefault(const char* key, int defv) {
    const char* raw = std::getenv(key);
    if (raw == nullptr || raw[0] == '\0') {
        return defv;
    }
    try {
        return std::stoi(std::string(raw));
    } catch (...) {
        return defv;
    }
}

RuckigSynchronizationMode GetEnvRuckigSynchronizationOrDefault(const char* key,
                                                               RuckigSynchronizationMode defv) {
    const char* raw = std::getenv(key);
    if (raw == nullptr || raw[0] == '\0') {
        return defv;
    }
    std::string name(raw);
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (name == "time") {
        return RuckigSynchronizationMode::Time;
    }
    if (name == "phase") {
        return RuckigSynchronizationMode::Phase;
    }
    return defv;
}

double ClampScalar(double x, double lo, double hi) {
    return std::max(lo, std::min(hi, x));
}

void ApplyTcpSpeedCapAtConfig(const DifferentialKinematicsService& diff_kin,
                              const JointSpaceMapper& mapper,
                              const QModel& q_model,
                              const Eigen::Vector3d& desired_tcp_dir_world,
                              double tcp_v_lin_limit_m_s,
                              TimeParameterizerConfig* cfg,
                              bool diag_log,
                              const char* tag) {
    if (cfg == nullptr ||
        !(tcp_v_lin_limit_m_s > 1e-6) ||
        !std::isfinite(tcp_v_lin_limit_m_s) ||
        q_model.size() != 6 ||
        !q_model.allFinite()) {
        return;
    }

    Eigen::MatrixXd J_local;
    std::string jac_error;
    if (!diff_kin.ComputeTcpJacobianLocal(q_model, &J_local, &jac_error)) {
        if (diag_log) {
            std::cout << "[MoveLDiag][TcpCap] skip jacobian_failed tag=" << (tag ? tag : "unknown")
                      << " reason=" << jac_error << "\n" << std::flush;
        }
        return;
    }
    if (J_local.rows() < 3 || J_local.cols() != 6) {
        return;
    }

    const JointLimits limits = mapper.limits();
    if (limits.v_max.size() != 6 || !limits.v_max.allFinite()) {
        return;
    }
    const double safety_scale = std::max(1.0, cfg->segment_safety_scale);
    Eigen::Array<double, 6, 1> v_lim =
        (cfg->ruckig_velocity_limit_scale * limits.v_max.array()) / safety_scale;
    v_lim = v_lim.max(1e-6);

    const Eigen::Matrix<double, 3, 6> J_lin = J_local.topRows(3);
    const Eigen::Matrix<double, 3, 6> J_lin_abs = J_lin.cwiseAbs();
    const Eigen::Vector3d row_bound = J_lin_abs * v_lim.matrix();
    const double isotropic_bound = row_bound.norm();
    if (!(isotropic_bound > 1e-9) || !std::isfinite(isotropic_bound)) {
        return;
    }
    double directional_bound = std::numeric_limits<double>::quiet_NaN();
    const double desired_dir_norm = desired_tcp_dir_world.norm();
    if (desired_dir_norm > 1e-9 && std::isfinite(desired_dir_norm)) {
        const Eigen::Vector3d dir_u = desired_tcp_dir_world / desired_dir_norm;
        const Eigen::Array<double, 6, 1> proj_abs =
            (J_lin.transpose() * dir_u).cwiseAbs().array();
        directional_bound = proj_abs.matrix().dot(v_lim.matrix());
    }
    const bool use_directional_bound =
        GetEnvBoolOrDefault("ROBOT_MOVEL_TCP_SPEED_USE_DIRECTIONAL_BOUND", true);
    const double directional_inflate = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_TCP_SPEED_DIRECTIONAL_INFLATE", 1.10), 1.0, 2.0);
    double tcp_speed_upper_bound = isotropic_bound;
    if (use_directional_bound &&
        std::isfinite(directional_bound) &&
        directional_bound > 1e-9) {
        // Prefer direction-aligned bound for translation MoveL so cap mapping
        // tracks commanded path progress instead of worst-case isotropic Jacobian.
        tcp_speed_upper_bound = std::min(isotropic_bound, directional_bound * directional_inflate);
    }

    const double cap_scale = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_TCP_SPEED_CFG_SCALE", 1.00), 0.50, 1.00);
    const double gate_cap = tcp_v_lin_limit_m_s * cap_scale;
    if (tcp_speed_upper_bound <= gate_cap + 1e-9) {
        return;
    }

    const double ratio = ClampScalar(gate_cap / tcp_speed_upper_bound, 0.05, 1.0);
    cfg->ruckig_velocity_limit_scale =
        ClampScalar(cfg->ruckig_velocity_limit_scale * ratio, 0.02, 1.0);
    cfg->ruckig_acceleration_limit_scale =
        ClampScalar(cfg->ruckig_acceleration_limit_scale * std::max(ratio, 0.35), 0.02, 1.0);
    cfg->ruckig_jerk_limit_scale =
        ClampScalar(cfg->ruckig_jerk_limit_scale * std::max(ratio * ratio, 0.20), 0.01, 1.0);
    const bool disable_knot_vel_on_low_ratio =
        GetEnvBoolOrDefault("ROBOT_MOVEL_TCP_SPEED_DISABLE_KNOT_VEL_LOW_RATIO", false);
    if (disable_knot_vel_on_low_ratio && ratio < 0.55) {
        // Keep this as explicit opt-in only. Default preserves knot-velocity
        // continuity to avoid induced stop-go ripple on dense MoveL knots.
        cfg->ruckig_enable_knot_velocity = false;
    }
    cfg->min_segment_duration_s = std::max(cfg->min_segment_duration_s, 0.010);

    if (diag_log) {
        std::cout << "[MoveLDiag][TcpCap] apply tag=" << (tag ? tag : "unknown")
                  << " tcp_bound=" << tcp_speed_upper_bound
                  << " isotropic_bound=" << isotropic_bound
                  << " directional_bound=" << directional_bound
                  << " gate_cap=" << gate_cap
                  << " cfg_cap=" << tcp_v_lin_limit_m_s
                  << " ratio=" << ratio
                  << " scales(v/a/j)=" << cfg->ruckig_velocity_limit_scale
                  << "/" << cfg->ruckig_acceleration_limit_scale
                  << "/" << cfg->ruckig_jerk_limit_scale
                  << "\n" << std::flush;
    }
}

bool EnableMoveLJointRiskHardGate() {
    // Keep translation-dominant joint-risk gate enabled by default so oscillatory
    // joint-space paths are not silently accepted into execution.
    return GetEnvBoolOrDefault("ROBOT_MOVEL_JOINT_RISK_HARD_GATE", true);
}

struct MoveLLineSemanticsRuntimeConfig {
    bool enable{false};
    bool apply_to_translation_dominant_only{true};
    bool disable_industrial_fast{false};
    bool disable_prep_fallback{false};
    bool disable_online_retime{false};
    bool reject_approach_fallback_result{false};
    bool near_singular_xy_failfast{false};
    bool log{false};
    double translation_dominant_min_pos_m{0.02};
    double translation_dominant_max_rot_rad{0.20};
    double translation_only_max_rot_rad{0.02};
    double near_singular_q5_abs_rad{0.12};
    double min_sigma_hard{1e-4};
    double max_line_dev_m{2e-3};
    double max_end_pos_err_m{2e-3};
    double max_end_offaxis_m{2e-3};
    double max_end_rot_err_rad{3e-3};
};

MoveLLineSemanticsRuntimeConfig BuildMoveLLineSemanticsRuntimeConfig(const RobotControlSystemConfig& cfg) {
    MoveLLineSemanticsRuntimeConfig out;
    out.enable = cfg.movel_line_semantics.enable;
    out.apply_to_translation_dominant_only = cfg.movel_line_semantics.apply_to_translation_dominant_only;
    out.disable_industrial_fast = cfg.movel_line_semantics.disable_industrial_fast;
    out.disable_prep_fallback = cfg.movel_line_semantics.disable_prep_fallback;
    out.disable_online_retime = cfg.movel_line_semantics.disable_online_retime;
    out.reject_approach_fallback_result = cfg.movel_line_semantics.reject_approach_fallback_result;
    out.near_singular_xy_failfast = cfg.movel_line_semantics.near_singular_xy_failfast;
    out.log = cfg.movel_line_semantics.log;
    out.translation_dominant_min_pos_m = cfg.movel_line_semantics.translation_dominant_min_pos_m;
    out.translation_dominant_max_rot_rad = cfg.movel_line_semantics.translation_dominant_max_rot_rad;
    out.translation_only_max_rot_rad = cfg.movel_line_semantics.translation_only_max_rot_rad;
    out.near_singular_q5_abs_rad = cfg.movel_line_semantics.near_singular_q5_abs_rad;
    out.min_sigma_hard = cfg.movel_line_semantics.min_sigma_hard;
    out.max_line_dev_m = cfg.movel_line_semantics.max_line_dev_m;
    out.max_end_pos_err_m = cfg.movel_line_semantics.max_end_pos_err_m;
    out.max_end_offaxis_m = cfg.movel_line_semantics.max_end_offaxis_m;
    out.max_end_rot_err_rad = cfg.movel_line_semantics.max_end_rot_err_rad;

    out.enable = GetEnvBoolOrDefault("ROBOT_MOVEL_STRICT_ENABLE", out.enable);
    out.apply_to_translation_dominant_only =
        GetEnvBoolOrDefault("ROBOT_MOVEL_STRICT_TRANSLATION_ONLY", out.apply_to_translation_dominant_only);
    out.disable_industrial_fast =
        GetEnvBoolOrDefault("ROBOT_MOVEL_STRICT_DISABLE_FAST", out.disable_industrial_fast);
    out.disable_prep_fallback =
        GetEnvBoolOrDefault("ROBOT_MOVEL_STRICT_DISABLE_PREP_FALLBACK", out.disable_prep_fallback);
    out.disable_online_retime =
        GetEnvBoolOrDefault("ROBOT_MOVEL_STRICT_DISABLE_ONLINE_RETIME", out.disable_online_retime);
    out.reject_approach_fallback_result =
        GetEnvBoolOrDefault("ROBOT_MOVEL_STRICT_REJECT_APPROACH_RESULT", out.reject_approach_fallback_result);
    out.near_singular_xy_failfast =
        GetEnvBoolOrDefault("ROBOT_MOVEL_STRICT_NEAR_SINGULAR_XY_FAILFAST", out.near_singular_xy_failfast);
    out.log = GetEnvBoolOrDefault("ROBOT_MOVEL_STRICT_LOG", out.log);

    out.translation_dominant_min_pos_m = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_STRICT_MIN_POS_M", out.translation_dominant_min_pos_m), 0.0, 0.5);
    out.translation_dominant_max_rot_rad = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_STRICT_MAX_ROT_RAD", out.translation_dominant_max_rot_rad), 0.0, 1.5);
    out.translation_only_max_rot_rad = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_STRICT_TRANSLATION_ONLY_MAX_ROT_RAD", out.translation_only_max_rot_rad),
        0.0, 0.2);
    out.near_singular_q5_abs_rad = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_STRICT_NEAR_SINGULAR_Q5_RAD", out.near_singular_q5_abs_rad), 1e-4, 1.2);
    out.min_sigma_hard = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_STRICT_MIN_SIGMA_HARD", out.min_sigma_hard), 1e-6, 0.2);
    out.max_line_dev_m = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_STRICT_MAX_LINE_DEV_M", out.max_line_dev_m), 1e-5, 0.05);
    out.max_end_pos_err_m = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_STRICT_MAX_END_POS_ERR_M", out.max_end_pos_err_m), 1e-5, 0.05);
    out.max_end_offaxis_m = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_STRICT_MAX_END_OFFAXIS_M", out.max_end_offaxis_m), 1e-5, 0.05);
    out.max_end_rot_err_rad = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_STRICT_MAX_END_ROT_ERR_RAD", out.max_end_rot_err_rad), 1e-5, 0.2);
    return out;
}

struct MoveLMotionShapeInfo {
    bool translation_dominant{false};
    bool translation_only{false};
    bool xy_translation{false};
    double req_pos_m{0.0};
    double req_rot_rad{0.0};
    int dominant_axis{-1};
};

MoveLMotionShapeInfo ClassifyMoveLMotionShape(const pinocchio::SE3& start_tcp,
                                              const pinocchio::SE3& target_tcp,
                                              const MoveLLineSemanticsRuntimeConfig& policy) {
    MoveLMotionShapeInfo out;
    const Eigen::Vector3d delta = target_tcp.translation() - start_tcp.translation();
    const Eigen::Vector3d abs_delta = delta.cwiseAbs();
    abs_delta.maxCoeff(&out.dominant_axis);
    out.req_pos_m = delta.norm();
    out.req_rot_rad = pinocchio::log6(start_tcp.inverse() * target_tcp).angular().norm();
    out.translation_only = out.req_rot_rad <= policy.translation_only_max_rot_rad;
    out.translation_dominant =
        std::isfinite(out.req_pos_m) &&
        std::isfinite(out.req_rot_rad) &&
        out.req_pos_m >= policy.translation_dominant_min_pos_m &&
        out.req_rot_rad <= policy.translation_dominant_max_rot_rad;
    out.xy_translation = (out.dominant_axis == 0 || out.dominant_axis == 1);
    return out;
}

bool IsNearWristSingularity(const QModel& q_model, double q5_abs_rad) {
    return q_model.size() >= 6 &&
           std::isfinite(q_model.v[4]) &&
           std::abs(q_model.v[4]) <= q5_abs_rad;
}

bool IsNearSingularXYTranslationRequest(bool strict_line_active,
                                        const MoveLMotionShapeInfo& motion_shape,
                                        const QModel& q_start_model,
                                        const MoveLLineSemanticsRuntimeConfig& strict_cfg) {
    (void)strict_line_active;
    // Keep near-singular degrade available in the default MoveL path.
    // Gating this only behind strict mode caused real-hardware failures
    // where generic MoveL never entered the robust near-singular profile.
    if (!GetEnvBoolOrDefault("ROBOT_MOVEL_NEAR_SINGULAR_DEGRADE_ENABLE", true)) {
        return false;
    }
    if (!motion_shape.translation_only || !motion_shape.xy_translation) {
        return false;
    }
    return IsNearWristSingularity(q_start_model, strict_cfg.near_singular_q5_abs_rad);
}

bool EnableTerminalShapingByDefault() {
    return GetEnvBoolOrDefault("SIMDIAG_CART_TERMINAL_SHAPING_ENABLE", false);
}

bool EnableLegacyPathConditioningByDefault() {
    return GetEnvBoolOrDefault("SIMDIAG_CART_LEGACY_PATH_CONDITIONING", false);
}

bool EnableSystemLegacyPathConditioning() {
    // Keep system-layer path conditioning disabled by default.
    // Primary conditioning lives in CartesianMotionPlanner; this avoids
    // double-conditioning the same joint path across layers.
    return GetEnvBoolOrDefault(
        "SIMDIAG_CART_SYSTEM_LEGACY_PATH_CONDITIONING",
        EnableLegacyPathConditioningByDefault());
}

bool EnableMoveLGateRecovery() {
    // Keep gate-recovery opt-in by default. Recovery remains available, but
    // default path avoids unintended second-pass time-law replacement.
    return GetEnvBoolOrDefault("SIMDIAG_MOVEL_GATE_RECOVERY_ENABLE", false);
}

bool EnableMoveLPrepFallback() {
    // Keep one robust fallback path available by default.
    return GetEnvBoolOrDefault("SIMDIAG_MOVEL_PREP_FALLBACK_ENABLE", true);
}

bool EnableMoveLApproachFallback() {
    // Keep approach fallback enabled by default for robustness. It can be
    // disabled explicitly when benchmarking strict single-pass behavior.
    return GetEnvBoolOrDefault("SIMDIAG_MOVEL_APPROACH_FALLBACK_ENABLE", true);
}

void ApplyNearSingularXYDegradeProfile(const QModel& q_start_model,
                                       const MoveLMotionShapeInfo& motion_shape,
                                       CartesianMotionPlanRequest* request,
                                       bool strict_log,
                                       const char* tag) {
    if (request == nullptr) {
        return;
    }
    request->escape_cfg.allow_fallback_without_escape = true;
    request->escape_cfg.max_candidates = std::max(request->escape_cfg.max_candidates, 160);
    request->escape_cfg.base_step_rad =
        ClampScalar(std::max(request->escape_cfg.base_step_rad, 0.06), 0.01, 0.30);
    request->escape_cfg.max_step_rad =
        ClampScalar(std::max(request->escape_cfg.max_step_rad, 0.45), 0.05, 1.20);
    request->escape_cfg.max_position_drift_m =
        ClampScalar(std::max(request->escape_cfg.max_position_drift_m, 0.08), 0.005, 0.35);
    request->escape_cfg.max_rotation_drift_rad =
        ClampScalar(std::max(request->escape_cfg.max_rotation_drift_rad, 0.45), 0.05, 1.20);

    const double line_budget_ms = std::clamp(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_NEAR_SINGULAR_LINE_BUDGET_MS", 1800.0), 600.0, 5000.0);
    request->line_cfg.max_planning_time_ms = std::max(request->line_cfg.max_planning_time_ms, line_budget_ms);
    request->line_cfg.max_seed_candidates = std::max(request->line_cfg.max_seed_candidates, 14);
    request->line_cfg.max_subdivide_depth = std::max(request->line_cfg.max_subdivide_depth, 6);
    request->line_cfg.ik.max_iters = std::max(request->line_cfg.ik.max_iters, 360);
    request->line_cfg.ik.max_line_search_steps =
        std::max(request->line_cfg.ik.max_line_search_steps, 14);
    request->line_cfg.ik.allow_soft_success = true;
    // Densify waypoints in near-singular XY translation to reduce large per-knot IK jumps.
    request->line_cfg.interpolation.max_step_pos_m =
        std::min(request->line_cfg.interpolation.max_step_pos_m, 0.0045);
    request->line_cfg.interpolation.max_step_rot_rad =
        std::min(request->line_cfg.interpolation.max_step_rot_rad, 0.03);

    request->time_cfg.allow_backend_recovery = true;
    request->time_cfg.translation_dominant_terminal_shaping =
        EnableTerminalShapingByDefault();

    if (strict_log) {
        std::cout << "[MoveLDiag][Strict] " << (tag ? tag : "near_singular_xy_degrade")
                  << " dominant_axis=" << motion_shape.dominant_axis
                  << " |q5|=" << std::abs(q_start_model.v[4])
                  << " max_candidates=" << request->escape_cfg.max_candidates
                  << " line_budget_ms=" << request->line_cfg.max_planning_time_ms
                  << " max_seeds=" << request->line_cfg.max_seed_candidates
                  << " max_depth=" << request->line_cfg.max_subdivide_depth
                  << "\n" << std::flush;
    }
}

bool TryComputeFinalPoseFromPlan(const ForwardKinematicsService& fk,
                                 const CartesianMotionPlanResult& result,
                                 const QModel& q_start_model,
                                 pinocchio::SE3* out,
                                 std::string* error) {
    if (out == nullptr) {
        if (error) *error = "final_pose output pointer is null.";
        return false;
    }
    QModel q_eval = q_start_model;
    if (!result.time_result.trajectory.points.empty()) {
        q_eval = result.time_result.trajectory.points.back().q_model;
    } else if (!result.combined_joint_path.q_knots.empty()) {
        q_eval = result.combined_joint_path.q_knots.back();
    } else if (!result.line_result.joint_path.q_knots.empty()) {
        q_eval = result.line_result.joint_path.q_knots.back();
    }
    std::string fk_error;
    if (!fk.ComputeTcpPose(q_eval, out, &fk_error)) {
        if (error) *error = "final_pose fk_failed: " + fk_error;
        return false;
    }
    return true;
}

bool PassMoveLStrictLineSemanticsAudit(const MoveLLineSemanticsRuntimeConfig& policy,
                                       const MoveLMotionShapeInfo& shape,
                                       const ForwardKinematicsService& fk,
                                       const CartesianMotionPlanResult& result,
                                       const QModel& q_start_model,
                                       const pinocchio::SE3& start_tcp,
                                       const pinocchio::SE3& target_tcp,
                                       std::string* reason) {
    if (!policy.enable) {
        return true;
    }
    if (policy.apply_to_translation_dominant_only && !shape.translation_dominant) {
        return true;
    }
    const bool near_wrist_translation =
        shape.translation_only &&
        IsNearWristSingularity(q_start_model, policy.near_singular_q5_abs_rad);
    if (!result.ok || !result.time_result.ok) {
        if (reason) *reason = "strict_line invalid_result";
        return false;
    }
    if (policy.reject_approach_fallback_result &&
        !near_wrist_translation &&
        result.reason.find("ok_via_approach_pose") != std::string::npos) {
        if (reason) *reason = "strict_line approach_fallback_result_not_allowed";
        return false;
    }
    double effective_min_sigma_hard = policy.min_sigma_hard;
    if (near_wrist_translation) {
        const double singular_floor = ClampScalar(
            GetEnvDoubleOrDefault("ROBOT_MOVEL_STRICT_SINGULAR_MIN_SIGMA_HARD", 5e-5),
            1e-7, std::max(1e-7, policy.min_sigma_hard));
        effective_min_sigma_hard = std::min(effective_min_sigma_hard, singular_floor);
    }
    if (result.line_result.report.min_sigma_full < effective_min_sigma_hard) {
        if (reason) {
            *reason = "strict_line min_sigma=" + std::to_string(result.line_result.report.min_sigma_full) +
                      " < " + std::to_string(effective_min_sigma_hard);
        }
        return false;
    }
    if (near_wrist_translation &&
        policy.log &&
        std::isfinite(result.line_result.report.min_sigma_full) &&
        result.line_result.report.min_sigma_full < policy.min_sigma_hard) {
        std::cout << "[MoveLDiag][Strict] near_singular sigma relaxed"
                  << " min_sigma=" << result.line_result.report.min_sigma_full
                  << " hard_floor=" << effective_min_sigma_hard
                  << " default_hard=" << policy.min_sigma_hard
                  << "\n" << std::flush;
    }
    if (result.line_result.report.max_line_dev_m > policy.max_line_dev_m) {
        if (reason) {
            *reason = "strict_line max_line_dev=" + std::to_string(result.line_result.report.max_line_dev_m) +
                      " > " + std::to_string(policy.max_line_dev_m);
        }
        return false;
    }

    if (shape.translation_only && shape.req_pos_m > 1e-9 &&
        !result.time_result.trajectory.points.empty()) {
        const Eigen::Vector3d p0 = start_tcp.translation();
        const Eigen::Vector3d p1 = target_tcp.translation();
        const Eigen::Vector3d line_vec = p1 - p0;
        const double req_dist = line_vec.norm();
        if (!(req_dist > 1e-9) || !std::isfinite(req_dist)) {
            if (reason) *reason = "strict_line invalid_request_distance";
            return false;
        }
        const Eigen::Vector3d dir = line_vec / req_dist;
        Eigen::Vector3d prev = p0;
        double path_len = 0.0;
        double max_time_line_dev = 0.0;
        std::string fk_error;
        pinocchio::SE3 tcp = pinocchio::SE3::Identity();
        for (const auto& pt : result.time_result.trajectory.points) {
            if (!fk.ComputeTcpPose(pt.q_model, &tcp, &fk_error)) {
                if (reason) *reason = "strict_line time_path_fk_failed: " + fk_error;
                return false;
            }
            const Eigen::Vector3d p = tcp.translation();
            path_len += (p - prev).norm();
            prev = p;
            const Eigen::Vector3d rel = p - p0;
            const double s = rel.dot(dir);
            const Eigen::Vector3d p_line = p0 + s * dir;
            max_time_line_dev = std::max(max_time_line_dev, (p - p_line).norm());
        }
        if (max_time_line_dev > policy.max_line_dev_m) {
            if (reason) {
                *reason = "strict_line time_path_max_line_dev=" + std::to_string(max_time_line_dev) +
                          " > " + std::to_string(policy.max_line_dev_m);
            }
            return false;
        }
        const double max_path_ratio = ClampScalar(
            GetEnvDoubleOrDefault("ROBOT_MOVEL_STRICT_MAX_PATH_RATIO", 3.0), 1.0, 80.0);
        const double path_ratio = path_len / req_dist;
        if (!std::isfinite(path_ratio) || path_ratio > max_path_ratio) {
            if (reason) {
                *reason = "strict_line path_ratio=" + std::to_string(path_ratio) +
                          " > " + std::to_string(max_path_ratio);
            }
            return false;
        }
    }

    pinocchio::SE3 final_tcp = pinocchio::SE3::Identity();
    std::string final_pose_error;
    if (!TryComputeFinalPoseFromPlan(fk, result, q_start_model, &final_tcp, &final_pose_error)) {
        if (reason) *reason = "strict_line " + final_pose_error;
        return false;
    }

    const double end_pos_err_m = (final_tcp.translation() - target_tcp.translation()).norm();
    if (end_pos_err_m > policy.max_end_pos_err_m) {
        if (reason) {
            *reason = "strict_line end_pos_err=" + std::to_string(end_pos_err_m) +
                      " > " + std::to_string(policy.max_end_pos_err_m);
        }
        return false;
    }

    const double end_rot_err_rad =
        pinocchio::log3(target_tcp.rotation().transpose() * final_tcp.rotation()).norm();
    if (shape.translation_only && end_rot_err_rad > policy.max_end_rot_err_rad) {
        if (reason) {
            *reason = "strict_line end_rot_err=" + std::to_string(end_rot_err_rad) +
                      " > " + std::to_string(policy.max_end_rot_err_rad);
        }
        return false;
    }

    if (shape.translation_only && shape.req_pos_m > 1e-9) {
        const Eigen::Vector3d line_vec = target_tcp.translation() - start_tcp.translation();
        const Eigen::Vector3d dir = line_vec / shape.req_pos_m;
        const Eigen::Vector3d rel = final_tcp.translation() - start_tcp.translation();
        const double progress = rel.dot(dir);
        const Eigen::Vector3d closest = start_tcp.translation() + progress * dir;
        const double end_offaxis = (final_tcp.translation() - closest).norm();
        if (end_offaxis > policy.max_end_offaxis_m) {
            if (reason) {
                *reason = "strict_line end_offaxis=" + std::to_string(end_offaxis) +
                          " > " + std::to_string(policy.max_end_offaxis_m);
            }
            return false;
        }
    }
    return true;
}

struct OnlineMoveLStabilityConfig {
    bool enabled{false};
    bool log{false};
    int slowdown_passes{5};
    double slowdown_v_scale{0.72};
    double slowdown_a_scale{0.52};
    double slowdown_j_scale{0.40};
    bool allow_backend_switch{true};
    int backend_switch_passes{1};
    double slowdown_segment_safety_growth{1.03};
    double slowdown_min_segment_increment_s{0.0010};
    double guard_min_sigma{0.0};
    double guard_max_total_time_s{3.0};
    double guard_max_abs_dq{1.0};
    double guard_max_abs_ddq{0.75};
    double guard_max_abs_jerk_proxy{12.0};
    double guard_max_abs_ddq_wrist{0.90};
    double guard_max_abs_jerk_proxy_wrist{12.0};
    double guard_max_severity{4.0};
    double sample_dt_s{0.004};
    // For translation-dominant MoveL, prefer Ruckig when risk-gate passes and
    // severity is close to Septic, to avoid periodic TCP speed troughs.
    bool prefer_ruckig_for_translation{true};
    double prefer_ruckig_severity_ratio{1.25};
    double prefer_ruckig_severity_delta{0.80};
};

struct OnlineTrajectoryMetrics {
    bool valid{false};
    double max_abs_dq{0.0};
    double max_abs_ddq{0.0};
    double max_abs_jerk_proxy{0.0};
    double max_abs_ddq_wrist{0.0};
    double max_abs_jerk_proxy_wrist{0.0};
    double rms_ddq{0.0};
    double rms_jerk_proxy{0.0};
    double severity{std::numeric_limits<double>::infinity()};
};

struct OnlineMoveLTrialCandidate {
    bool valid{false};
    bool gate_pass{false};
    int slowdown_pass{0};
    TimeParameterizationBackend backend{TimeParameterizationBackend::Ruckig};
    double velocity_limit_scale{1.0};
    double acceleration_limit_scale{1.0};
    double jerk_limit_scale{1.0};
    OnlineTrajectoryMetrics metrics{};
    TimeParameterizationResult time_result{};
};

OnlineMoveLStabilityConfig BuildOnlineMoveLStabilityConfig() {
    OnlineMoveLStabilityConfig cfg;
    cfg.enabled =
        GetEnvBoolOrDefault("SIMDIAG_MOVEL_ONLINE_V1_ENABLE",
                            GetEnvBoolOrDefault("SIMDIAG_RANDDIR_V1_ENABLE", cfg.enabled));
    cfg.log =
        GetEnvBoolOrDefault("SIMDIAG_MOVEL_ONLINE_V1_LOG",
                            GetEnvBoolOrDefault("SIMDIAG_RANDDIR_V1_LOG", cfg.log));
    cfg.slowdown_passes =
        std::max(0, GetEnvIntOrDefault("SIMDIAG_MOVEL_ONLINE_V1_SLOWDOWN_PASSES",
                                       GetEnvIntOrDefault("SIMDIAG_RANDDIR_V1_SLOWDOWN_PASSES",
                                                          cfg.slowdown_passes)));
    cfg.slowdown_v_scale =
        ClampScalar(GetEnvDoubleOrDefault("SIMDIAG_MOVEL_ONLINE_V1_SLOWDOWN_V_SCALE",
                                          GetEnvDoubleOrDefault("SIMDIAG_RANDDIR_V1_SLOWDOWN_V_SCALE",
                                                                cfg.slowdown_v_scale)),
                    0.05,
                    1.0);
    cfg.slowdown_a_scale =
        ClampScalar(GetEnvDoubleOrDefault("SIMDIAG_MOVEL_ONLINE_V1_SLOWDOWN_A_SCALE",
                                          GetEnvDoubleOrDefault("SIMDIAG_RANDDIR_V1_SLOWDOWN_A_SCALE",
                                                                cfg.slowdown_a_scale)),
                    0.05,
                    1.0);
    cfg.slowdown_j_scale =
        ClampScalar(GetEnvDoubleOrDefault("SIMDIAG_MOVEL_ONLINE_V1_SLOWDOWN_J_SCALE",
                                          GetEnvDoubleOrDefault("SIMDIAG_RANDDIR_V1_SLOWDOWN_J_SCALE",
                                                                cfg.slowdown_j_scale)),
                    0.02,
                    1.0);
    cfg.allow_backend_switch =
        GetEnvBoolOrDefault("SIMDIAG_MOVEL_ONLINE_V1_BACKEND_SWITCH_ENABLE", cfg.allow_backend_switch);
    cfg.backend_switch_passes =
        std::max(0, GetEnvIntOrDefault("SIMDIAG_MOVEL_ONLINE_V1_BACKEND_SWITCH_PASSES", cfg.backend_switch_passes));
    cfg.slowdown_segment_safety_growth =
        ClampScalar(GetEnvDoubleOrDefault("SIMDIAG_MOVEL_ONLINE_V1_SAFETY_GROWTH",
                                          cfg.slowdown_segment_safety_growth),
                    1.0,
                    1.30);
    cfg.slowdown_min_segment_increment_s =
        ClampScalar(GetEnvDoubleOrDefault("SIMDIAG_MOVEL_ONLINE_V1_MIN_SEG_INC_S",
                                          cfg.slowdown_min_segment_increment_s),
                    0.0,
                    0.02);
    cfg.guard_min_sigma =
        std::max(0.0,
                 GetEnvDoubleOrDefault("SIMDIAG_MOVEL_ONLINE_V1_GUARD_MIN_SIGMA",
                                       GetEnvDoubleOrDefault("SIMDIAG_RANDDIR_V1_GUARD_MIN_SIGMA",
                                                             cfg.guard_min_sigma)));
    cfg.guard_max_total_time_s =
        std::max(0.0,
                 GetEnvDoubleOrDefault("SIMDIAG_MOVEL_ONLINE_V1_GUARD_MAX_TOTAL_T_S",
                                       cfg.guard_max_total_time_s));
    cfg.guard_max_abs_dq =
        std::max(0.0,
                 GetEnvDoubleOrDefault("SIMDIAG_MOVEL_ONLINE_V1_GUARD_MAX_ABS_DQ",
                                       GetEnvDoubleOrDefault("SIMDIAG_RANDDIR_V1_GUARD_MAX_ABS_DQ",
                                                             cfg.guard_max_abs_dq)));
    cfg.guard_max_abs_ddq =
        std::max(0.0,
                 GetEnvDoubleOrDefault("SIMDIAG_MOVEL_ONLINE_V1_GUARD_MAX_ABS_DDQ",
                                       GetEnvDoubleOrDefault("SIMDIAG_RANDDIR_V1_GUARD_MAX_ABS_DDQ",
                                                             cfg.guard_max_abs_ddq)));
    cfg.guard_max_abs_jerk_proxy =
        std::max(0.0,
                 GetEnvDoubleOrDefault("SIMDIAG_MOVEL_ONLINE_V1_GUARD_MAX_ABS_JERK",
                                       GetEnvDoubleOrDefault("SIMDIAG_RANDDIR_V1_GUARD_MAX_ABS_JERK",
                                                             cfg.guard_max_abs_jerk_proxy)));
    cfg.guard_max_abs_ddq_wrist =
        std::max(0.0,
                 GetEnvDoubleOrDefault("SIMDIAG_MOVEL_ONLINE_V1_GUARD_MAX_ABS_DDQ_WRIST",
                                       cfg.guard_max_abs_ddq_wrist));
    cfg.guard_max_abs_jerk_proxy_wrist =
        std::max(0.0,
                 GetEnvDoubleOrDefault("SIMDIAG_MOVEL_ONLINE_V1_GUARD_MAX_ABS_JERK_WRIST",
                                       cfg.guard_max_abs_jerk_proxy_wrist));
    cfg.guard_max_severity =
        std::max(0.0,
                 GetEnvDoubleOrDefault("SIMDIAG_MOVEL_ONLINE_V1_GUARD_MAX_SEVERITY",
                                       GetEnvDoubleOrDefault("SIMDIAG_RANDDIR_V1_GUARD_MAX_SEVERITY",
                                                             cfg.guard_max_severity)));
    cfg.sample_dt_s =
        ClampScalar(GetEnvDoubleOrDefault("SIMDIAG_MOVEL_ONLINE_V1_SAMPLE_DT_S", cfg.sample_dt_s),
                    0.001,
                    0.05);
    cfg.prefer_ruckig_for_translation =
        GetEnvBoolOrDefault("SIMDIAG_MOVEL_ONLINE_V1_PREFER_RUCKIG_TRANSLATION",
                            cfg.prefer_ruckig_for_translation);
    cfg.prefer_ruckig_severity_ratio =
        ClampScalar(GetEnvDoubleOrDefault("SIMDIAG_MOVEL_ONLINE_V1_PREFER_RUCKIG_SEVERITY_RATIO",
                                          cfg.prefer_ruckig_severity_ratio),
                    1.0,
                    3.0);
    cfg.prefer_ruckig_severity_delta =
        ClampScalar(GetEnvDoubleOrDefault("SIMDIAG_MOVEL_ONLINE_V1_PREFER_RUCKIG_SEVERITY_DELTA",
                                          cfg.prefer_ruckig_severity_delta),
                    0.0,
                    10.0);
    return cfg;
}

double ComputeOnlineTrajectorySeverity(const OnlineTrajectoryMetrics& metrics) {
    return metrics.max_abs_ddq +
           0.15 * metrics.max_abs_jerk_proxy +
           0.45 * metrics.max_abs_ddq_wrist +
           0.06 * metrics.max_abs_jerk_proxy_wrist +
           2.0 * metrics.rms_ddq +
           0.15 * metrics.rms_jerk_proxy;
}

bool EvaluateOnlineTrajectoryMetrics(const TrajectoryTimeParameterizer& time_parameterizer,
                                     const TimeParameterizationResult& time_result,
                                     double sample_dt_s,
                                     OnlineTrajectoryMetrics* out,
                                     std::string* error) {
    if (out == nullptr) {
        if (error) {
            *error = "EvaluateOnlineTrajectoryMetrics output pointer is null.";
        }
        return false;
    }
    *out = OnlineTrajectoryMetrics();
    if (!time_result.ok) {
        return true;
    }

    const TimedJointTrajectory& trajectory = time_result.trajectory;
    const double total_time = std::max(1e-9, trajectory.total_time_s);
    const double dt = std::max(1e-4, sample_dt_s);
    const int sample_count =
        std::max(2, std::min(5000, static_cast<int>(std::ceil(total_time / dt)) + 1));

    double sum_sq_ddq = 0.0;
    int ddq_count = 0;
    double sum_sq_jerk = 0.0;
    int jerk_count = 0;
    bool have_prev = false;
    TimedJointTrajectoryPoint prev;
    for (int i = 0; i < sample_count; ++i) {
        const double alpha = static_cast<double>(i) / static_cast<double>(sample_count - 1);
        const double t = alpha * total_time;
        TimedJointTrajectoryPoint sample;
        std::string eval_error;
        if (!time_parameterizer.EvaluateAt(trajectory, t, &sample, &eval_error)) {
            if (error) {
                *error = eval_error;
            }
            return false;
        }

        if (sample.dq_model.size() > 0) {
            out->max_abs_dq = std::max(out->max_abs_dq, sample.dq_model.cwiseAbs().maxCoeff());
        }
        if (sample.ddq_model.size() > 0) {
            out->max_abs_ddq = std::max(out->max_abs_ddq, sample.ddq_model.cwiseAbs().maxCoeff());
            if (sample.ddq_model.size() >= 3) {
                const int wrist_begin = sample.ddq_model.size() - 3;
                out->max_abs_ddq_wrist =
                    std::max(out->max_abs_ddq_wrist,
                             sample.ddq_model.tail(sample.ddq_model.size() - wrist_begin).cwiseAbs().maxCoeff());
            }
            sum_sq_ddq += sample.ddq_model.squaredNorm();
            ddq_count += sample.ddq_model.size();
        }
        if (have_prev &&
            sample.ddq_model.size() > 0 &&
            sample.ddq_model.size() == prev.ddq_model.size()) {
            const double local_dt =
                std::max(1e-6, sample.time_from_start_s - prev.time_from_start_s);
            const Eigen::VectorXd jerk = (sample.ddq_model - prev.ddq_model) / local_dt;
            if (jerk.size() > 0) {
                out->max_abs_jerk_proxy =
                    std::max(out->max_abs_jerk_proxy, jerk.cwiseAbs().maxCoeff());
                if (jerk.size() >= 3) {
                    const int wrist_begin = jerk.size() - 3;
                    out->max_abs_jerk_proxy_wrist =
                        std::max(out->max_abs_jerk_proxy_wrist,
                                 jerk.tail(jerk.size() - wrist_begin).cwiseAbs().maxCoeff());
                }
                sum_sq_jerk += jerk.squaredNorm();
                jerk_count += jerk.size();
            }
        }
        prev = std::move(sample);
        have_prev = true;
    }
    if (ddq_count > 0) {
        out->rms_ddq = std::sqrt(sum_sq_ddq / static_cast<double>(ddq_count));
    }
    if (jerk_count > 0) {
        out->rms_jerk_proxy = std::sqrt(sum_sq_jerk / static_cast<double>(jerk_count));
    }
    out->severity = ComputeOnlineTrajectorySeverity(*out);
    out->valid = true;
    return true;
}

bool OnlineMoveLTrialPassesRiskGate(const OnlineMoveLStabilityConfig& cfg,
                                    double min_sigma_full,
                                    const OnlineMoveLTrialCandidate& trial) {
    if (!trial.valid || !trial.metrics.valid) {
        return false;
    }
    if (cfg.guard_min_sigma > 0.0 &&
        std::isfinite(min_sigma_full) &&
        min_sigma_full < cfg.guard_min_sigma) {
        return false;
    }
    if (cfg.guard_max_total_time_s > 0.0 &&
        std::isfinite(trial.time_result.report.total_time_s) &&
        trial.time_result.report.total_time_s > cfg.guard_max_total_time_s) {
        return false;
    }
    if (cfg.guard_max_abs_dq > 0.0 &&
        trial.metrics.max_abs_dq > cfg.guard_max_abs_dq) {
        return false;
    }
    if (cfg.guard_max_abs_ddq > 0.0 &&
        trial.metrics.max_abs_ddq > cfg.guard_max_abs_ddq) {
        return false;
    }
    if (cfg.guard_max_abs_jerk_proxy > 0.0 &&
        trial.metrics.max_abs_jerk_proxy > cfg.guard_max_abs_jerk_proxy) {
        return false;
    }
    if (cfg.guard_max_abs_ddq_wrist > 0.0 &&
        trial.metrics.max_abs_ddq_wrist > cfg.guard_max_abs_ddq_wrist) {
        return false;
    }
    if (cfg.guard_max_abs_jerk_proxy_wrist > 0.0 &&
        trial.metrics.max_abs_jerk_proxy_wrist > cfg.guard_max_abs_jerk_proxy_wrist) {
        return false;
    }
    if (cfg.guard_max_severity > 0.0 &&
        trial.metrics.severity > cfg.guard_max_severity) {
        return false;
    }
    return true;
}

bool IsBetterOnlineMoveLTrial(const OnlineMoveLTrialCandidate& lhs,
                              const OnlineMoveLTrialCandidate& rhs,
                              bool prefer_ruckig_for_translation,
                              double prefer_ruckig_severity_ratio,
                              double prefer_ruckig_severity_delta) {
    if (!lhs.valid) return false;
    if (!rhs.valid) return true;
    if (lhs.gate_pass != rhs.gate_pass) return lhs.gate_pass;
    if (prefer_ruckig_for_translation &&
        lhs.gate_pass &&
        rhs.gate_pass &&
        lhs.backend != rhs.backend &&
        lhs.metrics.valid &&
        rhs.metrics.valid) {
        const bool lhs_ruckig = (lhs.backend == TimeParameterizationBackend::Ruckig);
        const bool rhs_ruckig = (rhs.backend == TimeParameterizationBackend::Ruckig);
        if (lhs_ruckig != rhs_ruckig) {
            const OnlineMoveLTrialCandidate& ruckig_trial = lhs_ruckig ? lhs : rhs;
            const OnlineMoveLTrialCandidate& septic_trial = lhs_ruckig ? rhs : lhs;
            const double allowed_ruckig_severity =
                septic_trial.metrics.severity * prefer_ruckig_severity_ratio +
                prefer_ruckig_severity_delta;
            if (ruckig_trial.metrics.severity <= allowed_ruckig_severity) {
                return lhs_ruckig;
            }
        }
    }
    if (lhs.metrics.valid != rhs.metrics.valid) return lhs.metrics.valid;
    if (lhs.metrics.valid && rhs.metrics.valid &&
        std::abs(lhs.metrics.severity - rhs.metrics.severity) > 1e-9) {
        return lhs.metrics.severity < rhs.metrics.severity;
    }
    const bool lhs_t_ok =
        std::isfinite(lhs.time_result.report.total_time_s) &&
        lhs.time_result.report.total_time_s > 0.0;
    const bool rhs_t_ok =
        std::isfinite(rhs.time_result.report.total_time_s) &&
        rhs.time_result.report.total_time_s > 0.0;
    if (lhs_t_ok != rhs_t_ok) return lhs_t_ok;
    if (lhs_t_ok && rhs_t_ok &&
        std::abs(lhs.time_result.report.total_time_s - rhs.time_result.report.total_time_s) > 1e-9) {
        return lhs.time_result.report.total_time_s < rhs.time_result.report.total_time_s;
    }
    return lhs.slowdown_pass < rhs.slowdown_pass;
}

TimeParameterizerConfig BuildOnlineSlowdownTimeConfig(const TimeParameterizerConfig& base_cfg,
                                                      const OnlineMoveLStabilityConfig& policy,
                                                      int slowdown_pass) {
    TimeParameterizerConfig cfg = base_cfg;
    if (slowdown_pass <= 0) {
        return cfg;
    }
    const double v_scale = std::pow(policy.slowdown_v_scale, static_cast<double>(slowdown_pass));
    const double a_scale = std::pow(policy.slowdown_a_scale, static_cast<double>(slowdown_pass));
    const double j_scale = std::pow(policy.slowdown_j_scale, static_cast<double>(slowdown_pass));
    cfg.ruckig_velocity_limit_scale =
        ClampScalar(base_cfg.ruckig_velocity_limit_scale * v_scale, 0.01, 1.0);
    cfg.ruckig_acceleration_limit_scale =
        ClampScalar(base_cfg.ruckig_acceleration_limit_scale * a_scale, 0.01, 1.0);
    cfg.ruckig_jerk_limit_scale =
        ClampScalar(base_cfg.ruckig_jerk_limit_scale * j_scale, 0.005, 1.0);
    const double safety_scale =
        std::pow(policy.slowdown_segment_safety_growth, static_cast<double>(slowdown_pass));
    cfg.segment_safety_scale =
        ClampScalar(base_cfg.segment_safety_scale * safety_scale, 1.0, 3.5);
    cfg.min_segment_duration_s =
        ClampScalar(base_cfg.min_segment_duration_s +
                        static_cast<double>(slowdown_pass) * policy.slowdown_min_segment_increment_s,
                    base_cfg.min_segment_duration_s,
                    0.20);
    return cfg;
}

TimeParameterizerConfig BuildOnlineAlternateBackendConfig(const TimeParameterizerConfig& base_cfg) {
    TimeParameterizerConfig alt = base_cfg;
    if (base_cfg.backend == TimeParameterizationBackend::Ruckig) {
        alt.backend = TimeParameterizationBackend::Septic;
        alt.ruckig_enable_knot_velocity = false;
        alt.septic_use_ruckig_duration_seed = true;
    } else {
        alt.backend = TimeParameterizationBackend::Ruckig;
        alt.ruckig_enable_knot_velocity = true;
        alt.ruckig_knot_velocity_max_scale =
            ClampScalar(std::max(base_cfg.ruckig_knot_velocity_max_scale, 0.15), 0.0, 1.0);
    }
    return alt;
}

void ApplyOnlineMoveLStabilityPolicy(const TrajectoryTimeParameterizer& time_parameterizer,
                                     const JointPath& joint_path,
                                     const TimeParameterizerConfig& base_time_cfg,
                                     double min_sigma_full,
                                     CartesianMotionPlanResult* out) {
    if (out == nullptr || !out->ok || !out->time_result.ok || joint_path.q_knots.size() < 2) {
        return;
    }
    const OnlineMoveLStabilityConfig policy = BuildOnlineMoveLStabilityConfig();
    if (!policy.enabled) {
        return;
    }
    const double req_pos_m = std::max(0.0, out->line_result.reference_path.total_pos_m);
    const double req_rot_rad = std::max(0.0, out->line_result.reference_path.total_rot_rad);
    const bool translation_dominant =
        std::isfinite(req_pos_m) &&
        std::isfinite(req_rot_rad) &&
        req_pos_m >= 0.03 &&
        req_rot_rad <= 0.20;
    const bool prefer_ruckig_for_translation =
        translation_dominant && policy.prefer_ruckig_for_translation;
    const bool diag_log = (std::getenv("SIMDIAG_MOVEL_DIAG_LOG") != nullptr) || policy.log;

    OnlineMoveLTrialCandidate best_trial;
    auto evaluate_trial = [&](const TimeParameterizerConfig& trial_cfg,
                              int pass,
                              bool reuse_existing_result,
                              const char* variant) {
        OnlineMoveLTrialCandidate trial;
        trial.slowdown_pass = pass;
        trial.backend = trial_cfg.backend;
        trial.velocity_limit_scale = trial_cfg.ruckig_velocity_limit_scale;
        trial.acceleration_limit_scale = trial_cfg.ruckig_acceleration_limit_scale;
        trial.jerk_limit_scale = trial_cfg.ruckig_jerk_limit_scale;

        if (reuse_existing_result) {
            trial.time_result = out->time_result;
        } else {
            TimeParameterizationRequest trial_req;
            trial_req.joint_path = joint_path;
            trial_req.cfg = trial_cfg;
            std::string time_error;
            if (!time_parameterizer.Parameterize(trial_req, &trial.time_result, &time_error)) {
                if (diag_log) {
                    std::cout << "[MoveLDiag][OnlineV1] pass=" << pass
                              << " variant=" << variant
                              << " backend="
                              << (trial_cfg.backend == TimeParameterizationBackend::Ruckig ? "ruckig" : "septic")
                              << " time_ok=0 reason=" << time_error << "\n" << std::flush;
                }
                return;
            }
        }

        std::string metric_error;
        if (!EvaluateOnlineTrajectoryMetrics(time_parameterizer,
                                             trial.time_result,
                                             policy.sample_dt_s,
                                             &trial.metrics,
                                             &metric_error)) {
            if (diag_log) {
                std::cout << "[MoveLDiag][OnlineV1] pass=" << pass
                          << " variant=" << variant
                          << " backend="
                          << (trial_cfg.backend == TimeParameterizationBackend::Ruckig ? "ruckig" : "septic")
                          << " metrics_ok=0 reason=" << metric_error << "\n" << std::flush;
            }
            return;
        }
        trial.valid = true;
        trial.gate_pass = OnlineMoveLTrialPassesRiskGate(policy, min_sigma_full, trial);

        if (diag_log) {
            std::cout << "[MoveLDiag][OnlineV1] pass=" << pass
                      << " variant=" << variant
                      << " backend="
                      << (trial_cfg.backend == TimeParameterizationBackend::Ruckig ? "ruckig" : "septic")
                      << " gate=" << (trial.gate_pass ? 1 : 0)
                      << " severity=" << trial.metrics.severity
                      << " max_abs_dq=" << trial.metrics.max_abs_dq
                      << " max_abs_ddq=" << trial.metrics.max_abs_ddq
                      << " max_abs_jerk_proxy=" << trial.metrics.max_abs_jerk_proxy
                      << " max_abs_ddq_wrist=" << trial.metrics.max_abs_ddq_wrist
                      << " max_abs_jerk_proxy_wrist=" << trial.metrics.max_abs_jerk_proxy_wrist
                      << " total_t=" << trial.time_result.report.total_time_s
                      << " scales(v/a/j)=" << trial.velocity_limit_scale
                      << "/" << trial.acceleration_limit_scale
                      << "/" << trial.jerk_limit_scale
                      << "\n" << std::flush;
        }

        if (IsBetterOnlineMoveLTrial(trial,
                                     best_trial,
                                     prefer_ruckig_for_translation,
                                     policy.prefer_ruckig_severity_ratio,
                                     policy.prefer_ruckig_severity_delta)) {
            best_trial = std::move(trial);
        }
    };

    for (int pass = 0; pass <= policy.slowdown_passes; ++pass) {
        TimeParameterizerConfig trial_cfg = BuildOnlineSlowdownTimeConfig(base_time_cfg, policy, pass);
        evaluate_trial(trial_cfg, pass, pass == 0, "primary");
        if (best_trial.valid && best_trial.gate_pass) {
            break;
        }

        if (policy.allow_backend_switch &&
            pass <= policy.backend_switch_passes &&
            (!best_trial.valid || !best_trial.gate_pass)) {
            const TimeParameterizerConfig alt_cfg = BuildOnlineAlternateBackendConfig(trial_cfg);
            if (alt_cfg.backend != trial_cfg.backend) {
                evaluate_trial(alt_cfg, pass, false, "alt_backend");
            }
        }
        if (best_trial.valid && best_trial.gate_pass) {
            break;
        }
    }

    if (!best_trial.valid) {
        return;
    }
    out->time_result = std::move(best_trial.time_result);
    if (diag_log) {
        std::cout << "[MoveLDiag][OnlineV1] selected pass=" << best_trial.slowdown_pass
                  << " backend="
                  << (best_trial.backend == TimeParameterizationBackend::Ruckig ? "ruckig" : "septic")
                  << " gate=" << (best_trial.gate_pass ? 1 : 0)
                  << " severity=" << best_trial.metrics.severity
                  << " max_abs_ddq=" << best_trial.metrics.max_abs_ddq
                  << " max_abs_jerk_proxy=" << best_trial.metrics.max_abs_jerk_proxy
                  << " max_abs_ddq_wrist=" << best_trial.metrics.max_abs_ddq_wrist
                  << " max_abs_jerk_proxy_wrist=" << best_trial.metrics.max_abs_jerk_proxy_wrist
                  << "\n" << std::flush;
    }
}

bool BuildApproachPose(const pinocchio::SE3& start_tcp,
                       const pinocchio::SE3& target_tcp,
                       double retreat_m,
                       pinocchio::SE3* approach_tcp,
                       std::string* error) {
    if (approach_tcp == nullptr) {
        if (error) {
            *error = "BuildApproachPose output pointer is null.";
        }
        return false;
    }

    const Eigen::Vector3d delta = target_tcp.translation() - start_tcp.translation();
    const double dist = delta.norm();
    if (!(dist > 1e-6)) {
        if (error) {
            *error = "Approach pose requires a non-zero Cartesian translation.";
        }
        return false;
    }

    const Eigen::Vector3d dir = delta / dist;
    // Keep default retreat moderate to avoid over-long approach segments that
    // can distort time-law quality on short MoveL requests.
    const double retreat_max_m = ClampScalar(
        GetEnvDoubleOrDefault("SIMDIAG_MOVEL_APPROACH_RETREAT_MAX_M", 0.08), 0.02, 0.30);
    const double retreat = ClampScalar(retreat_m, 0.005, retreat_max_m);
    *approach_tcp = target_tcp;
    approach_tcp->translation() = target_tcp.translation() - retreat * dir;
    return true;
}

double ComputePrepPoseScore(const Eigen::VectorXd& q_start_model,
                            const pinocchio::SE3& prep_tcp,
                            const pinocchio::SE3& target_tcp,
                            const Eigen::VectorXd& q_prep_model,
                            double sigma_min_full,
                            double q_margin) {
    const double tcp_dist = (prep_tcp.translation() - target_tcp.translation()).norm();
    const double q_shift = (q_prep_model - q_start_model).norm();
    return 8.0 * tcp_dist + 0.35 * q_shift - 2.5 * sigma_min_full - 0.10 * q_margin;
}

bool PassMoveLFallbackQualityGate(const CartesianLinePlanResult& line_result,
                                  const pinocchio::SE3& start_tcp,
                                  const pinocchio::SE3& target_tcp,
                                  std::string* reason) {
    const double req_pos_m = (target_tcp.translation() - start_tcp.translation()).norm();
    const double req_rot_rad = pinocchio::log6(start_tcp.inverse() * target_tcp).angular().norm();
    const bool translation_dominant =
        std::isfinite(req_pos_m) &&
        std::isfinite(req_rot_rad) &&
        req_pos_m >= 0.03 &&
        req_rot_rad <= 0.20;
    const double rot_gate_translation_rad = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_FALLBACK_MAX_ROT_ERR_RAD", 0.03), 1e-4, 0.60);
    const double rot_gate_general_rad = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_FALLBACK_MAX_ROT_ERR_GENERAL_RAD", 0.20),
        rot_gate_translation_rad, 1.20);
    const double rot_gate_rad = translation_dominant ? rot_gate_translation_rad : rot_gate_general_rad;
    const double line_dev_gate_m = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_FALLBACK_MAX_LINE_DEV_M", 1.0e-3), 1e-5, 0.02);
    if (line_result.report.max_line_dev_m > line_dev_gate_m) {
        if (reason) {
            *reason = "fallback_quality_gate line_dev=" +
                      std::to_string(line_result.report.max_line_dev_m) +
                      " gate=" + std::to_string(line_dev_gate_m) +
                      " req_pos=" + std::to_string(req_pos_m) +
                      " req_rot=" + std::to_string(req_rot_rad);
        }
        return false;
    }
    if (line_result.report.max_rot_err_rad > rot_gate_rad) {
        if (reason) {
            *reason = "fallback_quality_gate rot_err=" +
                      std::to_string(line_result.report.max_rot_err_rad) +
                      " gate=" + std::to_string(rot_gate_rad) +
                      " req_pos=" + std::to_string(req_pos_m) +
                      " req_rot=" + std::to_string(req_rot_rad);
        }
        return false;
    }
    return true;
}

struct MoveLHwTrajectoryRiskMetrics {
    Eigen::Array<double, 6, 1> max_abs_delta_hw{Eigen::Array<double, 6, 1>::Zero()};
    Eigen::Array<double, 6, 1> total_variation_hw{Eigen::Array<double, 6, 1>::Zero()};
    Eigen::Array<double, 6, 1> net_abs_hw{Eigen::Array<double, 6, 1>::Zero()};
    Eigen::Array<int, 6, 1> sign_flips{Eigen::Array<int, 6, 1>::Zero()};
    double worst_tv_over_net{1.0};
    int worst_tv_joint{-1};
    int max_sign_flips{0};
};

struct MoveLTcpSpeedGateMetrics {
    bool valid{false};
    double speed_peak_m_s{0.0};
    double speed_mean_mid_m_s{0.0};
    double speed_cv_mid{0.0};
    double speed_ripple_mid{0.0};
    double steady_ratio_mid{0.0};
    double total_time_s{0.0};
    double progress_m{0.0};
};

bool AnalyzeMoveLTcpSpeedGateMetrics(const TrajectoryTimeParameterizer& time_parameterizer,
                                     const ForwardKinematicsService& fk,
                                     const TimeParameterizationResult& time_result,
                                     MoveLTcpSpeedGateMetrics* out,
                                     std::string* error) {
    if (out == nullptr) {
        if (error) {
            *error = "tcp_speed_gate metrics output pointer is null.";
        }
        return false;
    }
    *out = MoveLTcpSpeedGateMetrics();
    if (!time_result.ok || time_result.trajectory.points.size() < 2) {
        if (error) {
            *error = "tcp_speed_gate requires a non-empty timed trajectory.";
        }
        return false;
    }

    const double total_s = std::max(0.0, time_result.trajectory.total_time_s);
    if (!(total_s > 1e-6) || !std::isfinite(total_s)) {
        if (error) {
            *error = "tcp_speed_gate invalid trajectory total time.";
        }
        return false;
    }

    const double sample_dt_s = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_TCP_GATE_SAMPLE_DT_S", 0.008), 0.002, 0.05);
    const int sample_count =
        std::max(5, static_cast<int>(std::ceil(total_s / std::max(1e-6, sample_dt_s))) + 1);
    std::vector<double> times;
    std::vector<Eigen::Vector3d> xyz;
    times.reserve(sample_count);
    xyz.reserve(sample_count);

    std::string eval_error;
    std::string fk_error;
    for (int i = 0; i < sample_count; ++i) {
        const double alpha =
            (sample_count <= 1) ? 0.0 : static_cast<double>(i) / static_cast<double>(sample_count - 1);
        const double t = std::min(total_s, alpha * total_s);
        TimedJointTrajectoryPoint sample;
        if (!time_parameterizer.EvaluateAt(time_result.trajectory, t, &sample, &eval_error)) {
            if (error) {
                *error = "tcp_speed_gate EvaluateAt failed: " + eval_error;
            }
            return false;
        }
        pinocchio::SE3 tcp = pinocchio::SE3::Identity();
        if (!fk.ComputeTcpPose(sample.q_model, &tcp, &fk_error)) {
            if (error) {
                *error = "tcp_speed_gate FK failed: " + fk_error;
            }
            return false;
        }
        times.push_back(t);
        xyz.push_back(tcp.translation());
    }

    std::vector<double> speed;
    speed.reserve(times.size());
    for (std::size_t i = 1; i < times.size(); ++i) {
        const double dt = std::max(1e-6, times[i] - times[i - 1]);
        const double v = (xyz[i] - xyz[i - 1]).norm() / dt;
        speed.push_back(v);
    }
    if (speed.size() < 4) {
        if (error) {
            *error = "tcp_speed_gate insufficient speed samples.";
        }
        return false;
    }

    const double peak =
        *std::max_element(speed.begin(), speed.end());
    const int n = static_cast<int>(speed.size());
    int lo = static_cast<int>(std::floor(0.10 * n));
    int hi = static_cast<int>(std::ceil(0.90 * n));
    lo = std::clamp(lo, 0, std::max(0, n - 2));
    hi = std::clamp(hi, lo + 1, n);

    std::vector<double> mid(speed.begin() + lo, speed.begin() + hi);
    const double mean_mid = std::accumulate(mid.begin(), mid.end(), 0.0) /
                            std::max<std::size_t>(1, mid.size());
    double var_mid = 0.0;
    for (double v : mid) {
        const double dv = v - mean_mid;
        var_mid += dv * dv;
    }
    var_mid /= std::max<std::size_t>(1, mid.size());
    const double std_mid = std::sqrt(std::max(0.0, var_mid));
    std::vector<double> sorted_mid = mid;
    std::sort(sorted_mid.begin(), sorted_mid.end());
    auto pct = [&](double p) {
        if (sorted_mid.empty()) return 0.0;
        const double idx = ClampScalar(p, 0.0, 1.0) * static_cast<double>(sorted_mid.size() - 1);
        const int i0 = static_cast<int>(std::floor(idx));
        const int i1 = std::min<int>(i0 + 1, static_cast<int>(sorted_mid.size() - 1));
        const double w = idx - static_cast<double>(i0);
        return (1.0 - w) * sorted_mid[i0] + w * sorted_mid[i1];
    };
    const double med_mid = pct(0.5);
    const double q80_mid = pct(0.8);
    const double p05_mid = pct(0.05);
    const double p95_mid = pct(0.95);
    const double cruise_ref = std::max(1e-9, std::max(med_mid, q80_mid));
    const double band = 0.06 * cruise_ref;
    int best_run = 0;
    int run = 0;
    for (double v : mid) {
        if (v >= (cruise_ref - band) && v <= (cruise_ref + band)) {
            run += 1;
            best_run = std::max(best_run, run);
        } else {
            run = 0;
        }
    }

    out->valid = true;
    out->speed_peak_m_s = peak;
    out->speed_mean_mid_m_s = mean_mid;
    out->speed_cv_mid = std_mid / std::max(1e-9, mean_mid);
    out->speed_ripple_mid = 0.5 * (p95_mid - p05_mid) / std::max(1e-9, med_mid);
    out->steady_ratio_mid = static_cast<double>(best_run) / std::max<std::size_t>(1, mid.size());
    out->total_time_s = total_s;
    out->progress_m = (xyz.back() - xyz.front()).norm();
    return true;
}

bool PassMoveLTcpSpeedGate(const TrajectoryTimeParameterizer& time_parameterizer,
                           const ForwardKinematicsService& fk,
                           const TimeParameterizationResult& time_result,
                           double tcp_v_lin_limit_m_s,
                           bool enforce_min_throughput_gate,
                           MoveLTcpSpeedGateMetrics* metrics_out,
                           std::string* reason) {
    if (metrics_out) {
        *metrics_out = MoveLTcpSpeedGateMetrics();
    }
    if (!(tcp_v_lin_limit_m_s > 1e-6) || !std::isfinite(tcp_v_lin_limit_m_s)) {
        return true;
    }

    MoveLTcpSpeedGateMetrics metrics;
    std::string analyze_error;
    if (!AnalyzeMoveLTcpSpeedGateMetrics(time_parameterizer, fk, time_result, &metrics, &analyze_error)) {
        if (reason) {
            *reason = "traj_gate tcp_speed_analyze_failed: " + analyze_error;
        }
        return false;
    }
    if (metrics_out) {
        *metrics_out = metrics;
    }

    // Preserve configured TCP cap fidelity by default. Additional reserve remains opt-in.
    const double cap_scale = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_TCP_SPEED_GATE_SCALE", 1.00), 0.60, 1.00);
    const double gate_cap = tcp_v_lin_limit_m_s * cap_scale;
    const double gate_rel_tol = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_TCP_SPEED_GATE_REL_TOL", 0.015), 0.0, 0.20);
    const double gate_abs_tol_m_s = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_TCP_SPEED_GATE_ABS_TOL_M_S", 2e-4), 0.0, 0.02);
    const double gate_tol_m_s =
        std::max(gate_abs_tol_m_s, gate_rel_tol * std::max(1e-6, gate_cap));
    if (metrics.speed_peak_m_s > gate_cap + gate_tol_m_s) {
        if (reason) {
            std::ostringstream oss;
            oss << "traj_gate speed_cap_exceeded peak=" << metrics.speed_peak_m_s
                << " gate_cap=" << gate_cap
                << " cfg_cap=" << tcp_v_lin_limit_m_s
                << " tol=" << gate_tol_m_s;
            *reason = oss.str();
        }
        return false;
    }

    const bool enable_too_slow_gate =
        GetEnvBoolOrDefault("ROBOT_MOVEL_TCP_SPEED_GATE_ENABLE_TOO_SLOW", true);
    const double throughput_peak_ratio_floor = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_TCP_SPEED_GATE_MIN_PEAK_RATIO_FOR_THROUGHPUT", 0.45),
        0.05,
        1.00);
    const bool likely_low_speed_mode =
        std::isfinite(metrics.speed_peak_m_s) &&
        (metrics.speed_peak_m_s < gate_cap * throughput_peak_ratio_floor);

    // Reject pathological slow plans only when the request is close to pure
    // translation. Mixed translation+rotation can be legitimately slower due to
    // coupled joint limits, so throughput hard-gating there causes false rejects.
    const double min_progress_m = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_TCP_SPEED_GATE_MIN_PROGRESS_M", 0.02), 0.0, 2.0);
    if (enable_too_slow_gate &&
        !likely_low_speed_mode &&
        enforce_min_throughput_gate &&
        std::isfinite(metrics.progress_m) &&
        metrics.progress_m >= min_progress_m) {
        const double max_time_factor = ClampScalar(
            // Use a less aggressive default factor to avoid borderline false rejects
            // on short translation MoveL where IK/path constraints add overhead.
            GetEnvDoubleOrDefault("ROBOT_MOVEL_TCP_SPEED_GATE_MAX_TIME_FACTOR", 6.0), 1.2, 20.0);
        const double accel_cap_m_s2 = ClampScalar(
            GetEnvDoubleOrDefault("ROBOT_MOVEL_TCP_SPEED_GATE_ACCEL_CAP_M_S2", 0.80), 0.05, 10.0);
        const double dist_m = std::max(0.0, metrics.progress_m);
        const double v_cap_m_s = std::max(1e-6, gate_cap);
        // Distance required for accel+decel at |a| to hit v_cap.
        const double d_switch = (v_cap_m_s * v_cap_m_s) / std::max(1e-6, accel_cap_m_s2);
        double nominal_time_s = 0.0;
        if (dist_m <= d_switch + 1e-12) {
            nominal_time_s = 2.0 * std::sqrt(dist_m / std::max(1e-6, accel_cap_m_s2));
        } else {
            const double t_acc = v_cap_m_s / std::max(1e-6, accel_cap_m_s2);
            nominal_time_s = 2.0 * t_acc + (dist_m - d_switch) / v_cap_m_s;
        }
        nominal_time_s = std::max(nominal_time_s, dist_m / v_cap_m_s);
        const double allowed_total_s = std::max(0.2, nominal_time_s * max_time_factor);
        if (std::isfinite(metrics.total_time_s) && metrics.total_time_s > allowed_total_s + 1e-6) {
            if (reason) {
                std::ostringstream oss;
                oss << "traj_gate too_slow total_s=" << metrics.total_time_s
                    << " allowed_s=" << allowed_total_s
                    << " progress_m=" << metrics.progress_m
                    << " gate_cap=" << gate_cap
                    << " accel_cap=" << accel_cap_m_s2;
                *reason = oss.str();
            }
            return false;
        }

        const double min_mean_ratio = ClampScalar(
            GetEnvDoubleOrDefault("ROBOT_MOVEL_TCP_SPEED_GATE_MIN_MEAN_RATIO", 0.06), 0.0, 0.8);
        const double min_mean_speed = gate_cap * min_mean_ratio;
        if (metrics.speed_mean_mid_m_s + 1e-6 < min_mean_speed &&
            metrics.total_time_s > 3.0 * nominal_time_s) {
            if (reason) {
                std::ostringstream oss;
                oss << "traj_gate low_mean_speed mean_mid=" << metrics.speed_mean_mid_m_s
                    << " min_mean=" << min_mean_speed
                    << " total_s=" << metrics.total_time_s
                    << " nominal_s=" << nominal_time_s;
                *reason = oss.str();
            }
            return false;
        }
    }
    return true;
}

bool AnalyzeMoveLHwTrajectoryRisk(const JointSpaceMapper& mapper,
                                  const TimeParameterizationResult& time_result,
                                  const QModel& q_start_model,
                                  MoveLHwTrajectoryRiskMetrics* out,
                                  std::string* error) {
    if (out == nullptr) {
        if (error) {
            *error = "MoveL trajectory risk output pointer is null.";
        }
        return false;
    }
    *out = MoveLHwTrajectoryRiskMetrics();
    if (q_start_model.size() != 6 || !q_start_model.allFinite()) {
        if (error) {
            *error = "MoveL trajectory risk invalid q_start_model.";
        }
        return false;
    }
    if (time_result.trajectory.points.empty()) {
        if (error) {
            *error = "MoveL trajectory risk empty trajectory.";
        }
        return false;
    }

    QHw q_start_hw;
    std::string mapper_error;
    if (!mapper.TryModelToHw(q_start_model, &q_start_hw, &mapper_error)) {
        if (error) {
            *error = "MoveL trajectory risk model->hw start failed: " + mapper_error;
        }
        return false;
    }

    Eigen::VectorXd q_prev = q_start_hw.v;
    Eigen::Array<double, 6, 1> prev_step = Eigen::Array<double, 6, 1>::Zero();
    Eigen::Array<int, 6, 1> has_prev_step = Eigen::Array<int, 6, 1>::Zero();
    // Ignore tiny per-sample HW step noise when counting sign flips, otherwise
    // near-zero wrist dithering can be misclassified as severe reverse motion.
    const double sign_flip_step_min_rad = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_RISK_SIGN_FLIP_STEP_MIN_RAD", 3.0e-4),
        1.0e-6,
        5.0e-3);

    for (const auto& pt : time_result.trajectory.points) {
        if (pt.q_model.v.size() != 6 || !pt.q_model.v.allFinite()) {
            if (error) {
                *error = "MoveL trajectory risk invalid q_model sample.";
            }
            return false;
        }
        QHw q_hw;
        if (!mapper.TryModelToHw(pt.q_model, &q_hw, &mapper_error)) {
            if (error) {
                *error = "MoveL trajectory risk model->hw sample failed: " + mapper_error;
            }
            return false;
        }
        const Eigen::VectorXd& q = q_hw.v;
        for (int i = 0; i < 6; ++i) {
            const double step = q[i] - q_prev[i];
            const double abs_step = std::abs(step);
            out->total_variation_hw[i] += abs_step;
            out->max_abs_delta_hw[i] =
                std::max(out->max_abs_delta_hw[i], std::abs(q[i] - q_start_hw.v[i]));
            if (abs_step > sign_flip_step_min_rad) {
                if (has_prev_step[i] && prev_step[i] * step < 0.0) {
                    out->sign_flips[i] += 1;
                }
                prev_step[i] = step;
                has_prev_step[i] = 1;
            }
        }
        q_prev = q;
    }

    for (int i = 0; i < 6; ++i) {
        const double abs_net = std::abs(q_prev[i] - q_start_hw.v[i]);
        out->net_abs_hw[i] = abs_net;
        double tv_over_net = 1.0;
        if (abs_net > 2e-3) {
            tv_over_net = out->total_variation_hw[i] / abs_net;
        } else {
            tv_over_net = 1.0 + out->total_variation_hw[i] / 2e-3;
        }
        tv_over_net = std::min(200.0, tv_over_net);
        if (tv_over_net > out->worst_tv_over_net) {
            out->worst_tv_over_net = tv_over_net;
            out->worst_tv_joint = i;
        }
        out->max_sign_flips = std::max(out->max_sign_flips, out->sign_flips[i]);
    }
    return true;
}

bool PassTranslationDominantMoveLHwGate(const MoveLHwTrajectoryRiskMetrics& risk,
                                        double move_dist_m,
                                        std::string* reason) {
    // Always keep a coarse hard safety envelope.
    // This guard is intentionally wide and only blocks clearly unsafe swings.
    Eigen::Array<double, 6, 1> hard_limits;
    hard_limits << 2.40, 2.40, 2.40, 3.60, 2.20, 3.60;
    for (int i = 0; i < 6; ++i) {
        if (risk.max_abs_delta_hw[i] > hard_limits[i] + 1e-6) {
            if (reason) {
                *reason = "traj_gate hard_joint_guard J" + std::to_string(i + 1) +
                          " delta=" + std::to_string(risk.max_abs_delta_hw[i]) +
                          " > " + std::to_string(hard_limits[i]);
            }
            return false;
        }
    }

    const bool hard_gate_enabled = EnableMoveLJointRiskHardGate();
    if (!hard_gate_enabled) {
        // Default path: keep solve-through behavior and avoid over-rejecting
        // legitimate coupled motions near workspace boundaries/singular regions.
        return true;
    }

    Eigen::Array<double, 6, 1> limits;
    if (move_dist_m <= 0.08) {
        limits << 0.60, 0.60, 0.60, 0.65, 0.35, 0.65;
    } else if (move_dist_m <= 0.15) {
        limits << 0.50, 0.55, 0.55, 0.55, 0.24, 0.55;
    } else if (move_dist_m <= 0.25) {
        limits << 0.65, 0.70, 0.70, 0.75, 0.32, 0.75;
    } else {
        limits << 1.10, 1.10, 1.10, 1.35, 0.70, 1.35;
    }

    for (int i = 0; i < 6; ++i) {
        if (risk.max_abs_delta_hw[i] > limits[i] + 1e-6) {
            if (reason) {
                *reason = "traj_gate joint_guard J" + std::to_string(i + 1) +
                          " delta=" + std::to_string(risk.max_abs_delta_hw[i]) +
                          " > " + std::to_string(limits[i]);
            }
            return false;
        }
    }

    const int worst_joint = risk.worst_tv_joint;
    const bool has_worst_joint = worst_joint >= 0 && worst_joint < 6;
    const double worst_joint_delta = has_worst_joint ? risk.max_abs_delta_hw[worst_joint] : 0.0;
    const double worst_joint_net = has_worst_joint ? risk.net_abs_hw[worst_joint] : 0.0;
    const double worst_joint_tv = has_worst_joint ? risk.total_variation_hw[worst_joint] : 0.0;
    const bool oscillation_bad =
        ((risk.worst_tv_over_net > 8.0 && risk.max_sign_flips >= 1) ||
         (risk.worst_tv_over_net > 2.5 && risk.max_sign_flips >= 2));
    const bool short_wrist_single_flip_allowed =
        move_dist_m <= 0.08 &&
        risk.max_sign_flips == 1 &&
        has_worst_joint &&
        worst_joint >= 3 &&
        worst_joint_net <= 0.02 &&
        worst_joint_delta <= 0.20 &&
        worst_joint_tv <= 0.35;
    if (oscillation_bad) {
        if (short_wrist_single_flip_allowed) {
            return true;
        }
        if (reason) {
            *reason = "traj_gate oscillation joint=" + std::to_string(risk.worst_tv_joint + 1) +
                      " tv_over_net=" + std::to_string(risk.worst_tv_over_net) +
                      " sign_flips=" + std::to_string(risk.max_sign_flips) +
                      " delta=" + std::to_string(worst_joint_delta) +
                      " net=" + std::to_string(worst_joint_net) +
                      " tv=" + std::to_string(worst_joint_tv);
        }
        return false;
    }

    // For short translation-dominant incremental moves, critical wrist flips are
    // usually a branch artifact rather than a required motion component.
    if (move_dist_m <= 0.12) {
        const double critical_reverse_min_net_rad = ClampScalar(
            GetEnvDoubleOrDefault("ROBOT_MOVEL_RISK_CRITICAL_REVERSE_MIN_NET_RAD", 3.0e-3),
            1.0e-4,
            0.05);
        const double critical_reverse_min_tv_rad = ClampScalar(
            GetEnvDoubleOrDefault("ROBOT_MOVEL_RISK_CRITICAL_REVERSE_MIN_TV_RAD", 6.0e-3),
            5.0e-4,
            0.20);
        for (int j = 3; j < 6; ++j) {
            if (risk.sign_flips[j] <= 0) {
                continue;
            }
            const double abs_net = risk.net_abs_hw[j];
            const double tv = risk.total_variation_hw[j];
            const double tv_over_net =
                (abs_net > 2e-3) ? (tv / abs_net) : (1.0 + tv / 2e-3);
            const bool reverse_energy_significant =
                (abs_net >= critical_reverse_min_net_rad) ||
                (tv >= critical_reverse_min_tv_rad);
            const bool tiny_reverse_artifact =
                (risk.sign_flips[j] == 1) &&
                (abs_net <= 0.01) &&
                (tv <= 0.05);
            const bool tiny_double_flip_artifact =
                (risk.sign_flips[j] == 2) &&
                (abs_net <= 0.012) &&
                (tv <= 0.06) &&
                (tv_over_net <= 1.8);
            const bool tiny_multi_flip_artifact =
                (risk.sign_flips[j] >= 3 && risk.sign_flips[j] <= 8) &&
                (abs_net <= 0.01) &&
                (tv <= 0.06);
            if (tiny_reverse_artifact || tiny_double_flip_artifact || tiny_multi_flip_artifact ||
                !reverse_energy_significant) {
                continue;
            }
            const bool severe_reverse =
                (risk.sign_flips[j] >= 3) ||
                ((risk.sign_flips[j] >= 2) &&
                 (abs_net >= 0.025) &&
                 (tv_over_net >= 1.25)) ||
                (tv_over_net >= 6.0) ||
                (abs_net >= 0.08 && tv_over_net >= 1.4);
            if (severe_reverse) {
                if (reason) {
                    *reason = "traj_gate critical_joint_reverse J" + std::to_string(j + 1) +
                              " sign_flips=" + std::to_string(risk.sign_flips[j]) +
                              " abs_net=" + std::to_string(abs_net) +
                              " tv=" + std::to_string(tv) +
                              " tv_over_net=" + std::to_string(tv_over_net);
                }
                return false;
            }
        }
    }
    return true;
}

bool PassMoveLTimeResultQualityGate(const JointSpaceMapper& mapper,
                                    const TrajectoryTimeParameterizer& time_parameterizer,
                                    const ForwardKinematicsService& fk,
                                    const TimeParameterizationResult& time_result,
                                    const QModel& q_start_model,
                                    const pinocchio::SE3& start_tcp,
                                    const pinocchio::SE3& target_tcp,
                                    double tcp_v_lin_limit_m_s,
                                    std::string* reason) {
    const double req_pos_m = (target_tcp.translation() - start_tcp.translation()).norm();
    const double req_rot_rad = pinocchio::log6(start_tcp.inverse() * target_tcp).angular().norm();
    const bool translation_dominant =
        std::isfinite(req_pos_m) &&
        std::isfinite(req_rot_rad) &&
        req_pos_m >= 0.03 &&
        req_rot_rad <= 0.20;
    const double throughput_max_rot_rad = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_TCP_SPEED_GATE_MAX_ROT_FOR_THROUGHPUT", 0.03), 0.0, 1.5);
    const bool enforce_min_throughput = req_rot_rad <= throughput_max_rot_rad;
    if (!translation_dominant) {
        // Keep hard speed-cap check for all MoveL plans, but avoid lower-throughput
        // gating on non-translation-dominant motions.
        return PassMoveLTcpSpeedGate(time_parameterizer,
                                     fk,
                                     time_result,
                                     tcp_v_lin_limit_m_s,
                                     false,
                                     nullptr,
                                     reason);
    }

    MoveLHwTrajectoryRiskMetrics risk;
    std::string risk_error;
    if (!AnalyzeMoveLHwTrajectoryRisk(mapper, time_result, q_start_model, &risk, &risk_error)) {
        if (reason) {
            *reason = "traj_gate analyze_failed: " + risk_error;
        }
        return false;
    }
    if (!PassTranslationDominantMoveLHwGate(risk, req_pos_m, reason)) {
        return false;
    }
    if (!PassMoveLTcpSpeedGate(time_parameterizer,
                               fk,
                               time_result,
                               tcp_v_lin_limit_m_s,
                               enforce_min_throughput,
                               nullptr,
                               reason)) {
        return false;
    }
    return true;
}

bool IsRecoverableMoveLTrajectoryGateReason(const std::string& reason) {
    return reason.find("traj_gate critical_joint_reverse") != std::string::npos ||
           reason.find("traj_gate oscillation") != std::string::npos ||
           reason.find("traj_gate joint_guard") != std::string::npos ||
           reason.find("traj_gate hard_joint_guard") != std::string::npos ||
           reason.find("traj_gate speed_cap_exceeded") != std::string::npos ||
           reason.find("traj_gate too_slow") != std::string::npos ||
           reason.find("traj_gate low_mean_speed") != std::string::npos;
}

struct MoveLGateRecoveryRank {
    bool gate_pass{false};
    bool speed_cap_pass{true};
    double tcp_speed_peak_m_s{0.0};
    double tcp_speed_ratio{1.0};
    int max_sign_flips{std::numeric_limits<int>::max()};
    double worst_tv_over_net{std::numeric_limits<double>::infinity()};
    double wrist_max_abs_delta{std::numeric_limits<double>::infinity()};
    double total_time_s{std::numeric_limits<double>::infinity()};
};

struct MoveLGateRecoveryCandidate {
    bool valid{false};
    int slowdown_pass{0};
    bool switched_backend{false};
    TimeParameterizationBackend backend{TimeParameterizationBackend::Ruckig};
    TimeParameterizationResult time_result;
    MoveLHwTrajectoryRiskMetrics risk;
    MoveLTcpSpeedGateMetrics tcp_metrics;
    MoveLGateRecoveryRank rank;
    std::string gate_reason;
};

bool IsBetterMoveLGateRecoveryCandidate(const MoveLGateRecoveryCandidate& lhs,
                                        const MoveLGateRecoveryCandidate& rhs) {
    if (!lhs.valid) {
        return false;
    }
    if (!rhs.valid) {
        return true;
    }
    if (lhs.rank.gate_pass != rhs.rank.gate_pass) {
        return lhs.rank.gate_pass;
    }
    if (lhs.rank.speed_cap_pass != rhs.rank.speed_cap_pass) {
        return lhs.rank.speed_cap_pass;
    }
    const double target_speed_ratio = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_GATE_RECOVER_TARGET_SPEED_RATIO", 0.75), 0.20, 0.98);
    const auto speed_score = [&](const MoveLGateRecoveryCandidate& c) {
        if (!std::isfinite(c.rank.tcp_speed_ratio)) {
            return std::numeric_limits<double>::infinity();
        }
        if (!c.rank.speed_cap_pass) {
            return 10.0 + c.rank.tcp_speed_ratio;
        }
        return std::abs(c.rank.tcp_speed_ratio - target_speed_ratio);
    };
    if (lhs.rank.max_sign_flips != rhs.rank.max_sign_flips) {
        return lhs.rank.max_sign_flips < rhs.rank.max_sign_flips;
    }
    if (std::abs(lhs.rank.worst_tv_over_net - rhs.rank.worst_tv_over_net) > 1e-9) {
        return lhs.rank.worst_tv_over_net < rhs.rank.worst_tv_over_net;
    }
    if (std::abs(lhs.rank.wrist_max_abs_delta - rhs.rank.wrist_max_abs_delta) > 1e-9) {
        return lhs.rank.wrist_max_abs_delta < rhs.rank.wrist_max_abs_delta;
    }
    if (std::abs(lhs.rank.total_time_s - rhs.rank.total_time_s) > 1e-9) {
        return lhs.rank.total_time_s < rhs.rank.total_time_s;
    }
    const double lhs_speed_score = speed_score(lhs);
    const double rhs_speed_score = speed_score(rhs);
    if (std::abs(lhs_speed_score - rhs_speed_score) > 1e-9) {
        return lhs_speed_score < rhs_speed_score;
    }
    return lhs.slowdown_pass < rhs.slowdown_pass;
}

bool TryRecoverMoveLTrajectoryGate(const TrajectoryTimeParameterizer& time_parameterizer,
                                   const JointSpaceMapper& mapper,
                                   const ForwardKinematicsService& fk,
                                   const JointPath& joint_path,
                                   const TimeParameterizerConfig& base_time_cfg,
                                   const QModel& q_start_model,
                                   const pinocchio::SE3& start_tcp,
                                   const pinocchio::SE3& target_tcp,
                                   double tcp_v_lin_limit_m_s,
                                   TimeParameterizationResult* io_time_result,
                                   std::string* detail,
                                   bool diag_log) {
    if (io_time_result == nullptr || joint_path.q_knots.size() < 2) {
        return false;
    }
    const double req_pos_m = (target_tcp.translation() - start_tcp.translation()).norm();
    const double req_rot_rad = pinocchio::log6(start_tcp.inverse() * target_tcp).angular().norm();
    const bool translation_dominant =
        std::isfinite(req_pos_m) &&
        std::isfinite(req_rot_rad) &&
        req_pos_m >= 0.03 &&
        req_rot_rad <= 0.20;
    const double throughput_max_rot_rad = ClampScalar(
        GetEnvDoubleOrDefault("ROBOT_MOVEL_TCP_SPEED_GATE_MAX_ROT_FOR_THROUGHPUT", 0.03), 0.0, 1.5);
    const bool enforce_min_throughput = req_rot_rad <= throughput_max_rot_rad;
    if (!translation_dominant) {
        return false;
    }

    const OnlineMoveLStabilityConfig policy = BuildOnlineMoveLStabilityConfig();
    const int max_pass = std::max(3, policy.slowdown_passes + 1);
    const int max_alt_pass = std::max(1, policy.backend_switch_passes + 1);

    MoveLGateRecoveryCandidate best;
    MoveLGateRecoveryCandidate baseline;
    bool have_baseline = false;

    auto eval_candidate = [&](const TimeParameterizationResult& time_result,
                              int slowdown_pass,
                              bool switched_backend,
                              TimeParameterizationBackend backend,
                              const char* variant) {
        if (!time_result.ok) {
            return;
        }

        MoveLGateRecoveryCandidate cand;
        cand.valid = true;
        cand.slowdown_pass = slowdown_pass;
        cand.switched_backend = switched_backend;
        cand.backend = backend;
        cand.time_result = time_result;

        std::string risk_error;
        if (!AnalyzeMoveLHwTrajectoryRisk(mapper, cand.time_result, q_start_model, &cand.risk, &risk_error)) {
            cand.valid = false;
            if (diag_log) {
                std::cout << "[MoveLDiag][GateRecover] skip variant=" << variant
                          << " pass=" << slowdown_pass
                          << " backend="
                          << (backend == TimeParameterizationBackend::Ruckig ? "ruckig" : "septic")
                          << " reason=analyze_failed " << risk_error << "\n" << std::flush;
            }
            return;
        }

        bool joint_gate_ok = PassTranslationDominantMoveLHwGate(cand.risk, req_pos_m, &cand.gate_reason);
        std::string speed_reason;
        bool speed_gate_ok = PassMoveLTcpSpeedGate(time_parameterizer,
                                                   fk,
                                                   cand.time_result,
                                                   tcp_v_lin_limit_m_s,
                                                   enforce_min_throughput,
                                                   &cand.tcp_metrics,
                                                   &speed_reason);
        if (!speed_gate_ok) {
            if (cand.gate_reason.empty()) {
                cand.gate_reason = speed_reason;
            } else {
                cand.gate_reason += " | " + speed_reason;
            }
        }
        cand.rank.speed_cap_pass = speed_gate_ok;
        cand.rank.tcp_speed_peak_m_s =
            cand.tcp_metrics.valid ? cand.tcp_metrics.speed_peak_m_s : std::numeric_limits<double>::infinity();
        cand.rank.tcp_speed_ratio =
            (tcp_v_lin_limit_m_s > 1e-6 && std::isfinite(cand.rank.tcp_speed_peak_m_s))
                ? (cand.rank.tcp_speed_peak_m_s / std::max(1e-6, tcp_v_lin_limit_m_s))
                : 1.0;
        cand.rank.gate_pass = joint_gate_ok && speed_gate_ok;
        cand.rank.max_sign_flips = cand.risk.max_sign_flips;
        cand.rank.worst_tv_over_net = cand.risk.worst_tv_over_net;
        cand.rank.wrist_max_abs_delta = cand.risk.max_abs_delta_hw.segment<3>(3).maxCoeff();
        cand.rank.total_time_s =
            (std::isfinite(cand.time_result.report.total_time_s) && cand.time_result.report.total_time_s > 0.0)
                ? cand.time_result.report.total_time_s
                : std::numeric_limits<double>::infinity();
        if (cand.rank.gate_pass && cand.tcp_metrics.valid && std::isfinite(cand.tcp_metrics.progress_m)) {
            const double gate_cap = std::max(1e-6, tcp_v_lin_limit_m_s * 0.98);
            const double nominal_s = std::max(1e-6, cand.tcp_metrics.progress_m / gate_cap);
            const double max_time_factor = ClampScalar(
                GetEnvDoubleOrDefault("ROBOT_MOVEL_GATE_RECOVER_MAX_TIME_FACTOR", 3.0), 1.2, 20.0);
            const double allowed_total_s = std::max(0.25, nominal_s * max_time_factor + 0.4);
            if (cand.rank.total_time_s > allowed_total_s + 1e-6) {
                cand.rank.gate_pass = false;
                if (cand.gate_reason.empty()) {
                    cand.gate_reason = "gate_recover_too_slow total_s=" + std::to_string(cand.rank.total_time_s) +
                                       " allowed_s=" + std::to_string(allowed_total_s);
                } else {
                    cand.gate_reason += " | gate_recover_too_slow total_s=" +
                                        std::to_string(cand.rank.total_time_s) +
                                        " allowed_s=" + std::to_string(allowed_total_s);
                }
            }
        }

        if (diag_log) {
            std::cout << "[MoveLDiag][GateRecover] variant=" << variant
                      << " pass=" << cand.slowdown_pass
                      << " backend="
                      << (cand.backend == TimeParameterizationBackend::Ruckig ? "ruckig" : "septic")
                      << " gate=" << (cand.rank.gate_pass ? 1 : 0)
                      << " speed_gate=" << (cand.rank.speed_cap_pass ? 1 : 0)
                      << " tcp_v_peak=" << cand.rank.tcp_speed_peak_m_s
                      << " tcp_v_ratio=" << cand.rank.tcp_speed_ratio
                      << " sign_flips=" << cand.rank.max_sign_flips
                      << " tv_over_net=" << cand.rank.worst_tv_over_net
                      << " wrist_max_delta=" << cand.rank.wrist_max_abs_delta
                      << " total_t=" << cand.rank.total_time_s
                      << (cand.gate_reason.empty() ? "" : (" reason=" + cand.gate_reason))
                      << "\n" << std::flush;
        }

        if (slowdown_pass == 0 && !switched_backend) {
            baseline = cand;
            have_baseline = true;
        }
        if (IsBetterMoveLGateRecoveryCandidate(cand, best)) {
            best = std::move(cand);
        }
    };

    eval_candidate(*io_time_result, 0, false, base_time_cfg.backend, "existing");

    for (int pass = 1; pass <= max_pass; ++pass) {
        TimeParameterizerConfig trial_cfg =
            BuildOnlineSlowdownTimeConfig(base_time_cfg, policy, pass);
        trial_cfg.translation_dominant_terminal_shaping = EnableTerminalShapingByDefault();
        trial_cfg.segment_safety_scale =
            ClampScalar(std::max(trial_cfg.segment_safety_scale, 1.12 + 0.08 * static_cast<double>(pass)),
                        1.0,
                        3.5);
        trial_cfg.min_segment_duration_s =
            ClampScalar(std::max(trial_cfg.min_segment_duration_s,
                                 base_time_cfg.min_segment_duration_s + 0.0012 * static_cast<double>(pass)),
                        base_time_cfg.min_segment_duration_s,
                        0.05);

        TimeParameterizationRequest trial_req;
        trial_req.joint_path = joint_path;
        trial_req.cfg = trial_cfg;
        TimeParameterizationResult trial_result;
        std::string time_error;
        if (time_parameterizer.Parameterize(trial_req, &trial_result, &time_error)) {
            eval_candidate(trial_result, pass, false, trial_cfg.backend, "slowdown");
        } else if (diag_log) {
            std::cout << "[MoveLDiag][GateRecover] variant=slowdown pass=" << pass
                      << " backend="
                      << (trial_cfg.backend == TimeParameterizationBackend::Ruckig ? "ruckig" : "septic")
                      << " time_ok=0 reason=" << time_error << "\n" << std::flush;
        }

        if (policy.allow_backend_switch && pass <= max_alt_pass) {
            const TimeParameterizerConfig alt_cfg = BuildOnlineAlternateBackendConfig(trial_cfg);
            if (alt_cfg.backend != trial_cfg.backend) {
                TimeParameterizationRequest alt_req;
                alt_req.joint_path = joint_path;
                alt_req.cfg = alt_cfg;
                TimeParameterizationResult alt_result;
                if (time_parameterizer.Parameterize(alt_req, &alt_result, &time_error)) {
                    eval_candidate(alt_result, pass, true, alt_cfg.backend, "slowdown_alt_backend");
                } else if (diag_log) {
                    std::cout << "[MoveLDiag][GateRecover] variant=slowdown_alt_backend pass=" << pass
                              << " backend="
                              << (alt_cfg.backend == TimeParameterizationBackend::Ruckig ? "ruckig" : "septic")
                              << " time_ok=0 reason=" << time_error << "\n" << std::flush;
                }
            }
        }

        if (best.valid && best.rank.gate_pass && best.rank.max_sign_flips == 0) {
            break;
        }
    }

    if (!best.valid) {
        if (detail) {
            *detail = "gate_recover_no_candidate";
        }
        return false;
    }

    if (!have_baseline || IsBetterMoveLGateRecoveryCandidate(best, baseline)) {
        *io_time_result = best.time_result;
    }

    if (detail) {
        std::ostringstream oss;
        oss << "gate_recover_selected pass=" << best.slowdown_pass
            << " backend="
            << (best.backend == TimeParameterizationBackend::Ruckig ? "ruckig" : "septic")
            << " gate=" << (best.rank.gate_pass ? 1 : 0)
            << " speed_gate=" << (best.rank.speed_cap_pass ? 1 : 0)
            << " tcp_v_peak=" << best.rank.tcp_speed_peak_m_s
            << " tcp_v_ratio=" << best.rank.tcp_speed_ratio
            << " sign_flips=" << best.rank.max_sign_flips
            << " tv_over_net=" << best.rank.worst_tv_over_net;
        if (!best.gate_reason.empty()) {
            oss << " reason=" << best.gate_reason;
        }
        *detail = oss.str();
    }
    return best.rank.gate_pass;
}

SingularityEscapePlannerConfig MakeAdaptiveEscapeConfig(const SingularityEscapePlannerConfig& base,
                                                        const pinocchio::SE3& start_tcp,
                                                        const pinocchio::SE3& target_tcp) {
    SingularityEscapePlannerConfig cfg = base;
    const double pos_dist = (target_tcp.translation() - start_tcp.translation()).norm();
    const double rot_dist = pinocchio::log6(start_tcp.inverse() * target_tcp).angular().norm();

    // Keep short/medium incremental motions conservative: avoid large pre-escape
    // detours that can amplify joint swing and trigger line-planner timeouts.
    if (pos_dist <= 0.30 && rot_dist <= 0.30) {
        cfg.allow_fallback_without_escape = true;
        cfg.max_position_drift_m = std::min(cfg.max_position_drift_m, 0.06);
        cfg.max_rotation_drift_rad = std::min(cfg.max_rotation_drift_rad, 0.35);
        cfg.max_step_rad = std::min(cfg.max_step_rad, 0.45);
        cfg.base_step_rad = std::min(cfg.base_step_rad, 0.10);
        cfg.max_candidates = std::min(cfg.max_candidates, 96);
        cfg.sigma_full_trigger = std::min(cfg.sigma_full_trigger, 0.055);
        cfg.sigma_pos_trigger = std::min(cfg.sigma_pos_trigger, 0.045);
        cfg.sigma_full_target = std::max(cfg.sigma_full_target, cfg.sigma_full_trigger + 0.02);
    }
    if (pos_dist <= 0.12 && rot_dist <= 0.20) {
        cfg.max_position_drift_m = std::min(cfg.max_position_drift_m, 0.03);
        cfg.max_rotation_drift_rad = std::min(cfg.max_rotation_drift_rad, 0.20);
        cfg.max_step_rad = std::min(cfg.max_step_rad, 0.30);
        cfg.base_step_rad = std::min(cfg.base_step_rad, 0.08);
        cfg.max_candidates = std::min(cfg.max_candidates, 72);
        cfg.sigma_full_trigger = std::min(cfg.sigma_full_trigger, 0.050);
        cfg.sigma_pos_trigger = std::min(cfg.sigma_pos_trigger, 0.040);
        cfg.sigma_full_target = std::max(cfg.sigma_full_target, cfg.sigma_full_trigger + 0.015);
    }
    return cfg;
}

CartesianLinePlannerConfig MakeAdaptiveCartesianLineConfig(const CartesianLinePlannerConfig& base,
                                                           const pinocchio::SE3& start_tcp,
                                                           const pinocchio::SE3& target_tcp) {
    CartesianLinePlannerConfig cfg = base;
    const double pos_dist = (target_tcp.translation() - start_tcp.translation()).norm();
    const double rot_dist = pinocchio::log6(start_tcp.inverse() * target_tcp).angular().norm();
    const bool force_position_hard_mode =
        GetEnvBoolOrDefault("SIMDIAG_CART_FORCE_POSITION_HARD_MODE", false);

    if (pos_dist <= 0.08 && rot_dist <= 0.15) {
        // Avoid over-dense interpolation for short linear moves; dense knots trigger
        // repeated accel/decel pulses in time-parameterization.
        const double short_step = ClampScalar(pos_dist / 6.0, 0.005, 0.012);
        cfg.interpolation.max_step_pos_m = std::max(cfg.interpolation.max_step_pos_m, short_step);
        cfg.interpolation.max_step_rot_rad = std::min(cfg.interpolation.max_step_rot_rad, 0.04);
        cfg.interpolation.min_segments = std::clamp(cfg.interpolation.min_segments, 2, 4);
        cfg.max_seed_candidates = std::min(cfg.max_seed_candidates, 12);
        cfg.seed_perturbation_rad = std::min(cfg.seed_perturbation_rad, 0.14);
        cfg.max_subdivide_depth = std::min(cfg.max_subdivide_depth, 6);
        cfg.ik.max_iters = std::min(std::max(cfg.ik.max_iters, 360), 520);
        cfg.ik.max_line_search_steps = std::min(std::max(cfg.ik.max_line_search_steps, 8), 12);
        cfg.ik.max_step_norm = std::min(cfg.ik.max_step_norm, 0.16);
        cfg.ik.allow_soft_success = true;
        cfg.max_planning_time_ms = std::max(cfg.max_planning_time_ms, 3200.0);
    }

    if (rot_dist <= 0.20 && pos_dist >= 0.03 && pos_dist <= 0.20) {
        // Translation-dominant incremental MoveL: enforce a coarser and steadier
        // waypoint budget to reduce stop-go tendency caused by dense knots.
        const double mid_step = ClampScalar(pos_dist / 8.0, 0.008, 0.020);
        cfg.interpolation.max_step_pos_m = std::max(cfg.interpolation.max_step_pos_m, mid_step);
        cfg.interpolation.min_segments = std::clamp(cfg.interpolation.min_segments, 2, 3);
        cfg.max_subdivide_depth = std::min(cfg.max_subdivide_depth, 4);
        cfg.max_seed_candidates = std::min(cfg.max_seed_candidates, 10);
        cfg.seed_perturbation_rad = std::min(cfg.seed_perturbation_rad, 0.12);
        if (force_position_hard_mode) {
            cfg.mode = CartesianLineTaskMode::PositionHardFinalPoseClosure;
        }
    }

    if (pos_dist >= 0.15 && pos_dist < 0.25 && rot_dist <= 0.20) {
        cfg.interpolation.max_step_pos_m = std::max(cfg.interpolation.max_step_pos_m, 0.008);
        cfg.interpolation.max_step_rot_rad = std::max(cfg.interpolation.max_step_rot_rad, 0.06);
        cfg.max_seed_candidates = std::min(cfg.max_seed_candidates, 6);
        cfg.max_subdivide_depth = std::min(cfg.max_subdivide_depth, 4);
        cfg.interpolation.min_segments = std::min(cfg.interpolation.min_segments, 3);
        cfg.ik.max_iters = std::min(cfg.ik.max_iters, 220);
        cfg.ik.max_line_search_steps = std::min(cfg.ik.max_line_search_steps, 8);
        cfg.max_planning_time_ms = std::min(cfg.max_planning_time_ms, 2200.0);
        if (force_position_hard_mode) {
            cfg.mode = CartesianLineTaskMode::PositionHardFinalPoseClosure;
        }
    }

    if (pos_dist >= 0.25) {
        const double pos_step = std::min(0.03, std::max(0.01, pos_dist / 40.0));
        cfg.interpolation.max_step_pos_m = std::max(cfg.interpolation.max_step_pos_m, pos_step);
        cfg.interpolation.max_step_rot_rad = std::max(cfg.interpolation.max_step_rot_rad, 0.08);
        cfg.max_seed_candidates = std::min(cfg.max_seed_candidates, 4);
        cfg.max_subdivide_depth = std::min(cfg.max_subdivide_depth, 2);
        cfg.interpolation.min_segments = std::min(cfg.interpolation.min_segments, 2);
        cfg.ik.max_iters = std::min(cfg.ik.max_iters, 120);
        cfg.ik.max_line_search_steps = std::min(cfg.ik.max_line_search_steps, 4);
        cfg.max_planning_time_ms = std::min(cfg.max_planning_time_ms, 1800.0);
        if (force_position_hard_mode) {
            cfg.mode = CartesianLineTaskMode::PositionHardFinalPoseClosure;
        }
    }
    if (pos_dist >= 0.5) {
        cfg.interpolation.max_step_pos_m = std::max(cfg.interpolation.max_step_pos_m, 0.08);
        cfg.interpolation.max_step_rot_rad = std::max(cfg.interpolation.max_step_rot_rad, 0.12);
        cfg.max_seed_candidates = std::min(cfg.max_seed_candidates, 2);
        cfg.max_subdivide_depth = 0;
        cfg.interpolation.min_segments = 1;
        cfg.ik.max_iters = std::min(cfg.ik.max_iters, 80);
        cfg.ik.max_line_search_steps = std::min(cfg.ik.max_line_search_steps, 3);
        cfg.max_planning_time_ms = std::min(cfg.max_planning_time_ms, 1400.0);
    }
    if (pos_dist >= 1.0) {
        cfg.interpolation.max_step_pos_m = std::max(cfg.interpolation.max_step_pos_m, 0.14);
        cfg.interpolation.max_step_rot_rad = std::max(cfg.interpolation.max_step_rot_rad, 0.18);
        cfg.max_seed_candidates = 1;
        cfg.max_subdivide_depth = 0;
        cfg.interpolation.min_segments = 1;
        cfg.ik.max_iters = std::min(cfg.ik.max_iters, 48);
        cfg.ik.max_line_search_steps = std::min(cfg.ik.max_line_search_steps, 2);
        cfg.max_planning_time_ms = std::min(cfg.max_planning_time_ms, 900.0);
    }
    if (pos_dist <= 0.02 && rot_dist >= 0.02) {
        cfg.interpolation.max_step_rot_rad = std::max(cfg.interpolation.max_step_rot_rad, 0.05);
    }
    return cfg;
}

CartesianLinePlannerConfig MakeAdaptiveIndustrialFastLineConfig(const CartesianLinePlannerConfig& base,
                                                                const pinocchio::SE3& start_tcp,
                                                                const pinocchio::SE3& target_tcp) {
    CartesianLinePlannerConfig cfg = base;
    cfg.interpolation.max_step_pos_m = 0.01;
    cfg.interpolation.max_step_rot_rad = 0.08;
    cfg.interpolation.min_segments = 1;
    cfg.max_subdivide_depth = std::min(cfg.max_subdivide_depth, 2);
    cfg.max_seed_candidates = std::min(cfg.max_seed_candidates, 4);
    cfg.seed_perturbation_rad = std::min(cfg.seed_perturbation_rad, 0.05);
    cfg.ik.max_iters = std::min(cfg.ik.max_iters, 60);
    cfg.ik.enable_line_search = true;
    cfg.ik.max_line_search_steps = std::min(cfg.ik.max_line_search_steps, 4);
    cfg.ik.allow_soft_success = true;
    cfg.max_planning_time_ms = std::min(cfg.max_planning_time_ms, 1500.0);

    const double pos_dist = (target_tcp.translation() - start_tcp.translation()).norm();
    const double rot_dist = pinocchio::log6(start_tcp.inverse() * target_tcp).angular().norm();
    if (pos_dist <= 0.08 && rot_dist <= 0.15) {
        cfg.interpolation.max_step_pos_m = ClampScalar(pos_dist / 6.0, 0.005, 0.012);
        cfg.interpolation.max_step_rot_rad = 0.04;
        cfg.interpolation.min_segments = std::clamp(cfg.interpolation.min_segments, 2, 4);
        cfg.max_subdivide_depth = std::min(cfg.max_subdivide_depth, 6);
        cfg.max_seed_candidates = std::min(cfg.max_seed_candidates, 12);
        cfg.seed_perturbation_rad = std::min(cfg.seed_perturbation_rad, 0.14);
        cfg.ik.max_iters = std::min(std::max(cfg.ik.max_iters, 300), 520);
        cfg.ik.max_line_search_steps = std::min(std::max(cfg.ik.max_line_search_steps, 8), 12);
        cfg.max_planning_time_ms = std::max(cfg.max_planning_time_ms, 3000.0);
    }
    if (rot_dist <= 0.20 && pos_dist >= 0.03 && pos_dist <= 0.20) {
        cfg.interpolation.max_step_pos_m = ClampScalar(pos_dist / 8.0, 0.008, 0.020);
        cfg.interpolation.min_segments = std::clamp(cfg.interpolation.min_segments, 2, 3);
        cfg.max_subdivide_depth = std::min(cfg.max_subdivide_depth, 4);
        cfg.max_seed_candidates = std::min(cfg.max_seed_candidates, 10);
        cfg.seed_perturbation_rad = std::min(cfg.seed_perturbation_rad, 0.12);
    }
    if (pos_dist >= 0.5) {
        cfg.interpolation.max_step_pos_m = 0.08;
        cfg.interpolation.max_step_rot_rad = 0.12;
        cfg.max_seed_candidates = std::min(cfg.max_seed_candidates, 2);
        cfg.max_subdivide_depth = 0;
        cfg.ik.max_iters = std::min(cfg.ik.max_iters, 48);
        cfg.ik.max_line_search_steps = std::min(cfg.ik.max_line_search_steps, 3);
        cfg.max_planning_time_ms = std::min(cfg.max_planning_time_ms, 1200.0);
        cfg.mode = CartesianLineTaskMode::PositionHardFinalPoseClosure;
    }
    if (pos_dist >= 1.0) {
        cfg.interpolation.max_step_pos_m = 0.16;
        cfg.interpolation.max_step_rot_rad = 0.20;
        cfg.max_seed_candidates = 1;
        cfg.max_subdivide_depth = 0;
        cfg.ik.max_iters = std::min(cfg.ik.max_iters, 32);
        cfg.ik.max_line_search_steps = std::min(cfg.ik.max_line_search_steps, 2);
        cfg.max_planning_time_ms = std::min(cfg.max_planning_time_ms, 800.0);
    }
    return cfg;
}

void MergeNearCollinearJointPath(JointPath* path,
                                 double min_segment_norm_rad,
                                 double max_turn_ratio,
                                 double max_midpoint_error_rad,
                                 std::size_t min_points_to_keep);

void UnwrapEquivalentJointsForCartesian(const JointSpaceMapper& mapper, JointPath* path) {
    if (path == nullptr || path->q_knots.size() < 2) {
        return;
    }

    const JointLimits limits = mapper.limits();
    if (limits.q_min.size() != mapper.dof() || limits.q_max.size() != mapper.dof()) {
        return;
    }

    constexpr double kTwoPi = 2.0 * M_PI;
    for (std::size_t i = 1; i < path->q_knots.size(); ++i) {
        Eigen::VectorXd& q_curr = path->q_knots[i].v;
        const Eigen::VectorXd& q_prev = path->q_knots[i - 1].v;
        for (int j = 0; j < q_curr.size(); ++j) {
            const double qmin = limits.q_min[j];
            const double qmax = limits.q_max[j];
            if (!std::isfinite(qmin) || !std::isfinite(qmax) || (qmax - qmin) < (kTwoPi - 1e-3)) {
                continue;
            }
            const double base = q_curr[j];
            double best = base;
            double best_dist = std::abs(base - q_prev[j]);
            for (int k : {-1, 1}) {
                const double candidate = base + k * kTwoPi;
                if (candidate < qmin || candidate > qmax) {
                    continue;
                }
                const double dist = std::abs(candidate - q_prev[j]);
                if (dist + 1e-9 < best_dist && (best_dist - dist) > 0.25) {
                    best = candidate;
                    best_dist = dist;
                }
            }
            q_curr[j] = best;
        }
    }
}

void SuppressLowNetOscillationJointsForCartesian(JointPath* path) {
    if (path == nullptr || path->q_knots.size() < 3) {
        return;
    }

    const int dof = path->q_knots.front().size();
    const int knot_count = static_cast<int>(path->q_knots.size());
    for (int j = 0; j < dof; ++j) {
        double total_variation = 0.0;
        int sign_flips = 0;
        double prev_step = path->q_knots[1].v[j] - path->q_knots[0].v[j];
        total_variation += std::abs(prev_step);
        for (int i = 2; i < knot_count; ++i) {
            const double step = path->q_knots[i].v[j] - path->q_knots[i - 1].v[j];
            total_variation += std::abs(step);
            if (std::abs(prev_step) > 1e-9 && std::abs(step) > 1e-9 && prev_step * step < 0.0) {
                ++sign_flips;
            }
            prev_step = step;
        }
        const double start = path->q_knots.front().v[j];
        const double end = path->q_knots.back().v[j];
        const double abs_net = std::abs(end - start);
        const double tv_over_net = total_variation / std::max(1e-9, abs_net);
        const double minor_net_limit = (j >= std::max(0, dof - 3)) ? 0.03 : 0.008;
        const bool suppress_low_net =
            sign_flips >= 1 && abs_net <= 1e-3 && total_variation >= 1e-4 && tv_over_net >= 4.0;
        const bool suppress_minor_countertrend =
            sign_flips == 1 &&
            abs_net <= minor_net_limit &&
            total_variation >= 5e-4 &&
            tv_over_net >= 1.08 &&
            tv_over_net <= 2.60;
        const bool suppress = suppress_low_net || suppress_minor_countertrend;
        if (!suppress) {
            continue;
        }
        for (int i = 1; i < knot_count - 1; ++i) {
            const double alpha = static_cast<double>(i) / static_cast<double>(knot_count - 1);
            path->q_knots[i].v[j] = (1.0 - alpha) * start + alpha * end;
        }
    }
}

void SmoothHighOscillationJointsForCartesian(JointPath* path) {
    if (path == nullptr || path->q_knots.size() < 5) {
        return;
    }

    const int dof = path->q_knots.front().size();
    const int knot_count = static_cast<int>(path->q_knots.size());
    for (int j = 0; j < dof; ++j) {
        double total_variation = 0.0;
        int sign_flips = 0;
        double prev_step = path->q_knots[1].v[j] - path->q_knots[0].v[j];
        total_variation += std::abs(prev_step);
        for (int i = 2; i < knot_count; ++i) {
            const double step = path->q_knots[i].v[j] - path->q_knots[i - 1].v[j];
            total_variation += std::abs(step);
            if (std::abs(prev_step) > 1e-9 && std::abs(step) > 1e-9 && prev_step * step < 0.0) {
                ++sign_flips;
            }
            prev_step = step;
        }

        const double start = path->q_knots.front().v[j];
        const double end = path->q_knots.back().v[j];
        const double abs_net = std::abs(end - start);
        const double tv_over_net = total_variation / std::max(1e-9, abs_net);
        const bool smooth = sign_flips >= 2 && total_variation >= 1e-4 && (tv_over_net >= 6.0 || abs_net <= 5e-4);
        if (!smooth) {
            continue;
        }

        std::vector<double> filtered(static_cast<std::size_t>(knot_count));
        for (int i = 0; i < knot_count; ++i) {
            filtered[static_cast<std::size_t>(i)] = path->q_knots[i].v[j];
        }
        for (int iter = 0; iter < 3; ++iter) {
            std::vector<double> next = filtered;
            for (int i = 1; i < knot_count - 1; ++i) {
                next[static_cast<std::size_t>(i)] =
                    0.25 * filtered[static_cast<std::size_t>(i - 1)] +
                    0.50 * filtered[static_cast<std::size_t>(i)] +
                    0.25 * filtered[static_cast<std::size_t>(i + 1)];
            }
            filtered.swap(next);
        }

        const double max_allowed_offset = std::max(5e-4, 0.35 * total_variation);
        for (int i = 1; i < knot_count - 1; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double original = path->q_knots[idx].v[j];
            const double clamped = std::max(-max_allowed_offset,
                                            std::min(max_allowed_offset, filtered[idx] - original));
            path->q_knots[idx].v[j] = original + clamped;
        }
        path->q_knots.front().v[j] = start;
        path->q_knots.back().v[j] = end;
    }
}

struct JointPathRiskMetrics {
    double worst_tv_over_net{1.0};
    double worst_abs_step{0.0};
    int worst_tv_joint{-1};
    int worst_step_joint{-1};
    int max_sign_flips{0};
    double risk_score{0.0};
};

JointPathRiskMetrics AnalyzeJointPathRisk(const JointPath& path) {
    JointPathRiskMetrics metrics;
    if (path.q_knots.size() < 2) {
        return metrics;
    }

    const int dof = path.q_knots.front().size();
    const int knot_count = static_cast<int>(path.q_knots.size());
    for (int j = 0; j < dof; ++j) {
        double total_variation = 0.0;
        double max_step = 0.0;
        int sign_flips = 0;
        double prev_step = 0.0;
        bool prev_valid = false;

        for (int i = 1; i < knot_count; ++i) {
            const double step = path.q_knots[static_cast<std::size_t>(i)].v[j] -
                                path.q_knots[static_cast<std::size_t>(i - 1)].v[j];
            const double abs_step = std::abs(step);
            total_variation += abs_step;
            max_step = std::max(max_step, abs_step);

            if (abs_step > 1e-6) {
                if (prev_valid && prev_step * step < 0.0) {
                    ++sign_flips;
                }
                prev_step = step;
                prev_valid = true;
            }
        }

        const double net_motion =
            path.q_knots.back().v[j] - path.q_knots.front().v[j];
        const double abs_net = std::abs(net_motion);
        double tv_over_net = 1.0;
        if (abs_net > 2e-3) {
            tv_over_net = total_variation / abs_net;
        } else {
            tv_over_net = 1.0 + total_variation / 2e-3;
        }
        tv_over_net = std::min(200.0, tv_over_net);

        if (tv_over_net > metrics.worst_tv_over_net) {
            metrics.worst_tv_over_net = tv_over_net;
            metrics.worst_tv_joint = j;
        }
        if (max_step > metrics.worst_abs_step) {
            metrics.worst_abs_step = max_step;
            metrics.worst_step_joint = j;
        }
        metrics.max_sign_flips = std::max(metrics.max_sign_flips, sign_flips);

        const double joint_risk =
            0.55 * tv_over_net + 0.85 * static_cast<double>(sign_flips) + 1.8 * max_step;
        metrics.risk_score = std::max(metrics.risk_score, joint_risk);
    }

    return metrics;
}

bool ShouldRevertPathConditioning(const JointPathRiskMetrics& before,
                                  const JointPathRiskMetrics& after) {
    const bool after_oscillatory =
        (after.max_sign_flips > 0 && after.worst_tv_over_net > 2.5) ||
        (after.worst_abs_step > 0.55);
    const double worsen_gate = std::max(before.risk_score + 0.35, 1.20 * before.risk_score);
    const bool significantly_worse = after.risk_score > worsen_gate;
    return after_oscillatory && significantly_worse;
}

void ConditionCartesianCombinedPath(const JointSpaceMapper& mapper, JointPath* path) {
    if (path == nullptr || path->q_knots.size() < 2) {
        return;
    }
    const bool legacy_conditioning = EnableSystemLegacyPathConditioning();
    const bool strict_line_active = GetEnvBoolOrDefault("ROBOT_MOVEL_STRICT_ENABLE", false);
    const bool strict_dense_line =
        strict_line_active && GetEnvBoolOrDefault("SIMDIAG_CART_STRICT_DENSE_LINE", true);
    if (strict_dense_line) {
        // Strict line mode prefers preserving IK-generated knots exactly.
        // Joint-space conditioning can improve robustness but may bend the final TCP line.
        return;
    }

    // Default system-layer behavior: only enforce wrap consistency.
    // Main planner owns conditioning policy to avoid double shaping.
    UnwrapEquivalentJointsForCartesian(mapper, path);
    if (!legacy_conditioning) {
        return;
    }
    const JointPath raw = *path;
    const JointPathRiskMetrics before = AnalyzeJointPathRisk(raw);

    SuppressLowNetOscillationJointsForCartesian(path);
    SmoothHighOscillationJointsForCartesian(path);
    MergeNearCollinearJointPath(path, 0.02, 0.02, 0.012, 3);

    const JointPathRiskMetrics after = AnalyzeJointPathRisk(*path);
    if (ShouldRevertPathConditioning(before, after)) {
        *path = raw;
    }
}

void MergeNearCollinearJointPath(JointPath* path,
                                 double min_segment_norm_rad,
                                 double max_turn_ratio,
                                 double max_midpoint_error_rad,
                                 std::size_t min_points_to_keep) {
    if (path == nullptr || path->q_knots.size() < 3) {
        return;
    }
    const std::size_t keep_floor = std::max<std::size_t>(2, min_points_to_keep);
    if (path->q_knots.size() <= keep_floor) {
        return;
    }

    auto can_merge = [&](std::size_t prev, std::size_t mid, std::size_t next) {
        const Eigen::VectorXd seg0 = path->q_knots[mid].v - path->q_knots[prev].v;
        const Eigen::VectorXd seg1 = path->q_knots[next].v - path->q_knots[mid].v;
        const double len0 = seg0.norm();
        const double len1 = seg1.norm();
        if (!(len0 > 1e-12) || !(len1 > 1e-12)) {
            return true;
        }

        const double cos_turn = seg0.dot(seg1) / (len0 * len1);
        const double turn_ratio = 1.0 - std::max(-1.0, std::min(1.0, cos_turn));
        const Eigen::VectorXd q_interp = 0.5 * (path->q_knots[prev].v + path->q_knots[next].v);
        const double midpoint_error = (path->q_knots[mid].v - q_interp).cwiseAbs().maxCoeff();
        const bool nearly_collinear = turn_ratio <= max_turn_ratio && midpoint_error <= max_midpoint_error_rad;
        const bool tiny_bridge = std::min(len0, len1) <= min_segment_norm_rad && cos_turn >= 0.0;
        return nearly_collinear || tiny_bridge;
    };

    bool changed = true;
    while (changed && path->q_knots.size() > keep_floor) {
        changed = false;
        std::vector<QModel> merged;
        merged.reserve(path->q_knots.size());
        merged.push_back(path->q_knots.front());
        for (std::size_t i = 1; i + 1 < path->q_knots.size(); ++i) {
            const std::size_t remaining_source = path->q_knots.size() - (i + 1);
            const std::size_t min_needed = (keep_floor > merged.size()) ? (keep_floor - merged.size()) : 0u;
            if (remaining_source < min_needed) {
                merged.push_back(path->q_knots[i]);
                continue;
            }
            if (can_merge(i - 1, i, i + 1)) {
                changed = true;
                continue;
            }
            merged.push_back(path->q_knots[i]);
        }
        merged.push_back(path->q_knots.back());
        if (merged.size() >= keep_floor && merged.size() < path->q_knots.size()) {
            path->q_knots.swap(merged);
        } else {
            changed = false;
        }
    }
}

double ComputeJointPathArcLength(const JointPath& path) {
    if (path.q_knots.size() < 2) {
        return 0.0;
    }
    double arc = 0.0;
    for (std::size_t i = 1; i < path.q_knots.size(); ++i) {
        arc += (path.q_knots[i].v - path.q_knots[i - 1].v).norm();
    }
    return arc;
}

double ComputeReferencePoseArcLength(const std::vector<pinocchio::SE3>& reference_poses) {
    if (reference_poses.size() < 2) {
        return 0.0;
    }
    double arc = 0.0;
    for (std::size_t i = 1; i < reference_poses.size(); ++i) {
        arc += (reference_poses[i].translation() - reference_poses[i - 1].translation()).norm();
    }
    return arc;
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
                    if (std::abs(path->q_knots[mid].v[j] - q_interp[j]) > max_interp_error_rad) {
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
            if (within_tol) {
                best_next = candidate;
            }
        }
        simplified.push_back(path->q_knots[best_next]);
        anchor = best_next;
    }

    if (simplified.size() < std::max<std::size_t>(2, min_points_to_keep)) {
        return;
    }
    path->q_knots = std::move(simplified);
}

void DownsampleJointPathUniformly(JointPath* path,
                                  std::size_t max_points,
                                  std::size_t min_points_to_keep) {
    if (path == nullptr || max_points < 2 || path->q_knots.size() <= max_points) {
        return;
    }
    const std::size_t keep_floor = std::max<std::size_t>(2, min_points_to_keep);
    const std::size_t target = std::max(keep_floor, max_points);
    if (path->q_knots.size() <= target) {
        return;
    }

    const std::size_t source_size = path->q_knots.size();
    std::vector<QModel> reduced;
    reduced.reserve(target);
    reduced.push_back(path->q_knots.front());
    std::size_t last_source = 0;
    const double denom = static_cast<double>(target - 1);
    for (std::size_t idx = 1; idx + 1 < target; ++idx) {
        const double alpha = static_cast<double>(idx) / denom;
        std::size_t source_idx =
            static_cast<std::size_t>(std::llround(alpha * static_cast<double>(source_size - 1)));
        source_idx = std::min(source_idx, source_size - 2);
        if (source_idx <= last_source) {
            source_idx = std::min(source_size - 2, last_source + 1);
        }
        reduced.push_back(path->q_knots[source_idx]);
        last_source = source_idx;
    }
    reduced.push_back(path->q_knots.back());
    path->q_knots.swap(reduced);
}

void SimplifyCartesianLineResult(const ForwardKinematicsService& fk, CartesianLinePlanResult* line_result) {
    if (line_result == nullptr) {
        return;
    }
    // Default keeps planner IK knots as-is to avoid hidden second-pass reshaping.
    // Enable only for explicit diagnostics/experiments.
    if (!GetEnvBoolOrDefault("SIMDIAG_CART_PATH_SIMPLIFY_ENABLE", false)) {
        return;
    }
    std::vector<pinocchio::SE3> reference_poses;
    reference_poses.reserve(line_result->reference_path.waypoints.size());
    for (const CartesianWaypoint& wp : line_result->reference_path.waypoints) {
        reference_poses.push_back(wp.pose);
    }
    const std::size_t knot_count = line_result->joint_path.q_knots.size();
    const double joint_arc = ComputeJointPathArcLength(line_result->joint_path);
    const double tcp_arc = ComputeReferencePoseArcLength(reference_poses);
    const double avg_joint_step = (knot_count > 1)
                                      ? (joint_arc / static_cast<double>(knot_count - 1))
                                      : 0.0;
    const JointPathRiskMetrics raw_risk = AnalyzeJointPathRisk(line_result->joint_path);
    const double rot_arc = std::max(0.0, line_result->reference_path.total_rot_rad);
    const bool translation_dominant =
        std::isfinite(tcp_arc) && std::isfinite(rot_arc) && tcp_arc >= 0.03 && rot_arc <= 0.20;
    const bool strict_line_active = GetEnvBoolOrDefault("ROBOT_MOVEL_STRICT_ENABLE", false);
    const bool strict_dense_line =
        strict_line_active && GetEnvBoolOrDefault("SIMDIAG_CART_STRICT_DENSE_LINE", true);
    const bool unified_conditioning =
        GetEnvBoolOrDefault("SIMDIAG_CART_UNIFIED_PATH_CONDITIONING", false);
    if (strict_dense_line && translation_dominant) {
        // Strict Cartesian line mode keeps dense knots for contour fidelity.
        // Post-simplification/downsampling here can re-introduce bowing and
        // stop-go velocity patterns on the final TCP trace.
        return;
    }
    if (unified_conditioning && translation_dominant) {
        // Unified main-chain smoothing works best with the original dense IK knot path.
        // Skip aggressive simplification/downsampling to avoid contour distortion.
        return;
    }
    const bool high_oscillation_risk =
        raw_risk.max_sign_flips > 0 || raw_risk.worst_tv_over_net > 1.30 || raw_risk.worst_abs_step > 0.45;
    const double dense_count_alpha =
        std::min(1.0, std::max(0.0, (static_cast<double>(knot_count) - 8.0) / 28.0));
    const double tiny_step_alpha =
        std::min(1.0, std::max(0.0, (0.018 - avg_joint_step) / 0.012));
    const double short_tcp_alpha =
        std::min(1.0, std::max(0.0, (0.10 - tcp_arc) / 0.07));
    const double adaptive_alpha =
        std::max(dense_count_alpha, std::max(tiny_step_alpha, short_tcp_alpha));
    double merge_len = 0.025 + adaptive_alpha * 0.040;
    double merge_turn = 0.018 + adaptive_alpha * 0.025;
    double merge_mid_err = 0.012 + adaptive_alpha * 0.010;
    double simplify_q_err = 4e-4 + adaptive_alpha * 5e-4;
    double simplify_pos_err = 3e-4 + adaptive_alpha * 3e-4;
    double simplify_rot_err = 3e-3 + adaptive_alpha * 3e-3;
    std::size_t min_keep_points = (adaptive_alpha >= 0.55) ? 2u : 3u;
    if (translation_dominant) {
        if (high_oscillation_risk) {
            // For risky paths, avoid over-simplification that can create large local
            // acceleration spikes after time-parameterization.
            merge_len = std::min(merge_len, 0.03);
            merge_turn = std::min(merge_turn, 0.02);
            merge_mid_err = std::min(merge_mid_err, 0.012);
            simplify_q_err = std::min(simplify_q_err, 7e-4);
            simplify_pos_err = std::min(simplify_pos_err, 4e-4);
            simplify_rot_err = std::min(simplify_rot_err, 4e-3);
            min_keep_points = std::max<std::size_t>(min_keep_points, 3u);
        } else {
            merge_len += 0.02;
            merge_turn += 0.012;
            merge_mid_err += 0.006;
            simplify_q_err = std::max(simplify_q_err, 1.1e-3);
            simplify_pos_err = std::max(simplify_pos_err, 8e-4);
            simplify_rot_err = std::max(simplify_rot_err, 8e-3);
            min_keep_points = 2u;
        }
    }

    MergeNearCollinearJointPath(&line_result->joint_path,
                                merge_len,
                                merge_turn,
                                merge_mid_err,
                                min_keep_points);
    SimplifyJointPathByInterpolationError(fk,
                                          reference_poses,
                                          &line_result->joint_path,
                                          simplify_q_err,
                                          simplify_pos_err,
                                          simplify_rot_err,
                                          min_keep_points);

    if (translation_dominant) {
        std::size_t max_points = high_oscillation_risk ? 9u : 11u;
        if (tcp_arc <= 0.06) {
            max_points = high_oscillation_risk ? 7u : 4u;
        } else if (tcp_arc <= 0.12) {
            max_points = high_oscillation_risk ? 8u : 5u;
        } else if (tcp_arc <= 0.20) {
            max_points = high_oscillation_risk ? 9u : 7u;
        }
        DownsampleJointPathUniformly(&line_result->joint_path, max_points, min_keep_points);
    }
}

CartesianLinePlannerConfig MakeIndustrialFastLineConfig(const RobotControlSystemConfig& cfg) {
    CartesianLinePlannerConfig fast = cfg.line_cfg;
    fast.mode = CartesianLineTaskMode::PositionHardFinalPoseClosure;
    fast.interpolation.max_step_pos_m = 0.01;
    fast.interpolation.max_step_rot_rad = 0.08;
    fast.interpolation.min_segments = 1;
    fast.enable_recursive_subdivision = false;
    fast.max_subdivide_depth = 0;
    fast.max_seed_candidates = 2;
    fast.seed_perturbation_rad = std::min(fast.seed_perturbation_rad, 0.05);
    fast.ik.max_iters = std::min(fast.ik.max_iters, 60);
    fast.ik.enable_line_search = true;
    fast.ik.max_line_search_steps = std::min(fast.ik.max_line_search_steps, 4);
    fast.ik.allow_soft_success = true;
    return fast;
}

TimeParameterizerConfig MakeCartesianSmoothTimeConfig(const TimeParameterizerConfig& base) {
    TimeParameterizerConfig cfg = base;
    TimeParameterizationBackend diag_backend = TimeParameterizationBackend::Septic;
    if (TryGetDiagnosticCartesianTimeBackend(&diag_backend)) {
        cfg.backend = diag_backend;
        cfg.ruckig_enable_knot_velocity = (diag_backend == TimeParameterizationBackend::Ruckig);
    } else {
        // Prefer Ruckig on MoveL by default for jerk-limited continuous motion.
        // Use SIMDIAG_CART_TIME_BACKEND if an explicit backend override is needed.
        cfg.backend = TimeParameterizationBackend::Ruckig;
        cfg.ruckig_enable_knot_velocity = true;
    }
    cfg.septic_use_ruckig_duration_seed = (cfg.backend == TimeParameterizationBackend::Septic);
    if (cfg.backend == TimeParameterizationBackend::Septic &&
        std::getenv("SIMDIAG_RUCKIG_DURATION_SEED")) {
        cfg.septic_use_ruckig_duration_seed = GetDiagnosticRuckigDurationSeedEnabled();
    }
    // Preserve caller/base config by default and only apply explicit env overrides below.
    cfg.ruckig_enable_knot_velocity =
        GetEnvBoolOrDefault("SIMDIAG_CART_RUCKIG_KNOT_VELOCITY", cfg.ruckig_enable_knot_velocity);
    cfg.ruckig_synchronization =
        GetEnvRuckigSynchronizationOrDefault("SIMDIAG_CART_RUCKIG_SYNC", cfg.ruckig_synchronization);
    cfg.ruckig_knot_velocity_max_scale =
        ClampScalar(GetEnvDoubleOrDefault("SIMDIAG_CART_RUCKIG_KNOT_MAX_SCALE", cfg.ruckig_knot_velocity_max_scale),
                    0.0,
                    1.0);
    cfg.segment_safety_scale =
        std::max(1.0, GetEnvDoubleOrDefault("SIMDIAG_CART_RUCKIG_SAFETY_SCALE", cfg.segment_safety_scale));
    cfg.min_segment_duration_s =
        std::max(cfg.min_segment_duration_s,
                 GetEnvDoubleOrDefault("SIMDIAG_CART_RUCKIG_MIN_SEGMENT_S", cfg.min_segment_duration_s));
    // Keep low-speed reachable for strict TCP caps (e.g. 0.015 m/s @ 20%) by
    // avoiding aggressive lower clamps on v/a/j limit scales.
    cfg.ruckig_velocity_limit_scale =
        ClampScalar(GetEnvDoubleOrDefault("SIMDIAG_CART_RUCKIG_VEL_SCALE", cfg.ruckig_velocity_limit_scale), 0.005, 1.0);
    cfg.ruckig_acceleration_limit_scale =
        ClampScalar(GetEnvDoubleOrDefault("SIMDIAG_CART_RUCKIG_ACC_SCALE", cfg.ruckig_acceleration_limit_scale), 0.005, 1.0);
    cfg.ruckig_jerk_limit_scale =
        ClampScalar(GetEnvDoubleOrDefault("SIMDIAG_CART_RUCKIG_JERK_SCALE", cfg.ruckig_jerk_limit_scale), 0.005, 1.0);
    cfg.allow_backend_recovery =
        GetEnvBoolOrDefault("SIMDIAG_CART_TIME_BACKEND_RECOVERY_ENABLE", cfg.allow_backend_recovery);
    return cfg;
}

}  // namespace

RobotControlSystem::RobotControlSystem(int dof)
    : dof_(dof),
      pose_converter_(RotationRepresentationType::fixed_angle_xyz),
      mapper_(dof),
      robot_model_(),
      fk_(robot_model_),
      diff_kin_(robot_model_),
      singularity_analyzer_(robot_model_, diff_kin_),
      ik_solver_(mapper_, diff_kin_, singularity_analyzer_),
      interpolator_(),
      line_planner_(mapper_, fk_, ik_solver_, singularity_analyzer_, interpolator_),
      escape_planner_(mapper_, fk_, singularity_analyzer_),
      time_parameterizer_(mapper_),
      motion_planner_(mapper_, escape_planner_, line_planner_, time_parameterizer_),
      runtime_(mapper_, time_parameterizer_) {}

bool RobotControlSystem::ValidateConfig(const RobotControlSystemConfig& cfg, std::string* error) const {
    if (cfg.robot_model.urdf_path.empty()) {
        if (error) {
            *error = "RobotControlSystemConfig.robot_model.urdf_path is empty.";
        }
        return false;
    }
    if (cfg.joint_offset_rad.size() != 0 && cfg.joint_offset_rad.size() != dof_) {
        if (error) {
            *error = "RobotControlSystemConfig.joint_offset_rad size mismatch.";
        }
        return false;
    }
    if (cfg.joint_sign.size() != 0 && cfg.joint_sign.size() != dof_) {
        if (error) {
            *error = "RobotControlSystemConfig.joint_sign size mismatch.";
        }
        return false;
    }
    return true;
}

bool RobotControlSystem::Initialize(const RobotControlSystemConfig& cfg, std::string* error) {
    if (!ValidateConfig(cfg, error)) {
        return false;
    }

    std::string local_error;
    pose_converter_.SetRotationRepresentation(cfg.rotation_representation);
    if (!mapper_.SetJointLimits(cfg.joint_limits, &local_error)) {
        if (error) {
            *error = local_error;
        }
        return false;
    }

    Eigen::VectorXd offset = cfg.joint_offset_rad;
    if (offset.size() == 0) {
        offset = Eigen::VectorXd::Zero(dof_);
    }
    if (!mapper_.SetJointOffset(offset, &local_error)) {
        if (error) {
            *error = local_error;
        }
        return false;
    }
    Eigen::VectorXd sign = cfg.joint_sign;
    if (sign.size() == 0) {
        sign = Eigen::VectorXd::Ones(dof_);
    }
    if (!mapper_.SetJointSign(sign, &local_error)) {
        if (error) {
            *error = local_error;
        }
        return false;
    }

    if (!robot_model_.LoadUrdf(cfg.robot_model, &local_error)) {
        if (error) {
            *error = local_error;
        }
        return false;
    }

    cfg_ = cfg;
    cfg_.joint_offset_rad = offset;
    cfg_.joint_sign = sign;
    runtime_.executor().SetConfig(cfg_.executor_cfg);
    initialized_ = true;
    return true;
}

bool RobotControlSystem::initialized() const { return initialized_; }
int RobotControlSystem::dof() const { return dof_; }

const RobotControlSystemConfig& RobotControlSystem::config() const { return cfg_; }

void RobotControlSystem::SetDefaultPlannerConfigs(const SingularityEscapePlannerConfig& escape_cfg,
                                                  const CartesianLinePlannerConfig& line_cfg,
                                                  const TimeParameterizerConfig& time_cfg) {
    cfg_.escape_cfg = escape_cfg;
    cfg_.line_cfg = line_cfg;
    cfg_.time_cfg = time_cfg;
}

void RobotControlSystem::SetCartesianTcpLimits(double v_lin_m_s,
                                               double w_ang_rad_s,
                                               double a_lin_m_s2,
                                               double j_lin_m_s3) {
    cfg_.tcp_v_lin_limit_m_s = v_lin_m_s;
    cfg_.tcp_w_ang_limit_rad_s = w_ang_rad_s;
    cfg_.tcp_a_lin_limit_m_s2 = a_lin_m_s2;
    cfg_.tcp_j_lin_limit_m_s3 = j_lin_m_s3;
}

void RobotControlSystem::SetExecutorConfig(const MotionExecutorConfig& cfg) {
    cfg_.executor_cfg = cfg;
    runtime_.executor().SetConfig(cfg);
}

PoseConverter& RobotControlSystem::pose_converter() { return pose_converter_; }
const PoseConverter& RobotControlSystem::pose_converter() const { return pose_converter_; }
JointSpaceMapper& RobotControlSystem::mapper() { return mapper_; }
const JointSpaceMapper& RobotControlSystem::mapper() const { return mapper_; }
RobotModel& RobotControlSystem::robot_model() { return robot_model_; }
const RobotModel& RobotControlSystem::robot_model() const { return robot_model_; }
ForwardKinematicsService& RobotControlSystem::fk() { return fk_; }
const ForwardKinematicsService& RobotControlSystem::fk() const { return fk_; }
DifferentialKinematicsService& RobotControlSystem::diff_kin() { return diff_kin_; }
const DifferentialKinematicsService& RobotControlSystem::diff_kin() const { return diff_kin_; }
SingularityAnalyzer& RobotControlSystem::singularity_analyzer() { return singularity_analyzer_; }
const SingularityAnalyzer& RobotControlSystem::singularity_analyzer() const { return singularity_analyzer_; }
InverseKinematicsSolver& RobotControlSystem::ik_solver() { return ik_solver_; }
const InverseKinematicsSolver& RobotControlSystem::ik_solver() const { return ik_solver_; }
CartesianInterpolator& RobotControlSystem::interpolator() { return interpolator_; }
const CartesianInterpolator& RobotControlSystem::interpolator() const { return interpolator_; }
CartesianLinePlanner& RobotControlSystem::line_planner() { return line_planner_; }
const CartesianLinePlanner& RobotControlSystem::line_planner() const { return line_planner_; }
SingularityEscapePlanner& RobotControlSystem::escape_planner() { return escape_planner_; }
const SingularityEscapePlanner& RobotControlSystem::escape_planner() const { return escape_planner_; }
TrajectoryTimeParameterizer& RobotControlSystem::time_parameterizer() { return time_parameterizer_; }
const TrajectoryTimeParameterizer& RobotControlSystem::time_parameterizer() const { return time_parameterizer_; }
CartesianMotionPlanner& RobotControlSystem::motion_planner() { return motion_planner_; }
const CartesianMotionPlanner& RobotControlSystem::motion_planner() const { return motion_planner_; }
RobotMotionRuntime& RobotControlSystem::runtime() { return runtime_; }
const RobotMotionRuntime& RobotControlSystem::runtime() const { return runtime_; }

bool RobotControlSystem::ValidateInitialized(std::string* error) const {
    if (!initialized_) {
        if (error) {
            *error = "RobotControlSystem is not initialized.";
        }
        return false;
    }
    return true;
}

bool RobotControlSystem::ComputeTcpPoseFromHw(const QHw& q_hw,
                                              pinocchio::SE3* out,
                                              std::string* error) const {
    if (!ValidateInitialized(error)) {
        return false;
    }
    return fk_.ComputeTcpPoseFromHw(q_hw, mapper_, out, error);
}

bool RobotControlSystem::ComputeTcpPoseVectorFromHw(const QHw& q_hw,
                                                    Eigen::VectorXd* pose6,
                                                    std::string* error) const {
    if (!ValidateInitialized(error)) {
        return false;
    }
    return fk_.ComputePoseVectorFromHw(q_hw, mapper_, pose_converter_, pose6, error);
}

bool RobotControlSystem::PlanCartesianMotion(const QModel& q_start_model,
                                             const Eigen::VectorXd& q_ref_model,
                                             const pinocchio::SE3& target_tcp,
                                             CartesianMotionPlanResult* out,
                                             std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "RobotControlSystem::PlanCartesianMotion output pointer is null.";
        }
        return false;
    }
    *out = CartesianMotionPlanResult();
    if (!ValidateInitialized(error)) {
        return false;
    }
    const bool diag_log = std::getenv("SIMDIAG_MOVEL_DIAG_LOG") != nullptr;

    CartesianMotionPlanRequest request;
    request.q_start_model = q_start_model;
    if (q_ref_model.size() == 0) {
        // Use current joint state as the default null-space reference.
        // A distant global reference can cause unnecessary wrist branch drift.
        request.q_ref_model = q_start_model.v;
    } else {
        request.q_ref_model = q_ref_model;
    }
    request.target_tcp = target_tcp;
    request.tcp_v_lin_limit_m_s = cfg_.tcp_v_lin_limit_m_s;
    request.tcp_a_lin_limit_m_s2 = cfg_.tcp_a_lin_limit_m_s2;
    pinocchio::SE3 start_tcp = pinocchio::SE3::Identity();
    std::string start_fk_error;
    if (!fk_.ComputeTcpPose(q_start_model, &start_tcp, &start_fk_error)) {
        if (error) {
            *error = start_fk_error;
        }
        return false;
    }
    const double pos_dist = (target_tcp.translation() - start_tcp.translation()).norm();
    const double rot_dist = pinocchio::log6(start_tcp.inverse() * target_tcp).angular().norm();
    const MoveLLineSemanticsRuntimeConfig strict_cfg =
        BuildMoveLLineSemanticsRuntimeConfig(cfg_);
    const MoveLMotionShapeInfo motion_shape =
        ClassifyMoveLMotionShape(start_tcp, target_tcp, strict_cfg);
    const bool strict_line_active =
        strict_cfg.enable &&
        (!strict_cfg.apply_to_translation_dominant_only || motion_shape.translation_dominant);
    const bool strict_log = strict_cfg.log || diag_log;
    bool allow_online_retime =
        !(strict_line_active && strict_cfg.disable_online_retime);
    const bool enable_gate_recovery =
        allow_online_retime && EnableMoveLGateRecovery();
    const bool enable_prep_fallback = EnableMoveLPrepFallback();
    const bool enable_approach_fallback = EnableMoveLApproachFallback();
    const bool near_singular_xy_translation =
        IsNearSingularXYTranslationRequest(strict_line_active,
                                           motion_shape,
                                           q_start_model,
                                           strict_cfg);

    if (near_singular_xy_translation &&
        strict_cfg.near_singular_xy_failfast) {
        if (error) {
            *error = "strict_line near_singular_xy_failfast";
        }
        out->ok = false;
        out->fail_code = CartesianMotionPlanFailCode::CartesianFailure;
        out->reason = "strict_line_near_singular_xy_failfast";
        if (strict_log) {
            std::cout << "[MoveLDiag][Strict] reject near_singular_xy_failfast"
                      << " dominant_axis=" << motion_shape.dominant_axis
                      << " |q5|=" << std::abs(q_start_model.v[4])
                      << " threshold=" << strict_cfg.near_singular_q5_abs_rad
                      << " req_pos_m=" << motion_shape.req_pos_m
                      << " req_rot_rad=" << motion_shape.req_rot_rad
                      << "\n" << std::flush;
        }
        return false;
    }

    request.escape_cfg = MakeAdaptiveEscapeConfig(cfg_.escape_cfg, start_tcp, target_tcp);
    request.line_cfg = MakeAdaptiveCartesianLineConfig(cfg_.line_cfg, start_tcp, target_tcp);
    request.time_cfg = MakeCartesianSmoothTimeConfig(cfg_.time_cfg);
    ApplyTcpSpeedCapAtConfig(diff_kin_,
                             mapper_,
                             q_start_model,
                             target_tcp.translation() - start_tcp.translation(),
                             request.tcp_v_lin_limit_m_s,
                             &request.time_cfg,
                             diag_log,
                             "primary");
    if (motion_shape.translation_only && motion_shape.req_pos_m > 1e-6) {
        // Keep generic translation MoveL deterministic: do not force a heavier
        // hard-final-closure mode in the default path. Near-singular handling
        // remains explicit in ApplyNearSingularXYDegradeProfile.
        const double step_pos = ClampScalar(motion_shape.req_pos_m / 8.0, 0.006, 0.015);
        request.line_cfg.interpolation.max_step_pos_m =
            std::max(request.line_cfg.interpolation.max_step_pos_m, step_pos);
        request.line_cfg.interpolation.max_step_rot_rad =
            std::max(request.line_cfg.interpolation.max_step_rot_rad, 0.03);
        request.line_cfg.interpolation.min_segments =
            std::clamp(request.line_cfg.interpolation.min_segments, 1, 4);
        request.line_cfg.max_seed_candidates =
            std::min(request.line_cfg.max_seed_candidates, 10);
        request.line_cfg.max_subdivide_depth =
            std::min(request.line_cfg.max_subdivide_depth, 4);
        request.line_cfg.ik.max_iters =
            std::min(request.line_cfg.ik.max_iters, 260);
        request.line_cfg.ik.max_line_search_steps =
            std::min(request.line_cfg.ik.max_line_search_steps, 8);
        request.line_cfg.max_planning_time_ms =
            std::min(request.line_cfg.max_planning_time_ms, 2200.0);
    }
    if (strict_line_active && motion_shape.translation_dominant) {
        request.line_cfg.mode = CartesianLineTaskMode::PositionHardFinalPoseClosure;
        if (motion_shape.translation_only && motion_shape.req_pos_m > 1e-6) {
            // Strict translation semantics: densify Cartesian line knots so joint-space
            // time interpolation cannot bow the TCP path away from the requested line.
            // Keep density bounded to avoid over-constraining IK near difficult postures.
            const double strict_step_pos_m =
                ClampScalar(motion_shape.req_pos_m / 16.0, 0.003, 0.008);
            request.line_cfg.interpolation.max_step_pos_m =
                std::min(request.line_cfg.interpolation.max_step_pos_m, strict_step_pos_m);
            request.line_cfg.interpolation.max_step_rot_rad =
                std::min(request.line_cfg.interpolation.max_step_rot_rad, 0.03);
            const int strict_min_segments = static_cast<int>(
                std::ceil(motion_shape.req_pos_m / std::max(1e-6, strict_step_pos_m)));
            request.line_cfg.interpolation.min_segments =
                std::max(request.line_cfg.interpolation.min_segments,
                         std::clamp(strict_min_segments, 6, 32));
            request.line_cfg.max_seed_candidates =
                std::max(request.line_cfg.max_seed_candidates, 14);
            request.line_cfg.max_subdivide_depth =
                std::max(request.line_cfg.max_subdivide_depth, 6);
            request.line_cfg.max_planning_time_ms =
                std::max(request.line_cfg.max_planning_time_ms, 4500.0);
        }
        if (!near_singular_xy_translation) {
            request.escape_cfg.allow_fallback_without_escape = false;
            request.time_cfg.allow_backend_recovery = false;
        }
    }
    if (near_singular_xy_translation && !strict_cfg.near_singular_xy_failfast) {
        allow_online_retime = true;
        ApplyNearSingularXYDegradeProfile(q_start_model,
                                          motion_shape,
                                          &request,
                                          strict_log,
                                          "near_singular_xy_degrade");
    }
    if (motion_shape.translation_dominant && !strict_line_active) {
        // Translation-dominant MoveL in wide workspace needs a slightly stronger
        // IK/line-search budget to avoid unnecessary planner timeouts.
        request.line_cfg.max_seed_candidates =
            std::max(request.line_cfg.max_seed_candidates, 14);
        request.line_cfg.max_subdivide_depth =
            std::max(request.line_cfg.max_subdivide_depth, 5);
        request.line_cfg.max_planning_time_ms =
            std::max(request.line_cfg.max_planning_time_ms, 2600.0);
        request.line_cfg.ik.max_iters =
            std::max(request.line_cfg.ik.max_iters, 420);
        request.line_cfg.ik.max_line_search_steps =
            std::max(request.line_cfg.ik.max_line_search_steps, 14);
    }
    if (diag_log) {
        std::cout << "[MoveLDiag][System] primary_plan begin pos_dist=" << pos_dist
                  << " rot_dist=" << rot_dist
                  << " step_pos=" << request.line_cfg.interpolation.max_step_pos_m
                  << " step_rot=" << request.line_cfg.interpolation.max_step_rot_rad
                  << " max_seeds=" << request.line_cfg.max_seed_candidates
                  << " max_depth=" << request.line_cfg.max_subdivide_depth
                  << " line_budget_ms=" << request.line_cfg.max_planning_time_ms
                  << "\n" << std::flush;
    }
    if (strict_log && strict_line_active) {
        std::cout << "[MoveLDiag][Strict] enable=1 translation_dominant=" << (motion_shape.translation_dominant ? 1 : 0)
                  << " translation_only=" << (motion_shape.translation_only ? 1 : 0)
                  << " dominant_axis=" << motion_shape.dominant_axis
                  << " disable_fast=" << (strict_cfg.disable_industrial_fast ? 1 : 0)
                  << " disable_prep_fallback=" << (strict_cfg.disable_prep_fallback ? 1 : 0)
                  << " disable_online_retime=" << (strict_cfg.disable_online_retime ? 1 : 0)
                  << " gate_recover=" << (enable_gate_recovery ? 1 : 0)
                  << " prep_fallback=" << (enable_prep_fallback ? 1 : 0)
                  << " approach_fallback=" << (enable_approach_fallback ? 1 : 0)
                  << " min_sigma_hard=" << strict_cfg.min_sigma_hard
                  << " max_line_dev_m=" << strict_cfg.max_line_dev_m
                  << " max_end_pos_err_m=" << strict_cfg.max_end_pos_err_m
                  << " max_end_offaxis_m=" << strict_cfg.max_end_offaxis_m
                  << "\n" << std::flush;
    }

    const bool enable_fast_path =
        GetEnvBoolOrDefault("ROBOT_MOVEL_ENABLE_FAST_PATH", false);
    if (enable_fast_path &&
        pos_dist >= 0.25 &&
        pos_dist < 0.5 &&
        !(strict_line_active && strict_cfg.disable_industrial_fast)) {
        CartesianMotionPlanResult fast_out;
        std::string fast_error;
        if (diag_log) {
            std::cout << "[MoveLDiag][System] industrial_fast attempt pos_dist=" << pos_dist
                      << " rot_dist=" << rot_dist << "\n" << std::flush;
        }
        if (PlanCartesianMotionIndustrialFast(q_start_model, target_tcp, &fast_out, &fast_error)) {
            *out = std::move(fast_out);
            if (diag_log) {
                std::cout << "[MoveLDiag][System] industrial_fast ok reason="
                          << out->reason << "\n" << std::flush;
            }
            return true;
        }
        if (diag_log) {
            std::cout << "[MoveLDiag][System] industrial_fast fail reason="
                      << fast_error << "\n" << std::flush;
        }
    }

    const auto t_primary_begin = std::chrono::steady_clock::now();
    const bool primary_ok = motion_planner_.Plan(request, out, error);
    bool primary_failed = !primary_ok;
    const double primary_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_primary_begin).count();
    if (diag_log) {
        std::cout << "[MoveLDiag][System] primary_plan returned ok=" << (primary_ok ? 1 : 0)
                  << " elapsed_ms=" << primary_ms
                  << " reason=" << (out->reason.empty() ? (error ? *error : std::string()) : out->reason)
                  << "\n" << std::flush;
    }
    if (primary_ok) {
        if (allow_online_retime) {
            ApplyOnlineMoveLStabilityPolicy(time_parameterizer_,
                                            out->combined_joint_path,
                                            request.time_cfg,
                                            out->line_result.report.min_sigma_full,
                                            out);
        }
        std::string traj_quality_error;
        if (PassMoveLTimeResultQualityGate(mapper_,
                                           time_parameterizer_,
                                           fk_,
                                           out->time_result,
                                           q_start_model,
                                           start_tcp,
                                           target_tcp,
                                           request.tcp_v_lin_limit_m_s,
                                           &traj_quality_error)) {
            std::string strict_reason;
            if (PassMoveLStrictLineSemanticsAudit(strict_cfg,
                                                  motion_shape,
                                                  fk_,
                                                  *out,
                                                  q_start_model,
                                                  start_tcp,
                                                  target_tcp,
                                                  &strict_reason)) {
                if (diag_log) {
                    std::cout << "[MoveLDiag][System] primary_plan ok reason="
                              << out->reason << "\n" << std::flush;
                }
                return true;
            }
            if (strict_line_active) {
                traj_quality_error = strict_reason.empty() ? "strict_line_audit_failed" : strict_reason;
                if (strict_log) {
                    std::cout << "[MoveLDiag][Strict] primary_plan rejected reason="
                              << traj_quality_error << "\n" << std::flush;
                }
            }
        }
        if (enable_gate_recovery && IsRecoverableMoveLTrajectoryGateReason(traj_quality_error)) {
            std::string recover_detail;
            if (TryRecoverMoveLTrajectoryGate(time_parameterizer_,
                                              mapper_,
                                              fk_,
                                              out->combined_joint_path,
                                              request.time_cfg,
                                              q_start_model,
                                              start_tcp,
                                              target_tcp,
                                              request.tcp_v_lin_limit_m_s,
                                              &out->time_result,
                                              &recover_detail,
                                              diag_log)) {
                if (diag_log) {
                    std::cout << "[MoveLDiag][System] primary_plan recovered by gate_recover detail="
                              << recover_detail << "\n" << std::flush;
                }
                std::string strict_reason;
                if (PassMoveLStrictLineSemanticsAudit(strict_cfg,
                                                      motion_shape,
                                                      fk_,
                                                      *out,
                                                      q_start_model,
                                                      start_tcp,
                                                      target_tcp,
                                                      &strict_reason)) {
                return true;
                }
                traj_quality_error = strict_reason.empty() ? "strict_line_audit_failed" : strict_reason;
                if (strict_line_active && strict_log) {
                    std::cout << "[MoveLDiag][Strict] recovered_plan rejected reason="
                              << traj_quality_error << "\n" << std::flush;
                }
            }
            if (!recover_detail.empty()) {
                traj_quality_error += " | " + recover_detail;
            }
        }
        if (traj_quality_error.find("speed_cap_exceeded") != std::string::npos &&
            GetEnvBoolOrDefault("ROBOT_MOVEL_SPEEDCAP_RETIME_RECOVERY_ENABLE", true)) {
            MoveLTcpSpeedGateMetrics speed_metrics;
            std::string speed_reason;
            const bool speed_ok = PassMoveLTcpSpeedGate(time_parameterizer_,
                                                        fk_,
                                                        out->time_result,
                                                        request.tcp_v_lin_limit_m_s,
                                                        false,
                                                        &speed_metrics,
                                                        &speed_reason);
            const double cap_scale = ClampScalar(
                GetEnvDoubleOrDefault("ROBOT_MOVEL_TCP_SPEED_GATE_SCALE", 1.00), 0.60, 1.00);
            const double gate_cap = request.tcp_v_lin_limit_m_s * cap_scale;
            const double gate_rel_tol = ClampScalar(
                GetEnvDoubleOrDefault("ROBOT_MOVEL_TCP_SPEED_GATE_REL_TOL", 0.015), 0.0, 0.20);
            const double gate_abs_tol_m_s = ClampScalar(
                GetEnvDoubleOrDefault("ROBOT_MOVEL_TCP_SPEED_GATE_ABS_TOL_M_S", 2e-4), 0.0, 0.02);
            const double gate_tol_m_s =
                std::max(gate_abs_tol_m_s, gate_rel_tol * std::max(1e-6, gate_cap));
            const double retime_target_scale = ClampScalar(
                GetEnvDoubleOrDefault("ROBOT_MOVEL_SPEEDCAP_RETIME_TARGET_SCALE", 0.94), 0.80, 1.00);
            const double retime_target_cap = gate_cap * retime_target_scale;
            if (!speed_ok &&
                speed_metrics.valid &&
                std::isfinite(speed_metrics.speed_peak_m_s) &&
                speed_metrics.speed_peak_m_s > gate_cap + gate_tol_m_s) {

                TimeParameterizerConfig trial_cfg = request.time_cfg;
                const auto apply_speed_shrink = [&](double shrink) {
                    const double s = ClampScalar(shrink, 0.20, 0.98);
                    trial_cfg.ruckig_velocity_limit_scale =
                        ClampScalar(trial_cfg.ruckig_velocity_limit_scale * s, 0.01, 1.0);
                    trial_cfg.ruckig_acceleration_limit_scale =
                        ClampScalar(trial_cfg.ruckig_acceleration_limit_scale *
                                        std::max(0.10, s * s),
                                    0.01,
                                    1.0);
                    trial_cfg.ruckig_jerk_limit_scale =
                        ClampScalar(trial_cfg.ruckig_jerk_limit_scale *
                                        std::max(0.05, s * s * s),
                                    0.005,
                                    1.0);
                };
                apply_speed_shrink(0.985 * retime_target_cap / std::max(1e-9, speed_metrics.speed_peak_m_s));

                const int max_retime_iters = std::max(
                    1,
                    GetEnvIntOrDefault("ROBOT_MOVEL_SPEEDCAP_RETIME_MAX_ITERS", 3));
                bool recovered = false;
                std::string final_retime_error;
                for (int retime_iter = 0; retime_iter < max_retime_iters; ++retime_iter) {
                    TimeParameterizationRequest trial_req;
                    trial_req.joint_path = out->combined_joint_path;
                    trial_req.cfg = trial_cfg;
                    TimeParameterizationResult trial_result;
                    std::string time_error;
                    bool have_retry_result =
                        time_parameterizer_.Parameterize(trial_req, &trial_result, &time_error);
                    if (!have_retry_result && trial_cfg.backend == TimeParameterizationBackend::Ruckig &&
                        GetEnvBoolOrDefault("ROBOT_MOVEL_SPEEDCAP_RETIME_SEPTIC_RETRY_ENABLE", true)) {
                        TimeParameterizerConfig septic_cfg = trial_cfg;
                        septic_cfg.backend = TimeParameterizationBackend::Septic;
                        TimeParameterizationRequest septic_req = trial_req;
                        septic_req.cfg = septic_cfg;
                        std::string septic_time_error;
                        if (time_parameterizer_.Parameterize(septic_req, &trial_result, &septic_time_error)) {
                            have_retry_result = true;
                            time_error.clear();
                            if (diag_log) {
                                std::cout << "[MoveLDiag][System] speedcap_retime_septic_retry ok"
                                          << "\n" << std::flush;
                            }
                        } else if (!septic_time_error.empty()) {
                            time_error = time_error.empty() ? septic_time_error
                                                            : (time_error + " | septic_retry: " + septic_time_error);
                        }
                    }

                    if (!have_retry_result) {
                        final_retime_error = time_error;
                        if (diag_log) {
                            std::cout << "[MoveLDiag][System] speedcap_retime_time_fail iter="
                                      << retime_iter << " reason=" << time_error
                                      << "\n" << std::flush;
                        }
                        break;
                    }

                    std::string retry_quality_error;
                    if (PassMoveLTimeResultQualityGate(mapper_,
                                                       time_parameterizer_,
                                                       fk_,
                                                       trial_result,
                                                       q_start_model,
                                                       start_tcp,
                                                       target_tcp,
                                                       request.tcp_v_lin_limit_m_s,
                                                       &retry_quality_error)) {
                        TimeParameterizationResult prev_result = out->time_result;
                        out->time_result = std::move(trial_result);
                        std::string strict_reason;
                        if (PassMoveLStrictLineSemanticsAudit(strict_cfg,
                                                              motion_shape,
                                                              fk_,
                                                              *out,
                                                              q_start_model,
                                                              start_tcp,
                                                              target_tcp,
                                                              &strict_reason)) {
                            if (diag_log) {
                                std::cout << "[MoveLDiag][System] speedcap_retime_recovered"
                                          << " iter=" << retime_iter
                                          << " total_s " << prev_result.report.total_time_s
                                          << "->" << out->time_result.report.total_time_s
                                          << "\n" << std::flush;
                            }
                            recovered = true;
                            break;
                        }
                        out->time_result = std::move(prev_result);
                    }

                    final_retime_error = retry_quality_error;
                    MoveLTcpSpeedGateMetrics retry_speed_metrics;
                    std::string retry_speed_reason;
                    const bool retry_speed_ok = PassMoveLTcpSpeedGate(time_parameterizer_,
                                                                      fk_,
                                                                      trial_result,
                                                                      request.tcp_v_lin_limit_m_s,
                                                                      false,
                                                                      &retry_speed_metrics,
                                                                      &retry_speed_reason);
                    if (diag_log) {
                        std::cout << "[MoveLDiag][System] speedcap_retime_reject iter="
                                  << retime_iter
                                  << " reason=" << retry_quality_error
                                  << " speed_ok=" << (retry_speed_ok ? 1 : 0)
                                  << "\n" << std::flush;
                    }
                    if (retime_iter + 1 >= max_retime_iters ||
                        retry_speed_ok ||
                        !retry_speed_metrics.valid ||
                        !std::isfinite(retry_speed_metrics.speed_peak_m_s) ||
                        retry_speed_metrics.speed_peak_m_s <= retime_target_cap + gate_tol_m_s) {
                        break;
                    }
                    const double extra_ratio =
                        0.985 * retime_target_cap / std::max(1e-9, retry_speed_metrics.speed_peak_m_s);
                    apply_speed_shrink(extra_ratio);
                    if (diag_log) {
                        std::cout << "[MoveLDiag][System] speedcap_retime_iterate"
                                  << " iter=" << (retime_iter + 1)
                                  << " peak=" << retry_speed_metrics.speed_peak_m_s
                                  << " gate_cap=" << gate_cap
                                  << " target_cap=" << retime_target_cap
                                  << " shrink=" << extra_ratio
                                  << "\n" << std::flush;
                    }
                }
                if (recovered) {
                    return true;
                }
                if (diag_log && !final_retime_error.empty()) {
                    std::cout << "[MoveLDiag][System] speedcap_retime_failed reason="
                              << final_retime_error << "\n" << std::flush;
                }
            }
        }
        if (diag_log) {
            std::cout << "[MoveLDiag][System] primary_plan rejected by traj_gate reason="
                      << traj_quality_error << "\n" << std::flush;
        }
        out->reason = "primary_" + traj_quality_error;
        if (error) {
            *error = "primary_" + traj_quality_error;
        }
        primary_failed = true;
    }
    if (diag_log) {
        std::cout << "[MoveLDiag][System] primary_plan fail reason="
                  << (error != nullptr ? *error : out->reason)
                  << "\n" << std::flush;
    }

    const bool translation_dominant_move =
        pos_dist >= 0.02 && rot_dist <= 0.20;
    const bool short_translation_dominant_move =
        pos_dist >= 0.02 && pos_dist <= 0.08 && rot_dist <= 0.12;

    if (translation_dominant_move &&
        !strict_line_active &&
        GetEnvBoolOrDefault("ROBOT_MOVEL_ROBUST_DIRECT_RETRY_ENABLE", true)) {
        const std::string fail_text =
            (error != nullptr && !error->empty()) ? *error : out->reason;
        auto contains_token = [&](const char* token) {
            return !fail_text.empty() && fail_text.find(token) != std::string::npos;
        };
        const bool likely_solver_timeout =
            contains_token("timeout") ||
            contains_token("line search failed") ||
            contains_token("Precondition waypoint is unavailable");
        const bool likely_quality_replan =
            contains_token("traj_gate oscillation") ||
            contains_token("traj_gate joint_guard") ||
            contains_token("traj_gate critical_joint_reverse") ||
            contains_token("traj_gate hard_joint_guard") ||
            contains_token("traj_gate speed_cap_exceeded") ||
            contains_token("traj_gate too_slow") ||
            contains_token("traj_gate low_mean_speed");
        if (!primary_ok || likely_quality_replan) {
            CartesianMotionPlanRequest retry_request = request;
            if (likely_solver_timeout) {
                // Timeout recovery retry: prefer a slightly coarser line discretization
                // over deeper/denser search to improve solve completion rate.
                retry_request.line_cfg.interpolation.max_step_pos_m =
                    std::max(retry_request.line_cfg.interpolation.max_step_pos_m, 0.012);
                retry_request.line_cfg.interpolation.max_step_rot_rad =
                    std::max(retry_request.line_cfg.interpolation.max_step_rot_rad, 0.06);
                retry_request.line_cfg.interpolation.min_segments =
                    std::max(4, std::min(retry_request.line_cfg.interpolation.min_segments, 12));
                retry_request.line_cfg.max_planning_time_ms =
                    std::max(retry_request.line_cfg.max_planning_time_ms, 3400.0);
                retry_request.line_cfg.max_seed_candidates =
                    std::max(retry_request.line_cfg.max_seed_candidates, 12);
                retry_request.line_cfg.max_subdivide_depth =
                    std::max(retry_request.line_cfg.max_subdivide_depth, 6);
                retry_request.line_cfg.ik.max_iters =
                    std::max(retry_request.line_cfg.ik.max_iters, 480);
                retry_request.line_cfg.ik.max_line_search_steps =
                    std::max(retry_request.line_cfg.ik.max_line_search_steps, 14);
            } else {
                // Trajectory-quality recovery retry: densify interpolation and search a
                // cleaner IK path to reduce oscillation/ripple while keeping throughput.
                retry_request.line_cfg.interpolation.max_step_pos_m =
                    std::min(retry_request.line_cfg.interpolation.max_step_pos_m, 0.006);
                retry_request.line_cfg.interpolation.max_step_rot_rad =
                    std::min(retry_request.line_cfg.interpolation.max_step_rot_rad, 0.03);
                retry_request.line_cfg.interpolation.min_segments =
                    std::max(retry_request.line_cfg.interpolation.min_segments, 8);
                retry_request.line_cfg.max_planning_time_ms =
                    std::max(retry_request.line_cfg.max_planning_time_ms, 3600.0);
                retry_request.line_cfg.max_seed_candidates =
                    std::max(retry_request.line_cfg.max_seed_candidates, 16);
                retry_request.line_cfg.max_subdivide_depth =
                    std::max(retry_request.line_cfg.max_subdivide_depth, 6);
                retry_request.line_cfg.ik.max_iters =
                    std::max(retry_request.line_cfg.ik.max_iters, 520);
                retry_request.line_cfg.ik.max_line_search_steps =
                    std::max(retry_request.line_cfg.ik.max_line_search_steps, 16);
            }
            retry_request.line_cfg.ik.allow_soft_success = true;
            retry_request.escape_cfg.allow_fallback_without_escape = true;
            retry_request.escape_cfg.max_candidates =
                std::max(retry_request.escape_cfg.max_candidates, 84);

            CartesianMotionPlanResult retry_out;
            std::string retry_error;
            const auto t_retry_begin = std::chrono::steady_clock::now();
            const bool retry_ok = motion_planner_.Plan(retry_request, &retry_out, &retry_error);
            const double retry_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_retry_begin).count();
            if (diag_log) {
                std::cout << "[MoveLDiag][System] robust_direct_retry ok=" << (retry_ok ? 1 : 0)
                          << " elapsed_ms=" << retry_ms
                          << " reason="
                          << (retry_out.reason.empty() ? retry_error : retry_out.reason)
                          << "\n" << std::flush;
            }
            if (retry_ok) {
                if (allow_online_retime) {
                    ApplyOnlineMoveLStabilityPolicy(time_parameterizer_,
                                                    retry_out.combined_joint_path,
                                                    retry_request.time_cfg,
                                                    retry_out.line_result.report.min_sigma_full,
                                                    &retry_out);
                }
                std::string retry_quality_error;
                if (PassMoveLTimeResultQualityGate(mapper_,
                                                   time_parameterizer_,
                                                   fk_,
                                                   retry_out.time_result,
                                                   q_start_model,
                                                   start_tcp,
                                                   target_tcp,
                                                   retry_request.tcp_v_lin_limit_m_s,
                                                   &retry_quality_error)) {
                    std::string strict_reason;
                    if (PassMoveLStrictLineSemanticsAudit(strict_cfg,
                                                          motion_shape,
                                                          fk_,
                                                          retry_out,
                                                          q_start_model,
                                                          start_tcp,
                                                          target_tcp,
                                                          &strict_reason)) {
                        *out = std::move(retry_out);
                        return true;
                    }
                    retry_quality_error =
                        strict_reason.empty() ? "strict_line_audit_failed" : strict_reason;
                }
                if (enable_gate_recovery && IsRecoverableMoveLTrajectoryGateReason(retry_quality_error)) {
                    std::string recover_detail;
                    if (TryRecoverMoveLTrajectoryGate(time_parameterizer_,
                                                      mapper_,
                                                      fk_,
                                                      retry_out.combined_joint_path,
                                                      retry_request.time_cfg,
                                                      q_start_model,
                                                      start_tcp,
                                                      target_tcp,
                                                      retry_request.tcp_v_lin_limit_m_s,
                                                      &retry_out.time_result,
                                                      &recover_detail,
                                                      diag_log)) {
                        std::string strict_reason;
                        if (PassMoveLStrictLineSemanticsAudit(strict_cfg,
                                                              motion_shape,
                                                              fk_,
                                                              retry_out,
                                                              q_start_model,
                                                              start_tcp,
                                                              target_tcp,
                                                              &strict_reason)) {
                            *out = std::move(retry_out);
                            return true;
                        }
                        retry_quality_error =
                            strict_reason.empty() ? "strict_line_audit_failed" : strict_reason;
                    }
                    if (!recover_detail.empty()) {
                        retry_quality_error += " | " + recover_detail;
                    }
                }
                if (diag_log) {
                    std::cout << "[MoveLDiag][System] robust_direct_retry rejected reason="
                              << retry_quality_error << "\n" << std::flush;
                }
            }
        }
    }

    const bool disable_prep_fallback =
        (!enable_prep_fallback) ||
        GetEnvBoolOrDefault("SIMDIAG_CART_DISABLE_PREP_FALLBACK", false) ||
        (strict_line_active && strict_cfg.disable_prep_fallback);
    const bool disable_approach_fallback =
        (!enable_approach_fallback) ||
        GetEnvBoolOrDefault("SIMDIAG_CART_DISABLE_APPROACH_FALLBACK", false);
    const bool disable_all_fallback =
        disable_prep_fallback && disable_approach_fallback;
    if (primary_failed && disable_all_fallback) {
        if (error) {
            const std::string base = (out->reason.empty() ? "primary_plan_failed" : out->reason);
            *error = base + " | prep_pose_fallback=disabled | approach_fallback=disabled";
        }
        out->ok = false;
        out->fail_code = CartesianMotionPlanFailCode::CartesianFailure;
        if (out->reason.empty()) {
            out->reason = "fallback_disabled";
        }
        return false;
    }

    const bool skip_prep_library_fallback =
        disable_prep_fallback ||
        GetEnvBoolOrDefault("ROBOT_MOVEL_SKIP_PREP_LIBRARY_FALLBACK",
                            false);
    const bool primary_rotation_drift_failure =
        primary_failed &&
        ((out->reason.find("rotation drift") != std::string::npos) ||
         (error != nullptr && error->find("rotation drift") != std::string::npos));
    const bool primary_oscillation_failure =
        primary_failed &&
        ((out->reason.find("oscillatory plan") != std::string::npos) ||
         (out->reason.find("traj_gate oscillation") != std::string::npos) ||
         (error != nullptr &&
          (error->find("oscillatory plan") != std::string::npos ||
           error->find("traj_gate oscillation") != std::string::npos)));

    const auto fallback_begin = std::chrono::steady_clock::now();
    auto fallback_elapsed_ms = [&]() {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - fallback_begin)
            .count();
    };
    double fallback_budget_ms =
        (pos_dist >= 0.5) ? 2800.0 : ((pos_dist >= 0.25) ? 2200.0 : ((pos_dist >= 0.10) ? 1600.0 : 1200.0));
    if (translation_dominant_move) {
        fallback_budget_ms = std::max(fallback_budget_ms, 3200.0);
    }
    if (near_singular_xy_translation) {
        // Keep solve-time bounded while still allowing one robust fallback attempt.
        fallback_budget_ms = std::max(fallback_budget_ms, 1800.0);
    }
    if (short_translation_dominant_move && primary_rotation_drift_failure) {
        fallback_budget_ms = std::max(fallback_budget_ms, 1800.0);
    }
    if (short_translation_dominant_move && primary_oscillation_failure) {
        fallback_budget_ms = std::max(fallback_budget_ms, 3600.0);
    }
    fallback_budget_ms = std::min(fallback_budget_ms, translation_dominant_move ? 4200.0 : 3000.0);

    std::string prep_fallback_error = "prep_pose_fallback_failed";
    std::vector<QHw> prep_library;
    if (!skip_prep_library_fallback) {
        if (!LoadIndustrialPrepPoseLibraryQHw(DefaultIndustrialPrepPoseLibraryPath(), &prep_library, nullptr)) {
            prep_library = MakeIndustrialPrepPoseLibraryQHw();
        }
    } else {
        prep_fallback_error = "prep_pose_library_skipped";
    }
    const auto prep_begin = std::chrono::steady_clock::now();
    double prep_budget_ms =
        (pos_dist >= 1.0) ? 700.0 : ((pos_dist >= 0.5) ? 600.0 : ((pos_dist >= 0.25) ? 500.0 : 350.0));
    std::size_t prep_candidate_cap =
        (pos_dist >= 1.0) ? 4u : ((pos_dist >= 0.5) ? 6u : ((pos_dist >= 0.25) ? 8u : 6u));
    if (translation_dominant_move) {
        prep_budget_ms = std::max(prep_budget_ms, 700.0);
        prep_candidate_cap = std::max<std::size_t>(prep_candidate_cap, 10u);
    }
    if (near_singular_xy_translation) {
        prep_budget_ms = std::max(prep_budget_ms, 900.0);
        prep_candidate_cap = std::max<std::size_t>(prep_candidate_cap, 12u);
    }
    if (short_translation_dominant_move && primary_rotation_drift_failure) {
        prep_budget_ms = std::max(prep_budget_ms, 650.0);
        prep_candidate_cap = std::max<std::size_t>(prep_candidate_cap, 12u);
    }
    if (short_translation_dominant_move && primary_oscillation_failure) {
        prep_budget_ms = std::max(prep_budget_ms, 1200.0);
        prep_candidate_cap = std::max<std::size_t>(prep_candidate_cap, 18u);
    }
    {
        // Budget scales with request complexity instead of fixed constants only.
        const double pos_complexity = ClampScalar(pos_dist / 0.05, 0.0, 4.0);
        const double rot_complexity = ClampScalar(rot_dist / 0.10, 0.0, 2.5);
        double complexity_gain = 1.0 + 0.20 * pos_complexity + 0.25 * rot_complexity;
        if (near_singular_xy_translation) {
            complexity_gain += 0.45;
        }
        if (primary_failed) {
            complexity_gain += 0.20;
        }
        if (primary_rotation_drift_failure || primary_oscillation_failure) {
            complexity_gain += 0.20;
        }

        const double prep_floor_ms = translation_dominant_move ? 700.0 : 450.0;
        const double prep_cap_ms = translation_dominant_move ? 2200.0 : 1600.0;
        prep_budget_ms = ClampScalar(
            std::max(prep_budget_ms, prep_floor_ms) * complexity_gain,
            prep_floor_ms,
            prep_cap_ms);

        const double fallback_ratio =
            near_singular_xy_translation ? 0.70 : (translation_dominant_move ? 0.58 : 0.45);
        prep_budget_ms = std::min(
            prep_budget_ms,
            std::max(prep_floor_ms, fallback_budget_ms * fallback_ratio));
        prep_budget_ms = std::min(
            prep_budget_ms,
            std::max(prep_floor_ms, fallback_budget_ms - 180.0));

        const std::size_t adaptive_cap =
            static_cast<std::size_t>(std::llround(6.0 + 4.0 * pos_complexity + 2.0 * rot_complexity));
        prep_candidate_cap = std::max(prep_candidate_cap, adaptive_cap);
        prep_candidate_cap = std::min<std::size_t>(
            prep_candidate_cap,
            near_singular_xy_translation ? 20u : 16u);
    }
    if (skip_prep_library_fallback) {
        prep_budget_ms = 0.0;
        prep_candidate_cap = 0u;
    }
    if (diag_log) {
        std::cout << "[MoveLDiag][System] prep_library size=" << prep_library.size()
                  << " prep_budget_ms=" << prep_budget_ms
                  << " prep_cap=" << prep_candidate_cap
                  << " prep_skip=" << (skip_prep_library_fallback ? 1 : 0)
                  << " fallback_budget_ms=" << fallback_budget_ms
                  << "\n" << std::flush;
    }

    struct PrepCandidate {
        QModel q_model;
        pinocchio::SE3 tcp;
        double sigma_min_full{0.0};
        double q_margin{0.0};
        double score{std::numeric_limits<double>::infinity()};
    };
    std::vector<PrepCandidate> ranked_prep_candidates;
    ranked_prep_candidates.reserve(prep_library.size());
    for (const QHw& q_prep_hw : prep_library) {
        QModel q_prep_model;
        std::string mapper_error;
        if (!mapper_.TryHwToModel(q_prep_hw, &q_prep_model, &mapper_error)) {
            prep_fallback_error = "prep_mapper_failed reason=" + mapper_error;
            continue;
        }

        pinocchio::SE3 prep_tcp;
        std::string prep_fk_error;
        if (!fk_.ComputeTcpPose(q_prep_model, &prep_tcp, &prep_fk_error)) {
            prep_fallback_error = "prep_fk_failed reason=" + prep_fk_error;
            continue;
        }

        JacobianConditionMetrics prep_cond;
        std::string prep_sigma_error;
        if (!singularity_analyzer_.AnalyzeTcpJacobian(q_prep_model,
                                                      cfg_.line_cfg.ik.rotation_equiv_len,
                                                      &prep_cond,
                                                      &prep_sigma_error)) {
            prep_fallback_error = "prep_sigma_failed reason=" + prep_sigma_error;
            continue;
        }
        double q_margin = 0.0;
        std::string margin_error;
        if (!mapper_.MinMarginToJointLimit(q_prep_model.v, &q_margin, &margin_error)) {
            prep_fallback_error = "prep_margin_failed reason=" + margin_error;
            continue;
        }
        if (q_margin < 0.20) {
            prep_fallback_error = "prep_pose_rejected q_margin=" + std::to_string(q_margin);
            continue;
        }

        PrepCandidate candidate;
        candidate.q_model = q_prep_model;
        candidate.tcp = prep_tcp;
        candidate.sigma_min_full = prep_cond.sigma_min_full;
        candidate.q_margin = q_margin;
        candidate.score = ComputePrepPoseScore(q_start_model.v,
                                               prep_tcp,
                                               target_tcp,
                                               q_prep_model.v,
                                               prep_cond.sigma_min_full,
                                               q_margin);
        ranked_prep_candidates.push_back(std::move(candidate));
    }
    std::sort(ranked_prep_candidates.begin(),
              ranked_prep_candidates.end(),
              [](const PrepCandidate& a, const PrepCandidate& b) {
                  return a.score < b.score;
              });

    struct PrepPlannedCandidate {
        std::size_t prep_idx{0};
        PrepCandidate prep;
        CartesianLinePlanResult line_result;
    };
    std::vector<PrepPlannedCandidate> planned_prep_candidates;
    planned_prep_candidates.reserve(std::min(ranked_prep_candidates.size(), prep_candidate_cap));

    for (std::size_t prep_idx = 0;
         prep_idx < ranked_prep_candidates.size() && prep_idx < prep_candidate_cap;
         ++prep_idx) {
        if (fallback_elapsed_ms() >= fallback_budget_ms) {
            prep_fallback_error = "fallback_budget_timeout_ms=" + std::to_string(fallback_budget_ms);
            break;
        }
        if (prep_budget_ms > 0.0) {
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prep_begin).count();
            if (elapsed_ms >= prep_budget_ms) {
                prep_fallback_error = "prep_budget_timeout_ms=" + std::to_string(prep_budget_ms);
                break;
            }
        }
        if (diag_log && (prep_idx < 5 || prep_idx % 20 == 0)) {
            std::cout << "[MoveLDiag][System] prep_candidate idx=" << prep_idx << "\n" << std::flush;
        }
        const PrepCandidate& prep_candidate = ranked_prep_candidates[prep_idx];

        CartesianLinePlanRequest prep_line_req;
        prep_line_req.q_start_model = prep_candidate.q_model;
        prep_line_req.q_ref_model = prep_candidate.q_model.v;
        prep_line_req.target_tcp = target_tcp;
        prep_line_req.cfg = MakeAdaptiveCartesianLineConfig(cfg_.line_cfg, prep_candidate.tcp, target_tcp);
        prep_line_req.cfg.max_planning_time_ms = std::max(prep_line_req.cfg.max_planning_time_ms, 2600.0);
        const double prep_elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prep_begin).count();
        const double prep_remaining_ms =
            (prep_budget_ms > 0.0) ? std::max(0.0, prep_budget_ms - prep_elapsed_ms)
                                   : std::numeric_limits<double>::infinity();
        const double fallback_remaining_ms = std::max(0.0, fallback_budget_ms - fallback_elapsed_ms());
        const double hard_cap_ms = std::max(0.0, std::min(prep_remaining_ms, fallback_remaining_ms));
        if (std::isfinite(hard_cap_ms) && hard_cap_ms < 80.0) {
            prep_fallback_error = "prep_budget_timeout_ms=" + std::to_string(prep_budget_ms);
            break;
        }
        if (std::isfinite(hard_cap_ms)) {
            const double line_cap_ms = std::max(80.0, 0.92 * hard_cap_ms);
            prep_line_req.cfg.max_planning_time_ms =
                std::min(prep_line_req.cfg.max_planning_time_ms, line_cap_ms);
        }

        CartesianLinePlanResult prep_line_result;
        std::string prep_line_error;
        if (!line_planner_.Plan(prep_line_req, &prep_line_result, &prep_line_error)) {
            prep_fallback_error = "prep_line_failed reason=" +
                                  (prep_line_error.empty() ? prep_line_result.report.reason : prep_line_error);
            if (diag_log) {
                std::cout << "[MoveLDiag][System] prep_line_fail idx=" << prep_idx
                          << " reason=" << prep_fallback_error
                          << " line_budget_ms=" << prep_line_req.cfg.max_planning_time_ms << "\n" << std::flush;
            }
            continue;
        }
        SimplifyCartesianLineResult(fk_, &prep_line_result);

        PrepPlannedCandidate planned;
        planned.prep_idx = prep_idx;
        planned.prep = prep_candidate;
        planned.line_result = std::move(prep_line_result);
        planned_prep_candidates.push_back(std::move(planned));
    }

    if (diag_log) {
        std::cout << "[MoveLDiag][System] prep_planned_count=" << planned_prep_candidates.size()
                  << "\n" << std::flush;
    }

    if (!planned_prep_candidates.empty()) {
        std::size_t prep_time_trial_cap = translation_dominant_move ? 4u : 2u;
        if (short_translation_dominant_move && primary_oscillation_failure) {
            prep_time_trial_cap = std::max<std::size_t>(prep_time_trial_cap, 6u);
        }
        const std::size_t prep_time_trials =
            std::min<std::size_t>(prep_time_trial_cap, planned_prep_candidates.size());
        for (std::size_t prep_trial_idx = 0; prep_trial_idx < prep_time_trials; ++prep_trial_idx) {
            if (fallback_elapsed_ms() >= fallback_budget_ms) {
                prep_fallback_error = "fallback_budget_timeout_ms=" + std::to_string(fallback_budget_ms);
                break;
            }
            if (prep_budget_ms > 0.0) {
                const double elapsed_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prep_begin).count();
                if (elapsed_ms >= prep_budget_ms) {
                    prep_fallback_error = "prep_budget_timeout_ms=" + std::to_string(prep_budget_ms);
                    break;
                }
            }
            const PrepPlannedCandidate& prep_trial = planned_prep_candidates[prep_trial_idx];
            if (diag_log) {
                std::cout << "[MoveLDiag][System] prep_trial idx=" << prep_trial_idx
                          << " source_idx=" << prep_trial.prep_idx
                          << " score=" << prep_trial.prep.score << "\n" << std::flush;
            }

        JointPath combined_path;
        combined_path.q_knots.push_back(q_start_model);
            combined_path.q_knots.push_back(prep_trial.prep.q_model);
            if (!prep_trial.line_result.joint_path.q_knots.empty()) {
            const Eigen::VectorXd delta_q =
                    combined_path.q_knots.back().v - prep_trial.line_result.joint_path.q_knots.front().v;
            const std::size_t start_idx = (delta_q.norm() <= 1e-12) ? 1u : 0u;
                for (std::size_t i = start_idx; i < prep_trial.line_result.joint_path.q_knots.size(); ++i) {
                    combined_path.q_knots.push_back(prep_trial.line_result.joint_path.q_knots[i]);
                }
            }

        ConditionCartesianCombinedPath(mapper_, &combined_path);

        TimeParameterizationRequest time_req;
        time_req.joint_path = combined_path;
        time_req.cfg = MakeCartesianSmoothTimeConfig(cfg_.time_cfg);
        ApplyTcpSpeedCapAtConfig(diff_kin_,
                                 mapper_,
                                 q_start_model,
                                 target_tcp.translation() - start_tcp.translation(),
                                 request.tcp_v_lin_limit_m_s,
                                 &time_req.cfg,
                                 diag_log,
                                 "prep_library");
        time_req.cfg.translation_dominant_terminal_shaping = EnableTerminalShapingByDefault();

        TimeParameterizationResult time_result;
        std::string time_error;
        if (time_parameterizer_.Parameterize(time_req, &time_result, &time_error)) {
            std::string quality_error;
                if (!PassMoveLFallbackQualityGate(prep_trial.line_result,
                                                  prep_trial.prep.tcp,
                                              target_tcp,
                                              &quality_error)) {
                    prep_fallback_error = "prep_trial_idx=" + std::to_string(prep_trial_idx) + " prep_" + quality_error;
            } else {
            *out = CartesianMotionPlanResult();
            out->ok = true;
            out->fail_code = CartesianMotionPlanFailCode::None;
            out->reason = "ok_via_prep_pose_library";
                out->line_result = prep_trial.line_result;
            out->combined_joint_path = combined_path;
            out->time_result = time_result;
            if (allow_online_retime) {
                ApplyOnlineMoveLStabilityPolicy(time_parameterizer_,
                                                out->combined_joint_path,
                                                time_req.cfg,
                                                out->line_result.report.min_sigma_full,
                                                out);
            }
            std::string traj_quality_error;
            if (PassMoveLTimeResultQualityGate(mapper_,
                                               time_parameterizer_,
                                               fk_,
                                               out->time_result,
                                               q_start_model,
                                               start_tcp,
                                               target_tcp,
                                               request.tcp_v_lin_limit_m_s,
                                               &traj_quality_error)) {
                std::string strict_reason;
                if (PassMoveLStrictLineSemanticsAudit(strict_cfg,
                                                      motion_shape,
                                                      fk_,
                                                      *out,
                                                      q_start_model,
                                                      start_tcp,
                                                      target_tcp,
                                                      &strict_reason)) {
                    return true;
                }
                prep_fallback_error = "prep_trial_idx=" + std::to_string(prep_trial_idx) + " " +
                                      (strict_reason.empty() ? std::string("strict_line_audit_failed")
                                                             : strict_reason);
            }
            if (enable_gate_recovery && IsRecoverableMoveLTrajectoryGateReason(traj_quality_error)) {
                std::string recover_detail;
                if (TryRecoverMoveLTrajectoryGate(time_parameterizer_,
                                                  mapper_,
                                                  fk_,
                                                  out->combined_joint_path,
                                                  time_req.cfg,
                                                  q_start_model,
                                                  start_tcp,
                                                  target_tcp,
                                                  request.tcp_v_lin_limit_m_s,
                                                  &out->time_result,
                                                  &recover_detail,
                                                  diag_log)) {
                    std::string strict_reason;
                    if (PassMoveLStrictLineSemanticsAudit(strict_cfg,
                                                          motion_shape,
                                                          fk_,
                                                          *out,
                                                          q_start_model,
                                                          start_tcp,
                                                          target_tcp,
                                                          &strict_reason)) {
                        return true;
                    }
                    prep_fallback_error = "prep_trial_idx=" + std::to_string(prep_trial_idx) + " " +
                                          (strict_reason.empty() ? std::string("strict_line_audit_failed")
                                                                 : strict_reason);
                }
                if (!recover_detail.empty()) {
                    traj_quality_error += " | " + recover_detail;
                }
            }
                prep_fallback_error = "prep_trial_idx=" + std::to_string(prep_trial_idx) + " prep_" + traj_quality_error;
            }
        } else {
            const bool report_reason_usable =
                !time_result.report.reason.empty() && time_result.report.reason != "ok";
            const std::string prep_time_error =
                !time_error.empty()
                    ? time_error
                    : (report_reason_usable ? time_result.report.reason : std::string("unknown"));
                prep_fallback_error = "prep_trial_idx=" + std::to_string(prep_trial_idx) +
                                      " prep_time_parameterization_failed reason=" + prep_time_error;
            }
        }
        if (diag_log && planned_prep_candidates.size() > prep_time_trials) {
            std::cout << "[MoveLDiag][System] prep_trial_truncated attempted=" << prep_time_trials
                      << " planned=" << planned_prep_candidates.size() << "\n" << std::flush;
        }
    }

    const bool allow_fallback_budget_extend =
        GetEnvBoolOrDefault("ROBOT_MOVEL_EXTEND_FALLBACK_BUDGET", false);
    if (allow_fallback_budget_extend) {
        const double approach_budget_floor_ms = translation_dominant_move ? 1200.0 : 700.0;
        const double elapsed_before_approach = fallback_elapsed_ms();
        if (elapsed_before_approach + approach_budget_floor_ms > fallback_budget_ms) {
            const double relaxed_budget = std::min(elapsed_before_approach + approach_budget_floor_ms,
                                                   translation_dominant_move ? 5200.0 : 3400.0);
            if (relaxed_budget > fallback_budget_ms + 1e-6) {
                if (diag_log) {
                    std::cout << "[MoveLDiag][System] extend_fallback_budget old=" << fallback_budget_ms
                              << " new=" << relaxed_budget
                              << " elapsed_before_approach=" << elapsed_before_approach
                              << " floor=" << approach_budget_floor_ms << "\n" << std::flush;
                }
                fallback_budget_ms = relaxed_budget;
            }
        }
    }

    std::string fallback_error = "approach_fallback_disabled";
    if (!disable_approach_fallback) {
        if (!fk_.ComputeTcpPose(q_start_model, &start_tcp, &start_fk_error)) {
            return false;
        }

        std::string approach_error;
        const std::array<double, 6> retreat_candidates{{0.01, 0.02, 0.03, 0.05, 0.08, 0.12}};
        std::vector<IkTaskMode> approach_modes{
            IkTaskMode::Full6D,
            IkTaskMode::HoldOrientation,
        };
        if (GetEnvBoolOrDefault("ROBOT_MOVEL_APPROACH_ALLOW_POSITION_ONLY", false)) {
            approach_modes.push_back(IkTaskMode::PositionOnly);
        }

        fallback_error = "approach_pose_fallback_failed";
        for (double retreat_m : retreat_candidates) {
        if (fallback_elapsed_ms() >= fallback_budget_ms) {
            fallback_error = "fallback_budget_timeout_ms=" + std::to_string(fallback_budget_ms);
            break;
        }
        pinocchio::SE3 approach_tcp;
        if (!BuildApproachPose(start_tcp, target_tcp, retreat_m, &approach_tcp, &approach_error)) {
            fallback_error = approach_error;
            continue;
        }

        Eigen::VectorXd q_seed = request.q_ref_model.size() == dof_ ? request.q_ref_model : q_start_model.v;
        bool solved_approach = false;
        IkResult approach_ik_result;
        std::string approach_ik_error;

        for (IkTaskMode mode : approach_modes) {
            if (fallback_elapsed_ms() >= fallback_budget_ms) {
                fallback_error = "fallback_budget_timeout_ms=" + std::to_string(fallback_budget_ms);
                break;
            }
            IkRequest approach_ik;
            approach_ik.q_seed_model = QModel(q_seed);
            approach_ik.q_ref_model = request.q_ref_model;
            approach_ik.target_tcp = approach_tcp;
            approach_ik.mode = mode;
            approach_ik.cfg = cfg_.line_cfg.ik;
            approach_ik.cfg.allow_soft_success = true;
            approach_ik.cfg.max_iters = std::max(approach_ik.cfg.max_iters, 800);

            if (ik_solver_.Solve(approach_ik, &approach_ik_result, &approach_ik_error) && approach_ik_result.ok) {
                solved_approach = true;
                break;
            }
            fallback_error = "approach_ik_failed retreat=" + std::to_string(retreat_m) +
                             " mode=" + std::to_string(static_cast<int>(mode)) +
                             " reason=" + (approach_ik_result.reason.empty() ? approach_ik_error : approach_ik_result.reason);
        }

        if (!solved_approach) {
            continue;
        }

        CartesianLinePlanRequest final_line_req;
        final_line_req.q_start_model = approach_ik_result.q_solution_model;
        final_line_req.q_ref_model = request.q_ref_model;
        final_line_req.target_tcp = target_tcp;
        CartesianLinePlannerConfig robust_cfg =
            MakeAdaptiveCartesianLineConfig(cfg_.line_cfg, approach_tcp, target_tcp);
        robust_cfg.max_planning_time_ms = std::max(robust_cfg.max_planning_time_ms, 3200.0);
        CartesianLinePlannerConfig fast_cfg =
            MakeAdaptiveIndustrialFastLineConfig(cfg_.line_cfg, approach_tcp, target_tcp);
        const std::array<CartesianLinePlannerConfig, 2> final_cfg_candidates{{robust_cfg, fast_cfg}};

        CartesianLinePlanResult final_line_result;
        std::string final_line_error;
        bool final_line_ok = false;
        for (std::size_t cfg_idx = 0; cfg_idx < final_cfg_candidates.size(); ++cfg_idx) {
            if (fallback_elapsed_ms() >= fallback_budget_ms) {
                fallback_error = "fallback_budget_timeout_ms=" + std::to_string(fallback_budget_ms);
                break;
            }
            final_line_req.cfg = final_cfg_candidates[cfg_idx];
            const double line_budget_remaining_ms = std::max(0.0, fallback_budget_ms - fallback_elapsed_ms());
            if (line_budget_remaining_ms < 80.0) {
                fallback_error = "fallback_budget_timeout_ms=" + std::to_string(fallback_budget_ms);
                break;
            }
            final_line_req.cfg.max_planning_time_ms =
                std::min(final_line_req.cfg.max_planning_time_ms, std::max(80.0, 0.92 * line_budget_remaining_ms));
            if (line_planner_.Plan(final_line_req, &final_line_result, &final_line_error)) {
                final_line_ok = true;
                break;
            }
        }
        if (!final_line_ok) {
            fallback_error = "approach_line_failed retreat=" + std::to_string(retreat_m) +
                             " reason=" + (final_line_error.empty() ? final_line_result.report.reason : final_line_error);
            continue;
        }
        SimplifyCartesianLineResult(fk_, &final_line_result);

        JointPath combined_path;
        combined_path.q_knots.push_back(q_start_model);
        combined_path.q_knots.push_back(approach_ik_result.q_solution_model);
        if (!final_line_result.joint_path.q_knots.empty()) {
            const Eigen::VectorXd delta_q =
                combined_path.q_knots.back().v - final_line_result.joint_path.q_knots.front().v;
            const std::size_t start_idx = (delta_q.norm() <= 1e-12) ? 1u : 0u;
            for (std::size_t i = start_idx; i < final_line_result.joint_path.q_knots.size(); ++i) {
                combined_path.q_knots.push_back(final_line_result.joint_path.q_knots[i]);
            }
        }

        ConditionCartesianCombinedPath(mapper_, &combined_path);

        TimeParameterizationRequest time_req;
        time_req.joint_path = combined_path;
        time_req.cfg = MakeCartesianSmoothTimeConfig(cfg_.time_cfg);
        ApplyTcpSpeedCapAtConfig(diff_kin_,
                                 mapper_,
                                 q_start_model,
                                 target_tcp.translation() - start_tcp.translation(),
                                 request.tcp_v_lin_limit_m_s,
                                 &time_req.cfg,
                                 diag_log,
                                 "approach_pose");

        TimeParameterizationResult time_result;
        std::string time_error;
        bool time_ok = time_parameterizer_.Parameterize(time_req, &time_result, &time_error);
        if (!time_ok &&
            time_req.cfg.backend == TimeParameterizationBackend::Ruckig &&
            GetEnvBoolOrDefault("ROBOT_MOVEL_APPROACH_TIME_SEPTIC_RETRY_ENABLE", true)) {
            TimeParameterizationRequest septic_req = time_req;
            septic_req.cfg.backend = TimeParameterizationBackend::Septic;
            std::string septic_time_error;
            if (time_parameterizer_.Parameterize(septic_req, &time_result, &septic_time_error)) {
                time_ok = true;
                time_error.clear();
            } else if (!septic_time_error.empty()) {
                time_error = time_error.empty() ? septic_time_error
                                                : (time_error + " | septic_retry: " + septic_time_error);
            }
        }
        if (!time_ok) {
            const bool report_reason_usable =
                !time_result.report.reason.empty() && time_result.report.reason != "ok";
            const std::string approach_time_error =
                !time_error.empty()
                    ? time_error
                    : (report_reason_usable ? time_result.report.reason : std::string("unknown"));
            fallback_error = "approach_time_parameterization_failed retreat=" + std::to_string(retreat_m) +
                             " reason=" + approach_time_error;
            continue;
        }
        std::string quality_error;
        if (!PassMoveLFallbackQualityGate(final_line_result,
                                          approach_tcp,
                                          target_tcp,
                                          &quality_error)) {
            fallback_error = "approach_" + quality_error;
            continue;
        }

        *out = CartesianMotionPlanResult();
        out->ok = true;
        out->fail_code = CartesianMotionPlanFailCode::None;
        out->reason = "ok_via_approach_pose";
        out->line_result = final_line_result;
        out->combined_joint_path = combined_path;
        out->time_result = time_result;
        if (allow_online_retime) {
            ApplyOnlineMoveLStabilityPolicy(time_parameterizer_,
                                            out->combined_joint_path,
                                            time_req.cfg,
                                            out->line_result.report.min_sigma_full,
                                            out);
        }
        std::string traj_quality_error;
        if (PassMoveLTimeResultQualityGate(mapper_,
                                           time_parameterizer_,
                                           fk_,
                                           out->time_result,
                                           q_start_model,
                                           start_tcp,
                                           target_tcp,
                                           request.tcp_v_lin_limit_m_s,
                                           &traj_quality_error)) {
            std::string strict_reason;
            if (PassMoveLStrictLineSemanticsAudit(strict_cfg,
                                                  motion_shape,
                                                  fk_,
                                                  *out,
                                                  q_start_model,
                                                  start_tcp,
                                                  target_tcp,
                                                  &strict_reason)) {
                return true;
            }
            fallback_error = "approach_" +
                             (strict_reason.empty() ? std::string("strict_line_audit_failed")
                                                    : strict_reason);
            continue;
        }
        if (enable_gate_recovery && IsRecoverableMoveLTrajectoryGateReason(traj_quality_error)) {
            std::string recover_detail;
            if (TryRecoverMoveLTrajectoryGate(time_parameterizer_,
                                              mapper_,
                                              fk_,
                                              out->combined_joint_path,
                                              time_req.cfg,
                                              q_start_model,
                                              start_tcp,
                                              target_tcp,
                                              request.tcp_v_lin_limit_m_s,
                                              &out->time_result,
                                              &recover_detail,
                                              diag_log)) {
                std::string strict_reason;
                if (PassMoveLStrictLineSemanticsAudit(strict_cfg,
                                                      motion_shape,
                                                      fk_,
                                                      *out,
                                                      q_start_model,
                                                      start_tcp,
                                                      target_tcp,
                                                      &strict_reason)) {
                    return true;
                }
                fallback_error = "approach_" +
                                 (strict_reason.empty() ? std::string("strict_line_audit_failed")
                                                        : strict_reason);
                continue;
            }
            if (!recover_detail.empty()) {
                traj_quality_error += " | " + recover_detail;
            }
        }
            fallback_error = "approach_" + traj_quality_error;
        }
    } else if (diag_log) {
        std::cout << "[MoveLDiag][System] approach_fallback disabled by config\n"
                  << std::flush;
    }

    if (error) {
        *error += " | prep_pose_fallback=" + prep_fallback_error +
                  " | approach_fallback=" + fallback_error;
    }
    return false;
}

bool RobotControlSystem::PlanCartesianMotionFromHw(const QHw& q_start_hw,
                                                   const pinocchio::SE3& target_tcp,
                                                   CartesianMotionPlanResult* out,
                                                   std::string* error) const {
    QModel q_start_model;
    std::string mapper_error;
    if (!mapper_.TryHwToModel(q_start_hw, &q_start_model, &mapper_error)) {
        if (error) {
            *error = mapper_error;
        }
        return false;
    }
    return PlanCartesianMotion(q_start_model, Eigen::VectorXd(), target_tcp, out, error);
}

bool RobotControlSystem::PlanCartesianMotionFromHw(const QHw& q_start_hw,
                                                   const QHw& q_ref_hw,
                                                   const pinocchio::SE3& target_tcp,
                                                   CartesianMotionPlanResult* out,
                                                   std::string* error) const {
    QModel q_start_model;
    std::string mapper_error;
    if (!mapper_.TryHwToModel(q_start_hw, &q_start_model, &mapper_error)) {
        if (error) {
            *error = mapper_error;
        }
        return false;
    }
    QModel q_ref_model;
    if (!mapper_.TryHwToModel(q_ref_hw, &q_ref_model, &mapper_error)) {
        if (error) {
            *error = mapper_error;
        }
        return false;
    }
    return PlanCartesianMotion(q_start_model, q_ref_model.v, target_tcp, out, error);
}

bool RobotControlSystem::PlanCartesianMotionPose6FromHw(const QHw& q_start_hw,
                                                        const Eigen::VectorXd& target_pose6,
                                                        CartesianMotionPlanResult* out,
                                                        std::string* error) const {
    pinocchio::SE3 target_tcp;
    std::string pose_error;
    if (!pose_converter_.PoseVecToSE3(target_pose6, &target_tcp, &pose_error)) {
        if (error) {
            *error = pose_error;
        }
        return false;
    }
    return PlanCartesianMotionFromHw(q_start_hw, target_tcp, out, error);
}

bool RobotControlSystem::PlanCartesianMotionPose6FromHw(const QHw& q_start_hw,
                                                        const QHw& q_ref_hw,
                                                        const Eigen::VectorXd& target_pose6,
                                                        CartesianMotionPlanResult* out,
                                                        std::string* error) const {
    pinocchio::SE3 target_tcp;
    std::string pose_error;
    if (!pose_converter_.PoseVecToSE3(target_pose6, &target_tcp, &pose_error)) {
        if (error) {
            *error = pose_error;
        }
        return false;
    }
    return PlanCartesianMotionFromHw(q_start_hw, q_ref_hw, target_tcp, out, error);
}

bool RobotControlSystem::PlanCartesianMotionIndustrialFast(const QModel& q_start_model,
                                                           const pinocchio::SE3& target_tcp,
                                                           CartesianMotionPlanResult* out,
                                                           std::string* error) const {
    if (out == nullptr) {
        if (error) *error = "PlanCartesianMotionIndustrialFast output pointer is null.";
        return false;
    }
    *out = CartesianMotionPlanResult();
    if (!ValidateInitialized(error)) {
        return false;
    }

    pinocchio::SE3 start_tcp = pinocchio::SE3::Identity();
    std::string start_fk_error;
    if (!fk_.ComputeTcpPose(q_start_model, &start_tcp, &start_fk_error)) {
        if (error) *error = start_fk_error;
        return false;
    }
    const double pos_dist = (target_tcp.translation() - start_tcp.translation()).norm();
    const double rot_dist = pinocchio::log6(start_tcp.inverse() * target_tcp).angular().norm();
    const bool diag_log = std::getenv("SIMDIAG_MOVEL_DIAG_LOG") != nullptr;
    const MoveLLineSemanticsRuntimeConfig strict_cfg =
        BuildMoveLLineSemanticsRuntimeConfig(cfg_);
    const MoveLMotionShapeInfo motion_shape =
        ClassifyMoveLMotionShape(start_tcp, target_tcp, strict_cfg);
    const bool strict_line_active =
        strict_cfg.enable &&
        (!strict_cfg.apply_to_translation_dominant_only || motion_shape.translation_dominant);
    const bool strict_log = strict_cfg.log || diag_log;
    bool allow_online_retime =
        !(strict_line_active && strict_cfg.disable_online_retime);
    const bool enable_gate_recovery =
        allow_online_retime && EnableMoveLGateRecovery();
    const bool enable_prep_fallback = EnableMoveLPrepFallback();
    const bool near_singular_xy_translation =
        IsNearSingularXYTranslationRequest(strict_line_active,
                                           motion_shape,
                                           q_start_model,
                                           strict_cfg);

    if (strict_line_active && strict_cfg.disable_industrial_fast) {
        if (error) *error = "strict_line industrial_fast_disabled";
        out->ok = false;
        out->fail_code = CartesianMotionPlanFailCode::CartesianFailure;
        out->reason = "strict_line_industrial_fast_disabled";
        if (strict_log) {
            std::cout << "[MoveLDiag][Strict] industrial_fast disabled by policy"
                      << " req_pos_m=" << motion_shape.req_pos_m
                      << " req_rot_rad=" << motion_shape.req_rot_rad << "\n" << std::flush;
        }
        return false;
    }
    if (near_singular_xy_translation &&
        strict_cfg.near_singular_xy_failfast) {
        if (error) *error = "strict_line near_singular_xy_failfast";
        out->ok = false;
        out->fail_code = CartesianMotionPlanFailCode::CartesianFailure;
        out->reason = "strict_line_near_singular_xy_failfast";
        if (strict_log) {
            std::cout << "[MoveLDiag][Strict] industrial_fast reject near_singular_xy_failfast"
                      << " dominant_axis=" << motion_shape.dominant_axis
                      << " |q5|=" << std::abs(q_start_model.v[4])
                      << " threshold=" << strict_cfg.near_singular_q5_abs_rad
                      << " req_pos_m=" << motion_shape.req_pos_m
                      << " req_rot_rad=" << motion_shape.req_rot_rad
                      << "\n" << std::flush;
        }
        return false;
    }
    if (near_singular_xy_translation && !strict_cfg.near_singular_xy_failfast) {
        allow_online_retime = true;
    }

    const auto t0 = std::chrono::steady_clock::now();
    long long timeout_ms =
        (pos_dist >= 1.0) ? 2500LL :
        (pos_dist >= 0.5) ? 2500LL :
        1200LL;
    if (near_singular_xy_translation && !strict_cfg.near_singular_xy_failfast) {
        timeout_ms = std::max<long long>(timeout_ms, 2600LL);
    }
    const auto expired = [&]() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now() - t0)
                   .count() > timeout_ms;
    };

    CartesianLinePlannerConfig fast_line_cfg =
        MakeAdaptiveIndustrialFastLineConfig(cfg_.line_cfg, start_tcp, target_tcp);
    if (near_singular_xy_translation && !strict_cfg.near_singular_xy_failfast) {
        fast_line_cfg.max_planning_time_ms = std::max(fast_line_cfg.max_planning_time_ms, 2800.0);
        fast_line_cfg.max_seed_candidates = std::max(fast_line_cfg.max_seed_candidates, 4);
        fast_line_cfg.max_subdivide_depth = std::max(fast_line_cfg.max_subdivide_depth, 2);
        fast_line_cfg.ik.max_iters = std::max(fast_line_cfg.ik.max_iters, 120);
        fast_line_cfg.ik.max_line_search_steps =
            std::max(fast_line_cfg.ik.max_line_search_steps, 8);
        fast_line_cfg.ik.allow_soft_success = true;
        if (strict_log) {
            std::cout << "[MoveLDiag][Strict] industrial_fast near_singular_xy_degrade"
                      << " dominant_axis=" << motion_shape.dominant_axis
                      << " |q5|=" << std::abs(q_start_model.v[4])
                      << " timeout_ms=" << timeout_ms
                      << " line_budget_ms=" << fast_line_cfg.max_planning_time_ms
                      << " max_seeds=" << fast_line_cfg.max_seed_candidates
                      << "\n" << std::flush;
        }
    }
    if (diag_log) {
        std::cout << "[MoveLDiag][Fast] begin pos_dist=" << pos_dist
                  << " timeout_ms=" << timeout_ms
                  << " step_pos=" << fast_line_cfg.interpolation.max_step_pos_m
                  << " step_rot=" << fast_line_cfg.interpolation.max_step_rot_rad
                  << " max_seeds=" << fast_line_cfg.max_seed_candidates
                  << " max_depth=" << fast_line_cfg.max_subdivide_depth
                  << " line_budget_ms=" << fast_line_cfg.max_planning_time_ms
                  << "\n" << std::flush;
    }

    JacobianConditionMetrics start_cond;
    std::string sigma_error;
    bool start_cond_ok = singularity_analyzer_.AnalyzeTcpJacobian(q_start_model,
                                                                  fast_line_cfg.ik.rotation_equiv_len,
                                                                  &start_cond,
                                                                  &sigma_error);
    if (start_cond_ok &&
        (start_cond.sigma_min_full < std::max(cfg_.line_cfg.ik.sigma_thr, 6e-2) ||
         start_cond.sigma_min_pos < std::max(cfg_.line_cfg.ik.sigma_thr, 6e-2))) {
        timeout_ms = std::max<long long>(timeout_ms, 1800LL);
    }
    const bool start_good = start_cond_ok &&
                            start_cond.sigma_min_full >= cfg_.escape_cfg.sigma_full_trigger &&
                            start_cond.sigma_min_pos >= cfg_.escape_cfg.sigma_pos_trigger;

    if (start_good && !expired()) {
        CartesianLinePlanRequest direct_req;
        direct_req.q_start_model = q_start_model;
        direct_req.q_ref_model = q_start_model.v;
        direct_req.target_tcp = target_tcp;
        direct_req.cfg = fast_line_cfg;

        std::string line_error;
        if (diag_log) {
            std::cout << "[MoveLDiag][Fast] direct begin\n" << std::flush;
        }
        if (line_planner_.Plan(direct_req, &out->line_result, &line_error)) {
            if (diag_log) {
                std::cout << "[MoveLDiag][Fast] direct line ok knots="
                          << out->line_result.joint_path.q_knots.size()
                          << " ref_wp=" << out->line_result.report.num_reference_waypoints
                          << " solved_wp=" << out->line_result.report.num_solved_waypoints
                          << " seeds=" << out->line_result.report.num_seed_candidates_generated
                          << " ik_calls=" << out->line_result.report.num_ik_calls
                          << "\n" << std::flush;
            }
            SimplifyCartesianLineResult(fk_, &out->line_result);
            out->combined_joint_path = out->line_result.joint_path;
            ConditionCartesianCombinedPath(mapper_, &out->combined_joint_path);
            TimeParameterizationRequest time_req;
            time_req.joint_path = out->combined_joint_path;
            time_req.cfg = MakeCartesianSmoothTimeConfig(cfg_.time_cfg);
            ApplyTcpSpeedCapAtConfig(diff_kin_,
                                     mapper_,
                                     q_start_model,
                                     target_tcp.translation() - start_tcp.translation(),
                                     cfg_.tcp_v_lin_limit_m_s,
                                     &time_req.cfg,
                                     diag_log,
                                     "fast_direct");
            time_req.cfg.translation_dominant_terminal_shaping = EnableTerminalShapingByDefault();
            if (time_parameterizer_.Parameterize(time_req, &out->time_result, &line_error)) {
                std::string quality_error;
                if (!PassMoveLFallbackQualityGate(out->line_result, start_tcp, target_tcp, &quality_error)) {
                    line_error = "fast_direct_" + quality_error;
                } else {
                out->ok = true;
                out->reason = "ok_fast_direct";
                if (allow_online_retime) {
                    ApplyOnlineMoveLStabilityPolicy(time_parameterizer_,
                                                    out->combined_joint_path,
                                                    time_req.cfg,
                                                    out->line_result.report.min_sigma_full,
                                                    out);
                }
                std::string traj_quality_error;
                if (PassMoveLTimeResultQualityGate(mapper_,
                                                   time_parameterizer_,
                                                   fk_,
                                                   out->time_result,
                                                   q_start_model,
                                                   start_tcp,
                                                   target_tcp,
                                                   cfg_.tcp_v_lin_limit_m_s,
                                                   &traj_quality_error)) {
                    std::string strict_reason;
                    if (PassMoveLStrictLineSemanticsAudit(strict_cfg,
                                                          motion_shape,
                                                          fk_,
                                                          *out,
                                                          q_start_model,
                                                          start_tcp,
                                                          target_tcp,
                                                          &strict_reason)) {
                        return true;
                    }
                    line_error = "fast_direct_" +
                                 (strict_reason.empty() ? std::string("strict_line_audit_failed")
                                                        : strict_reason);
                }
                if (enable_gate_recovery && IsRecoverableMoveLTrajectoryGateReason(traj_quality_error)) {
                    std::string recover_detail;
                    if (TryRecoverMoveLTrajectoryGate(time_parameterizer_,
                                                      mapper_,
                                                      fk_,
                                                      out->combined_joint_path,
                                                      time_req.cfg,
                                                      q_start_model,
                                                      start_tcp,
                                                      target_tcp,
                                                      cfg_.tcp_v_lin_limit_m_s,
                                                      &out->time_result,
                                                      &recover_detail,
                                                      diag_log)) {
                        std::string strict_reason;
                        if (PassMoveLStrictLineSemanticsAudit(strict_cfg,
                                                              motion_shape,
                                                              fk_,
                                                              *out,
                                                              q_start_model,
                                                              start_tcp,
                                                              target_tcp,
                                                              &strict_reason)) {
                            return true;
                        }
                        line_error = "fast_direct_" +
                                     (strict_reason.empty() ? std::string("strict_line_audit_failed")
                                                            : strict_reason);
                    }
                    if (!recover_detail.empty()) {
                        traj_quality_error += " | " + recover_detail;
                    }
                }
                line_error = "fast_direct_" + traj_quality_error;
                }
            }
            if (diag_log) {
                std::cout << "[MoveLDiag][Fast] direct time fail reason="
                          << line_error << "\n" << std::flush;
            }
        } else if (diag_log) {
            std::cout << "[MoveLDiag][Fast] direct line fail reason="
                      << (line_error.empty() ? out->line_result.report.reason : line_error)
                      << "\n" << std::flush;
        }
    }

    if (!enable_prep_fallback ||
        (strict_line_active && strict_cfg.disable_prep_fallback)) {
        if (diag_log || strict_log) {
            std::cout << "[MoveLDiag][Strict] industrial_fast prep fallback disabled"
                      << " strict_disable=" << (strict_line_active && strict_cfg.disable_prep_fallback ? 1 : 0)
                      << " global_disable=" << (!enable_prep_fallback ? 1 : 0)
                      << "\n"
                      << std::flush;
        }
        if (error) *error = "industrial_fast prep_fallback_disabled";
        out->ok = false;
        out->fail_code = CartesianMotionPlanFailCode::CartesianFailure;
        out->reason = "industrial_fast_prep_fallback_disabled";
        return false;
    }

    std::vector<QHw> prep_library;
    if (!LoadIndustrialPrepPoseLibraryQHw(DefaultIndustrialPrepPoseLibraryPath(), &prep_library, nullptr)) {
        prep_library = MakeIndustrialPrepPoseLibraryQHw();
    }
    double best_score = std::numeric_limits<double>::infinity();
    bool found = false;
    QModel best_prep_model;
    pinocchio::SE3 best_prep_tcp = pinocchio::SE3::Identity();
    CartesianLinePlanResult best_line_result;
    std::string fallback_error = "fast_prep_pose_library_failed";

    for (const QHw& q_prep_hw : prep_library) {
        if (expired()) {
            fallback_error = "industrial_fast_timeout_ms=" + std::to_string(timeout_ms);
            break;
        }
        QModel q_prep_model;
        std::string mapper_error;
        if (!mapper_.TryHwToModel(q_prep_hw, &q_prep_model, &mapper_error)) {
            fallback_error = mapper_error;
            continue;
        }
        pinocchio::SE3 prep_tcp;
        std::string prep_fk_error;
        if (!fk_.ComputeTcpPose(q_prep_model, &prep_tcp, &prep_fk_error)) {
            fallback_error = prep_fk_error;
            continue;
        }
        JacobianConditionMetrics prep_cond;
        std::string prep_sigma_error;
        if (!singularity_analyzer_.AnalyzeTcpJacobian(q_prep_model,
                                                      fast_line_cfg.ik.rotation_equiv_len,
                                                      &prep_cond,
                                                      &prep_sigma_error)) {
            fallback_error = prep_sigma_error;
            continue;
        }
        double q_margin = 0.0;
        if (!mapper_.MinMarginToJointLimit(q_prep_model.v, &q_margin, nullptr)) {
            continue;
        }
        if (q_margin < 0.20) {
            continue;
        }
        CartesianLinePlanRequest prep_req;
        prep_req.q_start_model = q_prep_model;
        prep_req.q_ref_model = q_prep_model.v;
        prep_req.target_tcp = target_tcp;
        prep_req.cfg = fast_line_cfg;

        CartesianLinePlanResult line_result;
        std::string line_error;
        if (!line_planner_.Plan(prep_req, &line_result, &line_error)) {
            fallback_error = line_error.empty() ? line_result.report.reason : line_error;
            continue;
        }
        SimplifyCartesianLineResult(fk_, &line_result);
        const double score = ComputePrepPoseScore(q_start_model.v,
                                                  prep_tcp,
                                                  target_tcp,
                                                  q_prep_model.v,
                                                  prep_cond.sigma_min_full,
                                                  q_margin);
        if (!found || score < best_score) {
            found = true;
            best_score = score;
            best_prep_model = q_prep_model;
            best_prep_tcp = prep_tcp;
            best_line_result = line_result;
        }
    }

    if (!found) {
        if (diag_log) {
            std::cout << "[MoveLDiag][Fast] prep fail reason=" << fallback_error << "\n" << std::flush;
        }
        if (error) *error = fallback_error;
        return false;
    }

    out->combined_joint_path.q_knots.push_back(q_start_model);
    out->combined_joint_path.q_knots.push_back(best_prep_model);
    if (!best_line_result.joint_path.q_knots.empty()) {
        const Eigen::VectorXd delta_q =
            out->combined_joint_path.q_knots.back().v - best_line_result.joint_path.q_knots.front().v;
        const std::size_t start_idx = (delta_q.norm() <= 1e-12) ? 1u : 0u;
        for (std::size_t i = start_idx; i < best_line_result.joint_path.q_knots.size(); ++i) {
            out->combined_joint_path.q_knots.push_back(best_line_result.joint_path.q_knots[i]);
        }
    }
    out->line_result = best_line_result;
    ConditionCartesianCombinedPath(mapper_, &out->combined_joint_path);

    TimeParameterizationRequest time_req;
    time_req.joint_path = out->combined_joint_path;
    time_req.cfg = MakeCartesianSmoothTimeConfig(cfg_.time_cfg);
    ApplyTcpSpeedCapAtConfig(diff_kin_,
                             mapper_,
                             q_start_model,
                             target_tcp.translation() - start_tcp.translation(),
                             cfg_.tcp_v_lin_limit_m_s,
                             &time_req.cfg,
                             diag_log,
                             "fast_prep");
    time_req.cfg.translation_dominant_terminal_shaping = EnableTerminalShapingByDefault();
    std::string time_error;
    if (!time_parameterizer_.Parameterize(time_req, &out->time_result, &time_error)) {
        if (diag_log) {
            std::cout << "[MoveLDiag][Fast] prep time fail reason=" << time_error << "\n" << std::flush;
        }
        if (error) *error = time_error;
        return false;
    }
    std::string prep_quality_error;
    if (!PassMoveLFallbackQualityGate(out->line_result, best_prep_tcp, target_tcp, &prep_quality_error)) {
        if (error) *error = "fast_prep_" + prep_quality_error;
        return false;
    }
    if (allow_online_retime) {
        ApplyOnlineMoveLStabilityPolicy(time_parameterizer_,
                                        out->combined_joint_path,
                                        time_req.cfg,
                                        out->line_result.report.min_sigma_full,
                                        out);
    }
    std::string traj_quality_error;
    if (!PassMoveLTimeResultQualityGate(mapper_,
                                        time_parameterizer_,
                                        fk_,
                                        out->time_result,
                                        q_start_model,
                                        start_tcp,
                                        target_tcp,
                                        cfg_.tcp_v_lin_limit_m_s,
                                        &traj_quality_error)) {
        if (enable_gate_recovery && IsRecoverableMoveLTrajectoryGateReason(traj_quality_error)) {
            std::string recover_detail;
            if (TryRecoverMoveLTrajectoryGate(time_parameterizer_,
                                              mapper_,
                                              fk_,
                                              out->combined_joint_path,
                                              time_req.cfg,
                                              q_start_model,
                                              start_tcp,
                                              target_tcp,
                                              cfg_.tcp_v_lin_limit_m_s,
                                              &out->time_result,
                                              &recover_detail,
                                              diag_log)) {
                out->ok = true;
                out->reason = "ok_fast_prep_pose";
                std::string strict_reason;
                if (PassMoveLStrictLineSemanticsAudit(strict_cfg,
                                                      motion_shape,
                                                      fk_,
                                                      *out,
                                                      q_start_model,
                                                      start_tcp,
                                                      target_tcp,
                                                      &strict_reason)) {
                    return true;
                }
                if (error) {
                    *error = "fast_prep_" +
                             (strict_reason.empty() ? std::string("strict_line_audit_failed")
                                                    : strict_reason);
                }
                return false;
            }
            if (!recover_detail.empty()) {
                traj_quality_error += " | " + recover_detail;
            }
        }
        if (error) *error = "fast_prep_" + traj_quality_error;
        return false;
    }
    if (expired()) {
        if (error) *error = "industrial_fast_timeout_ms=" + std::to_string(timeout_ms);
        return false;
    }
    if (diag_log) {
        std::cout << "[MoveLDiag][Fast] prep ok total_t=" << out->time_result.report.total_time_s
                  << " knots=" << out->combined_joint_path.q_knots.size() << "\n" << std::flush;
    }
    out->ok = true;
    out->reason = "ok_fast_prep_pose";
    std::string strict_reason;
    if (!PassMoveLStrictLineSemanticsAudit(strict_cfg,
                                           motion_shape,
                                           fk_,
                                           *out,
                                           q_start_model,
                                           start_tcp,
                                           target_tcp,
                                           &strict_reason)) {
        if (error) {
            *error = "fast_prep_" +
                     (strict_reason.empty() ? std::string("strict_line_audit_failed")
                                            : strict_reason);
        }
        return false;
    }
    return true;
}

bool RobotControlSystem::PlanCartesianMotionIndustrialFastPose6FromHw(const QHw& q_start_hw,
                                                                      const Eigen::VectorXd& target_pose6,
                                                                      CartesianMotionPlanResult* out,
                                                                      std::string* error) const {
    pinocchio::SE3 target_tcp;
    std::string pose_error;
    if (!pose_converter_.PoseVecToSE3(target_pose6, &target_tcp, &pose_error)) {
        if (error) *error = pose_error;
        return false;
    }
    QModel q_start_model;
    std::string mapper_error;
    if (!mapper_.TryHwToModel(q_start_hw, &q_start_model, &mapper_error)) {
        if (error) *error = mapper_error;
        return false;
    }
    return PlanCartesianMotionIndustrialFast(q_start_model, target_tcp, out, error);
}

bool RobotControlSystem::EnqueueCartesianMotionPlan(const CartesianMotionPlanResult& result,
                                                    const std::string& label,
                                                    MotionQueueEnqueueResult* out,
                                                    std::string* error) {
    if (!ValidateInitialized(error)) {
        return false;
    }
    return runtime_.EnqueueCartesianMotionPlan(result, label, out, error);
}

bool RobotControlSystem::PlanAndEnqueueCartesianMotionFromHw(const QHw& q_start_hw,
                                                             const pinocchio::SE3& target_tcp,
                                                             const std::string& label,
                                                             CartesianMotionPlanResult* plan_out,
                                                             MotionQueueEnqueueResult* enqueue_out,
                                                             std::string* error) {
    if (plan_out == nullptr || enqueue_out == nullptr) {
        if (error) {
            *error = "PlanAndEnqueueCartesianMotionFromHw requires non-null outputs.";
        }
        return false;
    }
    *plan_out = CartesianMotionPlanResult();
    *enqueue_out = MotionQueueEnqueueResult();

    std::string local_error;
    if (!PlanCartesianMotionFromHw(q_start_hw, target_tcp, plan_out, &local_error)) {
        if (error) {
            *error = local_error;
        }
        return false;
    }
    if (!EnqueueCartesianMotionPlan(*plan_out, label, enqueue_out, &local_error)) {
        if (error) {
            *error = local_error;
        }
        return false;
    }
    return true;
}

bool RobotControlSystem::TickRuntime(double dt_s,
                                     MotionExecutorOutput* out,
                                     std::string* error) {
    if (!ValidateInitialized(error)) {
        return false;
    }
    return runtime_.Tick(dt_s, out, error);
}

bool RobotControlSystem::SyncRuntimeToFeedback(const FeedbackSyncRequest& request,
                                               FeedbackSyncResult* out,
                                               std::string* error) {
    if (!ValidateInitialized(error)) {
        return false;
    }
    return runtime_.SyncToFeedback(request, out, error);
}

RobotControlSystemSnapshot RobotControlSystem::GetSnapshot() const {
    RobotControlSystemSnapshot out;
    out.initialized = initialized_;
    if (initialized_) {
        const RobotMotionRuntimeSnapshot runtime_snapshot = runtime_.GetSnapshot();
        out.queue = runtime_snapshot.queue;
        out.executor = runtime_snapshot.executor;
    }
    return out;
}

}  // namespace robot
