#pragma once

#include <string>

#include <Eigen/Dense>

#include "robot/robot_app_motion_facade.hpp"

namespace robot {

struct Case102PlannerConfig {
    bool disable_fast{false};
    double min_sigma{0.02};
    double min_sigma_hard{0.008};
    double singular_min_sigma_hard{5e-5};
    double singular_min_sigma_soft{0.004};
    double singular_q5_abs_rad{0.10};
    // Use a wider sigma-relax zone to avoid on/off behavior around q5 threshold.
    double singular_q5_sigma_zone_abs_rad{0.14};
    double singular_scale_hint_cap{0.55};
    double singular_plan_budget_s{5.0};
    bool segmented_completion_enable{false};
    int segmented_completion_max_segments{10};
    double segmented_completion_pos_eps_m{5e-4};
    double segmented_trigger_move_m{0.08};
    bool segmented_always_enable{false};
    // Never auto-force segmented fallback unless explicitly enabled by config.
    // This prevents hidden behavior changes near wrist singular zones.
    bool force_segmented_near_singular{false};
    bool require_full_scale{false};
    bool singular_allow_movej_fallback{false};
    bool disable_approach_fallback{false};
    bool relax_osc_guard_nonx{false};
    bool strict_line_mode{false};
    // High-strict protocol gate:
    // - trajectory contour <= 1mm
    // - endpoint position <= 0.2mm
    // - endpoint orientation <= 0.5deg
    // - lookahead must stay enabled in translation-only mode
    bool strict_protocol_enable{false};
    bool strict_require_global_lookahead{true};
    bool strict_disable_segmented{false};
    bool strict_force_disable_segmented{false};
    bool strict_near_singular_xy_failfast{false};
    double strict_near_singular_xy_min_sigma_hard{5e-4};
    double strict_near_singular_xy_min_sigma_soft{0.004};
    double strict_budget_cap_ms{8000.0};
    double plan_budget_ms{3000.0};
    double plan_budget_singular_ms{6000.0};
    double singular_fallback_end_err_limit_m{1.5e-3};
    double singular_fallback_offaxis_limit_m{8e-4};
    double low_sigma_max_v_ratio{0.60};
    double low_sigma_max_a_ratio{0.50};
    double low_sigma_max_j_ratio{0.90};
    double max_v_ratio{0.95};
    double max_a_ratio{0.80};
    double max_j_ratio{0.90};
    double adaptive_max_v_ratio{0.85};
    double adaptive_max_a_ratio{0.70};
    double adaptive_max_j_ratio{0.85};
    double trans_max_v_ratio{0.82};
    double trans_max_a_ratio{0.88};
    double trans_max_j_ratio{0.95};
    double trans_rot_err_hard_limit{0.03};
    double trans_rot_err_relaxed_limit{0.25};
    double trans_rot_err_relax_line_dev_m{5e-5};
    // Allow limited hard-sigma relaxation for approach-pose based MoveL solutions.
    double approach_sigma_hard_relax_ratio{0.75};
    bool knot_vel_enable{true};
    double knot_max_scale_x{0.85};
    double knot_max_scale_nonx{0.85};
    double knot_enable_min_move_m{0.015};
    bool segmented_use_dense{false};
    bool segmented_use_pref_durations{false};
    bool segmented_step_fallback{true};
    double segmented_pref_duration_scale{1.35};
    bool guard_feedback_disable_segmented{true};
    bool guard_feedback_disable_knot_velocity{false};
    int guard_feedback_event_threshold{400};
    double guard_feedback_lead_threshold{0.0100};
    double seq_max_tv_over_net{1.75};
    int seq_max_sign_flips{1};
    double seq_max_v_ratio{0.55};
    double seq_max_a_ratio{0.70};
    double seq_max_j_ratio{0.75};
    // Contour precision baseline: 2 mm (recover robustness first, then tighten).
    double cart_line_dev_limit_m{2e-3};
    double cart_end_offaxis_limit_m{2e-3};
    double cart_end_err_limit_m{2e-3};
    // Shape/smoothness gates for translation-only MoveL.
    double cart_path_ratio_max{1.10};
    double cart_progress_backtrack_limit_m{2e-3};
    int cart_progress_sign_flips_max{2};
    double cart_speed_cv_mid_max{0.45};
    // Relative ripple in steady-speed middle section:
    // (p95 - p05) / mean_speed_mid. 0.005 == 0.5%.
    double cart_speed_ripple_mid_max{0.005};
    double cart_speed_trough_density_mid_max{0.08};
    double cart_jerk_p95_limit_m_s3{65.0};
    // Approximate jerk continuity check (finite-difference jerk jump p95).
    double cart_jerk_jump_p95_limit_m_s3{120.0};
    double cart_offaxis_v_p95_limit_m_s{0.08};
    double cart_offaxis_a_p95_limit_m_s2{5.0};
};

struct Case102PlanRequest {
    Eigen::VectorXd q_current_hw;
    Eigen::VectorXd pose_current;
    Eigen::VectorXd base_delta;
    bool allow_joint_fallback{false};
    bool hmi_stable_policy{false};
    // Current HMI speed scale in [0.1, 1.0]. Used to keep planning acceptance
    // budget coherent with operator speed setting.
    double speed_scale{1.0};
};

struct Case102PlanResult {
    bool enqueue_ok{false};
    bool preplanned_enqueued{false};
    bool has_preplanned_time_result{false};
    bool planning_budget_exhausted{false};
    bool translation_only_request{false};
    std::string selected_path{"none"};
    double selected_scale{0.0};
    double selected_plan_total_s{0.0};
    double planning_budget_ms{0.0};
    double requested_move_m{0.0};
    double min_exec_step_m{0.0};
    double min_scale{1.0};
    Eigen::VectorXd pose_target_req;
    Eigen::VectorXd pose_target_exec;
    Eigen::VectorXd q_goal_hw;
    TimeParameterizationResult preplanned_time_result;
};

class Case102Planner {
public:
    Case102Planner(RobotAppMotionFacade* arm, const Case102PlannerConfig& cfg);
    static const char* Revision();
    static const char* BuildStamp();

    bool PlanAndEnqueue(const Case102PlanRequest& req, Case102PlanResult* out);
    bool PlanOnly(const Case102PlanRequest& req,
                  bool runtime_guard_stressed,
                  Case102PlanResult* out);

private:
    bool PlanReachPriority(const Eigen::VectorXd& q_current,
                           const Eigen::VectorXd& pose_current,
                           const Eigen::VectorXd& p_delta,
                           bool allow_joint_fallback,
                           bool hmi_stable_policy,
                           double speed_scale,
                           bool runtime_guard_stressed,
                           bool enqueue_result,
                           Case102PlanResult* out);

    RobotAppMotionFacade* arm_{nullptr};
    Case102PlannerConfig cfg_{};
    double scale_hint_{1.0};
};

}  // namespace robot
