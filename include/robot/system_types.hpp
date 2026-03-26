#pragma once

#include <string>

#include "robot/execution_types.hpp"
#include "robot/motion_types.hpp"
#include "robot/planner_types.hpp"
#include "robot/robot_types.hpp"

namespace robot {

struct MoveLLineSemanticsConfig {
    // Global MoveL strict semantics policy (shared by all MoveL callers).
    // Default off: keep the generic MoveL chain simple and avoid implicit
    // strict-gate rejections unless explicitly requested.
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
    // Trajectory (path-shape) precision default: 2 mm for robust baseline.
    double max_line_dev_m{2e-3};
    double max_end_pos_err_m{2e-3};
    double max_end_offaxis_m{2e-3};
    double max_end_rot_err_rad{3e-3};
};

struct RobotControlSystemConfig {
    RotationRepresentationType rotation_representation{RotationRepresentationType::fixed_angle_xyz};
    RobotModelConfig robot_model;
    JointLimits joint_limits;
    Eigen::VectorXd joint_offset_rad;
    Eigen::VectorXd joint_sign;
    double tcp_v_lin_limit_m_s{0.12};
    double tcp_w_ang_limit_rad_s{0.60};
    double tcp_a_lin_limit_m_s2{0.50};
    double tcp_j_lin_limit_m_s3{2.00};

    SingularityEscapePlannerConfig escape_cfg;
    CartesianLinePlannerConfig line_cfg;
    TimeParameterizerConfig time_cfg;
    MotionExecutorConfig executor_cfg;
    MoveLLineSemanticsConfig movel_line_semantics;
};

struct RobotControlSystemSnapshot {
    bool initialized{false};
    MotionQueueSnapshot queue;
    MotionExecutorSnapshot executor;
};

struct EthercatStreamingBridgeConfig {
    bool enable_rt_streaming{true};
    bool enable_command_shaper{false};
    bool enable_csp_ack_gating{false};
    int target_deadband_counts{0};

    double velocity_scale{0.5};
    double accel_scale{0.8};
    double jerk_scale{0.9};

    bool sync_hold_to_feedback_on_configure{true};
    FeedbackSyncMode initial_sync_mode{FeedbackSyncMode::ClearQueueAbortActiveAndAlignHold};
};

struct EthercatBridgeTickResult {
    bool ok{false};
    QHw q_feedback_hw;
    MotionExecutorOutput runtime_output;
    std::string reason;
};

}  // namespace robot
