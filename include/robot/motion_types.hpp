#pragma once

#include <string>
#include <vector>

#include <ruckig/trajectory.hpp>

#include "robot/planner_types.hpp"
#include "robot/robot_types.hpp"

namespace robot {

enum class TimeParameterizationFailCode {
    None,
    InvalidRequest,
    EmptyPath,
    LimitUnavailable,
    NumericFailure,
};

enum class TimeParameterizationBackend {
    Quintic,
    Septic,
    Ruckig,
};

enum class RuckigSynchronizationMode {
    Time,
    Phase,
};

struct TimeParameterizerConfig {
    double min_segment_duration_s{0.008};
    double max_segment_duration_s{30.0};
    double segment_safety_scale{1.05};
    TimeParameterizationBackend backend{TimeParameterizationBackend::Ruckig};
    bool ruckig_enable_knot_velocity{false};
    RuckigSynchronizationMode ruckig_synchronization{RuckigSynchronizationMode::Time};
    double ruckig_knot_velocity_max_scale{1.0};
    double ruckig_velocity_limit_scale{1.0};
    double ruckig_acceleration_limit_scale{1.0};
    double ruckig_jerk_limit_scale{1.0};
    bool septic_use_ruckig_duration_seed{false};
    bool translation_dominant_terminal_shaping{false};
    bool allow_backend_recovery{true};
};

struct TimedJointTrajectoryPoint {
    double time_from_start_s{0.0};
    QModel q_model;
    Eigen::VectorXd dq_model;
    Eigen::VectorXd ddq_model;
};

struct TimedJointTrajectory {
    std::vector<TimedJointTrajectoryPoint> points;
    double total_time_s{0.0};
    TimeParameterizationBackend backend{TimeParameterizationBackend::Quintic};
    std::vector<ruckig::Trajectory<0>> ruckig_segments;
};

struct TimeParameterizationRequest {
    JointPath joint_path;
    TimeParameterizerConfig cfg;
    std::vector<double> preferred_segment_durations_s;
};

struct TimeParameterizationReport {
    bool ok{false};
    TimeParameterizationFailCode fail_code{TimeParameterizationFailCode::None};
    std::string reason;

    int num_input_knots{0};
    int num_output_points{0};
    double total_time_s{0.0};
    double min_segment_duration_s{0.0};
    double max_segment_duration_s{0.0};
    double max_v_ratio{0.0};
    double max_a_ratio{0.0};
    double max_j_ratio{0.0};
};

struct TimeParameterizationResult {
    bool ok{false};
    TimedJointTrajectory trajectory;
    TimeParameterizationReport report;
    std::vector<QModel> debug_knot_q_model;
    std::vector<Eigen::VectorXd> debug_knot_dq_model;
    std::vector<Eigen::VectorXd> debug_knot_ddq_model;
    std::vector<double> debug_segment_durations_s;
    double debug_selected_velocity_scale{0.0};
};

enum class CartesianMotionPlanFailCode {
    None,
    EscapeFailure,
    CartesianFailure,
    TimeParameterizationFailure,
};

struct CartesianMotionPlanRequest {
    QModel q_start_model;
    Eigen::VectorXd q_ref_model;
    pinocchio::SE3 target_tcp{pinocchio::SE3::Identity()};
    double tcp_v_lin_limit_m_s{0.0};
    double tcp_a_lin_limit_m_s2{0.0};
    SingularityEscapePlannerConfig escape_cfg;
    CartesianLinePlannerConfig line_cfg;
    TimeParameterizerConfig time_cfg;
};

struct CartesianMotionPlanResult {
    bool ok{false};
    CartesianMotionPlanFailCode fail_code{CartesianMotionPlanFailCode::None};
    std::string reason;

    SingularityEscapePlanResult escape_result;
    CartesianLinePlanResult line_result;
    JointPath combined_joint_path;
    TimeParameterizationResult time_result;
};

}  // namespace robot
