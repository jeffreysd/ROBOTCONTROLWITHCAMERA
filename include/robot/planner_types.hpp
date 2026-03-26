#pragma once

#include <pinocchio/spatial/se3.hpp>

#include <limits>
#include <string>
#include <vector>

#include "robot/kinematics_types.hpp"
#include "robot/robot_types.hpp"

namespace robot {

enum class CartesianLineTaskMode {
    Rigid6D,
    PositionHardFinalPoseClosure,
};

enum class CartesianPlanFailCode {
    None,
    InvalidRequest,
    StartPoseFailure,
    InterpolatorFailure,
    IkFailure,
    PathValidationFailure,
};

struct CartesianInterpolatorConfig {
    double max_step_pos_m{1e-3};
    double max_step_rot_rad{2e-2};
    int min_segments{1};
};

struct CartesianWaypoint {
    double s{0.0};
    pinocchio::SE3 pose{pinocchio::SE3::Identity()};
};

struct CartesianPath {
    std::vector<CartesianWaypoint> waypoints;
    double total_pos_m{0.0};
    double total_rot_rad{0.0};
};

struct JointPath {
    std::vector<QModel> q_knots;
};

struct CartesianLinePlannerConfig {
    CartesianLineTaskMode mode{CartesianLineTaskMode::Rigid6D};
    CartesianInterpolatorConfig interpolation;
    IkConfig ik;

    bool enable_recursive_subdivision{true};
    int max_subdivide_depth{4};
    double max_planning_time_ms{2500.0};

    bool enable_vmin_seed_candidates{true};
    int max_seed_candidates{6};
    double seed_perturbation_rad{0.08};

    bool enforce_path_tolerance{true};
    double path_pos_tolerance_m{2e-3};
    double path_rot_tolerance_rad{2e-2};
};

struct CartesianLinePlanRequest {
    QModel q_start_model;
    Eigen::VectorXd q_ref_model;
    pinocchio::SE3 target_tcp{pinocchio::SE3::Identity()};
    CartesianLinePlannerConfig cfg;
};

struct CartesianLinePlanReport {
    bool ok{false};
    CartesianPlanFailCode fail_code{CartesianPlanFailCode::None};
    std::string reason;

    int num_reference_waypoints{0};
    int num_solved_waypoints{0};
    int num_seed_candidates_generated{0};
    int num_ik_calls{0};
    int num_recursive_calls{0};
    int failed_reference_index{-1};
    int failed_subdivide_depth{-1};
    int max_subdivide_depth_reached{0};

    double path_pos_m{0.0};
    double path_rot_rad{0.0};
    double max_line_dev_m{0.0};
    double max_rot_err_rad{0.0};
    double min_sigma_full{std::numeric_limits<double>::infinity()};
    double min_sigma_pos{std::numeric_limits<double>::infinity()};
    double min_q_margin_rad{std::numeric_limits<double>::infinity()};
};



enum class SingularityEscapeFailCode {
    None,
    InvalidRequest,
    AnalysisFailure,
    CandidateEvaluationFailure,
    NoCandidateAccepted,
};

struct SingularityEscapePlannerConfig {
    bool enable_pre_escape{true};
    double sigma_full_trigger{2e-2};
    double sigma_pos_trigger{2e-2};
    double sigma_full_target{5e-2};
    double min_improvement_abs{1e-3};
    double min_improvement_ratio{1.25};
    double max_position_drift_m{5e-3};
    double max_rotation_drift_rad{5e-2};
    int max_candidates{8};
    double base_step_rad{3e-2};
    double max_step_rad{1.2e-1};
    bool bias_toward_q_ref{true};
    double rotation_equiv_len{1e-1};
    bool allow_fallback_without_escape{true};
};

struct SingularityEscapeRequest {
    QModel q_start_model;
    Eigen::VectorXd q_ref_model;
    SingularityEscapePlannerConfig cfg;
};

struct SingularityEscapeCandidateReport {
    QModel q_candidate_model;
    double step_rad{0.0};
    double sigma_full{0.0};
    double sigma_pos{0.0};
    double pos_drift_m{0.0};
    double rot_drift_rad{0.0};
    double min_q_margin_rad{0.0};
    double score{-std::numeric_limits<double>::infinity()};
};

struct SingularityEscapePlanReport {
    bool ok{false};
    bool escape_applied{false};
    SingularityEscapeFailCode fail_code{SingularityEscapeFailCode::None};
    std::string reason;

    JacobianConditionMetrics start_condition;
    JacobianConditionMetrics escape_condition;
    double start_q_margin_rad{0.0};
    double escape_q_margin_rad{0.0};
    double pos_drift_m{0.0};
    double rot_drift_rad{0.0};
    int num_candidates_considered{0};
    int num_candidates_accepted{0};
};

struct SingularityEscapePlanResult {
    bool ok{false};
    QModel q_escape_model;
    JointPath escape_joint_path;
    SingularityEscapePlanReport report;
};

struct CartesianLinePlanResult {
    bool ok{false};
    CartesianPath reference_path;
    JointPath joint_path;
    CartesianLinePlanReport report;
};

}  // namespace robot
