#pragma once

#include <Eigen/Dense>
#include <pinocchio/spatial/se3.hpp>

#include <limits>
#include <string>

#include "robot/robot_types.hpp"

namespace robot {

enum class IkTaskMode {
    Full6D,
    PositionOnly,
    HoldOrientation,
};

enum class IkFailCode {
    None,
    InvalidRequest,
    ModelNotLoaded,
    UnsupportedConfigurationSpace,
    JointLimitViolation,
    NumericFailure,
    StepRejected,
    NotConverged,
};

struct KinematicErrorMetrics {
    double pos_err_m{std::numeric_limits<double>::infinity()};
    double rot_err_rad{std::numeric_limits<double>::infinity()};
};

struct JacobianConditionMetrics {
    double sigma_min_full{0.0};
    double sigma_min_pos{0.0};
    Eigen::VectorXd vmin_full;
    int wrist_singularity_joint_index{-1};
};

struct DifferentialKinematicsState {
    pinocchio::SE3 T_current{pinocchio::SE3::Identity()};
    pinocchio::SE3 T_error{pinocchio::SE3::Identity()};
    Eigen::Matrix<double, 6, 1> error_local{Eigen::Matrix<double, 6, 1>::Zero()};
    Eigen::MatrixXd J_tcp_local;
    Eigen::MatrixXd J_task_local;
    KinematicErrorMetrics metrics;
};

struct IkConfig {
    int max_iters{400};
    double eps_pos{5e-4};
    double eps_rot{2e-3};
    double eps_pos_soft{5e-4};
    double eps_rot_soft{2e-3};

    double gain{0.6};
    double lambda_min{1e-6};
    double lambda_max{5e-2};
    double sigma_thr{2e-2};
    double svd_tol{1e-10};

    double rotation_equiv_len{1e-1};
    double w_rot{0.35};
    double w_rot_hold_min{0.80};

    double max_step_norm{0.25};
    double nullspace_ref_gain{0.02};
    double nullspace_limit_gain{0.10};
    double nullspace_max_step{0.02};
    double joint_limit_avoidance_band{0.60};

    bool enable_line_search{true};
    int max_line_search_steps{8};
    double line_search_shrink{0.5};
    double min_alpha{1.0 / 128.0};
    double min_cost_improve{1e-12};

    bool enforce_joint_limits{true};
    bool allow_soft_success{false};
    // Numeric fallback is robust but expensive; keep it configurable so
    // real-time planners can disable or cap it under tight solve budgets.
    bool enable_numeric_fallback{true};
    int numeric_fallback_max_iters{120};
};

struct IkRequest {
    QModel q_seed_model;
    Eigen::VectorXd q_ref_model;
    pinocchio::SE3 target_tcp{pinocchio::SE3::Identity()};
    IkTaskMode mode{IkTaskMode::Full6D};
    IkConfig cfg;
};

struct IkResult {
    bool ok{false};
    QModel q_solution_model;
    QModel q_best_model;
    int iterations{0};
    IkFailCode fail_code{IkFailCode::None};
    std::string reason;

    KinematicErrorMetrics final_metrics;
    KinematicErrorMetrics best_metrics;
    JacobianConditionMetrics final_condition;
    JacobianConditionMetrics best_condition;
};

}  // namespace robot
