#pragma once

#include <Eigen/Dense>
#include <cstdint>
#include <string>

#include "robot/robot_app_motion_facade.hpp"

using RobotArm = robot::RobotAppMotionFacade;

namespace SimDiag {

// Global configuration for offline diagnostics.
struct Config {
  bool enable{true};
  bool early_run{true};

  double dt{0.008};
  int max_steps{20000};

  // Optional CSV output path (empty => no CSV)
  std::string csv_path{""};

  // FK regression: MDH FK vs Pinocchio FK (via Manipulator::Where_Is_Tool).
  bool fk_mdh_regress{true};
  int fk_samples{50};
  double fk_perturb_rad{0.5};

  // Default tolerances used by regression / roundtrip checks.
  double tol_pos_m{5e-4};
  double tol_rot_rad{2e-3};

  bool run_golden_selftest{false};
  bool verbose{true};

  // --- Global audit layers (primary validation) ---
  bool ptp_global_audit{false};
  int ptp_global_samples{200};
  bool movej_global_audit{false};
  int movej_global_samples{200};
  bool movel_global_audit{false};
  int movel_global_samples{200};
  int movel_global_trials{12};
  double movel_global_dq_sigma{0.03};
  double movel_global_dq_clip{0.06};
  double movel_global_max_dist_m{0.08};
  double movel_global_max_ang_rad{0.25};

  // --- IK workspace verification (FK -> IK -> FK) ---
  bool ik_workspace{false};
  int ik_ws_walk_steps{4000};
  int ik_ws_random_samples{5000};
  int ik_ws_random_trials{12};
  double ik_ws_step_scale{0.02};
  double ik_ws_tol_pos_m{5e-4};
  double ik_ws_tol_rot_rad{2e-3};

  // --- MoveL workspace sweep (PlanMoveL robustness across reachable workspace) ---
  // If enabled, SimDiag will sample q within qmin_hw/qmax_hw (size==6 required for true global coverage),
  // and for each q generate several local MoveL targets by translating the current TCP pose.
  bool movel_workspace_sweep{false};
  int movel_sweep_samples{2000};
  int movel_sweep_dirs{6};
  double movel_sweep_step_small_m{0.05};
  double movel_sweep_step_large_m{0.20};
  int movel_sweep_max_fails_to_print{20};

  // --- MoveC workspace sweep (secondary validation) ---
  bool movec_workspace_sweep{false};
  int movec_sweep_samples{300};
  int movec_sweep_max_fails_to_print{20};

  // Optional joint limits in HW space for sampling/clamping (size==6).
  Eigen::VectorXd qmin_hw{};
  Eigen::VectorXd qmax_hw{};
};

// One diagnostic case.
struct Case {
  std::string name{"case"};
  Eigen::VectorXd q_start_hw{Eigen::VectorXd::Zero(6)};           // hardware/mechanical angles (rad)
  Eigen::VectorXd q_goal_hw{Eigen::VectorXd()};                   // optional joint-space target for PTP/MoveJ replay
  Eigen::VectorXd q_offset_hw_to_model{Eigen::VectorXd::Zero(6)}; // model angle = hw + offset (rad)
  Eigen::Matrix<double, 6, 1> tool_pose_target;                   // [x y z rx ry rz] (meters + rad)
};

// Entry point used from main.cpp
bool RunOne(RobotArm& arm, const Config& cfg, const Case& cs);

// Utility: converts fixed-angle XYZ (rx,ry,rz) to rotation matrix.
Eigen::Matrix3d RpyXYZToR(const Eigen::Vector3d& rpy);

}  // namespace SimDiag
