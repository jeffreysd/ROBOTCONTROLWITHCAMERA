#pragma once

#include <string>

#include "robot/cartesian_interpolator.hpp"
#include "robot/cartesian_line_planner.hpp"
#include "robot/cartesian_motion_planner.hpp"
#include "robot/differential_kinematics_service.hpp"
#include "robot/fk_service.hpp"
#include "robot/ik_solver.hpp"
#include "robot/joint_space_mapper.hpp"
#include "robot/pose_converter.hpp"
#include "robot/robot_model.hpp"
#include "robot/robot_motion_runtime.hpp"
#include "robot/singularity_analyzer.hpp"
#include "robot/singularity_escape_planner.hpp"
#include "robot/system_types.hpp"
#include "robot/trajectory_time_parameterizer.hpp"

namespace robot {

class RobotControlSystem {
public:
    explicit RobotControlSystem(int dof = 6);

    bool Initialize(const RobotControlSystemConfig& cfg, std::string* error = nullptr);
    bool initialized() const;
    int dof() const;

    const RobotControlSystemConfig& config() const;

    void SetDefaultPlannerConfigs(const SingularityEscapePlannerConfig& escape_cfg,
                                  const CartesianLinePlannerConfig& line_cfg,
                                  const TimeParameterizerConfig& time_cfg);
    void SetCartesianTcpLimits(double v_lin_m_s,
                               double w_ang_rad_s,
                               double a_lin_m_s2,
                               double j_lin_m_s3);
    void SetExecutorConfig(const MotionExecutorConfig& cfg);

    PoseConverter& pose_converter();
    const PoseConverter& pose_converter() const;
    JointSpaceMapper& mapper();
    const JointSpaceMapper& mapper() const;
    RobotModel& robot_model();
    const RobotModel& robot_model() const;
    ForwardKinematicsService& fk();
    const ForwardKinematicsService& fk() const;
    DifferentialKinematicsService& diff_kin();
    const DifferentialKinematicsService& diff_kin() const;
    SingularityAnalyzer& singularity_analyzer();
    const SingularityAnalyzer& singularity_analyzer() const;
    InverseKinematicsSolver& ik_solver();
    const InverseKinematicsSolver& ik_solver() const;
    CartesianInterpolator& interpolator();
    const CartesianInterpolator& interpolator() const;
    CartesianLinePlanner& line_planner();
    const CartesianLinePlanner& line_planner() const;
    SingularityEscapePlanner& escape_planner();
    const SingularityEscapePlanner& escape_planner() const;
    TrajectoryTimeParameterizer& time_parameterizer();
    const TrajectoryTimeParameterizer& time_parameterizer() const;
    CartesianMotionPlanner& motion_planner();
    const CartesianMotionPlanner& motion_planner() const;
    RobotMotionRuntime& runtime();
    const RobotMotionRuntime& runtime() const;

    bool ComputeTcpPoseFromHw(const QHw& q_hw,
                              pinocchio::SE3* out,
                              std::string* error = nullptr) const;
    bool ComputeTcpPoseVectorFromHw(const QHw& q_hw,
                                    Eigen::VectorXd* pose6,
                                    std::string* error = nullptr) const;

    bool PlanCartesianMotion(const QModel& q_start_model,
                             const Eigen::VectorXd& q_ref_model,
                             const pinocchio::SE3& target_tcp,
                             CartesianMotionPlanResult* out,
                             std::string* error = nullptr) const;
    bool PlanCartesianMotionFromHw(const QHw& q_start_hw,
                                   const pinocchio::SE3& target_tcp,
                                   CartesianMotionPlanResult* out,
                                   std::string* error = nullptr) const;
    bool PlanCartesianMotionFromHw(const QHw& q_start_hw,
                                   const QHw& q_ref_hw,
                                   const pinocchio::SE3& target_tcp,
                                   CartesianMotionPlanResult* out,
                                   std::string* error = nullptr) const;
    bool PlanCartesianMotionPose6FromHw(const QHw& q_start_hw,
                                        const Eigen::VectorXd& target_pose6,
                                        CartesianMotionPlanResult* out,
                                        std::string* error = nullptr) const;
    bool PlanCartesianMotionPose6FromHw(const QHw& q_start_hw,
                                        const QHw& q_ref_hw,
                                        const Eigen::VectorXd& target_pose6,
                                        CartesianMotionPlanResult* out,
                                        std::string* error = nullptr) const;
    bool PlanCartesianMotionIndustrialFast(const QModel& q_start_model,
                                           const pinocchio::SE3& target_tcp,
                                           CartesianMotionPlanResult* out,
                                           std::string* error = nullptr) const;
    bool PlanCartesianMotionIndustrialFastPose6FromHw(const QHw& q_start_hw,
                                                      const Eigen::VectorXd& target_pose6,
                                                      CartesianMotionPlanResult* out,
                                                      std::string* error = nullptr) const;

    bool EnqueueCartesianMotionPlan(const CartesianMotionPlanResult& result,
                                    const std::string& label,
                                    MotionQueueEnqueueResult* out,
                                    std::string* error = nullptr);
    bool PlanAndEnqueueCartesianMotionFromHw(const QHw& q_start_hw,
                                             const pinocchio::SE3& target_tcp,
                                             const std::string& label,
                                             CartesianMotionPlanResult* plan_out,
                                             MotionQueueEnqueueResult* enqueue_out,
                                             std::string* error = nullptr);

    bool TickRuntime(double dt_s,
                     MotionExecutorOutput* out,
                     std::string* error = nullptr);
    bool SyncRuntimeToFeedback(const FeedbackSyncRequest& request,
                               FeedbackSyncResult* out,
                               std::string* error = nullptr);

    RobotControlSystemSnapshot GetSnapshot() const;

private:
    bool ValidateInitialized(std::string* error) const;
    bool ValidateConfig(const RobotControlSystemConfig& cfg, std::string* error) const;

    const int dof_;
    bool initialized_{false};
    RobotControlSystemConfig cfg_;

    PoseConverter pose_converter_;
    JointSpaceMapper mapper_;
    RobotModel robot_model_;
    ForwardKinematicsService fk_;
    DifferentialKinematicsService diff_kin_;
    SingularityAnalyzer singularity_analyzer_;
    InverseKinematicsSolver ik_solver_;
    CartesianInterpolator interpolator_;
    CartesianLinePlanner line_planner_;
    SingularityEscapePlanner escape_planner_;
    TrajectoryTimeParameterizer time_parameterizer_;
    CartesianMotionPlanner motion_planner_;
    RobotMotionRuntime runtime_;
};

}  // namespace robot
