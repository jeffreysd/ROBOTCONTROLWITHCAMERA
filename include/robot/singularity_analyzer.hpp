#pragma once

#include <Eigen/Dense>

#include <string>

#include "robot/differential_kinematics_service.hpp"
#include "robot/kinematics_types.hpp"
#include "robot/robot_model.hpp"
#include "robot/robot_types.hpp"

namespace robot {

class SingularityAnalyzer {
public:
    SingularityAnalyzer(const RobotModel& robot_model,
                        const DifferentialKinematicsService& diff_kin);

    bool AnalyzeTcpJacobian(const QModel& q_model,
                            double rotation_equiv_len,
                            JacobianConditionMetrics* out,
                            std::string* error = nullptr) const;

    bool AnalyzeTaskJacobian(const DifferentialKinematicsState& state,
                             double w_rot,
                             double rotation_equiv_len,
                             JacobianConditionMetrics* out,
                             std::string* error = nullptr) const;

    bool InferWristSingularityJointIndex(int* out_joint_index,
                                         std::string* error = nullptr) const;

private:
    static bool FillMetricsFromJacobian(const Eigen::MatrixXd& J_full,
                                        const Eigen::MatrixXd& J_pos,
                                        JacobianConditionMetrics* out,
                                        std::string* error);
    static int InferWristJointIndexFromNames(const pinocchio::Model& model);

    const RobotModel& robot_model_;
    const DifferentialKinematicsService& diff_kin_;
};

}  // namespace robot
