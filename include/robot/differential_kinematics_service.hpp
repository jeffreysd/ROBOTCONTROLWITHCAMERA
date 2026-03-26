#pragma once

#include <Eigen/Dense>
#include <pinocchio/spatial/se3.hpp>

#include <string>

#include "robot/kinematics_types.hpp"
#include "robot/robot_model.hpp"
#include "robot/robot_types.hpp"

namespace robot {

class DifferentialKinematicsService {
public:
    explicit DifferentialKinematicsService(const RobotModel& robot_model);

    bool ComputeTcpPose(const QModel& q_model,
                        pinocchio::SE3* out,
                        std::string* error = nullptr) const;

    bool ComputeTcpJacobianLocal(const QModel& q_model,
                                 Eigen::MatrixXd* J_tcp_local,
                                 std::string* error = nullptr) const;

    bool ComputeTaskStateLocal(const QModel& q_model,
                               const pinocchio::SE3& target_tcp,
                               DifferentialKinematicsState* out,
                               std::string* error = nullptr) const;

private:
    static bool ValidateModelInput(const RobotModelSnapshot& snapshot,
                                   const QModel& q_model,
                                   std::string* error);
    static pinocchio::SE3 GetTcpPoseFromData(const RobotModelSnapshot& snapshot,
                                             const pinocchio::Data& data);
    static bool ComputeTcpJacobianLocalFromData(const RobotModelSnapshot& snapshot,
                                                pinocchio::Data* data,
                                                const Eigen::VectorXd& q_model,
                                                Eigen::MatrixXd* out,
                                                std::string* error);

    const RobotModel& robot_model_;
};

}  // namespace robot
