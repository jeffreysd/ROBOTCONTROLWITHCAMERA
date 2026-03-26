#pragma once

#include <Eigen/Dense>
#include <pinocchio/spatial/se3.hpp>

#include <string>

#include "robot/joint_space_mapper.hpp"
#include "robot/pose_converter.hpp"
#include "robot/robot_model.hpp"
#include "robot/robot_types.hpp"

namespace robot {

class ForwardKinematicsService {
public:
    explicit ForwardKinematicsService(const RobotModel& robot_model);

    bool ComputeTcpPose(const QModel& q_model,
                        pinocchio::SE3* out,
                        std::string* error = nullptr) const;

    pinocchio::SE3 ComputeTcpPose(const QModel& q_model) const;

    bool ComputeTcpPoseFromHw(const QHw& q_hw,
                              const JointSpaceMapper& mapper,
                              pinocchio::SE3* out,
                              std::string* error = nullptr) const;

    bool ComputePoseVectorFromHw(const QHw& q_hw,
                                 const JointSpaceMapper& mapper,
                                 const PoseConverter& converter,
                                 Eigen::VectorXd* pose6,
                                 std::string* error = nullptr) const;

private:
    const RobotModel& robot_model_;
};

}  // namespace robot
