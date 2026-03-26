#include "robot/fk_service.hpp"

#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>

#include <stdexcept>

namespace robot {

ForwardKinematicsService::ForwardKinematicsService(const RobotModel& robot_model)
    : robot_model_(robot_model) {}

bool ForwardKinematicsService::ComputeTcpPose(const QModel& q_model,
                                              pinocchio::SE3* out,
                                              std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "ComputeTcpPose output pointer is null.";
        }
        return false;
    }
    if (!q_model.allFinite()) {
        if (error) {
            *error = "ComputeTcpPose input joint vector contains non-finite values.";
        }
        return false;
    }

    RobotModelSnapshot snapshot;
    if (!robot_model_.GetSnapshot(&snapshot, error)) {
        return false;
    }

    if (q_model.size() != static_cast<int>(snapshot.model.nq)) {
        if (error) {
            *error = "ComputeTcpPose joint size mismatch. expected=" +
                     std::to_string(snapshot.model.nq) + " actual=" + std::to_string(q_model.size());
        }
        return false;
    }

    pinocchio::Data data(snapshot.model);
    pinocchio::forwardKinematics(snapshot.model, data, q_model.v);
    pinocchio::updateFramePlacements(snapshot.model, data);

    if (snapshot.has_dedicated_tcp_frame) {
        *out = data.oMf[snapshot.tcp_fid];
        return true;
    }

    if (snapshot.tool_fid < 0 || snapshot.tool_fid >= static_cast<pinocchio::FrameIndex>(snapshot.model.frames.size())) {
        if (error) {
            *error = "Tool frame id is invalid in RobotModel snapshot.";
        }
        return false;
    }

    *out = data.oMf[snapshot.tool_fid] * snapshot.tool0_to_tcp;
    return true;
}

pinocchio::SE3 ForwardKinematicsService::ComputeTcpPose(const QModel& q_model) const {
    pinocchio::SE3 out = pinocchio::SE3::Identity();
    std::string error;
    if (!ComputeTcpPose(q_model, &out, &error)) {
        throw std::runtime_error(error);
    }
    return out;
}

bool ForwardKinematicsService::ComputeTcpPoseFromHw(const QHw& q_hw,
                                                    const JointSpaceMapper& mapper,
                                                    pinocchio::SE3* out,
                                                    std::string* error) const {
    QModel q_model;
    if (!mapper.TryHwToModel(q_hw, &q_model, error)) {
        return false;
    }
    return ComputeTcpPose(q_model, out, error);
}

bool ForwardKinematicsService::ComputePoseVectorFromHw(const QHw& q_hw,
                                                       const JointSpaceMapper& mapper,
                                                       const PoseConverter& converter,
                                                       Eigen::VectorXd* pose6,
                                                       std::string* error) const {
    if (pose6 == nullptr) {
        if (error) {
            *error = "ComputePoseVectorFromHw output pointer is null.";
        }
        return false;
    }

    pinocchio::SE3 T = pinocchio::SE3::Identity();
    if (!ComputeTcpPoseFromHw(q_hw, mapper, &T, error)) {
        return false;
    }
    return converter.SE3ToPoseVec(T, pose6, error);
}

}  // namespace robot
