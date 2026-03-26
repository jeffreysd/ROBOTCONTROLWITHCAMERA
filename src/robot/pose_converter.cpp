#include "robot/pose_converter.hpp"

#include <stdexcept>

namespace robot {

PoseConverter::PoseConverter(RotationRepresentationType rot_type)
    : rot_type_(rot_type) {}

void PoseConverter::SetRotationRepresentation(RotationRepresentationType rot_type) {
    std::lock_guard<std::mutex> lk(mtx_);
    rot_type_ = rot_type;
}

RotationRepresentationType PoseConverter::rotation_representation() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return rot_type_;
}

bool PoseConverter::ValidatePoseVector(const Eigen::VectorXd& pose6, std::string* error) {
    if (pose6.size() != 6) {
        if (error) {
            *error = "Pose vector size mismatch. expected=6 actual=" + std::to_string(pose6.size());
        }
        return false;
    }
    if (!pose6.allFinite()) {
        if (error) {
            *error = "Pose vector contains non-finite values.";
        }
        return false;
    }
    return true;
}

bool PoseConverter::ValidateRotationType(RotationRepresentationType rot_type, std::string* error) {
    switch (rot_type) {
        case RotationRepresentationType::fixed_angle_xyz:
            return true;
        default:
            if (error) {
                *error = "Unsupported rotation representation type.";
            }
            return false;
    }
}

bool PoseConverter::PoseVecToSE3(const Eigen::VectorXd& pose6,
                                 pinocchio::SE3* out,
                                 std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "PoseVecToSE3 output pointer is null.";
        }
        return false;
    }
    if (!ValidatePoseVector(pose6, error)) {
        return false;
    }

    RotationRepresentationType rot_type;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        rot_type = rot_type_;
    }
    if (!ValidateRotationType(rot_type, error)) {
        return false;
    }

    const Eigen::Matrix4d H = Pose_To_Rotation_Matrix(rot_type, pose6);
    pinocchio::SE3 T = pinocchio::SE3::Identity();
    T.rotation() = H.block<3, 3>(0, 0);
    T.translation() = H.block<3, 1>(0, 3);
    *out = T;
    return true;
}

pinocchio::SE3 PoseConverter::PoseVecToSE3(const Eigen::VectorXd& pose6) const {
    pinocchio::SE3 out = pinocchio::SE3::Identity();
    std::string error;
    if (!PoseVecToSE3(pose6, &out, &error)) {
        throw std::runtime_error(error);
    }
    return out;
}

bool PoseConverter::SE3ToPoseVec(const pinocchio::SE3& T,
                                 Eigen::VectorXd* out,
                                 std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "SE3ToPoseVec output pointer is null.";
        }
        return false;
    }

    RotationRepresentationType rot_type;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        rot_type = rot_type_;
    }
    if (!ValidateRotationType(rot_type, error)) {
        return false;
    }

    Eigen::Matrix4d H = Eigen::Matrix4d::Identity();
    H.block<3, 3>(0, 0) = T.rotation();
    H.block<3, 1>(0, 3) = T.translation();
    *out = Rotation_Matrix_To_Pose(rot_type, H);
    if (!ValidatePoseVector(*out, error)) {
        return false;
    }
    return true;
}

Eigen::VectorXd PoseConverter::SE3ToPoseVec(const pinocchio::SE3& T) const {
    Eigen::VectorXd out;
    std::string error;
    if (!SE3ToPoseVec(T, &out, &error)) {
        throw std::runtime_error(error);
    }
    return out;
}

}  // namespace robot
