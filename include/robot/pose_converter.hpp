#pragma once

#include <Eigen/Dense>
#include <pinocchio/spatial/se3.hpp>

#include <mutex>
#include <string>

#include "cimswxy_math.hpp"

namespace robot {

class PoseConverter {
public:
    explicit PoseConverter(RotationRepresentationType rot_type = RotationRepresentationType::fixed_angle_xyz);

    void SetRotationRepresentation(RotationRepresentationType rot_type);
    RotationRepresentationType rotation_representation() const;

    bool PoseVecToSE3(const Eigen::VectorXd& pose6,
                      pinocchio::SE3* out,
                      std::string* error = nullptr) const;

    pinocchio::SE3 PoseVecToSE3(const Eigen::VectorXd& pose6) const;

    bool SE3ToPoseVec(const pinocchio::SE3& T,
                      Eigen::VectorXd* out,
                      std::string* error = nullptr) const;

    Eigen::VectorXd SE3ToPoseVec(const pinocchio::SE3& T) const;

private:
    static bool ValidatePoseVector(const Eigen::VectorXd& pose6, std::string* error);
    static bool ValidateRotationType(RotationRepresentationType rot_type, std::string* error);

    mutable std::mutex mtx_;
    RotationRepresentationType rot_type_;
};

}  // namespace robot
