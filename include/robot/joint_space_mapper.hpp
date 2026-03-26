#pragma once

#include <Eigen/Dense>

#include <mutex>
#include <string>

#include "robot/robot_types.hpp"

namespace robot {

class JointSpaceMapper {
public:
    explicit JointSpaceMapper(int dof = 6);

    int dof() const;

    bool SetJointOffset(const Eigen::VectorXd& offset_rad, std::string* error = nullptr);
    bool SetJointSign(const Eigen::VectorXd& sign, std::string* error = nullptr);
    bool SetJointLimits(const JointLimits& limits, std::string* error = nullptr);
    bool SetVelocityLimits(const Eigen::VectorXd& vmax_rad_s, std::string* error = nullptr);
    bool SetAccelLimits(const Eigen::VectorXd& amax_rad_s2, std::string* error = nullptr);
    bool SetJerkLimits(const Eigen::VectorXd& jmax_rad_s3, std::string* error = nullptr);

    bool TryHwToModel(const Eigen::VectorXd& q_hw,
                      Eigen::VectorXd* q_model,
                      std::string* error = nullptr) const;
    bool TryModelToHw(const Eigen::VectorXd& q_model,
                      Eigen::VectorXd* q_hw,
                      std::string* error = nullptr) const;
    bool TryHwToModel(const QHw& q_hw,
                      QModel* q_model,
                      std::string* error = nullptr) const;
    bool TryModelToHw(const QModel& q_model,
                      QHw* q_hw,
                      std::string* error = nullptr) const;

    Eigen::VectorXd HwToModel(const Eigen::VectorXd& q_hw) const;
    Eigen::VectorXd ModelToHw(const Eigen::VectorXd& q_model) const;
    QModel HwToModel(const QHw& q_hw) const;
    QHw ModelToHw(const QModel& q_model) const;

    bool CheckJointVector(const Eigen::VectorXd& q, std::string* error = nullptr) const;
    bool IsWithinJointLimits(const Eigen::VectorXd& q_model,
                             double safety_margin_rad = 0.0,
                             std::string* error = nullptr) const;
    bool ClampToJointLimits(const Eigen::VectorXd& q_model,
                            Eigen::VectorXd* q_clamped,
                            std::string* error = nullptr) const;
    Eigen::VectorXd ClampToJointLimits(const Eigen::VectorXd& q_model) const;
    bool MinMarginToJointLimit(const Eigen::VectorXd& q_model,
                               double* out_margin_rad,
                               std::string* error = nullptr) const;
    double MinMarginToJointLimit(const Eigen::VectorXd& q_model) const;

    JointLimits limits() const;
    Eigen::VectorXd joint_offset() const;
    Eigen::VectorXd joint_sign() const;

private:
    bool ValidateSizedFiniteVector(const Eigen::VectorXd& v,
                                   const char* name,
                                   std::string* error) const;
    bool ValidateStrictlyPositiveVector(const Eigen::VectorXd& v,
                                        const char* name,
                                        std::string* error) const;

    const int dof_;
    mutable std::mutex mtx_;
    JointLimits limits_;
    Eigen::VectorXd q_offset_;
    Eigen::VectorXd q_sign_;
};

}  // namespace robot
