#pragma once

#include <pinocchio/spatial/se3.hpp>

#include <string>

#include "robot/planner_types.hpp"

namespace robot {

class CartesianInterpolator {
public:
    CartesianInterpolator() = default;

    bool InterpolateLinePose(const pinocchio::SE3& start_tcp,
                             const pinocchio::SE3& target_tcp,
                             double s,
                             pinocchio::SE3* out,
                             std::string* error = nullptr) const;

    bool BuildLinePath(const pinocchio::SE3& start_tcp,
                       const pinocchio::SE3& target_tcp,
                       const CartesianInterpolatorConfig& cfg,
                       CartesianPath* out,
                       std::string* error = nullptr) const;

private:
    static bool ValidateConfig(const CartesianInterpolatorConfig& cfg, std::string* error);
    static bool ComputePathMetrics(const pinocchio::SE3& start_tcp,
                                   const pinocchio::SE3& target_tcp,
                                   double* pos_dist,
                                   double* rot_dist,
                                   Eigen::Vector3d* rot_vec,
                                   std::string* error);
};

}  // namespace robot
