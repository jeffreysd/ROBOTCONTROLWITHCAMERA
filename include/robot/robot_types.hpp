#pragma once

#include <Eigen/Dense>
#include <pinocchio/spatial/se3.hpp>

#include <string>
#include <utility>

#include "cimswxy_math.hpp"

namespace robot {

inline double rad2deg(double r) { return r * 180.0 / 3.14159265358979323846; }
inline double deg2rad(double d) { return d * 3.14159265358979323846 / 180.0; }

struct QHw {
    Eigen::VectorXd v;
    QHw() = default;
    explicit QHw(const Eigen::VectorXd& q) : v(q) {}
    explicit QHw(Eigen::VectorXd&& q) : v(std::move(q)) {}
    int size() const { return static_cast<int>(v.size()); }
    bool allFinite() const { return v.allFinite(); }
};

struct QModel {
    Eigen::VectorXd v;
    QModel() = default;
    explicit QModel(const Eigen::VectorXd& q) : v(q) {}
    explicit QModel(Eigen::VectorXd&& q) : v(std::move(q)) {}
    int size() const { return static_cast<int>(v.size()); }
    bool allFinite() const { return v.allFinite(); }
};

struct JointLimits {
    Eigen::VectorXd q_min;
    Eigen::VectorXd q_max;
    Eigen::VectorXd v_max;
    Eigen::VectorXd a_max;
    Eigen::VectorXd j_max;
};

struct RobotModelConfig {
    std::string urdf_path;
    std::string tool_frame{"tool0"};
    std::string tcp_frame;
    pinocchio::SE3 tool0_to_tcp{pinocchio::SE3::Identity()};
};

struct JointVectorCheckResult {
    bool ok{false};
    std::string reason;
    int expected_size{0};
    int actual_size{0};
};

}  // namespace robot
