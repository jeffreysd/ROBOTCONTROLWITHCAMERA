#include "robot/cartesian_interpolator.hpp"

#include <pinocchio/spatial/explog.hpp>

#include <cmath>

namespace robot {

bool CartesianInterpolator::ValidateConfig(const CartesianInterpolatorConfig& cfg,
                                           std::string* error) {
    if (!(cfg.max_step_pos_m > 0.0) || !std::isfinite(cfg.max_step_pos_m)) {
        if (error) {
            *error = "CartesianInterpolatorConfig.max_step_pos_m must be finite and > 0.";
        }
        return false;
    }
    if (!(cfg.max_step_rot_rad > 0.0) || !std::isfinite(cfg.max_step_rot_rad)) {
        if (error) {
            *error = "CartesianInterpolatorConfig.max_step_rot_rad must be finite and > 0.";
        }
        return false;
    }
    if (cfg.min_segments < 1) {
        if (error) {
            *error = "CartesianInterpolatorConfig.min_segments must be >= 1.";
        }
        return false;
    }
    return true;
}

bool CartesianInterpolator::ComputePathMetrics(const pinocchio::SE3& start_tcp,
                                               const pinocchio::SE3& target_tcp,
                                               double* pos_dist,
                                               double* rot_dist,
                                               Eigen::Vector3d* rot_vec,
                                               std::string* error) {
    if (pos_dist == nullptr || rot_dist == nullptr || rot_vec == nullptr) {
        if (error) {
            *error = "ComputePathMetrics received null output pointer.";
        }
        return false;
    }

    const Eigen::Vector3d dp = target_tcp.translation() - start_tcp.translation();
    const Eigen::Matrix3d R_rel = start_tcp.rotation().transpose() * target_tcp.rotation();
    const Eigen::Vector3d w = pinocchio::log3(R_rel);

    *pos_dist = dp.norm();
    *rot_vec = w;
    *rot_dist = w.norm();
    if (!std::isfinite(*pos_dist) || !std::isfinite(*rot_dist)) {
        if (error) {
            *error = "Computed cartesian path metrics are non-finite.";
        }
        return false;
    }
    return true;
}

bool CartesianInterpolator::InterpolateLinePose(const pinocchio::SE3& start_tcp,
                                                const pinocchio::SE3& target_tcp,
                                                double s,
                                                pinocchio::SE3* out,
                                                std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "InterpolateLinePose output pointer is null.";
        }
        return false;
    }
    if (!std::isfinite(s) || s < 0.0 || s > 1.0) {
        if (error) {
            *error = "Interpolation parameter s must be finite and in [0, 1].";
        }
        return false;
    }

    double pos_dist = 0.0;
    double rot_dist = 0.0;
    Eigen::Vector3d rot_vec = Eigen::Vector3d::Zero();
    if (!ComputePathMetrics(start_tcp, target_tcp, &pos_dist, &rot_dist, &rot_vec, error)) {
        return false;
    }

    const Eigen::Vector3d p = (1.0 - s) * start_tcp.translation() + s * target_tcp.translation();
    const Eigen::Matrix3d R = start_tcp.rotation() * pinocchio::exp3(s * rot_vec);
    *out = pinocchio::SE3(R, p);
    return true;
}

bool CartesianInterpolator::BuildLinePath(const pinocchio::SE3& start_tcp,
                                          const pinocchio::SE3& target_tcp,
                                          const CartesianInterpolatorConfig& cfg,
                                          CartesianPath* out,
                                          std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "BuildLinePath output pointer is null.";
        }
        return false;
    }
    if (!ValidateConfig(cfg, error)) {
        return false;
    }

    double pos_dist = 0.0;
    double rot_dist = 0.0;
    Eigen::Vector3d rot_vec = Eigen::Vector3d::Zero();
    if (!ComputePathMetrics(start_tcp, target_tcp, &pos_dist, &rot_dist, &rot_vec, error)) {
        return false;
    }

    const int n_pos = static_cast<int>(std::ceil(pos_dist / cfg.max_step_pos_m));
    const int n_rot = static_cast<int>(std::ceil(rot_dist / cfg.max_step_rot_rad));
    const int segments = std::max(cfg.min_segments, std::max(1, std::max(n_pos, n_rot)));

    out->waypoints.clear();
    out->waypoints.reserve(static_cast<std::size_t>(segments + 1));
    out->total_pos_m = pos_dist;
    out->total_rot_rad = rot_dist;

    for (int i = 0; i <= segments; ++i) {
        const double s = static_cast<double>(i) / static_cast<double>(segments);
        pinocchio::SE3 pose;
        if (!InterpolateLinePose(start_tcp, target_tcp, s, &pose, error)) {
            out->waypoints.clear();
            return false;
        }
        CartesianWaypoint wp;
        wp.s = s;
        wp.pose = pose;
        out->waypoints.push_back(wp);
    }
    return true;
}

}  // namespace robot
