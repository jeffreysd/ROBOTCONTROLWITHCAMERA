#include "robot/differential_kinematics_service.hpp"

#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/spatial/explog.hpp>

#include <stdexcept>

namespace robot {

namespace {

Eigen::Matrix<double, 6, 1> ErrorVectorPosRot(const pinocchio::SE3& T_current,
                                              const pinocchio::SE3& target_tcp) {
    const pinocchio::SE3 T_error = T_current.inverse() * target_tcp;
    const pinocchio::Motion m_err = pinocchio::log6(T_error);
    Eigen::Matrix<double, 6, 1> out = Eigen::Matrix<double, 6, 1>::Zero();
    out.head<3>() = m_err.linear();
    out.tail<3>() = m_err.angular();
    return out;
}

}  // namespace

DifferentialKinematicsService::DifferentialKinematicsService(const RobotModel& robot_model)
    : robot_model_(robot_model) {}

bool DifferentialKinematicsService::ValidateModelInput(const RobotModelSnapshot& snapshot,
                                                       const QModel& q_model,
                                                       std::string* error) {
    if (!q_model.allFinite()) {
        if (error) {
            *error = "Joint vector contains non-finite values.";
        }
        return false;
    }
    if (q_model.size() != static_cast<int>(snapshot.model.nq)) {
        if (error) {
            *error = "Joint vector size mismatch. expected=" +
                     std::to_string(snapshot.model.nq) +
                     " actual=" + std::to_string(q_model.size());
        }
        return false;
    }
    return true;
}

pinocchio::SE3 DifferentialKinematicsService::GetTcpPoseFromData(const RobotModelSnapshot& snapshot,
                                                                 const pinocchio::Data& data) {
    if (snapshot.has_dedicated_tcp_frame) {
        return data.oMf[snapshot.tcp_fid];
    }
    return data.oMf[snapshot.tool_fid] * snapshot.tool0_to_tcp;
}

bool DifferentialKinematicsService::ComputeTcpJacobianLocalFromData(const RobotModelSnapshot& snapshot,
                                                                    pinocchio::Data* data,
                                                                    const Eigen::VectorXd& q_model,
                                                                    Eigen::MatrixXd* out,
                                                                    std::string* error) {
    if (data == nullptr || out == nullptr) {
        if (error) {
            *error = "ComputeTcpJacobianLocalFromData received null output pointer.";
        }
        return false;
    }

    out->resize(6, static_cast<int>(snapshot.model.nv));
    out->setZero();

    if (snapshot.has_dedicated_tcp_frame) {
        pinocchio::computeFrameJacobian(snapshot.model,
                                        *data,
                                        q_model,
                                        snapshot.tcp_fid,
                                        pinocchio::ReferenceFrame::LOCAL,
                                        *out);
        return true;
    }

    if (snapshot.tool_fid < 0 ||
        snapshot.tool_fid >= static_cast<pinocchio::FrameIndex>(snapshot.model.frames.size())) {
        if (error) {
            *error = "Tool frame id is invalid in RobotModel snapshot.";
        }
        return false;
    }

    Eigen::MatrixXd J_tool(6, static_cast<int>(snapshot.model.nv));
    J_tool.setZero();
    pinocchio::computeFrameJacobian(snapshot.model,
                                    *data,
                                    q_model,
                                    snapshot.tool_fid,
                                    pinocchio::ReferenceFrame::LOCAL,
                                    J_tool);
    const Eigen::Matrix<double, 6, 6> Ad_tcp_from_tool = snapshot.tool0_to_tcp.inverse().toActionMatrix();
    *out = Ad_tcp_from_tool * J_tool;
    return true;
}

bool DifferentialKinematicsService::ComputeTcpPose(const QModel& q_model,
                                                   pinocchio::SE3* out,
                                                   std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "ComputeTcpPose output pointer is null.";
        }
        return false;
    }

    RobotModelSnapshot snapshot;
    if (!robot_model_.GetSnapshot(&snapshot, error)) {
        return false;
    }
    if (!ValidateModelInput(snapshot, q_model, error)) {
        return false;
    }

    pinocchio::Data data(snapshot.model);
    pinocchio::forwardKinematics(snapshot.model, data, q_model.v);
    pinocchio::updateFramePlacements(snapshot.model, data);
    *out = GetTcpPoseFromData(snapshot, data);
    return true;
}

bool DifferentialKinematicsService::ComputeTcpJacobianLocal(const QModel& q_model,
                                                            Eigen::MatrixXd* J_tcp_local,
                                                            std::string* error) const {
    if (J_tcp_local == nullptr) {
        if (error) {
            *error = "ComputeTcpJacobianLocal output pointer is null.";
        }
        return false;
    }

    RobotModelSnapshot snapshot;
    if (!robot_model_.GetSnapshot(&snapshot, error)) {
        return false;
    }
    if (!ValidateModelInput(snapshot, q_model, error)) {
        return false;
    }

    pinocchio::Data data(snapshot.model);
    pinocchio::forwardKinematics(snapshot.model, data, q_model.v);
    pinocchio::updateFramePlacements(snapshot.model, data);
    return ComputeTcpJacobianLocalFromData(snapshot, &data, q_model.v, J_tcp_local, error);
}

bool DifferentialKinematicsService::ComputeTaskStateLocal(const QModel& q_model,
                                                          const pinocchio::SE3& target_tcp,
                                                          DifferentialKinematicsState* out,
                                                          std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "ComputeTaskStateLocal output pointer is null.";
        }
        return false;
    }

    RobotModelSnapshot snapshot;
    if (!robot_model_.GetSnapshot(&snapshot, error)) {
        return false;
    }
    if (!ValidateModelInput(snapshot, q_model, error)) {
        return false;
    }

    pinocchio::Data data(snapshot.model);
    pinocchio::forwardKinematics(snapshot.model, data, q_model.v);
    pinocchio::updateFramePlacements(snapshot.model, data);

    out->T_current = GetTcpPoseFromData(snapshot, data);
    out->T_error = out->T_current.inverse() * target_tcp;
    out->error_local = ErrorVectorPosRot(out->T_current, target_tcp);
    out->metrics.pos_err_m = out->T_error.translation().norm();
    out->metrics.rot_err_rad = pinocchio::log3(out->T_error.rotation()).norm();

    if (!ComputeTcpJacobianLocalFromData(snapshot, &data, q_model.v, &out->J_tcp_local, error)) {
        return false;
    }

    // Use a finite-difference task Jacobian that exactly matches the internal
    // error convention: [position_error; rotation_error].
    const double fd_eps = 1e-6;
    out->J_task_local.resize(6, static_cast<int>(snapshot.model.nv));
    for (int i = 0; i < static_cast<int>(snapshot.model.nv); ++i) {
        Eigen::VectorXd qp = q_model.v;
        Eigen::VectorXd qm = q_model.v;
        qp[i] += fd_eps;
        qm[i] -= fd_eps;

        pinocchio::Data data_p(snapshot.model);
        pinocchio::forwardKinematics(snapshot.model, data_p, qp);
        pinocchio::updateFramePlacements(snapshot.model, data_p);
        const pinocchio::SE3 T_p = GetTcpPoseFromData(snapshot, data_p);

        pinocchio::Data data_m(snapshot.model);
        pinocchio::forwardKinematics(snapshot.model, data_m, qm);
        pinocchio::updateFramePlacements(snapshot.model, data_m);
        const pinocchio::SE3 T_m = GetTcpPoseFromData(snapshot, data_m);

        const Eigen::Matrix<double, 6, 1> e_p = ErrorVectorPosRot(T_p, target_tcp);
        const Eigen::Matrix<double, 6, 1> e_m = ErrorVectorPosRot(T_m, target_tcp);
        out->J_task_local.col(i) = (e_p - e_m) / (2.0 * fd_eps);
    }
    return true;
}

}  // namespace robot
