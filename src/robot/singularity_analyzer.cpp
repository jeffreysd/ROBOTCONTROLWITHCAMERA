#include "robot/singularity_analyzer.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <vector>

namespace robot {
namespace {

std::string ToLowerCopy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

}

SingularityAnalyzer::SingularityAnalyzer(const RobotModel& robot_model,
                                         const DifferentialKinematicsService& diff_kin)
    : robot_model_(robot_model),
      diff_kin_(diff_kin) {}

bool SingularityAnalyzer::FillMetricsFromJacobian(const Eigen::MatrixXd& J_full,
                                                  const Eigen::MatrixXd& J_pos,
                                                  JacobianConditionMetrics* out,
                                                  std::string* error) {
    if (out == nullptr) {
        if (error) {
            *error = "FillMetricsFromJacobian output pointer is null.";
        }
        return false;
    }
    if (J_full.cols() <= 0 || J_pos.cols() <= 0) {
        if (error) {
            *error = "Jacobian has invalid number of columns.";
        }
        return false;
    }

    Eigen::JacobiSVD<Eigen::MatrixXd> svd_full(J_full, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::JacobiSVD<Eigen::MatrixXd> svd_pos(J_pos, Eigen::ComputeThinU | Eigen::ComputeThinV);

    const Eigen::VectorXd s_full = svd_full.singularValues();
    const Eigen::VectorXd s_pos = svd_pos.singularValues();
    out->sigma_min_full = (s_full.size() > 0) ? s_full.minCoeff() : 0.0;
    out->sigma_min_pos = (s_pos.size() > 0) ? s_pos.minCoeff() : 0.0;

    out->vmin_full = Eigen::VectorXd::Zero(J_full.cols());
    if (s_full.size() > 0 && svd_full.matrixV().cols() > 0) {
        out->vmin_full = svd_full.matrixV().col(svd_full.matrixV().cols() - 1);
        const double n = out->vmin_full.norm();
        if (n > 1e-12) {
            out->vmin_full /= n;
        } else {
            out->vmin_full.setZero();
        }
    }
    return true;
}

int SingularityAnalyzer::InferWristJointIndexFromNames(const pinocchio::Model& model) {
    const std::vector<std::string> preferred = {
        "joint5", "j5", "axis5", "a5", "wrist_2", "wrist2", "wrist_pitch", "pitch", "joint_5", "j_5"
    };

    for (std::size_t i = 1; i < model.names.size(); ++i) {
        const int qidx = static_cast<int>(i) - 1;
        if (qidx < 0 || qidx >= static_cast<int>(model.nq)) {
            continue;
        }
        const std::string name = ToLowerCopy(model.names[i]);
        for (const std::string& key : preferred) {
            if (name.find(key) != std::string::npos) {
                return qidx;
            }
        }
    }

    if (static_cast<int>(model.nq) >= 2) {
        return std::max(0, static_cast<int>(model.nq) - 2);
    }
    return (static_cast<int>(model.nq) > 0) ? (static_cast<int>(model.nq) - 1) : -1;
}

bool SingularityAnalyzer::AnalyzeTcpJacobian(const QModel& q_model,
                                             double rotation_equiv_len,
                                             JacobianConditionMetrics* out,
                                             std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "AnalyzeTcpJacobian output pointer is null.";
        }
        return false;
    }
    if (!(rotation_equiv_len > 0.0)) {
        if (error) {
            *error = "rotation_equiv_len must be > 0.";
        }
        return false;
    }

    Eigen::MatrixXd J_tcp;
    if (!diff_kin_.ComputeTcpJacobianLocal(q_model, &J_tcp, error)) {
        return false;
    }

    Eigen::MatrixXd J_full = J_tcp;
    J_full.bottomRows(3) *= rotation_equiv_len;
    if (!FillMetricsFromJacobian(J_full, J_tcp.topRows(3), out, error)) {
        return false;
    }
    return InferWristSingularityJointIndex(&out->wrist_singularity_joint_index, error);
}

bool SingularityAnalyzer::AnalyzeTaskJacobian(const DifferentialKinematicsState& state,
                                              double w_rot,
                                              double rotation_equiv_len,
                                              JacobianConditionMetrics* out,
                                              std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "AnalyzeTaskJacobian output pointer is null.";
        }
        return false;
    }
    if (state.J_task_local.rows() != 6 || state.J_task_local.cols() <= 0) {
        if (error) {
            *error = "Task Jacobian has invalid size.";
        }
        return false;
    }
    if (!(rotation_equiv_len > 0.0)) {
        if (error) {
            *error = "rotation_equiv_len must be > 0.";
        }
        return false;
    }
    if (w_rot < 0.0) {
        if (error) {
            *error = "w_rot must be >= 0.";
        }
        return false;
    }

    Eigen::MatrixXd J_full = state.J_task_local;
    J_full.bottomRows(3) *= (w_rot * rotation_equiv_len);
    if (!FillMetricsFromJacobian(J_full, state.J_task_local.topRows(3), out, error)) {
        return false;
    }
    return InferWristSingularityJointIndex(&out->wrist_singularity_joint_index, error);
}

bool SingularityAnalyzer::InferWristSingularityJointIndex(int* out_joint_index,
                                                          std::string* error) const {
    if (out_joint_index == nullptr) {
        if (error) {
            *error = "InferWristSingularityJointIndex output pointer is null.";
        }
        return false;
    }
    RobotModelSnapshot snapshot;
    if (!robot_model_.GetSnapshot(&snapshot, error)) {
        return false;
    }
    *out_joint_index = InferWristJointIndexFromNames(snapshot.model);
    return true;
}

}  // namespace robot
