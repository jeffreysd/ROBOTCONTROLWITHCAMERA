#include "robot/joint_space_mapper.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace robot {

namespace {

Eigen::VectorXd MakeConstant(int dof, double value) {
    return Eigen::VectorXd::Constant(dof, value);
}

}  // namespace

JointSpaceMapper::JointSpaceMapper(int dof)
    : dof_(dof),
      q_offset_(Eigen::VectorXd::Zero(dof)),
      q_sign_(Eigen::VectorXd::Ones(dof)) {
    if (dof_ <= 0) {
        throw std::invalid_argument("JointSpaceMapper requires dof > 0.");
    }
    limits_.q_min = MakeConstant(dof_, -std::numeric_limits<double>::infinity());
    limits_.q_max = MakeConstant(dof_, +std::numeric_limits<double>::infinity());
    limits_.v_max = MakeConstant(dof_, +std::numeric_limits<double>::infinity());
    limits_.a_max = MakeConstant(dof_, +std::numeric_limits<double>::infinity());
    limits_.j_max = MakeConstant(dof_, +std::numeric_limits<double>::infinity());
}

int JointSpaceMapper::dof() const {
    return dof_;
}

bool JointSpaceMapper::ValidateSizedFiniteVector(const Eigen::VectorXd& v,
                                                 const char* name,
                                                 std::string* error) const {
    if (v.size() != dof_) {
        if (error) {
            *error = std::string(name) + " size mismatch. expected=" +
                     std::to_string(dof_) + " actual=" + std::to_string(v.size());
        }
        return false;
    }
    if (!v.allFinite()) {
        if (error) {
            *error = std::string(name) + " contains non-finite values.";
        }
        return false;
    }
    return true;
}

bool JointSpaceMapper::ValidateStrictlyPositiveVector(const Eigen::VectorXd& v,
                                                      const char* name,
                                                      std::string* error) const {
    if (!ValidateSizedFiniteVector(v, name, error)) {
        return false;
    }
    for (int i = 0; i < dof_; ++i) {
        if (!(v[i] > 0.0)) {
            if (error) {
                *error = std::string(name) + " must be > 0 at joint index " + std::to_string(i) +
                         ", actual=" + std::to_string(v[i]);
            }
            return false;
        }
    }
    return true;
}

bool JointSpaceMapper::SetJointOffset(const Eigen::VectorXd& offset_rad, std::string* error) {
    if (!ValidateSizedFiniteVector(offset_rad, "joint_offset", error)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    q_offset_ = offset_rad;
    return true;
}

bool JointSpaceMapper::SetJointSign(const Eigen::VectorXd& sign, std::string* error) {
    if (!ValidateSizedFiniteVector(sign, "joint_sign", error)) {
        return false;
    }
    Eigen::VectorXd sign_norm = Eigen::VectorXd::Ones(dof_);
    for (int i = 0; i < dof_; ++i) {
        if (std::abs(sign[i]) < 0.5) {
            if (error) {
                *error = "joint_sign magnitude must be >= 0.5 at joint index " + std::to_string(i) +
                         ", actual=" + std::to_string(sign[i]);
            }
            return false;
        }
        sign_norm[i] = (sign[i] >= 0.0) ? 1.0 : -1.0;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    q_sign_ = sign_norm;
    return true;
}

bool JointSpaceMapper::SetJointLimits(const JointLimits& limits, std::string* error) {
    if (!ValidateSizedFiniteVector(limits.q_min, "q_min", error) ||
        !ValidateSizedFiniteVector(limits.q_max, "q_max", error) ||
        !ValidateStrictlyPositiveVector(limits.v_max, "v_max", error) ||
        !ValidateStrictlyPositiveVector(limits.a_max, "a_max", error) ||
        !ValidateStrictlyPositiveVector(limits.j_max, "j_max", error)) {
        return false;
    }

    for (int i = 0; i < dof_; ++i) {
        if (limits.q_min[i] > limits.q_max[i]) {
            if (error) {
                *error = "q_min exceeds q_max at joint index " + std::to_string(i) +
                         ": [" + std::to_string(limits.q_min[i]) + ", " + std::to_string(limits.q_max[i]) + "]";
            }
            return false;
        }
    }

    std::lock_guard<std::mutex> lk(mtx_);
    limits_ = limits;
    return true;
}

bool JointSpaceMapper::SetVelocityLimits(const Eigen::VectorXd& vmax_rad_s, std::string* error) {
    if (!ValidateStrictlyPositiveVector(vmax_rad_s, "v_max", error)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    limits_.v_max = vmax_rad_s;
    return true;
}

bool JointSpaceMapper::SetAccelLimits(const Eigen::VectorXd& amax_rad_s2, std::string* error) {
    if (!ValidateStrictlyPositiveVector(amax_rad_s2, "a_max", error)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    limits_.a_max = amax_rad_s2;
    return true;
}

bool JointSpaceMapper::SetJerkLimits(const Eigen::VectorXd& jmax_rad_s3, std::string* error) {
    if (!ValidateStrictlyPositiveVector(jmax_rad_s3, "j_max", error)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    limits_.j_max = jmax_rad_s3;
    return true;
}

bool JointSpaceMapper::TryHwToModel(const Eigen::VectorXd& q_hw,
                                    Eigen::VectorXd* q_model,
                                    std::string* error) const {
    if (q_model == nullptr) {
        if (error) {
            *error = "TryHwToModel output pointer is null.";
        }
        return false;
    }
    if (!ValidateSizedFiniteVector(q_hw, "q_hw", error)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    *q_model = q_sign_.array() * q_hw.array() + q_offset_.array();
    return true;
}

bool JointSpaceMapper::TryModelToHw(const Eigen::VectorXd& q_model,
                                    Eigen::VectorXd* q_hw,
                                    std::string* error) const {
    if (q_hw == nullptr) {
        if (error) {
            *error = "TryModelToHw output pointer is null.";
        }
        return false;
    }
    if (!ValidateSizedFiniteVector(q_model, "q_model", error)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    *q_hw = q_sign_.array() * (q_model.array() - q_offset_.array());
    return true;
}

bool JointSpaceMapper::TryHwToModel(const QHw& q_hw,
                                    QModel* q_model,
                                    std::string* error) const {
    if (q_model == nullptr) {
        if (error) {
            *error = "TryHwToModel(QHw) output pointer is null.";
        }
        return false;
    }
    Eigen::VectorXd v;
    if (!TryHwToModel(q_hw.v, &v, error)) {
        return false;
    }
    *q_model = QModel(std::move(v));
    return true;
}

bool JointSpaceMapper::TryModelToHw(const QModel& q_model,
                                    QHw* q_hw,
                                    std::string* error) const {
    if (q_hw == nullptr) {
        if (error) {
            *error = "TryModelToHw(QModel) output pointer is null.";
        }
        return false;
    }
    Eigen::VectorXd v;
    if (!TryModelToHw(q_model.v, &v, error)) {
        return false;
    }
    *q_hw = QHw(std::move(v));
    return true;
}

Eigen::VectorXd JointSpaceMapper::HwToModel(const Eigen::VectorXd& q_hw) const {
    Eigen::VectorXd q_model;
    std::string error;
    if (!TryHwToModel(q_hw, &q_model, &error)) {
        throw std::runtime_error(error);
    }
    return q_model;
}

Eigen::VectorXd JointSpaceMapper::ModelToHw(const Eigen::VectorXd& q_model) const {
    Eigen::VectorXd q_hw;
    std::string error;
    if (!TryModelToHw(q_model, &q_hw, &error)) {
        throw std::runtime_error(error);
    }
    return q_hw;
}

QModel JointSpaceMapper::HwToModel(const QHw& q_hw) const {
    QModel q_model;
    std::string error;
    if (!TryHwToModel(q_hw, &q_model, &error)) {
        throw std::runtime_error(error);
    }
    return q_model;
}

QHw JointSpaceMapper::ModelToHw(const QModel& q_model) const {
    QHw q_hw;
    std::string error;
    if (!TryModelToHw(q_model, &q_hw, &error)) {
        throw std::runtime_error(error);
    }
    return q_hw;
}

bool JointSpaceMapper::CheckJointVector(const Eigen::VectorXd& q, std::string* error) const {
    return ValidateSizedFiniteVector(q, "joint_vector", error);
}

bool JointSpaceMapper::IsWithinJointLimits(const Eigen::VectorXd& q_model,
                                           double safety_margin_rad,
                                           std::string* error) const {
    if (!std::isfinite(safety_margin_rad) || safety_margin_rad < 0.0) {
        if (error) {
            *error = "safety_margin_rad must be finite and >= 0.";
        }
        return false;
    }
    if (!CheckJointVector(q_model, error)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    for (int i = 0; i < dof_; ++i) {
        const double lo = limits_.q_min[i] + safety_margin_rad;
        const double hi = limits_.q_max[i] - safety_margin_rad;
        if (lo > hi) {
            if (error) {
                *error = "safety margin collapses joint range at index " + std::to_string(i);
            }
            return false;
        }
        if (q_model[i] < lo || q_model[i] > hi) {
            if (error) {
                *error = "joint limit violated at index " + std::to_string(i) +
                         ": q=" + std::to_string(q_model[i]) +
                         " range=[" + std::to_string(lo) + ", " + std::to_string(hi) + "]";
            }
            return false;
        }
    }
    return true;
}

bool JointSpaceMapper::ClampToJointLimits(const Eigen::VectorXd& q_model,
                                          Eigen::VectorXd* q_clamped,
                                          std::string* error) const {
    if (q_clamped == nullptr) {
        if (error) {
            *error = "ClampToJointLimits output pointer is null.";
        }
        return false;
    }
    if (!CheckJointVector(q_model, error)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    *q_clamped = q_model;
    for (int i = 0; i < dof_; ++i) {
        (*q_clamped)[i] = std::max(limits_.q_min[i], std::min(limits_.q_max[i], (*q_clamped)[i]));
    }
    return true;
}

Eigen::VectorXd JointSpaceMapper::ClampToJointLimits(const Eigen::VectorXd& q_model) const {
    Eigen::VectorXd q_clamped;
    std::string error;
    if (!ClampToJointLimits(q_model, &q_clamped, &error)) {
        throw std::runtime_error(error);
    }
    return q_clamped;
}

bool JointSpaceMapper::MinMarginToJointLimit(const Eigen::VectorXd& q_model,
                                             double* out_margin_rad,
                                             std::string* error) const {
    if (out_margin_rad == nullptr) {
        if (error) {
            *error = "MinMarginToJointLimit output pointer is null.";
        }
        return false;
    }
    if (!CheckJointVector(q_model, error)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    double min_margin = std::numeric_limits<double>::infinity();
    for (int i = 0; i < dof_; ++i) {
        const double margin_lo = q_model[i] - limits_.q_min[i];
        const double margin_hi = limits_.q_max[i] - q_model[i];
        min_margin = std::min(min_margin, std::min(margin_lo, margin_hi));
    }
    *out_margin_rad = min_margin;
    return true;
}

double JointSpaceMapper::MinMarginToJointLimit(const Eigen::VectorXd& q_model) const {
    double min_margin = 0.0;
    std::string error;
    if (!MinMarginToJointLimit(q_model, &min_margin, &error)) {
        throw std::runtime_error(error);
    }
    return min_margin;
}

JointLimits JointSpaceMapper::limits() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return limits_;
}

Eigen::VectorXd JointSpaceMapper::joint_offset() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return q_offset_;
}

Eigen::VectorXd JointSpaceMapper::joint_sign() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return q_sign_;
}

}  // namespace robot
