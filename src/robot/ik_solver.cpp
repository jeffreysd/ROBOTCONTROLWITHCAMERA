#include "robot/ik_solver.hpp"

#include <Eigen/Dense>
#include <pinocchio/spatial/log.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace robot {
namespace {

double Clamp(double v, double lo, double hi) {
    return std::max(lo, std::min(hi, v));
}

Eigen::VectorXd ClampNorm(const Eigen::VectorXd& v, double max_norm) {
    if (!(max_norm > 0.0)) {
        return Eigen::VectorXd::Zero(v.size());
    }
    const double n = v.norm();
    if (n <= max_norm || n <= 1e-15) {
        return v;
    }
    return (max_norm / n) * v;
}

bool AnyFiniteJointLimits(const JointLimits& limits) {
    return limits.q_min.size() == limits.q_max.size() && limits.q_min.size() > 0;
}

bool GetEnvBoolOrDefault(const char* key, bool default_value) {
    const char* value = std::getenv(key);
    if (value == nullptr || *value == '\0') {
        return default_value;
    }
    if (!std::strcmp(value, "1") || !std::strcmp(value, "true") ||
        !std::strcmp(value, "TRUE") || !std::strcmp(value, "yes") ||
        !std::strcmp(value, "YES")) {
        return true;
    }
    if (!std::strcmp(value, "0") || !std::strcmp(value, "false") ||
        !std::strcmp(value, "FALSE") || !std::strcmp(value, "no") ||
        !std::strcmp(value, "NO")) {
        return false;
    }
    return default_value;
}

thread_local int g_ik_seed_retry_depth = 0;

}

InverseKinematicsSolver::InverseKinematicsSolver(const JointSpaceMapper& mapper,
                                                 const DifferentialKinematicsService& diff_kin,
                                                 const SingularityAnalyzer& singularity_analyzer)
    : mapper_(mapper),
      diff_kin_(diff_kin),
      singularity_analyzer_(singularity_analyzer) {}

bool InverseKinematicsSolver::ValidateRequest(const JointSpaceMapper& mapper,
                                              const DifferentialKinematicsService& diff_kin,
                                              const IkRequest& request,
                                              Eigen::VectorXd* q_ref_model,
                                              std::string* error) {
    if (q_ref_model == nullptr) {
        if (error) {
            *error = "ValidateRequest output pointer is null.";
        }
        return false;
    }
    if (!request.q_seed_model.allFinite()) {
        if (error) {
            *error = "IK seed joint vector contains non-finite values.";
        }
        return false;
    }
    if (!mapper.CheckJointVector(request.q_seed_model.v, error)) {
        return false;
    }
    if (!(request.cfg.max_iters > 0)) {
        if (error) {
            *error = "IkConfig.max_iters must be > 0.";
        }
        return false;
    }
    if (!(request.cfg.eps_pos > 0.0) || !(request.cfg.eps_rot > 0.0)) {
        if (error) {
            *error = "IK tolerances must be > 0.";
        }
        return false;
    }
    if (!(request.cfg.lambda_min > 0.0) || !(request.cfg.lambda_max >= request.cfg.lambda_min)) {
        if (error) {
            *error = "Invalid lambda range in IkConfig.";
        }
        return false;
    }
    if (!(request.cfg.rotation_equiv_len > 0.0)) {
        if (error) {
            *error = "IkConfig.rotation_equiv_len must be > 0.";
        }
        return false;
    }
    if (request.cfg.w_rot < 0.0 || request.cfg.w_rot_hold_min < 0.0) {
        if (error) {
            *error = "Rotation weights must be >= 0.";
        }
        return false;
    }
    if (!(request.cfg.max_step_norm > 0.0)) {
        if (error) {
            *error = "IkConfig.max_step_norm must be > 0.";
        }
        return false;
    }

    DifferentialKinematicsState state;
    if (!diff_kin.ComputeTaskStateLocal(request.q_seed_model, request.target_tcp, &state, error)) {
        return false;
    }

    if (request.q_ref_model.size() == 0) {
        JointLimits limits = mapper.limits();
        const bool usable_center = AnyFiniteJointLimits(limits) &&
            limits.q_min.size() == request.q_seed_model.size() &&
            limits.q_max.size() == request.q_seed_model.size() &&
            limits.q_min.allFinite() && limits.q_max.allFinite();
        if (usable_center) {
            *q_ref_model = 0.5 * (limits.q_min + limits.q_max);
        } else {
            *q_ref_model = request.q_seed_model.v;
        }
    } else {
        if (!mapper.CheckJointVector(request.q_ref_model, error)) {
            return false;
        }
        *q_ref_model = request.q_ref_model;
    }
    return true;
}

double InverseKinematicsSolver::ComputeCost(const Eigen::VectorXd& weighted_error) {
    if (weighted_error.size() <= 0 || !weighted_error.allFinite()) {
        return std::numeric_limits<double>::infinity();
    }
    return weighted_error.squaredNorm();
}

bool InverseKinematicsSolver::IsConverged(const IkRequest& request,
                                          const KinematicErrorMetrics& metrics,
                                          bool allow_soft) {
    const double eps_pos = allow_soft ? request.cfg.eps_pos_soft : request.cfg.eps_pos;
    const double eps_rot = allow_soft ? request.cfg.eps_rot_soft : request.cfg.eps_rot;

    if (metrics.pos_err_m > eps_pos) {
        return false;
    }
    if (request.mode == IkTaskMode::PositionOnly) {
        return true;
    }
    return metrics.rot_err_rad <= eps_rot;
}

double InverseKinematicsSolver::EffectiveRotationWeight(const IkRequest& request) {
    switch (request.mode) {
        case IkTaskMode::PositionOnly:
            return 0.0;
        case IkTaskMode::HoldOrientation:
            return std::max(request.cfg.w_rot, request.cfg.w_rot_hold_min);
        case IkTaskMode::Full6D:
        default:
            return request.cfg.w_rot;
    }
}

double InverseKinematicsSolver::ChooseLambda(const IkConfig& cfg, double sigma_min) {
    const double sigma = std::max(0.0, sigma_min);
    const double t = cfg.sigma_thr / (sigma + cfg.sigma_thr);
    const double lambda = cfg.lambda_min + (cfg.lambda_max - cfg.lambda_min) * (t * t);
    return Clamp(lambda, cfg.lambda_min, cfg.lambda_max);
}

Eigen::VectorXd InverseKinematicsSolver::ComputeLimitAvoidanceBias(const JointSpaceMapper& mapper,
                                                                   const Eigen::VectorXd& q_model,
                                                                   double avoidance_band) {
    const JointLimits limits = mapper.limits();
    Eigen::VectorXd bias = Eigen::VectorXd::Zero(q_model.size());
    if (!(avoidance_band > 0.0) || limits.q_min.size() != q_model.size() || limits.q_max.size() != q_model.size()) {
        return bias;
    }

    for (int i = 0; i < q_model.size(); ++i) {
        const double q = q_model[i];
        const double qmin = limits.q_min[i];
        const double qmax = limits.q_max[i];
        if (!std::isfinite(qmin) || !std::isfinite(qmax)) {
            continue;
        }
        const double lo_guard = qmin + avoidance_band;
        const double hi_guard = qmax - avoidance_band;
        if (q < lo_guard) {
            bias[i] += (lo_guard - q) / std::max(1e-12, avoidance_band);
        }
        if (q > hi_guard) {
            bias[i] -= (q - hi_guard) / std::max(1e-12, avoidance_band);
        }
    }
    return bias;
}

bool InverseKinematicsSolver::EnforceJointLimitStep(const JointSpaceMapper& mapper,
                                                    const Eigen::VectorXd& q_model,
                                                    const Eigen::VectorXd& dq,
                                                    double* alpha_cap,
                                                    std::string* error) {
    if (alpha_cap == nullptr) {
        if (error) {
            *error = "EnforceJointLimitStep output pointer is null.";
        }
        return false;
    }
    JointLimits limits = mapper.limits();
    if (limits.q_min.size() != q_model.size() || limits.q_max.size() != q_model.size()) {
        *alpha_cap = 1.0;
        return true;
    }

    double alpha = 1.0;
    for (int i = 0; i < q_model.size(); ++i) {
        const double qi = q_model[i];
        const double dqi = dq[i];
        const double qmin = limits.q_min[i];
        const double qmax = limits.q_max[i];
        if (dqi > 1e-15 && std::isfinite(qmax)) {
            alpha = std::min(alpha, (qmax - qi) / dqi);
        } else if (dqi < -1e-15 && std::isfinite(qmin)) {
            alpha = std::min(alpha, (qmin - qi) / dqi);
        }
    }

    if (!(alpha >= 0.0)) {
        if (error) {
            *error = "Joint-limit alpha cap became invalid.";
        }
        return false;
    }
    *alpha_cap = Clamp(alpha, 0.0, 1.0);
    return true;
}

bool InverseKinematicsSolver::BuildWeightedTask(const IkRequest& request,
                                                const DifferentialKinematicsState& state,
                                                Eigen::MatrixXd* Jw,
                                                Eigen::VectorXd* ew,
                                                double* sigma_for_lambda,
                                                JacobianConditionMetrics* condition,
                                                const SingularityAnalyzer& analyzer,
                                                std::string* error) {
    if (Jw == nullptr || ew == nullptr || sigma_for_lambda == nullptr || condition == nullptr) {
        if (error) {
            *error = "BuildWeightedTask received null output pointer.";
        }
        return false;
    }
    if (state.J_task_local.rows() != 6 || state.error_local.size() != 6) {
        if (error) {
            *error = "Differential task state is malformed.";
        }
        return false;
    }

    const double w_rot = EffectiveRotationWeight(request);
    if (!analyzer.AnalyzeTaskJacobian(state,
                                      w_rot,
                                      request.cfg.rotation_equiv_len,
                                      condition,
                                      error)) {
        return false;
    }

    if (request.mode == IkTaskMode::PositionOnly) {
        *Jw = state.J_task_local.topRows(3);
        *ew = state.error_local.head(3);
        *sigma_for_lambda = condition->sigma_min_pos;
        return true;
    }

    *Jw = state.J_task_local;
    *ew = state.error_local;
    const double scale = w_rot * request.cfg.rotation_equiv_len;
    ew->tail(3) *= scale;
    Jw->bottomRows(3) *= scale;
    *sigma_for_lambda = condition->sigma_min_full;
    return true;
}

bool InverseKinematicsSolver::SolveDampedLeastSquares(const Eigen::MatrixXd& Jw,
                                                      const Eigen::VectorXd& ew,
                                                      double lambda,
                                                      double svd_tol,
                                                      Eigen::VectorXd* dq_task,
                                                      Eigen::MatrixXd* J_pinv,
                                                      std::string* error) {
    if (dq_task == nullptr || J_pinv == nullptr) {
        if (error) {
            *error = "SolveDampedLeastSquares output pointer is null.";
        }
        return false;
    }
    if (Jw.rows() != ew.size()) {
        if (error) {
            *error = "Weighted Jacobian and error vector dimension mismatch.";
        }
        return false;
    }

    Eigen::JacobiSVD<Eigen::MatrixXd> svd(Jw, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd S = svd.singularValues();
    if (S.size() <= 0) {
        if (error) {
            *error = "SVD produced no singular values.";
        }
        return false;
    }

    const Eigen::MatrixXd U = svd.matrixU();
    const Eigen::MatrixXd V = svd.matrixV();
    const Eigen::VectorXd Ut_e = U.transpose() * ew;

    Eigen::VectorXd gains = Eigen::VectorXd::Zero(S.size());
    for (int i = 0; i < S.size(); ++i) {
        const double s = S[i];
        if (std::abs(s) <= svd_tol) {
            gains[i] = 0.0;
        } else {
            gains[i] = s / (s * s + lambda * lambda);
        }
    }

    Eigen::MatrixXd D = Eigen::MatrixXd::Zero(V.cols(), U.cols());
    for (int i = 0; i < gains.size() && i < D.rows() && i < D.cols(); ++i) {
        D(i, i) = gains[i];
    }

    *J_pinv = V * D * U.transpose();
    *dq_task = (*J_pinv) * ew;
    return dq_task->allFinite() && J_pinv->allFinite();
}

bool InverseKinematicsSolver::Solve(const IkRequest& request,
                                    IkResult* out,
                                    std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "Solve output pointer is null.";
        }
        return false;
    }

    *out = IkResult();
    out->q_solution_model = request.q_seed_model;
    out->q_best_model = request.q_seed_model;

    auto finalize_failure = [&](IkFailCode code, const std::string& reason) -> bool {
        out->ok = false;
        out->fail_code = code;
        out->reason = reason;
        out->q_solution_model = out->q_best_model;
        if (std::isfinite(out->best_metrics.pos_err_m) && std::isfinite(out->best_metrics.rot_err_rad)) {
            out->final_metrics = out->best_metrics;
            out->final_condition = out->best_condition;
        }
        if (error) {
            *error = reason;
        }
        return false;
    };

    auto try_numeric_fallback = [&](const Eigen::VectorXd& q_start,
                                    const std::string& failure_reason) -> bool {
        const int dof = mapper_.dof();
        if (q_start.size() != dof) {
            return false;
        }

        auto compute_error = [&](const Eigen::VectorXd& q_model,
                                 Eigen::VectorXd* err,
                                 KinematicErrorMetrics* metrics) -> bool {
            pinocchio::SE3 T_current = pinocchio::SE3::Identity();
            std::string pose_error;
            if (!diff_kin_.ComputeTcpPose(QModel(q_model), &T_current, &pose_error)) {
                return false;
            }

            const Eigen::Vector3d pos_err = request.target_tcp.translation() - T_current.translation();
            const Eigen::Vector3d rot_err = pinocchio::log3(T_current.rotation().transpose() * request.target_tcp.rotation());

            err->resize(request.mode == IkTaskMode::PositionOnly ? 3 : 6);
            err->head<3>() = pos_err;
            if (request.mode != IkTaskMode::PositionOnly) {
                const double w_rot = EffectiveRotationWeight(request);
                (*err)[3] = w_rot * request.cfg.rotation_equiv_len * rot_err.x();
                (*err)[4] = w_rot * request.cfg.rotation_equiv_len * rot_err.y();
                (*err)[5] = w_rot * request.cfg.rotation_equiv_len * rot_err.z();
            }

            if (metrics != nullptr) {
                metrics->pos_err_m = pos_err.norm();
                metrics->rot_err_rad = rot_err.norm();
            }
            return err->allFinite();
        };

        Eigen::VectorXd q = mapper_.ClampToJointLimits(q_start);
        Eigen::VectorXd best_q = q;
        Eigen::VectorXd e;
        KinematicErrorMetrics metrics;
        if (!compute_error(q, &e, &metrics)) {
            return false;
        }

        double best_cost = e.squaredNorm();
        KinematicErrorMetrics best_metrics = metrics;

        const double lambda = std::max(1e-6, std::min(request.cfg.lambda_max, std::max(request.cfg.lambda_min, 1e-3)));
        const double fd_eps = 1e-6;
        const int fallback_iters_cap = (request.cfg.numeric_fallback_max_iters > 0)
                                           ? request.cfg.numeric_fallback_max_iters
                                           : request.cfg.max_iters;
        const int max_iters =
            std::max(20, std::min(std::max(40, fallback_iters_cap),
                                  std::max(40, request.cfg.max_iters)));

        for (int iter = 0; iter < max_iters; ++iter) {
            out->iterations = std::max(out->iterations, iter + 1);

            const bool hard_converged = IsConverged(request, metrics, false);
            const bool soft_converged = request.cfg.allow_soft_success && IsConverged(request, metrics, true);
            if (hard_converged || soft_converged) {
                out->ok = true;
                out->fail_code = IkFailCode::None;
                out->reason = hard_converged ? "ok" : "soft_ok";
                out->q_solution_model = QModel(q);
                out->q_best_model = QModel(q);
                out->best_metrics = metrics;
                out->final_metrics = metrics;
                return true;
            }

            Eigen::MatrixXd J(e.size(), dof);
            for (int i = 0; i < dof; ++i) {
                Eigen::VectorXd qp = q;
                Eigen::VectorXd qm = q;
                qp[i] += fd_eps;
                qm[i] -= fd_eps;
                qp = mapper_.ClampToJointLimits(qp);
                qm = mapper_.ClampToJointLimits(qm);

                Eigen::VectorXd ep;
                Eigen::VectorXd em;
                if (!compute_error(qp, &ep, nullptr) || !compute_error(qm, &em, nullptr) ||
                    ep.size() != e.size() || em.size() != e.size()) {
                    return false;
                }
                J.col(i) = (ep - em) / std::max(1e-12, (qp[i] - qm[i]));
            }

            const Eigen::MatrixXd H = J.transpose() * J + lambda * Eigen::MatrixXd::Identity(dof, dof);
            const Eigen::VectorXd g = J.transpose() * e;
            Eigen::VectorXd dq = -H.ldlt().solve(g);
            if (!dq.allFinite()) {
                return false;
            }
            dq = ClampNorm(dq, request.cfg.max_step_norm);
            if (dq.norm() <= 1e-12) {
                break;
            }

            bool accepted = false;
            for (int ls = 0; ls < std::max(4, request.cfg.max_line_search_steps); ++ls) {
                const double alpha = std::pow(0.5, ls);
                Eigen::VectorXd q_trial = mapper_.ClampToJointLimits(q + alpha * dq);
                Eigen::VectorXd e_trial;
                KinematicErrorMetrics m_trial;
                if (!compute_error(q_trial, &e_trial, &m_trial)) {
                    continue;
                }
                const double trial_cost = e_trial.squaredNorm();
                if (trial_cost + 1e-12 < best_cost) {
                    accepted = true;
                    q = q_trial;
                    e = e_trial;
                    metrics = m_trial;
                    best_cost = trial_cost;
                    best_q = q_trial;
                    best_metrics = m_trial;
                    break;
                }
            }

            if (!accepted) {
                break;
            }
        }

        out->q_solution_model = QModel(best_q);
        out->q_best_model = QModel(best_q);
        out->best_metrics = best_metrics;
        out->final_metrics = best_metrics;
        if (IsConverged(request, best_metrics, false) ||
            (request.cfg.allow_soft_success && IsConverged(request, best_metrics, true))) {
            out->ok = true;
            out->fail_code = IkFailCode::None;
            out->reason = "numeric_fallback";
            return true;
        }
        if (error) {
            *error = failure_reason;
        }
        return false;
    };

    Eigen::VectorXd q_ref;
    std::string validate_error;
    if (!ValidateRequest(mapper_, diff_kin_, request, &q_ref, &validate_error)) {
        return finalize_failure(IkFailCode::InvalidRequest, validate_error);
    }

    if (request.q_seed_model.size() != mapper_.dof()) {
        return finalize_failure(IkFailCode::InvalidRequest,
                                "IK seed size does not match mapper dof.");
    }

    Eigen::VectorXd q = mapper_.ClampToJointLimits(request.q_seed_model.v);
    q_ref = mapper_.ClampToJointLimits(q_ref);

    double best_cost = std::numeric_limits<double>::infinity();

    auto try_boundary_seed_retry = [&](const std::string& failure_reason) -> bool {
        if (g_ik_seed_retry_depth > 0) {
            return false;
        }
        if (!GetEnvBoolOrDefault("ROBOT_IK_SEED_RETRY_ENABLE", true)) {
            return false;
        }
        if (request.mode == IkTaskMode::PositionOnly) {
            return false;
        }
        if (!std::isfinite(out->best_metrics.pos_err_m) || !std::isfinite(out->best_metrics.rot_err_rad)) {
            return false;
        }

        const double eps_pos = std::max(1e-9, request.cfg.eps_pos);
        const double eps_rot = std::max(1e-9, request.cfg.eps_rot);
        const double pos_ratio = out->best_metrics.pos_err_m / eps_pos;
        const double rot_ratio = out->best_metrics.rot_err_rad / eps_rot;
        // Retry only for near-boundary failures to avoid wasting time on
        // clearly infeasible targets.
        if (!(pos_ratio <= 1.8 && rot_ratio <= 2.6)) {
            return false;
        }

        std::vector<Eigen::VectorXd> retry_seeds;
        retry_seeds.reserve(3);
        retry_seeds.push_back(out->q_best_model.v);
        if (q_ref.size() == mapper_.dof() && q_ref.allFinite()) {
            retry_seeds.push_back(mapper_.ClampToJointLimits(0.5 * (out->q_best_model.v + q_ref)));
            retry_seeds.push_back(q_ref);
        }

        for (std::size_t i = 0; i < retry_seeds.size(); ++i) {
            const Eigen::VectorXd& seed = retry_seeds[i];
            if (seed.size() != mapper_.dof() || !seed.allFinite()) {
                continue;
            }

            IkRequest retry_request = request;
            retry_request.q_seed_model = QModel(mapper_.ClampToJointLimits(seed));
            retry_request.q_ref_model = q_ref;
            retry_request.cfg.max_iters =
                std::max(request.cfg.max_iters, request.cfg.max_iters + std::max(40, request.cfg.max_iters / 2));
            retry_request.cfg.enable_numeric_fallback = true;
            retry_request.cfg.max_line_search_steps =
                std::max(retry_request.cfg.max_line_search_steps, request.cfg.max_line_search_steps + 2);

            IkResult retry_out;
            std::string retry_error;
            ++g_ik_seed_retry_depth;
            const bool retry_ok = Solve(retry_request, &retry_out, &retry_error);
            --g_ik_seed_retry_depth;
            if (retry_ok) {
                *out = retry_out;
                if (out->reason.empty() || out->reason == "ok") {
                    out->reason = "seed_retry_ok";
                } else {
                    out->reason = "seed_retry_" + out->reason;
                }
                return true;
            }
        }
        if (error && error->empty()) {
            *error = failure_reason;
        }
        return false;
    };

    auto update_best = [&](const Eigen::VectorXd& q_candidate,
                           const DifferentialKinematicsState& state,
                           const JacobianConditionMetrics& condition,
                           double cost) {
        if (cost < best_cost) {
            best_cost = cost;
            out->best_metrics = state.metrics;
            out->best_condition = condition;
            out->q_best_model = QModel(q_candidate);
        }
    };

    for (int iter = 0; iter < request.cfg.max_iters; ++iter) {
        out->iterations = iter + 1;

        DifferentialKinematicsState state;
        std::string state_error;
        if (!diff_kin_.ComputeTaskStateLocal(QModel(q), request.target_tcp, &state, &state_error)) {
            return finalize_failure(IkFailCode::NumericFailure, state_error);
        }
        if (!std::isfinite(out->best_metrics.pos_err_m) || !std::isfinite(out->best_metrics.rot_err_rad)) {
            out->q_best_model = QModel(q);
            out->best_metrics = state.metrics;
            out->best_condition = JacobianConditionMetrics();
        }
        out->final_metrics = state.metrics;

        Eigen::MatrixXd Jw;
        Eigen::VectorXd ew;
        JacobianConditionMetrics condition;
        double sigma_for_lambda = 0.0;
        std::string weighted_error;
        if (!BuildWeightedTask(request,
                               state,
                               &Jw,
                               &ew,
                               &sigma_for_lambda,
                               &condition,
                               singularity_analyzer_,
                               &weighted_error)) {
            return finalize_failure(IkFailCode::NumericFailure, weighted_error);
        }
        if (Jw.cols() != q.size()) {
            return finalize_failure(IkFailCode::UnsupportedConfigurationSpace,
                                    "IK solver expects nq == nv for the current model.");
        }

        out->final_metrics = state.metrics;
        out->final_condition = condition;
        const double current_cost = ComputeCost(ew);
        update_best(q, state, condition, current_cost);

        const bool hard_converged = IsConverged(request, state.metrics, false);
        const bool soft_converged = request.cfg.allow_soft_success && IsConverged(request, state.metrics, true);
        if (hard_converged || soft_converged) {
            out->ok = true;
            out->fail_code = IkFailCode::None;
            out->reason = hard_converged ? "ok" : "soft_ok";
            out->q_solution_model = QModel(q);
            out->q_best_model = QModel(q);
            out->best_metrics = state.metrics;
            out->best_condition = condition;
            out->final_metrics = state.metrics;
            out->final_condition = condition;
            return true;
        }

        const double base_lambda = ChooseLambda(request.cfg, sigma_for_lambda);
        const int max_ls = request.cfg.enable_line_search ? std::max(1, request.cfg.max_line_search_steps) : 1;
        const int max_damping_retries =
            (sigma_for_lambda < request.cfg.sigma_thr) ? 8 : 6;

        bool accepted = false;
        Eigen::VectorXd q_next = q;
        double lambda = base_lambda;
        std::string last_step_error = "Line search failed to find a descent step.";

        for (int damp_try = 0; damp_try < max_damping_retries && !accepted; ++damp_try) {
            Eigen::VectorXd dq_task;
            Eigen::MatrixXd J_pinv;
            std::string dls_error;
            if (!SolveDampedLeastSquares(Jw,
                                         ew,
                                         lambda,
                                         request.cfg.svd_tol,
                                         &dq_task,
                                         &J_pinv,
                                         &dls_error)) {
                last_step_error = dls_error;
                if (lambda >= request.cfg.lambda_max - 1e-15) {
                    break;
                }
                lambda = std::min(request.cfg.lambda_max, std::max(lambda * 4.0, lambda + 1e-6));
                continue;
            }

            Eigen::VectorXd bias = request.cfg.nullspace_ref_gain * (q_ref - q) +
                                   request.cfg.nullspace_limit_gain *
                                       ComputeLimitAvoidanceBias(mapper_, q, request.cfg.joint_limit_avoidance_band);
            bias = ClampNorm(bias, request.cfg.nullspace_max_step);

            const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(q.size(), q.size());
            Eigen::VectorXd dq = dq_task + (I - J_pinv * Jw) * bias;
            dq *= request.cfg.gain;
            const double sigma_ratio =
                (request.cfg.sigma_thr > 1e-12) ? Clamp(sigma_for_lambda / request.cfg.sigma_thr, 0.0, 1.0) : 1.0;
            const double singular_cap_scale =
                (request.mode == IkTaskMode::Full6D) ? (0.55 + 0.45 * sigma_ratio)
                                                     : (0.35 + 0.65 * sigma_ratio);
            const double damping_cap_scale = std::pow(0.78, static_cast<double>(damp_try));
            const double local_step_cap =
                std::max(0.01, request.cfg.max_step_norm * singular_cap_scale * damping_cap_scale);
            dq = ClampNorm(dq, local_step_cap);

            if (!dq.allFinite() || dq.norm() <= 1e-14) {
                last_step_error = "IK step became zero or non-finite before convergence.";
                if (lambda >= request.cfg.lambda_max - 1e-15) {
                    break;
                }
                lambda = std::min(request.cfg.lambda_max, std::max(lambda * 4.0, lambda + 1e-6));
                continue;
            }

            double alpha_cap = 1.0;
            std::string step_error;
            if (request.cfg.enforce_joint_limits &&
                !EnforceJointLimitStep(mapper_, q, dq, &alpha_cap, &step_error)) {
                return finalize_failure(IkFailCode::JointLimitViolation, step_error);
            }
            if (alpha_cap <= 0.0) {
                last_step_error = "No admissible step exists within hard joint limits.";
                if (lambda >= request.cfg.lambda_max - 1e-15) {
                    break;
                }
                lambda = std::min(request.cfg.lambda_max, std::max(lambda * 4.0, lambda + 1e-6));
                continue;
            }

            double best_trial_cost = std::numeric_limits<double>::infinity();
            DifferentialKinematicsState best_trial_state;
            JacobianConditionMetrics best_trial_condition;
            bool have_best_trial = false;

            const int local_max_ls =
                request.cfg.enable_line_search ? std::max(max_ls, max_ls + 2 * damp_try) : 1;
            const double local_min_alpha =
                request.cfg.enable_line_search
                    ? std::max(1.0 / 4096.0,
                               request.cfg.min_alpha * std::pow(0.5, static_cast<double>(damp_try)))
                    : 1.0;
            for (int ls = 0; ls < local_max_ls; ++ls) {
                double alpha = request.cfg.enable_line_search ? std::pow(request.cfg.line_search_shrink, ls) : 1.0;
                alpha = std::min(alpha, alpha_cap);
                if (alpha < local_min_alpha) {
                    continue;
                }

                const Eigen::VectorXd q_trial = q + alpha * dq;
                DifferentialKinematicsState trial_state;
                std::string trial_error;
                if (!diff_kin_.ComputeTaskStateLocal(QModel(q_trial), request.target_tcp, &trial_state, &trial_error)) {
                    continue;
                }

                JacobianConditionMetrics trial_condition;
                Eigen::MatrixXd trial_Jw;
                Eigen::VectorXd trial_ew;
                double trial_sigma = 0.0;
                std::string unused_error;
                if (!BuildWeightedTask(request,
                                       trial_state,
                                       &trial_Jw,
                                       &trial_ew,
                                       &trial_sigma,
                                       &trial_condition,
                                       singularity_analyzer_,
                                       &unused_error)) {
                    last_step_error = unused_error.empty()
                                          ? "Trial weighted task evaluation failed during line search."
                                          : (std::string("Trial weighted task evaluation failed during line search: ") +
                                             unused_error);
                    continue;
                }

                const double trial_cost = ComputeCost(trial_ew);
                const bool converged = IsConverged(request, trial_state.metrics, false) ||
                                       (request.cfg.allow_soft_success && IsConverged(request, trial_state.metrics, true));
                const bool improves_strict = trial_cost <= (current_cost - request.cfg.min_cost_improve);
                const bool improves_weak = trial_cost + 1e-15 < current_cost;
                const bool singular_progress_accept =
                    (request.mode != IkTaskMode::Full6D) &&
                    (sigma_for_lambda < std::max(1e-6, request.cfg.sigma_thr)) &&
                    (trial_state.metrics.pos_err_m + 1e-9 < state.metrics.pos_err_m) &&
                    (trial_state.metrics.rot_err_rad <= state.metrics.rot_err_rad + 2.5e-3);

                if (!have_best_trial || trial_cost < best_trial_cost) {
                    have_best_trial = true;
                    best_trial_cost = trial_cost;
                    q_next = q_trial;
                    best_trial_state = trial_state;
                    best_trial_condition = trial_condition;
                }

                if (converged || improves_strict || singular_progress_accept) {
                    accepted = true;
                    update_best(q_trial, trial_state, trial_condition, trial_cost);
                    out->final_metrics = trial_state.metrics;
                    out->final_condition = trial_condition;
                    if (singular_progress_accept && !converged && !improves_strict) {
                        last_step_error = "Accepted near-singular progress IK step.";
                    }
                    break;
                }

                if (improves_weak) {
                    last_step_error = "Line search found only weak descent.";
                }
            }

            if (!accepted && have_best_trial && best_trial_cost + 1e-15 < current_cost) {
                accepted = true;
                update_best(q_next, best_trial_state, best_trial_condition, best_trial_cost);
                out->final_metrics = best_trial_state.metrics;
                out->final_condition = best_trial_condition;
                last_step_error = "Accepted weakly improving IK step.";
            }

            if (!accepted) {
                if (lambda >= request.cfg.lambda_max - 1e-15) {
                    break;
                }
                lambda = std::min(request.cfg.lambda_max, std::max(lambda * 4.0, lambda + 1e-6));
            }
        }

        if (!accepted) {
            if (request.cfg.enable_numeric_fallback &&
                try_numeric_fallback(out->q_best_model.v, last_step_error)) {
                return true;
            }
            if (try_boundary_seed_retry(last_step_error)) {
                return true;
            }
            return finalize_failure(IkFailCode::StepRejected, last_step_error);
        }

        q = mapper_.ClampToJointLimits(q_next);
    }

    DifferentialKinematicsState tail_state;
    JacobianConditionMetrics tail_condition;
    bool tail_valid = false;
    std::string tail_error;
    std::string tail_eval_error;
    if (diff_kin_.ComputeTaskStateLocal(QModel(q), request.target_tcp, &tail_state, &tail_error)) {
        Eigen::MatrixXd tail_Jw;
        Eigen::VectorXd tail_ew;
        double tail_sigma = 0.0;
        std::string tail_weighted_error;
        if (BuildWeightedTask(request,
                              tail_state,
                              &tail_Jw,
                              &tail_ew,
                              &tail_sigma,
                              &tail_condition,
                              singularity_analyzer_,
                              &tail_weighted_error)) {
            tail_valid = true;
            out->q_solution_model = QModel(q);
            out->final_metrics = tail_state.metrics;
            out->final_condition = tail_condition;
            update_best(q,
                        tail_state,
                        tail_condition,
                        ComputeCost(tail_ew));
            if (IsConverged(request, tail_state.metrics, false)) {
                out->ok = true;
                out->fail_code = IkFailCode::None;
                out->reason = "ok";
                out->q_best_model = QModel(q);
                out->best_metrics = tail_state.metrics;
                out->best_condition = tail_condition;
                return true;
            }
            if (request.cfg.allow_soft_success && IsConverged(request, tail_state.metrics, true)) {
                out->ok = true;
                out->fail_code = IkFailCode::None;
                out->reason = "soft_ok";
                out->q_best_model = QModel(q);
                out->best_metrics = tail_state.metrics;
                out->best_condition = tail_condition;
                return true;
            }
        } else {
            tail_eval_error = tail_weighted_error;
        }
    } else {
        tail_eval_error = tail_error;
    }

    out->q_solution_model = out->q_best_model;
    out->final_metrics = out->best_metrics;
    out->final_condition = out->best_condition;
    if (request.cfg.allow_soft_success && IsConverged(request, out->best_metrics, true)) {
        out->ok = true;
        out->fail_code = IkFailCode::None;
        out->reason = "soft_ok";
        return true;
    }
    const std::string final_reason =
        tail_valid ? "IK did not converge within max_iters." :
                     (tail_eval_error.empty()
                          ? "IK did not converge within max_iters; final state re-evaluation failed."
                          : (std::string("IK did not converge within max_iters; final state re-evaluation failed: ") +
                             tail_eval_error));
    if (request.cfg.enable_numeric_fallback &&
        try_numeric_fallback(out->q_best_model.v, final_reason)) {
        return true;
    }
    if (try_boundary_seed_retry(final_reason)) {
        return true;
    }
    return finalize_failure(IkFailCode::NotConverged, final_reason);
}

IkResult InverseKinematicsSolver::Solve(const IkRequest& request) const {
    IkResult out;
    std::string error;
    if (!Solve(request, &out, &error) && out.reason.empty()) {
        throw std::runtime_error(error);
    }
    return out;
}

}  // namespace robot
