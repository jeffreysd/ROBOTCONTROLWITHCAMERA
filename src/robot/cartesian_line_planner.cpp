#include "robot/cartesian_line_planner.hpp"

#include <pinocchio/spatial/explog.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace robot {
namespace {

double ComputeIkAttemptCost(const IkResult& result,
                            IkTaskMode mode,
                            double w_rot,
                            double rotation_equiv_len,
                            const Eigen::VectorXd& q_prev,
                            const Eigen::VectorXd* q_prev_prev) {
    const double pos_cost = result.best_metrics.pos_err_m * result.best_metrics.pos_err_m;
    double continuity_cost = 0.0;
    if (result.q_best_model.size() == q_prev.size()) {
        const Eigen::VectorXd q_curr = result.q_best_model.v;
        const Eigen::VectorXd dq = q_curr - q_prev;
        const int dof = static_cast<int>(dq.size());
        const int wrist_begin = std::max(0, dof - 3);
        const double arm_delta_sq = (wrist_begin > 0) ? dq.head(wrist_begin).squaredNorm() : 0.0;
        const double wrist_delta_sq = (dof > wrist_begin) ? dq.tail(dof - wrist_begin).squaredNorm() : 0.0;
        // Keep position-only IK near the previous branch, especially around wrist singularity,
        // to avoid "random wrist spin" when multiple equivalent solutions exist.
        if (mode == IkTaskMode::PositionOnly) {
            continuity_cost = 0.12 * arm_delta_sq + 0.45 * wrist_delta_sq;
        } else {
            continuity_cost = 0.06 * arm_delta_sq + 0.14 * wrist_delta_sq;
        }

        // Second-order continuity and branch-flip penalty:
        // local one-step greedy continuity is not enough for dense cartesian knots and can
        // still produce branch jitter. Penalize curvature and unnecessary sign flips.
        if (q_prev_prev != nullptr && q_prev_prev->size() == q_prev.size()) {
            const Eigen::VectorXd prev_dq = q_prev - *q_prev_prev;
            const Eigen::VectorXd ddq_like = dq - prev_dq;
            const double arm_curv_sq =
                (wrist_begin > 0) ? ddq_like.head(wrist_begin).squaredNorm() : 0.0;
            const double wrist_curv_sq =
                (dof > wrist_begin) ? ddq_like.tail(dof - wrist_begin).squaredNorm() : 0.0;
            if (mode == IkTaskMode::PositionOnly) {
                continuity_cost += 0.10 * arm_curv_sq + 0.28 * wrist_curv_sq;
            } else {
                continuity_cost += 0.05 * arm_curv_sq + 0.12 * wrist_curv_sq;
            }

            const double flip_eps = 1e-2;
            double flip_cost = 0.0;
            for (int j = 0; j < dof; ++j) {
                const double v0 = prev_dq[j];
                const double v1 = dq[j];
                if (std::abs(v0) <= flip_eps || std::abs(v1) <= flip_eps) {
                    continue;
                }
                if (v0 * v1 < 0.0) {
                    const bool wrist_joint = (j >= wrist_begin);
                    if (mode == IkTaskMode::PositionOnly) {
                        flip_cost += wrist_joint ? 0.30 : 0.16;
                    } else {
                        flip_cost += wrist_joint ? 0.16 : 0.08;
                    }
                }
            }
            continuity_cost += flip_cost;
        }
    }
    if (mode == IkTaskMode::PositionOnly) {
        return pos_cost + continuity_cost;
    }
    const double rot_scale = w_rot * ((rotation_equiv_len > 0.0) ? rotation_equiv_len : 1.0);
    const double rot_term = rot_scale * result.best_metrics.rot_err_rad;
    return pos_cost + rot_term * rot_term + continuity_cost;
}

bool AreVectorsClose(const Eigen::VectorXd& a, const Eigen::VectorXd& b, double tol) {
    if (a.size() != b.size()) {
        return false;
    }
    return (a - b).norm() <= tol;
}

bool GetEnvBoolOrDefault(const char* key, bool defv) {
    const char* raw = std::getenv(key);
    if (raw == nullptr || raw[0] == '\0') {
        return defv;
    }
    if (!std::strcmp(raw, "1") || !std::strcmp(raw, "true") || !std::strcmp(raw, "TRUE") ||
        !std::strcmp(raw, "yes") || !std::strcmp(raw, "YES")) {
        return true;
    }
    if (!std::strcmp(raw, "0") || !std::strcmp(raw, "false") || !std::strcmp(raw, "FALSE") ||
        !std::strcmp(raw, "no") || !std::strcmp(raw, "NO")) {
        return false;
    }
    return defv;
}

double GetEnvDoubleOrDefault(const char* key, double defv) {
    const char* raw = std::getenv(key);
    if (raw == nullptr || raw[0] == '\0') {
        return defv;
    }
    const double v = std::atof(raw);
    return std::isfinite(v) ? v : defv;
}

bool ShouldRelaxRigid6DNearSingularity(const JacobianConditionMetrics& cond,
                                       const CartesianLinePlannerConfig& cfg) {
    // Default to strict MoveL behavior: keep rigid 6D constraints unless explicitly allowed.
    if (!GetEnvBoolOrDefault("SIMDIAG_CART_ALLOW_RIGID6D_RELAX", false)) {
        return false;
    }
    const double sigma_relax_thr = std::max(cfg.ik.sigma_thr, 5e-2);
    return cond.sigma_min_full < sigma_relax_thr || cond.sigma_min_pos < sigma_relax_thr;
}

bool HasPlanningBudgetExpired(const CartesianLinePlannerConfig& cfg,
                              const std::chrono::steady_clock::time_point& start_time) {
    if (!(cfg.max_planning_time_ms > 0.0)) {
        return false;
    }
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_time).count();
    return elapsed_ms >= cfg.max_planning_time_ms;
}

bool IsLineSearchFailureReason(const std::string& reason) {
    return reason.find("Line search failed") != std::string::npos ||
           reason.find("line search") != std::string::npos;
}

bool IsRetryableIkFailure(IkFailCode fail_code, const std::string& reason) {
    if (fail_code == IkFailCode::StepRejected || fail_code == IkFailCode::NotConverged) {
        return true;
    }
    if (IsLineSearchFailureReason(reason)) {
        return true;
    }
    return reason.find("IK step became zero") != std::string::npos ||
           reason.find("Trial weighted task evaluation failed") != std::string::npos ||
           reason.find("did not converge") != std::string::npos;
}

bool ShouldUseAggressiveIkRecovery(const CartesianLinePlanRequest& request,
                                   const Eigen::VectorXd& q_prev,
                                   const Eigen::VectorXd& q_ref_model) {
    if (request.cfg.mode != CartesianLineTaskMode::PositionHardFinalPoseClosure ||
        q_prev.size() == 0 || q_ref_model.size() != q_prev.size()) {
        return false;
    }
    return (q_ref_model - q_prev).norm() > 0.5;
}

bool IsSuspiciousIkBranchJump(const Eigen::VectorXd& q_prev,
                              const QModel& q_sol,
                              IkTaskMode mode,
                              bool is_final_waypoint) {
    if (q_prev.size() == 0 || q_sol.size() != q_prev.size()) {
        return false;
    }
    const Eigen::VectorXd dq = q_sol.v - q_prev;
    const double max_abs_step = dq.cwiseAbs().maxCoeff();
    const double l2_step = dq.norm();
    const int dof = static_cast<int>(dq.size());
    const int wrist_begin = std::max(0, dof - 3);
    const double wrist_max_abs =
        (dof > wrist_begin) ? dq.tail(dof - wrist_begin).cwiseAbs().maxCoeff() : 0.0;

    double max_abs_gate = std::max(
        0.05, GetEnvDoubleOrDefault("SIMDIAG_CART_IK_ACCEPT_MAX_ABS_STEP_RAD", 0.42));
    double l2_gate = std::max(
        0.10, GetEnvDoubleOrDefault("SIMDIAG_CART_IK_ACCEPT_MAX_NORM_STEP_RAD", 0.85));
    double wrist_gate = std::max(
        0.05, GetEnvDoubleOrDefault("SIMDIAG_CART_IK_ACCEPT_MAX_WRIST_STEP_RAD", 0.32));

    if (mode != IkTaskMode::Full6D) {
        // Position-only / hold-orientation modes have more branch ambiguity.
        max_abs_gate *= 0.85;
        l2_gate *= 0.80;
        wrist_gate *= 0.80;
    }
    if (!is_final_waypoint) {
        // Intermediate knots should be even more continuity-constrained.
        max_abs_gate *= 0.90;
        l2_gate *= 0.90;
        wrist_gate *= 0.90;
    }

    return (max_abs_step > max_abs_gate) ||
           (l2_step > l2_gate) ||
           (wrist_max_abs > wrist_gate);
}

std::vector<IkConfig> BuildIkRetryConfigs(const CartesianLinePlanRequest& request,
                                          const Eigen::VectorXd& q_prev,
                                          const Eigen::VectorXd& q_ref_model) {
    std::vector<IkConfig> configs;
    configs.push_back(request.cfg.ik);

    if (ShouldUseAggressiveIkRecovery(request, q_prev, q_ref_model)) {
        IkConfig retry = request.cfg.ik;
        retry.enable_line_search = true;
        retry.max_line_search_steps = std::max(retry.max_line_search_steps, 14);
        retry.line_search_shrink = std::min(retry.line_search_shrink, 0.35);
        retry.min_alpha = std::min(retry.min_alpha, 1.0 / 1024.0);
        retry.allow_soft_success = true;
        retry.gain = std::min(retry.gain, 0.30);
        retry.max_step_norm = std::min(retry.max_step_norm, 0.10);
        retry.nullspace_ref_gain = 0.0;
        retry.nullspace_limit_gain = std::min(retry.nullspace_limit_gain, 0.05);
        retry.max_iters = std::min(std::max(retry.max_iters, 240), 360);
        retry.lambda_min = std::max(retry.lambda_min, 1e-4);
        retry.lambda_max = std::max(retry.lambda_max, 2e-1);
        configs.push_back(retry);

        retry = request.cfg.ik;
        retry.enable_line_search = false;
        retry.max_line_search_steps = 1;
        retry.allow_soft_success = true;
        retry.gain = std::min(retry.gain, 0.22);
        retry.max_step_norm = std::min(retry.max_step_norm, 0.08);
        retry.nullspace_ref_gain = 0.0;
        retry.nullspace_limit_gain = std::min(retry.nullspace_limit_gain, 0.04);
        retry.max_iters = std::min(std::max(retry.max_iters, 180), 260);
        retry.lambda_min = std::max(retry.lambda_min, 3e-4);
        retry.lambda_max = std::max(retry.lambda_max, 3e-1);
        configs.push_back(retry);
    } else if (request.cfg.mode == CartesianLineTaskMode::PositionHardFinalPoseClosure &&
               q_prev.size() > 0) {
        IkConfig retry = request.cfg.ik;
        retry.enable_line_search = true;
        retry.max_line_search_steps = std::max(retry.max_line_search_steps, 12);
        retry.line_search_shrink = std::min(retry.line_search_shrink, 0.35);
        retry.min_alpha = std::min(retry.min_alpha, 1.0 / 1024.0);
        retry.allow_soft_success = true;
        retry.gain = std::min(retry.gain, 0.30);
        retry.max_step_norm = std::min(retry.max_step_norm, 0.10);
        retry.nullspace_ref_gain = 0.0;
        retry.nullspace_limit_gain = std::min(retry.nullspace_limit_gain, 0.05);
        retry.max_iters = std::min(std::max(retry.max_iters, 200), 320);
        retry.lambda_min = std::max(retry.lambda_min, 1e-4);
        retry.lambda_max = std::max(retry.lambda_max, 2e-1);
        configs.push_back(retry);

        retry = request.cfg.ik;
        retry.enable_line_search = false;
        retry.max_line_search_steps = 1;
        retry.allow_soft_success = true;
        retry.gain = std::min(retry.gain, 0.24);
        retry.max_step_norm = std::min(retry.max_step_norm, 0.08);
        retry.nullspace_ref_gain = 0.0;
        retry.nullspace_limit_gain = std::min(retry.nullspace_limit_gain, 0.04);
        retry.max_iters = std::min(std::max(retry.max_iters, 140), 240);
        retry.lambda_min = std::max(retry.lambda_min, 3e-4);
        retry.lambda_max = std::max(retry.lambda_max, 3e-1);
        configs.push_back(retry);
    }

    return configs;
}

void SparsifyDenseLinearPath(CartesianPath* path, bool aggressive) {
    if (path == nullptr || path->waypoints.size() < 3) {
        return;
    }

    const std::size_t original_count = path->waypoints.size();
    const double pos_len = path->total_pos_m;
    const double rot_len = path->total_rot_rad;
    const bool ultra_short_path = pos_len <= 0.08 && rot_len <= 0.25;
    const bool short_path = pos_len <= 0.14 && rot_len <= 0.35;
    const bool medium_path = pos_len <= 0.25 && rot_len <= 0.60;
    if (!short_path && !medium_path) {
        return;
    }

    std::size_t target_count = original_count;
    if (ultra_short_path && original_count > 11) {
        if (aggressive) {
            target_count = std::max<std::size_t>(3, std::min<std::size_t>(5, original_count / 8));
        } else {
            target_count = std::max<std::size_t>(4, std::min<std::size_t>(6, original_count / 7));
        }
    } else if (short_path && original_count > 15) {
        if (aggressive) {
            target_count = std::max<std::size_t>(4, std::min<std::size_t>(6, original_count / 7));
        } else {
            target_count = std::max<std::size_t>(6, std::min<std::size_t>(8, original_count / 6));
        }
    } else if (medium_path && original_count > 21) {
        if (aggressive) {
            target_count = std::max<std::size_t>(8, std::min<std::size_t>(12, original_count / 5));
        } else {
            target_count = std::max<std::size_t>(10, std::min<std::size_t>(16, original_count / 4));
        }
    }
    if (target_count >= original_count || target_count < 2) {
        return;
    }

    std::vector<CartesianWaypoint> sparse;
    sparse.reserve(target_count);
    sparse.push_back(path->waypoints.front());
    const double denom = static_cast<double>(target_count - 1);
    for (std::size_t idx = 1; idx + 1 < target_count; ++idx) {
        const double alpha = static_cast<double>(idx) / denom;
        const std::size_t source_idx =
            static_cast<std::size_t>(std::llround(alpha * static_cast<double>(original_count - 1)));
        sparse.push_back(path->waypoints[std::min(source_idx, original_count - 2)]);
    }
    sparse.push_back(path->waypoints.back());

    std::sort(sparse.begin(), sparse.end(), [](const CartesianWaypoint& a, const CartesianWaypoint& b) {
        return a.s < b.s;
    });
    sparse.erase(std::unique(sparse.begin(), sparse.end(), [](const CartesianWaypoint& a, const CartesianWaypoint& b) {
                     return std::abs(a.s - b.s) <= 1e-12;
                 }),
                 sparse.end());
    if (sparse.size() >= 2) {
        path->waypoints.swap(sparse);
    }
}

}  // namespace

CartesianLinePlanner::CartesianLinePlanner(const JointSpaceMapper& mapper,
                                           const ForwardKinematicsService& fk,
                                           const InverseKinematicsSolver& ik_solver,
                                           const SingularityAnalyzer& singularity_analyzer,
                                           const CartesianInterpolator& interpolator)
    : mapper_(mapper),
      fk_(fk),
      ik_solver_(ik_solver),
      singularity_analyzer_(singularity_analyzer),
      interpolator_(interpolator) {}

bool CartesianLinePlanner::ValidateRequest(const JointSpaceMapper& mapper,
                                           const CartesianLinePlanRequest& request,
                                           Eigen::VectorXd* q_ref_model,
                                           std::string* error) {
    if (q_ref_model == nullptr) {
        if (error) {
            *error = "ValidateRequest output pointer is null.";
        }
        return false;
    }
    if (!request.q_start_model.allFinite()) {
        if (error) {
            *error = "q_start_model contains non-finite values.";
        }
        return false;
    }
    if (!mapper.CheckJointVector(request.q_start_model.v, error)) {
        return false;
    }
    if (!mapper.IsWithinJointLimits(request.q_start_model.v, 0.0, error)) {
        return false;
    }
    if (!(request.cfg.max_subdivide_depth >= 0)) {
        if (error) {
            *error = "CartesianLinePlannerConfig.max_subdivide_depth must be >= 0.";
        }
        return false;
    }
    if (!(request.cfg.max_seed_candidates > 0)) {
        if (error) {
            *error = "CartesianLinePlannerConfig.max_seed_candidates must be > 0.";
        }
        return false;
    }
    if (!(request.cfg.seed_perturbation_rad >= 0.0) || !std::isfinite(request.cfg.seed_perturbation_rad)) {
        if (error) {
            *error = "CartesianLinePlannerConfig.seed_perturbation_rad must be finite and >= 0.";
        }
        return false;
    }
    if (!(request.cfg.path_pos_tolerance_m > 0.0) || !(request.cfg.path_rot_tolerance_rad > 0.0)) {
        if (error) {
            *error = "Path validation tolerances must be > 0.";
        }
        return false;
    }

    if (request.q_ref_model.size() == 0) {
        JointLimits limits = mapper.limits();
        const bool usable_center = limits.q_min.size() == mapper.dof() &&
                                   limits.q_max.size() == mapper.dof() &&
                                   limits.q_min.allFinite() && limits.q_max.allFinite();
        if (usable_center) {
            *q_ref_model = 0.5 * (limits.q_min + limits.q_max);
        } else {
            *q_ref_model = request.q_start_model.v;
        }
    } else {
        if (!mapper.CheckJointVector(request.q_ref_model, error)) {
            return false;
        }
        *q_ref_model = request.q_ref_model;
    }
    *q_ref_model = mapper.ClampToJointLimits(*q_ref_model);
    return true;
}

IkTaskMode CartesianLinePlanner::ResolveIkTaskMode(CartesianLineTaskMode mode,
                                                   double s_target,
                                                   bool is_final_waypoint) {
    (void)s_target;
    switch (mode) {
        case CartesianLineTaskMode::PositionHardFinalPoseClosure:
            if (is_final_waypoint) {
                return IkTaskMode::Full6D;
            }
            return IkTaskMode::HoldOrientation;
        case CartesianLineTaskMode::Rigid6D:
        default:
            return IkTaskMode::Full6D;
    }
}

bool CartesianLinePlanner::GenerateSeedCandidates(const Eigen::VectorXd& q_prev,
                                                  const Eigen::VectorXd& q_ref_model,
                                                  const CartesianLinePlannerConfig& cfg,
                                                  std::vector<Eigen::VectorXd>* seeds,
                                                  std::string* error) const {
    if (seeds == nullptr) {
        if (error) {
            *error = "GenerateSeedCandidates output pointer is null.";
        }
        return false;
    }
    seeds->clear();

    auto push_unique = [&](const Eigen::VectorXd& q_candidate) {
        Eigen::VectorXd q_clamped;
        std::string clamp_error;
        if (!mapper_.ClampToJointLimits(q_candidate, &q_clamped, &clamp_error)) {
            return;
        }
        for (const Eigen::VectorXd& existing : *seeds) {
            if (AreVectorsClose(existing, q_clamped, 1e-10)) {
                return;
            }
        }
        seeds->push_back(q_clamped);
    };

    push_unique(q_prev);

    if (cfg.enable_vmin_seed_candidates && static_cast<int>(seeds->size()) < cfg.max_seed_candidates) {
        JacobianConditionMetrics cond;
        std::string sigma_error;
        if (singularity_analyzer_.AnalyzeTcpJacobian(QModel(q_prev),
                                                     cfg.ik.rotation_equiv_len,
                                                     &cond,
                                                     &sigma_error)) {
            const Eigen::VectorXd vmin = cond.vmin_full;
            if (vmin.size() == q_prev.size() && cfg.seed_perturbation_rad > 0.0) {
                push_unique(q_prev + cfg.seed_perturbation_rad * vmin);
                if (static_cast<int>(seeds->size()) < cfg.max_seed_candidates) {
                    push_unique(q_prev - cfg.seed_perturbation_rad * vmin);
                }
                if (static_cast<int>(seeds->size()) < cfg.max_seed_candidates) {
                    push_unique(q_prev + 2.0 * cfg.seed_perturbation_rad * vmin);
                }
                if (static_cast<int>(seeds->size()) < cfg.max_seed_candidates) {
                    push_unique(q_prev - 2.0 * cfg.seed_perturbation_rad * vmin);
                }
                Eigen::Index dominant = 0;
                if (vmin.size() > 0) {
                    vmin.cwiseAbs().maxCoeff(&dominant);
                    Eigen::VectorXd sparse = Eigen::VectorXd::Zero(q_prev.size());
                    sparse[dominant] = (vmin[dominant] >= 0.0) ? 1.0 : -1.0;
                    if (static_cast<int>(seeds->size()) < cfg.max_seed_candidates) {
                        push_unique(q_prev + cfg.seed_perturbation_rad * sparse);
                    }
                    if (static_cast<int>(seeds->size()) < cfg.max_seed_candidates) {
                        push_unique(q_prev - cfg.seed_perturbation_rad * sparse);
                    }
                }
            }
        }
    }

    if (static_cast<int>(seeds->size()) < cfg.max_seed_candidates &&
        q_ref_model.size() == q_prev.size()) {
        const Eigen::VectorXd q_ref_delta = q_ref_model - q_prev;
        const double delta_norm = q_ref_delta.norm();
        if (delta_norm > 1e-12 && cfg.seed_perturbation_rad > 0.0) {
            const Eigen::VectorXd dir = q_ref_delta / delta_norm;
            push_unique(q_prev + cfg.seed_perturbation_rad * dir);
            if (static_cast<int>(seeds->size()) < cfg.max_seed_candidates) {
                push_unique(q_prev - cfg.seed_perturbation_rad * dir);
            }
        }
    }

    if (static_cast<int>(seeds->size()) < cfg.max_seed_candidates && cfg.seed_perturbation_rad > 0.0) {
        std::vector<int> joint_order;
        joint_order.reserve(static_cast<std::size_t>(q_prev.size()));
        for (int j = static_cast<int>(q_prev.size()) - 1; j >= 0; --j) {
            joint_order.push_back(j);
        }
        for (int j = 0; j < q_prev.size(); ++j) {
            if (std::find(joint_order.begin(), joint_order.end(), j) == joint_order.end()) {
                joint_order.push_back(j);
            }
        }

        const std::array<double, 3> sparse_scales{{1.0, 2.0, 3.0}};
        for (double scale : sparse_scales) {
            for (int joint : joint_order) {
                if (static_cast<int>(seeds->size()) >= cfg.max_seed_candidates) {
                    break;
                }
                Eigen::VectorXd sparse = Eigen::VectorXd::Zero(q_prev.size());
                sparse[joint] = scale * cfg.seed_perturbation_rad;
                push_unique(q_prev + sparse);
                if (static_cast<int>(seeds->size()) >= cfg.max_seed_candidates) {
                    break;
                }
                push_unique(q_prev - sparse);
            }
            if (static_cast<int>(seeds->size()) >= cfg.max_seed_candidates) {
                break;
            }
        }
    }

    if (static_cast<int>(seeds->size()) < cfg.max_seed_candidates) {
        push_unique(q_ref_model);
    }

    if (static_cast<int>(seeds->size()) > cfg.max_seed_candidates) {
        seeds->resize(static_cast<std::size_t>(cfg.max_seed_candidates));
    }

    if (seeds->empty()) {
        if (error) {
            *error = "No valid IK seed candidates were generated.";
        }
        return false;
    }
    return true;
}

bool CartesianLinePlanner::TrySolveKnot(const CartesianLinePlanRequest& request,
                                        const Eigen::VectorXd& q_prev,
                                        const Eigen::VectorXd* q_prev_prev,
                                        const pinocchio::SE3& target_pose,
                                        double s_target,
                                        bool is_final_waypoint,
                                        const Eigen::VectorXd& q_ref_model,
                                        const std::chrono::steady_clock::time_point& start_time,
                                        CartesianLinePlanReport* report,
                                        KnotAttemptResult* out,
                                        std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "TrySolveKnot output pointer is null.";
        }
        return false;
    }
    *out = KnotAttemptResult();

    Eigen::VectorXd seed_ref_model = q_ref_model;
    if (request.cfg.mode == CartesianLineTaskMode::PositionHardFinalPoseClosure) {
        // For long cartesian translation, bias seeds around the last accepted joint state instead
        // of a distant global reference to reduce early line-search failures.
        const double q_ref_gap =
            (q_ref_model.size() == q_prev.size()) ? (q_ref_model - q_prev).norm() : std::numeric_limits<double>::infinity();
        if (q_ref_gap > 0.5) {
            seed_ref_model = q_prev;
        }
    }

    std::vector<Eigen::VectorXd> seeds;
    if (!GenerateSeedCandidates(q_prev, seed_ref_model, request.cfg, &seeds, error)) {
        out->reason = (error != nullptr) ? *error : "seed_generation_failed";
        return false;
    }
    // Add a one-step predictive seed from previous tangent to keep branch continuity.
    if (q_prev_prev != nullptr && q_prev_prev->size() == q_prev.size()) {
        Eigen::VectorXd q_pred = q_prev + (q_prev - *q_prev_prev);
        Eigen::VectorXd q_pred_clamped;
        std::string clamp_error;
        if (mapper_.ClampToJointLimits(q_pred, &q_pred_clamped, &clamp_error)) {
            bool duplicated = false;
            for (const Eigen::VectorXd& s : seeds) {
                if (AreVectorsClose(s, q_pred_clamped, 1e-10)) {
                    duplicated = true;
                    break;
                }
            }
            if (!duplicated) {
                seeds.insert(seeds.begin(), q_pred_clamped);
                if (static_cast<int>(seeds.size()) > request.cfg.max_seed_candidates) {
                    seeds.resize(static_cast<std::size_t>(request.cfg.max_seed_candidates));
                }
            }
        }
    }
    if (report != nullptr) {
        report->num_seed_candidates_generated += static_cast<int>(seeds.size());
    }

    IkTaskMode mode = ResolveIkTaskMode(request.cfg.mode, s_target, is_final_waypoint);
    if (!is_final_waypoint &&
        mode == IkTaskMode::HoldOrientation &&
        request.cfg.mode == CartesianLineTaskMode::PositionHardFinalPoseClosure &&
        GetEnvBoolOrDefault("SIMDIAG_CART_ALLOW_INTERMEDIATE_POSONLY_RELAX", false)) {
        JacobianConditionMetrics cond;
        std::string sigma_error;
        if (singularity_analyzer_.AnalyzeTcpJacobian(QModel(q_prev),
                                                     request.cfg.ik.rotation_equiv_len,
                                                     &cond,
                                                     &sigma_error)) {
            const double sigma_relax_thr = std::max(request.cfg.ik.sigma_thr, 8e-2);
            if (cond.sigma_min_full < sigma_relax_thr) {
                mode = IkTaskMode::PositionOnly;
            }
        }
    }
    if (is_final_waypoint &&
        mode == IkTaskMode::Full6D &&
        request.cfg.mode == CartesianLineTaskMode::PositionHardFinalPoseClosure &&
        GetEnvBoolOrDefault("SIMDIAG_CART_ALLOW_FINAL_POSONLY_RELAX", false)) {
        JacobianConditionMetrics cond;
        std::string sigma_error;
        pinocchio::SE3 prev_pose = pinocchio::SE3::Identity();
        std::string prev_fk_error;
        if (singularity_analyzer_.AnalyzeTcpJacobian(QModel(q_prev),
                                                     request.cfg.ik.rotation_equiv_len,
                                                     &cond,
                                                     &sigma_error) &&
            fk_.ComputeTcpPose(QModel(q_prev), &prev_pose, &prev_fk_error)) {
            const double sigma_relax_thr = std::max(request.cfg.ik.sigma_thr, 8e-2);
            const double rot_to_target =
                pinocchio::log3(prev_pose.rotation().transpose() * target_pose.rotation()).norm();
            // For near-singular translation-dominant endpoints, allow position-only final IK.
            if (rot_to_target <= 0.20 &&
                (cond.sigma_min_full < sigma_relax_thr ||
                 cond.sigma_min_pos < std::max(1e-3, 0.8 * sigma_relax_thr))) {
                mode = IkTaskMode::PositionOnly;
            }
        }
    }
    if (mode == IkTaskMode::PositionOnly &&
        request.cfg.mode == CartesianLineTaskMode::PositionHardFinalPoseClosure &&
        seeds.size() > 8) {
        std::stable_sort(seeds.begin(), seeds.end(),
                         [&](const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
                             return (a - q_prev).squaredNorm() < (b - q_prev).squaredNorm();
                         });
        seeds.resize(8);
    }
    // Evaluate nearest seeds first to keep runtime bounded and favor local branch continuity.
    std::stable_sort(seeds.begin(), seeds.end(),
                     [&](const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
                         return (a - q_prev).squaredNorm() < (b - q_prev).squaredNorm();
                     });
    if (request.cfg.mode == CartesianLineTaskMode::PositionHardFinalPoseClosure &&
        seeds.size() > 10) {
        seeds.resize(10);
    }
    const double w_rot = (mode == IkTaskMode::PositionOnly) ? 0.0 : request.cfg.ik.w_rot;
    const bool global_seed_selection =
        GetEnvBoolOrDefault("SIMDIAG_CART_IK_GLOBAL_SELECT", false);
    double best_cost = std::numeric_limits<double>::infinity();
    std::string best_reason = "IK failed for all seed candidates.";
    bool have_success = false;
    double best_success_cost = std::numeric_limits<double>::infinity();
    IkResult best_success_ik;
    const std::vector<IkConfig> retry_cfgs = BuildIkRetryConfigs(request, q_prev, q_ref_model);

    constexpr std::size_t kPostSuccessSeedBudget = 6;
    for (std::size_t seed_idx = 0; seed_idx < seeds.size(); ++seed_idx) {
        const Eigen::VectorXd& seed = seeds[seed_idx];
        if (HasPlanningBudgetExpired(request.cfg, start_time)) {
            if (have_success) {
                break;
            }
            out->reason = "Cartesian line planner timeout.";
            if (error) {
                *error = out->reason;
            }
            return false;
        }
        bool saw_retryable_failure = false;
        bool timeout_while_having_success = false;
        for (std::size_t cfg_idx = 0; cfg_idx < retry_cfgs.size(); ++cfg_idx) {
            if (have_success && cfg_idx > 0) {
                break;
            }
            if (HasPlanningBudgetExpired(request.cfg, start_time)) {
                if (have_success) {
                    timeout_while_having_success = true;
                    break;
                }
                out->reason = "Cartesian line planner timeout.";
                if (error) {
                    *error = out->reason;
                }
                return false;
            }
            if (cfg_idx > 0 && !saw_retryable_failure) {
                break;
            }
            if (report != nullptr) {
                report->num_ik_calls++;
            }
            IkRequest ik_req;
            ik_req.q_seed_model = QModel(seed);
            ik_req.q_ref_model = q_prev;
            ik_req.target_tcp = target_pose;
            ik_req.mode = mode;
            ik_req.cfg = retry_cfgs[cfg_idx];

            IkResult ik_res;
            std::string ik_error;
            const bool ok = ik_solver_.Solve(ik_req, &ik_res, &ik_error);
            const double cost = ComputeIkAttemptCost(ik_res,
                                                     mode,
                                                     w_rot,
                                                     request.cfg.ik.rotation_equiv_len,
                                                     q_prev,
                                                     q_prev_prev);
            if (cost < best_cost) {
                best_cost = cost;
                out->best_ik = ik_res;
                best_reason = ik_res.reason.empty() ? ik_error : ik_res.reason;
            }
            if (ok && ik_res.ok) {
                const bool suspicious_jump =
                    IsSuspiciousIkBranchJump(q_prev, ik_res.q_solution_model, mode, is_final_waypoint);
                if (!global_seed_selection && !suspicious_jump) {
                    out->ok = true;
                    out->q_solution = ik_res.q_solution_model;
                    out->best_ik = ik_res;
                    out->reason = "ok";
                    return true;
                }
                if (!have_success || cost < best_success_cost) {
                    have_success = true;
                    best_success_cost = cost;
                    best_success_ik = ik_res;
                }
                // Large one-step jumps are treated as branch-jump candidates:
                // keep searching nearby seeds and choose the lowest continuity cost.
                break;
            }
            const std::string fail_reason = ik_res.reason.empty() ? ik_error : ik_res.reason;
            if (IsRetryableIkFailure(ik_res.fail_code, fail_reason)) {
                saw_retryable_failure = true;
            }
        }
        if (timeout_while_having_success) {
            break;
        }
        if (have_success && (seed_idx + 1) >= kPostSuccessSeedBudget) {
            break;
        }
    }

    if (have_success) {
        out->ok = true;
        out->q_solution = best_success_ik.q_solution_model;
        out->best_ik = best_success_ik;
        out->reason = "ok";
        return true;
    }

    out->reason = best_reason;
    if (error) {
        *error = best_reason;
    }
    return false;
}

bool CartesianLinePlanner::AppendSolvedWaypoint(const pinocchio::SE3& reference_pose,
                                                double s,
                                                const Eigen::VectorXd& q_solution,
                                                SegmentSolveContext* ctx,
                                                std::string* error) const {
    if (ctx == nullptr || ctx->result == nullptr || ctx->report == nullptr) {
        if (error) {
            *error = "AppendSolvedWaypoint received null context.";
        }
        return false;
    }

    CartesianWaypoint wp;
    wp.s = s;
    wp.pose = reference_pose;
    ctx->result->reference_path.waypoints.push_back(wp);
    ctx->result->joint_path.q_knots.push_back(QModel(q_solution));
    ctx->report->num_solved_waypoints = static_cast<int>(ctx->result->joint_path.q_knots.size());
    return true;
}

bool CartesianLinePlanner::SolveSegmentRecursive(const pinocchio::SE3& start_pose,
                                                 const pinocchio::SE3& target_pose,
                                                 double s_start,
                                                 double s_target,
                                                 int depth,
                                                 SegmentSolveContext* ctx,
                                                 std::string* error) const {
    if (ctx == nullptr || ctx->result == nullptr || ctx->report == nullptr) {
        if (error) {
            *error = "SolveSegmentRecursive received null context.";
        }
        return false;
    }
    if (ctx->result->joint_path.q_knots.empty()) {
        if (error) {
            *error = "SolveSegmentRecursive requires at least one solved start knot.";
        }
        return false;
    }
    ctx->report->num_recursive_calls++;
    ctx->report->max_subdivide_depth_reached =
        std::max(ctx->report->max_subdivide_depth_reached, depth);
    if (HasPlanningBudgetExpired(ctx->request.cfg, ctx->start_time)) {
        if (ctx->report->failed_reference_index < 0) {
            ctx->report->failed_reference_index = ctx->reference_index;
            ctx->report->failed_subdivide_depth = depth;
        }
        ctx->report->fail_code = CartesianPlanFailCode::IkFailure;
        ctx->report->reason = "Cartesian line planner timeout.";
        if (error) {
            *error = ctx->report->reason;
        }
        return false;
    }

    const Eigen::VectorXd q_prev = ctx->result->joint_path.q_knots.back().v;
    const Eigen::VectorXd* q_prev_prev = nullptr;
    if (ctx->result->joint_path.q_knots.size() >= 2) {
        q_prev_prev = &ctx->result->joint_path.q_knots[
            ctx->result->joint_path.q_knots.size() - 2].v;
    }
    const bool is_final_waypoint = (std::abs(s_target - 1.0) <= 1e-12);

    KnotAttemptResult attempt;
    std::string attempt_error;
    if (TrySolveKnot(ctx->request,
                     q_prev,
                     q_prev_prev,
                     target_pose,
                     s_target,
                     is_final_waypoint,
                     ctx->q_ref_model,
                     ctx->start_time,
                     ctx->report,
                     &attempt,
                     &attempt_error)) {
        return AppendSolvedWaypoint(target_pose, s_target, attempt.q_solution.v, ctx, error);
    }

    if (!ctx->request.cfg.enable_recursive_subdivision || depth >= ctx->request.cfg.max_subdivide_depth) {
        if (ctx->report->failed_reference_index < 0) {
            ctx->report->failed_reference_index = ctx->reference_index;
            ctx->report->failed_subdivide_depth = depth;
        }
        ctx->report->fail_code = CartesianPlanFailCode::IkFailure;
        ctx->report->reason = attempt.reason.empty() ? attempt_error : attempt.reason;
        if (error) {
            *error = ctx->report->reason;
        }
        return false;
    }

    const double s_mid = 0.5 * (s_start + s_target);
    pinocchio::SE3 mid_pose;
    std::string interp_error;
    if (!interpolator_.InterpolateLinePose(start_pose, target_pose, 0.5, &mid_pose, &interp_error)) {
        if (ctx->report->failed_reference_index < 0) {
            ctx->report->failed_reference_index = ctx->reference_index;
            ctx->report->failed_subdivide_depth = depth;
        }
        ctx->report->fail_code = CartesianPlanFailCode::InterpolatorFailure;
        ctx->report->reason = interp_error;
        if (error) {
            *error = interp_error;
        }
        return false;
    }

    if (!SolveSegmentRecursive(start_pose, mid_pose, s_start, s_mid, depth + 1, ctx, error)) {
        return false;
    }
    return SolveSegmentRecursive(mid_pose, target_pose, s_mid, s_target, depth + 1, ctx, error);
}

bool CartesianLinePlanner::ValidateSolvedPath(const CartesianLinePlanRequest& request,
                                              CartesianLinePlanResult* out,
                                              std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "ValidateSolvedPath output pointer is null.";
        }
        return false;
    }
    if (out->joint_path.q_knots.size() != out->reference_path.waypoints.size()) {
        if (error) {
            *error = "Solved joint path and reference path size mismatch.";
        }
        return false;
    }

    out->report.max_line_dev_m = 0.0;
    out->report.max_rot_err_rad = 0.0;
    out->report.min_sigma_full = std::numeric_limits<double>::infinity();
    out->report.min_sigma_pos = std::numeric_limits<double>::infinity();
    out->report.min_q_margin_rad = std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < out->joint_path.q_knots.size(); ++i) {
        const QModel& q = out->joint_path.q_knots[i];
        const pinocchio::SE3& ref_pose = out->reference_path.waypoints[i].pose;

        pinocchio::SE3 actual_pose;
        std::string fk_error;
        if (!fk_.ComputeTcpPose(q, &actual_pose, &fk_error)) {
            out->report.fail_code = CartesianPlanFailCode::PathValidationFailure;
            out->report.reason = fk_error;
            if (error) {
                *error = fk_error;
            }
            return false;
        }

        const double pos_dev = (actual_pose.translation() - ref_pose.translation()).norm();
        const double rot_err = pinocchio::log3(actual_pose.rotation().transpose() * ref_pose.rotation()).norm();
        out->report.max_line_dev_m = std::max(out->report.max_line_dev_m, pos_dev);
        out->report.max_rot_err_rad = std::max(out->report.max_rot_err_rad, rot_err);

        JacobianConditionMetrics cond;
        std::string sigma_error;
        if (!singularity_analyzer_.AnalyzeTcpJacobian(q,
                                                      request.cfg.ik.rotation_equiv_len,
                                                      &cond,
                                                      &sigma_error)) {
            out->report.fail_code = CartesianPlanFailCode::PathValidationFailure;
            out->report.reason = sigma_error;
            if (error) {
                *error = sigma_error;
            }
            return false;
        }
        out->report.min_sigma_full = std::min(out->report.min_sigma_full, cond.sigma_min_full);
        out->report.min_sigma_pos = std::min(out->report.min_sigma_pos, cond.sigma_min_pos);

        double margin = 0.0;
        std::string margin_error;
        if (!mapper_.MinMarginToJointLimit(q.v, &margin, &margin_error)) {
            out->report.fail_code = CartesianPlanFailCode::PathValidationFailure;
            out->report.reason = margin_error;
            if (error) {
                *error = margin_error;
            }
            return false;
        }
        out->report.min_q_margin_rad = std::min(out->report.min_q_margin_rad, margin);
    }

    if (out->joint_path.q_knots.empty()) {
        out->report.min_sigma_full = 0.0;
        out->report.min_sigma_pos = 0.0;
        out->report.min_q_margin_rad = 0.0;
    }

    if (request.cfg.enforce_path_tolerance) {
        double rot_tol_for_path = request.cfg.path_rot_tolerance_rad;
        if (request.cfg.mode == CartesianLineTaskMode::PositionHardFinalPoseClosure &&
            out->reference_path.total_pos_m > 1e-6 &&
            out->reference_path.total_rot_rad <= 0.03 &&
            GetEnvBoolOrDefault("SIMDIAG_CART_ALLOW_TRANSLATION_ROT_RELAX", false)) {
            const double sigma = std::min(out->report.min_sigma_full, out->report.min_sigma_pos);
            const double sigma_relax_thr = std::max(request.cfg.ik.sigma_thr, 5e-2);
            if (std::isfinite(sigma) && sigma < sigma_relax_thr) {
                const double ratio =
                    std::clamp((sigma_relax_thr - sigma) / std::max(1e-6, sigma_relax_thr), 0.0, 1.0);
                const double relaxed_tol = 0.06 + 0.30 * ratio;  // up to ~0.36rad near singular.
                rot_tol_for_path = std::max(rot_tol_for_path, relaxed_tol);
            }
        }
        if (out->report.max_line_dev_m > request.cfg.path_pos_tolerance_m) {
            out->report.fail_code = CartesianPlanFailCode::PathValidationFailure;
            out->report.reason = "Planned path exceeds position path tolerance.";
            if (error) {
                *error = out->report.reason;
            }
            return false;
        }
        const bool translation_hold_path =
            request.cfg.mode == CartesianLineTaskMode::PositionHardFinalPoseClosure &&
            out->reference_path.total_pos_m <= 0.35 &&
            out->reference_path.total_rot_rad <= 0.03 &&
            GetEnvBoolOrDefault("SIMDIAG_CART_REQUIRE_ROT_PATH_FOR_TRANSLATION", false);
        const bool require_rot_along_path =
            (request.cfg.mode == CartesianLineTaskMode::Rigid6D) || translation_hold_path;
        if (require_rot_along_path && out->report.max_rot_err_rad > rot_tol_for_path) {
            out->report.fail_code = CartesianPlanFailCode::PathValidationFailure;
            out->report.reason = "Planned path exceeds rotation path tolerance.";
            if (error) {
                *error = out->report.reason;
            }
            return false;
        }
        if (!out->joint_path.q_knots.empty()) {
            const QModel& q_final = out->joint_path.q_knots.back();
            const pinocchio::SE3& ref_final = out->reference_path.waypoints.back().pose;
            pinocchio::SE3 actual_final;
            std::string final_fk_error;
            if (!fk_.ComputeTcpPose(q_final, &actual_final, &final_fk_error)) {
                out->report.fail_code = CartesianPlanFailCode::PathValidationFailure;
                out->report.reason = final_fk_error;
                if (error) {
                    *error = final_fk_error;
                }
                return false;
            }
            const double final_rot_err = pinocchio::log3(actual_final.rotation().transpose() * ref_final.rotation()).norm();
            if (final_rot_err > rot_tol_for_path) {
                out->report.fail_code = CartesianPlanFailCode::PathValidationFailure;
                out->report.reason =
                    "Final waypoint exceeds rotation closure tolerance. final_rot_err=" +
                    std::to_string(final_rot_err) +
                    " tol=" + std::to_string(rot_tol_for_path);
                if (error) {
                    *error = out->report.reason;
                }
                return false;
            }
        }
    }

    return true;
}

bool CartesianLinePlanner::Plan(const CartesianLinePlanRequest& request,
                                CartesianLinePlanResult* out,
                                std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "Plan output pointer is null.";
        }
        return false;
    }

    *out = CartesianLinePlanResult();

    Eigen::VectorXd q_ref_model;
    std::string validate_error;
    if (!ValidateRequest(mapper_, request, &q_ref_model, &validate_error)) {
        out->report.fail_code = CartesianPlanFailCode::InvalidRequest;
        out->report.reason = validate_error;
        if (error) {
            *error = validate_error;
        }
        return false;
    }

    CartesianLinePlanRequest effective_request = request;

    JacobianConditionMetrics start_condition;
    std::string start_sigma_error;
    if (singularity_analyzer_.AnalyzeTcpJacobian(request.q_start_model,
                                                 request.cfg.ik.rotation_equiv_len,
                                                 &start_condition,
                                                 &start_sigma_error) &&
        request.cfg.mode == CartesianLineTaskMode::Rigid6D &&
        ShouldRelaxRigid6DNearSingularity(start_condition, request.cfg)) {
        effective_request.cfg.mode = CartesianLineTaskMode::PositionHardFinalPoseClosure;
    }

    pinocchio::SE3 start_pose;
    std::string start_error;
    if (!fk_.ComputeTcpPose(effective_request.q_start_model, &start_pose, &start_error)) {
        out->report.fail_code = CartesianPlanFailCode::StartPoseFailure;
        out->report.reason = start_error;
        if (error) {
            *error = start_error;
        }
        return false;
    }

    CartesianPath coarse_path;
    std::string interp_error;
    if (!interpolator_.BuildLinePath(start_pose,
                                     effective_request.target_tcp,
                                     effective_request.cfg.interpolation,
                                     &coarse_path,
                                     &interp_error)) {
        out->report.fail_code = CartesianPlanFailCode::InterpolatorFailure;
        out->report.reason = interp_error;
        if (error) {
            *error = interp_error;
        }
        return false;
    }

    const bool strict_dense_line =
        effective_request.cfg.mode == CartesianLineTaskMode::PositionHardFinalPoseClosure &&
        GetEnvBoolOrDefault("SIMDIAG_CART_STRICT_DENSE_LINE", true);
    // Keep early sparsification as explicit opt-in. Aggressive default sparsify can
    // over-stretch short paths and produce overly slow time-laws in some postures.
    const bool enable_early_sparse =
        GetEnvBoolOrDefault("SIMDIAG_CART_ENABLE_EARLY_SPARSIFY", false);
    const bool aggressive_sparse =
        !strict_dense_line &&
        (start_condition.sigma_min_full < 5e-2 ||
         start_condition.sigma_min_pos < 5e-2 ||
         effective_request.cfg.mode == CartesianLineTaskMode::PositionHardFinalPoseClosure);
    if (!strict_dense_line && enable_early_sparse) {
        SparsifyDenseLinearPath(&coarse_path, aggressive_sparse);
    }

    out->reference_path.total_pos_m = coarse_path.total_pos_m;
    out->reference_path.total_rot_rad = coarse_path.total_rot_rad;
    out->report.path_pos_m = coarse_path.total_pos_m;
    out->report.path_rot_rad = coarse_path.total_rot_rad;
    out->report.num_reference_waypoints = static_cast<int>(coarse_path.waypoints.size());
    out->report.num_seed_candidates_generated = 0;
    out->report.num_ik_calls = 0;
    out->report.num_recursive_calls = 0;
    out->report.max_subdivide_depth_reached = 0;

    if (coarse_path.waypoints.empty()) {
        out->report.fail_code = CartesianPlanFailCode::InterpolatorFailure;
        out->report.reason = "Interpolator produced an empty path.";
        if (error) {
            *error = out->report.reason;
        }
        return false;
    }

    out->reference_path.waypoints.clear();
    out->joint_path.q_knots.clear();
    out->reference_path.waypoints.push_back(coarse_path.waypoints.front());
    out->joint_path.q_knots.push_back(effective_request.q_start_model);
    out->report.num_solved_waypoints = 1;

    SegmentSolveContext ctx{effective_request, q_ref_model, out, &out->report, std::chrono::steady_clock::now(), 0};

    for (int i = 1; i < static_cast<int>(coarse_path.waypoints.size()); ++i) {
        if (HasPlanningBudgetExpired(effective_request.cfg, ctx.start_time)) {
            out->report.fail_code = CartesianPlanFailCode::IkFailure;
            out->report.reason = "Cartesian line planner timeout.";
            if (error) {
                *error = out->report.reason;
            }
            return false;
        }
        ctx.reference_index = i;
        const CartesianWaypoint& prev_wp = coarse_path.waypoints[i - 1];
        const CartesianWaypoint& next_wp = coarse_path.waypoints[i];
        std::string solve_error;
        if (!SolveSegmentRecursive(prev_wp.pose,
                                   next_wp.pose,
                                   prev_wp.s,
                                   next_wp.s,
                                   0,
                                   &ctx,
                                   &solve_error)) {
            if (out->report.reason.empty()) {
                out->report.fail_code = CartesianPlanFailCode::IkFailure;
                out->report.reason = solve_error;
            }
            if (error) {
                *error = out->report.reason;
            }
            return false;
        }
    }

    if (effective_request.cfg.mode == CartesianLineTaskMode::PositionHardFinalPoseClosure &&
        !out->joint_path.q_knots.empty()) {
        IkRequest final_ik_req;
        final_ik_req.q_seed_model = out->joint_path.q_knots.back();
        final_ik_req.q_ref_model = q_ref_model;
        final_ik_req.target_tcp = effective_request.target_tcp;
        final_ik_req.mode = IkTaskMode::Full6D;
        final_ik_req.cfg = effective_request.cfg.ik;
        final_ik_req.cfg.allow_soft_success = true;
        final_ik_req.cfg.max_iters = std::max(final_ik_req.cfg.max_iters, 400);

        IkResult final_ik_res;
        std::string final_ik_error;
        out->report.num_ik_calls++;
        if (!ik_solver_.Solve(final_ik_req, &final_ik_res, &final_ik_error) || !final_ik_res.ok) {
            out->report.fail_code = CartesianPlanFailCode::IkFailure;
            out->report.reason = final_ik_res.reason.empty() ? final_ik_error : final_ik_res.reason;
            if (error) {
                *error = out->report.reason;
            }
            return false;
        }
        out->joint_path.q_knots.back() = final_ik_res.q_solution_model;
    }

    std::string validate_path_error;
    if (!ValidateSolvedPath(effective_request, out, &validate_path_error)) {
        if (error) {
            *error = validate_path_error;
        }
        return false;
    }

    out->ok = true;
    out->report.ok = true;
    out->report.fail_code = CartesianPlanFailCode::None;
    out->report.reason = "ok";
    out->report.num_solved_waypoints = static_cast<int>(out->joint_path.q_knots.size());
    return true;
}

CartesianLinePlanResult CartesianLinePlanner::Plan(const CartesianLinePlanRequest& request) const {
    CartesianLinePlanResult out;
    std::string error;
    if (!Plan(request, &out, &error) && out.report.reason.empty()) {
        throw std::runtime_error(error);
    }
    return out;
}

}  // namespace robot
