#include "robot/singularity_escape_planner.hpp"

#include <pinocchio/spatial/explog.hpp>

#include <chrono>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace robot {
namespace {

double SafeRatio(double a, double b) {
    return a / std::max(1e-12, b);
}

double StableRatioFloor(double start_sigma,
                        double trigger_sigma,
                        double target_sigma,
                        double min_improvement_abs) {
    const double engineering_floor = 0.25 * std::max(trigger_sigma, target_sigma);
    return std::max({1e-12, start_sigma, min_improvement_abs, engineering_floor});
}

bool SigmaImprovedEnough(double start_sigma,
                         double cand_sigma,
                         double trigger_sigma,
                         double target_sigma,
                         double min_improvement_abs,
                         double min_improvement_ratio) {
    if (start_sigma >= trigger_sigma) {
        return true;
    }
    const bool improvement_abs = cand_sigma >= (start_sigma + min_improvement_abs);
    const double stable_ratio = SafeRatio(cand_sigma,
                                          StableRatioFloor(start_sigma,
                                                           trigger_sigma,
                                                           target_sigma,
                                                           min_improvement_abs));
    const bool improvement_ratio = stable_ratio >= min_improvement_ratio;
    const bool reached_trigger = cand_sigma >= trigger_sigma;
    const bool reached_target = cand_sigma >= target_sigma;
    return improvement_abs || improvement_ratio || reached_trigger || reached_target;
}

bool AreVectorsClose(const Eigen::VectorXd& a, const Eigen::VectorXd& b, double tol) {
    if (a.size() != b.size()) {
        return false;
    }
    return (a - b).norm() <= tol;
}

bool SigmaAnyImprovement(double start_sigma,
                         double cand_sigma) {
    return cand_sigma > start_sigma + 1e-6;
}

bool SigmaNotMateriallyWorse(double start_sigma,
                             double cand_sigma,
                             double tolerance_abs) {
    return cand_sigma + std::max(1e-6, tolerance_abs) >= start_sigma;
}

Eigen::VectorXd ResolveReferenceQ(const JointSpaceMapper& mapper,
                                  const Eigen::VectorXd& q_start,
                                  const Eigen::VectorXd& q_ref) {
    if (q_ref.size() == q_start.size()) {
        return mapper.ClampToJointLimits(q_ref);
    }
    JointLimits limits = mapper.limits();
    const bool usable_center = limits.q_min.size() == q_start.size() &&
                               limits.q_max.size() == q_start.size() &&
                               limits.q_min.allFinite() && limits.q_max.allFinite();
    if (usable_center) {
        return mapper.ClampToJointLimits(0.5 * (limits.q_min + limits.q_max));
    }
    return mapper.ClampToJointLimits(q_start);
}

}  // namespace

SingularityEscapePlanner::SingularityEscapePlanner(const JointSpaceMapper& mapper,
                                                   const ForwardKinematicsService& fk,
                                                   const SingularityAnalyzer& singularity_analyzer)
    : mapper_(mapper),
      fk_(fk),
      singularity_analyzer_(singularity_analyzer) {}

bool SingularityEscapePlanner::ValidateRequest(const JointSpaceMapper& mapper,
                                               const SingularityEscapeRequest& request,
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
    if (!(request.cfg.sigma_full_trigger >= 0.0) || !(request.cfg.sigma_pos_trigger >= 0.0) ||
        !(request.cfg.sigma_full_target >= 0.0)) {
        if (error) {
            *error = "Escape sigma thresholds must be >= 0.";
        }
        return false;
    }
    if (!(request.cfg.min_improvement_abs >= 0.0) || !(request.cfg.min_improvement_ratio >= 1.0)) {
        if (error) {
            *error = "Escape improvement thresholds are invalid.";
        }
        return false;
    }
    if (!(request.cfg.max_position_drift_m >= 0.0) || !(request.cfg.max_rotation_drift_rad >= 0.0)) {
        if (error) {
            *error = "Escape drift limits must be >= 0.";
        }
        return false;
    }
    if (!(request.cfg.max_candidates > 0)) {
        if (error) {
            *error = "Escape max_candidates must be > 0.";
        }
        return false;
    }
    if (!(request.cfg.base_step_rad > 0.0) || !(request.cfg.max_step_rad >= request.cfg.base_step_rad)) {
        if (error) {
            *error = "Escape step configuration is invalid.";
        }
        return false;
    }

    if (request.q_ref_model.size() != 0 && !mapper.CheckJointVector(request.q_ref_model, error)) {
        return false;
    }
    *q_ref_model = ResolveReferenceQ(mapper, request.q_start_model.v, request.q_ref_model);
    return true;
}

bool SingularityEscapePlanner::NeedEscape(const SingularityEscapePlannerConfig& cfg,
                                          const JacobianConditionMetrics& condition) {
    if (!cfg.enable_pre_escape) {
        return false;
    }
    return condition.sigma_min_full < cfg.sigma_full_trigger ||
           condition.sigma_min_pos < cfg.sigma_pos_trigger;
}

bool SingularityEscapePlanner::EvaluateCandidate(const Eigen::VectorXd& q_start,
                                                 const pinocchio::SE3& start_pose,
                                                 const Eigen::VectorXd& q_trial,
                                                 double rotation_equiv_len,
                                                 SingularityEscapeCandidateReport* out,
                                                 std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "EvaluateCandidate output pointer is null.";
        }
        return false;
    }
    *out = SingularityEscapeCandidateReport();
    out->q_candidate_model = QModel(q_trial);
    out->step_rad = (q_trial - q_start).norm();

    JacobianConditionMetrics cond;
    std::string sigma_error;
    const double rot_eq_len = (rotation_equiv_len > 0.0) ? rotation_equiv_len : 1e-1;
    if (!singularity_analyzer_.AnalyzeTcpJacobian(QModel(q_trial), rot_eq_len, &cond, &sigma_error)) {
        if (error) {
            *error = sigma_error;
        }
        return false;
    }
    out->sigma_full = cond.sigma_min_full;
    out->sigma_pos = cond.sigma_min_pos;

    pinocchio::SE3 trial_pose;
    std::string fk_error;
    if (!fk_.ComputeTcpPose(QModel(q_trial), &trial_pose, &fk_error)) {
        if (error) {
            *error = fk_error;
        }
        return false;
    }
    out->pos_drift_m = (trial_pose.translation() - start_pose.translation()).norm();
    out->rot_drift_rad = pinocchio::log3(start_pose.rotation().transpose() * trial_pose.rotation()).norm();

    double q_margin = 0.0;
    std::string margin_error;
    if (!mapper_.MinMarginToJointLimit(q_trial, &q_margin, &margin_error)) {
        if (error) {
            *error = margin_error;
        }
        return false;
    }
    out->min_q_margin_rad = q_margin;
    return true;
}

bool SingularityEscapePlanner::Plan(const SingularityEscapeRequest& request,
                                    SingularityEscapePlanResult* out,
                                    std::string* error) const {
    if (out == nullptr) {
        if (error) {
            *error = "Plan output pointer is null.";
        }
        return false;
    }
    *out = SingularityEscapePlanResult();
    const bool diag_log = std::getenv("SIMDIAG_MOVEL_DIAG_LOG") != nullptr;
    const auto t_plan_begin = std::chrono::steady_clock::now();

    Eigen::VectorXd q_ref_model;
    std::string validate_error;
    if (!ValidateRequest(mapper_, request, &q_ref_model, &validate_error)) {
        out->report.fail_code = SingularityEscapeFailCode::InvalidRequest;
        out->report.reason = validate_error;
        if (error) {
            *error = validate_error;
        }
        return false;
    }

    const Eigen::VectorXd q_start = request.q_start_model.v;
    const double rotation_equiv_len = (request.cfg.rotation_equiv_len > 0.0)
                                         ? request.cfg.rotation_equiv_len
                                         : 1e-1;

    JacobianConditionMetrics start_condition;
    std::string sigma_error;
    if (!singularity_analyzer_.AnalyzeTcpJacobian(request.q_start_model,
                                                  rotation_equiv_len,
                                                  &start_condition,
                                                  &sigma_error)) {
        out->report.fail_code = SingularityEscapeFailCode::AnalysisFailure;
        out->report.reason = sigma_error;
        if (error) {
            *error = sigma_error;
        }
        return false;
    }
    out->report.start_condition = start_condition;
    mapper_.MinMarginToJointLimit(q_start, &out->report.start_q_margin_rad, nullptr);

    out->q_escape_model = request.q_start_model;
    out->escape_joint_path.q_knots.clear();
    out->escape_joint_path.q_knots.push_back(request.q_start_model);

    auto finish_without_escape = [&](const std::string& reason) -> bool {
        out->ok = true;
        out->q_escape_model = request.q_start_model;
        out->escape_joint_path.q_knots.clear();
        out->escape_joint_path.q_knots.push_back(request.q_start_model);
        out->report.ok = true;
        out->report.escape_applied = false;
        out->report.fail_code = SingularityEscapeFailCode::None;
        out->report.reason = reason;
        out->report.escape_condition = start_condition;
        out->report.escape_q_margin_rad = out->report.start_q_margin_rad;
        out->report.pos_drift_m = 0.0;
        out->report.rot_drift_rad = 0.0;
        return true;
    };

    if (!NeedEscape(request.cfg, start_condition)) {
        return finish_without_escape("not_needed");
    }

    pinocchio::SE3 start_pose;
    std::string fk_error;
    if (!fk_.ComputeTcpPose(request.q_start_model, &start_pose, &fk_error)) {
        out->report.fail_code = SingularityEscapeFailCode::CandidateEvaluationFailure;
        out->report.reason = fk_error;
        if (error) {
            *error = fk_error;
        }
        return false;
    }

    Eigen::VectorXd q_current = q_start;
    pinocchio::SE3 pose_current = start_pose;
    JacobianConditionMetrics current_condition = start_condition;
    double total_pos_drift_m = 0.0;
    double total_rot_drift_rad = 0.0;
    bool any_escape_applied = false;
    const int max_escape_stages = 4;

    for (int stage = 0; stage < max_escape_stages; ++stage) {
        if (!NeedEscape(request.cfg, current_condition)) {
            break;
        }
        const auto t_stage_begin = std::chrono::steady_clock::now();
        const int considered_before_stage = out->report.num_candidates_considered;
        const int accepted_before_stage = out->report.num_candidates_accepted;

        const bool need_full_recovery = current_condition.sigma_min_full < request.cfg.sigma_full_trigger;
        const bool need_pos_recovery = current_condition.sigma_min_pos < request.cfg.sigma_pos_trigger;
        const Eigen::VectorXd vmin = current_condition.vmin_full;
        const bool has_vmin = (vmin.size() == q_current.size() && vmin.norm() > 1e-12);
        const Eigen::VectorXd q_ref_delta = q_ref_model - q_current;

        double preferred_sign = 1.0;
        if (request.cfg.bias_toward_q_ref && has_vmin) {
            preferred_sign = (q_ref_delta.dot(vmin) >= 0.0) ? 1.0 : -1.0;
        }

        std::vector<Eigen::VectorXd> candidate_dirs;
        if (has_vmin) {
            const Eigen::VectorXd vmin_dir = vmin / std::max(1e-12, vmin.norm());
            candidate_dirs.push_back(vmin_dir);
            candidate_dirs.push_back(-vmin_dir);
            Eigen::Index dominant = 0;
            vmin.cwiseAbs().maxCoeff(&dominant);
            if (dominant >= 0 && dominant < vmin.size()) {
                Eigen::VectorXd sparse = Eigen::VectorXd::Zero(vmin.size());
                sparse[dominant] = (vmin[dominant] >= 0.0) ? 1.0 : -1.0;
                candidate_dirs.push_back(sparse);
                candidate_dirs.push_back(-sparse);
            }
        }
        if (current_condition.wrist_singularity_joint_index >= 0 &&
            current_condition.wrist_singularity_joint_index < q_current.size()) {
            Eigen::VectorXd wrist_axis = Eigen::VectorXd::Zero(q_current.size());
            wrist_axis[current_condition.wrist_singularity_joint_index] = 1.0;
            candidate_dirs.push_back(wrist_axis);
            candidate_dirs.push_back(-wrist_axis);
        }
        for (int i = 0; i < q_current.size(); ++i) {
            Eigen::VectorXd axis = Eigen::VectorXd::Zero(q_current.size());
            axis[i] = 1.0;
            candidate_dirs.push_back(axis);
            candidate_dirs.push_back(-axis);
        }
        if (q_ref_delta.size() == q_current.size() && q_ref_delta.norm() > 1e-12) {
            const Eigen::VectorXd q_ref_dir = q_ref_delta / q_ref_delta.norm();
            candidate_dirs.push_back(q_ref_dir);
            candidate_dirs.push_back(-q_ref_dir);
            if (has_vmin) {
                Eigen::VectorXd blend = q_ref_dir + 0.5 * vmin.normalized();
                if (blend.norm() > 1e-12) candidate_dirs.push_back(blend / blend.norm());
                blend = q_ref_dir - 0.5 * vmin.normalized();
                if (blend.norm() > 1e-12) candidate_dirs.push_back(blend / blend.norm());
            }
        }

        std::vector<double> candidate_scales;
        const double stage_scale = 1.0 + 0.5 * static_cast<double>(stage);
        const double min_step = std::max(0.5 * request.cfg.base_step_rad, 1e-4);
        for (double step = min_step; step <= request.cfg.max_step_rad + 1e-12; step += min_step) {
            candidate_scales.push_back(std::min(request.cfg.max_step_rad, step * stage_scale));
            if (static_cast<int>(candidate_scales.size()) >= request.cfg.max_candidates) {
                break;
            }
        }
        if (candidate_scales.empty()) {
            candidate_scales.push_back(request.cfg.base_step_rad);
        }

        const double stage_pos_budget = request.cfg.max_position_drift_m * (1.0 + stage);
        const double stage_rot_budget = request.cfg.max_rotation_drift_rad * (1.0 + stage);

        double best_score = -std::numeric_limits<double>::infinity();
        double best_improve_score = -std::numeric_limits<double>::infinity();
        double best_bridge_score = -std::numeric_limits<double>::infinity();
        SingularityEscapeCandidateReport best_candidate;
        SingularityEscapeCandidateReport best_improve_candidate;
        SingularityEscapeCandidateReport best_bridge_candidate;
        bool best_found = false;
        bool best_improve_found = false;
        bool best_bridge_found = false;
        Eigen::VectorXd best_q = q_current;
        Eigen::VectorXd best_improve_q = q_current;
        Eigen::VectorXd best_bridge_q = q_current;

        for (const Eigen::VectorXd& dir_base : candidate_dirs) {
            if (out->report.num_candidates_considered >= request.cfg.max_candidates * (stage + 1)) {
                break;
            }
            if (dir_base.size() != q_current.size() || dir_base.norm() <= 1e-12) {
                continue;
            }
            const Eigen::VectorXd dir = dir_base / std::max(1e-12, dir_base.norm());
            for (double step : candidate_scales) {
                for (double sgn : {preferred_sign, -preferred_sign}) {
                    if (out->report.num_candidates_considered >= request.cfg.max_candidates * (stage + 1)) {
                        break;
                    }
                    ++out->report.num_candidates_considered;

                    Eigen::VectorXd q_trial = mapper_.ClampToJointLimits(q_current + sgn * step * dir);
                    if (AreVectorsClose(q_trial, q_current, 1e-12)) {
                        continue;
                    }

                    SingularityEscapeCandidateReport cand;
                    std::string cand_error;
                    if (!EvaluateCandidate(q_current,
                                           pose_current,
                                           q_trial,
                                           rotation_equiv_len,
                                           &cand,
                                           &cand_error)) {
                        continue;
                    }

                    const bool drift_ok = (total_pos_drift_m + cand.pos_drift_m) <= stage_pos_budget &&
                                          (total_rot_drift_rad + cand.rot_drift_rad) <= stage_rot_budget;
                    if (!drift_ok) {
                        continue;
                    }

                    const bool full_recovered = SigmaImprovedEnough(current_condition.sigma_min_full,
                                                                    cand.sigma_full,
                                                                    request.cfg.sigma_full_trigger,
                                                                    request.cfg.sigma_full_target,
                                                                    request.cfg.min_improvement_abs,
                                                                    request.cfg.min_improvement_ratio);
                    const bool pos_recovered = SigmaImprovedEnough(current_condition.sigma_min_pos,
                                                                   cand.sigma_pos,
                                                                   request.cfg.sigma_pos_trigger,
                                                                   request.cfg.sigma_pos_trigger,
                                                                   request.cfg.min_improvement_abs,
                                                                   request.cfg.min_improvement_ratio);
                    const double not_worse_tol = 0.5 * request.cfg.min_improvement_abs;
                    const bool full_guard = need_full_recovery ? true
                                                               : (cand.sigma_full + not_worse_tol >= current_condition.sigma_min_full);
                    const bool pos_guard = need_pos_recovery ? true
                                                             : (cand.sigma_pos + not_worse_tol >= current_condition.sigma_min_pos);
                    const bool improving = cand.sigma_full > current_condition.sigma_min_full + 0.25 * request.cfg.min_improvement_abs ||
                                           cand.sigma_pos > current_condition.sigma_min_pos + 0.25 * request.cfg.min_improvement_abs;

                    cand.score = 16.0 * cand.sigma_full +
                                 6.0 * cand.sigma_pos +
                                 0.25 * cand.min_q_margin_rad -
                                 12.0 * cand.pos_drift_m -
                                 3.0 * cand.rot_drift_rad -
                                 0.05 * cand.step_rad;

                    if (improving && full_guard && pos_guard &&
                        (!best_improve_found || cand.score > best_improve_score)) {
                        best_improve_found = true;
                        best_improve_score = cand.score;
                        best_improve_candidate = cand;
                        best_improve_q = q_trial;
                    }

                    const bool bridge_ok =
                        SigmaNotMateriallyWorse(current_condition.sigma_min_full,
                                                cand.sigma_full,
                                                0.5 * request.cfg.min_improvement_abs) &&
                        SigmaNotMateriallyWorse(current_condition.sigma_min_pos,
                                                cand.sigma_pos,
                                                0.5 * request.cfg.min_improvement_abs);
                    if (bridge_ok && (!best_bridge_found || cand.score > best_bridge_score)) {
                        best_bridge_found = true;
                        best_bridge_score = cand.score;
                        best_bridge_candidate = cand;
                        best_bridge_q = q_trial;
                    }

                    if (!(full_recovered && pos_recovered && full_guard && pos_guard)) {
                        continue;
                    }

                    ++out->report.num_candidates_accepted;
                    if (!best_found || cand.score > best_score) {
                        best_found = true;
                        best_score = cand.score;
                        best_candidate = cand;
                        best_q = q_trial;
                    }
                }
            }
        }

        if (!best_found && best_improve_found) {
            best_found = true;
            best_candidate = best_improve_candidate;
            best_q = best_improve_q;
        }
        if (!best_found && best_bridge_found) {
            best_found = true;
            best_candidate = best_bridge_candidate;
            best_q = best_bridge_q;
        }

        if (!best_found) {
            break;
        }

        any_escape_applied = true;
        q_current = best_q;
        out->escape_joint_path.q_knots.push_back(QModel(q_current));
        total_pos_drift_m += best_candidate.pos_drift_m;
        total_rot_drift_rad += best_candidate.rot_drift_rad;

        std::string next_fk_error;
        if (!fk_.ComputeTcpPose(QModel(q_current), &pose_current, &next_fk_error)) {
            out->report.fail_code = SingularityEscapeFailCode::CandidateEvaluationFailure;
            out->report.reason = next_fk_error;
            if (error) *error = next_fk_error;
            return false;
        }
        std::string next_sigma_error;
        if (!singularity_analyzer_.AnalyzeTcpJacobian(QModel(q_current),
                                                      rotation_equiv_len,
                                                      &current_condition,
                                                      &next_sigma_error)) {
            out->report.fail_code = SingularityEscapeFailCode::CandidateEvaluationFailure;
            out->report.reason = next_sigma_error;
            if (error) *error = next_sigma_error;
            return false;
        }
        out->report.escape_q_margin_rad = best_candidate.min_q_margin_rad;
        out->report.pos_drift_m = total_pos_drift_m;
        out->report.rot_drift_rad = total_rot_drift_rad;
        if (diag_log) {
            const double stage_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_stage_begin).count();
            std::cout << "[MoveLDiag][Escape] stage=" << stage
                      << " candidate_dirs=" << candidate_dirs.size()
                      << " candidate_scales=" << candidate_scales.size()
                      << " considered_delta=" << (out->report.num_candidates_considered - considered_before_stage)
                      << " accepted_delta=" << (out->report.num_candidates_accepted - accepted_before_stage)
                      << " sigma_full=" << current_condition.sigma_min_full
                      << " sigma_pos=" << current_condition.sigma_min_pos
                      << " stage_ms=" << stage_ms << "\n";
        }
    }

    if (NeedEscape(request.cfg, current_condition)) {
        bool emergency_found = false;
        bool emergency_improved = false;
        SingularityEscapeCandidateReport emergency_best;
        Eigen::VectorXd emergency_q = q_current;
        double emergency_score = -std::numeric_limits<double>::infinity();

        std::vector<int> emergency_joints;
        const int wrist_idx = current_condition.wrist_singularity_joint_index;
        if (wrist_idx >= 0 && wrist_idx < q_current.size()) {
            emergency_joints.push_back(wrist_idx);
        }
        for (int joint = q_current.size() - 1; joint >= 0; --joint) {
            if (std::find(emergency_joints.begin(), emergency_joints.end(), joint) == emergency_joints.end()) {
                emergency_joints.push_back(joint);
            }
        }

        const std::array<double, 10> emergency_steps{{0.12, 0.20, 0.35, 0.50, 0.70, 0.90, 1.20, 1.60, 2.00, 2.40}};
        for (int joint_idx : emergency_joints) {
            if (joint_idx < 0 || joint_idx >= q_current.size()) {
                continue;
            }
            for (double step : emergency_steps) {
                for (double sgn : {1.0, -1.0}) {
                    ++out->report.num_candidates_considered;
                    Eigen::VectorXd q_trial = q_current;
                    q_trial[joint_idx] += sgn * step;
                    q_trial = mapper_.ClampToJointLimits(q_trial);
                    if (AreVectorsClose(q_trial, q_current, 1e-12)) {
                        continue;
                    }

                    SingularityEscapeCandidateReport cand;
                    std::string cand_error;
                    if (!EvaluateCandidate(q_current,
                                           pose_current,
                                           q_trial,
                                           rotation_equiv_len,
                                           &cand,
                                           &cand_error)) {
                        continue;
                    }

                    const bool within_emergency_budget =
                        (total_pos_drift_m + cand.pos_drift_m) <= std::max(0.60, 2.5 * request.cfg.max_position_drift_m) &&
                        (total_rot_drift_rad + cand.rot_drift_rad) <= std::max(2.50, 2.5 * request.cfg.max_rotation_drift_rad);
                    if (!within_emergency_budget) {
                        continue;
                    }

                    const bool improved =
                        SigmaAnyImprovement(current_condition.sigma_min_full, cand.sigma_full) ||
                        SigmaAnyImprovement(current_condition.sigma_min_pos, cand.sigma_pos);

                    cand.score = 24.0 * cand.sigma_full +
                                 8.0 * cand.sigma_pos +
                                 0.15 * cand.min_q_margin_rad -
                                 4.0 * cand.pos_drift_m -
                                 1.0 * cand.rot_drift_rad -
                                 0.02 * cand.step_rad;
                    if (!emergency_found ||
                        (improved && !emergency_improved) ||
                        (improved == emergency_improved && cand.score > emergency_score)) {
                        emergency_found = true;
                        emergency_improved = improved;
                        emergency_score = cand.score;
                        emergency_best = cand;
                        emergency_q = q_trial;
                    }
                }
            }
        }

        if (emergency_found) {
            any_escape_applied = true;
            q_current = emergency_q;
            out->escape_joint_path.q_knots.push_back(QModel(q_current));
            total_pos_drift_m += emergency_best.pos_drift_m;
            total_rot_drift_rad += emergency_best.rot_drift_rad;

            std::string next_fk_error;
            if (!fk_.ComputeTcpPose(QModel(q_current), &pose_current, &next_fk_error)) {
                out->report.fail_code = SingularityEscapeFailCode::CandidateEvaluationFailure;
                out->report.reason = next_fk_error;
                if (error) *error = next_fk_error;
                return false;
            }
            std::string next_sigma_error;
            if (!singularity_analyzer_.AnalyzeTcpJacobian(QModel(q_current),
                                                          rotation_equiv_len,
                                                          &current_condition,
                                                          &next_sigma_error)) {
                out->report.fail_code = SingularityEscapeFailCode::CandidateEvaluationFailure;
                out->report.reason = next_sigma_error;
                if (error) *error = next_sigma_error;
                return false;
            }
            out->report.escape_q_margin_rad = emergency_best.min_q_margin_rad;
            out->report.pos_drift_m = total_pos_drift_m;
            out->report.rot_drift_rad = total_rot_drift_rad;
        }
    }

    if (NeedEscape(request.cfg, current_condition)) {
        if (any_escape_applied) {
            out->q_escape_model = QModel(q_current);
            out->report.escape_condition = current_condition;
            out->report.ok = true;
            out->report.escape_applied = true;
            out->report.fail_code = SingularityEscapeFailCode::None;
            out->report.reason = "partial_escape";
            out->ok = true;
            return true;
        }
        if (request.cfg.allow_fallback_without_escape && !any_escape_applied) {
            return finish_without_escape("escape_stages_exhausted_proceed_without_escape");
        }
        out->report.fail_code = SingularityEscapeFailCode::NoCandidateAccepted;
        out->report.reason = "Escape stages exhausted before leaving singular region.";
        if (error) *error = out->report.reason;
        return false;
    }

    out->q_escape_model = QModel(q_current);
    out->report.escape_condition = current_condition;
    out->report.ok = true;
    out->report.escape_applied = any_escape_applied;
    out->report.fail_code = SingularityEscapeFailCode::None;
    out->report.reason = any_escape_applied ? "ok" : "not_needed";
    out->ok = true;
    if (diag_log) {
        const double total_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_plan_begin).count();
        std::cout << "[MoveLDiag][Escape] total_ms=" << total_ms
                  << " considered=" << out->report.num_candidates_considered
                  << " accepted=" << out->report.num_candidates_accepted
                  << " applied=" << (out->report.escape_applied ? 1 : 0)
                  << " reason=" << out->report.reason << "\n";
    }
    return true;
}

SingularityEscapePlanResult SingularityEscapePlanner::Plan(const SingularityEscapeRequest& request) const {
    SingularityEscapePlanResult out;
    std::string error;
    if (!Plan(request, &out, &error) && out.report.reason.empty()) {
        throw std::runtime_error(error);
    }
    return out;
}

}  // namespace robot
