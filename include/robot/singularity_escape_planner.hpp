#pragma once

#include <string>

#include "robot/fk_service.hpp"
#include "robot/joint_space_mapper.hpp"
#include "robot/planner_types.hpp"
#include "robot/singularity_analyzer.hpp"

namespace robot {

class SingularityEscapePlanner {
public:
    SingularityEscapePlanner(const JointSpaceMapper& mapper,
                             const ForwardKinematicsService& fk,
                             const SingularityAnalyzer& singularity_analyzer);

    bool Plan(const SingularityEscapeRequest& request,
              SingularityEscapePlanResult* out,
              std::string* error = nullptr) const;

    SingularityEscapePlanResult Plan(const SingularityEscapeRequest& request) const;

private:
    static bool ValidateRequest(const JointSpaceMapper& mapper,
                                const SingularityEscapeRequest& request,
                                Eigen::VectorXd* q_ref_model,
                                std::string* error);

    static bool NeedEscape(const SingularityEscapePlannerConfig& cfg,
                           const JacobianConditionMetrics& condition);

    bool EvaluateCandidate(const Eigen::VectorXd& q_start,
                           const pinocchio::SE3& start_pose,
                           const Eigen::VectorXd& q_trial,
                           double rotation_equiv_len,
                           SingularityEscapeCandidateReport* out,
                           std::string* error) const;

    const JointSpaceMapper& mapper_;
    const ForwardKinematicsService& fk_;
    const SingularityAnalyzer& singularity_analyzer_;
};

}  // namespace robot
