#pragma once

#include <Eigen/Dense>

#include <string>

#include "robot/differential_kinematics_service.hpp"
#include "robot/joint_space_mapper.hpp"
#include "robot/kinematics_types.hpp"
#include "robot/singularity_analyzer.hpp"

namespace robot {

class InverseKinematicsSolver {
public:
    InverseKinematicsSolver(const JointSpaceMapper& mapper,
                            const DifferentialKinematicsService& diff_kin,
                            const SingularityAnalyzer& singularity_analyzer);

    bool Solve(const IkRequest& request,
               IkResult* out,
               std::string* error = nullptr) const;

    IkResult Solve(const IkRequest& request) const;

private:
    static bool ValidateRequest(const JointSpaceMapper& mapper,
                                const DifferentialKinematicsService& diff_kin,
                                const IkRequest& request,
                                Eigen::VectorXd* q_ref_model,
                                std::string* error);
    static double ComputeCost(const Eigen::VectorXd& weighted_error);
    static bool IsConverged(const IkRequest& request,
                            const KinematicErrorMetrics& metrics,
                            bool allow_soft);
    static double EffectiveRotationWeight(const IkRequest& request);
    static double ChooseLambda(const IkConfig& cfg, double sigma_min);
    static Eigen::VectorXd ComputeLimitAvoidanceBias(const JointSpaceMapper& mapper,
                                                     const Eigen::VectorXd& q_model,
                                                     double avoidance_band);
    static bool EnforceJointLimitStep(const JointSpaceMapper& mapper,
                                      const Eigen::VectorXd& q_model,
                                      const Eigen::VectorXd& dq,
                                      double* alpha_cap,
                                      std::string* error);

    static bool BuildWeightedTask(const IkRequest& request,
                                  const DifferentialKinematicsState& state,
                                  Eigen::MatrixXd* Jw,
                                  Eigen::VectorXd* ew,
                                  double* sigma_for_lambda,
                                  JacobianConditionMetrics* condition,
                                  const SingularityAnalyzer& analyzer,
                                  std::string* error);

    static bool SolveDampedLeastSquares(const Eigen::MatrixXd& Jw,
                                        const Eigen::VectorXd& ew,
                                        double lambda,
                                        double svd_tol,
                                        Eigen::VectorXd* dq_task,
                                        Eigen::MatrixXd* J_pinv,
                                        std::string* error);

    const JointSpaceMapper& mapper_;
    const DifferentialKinematicsService& diff_kin_;
    const SingularityAnalyzer& singularity_analyzer_;
};

}  // namespace robot
