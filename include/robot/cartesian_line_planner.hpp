#pragma once

#include <pinocchio/spatial/se3.hpp>

#include <chrono>
#include <string>
#include <vector>

#include "robot/cartesian_interpolator.hpp"
#include "robot/fk_service.hpp"
#include "robot/ik_solver.hpp"
#include "robot/joint_space_mapper.hpp"
#include "robot/planner_types.hpp"
#include "robot/singularity_analyzer.hpp"

namespace robot {

class CartesianLinePlanner {
public:
    CartesianLinePlanner(const JointSpaceMapper& mapper,
                         const ForwardKinematicsService& fk,
                         const InverseKinematicsSolver& ik_solver,
                         const SingularityAnalyzer& singularity_analyzer,
                         const CartesianInterpolator& interpolator);

    bool Plan(const CartesianLinePlanRequest& request,
              CartesianLinePlanResult* out,
              std::string* error = nullptr) const;

    CartesianLinePlanResult Plan(const CartesianLinePlanRequest& request) const;

private:
    struct KnotAttemptResult {
        bool ok{false};
        QModel q_solution;
        IkResult best_ik;
        std::string reason;
    };

    struct SegmentSolveContext {
        const CartesianLinePlanRequest& request;
        const Eigen::VectorXd& q_ref_model;
        CartesianLinePlanResult* result;
        CartesianLinePlanReport* report;
        std::chrono::steady_clock::time_point start_time;
        int reference_index{0};
    };

    static bool ValidateRequest(const JointSpaceMapper& mapper,
                                const CartesianLinePlanRequest& request,
                                Eigen::VectorXd* q_ref_model,
                                std::string* error);

    static IkTaskMode ResolveIkTaskMode(CartesianLineTaskMode mode,
                                        double s_target,
                                        bool is_final_waypoint);

    bool GenerateSeedCandidates(const Eigen::VectorXd& q_prev,
                                const Eigen::VectorXd& q_ref_model,
                                const CartesianLinePlannerConfig& cfg,
                                std::vector<Eigen::VectorXd>* seeds,
                                std::string* error) const;

    bool TrySolveKnot(const CartesianLinePlanRequest& request,
                      const Eigen::VectorXd& q_prev,
                      const Eigen::VectorXd* q_prev_prev,
                      const pinocchio::SE3& target_pose,
                      double s_target,
                      bool is_final_waypoint,
                      const Eigen::VectorXd& q_ref_model,
                      const std::chrono::steady_clock::time_point& start_time,
                      CartesianLinePlanReport* report,
                      KnotAttemptResult* out,
                      std::string* error) const;

    bool SolveSegmentRecursive(const pinocchio::SE3& start_pose,
                               const pinocchio::SE3& target_pose,
                               double s_start,
                               double s_target,
                               int depth,
                               SegmentSolveContext* ctx,
                               std::string* error) const;

    bool AppendSolvedWaypoint(const pinocchio::SE3& reference_pose,
                              double s,
                              const Eigen::VectorXd& q_solution,
                              SegmentSolveContext* ctx,
                              std::string* error) const;

    bool ValidateSolvedPath(const CartesianLinePlanRequest& request,
                            CartesianLinePlanResult* out,
                            std::string* error) const;

    const JointSpaceMapper& mapper_;
    const ForwardKinematicsService& fk_;
    const InverseKinematicsSolver& ik_solver_;
    const SingularityAnalyzer& singularity_analyzer_;
    const CartesianInterpolator& interpolator_;
};

}  // namespace robot
