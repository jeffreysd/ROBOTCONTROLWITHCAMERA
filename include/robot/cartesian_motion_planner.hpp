#pragma once

#include <string>

#include "robot/cartesian_line_planner.hpp"
#include "robot/joint_space_mapper.hpp"
#include "robot/motion_types.hpp"
#include "robot/singularity_escape_planner.hpp"
#include "robot/trajectory_time_parameterizer.hpp"

namespace robot {

class CartesianMotionPlanner {
public:
    CartesianMotionPlanner(const JointSpaceMapper& mapper,
                           const SingularityEscapePlanner& escape_planner,
                           const CartesianLinePlanner& line_planner,
                           const TrajectoryTimeParameterizer& time_parameterizer);

    bool Plan(const CartesianMotionPlanRequest& request,
              CartesianMotionPlanResult* out,
              std::string* error = nullptr) const;

    CartesianMotionPlanResult Plan(const CartesianMotionPlanRequest& request) const;

private:
    static JointPath ConcatenateJointPaths(const JointPath& prefix,
                                           const JointPath& suffix);
    void UnwrapEquivalentJoints(JointPath* path) const;
    static void SuppressLowNetOscillationJoints(JointPath* path);
    static void SmoothHighOscillationJoints(JointPath* path);
    static bool CanUsePreconditionWaypoint(const CartesianMotionPlanRequest& request);
    bool TryPlanViaPreconditionWaypoint(const CartesianMotionPlanRequest& request,
                                        double max_planning_time_ms,
                                        CartesianMotionPlanResult* out,
                                        std::string* error) const;

    const JointSpaceMapper& mapper_;
    const SingularityEscapePlanner& escape_planner_;
    const CartesianLinePlanner& line_planner_;
    const TrajectoryTimeParameterizer& time_parameterizer_;
};

}  // namespace robot
