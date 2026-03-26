#pragma once

#include <string>

#include "robot/cartesian_motion_planner.hpp"
#include "robot/execution_types.hpp"
#include "robot/feedback_state_synchronizer.hpp"
#include "robot/joint_space_mapper.hpp"
#include "robot/motion_executor.hpp"
#include "robot/motion_queue.hpp"
#include "robot/trajectory_time_parameterizer.hpp"

namespace robot {

class RobotMotionRuntime {
public:
    RobotMotionRuntime(const JointSpaceMapper& mapper,
                       const TrajectoryTimeParameterizer& time_parameterizer);

    MotionQueue& queue();
    const MotionQueue& queue() const;

    MotionExecutor& executor();
    const MotionExecutor& executor() const;

    FeedbackStateSynchronizer& synchronizer();
    const FeedbackStateSynchronizer& synchronizer() const;

    bool EnqueueTimedTrajectory(const TimedJointTrajectory& trajectory,
                                const std::string& label,
                                MotionQueueEnqueueResult* out,
                                std::string* error = nullptr);
    bool EnqueueTimeResult(const TimeParameterizationResult& result,
                           const std::string& label,
                           MotionQueueEnqueueResult* out,
                           std::string* error = nullptr);
    bool EnqueueCartesianMotionPlan(const CartesianMotionPlanResult& result,
                                    const std::string& label,
                                    MotionQueueEnqueueResult* out,
                                    std::string* error = nullptr);

    bool Tick(double dt_s,
              MotionExecutorOutput* out,
              std::string* error = nullptr);

    bool SyncToFeedback(const FeedbackSyncRequest& request,
                        FeedbackSyncResult* out,
                        std::string* error = nullptr);

    RobotMotionRuntimeSnapshot GetSnapshot() const;

private:
    MotionQueue queue_;
    MotionExecutor executor_;
    FeedbackStateSynchronizer synchronizer_;
};

}  // namespace robot
