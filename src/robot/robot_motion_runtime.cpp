#include "robot/robot_motion_runtime.hpp"

namespace robot {

RobotMotionRuntime::RobotMotionRuntime(const JointSpaceMapper& mapper,
                                       const TrajectoryTimeParameterizer& time_parameterizer)
    : queue_(),
      executor_(mapper, time_parameterizer, queue_),
      synchronizer_(mapper, queue_, executor_) {}

MotionQueue& RobotMotionRuntime::queue() { return queue_; }
const MotionQueue& RobotMotionRuntime::queue() const { return queue_; }

MotionExecutor& RobotMotionRuntime::executor() { return executor_; }
const MotionExecutor& RobotMotionRuntime::executor() const { return executor_; }

FeedbackStateSynchronizer& RobotMotionRuntime::synchronizer() { return synchronizer_; }
const FeedbackStateSynchronizer& RobotMotionRuntime::synchronizer() const { return synchronizer_; }

bool RobotMotionRuntime::EnqueueTimedTrajectory(const TimedJointTrajectory& trajectory,
                                                const std::string& label,
                                                MotionQueueEnqueueResult* out,
                                                std::string* error) {
    return queue_.Enqueue(trajectory, label, out, error);
}

bool RobotMotionRuntime::EnqueueTimeResult(const TimeParameterizationResult& result,
                                           const std::string& label,
                                           MotionQueueEnqueueResult* out,
                                           std::string* error) {
    return queue_.Enqueue(result, label, out, error);
}

bool RobotMotionRuntime::EnqueueCartesianMotionPlan(const CartesianMotionPlanResult& result,
                                                    const std::string& label,
                                                    MotionQueueEnqueueResult* out,
                                                    std::string* error) {
    if (!result.ok || !result.time_result.ok) {
        const std::string msg = result.reason.empty() ? "CartesianMotionPlanResult is not successful." : result.reason;
        if (out) {
            *out = MotionQueueEnqueueResult();
            out->reason = msg;
        }
        if (error) {
            *error = msg;
        }
        return false;
    }
    return queue_.Enqueue(result.time_result, label, out, error);
}

bool RobotMotionRuntime::Tick(double dt_s,
                              MotionExecutorOutput* out,
                              std::string* error) {
    return executor_.Tick(dt_s, out, error);
}

bool RobotMotionRuntime::SyncToFeedback(const FeedbackSyncRequest& request,
                                        FeedbackSyncResult* out,
                                        std::string* error) {
    return synchronizer_.Sync(request, out, error);
}

RobotMotionRuntimeSnapshot RobotMotionRuntime::GetSnapshot() const {
    RobotMotionRuntimeSnapshot out;
    out.queue = queue_.GetSnapshot();
    out.executor = executor_.GetSnapshot();
    return out;
}

}  // namespace robot
