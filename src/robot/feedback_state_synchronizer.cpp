#include "robot/feedback_state_synchronizer.hpp"

namespace robot {

FeedbackStateSynchronizer::FeedbackStateSynchronizer(const JointSpaceMapper& mapper,
                                                     MotionQueue& queue,
                                                     MotionExecutor& executor)
    : mapper_(mapper), queue_(queue), executor_(executor) {}

bool FeedbackStateSynchronizer::Sync(const FeedbackSyncRequest& request,
                                     FeedbackSyncResult* out,
                                     std::string* error) {
    if (out == nullptr) {
        if (error) {
            *error = "FeedbackStateSynchronizer::Sync output pointer is null.";
        }
        return false;
    }
    *out = FeedbackSyncResult();

    QModel q_model;
    std::string mapper_error;
    if (!mapper_.TryHwToModel(request.q_feedback_hw, &q_model, &mapper_error)) {
        out->reason = mapper_error;
        if (error) {
            *error = mapper_error;
        }
        return false;
    }

    if (request.mode == FeedbackSyncMode::ClearQueueAbortActiveAndAlignHold) {
        queue_.Clear();
        out->queue_cleared = true;
    }

    const bool abort_active =
        request.mode == FeedbackSyncMode::AbortActiveAndAlignHold ||
        request.mode == FeedbackSyncMode::ClearQueueAbortActiveAndAlignHold;
    const bool had_active = executor_.HasActiveMotion();

    std::string exec_error;
    if (!executor_.ForceHoldPositionModel(q_model, abort_active, &exec_error)) {
        out->reason = exec_error;
        if (error) {
            *error = exec_error;
        }
        return false;
    }

    out->ok = true;
    out->active_motion_aborted = abort_active && had_active;
    out->q_feedback_model = q_model;
    out->reason = "ok";
    return true;
}

}  // namespace robot
