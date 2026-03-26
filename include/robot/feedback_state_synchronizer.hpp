#pragma once

#include <string>

#include "robot/execution_types.hpp"
#include "robot/joint_space_mapper.hpp"
#include "robot/motion_executor.hpp"
#include "robot/motion_queue.hpp"

namespace robot {

class FeedbackStateSynchronizer {
public:
    FeedbackStateSynchronizer(const JointSpaceMapper& mapper,
                              MotionQueue& queue,
                              MotionExecutor& executor);

    bool Sync(const FeedbackSyncRequest& request,
              FeedbackSyncResult* out,
              std::string* error = nullptr);

private:
    const JointSpaceMapper& mapper_;
    MotionQueue& queue_;
    MotionExecutor& executor_;
};

}  // namespace robot
