#pragma once

#include <deque>
#include <mutex>
#include <string>

#include "robot/execution_types.hpp"

namespace robot {

class MotionQueue {
public:
    MotionQueue();

    bool Enqueue(const TimedJointTrajectory& trajectory,
                 const std::string& label,
                 MotionQueueEnqueueResult* out,
                 std::string* error = nullptr);
    bool Enqueue(const TimeParameterizationResult& result,
                 const std::string& label,
                 MotionQueueEnqueueResult* out,
                 std::string* error = nullptr);

    bool TryPeekFront(QueuedTrajectory* out, std::string* error = nullptr) const;
    bool TryPopFront(QueuedTrajectory* out, std::string* error = nullptr);

    void Clear();
    bool Empty() const;
    std::size_t Size() const;
    MotionQueueSnapshot GetSnapshot() const;

private:
    static bool ValidateTrajectory(const TimedJointTrajectory& trajectory, std::string* error);

    mutable std::mutex mtx_;
    std::deque<QueuedTrajectory> queue_;
    std::uint64_t next_motion_id_{1};
};

}  // namespace robot
