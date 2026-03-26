#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "robot/motion_types.hpp"
#include "robot/robot_types.hpp"

namespace robot {

enum class MotionExecutorState {
    Idle,
    Running,
    Holding,
    Faulted,
};

struct QueuedTrajectory {
    std::uint64_t motion_id{0};
    std::string label;
    TimedJointTrajectory trajectory;
};

struct QueuedTrajectorySummary {
    std::uint64_t motion_id{0};
    std::string label;
    double total_time_s{0.0};
    int num_points{0};
};

struct MotionQueueSnapshot {
    std::vector<QueuedTrajectorySummary> pending;
    std::size_t pending_count{0};
    std::uint64_t next_motion_id{1};
};

struct MotionQueueEnqueueResult {
    bool ok{false};
    std::uint64_t motion_id{0};
    std::size_t queue_size_after{0};
    std::string reason;
};

struct MotionExecutorConfig {
    bool autostart_on_tick{true};
    bool hold_last_command_after_motion{true};
    bool blend_queue_transitions{true};
    double min_tick_dt_s{1e-6};
};

struct MotionExecutorOutput {
    bool ok{false};
    bool command_valid{false};
    bool started_new_motion{false};
    bool finished_motion{false};

    MotionExecutorState state{MotionExecutorState::Idle};
    std::uint64_t active_motion_id{0};
    std::string active_label;
    double active_time_s{0.0};
    double active_total_time_s{0.0};

    QModel q_model_cmd;
    Eigen::VectorXd dq_model_cmd;
    Eigen::VectorXd ddq_model_cmd;

    QHw q_hw_cmd;
    Eigen::VectorXd dq_hw_cmd;
    Eigen::VectorXd ddq_hw_cmd;

    std::string reason;
};

struct MotionExecutorSnapshot {
    MotionExecutorState state{MotionExecutorState::Idle};
    bool hold_valid{false};
    bool last_command_valid{false};
    std::uint64_t active_motion_id{0};
    std::string active_label;
    double active_time_s{0.0};
    double active_total_time_s{0.0};
    QModel hold_q_model;
    QModel last_q_model;
    QHw last_q_hw;
    std::size_t pending_queue_size{0};
};

enum class FeedbackSyncMode {
    AlignExecutorHoldOnly,
    AbortActiveAndAlignHold,
    ClearQueueAbortActiveAndAlignHold,
};

struct FeedbackSyncRequest {
    QHw q_feedback_hw;
    FeedbackSyncMode mode{FeedbackSyncMode::ClearQueueAbortActiveAndAlignHold};
};

struct FeedbackSyncResult {
    bool ok{false};
    bool active_motion_aborted{false};
    bool queue_cleared{false};
    QModel q_feedback_model;
    std::string reason;
};

struct RobotMotionRuntimeSnapshot {
    MotionQueueSnapshot queue;
    MotionExecutorSnapshot executor;
};

}  // namespace robot
