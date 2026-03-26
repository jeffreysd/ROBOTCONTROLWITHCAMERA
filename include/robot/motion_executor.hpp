#pragma once

#include <mutex>
#include <string>

#include "robot/execution_types.hpp"
#include "robot/joint_space_mapper.hpp"
#include "robot/motion_queue.hpp"
#include "robot/trajectory_time_parameterizer.hpp"

namespace robot {

class MotionExecutor {
public:
    MotionExecutor(const JointSpaceMapper& mapper,
                   const TrajectoryTimeParameterizer& time_parameterizer,
                   MotionQueue& queue);

    bool Tick(double dt_s,
              MotionExecutorOutput* out,
              std::string* error = nullptr);

    bool ForceHoldPositionModel(const QModel& q_model,
                                bool abort_active_motion,
                                std::string* error = nullptr);
    bool ForceHoldPositionHw(const QHw& q_hw,
                             bool abort_active_motion,
                             std::string* error = nullptr);
    bool AbortActiveAndHold(std::string* error = nullptr);
    bool ClearFault(std::string* error = nullptr);

    void SetConfig(const MotionExecutorConfig& cfg);
    MotionExecutorConfig config() const;

    MotionExecutorSnapshot GetSnapshot() const;
    MotionExecutorState state() const;
    bool HasActiveMotion() const;

private:
    struct ActiveMotion {
        QueuedTrajectory queued;
        double elapsed_s{0.0};
    };

    bool PrimeNextMotionLocked(MotionExecutorOutput* out, std::string* error);
    bool FillOutputFromHoldLocked(MotionExecutorOutput* out, std::string* error) const;
    bool FillOutputFromPointLocked(const TimedJointTrajectoryPoint& point,
                                   MotionExecutorOutput* out,
                                   std::string* error) const;
    bool CaptureLastCommandLocked(const TimedJointTrajectoryPoint& point,
                                  std::string* error);
    bool SetHoldLocked(const QModel& q_model, std::string* error);
    void AbortActiveLocked();

    const JointSpaceMapper& mapper_;
    const TrajectoryTimeParameterizer& time_parameterizer_;
    MotionQueue& queue_;

    mutable std::mutex mtx_;
    MotionExecutorConfig cfg_;
    MotionExecutorState state_{MotionExecutorState::Idle};
    bool hold_valid_{false};
    bool last_command_valid_{false};
    QModel hold_q_model_;
    QModel last_q_model_;
    QHw last_q_hw_;
    Eigen::VectorXd last_dq_model_;
    Eigen::VectorXd last_ddq_model_;
    Eigen::VectorXd last_dq_hw_;
    Eigen::VectorXd last_ddq_hw_;
    ActiveMotion active_;
    bool has_active_{false};
};

}  // namespace robot
